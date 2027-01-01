import sys
import tkinter as tk
from tkinter import filedialog
import cv2
import numpy as np


def select_image_file(title="Select Image"):
    """Opens a native file selection dialog to pick an image from local storage."""
    root = tk.Tk()
    root.withdraw()  
    root.attributes("-topmost", True)  

    file_path = filedialog.askopenfilename(
        title=title,
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp *.tiff"),
            ("All Files", "*.*"),
        ],
    )
    root.destroy()
    return file_path


def preprocess_image(image_path, target_size=(500, 500)):
    """Loads an image, resizes it for efficiency, and returns both BGR and Grayscale versions."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Error: Could not load image at {image_path}")

    img_resized = cv2.resize(img, target_size)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    return img_resized, gray


def extract_and_match_features(gray1, gray2):
    """Detects SIFT keypoints and descriptors, matches them using FLANN,

    and applies Lowe's ratio test.
    """
    sift = cv2.SIFT_create()

    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    good_matches = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good_matches.append(m)

    return kp1, kp2, good_matches


def compute_homography(kp1, kp2, matches):
    """Computes the Homography matrix using RANSAC from good matches."""
    if len(matches) < 4:
        raise ValueError(
            "Not enough matches found to compute homography (minimum 4 required)."
        )

    pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(pts2, pts1, cv2.RANSAC, 5.0)
    return H


def get_canvas_and_warped_images(img1, img2, H):
    """Computes dynamic canvas dimensions to prevent clipping and warps Image 2 into Image 1's space."""
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners_img2 = np.float32(
        [[0, 0], [0, h2], [w2, h2], [w2, 0]]
    ).reshape(-1, 1, 2)
    warped_corners_img2 = cv2.perspectiveTransform(corners_img2, H)

    corners_img1 = np.float32(
        [[0, 0], [0, h1], [w1, h1], [w1, 0]]
    ).reshape(-1, 1, 2)

    all_corners = np.concatenate((corners_img1, warped_corners_img2), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    translation_dist = [-x_min, -y_min]
    H_translation = np.array(
        [
            [1, 0, translation_dist[0]],
            [0, 1, translation_dist[1]],
            [0, 0, 1],
        ]
    )

    canvas_width = x_max - x_min
    canvas_height = y_max - y_min

    warped_img2 = cv2.warpPerspective(
        img2, H_translation.dot(H), (canvas_width, canvas_height)
    )

    canvas_img1 = np.zeros(
        (canvas_height, canvas_width, 3), dtype=np.uint8
    )
    canvas_img1[
        translation_dist[1] : h1 + translation_dist[1],
        translation_dist[0] : w1 + translation_dist[0],
    ] = img1

    return canvas_img1, warped_img2, translation_dist


def build_gaussian_pyramid(image, levels):
    """Generates a Gaussian Pyramid for a given image."""
    pyramid = [image.astype(np.float32)]
    for i in range(levels):
        image = cv2.pyrDown(image)
        pyramid.append(image.astype(np.float32))
    return pyramid


def build_laplacian_pyramid(gaussian_pyramid):
    """Generates a Laplacian Pyramid from a Gaussian Pyramid."""
    laplacian_pyramid = []
    levels = len(gaussian_pyramid) - 1
    for i in range(levels):
        size = (
            gaussian_pyramid[i].shape[1],
            gaussian_pyramid[i].shape[0],
        )
        expanded = cv2.pyrUp(gaussian_pyramid[i + 1], dstsize=size)
        laplacian = gaussian_pyramid[i] - expanded
        laplacian_pyramid.append(laplacian)

    laplacian_pyramid.append(gaussian_pyramid[-1])
    return laplacian_pyramid


def laplacian_pyramid_blending(img1_canvas, img2_warped, levels=4):
    """Fuses two aligned images using Multiresolution Laplacian Pyramid Spline Blending."""
    mask1 = (cv2.cvtColor(img1_canvas, cv2.COLOR_BGR2GRAY) > 0).astype(
        np.float32
    )
    mask2 = (cv2.cvtColor(img2_warped, cv2.COLOR_BGR2GRAY) > 0).astype(
        np.float32
    )

    overlap = (mask1 > 0) & (mask2 > 0)
    blend_mask = mask1.copy()
    cols = np.where(overlap.any(axis=0))[0]          # columns where images overlap
    if len(cols) > 0:
        seam = (cols[0] + cols[-1]) // 2             # seam in the middle of the overlap
        blend_mask[:, seam:][overlap[:, seam:]] = 0  # right of seam -> right image
    blend_mask = cv2.GaussianBlur(blend_mask, (15, 15), 0)

    blend_mask = cv2.merge([blend_mask, blend_mask, blend_mask])

    gauss_img1 = build_gaussian_pyramid(img1_canvas, levels)
    gauss_img2 = build_gaussian_pyramid(img2_warped, levels)
    gauss_mask = build_gaussian_pyramid(blend_mask, levels)

    lap_img1 = build_laplacian_pyramid(gauss_img1)
    lap_img2 = build_laplacian_pyramid(gauss_img2)

    blended_laplacian = []
    for i in range(len(lap_img1)):
        m = gauss_mask[i]
        blended_level = lap_img1[i] * m + lap_img2[i] * (1.0 - m)
        blended_laplacian.append(blended_level)

    reconstructed = blended_laplacian[-1]
    for i in range(len(blended_laplacian) - 2, -1, -1):
        size = (
            blended_laplacian[i].shape[1],
            blended_laplacian[i].shape[0],
        )
        reconstructed = cv2.pyrUp(reconstructed, dstsize=size)
        reconstructed += blended_laplacian[i]

    reconstructed = np.clip(reconstructed, 0, 255).astype(np.uint8)
    return reconstructed


def stitch_images_interactive(output_path="stitchedOutput.jpg"):
    """Interactive Image Stitching Pipeline with UI File Selectors."""
    print("[INFO] Please select the LEFT image from the file picker dialog...")
    image_path1 = select_image_file("Select LEFT Image")
    if not image_path1:
        print("[CANCELLED] Left image selection cancelled.")
        return

    print("[INFO] Please select the RIGHT image from the file picker dialog...")
    image_path2 = select_image_file("Select RIGHT Image")
    if not image_path2:
        print("[CANCELLED] Right image selection cancelled.")
        return

    print(f"[INFO] Selected Left: {image_path1}")
    print(f"[INFO] Selected Right: {image_path2}")

    print("[INFO] Loading & Preprocessing images...")
    img1, gray1 = preprocess_image(image_path1)
    img2, gray2 = preprocess_image(image_path2)

    print("[INFO] Extracting SIFT keypoints and descriptor matching...")
    kp1, kp2, matches = extract_and_match_features(gray1, gray2)
    print(f"[INFO] Found {len(matches)} valid matches after ratio test.")

    print("[INFO] Computing Homography matrix via RANSAC...")
    H = compute_homography(kp1, kp2, matches)

    print("[INFO] Warping and dynamically expanding canvas boundaries...")
    canvas_img1, warped_img2, translation = get_canvas_and_warped_images(
        img1, img2, H
    )

    print("[INFO] Applying Laplacian Pyramid Blending...")
    panorama = laplacian_pyramid_blending(canvas_img1, warped_img2, levels=4)

    print(f"[INFO] Saving panorama to {output_path}...")
    cv2.imwrite(output_path, panorama)
    print(
        f"[INFO] Stitching pipeline completed successfully! Output saved to {output_path}"
    )

    # Optional: Display output in an OpenCV window
    cv2.imshow("Final Stitched Panorama", panorama)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        stitch_images_interactive(output_path="stitchedOutput.jpg")
    except Exception as e:
        print(f"[ERROR] {e}")
