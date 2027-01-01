# Image Stitching with SIFT, RANSAC and Laplacian Pyramid Blending

Stitches two overlapping photos (left and right) into one panorama. Each stage is implemented as a separate function, without OpenCV's built-in `Stitcher`.

## Pipeline

```
Left + Right Images → SIFT Features → FLANN Matching → RANSAC Homography → Warp → Laplacian Blending → Panorama
```

| Step | Function | What it does |
|---|---|---|
| 1 | `preprocess_image` | Loads the image, resizes it and makes a grayscale copy |
| 2 | `extract_and_match_features` | Finds SIFT features and matches them between the two images |
| 3 | `compute_homography` | Estimates how the right image maps onto the left |
| 4 | `get_canvas_and_warped_images` | Sizes the canvas and warps the right image into place |
| 5 | `laplacian_pyramid_blending` | Blends the two images across the overlap |

---

## 🔧 How It Works

### **Step 1: Load & Prepare Images**

Both images are resized to 500×500 to speed up processing, then converted to grayscale because SIFT works on a single channel.

### **Step 2: Find and Match Features (SIFT + FLANN)**

SIFT finds distinctive points and describes each one with a 128-number descriptor that tolerates changes in scale, rotation and lighting. FLANN then finds the two closest matches for each descriptor. Lowe's ratio test keeps a match only if the best one is clearly closer than the second best.

### **Step 3: Calculate Alignment (Homography + RANSAC)**

A homography is a 3×3 matrix that maps points in the right image to points in the left image:

```
  [x']   [h11 h12 h13]   [x]
s [y'] = [h21 h22 h23] × [y]
  [1 ]   [h31 h32 h33]   [1]
```

Here `s` is a scale factor that is divided out. RANSAC repeatedly fits this matrix to 4 random matches and keeps the one that agrees with the most matches, so wrong matches are ignored.

### **Step 4: Warp onto a Shared Canvas**

The right image's corners are projected first, to work out how large the canvas must be. The right image is then warped onto that canvas and the left image is placed beside it, so neither is cut off.

### **Step 5: Laplacian Pyramid Blending**

1. Place a seam in the middle of the overlap and build a mask from it.
2. Split both images into frequency bands using Laplacian pyramids.
3. Blend each band using the matching level of the mask's Gaussian pyramid.
4. Add the bands back together to form the panorama.

Coarse detail is blended over a wide band, which hides brightness changes. Fine detail is blended over a narrow band, which keeps edges sharp.

---

## 💻 Technical Details

| Parameter | Value |
|---|---|
| Working image size | 500×500 |
| FLANN index | KD-tree, 5 trees, 50 checks |
| Lowe's ratio threshold | 0.75 |
| Minimum matches | 4 |
| RANSAC reprojection threshold | 5 pixels |
| Pyramid levels | 4 Laplacian levels plus a low-frequency base |
| Mask smoothing | 15×15 Gaussian blur |

### **Key Libraries**

| Library | Purpose |
|---|---|
| **OpenCV** | SIFT, FLANN matching, homography, warping, image pyramids |
| **NumPy** | Array and matrix operations |
| **Tkinter** | File picker for choosing the two images |

---

## 🚀 Requirements

```bash
pip install opencv-python numpy
python imagestitch.py
```

Choose the left image, then the right. The result is saved as `stitchedOutput.jpg`. Tkinter comes with most Python installs.
