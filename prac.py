import cv2 as cv
import numpy as np
from matplotlib import pyplot as plt

# ============================================================================
# 2. Comparison of Thresholds
# ============================================================================
print("Running: Comparison of Thresholds...")
img = cv.imread('Image Assets-20260621/sudoku.png', 0)
img = cv.medianBlur(img, 5)
ret, th1 = cv.threshold(img, 127, 255, cv.THRESH_BINARY)
th2 = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 11, 2)
th3 = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY, 11, 2)

titles = ['Original Image', 'Global Thresholding (v = 127)', 'Adaptive Mean Thresholding', 'Adaptive Gaussian Thresholding']
images = [img, th1, th2, th3]
for i in range(4):
    plt.subplot(2, 2, i+1), plt.imshow(images[i], 'gray')
    plt.title(titles[i])
    plt.xticks([]), plt.yticks([])

plt.tight_layout()
plt.show()

# ============================================================================
# 3. Blob Detection
# ============================================================================
print("Running: Blob Detection...")
img = cv.imread('Image Assets-20260621/traffic.jpg', 0)

# Step 1: Binary threshold
ret, th1 = cv.threshold(img, 127, 255, cv.THRESH_BINARY_INV)
cv.imshow("Binary", th1)
cv.moveWindow("Binary", 1000, 0)
cv.waitKey(0)

# Step 2: Blur and threshold comparison
blur = cv.medianBlur(img, 5)
ret, th1 = cv.threshold(img, 127, 255, cv.THRESH_BINARY_INV)
ret, th2 = cv.threshold(blur, 127, 255, cv.THRESH_BINARY_INV)
res = np.hstack((img, blur, th1, th2))
cv.imshow("Binary", res)
cv.moveWindow("Binary", 1000, 0)
cv.waitKey(0)

# Step 3: Adaptive threshold
th2 = cv.adaptiveThreshold(img, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, 11, 2)
res = np.hstack((img, th1, th2))
cv.imshow("Threshold", res)
cv.moveWindow("Threshold", 1000, 0)
cv.waitKey(0)

# Step 4: Equalization + threshold
equ = cv.equalizeHist(img)
ret, th1 = cv.threshold(equ, 127, 255, cv.THRESH_BINARY_INV)
res = np.hstack((img, equ, th1))
cv.imshow("Binary", res)
cv.moveWindow("Binary", 1000, 0)
cv.waitKey(0)

# ============================================================================
# 4. Erosion and Dilation
# ============================================================================
print("Running: Erosion and Dilation...")
img = cv.imread('Image Assets-20260621/j.png', 0)

# Taking a matrix of size 5x5 as the kernel
kernel = np.ones((5, 5), np.uint8)

img_erosion = cv.erode(img, kernel, iterations=1)
img_dilation = cv.dilate(img, kernel, iterations=1)

res = np.hstack((img, img_erosion, img_dilation))
cv.imshow("Morp", res)
cv.moveWindow("Morp", 1000, 0)
cv.waitKey(0)

# ============================================================================
# 5. Boundary Extraction
# ============================================================================
print("Running: Boundary Extraction...")
img = cv.imread('Image Assets-20260621/blob.jpg', 0)
ret, img = cv.threshold(img, 127, 255, cv.THRESH_BINARY_INV)

# 3x3 square structural element
kernel = np.ones((3, 3), np.uint8)

# Inner boundary
eroded = cv.erode(img, kernel, iterations=1)
inner_edge = img - eroded
res = np.hstack((img, eroded, inner_edge))
cv.imshow("Boundary - Inner", res)
cv.moveWindow("Boundary - Inner", 1000, 0)
cv.waitKey(0)
cv.destroyAllWindows()

# Outer boundary
dilated = cv.dilate(img, kernel, iterations=1)
outer_edge = dilated - img
res = np.hstack((img, dilated, outer_edge))
cv.imshow("Boundary - Outer", res)
cv.moveWindow("Boundary - Outer", 1000, 0)
cv.waitKey(0)
cv.destroyAllWindows()

# ============================================================================
# 6. Region Filling (Flood Fill)
# ============================================================================
print("Running: Region Filling...")
image = cv.imread('Image Assets-20260621/Lenna.jpg')
src = image.copy()

# Create a mask based on the shape of the copy
# Note: mask dimensions must be +2 in both dimensions
mask = np.zeros([src.shape[0]+2, src.shape[1]+2, 1], np.uint8)

# Flood fill: starting point (60, 60), fill color (0, 0, 255) [red in BGR]
# loDiff and upDiff = (50, 50, 50)
cv.floodFill(src, mask, (60, 60), (0, 0, 255), (50, 50, 50), (50, 50, 50), cv.FLOODFILL_FIXED_RANGE)

res = np.hstack((image, src))
cv.imshow("FloodFill", res)
cv.moveWindow("FloodFill", 1000, 0)
cv.waitKey(0)
cv.destroyAllWindows()

print("All examples completed!")
