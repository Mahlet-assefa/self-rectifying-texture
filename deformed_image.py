import numpy as np
import cv2
import matplotlib.pyplot as plt

# To deform our original image we followed
    # we shift the original image. by U and v 
    # we superimpose those 3 images
    # then prespective transform it to get the homography
    # then wrap the perspective(fill in zero) for the corners to match z original

def apply_homography_deformation(image, u_shift, v_shift, corner_offsets):
    h, w = image.shape
    
    shifted_u = np.roll(image, u_shift, axis=(0, 1))
    shifted_v = np.roll(image, v_shift, axis=(0, 1))
    
    superimposed = (image + shifted_u + shifted_v) / 3.0
    
    src_corners = np.array([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ], dtype=np.float32)
    
    dst_corners = src_corners + np.array(corner_offsets, dtype=np.float32)
    
    H = cv2.getPerspectiveTransform(src_corners, dst_corners)
    
    deformed_image = cv2.warpPerspective(superimposed, H, (w, h), flags=cv2.INTER_LINEAR)
    
    return deformed_image, H

u_shift_vec = (8, 16)
v_shift_vec = (16, -8)

corner_displacements = [
    [15, 10],      
    [-20, 15],     
    [-10, -25],    
    [25, -15]      
]
base_texture = cv2.imread("results/original_img.png", cv2.IMREAD_GRAYSCALE) / 255.0
deformed_texture, H_ground_truth = apply_homography_deformation(
    base_texture, 
    u_shift_vec, 
    v_shift_vec, 
    corner_displacements
)

cv2.imwrite("results/deformed_texture.png", (deformed_texture * 255).astype(np.uint8))
np.save("results/H_ground_truth.npy", H_ground_truth)

fig, axes = plt.subplots(1, 2, figsize=(12, 6))

axes[0].imshow(base_texture, cmap='gray')
axes[0].set_title("Original Texture")
axes[0].axis('off')

axes[1].imshow(deformed_texture, cmap='gray')
axes[1].set_title("Deformed Superimposed Texture")
axes[1].axis('off')

print("H matrix:")
print(H_ground_truth)