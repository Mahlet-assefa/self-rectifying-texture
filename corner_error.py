import numpy as np

def evaluate_corner_error(phi_inv, image_size=512):
    # 1. Define the true corner coordinates of the target template image (512x512 grid)
    true_corners = np.array([
        [0, 0],
        [image_size - 1, 0],
        [0, image_size - 1],
        [image_size - 1, image_size - 1]
    ], dtype=np.float32)
    
    # 2. Extract the actual corners calculated by your FEM solver (from phi_inv)
    calculated_corners = np.array([
        phi_inv[np.argmin(phi_inv[:, 0] + phi_inv[:, 1])],                  # Top-Left
        phi_inv[np.argmax(phi_inv[:, 0] - phi_inv[:, 1])],                  # Top-Right
        phi_inv[np.argmin(phi_inv[:, 0] - phi_inv[:, 1])],                  # Bottom-Left
        phi_inv[np.argmax(phi_inv[:, 0] + phi_inv[:, 1])]                   # Bottom-Right
    ], dtype=np.float32)
    
    # 3. Calculate Euclidean distance error for each individual corner in pixels
    corner_errors = np.linalg.norm(calculated_corners - true_corners, axis=1)
    mean_pixel_error = np.mean(corner_errors)
    
    print("\n" + "="*45)
    print("error eval ")
    print("="*45)
    corner_labels = ["Top-Left ", "Top-Right", "Bottom-Left", "Bottom-Right"]
    for label, err in zip(corner_labels, corner_errors):
        print(f" {label} Corner Error : {err:.2f} pixels")
    print("-"*45)
    print(f" Mean Geometric Alignment Error: {mean_pixel_error:.2f} pixels")
    print("="*45)
    
    return mean_pixel_error
evaluate_corner_error(phi_inv, image_size=512)