import os
import sys

import numpy as np
import scipy . sparse as sp
import scipy . sparse . linalg as spla
from scipy.spatial import Delaunay
import cv2
import matplotlib.pyplot as plt

from FEM import estimate_inverse_deformation
from autocorelation import compute_autocorrelation
from phase_corellation import phase_correlation

def rectification():
    image_size = 512
    patch_size = 96
    
    if not os.path.exists("results/deformed_texture.png"):
        print("Error: deformed_texture.png missing. Run the deformation script first!")
        return
        
    deformed_img = cv2.imread("results/deformed_texture.png", cv2.IMREAD_GRAYSCALE)
    deformed_img = deformed_img.astype(np.float32) / 255.0
    u = (8, 16)
    v = (16, -8)
    
    ref_peaks = [
        [u[1], u[0]],
        [-u[1], -u[0]],
        [v[1], v[0]],
        [-v[1], -v[0]],
        [u[1] - v[1], u[0] - v[0]],
        [-u[1] + v[1], -u[0] + v[0]]
    ]
    
    # creating the mesh
    grid_res = 16
    pad = patch_size // 2
    x_coords = np.linspace(0, image_size - 1, grid_res)
    y_coords = np.linspace(0, image_size - 1, grid_res)
    X, Y = np.meshgrid(x_coords, y_coords)
    vertices = np.column_stack((X.ravel(), Y.ravel()))
    
    tri = Delaunay(vertices)
    triangles = tri.simplices
    
    # Compute Target Gradients (B_eval) 
    num_triangles = triangles.shape[0]
    B_eval = np.zeros((num_triangles, 2, 2))
    
    for k, element in enumerate(triangles):
        # 1. Find the center of the triangle in the deformed domain
        centroid = np.mean(vertices[element], axis=0)
        cx, cy = int(centroid[0]), int(centroid[1])

        # 2. Extract a boundary-safe patch
        half = patch_size // 2
        y_start = max(0, min(deformed_img.shape[0] - patch_size, cy - half))
        y_end = y_start + patch_size
        x_start = max(0, min(deformed_img.shape[1] - patch_size, cx - half))
        x_end = x_start + patch_size
        patch = deformed_img[y_start:y_end, x_start:x_end]

        # 3. Compute local autocorrelation
        ac_map = compute_autocorrelation(patch)
        acy, acx = ac_map.shape[0] // 2, ac_map.shape[1] // 2
        
        # 4. Extract candidates using local windows to find true maximum peaks
        search_radius = 6
        candidate_pool = []
        for px, py in ref_peaks:
            target_x = int(acx + px)
            target_y = int(acy + py)
            
            y_min = max(0, target_y - search_radius)
            y_max = min(ac_map.shape[0], target_y + search_radius + 1)
            x_min = max(0, target_x - search_radius)
            x_max = min(ac_map.shape[1], target_x + search_radius + 1)
            
            neighborhood = ac_map[y_min:y_max, x_min:x_max]
            loc_y, loc_x = np.unravel_index(np.argmax(neighborhood), neighborhood.shape)
            
            global_x = x_min + loc_x - acx
            global_y = y_min + loc_y - acy
            candidate_pool.append([global_x, global_y])

        # 5. Force strict 1-to-1 peak mapping assignment to prevent coordinate crossover
        detected_peaks = []
        assigned_indices = set()
        
        for px, py in ref_peaks:
            ref_vec = np.array([px, py])
            best_dist = float('inf')
            best_match = [px, py]
            best_idx = -1
            
            for idx, cand in enumerate(candidate_pool):
                if idx in assigned_indices:
                    continue
                dist = np.linalg.norm(np.array(cand) - ref_vec)
                if dist < best_dist:
                    best_dist = dist
                    best_match = cand
                    best_idx = idx
                    
            if best_idx != -1:
                assigned_indices.add(best_idx)
                detected_peaks.append(best_match)
            else:
                detected_peaks.append([px, py])
        
        # 6. Perform the linear least-squares matrix inversion
        P = np.array(ref_peaks).T
        Q = np.array(detected_peaks).T
        
        F, _, _, _ = np.linalg.lstsq(P.T, Q.T, rcond=None)
        F = F.T
        
        try:
            B_eval[k] = np.linalg.inv(F)
        except np.linalg.LinAlgError:
            B_eval[k] = np.eye(2)
    # This solves the global Poisson system K * phi_inv = b
    phi_inv = estimate_inverse_deformation(vertices, triangles, B_eval)
    
    # Calculate the geometric centers of both meshes
    vertices_center = np.mean(vertices, axis=0)
    phi_inv_center = np.mean(phi_inv, axis=0)
    
    # Shift the integrated field so its center aligns perfectly with the mesh domain
    phi_inv[:, 0] += (vertices_center[0] - phi_inv_center[0])
    phi_inv[:, 1] += (vertices_center[1] - phi_inv_center[1])

    # --- 5. Reconstruct / Rectify the image using OpenCV ---
    # Interpolate z vertex coordinates across every single pixel
    map_x = np.zeros((image_size, image_size), dtype=np.float32)
    map_y = np.zeros((image_size, image_size), dtype=np.float32)
    
    # Dense mesh coordinates to interpolate onto
    grid_y, grid_x = np.mgrid[0:image_size, 0:image_size]
    
    # Interpolate z solved sparse coordinates (phi_inv) to create dense maps
    from scipy.interpolate import griddata
    map_x = griddata(vertices, phi_inv[:, 0], (grid_x, grid_y), method='linear').astype(np.float32)
    map_y = griddata(vertices, phi_inv[:, 1], (grid_x, grid_y), method='linear').astype(np.float32)
    
    # Fill in any boundary NaN coordinates from interpolation using nearest neighbor
    nan_mask = np.isnan(map_x) | np.isnan(map_y)
    if np.any(nan_mask):
        map_x_near = griddata(vertices, phi_inv[:, 0], (grid_x, grid_y), method='nearest')
        map_y_near = griddata(vertices, phi_inv[:, 1], (grid_x, grid_y), method='nearest')
        map_x[nan_mask] = map_x_near[nan_mask]
        map_y[nan_mask] = map_y_near[nan_mask]
    def finding_C_wiz_phase_corelation(img1, img2):
        # Force img2 to match the exact dimensions of img1 (512x512)
        if img1.shape != img2.shape:
            img2 = cv2.resize(img2, (img1.shape[1], img1.shape[0]), interpolation=cv2.INTER_LINEAR)
            
        # Now run your phase correlation safely
        r_map = phase_correlation(img1, img2)
        h, w = r_map.shape
        
        max_idx = np.argmax(r_map)
        peak_y, peak_x = np.unravel_index(max_idx, r_map.shape)
        
        dy = peak_y - (h // 2)
        dx = peak_x - (w // 2)
        
        return dx, dy

    # Warp the deformed image back using our calculated maps
    rectified_img = cv2.remap(deformed_img, map_x, map_y, cv2.INTER_LINEAR)

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    # Pass your template image as img1, and the cropped rectified image as img2
    original_img = cv2.imread("results/original_img.png", cv2.IMREAD_GRAYSCALE)
    original_img = original_img.astype(np.float32) / 255.0

    dx, dy = finding_C_wiz_phase_corelation(original_img, rectified_img)
    print(f"Translation Vector (+C) found -> dx: {dx}, dy: {dy}")

    translation_matrix = np.float32([[1, 0, dx], [0, 1, dy]])

    # 3. Warp the image to shift the pixels into perfect alignment
    aligned_rectified_img = cv2.warpAffine(
        rectified_img, 
        translation_matrix, 
        (original_img.shape[1], original_img.shape[0])
    )

    print(f"Image aligned perfectly using C -> Shifted by X: {dx}, Y: {dy}")

    def evaluate_cross_corelation(aligned_rect_img, template_img):
        # 1. Ensure both images are the same size
        if aligned_rect_img.shape != template_img.shape:
            aligned_rect_img = cv2.resize(aligned_rect_img, (template_img.shape[1], template_img.shape[0]))
            
        h, w = aligned_rect_img.shape
        cy, cx = h // 2, w // 2
        
        # 2. Extract a central 256x256 window to check the core alignment quality
        half_size = 128
        rect_patch = aligned_rect_img[cy - half_size : cy + half_size, cx - half_size : cx + half_size]
        template_patch = template_img[cy - half_size : cy + half_size, cx - half_size : cx + half_size]
        
        # Ensure standard types
        rect_patch = rect_patch.astype(np.float32)
        template_patch = template_patch.astype(np.float32)
        
        # 3. Calculate Cross-Correlation Matrix
        cc_matrix = cv2.matchTemplate(rect_patch, template_patch, cv2.TM_CCOEFF_NORMED)
        
        # 4. Extract peak correlation value
        _, max_ncc_score, _, _ = cv2.minMaxLoc(cc_matrix)
        
    
        print("\n" + "="*45)
        print("error calculation ")
        print("="*45)
        print(f" Peak Cross-Correlation Similarity Score : {max_ncc_score:.4f}")
        
        
        return max_ncc_score
    cc_score = evaluate_cross_corelation(aligned_rectified_img, original_img)


    axes[0].imshow(deformed_img, cmap='gray')
    axes[0].set_title("Deformed Image")
    axes[0].axis('off')
    
    axes[1].imshow(rectified_img, cmap='gray')
    axes[1].set_title("FEM Rectified Image")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig("results/fem_rectification_result.png")
    plt.show()

if __name__ == "__main__":
    rectification()

