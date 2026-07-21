import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# we computed the autocorellation to get the 6 points on both the deformed and original image.
def compute_autocorrelation(patch):
    h, w = patch.shape
    window = np.outer(np.hanning(h), np.hanning(w))
    patch_w = (patch - np.mean(patch)) * window
    F = np.fft.fft2(patch_w)
    power_spectrum = np.abs(F) ** 2
    return np.fft.fftshift(np.fft.ifft2(power_spectrum).real)

def extract_peaks(autocorr, ref_peaks, min_dist=8):
    cy, cx = autocorr.shape[0] // 2, autocorr.shape[1] // 2

    kernel_size = max(1, int(min_dist))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    local_max = cv2.dilate(autocorr.astype(np.float32), kernel) == autocorr
    threshold = autocorr.max() * 0.15
    peaks_mask = local_max & (autocorr > threshold)
    
    y, x = np.where(peaks_mask)
    
    detected_coords = np.column_stack((x - cx, y - cy))
    
    matched_peaks = []
    for rx, ry in ref_peaks:
        distances = np.linalg.norm(detected_coords - np.array([rx, ry]), axis=1)
        best_match_idx = np.argmin(distances)
        matched_peaks.append(detected_coords[best_match_idx])
        
    return np.array(matched_peaks)

if __name__ == "__main__":
    if not os.path.exists("results/original_img.png") or not os.path.exists("results/deformed_texture.png"):
        print("Error: One or both result images not found!")
    else:
        u = (8, 16)
        v = (16, -8)

        base_texture = cv2.imread("results/original_img.png", cv2.IMREAD_GRAYSCALE)
        base_texture = base_texture.astype(np.float32) / 255.0

        shifted_u = np.roll(base_texture, u, axis=(0, 1))
        shifted_v = np.roll(base_texture, v, axis=(0, 1))
        original_superimposed = (base_texture + shifted_u + shifted_v) / 3.0
        
        ac_original = compute_autocorrelation(original_superimposed)
        
        cy, cx = ac_original.shape[0] // 2, ac_original.shape[1] // 2
        
        original_peaks = [
            [ u[1],  u[0]],  # +u peak (x, y)
            [-u[1], -u[0]],  # -u peak (x, y)
            [ v[1],  v[0]],  # +v peak (x, y)
            [-v[1], -v[0]],  # -v peak (x, y)
            [ u[1] - v[1],  u[0] - v[0]],  # +(u-v) peak (x, y)
            [-u[1] + v[1], -u[0] + v[0]]   # -(u-v) peak (x, y)
        ]
        
        print("Reference Peak Coordinates (P matrix columns):")
        for i, peak in enumerate(original_peaks, 1):
            print(f"Peak {i}: x = {peak[0]}, y = {peak[1]}")
        
        fig, ax = plt.subplots(1, 2, figsize=(12, 6))
        
        cy, cx = ac_original.shape[0] // 2, ac_original.shape[1] // 2
        crop = 70
        ac_crop = ac_original[cy - crop : cy + crop, cx - crop : cx + crop]
        
        ax[0].imshow(ac_crop, cmap='magma', extent=[-crop, crop, crop, -crop])
        ax[0].set_title("Autocorrelation of original")
        ax[0].axis('on')

        deformed_img = cv2.imread("results/deformed_texture.png", cv2.IMREAD_GRAYSCALE)
        deformed_img = deformed_img.astype(np.float32) / 255.0
        
        ac_super = compute_autocorrelation(deformed_img)
        
        cy, cx = ac_super.shape[0] // 2, ac_super.shape[1] // 2
        crop = 70
        ac_crop = ac_super[cy - crop : cy + crop, cx - crop : cx + crop]
        
        ax[1].imshow(ac_crop, cmap='magma', extent=[-crop, crop, crop, -crop])
        ax[1].set_title("Autocorrelation of deformed")
        ax[1].axis('on')
        
        plt.tight_layout()
        plt.savefig("results/autocorrelation_test_result.png")
        plt.show()