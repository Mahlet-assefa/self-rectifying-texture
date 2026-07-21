import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from FEM import estimate_inverse_deformation
from autocorelation import compute_autocorrelation
from rectification import (
    build_candidate_matrices,
    build_regular_grid_triangles,
    build_triangle_adjacency,
    detect_unlabeled_peaks,
    propagate_candidate_matrices,
)


def load_base_texture(path="results/original_img.png"):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing {path}. Generate the base texture first by running original_image.py."
        )

    image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read {path}.")

    return image.astype(np.float32) / 255.0


def warp_to_cylinder(image, radius_px, camera_distance_px=None):
    height, width = image.shape
    if camera_distance_px is None:
        camera_distance_px = radius_px * 3.0

    center_y = (height - 1) / 2.0
    center_x = (width - 1) / 2.0

    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    x_norm = (grid_x - center_x) / (width / 2.0)

    # Keep the synthetic cylinder visible inside the source image bounds.
    max_angle = min(np.deg2rad(70.0), 0.95 * ((width / 2.0 - 2.0) / radius_px))
    theta = x_norm * max_angle

    depth = camera_distance_px - radius_px * np.cos(theta)
    src_x = center_x + radius_px * theta
    src_y = center_y + (grid_y - center_y) * depth / camera_distance_px

    warped = cv2.remap(
        image,
        src_x.astype(np.float32),
        src_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped


def save_image(path, image):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cv2.imwrite(path, (np.clip(image, 0.0, 1.0) * 255.0).astype(np.uint8))


def draw_textured_cylinder(ax, texture, radius_px, length_px=None, n_theta=240, n_z=120):
    height, width = texture.shape
    if length_px is None:
        length_px = float(height)

    # Build a visible cylinder surface and map the 2D texture onto it.
    theta = np.linspace(-np.pi * 0.75, np.pi * 0.75, n_theta)
    z = np.linspace(-length_px / 2.0, length_px / 2.0, n_z)
    theta_grid, z_grid = np.meshgrid(theta, z)

    x = radius_px * np.sin(theta_grid)
    y = z_grid
    z_coord = radius_px * np.cos(theta_grid)

    texture_resized = cv2.resize(
        texture.astype(np.float32),
        (n_theta, n_z),
        interpolation=cv2.INTER_LINEAR,
    )
    facecolors = cm.gray(np.clip(texture_resized, 0.0, 1.0))

    ax.plot_surface(
        x,
        y,
        z_coord,
        facecolors=facecolors,
        rstride=1,
        cstride=1,
        linewidth=0,
        antialiased=False,
        shade=False,
    )
    ax.set_box_aspect((1.0, length_px / max(radius_px, 1.0), 1.0))
    ax.set_axis_off()
    ax.view_init(elev=18, azim=-55)


def rectification_from_image(deformed_img):
    image_size = deformed_img.shape[0]
    patch_size = 96
    u = (16, 8)
    v = (-8, 16)

    ref_peaks = [
        [u[0], u[1]],
        [-u[0], -u[1]],
        [v[0], v[1]],
        [-v[0], -v[1]],
        [u[0] - v[0], u[1] - v[1]],
        [-u[0] + v[0], -u[1] + v[1]],
    ]

    grid_res = 32
    x_coords = np.linspace(0, image_size - 1, grid_res)
    y_coords = np.linspace(0, image_size - 1, grid_res)
    X, Y = np.meshgrid(x_coords, y_coords)
    vertices = np.column_stack((X.ravel(), Y.ravel()))

    triangles = build_regular_grid_triangles(grid_res)
    candidate_sets = []

    for element in triangles:
        centroid = np.mean(vertices[element], axis=0)
        cx, cy = int(centroid[0]), int(centroid[1])

        half = patch_size // 2
        y_start = max(0, min(deformed_img.shape[0] - patch_size, cy - half))
        y_end = y_start + patch_size
        x_start = max(0, min(deformed_img.shape[1] - patch_size, cx - half))
        x_end = x_start + patch_size
        patch = deformed_img[y_start:y_end, x_start:x_end]

        ac_map = compute_autocorrelation(patch)
        detected_peaks = detect_unlabeled_peaks(ac_map)
        candidate_sets.append(build_candidate_matrices(ref_peaks, detected_peaks))

    adjacency = build_triangle_adjacency(triangles)
    B_eval = propagate_candidate_matrices(candidate_sets, adjacency)
    phi_inv = estimate_inverse_deformation(vertices, triangles, B_eval)

    vertices_center = np.mean(vertices, axis=0)
    phi_inv_center = np.mean(phi_inv, axis=0)
    phi_inv[:, 0] += (vertices_center[0] - phi_inv_center[0])
    phi_inv[:, 1] += (vertices_center[1] - phi_inv_center[1])

    min_x, min_y = np.min(phi_inv, axis=0)
    max_x, max_y = np.max(phi_inv, axis=0)
    pad_margin = 20
    out_w = int(np.ceil(max_x - min_x)) + 2 * pad_margin
    out_h = int(np.ceil(max_y - min_y)) + 2 * pad_margin
    grid_y, grid_x = np.mgrid[0:out_h, 0:out_w].astype(np.float32)
    src_x_grid = grid_x + (min_x - pad_margin)
    src_y_grid = grid_y + (min_y - pad_margin)

    rectified_img = cv2.remap(
        deformed_img,
        src_x_grid.astype(np.float32),
        src_y_grid.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return rectified_img


def run_case(base_texture, label, radius_px, output_prefix):
    warped = warp_to_cylinder(base_texture, radius_px=radius_px)
    warped_path = f"results/{output_prefix}_warped.png"
    rectified_path = f"results/{output_prefix}_rectified.png"

    save_image(warped_path, warped)
    rectified = rectification_from_image(warped)
    save_image(rectified_path, rectified)

    return {
        "label": label,
        "radius_px": radius_px,
        "warped": warped,
        "rectified": rectified,
        "warped_path": warped_path,
        "rectified_path": rectified_path,
    }


def main():
    base_texture = load_base_texture()

    cases = [
        run_case(base_texture, "Large radius cylinder", radius_px=900.0, output_prefix="cylinder_large"),
        run_case(base_texture, "Small radius cylinder", radius_px=260.0, output_prefix="cylinder_small"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for row, case in enumerate(cases):
        axes[row, 0].imshow(base_texture, cmap="gray", vmin=0, vmax=1)
        axes[row, 0].set_title("Original texture")
        axes[row, 0].axis("off")

        axes[row, 1].imshow(case["warped"], cmap="gray", vmin=0, vmax=1)
        axes[row, 1].set_title(f"{case['label']}\nR = {case['radius_px']:.0f}")
        axes[row, 1].axis("off")

        axes[row, 2].imshow(case["rectified"], cmap="gray", vmin=0, vmax=1)
        axes[row, 2].set_title("Rectified result")
        axes[row, 2].axis("off")

    fig.suptitle("Cylinder Rectification Comparison", fontsize=16)
    plt.tight_layout()
    plt.savefig("results/cylinder_rectification_comparison.png", dpi=200)
    plt.show()

    fig = plt.figure(figsize=(14, 6))
    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    draw_textured_cylinder(ax_left, cases[0]["warped"], radius_px=cases[0]["radius_px"])
    ax_left.set_title("Large radius cylinder")

    ax_right = fig.add_subplot(1, 2, 2, projection="3d")
    draw_textured_cylinder(ax_right, cases[1]["warped"], radius_px=cases[1]["radius_px"])
    ax_right.set_title("Small radius cylinder")

    fig.suptitle("Actual Cylinder Visualization", fontsize=16)
    plt.tight_layout()
    plt.savefig("results/cylinder_3d_visualization.png", dpi=200)
    plt.show()


if __name__ == "__main__":
    main()