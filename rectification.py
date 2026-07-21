import os
import heapq

import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import griddata

from FEM import estimate_inverse_deformation
from autocorelation import compute_autocorrelation


def detect_unlabeled_peaks(autocorr, min_dist=8, threshold_ratio=0.15, max_peaks=6):
    cy, cx = autocorr.shape[0] // 2, autocorr.shape[1] // 2

    kernel_size = max(1, int(min_dist))
    if kernel_size % 2 == 0:
        kernel_size += 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.float32)
    local_max = cv2.dilate(autocorr.astype(np.float32), kernel) == autocorr
    threshold = autocorr.max() * threshold_ratio
    peaks_mask = local_max & (autocorr > threshold)

    y, x = np.where(peaks_mask)
    if len(x) == 0:
        return np.empty((0, 2), dtype=np.float32)

    peak_scores = autocorr[y, x]
    order = np.argsort(peak_scores)[::-1][:max_peaks]
    coords = np.column_stack((x[order] - cx, y[order] - cy)).astype(np.float32)
    return coords

def order_peaks_circular(points):
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0:
        return points

    center = np.mean(points, axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    order = np.argsort(angles)
    ordered = points[order]

    start = np.lexsort((ordered[:, 1], ordered[:, 0]))[0]
    return np.roll(ordered, -start, axis=0)


def estimate_affine_from_ordered_peaks(reference_peaks, detected_peaks):
    reference_peaks = np.asarray(reference_peaks, dtype=np.float32)
    detected_peaks = np.asarray(detected_peaks, dtype=np.float32)

    if len(reference_peaks) < 3 or len(detected_peaks) < 3:
        return np.eye(2, dtype=np.float32)

    if len(detected_peaks) != len(reference_peaks):
        count = min(len(reference_peaks), len(detected_peaks))
        reference_peaks = reference_peaks[:count]
        detected_peaks = detected_peaks[:count]

    try:
        F, _, _, _ = np.linalg.lstsq(reference_peaks, detected_peaks, rcond=None)
    except np.linalg.LinAlgError:
        return np.eye(2, dtype=np.float32)

    F = np.asarray(F, dtype=np.float32)
    if F.shape != (2, 2):
        return np.eye(2, dtype=np.float32)

    try:
        return np.linalg.inv(F)
    except np.linalg.LinAlgError:
        return np.eye(2, dtype=np.float32)


def build_candidate_matrices(reference_peaks, detected_peaks):
    reference_ordered = order_peaks_circular(reference_peaks)
    detected_ordered = order_peaks_circular(detected_peaks)

    if len(reference_ordered) != 6 or len(detected_ordered) != 6:
        return [np.eye(2, dtype=np.float32) for _ in range(6)]

    candidates = []
    for shift in range(6):
        rotated = np.roll(detected_ordered, -shift, axis=0)
        candidates.append(estimate_affine_from_ordered_peaks(reference_ordered, rotated))
    return candidates


def candidate_matrix_cost(candidate_set_a, candidate_set_b):
    best_cost = float("inf")
    best_pair = (0, 0)

    for i, matrix_a in enumerate(candidate_set_a):
        for j, matrix_b in enumerate(candidate_set_b):
            cost = np.linalg.norm(matrix_a - matrix_b, ord="fro")
            if cost < best_cost:
                best_cost = cost
                best_pair = (i, j)

    return best_cost, best_pair


def build_triangle_adjacency(triangles):
    edge_to_triangle = {}
    adjacency = [[] for _ in range(len(triangles))]

    for triangle_index, triangle in enumerate(triangles):
        edges = [
            tuple(sorted((triangle[0], triangle[1]))),
            tuple(sorted((triangle[1], triangle[2]))),
            tuple(sorted((triangle[2], triangle[0]))),
        ]

        for edge in edges:
            other_triangle = edge_to_triangle.get(edge)
            if other_triangle is None:
                edge_to_triangle[edge] = triangle_index
                continue
            adjacency[triangle_index].append(other_triangle)
            adjacency[other_triangle].append(triangle_index)

    return adjacency


def propagate_candidate_matrices(candidate_sets, adjacency):
    triangle_count = len(candidate_sets)
    selected_indices = np.full(triangle_count, -1, dtype=np.int32)
    selected_matrices = [None] * triangle_count
    visited = np.zeros(triangle_count, dtype=bool)
    heap = []

    def choose_seed_candidate(candidate_set):
        identity = np.eye(2, dtype=np.float32)
        errors = [np.linalg.norm(candidate - identity, ord="fro") for candidate in candidate_set]
        return int(np.argmin(errors))

    def push_frontier_edges(triangle_index):
        for neighbor_index in adjacency[triangle_index]:
            if visited[neighbor_index]:
                continue
            edge_cost, pair = candidate_matrix_cost(candidate_sets[triangle_index], candidate_sets[neighbor_index])
            heapq.heappush(heap, (edge_cost, triangle_index, neighbor_index, pair[0], pair[1]))

    seed_index = 0
    seed_candidate = choose_seed_candidate(candidate_sets[seed_index])
    selected_indices[seed_index] = seed_candidate
    selected_matrices[seed_index] = candidate_sets[seed_index][seed_candidate]
    visited[seed_index] = True
    push_frontier_edges(seed_index)

    while heap and not np.all(visited):
        _, parent_index, child_index, _, child_candidate_from_cost = heapq.heappop(heap)
        if visited[child_index]:
            continue

        parent_matrix = selected_matrices[parent_index]
        if parent_matrix is None:
            continue

        candidate_errors = [np.linalg.norm(candidate - parent_matrix, ord="fro") for candidate in candidate_sets[child_index]]
        selected_candidate = int(np.argmin(candidate_errors))
        if 0 <= child_candidate_from_cost < len(candidate_sets[child_index]):
            greedy_error = candidate_errors[selected_candidate]
            cost_error = candidate_errors[child_candidate_from_cost]
            if cost_error <= greedy_error:
                selected_candidate = child_candidate_from_cost

        selected_indices[child_index] = selected_candidate
        selected_matrices[child_index] = candidate_sets[child_index][selected_candidate]
        visited[child_index] = True
        push_frontier_edges(child_index)

    for triangle_index in range(triangle_count):
        if selected_matrices[triangle_index] is None:
            selected_indices[triangle_index] = 0
            selected_matrices[triangle_index] = candidate_sets[triangle_index][0]

    return np.asarray(selected_matrices, dtype=np.float32)


def build_regular_grid_triangles(grid_res):
    triangles = []
    for row in range(grid_res - 1):
        for col in range(grid_res - 1):
            top_left = row * grid_res + col
            top_right = top_left + 1
            bottom_left = (row + 1) * grid_res + col
            bottom_right = bottom_left + 1
            triangles.append([top_left, top_right, bottom_left])
            triangles.append([top_right, bottom_right, bottom_left])
    return np.asarray(triangles, dtype=np.int32)


def dense_map_from_grid_vertices(vertices, phi_inv, image_size, grid_res):
    x_grid = phi_inv[:, 0].reshape(grid_res, grid_res).astype(np.float32)
    y_grid = phi_inv[:, 1].reshape(grid_res, grid_res).astype(np.float32)
    dense_x = cv2.resize(x_grid, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    dense_y = cv2.resize(y_grid, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    return dense_x.astype(np.float32), dense_y.astype(np.float32)


def warp_triangle(src_img, dst_img, src_tri, dst_tri):
    src_tri = np.asarray(src_tri, dtype=np.float32)
    dst_tri = np.asarray(dst_tri, dtype=np.float32)

    src_rect = cv2.boundingRect(src_tri)
    dst_rect = cv2.boundingRect(dst_tri)

    if src_rect[2] <= 0 or src_rect[3] <= 0 or dst_rect[2] <= 0 or dst_rect[3] <= 0:
        return

    src_tri_rect = []
    dst_tri_rect = []

    for i in range(3):
        src_tri_rect.append((src_tri[i][0] - src_rect[0], src_tri[i][1] - src_rect[1]))
        dst_tri_rect.append((dst_tri[i][0] - dst_rect[0], dst_tri[i][1] - dst_rect[1]))

    src_patch = src_img[src_rect[1]:src_rect[1] + src_rect[3], src_rect[0]:src_rect[0] + src_rect[2]]
    if src_patch.size == 0:
        return

    warp_mat = cv2.getAffineTransform(np.float32(src_tri_rect), np.float32(dst_tri_rect))
    warped_patch = cv2.warpAffine(
        src_patch,
        warp_mat,
        (dst_rect[2], dst_rect[3]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )

    x0 = max(dst_rect[0], 0)
    y0 = max(dst_rect[1], 0)
    x1 = min(dst_rect[0] + dst_rect[2], dst_img.shape[1])
    y1 = min(dst_rect[1] + dst_rect[3], dst_img.shape[0])

    if x0 >= x1 or y0 >= y1:
        return

    mask = np.zeros((dst_rect[3], dst_rect[2]), dtype=np.float32)
    dst_tri_int = np.array(
        [
            (int(dst_tri[i][0] - dst_rect[0]), int(dst_tri[i][1] - dst_rect[1]))
            for i in range(3)
        ],
        dtype=np.int32,
    )
    cv2.fillConvexPoly(mask, dst_tri_int, 1.0, 16, 0)

    mask = mask[(y0 - dst_rect[1]) : (y1 - dst_rect[1]), (x0 - dst_rect[0]) : (x1 - dst_rect[0])]
    warped_patch = warped_patch[(y0 - dst_rect[1]) : (y1 - dst_rect[1]), (x0 - dst_rect[0]) : (x1 - dst_rect[0])]

    if mask.size == 0 or warped_patch.size == 0:
        return

    dst_region = dst_img[y0:y1, x0:x1]
    if dst_region.shape != mask.shape:
        return

    dst_region *= (1.0 - mask)
    dst_region += warped_patch * mask
    dst_img[y0:y1, x0:x1] = dst_region

# --- 5. Robust Non-Linear Spatial Mapping ---
def rectify_robust(deformed_img, vertices, phi_inv, image_size):
    # Target grid points (0 to 511)
    grid_y, grid_x = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    
    # Map phi_inv (source positions) onto the target grid points via bivariate cubic interpolation
    dense_x = griddata(vertices, phi_inv[:, 0], (grid_x, grid_y), method='cubic')
    dense_y = griddata(vertices, phi_inv[:, 1], (grid_x, grid_y), method='cubic')
    
    # Fill any edge NaN values (outside mesh convex hull) with nearest neighbor
    nan_mask = np.isnan(dense_x) | np.isnan(dense_y)
    if np.any(nan_mask):
        dense_x_near = griddata(vertices, phi_inv[:, 0], (grid_x, grid_y), method='nearest')
        dense_y_near = griddata(vertices, phi_inv[:, 1], (grid_x, grid_y), method='nearest')
        dense_x[nan_mask] = dense_x_near[nan_mask]
        dense_y[nan_mask] = dense_y_near[nan_mask]

    # Perform backward remapping
    rectified_img = cv2.remap(
        deformed_img,
        dense_x.astype(np.float32),
        dense_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101
    )
    return rectified_img

def rectification():
    image_size = 512
    patch_size = 96
    
    if not os.path.exists("results/deformed_texture.png"):
        print("Error: deformed_texture.png missing. Run the deformation script first!")
        return
        
    deformed_img = cv2.imread("results/deformed_texture.png", cv2.IMREAD_GRAYSCALE)
    deformed_img = deformed_img.astype(np.float32) / 255.0

    # Define as (x, y) explicitly
    u = (16, 8)  
    v = (-8, 16)

    ref_peaks = [
        [u[0], u[1]],
        [-u[0], -u[1]],
        [v[0], v[1]],
        [-v[0], -v[1]],
        [u[0] - v[0], u[1] - v[1]],
        [-u[0] + v[0], -u[1] + v[1]]
    ]
    
    # creating the mesh
    grid_res = 32
    pad = patch_size // 2
    x_coords = np.linspace(0, image_size - 1, grid_res)
    y_coords = np.linspace(0, image_size - 1, grid_res)
    X, Y = np.meshgrid(x_coords, y_coords)
    vertices = np.column_stack((X.ravel(), Y.ravel()))

    triangles = build_regular_grid_triangles(grid_res)

    candidate_sets = []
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
        detected_peaks = detect_unlabeled_peaks(ac_map)

        # Build the six cyclic candidate matrices for this triangle.
        candidate_sets.append(build_candidate_matrices(ref_peaks, detected_peaks))

    adjacency = build_triangle_adjacency(triangles)
    B_eval = propagate_candidate_matrices(candidate_sets, adjacency)

    # This solves the global Poisson system K * phi_inv = b
    phi_inv = estimate_inverse_deformation(vertices, triangles, B_eval)

    # Shift the integrated field before rectification so the texture is centered
    # on the output grid instead of being clipped by the original frame.
    vertices_center = np.mean(vertices, axis=0)
    phi_inv_center = np.mean(phi_inv, axis=0)
    phi_inv[:, 0] += (vertices_center[0] - phi_inv_center[0])
    phi_inv[:, 1] += (vertices_center[1] - phi_inv_center[1])

    # Rectify on an expanded canvas sized to the inverse deformation extent.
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

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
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

