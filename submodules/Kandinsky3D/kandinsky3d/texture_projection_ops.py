"""Small image operations shared by the standalone texture projection code.

"""

from __future__ import annotations

import cv2
import numpy as np
import torch


def _row_median_and_mad(samples: np.ndarray, noise_floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute robust row statistics without reducing all-NaN rows."""
    valid = np.isfinite(samples)
    has_samples = valid.any(axis=1)
    median = np.zeros(samples.shape[0], dtype=np.float64)
    mad_scale = np.full(samples.shape[0], float(noise_floor), dtype=np.float64)
    if has_samples.any():
        rows = samples[has_samples]
        row_medians = np.nanmedian(rows, axis=1)
        deviations = np.where(np.isfinite(rows), np.abs(rows - row_medians[:, None]), np.nan)
        row_mad = np.nanmedian(deviations, axis=1) * 1.4826
        median[has_samples] = row_medians
        mad_scale[has_samples] = np.maximum(row_mad, noise_floor)
    return median, mad_scale


def filter_cosine_confidence(cosine, bake_angle_thres):
    """Apply the angular confidence threshold and zero rejected cosine values."""
    cosine = torch.nan_to_num(cosine, nan=0.0, posinf=0.0, neginf=0.0)
    cosine_threshold = float(np.cos(bake_angle_thres / 180 * np.pi))
    return torch.where(
        cosine >= cosine_threshold,
        cosine,
        torch.zeros_like(cosine),
    )


def render_sketch_from_depth(depth_image):
    """Convert a normalized depth image to the Canny edge mask used in D."""
    depth_u8 = (depth_image.cpu().numpy() * 255).astype(np.uint8)
    depth_u8 = cv2.normalize(
        depth_u8, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U
    )
    edges = cv2.Canny(depth_u8, 5, 25)
    return torch.from_numpy(edges).to(depth_image.device).float().div(255.0)[..., None]


def _depth_edge_masks(depth):
    """Build foreground, safe-interior and dilated depth-edge masks."""
    foreground = depth != 0
    safe_interior = cv2.erode(
        foreground.astype(np.uint8), np.ones((9, 9), np.uint8)
    ) > 0

    minimum, maximum = depth.min(), depth.max()
    depth_range = max(float(maximum - minimum), 1e-8)
    scaled_depth = ((depth - minimum) / depth_range * 255).astype(np.uint8)
    edges = cv2.Canny(scaled_depth, 5, 25) > 0
    wide_rejection = cv2.dilate(edges.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    narrow_rejection = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    return foreground, safe_interior, edges, wide_rejection, narrow_rejection


def _python_round_array(values):
    """Vector equivalent of Python's ties-to-even ``round`` for finite values."""
    return np.rint(values).astype(np.int64)


def asymmetric_depth_edge_mask(
    depth,
    separation_sigma=4.0,
    coherence_sigma=3.0,
    edge_membership_fraction=0.25,
):
    """Identify the near side of strong depth edges for narrower rejection.

    Most edge pixels use the usual wide rejection band. For a verified depth
    discontinuity, the near surface keeps a one-pixel band while the far side
    remains rejected over the wider radius, reducing projection loss along
    strong depth boundaries.
    """
    depth = np.asarray(depth, np.float32)
    foreground, safe_interior, edges, wide_rejection, narrow_rejection = (
        _depth_edge_masks(depth)
    )
    candidate_near_side = safe_interior & wide_rejection & ~narrow_rejection
    foreground_depth = depth[foreground]
    if not foreground_depth.size:
        return np.zeros(depth.shape, dtype=bool)

    depth_span = float(foreground_depth.max() - foreground_depth.min())
    noise_floor = max(depth_span * 1e-6, np.finfo(np.float32).eps)
    gradient_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    rows, columns = np.nonzero(edges & safe_interior)
    if not len(rows):
        return np.zeros(depth.shape, dtype=bool)

    gradient_length = np.hypot(gradient_x[rows, columns], gradient_y[rows, columns])
    valid_gradient = gradient_length > noise_floor
    normal_x = np.divide(
        gradient_x[rows, columns], gradient_length,
        out=np.zeros(len(rows), np.float32), where=valid_gradient,
    )
    normal_y = np.divide(
        gradient_y[rows, columns], gradient_length,
        out=np.zeros(len(rows), np.float32), where=valid_gradient,
    )

    # Sample two small bands on both sides of each edge to estimate its depth
    # layers robustly. Median absolute deviation supplies a local noise scale.
    distances = np.array([2.0, 2.0, 2.0, 3.0, 3.0, 3.0])
    tangential_offsets = np.array([-1.0, 0.0, 1.0, -1.0, 0.0, 1.0])
    side_medians = []
    side_scales = []
    verified = valid_gradient.copy()

    for sign in (-1.0, 1.0):
        sample_rows = _python_round_array(
            rows[:, None]
            + sign * distances * normal_y[:, None]
            + tangential_offsets * normal_x[:, None]
        )
        sample_columns = _python_round_array(
            columns[:, None]
            + sign * distances * normal_x[:, None]
            - tangential_offsets * normal_y[:, None]
        )
        inside_image = (
            (sample_rows >= 0)
            & (sample_rows < depth.shape[0])
            & (sample_columns >= 0)
            & (sample_columns < depth.shape[1])
        )
        valid_samples = inside_image.copy()
        valid_samples[inside_image] = foreground[
            sample_rows[inside_image], sample_columns[inside_image]
        ]
        verified &= valid_samples.sum(axis=1) >= 4

        safe_rows = np.clip(sample_rows, 0, depth.shape[0] - 1)
        safe_columns = np.clip(sample_columns, 0, depth.shape[1] - 1)
        samples = np.where(valid_samples, depth[safe_rows, safe_columns], np.nan)
        median, mad_scale = _row_median_and_mad(samples, noise_floor)
        side_medians.append(median)
        side_scales.append(mad_scale)

    median_a, median_b = side_medians
    scale_a, scale_b = side_scales
    separation = np.abs(median_a - median_b)
    edge_depth = depth[rows, columns]
    verified &= separation >= separation_sigma * np.sqrt(scale_a ** 2 + scale_b ** 2)
    distance_to_layer = np.minimum(
        np.abs(edge_depth - median_a), np.abs(edge_depth - median_b)
    )
    verified &= distance_to_layer <= edge_membership_fraction * separation

    verified_edges = np.zeros(depth.shape, bool)
    verified_edges[rows[verified], columns[verified]] = True
    if not verified_edges.any():
        return verified_edges

    # Label every pixel by its nearest verified edge, then apply that edge's
    # near/far depth estimates and local scale to candidate pixels.
    near_is_a = median_a > median_b
    near_depth = np.where(near_is_a, median_a, median_b)
    far_depth = np.where(near_is_a, median_b, median_a)
    near_scale = np.where(near_is_a, scale_a, scale_b)
    near_depth_map = np.zeros(depth.shape, np.float32)
    far_depth_map = np.zeros_like(near_depth_map)
    near_scale_map = np.zeros_like(near_depth_map)
    near_depth_map[rows[verified], columns[verified]] = near_depth[verified]
    far_depth_map[rows[verified], columns[verified]] = far_depth[verified]
    near_scale_map[rows[verified], columns[verified]] = near_scale[verified]

    _, nearest_edge_labels = cv2.distanceTransformWithLabels(
        (~verified_edges).astype(np.uint8),
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    verified_rows, verified_columns = np.nonzero(verified_edges)
    label_count = len(verified_rows) + 1
    label_near_depth = np.zeros(label_count, np.float32)
    label_far_depth = np.zeros_like(label_near_depth)
    label_near_scale = np.zeros_like(label_near_depth)
    label_near_depth[1:] = near_depth_map[verified_rows, verified_columns]
    label_far_depth[1:] = far_depth_map[verified_rows, verified_columns]
    label_near_scale[1:] = near_scale_map[verified_rows, verified_columns]

    nearest_near = label_near_depth[nearest_edge_labels]
    nearest_far = label_far_depth[nearest_edge_labels]
    nearest_scale = label_near_scale[nearest_edge_labels]
    return (
        candidate_near_side
        & (nearest_edge_labels > 0)
        & (depth > 0.5 * (nearest_near + nearest_far))
        & (np.abs(depth - nearest_near) <= coherence_sigma * np.maximum(nearest_scale, noise_floor))
    )


def custom_adjustable(values, exponent):
    """Shape confidence smoothly with ``x**n / (x**n + (1-x)**n)``."""
    return values ** exponent / (
        values ** exponent + (1.0 - values) ** exponent
    )


def uv_inpaint_opencv(texture, mask):
    """Fill unobserved UV texels with OpenCV Navier-Stokes inpainting."""
    texture_u8 = (texture * 255).astype(np.uint8)
    inpaint_mask = 255 - mask
    return cv2.inpaint(texture_u8, inpaint_mask, 3, cv2.INPAINT_NS)
