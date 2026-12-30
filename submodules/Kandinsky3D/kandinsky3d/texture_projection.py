"""Reusable DEF texture projection backend.

Implements UV-centric inverse projection, RGB-only conflict ownership, and
texture completion for the six-view texture pipeline.
"""
from __future__ import annotations

import heapq
import math
import time
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .texture_projection_ops import (
    asymmetric_depth_edge_mask, custom_adjustable, filter_cosine_confidence,
    render_sketch_from_depth, uv_inpaint_opencv,
)


THRESHOLDS = (55.0, 55.0, 55.0, 55.0, 95.0, 95.0)

def blender_normalized_geometry(mesh):
    """Match Blender's axis mapping and unit-bounds mesh normalization."""
    vertices = np.asarray(mesh.vertices, np.float64)[:, (0, 2, 1)].copy()
    vertices[:, 1] *= -1
    bounds = np.stack((vertices.min(0), vertices.max(0)))
    scale = 1.0 / max(float((bounds[1] - bounds[0]).max()), 1e-12)
    vertices = vertices * scale
    vertices += -(vertices.min(0) + vertices.max(0)) * .5
    normals = np.asarray(mesh.vertex_normals, np.float64)[:, (0, 2, 1)].copy()
    normals[:, 1] *= -1
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    return vertices.astype(np.float32), normals.astype(np.float32), {
        "normalization_scale": scale,
        "normalized_bounds": np.stack((vertices.min(0), vertices.max(0))).tolist(),
    }


def rasterize_uv_surface(mesh, vertices, normals, size):
    """Rasterize UV triangles at texel centres and retain interpolation data.

    The face ID and barycentric coordinates let later stages transfer geometry
    attributes to UV texels without repeatedly searching the mesh.
    """
    uv, faces = np.asarray(mesh.visual.uv, np.float64), np.asarray(mesh.faces, np.int64)
    triangles = uv[faces].copy()
    # Convert UVs to image coordinates. The half-pixel offset places samples at
    # texel centres; image rows run in the opposite direction from UV V.
    triangles[..., 0] = triangles[..., 0] * size - 0.5
    triangles[..., 1] = (1.0 - triangles[..., 1]) * size - 0.5
    face_id = np.full((size, size), -1, np.int32)
    barycentric = np.zeros((size, size, 3), np.float32)
    degenerate = 0
    for face_index, triangle in enumerate(triangles):
        (x0, y0), (x1, y1), (x2, y2) = triangle
        denominator = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denominator) < 1e-12:
            degenerate += 1
            continue

        x_min = max(0, math.ceil(min(x0, x1, x2)))
        x_max = min(size - 1, math.floor(max(x0, x1, x2)))
        y_min = max(0, math.ceil(min(y0, y1, y2)))
        y_max = min(size - 1, math.floor(max(y0, y1, y2)))
        if x_min > x_max or y_min > y_max:
            continue

        yy, xx = np.mgrid[y_min:y_max + 1, x_min:x_max + 1]
        weight_0 = ((y1 - y2) * (xx - x2) + (x2 - x1) * (yy - y2)) / denominator
        weight_1 = ((y2 - y0) * (xx - x2) + (x0 - x2) * (yy - y2)) / denominator
        weight_2 = 1.0 - weight_0 - weight_1
        inside = (weight_0 >= -1e-7) & (weight_1 >= -1e-7) & (weight_2 >= -1e-7)

        local_face_ids = face_id[y_min:y_max + 1, x_min:x_max + 1]
        assign = inside & (local_face_ids < 0)
        local_y, local_x = np.nonzero(assign)
        local_face_ids[local_y, local_x] = face_index
        barycentric[y_min:y_max + 1, x_min:x_max + 1][local_y, local_x] = np.stack(
            (weight_0[local_y, local_x], weight_1[local_y, local_x],
             weight_2[local_y, local_x]),
            axis=-1,
        )

    valid = face_id >= 0
    position = np.zeros((size, size, 3), np.float32)
    normal = np.zeros_like(position)
    flat_texels = np.flatnonzero(valid)
    for begin in range(0, len(flat_texels), 1_000_000):
        texel_ids = flat_texels[begin:begin + 1_000_000]
        face_indices = face_id.reshape(-1)[texel_ids]
        weights = barycentric.reshape(-1, 3)[texel_ids]
        face_vertices = faces[face_indices]
        position.reshape(-1, 3)[texel_ids] = (
            vertices[face_vertices] * weights[..., None]
        ).sum(axis=1)
        interpolated_normal = (normals[face_vertices] * weights[..., None]).sum(axis=1)
        interpolated_normal /= np.maximum(
            np.linalg.norm(interpolated_normal, axis=1, keepdims=True), 1e-12
        )
        normal.reshape(-1, 3)[texel_ids] = interpolated_normal

    surface = {
        "valid": valid,
        "face_id": face_id,
        "barycentric": barycentric,
        "position": position,
        "normal": normal,
    }
    stats = {
        "covered_texels": int(valid.sum()),
        "occupancy_fraction": float(valid.mean()),
        "degenerate_uv_triangles": degenerate,
    }
    return surface, stats


def camera_calibration(rendered):
    position = np.asarray(rendered["position"], np.float32)
    valid = np.linalg.norm(position, axis=-1) > 1e-6
    if not valid.any():
        raise RuntimeError("conditioning position pass has zero valid pixels")

    local_differences = []
    for axis in (0, 1):
        first = np.take(position, range(position.shape[axis] - 1), axis=axis)
        second = np.take(position, range(1, position.shape[axis]), axis=axis)
        first_valid = np.take(valid, range(valid.shape[axis] - 1), axis=axis)
        second_valid = np.take(valid, range(1, valid.shape[axis]), axis=axis)
        distance = np.linalg.norm(first - second, axis=-1)
        local_differences.append(distance[(first_valid & second_valid) & (distance < 0.05)])

    spacing = np.concatenate(local_differences) if local_differences else np.zeros(0, np.float32)
    tolerance = max(0.002, float(np.percentile(spacing, 95)) * 2.0) if len(spacing) else 0.002
    return {"visibility_position_tolerance": tolerance}


def _camera_confidence(depth, cosine, threshold, device):
    depth_tensor = torch.as_tensor(depth, device=device, dtype=torch.float32)
    cosine_tensor = torch.as_tensor(cosine, device=device, dtype=torch.float32)[..., None]

    # Expand visibility around silhouettes before applying cosine confidence,
    # keeping rasterized boundary texels eligible for projection.
    visible = (depth_tensor[..., None] != 0).float().permute(2, 0, 1)[None]
    wide_kernel = torch.ones((1, 1, 9, 9), device=device)
    visible = 1.0 - (F.conv2d(1.0 - visible, wide_kernel, padding=4) > 0).float()
    visible = visible[0].permute(1, 2, 0)

    sketch = render_sketch_from_depth(depth_tensor)[..., 0][None, None]
    edge_mask = F.conv2d(sketch, wide_kernel, padding=4) > 0
    reduced_edge_mask = F.conv2d(
        sketch, torch.ones((1, 1, 3, 3), device=device), padding=1
    ) > 0
    asymmetric_edges = torch.as_tensor(
        asymmetric_depth_edge_mask(depth), device=device, dtype=torch.bool
    )
    rejected = torch.where(asymmetric_edges[None, None], reduced_edge_mask, edge_mask)
    rejected = rejected[0].permute(1, 2, 0)

    confidence = filter_cosine_confidence(cosine_tensor, threshold)
    confidence[visible == 0] = 0
    confidence[rejected] = 0
    return confidence


def _merge(textures, confidence):
    """Blend views using fourth-power confidence and skip redundant views."""
    trust = torch.zeros_like(confidence[0])
    merged = torch.zeros_like(textures[0])
    skipped = []

    for index, (texture, conf) in enumerate(zip(textures, confidence)):
        weighted = conf ** 4
        present = weighted > 0
        already_covered = present & (trust > 0)
        if present.any() and already_covered.sum().float() / present.sum() > 0.99:
            skipped.append(index)
            continue

        effective = custom_adjustable(weighted, 5)
        merged += texture * effective
        trust += effective

    return merged / trust.clamp_min(1e-8), trust > 1e-8, skipped


def inverse_projection(views, rendered, surface, device, view_weights):
    """D: bilinear inverse sampling with position/depth/cosine visibility."""
    if len(views) != len(rendered) or len(views) != len(view_weights):
        raise ValueError("DEF view/pass/weight count mismatch")

    uv_positions = surface["position"]
    uv_domain = surface["valid"]
    textures = []
    confidences = []
    rejection_stats = []
    calibrations = [camera_calibration(item) for item in rendered]

    for index, (view, info, calibration, weight) in enumerate(
        zip(views, rendered, calibrations, view_weights)
    ):
        matrix = torch.as_tensor(info["world_to_camera"], device=device, dtype=torch.float32)
        camera_positions = uv_positions @ matrix[:, :3].T + matrix[:, 3]
        grid = torch.stack((2.0 * camera_positions[..., 0], -2.0 * camera_positions[..., 1]), -1)
        in_frame = (
            uv_domain
            & (grid[..., 0] >= -1)
            & (grid[..., 0] <= 1)
            & (grid[..., 1] >= -1)
            & (grid[..., 1] <= 1)
        )

        source = torch.as_tensor(view, device=device, dtype=torch.float32)
        source = source.permute(2, 0, 1)[None]
        position_source = torch.as_tensor(info["position"], device=device, dtype=torch.float32)
        position_source = position_source.permute(2, 0, 1)[None]
        sampling_grid = grid[None]
        sampled_texture = F.grid_sample(
            source, sampling_grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[0].permute(1, 2, 0)
        sampled_position = F.grid_sample(
            position_source,
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )[0].permute(1, 2, 0)

        confidence_source = _camera_confidence(
            info["depth"], info["cosine"], THRESHOLDS[index], device
        ).permute(2, 0, 1)[None]
        confidence = F.grid_sample(
            confidence_source, sampling_grid,
            mode="bilinear", padding_mode="zeros", align_corners=False,
        )[0].permute(1, 2, 0)

        position_valid = torch.linalg.norm(sampled_position, dim=-1) > 1e-6
        position_error = torch.linalg.norm(sampled_position - uv_positions, dim=-1)
        valid = (
            in_frame
            & position_valid
            & (position_error <= calibration["visibility_position_tolerance"])
            & (confidence[..., 0] > 0)
        )

        # Confidence is fourth-root weighted here because _merge raises it to
        # the fourth power. This preserves the configured per-view weight.
        effective_confidence = confidence * float(max(weight, 0.0) ** 0.25)
        effective_confidence = torch.where(
            valid[..., None], effective_confidence, torch.zeros_like(effective_confidence)
        )
        textures.append(
            torch.where(valid[..., None], sampled_texture, torch.zeros_like(sampled_texture))
        )
        confidences.append(effective_confidence)
        rejection_stats.append({
            "accepted": int(valid.sum().item()),
            "outside_camera": int((uv_domain & ~in_frame).sum().item()),
            "position_mismatch": int((
                in_frame & position_valid
                & (position_error > calibration["visibility_position_tolerance"])
            ).sum().item()),
        })

    merged, observed, skipped = _merge(textures, confidences)
    return {
        "textures": textures,
        "confidence": confidences,
        "merged": merged,
        "observed": observed,
        "skipped_views": skipped,
        "rejection": rejection_stats,
        "calibrations": calibrations,
    }


def conflict_ownership(baseline, threshold, device, owner_score_factors=None):
    """E1: RGB-only conflict detection, then apply ownership to all channels."""
    textures = torch.stack(baseline["textures"])
    confidence = torch.stack(baseline["confidence"])[..., 0]
    valid = confidence > 0
    visible_view_count = valid.sum(0)
    max_pairwise_distance = torch.zeros_like(confidence[0])

    # A texel is contested when at least two cameras observed it and their RGB
    # predictions disagree. Material channels follow the selected RGB owner.
    for left in range(len(textures)):
        for right in range(left + 1, len(textures)):
            both_valid = valid[left] & valid[right]
            rgb_distance = torch.linalg.norm(
                textures[left, ..., :3] - textures[right, ..., :3], dim=-1
            )
            max_pairwise_distance = torch.maximum(
                max_pairwise_distance,
                torch.where(both_valid, rgb_distance, torch.zeros_like(rgb_distance)),
            )

    conflict = (
        (visible_view_count >= 2)
        & (max_pairwise_distance >= threshold)
        & baseline["observed"][..., 0]
    )
    effective_confidence = custom_adjustable(confidence ** 4, 5)
    for view_index in baseline["skipped_views"]:
        effective_confidence[view_index] = 0

    if not owner_score_factors:
        owner_score_factors = (1.0,) * len(textures)
    factors = torch.as_tensor(
        owner_score_factors, device=device, dtype=effective_confidence.dtype
    )
    if factors.numel() != len(textures):
        raise ValueError("E1 owner-score factor count mismatch")

    conflict_labels = conflict.detach().cpu().numpy().astype(np.uint8)
    label_count, labels, _stats, _centroids = cv2.connectedComponentsWithStats(
        conflict_labels, 8
    )
    scores = np.zeros((len(textures), label_count), np.float64)
    flat_labels = labels.ravel()
    for view_index in range(len(textures)):
        pixel_weights = effective_confidence[view_index].detach().cpu().numpy().ravel()
        scores[view_index] = np.bincount(
            flat_labels, weights=pixel_weights, minlength=label_count
        ) * float(factors[view_index])

    owners = scores.argmax(0).astype(np.int16)
    owners[0] = -1  # Connected-component label zero is the non-conflict region.
    owner_map = owners[labels]
    merged = baseline["merged"].clone()
    owner_tensor = torch.as_tensor(owner_map, device=device)
    conflict_tensor = torch.as_tensor(conflict_labels.astype(bool), device=device)
    for view_index in range(len(textures)):
        replace = conflict_tensor & (owner_tensor == view_index) & valid[view_index]
        merged[replace] = textures[view_index][replace]

    return baseline | {
        "merged": merged,
    }


class _UnionFind:
    """Disjoint-set structure used to group adjacent UV triangles."""

    def __init__(self, size):
        self.parent = np.arange(size)
        self.size = np.ones(size, np.int64)

    def find(self, item):
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def join(self, first, second):
        first, second = self.find(first), self.find(second)
        if first == second:
            return
        if self.size[first] < self.size[second]:
            first, second = second, first
        self.parent[second] = first
        self.size[first] += self.size[second]


def _uv_islands(uv, faces):
    """Label UV islands by joining faces that share a quantized UV edge."""
    encoded_uv = np.rint(np.asarray(uv) * 1e8).astype(np.int64)
    union_find = _UnionFind(len(faces))
    edge_owner = {}

    for face_id, triangle in enumerate(encoded_uv[np.asarray(faces, np.int64)]):
        for first, second in ((0, 1), (1, 2), (2, 0)):
            edge = (tuple(triangle[first]), tuple(triangle[second]))
            edge = edge if edge[0] <= edge[1] else (edge[1], edge[0])
            if edge in edge_owner:
                union_find.join(face_id, edge_owner[edge])
            else:
                edge_owner[edge] = face_id

    roots = np.array([union_find.find(face_id) for face_id in range(len(faces))])
    _, labels = np.unique(roots, return_inverse=True)
    return labels.astype(np.int32)


def _recover_seams(vertices, faces, tolerance):
    """Find pairs of mesh vertices duplicated across UV chart seams."""
    edge_records = defaultdict(list)
    faces = np.asarray(faces, np.int64)
    for face_id, face in enumerate(faces):
        for first, second in ((0, 1), (1, 2), (2, 0)):
            vertex_a, vertex_b = vertices[face[first]], vertices[face[second]]
            quantized_a = tuple(np.rint(vertex_a / tolerance).astype(np.int64))
            quantized_b = tuple(np.rint(vertex_b / tolerance).astype(np.int64))
            key = (quantized_a, quantized_b)
            key = key if key[0] <= key[1] else (key[1], key[0])
            edge_records[key].append((face_id, int(face[first]), int(face[second])))

    face_normals = []
    for face in faces:
        normal = np.cross(
            vertices[face[1]] - vertices[face[0]],
            vertices[face[2]] - vertices[face[0]],
        )
        face_normals.append(normal / max(np.linalg.norm(normal), 1e-12))

    seam_links = []
    for records in edge_records.values():
        if len(records) != 2:
            continue
        (face_a, a0, a1), (face_b, b0, b1) = records
        if face_a == face_b or {a0, a1} == {b0, b1}:
            continue

        direct_distance = max(
            np.linalg.norm(vertices[a0] - vertices[b0]),
            np.linalg.norm(vertices[a1] - vertices[b1]),
        )
        swapped_distance = max(
            np.linalg.norm(vertices[a0] - vertices[b1]),
            np.linalg.norm(vertices[a1] - vertices[b0]),
        )
        if min(direct_distance, swapped_distance) > tolerance:
            continue

        if direct_distance <= swapped_distance:
            links = ((a0, b0), (a1, b1))
        else:
            links = ((a0, b1), (a1, b0))

        # A chart seam duplicates the same geometric edge with opposite
        # winding. Same-direction edge pairs are ordinary mesh adjacency.
        quantized_a0 = tuple(np.rint(vertices[a0] / tolerance))
        quantized_a1 = tuple(np.rint(vertices[a1] / tolerance))
        quantized_b0 = tuple(np.rint(vertices[b0] / tolerance))
        quantized_b1 = tuple(np.rint(vertices[b1] / tolerance))
        sign_a = 1 if quantized_a0 <= quantized_a1 else -1
        sign_b = 1 if quantized_b0 <= quantized_b1 else -1
        if sign_a == sign_b:
            continue

        cosine = np.clip(np.dot(face_normals[face_a], face_normals[face_b]), -1.0, 1.0)
        angle = float(np.degrees(np.arccos(cosine)))
        seam_links.extend((left, right, angle) for left, right in links)
    return seam_links


def _graph(vertices, faces, seams):
    """Build a mesh graph with costs that discourage crossing sharp edges."""
    face_normals = []
    incident_faces = defaultdict(list)
    edge_lengths = []
    for face_id, face in enumerate(faces):
        triangle = vertices[face]
        normal = np.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
        face_normals.append(normal / max(np.linalg.norm(normal), 1e-12))
        for first, second in ((face[0], face[1]), (face[1], face[2]), (face[2], face[0])):
            edge = (int(first), int(second)) if first < second else (int(second), int(first))
            incident_faces[edge].append(face_id)
            edge_lengths.append(np.linalg.norm(vertices[first] - vertices[second]))

    nonzero_lengths = np.asarray(edge_lengths)[np.asarray(edge_lengths) > 1e-12]
    median_edge_length = max(float(np.median(nonzero_lengths)), 1e-12)
    candidate_edges = {}

    def add_edge(first, second, cost, angle, is_seam):
        edge = (int(first), int(second)) if first < second else (int(second), int(first))
        value = (cost, angle, is_seam)
        previous = candidate_edges.get(edge)
        if previous is None or value < previous:
            candidate_edges[edge] = value

    for (first, second), face_ids in incident_faces.items():
        angles = [
            float(np.degrees(np.arccos(np.clip(
                np.dot(face_normals[left], face_normals[right]), -1.0, 1.0
            ))))
            for index, left in enumerate(face_ids)
            for right in face_ids[index + 1:]
        ]
        angle = max(angles, default=0.0)
        normalized_length = np.linalg.norm(vertices[first] - vertices[second]) / median_edge_length
        cost = max(normalized_length, 1e-4) + 1.5 * (1.0 - np.cos(np.radians(angle)))
        add_edge(first, second, cost, angle, False)

    for first, second, angle in seams:
        cost = 1.0 + 1.5 * (1.0 - np.cos(np.radians(angle)))
        add_edge(first, second, cost, angle, True)

    graph = [[] for _ in range(len(vertices))]
    for (first, second), (cost, _angle, _is_seam) in sorted(candidate_edges.items()):
        graph[first].append((second, cost))
        graph[second].append((first, cost))

    stats = {
        "ordinary_edges": len(incident_faces),
        "seam_links": sum(edge[2] for edge in candidate_edges.values()),
    }
    return graph, stats


def _dijkstra(graph, seeds):
    """Find the closest observed seed vertex over the weighted mesh graph."""
    distance = np.full(len(graph), np.inf)
    source = np.full(len(graph), -1, np.int64)
    queue = []
    for seed in np.flatnonzero(seeds):
        distance[seed] = 0.0
        source[seed] = seed
        heapq.heappush(queue, (0.0, int(seed), int(seed)))

    while queue:
        cost, seed, vertex = heapq.heappop(queue)
        if cost != distance[vertex] or seed != source[vertex]:
            continue
        for neighbor, edge_cost in graph[vertex]:
            candidate = (cost + edge_cost, seed)
            if candidate < (distance[neighbor], source[neighbor]):
                distance[neighbor], source[neighbor] = candidate
                heapq.heappush(queue, (candidate[0], seed, neighbor))
    return distance, source


def _geometry_patches(surface, island_map):
    """Split UV islands at geometric gaps and sharp normal discontinuities."""
    valid = surface["valid"]
    position = surface["position"]
    normal = surface["normal"]
    barrier = np.zeros(valid.shape, bool)
    neighbor_data = []
    spacings = []

    for axis in (0, 1):
        first_position = np.take(position, range(position.shape[axis] - 1), axis=axis)
        second_position = np.take(position, range(1, position.shape[axis]), axis=axis)
        first_valid = np.take(valid, range(valid.shape[axis] - 1), axis=axis)
        second_valid = np.take(valid, range(1, valid.shape[axis]), axis=axis)
        first_island = np.take(island_map, range(island_map.shape[axis] - 1), axis=axis)
        second_island = np.take(island_map, range(1, island_map.shape[axis]), axis=axis)
        same_island = (
            first_valid
            & second_valid
            & (first_island == second_island)
            & (first_island > 0)
        )
        distance = np.linalg.norm(first_position - second_position, axis=-1)
        spacings.append(distance[same_island])
        neighbor_data.append((axis, same_island, distance))

    spacing = np.concatenate(spacings)
    max_local_distance = max(float(np.percentile(spacing, 95)) * 3.0, 1e-6)
    min_normal_dot = np.cos(np.radians(60.0))
    for axis, same_island, distance in neighbor_data:
        first_normal = np.take(normal, range(normal.shape[axis] - 1), axis=axis)
        second_normal = np.take(normal, range(1, normal.shape[axis]), axis=axis)
        normal_dot = (first_normal * second_normal).sum(-1)
        discontinuity = same_island & (
            (distance > max_local_distance) | (normal_dot < min_normal_dot)
        )
        first_slice = [slice(None), slice(None)]
        second_slice = [slice(None), slice(None)]
        first_slice[axis] = slice(0, -1)
        second_slice[axis] = slice(1, None)
        barrier[tuple(first_slice)] |= discontinuity
        barrier[tuple(second_slice)] |= discontinuity

    domain = valid & ~barrier
    component_count, labels, stats, _ = cv2.connectedComponentsWithStats(
        domain.astype(np.uint8), 8
    )
    patch_stats = {
        "components": int(component_count - 1),
        "barrier_texels": int(barrier.sum()),
    }
    return domain, labels, stats, patch_stats


def _uv_local(image, observed, domain, labels, stats):
    """Inpaint unseen texels independently inside each connected UV patch."""
    output = image.copy()
    filled = np.zeros(observed.shape, bool)
    seed_count = np.bincount(
        labels.ravel(), weights=observed.ravel(), minlength=len(stats)
    )
    hole_count = np.bincount(
        labels.ravel(), weights=(domain & ~observed).ravel(), minlength=len(stats)
    )

    for label in np.flatnonzero((seed_count > 0) & (hole_count > 0)):
        if label == 0:
            continue
        x, y, width, height, _area = stats[label]
        y_slice = slice(y, y + height)
        x_slice = slice(x, x + width)
        component = labels[y_slice, x_slice] == label
        missing = component & ~observed[y_slice, x_slice]

        patch_image = image[y_slice, x_slice].copy()
        patch_image[~component] = 0
        inpaint_mask = (~(component & observed[y_slice, x_slice])).astype(np.uint8) * 255
        inpainted = cv2.inpaint(patch_image, inpaint_mask, 3, cv2.INPAINT_NS)
        output[y_slice, x_slice][missing] = inpainted[missing]
        filled[y_slice, x_slice] |= missing

    return output, filled


def build_f2_context(mesh,surface):
    """Precompute mesh adjacency and UV-patch data used by the F2 fill."""
    faces = np.asarray(mesh.faces, np.int64)
    vertices = np.asarray(mesh.vertices, np.float64)
    uv = np.asarray(mesh.visual.uv, np.float64)
    face_id = surface["face_id"]
    valid = surface["valid"]

    island_per_face = _uv_islands(uv, faces)
    island_map = np.zeros(face_id.shape, np.int32)
    island_map[valid] = island_per_face[face_id[valid]] + 1
    domain, labels, stats, patch_stats = _geometry_patches(surface, island_map)

    extent = np.linalg.norm(vertices.max(0) - vertices.min(0))
    seam_tolerance = max(extent * 1e-6, 1e-12)
    seams = _recover_seams(vertices, faces, seam_tolerance)
    graph, graph_stats = _graph(vertices, faces, seams)
    return {
        "faces": faces,
        "vertices": vertices,
        "uv": uv,
        "domain": domain,
        "labels": labels,
        "stats": stats,
        "graph": graph,
        "patch": patch_stats,
        "graph_stats": graph_stats,
        "good": valid,
    }


def f2_fill(image,observed,surface,context):
    """Fill unseen UV texels while keeping observed texels immutable."""
    started = time.perf_counter()
    local, local_mask = _uv_local(
        image, observed, context["domain"], context["labels"], context["stats"]
    )
    uv = context["uv"]
    size = image.shape[0]
    vertex_x = np.clip(np.rint(uv[:, 0] * (size - 1)).astype(int), 0, size - 1)
    vertex_y = np.clip(np.rint((1.0 - uv[:, 1]) * (size - 1)).astype(int), 0, size - 1)
    seed_vertices = observed[vertex_y, vertex_x]
    seed_colors = image[vertex_y, vertex_x].astype(np.float32) / 255.0

    _distance, source_vertex = _dijkstra(context["graph"], seed_vertices)
    reachable = source_vertex >= 0
    vertex_colors = np.zeros((len(uv), 3), np.float32)
    vertex_colors[reachable] = seed_colors[source_vertex[reachable]]
    vertex_colors[seed_vertices] = seed_colors[seed_vertices]

    # Keep both direct observations and UV-local inpaint results fixed. Only
    # remaining texels on triangles with reachable vertices use mesh diffusion.
    protected = observed | local_mask
    face_id = surface["face_id"]
    barycentric = surface["barycentric"]
    face_supported = reachable[context["faces"]].all(axis=1)
    selected = (face_id >= 0) & ~protected & face_supported[np.maximum(face_id, 0)]
    output = local.astype(np.float32) / 255.0
    selected_texels = np.flatnonzero(selected)
    for begin in range(0, len(selected_texels), 1_000_000):
        texel_ids = selected_texels[begin:begin + 1_000_000]
        face_indices = face_id.reshape(-1)[texel_ids]
        weights = barycentric.reshape(-1, 3)[texel_ids]
        triangle_vertices = context["faces"][face_indices]
        output.reshape(-1, 3)[texel_ids] = (
            vertex_colors[triangle_vertices] * weights[..., None]
        ).sum(axis=1)

    source_mask = protected | selected
    final = uv_inpaint_opencv(output, source_mask.astype(np.uint8) * 255)
    if not np.array_equal(final[observed], image[observed]):
        raise RuntimeError("F2 altered directly observed texels")

    stats = {
        "uv_local_texels": int(local_mask.sum()),
        "dijkstra_texels": int(selected.sum()),
        "opencv_texels": int((context["good"] & ~source_mask).sum()),
        "reachable_vertices": int(reachable.sum()),
        "seconds": time.perf_counter() - started,
    }
    return final, stats


def run_def(
    mesh,
    views,
    rendered,
    resolution,
    device,
    view_weights,
    conflict_threshold=0.25,
    owner_factors=None,
):
    """Run D→E1→F2 for RGB and optional roughness/metallic view channels."""
    if len(views) != 6:
        raise ValueError("DEF currently requires the validated six-view camera configuration")
    vertices, normals, normalization = blender_normalized_geometry(mesh)
    surface, raster_stats = rasterize_uv_surface(mesh, vertices, normals, resolution)
    if not raster_stats["covered_texels"]:
        raise RuntimeError("DEF aborted: zero rasterized UV surface coverage")

    projection_surface = {
        key: torch.as_tensor(surface[key], device=device)
        for key in ("position", "normal", "valid")
    }
    projected = inverse_projection(
        views, rendered, projection_surface, device, view_weights
    )
    default_owner_factors = (1.0, 1.0, 1.0, 1.0, 0.5, 0.5)
    owner_factors = owner_factors or default_owner_factors
    owned = conflict_ownership(
        projected, conflict_threshold, device, owner_factors
    )

    observed = owned["observed"][..., 0].detach().cpu().numpy()
    observed = np.isfinite(observed) & (observed > 0)
    merged = owned["merged"].detach().cpu().numpy()
    merged = np.nan_to_num(merged, nan=0.0, posinf=1.0, neginf=0.0)
    merged = np.clip(merged * 255.0, 0, 255).astype(np.uint8)

    context = build_f2_context(mesh, surface)
    rgb, rgb_stats = f2_fill(merged[..., :3], observed, surface, context)
    output_channels = [rgb]
    scalar_stats = []
    for channel_index in range(3, merged.shape[-1]):
        replicated = np.repeat(merged[..., channel_index:channel_index + 1], 3, axis=-1)
        filled, stats = f2_fill(replicated, observed, surface, context)
        scalar_image = np.median(filled, axis=-1).astype(np.uint8)
        stats["max_rgb_channel_divergence"] = int(
            np.abs(filled.astype(np.int16) - filled[..., 0:1].astype(np.int16)).max()
        )
        stats["channel_index"] = channel_index
        scalar_stats.append(stats)
        output_channels.append(scalar_image[..., None])

    diagnostics = {
        "uv_raster": raster_stats,
        "normalization": normalization,
        "d": projected,
        "f2": rgb_stats,
        "scalar_f2": scalar_stats,
        "surface": surface,
    }
    return np.concatenate(output_channels, axis=-1), observed, diagnostics
