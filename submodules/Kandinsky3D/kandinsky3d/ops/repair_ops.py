"""Clean the decoded mesh and check local repairs before FMC extraction."""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from . import custom_ops


@lru_cache(maxsize=1)
def load_module(*, verbose: bool = False):
    """Use the installed extension, or compile from the packaged sources."""
    if os.getenv("LIBREPAIR_DISABLE_PREBUILT") != "1":
        try:
            import librepair_ops
        except ModuleNotFoundError as error:
            if error.name != "librepair_ops":
                raise
        else:
            return librepair_ops

    return custom_ops.load_ext(
        "librepair_ops",
        headers=["bvh.h", "common_cuda.h", "repair.h"],
        sources=["bvh.cu", "intersect.cu", "repair.cu", "cell_background.cu", "cell_bk.cpp"],
        source_root=Path(__file__).parent / "librepair_ops",
        verbose=verbose,
        optimize=False,
        cflags=["-O2"],
        cuda_flags=["-O1"],
    )


def audit_intersections(triangles, added, epsilon):
    """Return the number of intersecting pairs and the first pair touching a new face."""
    counts, first_hit = load_module().audit_intersections(triangles, added, epsilon)
    hits = first_hit.cpu().numpy()
    violations = np.flatnonzero(hits >= 0)
    pair = None
    if len(violations):
        first = violations[0]
        pair = [first, hits[first]]
    return int(counts.sum()), pair


def boundary_edges_cuda(faces: torch.Tensor) -> torch.Tensor:
    """Return directed mesh edges that occur in exactly one face.

    Direction is inherited from the incident face.  Keeping it allows a hole
    cap to use the opposite winding and join an already oriented surface.
    Non-manifold edges with three or more incident faces are not classified as
    hole boundaries.
    """

    if not isinstance(faces, torch.Tensor):
        raise TypeError("boundary_edges_cuda expects a torch tensor")
    if not faces.is_cuda:
        raise ValueError("boundary_edges_cuda expects CUDA faces")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if faces.dtype not in (torch.int32, torch.int64):
        raise TypeError("faces must have dtype int32 or int64")
    ext = load_module()
    if not hasattr(ext, "boundary_edges_cuda"):
        raise RuntimeError("loaded librepair_ops predates boundary_edges_cuda; rebuild the extension")
    return ext.boundary_edges_cuda(faces.contiguous())


def _split_closed_walk(walk: list[int]) -> list[list[int]]:
    """Split an Euler circuit at repeated vertices into simple cycles."""

    cycles: list[list[int]] = []
    path: list[int] = []
    positions: dict[int, int] = {}
    for vertex in walk:
        previous = positions.get(vertex)
        if previous is None:
            positions[vertex] = len(path)
            path.append(vertex)
            continue
        cycle = path[previous:]
        if len(cycle) >= 3:
            cycles.append(cycle.copy())
        for removed in path[previous + 1 :]:
            positions.pop(removed, None)
        path = path[: previous + 1]
    return cycles


def _euler_cycles(
    edges: np.ndarray,
    *,
    directed: bool,
) -> tuple[list[list[int]], set[tuple[int, int]]]:
    """Decompose balanced boundary components into edge-disjoint cycles."""

    adjacency: dict[int, list[tuple[int, int]]] = {}
    for edge_id, (u_raw, v_raw) in enumerate(edges):
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        adjacency.setdefault(u, []).append((v, edge_id))
        if not directed:
            adjacency.setdefault(v, []).append((u, edge_id))
    for entries in adjacency.values():
        entries.sort(key=lambda item: (item[0], item[1]), reverse=True)

    used = np.zeros(len(edges), dtype=bool)
    cycles: list[list[int]] = []
    for root in sorted(adjacency):
        entries = adjacency[root]
        while entries and used[entries[-1][1]]:
            entries.pop()
        if not entries:
            continue

        stack = [root]
        circuit: list[int] = []
        while stack:
            curr = stack[-1]
            curr_entries = adjacency.get(curr, [])
            while curr_entries and used[curr_entries[-1][1]]:
                curr_entries.pop()
            if curr_entries:
                nxt, edge_id = curr_entries.pop()
                used[edge_id] = True
                stack.append(nxt)
            else:
                circuit.append(stack.pop())
        circuit.reverse()
        if len(circuit) >= 4 and circuit[0] == circuit[-1]:
            cycles.extend(_split_closed_walk(circuit))

    original_directions = {(int(u), int(v)) for u, v in edges.tolist() if int(u) != int(v)}
    covered: set[tuple[int, int]] = set()
    oriented_cycles: list[list[int]] = []
    for cycle in cycles:
        forward = 0
        reverse = 0
        valid = True
        for u, v in zip(cycle, cycle[1:] + cycle[:1]):
            key = (min(u, v), max(u, v))
            if key in covered:
                valid = False
                break
            if (u, v) in original_directions:
                forward += 1
            elif (v, u) in original_directions:
                reverse += 1
            else:
                valid = False
                break
        if not valid:
            continue
        if reverse > forward:
            cycle = [cycle[0], *reversed(cycle[1:])]
        oriented_cycles.append(cycle)
        covered.update((min(u, v), max(u, v)) for u, v in zip(cycle, cycle[1:] + cycle[:1]))
    return oriented_cycles, covered


def decompose_boundary_cycles(
    boundary_edges: np.ndarray,
) -> list[np.ndarray]:
    """Find deterministic edge-disjoint cycles in a boundary graph.

    A consistently oriented surface has equal in/out degree and is decomposed
    as a directed graph.  For inconsistent input, an even-degree undirected
    fallback still closes every topologically closable boundary component.
    """

    edges = np.ascontiguousarray(boundary_edges, dtype=np.int64).reshape(-1, 2)
    if len(edges) == 0:
        return []

    undirected_degree: dict[int, int] = {}
    directed_degree: dict[int, int] = {}
    for u_raw, v_raw in edges:
        u, v = int(u_raw), int(v_raw)
        if u == v:
            continue
        undirected_degree[u] = undirected_degree.get(u, 0) + 1
        undirected_degree[v] = undirected_degree.get(v, 0) + 1
        directed_degree[u] = directed_degree.get(u, 0) + 1
        directed_degree[v] = directed_degree.get(v, 0) - 1
    odd = sum(value & 1 for value in undirected_degree.values())
    imbalanced = sum(value != 0 for value in directed_degree.values())
    use_directed = imbalanced == 0
    cycles, covered = _euler_cycles(edges, directed=use_directed)
    if use_directed and len(covered) != len(edges) and odd == 0:
        cycles, covered = _euler_cycles(edges, directed=False)
    return [np.asarray(cycle, dtype=np.int64) for cycle in cycles]


def _validated_earcut_cap(
    loop: np.ndarray,
    points: np.ndarray,
) -> np.ndarray | None:
    """Triangulate one loop and require exact use of every boundary edge."""

    import mapbox_earcut as earcut

    centered = points - points.mean(axis=0, keepdims=True)
    try:
        _, _, basis = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    xy = np.ascontiguousarray(centered @ basis[:2].T, dtype=np.float32)
    rings = np.asarray([len(loop)], dtype=np.uint32)
    local = np.asarray(earcut.triangulate_float32(xy, rings), dtype=np.int64)
    if local.size == 0 or local.size % 3 != 0:
        return None
    triangles = loop[local.reshape(-1, 3)]
    triangle_points = points[local.reshape(-1, 3)]
    if np.any(
        (triangles[:, 0] == triangles[:, 1])
        | (triangles[:, 1] == triangles[:, 2])
        | (triangles[:, 2] == triangles[:, 0])
    ):
        return None
    if np.any(
        np.linalg.norm(
            np.cross(
                triangle_points[:, 1] - triangle_points[:, 0],
                triangle_points[:, 2] - triangle_points[:, 0],
            ),
            axis=1,
        )
        == 0.0
    ):
        return None

    edge_counts: dict[tuple[int, int], int] = {}
    edge_directions: set[tuple[int, int]] = set()
    for tri in triangles:
        for u_raw, v_raw in zip(tri, np.roll(tri, -1)):
            u, v = int(u_raw), int(v_raw)
            key = (min(u, v), max(u, v))
            edge_counts[key] = edge_counts.get(key, 0) + 1
            edge_directions.add((u, v))
    required = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(loop, np.roll(loop, -1))}
    if any(edge_counts.get(edge) != 1 for edge in required):
        return None
    if any(count != (1 if edge in required else 2) for edge, count in edge_counts.items()):
        return None

    # The input loop follows the incident surface winding; cap edges must run
    # in the opposite direction.  Earcut is consistent, so one global flip is
    # sufficient when its output follows the loop.
    reverse_matches = sum((int(v), int(u)) in edge_directions for u, v in zip(loop, np.roll(loop, -1)))
    forward_matches = sum((int(u), int(v)) in edge_directions for u, v in zip(loop, np.roll(loop, -1)))
    if forward_matches > reverse_matches:
        triangles = triangles[:, [0, 2, 1]]
        edge_directions = {(int(u), int(v)) for tri in triangles for u, v in zip(tri, np.roll(tri, -1))}
    if any((int(v), int(u)) not in edge_directions for u, v in zip(loop, np.roll(loop, -1))):
        return None
    return np.ascontiguousarray(triangles, dtype=np.int64)


_MAX_DIRECT_FAN_EDGES = 2048
_BALANCED_CAP_ROTATIONS = 128


def _validated_balanced_cap(
    loop: np.ndarray,
    points: np.ndarray,
) -> np.ndarray | None:
    """Triangulate a cycle without creating one unbounded-valence vertex.

    This is a topology-first fallback for very large cycles which earcut could
    not consume.  Recursively splitting the cyclic order produces a disk with
    logarithmic rather than linear vertex valence.  Several deterministic cuts
    are tried because one cut can put a diagonal through collinear vertices.
    """

    loop = np.asarray(loop, dtype=np.int64)
    points = np.asarray(points, dtype=np.float64)
    if len(loop) < 3 or points.shape != (len(loop), 3):
        return None

    local_triangles: list[tuple[int, int, int]] = []
    stack = [(0, len(loop) - 1)]
    while stack:
        begin, end = stack.pop()
        if end - begin < 2:
            continue
        middle = (begin + end) // 2
        # This order makes every outer edge run opposite to the input loop,
        # matching the incident surface winding expected of a hole cap.
        local_triangles.append((begin, end, middle))
        stack.append((middle, end))
        stack.append((begin, middle))
    local = np.asarray(local_triangles, dtype=np.int64)

    n_rotations = min(_BALANCED_CAP_ROTATIONS, len(loop))
    offsets = np.unique(np.linspace(0, len(loop) - 1, n_rotations, dtype=np.int64))
    best_offset: int | None = None
    best_min_area = -1.0
    for offset_raw in offsets:
        offset = int(offset_raw)
        rotated_points = np.roll(points, -offset, axis=0)
        triangle_points = rotated_points[local]
        twice_areas = np.linalg.norm(
            np.cross(
                triangle_points[:, 1] - triangle_points[:, 0],
                triangle_points[:, 2] - triangle_points[:, 0],
            ),
            axis=1,
        )
        if not np.all(np.isfinite(twice_areas)) or not np.all(twice_areas > 0.0):
            continue
        min_area = float(twice_areas.min())
        if min_area > best_min_area:
            best_min_area = min_area
            best_offset = offset
    if best_offset is None:
        return None

    triangles = np.roll(loop, -best_offset)[local]
    edge_counts: dict[tuple[int, int], int] = {}
    edge_directions: set[tuple[int, int]] = set()
    for triangle in triangles:
        for u_raw, v_raw in zip(triangle, np.roll(triangle, -1)):
            u, v = int(u_raw), int(v_raw)
            edge = (min(u, v), max(u, v))
            edge_counts[edge] = edge_counts.get(edge, 0) + 1
            edge_directions.add((u, v))
    required = {(min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(loop, np.roll(loop, -1))}
    if any(edge_counts.get(edge) != 1 for edge in required):
        return None
    if any(count != (1 if edge in required else 2) for edge, count in edge_counts.items()):
        return None
    if any((int(v), int(u)) not in edge_directions for u, v in zip(loop, np.roll(loop, -1))):
        return None
    return np.ascontiguousarray(triangles, dtype=np.int64)


def _validated_fan_cap(
    loop: np.ndarray,
    points: np.ndarray,
    center_id: int,
    *,
    output_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Create a planar center fan, or report a geometrically non-fillable loop."""

    centered = points - points.mean(axis=0, keepdims=True)
    try:
        _, singular, basis = np.linalg.svd(centered, full_matrices=False)
    except np.linalg.LinAlgError:
        return None
    if len(singular) < 2 or singular[1] <= max(singular[0] * 1.0e-10, 1.0e-15):
        # A line-like loop cannot be capped without zero-area triangles or
        # inventing out-of-plane geometry.  Keep it open and report it.
        return None

    mean = points.mean(axis=0)
    scale = max(float(np.linalg.norm(np.ptp(points, axis=0))), 1.0e-15)
    candidates = [mean]
    # Invalid/self-crossing projected loops sometimes put their arithmetic
    # mean exactly on an edge.  Small deterministic in-plane shifts preserve
    # planarity while avoiding that accidental fan degeneracy.
    for amount in (1.0e-6, 1.0e-4, 1.0e-2):
        candidates.append(mean + scale * amount * (basis[0] + 0.61803398875 * basis[1]))

    for candidate in candidates:
        quantized = np.asarray(candidate, dtype=output_dtype).astype(np.float64)
        fan_points = np.stack(
            (
                np.roll(points, -1, axis=0),
                points,
                np.broadcast_to(quantized, points.shape),
            ),
            axis=1,
        )
        twice_areas = np.linalg.norm(
            np.cross(
                fan_points[:, 1] - fan_points[:, 0],
                fan_points[:, 2] - fan_points[:, 0],
            ),
            axis=1,
        )
        if np.all(twice_areas > 0.0):
            triangles = np.asarray(
                [[int(v), int(u), center_id] for u, v in zip(loop, np.roll(loop, -1))],
                dtype=np.int64,
            )
            return quantized, triangles
    return None


def fill_holes_cuda(
    vertices: torch.Tensor,
    faces: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fill every cycle in the CUDA-discovered boundary graph.

    Valid simple projected polygons use earcut unless a very large result itself
    concentrates more than 2048 triangles at one vertex.  Failed or pathological
    large earcut results first try a bounded-valence balanced cap so they cannot
    serialize the downstream simplifier.  Smaller cycles, and large failed
    cycles with no nondegenerate balanced cut, retain the center-fan fallback.
    """

    if not isinstance(vertices, torch.Tensor) or not isinstance(faces, torch.Tensor):
        raise TypeError("fill_holes_cuda expects torch tensors")
    if not vertices.is_cuda or not faces.is_cuda:
        raise ValueError("fill_holes_cuda expects CUDA tensors")
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if len(faces) == 0:
        return vertices, faces
    boundary = boundary_edges_cuda(faces).cpu().numpy()
    cycles = decompose_boundary_cycles(boundary)
    if not cycles:
        return vertices, faces

    boundary_vertices = np.unique(np.concatenate(cycles))
    ids_gpu = torch.as_tensor(boundary_vertices, dtype=torch.long, device=vertices.device)
    coordinates = np.asarray(vertices.index_select(0, ids_gpu).double().cpu().numpy())

    caps: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    if vertices.dtype == torch.float64:
        output_numpy_dtype = np.dtype(np.float64)
    elif vertices.dtype == torch.float32:
        output_numpy_dtype = np.dtype(np.float32)
    else:
        raise TypeError("fill_holes_cuda requires float32 or float64 vertices")
    for loop in cycles:
        points = coordinates[np.searchsorted(boundary_vertices, loop)]
        triangles = _validated_earcut_cap(loop, points)
        if len(loop) > _MAX_DIRECT_FAN_EDGES:
            # Avoid a high-valence fan when a balanced triangulation is possible.
            if triangles is None or np.unique(triangles, return_counts=True)[1].max() > _MAX_DIRECT_FAN_EDGES:
                balanced = _validated_balanced_cap(loop, points)
                if balanced is not None:
                    triangles = balanced
        if triangles is None:
            center_id = len(vertices) + len(centers)
            fan = _validated_fan_cap(loop, points, center_id, output_dtype=output_numpy_dtype)
            if fan is None:
                continue
            center, triangles = fan
            centers.append(center)
        caps.append(triangles)

    if centers:
        center_tensor = torch.as_tensor(
            np.ascontiguousarray(centers),
            dtype=vertices.dtype,
            device=vertices.device,
        )
        vertices = torch.cat((vertices, center_tensor), dim=0)
    if caps:
        cap_tensor = torch.as_tensor(
            np.ascontiguousarray(np.concatenate(caps, axis=0)),
            dtype=faces.dtype,
            device=faces.device,
        )
        faces = torch.cat((faces, cap_tensor), dim=0)
    return vertices, faces


def trace_mesh_rays_torch(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    ray_origins: torch.Tensor,
    ray_dirs: torch.Tensor,
    ignore_faces: torch.Tensor,
    *,
    offset: float,
    max_distance: float,
    max_bounces: int,
) -> torch.Tensor:
    """Tensor-only wrapper around librepair's CUDA ray tracer."""

    tensors = (vertices, faces, ray_origins, ray_dirs, ignore_faces)
    if not all(isinstance(value, torch.Tensor) for value in tensors):
        raise TypeError("trace_mesh_rays_torch expects torch tensors")
    if not all(value.is_cuda for value in tensors):
        raise ValueError("trace_mesh_rays_torch expects CUDA tensors")
    if any(value.device != vertices.device for value in tensors[1:]):
        raise ValueError("all trace tensors must be on the same CUDA device")
    if faces.dtype not in (torch.int32, torch.int64):
        raise TypeError("faces must have dtype int32 or int64")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if faces.numel() and (int(faces.min().item()) < 0 or int(faces.max().item()) >= len(vertices)):
        raise ValueError("faces contain out-of-range vertex indices")

    ext = load_module()
    triangles = vertices[faces.long()].double().contiguous()
    return ext.trace_mesh_rays(
        triangles,
        ray_origins.double().contiguous(),
        ray_dirs.double().contiguous(),
        ignore_faces.long().contiguous(),
        float(offset),
        float(max_distance),
        int(max_bounces),
    )


def orient_mesh_rays_cuda(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    n_rays: int = 1 << 20,
    min_patch_rays: int = 256,
    max_bounces: int = 3,
    ray_seed: int = 42,
    min_vote_margin: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:

    if not vertices.is_cuda or not faces.is_cuda:
        raise ValueError("orient_mesh_rays_cuda expects CUDA tensors")
    if n_rays <= 0 or min_patch_rays <= 0:
        raise ValueError("n_rays and min_patch_rays must be positive")
    from kandinsky3d.ops.mesh import get_oriented_components

    components = get_oriented_components(vertices, faces, thr=math.pi - 1.0e-6)
    if not components:
        return vertices, faces

    triangles = vertices[faces.long()]
    raw_normals = torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normal_lengths = raw_normals.norm(dim=1)
    face_areas = normal_lengths * 0.5
    face_normals = raw_normals / normal_lengths.clamp_min(1.0e-15).unsqueeze(1)
    component_areas = torch.stack([face_areas[index].sum() for index in components])
    finite_areas = torch.where(torch.isfinite(component_areas), component_areas.clamp_min(0), 0)
    if float(finite_areas.sum().item()) <= 0.0:
        finite_areas.fill_(1)

    # Keep n_rays a true global budget. A per-component clamp can otherwise
    # turn a fragmented input with many tiny patches into millions of rays.
    n_components = len(components)
    allocations = torch.zeros_like(finite_areas, dtype=torch.long)
    if n_rays < n_components:
        sampled_components = torch.topk(finite_areas, k=n_rays, largest=True, sorted=False).indices
        allocations[sampled_components] = 1
    else:
        base = min(min_patch_rays, n_rays // n_components)
        allocations.fill_(base)
        remaining = n_rays - base * n_components
        if remaining:
            fractional = finite_areas / finite_areas.sum() * remaining
            extra = fractional.floor().long()
            allocations += extra
            remainder = n_rays - int(allocations.sum().item())
            if remainder:
                largest_remainders = torch.topk(
                    fractional - extra, k=remainder, largest=True, sorted=False
                ).indices
                allocations[largest_remainders] += 1

    generator = torch.Generator(device=vertices.device)
    generator.manual_seed(int(ray_seed))
    origins: list[torch.Tensor] = []
    directions: list[torch.Tensor] = []
    ignored: list[torch.Tensor] = []
    component_counts: list[int] = []
    mesh_scale = float((vertices.max(dim=0).values - vertices.min(dim=0).values).norm().item())
    surface_offset = max(mesh_scale * 1.0e-8, 1.0e-12)
    trace_offset = max(mesh_scale * 1.0e-6, 1.0e-12)
    max_distance = max(mesh_scale * (1.0 + max_bounces), 1.0e-6)

    for component, allocation in zip(components, allocations.tolist()):
        count = int(allocation)
        if count == 0:
            component_counts.append(0)
            continue
        weights = face_areas[component]
        if not bool(torch.isfinite(weights).all()) or float(weights.sum().item()) <= 0.0:
            weights = torch.ones_like(weights)
        if len(weights) > (1 << 24):
            # torch.multinomial rejects more than 2^24 categories.
            cumulative = weights.cumsum(0, dtype=torch.float64)
            samples = (
                torch.rand(count, generator=generator, device=weights.device, dtype=torch.float64)
                * cumulative[-1]
            )
            local = torch.searchsorted(cumulative, samples, right=True).clamp_max_(len(weights) - 1)
        else:
            local = torch.multinomial(
                weights,
                count,
                # Independent area samples also handle degenerate faces.
                replacement=True,
                generator=generator,
            )
        face_ids = component[local]
        tri = triangles[face_ids]
        uv = torch.rand((count, 2), generator=generator, device=vertices.device, dtype=vertices.dtype)
        sqrt_u = uv[:, :1].sqrt()
        points = (
            (1.0 - sqrt_u) * tri[:, 0]
            + sqrt_u * (1.0 - uv[:, 1:]) * tri[:, 1]
            + sqrt_u * uv[:, 1:] * tri[:, 2]
        )
        normals = face_normals[face_ids]
        ray_dir = torch.randn((count, 3), generator=generator, device=vertices.device, dtype=vertices.dtype)
        ray_dir = ray_dir / ray_dir.norm(dim=1, keepdim=True).clamp_min(1.0e-15)
        ray_dir = torch.where((ray_dir * normals).sum(dim=1, keepdim=True) < 0, -ray_dir, ray_dir)
        origins.append(torch.cat((points + normals * surface_offset, points - normals * surface_offset)))
        directions.append(torch.cat((ray_dir, -ray_dir)))
        ignored.append(torch.cat((face_ids, face_ids)))
        component_counts.append(count)

    survived = trace_mesh_rays_torch(
        vertices,
        faces,
        torch.cat(origins),
        torch.cat(directions),
        torch.cat(ignored),
        offset=trace_offset,
        max_distance=max_distance,
        max_bounces=max_bounces,
    )
    vote_pairs: list[torch.Tensor] = []
    start = 0
    for count in component_counts:
        values = survived[start : start + 2 * count].reshape(2, count)
        vote_pairs.append(values.sum(dim=1, dtype=torch.int64))
        start += 2 * count
    votes = torch.stack(vote_pairs).cpu().numpy()

    oriented_faces = faces.clone()
    for component, (positive, negative) in zip(components, votes.tolist()):
        if int(negative) > int(positive) + int(min_vote_margin):
            oriented_faces[component] = oriented_faces[component][:, [0, 2, 1]]
    return vertices, oriented_faces


def _remove_box_isolated_components(vertices, faces, components, ratio):
    """Keep small components only when their boxes intersect a core surface.

    Other size-eligible components cannot protect each other from removal.
    """
    order = torch.cat(components)
    counts = torch.tensor([len(c) for c in components], device=faces.device)
    labels = torch.repeat_interleave(torch.arange(len(components), device=faces.device), counts)
    triangles = vertices[faces[order].long()].double()
    lower = triangles.new_full((len(components), 3), float("inf"))
    upper = -lower
    indices = labels[:, None].expand(-1, 3)
    lower.scatter_reduce_(0, indices, triangles.amin(1), reduce="amin")
    upper.scatter_reduce_(0, indices, triangles.amax(1), reduce="amax")
    boxes = torch.stack((lower, upper), 1)
    diagonals = torch.linalg.vector_norm(upper - lower, dim=-1)
    full_diagonal = torch.linalg.vector_norm(upper.amax(0) - lower.amin(0))
    candidates = diagonals < ratio * full_diagonal
    candidates[diagonals.argmax()] = False
    core_faces = ~candidates[labels]
    hits = load_module().component_box_hits(triangles[core_faces], labels[core_faces], boxes, candidates)
    removed = candidates & ~hits
    keep = torch.empty(len(faces), dtype=torch.bool, device=faces.device)
    keep[order] = ~removed[labels]
    return faces[keep]


def remove_small_separated_components_cuda(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    remove_separated: bool = True,
    min_face_ratio: float = 0.005,
    floater_bbox_ratio: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Keep components by relative face count or by bounding-box overlap."""
    if not isinstance(vertices, torch.Tensor) or not isinstance(faces, torch.Tensor):
        raise TypeError("remove_small_separated_components_cuda expects torch tensors")
    if not vertices.is_cuda or not faces.is_cuda:
        raise ValueError("remove_small_separated_components_cuda expects CUDA tensors")
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (V, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (F, 3)")
    if not 0 <= min_face_ratio <= 1:
        raise ValueError("min_face_ratio must be between 0 and 1")
    if remove_separated and floater_bbox_ratio is None:
        raise ValueError("Spatial filtering requires floater_bbox_ratio")
    if floater_bbox_ratio is not None and not 0.0 <= floater_bbox_ratio <= 1.0:
        raise ValueError("floater_bbox_ratio must be between 0 and 1")

    from kandinsky3d.ops.mesh import get_oriented_components

    components = get_oriented_components(vertices, faces) if len(faces) else []
    if not components:
        return vertices, faces
    if remove_separated:
        filtered = _remove_box_isolated_components(vertices, faces, components, floater_bbox_ratio)
    else:
        minimum = min_face_ratio * max(map(len, components))
        filtered = torch.cat([faces[group] for group in components if len(group) >= minimum])
    return vertices, filtered


def postprocess_mesh_cuda(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    n_faces: int = 1_500_000,
    fix: bool = True,
    remove_separated_components: bool = False,
    min_face_ratio: float = 0.005,
    floater_bbox_ratio: float | None = None,
    n_rays: int = 1 << 18,
    min_patch_rays: int = 32,
    max_bounces: int = 3,
    ray_seed: int = 42,
    min_vote_margin: int = 4,
    return_orig_mesh: bool = False,
    multiwave_qem: bool = True,
    deadline: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean a decoded hybrid mesh with CUDA repair operations."""

    from kandinsky3d.runtime.mesh_utils import get_default_mesh
    from kandinsky3d.ops.mesh import check_mesh_deadline, simplify

    check_mesh_deadline(deadline, "mesh postprocessing")

    if not isinstance(vertices, torch.Tensor) or not isinstance(faces, torch.Tensor):
        raise TypeError("postprocess_mesh_cuda expects torch tensors")
    if not vertices.is_cuda or not faces.is_cuda:
        raise ValueError("postprocess_mesh_cuda expects CUDA tensors")
    if faces.dtype not in (torch.int32, torch.int64):
        raise TypeError("faces must have dtype int32 or int64")
    if n_faces <= 0:
        raise ValueError("n_faces must be positive")

    if len(vertices) < 3 or len(faces) < 3:
        return get_default_mesh(vertices.device)

    # Sanitize before narrowing indices: an arbitrary int64 index can wrap to
    # an apparently valid int32 value.
    vertices = vertices.double()
    faces = faces.long()
    valid_vertices = torch.isfinite(vertices).all(dim=-1)
    vertices = vertices[valid_vertices]
    valid_faces = ((faces >= 0) & (faces < len(valid_vertices))).all(dim=-1)
    faces = faces[valid_faces]
    faces = faces[valid_vertices[faces].all(dim=-1)]
    faces = (valid_vertices.long().cumsum(dim=0) - 1)[faces].int()
    if len(vertices) < 3 or len(faces) < 3:
        check_mesh_deadline(deadline, "mesh preparation")
        return get_default_mesh(vertices.device)

    filter_final_boxes = remove_separated_components and floater_bbox_ratio is not None
    if not filter_final_boxes:
        vertices, faces = remove_small_separated_components_cuda(
            vertices,
            faces,
            remove_separated=remove_separated_components,
            min_face_ratio=min_face_ratio,
        )
    if len(faces) < 3:
        check_mesh_deadline(deadline, "mesh preparation")
        return get_default_mesh(vertices.device)

    vertex_indices, faces = torch.unique(faces, return_inverse=True)
    vertices = vertices[vertex_indices].float()
    faces = faces.int().reshape(-1, 3)
    check_mesh_deadline(deadline, "mesh preparation")

    if fix and not return_orig_mesh:
        vertices, faces = fill_holes_cuda(vertices, faces)
        check_mesh_deadline(deadline, "hole filling")

    if len(faces) > n_faces and not return_orig_mesh:
        vertices, faces = simplify(
            vertices,
            faces,
            n_faces=int(n_faces),
            max_iters=512,
            deadline=deadline,
            multiwave_qem=multiwave_qem,
        )

    # Test final surfaces: raw FMC can contain thousands of components that
    # disappear during simplification. No earlier size-only filter bypasses
    # the triangle/box protection in this mode.
    if filter_final_boxes:
        vertices, faces = remove_small_separated_components_cuda(
            vertices, faces, floater_bbox_ratio=floater_bbox_ratio
        )
        vertex_indices, faces = torch.unique(faces, return_inverse=True)
        vertices = vertices[vertex_indices]
        faces = faces.int().reshape(-1, 3)
        check_mesh_deadline(deadline, "component filtering")

    if fix:
        vertices, faces = orient_mesh_rays_cuda(
            vertices,
            faces,
            n_rays=n_rays,
            min_patch_rays=min_patch_rays,
            max_bounces=max_bounces,
            ray_seed=ray_seed,
            min_vote_margin=min_vote_margin,
        )
        check_mesh_deadline(deadline, "mesh orientation")
    return vertices, faces
