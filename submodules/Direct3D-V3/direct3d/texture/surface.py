"""Sparse coverage and surface-aware color interpolation on the albedo voxel grid."""

import numpy as np
import torch

from . import TEXTURE_RESOLUTIONS


def coordinates(cell, resolution):
    return torch.stack((cell // (resolution**2), cell // resolution % resolution, cell % resolution), dim=-1)


def closest_bary(tri, point):
    a, b, c = tri.unbind(1)
    e, g = b - a, c - a
    n = torch.cross(e, g, dim=-1)
    den = n.square().sum(1).clamp_min(1.0e-30)
    v = point - a
    u = (torch.cross(v, g, dim=1) * n).sum(1) / den
    w = (torch.cross(e, v, dim=1) * n).sum(1) / den
    bary = torch.stack((1 - u - w, u, w), 1)
    idx = torch.where(bary.amin(1) < 0)[0]
    if len(idx):
        first = tri[idx]
        edges = first.roll(-1, dims=1) - first
        dist = point[idx, None] - first
        t = ((dist * edges).sum(2) / edges.square().sum(2).clamp_min(1.0e-30)).clamp(0, 1)
        which = (dist - t[..., None] * edges).square().sum(2).argmin(1, keepdim=True)
        s = t.gather(1, which)
        fix = torch.zeros_like(bary[idx]).scatter_(1, which, 1 - s).scatter_(1, (which + 1) % 3, s)
        bary[idx] = fix
    return bary


def winner(value, group, n, maximum):
    extreme = value.new_full((n,), -torch.inf if maximum else torch.inf)
    extreme.scatter_reduce_(0, group, value, reduce="amax" if maximum else "amin")
    ix = torch.arange(len(value), device=value.device)
    best = ix.new_full((n,), len(value))
    best.scatter_reduce_(0, group, torch.where(value == extreme[group], ix, len(ix)), reduce="amin")
    return best


def field_stencil(table, owners, grid, normal, resolution):
    bits = torch.tensor([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)], device=grid.device)
    base = grid.floor().long()
    frac = grid - base
    ix = base[:, None] + bits
    ok = ((ix >= 0) & (ix < resolution)).all(-1)
    x, y, z = ix.clamp(0, resolution - 1).unbind(-1)
    ids = table[(x * resolution + y) * resolution + z].long()
    ok &= ids >= 0
    ids = ids.clamp_min(0)
    weights = torch.where(bits.bool(), frac[:, None], 1 - frac[:, None]).prod(-1) * ok
    delta = owners["point"][ids] * resolution - (grid[:, None] + 0.5)
    height = (delta * normal[:, None]).sum(-1)
    neighbor = owners["normal"][ids]
    align = (neighbor * normal[:, None]).sum(-1)
    weights *= (align > 0.35) & (height.abs() < 0.45)
    # Check support before attenuation so a single valid corner still counts.
    supported = weights.sum(1) > 1.0e-8
    # Signed offsets tend to cancel on a smooth surface and add across parallel layers.
    gap = (height + (delta * neighbor).sum(-1)).abs() * 0.5
    error = (gap - 0.0625).clamp_min_(0) + (0.8 - align).clamp_min_(0) * 0.5
    weights /= (1 + (error * 16).square()).square()
    weights /= weights.sum(1, keepdim=True).clamp_min_(1.0e-20)
    return ids, weights, supported


def _surface_candidates(g):
    import direct3d_texture_voxelization as ext

    tri = g.tri
    resolution = g.resolution
    dev = tri.device
    empty = torch.empty(0, device=dev, dtype=torch.long)
    counts = ext.cover(tri, resolution, empty, -1)
    total = int(counts.sum())
    pair_limit = 10_000_000 * (resolution // 256) ** 2
    if total > pair_limit:
        raise ValueError(f"{resolution} surface candidate budget exceeded ({total} > {pair_limit})")
    if total == 0:
        raise ValueError("Mesh produced no active texture voxels")
    pairs = ext.cover(tri, resolution, (counts.cumsum(0) - counts).contiguous(), total).sort().values
    # Legacy kernels store the face ID in the low 32 bits.
    return _candidate_chunks(pairs, getattr(ext, "triangle_bits", 32))


def _candidate_chunks(pairs, bits, chunk_size=2**21):
    # Split only between cells to keep all competing triangles in the same chunk.
    cuts = []
    if len(pairs) > chunk_size:
        starts = (pairs[chunk_size::chunk_size] >> bits) << bits
        cuts = torch.searchsorted(pairs, starts).tolist()
    start = 0
    for end in [*cuts, len(pairs)]:
        if end > start:
            chunk = pairs[start:end]
            yield chunk & ((1 << bits) - 1), chunk >> bits
            start = end


class _BlockTable:
    """Map flat XYZ keys to voxel rows, allocating only occupied 8³ blocks."""

    def __init__(self, keys, resolution):
        self.resolution = resolution
        self.width = resolution // 8
        block, slot = self._split(keys)
        active, rows = torch.unique(block, return_inverse=True)
        self.directory = torch.zeros(self.width**3, dtype=torch.int32, device=keys.device)
        self.directory[active] = torch.arange(1, len(active) + 1, dtype=torch.int32, device=keys.device)
        # Empty blocks share row zero, whose entries are all -1.
        self.blocks = torch.full((len(active) + 1, 512), -1, dtype=torch.int32, device=keys.device)
        self.blocks[rows + 1, slot] = torch.arange(len(keys), dtype=torch.int32, device=keys.device)

    def _split(self, keys):
        # Flat keys near the far corner of a 1536³ grid exceed signed int32.
        k = keys.long()
        r = self.resolution
        x, y, z = k // (r * r), k // r % r, k % r
        block = ((x >> 3) * self.width + (y >> 3)) * self.width + (z >> 3)
        slot = (x & 7) * 64 + (y & 7) * 8 + (z & 7)
        return block, slot

    def __getitem__(self, keys):
        block, slot = self._split(keys)
        return self.blocks[self.directory[block], slot]


def get_owners(g):
    keys, points, normals = [], [], []
    for tid, cell in _surface_candidates(g):
        chunk_keys, chunk_points, chunk_normals = _select_owners(g, tid, cell)
        keys.append(chunk_keys)
        points.append(chunk_points)
        normals.append(chunk_normals)
    return torch.cat(keys), {"point": torch.cat(points), "normal": torch.cat(normals)}


def _select_owners(g, tid, cell):
    bary = torch.empty((len(cell), 3), device=g.tri.device)
    for i in range(0, len(cell), 131072):
        s = slice(i, i + 131072)
        bary[s] = closest_bary(g.tri[tid[s]], (coordinates(cell[s], g.resolution) + 0.5) / g.resolution)
    pos = (g.tri[tid] * bary[:, :, None]).sum(1)
    keys, grp = torch.unique_consecutive(cell, return_inverse=True)
    off = pos * g.resolution - (coordinates(cell, g.resolution) + 0.5)
    near = winner(off.square().sum(1), grp, len(keys), False)
    anchor = g.normal[tid[near[grp]]]
    # Use the lowest face ID for a stable orientation when opposing sheets share a voxel.
    alignment = (g.normal[tid] * anchor).sum(1)
    opposed = alignment < -0.995
    if opposed.any():
        ambiguous = torch.zeros(len(keys), device=grp.device, dtype=torch.bool)
        ambiguous[grp[opposed]] = True
        parallel = ambiguous[grp] & (alignment.abs() > 0.995)
        face = tid[parallel]
        group = grp[parallel]
        first = tid.new_full((len(keys),), len(g.tri))
        first.scatter_reduce_(0, group, face, reduce="amin")
        alternate = g.normal[first.clamp_max(len(g.tri) - 1)]
        anchor = torch.where(ambiguous[grp, None], alternate[grp], anchor)
    depth = (off * anchor).sum(1)
    lateral = (off.square().sum(1) - depth.square()).clamp_min(0).sqrt()
    chosen = winner(depth - 2 * lateral, grp, len(keys), True)
    return keys, pos[chosen], g.normal[tid[chosen]]


def normalize_mesh(mesh):
    """Normalize the longest bounding-box edge without moving the exported mesh."""
    if len(mesh.faces) == 0:
        raise ValueError("Mesh has no triangles")
    low, high = mesh.bounds
    extent = (high - low).max()
    if not np.isfinite(extent) or extent <= 0:
        raise ValueError("Invalid mesh bounds")
    center, scale = (high + low) * 0.5, 0.99999 / extent
    xyz = ((mesh.vertices - center) * scale).astype(np.float32) + np.float32(0.5)
    return np.asarray(xyz)


class Surface:
    """Occupied voxels and their nearest oriented surface samples."""

    def __init__(self, mesh, device, resolution=1024):
        if type(resolution) is not int or resolution not in TEXTURE_RESOLUTIONS:
            raise ValueError(f"Texture resolution must be one of {TEXTURE_RESOLUTIONS}, got {resolution!r}.")
        self.resolution = resolution
        self.mesh = mesh
        self.xyz = normalize_mesh(mesh)
        self.tri = torch.as_tensor(self.xyz[mesh.faces], device=device)
        a, b, c = self.tri.unbind(1)
        cross = torch.cross(b - a, c - a, dim=1)
        self.normal = cross / cross.norm(dim=1, keepdim=True).clamp_min(1e-30)
        keys, self.owners = get_owners(self)
        self.coords = coordinates(keys, self.resolution)
        self.table = _BlockTable(keys, self.resolution)

    def interpolate(self, colors, faces, bary):
        """Evaluate fitted, display-space RGB at texel centers on the original triangles."""
        points = (self.tri[faces] * bary[..., None]).sum(1)
        grid = points * self.resolution - 0.5
        ids, weights, ok = field_stencil(
            self.table, self.owners, grid, self.normal[faces], self.resolution
        )
        rgb = (colors[ids] * weights[..., None]).sum(1)
        # A nearby sheet can own all eight corners of a thin part.
        missing = torch.where(~ok)[0]
        if len(missing):
            rgb[missing], ok[missing] = _recover_surface(
                self.table, self.owners, colors, grid[missing],
                self.normal[faces[missing]], self.resolution,
            )
        return rgb, ok


def _recover_surface(table, owners, colors, grid, normal, resolution):
    """Recover unsupported texels from nearby, similarly oriented surface samples."""
    axis = torch.arange(-2, 3, device=grid.device)
    offsets = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).view(-1, 3)
    rgb = colors.new_empty((len(grid), colors.shape[1]))
    ok = torch.empty(len(grid), dtype=torch.bool, device=grid.device)
    # Limit the scratch space even if the entire query lies on a thin sheet.
    for start in range(0, len(grid), 4096):
        sl = slice(start, start + 4096)
        p = grid[sl, None] + 0.5
        cells = p.floor().long() + offsets
        inside = ((cells >= 0) & (cells < resolution)).all(-1)
        x, y, z = cells.clamp_(0, resolution - 1).unbind(-1)
        ids = table[(x * resolution + y) * resolution + z].long()
        valid = inside & (ids >= 0)
        ids.clamp_min_(0)
        delta = owners["point"][ids] * resolution - p
        other = owners["normal"][ids]
        align = (other * normal[sl, None]).sum(-1)
        height = (delta * normal[sl, None]).sum(-1)
        distance2 = delta.square().sum(-1)
        valid &= (distance2 <= 8) & (align > 0) & (height.abs() < 0.45)
        # Penalize distance to both tangent planes, especially at a crease.
        cost = distance2 + 4 * (height.square() + (delta * other).sum(-1).square()) + 2 * (1 - align)
        cost.masked_fill_(~valid, 1e4)
        weights = ((cost.amin(1, keepdim=True) - cost) * 2).exp_() * valid
        total = weights.sum(1, keepdim=True)
        rgb[sl] = (colors[ids] * (weights / total.clamp_min(1))[..., None]).sum(1)
        ok[sl] = total[:, 0] > 0
    missing = torch.where(~ok)[0]
    if len(missing):
        rgb[missing], ok[missing] = masked_trilinear(table, colors, grid[missing], resolution)
    return rgb, ok


def masked_trilinear(table, colors, grid, resolution):
    """Trilinear fallback at voxel-center coordinates. A negative table entry is empty."""
    bits = grid.new_tensor([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], dtype=torch.long)
    base = grid.floor().long()
    frac = (grid - base)[:, None]
    corners = (base[:, None] + bits).clamp(0, resolution - 1)
    x, y, z = corners.unbind(-1)
    ids = table[(x * resolution + y) * resolution + z].long()
    weights = torch.where(bits.bool(), frac, 1 - frac).prod(-1) * (ids >= 0)
    total = weights.sum(1, keepdim=True)
    rgb = (colors[ids.clamp_min(0)] * weights[..., None]).sum(1)
    return rgb / total.clamp_min(1e-8), total[:, 0] > 1e-8
