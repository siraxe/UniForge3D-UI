"""Sparse decoding and field repair for the hybrid VAE.

The decoder finds the occupied voxels that contribute to each query, evaluates
the field at unique corners, then builds the cell-to-corner map for FMC.
Detail meshes also use a graph cut to close gaps. Only cells that pass the
local geometry and topology checks are appended to the original field.
"""

from collections import Counter, deque
from functools import lru_cache
from pathlib import Path
import itertools
import logging
import math
import time

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from kandinsky3d.nn.layers.embeddings import get_positional_encoding
from kandinsky3d.ops import sparse
from kandinsky3d.utils.torch_utils import cuda_workspace


# Sorted lattice support and sparse upsampler tiles


@triton.jit
def _encode_corners(queries, table, output, n, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, channel = index // 69, index % 69
    feature = tl.maximum(channel - 3, 0)
    axis = tl.where(channel < 3, channel, feature // 22)
    pos = tl.load(queries + 3 * row + axis, row < n, other=0.0)
    offset = ((pos + 1.0) * 1024.0).to(tl.int32)
    value = tl.load(table + offset * 22 + feature % 22, row < n, other=0.0)
    tl.store(output + index, tl.where(channel < 3, pos, value), row < n)


def coordinate_table(device):
    x = torch.arange(2049, device=device, dtype=torch.float32) / 1024 - 1
    return get_positional_encoding(x[:, None], features=22, scale=2048, logspace=True).half().contiguous()


def encode_corners(queries, table):
    output = queries.new_empty((len(queries), 69), dtype=torch.float16)
    _encode_corners[(triton.cdiv(output.numel(), 256),)](queries, table, output, len(queries), 256)
    return output


@triton.jit
def _certify(border, page, lut, stencil, flags, ties, FINE: tl.constexpr):
    row = tl.program_id(0)
    x = ((tl.load(border + row * 3) + 1.0) * FINE).to(tl.int32)
    y = ((tl.load(border + row * 3 + 1) + 1.0) * FINE).to(tl.int32)
    z = ((tl.load(border + row * 3 + 2) + 1.0) * FINE).to(tl.int32)
    parity = ((x % 2) * 2 + y % 2) * 2 + z % 2
    lane = tl.arange(0, 128)
    start = (128 * parity + lane) * 4
    dx = tl.load(stencil + start).to(tl.int32)
    dy = tl.load(stencil + start + 1).to(tl.int32)
    dz = tl.load(stencil + start + 2).to(tl.int32)
    distance = tl.load(stencil + start + 3).to(tl.int32)
    u, v, w = x // 2 + dx, y // 2 + dy, z // 2 + dz
    valid = (distance < 27) & (u >= 0) & (u < FINE) & (v >= 0) & (v < FINE) & (w >= 0) & (w < FINE)
    key = ((u // 8) * (FINE // 8) + v // 8) * (FINE // 8) + w // 8
    block = tl.load(page + key, valid, other=-1)
    addr = block * 512 + (u % 8 * 8 + v % 8) * 8 + w % 8
    idx = tl.load(lut + addr, block >= 0, other=-1)
    ranks = tl.cumsum((idx >= 0).to(tl.int32))
    last = tl.min(tl.where((idx >= 0) & (ranks == 32), distance, 100), 0)
    next_dist = tl.min(tl.where((idx >= 0) & (ranks == 33), distance, 101), 0)
    tied = last == next_dist
    tl.atomic_or(
        flags + idx, 1, (idx >= 0) & ((distance < last) | (~tied & (distance == last))), sem="relaxed"
    )
    ambiguous = (idx >= 0) & tied & (distance == last)
    i = tl.cumsum(ambiguous.to(tl.int32)) - 1
    tl.store(ties + row * 24 + i, idx, ambiguous)
    count = tl.sum(ambiguous.to(tl.int32), 0)
    tl.store(ties + row * 24 + lane, -1, (lane >= count) & (lane < 24))


@triton.jit
def _unresolved(ties, flags, need, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lane = tl.arange(0, BLOCK)
    idx = tl.load(ties + row * 24 + lane, lane < 24, other=-1)
    used = tl.load(flags + idx, idx >= 0, other=1)
    tl.store(need + row, tl.min(used, 0) == 0)


@triton.jit
def _interval(p, q, flags, keep, n, m, first, last, F: tl.constexpr, LOWER: tl.constexpr, B: tl.constexpr):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    axis = tl.arange(0, 4)
    stride = 2 * F + 1
    unit = stride * stride + stride + 1
    powers = tl.where(axis == 0, stride * stride, tl.where(axis == 1, stride, tl.where(axis == 2, 1, 0))).to(
        tl.int64
    )
    lo = tl.sum(((tl.load(first + axis, axis < 3, 0.0) + 1.0) * F).to(tl.int64) * powers, 0)
    hi = tl.sum(((tl.load(last + axis, axis < 3, 0.0) + 1.0) * F).to(tl.int64) * powers, 0)
    if tl.program_id(1) == 0:
        src = p
        size = n
    else:
        src = q
        size = m
    x = ((tl.load(src + 3 * idx, idx < size, 0.0) + 1.0) * F).to(tl.int64)
    y = ((tl.load(src + 3 * idx + 1, idx < size, 0.0) + 1.0) * F).to(tl.int32)
    z = ((tl.load(src + 3 * idx + 2, idx < size, 0.0) + 1.0) * F).to(tl.int32)
    key = (x * stride + y) * stride + z - LOWER * unit
    if tl.program_id(1) == 0:
        tl.store(flags + idx, ((key >= lo) & (key <= hi)).to(tl.int32), idx < n)
    else:
        tl.store(keep + idx, (key - 5 * unit < lo) | (key + 5 * unit > hi), idx < m)


def _make_stencil():
    rows = []
    for parity in itertools.product(range(2), repeat=3):
        members = []
        for offset in itertools.product(range(-3, 4), repeat=3):
            distance = sum((2 * v + 1 - bit) ** 2 for v, bit in zip(offset, parity))
            if distance < 27:
                members.append((distance, offset))
        # Equal-distance shells have at most 24 entries for this radius.
        assert max(Counter(d for d, _ in members).values()) <= 24
        entries = [(*offset, distance) for distance, offset in sorted(members)]
        rows.append(entries + [(0, 0, 0, 100)] * (128 - len(entries)))
    return rows


_STENCIL = _make_stencil()


class CornerSupport:
    """Object-local lookup for unique occupied voxel centers and sorted FMC corners."""

    def __init__(self, coords, fine_res):
        self.tree = None
        self.page = torch.full(((fine_res // 8) ** 3,), -1, device=coords.device, dtype=torch.int32)
        x, y, z = coords[:, -3:].int().unbind(1)
        scale = fine_res // 8
        keys = ((x // 8) * scale + y // 8) * scale + z // 8
        self.page[keys] = 1
        active = (self.page >= 0).nonzero().flatten()
        self.page[active] = torch.arange(len(active), device=coords.device, dtype=torch.int32)
        addr = self.page[keys] * 512 + (x % 8 * 8 + y % 8) * 8 + z % 8
        self.lut = torch.full((len(active) * 512,), -1, device=coords.device, dtype=torch.int32)
        self.lut[addr] = torch.arange(len(coords), device=coords.device, dtype=torch.int32)
        self.stencil = torch.tensor(_STENCIL, device=coords.device, dtype=torch.int8)

    def mark_ties(self, queries, points, used, radius):
        if self.tree is None:
            sparse._init()
            self.tree = sparse._libsparse._CornerSupportTree(sparse.normalize_points(points))
        normalized = sparse.normalize_points(queries)
        self.tree.mark(normalized, used, radius / 2)


def corner_support(queries, sorted_queries, points, index, fine_res, grid_res, radius):
    # Every active voxel contributes a witness inside its interval. The stencil
    # resolves unique nearest neighbors at the boundary. An uncovered tie at
    # rank 32 must use the original BVH traversal to retain its exact ordering.
    if not len(queries):
        return torch.empty(0, device=points.device, dtype=torch.int64)
    used = torch.empty(len(points), device=points.device, dtype=torch.int32)
    keep = torch.empty(len(queries), device=points.device, dtype=torch.bool)
    _interval[(triton.cdiv(max(len(points), len(queries)), 512), 2)](
        points,
        queries,
        used,
        keep,
        len(points),
        len(queries),
        sorted_queries[0],
        sorted_queries[-1],
        fine_res,
        int(fine_res == grid_res),
        512,
    )
    border = queries[keep]
    if len(border):
        need = torch.empty(len(border), device=points.device, dtype=torch.bool)
        ties = torch.empty((len(border), 24), device=points.device, dtype=torch.int32)
        _certify[(len(border),)](
            border, index.page, index.lut, index.stencil, used, ties, fine_res, num_warps=4
        )
        _unresolved[(len(border),)](ties, used, need, 32, num_warps=1)
        remaining = border[need]
        if len(remaining):
            index.mark_ties(remaining, points, used, radius)
    return used.nonzero().flatten()


@triton.jit(do_not_specialize=["N", "R", "P"])
def _members(
    xyz,
    counts,
    ends,
    keys,
    N,
    W: tl.constexpr,
    R,
    S: tl.constexpr,
    P,
    WRITE: tl.constexpr,
    B: tl.constexpr,
):
    idx = tl.program_id(0) * B + tl.arange(0, B)
    x = tl.load(xyz + idx * W + 1, idx < N, 0)
    y = tl.load(xyz + idx * W + 2, idx < N, 0)
    z = tl.load(xyz + idx * W + 3, idx < N, 0)
    # Interior voxels belong to one tile; halo voxels can occur in two tiles per axis.
    ax = tl.maximum(x - P, 0) // S
    bx = tl.minimum((x + P) // S, R - 1)
    ay = tl.maximum(y - P, 0) // S
    by = tl.minimum((y + P) // S, R - 1)
    az = tl.maximum(z - P, 0) // S
    bz = tl.minimum((z + P) // S, R - 1)
    count = (bx - ax + 1) * (by - ay + 1) * (bz - az + 1)
    if WRITE:
        offset = tl.load(ends + idx, idx < N, 0) - count
        for code in tl.static_range(8):
            dx = code // 4
            dy = code // 2 % 2
            dz = code % 2
            tile = ((ax + dx) * R + ay + dy) * R + az + dz
            use = (ax + dx <= bx) & (ay + dy <= by) & (az + dz <= bz)
            shift = (dx * (by - ay + 1) + dy) * (bz - az + 1) + dz
            tl.store(keys + offset + shift, (tile.to(tl.int64) << 32) | idx, (idx < N) & use)
    else:
        tl.store(counts + idx, count, idx < N)


def run_tiles(h, blocks, tiles_per_axis, size, pad):
    count = torch.empty(len(h.coords), device=h.device, dtype=torch.int32)
    grid = (triton.cdiv(len(count), 256),)
    args = (len(count), h.coords.stride(0), tiles_per_axis, size, pad)
    _members[grid](h.coords, count, count, count, *args, False, 256)
    ends = count.cumsum(0, dtype=torch.int32)
    keys = torch.empty(int(ends[-1]), device=h.device, dtype=torch.long)
    _members[grid](h.coords, count, ends, keys, *args, True, 256)
    keys = keys.sort().values
    boundaries = torch.arange(tiles_per_axis**3 + 1, device=h.device, dtype=torch.long) << 32
    offsets = torch.searchsorted(keys, boundaries).tolist()
    indexes = keys.int()
    output = torch.empty_like(h.feats)
    for tile, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if start == end:
            continue
        idx = indexes[start:end]
        coords = h.coords[idx]
        x, y, z = (coords[:, 1:] // size).unbind(1)
        core = (((x * tiles_per_axis + y) * tiles_per_axis + z) == tile).nonzero().flatten()
        if len(core):
            layout = [slice(0, end - start)] if h.shape[0] == 1 else None
            sub = type(h)(h.feats[idx], coords, h.shape, layout=layout)
            for block in blocks:
                sub = block(sub, res=tiles_per_axis * size)
            output[idx[core]] = sub.feats[core]
    return output, None


# Fused lattice attention


@triton.jit
def _key(p, row, fine: tl.constexpr):
    stride = 2 * fine + 1
    x = ((tl.load(p + 3 * row) + 1) * fine).to(tl.int64)
    y = ((tl.load(p + 3 * row + 1) + 1) * fine).to(tl.int32)
    z = ((tl.load(p + 3 * row + 2) + 1) * fine).to(tl.int32)
    return (x * stride + y) * stride + z


@triton.jit
def _windows(p, q, n, m, bounds, step, fine: tl.constexpr):
    chunk, end = tl.program_id(0), tl.program_id(1)
    row = tl.minimum((chunk + end) * step - end, m - 1)
    stride = 2 * fine + 1
    halo = 5 * (stride * stride + stride + 1)
    target = _key(q, row, fine) + tl.where(end == 0, -halo, halo + 1)
    lo, hi = 0, n
    while lo < hi:
        mid = lo + (hi - lo) // 2
        below = _key(p, mid, fine) < target
        lo, hi = tl.where(below, mid + 1, lo), tl.where(below, hi, mid)
    tl.store(bounds + 2 * chunk + end, lo)


class FusedLattice:
    """Object-local bitmap, support slices, and projected relative offsets."""

    @classmethod
    def from_field(cls, field, coords):
        sparse._init()
        index = cls()
        index.f, index.device = field.fine_res, coords.device
        radius = 3 * (1 - 1e-6) * np.sqrt(3) / index.f
        index.bits, index.base, index.table, invalid = sparse._libsparse._lattice_index(
            coords.contiguous(),
            field.field_attn_weights.float().contiguous(),
            field.pcd_scale,
            radius,
        )
        if invalid.item():
            return None
        # The fourth byte is the validity sentinel. Entries are in distance order.
        index.stencil = torch.tensor(
            [[(*r[:3], 0 if r[3] < 27 else 127) for r in st] for st in _STENCIL],
            dtype=torch.int8,
            device=index.device,
        )
        return index

    def windows(self, queries, points, chunk_size):
        chunks = triton.cdiv(len(queries), chunk_size)
        if not chunks:
            return []
        bounds = torch.empty((chunks, 2), dtype=torch.int32, device=self.device)
        _windows[(chunks, 2)](
            points, queries, len(points), len(queries), bounds, chunk_size, self.f, num_warps=1
        )
        return [slice(lo, hi) for lo, hi in bounds.tolist()]

    def attend(self, x, start, pos, q, k, v):
        # The table belongs to this field and this extraction. K and V are
        # separate views of one projection and retain their original row stride.
        return sparse._libsparse._lattice_attention(
            x.contiguous(),
            self.stencil,
            self.bits,
            self.base,
            start,
            pos.contiguous(),
            q.contiguous(),
            k,
            v,
            self.table,
        )


def field_support(vae, coords, points, queries, grid, chunk_size):
    """Return one exact support set per query chunk for the supported lattice geometry."""
    if (
        vae.dtype != torch.float16
        or vae.fine_res not in (512, 1024)
        or grid not in (vae.fine_res, 2 * vae.fine_res)
        or vae.field.field_attn_k != 32
    ):
        return None, None, None
    table = coordinate_table(coords.device)
    # The CUDA bitmap uses the detail model's 1024-cell lattice.
    if vae.fine_res == 1024 and vae.rep_config.get("fused_lattice_lookup", True):
        index = FusedLattice.from_field(vae.field, coords)
        if index is not None:
            return index, deque(index.windows(queries, points, chunk_size)), table
    index = CornerSupport(coords, vae.fine_res)
    radius = 3 * (1 - 1e-6) * np.sqrt(3) / vae.fine_res
    support = deque(
        corner_support(chunk, chunk, points, index, vae.fine_res, grid, radius)
        for chunk in queries.split(chunk_size)
    )
    return None, support, table


# FMC corner indexing


@triton.jit
def _mark(coords, bitmap, n_cells, row_stride: tl.constexpr, grid: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    coord = coords + row * row_stride + 1
    x = 2 * tl.load(coord, row < n_cells, 0).to(tl.int64)
    y = 2 * tl.load(coord + 1, row < n_cells, 0).to(tl.int64)
    z = 2 * tl.load(coord + 2, row < n_cells, 0).to(tl.int64)
    valid = (row < n_cells) & (x >= 0) & (x < grid) & (y >= 0) & (y < grid) & (z >= 0) & (z < grid)
    x, y, z = x.to(tl.int32), y.to(tl.int32), z.to(tl.int32)
    words_per_row = (grid + 32) // 32
    # The eight subcells of a macrocell touch 3x3 rows of three consecutive z bits.
    for dx in tl.static_range(3):
        for dy in tl.static_range(3):
            word = ((x + dx) * (grid + 1) + y + dy) * words_per_row + z // 32
            tl.atomic_or(bitmap + word, 7 << (z % 32), valid, sem="relaxed")
            tl.atomic_or(bitmap + word + 1, 1, valid & (z % 32 == 30), sem="relaxed")


@triton.jit
def _rank_blocks(bitmap, local_ranks, totals, n_words, block: tl.constexpr):
    group = tl.program_id(0)
    i = group * block + tl.arange(0, block)
    count = libdevice.popc(tl.load(bitmap + i, i < n_words, 0))
    tl.store(local_ranks + i, tl.cumsum(count) - count, i < n_words)
    tl.store(totals + group, tl.sum(count, 0))


@triton.jit
def _word_rank(i, valid, local_ranks, prefix, rank_block: tl.constexpr):
    before = tl.load(prefix + i // rank_block - 1, valid & (i >= rank_block), 0)
    return before + tl.load(local_ranks + i, valid, 0).to(tl.int32)


@triton.jit
def _emit_keys(
    bitmap,
    local_ranks,
    prefix,
    keys,
    n_words,
    grid: tl.constexpr,
    block: tl.constexpr,
    rank_block: tl.constexpr,
):
    i = tl.program_id(0) * block + tl.arange(0, block)
    bits = tl.load(bitmap + i, i < n_words, 0).to(tl.uint32)
    rank = _word_rank(i, i < n_words, local_ranks, prefix, rank_block)
    words_per_row = (grid + 32) // 32
    key = (i // words_per_row).to(tl.int64) * (grid + 1) + (i % words_per_row) * 32
    while tl.max((bits != 0).to(tl.int32), axis=0) != 0:
        bit = libdevice.ffs(bits.to(tl.int32)) - 1
        tl.store(keys + rank, key + bit, bits != 0)
        rank += 1
        bits = bits & (bits - 1)


@triton.jit
def _map_cells(
    cubes,
    bitmap,
    local_ranks,
    prefix,
    out,
    n_indices: tl.int64,
    grid: tl.constexpr,
    block: tl.constexpr,
    rank_block: tl.constexpr,
):
    i = tl.program_id(0).to(tl.int64) * block + tl.arange(0, block)
    cell = tl.load(cubes + i // 8, i < n_indices, 0)
    corner = (i % 8).to(tl.int32)
    x = (cell // (grid * grid)).to(tl.int32) + corner // 4
    y = (cell // grid % grid).to(tl.int32) + corner // 2 % 2
    z = (cell % grid).to(tl.int32) + corner % 2
    word = (x * (grid + 1) + y) * ((grid + 32) // 32) + z // 32
    valid = i < n_indices
    bits = tl.load(bitmap + word, valid, 0).to(tl.uint32)
    lower_bits = (1 << (z % 32)).to(tl.uint32) - 1
    rank = _word_rank(word, valid, local_ranks, prefix, rank_block)
    tl.store(out + i, rank + libdevice.popc((bits & lower_bits).to(tl.int32)), valid)


def packed_fmc_corners(coords, cubes, grid):
    """Expand [batch,x,y,z] macrocells whose eight subcells generated the sorted cube keys."""
    n_words = (grid + 1) ** 2 * ((grid + 32) // 32)
    device = cubes.device
    rank_block = 512  # At most 16384 bits per block, so local ranks fit in int16.
    n_blocks = triton.cdiv(n_words, rank_block)
    bitmap = torch.zeros(n_words, device=device, dtype=torch.int32)
    if len(coords):
        _mark[(triton.cdiv(len(coords), 128),)](coords, bitmap, len(coords), coords.stride(0), grid, 128)
    local_ranks = torch.empty(n_words, device=device, dtype=torch.int16)
    counts = torch.empty(n_blocks, device=device, dtype=torch.int32)
    _rank_blocks[(n_blocks,)](bitmap, local_ranks, counts, n_words, rank_block)
    prefix = counts.cumsum(0, dtype=torch.int32)
    keys = torch.empty(int(prefix[-1]), device=device, dtype=torch.int64)
    _emit_keys[(triton.cdiv(n_words, 128),)](
        bitmap, local_ranks, prefix, keys, n_words, grid, 128, rank_block
    )
    # Allow for the int32 map, its int64 expansion and native FMC temporaries.
    # Otherwise defer mapping until we know which cells cross the surface.
    if len(cubes) * 8 * 8 * 3 > cuda_workspace(device):
        return keys, None
    ranks = torch.empty((len(cubes), 8), device=device, dtype=torch.int32)
    if ranks.numel():
        _map_cells[(triton.cdiv(ranks.numel(), 256),)](
            cubes, bitmap, local_ranks, prefix, ranks, ranks.numel(), grid, 256, rank_block
        )
    return keys, ranks


def surface_cube_indices(cubes, corners, values, grid, iso):
    """Keep only cubes crossing the isosurface, in the original global FMC order."""
    from kandinsky3d.ops.grid import cell_keys_to_corner_keys

    active = []
    for chunk in cubes.split(1 << 20):
        keys = cell_keys_to_corner_keys(chunk, grid)
        ids = torch.searchsorted(corners, keys, out_int32=True)
        inside = values[ids] < iso
        crossing = inside.any(dim=1) & ~inside.all(dim=1)
        active.append(ids[crossing][:, [0, 4, 3, 7, 1, 5, 2, 6]])
    return torch.cat(active)


def fmc_corner_indices(sp_coords, cubes, cube_res, eval_grid_res, fast_fmc):
    from kandinsky3d.ops.grid import cell_keys_to_corner_keys

    # Bound corner expansion and sorting: 8 corners/cell can exceed CUB's int32 item limit.
    cell_chunk = 1 << 22
    if (
        fast_fmc
        and cube_res == 2
        and eval_grid_res == 2048
        and len(cubes) > cell_chunk
        and sp_coords.dtype == torch.int32
        and sp_coords.is_contiguous()
        and len(sp_coords) * 27 < 2**31
    ):
        return packed_fmc_corners(sp_coords, cubes, eval_grid_res)
    if len(cubes) <= cell_chunk:
        ck = cell_keys_to_corner_keys(cubes, eval_grid_res)
        corners = ck.unique(sorted=True)
        cube2vidx = torch.searchsorted(corners, ck)[:, [0, 4, 3, 7, 1, 5, 2, 6]]
        del ck
    else:
        # Same used-corner bitmap as hybrid_vae_rel; keep global keys int64.
        corner_used = torch.zeros((eval_grid_res + 1) ** 3, dtype=torch.bool, device=cubes.device)
        for chunk in cubes.split(cell_chunk):
            ck = cell_keys_to_corner_keys(chunk, eval_grid_res)
            corner_used[ck.reshape(-1)] = True
            del ck
        corners = corner_used.nonzero(as_tuple=False).reshape(-1)
        del corner_used
        cube2vidx = torch.empty((len(cubes), 8), dtype=torch.int64, device=cubes.device)
        for start in range(0, len(cubes), cell_chunk):
            ck = cell_keys_to_corner_keys(cubes[start : start + cell_chunk], eval_grid_res)
            cube2vidx[start : start + cell_chunk] = torch.searchsorted(corners, ck)[
                :, [0, 4, 3, 7, 1, 5, 2, 6]
            ]
            del ck
    return corners, cube2vidx


# Exposed macro-cell faces


@triton.jit
def _exposed(coords, occupancy, flags, n, row_stride, axis_stride, side: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    direction = tl.program_id(1)
    valid = row < n
    base = coords + row.to(tl.int64) * row_stride
    x = tl.load(base, valid, 0).to(tl.int32)
    y = tl.load(base + axis_stride, valid, 0).to(tl.int32)
    z = tl.load(base + 2 * axis_stride, valid, 0).to(tl.int32)

    axis = direction // 2
    delta = 1 - 2 * (direction % 2)
    x += tl.where(axis == 0, delta, 0)
    y += tl.where(axis == 1, delta, 0)
    z += tl.where(axis == 2, delta, 0)
    inside = (x >= 0) & (x < side) & (y >= 0) & (y < side) & (z >= 0) & (z < side)
    present = tl.load(occupancy + (x * side + y) * side + z, valid & inside, 0)
    tl.store(flags + direction.to(tl.int64) * n + row, ~present, valid)


@triton.jit
def _faces(
    coords,
    exposed,
    out,
    length,
    n,
    row_stride,
    axis_stride,
    grid: tl.constexpr,
    q: tl.constexpr,
    block: tl.constexpr,
):
    idx = tl.program_id(0) * block + tl.arange(0, block)
    valid = idx < length
    code = tl.load(exposed + idx, valid, 0)
    direction = (code // n).to(tl.int32)
    base = coords + (code % n) * row_stride
    x = q * tl.load(base, valid, 0)
    y = q * tl.load(base + axis_stride, valid, 0)
    z = q * tl.load(base + 2 * axis_stride, valid, 0)
    axis = direction // 2
    high = (q - 1) * (1 - direction % 2)
    for corner in tl.static_range(q * q):
        u, v = corner // q, corner % q
        xx = x + tl.where(axis == 0, high, u)
        yy = y + tl.where(axis == 0, u, tl.where(axis == 1, high, v))
        zz = z + tl.where(axis == 2, high, v)
        face = ((xx * grid + yy) * grid + zz) * 6 + direction
        tl.store(out + idx.to(tl.int64) * (q * q) + corner, face, valid)


def exposed_face_codes(macro_cells, occupancy, grid, q):
    """Emit the fine-cell faces covering each exposed macro face, grouped by direction then input row."""
    n = len(macro_cells)
    block = 256
    flags = torch.empty(6 * n, dtype=torch.bool, device=macro_cells.device)
    strides = macro_cells.stride()
    _exposed[(triton.cdiv(n, block), 6)](macro_cells, occupancy, flags, n, *strides, grid // q, block)
    exposed = torch.nonzero(flags).flatten()
    del flags
    faces = macro_cells.new_empty(q * q * len(exposed))
    if len(exposed):
        _faces[(triton.cdiv(len(exposed), block),)](
            macro_cells, exposed, faces, len(exposed), n, *strides, grid, q, block
        )
    return faces


# Field validation


@triton.jit
def _check_macro(macro, flags, n, row_stride, axis_stride, side: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0) * block + tl.arange(0, block)
    valid = tl.full((block,), 1, tl.int1)
    for axis in tl.static_range(3):
        value = tl.load(macro + row.to(tl.int64) * row_stride + axis * axis_stride, row < n, 0)
        valid = valid & (value >= 0) & (value < side)
    tl.store(flags + tl.program_id(0), tl.min(valid.to(tl.int32), 0))


@triton.jit
def _check_samples(
    keys, values, flags, n, key_stride, value_stride, limit: tl.constexpr, iso, block: tl.constexpr
):
    row = tl.program_id(0) * block + tl.arange(0, block)
    idx = row.to(tl.int64)
    key = tl.load(keys + idx * key_stride, row < n, 0)
    prior = tl.load(keys + (idx - 1) * key_stride, (row > 0) & (row < n), -1)
    sample = tl.load(values + idx * value_stride, row < n, 0.0)
    valid = (key >= 0) & (key < limit) & (key > prior)
    valid = valid & (tl.abs(sample) <= 3.4028234663852886e38) & (sample != iso)
    tl.store(flags + tl.program_id(0), tl.min(((row >= n) | valid).to(tl.int32), 0))


def valid_field(macro, keys, values, grid, iso, q):
    if max(len(macro), len(keys)) >= 2**31:
        return False
    block = 1024
    macro_blocks = triton.cdiv(len(macro), block)
    sample_blocks = triton.cdiv(len(keys), block)
    flags = torch.empty(macro_blocks + sample_blocks, device=macro.device, dtype=torch.uint8)
    _check_macro[(macro_blocks,)](macro, flags, len(macro), *macro.stride(), grid // q, block)
    _check_samples[(sample_blocks,)](
        keys,
        values,
        flags[macro_blocks:],
        len(keys),
        keys.stride(0),
        values.stride(0),
        (grid + 1) ** 3,
        iso,
        block,
    )
    return bool(flags.all())


# Provisional corner signs


@triton.jit
def _guess(
    representatives,
    chosen,
    corners,
    old_keys,
    old_values,
    page,
    distances,
    labels,
    size,
    nold,
    grid: tl.constexpr,
    iso: tl.constexpr,
    b: tl.constexpr,
):
    row = tl.program_id(0) * b + tl.arange(0, b)
    idx = tl.load(chosen + row, row < size, 0)
    rep = tl.load(representatives + idx, row < size, 0)
    key = tl.load(corners + rep, row < size, 0)
    x = key // ((grid + 1) * (grid + 1))
    y = key // (grid + 1) % (grid + 1)
    z = key % (grid + 1)
    direction = tl.arange(0, 8)[None, :]
    free = row < size
    sign = tl.full((b,), 1, tl.int32)
    # Match distance priority first, then the signed axis order within each radius.
    for it in range(14):
        if tl.sum(free.to(tl.int32), 0) > 0:
            delta = tl.load(distances + it)
            step = tl.where(direction % 2 == 0, delta, -delta)
            xx = x[:, None] + tl.where(direction // 2 == 0, step, 0)
            yy = y[:, None] + tl.where(direction // 2 == 1, step, 0)
            zz = z[:, None] + tl.where(direction // 2 == 2, step, 0)
            active = (
                free[:, None]
                & (direction < 6)
                & (xx >= 0)
                & (xx <= grid)
                & (yy >= 0)
                & (yy <= grid)
                & (zz >= 0)
                & (zz <= grid)
            )
            wanted = (xx * (grid + 1) + yy) * (grid + 1) + zz
            page_id = wanted // 65536
            l = tl.load(page + page_id, active, 0).to(tl.int32)
            h = tl.load(page + page_id + 1, active, 0).to(tl.int32)
            # Strictly increasing integral keys put at most 65536 in a page.
            for j in tl.range(17):
                work = l < h
                mid = l + (h - l) // 2
                value = tl.load(old_keys + mid, work, 0)
                l = tl.where(work & (value < wanted), mid + 1, l)
                h = tl.where(work & (value >= wanted), mid, h)
            hit = active & (l < nold) & (tl.load(old_keys + l, active & (l < nold), -1) == wanted)
            positive = tl.load(old_values + l, hit, 0) > iso
            best = tl.min(tl.where(hit, direction * 2 + positive.to(tl.int32), 16), 1)
            sign = tl.where(best < 16, tl.where(best % 2 == 1, 1, -1), sign)
            free = free & (best == 16)
    tl.store(labels + idx, sign, row < size)


def classify(representatives, chosen, corners, old_keys, old_values, labels, grid, iso):
    page_size = 65536
    offsets = (
        torch.arange(
            1 + triton.cdiv((grid + 1) ** 3, page_size),
            device=old_keys.device,
            dtype=torch.int64,
        )
        * page_size
    )
    pages = torch.searchsorted(old_keys, offsets, out_int32=True)
    distances = old_keys.new_tensor([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    _guess[(triton.cdiv(len(chosen), 16),)](
        representatives,
        chosen,
        corners,
        old_keys,
        old_values,
        pages,
        distances,
        labels,
        len(chosen),
        len(old_keys),
        grid,
        iso,
        16,
    )


# Two-pass cell repair

CORNERS = ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1))

DIRECTIONS = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))

FACES = ((1, 2, 6, 5), (0, 4, 7, 3), (3, 7, 6, 2), (0, 1, 5, 4), (4, 5, 6, 7), (0, 3, 2, 1))

CHUNK = 262144


class CellRepairError(RuntimeError):
    def __init__(self, status, message, **details):
        self.report = dict(status=status, message=message, **details)
        super().__init__(f"cell repair {status}: {message}; {details}")


def prepare_fmc_or_skip(macro, old_keys, positions, values, cube2vidx, grid, iso, *, q=2):
    """Keep the original FMC field when optional cell repair is rejected."""
    try:
        return prepare_fmc(macro, old_keys, positions, values, cube2vidx, grid, iso, q=q)
    except CellRepairError as error:
        # prepare_fmc only appends new tensors; it never edits the original field.
        report = dict(status="skipped", reason=error.report)
        logging.getLogger(__name__).warning(
            "Cell repair skipped; continuing with original FMC field: %s",
            error,
        )
        return positions, values, cube2vidx, report


class Budget:
    """Bound temporary host and device allocations during optional repair."""

    def __init__(self, device):
        self.device = device
        self.estimates = {}

    def capacity(self, host=False):
        if host:
            import psutil

            available = psutil.virtual_memory().available
            if not Path("/proc/self/cgroup").exists():
                return int(available) * 19 // 20
            # Respect a container's limit even when /proc describes the entire host.
            group = next(
                (
                    s.split(":", 2)[2]
                    for s in Path("/proc/self/cgroup").read_text().splitlines()
                    if s.startswith("0::")
                ),
                "/",
            )
            root = Path("/sys/fs/cgroup") / group.lstrip("/")
            for directory in (root, *root.parents):
                if directory == Path("/sys/fs"):
                    break
                limit = directory / "memory.max"
                if limit.exists() and limit.read_text().strip() != "max":
                    available = min(
                        available,
                        max(0, int(limit.read_text()) - int((directory / "memory.current").read_text())),
                    )
        else:
            with torch.cuda.device(self.device):
                torch.cuda.empty_cache()
                available, _ = torch.cuda.mem_get_info(self.device)
        return int(available) * 19 // 20  # Keep five percent of currently available memory free.

    def admit(self, stage, estimate, *, host=False):
        estimate = int(estimate)
        self.estimates[stage] = max(estimate, self.estimates.get(stage, 0))
        # Cached allocator blocks need releasing only if physical free memory is tight.
        if not host and estimate <= int(torch.cuda.mem_get_info(self.device)[0]) * 19 // 20:
            return
        available = self.capacity(host)
        if estimate > available:
            raise CellRepairError(
                "resource_limit",
                "insufficient working memory",
                stage=stage,
                estimated_bytes=estimate,
                usable_bytes=available,
                memory="host" if host else "cuda",
            )

    def admit_host(self, stage, estimate):
        self.admit(stage, estimate, host=True)


def pack(xyz, base):
    return (xyz[..., 0] * base + xyz[..., 1]) * base + xyz[..., 2]


def unpack(keys, base):
    return torch.stack((keys // (base * base), keys // base % base, keys % base), -1)


def contains(keys, query):
    if not len(keys):
        return torch.zeros_like(query, dtype=torch.bool)
    i = torch.searchsorted(keys, query.contiguous()).clamp_max(len(keys) - 1)
    return keys[i] == query


def gather(keys, values, query):
    if not len(keys):
        if query.numel():
            raise CellRepairError("invalid_input", "incomplete original corner table")
        return values[torch.searchsorted(keys, query.contiguous())]
    indices = torch.searchsorted(keys, query.contiguous()).clamp_max_(len(keys) - 1)
    if not (keys[indices] == query).all():
        raise CellRepairError("invalid_input", "incomplete original corner table")
    return values[indices]


def cell_corners(cells, grid):
    xyz = unpack(cells, grid)
    return pack(xyz, grid + 1)[:, None] + pack(xyz.new_tensor(CORNERS), grid + 1)


def extension():
    from kandinsky3d.ops.repair_ops import load_module

    return load_module().cell_repair


class Support:
    """Occupancy and exposed faces of the original macro cells."""

    def __init__(self, macro_cells, grid, q):
        self.q, self.grid, self.macro_grid = q, grid, grid // q
        self.occupancy = torch.zeros(self.macro_grid**3, device=macro_cells.device, dtype=torch.bool)
        self.occupancy[pack(macro_cells, self.macro_grid)] = True
        if len(macro_cells) <= (2**31 - 1) // 6:
            self.faces = exposed_face_codes(macro_cells, self.occupancy, grid, q)
            return
        # The Triton face index is int32. Larger grids need chunked indexing.
        pieces = []
        uv = torch.cartesian_prod(*[torch.arange(q, device=macro_cells.device)] * 2)
        for direction, delta in enumerate(DIRECTIONS):
            axis = direction // 2
            tangents = [i for i in range(3) if i != axis]
            for chunk in macro_cells.split(CHUNK):
                neighbor = chunk + chunk.new_tensor(delta)
                valid = ((neighbor >= 0) & (neighbor < self.macro_grid)).all(1)
                present = torch.zeros(len(chunk), device=chunk.device, dtype=torch.bool)
                present[valid] = self.occupancy[pack(neighbor[valid], self.macro_grid)]
                origin = q * chunk[~present]
                origin[:, axis] += (q - 1) * int(direction % 2 == 0)
                fine = origin[:, None].expand(-1, q * q, -1).clone()
                fine[:, :, tangents] += uv
                pieces.append(pack(fine.reshape(-1, 3), grid) * 6 + direction)
        self.faces = torch.cat(pieces)

    def present(self, cells):
        return self.occupancy[pack(unpack(cells, self.grid) // self.q, self.macro_grid)]

    def face_corners(self, codes):
        xyz = unpack(codes // 6, self.grid)
        offsets = xyz.new_tensor(CORNERS)[xyz.new_tensor(FACES)[codes % 6]]
        return pack(xyz[:, None] + offsets, self.grid + 1)


def unique_corners(cells, grid):
    # Pass 1 needs corner classes, never a global int64[number_of_cells,8].
    pieces = [torch.unique(cell_corners(batch, grid), sorted=True) for batch in cells.split(CHUNK)]
    return torch.unique(torch.cat(pieces), sorted=True) if pieces else cells[:0]


def contract(support, candidates, old_keys, old_values, boundary_keys, iso, *, incidence):
    """Group corners that must share a sign and pin classes touching known samples."""
    # Each macro cell contains eight voxels. Mask out candidate voxels
    # before finding connected components of the remaining background.
    xyz = unpack(candidates, support.grid)
    partial, inverse = torch.unique(pack(xyz // 2, support.macro_grid), sorted=True, return_inverse=True)
    bits = (xyz[:, 0] % 2) * 4 + (xyz[:, 1] % 2) * 2 + xyz[:, 2] % 2
    removed = torch.zeros(len(partial), device=xyz.device, dtype=torch.int64)
    removed.scatter_add_(0, inverse, 1 << bits)
    masks = (255 - removed).int()
    del xyz, inverse, bits, removed
    support.occupancy[partial] = True
    try:
        starts, ends, roots = extension().background(support.occupancy, partial, masks, support.macro_grid)
    finally:
        support.occupancy[partial] = False
    args = (support.macro_grid, starts, ends, partial, masks, roots)

    seeds, _ = extension().seed(boundary_keys, gather(old_keys, old_values, boundary_keys), iso, *args)
    if ((seeds == 3) | (seeds >= 4)).any():
        raise CellRepairError("sign_infeasible", "inactive class has incompatible original signs")
    keys = unique_corners(candidates, support.grid)
    root = extension().map_corners(keys, *args)
    identities = torch.where(root >= 0, root, len(roots) + torch.arange(len(keys), device=keys.device))
    classes, corner_classes = torch.unique(identities, sorted=True, return_inverse=True)
    if len(classes) >= 2**31 - 1:
        raise CellRepairError("resource_limit", "compact class IDs exceed int32")
    fixed = torch.zeros(len(classes), device=keys.device, dtype=torch.int8)
    background = classes < len(roots)
    fixed[background] = torch.where(
        seeds[classes[background]] == 2, 1, torch.where(seeds[classes[background]] == 1, -1, 0)
    ).to(torch.int8)
    old = contains(old_keys, keys)
    old_sign = torch.where(gather(old_keys, old_values, keys[old]) > iso, 1, -1).to(torch.int8)
    if ((fixed[corner_classes[old]] != 0) & (fixed[corner_classes[old]] != old_sign)).any():
        raise CellRepairError("sign_infeasible", "incompatible original signs")
    fixed[corner_classes[old]] = old_sign
    result = dict(keys=keys, classes=corner_classes.int(), fixed=fixed)
    if incidence:
        cells = torch.empty((len(candidates), 8), device=keys.device, dtype=torch.int32)
        for begin in range(0, len(candidates), CHUNK):
            query = cell_corners(candidates[begin : begin + CHUNK], support.grid)
            cells[begin : begin + len(query)] = result["classes"][torch.searchsorted(keys, query)]
        result["cells"] = cells
    return result


def assign(selected, keys, labels, old_keys, old_values, grid, iso):
    used, incidence = torch.unique(cell_corners(selected, grid).reshape(-1), sorted=True, return_inverse=True)
    incidence = incidence.reshape(-1, 8)
    sign = labels[torch.searchsorted(keys, used)]
    old = contains(old_keys, used)
    old_values_used = gather(old_keys, old_values, used[old])
    if not torch.equal(torch.where(old_values_used > iso, 1, -1).to(torch.int8), sign[old]):
        raise CellRepairError("magnitude_infeasible", "an original sign changed")
    new_id = torch.full((len(used),), -1, device=keys.device, dtype=torch.int64)
    new_id[~old] = torch.arange(int((~old).sum()), device=keys.device)
    magnitude = torch.zeros(len(used), device=keys.device, dtype=torch.float64)
    magnitude[old] = (old_values_used.double() - iso).abs()
    edge_pairs = [
        (i, j)
        for i, a in enumerate(CORNERS)
        for j, b in enumerate(CORNERS)
        if i < j and sum(abs(x - y) for x, y in zip(a, b)) == 1
    ]
    edges = torch.unique(
        torch.sort(torch.cat([incidence[:, [i, j]] for i, j in edge_pairs]), dim=1).values, dim=0
    )
    edges = edges[sign[edges[:, 0]] != sign[edges[:, 1]]]
    a, b = edges.T
    mixed = old[a] ^ old[b]
    both_new = ~old[a] & ~old[b]
    anchor = torch.where(old[a[mixed]], a[mixed], b[mixed])
    target = new_id[torch.where(old[a[mixed]], b[mixed], a[mixed])]
    n = int((~old).sum())
    L = math.log(99.0)
    lo = torch.full((n,), math.log(1e-6), device=keys.device, dtype=torch.float64)
    hi = torch.full((n,), math.log(2.0), device=keys.device, dtype=torch.float64)
    lo.scatter_reduce_(0, target, magnitude[anchor].log() - L, reduce="amax", include_self=True)
    hi.scatter_reduce_(0, target, magnitude[anchor].log() + L, reduce="amin", include_self=True)
    na, nb = new_id[a[both_new]], new_id[b[both_new]]
    for _ in range(1024):
        previous_lo, previous_hi = lo.clone(), hi.clone()
        lo.scatter_reduce_(0, na, previous_lo[nb] - L, reduce="amax", include_self=True)
        lo.scatter_reduce_(0, nb, previous_lo[na] - L, reduce="amax", include_self=True)
        hi.scatter_reduce_(0, na, previous_hi[nb] + L, reduce="amin", include_self=True)
        hi.scatter_reduce_(0, nb, previous_hi[na] + L, reduce="amin", include_self=True)
        if torch.equal(lo, previous_lo) and torch.equal(hi, previous_hi):
            break
    else:
        raise CellRepairError("magnitude_infeasible", "coupled magnitude bounds did not converge")
    if (lo > hi + 1e-12).any():
        raise CellRepairError(
            "magnitude_infeasible", "selected cut has incompatible coupled magnitude bounds"
        )
    y = torch.maximum(lo, torch.minimum(hi, torch.full_like(lo, math.log(0.05))))
    values = (iso + sign[~old].double() * y.exp()).float()
    delta = values.double() - iso
    if not torch.isfinite(values).all() or not (delta * sign[~old] > 0).all():
        raise CellRepairError("magnitude_infeasible", "float32 storage does not preserve strict signs")
    magnitude[~old] = (values.double() - iso).abs()
    fraction = magnitude[a] / (magnitude[a] + magnitude[b])
    check = ~(old[a] & old[b])
    if (check & ((fraction < 0.01 - 1e-5) | (fraction > 0.99 + 1e-5))).any():
        raise CellRepairError("magnitude_infeasible", "float32 crossing margin failed")
    return used[~old], values, dict(magnitude_iterations=_ + 1)


def constrain_labels(problem, old_keys, old_values, grid, iso):
    """Necessary old/new crossing bounds forbid impossible class labels."""
    fixed = problem["fixed"]
    forbidden = torch.zeros((2, len(fixed)), device=old_keys.device, dtype=torch.int32)
    all_new = problem["keys"][~contains(old_keys, problem["keys"])]
    for keys in all_new.split(CHUNK):
        xyz = unpack(keys, grid + 1)
        neighbors = xyz[:, None] + xyz.new_tensor(DIRECTIONS)
        valid = ((neighbors >= 0) & (neighbors <= grid)).all(2)
        query = pack(neighbors.clamp(0, grid), grid + 1)
        known = valid & contains(old_keys, query)
        values = torch.full(query.shape, iso, device=keys.device, dtype=torch.float64)
        values[known] = gather(old_keys, old_values, query[known]).double()
        magnitude = (values - iso).abs()
        classes = problem["classes"][torch.searchsorted(problem["keys"], keys)].long()
        for row, label in enumerate((-1, 1)):
            crossing = known & ((values - iso) * label < 0)
            lo = torch.maximum(
                magnitude.new_full((len(keys),), 1e-6), torch.where(crossing, magnitude / 99, 0).amax(1)
            )
            hi = torch.minimum(
                magnitude.new_full((len(keys),), 2.0),
                torch.where(crossing, 99 * magnitude, float("inf")).amin(1),
            )
            forbidden[row].scatter_reduce_(
                0, classes, (lo > hi + 1e-12).int(), reduce="amax", include_self=True
            )
    forbidden = forbidden.bool()
    if forbidden.all(0).any() or (forbidden[0] & (fixed == -1)).any() or (forbidden[1] & (fixed == 1)).any():
        raise CellRepairError("magnitude_infeasible", "no label satisfies necessary frozen-edge bounds")
    free = fixed == 0
    fixed[free & forbidden[0]] = 1
    fixed[free & forbidden[1]] = -1
    return int((free & forbidden.any(0)).sum())


def _contains_numpy(keys, query):
    if not len(keys):
        return np.zeros(len(query), bool)
    i = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    return keys[i] == query


def _triangle_keys(identities, faces, *, canonical=False):
    rows = identities[faces]
    if canonical:
        rows = np.sort(rows, axis=1)
    rows = np.ascontiguousarray(rows)
    return rows.view(np.dtype([("a", "<i8"), ("b", "<i8"), ("c", "<i8")])).reshape(-1)


def _pack_lattice_triangles(identities, faces, side, canonical):
    """Pack one absolute edge ID and two relative cell-edge IDs per FMC triangle."""
    keys = np.empty(len(faces), np.int64)
    for i in range(len(faces)):
        a, b, c = identities[faces[i, 0]], identities[faces[i, 1]], identities[faces[i, 2]]
        if canonical:
            if a > b:
                a, b = b, a
            if b > c:
                b, c = c, b
            if a > b:
                a, b = b, a
        if a < 0 or a >= 1 << 49 or b < 0 or c < 0:
            return None
        anchor = a // 3
        key = a
        for edge in (b, c):
            point = edge // 3
            dx = point // (side * side) - anchor // (side * side)
            dy = point // side % side - anchor // side % side
            dz = point % side - anchor % side
            if abs(dx) > 1 or abs(dy) > 1 or abs(dz) > 1:
                return None
            # 27 possible offsets and three edge axes fit in seven bits.
            offset = ((dx + 1) * 9 + (dy + 1) * 3 + dz + 1) * 3 + edge % 3
            key = (key << 7) | offset
        keys[i] = key
    return keys


@lru_cache(maxsize=1)
def _lattice_packer():
    try:
        from numba import njit
    except ImportError:
        return None
    return njit(_pack_lattice_triangles)


def _packed_triangles(faces):
    """Injectively encode three nonnegative local indices of at most 21 bits each."""
    return (faces[:, 0] << 42) | (faces[:, 1] << 21) | faces[:, 2]


def _fmc_indices(cells, old_keys, new_keys, grid, dtype):
    """Map each cell into the concatenated [old, new] vertex arrays in FMC order."""
    mapping = torch.empty((len(cells), 8), device=cells.device, dtype=dtype)
    for begin in range(0, len(cells), CHUNK):
        corners = cell_corners(cells[begin : begin + CHUNK], grid)[:, [0, 4, 3, 7, 1, 5, 2, 6]]
        old = contains(old_keys, corners)
        indices = torch.empty_like(corners)
        indices[old] = torch.searchsorted(old_keys, corners[old])
        indices[~old] = len(old_keys) + torch.searchsorted(new_keys, corners[~old])
        mapping[begin : begin + len(corners)] = indices
    return mapping


def _extract(cells, old_keys, old_positions, old_values, new_keys, new_positions, new_values, grid, iso):
    from kandinsky3d.ops import mesh

    mesh._init()
    used = unique_corners(cells, grid)
    old = contains(old_keys, used)
    old_used, new_used = used[old], used[~old]
    # Preserve the same endpoint ordering as final FMC: old vertices first.
    keys = torch.cat((old_used, new_used))
    old_ids = torch.searchsorted(old_keys, old_used)
    new_ids = torch.searchsorted(new_keys, new_used)
    if old_positions is None:
        from kandinsky3d.ops.grid import corner_keys_to_world
        positions = corner_keys_to_world(keys, grid, [-1.] * 3, [1.] * 3)
    else:
        positions = torch.cat((old_positions[old_ids], new_positions[new_ids]))
    values = torch.cat((old_values[old_ids], new_values[new_ids]))
    mapping = _fmc_indices(cells, old_used, new_used, grid, torch.int64)
    vertices, faces, endpoints = mesh._libmesh.fmc_forward(positions, values, mapping, iso)
    endpoints = keys[endpoints]
    difference = (endpoints[:, 1] - endpoints[:, 0]).abs()
    gp = grid + 1
    if not ((difference == 1) | (difference == gp) | (difference == gp * gp)).all():
        raise CellRepairError("native_mesh_rejected", "unexpected FMC edge identity")
    axis = torch.where(difference == gp * gp, 0, torch.where(difference == gp, 1, 2))
    identities = endpoints.amin(1) * 3 + axis
    return vertices.cpu().numpy(), faces.cpu().numpy().astype(np.int64), identities.cpu().numpy()


def _new_intersections(v, f, added_faces, device, budget):
    """Audit the local mesh at both tolerances, splitting large regions to fit memory."""
    from .repair_ops import audit_intersections

    lo = hi = None
    pad = 8e-7
    queue = [(np.arange(len(f)), v.min(0).astype(float), v.max(0).astype(float), 0)]
    leaves = 0
    inherited = 0
    while queue:
        ids, a, b, depth = queue.pop()
        if not len(ids) or not added_faces[ids].any():
            continue
        face_limit = min(budget.capacity(), budget.capacity(host=True)) // 1024
        if len(ids) > face_limit:
            if depth >= 32:
                raise CellRepairError("resource_limit", "native intersection region cannot be partitioned")
            if lo is None:
                lo = np.empty((len(f), 3), np.float32)
                hi = np.empty_like(lo)
                for begin in range(0, len(f), CHUNK):
                    points = v[f[begin : begin + CHUNK]]
                    lo[begin : begin + len(points)] = points.min(1)
                    hi[begin : begin + len(points)] = points.max(1)
            axis = int(np.argmax(b - a))
            middle = (a[axis] + b[axis]) / 2
            ba = b.copy()
            ba[axis] = middle
            ab = a.copy()
            ab[axis] = middle
            queue.extend(
                (
                    (ids[lo[ids, axis] <= middle + pad], a, ba, depth + 1),
                    (ids[hi[ids, axis] >= middle - pad], ab, b, depth + 1),
                )
            )
            continue
        leaves += 1
        budget.admit("native_intersections", 1024 * len(ids))
        triangles = torch.as_tensor(np.ascontiguousarray(v[f[ids]], dtype=np.float64), device=device)
        added = torch.as_tensor(added_faces[ids], device=device)
        for eps in (2e-10, 2e-7):
            count, pair = audit_intersections(triangles, added, eps)
            if pair is not None:
                raise CellRepairError(
                    "native_mesh_rejected",
                    "intersection involving added geometry",
                    epsilon=eps,
                    face_pair=ids[pair].tolist(),
                )
            inherited += count
        del triangles, added
    return dict(
        new_intersection_pairs=0,
        spatial_leaves=leaves,
        old_only_pair_observations=inherited,
        absolute_epsilons=[2e-10, 2e-7],
    )


def _closed_vertex_fans(faces, target, order, starts):
    """Check that the incident faces at each target vertex form a single cycle.

    The caller already checked that every edge incident to a target vertex has
    exactly two oppositely oriented half-edges. Pair them using that edge sort.
    """
    degenerate = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 2] == faces[:, 0])
    if degenerate.any():
        import igl

        return bool(igl.is_vertex_manifold(faces)[target].all())

    half_edges = faces.reshape(-1)
    left, right = order[starts], order[starts + 1]
    # The next half-edge of the twin's face starts at the same vertex.
    successors = np.empty(len(half_edges), dtype=np.intp)
    successors[left] = right + np.where(right % 3 == 2, -2, 1)
    successors[right] = left + np.where(left % 3 == 2, -2, 1)
    corners = np.flatnonzero(target[half_edges])
    vertices = half_edges[corners]
    first = np.empty(len(target), dtype=np.intp)
    first[vertices] = corners
    first = first[target]
    degree = np.bincount(vertices, minlength=len(target))[target]
    if degree.max(initial=0) > 128:
        import igl

        return bool(igl.is_vertex_manifold(faces)[target].all())

    current = first
    length = 0
    while len(current):
        length += 1
        current = successors[current]
        done = current == first
        if np.any(degree[done] != length):
            return False
        keep = ~done
        current, first, degree = current[keep], first[keep], degree[keep]
    return True


def check_additions(
    macro,
    old_keys,
    old_positions,
    old_values,
    added,
    new_keys,
    new_positions,
    new_values,
    grid,
    iso,
    budget,
    q,
):
    start = time.perf_counter()
    budget.admit("native_halo", (grid // q) ** 3 + 2048 * len(added))
    occupancy = torch.zeros((grid // q) ** 3, device=old_keys.device, dtype=torch.bool)
    occupancy[pack(macro, grid // q)] = True
    pieces = []
    offsets = added.new_tensor([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
    for batch in added.split(65536):
        xyz = unpack(batch, grid)[:, None] + offsets
        xyz = xyz[((xyz >= 0) & (xyz < grid)).all(2)]
        pieces.append(torch.unique(pack(xyz, grid), sorted=True))
    region = torch.unique(torch.cat(pieces), sorted=True)
    old = occupancy[pack(unpack(region, grid) // q, grid // q)]
    old_cells = region[old]
    cells = region[old | contains(added, region)]
    del occupancy, region, old, pieces
    before_v, before_f, before_ids = _extract(
        old_cells,
        old_keys,
        old_positions,
        old_values,
        new_keys[:0],
        new_positions[:0],
        new_values[:0],
        grid,
        iso,
    )
    v, f, identities = _extract(
        cells, old_keys, old_positions, old_values, new_keys, new_positions, new_values, grid, iso
    )
    del old_cells, cells
    budget.admit_host("native_topology", 512 * (len(f) + len(before_f)) + 64 * len(v))
    order = np.argsort(identities)
    where = np.searchsorted(identities[order], before_ids)
    if (where >= len(order)).any() or not np.array_equal(identities[order[where]], before_ids):
        raise CellRepairError("native_mesh_rejected", "an original FMC vertex disappeared")
    if not np.array_equal(v[order[where]], before_v):
        raise CellRepairError("native_mesh_rejected", "an original FMC vertex moved")
    # Map both meshes to the same local vertex indices before testing triangle membership.
    sorted_ids = identities[order]
    use_packed = len(v) <= (1 << 21) and (sorted_ids[1:] != sorted_ids[:-1]).all()
    if use_packed:
        before_tri = np.sort(_packed_triangles(order[where][before_f]))
        tri = _packed_triangles(f)
    else:
        packer = _lattice_packer()
        before_tri = packer(before_ids, before_f, grid + 1, False) if packer else None
        tri = packer(identities, f, grid + 1, False) if packer else None
        if before_tri is None or tri is None:
            before_tri = _triangle_keys(before_ids, before_f)
            tri = _triangle_keys(identities, f)
        before_tri.sort()
    if not _contains_numpy(np.sort(tri), before_tri).all():
        raise CellRepairError("native_mesh_rejected", "an original FMC triangle disappeared")
    added_faces = ~_contains_numpy(before_tri, tri)
    if not added_faces.any():
        raise CellRepairError("native_mesh_rejected", "mixed additions emitted no triangles")
    target = np.zeros(len(v), bool)
    target[f[added_faces]] = True
    new_f = f[added_faces]
    p = v[new_f].astype(np.float64)
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    if not np.isfinite(v).all() or (area == 0).any() or (np.diff(np.sort(new_f, axis=1), axis=1) == 0).any():
        raise CellRepairError("native_mesh_rejected", "nonfinite or degenerate added triangle")
    if use_packed:
        canonical = _packed_triangles(np.sort(f, axis=1))
    else:
        canonical = packer(identities, f, grid + 1, True) if packer else None
        if canonical is None:
            canonical = _triangle_keys(identities, f, canonical=True)
    canonical.sort()
    if (canonical[1:] == canonical[:-1]).any():
        raise CellRepairError("native_mesh_rejected", "duplicate triangle in affected region")
    coord_order = np.lexsort((v[:, 2], v[:, 1], v[:, 0]))
    equal = (v[coord_order[1:]] == v[coord_order[:-1]]).all(1)
    if (equal & (target[coord_order[1:]] | target[coord_order[:-1]])).any():
        raise CellRepairError("native_mesh_rejected", "duplicate coordinate at affected vertex")
    edges = f[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    low, high = (
        np.minimum(edges[:, 0], edges[:, 1]).astype(np.uint64),
        np.maximum(edges[:, 0], edges[:, 1]).astype(np.uint64),
    )
    edge_key = low * np.uint64(len(v)) + high
    edge_order = np.argsort(edge_key, kind="stable")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(edge_key[edge_order]))]
    counts = np.diff(np.r_[starts, len(edges)])
    touched = target[low[edge_order[starts]]] | target[high[edge_order[starts]]]
    direction = (edges[edge_order, 0] < edges[edge_order, 1]).astype(np.int8)
    winding = np.add.reduceat(direction, starts)
    if ((counts[touched] != 2) | (winding[touched] != 1)).any() or not _closed_vertex_fans(
        f, target, edge_order, starts[touched]
    ):
        raise CellRepairError("native_mesh_rejected", "affected star is not closed oriented vertex-manifold")
    intersections = _new_intersections(v, f, added_faces, old_keys.device, budget)
    return dict(
        status="accepted",
        added_triangles=int(added_faces.sum()),
        all_original_roi_triangles_exact=True,
        boundary_edges=0,
        nonmanifold_edges=0,
        disconnected_vertex_fans=0,
        seconds=time.perf_counter() - start,
        **intersections,
    )


def proposal(support, old_keys, old_values, iso, budget):
    """Grow a candidate region around each connected group of exposed sign changes."""
    budget.admit("boundary_seeds", 128 * len(support.faces))
    boundary = []
    seeds = []
    for codes in support.faces.split(1000000):
        keys = support.face_corners(codes)
        signs = gather(old_keys, old_values, keys) > iso
        mixed = signs.any(1) & ~signs.all(1)
        xyz = unpack(codes[mixed] // 6, support.grid)
        missing = xyz + xyz.new_tensor(DIRECTIONS)[codes[mixed] % 6]
        if not ((missing >= 0) & (missing < support.grid)).all():
            raise CellRepairError("unsupported_input", "mixed original face reaches the grid border")
        seeds.append(pack(missing, support.grid))
        boundary.append(keys.reshape(-1))
    seeds = torch.unique(torch.cat(seeds), sorted=True)
    # Release the per-chunk corner arrays before allocating the sort workspace.
    boundary = torch.cat(boundary)
    boundary = torch.unique(boundary, sorted=True)
    corners, incidence = torch.unique(
        cell_corners(seeds, support.grid).reshape(-1), sorted=True, return_inverse=True
    )
    roots = extension().cell_components(incidence.reshape(-1, 8).contiguous(), len(corners))
    _, group = torch.unique(roots[incidence.reshape(-1, 8)[:, 0]], sorted=True, return_inverse=True)
    n = int(group.max()) + 1 if len(group) else 0
    xyz = unpack(seeds, support.grid)
    lower = torch.full((n, 3), support.grid, device=xyz.device, dtype=torch.int64)
    upper = torch.zeros_like(lower)
    lower.scatter_reduce_(0, group[:, None].expand(-1, 3), xyz, reduce="amin", include_self=True)
    upper.scatter_reduce_(0, group[:, None].expand(-1, 3), xyz, reduce="amax", include_self=True)
    lower = (lower - 8).clamp_min(0)
    sizes = (upper + 9).clamp_max(support.grid) - lower
    volumes = sizes.prod(1)
    budget.admit("proposal_boxes", 48 * int(volumes.sum()))
    corner_bound = min((support.grid + 1) ** 3, int((sizes + 1).prod(1).sum()))
    pieces = [seeds[:0]]
    for lo, size, volume in zip(lower.cpu().tolist(), sizes.cpu().tolist(), volumes.cpu().tolist()):
        for begin in range(0, volume, CHUNK):
            ids = torch.arange(begin, min(begin + CHUNK, volume), device=xyz.device)
            points = torch.stack(
                (ids // (size[1] * size[2]), ids // size[2] % size[1], ids % size[2]), 1
            ) + xyz.new_tensor(lo)
            keys = pack(points, support.grid)
            pieces.append(keys[~support.present(keys)])
    candidates = torch.unique(torch.cat(pieces), sorted=True)
    return candidates, boundary, min(corner_bound, 8 * len(candidates))


def provisional(problem, old_keys, old_values, grid, iso):
    labels = problem["fixed"].clone()
    chosen = torch.nonzero(labels == 0).flatten()
    if not chosen.numel():
        return labels
    representative = torch.full((len(labels),), len(problem["keys"]), device=labels.device, dtype=torch.int64)
    representative.scatter_reduce_(
        0,
        problem["classes"].long(),
        torch.arange(len(problem["keys"]), device=labels.device),
        reduce="amin",
        include_self=True,
    )
    if (
        old_keys.is_cuda
        and old_keys.is_contiguous()
        and old_values.is_contiguous()
        and old_values.ndim == 1
        and len(old_keys) < 2**31
        and 0 < grid <= 2048
        and problem["keys"].is_contiguous()
        and labels.is_contiguous()
    ):
        classify(representative, chosen, problem["keys"], old_keys, old_values, labels, grid, iso)
        return labels
    coords = unpack(problem["keys"][representative[chosen]], grid + 1)
    guesses = torch.ones(len(chosen), device=labels.device, dtype=torch.int8)
    found = torch.zeros(len(chosen), device=labels.device, dtype=torch.bool)
    for distance in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128):
        for part in torch.nonzero(~found).flatten().split(65536):
            offsets = coords.new_tensor(DIRECTIONS) * distance
            neighbors = coords[part, None] + offsets
            valid = ((neighbors >= 0) & (neighbors <= grid)).all(2)
            keys = pack(neighbors.clamp(0, grid), grid + 1)
            known = valid & contains(old_keys, keys)
            hit = known.any(1)
            first = known[hit].long().argmax(1)
            guesses[part[hit]] = torch.where(gather(old_keys, old_values, keys[hit, first]) > iso, 1, -1).to(
                torch.int8
            )
            found[part[hit]] = True
    labels[chosen] = guesses
    return labels


def _validate(macro, keys, values, grid, iso, q):
    if not math.isfinite(iso) or abs(iso) > np.finfo(np.float32).max:
        raise CellRepairError("invalid_input", "isovalue is not finite float32")
    if q != 2 or grid % q or not 0 < grid // q <= 1024:
        raise CellRepairError("unsupported_input", "requires q=2 FMC blocks on a support grid <=1024")
    if not all(isinstance(t, torch.Tensor) for t in (macro, keys, values)):
        raise CellRepairError("invalid_input", "expected torch tensors")
    if (
        not (macro.is_cuda and keys.is_cuda and values.is_cuda)
        or not macro.device == keys.device == values.device
    ):
        raise CellRepairError("invalid_input", "inputs must share one CUDA device")
    if macro.dtype != torch.int64 or keys.dtype != torch.int64 or values.dtype != torch.float32:
        raise CellRepairError("invalid_input", "expected int64 macro cells/keys and float32 values")
    if not len(macro) or macro.ndim != 2 or macro.shape[1] != 3 or keys.ndim != 1 or values.ndim != 1:
        raise CellRepairError("invalid_input", "invalid input shapes")
    if len(keys) != len(values) or not len(keys):
        raise CellRepairError("invalid_input", "unaligned or empty corner table")
    if valid_field(macro, keys, values, grid, float(np.float32(iso)), q):
        return
    # Diagnose the first invalid input in the same order as the reference checks.
    for batch in macro.split(CHUNK):
        if not ((batch >= 0) & (batch < grid // q)).all():
            raise CellRepairError("invalid_input", "macrocell outside grid")
    if keys[0] < 0 or keys[-1] >= (grid + 1) ** 3:
        raise CellRepairError("invalid_input", "corner keys must be sorted, unique and in range")
    for begin in range(0, len(keys), CHUNK):
        batch = keys[max(0, begin - 1) : begin + CHUNK]
        if not (batch[1:] > batch[:-1]).all():
            raise CellRepairError("invalid_input", "corner keys must be sorted and unique")
        samples = values[begin : begin + CHUNK]
        if not torch.isfinite(samples).all():
            raise CellRepairError("invalid_input", "nonfinite original sample")
        if (samples == float(np.float32(iso))).any():
            raise CellRepairError(
                "unsupported_input", "exact original zero requires incident-cell preprocessing"
            )


@torch.no_grad()
def complete_field(macro_cells, old_keys, old_values, grid, iso=0.2, *, q=2):
    """Return only additions. Rejections preserve all caller arrays and carry a status."""
    _validate(macro_cells, old_keys, old_values, grid, float(iso), q)
    with torch.cuda.device(old_keys.device):
        try:
            return _complete(macro_cells, old_keys, old_values, grid, float(np.float32(iso)), q)
        except (torch.OutOfMemoryError, MemoryError) as error:
            raise CellRepairError(
                "resource_limit", "allocator rejected cell repair; original field is unchanged"
            ) from error


def _complete(macro, old_keys, old_values, grid, iso, q):
    """Narrow the candidate set on GPU, solve the cut on CPU, then assign SDF magnitudes."""
    start = time.perf_counter()
    budget = Budget(old_keys.device)
    budget.admit("original_support", (grid // q) ** 3 + 256 * len(macro))
    support = Support(macro, grid, q)
    broad, boundary, corner_bound = proposal(support, old_keys, old_values, iso, budget)
    budget.admit("broad_contraction", 96 * corner_bound + 64 * len(broad))
    broad_problem = contract(support, broad, old_keys, old_values, boundary, iso, incidence=False)
    guess = provisional(broad_problem, old_keys, old_values, grid, iso)
    pieces = []
    for batch in broad.split(CHUNK):
        query = cell_corners(batch, grid)
        labels = guess[broad_problem["classes"][torch.searchsorted(broad_problem["keys"], query)]]
        pieces.append(batch[(labels != labels[:, :1]).any(1)])
    narrow = torch.cat(pieces) if pieces else broad[:0]
    broad_count = len(broad)
    del broad_problem, guess, broad, pieces
    budget.admit("narrow_contraction", 96 * min(corner_bound, 8 * len(narrow)) + 64 * len(narrow))
    problem = contract(support, narrow, old_keys, old_values, boundary, iso, incidence=True)
    unary_pins = constrain_labels(problem, old_keys, old_values, grid, iso)
    host_estimate = 1024 * len(narrow) + 128 * len(problem["fixed"])
    budget.admit_host("cpu_transfer_and_cut", host_estimate)
    cpu_cells, cpu_fixed = problem["cells"].cpu().numpy(), problem["fixed"].cpu().numpy()
    cut = extension().solve(cpu_cells, cpu_fixed)
    del cpu_cells, cpu_fixed
    labels = torch.as_tensor(cut["labels"], device=old_keys.device)
    active = narrow[torch.as_tensor(cut["added"], device=old_keys.device)]
    budget.admit("magnitudes", 2048 * len(active))
    new_keys, new_values, mag_stats = assign(
        active, problem["keys"], labels[problem["classes"]], old_keys, old_values, grid, iso
    )
    torch.cuda.current_stream(old_keys.device).synchronize()
    report = dict(
        status="field_complete" if len(active) else "unchanged",
        broad_cells=broad_count,
        narrow_cells=len(narrow),
        added_cells=len(active),
        new_corners=len(new_keys),
        scalar_unary_pins=unary_pins,
        largest_cpu_graph=cut["largest_graph"],
        transferred_incidence_bytes=problem["cells"].numel() * problem["cells"].element_size(),
        total_seconds=time.perf_counter() - start,
        estimated_working_bytes=budget.estimates,
        **mag_stats,
    )
    return dict(added_cells=active, new_corner_keys=new_keys, new_corner_values=new_values, report=report)


@torch.no_grad()
def prepare_fmc(macro, old_keys, positions, values, cube2vidx, grid, iso, *, q=2):
    """Complete and audit the field, then append indices without remapping old vertices."""
    from kandinsky3d.ops.grid import corner_keys_to_world

    additions = complete_field(macro, old_keys, values, grid, iso, q=q)
    report = additions["report"]
    if not len(additions["added_cells"]):
        return positions, values, cube2vidx, report
    with torch.cuda.device(old_keys.device):
        try:
            budget = Budget(old_keys.device)
            new_keys, new_values = additions["new_corner_keys"], additions["new_corner_values"]
            added = additions["added_cells"]
            new_positions = corner_keys_to_world(new_keys, grid, [-1.0] * 3, [1.0] * 3)
            report["native_audit"] = check_additions(
                macro,
                old_keys,
                positions,
                values,
                added,
                new_keys,
                new_positions,
                new_values,
                grid,
                float(np.float32(iso)),
                budget,
                q,
            )
            n = len(old_keys) + len(new_keys)
            if n >= 2**31 - 1:
                raise CellRepairError("resource_limit", "FMC corner indices exceed int32")
            budget.admit(
                "append_fmc_arrays", n * 16 + (len(cube2vidx) + len(added)) * 8 * cube2vidx.element_size()
            )
            added_indices = _fmc_indices(added, old_keys, new_keys, grid, cube2vidx.dtype)
            if positions is None:
                positions = corner_keys_to_world(torch.cat((old_keys, new_keys)), grid, [-1.] * 3, [1.] * 3)
            else:
                positions = torch.cat((positions, new_positions))
            result = (
                positions,
                torch.cat((values, new_values)),
                torch.cat((cube2vidx, added_indices)),
                report,
            )
            report["status"] = "accepted"
            report["estimated_working_bytes"].update(budget.estimates)
            return result
        except (torch.OutOfMemoryError, MemoryError) as error:
            raise CellRepairError(
                "resource_limit", "allocator rejected native audit or FMC append"
            ) from error
