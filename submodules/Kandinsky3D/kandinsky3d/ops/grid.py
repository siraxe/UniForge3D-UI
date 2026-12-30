"""Triton sparse cell/corner indexing used by FMC extraction."""

from __future__ import annotations

from typing import Optional

import torch

import triton
import triton.language as tl


def _coord_start(sp_coords: torch.Tensor, coord_start: Optional[int]) -> int:
    if coord_start is not None:
        return int(coord_start)
    # Common sparse tensor convention is [batch, x, y, z].  Plain coordinates are
    # [x, y, z].
    return 1 if sp_coords.dim() == 2 and sp_coords.shape[1] >= 4 else 0


@triton.jit(do_not_specialize=["total"])
def _expand_sparse_cube_keys_kernel(sp, out, row_stride: tl.constexpr,
                                    cube_res: tl.constexpr, cube_count: tl.constexpr,
                                    coord_start: tl.constexpr, grid: tl.constexpr,
                                    total, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total
    sid = offs // cube_count
    lid = offs - sid * cube_count

    rr = cube_res * cube_res
    lx = lid // rr
    rem = lid - lx * rr
    ly = rem // cube_res
    lz = rem - ly * cube_res

    base = sp + sid * row_stride + coord_start
    bx = tl.load(base + 0, mask=mask, other=0).to(tl.int64) * cube_res
    by = tl.load(base + 1, mask=mask, other=0).to(tl.int64) * cube_res
    bz = tl.load(base + 2, mask=mask, other=0).to(tl.int64) * cube_res

    x = bx + lx.to(tl.int64)
    y = by + ly.to(tl.int64)
    z = bz + lz.to(tl.int64)
    valid = mask & (x >= 0) & (x < grid) & (y >= 0) & (y < grid) & (z >= 0) & (z < grid)
    key = ((x * grid + y) * grid + z).to(tl.int64)
    tl.store(out + offs, key, mask=valid)
    tl.store(out + offs, -1, mask=mask & (~valid))


@triton.jit(do_not_specialize=["n"])
def _cell_keys_to_corner_keys_kernel(cell_keys, corner_keys, n,
                                     grid: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    total = n * 8
    mask = offs < total
    cid = offs // 8
    c = offs - cid * 8
    key = tl.load(cell_keys + cid, mask=mask, other=0).to(tl.int64)
    g = tl.full((), grid, tl.int64)
    gp = g + 1
    x = key // (g * g)
    r = key - x * g * g
    y = r // g
    z = r - y * g
    # Same corner order as _CORNER_OFFSETS:
    # [000, 100, 110, 010, 001, 101, 111, 011]
    ox = ((c == 1) | (c == 2) | (c == 5) | (c == 6)).to(tl.int64)
    oy = ((c == 2) | (c == 3) | (c == 6) | (c == 7)).to(tl.int64)
    oz = (c >= 4).to(tl.int64)
    vk = (((x + ox) * gp + (y + oy)) * gp + (z + oz)).to(tl.int64)
    tl.store(corner_keys + offs, vk, mask=mask)


@triton.jit(do_not_specialize=["n"])
def _corner_keys_to_world_kernel(keys, pts, n, grid: tl.constexpr,
                                 lo_x: tl.constexpr, lo_y: tl.constexpr, lo_z: tl.constexpr,
                                 step_x: tl.constexpr, step_y: tl.constexpr, step_z: tl.constexpr,
                                 BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    key = tl.load(keys + offs, mask=mask, other=0).to(tl.int64)
    gp = tl.full((), grid + 1, tl.int64)
    x = key // (gp * gp)
    r = key - x * gp * gp
    y = r // gp
    z = r - y * gp
    px = x.to(tl.float32) * step_x + lo_x
    py = y.to(tl.float32) * step_y + lo_y
    pz = z.to(tl.float32) * step_z + lo_z
    tl.store(pts + offs * 3 + 0, px, mask=mask)
    tl.store(pts + offs * 3 + 1, py, mask=mask)
    tl.store(pts + offs * 3 + 2, pz, mask=mask)


def _launch_grid(n: int, block: int) -> tuple[int]:
    return (triton.cdiv(n, block),)


def sparse_cube_keys(sp_coords: torch.Tensor, cube_res: int, grid: int, *, coord_start: Optional[int] = None,
                     block_size: int = 256) -> torch.Tensor:
    """Expand sparse coarse coordinates into unique fine cell linear keys.

    Replaces:
        meshgrid/arange -> [cube_res^3,3]
        sp_coords[:,None]*cube_res + local[None]
        view(-1,3).unique(dim=0)

    with:
        one Triton kernel -> [N*cube_res^3] int64 keys
        torch.unique(keys) over 1D keys

    Returned cell keys are encoded as ((x * grid) + y) * grid + z.
    """
    if cube_res <= 0 or grid <= 0:
        raise ValueError("cube_res and grid must be positive")
    if sp_coords.dim() != 2:
        raise ValueError("sp_coords must be [N,3] or [N,4+] with batch column")
    cs = _coord_start(sp_coords, coord_start)
    if sp_coords.shape[1] < cs + 3:
        raise ValueError("sp_coords does not contain 3 coordinate columns")
    sp = sp_coords.contiguous()
    n = int(sp.shape[0])
    cube_count = int(cube_res) ** 3
    total = n * cube_count
    if total == 0:
        return torch.empty((0,), dtype=torch.long, device=sp_coords.device)
    out = torch.empty((total,), dtype=torch.long, device=sp_coords.device)
    _expand_sparse_cube_keys_kernel[_launch_grid(total, block_size)](
        sp, out, int(sp.stride(0)), int(cube_res), int(cube_count), int(cs), int(grid), int(total), BLOCK=block_size
    )
    out = out[out >= 0]
    return torch.unique(out, sorted=True).contiguous()


def cell_keys_to_corner_keys(cell_keys: torch.Tensor, grid: int, *, block_size: int = 256) -> torch.Tensor:
    n = int(cell_keys.numel())
    if n == 0:
        return torch.empty((0, 8), dtype=torch.long, device=cell_keys.device)
    keys = cell_keys.contiguous().to(torch.long)
    out = torch.empty((n * 8,), dtype=torch.long, device=keys.device)
    _cell_keys_to_corner_keys_kernel[_launch_grid(n * 8, block_size)](keys, out, n, int(grid), BLOCK=block_size)
    return out.reshape(n, 8)


def corner_keys_to_world(keys: torch.Tensor, grid: int, min_coord, max_coord, *, block_size: int = 256) -> torch.Tensor:
    n = int(keys.numel())
    if n == 0:
        return torch.empty((0, 3), dtype=torch.float32, device=keys.device)
    lo = [float(x) for x in min_coord]
    hi = [float(x) for x in max_coord]
    step = [(hi[i] - lo[i]) / float(grid) for i in range(3)]
    out = torch.empty((n, 3), dtype=torch.float32, device=keys.device)
    _corner_keys_to_world_kernel[_launch_grid(n, block_size)](
        keys.contiguous().to(torch.long), out, n, int(grid), lo[0], lo[1], lo[2], step[0], step[1], step[2], BLOCK=block_size
    )
    return out


__all__ = ["sparse_cube_keys", "cell_keys_to_corner_keys", "corner_keys_to_world"]
