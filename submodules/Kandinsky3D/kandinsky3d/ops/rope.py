import os

import torch
import triton
import triton.language as tl

from . import custom_ops

_curope = None


def fused_ops():
    global _curope
    if _curope is None:
        try:
            import librope as _curope
        except ImportError:
            _curope = custom_ops.load_ext(
                "curope",
                headers=["attention.cuh"],
                sources=["rope.cu"],
                source_root=os.path.join(os.path.dirname(__file__), "curope"),
                verbose=True,
                optimize=False,
            )
    return _curope


def rope_nd(x, pos, freq=100.0):
    x = x.contiguous()
    out = torch.empty_like(x)
    fused_ops().rope_nd(x, pos.float().contiguous(), float(freq), 1, out)
    return out


@triton.jit
def _rotate_pairs(X, COS, SIN, OUT, count, PAIRS: tl.constexpr, AXES: tl.constexpr,
                  HEADS: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row, pair = i // PAIRS, i % PAIRS
    offset = row * (2 * PAIRS) + pair
    phase = (row // (HEADS * AXES) * AXES + row % AXES) * PAIRS + pair
    u = tl.load(X + offset, i < count, 0.).to(tl.float64)
    v = tl.load(X + offset + PAIRS, i < count, 0.).to(tl.float64)
    c = tl.load(COS + phase, i < count, 0.)
    s = tl.load(SIN + phase, i < count, 0.)
    # Match rope_nd_cuda_kernel: round to float before storing in the input dtype.
    tl.store(OUT + offset, (u * c - v * s).to(tl.float32), i < count)
    tl.store(OUT + offset + PAIRS, (v * c + u * s).to(tl.float32), i < count)


def rope_phases(pos, freq, pairs):
    powers = torch.arange(pairs, device=pos.device, dtype=torch.float64) / pairs
    base = torch.tensor(freq, device=pos.device, dtype=torch.float32).double()
    angles = pos.contiguous().float().double()[..., None] * torch.exp(-base.log() * powers)
    return angles.cos(), angles.sin()


def cached_rope(x, pos, freq, tables):
    axes = pos.size(-1)
    pairs = x.size(-1) // (2 * axes)
    # Both position tensors stay alive and immutable throughout this forward.
    key = (pos.data_ptr(), axes, pairs, freq)
    if key not in tables:
        tables[key] = rope_phases(pos, freq, pairs)
    cos, sin = tables[key]
    out = torch.empty_like(x)
    count = x.numel() // 2
    _rotate_pairs[(triton.cdiv(count, 512),)](x, cos, sin, out, count, pairs, axes, x.size(-2), 512)
    return out
