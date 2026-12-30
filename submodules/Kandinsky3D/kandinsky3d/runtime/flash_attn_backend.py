"""Select the attention backend for each geometry stage."""

import os
from contextlib import nullcontext
from importlib.util import find_spec

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


def sdpa_context(device, *, dense=False):
    # Use the same fused fallback on SM120 with Linux and Windows PyTorch wheels.
    if device.type == "cuda" and torch.cuda.get_device_capability(device) == (12, 0):
        return sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
    if dense:
        return sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION])
    return nullcontext()


def flash_backend(stage):
    """Choose once at import, after selecting the GPU with CUDA_VISIBLE_DEVICES."""
    pref = os.environ.get(f"KANDINSKY3D_{stage}_FLASH_BACKEND", "auto").strip().lower()
    if pref not in ("auto", "fa2", "fa3", "kandi", "sdpa"):
        raise ValueError(f"Unknown KANDINSKY3D_{stage}_FLASH_BACKEND: {pref!r}")
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        capability = torch.cuda.get_device_capability()
        if capability == (12, 0):
            return "kandi"
        if capability == (9, 0) and find_spec("flash_attn_interface") is not None:
            return "fa3"
    return "fa2" if find_spec("flash_attn") is not None else "sdpa"


def windowed_sdpa(qkv, cu_seqlens, window):
    """PyTorch fallback for sparse VAE self-attention with variable window lengths."""
    q, k, v = qkv.unbind(dim=-3)
    ends = cu_seqlens.tolist()
    outputs = []
    for qo, qn in zip(ends, ends[1:]):
        if qo == qn:
            continue
        # Bound local attention masks to the keys used by one query chunk.
        chunk = 128 if window >= 0 else qn - qo
        for start in range(qo, qn, chunk):
            end = min(start + chunk, qn)
            lo = max(qo, start - window) if window >= 0 else qo
            hi = min(qn, end + window) if window >= 0 else qn
            mask = None
            if window >= 0:
                offset = torch.arange(lo, hi, device=q.device) - torch.arange(start, end, device=q.device)[:, None]
                mask = offset.abs() <= window
            qs, ks, vs = (t.transpose(0, 1)[None] for t in (q[start:end], k[lo:hi], v[lo:hi]))
            out = F.scaled_dot_product_attention(qs, ks, vs, attn_mask=mask)
            outputs.append(out[0].transpose(0, 1))
    if not outputs:
        return v.new_empty((0, v.size(1), v.size(2)))
    return torch.cat(outputs, dim=0)
