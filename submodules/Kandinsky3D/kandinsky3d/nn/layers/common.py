"""Linear projections, normalization and gating for geometry models."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

import kandinsky3d.runtime.sparse as sp
from kandinsky3d.ops.rope import fused_ops


def _rows(x):
    """View projection slices as [groups, rows, width] without packing their gaps."""
    return x.unsqueeze(0) if x.ndim == 2 else x.flatten(0, -3)


def swiglu(gate, x):
    if x.is_cuda and x.dtype == torch.float16:
        return fused_ops().swiglu(_rows(gate), _rows(x)).view_as(x)
    return F.silu(gate) * x


def _use_fused_norm(x, weight):
    # FP32 weights can accompany FP16 activations under autocast.
    return x.is_cuda and x.dtype == torch.float16 and (weight is None or weight.dtype == x.dtype)


@torch.amp.autocast("cuda", enabled=False)
def layer_norm(x, weight=None, bias=None, eps=1e-6):
    if _use_fused_norm(x, weight):
        return fused_ops().layer_norm(_rows(x), weight, bias, eps).view_as(x)
    h = x if weight is None else x.to(weight.dtype)
    return F.layer_norm(h, (x.shape[-1],), weight, bias, eps).to(x.dtype)


def rms_norm(x, weight=None, eps=1e-6):
    if _use_fused_norm(x, weight):
        return fused_ops().rms_norm(_rows(x), weight, eps).view_as(x)
    return F.rms_norm(x.float(), (x.shape[-1],),
                      weight.float() if weight is not None else None, eps).to(x.dtype)


@torch.amp.autocast("cuda", enabled=False)
def gated(raw, value):
    return torch.tanh(raw.float() / value) * value


class Linear(torch.nn.Module):
    def __init__(
        self,
        in_features,
        out_features,
        bias: bool = False,
        zero_gain: bool = False,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))
        if zero_gain:
            torch.nn.init.zeros_(self.weight)
        else:
            scale = np.sqrt(3 / in_features)
            torch.nn.init.uniform_(self.weight, -scale, scale)
        self.bias = torch.nn.Parameter(torch.zeros(out_features, dtype=torch.float32)) if bias else None

    def forward(self, x):
        w = self.weight.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return torch.nn.functional.linear(x, w, b)


class SparseLinear(Linear):
    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        return x.replace(super().forward(x.feats))


class RMSNorm(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32), requires_grad=True)

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, x):
        return rms_norm(x, 1 + self.scale)


class QKNorm(torch.nn.Module):
    def __init__(self, num_heads, head_dim):
        super().__init__()
        self.cos_scale = np.sqrt(20 / np.sqrt(head_dim))
        self.qscale = torch.nn.Parameter(
            torch.zeros(num_heads, head_dim, dtype=torch.float32), requires_grad=True
        )
        self.kscale = torch.nn.Parameter(
            torch.zeros(num_heads, head_dim, dtype=torch.float32), requires_grad=True
        )

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, q, k):
        q = rms_norm(q) * ((self.cos_scale + self.qscale)).type_as(q)
        k = rms_norm(k) * ((self.cos_scale + self.kscale)).type_as(k)
        return q, k


class ResidualNorm(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(hidden_dim, dtype=torch.float32), requires_grad=True)

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, res):
        return rms_norm(res, self.scale)


class LayerNorm(torch.nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32), requires_grad=True)
        self.shift = torch.nn.Parameter(torch.zeros(hidden_dim, dtype=torch.float32))

    @torch.amp.autocast("cuda", enabled=False)
    def forward(self, x):
        return layer_norm(x, 1 + self.scale, self.shift)
