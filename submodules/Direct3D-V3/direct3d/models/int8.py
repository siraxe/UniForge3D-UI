"""Support for INT8 checkpoints in the "direct3d-v3-w8g32" format.

Large Linear weights are stored as `<name>.weight.q8` (int8, symmetric, -127..127) plus
`<name>.weight.s` (fp32, one scale per group of `group` consecutive input weights).
Every other tensor is stored under its normal name.

Int8Linear keeps the weights in int8 and rebuilds the fp16 weight right before each matmul,
so the computation runs in fp16 on any CUDA GPU.
"""

import torch
import torch.nn.functional as F
from torch import nn

FORMAT = "direct3d-v3-w8g32"
Q_SUFFIX = ".q8"
S_SUFFIX = ".s"
DEFAULT_GROUP = 32


def dequantize(q8, scale, group, dtype):
    out_features, in_features = q8.shape
    weight = q8.float().view(out_features, in_features // group, group) * scale.float().view(
        out_features, in_features // group, 1
    )
    return weight.view(out_features, in_features).to(dtype)


class Int8Linear(nn.Module):
    def __init__(
        self, in_features, out_features, bias=True, *, group=DEFAULT_GROUP, compute_dtype=torch.float16, device=None
    ):
        super().__init__()
        if in_features % group:
            raise ValueError(f"in_features ({in_features}) must be divisible by the group size ({group}).")
        self.in_features = in_features
        self.out_features = out_features
        self.group = group
        self.q8 = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.int8, device=device), requires_grad=False)
        self.s = nn.Parameter(
            torch.empty(out_features, in_features // group, dtype=torch.float32, device=device), requires_grad=False
        )
        self.bias = (
            nn.Parameter(torch.empty(out_features, dtype=compute_dtype, device=device), requires_grad=False)
            if bias
            else None
        )

    def forward(self, x):
        dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
        weight = dequantize(self.q8, self.s, self.group, dtype)
        bias = None if self.bias is None else self.bias.to(dtype)
        return F.linear(x.to(dtype), weight, bias)

    def extra_repr(self):
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, group={self.group}"
        )
