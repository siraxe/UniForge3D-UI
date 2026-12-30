
from ...errors import GeometryDecodeError
from ...utils.torch_utils import cuda_workspace, flush
from itertools import product
from typing import Any, Dict, List, Mapping, Tuple
import numpy as np

import torch
import torch.nn.functional as F
from kandinsky3d.ops import decode_ops
from kandinsky3d.ops.mesh import dilate_coords
from kandinsky3d.ops.sparse import pcd_attn
from kandinsky3d.ops.rope import fused_ops, rope_nd

import kandinsky3d.runtime.sparse as sp
from kandinsky3d.nn.layers.embeddings import get_positional_encoding
from kandinsky3d.runtime.order import calc_order_partition

_vae_flash_pref = sp._vae_flash_pref
if sp._vae_use_sdpa:
    from kandinsky3d.runtime.dense_attention import sdpa_self as _flash_self, sdpa_cross as _flash_cross
elif _vae_flash_pref == "fa3":
    from flash_attn_interface import flash_attn_qkvpacked_func as _flash_self, flash_attn_func as _flash_cross
else:
    from flash_attn import flash_attn_qkvpacked_func as _flash_self, flash_attn_func as _flash_cross


def flash_self(qkv):
    orig_dtype = qkv.dtype
    if qkv.dtype == torch.float32:
        qkv = qkv.to(torch.float16)
    return _flash_self(qkv).to(orig_dtype)


def flash_cross(q, k, v):
    orig_dtype = q.dtype
    if q.dtype == torch.float32:
        q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
    return _flash_cross(q, k, v).to(orig_dtype)


def occupancy_attention(q, k, v):
    if _vae_flash_pref == "kandi":
        out = fused_ops().attention(q.squeeze(0), k.squeeze(0), v.squeeze(0))
        if out is not None:
            return out.unsqueeze(0)
    return flash_cross(q, k, v)


from diffusers.configuration_utils import ConfigMixin
from diffusers.models.modeling_utils import ModelMixin

from kandinsky3d.models.configuration_utils import constructor_parameters
from kandinsky3d.nn.layers.common import (
    LayerNorm,
    Linear,
    QKNorm,
    ResidualNorm,
    RMSNorm,
    SparseLinear,
    gated,
    swiglu,
)

class FlexConv3d(torch.nn.Module):

    def __init__(
        self,
        dim: int,
        kernel_size: int = 3,
        bias: bool = False,
    ):
        super(FlexConv3d, self).__init__()
        self.weight = torch.nn.Parameter(
            torch.empty(dim, kernel_size, kernel_size, kernel_size, dim, dtype=torch.float32),
            requires_grad=True,
        )
        scale = np.sqrt(3 / (dim * kernel_size * kernel_size * kernel_size / 2))
        torch.nn.init.uniform_(self.weight, -scale, scale)
        if bias:
            self.bias = torch.nn.Parameter(torch.zeros(dim, dtype=torch.float32), requires_grad=True)
        else:
            self.register_buffer('bias', torch.zeros(dim, dtype=torch.float32))


    def forward(self,
        feats: torch.Tensor,
        coords: torch.Tensor,
        shape: tuple[int,int,int,int,int],
        neighbours_cache = None,
    ):

        input_dtype = feats.dtype
        cache_ref = neighbours_cache if isinstance(neighbours_cache, list) else None
        if cache_ref is not None:
            neighbours_cache = cache_ref[0]

        import flex_gemm
        # Split-K autotuning changes the reduction order between installations.
        flex_gemm.ops.spconv.set_algorithm(flex_gemm.ops.spconv.Algorithm.MASKED_IMPLICIT_GEMM)

        w = self.weight
        w = w.to(feats.dtype)

        b = self.bias.to(feats.dtype)
        out, neighbours_cache = flex_gemm.ops.spconv.sparse_submanifold_conv3d(
            feats, coords.to(torch.int32), shape, w, b, neighbor_cache=neighbours_cache,
        )

        if cache_ref is not None:
            cache_ref[0] = neighbours_cache
            neighbours_cache = cache_ref
        return out.to(input_dtype), neighbours_cache


class SparseUpsample(torch.nn.Module):
    def __init__(self, dim, out_dim, patch_size=2, use_skip=True):
        super(SparseUpsample, self).__init__()
        self.patch_size = patch_size
        self.out_dim = out_dim
        self.weight = torch.nn.Parameter(torch.randn(patch_size * patch_size * patch_size * out_dim, dim, dtype=torch.float32).clamp(min=-3.0, max=3.0))
        self.bias = torch.nn.Parameter(torch.zeros(patch_size * patch_size * patch_size * out_dim, dtype=torch.float32))
        scale = np.sqrt(3 / dim)
        torch.nn.init.uniform_(self.weight, -scale, scale)
        self.use_skip = use_skip
        if use_skip:
            self.skip = Linear(dim, out_dim, bias=False)


    def forward(self, x: sp.SparseTensor):

        w = self.weight
        w = w.type_as(x.feats)

        # A fragmented occupancy cache may not fit the contiguous projection
        # and its gathered child rows, even with ample unused reserved memory.
        projected = len(x.feats) * w.size(0) * w.element_size()
        if x.feats.is_cuda and 2 * projected > torch.cuda.mem_get_info(x.device)[0]:
            torch.cuda.empty_cache()
        h = torch.nn.functional.linear(x.feats, w, self.bias.type_as(w))
        h = h.view(h.shape[0] * self.patch_size * self.patch_size * self.patch_size, self.out_dim)

        spatial_cache = x.get_spatial_cache()
        if "up_widx" in spatial_cache and "up_coords" in spatial_cache:
            feats = h[spatial_cache["up_widx"]]
            coords = spatial_cache["up_coords"]
            if self.use_skip:
                # Project each parent once before gathering repeated child rows.
                if torch.is_grad_enabled():
                    fskip = self.skip(x.feats)[spatial_cache["up_widx"] // (self.patch_size * self.patch_size * self.patch_size)]
                    feats = fskip + feats
                else:
                    # Inference needs neither the expanded parent tensor nor a
                    # second full child tensor for the skip branch.
                    del h
                    parent_skip = self.skip(x.feats)
                    for start in range(0, len(feats), 262144):
                        stop = start + 262144
                        parents = spatial_cache["up_widx"][start:stop] // self.patch_size ** 3
                        feats[start:stop] = parent_skip[parents] + feats[start:stop]
        else:
            coords = x.coords.clone()
            cube_shifts = torch.nonzero(torch.ones([self.patch_size, self.patch_size, self.patch_size], device=coords.device, dtype=coords.dtype))
            cube_shifts = torch.cat([torch.zeros_like(cube_shifts[:, :1]), cube_shifts], dim=-1)
            coords[:, 1:] *= self.patch_size
            coords = coords.unsqueeze(1) + cube_shifts
            coords = coords.flatten(0, 1)

            # restore sorted order
            coords, idx = coords.unique(dim=0, return_inverse=True)
            inv_idx = torch.zeros(len(idx), device=idx.device, dtype=idx.dtype).scatter_(
                0, idx, torch.arange(len(idx), device=idx.device, dtype=idx.dtype)
            )
            feats = h[inv_idx]

        out = sp.SparseTensor(feats, coords.int())
        out._scale = tuple([s * self.patch_size for s in x._scale])
        out._spatial_cache = x._spatial_cache

        return out

class SparseResBlock3d(torch.nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()

        self.conv1 = FlexConv3d(hidden_dim, kernel_size=3, bias=True)
        self.conv2 = FlexConv3d(hidden_dim, kernel_size=3, bias=False)

        self.norm = RMSNorm(hidden_dim)
        self.resnorm = ResidualNorm(hidden_dim)

    def _conv1(self, feats, coords, shape, neighbours):
        return self.conv1(F.silu(self.norm(feats)), coords, shape, neighbours)

    def _conv2(self, feats, coords, shape, neighbours):
        return self.conv2(F.silu(feats), coords, shape, neighbours)

    def _forward(
        self,
        x: torch.Tensor, coords: torch.Tensor,
        shape: tuple[int, int, int, int, int], neighbours
    ):
        h, neighbours = self._conv1(x, coords, shape, neighbours)
        h, neighbours = self._conv2(h, coords, shape, neighbours)
        x = x + self.resnorm(h)

        return x, neighbours

    def forward(self, x: sp.SparseTensor, res: int = None) -> sp.SparseTensor:

        feats, coords = x.feats, x.coords
        if res is None:
            max_coord = coords[:, 1:].max().item() + 1
            res = 1
            while res < max_coord:
                res *= 2
        shape = (x.shape[0], x.feats.shape[-1], res, res, res)

        neighbours = x.get_spatial_cache("flex_neighbours")
        out, neighbours = self._forward(feats, coords, shape, neighbours)

        x = x.replace(out)
        x.register_spatial_cache("flex_neighbours", neighbours)
        return x


class FFN(torch.nn.Module):
    def __init__(self, dim: int, out_dim: int = None, mul: int = 4):
        super().__init__()
        out_dim = out_dim or dim
        self.norm = RMSNorm(dim)
        self.ffn0 = Linear(dim, dim * mul * 2, bias=True)
        self.ffn1 = Linear(dim * mul, out_dim, bias=False)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        h, h_gate = self.ffn0(self.norm(x)).chunk(2, dim=-1)
        out = self.ffn1(swiglu(h_gate, h))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x)


class Pruner(torch.nn.Module):
    def __init__(self, dim: int, out_dim: int = None, mul: int = 1):
        super().__init__()
        self.ffn = FFN(dim, mul=mul)
        self.resffn = ResidualNorm(dim)
        self.out_norm = LayerNorm(dim)
        self.out_map = Linear(dim, out_dim, bias=True, zero_gain=True)

    def _forward(self, x: torch.Tensor) -> torch.Tensor:

        x = x + self.resffn(self.ffn(x))
        logit = self.out_map(self.out_norm(x))

        out = gated(logit, 50.0)

        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._forward(x)


def key_attention_orders(key_pcd, occ_res, orders, patch_size, sliding):
    if patch_size <= 0:
        return None
    batch, count = key_pcd.shape[:2]
    xyz = ((key_pcd / 2 + 0.5) * occ_res).floor().clamp(0, occ_res - 1).int()
    bidx = torch.arange(batch, device=xyz.device, dtype=torch.int32)
    coords = torch.cat([bidx[:, None, None].expand(batch, count, 1), xyz], dim=-1).reshape(-1, 4)
    return [calc_order_partition(coords, [count] * batch, mode=order,
                                 patch_size=patch_size, sliding=sliding) for order in orders]


class TransformerBlock(torch.nn.Module):

    def __init__(self, head_dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        hidden_dim = head_dim * num_heads
        self.attn_norm = RMSNorm(hidden_dim)
        self.qk_norm = QKNorm(num_heads, head_dim)
        self.to_qkv = Linear(hidden_dim, hidden_dim * 3, bias=False)
        self.to_out = Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_resnorm = ResidualNorm(hidden_dim)

        self.ffn_norm = RMSNorm(hidden_dim)
        self.ffn0 = Linear(hidden_dim, hidden_dim * 8, bias=True)
        self.ffn1 = Linear(hidden_dim * 4, hidden_dim, bias=False)
        self.ffn_resnorm = ResidualNorm(hidden_dim)

    def _forward(self, x: torch.Tensor, pos: torch.Tensor, attn_order=None, window=-1) -> torch.Tensor:

        # attn
        h = self.attn_norm(x)
        qkv = self.to_qkv(h).view(*h.shape[:2], 3, self.num_heads, self.head_dim)

        q, k, v = qkv.unbind(dim=-3)
        q, k = self.qk_norm(q, k)
        qkv = torch.stack([q, k, v], dim=-3)
        del q, k, v
        if attn_order is None:
            h = flash_self(qkv)
        else:
            h = sp.sparse_windowed_sdp(qkv.flatten(0, 1), *attn_order, window=window)
            h = h.reshape(*x.shape[:2], self.num_heads, self.head_dim)
        del qkv
        h = self.to_out(h.view(*h.shape[:2], -1))
        x = x + self.attn_resnorm(h)

        h, gate = self.ffn0(self.ffn_norm(x)).chunk(2, dim=-1)
        h = self.ffn1(swiglu(gate, h))
        x = x + self.ffn_resnorm(h)
        return x

    def forward(self, x: torch.Tensor, pos: torch.Tensor = None, attn_order=None, window=-1) -> torch.Tensor:
        return self._forward(x, pos, attn_order, window)


class SparseMHA(torch.nn.Module):
    def __init__(
        self,
        head_dim: int = 48,
        num_heads: int = 16,
        window: int = -1,
        rope_freq: int = 256,
    ):
        super().__init__()

        self.window = window
        self.rope_freq = rope_freq
        self.head_dim = head_dim
        self.num_heads = num_heads
        channels = head_dim * num_heads
        self.qk_norm = QKNorm(num_heads, head_dim)
        self.norm = RMSNorm(channels)
        self.to_qkv = Linear(channels, 3 * channels, bias=False)
        self.to_out = Linear(channels, channels, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        lens: List[int],
        fwd_indices: torch.Tensor,
        bwd_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:

        qkv_feats = self.to_qkv(self.norm(x)).view(-1, 3, self.num_heads, self.head_dim)

        q, k, v = qkv_feats.unbind(dim=-3)
        q, k = self.qk_norm(q, k)
        q, k = rope_nd(q[None,], pos[None,], freq=self.rope_freq)[0], rope_nd(k[None,], pos[None,], freq=self.rope_freq)[0]
        qkv_feats = torch.stack([q, k, v], dim=-3)
        del q, k, v

        attn = sp.sparse_windowed_sdp(
            qkv_feats,
            fwd_indices,
            bwd_indices,
            cu_seqlens,
            max_len,
            window=self.window,
        )
        attn = self.to_out(attn.reshape(-1, self.num_heads * self.head_dim))

        return attn


class SparseTransformerBlock(torch.nn.Module):
    def __init__(
        self,
        head_dim: int = 48,
        num_heads: int = 16,
        order_idx: int = 0,
        window: int = -1,
        rope_freq: int = 256,
    ):
        super().__init__()
        self.order_idx = order_idx
        hidden_dim = head_dim * num_heads
        self.attn = SparseMHA(
            head_dim=head_dim,
            num_heads=num_heads,
            window=window, rope_freq=rope_freq,

        )
        self.attn_resnorm = ResidualNorm(hidden_dim)
        self.ffn = FFN(head_dim * num_heads)
        self.ffn_resnorm = ResidualNorm(hidden_dim)

    def _forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        lens: List[int],
        fwd_indices: torch.Tensor,
        bwd_indices: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_len: int
    ):

        x = x + self.attn_resnorm(self.attn(x, pos, lens, fwd_indices, bwd_indices, cu_seqlens, max_len))
        x = x + self.ffn_resnorm(self.ffn(x))

        return x


    def forward(self, x: sp.SparseTensor, pos: torch.Tensor) -> sp.SparseTensor:
        fwd_indices, bwd_indices, cu_seqlens, max_len = x.get_spatial_cache(f"attn_order{self.order_idx}")
        lens = [lay.stop - lay.start for lay in x.layout]
        out = self._forward(x.feats, pos, lens, fwd_indices, bwd_indices, cu_seqlens, max_len)
        return x.replace(out)


class CrossBlock(torch.nn.Module):

    def __init__(self, num_heads, head_dim, mul = 4, qdim=None, kdim=None, attention=flash_cross):
        super().__init__()
        self.attention = attention
        self.head_dim = head_dim
        self.num_heads = num_heads
        dim = head_dim * num_heads

        if qdim is None:
            qdim = dim

        if kdim is None:
            kdim = dim

        self.qnorm = RMSNorm(qdim)
        self.qmap = Linear(qdim, dim, bias=False)

        self.kvnorm = RMSNorm(kdim)
        self.kvmap = Linear(kdim, dim * 2, bias=False)
        self.qk_norm = QKNorm(dim // head_dim, head_dim)

        self.out = Linear(dim, qdim, bias=False)
        self.resnorm = ResidualNorm(qdim)

        self.ffn = FFN(qdim,  mul=mul)
        self.ffn_resnorm = ResidualNorm(qdim)


    def forward(self, q: torch.Tensor, feat: torch.Tensor, lays: List[slice]) -> torch.Tensor:
        x = q
        q = self.qmap(self.qnorm(x))
        feat = self.kvnorm(feat)
        k, v = self.kvmap(feat).chunk(2, dim=-1)
        qnrm, knrm = self.qk_norm(q.view(-1, self.num_heads, self.head_dim), k.view(-1, self.num_heads, self.head_dim))
        q, k = qnrm.view(*q.shape), knrm.view(*k.shape)
        out = torch.cat([
            self.attention(
                q[lay].view(1, -1, self.num_heads, self.head_dim),
                k[bidx].view(1, -1, self.num_heads, self.head_dim),
                v[bidx].view(1, -1, self.num_heads, self.head_dim),
            ).view(-1, self.num_heads * self.head_dim)
            for bidx, lay in enumerate(lays)
        ])
        x = x + self.resnorm(self.out(out))
        x = x + self.ffn_resnorm(self.ffn(x))
        return x


class HybridTransformerDecoder(torch.nn.Module):
    def __init__(
        self,
        latent_dim: int = 16,
        occ_res: int = 128,
        head_dim: int = 48,
        decoder_depth: int = 16,
        decoder_dim: int = 768,
        orders: List[str] = ("h", "ht1", "h1", "ht"),
        key_attn_patch_size: int = 0,
        sliding: bool = True,
        **kwargs,
    ):
        super().__init__()
        self.decoder_dim = decoder_dim
        self.input_map = Linear(latent_dim, decoder_dim, bias=True)
        self.input_pos = Linear(3 + 54, decoder_dim, bias=False)
        self.occ_res = occ_res
        self.orders = orders
        self.key_attn_patch_size = key_attn_patch_size
        self.key_attn_sliding = sliding
        self.blocks = torch.nn.ModuleList([
            TransformerBlock(
                head_dim=head_dim,
                num_heads=decoder_dim // head_dim,

            )
            for _ in range(decoder_depth)
        ])

    def forward(self, latent: torch.Tensor, key_pcd: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.input_map(latent)
        h = h + self.input_pos(torch.cat([key_pcd, get_positional_encoding(key_pcd, scale=512, features=54, include_pi=False, logspace=True).type_as(key_pcd)], dim=-1))
        attn_orders = key_attention_orders(key_pcd, self.occ_res, self.orders,
                                          self.key_attn_patch_size, self.key_attn_sliding)
        window = self.key_attn_patch_size // 2 if self.key_attn_sliding else -1
        for block_idx, block in enumerate(self.blocks):
            order = attn_orders[block_idx % len(attn_orders)] if attn_orders is not None else None
            h = block(h, key_pcd * self.occ_res / 2, order, window)
        return {"feats": h}


class HybridOccupancyDecoder(torch.nn.Module):

    def __init__(
        self,
        res: int = 128,
        decoder_dim: int = 768,
        occ_dim: int = None,
        head_dim: int = 48,
        occ_head_dim: int = None,
        **kwargs,
    ):
        super().__init__()
        self.res = res
        if occ_dim is None:
            occ_dim = decoder_dim
        self.occ_dim = occ_dim

        if occ_head_dim is None:
            occ_head_dim = head_dim
        self.head_dim = occ_head_dim


        self.coarse_pos = Linear(3 + 54, self.occ_dim, bias=True)
        self.decoder = CrossBlock(self.occ_dim // self.head_dim, self.head_dim, kdim=decoder_dim, mul=2,
                                  attention=occupancy_attention)

        self.occ_nrm = LayerNorm(self.occ_dim)
        self.occ_out = Linear(self.occ_dim, 1, bias=True, zero_gain=True)


    def _forward(
        self,
        key_pcd: torch.Tensor,
        feats: torch.Tensor,
        coarse_pos: torch.Tensor,
        coarse_layout: list,
    ):

        qfeat = self.coarse_pos(torch.cat([coarse_pos, get_positional_encoding(coarse_pos, scale=512, features=54, include_pi=False, logspace=True).type_as(coarse_pos)], dim=-1))
        qfeat = self.decoder(qfeat, feats, coarse_layout)

        occ_logits = self.occ_out(self.occ_nrm(qfeat)).squeeze(-1)
        occ_logits = gated(occ_logits, 50.0)

        return occ_logits

    def forward(
        self,
        key_pcd: torch.Tensor,
        feats: torch.Tensor,
        coarse_pos: torch.Tensor,
        coarse_lay: list,
    ):
        return self._forward(key_pcd, feats, coarse_pos, coarse_lay)


class HybridUpsampler(ModelMixin, ConfigMixin):

    @classmethod
    def from_vae_inference_config(cls, vae_section: Mapping[str, Any]) -> "HybridUpsampler":
        parameters = constructor_parameters(cls)
        return cls(**{key: value for key, value in vae_section.items() if key in parameters})

    def __init__(
        self,
        res: int = 128,
        occ_res: int = 128,
        decoder_dim: int = 768,
        head_dim: int = 48,
        sparse_head_dim: int = 48,
        up_dims: Tuple[int, ...] = (768, 384, 192),
        up_depths: Tuple[int, ...] = (3, 3, 3),
        up_dilation: int = 1,
        up_chunks: int = 1,
        voxel_limits: Tuple[int, ...] = (600_000, 2_400_000, 9_600_000),
        prune_thresholds: Tuple[float, ...] | float | List[float] = 0.0,
        orders: Tuple[str, ...] | List[str] = ("h", "ht1", "h1", "ht"),
        adj_first: bool = False,
        patch_size: int = 1024,
        sliding: bool = True,
        decoder_sparse_depth: int = 0,
        cross_freq: int = 4,
        use_skip: bool = True,
    ):
        super().__init__()
        if isinstance(prune_thresholds, (int, float)):
            prune_thresholds = [prune_thresholds] * (len(up_dims) - 1)
        self.register_to_config(
            res=res, occ_res=occ_res, decoder_dim=decoder_dim, head_dim=head_dim,
            sparse_head_dim=sparse_head_dim, up_dims=up_dims, up_depths=up_depths,
            up_dilation=up_dilation, up_chunks=up_chunks, voxel_limits=voxel_limits,
            prune_thresholds=prune_thresholds, orders=orders, adj_first=adj_first,
            patch_size=patch_size, sliding=sliding, decoder_sparse_depth=decoder_sparse_depth,
            cross_freq=cross_freq, use_skip=use_skip,
        )
        self._build_submodules()

    def _build_submodules(self) -> None:
        cfg = self.config
        up_dims = tuple(cfg.up_dims)
        up_depths = tuple(cfg.up_depths)
        decoder_dim = cfg.decoder_dim
        head_dim = cfg.head_dim
        decoder_sparse_depth = cfg.decoder_sparse_depth
        orders = list(cfg.orders)
        patch_size = cfg.patch_size
        sliding = cfg.sliding
        cross_freq = cfg.cross_freq
        sparse_head_dim = cfg.sparse_head_dim
        use_skip = cfg.use_skip

        assert decoder_sparse_depth > 0, "current model support only decoder_sparse_depth > 0"
        sparse_dim = up_dims[0]
        self.sparse_pos = Linear(3 + 54, sparse_dim, bias=True)
        self.sparse_decoders = torch.nn.ModuleList(
            [
                CrossBlock(
                    decoder_dim // head_dim, head_dim, qdim=sparse_dim, mul=2
                )
                for _ in range((decoder_sparse_depth + cross_freq - 1) // cross_freq)
            ]
        )
        self.sparse_blocks = torch.nn.ModuleList(
            [
                SparseTransformerBlock(
                    head_dim=sparse_head_dim,
                    num_heads=sparse_dim // sparse_head_dim,
                    order_idx=idx % len(orders),
                    rope_freq=cfg.occ_res * 2,
                    window=patch_size // 2 if sliding else -1,
                )
                for idx in range(decoder_sparse_depth)
            ]
        )

        res_padding = 0
        res_layer = len(up_dims) - 1
        while res_layer >= 0:
            res_padding = (res_padding + 1) // 2
            res_padding += up_depths[res_layer] * 2
            res_layer -= 1
        self.res_padding = res_padding

        self.up_blocks = torch.nn.ModuleList([])
        self.ups = torch.nn.ModuleList([])
        self.prunes = torch.nn.ModuleList([])
        for idx in range(len(up_dims)):
            if idx == 0:
                self.ups.append(
                    SparseLinear(
                        decoder_dim if decoder_sparse_depth == 0 else up_dims[0],
                        up_dims[0],
                        bias=False,
                    )
                )
            else:
                self.ups.append(
                    SparseUpsample(up_dims[idx - 1], up_dims[idx], patch_size=2, use_skip=use_skip)
                )

            if idx < len(up_dims) - 1:
                self.prunes.append(
                    Pruner(up_dims[idx], 8, mul=2)
                )
            else:
                self.prunes.append(torch.nn.Identity())

            blocks = torch.nn.ModuleList([])
            for _ in range(up_depths[idx]):
                blocks.append(
                    SparseResBlock3d(hidden_dim=up_dims[idx])
                )
            self.up_blocks.append(blocks)

    @property
    def res(self) -> int:
        return self.config.res

    @property
    def decoder_dim(self) -> int:
        return self.config.decoder_dim

    @property
    def head_dim(self) -> int:
        return self.config.head_dim

    @property
    def up_dilation(self) -> int:
        return self.config.up_dilation


    @property
    def up_chunks(self) -> int:
        return self.config.up_chunks

    @property
    def fine_res(self) -> int:
        return self.config.res << (len(tuple(self.config.up_dims)) - 1)

    @property
    def up_dims(self) -> Tuple[int, ...]:
        return tuple(self.config.up_dims)

    @property
    def voxel_limits(self) -> Tuple[int, ...]:
        return tuple(self.config.voxel_limits)

    @property
    def occ_res(self) -> int:
        return self.config.occ_res

    @property
    def prune_thresholds(self) -> List[float]:
        return list(self.config.prune_thresholds)


    @property
    def orders(self) -> List[str]:
        return list(self.config.orders)

    @property
    def cross_freq(self) -> int:
        return self.config.cross_freq

    @property
    def sparse_depth(self) -> int:
        return self.config.decoder_sparse_depth

    @property
    def order_kwargs(self) -> Dict[str, Any]:
        return {
            "patch_size": self.config.patch_size,
            "adj_first": self.config.adj_first,
            "sliding": self.config.sliding,
        }

    def _extend_coords(self, coords, batch_size, dilate, curr_res):
        offset = torch.tensor(
            [curr_res ** 3, curr_res ** 2, curr_res, 1],
            device=coords.device, dtype=torch.int64,
        )
        code = (coords * offset).sum(dim=-1, dtype=torch.int64)
        dcoords = dilate_coords(
            coords, batch_size=batch_size, dilate=dilate, grid_res=curr_res
        ).int().contiguous()
        dcode = (dcoords * offset).sum(dim=-1, dtype=torch.int64)
        orig_idx = torch.searchsorted(dcode, code)
        assert torch.equal(dcode[orig_idx], code)
        return dcoords, orig_idx

    @torch.no_grad()
    def _get_up_coords(self, coords, occ_mask, res):
        cube_shifts = torch.nonzero(torch.ones([2, 2, 2], dtype=torch.int32)).int()
        cube_shifts = torch.cat([torch.zeros_like(cube_shifts[:, :1]), cube_shifts], dim=-1)
        up_coords = coords.clone().int()
        up_coords[:, 1:] *= 2
        up_coords = (up_coords.unsqueeze(1) + cube_shifts.type_as(up_coords)).view(len(up_coords) * 8, 4)

        up_hidx = occ_mask.nonzero().view(-1)
        up_coords = up_coords[up_hidx]

        offset = torch.tensor([res ** 3, res ** 2, res, 1], device=up_coords.device, dtype=torch.int64)
        code = (up_coords * offset).sum(dim=-1, dtype=torch.int64)
        perm = torch.argsort(code)
        return up_coords[perm], up_hidx[perm]

    def chunked_upsample(
        self,
        h: sp.SparseTensor,
        blocks: List,
        layer_idx: int,
    ) -> tuple:

        up_chunks = max(1, self.up_chunks >> (len(self.up_blocks) - layer_idx - 1))
        if not torch.is_grad_enabled():
            # Allow for inputs, outputs, neighbors, scratch and allocator fragmentation.
            # Sparse surface area per tile scales roughly as 1 / tiles².
            room = cuda_workspace(h.device)
            if room >= 7 * h.feats.nbytes:
                for block in blocks:
                    h = block(h, res=self.res << layer_idx)
                h.get_spatial_cache().pop("flex_neighbours", None)
                return h.feats, None
            while up_chunks > 2 and room >= (1.5 + 6 / (up_chunks // 2)**2) * h.feats.nbytes:
                up_chunks //= 2

        curr_res = self.res << layer_idx
        chunk_size = curr_res // up_chunks
        padding = 2 * len(blocks)

        if (getattr(self, "fast_fmc", False) and not torch.is_grad_enabled()
                and h.coords.is_contiguous() and 0 < len(h.coords) < 2**28
                and curr_res % up_chunks == 0 and 2 * padding < chunk_size):
            return decode_ops.run_tiles(h, blocks, up_chunks, chunk_size, padding)

        hx, hy, hz = h.coords[:, 1:].unbind(dim=-1)

        chunk_coords, chunk_feats = [], []
        if not torch.is_grad_enabled():
            out_feats = torch.empty_like(h.feats)
        for i, j, k in product(range(up_chunks), range(up_chunks), range(up_chunks)):

            chunk_mask  = (chunk_size * i - padding <= hx) & (hx < chunk_size * (i+1) + padding)
            chunk_mask &= (chunk_size * j - padding <= hy) & (hy < chunk_size * (j+1) + padding)
            chunk_mask &= (chunk_size * k - padding <= hz) & (hz < chunk_size * (k+1) + padding)

            _coords = h.coords[chunk_mask]
            if len(_coords) == 0:
                continue

            xx, yy, zz = _coords[:, 1:].unbind(dim=-1)
            out_mask  = (chunk_size * i <= xx) & (xx < chunk_size * (i+1))
            out_mask &= (chunk_size * j <= yy) & (yy < chunk_size * (j+1))
            out_mask &= (chunk_size * k <= zz) & (zz < chunk_size * (k+1))
            if out_mask.sum().item() == 0:
                continue

            _h = sp.SparseTensor(h.feats[chunk_mask], _coords, h.shape)
            for block in blocks:
                _h = block(_h)
            if torch.is_grad_enabled():
                chunk_coords.append(_h.coords[out_mask])
                chunk_feats.append(_h.feats[out_mask])
            else:
                out_idx = torch.nonzero(chunk_mask, as_tuple=True)[0][out_mask]
                out_feats[out_idx] = _h.feats[out_mask]
                del out_idx
            del chunk_mask, _coords, xx, yy, zz, out_mask, _h
            flush(generation=0)

        if not torch.is_grad_enabled():
            return out_feats, None
        chunk_feats = torch.cat(chunk_feats)
        chunk_coords = torch.cat(chunk_coords)


        offset = torch.tensor(
            [curr_res * curr_res * curr_res, curr_res * curr_res, curr_res, 1],
            device=h.device, dtype=torch.int64,
        )
        chunk_code = (chunk_coords * offset).sum(dim=-1, dtype=torch.int64)
        chunk_order = torch.argsort(chunk_code)

        return chunk_feats, chunk_order


    def forward(
        self,
        key_pcd: torch.Tensor,
        feats: torch.Tensor,
        coords: torch.Tensor,
    ):
        B = len(feats)
        device = feats.device

        xpos = (coords[:, 1:].float() + 0.5) / self.res * 2 - 1
        sparse_feats = self.sparse_pos(torch.cat([xpos, get_positional_encoding(xpos, scale=512, features=54, include_pi=False, logspace=True).type_as(xpos)], dim=-1))
        h = sp.SparseTensor(sparse_feats, coords)

        sp.put_attn_orders(h, self.orders, **self.order_kwargs)
        for block_idx, block in enumerate(self.sparse_blocks):
            if block_idx % self.cross_freq == 0:
                if self.training:
                    feat = self.sparse_decoders[block_idx // self.cross_freq](h.feats, feats, h.layout)
                else:
                    assert len(feats) == 1, 'eval batch 1 only supported'
                    feat = torch.cat([
                        self.sparse_decoders[block_idx // self.cross_freq](hf, feats, [slice(None)])
                        for hf in h.feats.split(262144)
                    ])
                h = h.replace(feat)
            h = block(h, xpos * self.occ_res / 2)

        for layer_idx, (blocks, up, prune) in enumerate(
            zip(self.up_blocks, self.ups, self.prunes)
        ):

            h = up(h)
            curr_res = self.res * (1 << layer_idx)

            if self.up_dilation > 0 and layer_idx > 0: # dilation for layer 0 done before with occupancy decoder
                dcoords, orig_idx = self._extend_coords(
                    h.coords, B, self.up_dilation, curr_res
                )
                dfeats = h.feats.new_zeros((len(dcoords), h.feats.shape[-1]))
                dfeats.scatter_add_(0, orig_idx[:, None].expand_as(h.feats), h.feats)
                h = sp.SparseTensor(dfeats, dcoords, h.shape)
                del dfeats, dcoords, orig_idx


            # Reuse cached CUDA blocks until mesh extraction releases them.
            if self.up_chunks > 1 and len(blocks):
                chunk_feats, chunk_order = self.chunked_upsample(h, blocks, layer_idx)
                h = h.replace(chunk_feats if chunk_order is None else chunk_feats[chunk_order])
                del chunk_feats, chunk_order
            else:
                for block_idx, block in enumerate(blocks):
                    h = block(h)


            if layer_idx < len(self.up_blocks) - 1:
                logits = torch.cat([prune(feat).view(-1) for feat in h.feats.split(262144)]).view(len(h.coords) * 8)

                occ_mask = logits > self.prune_thresholds[layer_idx]
                active_voxels = occ_mask.sum(dtype=torch.int64).item()
                if layer_idx < len(self.voxel_limits) and (
                    active_voxels > self.voxel_limits[layer_idx] or active_voxels == 0
                ):
                    raise GeometryDecodeError("upsampler_pruning", count=active_voxels,
                                              limit=self.voxel_limits[layer_idx], layer=layer_idx)

                up_coords, up_hidx = self._get_up_coords(h.coords, occ_mask, curr_res * 2)
                h.register_spatial_cache("up_coords", up_coords)
                h.register_spatial_cache("up_widx", up_hidx)
                del logits, occ_mask, up_coords, up_hidx

        return {
            "sparse_coords": h.coords,
            "sparse_feats": h.feats,
        }


class HybridField(torch.nn.Module):
    def __init__(
        self,
        pcd_head_dim: int = 24,
        field_head_dim: int = None,
        field_dim: int = None,
        field_attn_k: int = 16,
        fine_res: int = 512,
        pcd_scale: int = None,
        field_share_group: int = 1,
        **kwargs,
    ):
        super().__init__()
        pcd_head_dim = field_head_dim or pcd_head_dim
        if (field_dim, pcd_head_dim, field_share_group) != (96, 24, 1) or not 1 <= field_attn_k <= 32:
            raise ValueError("HybridField requires four independent 24-channel heads and 1 to 32 neighbors")
        self.field_dim = field_dim
        self.field_attn_k = field_attn_k
        self.feats = 39  # rel feats
        self.fine_res = fine_res

        if pcd_scale is None:
            pcd_scale = fine_res / np.sqrt(3)
        self.pcd_scale = pcd_scale


        self.qpos = Linear(3 + 66, self.field_dim, bias=True, zero_gain=True)

        self.feat_norm = RMSNorm(self.field_dim)
        self.kv_map = Linear(self.field_dim, self.field_dim * 2, bias=False)

        self.field_attn_weights = torch.nn.Parameter(
            torch.rand(self.field_dim // pcd_head_dim // field_share_group, 3, self.feats, pcd_head_dim, dtype=torch.float32).mul(2).add(-1).mul(np.sqrt(3 / self.feats)),
            requires_grad=True,
        )


        self.to_out = Linear(self.field_dim, self.field_dim, bias=True)
        self.ffn = FFN(self.field_dim, mul=2)

        self.out_norm = LayerNorm(self.field_dim)
        self.out_map = Linear(self.field_dim, 1, bias=True, zero_gain=True)


    def _forward(
        self,
        key_pcd: torch.Tensor,
        key_feat: torch.Tensor,
        queries: torch.Tensor,
        corner_table=None,
        lattice_lookup=None,
    ):
        if corner_table is None:
            query_features = torch.cat([
                queries,
                get_positional_encoding(
                    queries, scale=2048, features=66, include_pi=False, logspace=True
                ).type_as(queries),
            ], dim=-1)
        else:
            query_features = decode_ops.encode_corners(queries, corner_table)
        qfeat = self.qpos(query_features)

        kfeat, vfeat = self.kv_map(self.feat_norm(key_feat)).chunk(2, dim=-1)

        rel_weights = self.field_attn_weights.float()

        if lattice_lookup is not None:
            index, start = lattice_lookup
            attn_out = index.attend(queries, start, key_pcd, qfeat, kfeat, vfeat)
        else:
            attn_out = pcd_attn(
                keypoints=queries,
                key_feat=qfeat,
                points=key_pcd,
                point_kfeat=kfeat,
                point_vfeat=vfeat,
                weights=rel_weights,
                K=self.field_attn_k,
                radius=3 * (1 - 1e-6) * np.sqrt(3) / self.fine_res,
                coord_scale=self.pcd_scale,
            )

        qfeat = qfeat + self.to_out(attn_out)

        qfeat = qfeat + self.ffn(qfeat)
        qfeat = self.out_norm(qfeat)
        x = self.out_map(qfeat)

        return x.view(*queries.shape[:-1])

    def forward(
        self,
        key_pcd,
        key_feat,
        queries,
        corner_table=None,
        lattice_lookup=None,
    ):
        return self._forward(
            key_pcd,
            key_feat,
            queries,
            corner_table=corner_table,
            lattice_lookup=lattice_lookup,
        )
