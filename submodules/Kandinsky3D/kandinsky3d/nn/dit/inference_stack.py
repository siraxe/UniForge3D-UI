import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field
from typing import Any, Mapping

from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.modeling_utils import ModelMixin

from kandinsky3d.nn.layers.embeddings import get_time_encoding
from kandinsky3d.ops.rope import cached_rope, fused_ops, rope_phases
from kandinsky3d.runtime.flash_attn_backend import flash_backend, sdpa_context

from ..layers.common import Linear, layer_norm, rms_norm, swiglu

_dit_flash_pref = flash_backend("DIT")
if _dit_flash_pref == "fa3":
    from flash_attn_interface import flash_attn_varlen_func as _flash_backend
elif _dit_flash_pref == "fa2":
    from flash_attn import flash_attn_varlen_func as _flash_backend


def mp_mod(x, scale, shift):
    return rms_norm(x) * (1 + scale[:, None]).type_as(x) + shift[:, None].type_as(x)


def mp_residual(x, delta, gate_logit):
    a = torch.tanh(gate_logit[:, None])
    return x + a.type_as(x) * rms_norm(delta)


@dataclass(frozen=True)
class BranchLayout:
    obj_sizes: tuple[int, ...]
    cond_sizes: tuple[int, ...]
    # Order: all B self-attention jobs, then all B cross-attention jobs.
    obj_pair_seqlens: torch.Tensor
    cond_pair_seqlens: torch.Tensor
    obj_pair_kv_seqlens: torch.Tensor
    cond_pair_kv_seqlens: torch.Tensor
    cond_batch_index: torch.Tensor
    rope_tables: dict = field(default_factory=dict, compare=False, repr=False)

    @staticmethod
    def build(x, cond):
        if len(cond) != x.shape[0] or x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError("Geometry must be nonempty and have one image sequence per sample")
        sizes = tuple(int(c.shape[0]) for c in cond)
        # CFG already supplies five null tokens. Empty image sequences are rejected,
        # rather than relying on undefined zero-key softmax behavior in a CUDA kernel.
        if any(n <= 0 for n in sizes):
            raise ValueError("Image sequences must contain at least one token (including CFG)")
        obj_sizes = (int(x.shape[1]),) * int(x.shape[0])
        # Only metadata is batched: self and cross keep SEPARATE softmax domains.
        # Build once per model forward, not in every block/checkpoint recomputation.
        def seqlens(lengths):
            return torch.tensor(np.cumsum((0,) + lengths), device=x.device, dtype=torch.int32)
        return BranchLayout(
            obj_sizes, sizes,
            seqlens(obj_sizes * 2), seqlens(sizes * 2),
            seqlens(obj_sizes + sizes), seqlens(sizes + obj_sizes),
            torch.tensor(np.repeat(np.arange(len(sizes)), sizes), device=x.device, dtype=torch.long),
        )


def branch_attention(q, k, v, q_lengths, kv_lengths, q_sizes, kv_sizes):
    if q.is_cuda:
        return _flash_backend(
            q if q.stride(-1) == 1 else q.contiguous(),
            k if k.stride(-1) == 1 else k.contiguous(),
            v if v.stride(-1) == 1 else v.contiguous(),
            q_lengths, kv_lengths, max(q_sizes), max(kv_sizes),
        )
    return _sdpa(q, k, v, q_sizes, kv_sizes)


def _sdpa(q, k, v, q_sizes, kv_sizes):
    if _dit_flash_pref == "kandi" and len(q_sizes) == 1:
        out = fused_ops().attention(q, k, v)
        if out is not None:
            return out
    outputs = []
    qo = ko = 0
    for nq, nk in zip(q_sizes, kv_sizes):
        outputs.append(F.scaled_dot_product_attention(
            q[qo:qo+nq].transpose(0, 1)[None],
            k[ko:ko+nk].transpose(0, 1)[None],
            v[ko:ko+nk].transpose(0, 1)[None],
            dropout_p=0.0, is_causal=False,
        )[0].transpose(0, 1))
        qo += nq
        ko += nk
    return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


def branch_rope(x, pos, freq, tables):

    axes = pos.shape[-1]
    width = (x.shape[-1] // (2 * axes)) * (2 * axes)
    if width == 0:
        raise ValueError(f"Head dimension {x.shape[-1]} is too small for {axes}D RoPE")
    if x.is_cuda:
        rotated = cached_rope(x[..., :width].contiguous(), pos, freq, tables)
    else:
        pairs = width // (axes * 2)
        c, s = rope_phases(pos, freq, pairs)
        c, s = c.unsqueeze(-3), s.unsqueeze(-3)
        a, b = x[..., :width].double().reshape(*x.shape[:-1], axes, 2, pairs).unbind(-2)
        rotated = torch.stack((a * c - b * s, b * c + a * s), dim=-2)
        rotated = rotated.reshape(*x.shape[:-1], width).to(x.dtype)
    if width == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., width:]), dim=-1)


def paired_attention(q_self, k_self, v_self, q_cross, k_cross, v_cross, layout, *, image=False):
    if q_self.is_cuda and _dit_flash_pref in ("sdpa", "kandi"):
        sizes, other = (layout.cond_sizes, layout.obj_sizes) if image else (layout.obj_sizes, layout.cond_sizes)
        # A dense math fallback would materialize the full 32768 x 32768 attention matrix.
        with sdpa_context(q_self.device, dense=True):
            return (_sdpa(q_self, k_self, v_self, sizes, sizes),
                    _sdpa(q_cross, k_cross, v_cross, sizes, other))
    if image:
        q_sizes = layout.cond_sizes * 2
        kv_sizes = layout.cond_sizes + layout.obj_sizes
        q_lengths, kv_lengths = layout.cond_pair_seqlens, layout.cond_pair_kv_seqlens
    else:
        q_sizes = layout.obj_sizes * 2
        kv_sizes = layout.obj_sizes + layout.cond_sizes
        q_lengths, kv_lengths = layout.obj_pair_seqlens, layout.obj_pair_kv_seqlens
    out = branch_attention(
        torch.cat((q_self, q_cross), dim=0),
        torch.cat((k_self, k_cross), dim=0),
        torch.cat((v_self, v_cross), dim=0),
        q_lengths, kv_lengths, q_sizes, kv_sizes,
    )
    return out.split((q_self.shape[0], q_cross.shape[0]), dim=0)


def _cond_mod_layout(x, scale, shift, layout):
    """One norm; no list of per-image modulation outputs to concatenate."""
    h = rms_norm(x) # TODO may be layer_norm
    scale, shift = (1 + scale).to(h.dtype), shift.to(h.dtype)
    if len(set(layout.cond_sizes)) == 1:
        shaped = h.reshape(len(layout.cond_sizes), layout.cond_sizes[0], -1)
        return (shaped * scale[:, None] + shift[:, None]).reshape_as(x)
    index = layout.cond_batch_index
    return h * scale.index_select(0, index) + shift.index_select(0, index)


def _cond_residual_layout(x, delta, gate, layout):
    h = rms_norm(delta) # TODO make delta norm conditional
    gate = torch.tanh(gate).to(x.dtype)
    if len(set(layout.cond_sizes)) == 1:
        shaped = h.reshape(len(layout.cond_sizes), layout.cond_sizes[0], -1)
        return x + (shaped * gate[:, None]).reshape_as(x)
    return x + h * gate.index_select(0, layout.cond_batch_index)


MP_TRANSFORMER_BLOCK_KEYS = frozenset({
    "shared",
    "head_dim",
    "num_heads",
    "ffn_rate",
    "clf_dim",
    "bias",
    "rope_freq",
    "image_rope_freq",
    "img_head_dim",
    "img_hidden_dim",
    "img_ffn_rate",
})


class MPTransformerBlock(ModelMixin, ConfigMixin):

    @register_to_config
    def __init__(self, shared=False, head_dim=128, num_heads=16, ffn_rate=4.0,
                 clf_dim=512, bias=False,
                 rope_freq=256, image_rope_freq=256, *,
                 img_head_dim=None, img_hidden_dim=None, img_ffn_rate=None):
        super().__init__()
        self.shared = shared
        self.head_dim, self.num_heads = head_dim, num_heads
        self.img_head_dim = head_dim if img_head_dim is None else int(img_head_dim)
        self.hidden_dim = hidden_dim = head_dim * num_heads
        # Residual width and attention/FFN internal widths are independent.
        self.img_hidden_dim = img_hidden_dim = hidden_dim if img_hidden_dim is None else int(img_hidden_dim)
        self.img_dim = img_dim = self.img_head_dim * num_heads
        self.img_ffn_rate = ffn_rate if img_ffn_rate is None else float(img_ffn_rate)
        self.ffn_dim = int(hidden_dim * ffn_rate)
        self.img_ffn_dim = int(img_dim * self.img_ffn_rate)
        if min(hidden_dim, img_hidden_dim, img_dim, self.ffn_dim, self.img_ffn_dim) <= 0:
            raise ValueError("Residual, attention and FFN widths must be positive")
        self.rope_freq, self.image_rope_freq = rope_freq, image_rope_freq
        D, E, H = self.hidden_dim, self.img_dim, self.num_heads
        I = self.img_hidden_dim
        # One shared prenorm/shift/scale and ONE full-width residual gate per update.
        self.obj_mod = Linear(clf_dim, D * 3, bias=True)
        self.cond_mod = Linear(clf_dim, I * (2 if self.shared else 3), bias=True)
        with torch.no_grad():
            self.obj_mod.weight[D:].zero_()
            self.cond_mod.weight[I:].zero_()
        # Independent self/cross projections, packed into one input GEMM per modality.
        self.obj_in = Linear(D, D * 4 + (0 if self.shared else E * 2)
                              + self.ffn_dim * 2, bias=bias)
        self.cond_in = Linear(I, D * 2 if self.shared else
                               E * 4 + D * 2 + self.img_ffn_dim * 2, bias=bias)
        # Self and cross remain TWO features; merge [self, cross, SwiGLU] once.
        self.out = Linear(D * 2 + self.ffn_dim, D, bias=bias)
        self.qscale = nn.Parameter(torch.zeros(H, self.head_dim))
        self.kscale = nn.Parameter(torch.zeros(H, self.head_dim))
        self.cross_qscale = nn.Parameter(torch.zeros(H, self.head_dim))
        self.cross_kscale = nn.Parameter(torch.zeros(H, self.head_dim))
        if self.shared:
            return
        self.cond_out = Linear(E * 2 + self.img_ffn_dim, I, bias=bias)
        self.qscale_cond = nn.Parameter(torch.zeros(H, self.img_head_dim))
        self.kscale_cond = nn.Parameter(torch.zeros(H, self.img_head_dim))
        self.cond_cross_qscale = nn.Parameter(torch.zeros(H, self.img_head_dim))
        self.cond_cross_kscale = nn.Parameter(torch.zeros(H, self.img_head_dim))

    def _qk_norm(self, q, k, qs, ks):
        cos_scale = np.sqrt(25 / np.sqrt(q.shape[-1]))
        return (rms_norm(q) * (cos_scale + qs).to(q.dtype),
                rms_norm(k) * (cos_scale + ks).to(k.dtype))

    def _forward(self, obj, cond, pos, cond_pos, clf, layout):
        osh, osc, og = self.obj_mod(clf).chunk(3, -1)
        im = self.cond_mod(clf).chunk(2 if self.shared else 3, -1)
        oh = mp_mod(obj, osc, osh)
        ih = _cond_mod_layout(cond, im[1], im[0], layout)
        D, E, F, Fi = self.hidden_dim, self.img_dim, self.ffn_dim, self.img_ffn_dim
        op, ip = self.obj_in(oh), self.cond_in(ih)
        del oh, ih
        # One flat split per input projection, directly into final consumers.
        if self.shared:
            oq, ok, ov, oqc, of_gate, of_value = op.split((D, D, D, D, F, F), -1)
            ikc, ivc = ip.split((D, D), -1)
        else:
            oq, ok, ov, oqc, okc, ovc, of_gate, of_value = op.split(
                (D, D, D, D, E, E, F, F), -1)
            iq, ik, iv, iqc, ikc, ivc, if_gate, if_value = ip.split(
                (E, E, E, E, D, D, Fi, Fi), -1)

        oq, ok, ov = (z.reshape(*obj.shape[:2], self.num_heads, self.head_dim)
                      for z in (oq, ok, ov))
        oqc, ikc, ivc = (z.reshape(-1, self.num_heads, self.head_dim) for z in (oqc, ikc, ivc))
        oq, ok = self._qk_norm(oq, ok, self.qscale, self.kscale)
        oqc, ikc = self._qk_norm(oqc, ikc, self.cross_qscale, self.cross_kscale)
        oq = branch_rope(oq, pos, self.rope_freq, layout.rope_tables)
        ok = branch_rope(ok, pos, self.rope_freq, layout.rope_tables)
        # Cross Q/K are independent and NEVER receive RoPE.
        os, oc = paired_attention(oq.flatten(0, 1), ok.flatten(0, 1), ov.flatten(0, 1),
                                  oqc, ikc, ivc, layout)
        del oq, ok, ov, oqc, ikc, ivc, op
        odelta = self.out(torch.cat((os.reshape_as(obj), oc.reshape_as(obj),
                                    swiglu(of_gate, of_value)), dim=-1))
        del os, oc, of_gate, of_value
        new_obj = mp_residual(obj, odelta, og)
        if self.shared:
            return new_obj, cond

        iq, ik, iv, iqc = (z.reshape(-1, self.num_heads, self.img_head_dim)
                           for z in (iq, ik, iv, iqc))
        okc, ovc = (z.reshape(-1, self.num_heads, self.img_head_dim) for z in (okc, ovc))
        iq, ik = self._qk_norm(iq, ik, self.qscale_cond, self.kscale_cond)
        iqc, okc = self._qk_norm(iqc, okc, self.cond_cross_qscale, self.cond_cross_kscale)
        iq = branch_rope(iq[None], cond_pos[None], self.image_rope_freq, layout.rope_tables)[0]
        ik = branch_rope(ik[None], cond_pos[None], self.image_rope_freq, layout.rope_tables)[0]
        ins, inc = paired_attention(iq, ik, iv, iqc, okc, ovc, layout, image=True)
        idelta = self.cond_out(torch.cat((ins.reshape(-1, E), inc.reshape(-1, E),
                                         swiglu(if_gate, if_value)), dim=-1))
        new_cond = _cond_residual_layout(cond, idelta, im[2], layout)
        return new_obj, new_cond

    def forward(self, obj, cond, pos, cond_pos, clf, layout):
        return self._forward(obj, cond, pos, cond_pos, clf, layout)

    @classmethod
    def from_block_config(cls, cfg: Mapping[str, Any], *, shared: bool) -> "MPTransformerBlock":
        kwargs = {key: cfg[key] for key in MP_TRANSFORMER_BLOCK_KEYS if key in cfg and key != "shared"}
        return cls(shared=shared, **kwargs)


class MPFlowModel(nn.Module):
    def __init__(self, res=128, latent_res=16384, latent_dim=128, dim=2048,
                 clf_dim=512, cond_depth=-1, depth=32, head_dim=128, bias=False,
                 time_pos_features=512, rope_scale=128, img_head_dim=None,
                 image_rope_scale=128, ffn_rate=4.0,
                 img_hidden_dim=None, img_ffn_rate=None):
        super().__init__()
        self.latent_res, self.res = latent_res, res
        self.img_hidden_dim = dim if img_hidden_dim is None else int(img_hidden_dim)
        if self.img_hidden_dim <= 0:
            raise ValueError("img_hidden_dim must be positive")
        self.rope_scale, self.image_rope_scale = rope_scale, image_rope_scale
        self.patchify = Linear(latent_dim, dim, bias=True)
        self.time_pos_features = time_pos_features
        self.time_embed0 = Linear(time_pos_features, dim * 4, bias=True)
        self.time_embed1 = Linear(dim * 4, clf_dim, bias=True)
        self.clf_cond = cond_depth > 0
        block_cfg = {
            "head_dim": head_dim,
            "num_heads": dim // head_dim,
            "ffn_rate": ffn_rate,
            "clf_dim": clf_dim,
            "bias": bias,
            "rope_freq": rope_scale * 2,
            "image_rope_freq": image_rope_scale * 2,
            "img_head_dim": img_head_dim,
            "img_hidden_dim": self.img_hidden_dim,
            "img_ffn_rate": img_ffn_rate,
        }
        self.blocks = nn.ModuleList([
            MPTransformerBlock.from_block_config(block_cfg, shared=i >= cond_depth)
            for i in range(depth)
        ])
        self.out_scale = Linear(clf_dim, dim, zero_gain=True, bias=True)
        self.out_shift = Linear(clf_dim, dim, zero_gain=True, bias=True)
        self.unpatchify = Linear(dim, latent_dim, bias=True, zero_gain=True)
        # The unchanged wrapper supplies dim-wide image tokens. Adapt once, not per block.
        self.image_proj = (Linear(dim, self.img_hidden_dim, bias=True)
                           if self.img_hidden_dim != dim else nn.Identity())

    def forward(self, x, pos, t, clf, cond, cond_pos):

        temb = get_time_encoding(t.reshape(-1) * 10000, self.time_pos_features) * np.sqrt(2)
        clf = F.silu(self.time_embed1(F.silu(self.time_embed0(temb))) + clf)

        h = self.patchify(x)
        layout = BranchLayout.build(h, cond)
        image = self.image_proj(torch.cat(cond))

        pos = pos * (self.rope_scale / 2)
        image_pos = torch.cat(cond_pos) * (self.image_rope_scale / 2)

        for block in self.blocks:
            h, image = block(h, image, pos, image_pos, clf, layout)

        h = layer_norm(h) * (1 + self.out_scale(clf)[:, None]) + self.out_shift(clf)[:, None]
        return self.unpatchify(h)
