"""Geometry inference decoder over submodules owned by AutoencoderHybrid."""
from contextlib import nullcontext
import os
from typing import Optional

import torch

from ...utils.torch_utils import cuda_inference_amp_dtype
from ...errors import GeometryDecodeError
from ...runtime.mesh_utils import get_bcc
from ...runtime.flash_attn_backend import sdpa_context
from .mesh_extract import SparseFieldMeshExtractor, resolve_eval_grid_res


class GeometryDecodeBackend:
    """Inference operations over the submodules owned by AutoencoderHybrid."""

    def __init__(self, *, vae_inference_config, decode_repr_config, decoder, occ_decoder,
                 upsampler, field, device, dtype, fast_fmc_decode=None):
        self.model_config = dict(vae_inference_config)
        self.rep_config = dict(decode_repr_config)
        self.decoder, self.occ_decoder = decoder, occ_decoder
        self.upsampler, self.field = upsampler, field
        self.device, self.dtype = device, dtype
        self.fp16 = dtype in (torch.float16, torch.bfloat16)
        self.res = int(self.model_config.get("res", 128))
        self.res_fix = int(self.model_config.get("res_fix", 24))
        self.fine_res = self.res << (len(self.model_config.get("up_dims", (768, 384, 192))) - 1)
        self.max_points = int(self.model_config.get("max_points", 1 << 22))
        self.occ_res = int(self.model_config.get("occ_res", 128))
        self.occ_threshold = float(self.model_config.get("occ_threshold", 0.0))
        self.eval_grid_res = resolve_eval_grid_res(None, self.rep_config, self.fine_res)
        if fast_fmc_decode is None:
            fast_fmc_decode = os.environ.get("KANDINSKY3D_FAST_FMC_DECODE", "1") not in ("0", "false", "False")
        self.fast_fmc = bool(fast_fmc_decode)
        self.upsampler.fast_fmc = self.fast_fmc
        self.mesh_extractor = SparseFieldMeshExtractor(
            fine_res=self.fine_res, max_points=self.max_points, field=self.field,
            eval_grid_res=self.eval_grid_res, amp_dtype=cuda_inference_amp_dtype(dtype),
            fmc_cell_repair=bool(self.rep_config.get("fmc_cell_repair", False)),
            fmc_iso=float(self.rep_config.get("fmc_iso", 0.0)),
            fast_fmc=self.fast_fmc, vae=self,
        )

    def _autocast(self):
        device = getattr(self, "device", None)
        if not self.fp16 or device is None or device.type != "cuda":
            return nullcontext()
        return torch.amp.autocast(enabled=True, dtype=self.dtype, device_type="cuda")


    def _sort_unique_coords(self, coords: torch.Tensor) -> torch.Tensor:
        if len(coords) == 0:
            return coords.int()
        return coords.int().unique(dim=0)

    @torch.no_grad()
    def _project_active_coords(
        self,
        coords: torch.Tensor,
        src_res: int,
        dst_res: int,
    ) -> torch.Tensor:

        if len(coords) == 0:
            return coords.new_zeros((0, 4), dtype=torch.int32)

        coords = coords.int()
        if int(src_res) == int(dst_res):
            return self._sort_unique_coords(coords)

        if dst_res > src_res:
            if dst_res % src_res:
                raise ValueError("active coordinate projection requires divisible resolutions")
            factor = dst_res // src_res
            shifts = torch.stack(torch.meshgrid(
                *[torch.arange(factor, device=coords.device, dtype=coords.dtype)] * 3,
                indexing="ij",
            ), dim=-1).reshape(1, -1, 3)
            xyz = coords[:, None, 1:] * factor + shifts
            batch = coords[:, None, :1].expand(-1, shifts.shape[1], -1)
            out = torch.cat([batch, xyz], dim=-1).reshape(-1, 4)
            return self._sort_unique_coords(out)

        factor = src_res // dst_res
        xyz = coords[:, 1:] // factor
        out = torch.cat([coords[:, :1], xyz], dim=-1)
        return self._sort_unique_coords(out)

    def _build_dense_coords(self, batch_size, bbox_min, bbox_max):
        device = bbox_min.device
        coords = []
        for bidx in range(batch_size):
            lo = bbox_min[bidx]
            hi = bbox_max[bidx]
            grid = torch.stack(torch.meshgrid(
                torch.arange(lo[0], hi[0], device=device, dtype=torch.int32),
                torch.arange(lo[1], hi[1], device=device, dtype=torch.int32),
                torch.arange(lo[2], hi[2], device=device, dtype=torch.int32),
                indexing="ij"
            ), dim=-1).view(-1, 3)
            batch_col = torch.full((len(grid), 1), bidx, device=device, dtype=torch.int32)
            coords.append(torch.cat([batch_col, grid], dim=-1))
        return torch.cat(coords)

    @torch.inference_mode()
    def decode_latents(
        self,
        latents: torch.Tensor,
        *,
        key_pcd: Optional[torch.Tensor] = None,
    ):

        batch_size = len(latents)
        device = latents.device
        self.device = device

        if self.model_config.get("key_fix", False):
            anchor_pcd = get_bcc(device, self.res_fix // 2)
            anchor_pcd = anchor_pcd.view(1, -1, 3).repeat_interleave(batch_size, dim=0)
        else:
            if key_pcd is None:
                raise ValueError("key_pcd is required when key_fix is false")
            anchor_pcd = key_pcd.clamp(-1, 1)
            anchor_pcd = (
                (anchor_pcd / 2 + 0.5).mul(self.occ_res).floor().clamp(min=0, max=self.occ_res - 1) + 0.5
            ).div(self.occ_res) * 2 - 1

        with self._autocast(), sdpa_context(device):
            feats = self.decoder(latents, anchor_pcd)["feats"]

        assert batch_size == 1, "eval batch size must be 1"
        full_bbox_min = torch.zeros(batch_size, 3, device=device, dtype=torch.int32)
        full_bbox_max = torch.full((batch_size, 3), self.occ_res, device=device, dtype=torch.int32)
        full_occ_coords = self._build_dense_coords(batch_size, full_bbox_min, full_bbox_max)
        full_occ_pcd = (full_occ_coords[:, 1:].float() + 0.5) / self.occ_res * 2 - 1

        with self._autocast(), sdpa_context(device):
            occ_logits = torch.cat([
                self.occ_decoder(anchor_pcd, feats, pcd_chunk, [slice(None)])
                for pcd_chunk in full_occ_pcd.split(1 << 18)
            ])

        active_occ = full_occ_coords[occ_logits > self.occ_threshold]
        active_coords = self._project_active_coords(active_occ, self.occ_res, self.res)

        if len(active_coords) > self.upsampler.voxel_limits[0] // 2:
            raise GeometryDecodeError("occupancy_projection", count=len(active_coords),
                                      limit=self.upsampler.voxel_limits[0] // 2)

        if len(active_coords) < 4:
            raise GeometryDecodeError("occupancy_empty", count=len(active_coords), limit=4)

        del occ_logits, full_occ_pcd, full_occ_coords, active_occ
        with self._autocast(), sdpa_context(device):
            up_preds = self.upsampler(anchor_pcd, feats, active_coords)

        if up_preds is None or len(up_preds["sparse_coords"]) < 16:
            count = 0 if up_preds is None else len(up_preds["sparse_coords"])
            raise GeometryDecodeError("upsampler_empty", count=count, limit=16)

        return self.mesh_extractor.extract(
            up_preds["sparse_coords"],
            up_preds.pop("sparse_feats"),
            batch_size,
        )
