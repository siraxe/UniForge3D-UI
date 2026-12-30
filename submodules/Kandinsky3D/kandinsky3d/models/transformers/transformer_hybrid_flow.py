"""Native inference DiT (MPFlowModel) for diffusers hub — no hybrid_dit wrapper."""

from __future__ import annotations

from contextlib import nullcontext
from typing import List, Optional, Sequence

import torch
from diffusers.configuration_utils import ConfigMixin
from diffusers.models.modeling_utils import ModelMixin
from diffusers.utils.accelerate_utils import apply_forward_hook

from ...utils.torch_utils import cuda_inference_amp_dtype
from ..configuration_utils import constructor_parameters, validate_config
from ...loaders.state_dict_utils import remap_transformer_state_dict
from ..modeling_outputs import HybridFlowTransformerOutput, HybridImageEmbeddings


class HybridFlowTransformerModel(ModelMixin, ConfigMixin):
    """Flow-matching DiT: MPFlowModel + DINO maps + latent layout (inference config only)."""

    _no_split_modules = ["MPTransformerBlock"]

    def __init__(self, dit_config: dict, latent_layout_config: dict, config_schema_version: int = 3):
        super().__init__()
        if config_schema_version != 3:
            raise ValueError(f"Unsupported transformer config schema: {config_schema_version}")
        from ...nn.dit import MPFlowModel
        from ...nn.layers.common import Linear

        architecture_keys = constructor_parameters(MPFlowModel)
        model_config = validate_config(
            dit_config,
            allowed=architecture_keys | {
                "image_cond_dim", "img_res", "mask_image", "luma", "use_token",
                "num_inference_steps", "guidance_scale", "guidance_interval", "shift",
            },
            required=architecture_keys | {"image_cond_dim"}, name="dit_config",
        )
        layout = validate_config(
            latent_layout_config, allowed={"key_fix", "key_bcc", "res_fix"},
            required={"key_fix", "key_bcc", "res_fix"}, name="latent_layout_config",
        )
        if layout["key_fix"]:
            half = int(layout["res_fix"]) // 2
            expected = half ** 3 + (half - 1) ** 3
            if int(model_config["latent_res"]) != expected:
                raise ValueError(f"Fixed BCC latent_res must be {expected}, got {model_config['latent_res']}")
        self.register_to_config(dit_config=model_config, latent_layout_config=layout, config_schema_version=3)
        if layout["key_fix"] and not layout["key_bcc"]:
            raise ValueError("fixed-key mode requires key_bcc=True")

        if layout["key_fix"]:
            self.grid_res = int(layout["res_fix"])
        else:
            self.grid_res = int(model_config["res"])
        self.latent_res = int(model_config["latent_res"])
        self.latent_dim = int(model_config["latent_dim"])
        self.use_token = bool(model_config.get("use_token", False))
        self.clf_dim = int(model_config["clf_dim"])
        # mask_image / luma stay in dit_config for pipeline.encode_image (DINO tokenization).
        self.flow = MPFlowModel(
            res=model_config["res"], latent_res=self.latent_res, latent_dim=self.latent_dim,
            dim=model_config["dim"], clf_dim=model_config["clf_dim"],
            cond_depth=model_config["cond_depth"], depth=model_config["depth"],
            head_dim=model_config["head_dim"], bias=model_config["bias"],
            time_pos_features=model_config["time_pos_features"], rope_scale=model_config["rope_scale"],
            img_head_dim=model_config["img_head_dim"], image_rope_scale=model_config["image_rope_scale"],
            ffn_rate=model_config["ffn_rate"], img_hidden_dim=model_config["img_hidden_dim"],
            img_ffn_rate=model_config["img_ffn_rate"],
        )

        image_dim = int(model_config["image_cond_dim"])
        self.image_map = Linear(image_dim, int(model_config["dim"]), bias=True)
        self.token_map = Linear(image_dim, self.clf_dim, bias=True) if self.use_token else None

        self.register_buffer("latmean", torch.zeros(self.latent_dim, dtype=torch.float32))
        self.register_buffer("latstd", torch.ones(self.latent_dim, dtype=torch.float32))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        state_dict = remap_transformer_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    def _fix_state_dict_keys_on_load(self, state_dict):
        """diffusers from_pretrained loads by key match; hub may still use dit.* prefixes."""
        remapped = remap_transformer_state_dict(state_dict)
        state_dict.clear()
        state_dict.update(remapped)
        return super()._fix_state_dict_keys_on_load(state_dict)

    @property
    def fixed_positions(self) -> bool:
        return bool(self.config.latent_layout_config.get("key_fix", False))

    def sampling_defaults(self) -> dict:
        cfg = self.config.dit_config
        interval = cfg.get("guidance_interval", cfg.get("cfg_range", (0.0, 1.0)))
        return {
            "num_inference_steps": int(cfg.get("num_inference_steps", 50)),
            "guidance_scale": float(cfg.get("guidance_scale", cfg.get("cfg", 3.0))),
            "guidance_interval": tuple(interval),
            "shift": float(cfg.get("shift", cfg.get("rescale_t", 1.0))),
        }

    def _autocast(self, device=None):
        device = self.device if device is None else device
        if device.type != "cuda":
            return nullcontext()
        amp_dtype = cuda_inference_amp_dtype(self.dtype)
        return torch.amp.autocast(enabled=True, dtype=amp_dtype, device_type="cuda")

    @apply_forward_hook
    def embed_image(
        self,
        image_embeds: Sequence[torch.Tensor],
        image_token: Optional[torch.Tensor] = None,
        batch_size: int = 1,
    ) -> HybridImageEmbeddings:
        with self._autocast(image_embeds[0].device):
            image_cond = [feature.float() for feature in image_embeds]
            lengths = [int(feature.shape[0]) for feature in image_cond]
            context = list(self.image_map(torch.cat(image_cond, dim=0)).split(lengths, dim=0))
            context_uncond = [self.image_map(feature[:5] * 0.0) for feature in image_cond]
            if self.use_token and self.token_map is not None and image_token is not None:
                pooled = self.token_map(image_token.float())
            else:
                pooled = None
        if pooled is None:
            pooled = torch.zeros(batch_size, self.clf_dim, device=context[0].device, dtype=torch.float32)
        return HybridImageEmbeddings(context=context, context_uncond=context_uncond, pooled=pooled)

    def latent_positions(self, batch_size: int, positions: Optional[torch.Tensor] = None,
                         *, device: Optional[torch.device] = None) -> torch.Tensor:
        device = self.device if device is None else device
        if self.fixed_positions:
            from kandinsky3d.runtime.mesh_utils import get_bcc

            return get_bcc(device, self.grid_res // 2).view(1, -1, 3).repeat_interleave(batch_size, dim=0)
        if positions is None:
            raise ValueError("detail transformer needs anchor positions [B, N, 3]")
        return positions.to(device=device, dtype=torch.float32)

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        positions: torch.Tensor,
        encoder_hidden_states: List[torch.Tensor],
        encoder_positions: List[torch.Tensor],
        pooled_projections: torch.Tensor,
        return_dict: bool = True,
    ):
        with self._autocast(hidden_states.device):
            sample = self.flow(
                hidden_states,
                positions,
                timestep,
                pooled_projections,
                encoder_hidden_states,
                encoder_positions,
            )
        if not return_dict:
            return (sample,)
        return HybridFlowTransformerOutput(sample=sample)

    def normalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return (latents - self.latmean) / self.latstd

    def denormalize_latents(self, latents: torch.Tensor) -> torch.Tensor:
        return latents * self.latstd + self.latmean

    @apply_forward_hook
    def sample_latents(
        self,
        *,
        image_embeds: Sequence[torch.Tensor],
        image_positions: Sequence[torch.Tensor],
        image_token: torch.Tensor,
        key_pcd: Optional[torch.Tensor] = None,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Flow-match sample latents using defaults from ``dit_config``."""
        from ...pipelines.sampling import sample_flow_latents

        return sample_flow_latents(
            self, image_embeds=image_embeds, image_positions=image_positions,
            image_token=image_token, key_pcd=key_pcd, generator=generator,
        )

    def set_latent_statistics(self, mean, std) -> None:
        self.latmean.copy_(torch.as_tensor(mean, dtype=torch.float32, device=self.latmean.device))
        self.latstd.copy_(torch.as_tensor(std, dtype=torch.float32, device=self.latstd.device))
