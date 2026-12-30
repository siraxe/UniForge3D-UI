"""DINOv3 setup shared by legacy hybrid_mesh_gen and diffusers geometry pipeline."""

from __future__ import annotations

import math
from typing import Optional

import torch


# base_hybrid_aug trains with aug=True → native RoPE and fp32 DINO activations.
GEOMETRY_DINO_INPUT_DTYPE = torch.float32
GEOMETRY_DINO_MODEL_ID = "facebook/dinov3-vith16plus-pretrain-lvd1689m"
# Resolve an immutable upstream snapshot so geometry runs do not silently change
# when the model repository's main branch is updated.
GEOMETRY_DINO_REVISION = "c807c9eeea853df70aec4069e6f56b28ddc82acc"


class NativeDinoRotaryEmbedding(torch.nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        head_dim = config.hidden_size // config.num_attention_heads
        exponents = 2 * torch.arange(head_dim // 4, dtype=torch.float32, device="cpu") / (head_dim // 2)
        self.register_buffer("periods", config.rope_theta ** exponents, persistent=False)

    def forward(self, pixel_values):
        height, width = (size // self.patch_size for size in pixel_values.shape[-2:])
        with torch.autocast(device_type=pixel_values.device.type, enabled=False):
            axes = [
                torch.arange(0.5, size, dtype=torch.float32, device=pixel_values.device) / size
                for size in (height, width)
            ]
            coords = 2.0 * torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).flatten(0, 1) - 1.0
            angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
            angles = angles.flatten(1, 2).tile(2)
            return angles.cos(), angles.sin()


def configure_geometry_dino(image_encoder, device: Optional[torch.device] = None) -> None:
    """Match legacy get_extra_modules DINO (native RoPE, fp32 weights for parity)."""
    if device is not None:
        image_encoder.to(device)
    if not getattr(image_encoder, "_geometry_dino_configured", False):
        image_encoder.rope_embeddings = NativeDinoRotaryEmbedding(image_encoder.config).to(
            image_encoder.device,
        )
        image_encoder._geometry_dino_configured = True
    image_encoder.to(dtype=GEOMETRY_DINO_INPUT_DTYPE)
    image_encoder.eval()
    image_encoder.requires_grad_(False)


def load_geometry_image_encoder(
    version: str = GEOMETRY_DINO_MODEL_ID,
    device: Optional[torch.device] = None,
    *,
    revision: Optional[str] = GEOMETRY_DINO_REVISION,
    token=None,
    local_files_only: bool = False,
):
    """Load the pinned DINOv3 ViT-H+/16 checkpoint used for geometry conditioning."""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(
        version,
        revision=revision,
        token=token,
        dtype=GEOMETRY_DINO_INPUT_DTYPE,
        local_files_only=local_files_only,
    )
    configure_geometry_dino(model, device=device)
    return model
