from dataclasses import dataclass
from typing import Optional

import torch
import trimesh
from diffusers.utils import BaseOutput


@dataclass
class Kandinsky3DTexturePipelineOutput(BaseOutput):
    """Generated texture maps, as float tensors in [0, 1], shaped [B, 3, H, W]."""

    albedo: Optional[torch.Tensor] = None
    material: Optional[torch.Tensor] = None
    latents: Optional[torch.Tensor] = None
    mesh: Optional[trimesh.Trimesh] = None
    albedo_texture: Optional[object] = None
    metallic_roughness_texture: Optional[object] = None
