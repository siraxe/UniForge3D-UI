from dataclasses import dataclass
from typing import List, Optional

import torch
import trimesh
from diffusers.utils import BaseOutput


@dataclass
class Kandinsky3DGeometryPipelineOutput(BaseOutput):
    """Result of Kandinsky3DGeometryPipeline for one image.

    meshes: final meshes in the export frame.
    coarse_meshes: normalized first-stage meshes in the export frame.
    latents / coarse_latents: denormalized detail and first-stage latents.
    key_pcd: detail anchors [1, N, 3]; source_shift, source_scale, source_margin map the
    coarse frame to the detail frame as (p - shift) * scale * margin.
    image: the conditioning canvas [1, 4, H, W].
    """

    meshes: Optional[List[trimesh.Trimesh]]
    runtime_info: Optional[dict] = None
    coarse_meshes: Optional[List[trimesh.Trimesh]] = None
    latents: Optional[torch.Tensor] = None
    coarse_latents: Optional[torch.Tensor] = None
    key_pcd: Optional[torch.Tensor] = None
    source_shift: Optional[torch.Tensor] = None
    source_scale: Optional[torch.Tensor] = None
    source_margin: Optional[torch.Tensor] = None
    image: Optional[torch.Tensor] = None
