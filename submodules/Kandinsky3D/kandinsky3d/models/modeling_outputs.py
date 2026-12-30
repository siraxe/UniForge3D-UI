from dataclasses import dataclass
from typing import List, Optional

import torch
from diffusers.utils import BaseOutput


@dataclass
class HybridFlowTransformerOutput(BaseOutput):
    """Velocity predicted for the latents, [B, N, latent_dim]."""

    sample: torch.Tensor


@dataclass
class HybridImageEmbeddings(BaseOutput):
    """Image context projected into the transformer width.

    context and context_uncond hold one [L_b, dim] tensor per batch item; the unconditional
    context keeps only the five leading DINO tokens, zeroed before projection.
    """

    context: List[torch.Tensor]
    context_uncond: List[torch.Tensor]
    pooled: torch.Tensor


@dataclass
class HybridDecoderOutput(BaseOutput):
    """Per-batch meshes in the VAE frame (FMC / DC decode and ``AutoencoderHybrid.decode``)."""

    vertices: List[torch.Tensor]
    faces: List[torch.Tensor]


@dataclass
class TriangleMesh(BaseOutput):
    """Single-object mesh from FMC extraction."""

    vertices: torch.Tensor
    faces: torch.Tensor

