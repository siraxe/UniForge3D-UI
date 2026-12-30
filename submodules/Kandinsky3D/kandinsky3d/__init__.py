"""Kandinsky 3D in the diffusers layout.

Classes resolve lazily: DiffusionPipeline.from_pretrained looks components up as
getattr(kandinsky3d, class_name), while the legacy evaluators import only
kandinsky3d.mesh_processor and kandinsky3d.image_processor without loading diffusers.
"""

import importlib
import json
import os
from pathlib import Path
import sys

if sys.prefix != sys.base_prefix:
    _path = Path(sys.prefix) / "kandinsky3d.json"
    if _path.is_file():
        _defaults = json.loads(_path.read_text(encoding="utf-8"))
        for _key in ("KANDINSKY3D_DIT_FLASH_BACKEND", "KANDINSKY3D_VAE_FLASH_BACKEND",
                     "FLEX_GEMM_AUTOTUNE_CACHE_PATH", "PYTORCH_CUDA_ALLOC_CONF"):
            if _key == "PYTORCH_CUDA_ALLOC_CONF" and "torch" in sys.modules:
                continue
            if _key in _defaults:
                os.environ.setdefault(_key, _defaults[_key])

_EXPORTS = {
    "GeometryDecodeError": "kandinsky3d.errors",
    "RMBGBackgroundRemover": "kandinsky3d.background_removal",
    "AutoencoderHybrid": "kandinsky3d.models.autoencoders.autoencoder_hybrid",
    "HybridFlowTransformerModel": "kandinsky3d.models.transformers.transformer_hybrid_flow",
    "Kandinsky3DGeometryPipeline": "kandinsky3d.pipelines.kandinsky3d_geometry.pipeline_kandinsky3d_geometry",
    "Kandinsky3DGeometryPipelineOutput": "kandinsky3d.pipelines.kandinsky3d_geometry.pipeline_output",
    "Kandinsky3DTexturePipeline": "kandinsky3d.pipelines.kandinsky3d_texture.pipeline_kandinsky3d_texture",
    "Kandinsky3DTexturePipelineOutput": "kandinsky3d.pipelines.kandinsky3d_texture.output",
    "Kandinsky3DTextureTransformer": "kandinsky3d.models.transformers.cogview_texture",
    "Kandinsky3DImageProcessor": "kandinsky3d.image_processor",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name]), name)
    globals()[name] = value
    return value
