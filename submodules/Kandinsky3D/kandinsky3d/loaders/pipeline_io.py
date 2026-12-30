"""Inference load/save helpers for auxiliary pipeline components."""

import json
import shutil
from pathlib import Path
from typing import Optional, Union

import torch

from ..image_processor import Kandinsky3DImageProcessor

POSTPROCESSING_CONFIG_NAME = "postprocessing_config.json"


def resolve_image_processor(root: Union[str, Path]) -> Kandinsky3DImageProcessor:
    """Load the required canvas config from the current Hub layout."""
    directory = Path(root) / "image_processor"
    if not (directory / Kandinsky3DImageProcessor.config_name).is_file():
        raise ValueError(
            "Missing image_processor config; migrate this snapshot with "
            "scripts/migrate_kandinsky3d_hub_v2.py before loading it"
        )
    return Kandinsky3DImageProcessor.from_config(
        Kandinsky3DImageProcessor.load_config(directory))


def resolve_postprocessing_config(
    root: Union[str, Path], legacy_config: Optional[dict] = None
) -> dict:
    """Load mesh postprocessing settings, accepting model_index snapshots made before v4."""
    path = Path(root) / POSTPROCESSING_CONFIG_NAME
    if path.is_file():
        config = json.loads(path.read_text(encoding="utf-8"))
    else:
        config = (legacy_config or {}).get("postprocess", {})
    if not isinstance(config, dict):
        raise ValueError(f"{POSTPROCESSING_CONFIG_NAME} must contain a JSON object")
    return config


_PASSTHROUGH_LIBRARIES = {"diffusers", "transformers"}


def _normalize_component_libraries(index: dict) -> bool:
    """Rewrite monorepository `models.*` component modules to `kandinsky3d.models.*`.

    A pipeline built from monorepository classes records `models.transformers...` in
    `model_index.json`; that top-level module does not exist in the package, so a Hub
    snapshot with it fails to load. Returns True when anything changed.
    """
    changed = False
    for name, entry in index.items():
        if name.startswith("_") or not isinstance(entry, list) or not entry:
            continue
        library = entry[0]
        if not isinstance(library, str) or library in _PASSTHROUGH_LIBRARIES:
            continue
        if library == "kandinsky3d" or library.startswith("kandinsky3d."):
            continue
        if library.split(".")[0] != "models":
            continue
        entry[0] = f"kandinsky3d.{library}"
        changed = True
    return changed


def save_auxiliary_configs(pipe, output: Union[str, Path]) -> None:
    """Save auxiliary pipeline configs outside model_index and omit external DINO files."""
    root = Path(output)
    pipe.image_processor.save_config(root / "image_processor")
    (root / POSTPROCESSING_CONFIG_NAME).write_text(
        json.dumps(pipe.postprocess, indent=2) + "\n", encoding="utf-8"
    )
    index_path = root / "model_index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    # __init__ registers this placeholder for diffusers.components, but the
    # processor is serialized separately and is not a loadable model component.
    index.pop("image_processor", None)
    # Postprocessing is pipeline behavior, but not a diffusers component/index field.
    index.pop("postprocess", None)
    # DINO model and preprocessing config are loaded from dino_model_id/revision.
    # Remove stale files too when saving over an older self-contained snapshot.
    index.pop("image_encoder", None)
    index.pop("feature_extractor", None)
    for name in ("image_encoder", "feature_extractor"):
        path = root / name
        if path.is_dir():
            shutil.rmtree(path)
    _normalize_component_libraries(index)
    index_path.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def assert_image_cond_dims_match_dino(pipe) -> None:
    """``dit_config.image_cond_dim`` must match ``image_encoder.config.hidden_size``."""
    dino_dim = int(pipe.image_encoder.config.hidden_size)
    for name in ("coarse_transformer", "transformer"):
        transformer = getattr(pipe, name)
        dit_dim = int(transformer.config.dit_config["image_cond_dim"])
        if dit_dim != dino_dim:
            raise ValueError(
                f"{name}.dit_config.image_cond_dim={dit_dim} != image_encoder.hidden_size={dino_dim}"
            )

def load_geometry_pipeline(
    path: Union[str, Path],
    *,
    torch_dtype: Optional[torch.dtype] = None,
):
    from ..pipelines.kandinsky3d_geometry import Kandinsky3DGeometryPipeline

    load_kwargs = {"low_cpu_mem_usage": False}
    if torch_dtype is not None:
        load_kwargs["torch_dtype"] = torch_dtype
    return Kandinsky3DGeometryPipeline.from_pretrained(path, **load_kwargs)

def save_geometry_pipeline(pipe, output: Union[str, Path], **kwargs) -> None:
    pipe.save_pretrained(output, **kwargs)
