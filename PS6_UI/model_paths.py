"""Resolve model locations for the PS6 UI and its worker processes.

Models use the ``models/<owner>/<repo>/...`` layout written by
``get_models.bat``. ``start_ps6.bat`` points ``UNIFORGE_MODEL_DIR`` at this
project's ``models/xibushu/UniForge3D`` directory.

Hi3D v1.0 uses the same tree:

    models/hi3d-official/Hi3Dv1.0/
    models/facebook/dinov2-large/
    models/openai/clip-vit-large-patch14/

LATO.2 stores its checkpoints and DINOv2-L/14-reg encoder under:

    models/0x4c48/LATO.2/
    models/0x4c48/LATO.2/dinov2/checkpoints/

Direct3D-V3 1.1 stores its two geometry denoisers and their conditioning
models under:

    models/wushuang98/Direct3D-V3-1.1/
    models/facebook/dinov3-vith16plus-pretrain-lvd1689m/
    models/ZhengPeng7/BiRefNet/

The optional Direct3D-V3 1.1 INT8 weights (visualbruno w8g32) live under:

    models/visualbruno/Direct3D-V3-1.1-int8/

Vendored source checkouts live under:

    submodules/uniforge3d/
    submodules/CelloCut/
    submodules/Hi3Dv1.0/
    submodules/LATO.2/
    submodules/Direct3D-V3/
"""
from __future__ import annotations

import json
import os
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUBMODULES_DIR = ROOT / "submodules"
MODELS_ROOT = ROOT / "models"
CORE_MODEL_DIR = MODELS_ROOT / "xibushu" / "UniForge3D"

DINO_NAME = "dinov3-vitl16-pretrain-lvd1689m"
RMBG_NAME = "RMBG-2.0"
HI3D_NAME = "Hi3Dv1.0"
DINOV2_NAME = "dinov2-large"
CLIP_NAME = "clip-vit-large-patch14"
LATO2_NAME = "LATO.2"
DIRECT3D_NAME = "Direct3D-V3-1.1"
DIRECT3D_INT8_NAME = DIRECT3D_NAME + "-int8"
DINO_VITH_NAME = "dinov3-vith16plus-pretrain-lvd1689m"
BIREFNET_NAME = "BiRefNet"
KANDINSKY_GEO_NAME = "Kandinsky3D-geo"

_EXTERNAL_RELATIVE = {
    DINO_NAME: (Path("facebook") / DINO_NAME, Path(DINO_NAME)),
    RMBG_NAME: (Path("briaai") / RMBG_NAME, Path(RMBG_NAME)),
    HI3D_NAME: (Path("hi3d-official") / HI3D_NAME, Path(HI3D_NAME)),
    DINOV2_NAME: (Path("facebook") / DINOV2_NAME, Path(DINOV2_NAME)),
    CLIP_NAME: (Path("openai") / CLIP_NAME, Path(CLIP_NAME)),
    LATO2_NAME: (Path("0x4c48") / LATO2_NAME, Path(LATO2_NAME)),
    DIRECT3D_NAME: (Path("wushuang98") / DIRECT3D_NAME, Path(DIRECT3D_NAME)),
    DIRECT3D_INT8_NAME: (Path("visualbruno") / DIRECT3D_INT8_NAME,
                         Path(DIRECT3D_INT8_NAME)),
    DINO_VITH_NAME: (Path("facebook") / DINO_VITH_NAME, Path(DINO_VITH_NAME)),
    BIREFNET_NAME: (Path("ZhengPeng7") / BIREFNET_NAME, Path(BIREFNET_NAME)),
    KANDINSKY_GEO_NAME: (Path("ai-forever") / KANDINSKY_GEO_NAME,
                         Path(KANDINSKY_GEO_NAME)),
}

_EXTERNAL_MARKERS = {
    HI3D_NAME: "model_index.json",
    LATO2_NAME: "vflow.pt",
    KANDINSKY_GEO_NAME: "model_index.json",
}

HI3D_REQUIRED_FILES = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "vae/config.json",
    "vae/model.safetensors",
    "transformer_512/config.json",
    "transformer_512/model.safetensors",
    "transformer_1024/config.json",
    "transformer_1024/model.safetensors",
)

_ENCODER_REQUIRED_FILES = ("config.json", "model.safetensors")

LATO2_REQUIRED_FILES = (
    "vflow.pt",
    "vvae.pt",
    "offset_head.pt",
    "tflow.pt",
    "tvae.pt",
    "voxel_encoder.pt",
    "dinov2/checkpoints/dinov2_vitl14_reg4_pretrain.pth",
)

# The Direct3D-V3 1.1 files fetched by get_models.bat (DIRECT3D_GROUPS in
# tools/download_models.py). The 512 stage and the optional albedo texture
# model are intentionally not downloaded.
DIRECT3D_REQUIRED_FILES = (
    "config.json",
    "model_index.json",
    "shape_transformers_1024/config.json",
    "shape_transformers_1024/model.safetensors",
    "shape_transformers_1536/config.json",
    "shape_transformers_1536/model.safetensors",
)

# Denoiser depth of Direct3D-V3 1.1 checkpoints (1.0 has 17 blocks).
DIRECT3D_V11_DEPTH = 22

# The optional INT8 (w8g32) files fetched by get_models.bat
# --groups direct3d-int8 (DIRECT3D_INT8_GROUPS in tools/download_models.py).
DIRECT3D_INT8_REQUIRED_FILES = DIRECT3D_REQUIRED_FILES
DIRECT3D_INT8_FORMAT = "direct3d-v3-w8g32"

DINO_VITH_REQUIRED_FILES = ("config.json", "model.safetensors")

BIREFNET_REQUIRED_FILES = (
    "config.json",
    "BiRefNet_config.py",
    "birefnet.py",
    "model.safetensors",
)


def find_model_dir() -> Path:
    """Return the directory that holds ``pipeline.json``.

    ``UNIFORGE_MODEL_DIR`` overrides detection; ``start_ps6.bat`` sets it for
    the UI, and it can be set manually to share a model tree between copies.
    """
    override = os.environ.get("UNIFORGE_MODEL_DIR", "").strip()
    if override:
        return Path(override).expanduser().resolve()
    return CORE_MODEL_DIR


def _search_roots(model_dir: Path | None) -> list[Path]:
    roots: list[Path] = []
    for base in (model_dir, MODELS_ROOT, ROOT):
        if base is None:
            continue
        resolved = base.expanduser().resolve()
        if resolved not in roots:
            roots.append(resolved)
    if model_dir is not None:
        for parent in model_dir.expanduser().resolve().parents:
            if parent not in roots:
                roots.append(parent)
    return roots


def find_external_dir(name: str, model_dir: Path | None = None) -> Path | None:
    """Locate a local DINOv3 or RMBG-2.0 folder in the models tree."""
    relatives = _EXTERNAL_RELATIVE.get(name)
    if relatives is None:
        raise ValueError(f"unknown external model: {name}")
    marker = _EXTERNAL_MARKERS.get(name, "config.json")
    for root in _search_roots(model_dir):
        for relative in relatives:
            candidate = root / relative
            if (candidate / marker).is_file():
                return candidate
    return None


def find_dino_dir(model_dir: Path | None = None) -> Path | None:
    return find_external_dir(DINO_NAME, model_dir)


def find_rmbg_dir(model_dir: Path | None = None) -> Path | None:
    return find_external_dir(RMBG_NAME, model_dir)


def find_hi3d_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local Hi3D v1.0 artifact directory."""
    return find_external_dir(HI3D_NAME, model_dir)


def find_dinov2_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local DINOv2-large encoder required by Hi3D."""
    return find_external_dir(DINOV2_NAME, model_dir)


def find_clip_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local CLIP ViT-L/14 encoder required by Hi3D."""
    return find_external_dir(CLIP_NAME, model_dir)


def find_lato2_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local LATO.2 checkpoint directory."""
    return find_external_dir(LATO2_NAME, model_dir)


def find_direct3d_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local Direct3D-V3 model directory."""
    return find_external_dir(DIRECT3D_NAME, model_dir)


def find_direct3d_int8_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local Direct3D-V3 1.1 INT8 (visualbruno) directory."""
    return find_external_dir(DIRECT3D_INT8_NAME, model_dir)


def find_dino_vith_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local DINOv3 ViT-H+ encoder required by Direct3D-V3."""
    return find_external_dir(DINO_VITH_NAME, model_dir)


def find_birefnet_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local BiRefNet segmenter used by Direct3D-V3."""
    return find_external_dir(BIREFNET_NAME, model_dir)


KANDINSKY_GEO_REQUIRED_FILES = (
    "model_index.json",
    "coarse_scheduler",
    "coarse_transformer",
    "coarse_vae",
    "scheduler",
    "transformer",
    "vae",
    "image_processor",
    "postprocessing_config.json",
)

def find_kandinsky_geo_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the local Kandinsky3D geometry snapshot."""
    return find_external_dir(KANDINSKY_GEO_NAME, model_dir)


def missing_kandinsky_assets(model_dir: Path | None = None) -> list[str]:
    """Human-readable missing Kandinsky3D geometry model paths.

    Called before Generate so an incomplete snapshot is reported with the
    exact paths instead of failing after loading 14 GB of weights. The
    DINOv3 ViT-H+ conditioner is shared with Direct3D-V3.
    """
    missing: list[str] = []

    geo_dir = find_kandinsky_geo_dir(model_dir)
    if geo_dir is None:
        missing.append(
            "Kandinsky3D geometry snapshot "
            f"({MODELS_ROOT / 'ai-forever' / KANDINSKY_GEO_NAME})")
    else:
        for relative in KANDINSKY_GEO_REQUIRED_FILES:
            if not (geo_dir / relative).exists():
                missing.append(str(geo_dir / relative))

    encoder_dir = find_dino_vith_dir(model_dir)
    if encoder_dir is None:
        missing.append(
            "DINOv3 ViT-H+ encoder directory "
            f"({MODELS_ROOT / 'facebook' / DINO_VITH_NAME})")
    else:
        for relative in DINO_VITH_REQUIRED_FILES:
            if not (encoder_dir / relative).is_file():
                missing.append(str(encoder_dir / relative))

    return missing


def find_direct3d_source() -> Path | None:
    """Locate the Direct3D-V3 *source* checkout.

    The PS6 UI runs the source directly (the repo is not pip-installed so
    its compiled CUDA extensions stay tied to this venv). Defaults to
    ``submodules/Direct3D-V3``; ``UNIFORGE_DIRECT3D_SOURCE`` can point
    elsewhere.
    """
    override = os.environ.get("UNIFORGE_DIRECT3D_SOURCE", "").strip()
    candidates = [Path(override).expanduser()] if override else []
    candidates.append(SUBMODULES_DIR / "Direct3D-V3")
    for candidate in candidates:
        if (candidate / "direct3d" / "pipeline.py").is_file():
            return candidate.resolve()
    return None


def find_lato2_source() -> Path | None:
    """Locate the LATO.2 *source* checkout.

    The PS6 UI runs the source directly because LATO.2 upstream pins older
    torch/CUDA versions. Defaults to ``submodules/LATO.2``;
    ``UNIFORGE_LATO2_SOURCE`` can point elsewhere.
    """
    override = os.environ.get("UNIFORGE_LATO2_SOURCE", "").strip()
    candidates = [Path(override).expanduser()] if override else []
    candidates.append(SUBMODULES_DIR / "LATO.2")
    for candidate in candidates:
        if (candidate / "scripts" / "e2e_inference.py").is_file():
            return candidate.resolve()
    return None


def missing_lato2_assets(model_dir: Path | None = None) -> list[str]:
    """Return human-readable missing LATO.2 source/checkpoint paths.

    Called before Run LATO.2 so an incomplete download is reported with the
    exact paths instead of failing after loading several GB of weights.
    """
    missing: list[str] = []

    if find_lato2_source() is None:
        missing.append(f"LATO.2 source checkout ({SUBMODULES_DIR / 'LATO.2'})")

    lato2_dir = find_lato2_dir(model_dir)
    if lato2_dir is None:
        missing.append(
            "LATO.2 checkpoint directory "
            f"({MODELS_ROOT / '0x4c48' / LATO2_NAME})")
    else:
        for relative in LATO2_REQUIRED_FILES:
            if not (lato2_dir / relative).is_file():
                missing.append(str(lato2_dir / relative))

    return missing


def missing_direct3d_assets(model_dir: Path | None = None,
                            resolution: int = 1536) -> list[str]:
    """Return human-readable missing Direct3D-V3 source/model paths.

    Called before Run Direct3D-V3 so an incomplete download is reported
    with the exact paths instead of failing after loading several GB of
    weights. Only the stage needed for *resolution* is checked: 1024 uses
    the 1024 stage, and 1536 refines the current mesh directly with the
    1536 stage (no 1024 stage).
    """
    missing: list[str] = []

    if find_direct3d_source() is None:
        missing.append(
            "Direct3D-V3 source checkout "
            f"({SUBMODULES_DIR / 'Direct3D-V3'})")

    needed_stages = (1536,) if int(resolution) > 1024 else (1024,)
    d3d_dir = find_direct3d_dir(model_dir)
    if d3d_dir is None:
        missing.append(
            "Direct3D-V3 model directory "
            f"({MODELS_ROOT / 'wushuang98' / DIRECT3D_NAME})")
    else:
        common = ("config.json", "model_index.json")
        stage_files = tuple(
            f"shape_transformers_{stage}/{name}"
            for stage in needed_stages
            for name in ("config.json", "model.safetensors"))
        for relative in common + stage_files:
            if not (d3d_dir / relative).is_file():
                missing.append(str(d3d_dir / relative))
        for stage in needed_stages:
            config_path = d3d_dir / f"shape_transformers_{stage}" / "config.json"
            if not config_path.is_file():
                continue
            try:
                depth = (json.loads(config_path.read_text(encoding="utf-8"))
                         .get("denoiser", {}).get("depth"))
            except (OSError, ValueError):
                depth = None
            if depth is not None and depth != DIRECT3D_V11_DEPTH:
                missing.append(
                    f"{config_path} is not Direct3D-V3 1.1 (denoiser depth "
                    f"{depth}, expected {DIRECT3D_V11_DEPTH})")

    encoder_dir = find_dino_vith_dir(model_dir)
    if encoder_dir is None:
        missing.append(
            "DINOv3 ViT-H+ encoder directory "
            f"({MODELS_ROOT / 'facebook' / DINO_VITH_NAME})")
    else:
        for relative in DINO_VITH_REQUIRED_FILES:
            if not (encoder_dir / relative).is_file():
                missing.append(str(encoder_dir / relative))

    return missing


def _safetensors_format(path: Path) -> str | None:
    """Return ``__metadata__["format"]`` from a safetensors header only."""
    try:
        with open(path, "rb") as handle:
            length = struct.unpack("<Q", handle.read(8))[0]
            if not length or length > 64 * 1024 * 1024:
                return None
            header = json.loads(handle.read(length).decode("utf-8"))
    except (OSError, ValueError, UnicodeDecodeError, struct.error):
        return None
    metadata = header.get("__metadata__") or {}
    return metadata.get("format")


def missing_direct3d_int8_assets(model_dir: Path | None = None,
                                 resolution: int = 1536) -> list[str]:
    """Return missing Direct3D-V3 1.1 INT8 source/model paths.

    Checks the w8g32 geometry weights for *resolution*'s stage (1024, or
    1536 alone: it refines the current mesh directly, no 1024 stage), that
    each file is actually an INT8 (direct3d-v3-w8g32) checkpoint, and the
    shared DINOv3 ViT-H+ encoder.
    """
    missing: list[str] = []

    if find_direct3d_source() is None:
        missing.append(
            "Direct3D-V3 source checkout "
            f"({SUBMODULES_DIR / 'Direct3D-V3'})")

    needed_stages = (1536,) if int(resolution) > 1024 else (1024,)
    int8_dir = find_direct3d_int8_dir(model_dir)
    if int8_dir is None:
        missing.append(
            "Direct3D-V3 1.1 INT8 model directory "
            f"({MODELS_ROOT / 'visualbruno' / DIRECT3D_INT8_NAME})")
    else:
        common = ("config.json", "model_index.json")
        stage_files = tuple(
            f"shape_transformers_{stage}/{name}"
            for stage in needed_stages
            for name in ("config.json", "model.safetensors"))
        for relative in common + stage_files:
            if not (int8_dir / relative).is_file():
                missing.append(str(int8_dir / relative))
        for stage in needed_stages:
            folder = int8_dir / f"shape_transformers_{stage}"
            config_path = folder / "config.json"
            if config_path.is_file():
                try:
                    depth = (json.loads(config_path.read_text(
                        encoding="utf-8")).get("denoiser", {}).get("depth"))
                except (OSError, ValueError):
                    depth = None
                if depth is not None and depth != DIRECT3D_V11_DEPTH:
                    missing.append(
                        f"{config_path} is not Direct3D-V3 1.1 (denoiser "
                        f"depth {depth}, expected {DIRECT3D_V11_DEPTH})")
            weights = folder / "model.safetensors"
            if weights.is_file():
                fmt = _safetensors_format(weights)
                if fmt != DIRECT3D_INT8_FORMAT:
                    missing.append(
                        f"{weights} is not a Direct3D-V3 1.1 INT8 "
                        f"({DIRECT3D_INT8_FORMAT}) checkpoint "
                        f"(format: {fmt!r})")

    encoder_dir = find_dino_vith_dir(model_dir)
    if encoder_dir is None:
        missing.append(
            "DINOv3 ViT-H+ encoder directory "
            f"({MODELS_ROOT / 'facebook' / DINO_VITH_NAME})")
    else:
        for relative in DINO_VITH_REQUIRED_FILES:
            if not (encoder_dir / relative).is_file():
                missing.append(str(encoder_dir / relative))

    return missing


def find_hi3d_source() -> Path | None:
    """Locate the Hi3D v1.0 *source* checkout.

    The PS6 UI runs the source directly instead of pip-installing it because
    Hi3D's package metadata pins Python 3.10 while this app runs on 3.12.
    Defaults to ``submodules/Hi3Dv1.0``;
    ``UNIFORGE_HI3D_SOURCE`` can point at a checkout outside the project.
    """
    override = os.environ.get("UNIFORGE_HI3D_SOURCE", "").strip()
    candidates = [Path(override).expanduser()] if override else []
    candidates.append(SUBMODULES_DIR / "Hi3Dv1.0")
    for candidate in candidates:
        if (candidate / "sparc3d" / "pipelines" / "sparc3d_pipeline.py").is_file():
            return candidate.resolve()
    return None


def missing_hi3d_assets(model_dir: Path | None = None) -> list[str]:
    """Return human-readable missing Hi3D source/model paths.

    The UI calls this before starting Run Hi3D 1536 so a missing download is
    reported with the exact paths instead of failing after a long model load.
    """
    missing: list[str] = []

    if find_hi3d_source() is None:
        missing.append(
            f"Hi3D v1.0 source checkout ({SUBMODULES_DIR / 'Hi3Dv1.0'})")

    hi3d_dir = find_hi3d_dir(model_dir)
    if hi3d_dir is None:
        missing.append(
            "Hi3D v1.0 model directory "
            f"({MODELS_ROOT / 'hi3d-official' / HI3D_NAME})")
    else:
        for relative in HI3D_REQUIRED_FILES:
            if not (hi3d_dir / relative).is_file():
                missing.append(str(hi3d_dir / relative))

    for label, finder in (
        ("DINOv2-large encoder", find_dinov2_dir),
        ("CLIP ViT-L/14 encoder", find_clip_dir),
    ):
        encoder_dir = finder(model_dir)
        if encoder_dir is None:
            missing.append(f"{label} directory")
            continue
        for relative in _ENCODER_REQUIRED_FILES:
            if not (encoder_dir / relative).is_file():
                missing.append(str(encoder_dir / relative))

    return missing


def hf_cache_dir() -> Path:
    """Project-local cache used only if a missing file must be downloaded."""
    return ROOT / ".cache" / "hf_cache"


ULTRATEX_DIR_NAME = "Comfy-Org/UltraTex"

# The 6 revision-pinned files fetched by get_models.bat (ULTRATEX_GROUPS in
# tools/download_models.py), relative to models/Comfy-Org/UltraTex/.
ULTRATEX_REQUIRED_FILES = (
    "diffusion_models/flux-2-klein-base-9b_int8_convrot.safetensors",
    "vae/ultratex_flux2_vae_fp32.safetensors",
    "vae/flux2-vae.safetensors",
    "loras/ultratex_flux2_klein_9b_albedo_lora_bf16.safetensors",
    "loras/ultratex_flux2_klein_9b_metallic_roughness_lora_bf16.safetensors",
    "embeddings/flux-2-klein-9b_empty_prompt.safetensors",
)


def find_ultratex_dir(model_dir: Path | None = None) -> Path | None:
    """Locate the UltraTex model directory downloaded by get_models.bat."""
    candidates = []
    if model_dir is not None:
        candidates.append(Path(model_dir) / "Comfy-Org" / "UltraTex")
    candidates.append(MODELS_ROOT / ULTRATEX_DIR_NAME)
    for candidate in candidates:
        if (candidate / ULTRATEX_REQUIRED_FILES[0]).is_file():
            return candidate.resolve()
    return None


def missing_ultratex_assets(model_dir: Path | None = None) -> list[str]:
    """Return missing UltraTex model paths (plus the vendored comfy core).

    Called before Run UltraTex so an incomplete download is reported with
    exact paths instead of failing after loading several GB of weights.
    """
    missing: list[str] = []
    if not (SUBMODULES_DIR / "ComfyUI" / "comfy").is_dir():
        missing.append(
            "vendored ComfyUI core "
            f"({SUBMODULES_DIR / 'ComfyUI'}; git clone, pinned to the "
            "UltraTex commit)")
    utex_dir = find_ultratex_dir(model_dir)
    if utex_dir is None:
        missing.append(
            "UltraTex model directory "
            f"({MODELS_ROOT / ULTRATEX_DIR_NAME})")
    else:
        for relative in ULTRATEX_REQUIRED_FILES:
            if not (utex_dir / relative).is_file():
                missing.append(str(utex_dir / relative))
    return missing
