"""Standalone Direct3D-V3 refinement worker.

Spawned by PS6_UI/workers/controllers.py for **Run Direct3D-V3**. It loads
the Direct3D-V3 voxel-domain diffusion pipeline from the local models tree,
refines the displayed (or just generated) mesh with the reference image as
conditioning, exports a geometry-only GLB, then exits. Keeping this in a
one-shot process releases the two denoisers and the DINOv3 ViT-H+ encoder
as soon as the job finishes.

Protocol (JSON lines, same as worker.py):

  stdin:  {"cmd": "refine", "image": ..., "coarse_mesh": ..., "output": ...,
           "resolution": 1024|1536, "steps": 15, "cfg": 4.0,
           "max_tokens": 150000, "target_faces": 2000000, "seed": 0}
  stdout: {"type": "ready"}
          {"type": "log", "msg": ..., "level": "info"|"ok"|"warn"|"error"}
          {"type": "done", "output": "...", "seed": 42, "resolution": 1024,
           "scale_back": {...}, "faces": 123}
          {"type": "error", "msg": "..."}

Direct3D-V3 re-centers and uniformly rescales the coarse mesh per stage
((v - bbox_center) * 1.9 / longest_side * 0.5 * retry_scale). The worker
tracks every stage transform and reports the inverse so the UI can restore
the source size/location, the same way Hi3D's radial scale-back works.
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent    # PS6_UI
ROOT = APP_DIR.parent                               # repo root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_paths import (  # noqa: E402 - paths must be set up first
    SUBMODULES_DIR,
    find_birefnet_dir,
    find_direct3d_dir,
    find_direct3d_source,
    find_dino_vith_dir,
    find_model_dir,
    missing_direct3d_assets,
)

MODEL_DIR = find_model_dir()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# Deterministic cuBLAS kernel selection (must be set before torch/CUDA
# init); see worker.py for why this matters for same-seed re-runs.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_real_stdout = sys.stdout

#: {stage resolution: (bbox center in display space, forward scale)}.
#: Filled by _track_mesh_patches() for every stage the pipeline runs.
_TRANSFORMS: dict[int, tuple[list[float], float]] = {}


def emit(obj) -> None:
    """Write one protocol line; if the UI disappeared (broken pipe), quit."""
    try:
        _real_stdout.write(json.dumps(obj) + "\n")
        _real_stdout.flush()
    except OSError:
        os._exit(1)


def _resolve_seed(cmd: dict) -> int:
    seed = cmd.get("seed")
    return random.randrange(2**31) if seed is None else int(seed)


def _track_mesh_patches(voxelization) -> None:
    """Wrap mesh_patches to record each stage's normalization.

    Direct3D-V3 re-centers the input mesh on its bounding-box center and
    scales its longest side to 1.9 (voxelize() then halves it); when a stage
    exceeds max_tokens it retries at 0.99x until it fits. This wrapper is a
    copy of that loop that also stores the final (center, scale) pair.
    """

    def mesh_patches(vertices, faces, resolution, patch_size, max_tokens):
        low, high = vertices.amin(dim=0), vertices.amax(dim=0)
        extent = (high - low).max()
        if extent <= 0:
            raise ValueError("The coarse mesh has zero extent.")
        center = (low + high) / 2
        centered = (vertices - center) * (1.9 / extent)
        scale = 1.0
        while True:
            coords = voxelization.voxelize(
                centered * scale, faces, resolution, patch_size)
            if not len(coords):
                raise ValueError(
                    f"No occupied patches at resolution {resolution}.")
            if len(coords) <= max_tokens:
                _TRANSFORMS[int(resolution)] = (
                    [float(value) for value in center],
                    float(0.5 * scale * (1.9 / float(extent))),
                )
                return coords
            if scale < 1 / (resolution - 1):
                raise ValueError(
                    f"At resolution {resolution} the mesh needs at least "
                    f"{len(coords)} tokens.")
            scale *= 0.99

    voxelization.mesh_patches = mesh_patches


def _scale_back_info(coarse_path: Path) -> dict | None:
    """Inverse of the per-stage normalization, shaped like Hi3D's payload."""
    try:
        import numpy as np
        import trimesh

        mesh = trimesh.load(str(coarse_path), force="mesh", process=False)
        vertices = np.asarray(mesh.vertices, dtype=np.float64)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices):
            return None
        bounds = np.stack([vertices.min(axis=0), vertices.max(axis=0)])
        source_longest = float(np.ptp(bounds, axis=0).max())
        if not np.isfinite(source_longest) or source_longest <= 0:
            return None

        uniform_scale = 1.0
        translation = np.zeros(3, dtype=np.float64)
        for stage in sorted(_TRANSFORMS):
            center, stage_scale = _TRANSFORMS[stage]
            translation += np.asarray(center, dtype=np.float64) / uniform_scale
            uniform_scale *= stage_scale

        scale_change = abs(uniform_scale - 1.0)
        translation_relative = float(
            np.linalg.norm(translation) / max(source_longest, 1e-12))
        scale_tolerance = 0.01
        translation_tolerance = 0.01
        return {
            "scaled": bool(scale_change > scale_tolerance
                           or translation_relative > translation_tolerance),
            "uniform_scale": float(uniform_scale),
            "scale_back_factor": float(1.0 / uniform_scale),
            # scale_back_arrays maps center_model to display space with
            # [c0, c2, -c1], so store the inverse of our translation.
            "center_model": [float(translation[0]), float(-translation[2]),
                             float(translation[1])],
            "translation_display": [float(value) for value in translation],
            "target_max_side": source_longest,
            "source_longest_side": source_longest,
            "scale_change": float(scale_change),
            "translation_relative": translation_relative,
            "scale_tolerance": scale_tolerance,
            "translation_tolerance": translation_tolerance,
        }
    except Exception as error:  # noqa: BLE001 - optional UI convenience
        emit({"type": "log", "msg": f"Scale-back detection failed: {error}",
              "level": "warn"})
        return None


def _ensure_rgba(image_path: Path, model_hint: Path):
    """Return an RGBA PIL image; segment locally with BiRefNet if needed."""
    from PIL import Image

    with Image.open(image_path) as source:
        if source.mode == "RGBA":
            return source.copy()
        rgb = source.convert("RGB")

    birefnet_dir = find_birefnet_dir(model_hint)
    if birefnet_dir is None:
        raise RuntimeError(
            "the reference image has no alpha channel and BiRefNet was not "
            "found; run RMBG on the image or download the BiRefNet models")
    import torch
    from torchvision import transforms
    from transformers import AutoModelForImageSegmentation

    model = AutoModelForImageSegmentation.from_pretrained(
        str(birefnet_dir), trust_remote_code=True,
        local_files_only=True).eval()
    transform = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    batch = transform(rgb).unsqueeze(0).cuda()
    model.to("cuda")
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            alpha = model(batch)[-1].sigmoid()[0, 0].cpu()
    finally:
        model.cpu()
    mask = transforms.ToPILImage()(alpha).resize(rgb.size)
    rgb.putalpha(mask)
    return rgb


def _run_refine(pipeline, cmd: dict, model_hint: Path) -> None:
    image_path = Path(cmd["image"])
    coarse_path = Path(cmd["coarse_mesh"])
    output_path = Path(cmd["output"])
    resolution = int(cmd.get("resolution") or 1024)
    steps = max(1, int(cmd.get("steps") or 15))
    cfg = float(cmd.get("cfg") or 4.0)
    max_tokens = max(1, int(cmd.get("max_tokens") or 150_000))
    target_faces = cmd.get("target_faces", 2_000_000)
    if target_faces is not None:
        target_faces = int(target_faces)
    seed = _resolve_seed(cmd)

    if not image_path.is_file():
        raise FileNotFoundError(f"reference image not found: {image_path}")
    if not coarse_path.is_file():
        raise FileNotFoundError(f"coarse mesh not found: {coarse_path}")

    image = _ensure_rgba(image_path, model_hint)
    _TRANSFORMS.clear()

    def progress(stage, completed, total):
        if completed in (0, total) or completed % 5 == 0:
            emit({"type": "log", "msg": (
                f"Direct3D-V3 {stage} stage: step {completed}/{total}")})

    # tqdm and pipeline chatter go to stderr so they cannot corrupt the
    # JSON protocol on stdout (emit() still uses the saved handle).
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        result = pipeline(
            image,
            coarse_path,
            resolution=resolution,
            num_inference_steps=steps,
            guidance_scale=cfg,
            seed=seed,
            max_tokens=max_tokens,
            target_faces=target_faces,
            background_removed=True,
            on_sampling_step=progress,
        )
    finally:
        sys.stdout = real_stdout

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.export(str(output_path))

    scale_back = _scale_back_info(coarse_path)
    emit({"type": "log", "msg": (
        f"Direct3D-V3 finished at {resolution}; {len(result.faces):,} faces, "
        f"{len(result.vertices):,} vertices."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": seed,
          "resolution": resolution, "scale_back": scale_back,
          "faces": int(len(result.faces))})


def _load_pipeline(resolution: int, model_hint: Path):
    import torch

    try:
        import cudavoxelize  # noqa: F401
        import fillhole_cpp  # noqa: F401
    except Exception as error:
        raise RuntimeError(
            "Direct3D-V3 CUDA extensions are missing (cudavoxelize / "
            "fillhole_cpp). Rebuild them into .whl and rerun install.bat. "
            f"({error})") from error

    try:
        from direct3d.pipeline import Direct3DV3Pipeline
        from direct3d.utils import voxelization
    except Exception as error:
        raise RuntimeError(
            "Direct3D-V3 import failed; install its Python requirements "
            "(scikit-image, torchvision, transformers) and retry. "
            f"({error})") from error

    stages = (1024,) if int(resolution) <= 1024 else (1024, 1536)
    pipeline = Direct3DV3Pipeline(
        find_direct3d_dir(model_hint),
        image_encoder=str(find_dino_vith_dir(model_hint)),
        torch_dtype=torch.float16,
        revision=None,
        local_files_only=True,
        stages=stages,
    )
    _track_mesh_patches(voxelization)
    pipeline.to("cuda")
    return pipeline


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=None,
                        help="UniForge model directory; its parent roots are "
                             "also searched for Direct3D-V3 models.")
    args = parser.parse_args()

    # All pipeline chatter goes to stderr so it cannot corrupt stdout.
    sys.stdout = sys.stderr

    source = find_direct3d_source()
    if source is None:
        emit({"type": "error", "msg": (
            "Direct3D-V3 source checkout was not found. Expected "
            f"{SUBMODULES_DIR / 'Direct3D-V3'}."
        )})
        return 1
    sys.path.insert(0, str(source))

    model_hint = Path(args.model_dir) if args.model_dir else MODEL_DIR
    missing = missing_direct3d_assets(model_hint)
    if missing:
        emit({"type": "error", "msg": (
            "Direct3D-V3 models are not ready. Run get_models.bat first. "
            "Missing: " + "; ".join(missing))})
        return 1

    try:
        import torch
    except Exception as error:
        emit({"type": "error", "msg": f"torch import failed: {error}"})
        return 1
    if not torch.cuda.is_available():
        emit({"type": "error",
              "msg": "Direct3D-V3 requires an NVIDIA CUDA GPU."})
        return 1

    # Read the job before loading weights so 1024 runs load one stage only.
    cmd = None
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            candidate = json.loads(line)
        except json.JSONDecodeError:
            emit({"type": "error", "msg": f"Bad command: {line[:200]}"})
            return 1
        if candidate.get("cmd") != "refine":
            emit({"type": "error",
                  "msg": f"Unknown command: {candidate.get('cmd')!r}"})
            return 1
        cmd = candidate
        break
    if cmd is None:
        emit({"type": "error", "msg": "No command received."})
        return 1

    resolution = int(cmd.get("resolution") or 1024)
    props = torch.cuda.get_device_properties(0)
    emit({"type": "log", "msg": (
        f"Direct3D-V3 GPU: {props.name} "
        f"({props.total_memory / (1024 ** 3):.1f} GB).")})
    emit({"type": "log", "msg": (
        f"Loading Direct3D-V3 ({'1024' if resolution <= 1024 else '1024+1536'}"
        f" stage(s)) from {find_direct3d_dir(model_hint)} ...")})
    try:
        pipeline = _load_pipeline(resolution, model_hint)
    except Exception as error:
        emit({"type": "error",
              "msg": f"Direct3D-V3 model load failed: {error}"})
        return 1
    emit({"type": "log", "msg": "Direct3D-V3 model ready.", "level": "ok"})
    emit({"type": "ready"})

    try:
        _run_refine(pipeline, cmd, model_hint)
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            emit({"type": "error",
                  "msg": f"Direct3D-V3 refinement failed: {error}"})
            return 1
        reduced = dict(cmd)
        reduced["max_tokens"] = max(
            10_000, int(cmd.get("max_tokens") or 150_000) * 6 // 10)
        emit({"type": "log", "msg": (
            "CUDA out of memory during Direct3D-V3; retrying once with "
            f"max tokens {reduced['max_tokens']:,}."), "level": "warn"})
        torch.cuda.empty_cache()
        try:
            _run_refine(pipeline, reduced, model_hint)
        except Exception as error2:  # noqa: BLE001 - report and exit
            message = f"Direct3D-V3 refinement failed: {error2}"
            if "out of memory" in message.lower():
                message += (" Close other GPU applications or lower the "
                            "tokens budget in the Direct3D-V3 panel.")
            emit({"type": "error", "msg": message})
            return 1
    except Exception as error:  # noqa: BLE001 - report and exit
        emit({"type": "error",
              "msg": f"Direct3D-V3 refinement failed: {error}"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
