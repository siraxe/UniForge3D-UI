"""Standalone Direct3D-V3 1.1 refinement worker (single- and multi-view).

Spawned by PS6_UI/workers/controllers.py for **Run Direct3D-V3**. It loads
the Direct3D-V3 1.1 voxel-domain diffusion pipeline from the local models
tree, refines the displayed (or just generated) mesh with the reference
image as conditioning (front view) plus optional extra view images
(back / left / right / top / bottom, see direct3d_multiview.py), exports a
geometry-only GLB, then exits. Keeping this in a one-shot process releases
the two denoisers and the DINOv3 ViT-H+ encoder as soon as the job finishes.

Protocol (JSON lines, same as worker.py):

  stdin:  {"cmd": "refine", "image": ..., "coarse_mesh": ..., "output": ...,
           "resolution": 1024|1536, "steps": 15, "cfg": 4.0,
           "max_tokens": 180000, "target_faces": 2000000, "seed": 0,
           "views": [{"name": "back", "image": ...,
                      "mirror": false}, ...],               # optional
           "share_uncond": false,                            # optional
           "use_int8": false}                                # optional
  stdout: {"type": "ready"}
          {"type": "log", "msg": ..., "level": "info"|"ok"|"warn"|"error"}
          {"type": "done", "output": "...", "seed": 42, "resolution": 1024,
           "scale_back": {...}, "faces": 123}
          {"type": "error", "msg": "..."}

Direct3D-V3 re-centers and uniformly rescales the coarse mesh per stage
((v - bbox_center) * 1.9 / longest_side * 0.5 * retry_scale). The worker
tracks every stage transform and reports the inverse so the UI can restore
the source size/location, the same way Hi3D's radial scale-back works.

The 1536 run samples only the 1536 stage: the current mesh is normalized
and voxelized at 1536 as that stage's coarse input (by mesh_patches),
skipping the 1024 resampling stage the cascade used to run first.
"""

import argparse
import gc
import json
import os
import random
import sys
import tempfile
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent    # PS6_UI
ROOT = APP_DIR.parent                               # repo root
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_paths import (  # noqa: E402 - paths must be set up first
    DIRECT3D_INT8_FORMAT,
    DIRECT3D_V11_DEPTH,
    SUBMODULES_DIR,
    _safetensors_format,
    find_birefnet_dir,
    find_direct3d_dir,
    find_direct3d_int8_dir,
    find_direct3d_source,
    find_dino_vith_dir,
    find_model_dir,
    missing_direct3d_assets,
    missing_direct3d_int8_assets,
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

#: BiRefNet segmenter (loaded once when any image has no alpha channel).
_BIREFNET = None
_BIREFNET_TRANSFORM = None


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


def _stages_for(resolution: int) -> tuple[int, ...]:
    """Diffusion stages a run loads and samples.

    1024 refines the coarse mesh with the 1024 stage. 1536 runs the 1536
    stage directly on the current mesh instead of resampling it through
    the 1024 stage first; mesh_patches() normalizes the mesh into the
    1536 voxel grid as that stage's input.
    """
    return (1536,) if int(resolution) > 1024 else (1024,)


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


def _scale_back_info(coarse_path: Path, source_mesh=None) -> dict | None:
    """Inverse of the per-stage normalization, shaped like Hi3D's payload.

    ``source_mesh`` is the coarse mesh already loaded in memory; passing it
    keeps the payload correct when the output overwrites the input file
    (refining a ``_d3d_<res>`` result at the same resolution).
    """
    try:
        import numpy as np
        import trimesh

        if source_mesh is None:
            mesh = trimesh.load(str(coarse_path), force="mesh", process=False)
        else:
            mesh = source_mesh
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
    global _BIREFNET, _BIREFNET_TRANSFORM
    from PIL import Image

    with Image.open(image_path) as source:
        if source.mode == "RGBA":
            return source.copy()
        rgb = source.convert("RGB")

    if _BIREFNET is None:
        birefnet_dir = find_birefnet_dir(model_hint)
        if birefnet_dir is None:
            raise RuntimeError(
                "the reference image has no alpha channel and BiRefNet was "
                "not found; run RMBG on the image or download the BiRefNet "
                "models")
        from torchvision import transforms
        from transformers import AutoModelForImageSegmentation

        _BIREFNET = AutoModelForImageSegmentation.from_pretrained(
            str(birefnet_dir), trust_remote_code=True,
            local_files_only=True).eval()
        _BIREFNET_TRANSFORM = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                                 [0.229, 0.224, 0.225]),
        ])
    import torch
    from torchvision import transforms

    batch = _BIREFNET_TRANSFORM(rgb).unsqueeze(0).cuda()
    _BIREFNET.to("cuda")
    try:
        with torch.autocast("cuda", dtype=torch.float16):
            alpha = _BIREFNET(batch)[-1].sigmoid()[0, 0].cpu()
    finally:
        _BIREFNET.cpu()
    mask = transforms.ToPILImage()(alpha).resize(rgb.size)
    rgb.putalpha(mask)
    return rgb


def _prepare_model_index(model_dir: Path, stages, work_dir: Path) -> Path:
    """Write a model_index.json overlay listing only *stages*.

    The upstream 1.1 pipeline also loads an albedo texture denoiser when the
    model index lists one; the overlay keeps texture entries out and lets a
    partially downloaded model tree work. Stage folders are absolute paths
    so the index can live outside *model_dir*.
    """
    index = {
        f"shape_transformers_{stage}":
            str((model_dir / f"shape_transformers_{stage}").resolve())
        for stage in stages
    }
    source_index = model_dir / "model_index.json"
    if source_index.is_file():
        try:
            original = json.loads(source_index.read_text(encoding="utf-8"))
            if original.get("inference_dtype"):
                index["inference_dtype"] = original["inference_dtype"]
        except (OSError, ValueError):
            pass
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "config.json").write_text(
        json.dumps({"model_index": "model_index.json"}), encoding="utf-8")
    (work_dir / "model_index.json").write_text(
        json.dumps(index), encoding="utf-8")
    return work_dir


def _check_stage_models(model_dir: Path, stages, int8_weights: bool = False) -> None:
    """Fail early with a clear message when the 1.1 files are missing."""
    for stage in stages:
        folder = model_dir / f"shape_transformers_{stage}"
        config_path = folder / "config.json"
        weights_path = folder / "model.safetensors"
        if not config_path.is_file() or not weights_path.is_file():
            groups = "direct3d-int8" if int8_weights else "direct3d"
            raise RuntimeError(
                f"Direct3D-V3 1.1 stage {stage} files are missing in "
                f"{folder}. Run get_models.bat --groups {groups} first.")
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise RuntimeError(
                f"Could not read {config_path}: {error}") from error
        depth = config.get("denoiser", {}).get("depth")
        if depth != DIRECT3D_V11_DEPTH:
            raise RuntimeError(
                f"{config_path} is not a Direct3D-V3 1.1 checkpoint "
                f"(denoiser depth {depth}, expected {DIRECT3D_V11_DEPTH}).")
        if int8_weights:
            fmt = _safetensors_format(weights_path)
            if fmt != DIRECT3D_INT8_FORMAT:
                raise RuntimeError(
                    f"{weights_path} is not a Direct3D-V3 1.1 INT8 "
                    f"({DIRECT3D_INT8_FORMAT}) checkpoint (format: {fmt!r}).")


def _load_pipeline(resolution: int, model_hint: Path, work_dir: Path,
                   use_int8: bool = False):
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

    if use_int8:
        model_dir = find_direct3d_int8_dir(model_hint)
        missing_hint = ("Direct3D-V3 1.1 INT8 model directory was not found. "
                        "Run get_models.bat --groups direct3d-int8 first.")
    else:
        model_dir = find_direct3d_dir(model_hint)
        missing_hint = ("Direct3D-V3 1.1 model directory was not found. Run "
                        "get_models.bat --groups direct3d first.")
    if model_dir is None:
        raise RuntimeError(missing_hint)
    stages = _stages_for(resolution)
    _check_stage_models(model_dir, stages, int8_weights=use_int8)
    index_dir = _prepare_model_index(model_dir, stages, work_dir)
    encoder_dir = find_dino_vith_dir(model_hint)
    if encoder_dir is None:
        raise RuntimeError(
            "DINOv3 ViT-H+ image encoder was not found. Run get_models.bat "
            "--groups direct3d first.")

    pipeline = Direct3DV3Pipeline(
        index_dir,
        image_encoder=str(encoder_dir),
        torch_dtype=None,           # reads inference_dtype (bfloat16) from model_index.json
        revision=None,
        local_files_only=True,
        stages=stages,
    )
    _track_mesh_patches(voxelization)
    pipeline.to("cuda")
    return pipeline


def _run_refine(pipeline, cmd: dict, model_hint: Path) -> None:
    import torch

    from direct3d.schedulers import sample_x0
    from direct3d.utils.image import prepare_image
    from direct3d.utils.mesh import export_mesh, load_coarse
    from direct3d.utils.sparse_mc import sparse_mc_infer
    from direct3d.utils import voxelization

    import direct3d_multiview as mv

    image_path = Path(cmd["image"])
    coarse_path = Path(cmd["coarse_mesh"])
    output_path = Path(cmd["output"])
    resolution = int(cmd.get("resolution") or 1024)
    steps = max(1, int(cmd.get("steps") or 15))
    cfg = float(cmd.get("cfg") or 4.0)
    max_tokens = max(1, int(cmd.get("max_tokens") or 180_000))
    target_faces = cmd.get("target_faces", 2_000_000)
    if target_faces is not None:
        target_faces = int(target_faces)
    seed = _resolve_seed(cmd)
    share_uncond = bool(cmd.get("share_uncond"))

    if not image_path.is_file():
        raise FileNotFoundError(f"reference image not found: {image_path}")
    if not coarse_path.is_file():
        raise FileNotFoundError(f"coarse mesh not found: {coarse_path}")

    # Extra reference views (front is the reference image above). A view
    # marked "mirror" is the same image flipped horizontally in RAM (the
    # "dupl side" option: fill a missing left/right view for symmetric
    # models); nothing is written to disk.
    view_specs: list[tuple[str, Path, bool]] = []
    seen_views: set[str] = set()
    for spec in cmd.get("views") or []:
        name = str(spec.get("name", "")).lower()
        if name not in mv.VIEW_ANGLES or name == "front":
            raise ValueError(f"Unknown Direct3D-V3 view: {name!r}")
        if name in seen_views:
            continue
        path = Path(spec["image"])
        if not path.is_file():
            raise FileNotFoundError(f"{name} view image not found: {path}")
        seen_views.add(name)
        view_specs.append((name, path, bool(spec.get("mirror"))))
    multiview = bool(view_specs)

    pixels = prepare_image(_ensure_rgba(image_path, model_hint))
    view_pixels = []
    for name, path, mirror in view_specs:
        view_image = _ensure_rgba(path, model_hint)
        if mirror:
            from PIL import ImageOps

            view_image = ImageOps.mirror(view_image)
            emit({"type": "log", "msg": (
                f"Direct3D-V3 1.1 view {name}: mirrored horizontally.")})
        view_pixels.append(prepare_image(view_image))
    _TRANSFORMS.clear()

    device = torch.device("cuda", torch.cuda.current_device())
    coarse = load_coarse(coarse_path)
    vertices = torch.tensor(coarse.vertices, dtype=torch.float32,
                            device=device)
    faces = torch.tensor(coarse.faces, dtype=torch.int32, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)

    if multiview:
        names = ["front"] + [name for name, _, _ in view_specs]
        emit({"type": "log", "msg": (
            "Direct3D-V3 1.1 multiview conditioning: "
            + ", ".join(names) + ".")})

    def progress(stage, completed, total):
        if completed in (0, total) or completed % 5 == 0:
            emit({"type": "log", "msg": (
                f"Direct3D-V3 {stage} stage: step {completed}/{total}")})

    stages = tuple(pipeline._stages)
    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        with torch.inference_mode():
            for stage in stages:
                config, denoiser = pipeline._denoisers[stage]
                if next(denoiser.parameters()).device.type != "cuda":
                    denoiser.to(device)
                patch_size = int(config["denoiser"]["patch_size"])
                coords = voxelization.mesh_patches(
                    vertices, faces, stage, patch_size, max_tokens)
                torch.cuda.empty_cache()

                image_size = int(config["image_size"])
                encoder = pipeline._encoder
                encoder.to(device)
                try:
                    with torch.autocast("cuda", dtype=pipeline.dtype):
                        contexts = [encoder(pixels, image_size)]
                        if multiview:
                            contexts.extend(
                                encoder(view_pixel, image_size)
                                for view_pixel in view_pixels)
                finally:
                    encoder.cpu()
                if multiview:
                    # Keep the extra views' contexts in CPU RAM; each moves
                    # to the GPU only for its pass.
                    contexts = [context.to("cpu")
                                for context in contexts]

                sampling = dict(config["sampling"])
                sampling["steps"] = steps
                sampling["guidance_scale"] = cfg
                sampling["time_shift"] = 1.0

                if multiview:
                    grid = stage // patch_size
                    angles = ([(0, 0)]
                              + [mv.VIEW_ANGLES[name]
                                 for name, _, _ in view_specs])
                    frames = [mv.ViewFrame(coords.int(), patch_size, grid,
                                           azimuth, elevation)
                              for azimuth, elevation in angles]
                    center, forward_scale = _TRANSFORMS[stage]
                    normals = mv.patch_normals(
                        vertices, faces, coords[:, 1:], stage, patch_size,
                        center, forward_scale)
                    weights = mv.view_weights(
                        coords[:, 1:], frames, grid, mode="facing",
                        priors=[1.0] * len(frames), feather=1,
                        normals=normals)
                    share = weights.mean(0).tolist()
                    emit({"type": "log", "msg": (
                        f"Direct3D-V3 {stage} multiview patch share: "
                        + ", ".join(f"{name} {100 * value:.1f}%"
                                    for name, value in zip(names, share)))})
                    with torch.autocast("cuda", dtype=pipeline.dtype):
                        sdf = mv.sample_views(
                            denoiser, coords.int(), contexts, frames,
                            weights, generator, patch_size=patch_size,
                            resolution=stage,
                            on_sampling_step=progress,
                            share_uncond=share_uncond,
                            log=lambda msg: emit(
                                {"type": "log", "msg": msg}),
                            **sampling)
                    del frames, normals, weights
                else:
                    with torch.autocast("cuda", dtype=pipeline.dtype):
                        sdf = sample_x0(
                            denoiser, coords.int(), contexts[0], generator,
                            patch_size=patch_size, resolution=stage,
                            on_sampling_step=progress, **sampling)
                del contexts

                vertices, faces = sparse_mc_infer(
                    sdf.float(), coords[:, 1:], stage, patch_size,
                    mc_threshold=config["mc_threshold"])
                del sdf, coords
                if stage != stages[-1]:
                    # Move the finished stage's denoiser off the GPU; an
                    # OOM retry moves it back when it runs again.
                    pipeline._denoisers[stage] = (config, denoiser.cpu())
                del denoiser
                gc.collect()
                torch.cuda.empty_cache()

            # The encoder is no longer needed after the last stage's encode.
            pipeline._encoder = None
            gc.collect()
            torch.cuda.empty_cache()
            result = export_mesh(vertices, faces, target_faces)
            del vertices, faces
    finally:
        sys.stdout = real_stdout

    # Read the source bounds before the export: refining a result at the
    # same resolution overwrites its own input file.
    scale_back = _scale_back_info(coarse_path, coarse)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.export(str(output_path))


    emit({"type": "log", "msg": (
        f"Direct3D-V3 1.1 finished at {resolution}; "
        f"{len(result.faces):,} faces, "
        f"{len(result.vertices):,} vertices."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": seed,
          "resolution": resolution, "scale_back": scale_back,
          "faces": int(len(result.faces))})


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
    use_int8 = bool(cmd.get("use_int8"))
    label = "Direct3D-V3 1.1 INT8" if use_int8 else "Direct3D-V3 1.1"
    if use_int8:
        missing = missing_direct3d_int8_assets(model_hint, resolution)
        missing_hint = "Run get_models.bat --groups direct3d-int8 first."
        model_dir = find_direct3d_int8_dir(model_hint)
    else:
        missing = missing_direct3d_assets(model_hint, resolution)
        missing_hint = "Run get_models.bat --groups direct3d first."
        model_dir = find_direct3d_dir(model_hint)
    if missing:
        emit({"type": "error", "msg": (
            f"{label} models are not ready. {missing_hint} Missing: "
            + "; ".join(missing))})
        return 1

    props = torch.cuda.get_device_properties(0)
    emit({"type": "log", "msg": (
        f"Direct3D-V3 GPU: {props.name} "
        f"({props.total_memory / (1024 ** 3):.1f} GB).")})
    if resolution > 1024:
        emit({"type": "log", "msg": (
            "Direct3D-V3 1536: refining the current mesh directly with the "
            "1536 stage (no 1024 stage).")})
    emit({"type": "log", "msg": (
        f"Loading {label} "
        f"({'+'.join(str(stage) for stage in _stages_for(resolution))} "
        f"stage(s)) from {model_dir} ...")})

    with tempfile.TemporaryDirectory(prefix="direct3d_v11_") as work_dir:
        try:
            pipeline = _load_pipeline(resolution, model_hint,
                                      Path(work_dir), use_int8=use_int8)
        except Exception as error:
            emit({"type": "error",
                  "msg": f"Direct3D-V3 model load failed: {error}"})
            return 1
        dtype_name = str(getattr(pipeline, "dtype", "?")).replace("torch.", "")
        weight_note = ", INT8 dequantized at load" if use_int8 else ""
        emit({"type": "log", "msg": (
            f"{label} model ready ({dtype_name}{weight_note})."),
            "level": "ok"})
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
                10_000, int(cmd.get("max_tokens") or 180_000) * 6 // 10)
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
