"""Standalone Kandinsky3D geometry worker with inspectable stages.

Spawned by PS6_UI/workers/controllers.py. It loads the Kandinsky3D geometry
pipeline from the local ``models/Kandinsky3D-geo`` snapshot, conditions on
DINOv3 ViT-H+ features of ONE image, and can run the generation in three
inspectable stages, saving each so the user can look at it in the viewer
before continuing:

  1. ``coarse``  - coarse DiT + coarse VAE  -> ``*_512.glb`` viewable mesh
                   + ``*_512.coarse_state.npz`` sidecar (coarse-frame
                   vertices/faces) so stage 2 can resume without re-diffusing.
  2. ``detail``  - anchors from the coarse mesh + detail DiT -> detail
                   latents saved to ``*_1024.detail_state.pt`` sidecar,
                   plus a viewable (unrepaired) raw VAE decode as
                   ``*_1024.glb``.
  3. ``extract`` - detail latents -> final VAE decode, 2048^3 SDF query,
                   repair/simplify -> the final GLB. Needs no image.

``generate`` runs all three in one go (what the plain pipeline call does).

The protocol is the same JSON-lines format used by the other one-shot
workers (hi3d_worker.py / direct3d_worker.py):

  stdin:  {"cmd": "coarse"|"detail"|"extract"|"generate", "image": ...,
           "output": ..., "coarse_state": ..., "coarse_mesh": ...,
           "detail_state": ..., "seed": 42, "steps": 30, "coarse_steps": 50,
           "guidance_scale": 3.0, "max_faces": 0}

``coarse_mesh`` (detail stage only): when the ``coarse_state`` sidecar does
not exist yet, it is built from this GLB's geometry first, so Run detail
works on any mesh in the scene (UniForge output, an edited copy, a
duplicate) instead of only on a Kandinsky3D coarse run's output.
  stdout: {"type": "ready"}
          {"type": "log", "msg": ..., "level": "info"|"ok"|"warn"|"error"}
          {"type": "done", "output": "...", "seed": 42, "stats": {...},
           "sidecar": "..."}                  # sidecar on staged commands
          {"type": "error", "msg": "..."}

Kandinsky3D is single-image: pass an RGBA cutout (the UI's Remove BG
output); an RGB image without alpha is rejected here rather than silently
generating a box around the background.

Memory: ``pinned_cpu_offload`` is ON by default (stage-wise CPU offload,
roughly halves the VRAM peak at a small speed cost). ``--no-low-vram`` runs
everything resident, which needs ~30 GB of free VRAM.
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent    # PS6_UI
ROOT = APP_DIR.parent                               # repo root
sys.path.insert(0, str(ROOT))                       # tools/
sys.path.insert(0, str(APP_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_paths import (
    find_dino_vith_dir,
    find_kandinsky_geo_dir,
    find_model_dir,
    hf_cache_dir,
    missing_kandinsky_assets,
)

MODEL_DIR = find_model_dir()
HF_CACHE = hf_cache_dir()
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE))
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

_real_stdout = sys.stdout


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


def _load_image(cmd: dict):
    from PIL import Image

    image_path = Path(cmd["image"])
    if not image_path.is_file():
        raise FileNotFoundError(f"input image not found: {image_path}")
    with Image.open(image_path) as source:
        if source.mode not in ("RGBA", "LA") and "transparency" not in source.info:
            raise ValueError(
                f"{image_path.name} has no alpha channel; Kandinsky3D needs "
                "an RGBA cutout. Press Remove BG first, then Generate.")
        image = source.convert("RGBA")
    return _square_crop(image)


def _square_crop(image):
    """Tight-crop to the alpha bounding box, then pad to a centered square.

    Kandinsky3DImageProcessor.prepare_canvas squashes its input to a
    1024x1024 canvas with no letterboxing, so a non-square cutout would be
    encoded distorted (a tall image comes out stretched horizontally).
    Feeding it a square RGBA image makes that squash a no-op; the
    processor's recenter step then scales the object itself. In-memory
    only - the input file is left untouched.
    """
    from PIL import Image

    bbox = image.getchannel("A").getbbox()
    if bbox is None:
        raise ValueError(
            "the cutout's alpha mask is empty; Remove BG produced nothing "
            "to generate from")
    cropped = image.crop(bbox)
    side = max(cropped.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(cropped, ((side - cropped.width) // 2,
                           (side - cropped.height) // 2))
    return canvas


def _step_callback(stage):
    """Progress callback for both calling conventions.

    ``pipeline.__call__``'s ``callback_on_step_end`` passes
    ``(pipe, i, timestep, payload_dict)``; ``_denoise``'s callback passes
    ``(pipe, i, latents)``. Accept either.
    """
    def cb(_pipe, step_index, _third=None, payload=None):
        active = stage
        if isinstance(_third, dict):
            active = _third.get("stage", stage)
        elif isinstance(payload, dict):
            active = payload.get("stage", stage)
        emit({"type": "log", "msg": f"Kandinsky3D {active} diffusion: "
                                    f"step {step_index + 1}"})
        return None
    return cb


def _apply_max_faces(pipeline, cmd: dict):
    max_faces = int(cmd.get("max_faces") or 0)
    if max_faces > 0:
        pipeline.postprocess["n_faces"] = max_faces
    return max_faces


def _mesh_stats(mesh) -> tuple[int, int]:
    faces_array = getattr(mesh, "faces", None)
    vertices_array = getattr(mesh, "vertices", None)
    return (len(faces_array) if faces_array is not None else 0,
            len(vertices_array) if vertices_array is not None else 0)


_ROT_A = None
_ROT_B = None


def _rotation_matrices():
    global _ROT_A, _ROT_B
    import torch
    if _ROT_A is None:
        _ROT_A = torch.tensor([[1, 0, 0], [0, 0, 1], [0, -1, 0]],
                              dtype=torch.float32)
        _ROT_B = torch.tensor([[0, 0, -1], [0, 1, 0], [1, 0, 0]],
                              dtype=torch.float32)
    return _ROT_A, _ROT_B


def _forward_rotate(vertices):
    """Coarse frame -> display frame (kandinsky3d's rotate_vertices)."""
    rot_a, rot_b = _rotation_matrices()
    return vertices @ rot_a.T @ rot_b.T


def _unrotate_vertices(vertices):
    """Display frame -> coarse frame (the exact inverse of rotate_vertices).

    Scene GLBs store meshes in the display frame (rotate_vertices is applied
    at export), while the coarse-state sidecar keeps the pre-rotation frame
    the detail stage expects.  displayed = raw @ A.T @ B.T, so
    raw = displayed @ B @ A.
    """
    rot_a, rot_b = _rotation_matrices()
    return vertices @ rot_b @ rot_a


def _coarse_state_matches_mesh(coarse_state: Path, mesh_path: Path) -> bool:
    """True when the sidecar's geometry still matches the scene mesh.

    Compares display-frame bounding boxes (vertex order independent,
    float16 tolerant): a sidecar inherited from a different run, or one
    built from an older copy of this mesh, no longer lines up with the
    GLB it is supposed to describe and must be rebuilt."""
    import numpy as np
    import torch
    import trimesh

    try:
        data = np.load(str(coarse_state))
        if "vertices" not in data.files:
            return False
        display = _forward_rotate(
            torch.from_numpy(data["vertices"].astype(np.float32))).numpy()
        scene = trimesh.load(str(mesh_path), force="scene", process=False)
        mesh = scene.dump(concatenate=True)
        glb_vertices = np.asarray(mesh.vertices, dtype=np.float64)
        side_bounds = np.stack([display.min(axis=0), display.max(axis=0)])
        glb_bounds = np.stack([glb_vertices.min(axis=0),
                               glb_vertices.max(axis=0)])
        longest = float(np.ptp(glb_bounds, axis=0).max())
        if not np.isfinite(longest) or longest <= 0:
            return False
        size_shift = abs(float(np.ptp(side_bounds, axis=0).max()) - longest)
        if size_shift / longest > 0.02:
            return False
        center_shift = float(np.linalg.norm(
            side_bounds.mean(axis=0) - glb_bounds.mean(axis=0)))
        return center_shift / longest <= 0.02
    except Exception:  # noqa: BLE001 - unreadable sidecar/mesh -> rebuild
        return False


def _match_bounds(mesh, src_bounds):
    """Uniformly scale/translate *mesh* so its bbox matches the source's.

    The detail/extract decode works in Kandinsky3D's canonical frame, which
    only matches the source mesh's size when that source was itself a
    Kandinsky3D coarse output.  For anything else (a UniForge result, an
    edited copy) the canonical output is the wrong scale; this restores the
    source's longest side and center.  Returns the applied factor."""
    import numpy as np

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    longest = float(np.ptp(bounds, axis=0).max())
    src = np.asarray(src_bounds, dtype=np.float64)
    src_longest = float(np.ptp(src, axis=0).max())
    if not np.isfinite(longest) or longest <= 0 \
            or not np.isfinite(src_longest) or src_longest <= 0:
        return None
    factor = src_longest / longest
    center = bounds.mean(axis=0)
    src_center = src.mean(axis=0)
    mesh.apply_scale(factor)
    mesh.apply_translation(src_center - factor * center)
    return factor


def _build_coarse_state(mesh_path: Path, sidecar_path: Path, seed: int):
    """Write a coarse-state sidecar from any viewable GLB's geometry.

    The sidecar the coarse stage writes holds just vertices/faces, and
    ``coarse_mesh_to_anchors`` re-normalizes whatever it receives (surface
    RMS fit), so the detail stage can consume ANY mesh - a UniForge result,
    an edited copy, a duplicate - not only Kandinsky3D's own coarse output.
    Returns (face count, vertex count) for logging."""
    import numpy as np
    import torch

    import trimesh

    scene = trimesh.load(str(mesh_path), force="scene", process=False)
    try:
        mesh = scene.dump(concatenate=True)
    except Exception as ex:  # noqa: BLE001 - single-mesh edge cases
        raise ValueError(f"could not read geometry from {mesh_path.name}: "
                         f"{ex}") from ex
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(vertices) <= 1 or len(faces) <= 3:
        raise ValueError(f"{mesh_path.name} carries no usable triangle "
                         "geometry for the detail stage")
    # Display-frame bounding box of the source, kept in the sidecar so the
    # detail preview and the later 2048 extract can be scaled back to the
    # source's size/location (the decode itself is in the canonical frame).
    src_bounds = np.stack([vertices.min(axis=0),
                           vertices.max(axis=0)]).astype(np.float32)
    verts = _unrotate_vertices(torch.from_numpy(vertices))
    np.savez_compressed(
        str(sidecar_path),
        vertices=verts.detach().cpu().numpy().astype(np.float16),
        faces=faces.astype(np.int32),
        src_bounds=src_bounds,
        anchor_seed=np.int64(seed),
        seed=np.int64(seed),
    )
    return len(faces), len(vertices)


def _run_coarse(pipeline, cmd: dict) -> None:
    """Stage 1: coarse diffusion + coarse VAE -> viewable 512 mesh + npz."""
    import numpy as np
    import torch

    image = _load_image(cmd)
    output_path = Path(cmd["output"])
    seed = _resolve_seed(cmd)
    coarse_steps = int(cmd.get("coarse_steps") or 0)
    guidance = float(cmd.get("guidance_scale") or 0.0)
    anchor_seed = int(cmd.get("anchor_seed", seed))

    kwargs = {}
    if coarse_steps > 0:
        kwargs["coarse_num_inference_steps"] = coarse_steps
    if guidance > 0.0:
        kwargs["coarse_guidance_scale"] = guidance

    exec_device = pipeline._execution_device
    coarse_gen = torch.Generator(device=exec_device).manual_seed(seed)
    voxgen = torch.Generator(device=exec_device).manual_seed(anchor_seed)

    emit({"type": "log", "msg": (
        f"Kandinsky3D stage 1 (coarse 512): seed={seed}, steps="
        f"{coarse_steps if coarse_steps > 0 else 'checkpoint default'}, "
        f"guidance={guidance if guidance > 0.0 else 'checkpoint default'}")})
    canvas = pipeline.prepare_image(image, remove_background=False)
    with pipeline._stage(pipeline.image_encoder):
        coarse_condition = pipeline.encode_image(
            canvas, pipeline.coarse_transformer)
    coarse_latents = pipeline._denoise(
        pipeline.coarse_transformer, pipeline.coarse_scheduler,
        coarse_condition, None,
        kwargs.get("coarse_num_inference_steps"),
        kwargs.get("coarse_guidance_scale"), None, coarse_gen,
        _step_callback("coarse"))
    vertices, faces = pipeline.decode_coarse(coarse_latents)

    anchors = pipeline.prepare_detail_points(vertices, faces,
                                             generator=voxgen)
    sidecar_path = output_path.with_name(output_path.stem
                                         + ".coarse_state.npz")
    np.savez_compressed(
        str(sidecar_path),
        vertices=vertices.detach().cpu().numpy().astype(np.float16),
        faces=faces.detach().cpu().numpy().astype(np.int32),
        anchor_seed=np.int64(anchor_seed),
        seed=np.int64(seed),
    )
    mesh = anchors.coarse_mesh
    faces_count, vertices_count = _mesh_stats(mesh)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="glb")
    emit({"type": "log", "msg": (
        f"Stage 1 finished: {faces_count:,} faces, {vertices_count:,} "
        "vertices (coarse 512 preview)."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "log", "msg": f"Saved state {sidecar_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": seed,
          "sidecar": str(sidecar_path),
          "stats": {"faces": faces_count, "vertices": vertices_count,
                    "stage": "coarse"}})


def _run_detail(pipeline, cmd: dict) -> None:
    """Stage 2: detail DiT -> latents sidecar + viewable raw 1024 decode."""
    import numpy as np
    import torch

    from kandinsky3d.mesh_processor import rotate_vertices

    image = _load_image(cmd)
    coarse_state = Path(cmd["coarse_state"])
    output_path = Path(cmd["output"])
    seed = _resolve_seed(cmd)
    steps = int(cmd.get("steps") or 0)
    guidance = float(cmd.get("guidance_scale") or 0.0)

    coarse_mesh = cmd.get("coarse_mesh")
    if not coarse_state.is_file() and coarse_mesh:
        mesh_path = Path(coarse_mesh)
        if not mesh_path.is_file():
            raise FileNotFoundError(
                f"mesh to build the coarse state from not found: "
                f"{mesh_path}")
        emit({"type": "log", "msg": (
            f"No .coarse_state.npz next to {mesh_path.name}; building one "
            "from the mesh's geometry ...")})
        face_count, vertex_count = _build_coarse_state(
            mesh_path, coarse_state, seed)
        emit({"type": "log", "msg": (
            f"Built coarse state from {mesh_path.name}: {face_count:,} "
            f"faces, {vertex_count:,} vertices."), "level": "ok"})
    if not coarse_state.is_file():
        raise FileNotFoundError(
            f"coarse state sidecar not found: {coarse_state}; run the "
            "coarse stage first (Generate writes it next to the 512 mesh).")
    if coarse_mesh and not _coarse_state_matches_mesh(coarse_state,
                                                      Path(coarse_mesh)):
        emit({"type": "log", "msg": (
            f"The existing coarse state does not match {Path(coarse_mesh).name}"
            " (edited since it was built, or written before scale-back"
            " existed); rebuilding it from the mesh ...")})
        face_count, vertex_count = _build_coarse_state(
            Path(coarse_mesh), coarse_state, seed)
        emit({"type": "log", "msg": (
            f"Rebuilt coarse state from {Path(coarse_mesh).name}: "
            f"{face_count:,} faces, {vertex_count:,} vertices."),
            "level": "ok"})
    data = np.load(str(coarse_state))
    vertices = torch.from_numpy(data["vertices"].astype(np.float32)).to(
        pipeline._execution_device)
    faces = torch.from_numpy(data["faces"].astype(np.int64)).to(
        pipeline._execution_device)
    anchor_seed = int(data["anchor_seed"])
    # Set only when the sidecar was built from a scene mesh; None keeps a
    # native coarse->detail chain at its (already matching) canonical scale.
    src_bounds = (data["src_bounds"].astype(np.float64)
                  if "src_bounds" in data.files else None)

    kwargs = {}
    if steps > 0:
        kwargs["num_inference_steps"] = steps
    if guidance > 0.0:
        kwargs["guidance_scale"] = guidance

    emit({"type": "log", "msg": (
        f"Kandinsky3D stage 2 (detail 1024): seed={seed}, steps="
        f"{steps if steps > 0 else 'checkpoint default'}, guidance="
        f"{guidance if guidance > 0.0 else 'checkpoint default'}")})
    exec_device = pipeline._execution_device
    generator = torch.Generator(device=exec_device).manual_seed(seed)
    voxgen = torch.Generator(device=exec_device).manual_seed(anchor_seed)

    canvas = pipeline.prepare_image(image, remove_background=False)
    with pipeline._stage(pipeline.image_encoder):
        condition = pipeline.encode_image(canvas, pipeline.transformer)
    anchors = pipeline.prepare_detail_points(vertices, faces,
                                             generator=voxgen)
    latents = pipeline.sample_detail(
        condition, anchors.key_pcd, generator=generator,
        callback=_step_callback("detail"), **kwargs)

    sidecar_path = output_path.with_name(output_path.stem
                                         + ".detail_state.pt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    detail_payload = {
        "latents": latents.detach().cpu(),
        "key_pcd": anchors.key_pcd.detach().cpu(),
        "seed": seed,
        "anchor_seed": anchor_seed,
    }
    if src_bounds is not None:
        # Plain lists survive torch.load(weights_only=True); numpy arrays
        # would need an allowlisted global (and break stage 3).
        detail_payload["src_bounds"] = src_bounds.tolist()
    torch.save(detail_payload, str(sidecar_path))

    emit({"type": "log", "msg": "Decoding the raw (unrepaired) 1024 "
                                "preview ..."})
    preview_vertices, preview_faces = pipeline._decode_detail_vae(
        latents, anchors.key_pcd)
    preview = trimesh_from_arrays(
        rotate_vertices(preview_vertices.float()),
        preview_faces)
    faces_count, vertices_count = _mesh_stats(preview)

    # Optional decimation of the preview only: the latents sidecar keeps
    # full fidelity, so Extract final always decodes the raw surface.
    raw = cmd.get("dec_faces")
    dec_target = 2_000_000 if raw is None else int(raw)
    if dec_target >= 0 and faces_count > dec_target:
        preview = _decimate_preview(preview, dec_target, vertices_count,
                                    faces_count)
        faces_count, vertices_count = _mesh_stats(preview)
    if src_bounds is not None:
        factor = _match_bounds(preview, src_bounds)
        if factor is not None:
            emit({"type": "log", "msg": (
                f"Scale-back: 1024 preview matched to the source mesh's "
                f"size/location (x{factor:.6g})."), "level": "ok"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.export(str(output_path), file_type="glb")
    emit({"type": "log", "msg": (
        f"Stage 2 finished: {faces_count:,} faces, {vertices_count:,} "
        "vertices (raw 1024 preview, not repaired)."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "log", "msg": f"Saved state {sidecar_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": seed,
          "sidecar": str(sidecar_path),
          "stats": {"faces": faces_count, "vertices": vertices_count,
                    "stage": "detail"}})


def _run_extract(pipeline, cmd: dict) -> None:
    """Stage 3: saved detail latents -> final repair/simplify -> GLB."""
    import torch

    detail_state = Path(cmd["detail_state"])
    output_path = Path(cmd["output"])
    max_faces = _apply_max_faces(pipeline, cmd)

    if not detail_state.is_file():
        raise FileNotFoundError(
            f"detail state sidecar not found: {detail_state}; run the "
            "detail stage first (Run detail writes it next to the 1024 "
            "preview).")
    try:
        state = torch.load(str(detail_state), map_location="cpu",
                           weights_only=True)
    except Exception:
        # Sidecars written before the scale-back fix carry src_bounds as a
        # numpy array, which the weights_only allowlist rejects; the file
        # is this worker's own output, so loading it trusted is safe.
        state = torch.load(str(detail_state), map_location="cpu",
                           weights_only=False)
    latents = state["latents"].to(pipeline._execution_device)
    key_pcd = state["key_pcd"].to(pipeline._execution_device)
    seed = state.get("seed")
    src_bounds = state.get("src_bounds")

    max_note = f", max {max_faces:,} faces" if max_faces > 0 else ""
    emit({"type": "log", "msg": (
        f"Kandinsky3D stage 3 (extract 2048): final VAE decode + "
        f"2048^3 surface query{max_note} ...")})
    mesh = pipeline.decode_mesh(latents, key_pcd)
    faces_count, vertices_count = _mesh_stats(mesh)
    if src_bounds is not None:
        factor = _match_bounds(mesh, src_bounds)
        if factor is not None:
            emit({"type": "log", "msg": (
                f"Scale-back: 2048 final matched to the source mesh's "
                f"size/location (x{factor:.6g})."), "level": "ok"})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="glb")
    emit({"type": "log", "msg": (
        f"Extract finished: {faces_count:,} faces, {vertices_count:,} "
        "vertices."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": seed,
          "stats": {"faces": faces_count, "vertices": vertices_count,
                    "stage": "extract"}})


def _decimate_preview(preview, target: int, vertices_before: int,
                      faces_before: int):
    """Quadric-decimate the preview mesh, mirroring the UI's Decimate tool.

    Backend order matches tools/decimate/api.py: tkdecimate (the compiled
    out-of-core worker), fast-simplification, then a pyfqmr fallback so the
    stage still works in venvs without the tool's usual dependencies.
    """
    import numpy as np

    def log(msg, level="info"):
        emit({"type": "log", "msg": msg, "level": level})

    try:
        from tools.decimate.api import decimate_arrays

        result = decimate_arrays(np.asarray(preview.vertices),
                                 np.asarray(preview.faces),
                                 target_tris=target, log=log)
        log(f"1024 dec: {faces_before:,} -> "
            f"{result.get('face_count', 0):,} triangles "
            f"({result.get('backend', '?')}).", "ok")
        return trimesh_from_arrays(
            np.asarray(result["vertices"]), np.asarray(result["faces"]))
    except Exception as ex:  # noqa: BLE001 - fall back to pyfqmr
        log(f"tools.decimate unavailable ({ex}); using pyfqmr.", "warn")

    import pyfqmr

    started = time.time()
    simplifier = pyfqmr.Simplify()
    simplifier.process(
        np.asarray(preview.vertices, dtype=np.float32),
        np.asarray(preview.faces, dtype=np.int32),
        target_count=int(target),
        preserve_border=True,
    )
    out_v, out_f, _ = simplifier.get_mesh()
    log(f"1024 dec: {faces_before:,} -> {len(out_f):,} triangles (pyfqmr) "
        f"in {time.time() - started:.1f}s.", "ok")
    return trimesh_from_arrays(np.asarray(out_v, dtype=np.float32),
                               np.asarray(out_f, dtype=np.int64))


def trimesh_from_arrays(vertices, faces):
    import numpy as np
    import trimesh

    if hasattr(vertices, "detach"):
        vertices = vertices.detach().cpu().numpy()
    if hasattr(faces, "detach"):
        faces = faces.detach().cpu().numpy()
    return trimesh.Trimesh(
        np.asarray(vertices),
        np.asarray(faces).astype(np.int64),
        process=False, validate=False)


def _run_generate(pipeline, cmd: dict) -> None:
    """Full pipeline in one call (checkpoint defaults honored for 0s)."""
    from PIL import Image  # noqa: F401 - keeps the alpha check message consistent

    image_path = Path(cmd["image"])
    output_path = Path(cmd["output"])
    seed = _resolve_seed(cmd)
    steps = int(cmd.get("steps") or 0)
    coarse_steps = int(cmd.get("coarse_steps") or 0)
    guidance = float(cmd.get("guidance_scale") or 0.0)
    max_faces = _apply_max_faces(pipeline, cmd)

    with Image.open(image_path) as source:
        if source.mode not in ("RGBA", "LA") and "transparency" not in source.info:
            raise ValueError(
                f"{image_path.name} has no alpha channel; Kandinsky3D needs "
                "an RGBA cutout. Press Remove BG first, then Generate.")
        image = source.convert("RGBA")

    kwargs = {}
    if steps > 0:
        kwargs["num_inference_steps"] = steps
    if coarse_steps > 0:
        kwargs["coarse_num_inference_steps"] = coarse_steps
    if guidance > 0.0:
        kwargs["guidance_scale"] = guidance

    max_faces_note = f", max {max_faces:,} faces" if max_faces > 0 else ""
    emit({"type": "log", "msg": (
        f"Kandinsky3D settings: seed={seed}{max_faces_note}, "
        f"steps={steps if steps > 0 else 'checkpoint default'} "
        f"(coarse {coarse_steps if coarse_steps > 0 else 'default'})")})
    emit({"type": "log", "msg": (
        f"Generating geometry from {image_path.name} (single-image "
        "conditioning) ...")})

    result = pipeline(image, seed=seed,
                      callback_on_step_end=_step_callback("detail"),
                      return_dict=True, **kwargs)
    mesh = result.meshes[0]
    faces_count, vertices_count = _mesh_stats(mesh)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(output_path), file_type="glb")
    emit({"type": "log", "msg": (
        f"Kandinsky3D finished: {faces_count:,} faces, {vertices_count:,} "
        "vertices."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": seed,
          "stats": {"faces": faces_count, "vertices": vertices_count}})


def _run_repair(pipeline, cmd: dict, postprocess: dict | None = None) -> None:
    """CUDA cleanup of ANY selected GLB - no diffusion models involved.

    Runs the exact postprocessing the extract stage applies to its VAE
    decode (separated-component filter, hole filling, QEM simplify, ray
    orientation) directly on the mesh's vertices/faces.  Pure mesh-space
    ops: scale and position are preserved, so no scale-back is needed and
    no sidecars are written."""
    import numpy as np
    import torch
    import trimesh

    mesh_path = Path(cmd["mesh"])
    if not mesh_path.is_file():
        raise FileNotFoundError(f"mesh to clean up not found: {mesh_path}")
    output_path = Path(cmd["output"])
    postprocess = dict(postprocess or {})
    max_faces = int(cmd.get("max_faces") or 0)
    if max_faces > 0:
        postprocess["n_faces"] = max_faces
    target = int(postprocess.get("n_faces") or 600_000)

    scene = trimesh.load(str(mesh_path), force="scene", process=False)
    mesh = scene.dump(concatenate=True)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(vertices) <= 4 or len(faces) <= 3:
        raise ValueError(
            f"{mesh_path.name} carries no usable triangle geometry")
    emit({"type": "log", "msg": (
        f"Kandinsky3D cleanup: {mesh_path.name} ({len(faces):,} faces in), "
        f"hole fill + orientation + simplify toward {target:,} faces ...")})

    from kandinsky3d.mesh_processor import cleanup_mesh
    from kandinsky3d.ops.repair_ops import postprocess_mesh_cuda

    device = torch.device("cuda")
    result_vertices, result_faces = postprocess_mesh_cuda(
        torch.from_numpy(vertices).to(device),
        torch.from_numpy(faces).to(device),
        **postprocess)
    verts_np = result_vertices.detach().cpu().numpy()
    faces_np = result_faces.detach().cpu().numpy().astype(np.int64)
    del result_vertices, result_faces
    torch.cuda.empty_cache()
    verts_np, faces_np = cleanup_mesh(verts_np, faces_np)
    result = trimesh.Trimesh(verts_np, faces_np, process=False,
                             validate=False)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.export(str(output_path), file_type="glb")
    faces_count, vertices_count = _mesh_stats(result)
    emit({"type": "log", "msg": (
        f"Cleanup finished: {faces_count:,} faces, {vertices_count:,} "
        "vertices."), "level": "ok"})
    emit({"type": "log", "msg": f"Saved {output_path}", "level": "ok"})
    emit({"type": "done", "output": str(output_path), "seed": None,
          "stats": {"faces": faces_count, "vertices": vertices_count,
                    "stage": "repair"}})


_COMMANDS = {
    "coarse": _run_coarse,
    "detail": _run_detail,
    "extract": _run_extract,
    "generate": _run_generate,
}


def _read_command() -> dict | None:
    """First non-empty stdin line as JSON (the UI writes it immediately)."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            return json.loads(line)
        except json.JSONDecodeError:
            emit({"type": "error", "msg": f"Bad command: {line[:200]}"})
            return None
    return None


def _main_repair(cmd: dict) -> int:
    """Cleanup fast path: no model checks, no pipeline load, seconds not
    minutes."""
    import torch
    if not torch.cuda.is_available():
        emit({"type": "error",
              "msg": "Kandinsky3D cleanup requires an NVIDIA CUDA GPU."})
        return 1
    geo_dir = find_kandinsky_geo_dir(MODEL_DIR)
    postprocess = {}
    if geo_dir is not None:
        # Same cleanup policy the extract stage uses (checkpoint defaults).
        config_path = Path(geo_dir) / "postprocessing_config.json"
        try:
            postprocess = json.loads(
                config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            postprocess = {}
    if not isinstance(postprocess, dict):
        postprocess = {}
    emit({"type": "ready"})
    try:
        _run_repair(None, cmd, postprocess)
    except Exception as ex:
        message = f"Kandinsky3D cleanup failed: {ex}"
        if "out of memory" in str(ex).lower():
            message += " Close other GPU applications and try again."
        emit({"type": "error", "msg": message})
        return 1
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=None,
                        help="Root whose models/ tree holds Kandinsky3D-geo.")
    parser.add_argument("--low-vram", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="ON: stage-wise pinned CPU offload (~half VRAM).")
    args = parser.parse_args()

    # Heavy imports and all pipeline chatter go to stderr so they cannot
    # corrupt the JSON protocol on stdout.
    sys.stdout = sys.stderr

    cmd = _read_command()
    if cmd is None:
        return 0
    if cmd.get("cmd") == "repair":
        return _main_repair(cmd)

    model_hint = Path(args.model_dir) if args.model_dir else MODEL_DIR
    geo_dir = find_kandinsky_geo_dir(model_hint)
    dino_dir = find_dino_vith_dir(model_hint)
    missing = missing_kandinsky_assets(model_hint)
    if geo_dir is None or dino_dir is None or missing:
        emit({"type": "error", "msg": (
            "Kandinsky3D models are not ready. Missing: "
            + "; ".join(missing))})
        return 1

    try:
        import torch
        from kandinsky3d import Kandinsky3DGeometryPipeline
    except Exception as ex:
        emit({"type": "error", "msg": f"Kandinsky3D import failed: {ex}"})
        return 1

    if not torch.cuda.is_available():
        emit({"type": "error", "msg": "Kandinsky3D requires an NVIDIA CUDA GPU."})
        return 1

    props = torch.cuda.get_device_properties(0)
    total_gb = props.total_memory / (1024 ** 3)
    emit({"type": "log", "msg": (
        f"Kandinsky3D GPU: {props.name} ({total_gb:.1f} GB), "
        f"compute capability {props.major}.{props.minor}.")})

    mode = ("pinned stage CPU offload" if args.low_vram
            else "full GPU residency")
    emit({"type": "log", "msg": f"Loading Kandinsky3D-geo from {geo_dir} "
                                f"({mode}) ..."})
    try:
        # A local DINOv3 snapshot must not carry the Hub revision pin.
        pipeline = Kandinsky3DGeometryPipeline.from_pretrained(
            str(geo_dir),
            torch_dtype=torch.float16,
            dino_model_id=str(dino_dir),
            dino_revision=None,
            local_files_only=True,
            pinned_cpu_offload=bool(args.low_vram),
        )
        if not args.low_vram:
            pipeline.to("cuda")
    except Exception as ex:
        emit({"type": "error", "msg": f"Kandinsky3D model load failed: {ex}"})
        return 1

    emit({"type": "log", "msg": "Kandinsky3D geometry pipeline ready.",
          "level": "ok"})
    emit({"type": "ready"})

    handler = _COMMANDS.get(cmd.get("cmd"))
    if handler is None:
        emit({"type": "error",
              "msg": f"Unknown command: {cmd.get('cmd')!r}"})
        return 1
    try:
        handler(pipeline, cmd)
    except Exception as ex:
        message = f"Kandinsky3D {cmd.get('cmd')} stage failed: {ex}"
        if "out of memory" in str(ex).lower():
            message += (" Close other GPU applications or enable Low "
                        "VRAM (pinned CPU offload).")
        emit({"type": "error", "msg": message})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
