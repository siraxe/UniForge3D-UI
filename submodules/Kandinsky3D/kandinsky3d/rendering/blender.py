"""Subprocess bridge to Blender's bundled Python and EXR render passes."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Optional

import Imath
import numpy as np
import OpenEXR
import trimesh


def _read_exr_channels(path: Path, channels: tuple[str, ...], pixel_type):
    """Read raw EXR channel data without converting it through Blender images."""
    source = OpenEXR.InputFile(str(path))
    header = source.header()
    window = header["displayWindow"]
    shape = (window.max.y - window.min.y + 1, window.max.x - window.min.x + 1)
    available = header.get("channels", {})
    missing = [channel for channel in channels if channel not in available]
    if missing:
        raise RuntimeError(f"EXR {path} is missing channels {missing}; has {list(available)}")
    dtype = np.float16 if pixel_type == Imath.PixelType.HALF else np.float32
    return np.stack([
        np.frombuffer(source.channel(channel, Imath.PixelType(pixel_type)), dtype=dtype)
        .reshape(shape).astype(np.float32)
        for channel in channels
    ], axis=-1)


def resolve_blender(executable: Optional[str] = None) -> str:
    repo_root = Path(__file__).resolve().parents[2]
    if os.name == "nt":
        bundled_blender = repo_root / ".local/blender/blender-4.1.1-windows-x64/blender.exe"
        download_command = "powershell -NoProfile -ExecutionPolicy Bypass -File scripts/download_blender.ps1"
    else:
        bundled_blender = repo_root / ".local/blender/blender-4.1.1-linux-x64/blender"
        download_command = "bash scripts/download_blender.sh"
    candidates = (
        executable,
        os.environ.get("BLENDER_PATH"),
        shutil.which("blender"),
        str(bundled_blender),
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file() and os.access(candidate, os.X_OK):
            return str(Path(candidate).resolve())
    raise FileNotFoundError(
        "Blender executable not found. Set BLENDER_PATH, put Blender on PATH, "
        f"download Blender 4.1.1 into this checkout with `{download_command}`, "
        "or pass --blender PATH. Installed packages do not include Blender."
    )


def render_six_view(mesh: trimesh.Trimesh, output_dir: str | Path, *,
                    blender_path: Optional[str] = None, resolution: int = 512,
                    timeout_seconds: float = 600.0) -> tuple[list[dict], list[np.ndarray], list[np.ndarray]]:
    """Return six bundles, normal maps, and position maps in trained view order."""
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"mesh must be trimesh.Trimesh, got {type(mesh).__name__}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    executable = resolve_blender(blender_path)
    script = Path(__file__).with_name("blender_six_view.py")
    with tempfile.TemporaryDirectory(prefix="kandinsky3d-render-", dir=output_dir) as temporary:
        temporary = Path(temporary)
        mesh_path = temporary / "conditioning.glb"
        render_dir = temporary / "renders"
        render_dir.mkdir()
        render_mesh = mesh.copy()
        if render_mesh.visual.uv is None:
            raise ValueError("mesh must be UV-unwrapped before rendering")
        if getattr(render_mesh.visual, "material", None) is None:
            render_mesh.visual = trimesh.visual.texture.TextureVisuals(
                uv=np.asarray(render_mesh.visual.uv),
                # Give the conditioning GLB a valid, neutral texture material.
                image=np.full((16, 16), 255, np.uint8),
            )
        render_mesh.export(mesh_path, file_type="glb")
        command = [executable, "--background", "--python", str(script), "--",
                   str(mesh_path), str(render_dir), str(int(resolution))]
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=timeout_seconds)
        except subprocess.TimeoutExpired as exc:
            raise TimeoutError(f"Blender six-view render exceeded {timeout_seconds:g}s") from exc
        if result.returncode:
            diagnostic = (result.stderr or result.stdout or "no Blender diagnostics").strip()[-4000:]
            raise RuntimeError(f"Blender render failed ({result.returncode}): {diagnostic}")
        rendered, normal_maps, position_maps = [], [], []
        for index in range(6):
            path = render_dir / f"view_{index:03d}.npz"
            if not path.is_file():
                raise RuntimeError(f"Blender did not write the pass bundle for view {index}")
            with np.load(path, allow_pickle=False) as bundle:
                world_to_camera = np.asarray(bundle["world_to_camera"], np.float32)
                position_exr = next(render_dir.glob(f"view_{index:03d}_position_*.exr"))
                normal_exr = next(render_dir.glob(f"view_{index:03d}_normal_*.exr"))
                depth_exr = next(render_dir.glob(f"view_{index:03d}_depth_*.exr"))
                # Read EXR channels directly to preserve their stored precision.
                position = _read_exr_channels(
                    position_exr, ("X", "Y", "Z"), Imath.PixelType.HALF
                )
                normal = _read_exr_channels(
                    normal_exr, ("R", "G", "B"), Imath.PixelType.HALF
                )
                # Normalize at the stored half precision, then widen for torch
                # processing so the EXR quantization is preserved.
                normal = normal.astype(np.float16)
                normal /= np.sqrt(np.sum(normal ** 2, axis=-1, keepdims=True)) + np.float16(1e-6)
                normal = normal.astype(np.float32)
                depth_header = OpenEXR.InputFile(str(depth_exr)).header()
                depth_channel = "V" if "V" in depth_header["channels"] else "R"
                raw_depth = _read_exr_channels(
                    depth_exr, (depth_channel,), Imath.PixelType.FLOAT
                )[..., 0]
                camera_radius = float(np.linalg.norm(world_to_camera[:, 3]))
                depth_min, depth_max = camera_radius - np.sqrt(3.0), camera_radius + np.sqrt(3.0)
                depth = np.clip(raw_depth, depth_min, depth_max)
                depth_span = float(depth.max() - depth.min())
                depth = np.zeros_like(depth) if depth_span <= 1e-8 else 1.0 - (depth - depth.min()) / depth_span
                rendered.append({"position": position,
                                 "depth": depth.astype(np.float32),
                                 "cosine": np.asarray(bundle["cosine"], np.float32),
                                 "world_to_camera": world_to_camera})
                normal_maps.append(normal)
                position_maps.append(position)
                position_exr.unlink()
                normal_exr.unlink()
                depth_exr.unlink()
        return rendered, normal_maps, position_maps
