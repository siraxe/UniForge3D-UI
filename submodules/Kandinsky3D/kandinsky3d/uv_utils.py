"""Production UV preparation with explicit validation and a safe fallback.

The texturing evaluator needs one UV representation from Blender conditioning
through texture export.  This module deliberately operates on a single
``trimesh.Trimesh`` object and does not attempt to reuse arbitrary incoming
UVs in the production hot path.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import trimesh


class UVPreparationError(RuntimeError):
    """Raised when neither the requested unwrap nor its fallback is usable."""


@dataclass(frozen=True)
class UVValidation:
    valid: bool
    reason: str | None
    metrics: dict[str, Any]


def _surface_area(mesh: trimesh.Trimesh) -> float:
    triangles = np.asarray(mesh.vertices, np.float64)[np.asarray(mesh.faces, np.int64)]
    return float(np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                         triangles[:, 2] - triangles[:, 0]), axis=1).sum() * .5)


def _canonical_triangles(mesh: trimesh.Trimesh) -> np.ndarray:
    """Return triangle coordinates independent of vertex and face indexing."""
    triangles = np.asarray(mesh.vertices, np.float64)[np.asarray(mesh.faces, np.int64)]
    vertex_order = np.lexsort(
        (triangles[:, :, 2], triangles[:, :, 1], triangles[:, :, 0]), axis=1)
    triangles = np.take_along_axis(triangles, vertex_order[:, :, None], axis=1)
    flattened = triangles.reshape(len(triangles), 9)
    face_order = np.lexsort(tuple(flattened[:, column]
                                  for column in reversed(range(flattened.shape[1]))))
    return flattened[face_order]


def validate_uv_atlas(mesh: trimesh.Trimesh, resolution: int) -> UVValidation:
    """Validate atlas topology and rasterizable UV coverage at ``resolution``.

    This detects the catastrophic collapsed atlas observed in SBS sample 288
    without imposing an island-width criterion: narrow *individual* charts are
    legitimate, but a whole atlas that cannot cover a texel is not.
    """
    metrics: dict[str, Any] = {"resolution": int(resolution)}
    vertices = np.asarray(getattr(mesh, "vertices", ()), np.float64)
    faces = np.asarray(getattr(mesh, "faces", ()), np.int64)
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    if uv is None:
        return UVValidation(False, "missing_uv_coordinates", metrics)
    uv = np.asarray(uv, np.float64)
    if uv.ndim != 2 or uv.shape != (len(vertices), 2):
        metrics["uv_shape"] = list(uv.shape)
        metrics["vertex_count"] = int(len(vertices))
        return UVValidation(False, "uv_vertex_count_mismatch", metrics)
    if not len(faces) or faces.ndim != 2 or faces.shape[1] != 3:
        return UVValidation(False, "missing_or_nontriangular_faces", metrics)
    if not np.isfinite(uv).all():
        return UVValidation(False, "nonfinite_uv_coordinates", metrics)
    if uv.min(initial=0.0) < -1e-5 or uv.max(initial=1.0) > 1.0 + 1e-5:
        return UVValidation(False, "uv_coordinates_out_of_range", metrics)
    if faces.min(initial=0) < 0 or faces.max(initial=-1) >= len(vertices):
        return UVValidation(False, "face_indices_out_of_range", metrics)

    span = uv.max(axis=0) - uv.min(axis=0)
    tri_uv = uv[faces]
    doubled_area = np.abs(np.cross(tri_uv[:, 1] - tri_uv[:, 0], tri_uv[:, 2] - tri_uv[:, 0]))
    nondegenerate = doubled_area > 1e-12
    metrics.update({
        "uv_extent": span.tolist(),
        "face_count": int(len(faces)),
        "nondegenerate_uv_faces": int(nondegenerate.sum()),
        "degenerate_uv_faces": int((~nondegenerate).sum()),
        "uv_area_sum": float(doubled_area.sum() * .5),
    })
    if not nondegenerate.any():
        return UVValidation(False, "all_uv_triangles_degenerate", metrics)
    if np.any(span <= 0):
        return UVValidation(False, "collapsed_uv_axis", metrics)

    # Rasterization mirrors the texel-center policy closely enough for a
    # fail-fast eligibility check.  It is not an overlap validator.
    coverage = np.zeros((resolution, resolution), np.uint8)
    pixels = np.empty_like(tri_uv)
    pixels[..., 0] = tri_uv[..., 0] * resolution - .5
    pixels[..., 1] = (1. - tri_uv[..., 1]) * resolution - .5
    for triangle in pixels[nondegenerate]:
        if (triangle[:, 0].max() < -.5 or triangle[:, 0].min() > resolution - .5
                or triangle[:, 1].max() < -.5 or triangle[:, 1].min() > resolution - .5):
            continue
        poly = np.rint(triangle).astype(np.int32)
        cv2.fillConvexPoly(coverage, poly, 1)
    covered = int(coverage.sum())
    metrics["rasterized_surface_texels"] = covered
    metrics["rasterized_surface_fraction"] = covered / float(resolution * resolution)
    # A span smaller than a texel in either direction is not intrinsically
    # invalid, but it becomes catastrophic only when it produces no surface.
    if covered == 0:
        return UVValidation(False, "zero_rasterized_uv_surface_coverage", metrics)
    return UVValidation(True, None, metrics)


def validate_preserved_surface(source: trimesh.Trimesh, candidate: trimesh.Trimesh) -> dict[str, Any]:
    """Check surface preservation while permitting seam-induced duplication."""
    source_faces = len(source.faces)
    candidate_faces = len(candidate.faces)
    source_area = _surface_area(source)
    candidate_area = _surface_area(candidate)
    area_ratio = candidate_area / max(source_area, np.finfo(np.float64).eps)
    report = {
        "source_vertices": int(len(source.vertices)),
        "selected_vertices": int(len(candidate.vertices)),
        "source_faces": int(source_faces),
        "selected_faces": int(candidate_faces),
        "source_surface_area": source_area,
        "selected_surface_area": candidate_area,
        "surface_area_ratio": area_ratio,
    }
    if source_faces != candidate_faces:
        raise UVPreparationError(
            f"UV unwrap changed triangle count: {source_faces} -> {candidate_faces}")
    if not np.isfinite(area_ratio) or not np.isclose(area_ratio, 1.0, rtol=1e-4, atol=1e-8):
        raise UVPreparationError(
            f"UV unwrap changed represented surface area (ratio={area_ratio:.6g})")
    source_triangles = _canonical_triangles(source)
    candidate_triangles = _canonical_triangles(candidate)
    if not np.allclose(source_triangles, candidate_triangles, rtol=1e-6, atol=1e-7):
        maximum_delta = float(np.max(np.abs(source_triangles - candidate_triangles)))
        raise UVPreparationError(
            f"UV unwrap changed triangle geometry (maximum coordinate delta={maximum_delta:.6g})")
    report["triangle_geometry_equivalent"] = True
    return report


def _stop_process(process: subprocess.Popen, grace_seconds: float = 2.0) -> None:
    """Reap a worker, escalating to SIGKILL if native code ignores terminate."""
    if process.poll() is not None:
        process.wait()
        return
    process.terminate()
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _run_xatlas_isolated(mesh: trimesh.Trimesh, timeout_seconds: float,
                         work_dir: str | Path | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run blocking xatlas native code in a fresh, terminable interpreter."""
    if not np.isfinite(timeout_seconds) or timeout_seconds <= 0:
        raise ValueError(f"xatlas timeout must be positive, got {timeout_seconds!r}")
    parent = Path(work_dir) if work_dir is not None else Path.cwd()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="xatlas-", dir=parent) as temporary:
        temporary = Path(temporary)
        input_path = temporary / "input.npz"
        output_path = temporary / "output.npz"
        np.savez(input_path,
                 vertices=np.asarray(mesh.vertices, np.float64),
                 faces=np.asarray(mesh.faces, np.int64))
        worker = Path(__file__).with_name("uv_xatlas_worker.py")
        command = [sys.executable, str(worker), str(input_path), str(output_path)]
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        try:
            stdout, stderr = process.communicate(timeout=float(timeout_seconds))
        except subprocess.TimeoutExpired as exc:
            _stop_process(process)
            raise UVPreparationError(
                f"xatlas timed out after {float(timeout_seconds):g}s; worker terminated") from exc
        finally:
            if process.poll() is None:
                _stop_process(process)
        if process.returncode != 0:
            detail = (stderr or stdout or "no diagnostic output").strip()[-1000:]
            raise UVPreparationError(
                f"xatlas worker exited with code {process.returncode}: {detail}")
        if not output_path.is_file():
            raise UVPreparationError("xatlas worker succeeded without an output file")
        try:
            with np.load(output_path, allow_pickle=False) as result:
                vmapping = np.asarray(result["vmapping"], np.int64)
                faces = np.asarray(result["faces"], np.int64)
                uv = np.asarray(result["uv"], np.float32)
        except Exception as exc:
            raise UVPreparationError(
                f"xatlas worker returned malformed output: {type(exc).__name__}: {exc}") from exc
    if vmapping.ndim != 1 or faces.ndim != 2 or faces.shape[1:] != (3,):
        raise UVPreparationError(
            f"xatlas worker returned invalid index shapes: {vmapping.shape}, {faces.shape}")
    if uv.shape != (len(vmapping), 2):
        raise UVPreparationError(
            f"xatlas worker returned UV shape {uv.shape}, expected {(len(vmapping), 2)}")
    if (not len(faces) or not len(vmapping)
            or vmapping.min(initial=0) < 0 or vmapping.max(initial=-1) >= len(mesh.vertices)
            or faces.min(initial=0) < 0 or faces.max(initial=-1) >= len(vmapping)):
        raise UVPreparationError("xatlas worker returned out-of-range or empty indices")
    return vmapping, faces, uv


def prepare_mesh_uv(source_mesh: trimesh.Trimesh, resolution: int,
                    work_dir: str | Path | None = None,
                    xatlas_timeout_seconds: float = 300.0) -> tuple[trimesh.Trimesh, dict[str, Any]]:
    """Build and validate an xatlas UV atlas while preserving the mesh surface."""
    source = source_mesh.copy()
    report: dict[str, Any] = {
        "requested_method": "xatlas",
        "xatlas_timeout_seconds": float(xatlas_timeout_seconds),
    }
    try:
        vmapping, faces, uv = _run_xatlas_isolated(
            source, xatlas_timeout_seconds, work_dir)
        selected = source.copy()
        selected.vertices = np.asarray(source.vertices)[vmapping]
        selected.faces = faces
        selected.visual = trimesh.visual.texture.TextureVisuals(uv=uv)
        validation = validate_uv_atlas(selected, resolution)
        report["validation"] = validation.metrics | {
            "valid": validation.valid, "reason": validation.reason}
        if not validation.valid:
            raise UVPreparationError(f"xatlas produced an invalid atlas: {validation.reason}")
        report["selected_method"] = "xatlas"
        report["surface_preservation"] = validate_preserved_surface(source, selected)
        return selected, report
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise UVPreparationError(f"xatlas UV preparation failed: {report['error']}") from exc
