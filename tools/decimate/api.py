"""Decimate: quadric-error-metric triangle reduction, on arrays.

Collapses edges whose removal changes the surface the least, so the
overall shape survives even aggressive reductions (the quadric error
metric encodes the original surface planes; vertices merge along the
best-fit planes).

Backends, first available wins:
  * tkdecimate    submodules/TKDecimate/bin/tkdecimate.exe, the compiled
                  out-of-core streaming cluster + quadric collapse
                  (usually far faster than the Python backends).  It
                  speaks ZBrush GoZ only, bridged by tools/decimate/goz.py.
  * open3d        SimplifyQuadricDecimation
  * fast_simplification (via trimesh.simplify_quadric_decimation)

Array-level entry point for the UI, mirroring tools/remesh/api.py:
nothing persists, the caller receives plain (vertices, faces).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .goz import read_goz, uv_split, write_goz

#: Never decimate below this many output triangles.
MIN_TRIS = 100
#: tkdecimate's recommended intermediate factor (2 is the measured knee);
#: a run that misses the target this much is retried with factor 1, which
#: lands exactly on it at a small quality cost.
TARGET_SLACK = 0.02

LogFn = Callable[[str, str], None]


def _tk_exe() -> Path:
    override = os.environ.get("TKDECIMATE_EXE")
    if override:
        return Path(override)
    return (Path(__file__).resolve().parents[2] / "submodules" / "TKDecimate"
            / "bin" / "tkdecimate.exe")


def _tk_ready() -> bool:
    try:
        return _tk_exe().is_file()
    except OSError:
        return False


def status() -> dict:
    """Report which decimation backend will be used."""
    backends = []
    if _tk_ready():
        backends.append("tkdecimate")
    try:
        import open3d
        backends.append("open3d")
    except Exception:
        pass
    try:
        import fast_simplification
        backends.append("fast_simplification")
    except Exception:
        pass
    return {
        "ready": bool(backends),
        "backend": backends[0] if backends else "",
        "backends": backends,
        "tkdecimate": str(_tk_exe()) if _tk_ready() else "",
        "error": ("" if backends else
                  "no decimation backend available (submodules/TKDecimate/"
                  "bin/tkdecimate.exe, open3d or fast_simplification "
                  "required)"),
    }


def _decimate_open3d(v, f, target_tris, report):
    import open3d as o3d
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(
        np.asarray(v, dtype=np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(
        np.asarray(f, dtype=np.int32))
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()

    report(20, "decimate")
    out = mesh.simplify_quadric_decimation(int(target_tris))

    report(90, "cleanup")
    out.remove_duplicated_vertices()
    out.remove_duplicated_triangles()
    out.remove_degenerate_triangles()
    out.remove_unreferenced_vertices()
    ov = np.asarray(out.vertices, dtype=np.float64)
    of = np.asarray(out.triangles)
    if len(ov) == 0 or len(of) == 0:
        raise RuntimeError("open3d decimation produced an empty mesh")
    return ov, of.astype(np.int64)


def _decimate_fast_simplify(v, f, target_tris, report):
    import trimesh
    mesh = trimesh.Trimesh(vertices=np.asarray(v, dtype=np.float64),
                           faces=np.asarray(f, dtype=np.int64),
                           process=False)
    report(20, "decimate")
    out = mesh.simplify_quadric_decimation(face_count=int(target_tris))
    report(90, "cleanup")
    out.update_faces(out.nondegenerate_faces())
    out.remove_unreferenced_vertices()
    if len(out.vertices) == 0 or len(out.faces) == 0:
        raise RuntimeError("fast_simplification produced an empty mesh")
    return (np.asarray(out.vertices, dtype=np.float64),
            np.asarray(out.faces, dtype=np.int64))


def _tk_run_once(exe: Path, in_path: Path, out_path: Path, json_path: Path,
                 target: int, factor: int, keep_uv: bool):
    """Run one tkdecimate pass; returns (wall seconds, report dict)."""
    cmd = [str(exe), "decimate",
           "--in", str(in_path), "--out", str(out_path),
           "--target", str(int(target)), "--factor", str(int(factor)),
           "--json", str(json_path)]
    if keep_uv:
        cmd.append("--keep-uv")
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    seconds = time.perf_counter() - started
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = tail[-1] if tail else f"exit code {proc.returncode}"
        raise RuntimeError(f"tkdecimate exited {proc.returncode}: {detail}")
    if not out_path.is_file():
        raise RuntimeError("tkdecimate produced no output file")
    report = {}
    try:
        report = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    if report.get("ok") is False:
        raise RuntimeError(f"tkdecimate failed: {report.get('error', report)}")
    return seconds, report


def _decimate_tk(v, f, target_tris, report_cb, *, name: str,
                 uvs, say):
    """Streaming cluster + quadric collapse via the compiled tkdecimate."""
    exe = _tk_exe()
    if not exe.is_file():
        raise RuntimeError(f"tkdecimate not found at {exe}")

    with tempfile.TemporaryDirectory(prefix="uniforge-decimate-") as tmp:
        tmp = Path(tmp)
        in_path = tmp / "in.GoZ"
        out_path = tmp / "out.GoZ"
        json_path = tmp / "report.json"

        report_cb(5, "prepare")
        write_goz(in_path, v, f, name=name, uvs=uvs)
        report_cb(20, "decimate")

        # tkdecimate's default factor 2 gives the best quality, but its
        # collapse can stall short of the target on messy AI meshes (it
        # returns more faces than asked).  Retry factor 1 in that case:
        # the cluster stage then lands exactly on the target.
        seconds, report = _tk_run_once(
            exe, in_path, out_path, json_path, target_tris, 2,
            uvs is not None)
        chosen = (seconds, report, read_goz(out_path), 2)
        if (len(chosen[2]["faces"])
                > target_tris * (1.0 + TARGET_SLACK) + 2):
            report_cb(60, "decimate (retry)")
            say(f"Decimate: tkdecimate returned {len(chosen[2]['faces']):,} "
                f"triangles for a {target_tris:,} target; retrying with "
                "factor 1 to land on it.", "info")
            try:
                seconds, report = _tk_run_once(
                    exe, in_path, out_path, json_path, target_tris, 1,
                    uvs is not None)
                retry = (seconds, report, read_goz(out_path), 1)
                if (abs(len(retry[2]["faces"]) - target_tris)
                        <= abs(len(chosen[2]["faces"]) - target_tris)):
                    chosen = retry
            except Exception as ex:  # noqa: BLE001 - keep the valid first run
                say(f"Decimate: the factor-1 retry failed ({ex}); keeping "
                    f"the {len(chosen[2]['faces']):,}-triangle result.",
                    "warn")

        seconds, report, out, factor = chosen
        report_cb(90, "cleanup")
        out_v = np.asarray(out["vertices"], dtype=np.float64)
        out_f = np.asarray(out["faces"], dtype=np.int64)
        out_uvs = None
        if uvs is not None and out["corner_uvs"] is not None:
            before = len(out_v)
            out_v, out_f, out_uvs = uv_split(
                out_v, out_f, out["corner_uvs"])
            if len(out_v) != before:
                say(f"Decimate: UVs carried; {len(out_v) - before:,} extra "
                    "vertices split along the UV seams so the atlas "
                    "survives Save.", "info")
        if len(out_v) == 0 or len(out_f) == 0:
            raise RuntimeError("tkdecimate produced an empty mesh")

        details = {
            "factor": int(factor),
            "run_seconds": float(seconds),
            "phases": report.get("seconds", {}),
            "in_triangles": int(report.get("in_triangles", len(f))),
        }
        say(f"Decimate: tkdecimate {len(f):,} -> {len(out_f):,} triangles "
            f"({len(out_v):,} vertices, factor {factor}) in {seconds:.2f}s.",
            "info")
        return out_v, out_f, out_uvs, details


def decimate_arrays(vertices, faces, *, target_tris: int,
                    uvs=None, name: str = "mesh",
                    log: LogFn | None = None) -> dict:
    """Reduce triangle arrays to about *target_tris*, in memory.

    ``uvs`` are optional per-vertex coordinates; when the tkdecimate
    backend runs, they are carried through the decimation (--keep-uv) and
    returned as per-vertex ``uvs`` (split along seams).  Other backends
    keep the old behaviour and drop them.

    Returns a result dict with ``vertices``/``faces``, input/output
    counts and the backend used.  Nothing is written to disk unless a
    temporary GoZ is needed for tkdecimate.
    """
    def say(message: str, level: str = "info") -> None:
        if log is not None:
            log(message, level)

    def report(percent: int, stage: str = "") -> None:
        pass  # decimation is a single fast pass; no staged progress

    started = time.perf_counter()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if not len(v) or not len(f):
        raise ValueError("the input mesh has no triangles")

    target = max(MIN_TRIS, int(target_tris))
    info = status()
    if not info["ready"]:
        raise RuntimeError(info["error"])
    backends = list(info["backends"])
    backend = backends[0]

    say(f"Decimate: {len(v):,} vertices, {len(f):,} triangles -> "
        f"target {target:,} ({backend}) ...", "info")
    if len(f) <= target:
        say(f"Decimate: already at or below {target:,} triangles; "
            "nothing to do.", "warn")
        result = {
            "mode_label": "Decimate",
            "vertices": v,
            "faces": f,
            "vertex_count": int(len(v)),
            "face_count": int(len(f)),
            "input_vertex_count": int(len(v)),
            "input_face_count": int(len(f)),
            "target_tris": target,
            "backend": backend,
            "seconds": time.perf_counter() - started,
        }
        if uvs is not None and len(uvs) == len(v):
            result["uvs"] = np.asarray(uvs, dtype=np.float32)
        return result

    out_uvs = None
    details = {}
    if backend == "tkdecimate":
        try:
            out_v, out_f, out_uvs, details = _decimate_tk(
                v, f, target, report, name=name, uvs=uvs, say=say)
        except Exception as ex:
            if len(backends) == 1:
                raise
            backend = backends[1]
            say(f"Decimate: TKDecimate failed ({ex}); falling back to "
                f"{backend}.", "warn")
            out_uvs = None

    if backend == "open3d":
        out_v, out_f = _decimate_open3d(v, f, target, report)
    elif backend == "fast_simplification":
        out_v, out_f = _decimate_fast_simplify(v, f, target, report)

    seconds = time.perf_counter() - started
    say(f"Decimate done: {len(f):,} -> {len(out_f):,} triangles "
        f"({len(out_v):,} vertices) in {seconds:.1f}s; result kept in "
        "memory (not saved).", "ok")

    result = {
        "mode_label": "Decimate",
        "vertices": out_v,
        "faces": out_f,
        "vertex_count": int(len(out_v)),
        "face_count": int(len(out_f)),
        "input_vertex_count": int(len(v)),
        "input_face_count": int(len(f)),
        "target_tris": target,
        "backend": backend,
        "seconds": float(seconds),
    }
    if out_uvs is not None:
        result["uvs"] = out_uvs
    if details:
        result["tkdecimate"] = details
    return result
