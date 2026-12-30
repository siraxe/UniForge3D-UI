"""Inflate: displace every vertex along its averaged vertex normal.

The offset is a percentage of the mesh's bounding-box diagonal, so the
same slider value feels consistent across models of different scales.
Connectivity, UVs and materials are untouched; only vertex positions
change, and the result stays in memory until the UI saves it.

Winding safety: if the mesh's signed volume comes out negative (inverted
face winding, which would make "outward" point inward and deflate the
model instead), the normals are flipped and the flip is logged.

Pure NumPy; runs in a worker thread like the other tools.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

LogFn = Callable[[str, str], None]

#: Flip the normal field only when the signed volume is meaningfully
#: negative; open or mixed meshes produce near-zero volumes where the
#: sign carries no information.
_VOLUME_EPS = 1e-9


def inflate_arrays(vertices, faces, distance_pct: float, *,
                   log: LogFn | None = None) -> dict:
    """Inflate in-memory geometry and return arrays plus statistics.

    *distance_pct* is the UI value in percent of the bounding-box
    diagonal. The operation keeps *faces* unchanged. The result is
    compute-only; the UI displays it and waits for Save."""
    def say(message: str, level: str = "info") -> None:
        if log is not None:
            log(message, level)

    started = time.perf_counter()
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if not len(v) or not len(f):
        raise ValueError("Inflate needs a non-empty triangle mesh")
    pct = float(distance_pct)
    if not np.isfinite(pct) or abs(pct) < 1e-9:
        raise ValueError("Inflate: the offset is 0; nothing to do")

    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
    if not np.isfinite(diag) or diag <= 0.0:
        raise ValueError("Inflate: degenerate bounding box")
    distance = diag * pct / 100.0

    say(f"Inflate: {len(v):,} vertices, offset {pct:g}% of the bbox "
        f"diagonal ({distance:.6g} units) ...", "info")

    import trimesh

    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False,
                           validate=False)
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
    if len(normals) != len(v):
        raise ValueError("Inflate: could not compute vertex normals")

    volume = float(mesh.volume)
    volume_scale = diag ** 3
    flipped = False
    if volume < -_VOLUME_EPS * volume_scale:
        # Inverted winding: "outward" would point inward. Flip so the
        # mesh fattens instead of shrinking.
        normals = -normals
        flipped = True
        say("Inflate: negative signed volume detected (inverted face "
            "winding); normal direction flipped so the mesh inflates "
            "outward.", "warn")

    out = v + normals * distance
    displacement = np.linalg.norm(out - v, axis=1)
    moved = int(np.count_nonzero(displacement > 1e-12))
    max_move = float(displacement.max()) if len(displacement) else 0.0
    mean_move = (float(displacement[displacement > 1e-12].mean())
                 if moved else 0.0)
    seconds = time.perf_counter() - started
    say(f"Inflate finished in {seconds:.1f}s: moved {moved:,}/"
        f"{len(v):,} vertices outward by {distance:.6g} units "
        f"(max {max_move:.6g}, mean {mean_move:.6g}); result kept in "
        f"memory (not saved).", "ok")
    label = "Inflate"
    return {
        "vertices": out,
        "faces": f,
        "vertex_count": int(len(out)),
        "face_count": int(len(f)),
        "input_vertex_count": int(len(v)),
        "input_face_count": int(len(f)),
        "moved": moved,
        "max_displacement": max_move,
        "mean_displacement": mean_move,
        "distance": float(distance),
        "distance_pct": float(pct),
        "normals_flipped": flipped,
        "operation": label,
        "mode_label": label,
        "seconds": round(seconds, 2),
    }


__all__ = ["inflate_arrays"]
