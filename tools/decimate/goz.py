"""Minimal ZBrush .GoZ binary reader/writer for the decimate tool.

``tkdecimate.exe`` only reads and writes ZBrush's GoZ container, so the
decimate tool bridges to it through this module.  Only the chunks the
decimator needs are handled:

  * the ``GoZMesh_<name>`` object-name record,
  * ``0x1127`` vertices   -- float32 xyz, three per vertex,
  * ``0x214e`` faces      -- four uint32 per face; a triangle pads the
                             fourth slot with 0xFFFFFFFF,
  * ``0xa961`` UVs        -- four float32 (u, v) pairs per face, quad
                             padded with (0, 1); optional.

Everything is little-endian, matching ZBrush on Windows.  The file ends
with a sixteen-byte all-zero marker.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

MAGIC = b"GoZb 1.0 ZBrush GoZ Binary"
_HEADER_REST = bytes([0x2E]) * 6          # the six dots after the magic
_TAG_NAME = b"\x89\x13\x00\x00"
_TAG_VERTICES = b"\x11\x27\x00\x00"
_TAG_FACES = b"\x21\x4e\x00\x00"
_TAG_UVS = b"\xa9\x61\x00\x00"
_END = bytes(16)
_TRI_PAD = np.uint32(0xFFFFFFFF)


def _sanitize_name(name: str) -> bytes:
    """GoZ object names are plain ASCII; keep them short and clean."""
    cleaned = "".join(ch if (" " <= ch <= "~") else "_" for ch in str(name))
    cleaned = cleaned.strip() or "mesh"
    return cleaned.encode("ascii")[:80]


def _triangles_only(faces: np.ndarray) -> np.ndarray:
    """Triangulate quads/polygons with a fan (the app decimates triangles)."""
    f = np.asarray(faces)
    if f.ndim != 2 or f.shape[1] < 3:
        raise ValueError("faces must be an (n, 3+) integer array")
    if f.shape[1] == 3:
        return f.astype(np.int64, copy=False)
    tris = []
    for k in range(1, f.shape[1] - 1):
        tris.append(f[:, [0, k, k + 1]])
    return np.concatenate(tris, axis=0).astype(np.int64, copy=False)


def write_goz(path, vertices, faces, *, name: str = "mesh",
              uvs=None) -> None:
    """Write *vertices*/*faces* (and optional per-vertex *uvs*) as a GoZ.

    ``uvs`` may be per-vertex ``(n_vertices, 2)`` or per-face-corner
    ``(n_faces, 3, 2)``; the GoZ UV chunk stores one pair per face corner.
    """
    path = Path(path)
    v = np.ascontiguousarray(vertices, dtype="<f4")
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError("vertices must be an (n, 3) float array")
    f = _triangles_only(faces)
    if len(f) == 0:
        raise ValueError("the mesh has no faces")
    if int(f.min()) < 0 or int(f.max()) >= len(v):
        raise ValueError("a face index is outside the vertex array")
    n_vertices, n_faces = len(v), len(f)

    face_records = np.full((n_faces, 4), _TRI_PAD, dtype="<u4")
    face_records[:, :3] = f.astype("<u4", copy=False)

    uv_records = None
    if uvs is not None:
        uv = np.asarray(uvs, dtype=np.float32)
        if uv.ndim == 2 and uv.shape == (n_vertices, 2):
            corner_uv = uv[f]
        elif uv.ndim == 3 and uv.shape == (n_faces, 3, 2):
            corner_uv = uv
        else:
            raise ValueError(
                "uvs must be (n_vertices, 2) or (n_faces, 3, 2)")
        uv_records = np.zeros((n_faces, 4, 2), dtype="<f4")
        uv_records[:, :3, :] = corner_uv
        uv_records[:, 3, 1] = 1.0

    name_bytes = _sanitize_name(name)
    with open(path, "wb") as fp:
        # -- file header (36 bytes) --------------------------------------
        fp.write(MAGIC)
        fp.write(_HEADER_REST)
        fp.write(struct.pack("<I", 1))                    # object tag
        # -- object name -------------------------------------------------
        fp.write(struct.pack("<I", len(name_bytes) + 24))
        fp.write(struct.pack("<Q", 1))
        fp.write(b"GoZMesh_" + name_bytes)
        # ZBrush follows the name with a second, empty name record.
        fp.write(_TAG_NAME)
        fp.write(struct.pack("<I", 20))
        fp.write(struct.pack("<Q", 1))
        fp.write(struct.pack("<I", 0))
        # -- vertices ----------------------------------------------------
        _write_chunk(fp, _TAG_VERTICES, n_vertices, v.tobytes())
        # -- faces -------------------------------------------------------
        _write_chunk(fp, _TAG_FACES, n_faces, face_records.tobytes())
        # -- UVs ---------------------------------------------------------
        if uv_records is not None:
            _write_chunk(fp, _TAG_UVS, n_faces, uv_records.tobytes())
        # -- end marker --------------------------------------------------
        fp.write(_END)


def _write_chunk(fp, tag: bytes, count: int, payload: bytes) -> None:
    fp.write(tag)
    fp.write(struct.pack("<I", len(payload) + 16))
    fp.write(struct.pack("<Q", int(count)))
    fp.write(payload)


def read_goz(path) -> dict:
    """Read a GoZ written by tkdecimate (or GoB/ZBrush).

    Returns ``vertices`` (float64, (n, 3)), ``faces`` (int64, (m, 3)),
    ``corner_uvs`` (float32, (m, 3, 2), or None) and ``name``.
    """
    data = Path(path).read_bytes()
    if len(data) < 36 or not data.startswith(MAGIC):
        raise ValueError(f"{Path(path).name}: not a GoZ file (bad magic)")

    # Object name: 4-byte length, then an 8-byte record header and the
    # "GoZMesh_<name>" record.  The stored length counts 8 bytes beyond
    # the payload itself.
    pos = 36
    if pos + 4 > len(data):
        raise ValueError("truncated GoZ object name")
    name_length = struct.unpack_from("<I", data, pos)[0]
    pos += 4
    if name_length < 8:
        raise ValueError("invalid GoZ object-name length")
    payload_length = name_length - 8
    if pos + payload_length > len(data):
        raise ValueError("truncated GoZ object name")
    name_payload = data[pos:pos + payload_length]
    pos += payload_length
    name = ""
    if len(name_payload) >= 8 and name_payload[8:16] == b"GoZMesh_":
        name = name_payload[16:].split(b"\x00", 1)[0].decode(
            "ascii", errors="ignore")

    vertices = None
    faces = None
    corner_uvs = None
    while pos + 16 <= len(data):
        tag = data[pos:pos + 4]
        if tag == b"\x00\x00\x00\x00":
            break
        length, count = struct.unpack_from("<IQ", data, pos + 4)
        if length < 16 or pos + length > len(data):
            raise ValueError("truncated GoZ section")
        payload = data[pos + 16:pos + length]
        if tag == _TAG_VERTICES:
            if len(payload) < int(count) * 12:
                raise ValueError("truncated GoZ vertex data")
            vertices = np.frombuffer(
                payload, dtype="<f4", count=int(count) * 3
            ).reshape(-1, 3).astype(np.float64)
        elif tag == _TAG_FACES:
            if len(payload) < int(count) * 16:
                raise ValueError("truncated GoZ face data")
            records = np.frombuffer(
                payload, dtype="<u4", count=int(count) * 4
            ).reshape(-1, 4)
            faces = _faces_from_records(records)
        elif tag == _TAG_UVS:
            if len(payload) >= int(count) * 32:
                uvs = np.frombuffer(
                    payload, dtype="<f4", count=int(count) * 8
                ).reshape(-1, 4, 2)
                corner_uvs = uvs[:, :3, :].copy()
        pos += length

    if vertices is None or faces is None or len(faces) == 0:
        raise ValueError("the GoZ file carries no geometry")
    if int(faces.max()) >= len(vertices):
        raise ValueError("the GoZ file has a face index past its vertices")
    if corner_uvs is not None and len(corner_uvs) != len(faces):
        corner_uvs = None
    return {
        "name": name,
        "vertices": vertices,
        "faces": faces,
        "corner_uvs": corner_uvs,
    }


def _faces_from_records(records: np.ndarray) -> np.ndarray:
    """Turn GoZ 4-index face records into triangles."""
    padded = records[:, 3] == _TRI_PAD
    tris = records[padded, :3].astype(np.int64)
    quads = records[~padded]
    if len(quads):
        q = quads.astype(np.int64)
        quads_tris = np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
        tris = np.concatenate([tris, quads_tris]) if len(tris) else quads_tris
    return tris


def uv_split(vertices, faces, corner_uvs, *, decimals: int = 6):
    """Split vertices along UV seams so UVs become per-vertex.

    *corner_uvs* is ``(n_faces, 3, 2)``.  Returns ``(vertices, faces,
    uvs)`` where every output vertex has exactly one UV.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    uv = np.asarray(corner_uvs, dtype=np.float64)
    if uv.shape != (len(f), 3, 2):
        raise ValueError("corner_uvs must be (n_faces, 3, 2)")

    corner_vertices = f.reshape(-1)
    corner_uv = uv.reshape(-1, 2)
    finite = np.isfinite(corner_uv).all(axis=1)
    if not finite.all():
        corner_uv = np.where(finite[:, None], corner_uv, 0.0)
    rounded = np.round(corner_uv, decimals)
    keys = np.column_stack(
        [corner_vertices.astype(np.int64),
         np.round(rounded[:, 0] * 10 ** decimals).astype(np.int64),
         np.round(rounded[:, 1] * 10 ** decimals).astype(np.int64)])
    _unique, first, inverse = np.unique(
        keys, axis=0, return_index=True, return_inverse=True)
    new_vertices = v[corner_vertices[first]]
    new_faces = inverse.reshape(-1, 3).astype(np.int64)
    new_uvs = corner_uv[first].astype(np.float32)
    return new_vertices, new_faces, new_uvs
