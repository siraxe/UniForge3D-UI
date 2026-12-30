"""Mesh steps after geometry decode: simplify and optional GLB export."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Union

import trimesh

PathLike = Union[str, Path]


class MeshPostProcessor:
    @staticmethod
    def simplify(mesh: trimesh.Trimesh, num_target_faces: int) -> trimesh.Trimesh:
        if num_target_faces <= 0 or len(mesh.faces) <= num_target_faces:
            return mesh
        import pyfqmr

        simplifier = pyfqmr.Simplify()
        simplifier.setMesh(mesh.vertices, mesh.faces)
        simplifier.simplify_mesh(target_count=num_target_faces, aggressiveness=3,
                                 preserve_border=True, verbose=False)
        vertices, faces, normals = simplifier.getMesh()
        result = trimesh.Trimesh(vertices=vertices, faces=faces, face_normals=normals)
        result.merge_vertices(merge_norm=True, merge_tex=False)
        return result

    @staticmethod
    def export_glb(mesh: trimesh.Trimesh, path: PathLike) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(path), file_type="glb")
        return path