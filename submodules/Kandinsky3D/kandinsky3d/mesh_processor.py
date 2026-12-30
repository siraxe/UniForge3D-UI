"""Mesh steps between and after the two stages: coarse mesh to detail anchors, detail mesh cleanup."""

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import trimesh

# Detail-frame margin after coarse surface normalization.
SOURCE_SHRINK = 1 - 2 * math.sqrt(3) / 256
SOURCE_EPS_FACTOR = 1 - 1e-6
SOURCE_MARGIN = SOURCE_SHRINK * SOURCE_EPS_FACTOR


def get_vox_queries(vox_idx, n_queries: int = 4096, res: int = 128, generator=None):
    """Exactly n_queries voxel centers in [-1, 1]: FPS when there are more, dilation when fewer."""
    from kandinsky3d.runtime.mesh_utils import fps_large
    from kandinsky3d.ops.mesh import dilate_coords, voxel_fps

    vox_idx = vox_idx.int().unique(dim=0)
    vox_pcd = (vox_idx.float() + 0.5) / res * 2 - 1

    if len(vox_pcd) >= n_queries:
        fps_idx = voxel_fps(vox_idx, n_queries, res)
        if not fps_idx.numel():
            fps_idx = fps_large(vox_pcd, n_fps=n_queries, start_idx=0)
        vox_pcd = vox_pcd[fps_idx]
        vox_idx = vox_idx[fps_idx]
    else:
        while len(vox_pcd) < n_queries:
            vox_dil = dilate_coords(
                torch.cat([torch.zeros_like(vox_idx[:, :1]), vox_idx], dim=1),
                dilate=1, grid_res=res
            )[:, 1:]

            res_offset = torch.tensor([res * res, res, 1], device=vox_dil.device, dtype=torch.int32)
            exist_idx = torch.searchsorted(
                vox_idx.mul(res_offset).sum(dim=-1, dtype=torch.int32),
                vox_dil.mul(res_offset).sum(dim=-1, dtype=torch.int32),
                out_int32=True
            ).clamp(min=0, max=len(vox_idx) - 1)
            new_idx = vox_dil[~(vox_idx[exist_idx] == vox_dil).all(dim=-1)]

            if len(new_idx) > n_queries - len(vox_pcd):
                new_idx = new_idx[torch.randperm(len(new_idx), device=new_idx.device, dtype=torch.int32,
                                                 generator=generator)[:n_queries - len(vox_pcd)]]

            vox_idx = torch.cat([vox_idx, new_idx]).unique(dim=0)
            vox_pcd = (vox_idx.float() + 0.5) / res * 2 - 1

    return vox_pcd


@torch.no_grad()
def surface_rms(vertices, faces, chunk_size: int = 1 << 20):
    """Training normalization: surface centroid and maximum coordinate radius."""
    v = vertices.double()
    origin = v.mean(0)
    area = v.new_zeros(())
    first = v.new_zeros(3)
    for chunk in faces.split(chunk_size):
        tri = v[chunk.long()] - origin
        weights = torch.linalg.vector_norm(
            torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1), dim=-1
        ) * 0.5
        area += weights.sum()
        first += (weights[:, None] * tri.sum(1) / 3).sum(0)
    shift = first / area + origin
    radius = (v - shift).abs().amax()
    return shift.float(), radius.float()


def rotate_vertices(verts):
    rot = torch.tensor([
            [1, 0, 0],
            [0, 0, 1],
            [0, -1, 0]
    ], device=verts.device, dtype=torch.float32)
    verts = verts @ rot.transpose(0, 1)

    ### доворот для правильного элайнмента с гифкой и картинкой
    rot = torch.tensor([
            [0, 0, -1],
            [0, 1, 0],
            [1, 0, 0]
            ], device=verts.device, dtype=torch.float32)
    verts = verts @ rot.transpose(0, 1)
    return verts


def cleanup_mesh(vertices, faces):
    """Remove exact degeneracies/duplicate-only components; deduplicate and compact."""
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 2] != faces[:, 0])]
    points = vertices[faces].astype(np.float64)
    faces = faces[np.any(np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) != 0, axis=1)]
    canonical, first, counts = np.unique(np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True)
    uses = np.bincount(faces.reshape(-1), minlength=len(vertices))
    isolated = (counts > 1) & (uses[canonical] == counts[:, None]).all(axis=1)
    faces = faces[np.sort(first[~isolated])]
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3)


@dataclass
class DetailAnchors:
    """Detail-stage anchor points derived from the coarse mesh.

    key_pcd [1, N, 3] lies in the detail frame; points of the coarse frame map to it as
    (p - shift) * scale * margin. coarse_mesh is the normalized coarse mesh in the export frame.
    """

    key_pcd: torch.Tensor
    shift: torch.Tensor
    scale: torch.Tensor
    margin: torch.Tensor
    coarse_mesh: trimesh.Trimesh


@torch.no_grad()
def coarse_mesh_to_anchors(
    vertices,
    faces,
    *,
    vox_res: int,
    n_queries: int,
    voxel_generator: Optional[torch.Generator] = None,
) -> DetailAnchors:
    """Surface-RMS normalize the coarse mesh and voxelize it into detail anchors."""
    from kandinsky3d.runtime.mesh_utils import sample_voxels

    cverts, cfaces = vertices.float(), faces.int()
    if len(cverts) <= 1 or len(cfaces) <= 3:
        raise RuntimeError("key_fix first stage produced an empty mesh")

    shift, radius = surface_rms(cverts, cfaces)
    cverts = (cverts - shift) / radius
    scale = radius.reciprocal()
    cverts = cverts * SOURCE_SHRINK * SOURCE_EPS_FACTOR

    vox_idx = sample_voxels(
        cverts, cfaces, grid_res=vox_res, n_points=1 << 20, shift=0.0, extent=1e-6,
        generator=voxel_generator,
    )[2]
    key_pcd = get_vox_queries(vox_idx, n_queries=n_queries, res=vox_res, generator=voxel_generator).view(
        1, n_queries, 3
    )
    coarse_mesh = trimesh.Trimesh(
        rotate_vertices(cverts).detach().cpu().numpy(), cfaces.detach().cpu().numpy(), process=False, validate=False
    )
    return DetailAnchors(
        key_pcd=key_pcd,
        shift=shift,
        scale=scale,
        margin=torch.tensor(SOURCE_MARGIN, dtype=torch.float32),
        coarse_mesh=coarse_mesh,
    )


@torch.no_grad()
def finalize_detail_mesh(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    *,
    postprocess: Optional[dict] = None,
    deadline: Optional[float] = None,
    return_orig_mesh: bool = False,
) -> trimesh.Trimesh:
    """Repair/decimate on CUDA, rotate into the export frame and drop degenerate faces."""
    from kandinsky3d.ops.mesh import check_mesh_deadline
    from kandinsky3d.ops.repair_ops import postprocess_mesh_cuda
    from kandinsky3d.utils.torch_utils import flush

    if len(vertices) <= 4 or len(faces) < 4:
        raise RuntimeError("Geometry decode returned an empty or placeholder mesh")
    if not torch.isfinite(vertices).all():
        raise RuntimeError("Geometry decode returned non-finite vertices")
    started = time.time()
    verts, faces = postprocess_mesh_cuda(
        vertices, faces, return_orig_mesh=return_orig_mesh, deadline=deadline, **(postprocess or {}),
    )
    if len(verts) <= 4 or len(faces) < 4:
        raise RuntimeError("Geometry postprocess returned an empty or placeholder mesh")
    verts = rotate_vertices(verts.float())
    faces = faces.int()
    print(f"postprocess: {time.time() - started}s")

    verts_np = verts.detach().cpu().numpy()
    faces_np = faces.detach().cpu().numpy()
    del verts, faces
    flush()

    verts_np, faces_np = cleanup_mesh(verts_np, faces_np)
    mesh = trimesh.Trimesh(verts_np, faces_np, process=False, validate=False)
    check_mesh_deadline(deadline, "mesh cleanup")
    return mesh
