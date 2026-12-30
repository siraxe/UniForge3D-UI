import os
import math
import time
import torch

from . import custom_ops
from kandinsky3d.utils.torch_utils import cuda_workspace

VERBOSE = True
_libmesh = None


def _init():
    global _libmesh
    if _libmesh is None:
        cuda_flags = []
        if os.getenv("LIBMESH_PTXAS_VERBOSE", "0") == "1":
            cuda_flags += ["-Xptxas", "-v"]
        try:
            import libmesh as _libmesh
        except ImportError:
            _libmesh = custom_ops.load_ext(
                "libmesh",
                headers=["cutil_math.h", "bvh.h", "mesh.h"],
                sources=[
                    "fmc.cu",
                    "simplify.cu",
                    "geo.cu",
                    "fps.cu",
                    "libmesh.cpp",
                ],
                source_root=os.path.join(os.path.dirname(__file__), "libmesh"),
                verbose=VERBOSE,
                optimize=False,
                cuda_flags=cuda_flags,
            )


def fmc(vpos, vsdf, cube2vidx, iso: float = 0.0):
    _init()
    return _libmesh.fmc_forward(
        vpos.float().contiguous(), vsdf.float().contiguous(), cube2vidx.long().contiguous(), iso
    )[:2]


def voxel_fps(voxels, count, resolution):
    _init()
    return _libmesh.voxel_fps(voxels.contiguous(), count, resolution)


def get_oriented_components(verts, faces, thr=math.radians(180) - 1e-6):
    
    _init()
    
    face_label = _libmesh.get_oriented_components(verts.float().contiguous(), faces.int().contiguous(), thr)
    face_idxs = torch.argsort(face_label)
    labels, labels_cnt = torch.unique_consecutive(face_label[face_idxs], return_counts=True)
    comps = torch.split(face_idxs, labels_cnt.tolist())
    
    return comps


def tri2vox(verts, faces, grid_res=256, extent=1e-6):
    
    _init()
    
    # assume verts in [-1, 1]
    verts = (verts / 2.0 + 0.5).clamp(0, 1)
    
    return _libmesh.voxels_from_triangles(verts[faces].float().contiguous(), int(grid_res), float(extent))


def pcd2vox(pcd, grid_res=256):
    
    _init()
    
    # assume pcd in [-1, 1]
    pcd = (pcd / 2.0 + 0.5).clamp(0, 1)
    
    return _libmesh.voxels_from_points(pcd.float().contiguous(), grid_res)


def dilate_coords(coords, batch_size: int = 1, dilate: int = 1, grid_res: int = 1024, return_old: bool = True):
    
    _init()
    coords = coords.int().contiguous()
    vox = _libmesh.dilate_coords(coords, batch_size, dilate, grid_res)
    if return_old:
        return vox.nonzero()
    bi, i0, i1, i2 = coords.unbind(dim=-1)
    vox[bi, i0, i1, i2] = False
    return vox.nonzero()


def check_mesh_deadline(deadline, stage):
    if deadline is None:
        return None
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError(f"Detail decoding deadline exceeded during {stage}")
    return remaining


def _simplify_chunks(verts, faces, chunk_size, target, max_iters, deadline, multiwave_qem):
    """Reduce FMC face ranges before global QEM, keeping shared vertex IDs fixed."""
    counts = torch.bincount(faces.flatten(), minlength=len(verts))
    local = torch.empty(len(verts), device=verts.device, dtype=torch.int32)
    reduced = []
    for chunk in faces.split(chunk_size):
        ids, hits = torch.unique(chunk, return_counts=True)
        shared = hits != counts[ids]
        boundary = ids[shared]
        # Break long runs of equal-cost edges on planar surfaces without
        # consuming the pipeline's RNG or moving the locked prefix.
        interior = ids[~shared]
        order = torch.randperm(len(interior), device=ids.device, generator=torch.Generator(device=ids.device))
        ids = torch.cat((boundary, interior[order]))
        local[ids] = torch.arange(len(ids), device=ids.device, dtype=torch.int32)
        remaining = check_mesh_deadline(deadline, "mesh simplification")
        v, f = _libmesh.simplify(
            verts[ids], local[chunk], max(4, len(chunk) * target // len(faces)), max_iters,
            -1.0 if remaining is None else remaining, multiwave_qem, len(boundary),
        )
        # Only the unlocked slots belong exclusively to this chunk.
        verts[ids[len(boundary):len(v)]] = v[len(boundary):]
        reduced.append(ids[f])
    used, remapped = torch.unique(torch.cat(reduced), return_inverse=True)
    return verts[used], remapped.int()


def simplify(verts, faces, n_faces=200000, max_iters=10000, *, deadline=None, multiwave_qem=True):
    check_mesh_deadline(deadline, "mesh simplification")
    
    _init()
    
    if len(faces) < 4 or len(verts) < 3:
        return verts, faces
    
    verts = verts.float().clone().contiguous()
    faces = faces.int().clone().contiguous()
    # Full QEM peaks near 435 bytes/face on the 2048 mech.
    limit = max(8, cuda_workspace(verts.device) // 512)
    if len(faces) > limit and n_faces < len(faces):
        # Balance the ranges so small VRAM fluctuations don't move every locked boundary.
        chunks = math.ceil(len(faces) / (limit // 2))
        chunk_size = math.ceil(len(faces) / chunks)
        verts, faces = _simplify_chunks(
            verts, faces, chunk_size, max(n_faces, chunk_size), max_iters, deadline, multiwave_qem,
        )
        if len(faces) <= n_faces:
            return verts, faces
    remaining = check_mesh_deadline(deadline, "mesh simplification")
    budget = -1.0 if remaining is None else remaining
    verts, faces = _libmesh.simplify(verts, faces, n_faces, max_iters, budget, multiwave_qem)
    check_mesh_deadline(deadline, "mesh simplification")
    return verts, faces
