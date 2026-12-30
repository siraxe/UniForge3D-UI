import torch
from kandinsky3d.ops.mesh import tri2vox, pcd2vox

@torch.no_grad()
def sample_surface(
        verts: torch.Tensor, f: torch.Tensor, n_samples: int,
        generator=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    
    if len(f) < 1:
        points = torch.nn.functional.normalize(
            torch.randn(n_samples, 3, dtype=verts.dtype, device=verts.device, generator=generator)
        )
        return points, points
    
    v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)
    weight = torch.norm(face_normals, dim=-1) * 0.5
    cdf = weight.cumsum(dim=0)
    cdf = cdf / cdf[-1]
    
    samples = torch.rand(n_samples, device=weight.device, dtype=weight.dtype, generator=generator)
    face_indices = torch.searchsorted(cdf, samples).clamp(max=len(f) - 1)
    
    u = torch.rand(samples.shape, device=samples.device, dtype=samples.dtype, generator=generator)
    v = torch.rand(samples.shape, device=samples.device, dtype=samples.dtype, generator=generator)
    points = (
            (1 - torch.sqrt(u))[..., None] * v0[face_indices]
            + (torch.sqrt(u) * (1 - v))[..., None] * v1[face_indices]
            + (torch.sqrt(u) * v)[..., None] * v2[face_indices]
    )
    
    normals = torch.nn.functional.normalize(face_normals[face_indices], dim=-1)
    

    return points, normals

def sample_voxels(vertices, faces, grid_res=256, n_points=4096000, shift=0, extent=1e-6,
                  generator=None):
    
    # assume vertices in [-1, 1]
    # get active voxels for mesh
    avoxels = tri2vox(vertices, faces, grid_res, extent)
    
    # sample dense point cloud
    pcd, nrm = sample_surface(vertices.float(), faces.int(), n_points,
                              generator=generator)
    if shift > 0:
        cube_dilate = torch.tensor(
            [
                [0, 0, 0],
                [0, 0, 1],
                [0, 1, 0],
                [0, 0, -1],
                [0, -1, 0],
                [0, 1, 1],
                [0, -1, 1],
                [0, 1, -1],
                [0, -1, -1],
                
                [1, 0, 0],
                [1, 0, 1],
                [1, 1, 0],
                [1, 0, -1],
                [1, -1, 0],
                [1, 1, 1],
                [1, -1, 1],
                [1, 1, -1],
                [1, -1, -1],
                
                [-1, 0, 0],
                [-1, 0, 1],
                [-1, 1, 0],
                [-1, 0, -1],
                [-1, -1, 0],
                [-1, 1, 1],
                [-1, -1, 1],
                [-1, 1, -1],
                [-1, -1, -1],
            ], device=pcd.device, dtype=pcd.dtype
        )
        pcd_dilate = (pcd[..., None, :] + cube_dilate * shift).reshape(-1, 3)
    else:
        pcd_dilate = pcd
    avoxels |= pcd2vox(pcd_dilate, grid_res)
    
    voxels_idxs = avoxels.nonzero()
    return pcd, nrm, voxels_idxs

def fps_large(pcd: torch.Tensor, n_fps: int = 1, start_idx: int = 0):
    n, device, dtype = pcd.shape[0], pcd.device, pcd.dtype
    dist = torch.full((n,), float("inf"), device=device, dtype=torch.float32)
    outs = torch.empty((n_fps,), device=device, dtype=torch.long)
    outs[0] = start_idx
    for i in range(1, n_fps):
        point = pcd[outs[i-1:i]].squeeze(0)
        dist = torch.minimum(dist, (pcd - point).square().sum(dim=-1, dtype=torch.float32))
        outs[i] = dist.argmax()
    return outs

def get_bcc(device, m: int = None, n: int = None):

    if m is None:
        m = int(((n / 2) ** (1 / 3)))
        while (m-1) ** 3 + m ** 3 < n:
            m += 1

    x = torch.linspace(-1, 1, m + 1, device=device, dtype=torch.float32)[1:-1]
    xr = torch.stack(torch.meshgrid(x, x, x, indexing="ij"), dim=-1).reshape(-1, 3)
    xc = torch.linspace(-1 + 1 / m, 1 - 1 / m, m, device=device, dtype=torch.float32)
    xc = torch.stack(torch.meshgrid(xc, xc, xc, indexing="ij"), dim=-1).reshape(-1, 3)
    pcd = torch.cat([xr, xc], dim=0)

    return pcd

def get_default_mesh(device):
    
    v = torch.tensor([
        [0, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ], device=device, dtype=torch.float32)
    
    f = torch.tensor([
        [2, 1, 0],
        [0, 1, 3],
        [3, 2, 0],
        [1, 2, 3],
    ], device=device, dtype=torch.int32)
    
    return v, f
