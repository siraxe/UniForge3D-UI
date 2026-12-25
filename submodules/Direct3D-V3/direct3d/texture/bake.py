"""UV parameterization, surface-aware texture baking and textured GLB construction."""

from dataclasses import dataclass

import cv2
import numpy as np
import torch
import trimesh
from PIL import Image
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass
class Atlas:
    # Splitting UV seams must preserve face and corner order.
    vertex_ids: np.ndarray
    faces: np.ndarray
    uv: np.ndarray

    def __post_init__(self):
        # Check the same float32 coordinates that survive the glTF V flip and back.
        self.uv[:, 1] = 1 - (1 - self.uv[:, 1])


def existing_atlas(mesh):
    uv = getattr(mesh.visual, "uv", None)
    if uv is None or uv.shape != (len(mesh.vertices), 2):
        return None
    if not np.isfinite(uv).all() or uv.min() < 0 or uv.max() > 1:
        return None
    triangles = uv[mesh.faces]
    a, b = triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
    collapsed = a[:, 0] * b[:, 1] == a[:, 1] * b[:, 0]
    if collapsed.any() and (mesh.area_faces[collapsed] > 0).any():
        return None
    return Atlas(np.arange(len(uv)), np.asarray(mesh.faces, dtype=np.int32), np.array(uv, dtype=np.float32))


def _adjacency(faces, vertex_count):
    edges = faces.ravel(), faces[:, [1, 2, 0]].ravel()
    return coo_matrix((np.ones(faces.size, dtype=np.float32), edges), shape=(vertex_count, vertex_count)).tocsr()


def _unwrap_proxy(xyz, faces):
    # Smooth only the positions used for charting. Baking and export use the original mesh.
    graph = _adjacency(faces, len(xyz))
    degree = np.maximum(graph.sum(axis=1).A, 1)
    for _ in range(3):
        xyz = 0.5 * (xyz + graph @ xyz / degree)
    return xyz * 128


def _partitions(centers, ids):
    # Split along the longest axis so xatlas can chart large meshes in parallel.
    if len(ids) <= 16384:
        yield ids
        return
    points = centers[ids]
    axis = np.ptp(points, axis=0).argmax()
    mid = len(ids) // 2
    ordered = ids[points[:, axis].argpartition(mid)]
    yield from _partitions(centers, ordered[:mid])
    yield from _partitions(centers, ordered[mid:])


def unwrap(xyz, faces, size):
    """Make one atlas without decimating or reordering the input geometry."""
    import xatlas

    atlas = xatlas.Atlas()
    centers = xyz[faces].mean(axis=1)
    parts = []
    for ids in _partitions(centers, np.arange(len(faces))):
        vertices, local = np.unique(faces[ids].reshape(-1), return_inverse=True)
        atlas.add_mesh(xyz[vertices], local.reshape(-1, 3).astype(np.uint32))
        parts.append((ids, vertices))
    pack = xatlas.PackOptions()
    pack.resolution, pack.padding = size, 2
    charts = xatlas.ChartOptions()
    charts.max_cost, charts.normal_deviation_weight = 4.0, 1.5
    atlas.generate(chart_options=charts, pack_options=pack)

    out_faces = np.empty(faces.shape, dtype=np.int32)
    mapping, uvs, offset = [], [], 0
    for i, (ids, vertices) in enumerate(parts):
        source, indices, uv = atlas[i]
        mapping.append(vertices[source])
        uvs.append(uv)
        out_faces[ids] = indices + offset
        offset += len(source)
    result = Atlas(np.concatenate(mapping), out_faces, np.concatenate(uvs))
    if not np.array_equal(result.vertex_ids[out_faces], faces):
        raise RuntimeError("UV unwrap changed the input triangles")
    if not np.isfinite(result.uv).all():
        raise RuntimeError("UV unwrap produced non-finite coordinates")
    return result


def rasterize(atlas, size, device):
    import nvdiffrast.torch as dr

    context = dr.RasterizeCudaContext(device=device)
    uv = torch.as_tensor(atlas.uv, dtype=torch.float32, device=device)
    faces = torch.as_tensor(atlas.faces, dtype=torch.int32, device=device).contiguous()
    # Row 0 is the PNG top. Trimesh uses bottom-left UVs and handles the glTF V flip.
    u, v = uv.unbind(1)
    padded = (size + 7) // 8 * 8
    scale = 2 * size / padded
    clip = torch.stack((scale * u - 1, scale * (1 - v) - 1, torch.zeros_like(u), torch.ones_like(v)), 1)

    def draw(triangles):
        return dr.rasterize(context, clip[None], triangles, (padded, padded), grad_db=False)[0][0, :size, :size]

    rast = draw(faces)
    # Overlapping UVs can change the winning face when draw order is reversed.
    forward = rast[..., 3]
    reverse = draw(faces.flip(0))[..., 3]
    overlap = (forward > 0) & (reverse > 0) & (forward + reverse != len(faces) + 1)
    conflicts = torch.cat((forward[overlap] - 1, len(faces) - reverse[overlap]))
    return rast, conflicts.int().cpu().numpy()


def _invalid_faces(atlas, rast, conflicts):
    faces, uv = atlas.faces, atlas.uv
    # A subpixel triangle can share samples with its island, but an empty island cannot.
    count, labels = connected_components(_adjacency(faces, len(uv)), directed=False)
    islands = labels[faces[:, 0]]
    visible = np.zeros(len(faces) + 1, dtype=bool)
    visible[rast[..., 3].int().cpu().numpy()] = True
    covered = np.zeros(count, dtype=bool)
    covered[islands[visible[1:]]] = True
    a, b, c = uv[faces].astype(np.float64).transpose(1, 0, 2)
    b -= a
    c -= a
    bad = ~covered[islands] | (b[:, 0] * c[:, 1] == b[:, 1] * c[:, 0])
    bad[conflicts] = True
    return bad


def _free_blocks(atlas, bad, size):
    # Reserve each retained triangle's bounding box plus a texel for bilinear filtering.
    xy = atlas.uv * (size, -size) + (0, size)
    triangles = xy[atlas.faces[~bad]]
    x0, y0 = np.floor(triangles.min(axis=1) - 1).astype(np.int32).clip(0, size).T
    x1, y1 = np.ceil(triangles.max(axis=1) + 1).astype(np.int32).clip(0, size).T
    bounds = np.zeros((size + 1, size + 1), dtype=np.int32)
    for x, y, delta in ((x0, y0, 1), (x1, y0, -1), (x1, y1, 1), (x0, y1, -1)):
        np.add.at(bounds, (y, x), delta)
    bounds.cumsum(axis=0, out=bounds)
    bounds.cumsum(axis=1, out=bounds)
    free = (bounds[:size, :size] == 0).astype(np.uint8)
    distance = cv2.distanceTransform(free, cv2.DIST_L2, 3)
    count = int(bad.sum())
    for width in (4, 2):
        valid = cv2.erode(free, np.ones((width, width), np.uint8), anchor=(0, 0),
                          borderType=cv2.BORDER_CONSTANT, borderValue=0)
        grid = slice(width, size - 2 * width + 1, width)
        y, x = np.nonzero(valid[grid, grid])
        x, y = (x + 1) * width, (y + 1) * width
        if len(x) < count and width == 4:
            # Try unaligned blocks before falling back to compact 2x2 patches.
            blocks = []
            for row in range(2, size - width - 1):
                for col in np.flatnonzero(valid[row, 2:size - width - 1]) + 2:
                    if valid[row, col]:
                        valid[row:row + width, max(0, col - width + 1):col + width] = 0
                        blocks.append((col, row))
            if len(blocks) >= count:
                x, y = np.asarray(blocks).T
        if len(x) >= count:
            order = np.argsort(-distance[y + width // 2, x + width // 2], kind="stable")[:count]
            return np.column_stack((x[order], y[order])), width
    raise ValueError("Insufficient free UV space for texture repair. Increase texture_size or reduce the face count.")


def _move_faces(atlas, ids, xy, width, size):
    lo, hi = (1.41, 2.59) if width == 4 else (0.495, 1.495)
    corners = (xy[:, None] + np.array([[lo, lo], [hi, lo], [lo, hi]])) / size
    corners[..., 1] = 1 - corners[..., 1]
    faces = atlas.faces.copy()
    faces[ids] = len(atlas.uv) + np.arange(3 * len(ids)).reshape(-1, 3)
    vertex_ids = np.concatenate((atlas.vertex_ids, atlas.vertex_ids[atlas.faces[ids]].ravel()))
    uv = np.vstack((atlas.uv, corners.reshape(-1, 2).astype(np.float32)))
    used, indices = np.unique(faces.ravel(), return_inverse=True)
    return Atlas(vertex_ids[used], indices.astype(np.int32).reshape(-1, 3), uv[used])


def _prepare_atlas(surface, size, device):
    mesh = surface.mesh
    atlas = existing_atlas(mesh)
    if atlas is not None:
        rast, conflicts = rasterize(atlas, size, device)
        if len(conflicts):
            atlas = None
    if atlas is None:
        print(f"Unwrapping {len(mesh.faces):,} triangles", flush=True)
        faces = np.asarray(mesh.faces, dtype=np.int32)
        atlas = unwrap(_unwrap_proxy(surface.xyz, faces), faces, size)
        rast, conflicts = rasterize(atlas, size, device)

    bad = _invalid_faces(atlas, rast, conflicts)
    if not bad.any():
        return atlas, rast, None
    # Splitting a face can disconnect another island from its only sampled texel.
    for _ in range(10):
        ids = np.flatnonzero(bad)
        xy, width = _free_blocks(atlas, bad, size)
        repaired = _move_faces(atlas, ids, xy, width, size)
        rast, conflicts = rasterize(repaired, size, device)
        extra = _invalid_faces(repaired, rast, conflicts)
        if not extra.any():
            return repaired, rast, (ids, xy, width)
        if (extra & bad).any():
            break
        bad |= extra
    raise RuntimeError("Could not assign non-overlapping texels to all UV islands.")


def pad_islands(rgb, valid):
    """Extend nearest valid colors into unused texels to prevent dark filtering seams."""
    if not valid.any():
        raise ValueError("UV atlas covers no colored texels")
    if valid.all():
        return rgb
    _, nearest = cv2.distanceTransformWithLabels(
        (~valid).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    palette = np.empty((valid.sum() + 1, rgb.shape[-1]), dtype=np.uint8)
    palette[nearest[valid]] = rgb[valid]
    return palette[nearest]


def _sample(surface, colors, faces, bary, *, corner=False):
    rgb, hit = surface.interpolate(colors, faces, bary)
    if corner and not hit.all():
        centers = torch.full_like(bary[~hit], 1 / 3)
        rgb[~hit], hit[~hit] = surface.interpolate(colors, faces[~hit], centers)
    if not hit.all():
        points = (surface.tri[faces[~hit]] * bary[~hit, :, None]).sum(1)
        grid = points * surface.resolution - 0.5
        coords = surface.coords.float()
        nearest = [torch.cdist(p, coords, compute_mode="donot_use_mm_for_euclid_dist").argmin(1)
                   for p in grid.split(4)]
        rgb[~hit] = colors[torch.cat(nearest)]
    return rgb


def _paint_blocks(pixels, surface, colors, ids, xy, width):
    faces = torch.as_tensor(ids, device=colors.device)
    corners = [_sample(surface, colors, faces, b.expand(len(ids), 3), corner=True)
               for b in torch.eye(3, device=colors.device)]
    a, b, c = corners
    # Complete the fourth texel so bilinear filtering interpolates the three corner colors.
    block = torch.stack((a, b, c, b + c - a), dim=1).reshape(-1, 2, 2, 3)
    block = (block.clamp(0, 1) * 255).round().byte().cpu().numpy()
    x, y = xy.T
    for j in range(width):
        for i in range(width):
            pixels[y + j, x + i] = block[:, j * 2 // width, i * 2 // width]


@torch.inference_mode()
def bake_texture(surface, colors, size=2048):
    """Bake RGB albedo into a single base-color texture on the original mesh."""
    if colors.shape != (len(surface.coords), 3) or colors.device != surface.coords.device:
        raise ValueError("Expected one RGB color per occupied voxel on the surface device.")
    mesh = surface.mesh
    atlas, rast, patches = _prepare_atlas(surface, size, colors.device)

    rast = rast.reshape(-1, 4)
    texels = torch.zeros((size * size, 3), dtype=torch.uint8, device=colors.device)
    valid = rast[:, 3] > 0
    for pixels in torch.where(valid)[0].split(65536):
        samples = rast[pixels]
        faces = samples[:, 3].long() - 1
        bary = torch.cat((samples[:, :2], 1 - samples[:, :2].sum(1, keepdim=True)), dim=1)
        values = _sample(surface, colors, faces, bary)
        texels[pixels] = (values.clamp(0, 1) * 255).round().byte()

    pixels = pad_islands(texels.view(size, size, 3).cpu().numpy(), valid.view(size, size).cpu().numpy())
    if patches is not None:
        _paint_blocks(pixels, surface, colors, *patches)
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=Image.fromarray(pixels),
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    return trimesh.Trimesh(
        vertices=mesh.vertices[atlas.vertex_ids],
        faces=atlas.faces,
        vertex_normals=mesh.vertex_normals[atlas.vertex_ids],
        visual=trimesh.visual.texture.TextureVisuals(uv=atlas.uv, material=material),
        process=False,
    )
