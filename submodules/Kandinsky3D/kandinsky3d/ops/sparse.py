import os

from . import custom_ops

_libsparse = None


def _init(verbose: bool = True):
    global _libsparse
    if _libsparse is None:
        try:
            import libsparse as _libsparse
        except ImportError:
            ext_name = os.getenv("LIBSPARSE_EXT_NAME", "libsparse")
            _libsparse = custom_ops.load_ext(
                ext_name,
                headers=["../libmesh/cutil_math.h", "../libmesh/bvh.h", "pcd_attn.h", "grid_knn.cuh"],
                sources=["../libmesh/bvh.cu", "pcd_attn.cu", "lattice_field.cu", "libsparse.cpp"],
                source_root=os.path.join(os.path.dirname(__file__), "libsparse"),
                verbose=verbose,
                optimize=False,
            )


def normalize_points(points):
    return (points.float() / 2 + 0.5).clamp(0, 1).contiguous()


def pcd_attn(keypoints, points, key_feat, point_kfeat, point_vfeat, weights, K, radius, coord_scale):
    """Four 24-channel heads. Search in [0, 1] and encode offsets in world coordinates."""
    _init()
    return _libsparse.pcd_attn(
        normalize_points(keypoints),
        key_feat.float().contiguous(),
        normalize_points(points),
        point_kfeat.float().contiguous(),
        point_vfeat.float().contiguous(),
        weights.float().contiguous(),
        K,
        radius / 2,
        coord_scale,
        float(radius),
    )


def pcd_knn(keypoints, points, K: int, radius: float = 0.0):
    _init()
    radius = radius / 2
    points = normalize_points(points)
    keypoints = normalize_points(keypoints)
    return _libsparse.pcd_knn(keypoints, points, K, radius)
