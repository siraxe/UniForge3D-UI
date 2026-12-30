#include "repair.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include "bvh.h"
#include "common_cuda.h"

#include <torch/extension.h>

#include <vector>
#include <cmath>

namespace {

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT64(x) TORCH_CHECK((x).dtype() == torch::kFloat64, #x " must be float64")

constexpr int kThreads = 128;
constexpr int kStackSize = 128;

constexpr int kIntersectionKindNone = 0;
constexpr int kIntersectionKindSharedFeature = 1;
constexpr int kIntersectionKindBoundaryOnly = 2;
constexpr int kIntersectionKindCoplanarOverlap = 3;
constexpr int kIntersectionKindInterior = 4;

constexpr int kIntersectionGeometryKindNone = 0;
constexpr int kIntersectionGeometryKindPoint = 1;
constexpr int kIntersectionGeometryKindSegment = 2;

constexpr int kMaxClipVerts = 16;
constexpr double kMachineEps = 2.2204460492503131e-16;
constexpr double kRobustEps = 128.0 * kMachineEps;
constexpr double kTiny = 1.0e-30;

struct IntersectionGeometry {
    int kind = kIntersectionGeometryKindNone;
    double3 point0 = make_double3(0.0, 0.0, 0.0);
    double3 point1 = make_double3(0.0, 0.0, 0.0);
};

struct TrianglePlaneGeometry {
    int kind = kIntersectionGeometryKindNone;
    double2 uv0 = make_double2(0.0, 0.0);
    double2 uv1 = make_double2(0.0, 0.0);
};

struct TrianglePairNormalization {
    double3 origin = make_double3(0.0, 0.0, 0.0);
    double scale = 1.0;
    double inv_scale = 1.0;
};

struct SegmentHit2D {
    int kind = kIntersectionGeometryKindNone;
    double t0 = 0.0;
    double t1 = 0.0;
};

__host__ __device__ inline double2 operator-(const double2& a, const double2& b) {
    return make_double2(a.x - b.x, a.y - b.y);
}

__host__ __device__ inline double2 operator+(const double2& a, const double2& b) {
    return make_double2(a.x + b.x, a.y + b.y);
}

__host__ __device__ inline double2 operator*(const double2& a, double s) {
    return make_double2(s * a.x, s * a.y);
}

__device__ __forceinline__ void reset_geometry(IntersectionGeometry& g) {
    g.kind = kIntersectionGeometryKindNone;
    g.point0 = make_double3(0.0, 0.0, 0.0);
    g.point1 = make_double3(0.0, 0.0, 0.0);
}

__device__ __forceinline__ double cross2(const double2& a, const double2& b) {
    return a.x * b.y - a.y * b.x;
}

__device__ __forceinline__ double orient2d(
    const double2& a,
    const double2& b,
    const double2& c
) {
    return cross2(b - a, c - a);
}

__device__ __forceinline__ double length2_sq(const double2& a) {
    return a.x * a.x + a.y * a.y;
}

__device__ __forceinline__ double length2(const double2& a) {
    return sqrt(length2_sq(a));
}

__device__ __forceinline__ double clamp01(double x) {
    return fmin(1.0, fmax(0.0, x));
}

__device__ __forceinline__ double2 triangle_vertex_uv(int index) {
    if (index == 1) {
        return make_double2(1.0, 0.0);
    }
    if (index == 2) {
        return make_double2(0.0, 1.0);
    }
    return make_double2(0.0, 0.0);
}

__device__ __forceinline__ double2 lerp_uv(const double2& a, const double2& b, double t) {
    return a + (b - a) * t;
}

__device__ __forceinline__ double3 triangle_point_from_uv(
    const double3& a,
    const double3& b,
    const double3& c,
    const double2& uv
) {
    return a + uv.x * (b - a) + uv.y * (c - a);
}

__device__ __forceinline__ TrianglePairNormalization build_triangle_pair_normalization(
    const double3& v0,
    const double3& v1,
    const double3& v2,
    const double3& u0,
    const double3& u1,
    const double3& u2
) {
    TrianglePairNormalization out;

    const double3 bbox_min = min3(
        min3(min3(v0, v1), v2),
        min3(min3(u0, u1), u2)
    );

    const double3 bbox_max = max3(
        max3(max3(v0, v1), v2),
        max3(max3(u0, u1), u2)
    );

    out.origin = 0.5 * (bbox_min + bbox_max);

    const double3 extent = bbox_max - bbox_min;
    const double extent_max = fmax(extent.x, fmax(extent.y, extent.z));

    if (isfinite(extent_max) && extent_max > 0.0) {
        out.scale = ldexp(1.0, ilogb(extent_max));
        out.inv_scale = 1.0 / out.scale;
    }

    return out;
}

__device__ __forceinline__ double3 normalize_triangle_pair_point(
    const double3& p,
    const TrianglePairNormalization& n
) {
    return (p - n.origin) * n.inv_scale;
}

__device__ __forceinline__ double plane_eval_raw_normal(
    const double3& a,
    const double3& b,
    const double3& c,
    const double3& p
) {
    return dot(cross(b - a, c - a), p - a);
}

__device__ __forceinline__ bool triangle_is_degenerate_from_normal_len(
    double normal_len,
    double area_eps
) {
    return 0.5 * normal_len <= area_eps;
}

__device__ __forceinline__ bool all_same_positive_side(
    double d0,
    double d1,
    double d2,
    double eps
) {
    return d0 > eps && d1 > eps && d2 > eps;
}

__device__ __forceinline__ bool all_same_negative_side(
    double d0,
    double d1,
    double d2,
    double eps
) {
    return d0 < -eps && d1 < -eps && d2 < -eps;
}

__device__ __forceinline__ bool all_near_zero(
    double d0,
    double d1,
    double d2,
    double eps
) {
    return fabs(d0) <= eps && fabs(d1) <= eps && fabs(d2) <= eps;
}

__device__ __forceinline__ int dominant_axis(const double3& n) {
    const double3 an = abs3(n);

    if (an.x >= an.y && an.x >= an.z) {
        return 0;
    }
    if (an.y >= an.z) {
        return 1;
    }
    return 2;
}

__device__ __forceinline__ double projected_area_scale_from_axis(
    const double3& n,
    int axis
) {
    const double n_len = length(n);
    if (n_len <= 0.0) {
        return 0.0;
    }

    const double3 an = abs3(n);

    if (axis == 0) {
        return an.x / n_len;
    }
    if (axis == 1) {
        return an.y / n_len;
    }
    return an.z / n_len;
}

__device__ __forceinline__ double2 project_drop_axis(const double3& p, int axis) {
    if (axis == 0) {
        return make_double2(p.y, p.z);
    }
    if (axis == 1) {
        return make_double2(p.x, p.z);
    }
    return make_double2(p.x, p.y);
}

__device__ __forceinline__ bool point_is_triangle_vertex(
    const double3& p,
    const double3& a,
    const double3& b,
    const double3& c,
    double eps
) {
    return length(p - a) <= eps || length(p - b) <= eps || length(p - c) <= eps;
}

__device__ __forceinline__ bool point_on_segment_3d(
    const double3& p,
    const double3& a,
    const double3& b,
    double eps
) {
    const double3 ab = b - a;
    const double3 ap = p - a;
    const double ab_len_sq = length_sq(ab);

    if (ab_len_sq <= eps * eps) {
        return length(ap) <= eps;
    }

    const double t = clampd(dot(ap, ab) / ab_len_sq, 0.0, 1.0);
    const double3 q = a + t * ab;
    return length(p - q) <= eps;
}

__device__ __forceinline__ bool point_on_triangle_boundary(
    const double3& p,
    const double3& a,
    const double3& b,
    const double3& c,
    double eps
) {
    return (
        point_on_segment_3d(p, a, b, eps) ||
        point_on_segment_3d(p, b, c, eps) ||
        point_on_segment_3d(p, c, a, eps)
    );
}

__device__ __forceinline__ bool segment_matches_triangle_boundary_edge(
    const double3& p0,
    const double3& p1,
    const double3& a,
    const double3& b,
    const double3& c,
    double eps
) {
    return (
        (point_on_segment_3d(p0, a, b, eps) && point_on_segment_3d(p1, a, b, eps)) ||
        (point_on_segment_3d(p0, b, c, eps) && point_on_segment_3d(p1, b, c, eps)) ||
        (point_on_segment_3d(p0, c, a, eps) && point_on_segment_3d(p1, c, a, eps))
    );
}

__device__ __forceinline__ void append_unique_2d(
    double2* poly,
    int& count,
    const double2& p,
    double eps
) {
    if (count > 0 && length2_sq(p - poly[count - 1]) <= eps * eps) {
        return;
    }

    if (count < kMaxClipVerts) {
        poly[count++] = p;
    }
}

__device__ __forceinline__ int compact_poly_2d(
    double2* poly,
    int count,
    double eps
) {
    if (count <= 0) {
        return 0;
    }

    int out = 0;

    for (int i = 0; i < count; ++i) {
        if (out == 0 || length2_sq(poly[i] - poly[out - 1]) > eps * eps) {
            poly[out++] = poly[i];
        }
    }

    if (out > 1 && length2_sq(poly[0] - poly[out - 1]) <= eps * eps) {
        --out;
    }

    return out;
}

__device__ bool positive_area_overlap_2d(
    double2 a0,
    double2 a1,
    double2 a2,
    double2 b0,
    double2 b1,
    double2 b2,
    double clip_eps,
    double area2_eps
) {
    double area_a = orient2d(a0, a1, a2);
    double area_b = orient2d(b0, b1, b2);

    if (fabs(area_a) <= area2_eps || fabs(area_b) <= area2_eps) {
        return false;
    }

    if (area_a < 0.0) {
        const double2 tmp = a1;
        a1 = a2;
        a2 = tmp;
    }

    if (area_b < 0.0) {
        const double2 tmp = b1;
        b1 = b2;
        b2 = tmp;
    }

    double2 poly[kMaxClipVerts];
    double2 tmp[kMaxClipVerts];

    poly[0] = a0;
    poly[1] = a1;
    poly[2] = a2;

    int poly_count = 3;

    const double2 clip[3] = {b0, b1, b2};

    for (int edge = 0; edge < 3; ++edge) {
        if (poly_count < 3) {
            return false;
        }

        const double2 c0 = clip[edge];
        const double2 c1 = clip[(edge + 1) % 3];
        const double edge_len = length2(c1 - c0);
        const double side_eps = clip_eps * fmax(edge_len, 1.0);

        int out_count = 0;

        for (int i = 0; i < poly_count; ++i) {
            const double2 curr = poly[i];
            const double2 prev = poly[(i + poly_count - 1) % poly_count];

            const double curr_side = orient2d(c0, c1, curr);
            const double prev_side = orient2d(c0, c1, prev);

            const bool curr_inside = curr_side >= -side_eps;
            const bool prev_inside = prev_side >= -side_eps;

            if (curr_inside != prev_inside) {
                const double denom = prev_side - curr_side;

                if (fabs(denom) > kTiny) {
                    const double t = clamp01(prev_side / denom);
                    append_unique_2d(tmp, out_count, prev + (curr - prev) * t, clip_eps);
                }
            }

            if (curr_inside) {
                append_unique_2d(tmp, out_count, curr, clip_eps);
            }
        }

        out_count = compact_poly_2d(tmp, out_count, clip_eps);

        for (int i = 0; i < out_count; ++i) {
            poly[i] = tmp[i];
        }

        poly_count = out_count;
    }

    poly_count = compact_poly_2d(poly, poly_count, clip_eps);

    if (poly_count < 3) {
        return false;
    }

    double area2 = 0.0;

    for (int i = 0; i < poly_count; ++i) {
        area2 += cross2(poly[i], poly[(i + 1) % poly_count]);
    }

    return fabs(area2) > area2_eps;
}

__device__ SegmentHit2D segment_intersection_2d(
    const double2& a,
    const double2& b,
    const double2& c,
    const double2& d,
    double eps
) {
    SegmentHit2D hit;

    const double2 r = b - a;
    const double2 s = d - c;

    const double r_len = length2(r);
    const double s_len = length2(s);

    if (r_len <= eps || s_len <= eps) {
        return hit;
    }

    const double denom = cross2(r, s);
    const double denom_eps = eps * fmax(r_len * s_len, 1.0);
    const double2 qmp = c - a;

    if (fabs(denom) <= denom_eps) {
        const double col_eps = eps * fmax(r_len, 1.0);

        if (fabs(cross2(qmp, r)) > col_eps) {
            return hit;
        }

        double t_c = 0.0;
        double t_d = 0.0;

        if (fabs(r.x) >= fabs(r.y)) {
            if (fabs(r.x) <= eps) {
                return hit;
            }
            t_c = (c.x - a.x) / r.x;
            t_d = (d.x - a.x) / r.x;
        } else {
            if (fabs(r.y) <= eps) {
                return hit;
            }
            t_c = (c.y - a.y) / r.y;
            t_d = (d.y - a.y) / r.y;
        }

        const double t_min_raw = fmin(t_c, t_d);
        const double t_max_raw = fmax(t_c, t_d);

        const double param_eps = eps / fmax(r_len, eps);
        const double t_min = fmax(0.0, t_min_raw);
        const double t_max = fmin(1.0, t_max_raw);

        if (t_min > t_max + param_eps) {
            return hit;
        }

        if (t_max - t_min <= param_eps) {
            hit.kind = kIntersectionGeometryKindPoint;
            hit.t0 = clamp01(0.5 * (t_min + t_max));
            hit.t1 = hit.t0;
        } else {
            hit.kind = kIntersectionGeometryKindSegment;
            hit.t0 = clamp01(t_min);
            hit.t1 = clamp01(t_max);
        }

        return hit;
    }

    const double t = cross2(qmp, s) / denom;
    const double u = cross2(qmp, r) / denom;

    const double t_eps = eps / fmax(r_len, eps);
    const double u_eps = eps / fmax(s_len, eps);

    if (
        t >= -t_eps && t <= 1.0 + t_eps &&
        u >= -u_eps && u <= 1.0 + u_eps
    ) {
        hit.kind = kIntersectionGeometryKindPoint;
        hit.t0 = clamp01(t);
        hit.t1 = hit.t0;
    }

    return hit;
}

__device__ __forceinline__ int append_unique_uv(
    double2* uvs,
    int count,
    const double2& uv,
    const double3& a,
    const double3& b,
    const double3& c,
    double eps
) {
    const double3 p = triangle_point_from_uv(a, b, c, uv);

    for (int i = 0; i < count; ++i) {
        const double3 q = triangle_point_from_uv(a, b, c, uvs[i]);
        if (length(p - q) <= eps) {
            return count;
        }
    }

    if (count < 6) {
        uvs[count++] = uv;
    }

    return count;
}

__device__ TrianglePlaneGeometry triangle_plane_intersection_geometry(
    const double3& t0,
    const double3& t1,
    const double3& t2,
    double d0,
    double d1,
    double d2,
    double plane_eps,
    double point_eps
) {
    TrianglePlaneGeometry out;

    if (fabs(d0) <= plane_eps) d0 = 0.0;
    if (fabs(d1) <= plane_eps) d1 = 0.0;
    if (fabs(d2) <= plane_eps) d2 = 0.0;

    if (d0 == 0.0 && d1 == 0.0 && d2 == 0.0) {
        return out;
    }

    const double d[3] = {d0, d1, d2};
    const double2 uv[3] = {
        triangle_vertex_uv(0),
        triangle_vertex_uv(1),
        triangle_vertex_uv(2)
    };

    double2 hits[6];
    int hit_count = 0;

    for (int i = 0; i < 3; ++i) {
        if (d[i] == 0.0) {
            hit_count = append_unique_uv(hits, hit_count, uv[i], t0, t1, t2, point_eps);
        }
    }

    const int ea[3] = {0, 1, 2};
    const int eb[3] = {1, 2, 0};

    for (int e = 0; e < 3; ++e) {
        const int i = ea[e];
        const int j = eb[e];

        if ((d[i] > 0.0 && d[j] < 0.0) || (d[i] < 0.0 && d[j] > 0.0)) {
            const double t = d[i] / (d[i] - d[j]);
            const double2 h = lerp_uv(uv[i], uv[j], t);
            hit_count = append_unique_uv(hits, hit_count, h, t0, t1, t2, point_eps);
        }
    }

    if (hit_count == 0) {
        return out;
    }

    if (hit_count == 1) {
        out.kind = kIntersectionGeometryKindPoint;
        out.uv0 = hits[0];
        out.uv1 = hits[0];
        return out;
    }

    double best_dist_sq = -1.0;
    int best_i = 0;
    int best_j = 1;

    for (int i = 0; i < hit_count; ++i) {
        const double3 pi = triangle_point_from_uv(t0, t1, t2, hits[i]);

        for (int j = i + 1; j < hit_count; ++j) {
            const double3 pj = triangle_point_from_uv(t0, t1, t2, hits[j]);
            const double d_sq = length_sq(pi - pj);

            if (d_sq > best_dist_sq) {
                best_dist_sq = d_sq;
                best_i = i;
                best_j = j;
            }
        }
    }

    if (best_dist_sq <= point_eps * point_eps) {
        out.kind = kIntersectionGeometryKindPoint;
        out.uv0 = hits[best_i];
        out.uv1 = hits[best_i];
        return out;
    }

    out.kind = kIntersectionGeometryKindSegment;
    out.uv0 = hits[best_i];
    out.uv1 = hits[best_j];
    return out;
}

__device__ bool classify_coplanar_contact(
    const double3& v0,
    const double3& v1,
    const double3& v2,
    const double3& u0,
    const double3& u1,
    const double3& u2,
    const double3& n,
    double distance_eps,
    double overlap_area_eps,
    int& semantic_kind,
    IntersectionGeometry& geometry
) {
    semantic_kind = kIntersectionKindNone;
    reset_geometry(geometry);

    const int axis = dominant_axis(n);
    const double projected_area_scale = projected_area_scale_from_axis(n, axis);

    if (projected_area_scale <= 0.0) {
        return false;
    }

    const double2 va[3] = {
        project_drop_axis(v0, axis),
        project_drop_axis(v1, axis),
        project_drop_axis(v2, axis)
    };

    const double2 ua[3] = {
        project_drop_axis(u0, axis),
        project_drop_axis(u1, axis),
        project_drop_axis(u2, axis)
    };

    const double clip_eps = kRobustEps;
    const double area2_eps = fmax(2.0 * overlap_area_eps * projected_area_scale, kTiny);

    if (positive_area_overlap_2d(
            va[0], va[1], va[2],
            ua[0], ua[1], ua[2],
            clip_eps,
            area2_eps
        )) {
        semantic_kind = kIntersectionKindCoplanarOverlap;
        geometry.kind = kIntersectionGeometryKindNone;
        return true;
    }

    const double3 vt[3] = {v0, v1, v2};

    bool have_point = false;
    double3 best_point = make_double3(0.0, 0.0, 0.0);

    bool have_segment = false;
    double3 best_seg0 = make_double3(0.0, 0.0, 0.0);
    double3 best_seg1 = make_double3(0.0, 0.0, 0.0);
    double best_seg_len_sq = -1.0;

    for (int i = 0; i < 3; ++i) {
        const int in = (i + 1) % 3;

        for (int j = 0; j < 3; ++j) {
            const int jn = (j + 1) % 3;

            const SegmentHit2D hit = segment_intersection_2d(
                va[i], va[in],
                ua[j], ua[jn],
                distance_eps
            );

            if (hit.kind == kIntersectionGeometryKindNone) {
                continue;
            }

            const double3 p0 = vt[i] + hit.t0 * (vt[in] - vt[i]);
            const double3 p1 = vt[i] + hit.t1 * (vt[in] - vt[i]);

            if (hit.kind == kIntersectionGeometryKindSegment) {
                const double seg_len_sq = length_sq(p1 - p0);

                if (seg_len_sq > best_seg_len_sq) {
                    have_segment = true;
                    best_seg_len_sq = seg_len_sq;
                    best_seg0 = p0;
                    best_seg1 = p1;
                }
            } else if (!have_point) {
                have_point = true;
                best_point = p0;
            }
        }
    }

    if (have_segment && best_seg_len_sq > distance_eps * distance_eps) {
        geometry.kind = kIntersectionGeometryKindSegment;
        geometry.point0 = best_seg0;
        geometry.point1 = best_seg1;

        const bool shared0 =
            point_is_triangle_vertex(best_seg0, v0, v1, v2, distance_eps) &&
            point_is_triangle_vertex(best_seg0, u0, u1, u2, distance_eps);

        const bool shared1 =
            point_is_triangle_vertex(best_seg1, v0, v1, v2, distance_eps) &&
            point_is_triangle_vertex(best_seg1, u0, u1, u2, distance_eps);

        semantic_kind = (shared0 && shared1)
            ? kIntersectionKindSharedFeature
            : kIntersectionKindBoundaryOnly;

        return true;
    }

    if (have_point) {
        geometry.kind = kIntersectionGeometryKindPoint;
        geometry.point0 = best_point;
        geometry.point1 = best_point;

        const bool shared =
            point_is_triangle_vertex(best_point, v0, v1, v2, distance_eps) &&
            point_is_triangle_vertex(best_point, u0, u1, u2, distance_eps);

        semantic_kind = shared
            ? kIntersectionKindSharedFeature
            : kIntersectionKindBoundaryOnly;

        return true;
    }

    return false;
}

__device__ bool combine_triangle_plane_geometries(
    const TrianglePlaneGeometry& ga,
    const TrianglePlaneGeometry& gb,
    const double3& v0,
    const double3& v1,
    const double3& v2,
    const double3& u0,
    const double3& u1,
    const double3& u2,
    const double3& n1,
    const double3& n2,
    double eps,
    IntersectionGeometry& geometry
) {
    reset_geometry(geometry);

    if (ga.kind == kIntersectionGeometryKindNone || gb.kind == kIntersectionGeometryKindNone) {
        return false;
    }

    const double3 a0 = triangle_point_from_uv(v0, v1, v2, ga.uv0);
    const double3 a1 = ga.kind == kIntersectionGeometryKindPoint
        ? a0
        : triangle_point_from_uv(v0, v1, v2, ga.uv1);

    const double3 b0 = triangle_point_from_uv(u0, u1, u2, gb.uv0);
    const double3 b1 = gb.kind == kIntersectionGeometryKindPoint
        ? b0
        : triangle_point_from_uv(u0, u1, u2, gb.uv1);

    if (ga.kind == kIntersectionGeometryKindPoint && gb.kind == kIntersectionGeometryKindPoint) {
        if (length(a0 - b0) <= eps) {
            const double3 p = 0.5 * (a0 + b0);
            geometry.kind = kIntersectionGeometryKindPoint;
            geometry.point0 = p;
            geometry.point1 = p;
            return true;
        }
        return false;
    }

    if (ga.kind == kIntersectionGeometryKindPoint && gb.kind == kIntersectionGeometryKindSegment) {
        if (point_on_segment_3d(a0, b0, b1, eps)) {
            geometry.kind = kIntersectionGeometryKindPoint;
            geometry.point0 = a0;
            geometry.point1 = a0;
            return true;
        }
        return false;
    }

    if (ga.kind == kIntersectionGeometryKindSegment && gb.kind == kIntersectionGeometryKindPoint) {
        if (point_on_segment_3d(b0, a0, a1, eps)) {
            geometry.kind = kIntersectionGeometryKindPoint;
            geometry.point0 = b0;
            geometry.point1 = b0;
            return true;
        }
        return false;
    }

    const double n1_len = length(n1);
    const double n2_len = length(n2);

    if (n1_len <= 0.0 || n2_len <= 0.0) {
        return false;
    }

    const double3 dir_raw = cross(n1 / n1_len, n2 / n2_len);
    const double dir_len = length(dir_raw);

    if (dir_len <= 1.0e-14) {
        return false;
    }

    const double3 dir = dir_raw / dir_len;
    const double3 origin = a0;

    const double ta0 = dot(a0 - origin, dir);
    const double ta1 = dot(a1 - origin, dir);
    const double tb0 = dot(b0 - origin, dir);
    const double tb1 = dot(b1 - origin, dir);

    const double a_min = fmin(ta0, ta1);
    const double a_max = fmax(ta0, ta1);
    const double b_min = fmin(tb0, tb1);
    const double b_max = fmax(tb0, tb1);

    double t_min = fmax(a_min, b_min);
    double t_max = fmin(a_max, b_max);

    if (t_min > t_max + eps) {
        return false;
    }

    if (t_min > t_max) {
        const double t_mid = 0.5 * (t_min + t_max);
        t_min = t_mid;
        t_max = t_mid;
    }

    const double3 p0 = origin + t_min * dir;
    const double3 p1 = origin + t_max * dir;

    if (
        !point_on_segment_3d(p0, a0, a1, eps) ||
        !point_on_segment_3d(p0, b0, b1, eps)
    ) {
        return false;
    }

    if (length(p1 - p0) <= eps) {
        const double3 p = 0.5 * (p0 + p1);
        geometry.kind = kIntersectionGeometryKindPoint;
        geometry.point0 = p;
        geometry.point1 = p;
        return true;
    }

    if (
        !point_on_segment_3d(p1, a0, a1, eps) ||
        !point_on_segment_3d(p1, b0, b1, eps)
    ) {
        return false;
    }

    geometry.kind = kIntersectionGeometryKindSegment;
    geometry.point0 = p0;
    geometry.point1 = p1;
    return true;
}

__device__ __forceinline__ double triangle_plane_penetration_width(
    double d0,
    double d1,
    double d2,
    double plane_eps,
    double normal_len
) {
    double min_pos = 1.0e300;
    double min_neg = 1.0e300;

    bool has_pos = false;
    bool has_neg = false;

    const double d[3] = {d0, d1, d2};

    for (int i = 0; i < 3; ++i) {
        if (d[i] > plane_eps) {
            has_pos = true;
            min_pos = fmin(min_pos, d[i]);
        } else if (d[i] < -plane_eps) {
            has_neg = true;
            min_neg = fmin(min_neg, -d[i]);
        }
    }

    if (!(has_pos && has_neg) || normal_len <= 0.0) {
        return 0.0;
    }

    return fmin(min_pos, min_neg) / normal_len;
}

__device__ bool classify_noncoplanar_geometry(
    const double3& v0,
    const double3& v1,
    const double3& v2,
    const double3& u0,
    const double3& u1,
    const double3& u2,
    const IntersectionGeometry& local_geometry,
    double eps,
    int& semantic_kind
) {
    semantic_kind = kIntersectionKindNone;

    if (local_geometry.kind == kIntersectionGeometryKindPoint) {
        const double3 p = local_geometry.point0;

        const bool boundary_a = point_on_triangle_boundary(p, v0, v1, v2, eps);
        const bool boundary_b = point_on_triangle_boundary(p, u0, u1, u2, eps);

        if (boundary_a && boundary_b) {
            const bool shared =
                point_is_triangle_vertex(p, v0, v1, v2, eps) &&
                point_is_triangle_vertex(p, u0, u1, u2, eps);

            semantic_kind = shared
                ? kIntersectionKindSharedFeature
                : kIntersectionKindBoundaryOnly;
        } else {
            semantic_kind = kIntersectionKindInterior;
        }

        return true;
    }

    if (local_geometry.kind == kIntersectionGeometryKindSegment) {
        const double3 p0 = local_geometry.point0;
        const double3 p1 = local_geometry.point1;

        const bool boundary_a = segment_matches_triangle_boundary_edge(p0, p1, v0, v1, v2, eps);
        const bool boundary_b = segment_matches_triangle_boundary_edge(p0, p1, u0, u1, u2, eps);

        if (boundary_a && boundary_b) {
            const bool shared0 =
                point_is_triangle_vertex(p0, v0, v1, v2, eps) &&
                point_is_triangle_vertex(p0, u0, u1, u2, eps);

            const bool shared1 =
                point_is_triangle_vertex(p1, v0, v1, v2, eps) &&
                point_is_triangle_vertex(p1, u0, u1, u2, eps);

            semantic_kind = (shared0 && shared1)
                ? kIntersectionKindSharedFeature
                : kIntersectionKindBoundaryOnly;
        } else {
            semantic_kind = kIntersectionKindInterior;
        }

        return true;
    }

    return false;
}

__device__ __forceinline__ bool should_emit_semantic_kind(
    int semantic_kind,
    double tolerance
) {
    if (semantic_kind == kIntersectionKindSharedFeature) {
        return false;
    }

    if (semantic_kind == kIntersectionKindBoundaryOnly) {
        return tolerance <= 0.0;
    }

    if (semantic_kind == kIntersectionKindCoplanarOverlap) {
        return true;
    }

    if (semantic_kind == kIntersectionKindInterior) {
        return true;
    }

    return false;
}
__device__ bool triangles_intersect(
    const double3& wv0,
    const double3& wv1,
    const double3& wv2,
    const double3& wu0,
    const double3& wu1,
    const double3& wu2,
    double tolerance,
    double distance_eps,
    double area_eps
) {
    const TrianglePairNormalization normalization = build_triangle_pair_normalization(
        wv0, wv1, wv2,
        wu0, wu1, wu2
    );

    const double local_distance_eps = fmax(distance_eps * normalization.inv_scale, kRobustEps);
    const double local_tolerance = tolerance * normalization.inv_scale;
    const double local_area_eps = area_eps * normalization.inv_scale * normalization.inv_scale;

    const double local_overlap_area_eps = fmax(
        local_area_eps,
        local_tolerance * local_tolerance
    );

    const double3 v0 = normalize_triangle_pair_point(wv0, normalization);
    const double3 v1 = normalize_triangle_pair_point(wv1, normalization);
    const double3 v2 = normalize_triangle_pair_point(wv2, normalization);

    const double3 u0 = normalize_triangle_pair_point(wu0, normalization);
    const double3 u1 = normalize_triangle_pair_point(wu1, normalization);
    const double3 u2 = normalize_triangle_pair_point(wu2, normalization);

    const double3 n1 = cross(v1 - v0, v2 - v0);
    const double3 n2 = cross(u1 - u0, u2 - u0);

    const double n1_len = length(n1);
    const double n2_len = length(n2);

    if (
        triangle_is_degenerate_from_normal_len(n1_len, local_area_eps) ||
        triangle_is_degenerate_from_normal_len(n2_len, local_area_eps)
    ) {
        return false;
    }

    const double plane_eps_a = local_distance_eps * n1_len;
    const double plane_eps_b = local_distance_eps * n2_len;

    const double db0 = plane_eval_raw_normal(v0, v1, v2, u0);
    const double db1 = plane_eval_raw_normal(v0, v1, v2, u1);
    const double db2 = plane_eval_raw_normal(v0, v1, v2, u2);

    const double da0 = plane_eval_raw_normal(u0, u1, u2, v0);
    const double da1 = plane_eval_raw_normal(u0, u1, u2, v1);
    const double da2 = plane_eval_raw_normal(u0, u1, u2, v2);

    /*
        Plane-side rejection.

        This is the main triangle-triangle rejection test. No SAT pre-pass is
        needed. If all vertices of either triangle are strictly on one side of
        the other triangle's plane, there is no intersection.
    */
    if (
        all_same_positive_side(db0, db1, db2, plane_eps_a) ||
        all_same_negative_side(db0, db1, db2, plane_eps_a) ||
        all_same_positive_side(da0, da1, da2, plane_eps_b) ||
        all_same_negative_side(da0, da1, da2, plane_eps_b)
    ) {
        return false;
    }

    const bool coplanar =
        all_near_zero(db0, db1, db2, plane_eps_a) &&
        all_near_zero(da0, da1, da2, plane_eps_b);

    if (coplanar) {
        const double3 n = n1_len >= n2_len ? n1 : n2;

        IntersectionGeometry local_geometry;
        int local_kind = kIntersectionKindNone;

        if (!classify_coplanar_contact(
                v0, v1, v2,
                u0, u1, u2,
                n,
                local_distance_eps,
                local_overlap_area_eps,
                local_kind,
                local_geometry
            )) {
            return false;
        }

        return should_emit_semantic_kind(local_kind, tolerance);
    }

    /*
        Non-coplanar case:
        cut each triangle by the other triangle's plane, then intersect the two
        resulting line segments.
    */
    const TrianglePlaneGeometry geom_a = triangle_plane_intersection_geometry(
        v0, v1, v2,
        da0, da1, da2,
        plane_eps_b,
        local_distance_eps
    );

    const TrianglePlaneGeometry geom_b = triangle_plane_intersection_geometry(
        u0, u1, u2,
        db0, db1, db2,
        plane_eps_a,
        local_distance_eps
    );

    IntersectionGeometry local_geometry;

    if (!combine_triangle_plane_geometries(
            geom_a,
            geom_b,
            v0, v1, v2,
            u0, u1, u2,
            n1,
            n2,
            local_distance_eps,
            local_geometry
        )) {
        return false;
    }

    int local_kind = kIntersectionKindNone;

    if (!classify_noncoplanar_geometry(
            v0, v1, v2,
            u0, u1, u2,
            local_geometry,
            local_distance_eps,
            local_kind
        )) {
        return false;
    }

    if (!should_emit_semantic_kind(local_kind, tolerance)) {
        return false;
    }

    if (local_kind == kIntersectionKindInterior && local_tolerance > 0.0) {
        const double width_a = triangle_plane_penetration_width(
            db0, db1, db2,
            plane_eps_a,
            n1_len
        );

        const double width_b = triangle_plane_penetration_width(
            da0, da1, da2,
            plane_eps_b,
            n2_len
        );

        const double width =
            width_a > 0.0 && width_b > 0.0
                ? fmin(width_a, width_b)
                : fmax(width_a, width_b);

        if (width <= local_tolerance) {
            return false;
        }
    }

    return true;
}

__device__ bool tri_bbox_intersect(
    const double3& tri0,
    const double3& tri1,
    const double3& tri2,
    const double3& bb_min,
    const double3& bb_max,
    double eps
) {
    const double3 tri_min = min3(min3(tri0, tri1), tri2);
    const double3 tri_max = max3(max3(tri0, tri1), tri2);

    return !(
        tri_min.x > bb_max.x + eps || tri_max.x < bb_min.x - eps ||
        tri_min.y > bb_max.y + eps || tri_max.y < bb_min.y - eps ||
        tri_min.z > bb_max.z + eps || tri_max.z < bb_min.z - eps
    );
}

__global__ void count_triangle_pairs_kernel(
    int n_faces,
    const double3* __restrict__ triangles,
    const int3* __restrict__ nodes,
    const int2* __restrict__ ranges,
    const double3* __restrict__ bbox,
    const double3* __restrict__ sorted_triangles,
    const int64_t* __restrict__ orig_idx,
    double tolerance,
    double distance_eps,
    double area_eps,
    const bool* __restrict__ added,
    int64_t* __restrict__ counts,
    int64_t* __restrict__ first_hit
) {
    const int face_idx = global_idx();

    if (face_idx >= n_faces) {
        return;
    }

    const double3 v0 = triangles[face_idx * 3 + 0];
    const double3 v1 = triangles[face_idx * 3 + 1];
    const double3 v2 = triangles[face_idx * 3 + 2];

    int stack[kStackSize];
    stack[0] = 0;

    int stack_size = 1;
    int node = 0;
    int count = 0;
    int first = -1;

    do {
        const int left = nodes[node].x;
        const int right = nodes[node].y;

        bool left_overlap = false;

        if (left >= 0) {
            left_overlap = tri_bbox_intersect(
                v0, v1, v2,
                bbox[left * 2 + 0],
                bbox[left * 2 + 1],
                distance_eps
            );
        }

        bool right_overlap = false;

        if (right >= 0) {
            right_overlap = tri_bbox_intersect(
                v0, v1, v2,
                bbox[right * 2 + 0],
                bbox[right * 2 + 1],
                distance_eps
            );
        }

        if (left < 0 && right < 0) {
            const int begin = ranges[node].x;
            const int end = ranges[node].y;

            for (int k = begin; k <= end; ++k) {
                const int other = static_cast<int>(orig_idx[k]);

                if (other <= face_idx) {
                    continue;
                }

                const double3 u0 = sorted_triangles[k * 3 + 0];
                const double3 u1 = sorted_triangles[k * 3 + 1];
                const double3 u2 = sorted_triangles[k * 3 + 2];

                if (triangles_intersect(
                        v0, v1, v2,
                        u0, u1, u2,
                        tolerance,
                        distance_eps,
                        area_eps
                    )) {
                    ++count;
                    // Keep the first violation in traversal order. Old-only pairs
                    // are counted for the report but never reject a repair.
                    if (first < 0 && (added[face_idx] || added[other])) first = other;
                }
            }
        }

        if (!left_overlap && !right_overlap) {
            node = stack[--stack_size];
        } else {
            node = left_overlap ? left : right;

            if (left_overlap && right_overlap && stack_size < kStackSize) {
                stack[stack_size++] = right;
            }
        }
    } while (stack_size > 0);

    counts[face_idx] = count;
    first_hit[face_idx] = first;
}

void check_triangles(torch::Tensor triangles) {
    CHECK_CUDA(triangles);
    CHECK_CONTIGUOUS(triangles);
    CHECK_FLOAT64(triangles);

    TORCH_CHECK(
        triangles.dim() == 3 && triangles.size(1) == 3 && triangles.size(2) == 3,
        "triangles must have shape (N, 3, 3)"
    );
}

} // namespace

std::vector<torch::Tensor> audit_intersections(
    torch::Tensor triangles, torch::Tensor added, double epsilon
) {
    check_triangles(triangles);
    const int64_t n_faces = triangles.size(0);
    TORCH_CHECK(added.device() == triangles.device() && added.scalar_type() == torch::kBool &&
                added.is_contiguous() && added.dim() == 1 && added.size(0) == n_faces,
                "expected one boolean flag per triangle on the same device");
    TORCH_CHECK(epsilon >= 0.0, "epsilon must be non-negative");
    const c10::cuda::CUDAGuard guard(triangles.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto long_opts = torch::TensorOptions()
        .dtype(torch::kInt64)
        .device(triangles.device());

    auto counts = torch::zeros({n_faces}, long_opts);
    auto first_hit = torch::full({n_faces}, -1, long_opts);
    if (n_faces < 2) return {counts, first_hit};

    BVH tree = build_tri_bvh(triangles, stream);
    auto sorted_triangles = triangles
        .index_select(0, tree.orig_idx)
        .contiguous()
        .view({-1, 3});

    auto flat_triangles = triangles.view({-1, 3});

    count_triangle_pairs_kernel<<<(n_faces + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<int>(n_faces),
        reinterpret_cast<double3*>(flat_triangles.data_ptr<double>()),
        reinterpret_cast<int3*>(tree.nodes.data_ptr<int>()),
        reinterpret_cast<int2*>(tree.ranges.data_ptr<int>()),
        reinterpret_cast<double3*>(tree.bbox.data_ptr<double>()),
        reinterpret_cast<double3*>(sorted_triangles.data_ptr<double>()),
        tree.orig_idx.data_ptr<int64_t>(),
        epsilon, epsilon, epsilon * epsilon,
        added.data_ptr<bool>(), counts.data_ptr<int64_t>(), first_hit.data_ptr<int64_t>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {counts, first_hit};
}

void bind_intersection_ops(pybind11::module_& module) {
    module.def("audit_intersections", &audit_intersections,
               "Count intersecting pairs and find the first pair involving a proposed face");
}
