#include "repair.h"

#include "bvh.h"

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <array>
#include <climits>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

#define CHECK_CUDA(x) TORCH_CHECK((x).is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK((x).is_contiguous(), #x " must be contiguous")
#define CHECK_FLOAT64(x) TORCH_CHECK((x).dtype() == torch::kFloat64, #x " must be float64")
#define CHECK_INT64(x) TORCH_CHECK((x).dtype() == torch::kInt64, #x " must be int64")

constexpr int kThreads = 128;
constexpr int kStackSize = 128;
constexpr double kRayDetEps = 1e-24;
constexpr double kRayDistEps = 1e-15;
constexpr double kRayNormalLenEps = 1e-30;
constexpr double kRayBBoxPad = 1e-12;

__host__ __device__ inline bool bbox_overlap(
    const double3& a_min,
    const double3& a_max,
    const double3& b_min,
    const double3& b_max
) {
    return !(
        a_min.x > b_max.x || a_max.x < b_min.x ||
        a_min.y > b_max.y || a_max.y < b_min.y ||
        a_min.z > b_max.z || a_max.z < b_min.z
    );
}


__device__ bool find_ray_tri_point(
    const double3& ray_o,
    const double3& ray_d,
    const double3& v0,
    const double3& v1,
    const double3& v2,
    double& dist,
    double3& normal
) {
    const double ax = fabs(ray_d.x);
    const double ay = fabs(ray_d.y);
    const double az = fabs(ray_d.z);
    int kz = az > ay ? (az > ax ? 2 : 0) : (ay > ax ? 1 : 0);
    int kx;
    int ky;
    if ((&ray_d.x)[kz] > 0.0) {
        kx = (kz + 1) % 3;
        ky = (kz + 2) % 3;
    } else {
        kx = (kz + 2) % 3;
        ky = (kz + 1) % 3;
    }

    const double sz = 1.0 / (&ray_d.x)[kz];
    const double sx = (&ray_d.x)[kx] * sz;
    const double sy = (&ray_d.x)[ky] * sz;

    const double3 a = v0 - ray_o;
    const double3 b = v1 - ray_o;
    const double3 c = v2 - ray_o;

    const double axp = (&a.x)[kx] - sx * (&a.x)[kz];
    const double ayp = (&a.x)[ky] - sy * (&a.x)[kz];
    const double bxp = (&b.x)[kx] - sx * (&b.x)[kz];
    const double byp = (&b.x)[ky] - sy * (&b.x)[kz];
    const double cxp = (&c.x)[kx] - sx * (&c.x)[kz];
    const double cyp = (&c.x)[ky] - sy * (&c.x)[kz];

    const double u = cxp * byp - cyp * bxp;
    const double v = axp * cyp - ayp * cxp;
    const double w = bxp * ayp - byp * axp;
    if ((u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0)) {
        return false;
    }

    const double coord_scale = fmax(
        fmax(fabs(axp), fabs(ayp)),
        fmax(
            fmax(fabs(bxp), fabs(byp)),
            fmax(fabs(cxp), fabs(cyp))
        )
    );
    const double det_eps = fmax(coord_scale * coord_scale * 1e-12, kRayDetEps);
    const double det = u + v + w;
    if (fabs(det) < det_eps) {
        return false;
    }
    const double azp = (&a.x)[kz] * sz;
    const double bzp = (&b.x)[kz] * sz;
    const double czp = (&c.x)[kz] * sz;
    dist = (u * azp + v * bzp + w * czp) / det;
    if (dist < kRayDistEps) {
        return false;
    }

    normal = cross(v1 - v0, v2 - v0);
    const double normal_len = length(normal);
    normal = normal_len > fmax(det_eps, kRayNormalLenEps) ? normal / normal_len : make_double3(0.0, 0.0, 1.0);
    return true;
}

__device__ bool ray_bbox_hit(
    const double3& p,
    const double3& d,
    const double3& bb_min,
    const double3& bb_max,
    double max_dist
) {
    const double3 padded_min = bb_min - make_double3_scalar(kRayBBoxPad);
    const double3 padded_max = bb_max + make_double3_scalar(kRayBBoxPad);
    double txmin, txmax, tymin, tymax, tzmin, tzmax;

    double divx = 1 / d.x;
    if(divx >= 0){
        txmin = (padded_min.x - p.x) * divx;
        txmax = (padded_max.x - p.x) * divx;
    } else {
        txmin = (padded_max.x - p.x) * divx;
        txmax = (padded_min.x - p.x) * divx;
    }

    double divy = 1 / d.y;
    if(divy >= 0){
        tymin = (padded_min.y - p.y) * divy;
        tymax = (padded_max.y - p.y) * divy;
    } else {
        tymin = (padded_max.y - p.y) * divy;
        tymax = (padded_min.y - p.y) * divy;
    }

    double divz = 1 / d.z;
    if(divz >= 0){
        tzmin = (padded_min.z - p.z) * divz;
        tzmax = (padded_max.z - p.z) * divz;
    } else {
        tzmin = (padded_max.z - p.z) * divz;
        tzmax = (padded_min.z - p.z) * divz;
    }


    if((txmin > tymax) || (tymin > txmax)) return false;

    if(tymin > txmin) txmin = tymin;
    if(tymax < txmax) txmax = tymax;
    if((txmin > tzmax) || (tzmin > txmax)) return false;

    if(tzmin > txmin) txmin = tzmin;
    if(tzmax < txmax) txmax = tzmax;

    return (txmax >= 0.0) && (txmin <= max_dist);
}

__device__ __forceinline__ double3 offset_reflected_origin(
    const double3& hit_point,
    const double3& face_point,
    const double3& face_normal,
    double offset
) {
    double3 bias = face_point - hit_point;
    bias = bias - dot(bias, face_normal) * face_normal;
    const double bias_len = length(bias);
    if (bias_len > 1e-15) {
        return hit_point + offset * face_normal + (1e-3 * offset) * (bias / bias_len);
    }
    return hit_point + offset * face_normal;
}

__device__ __forceinline__ bool ray_nearest_hit_bvh(
    const double3& ray_origin,
    const double3& ray_dir,
    const int3* __restrict__ nodes,
    const int2* __restrict__ ranges,
    const double3* __restrict__ bbox,
    const double3* __restrict__ sorted_triangles,
    const int64_t* __restrict__ orig_idx,
    int ignore_face,
    double max_distance,
    double& best_t,
    int& best_slot
) {
    int stack[kStackSize]; stack[0] = 0; int stack_size = 1;
    int node = 0;
    best_t = max_distance;
    best_slot = -1;

    do {

        const int left = nodes[node].x;
        const int right = nodes[node].y;
        
        bool left_overlap = false;
        if (left >= 0){
            left_overlap = ray_bbox_hit(ray_origin, ray_dir, bbox[left * 2 + 0], bbox[left * 2 + 1], best_t);
        }

        bool right_overlap = false;
        if (right >= 0){
            right_overlap = ray_bbox_hit(ray_origin, ray_dir, bbox[right * 2 + 0], bbox[right * 2 + 1], best_t);
        }

        if (left < 0 && right < 0) {
            const int begin = ranges[node].x;
            const int end = ranges[node].y;
            for (int k = begin; k <= end; ++k) {
                const int face_idx = static_cast<int>(orig_idx[k]);
                if (face_idx == ignore_face) {
                    continue;
                }
                double t = best_t;
                double3 normal;
                if (!find_ray_tri_point(
                    ray_origin,
                    ray_dir,
                    sorted_triangles[k * 3 + 0],
                    sorted_triangles[k * 3 + 1],
                    sorted_triangles[k * 3 + 2],
                    t,
                    normal
                )) {
                    continue;
                }
                if (t < best_t) {
                    best_t = t;
                    best_slot = k;
                }
            }
        }


        if (!left_overlap && !right_overlap) {
            node = stack[--stack_size];
        } else {
            node = left_overlap ? left : right;
            if(left_overlap && right_overlap && stack_size < kStackSize) {
                stack[stack_size++] = right;
            } 
        }


    } while (stack_size > 0);

    return best_slot >= 0;
}

__global__ void trace_mesh_rays_kernel(
    int n_rays,
    const int3* __restrict__ nodes,
    const int2* __restrict__ ranges,
    const double3* __restrict__ bbox,
    const double3* __restrict__ sorted_triangles,
    const int64_t* __restrict__ orig_idx,
    const double3* __restrict__ ray_origins,
    const double3* __restrict__ ray_dirs,
    const int64_t* __restrict__ ignore_faces,
    double offset,
    double max_distance,
    int max_bounces,
    bool* __restrict__ survived
) {
    const int idx = global_idx();
    if (idx >= n_rays) {
        return;
    }

    double3 origin = ray_origins[idx];
    double3 direction = normalize(ray_dirs[idx]);
    double remaining = max_distance;
    int ignore_face = static_cast<int>(ignore_faces[idx]);
    bool escaped = false;

    for (int bounce = 0; bounce <= max_bounces; ++bounce) {
        double t = remaining;
        int hit_slot = -1;
        if (!ray_nearest_hit_bvh(
            origin,
            direction,
            nodes,
            ranges,
            bbox,
            sorted_triangles,
            orig_idx,
            ignore_face,
            remaining,
            t,
            hit_slot
        )) {
            escaped = true;
            break;
        }

        remaining -= t;
        if (remaining <= 0.0) {
            escaped = true;
            break;
        }
        if (bounce == max_bounces) {
            escaped = false;
            break;
        }

        const double3 hit_point = origin + t * direction;
        const double3 tri0 = sorted_triangles[hit_slot * 3 + 0];
        const double3 tri1 = sorted_triangles[hit_slot * 3 + 1];
        const double3 tri2 = sorted_triangles[hit_slot * 3 + 2];
        const double3 face_point = 0.5 * tri0 + 0.375 * tri1 + 0.125 * tri2;
        double3 normal = cross(tri1 - tri0, tri2 - tri0);
        const double normal_len = length(normal);
        normal = normal_len > kRayNormalLenEps ? normal / normal_len : make_double3(0.0, 0.0, 1.0);
        if (dot(normal, direction) > 0.0) {
            normal = -normal;
        }
        direction = normalize(direction - 2.0 * dot(direction, normal) * normal);
        if (length(direction) < 1e-15) {
            escaped = false;
            break;
        }
        origin = offset_reflected_origin(hit_point, face_point, normal, offset);
        ignore_face = static_cast<int>(orig_idx[hit_slot]);
    }

    survived[idx] = escaped;
}

void check_points(torch::Tensor points) {
    CHECK_CUDA(points);
    CHECK_CONTIGUOUS(points);
    CHECK_FLOAT64(points);
    TORCH_CHECK(points.dim() == 2 && points.size(1) == 3, "points must have shape (N, 3)");
}

void check_triangles(torch::Tensor triangles) {
    CHECK_CUDA(triangles);
    CHECK_CONTIGUOUS(triangles);
    CHECK_FLOAT64(triangles);
    TORCH_CHECK(triangles.dim() == 3 && triangles.size(1) == 3 && triangles.size(2) == 3, "triangles must have shape (N, 3, 3)");
}

void check_index(torch::Tensor index) {
    CHECK_CUDA(index);
    CHECK_CONTIGUOUS(index);
    CHECK_INT64(index);
}



template <typename index_t>
__global__ void boundary_build_edge_keys_kernel(
    int64_t n_faces,
    const index_t* __restrict__ faces,
    int64_t* __restrict__ edge_keys
) {
    const int64_t r = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t n_records = n_faces * 3;
    if (r >= n_records) return;
    const int64_t f = r / 3;
    const int e = static_cast<int>(r - f * 3);
    const int64_t u = static_cast<int64_t>(faces[f * 3 + e]);
    const int64_t v = static_cast<int64_t>(faces[f * 3 + ((e + 1) % 3)]);
    if (u == v) {
        edge_keys[r] = -1;
        return;
    }
    const int64_t a = u < v ? u : v;
    const int64_t b = u < v ? v : u;
    edge_keys[r] = (a << 32) | b;
}

template <typename index_t>
__global__ void boundary_write_directed_edges_kernel(
    int64_t n_boundary,
    const int64_t* __restrict__ face_edges,
    const index_t* __restrict__ faces,
    int64_t* __restrict__ boundary_edges
) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_boundary) return;
    const int64_t r = face_edges[i];
    const int64_t f = r / 3;
    const int e = static_cast<int>(r - f * 3);
    boundary_edges[i * 2 + 0] = static_cast<int64_t>(faces[f * 3 + e]);
    boundary_edges[i * 2 + 1] = static_cast<int64_t>(faces[f * 3 + ((e + 1) % 3)]);
}


} 

torch::Tensor trace_mesh_rays_cuda(
    torch::Tensor triangles,
    torch::Tensor ray_origins,
    torch::Tensor ray_dirs,
    torch::Tensor ignore_faces,
    double offset,
    double max_distance,
    int64_t max_bounces
) {
    check_triangles(triangles);
    check_points(ray_origins);
    check_points(ray_dirs);
    check_index(ignore_faces);
   
    TORCH_CHECK(ignore_faces.dim() == 1 && ignore_faces.size(0) == ray_origins.size(0), "ignore_faces must have shape (R,)");
    TORCH_CHECK(ray_dirs.size(0) == ray_origins.size(0), "ray_origins and ray_dirs must have matching length");
    TORCH_CHECK(offset >= 0.0, "offset must be non-negative");
    TORCH_CHECK(max_distance > 0.0, "max_distance must be positive");
    TORCH_CHECK(max_bounces >= 0, "max_bounces must be non-negative");
    TORCH_CHECK(
        triangles.device() == ray_origins.device() &&
        triangles.device() == ray_dirs.device() &&
        triangles.device() == ignore_faces.device(),
        "all ray-tracing inputs must be on the same CUDA device"
    );
    const c10::cuda::CUDAGuard device_guard(triangles.device());
    const auto stream = at::cuda::getCurrentCUDAStream();

    const int64_t n_rays = ray_origins.size(0);
    auto bool_opts = torch::TensorOptions().dtype(torch::kBool).device(ray_origins.device());
    if (n_rays == 0 || triangles.size(0) == 0) {
        return torch::ones({n_rays}, bool_opts);
    }

    auto tri_contig = triangles.contiguous();
    auto origins_contig = ray_origins.contiguous();
    auto dirs_contig = ray_dirs.contiguous();
    auto ignore_contig = ignore_faces.contiguous();

    BVH tree = build_tri_bvh(tri_contig, stream);
    auto sorted_triangles = tri_contig.index_select(0, tree.orig_idx).contiguous().view({-1, 3});
    auto survived = torch::zeros({n_rays}, bool_opts);
    trace_mesh_rays_kernel<<<
        (n_rays + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        static_cast<int>(n_rays),
        reinterpret_cast<int3*>(tree.nodes.data_ptr<int>()),
        reinterpret_cast<int2*>(tree.ranges.data_ptr<int>()),
        reinterpret_cast<double3*>(tree.bbox.data_ptr<double>()),
        reinterpret_cast<double3*>(sorted_triangles.data_ptr<double>()),
        tree.orig_idx.data_ptr<int64_t>(),
        reinterpret_cast<double3*>(origins_contig.data_ptr<double>()),
        reinterpret_cast<double3*>(dirs_contig.data_ptr<double>()),
        ignore_contig.data_ptr<int64_t>(),
        offset,
        max_distance,
        static_cast<int>(max_bounces),
        survived.data_ptr<bool>()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return survived;
}

torch::Tensor boundary_edges_cuda(torch::Tensor faces) {
    CHECK_CUDA(faces);
    CHECK_CONTIGUOUS(faces);
    TORCH_CHECK(
        faces.dtype() == torch::kInt32 || faces.dtype() == torch::kInt64,
        "faces must be int32 or int64"
    );
    TORCH_CHECK(faces.dim() == 2 && faces.size(1) == 3, "faces must have shape (F, 3)");
    const c10::cuda::CUDAGuard device_guard(faces.device());

    const int64_t n_faces = faces.size(0);
    auto long_opts = torch::TensorOptions().dtype(torch::kInt64).device(faces.device());
    if (n_faces == 0) return torch::empty({0, 2}, long_opts);
    TORCH_CHECK(n_faces <= std::numeric_limits<int64_t>::max() / 3, "too many faces");

    const auto min_index = faces.min().item<int64_t>();
    const auto max_index = faces.max().item<int64_t>();
    TORCH_CHECK(min_index >= 0, "faces contain negative vertex indices");
    TORCH_CHECK(max_index < (1LL << 31), "boundary edge packing requires vertex ids < 2**31");

    const int64_t n_records = n_faces * 3;
    auto edge_keys = torch::empty({n_records}, long_opts);
    const int threads = 256;
    const int blocks = static_cast<int>((n_records + threads - 1) / threads);
    const auto stream = at::cuda::getCurrentCUDAStream();
    if (faces.dtype() == torch::kInt32) {
        boundary_build_edge_keys_kernel<<<blocks, threads, 0, stream>>>(
            n_faces, faces.data_ptr<int32_t>(), edge_keys.data_ptr<int64_t>()
        );
    } else {
        boundary_build_edge_keys_kernel<<<blocks, threads, 0, stream>>>(
            n_faces, faces.data_ptr<int64_t>(), edge_keys.data_ptr<int64_t>()
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    // The permutation is retained so the one incident face supplies the
    // boundary edge's original winding.  Singleton runs are true boundary
    // edges; non-manifold runs (count > 2) are deliberately not holes.
    auto sort_result = torch::sort(edge_keys);
    auto sorted_keys = std::get<0>(sort_result);
    auto order = std::get<1>(sort_result);
    auto singleton = torch::ones({n_records}, torch::TensorOptions().dtype(torch::kBool).device(faces.device()));
    if (n_records > 1) {
        auto different = sorted_keys.slice(0, 1).ne(sorted_keys.slice(0, 0, n_records - 1));
        singleton.slice(0, 1).logical_and_(different);
        singleton.slice(0, 0, n_records - 1).logical_and_(different);
    }
    singleton.logical_and_(sorted_keys.ge(0));
    auto boundary_face_edges = order.index({singleton}).contiguous();
    const int64_t n_boundary = boundary_face_edges.size(0);
    auto out = torch::empty({n_boundary, 2}, long_opts);
    if (n_boundary == 0) return out;

    const int boundary_blocks = static_cast<int>((n_boundary + threads - 1) / threads);
    if (faces.dtype() == torch::kInt32) {
        boundary_write_directed_edges_kernel<<<boundary_blocks, threads, 0, stream>>>(
            n_boundary,
            boundary_face_edges.data_ptr<int64_t>(),
            faces.data_ptr<int32_t>(),
            out.data_ptr<int64_t>()
        );
    } else {
        boundary_write_directed_edges_kernel<<<boundary_blocks, threads, 0, stream>>>(
            n_boundary,
            boundary_face_edges.data_ptr<int64_t>(),
            faces.data_ptr<int64_t>(),
            out.data_ptr<int64_t>()
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}


// Batched component-box queries share one triangle BVH. All axes are required:
// a triangle can cross a box without any vertex being inside the box.
__device__ bool box_axis_overlap(double3 a, double3 b, double3 c, double3 axis, double3 half) {
    const double x = dot(a, axis), y = dot(b, axis), z = dot(c, axis);
    const double radius = dot(half, abs3(axis));
    return fmin(x, fmin(y, z)) <= radius && fmax(x, fmax(y, z)) >= -radius;
}

__device__ bool triangle_box_overlap(double3 a, double3 b, double3 c, double3 lo, double3 hi) {
    if (!bbox_overlap(min3(a, min3(b, c)), max3(a, max3(b, c)), lo, hi)) return false;
    const double3 center = (lo + hi) * 0.5, half = (hi - lo) * 0.5;
    a = a - center; b = b - center; c = c - center;
    const double3 edges[3] = {b - a, c - b, a - c};
    if (!box_axis_overlap(a, b, c, cross(edges[0], edges[1]), half)) return false;
    for (int i = 0; i < 3; ++i) {
        const double3 e = edges[i];
        if (!box_axis_overlap(a, b, c, make_double3(0, e.z, -e.y), half) ||
            !box_axis_overlap(a, b, c, make_double3(-e.z, 0, e.x), half) ||
            !box_axis_overlap(a, b, c, make_double3(e.y, -e.x, 0), half)) return false;
    }
    return true;
}

__global__ void component_box_hits_kernel(
    int count, const double3* triangles, const int64_t* labels,
    const double3* boxes, const bool* candidates, const int3* nodes,
    const int2* ranges, const double3* bounds, const int64_t* order, bool* hits
) {
    const int query = blockIdx.x * blockDim.x + threadIdx.x;
    if (query >= count || !candidates[query]) return;
    double3 lo = boxes[2 * query], hi = boxes[2 * query + 1];
    const double3 center = (lo + hi) * .5, half = (hi - lo) * .5;
    const double3 pad = max3(make_double3_scalar(1), max3(abs3(center), half)) * (32 * 2.220446049250313e-16);
    lo = lo - pad; hi = hi + pad;
    int stack[128], size = 1;
    stack[0] = 0;
    while (size) {
        const int node = stack[--size];
        if (!bbox_overlap(lo, hi, bounds[2 * node], bounds[2 * node + 1])) continue;
        const int left = nodes[node].x, right = nodes[node].y;
        if (left < 0 && right < 0) {
            for (int k = ranges[node].x; k <= ranges[node].y; ++k) {
                const int64_t face = order[k];
                if (labels[face] == query) continue;
                if (triangle_box_overlap(triangles[3 * face], triangles[3 * face + 1], triangles[3 * face + 2], lo, hi)) {
                    hits[query] = true;
                    return;
                }
            }
        } else {
            // Conservatively protect the component if an unexpected tree depth
            // exceeds the stack; never silently miss triangles.
            if (size + 2 > 128) { hits[query] = true; return; }
            if (left >= 0) stack[size++] = left;
            if (right >= 0) stack[size++] = right;
        }
    }
}

torch::Tensor component_box_hits_cuda(torch::Tensor triangles, torch::Tensor labels,
                                      torch::Tensor boxes, torch::Tensor candidates) {
    CHECK_CUDA(triangles); CHECK_CUDA(labels); CHECK_CUDA(boxes); CHECK_CUDA(candidates);
    CHECK_CONTIGUOUS(triangles); CHECK_CONTIGUOUS(labels); CHECK_CONTIGUOUS(boxes); CHECK_CONTIGUOUS(candidates);
    CHECK_FLOAT64(triangles); CHECK_FLOAT64(boxes); CHECK_INT64(labels);
    TORCH_CHECK(triangles.dim() == 3 && triangles.size(1) == 3 && triangles.size(2) == 3, "triangles must be (F,3,3)");
    TORCH_CHECK(boxes.dim() == 3 && boxes.size(1) == 2 && boxes.size(2) == 3, "boxes must be (C,2,3)");
    TORCH_CHECK(labels.dim() == 1 && labels.size(0) == triangles.size(0), "one label per triangle required");
    TORCH_CHECK(candidates.dim() == 1 && candidates.size(0) == boxes.size(0) && candidates.scalar_type() == torch::kBool, "one bool per box required");
    TORCH_CHECK(triangles.device() == boxes.device() && triangles.device() == labels.device() && triangles.device() == candidates.device(), "inputs must share a CUDA device");
    TORCH_CHECK(triangles.size(0) < INT_MAX / 2 && boxes.size(0) < INT_MAX, "BVH index limit exceeded");
    c10::cuda::CUDAGuard guard(triangles.device());
    auto hits = torch::zeros_like(candidates);
    if (!triangles.size(0) || !boxes.size(0)) return hits;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto tree = build_tri_bvh(triangles, stream);
    component_box_hits_kernel<<<(boxes.size(0) + 127) / 128, 128, 0, stream>>>(
        boxes.size(0), reinterpret_cast<const double3*>(triangles.data_ptr<double>()), labels.data_ptr<int64_t>(),
        reinterpret_cast<const double3*>(boxes.data_ptr<double>()), candidates.data_ptr<bool>(),
        reinterpret_cast<const int3*>(tree.nodes.data_ptr<int32_t>()), reinterpret_cast<const int2*>(tree.ranges.data_ptr<int32_t>()),
        reinterpret_cast<const double3*>(tree.bbox.data_ptr<double>()), tree.orig_idx.data_ptr<int64_t>(), hits.data_ptr<bool>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return hits;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def("component_box_hits", &component_box_hits_cuda, "Batched triangle/component-box overlap queries");
    bind_intersection_ops(module);
    module.def("trace_mesh_rays", &trace_mesh_rays_cuda, "Trace rays against a triangle mesh");
    module.def("boundary_edges_cuda", &boundary_edges_cuda, "Extract directed singleton boundary edges");
    auto cell_repair = module.def_submodule("cell_repair");
    bind_cell_repair_ops(cell_repair);
}
