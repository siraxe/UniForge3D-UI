#include "bvh.h"
#include "common_cuda.h"

#include <tuple>

namespace {

__device__ uint32_t expand_bits(uint32_t value) {
    value = (value * 0x00010001u) & 0xFF0000FFu;
    value = (value * 0x00000101u) & 0x0F00F00Fu;
    value = (value * 0x00000011u) & 0xC30C30C3u;
    value = (value * 0x00000005u) & 0x49249249u;
    return value;
}

__device__ uint64_t morton3d(double x, double y, double z, int idx) {
    x = clampd(nearbyint(x * 1024.0), 0.0, 1023.0);
    y = clampd(nearbyint(y * 1024.0), 0.0, 1023.0);
    z = clampd(nearbyint(z * 1024.0), 0.0, 1023.0);
    const uint32_t xx = expand_bits(static_cast<uint32_t>(x));
    const uint32_t yy = expand_bits(static_cast<uint32_t>(y));
    const uint32_t zz = expand_bits(static_cast<uint32_t>(z));
    const uint64_t geo_code = (static_cast<uint64_t>(zz) << 2) | (static_cast<uint64_t>(yy) << 1) | xx;
    return (geo_code << 32) | static_cast<uint32_t>(idx);
}

__global__ void morton_code_kernel(
    int n_points,
    const double3* __restrict__ points,
    double3 scene_min,
    double3 scene_extent,
    int64_t* __restrict__ codes
) {
    const int idx = global_idx();
    if (idx >= n_points) {
        return;
    }
    const double3 point = points[idx];
    const double nx = scene_extent.x > 0.0 ? (point.x - scene_min.x) / scene_extent.x : 0.5;
    const double ny = scene_extent.y > 0.0 ? (point.y - scene_min.y) / scene_extent.y : 0.5;
    const double nz = scene_extent.z > 0.0 ? (point.z - scene_min.z) / scene_extent.z : 0.5;
    codes[idx] = static_cast<int64_t>(morton3d(nx, ny, nz, idx));
}

__global__ void leaf_kernel(
    int n_points,
    int3* __restrict__ leaf_nodes,
    int2* __restrict__ leaf_ranges
) {
    const int idx = global_idx();
    if (idx >= n_points) {
        return;
    }
    leaf_nodes[idx] = make_int3(-1, -1, -1);
    leaf_ranges[idx] = make_int2(idx, idx);
}

__device__ int common_prefix(uint64_t a, uint64_t b) {
    return __clzll(a ^ b);
}

__global__ void build_tree_kernel(
    int n_points,
    const int64_t* __restrict__ codes,
    int* __restrict__ nodes
) {
    const int idx = global_idx();
    if (idx >= n_points - 1) {
        return;
    }

    const uint64_t curr_code = static_cast<uint64_t>(codes[idx]);
    int sign = 1;
    int left_bound = 0;
    int right_bound = n_points - 1;

    if (idx != 0) {
        const uint64_t prev_code = static_cast<uint64_t>(codes[idx - 1]);
        const uint64_t next_code = static_cast<uint64_t>(codes[idx + 1]);
        sign = common_prefix(curr_code, next_code) - common_prefix(curr_code, prev_code);
        sign = max(min(sign, 1), -1);

        const int min_prefix = sign < 0 ? common_prefix(curr_code, next_code) : common_prefix(prev_code, curr_code);
        if (sign > 0) {
            int l = idx;
            int r = n_points;
            while (r - l > 1) {
                const int m = (l + r) / 2;
                if (common_prefix(curr_code, static_cast<uint64_t>(codes[m])) > min_prefix) {
                    l = m;
                } else {
                    r = m;
                }
            }
            left_bound = idx;
            right_bound = l;
        } else {
            int l = -1;
            int r = idx;
            while (r - l > 1) {
                const int m = (l + r) / 2;
                if (common_prefix(curr_code, static_cast<uint64_t>(codes[m])) > min_prefix) {
                    r = m;
                } else {
                    l = m;
                }
            }
            left_bound = r;
            right_bound = idx;
        }
    }

    const uint64_t left_code = sign > 0 ? curr_code : static_cast<uint64_t>(codes[left_bound]);
    const uint64_t right_code = sign > 0 ? static_cast<uint64_t>(codes[right_bound]) : curr_code;
    const int node_prefix = common_prefix(left_code, right_code);

    int l = left_bound;
    int r = right_bound + 1;
    while (r - l > 1) {
        const int m = (l + r) / 2;
        if (common_prefix(left_code, static_cast<uint64_t>(codes[m])) > node_prefix) {
            l = m;
        } else {
            r = m;
        }
    }

    const int split_index = l;
    const int left_index = (split_index - left_bound > 0) ? split_index : (n_points - 1 + split_index);
    const int right_index = (right_bound - (split_index + 1) > 0) ? (split_index + 1) : (n_points - 1 + split_index + 1);

    nodes[idx * 3 + 0] = left_index;
    nodes[idx * 3 + 1] = right_index;
    if (idx == 0) {
        nodes[idx * 3 + 2] = -1;
    }
    nodes[left_index * 3 + 2] = idx;
    nodes[right_index * 3 + 2] = idx;
}

__global__ void internal_node_kernel(
    int n_points,
    const int* __restrict__ nodes,
    int* __restrict__ ranges,
    double3* __restrict__ bbox,
    int* __restrict__ flags
) {
    const int idx = global_idx();
    if (idx >= n_points) {
        return;
    }

    int current = nodes[(n_points - 1 + idx) * 3 + 2];
    while (current != -1) {
        if (atomicCAS(flags + current, 0, 1) == 0) {
            return;
        }

        const int left_index = nodes[current * 3 + 0];
        const int right_index = nodes[current * 3 + 1];

        ranges[current * 2 + 0] = ranges[left_index * 2 + 0];
        ranges[current * 2 + 1] = ranges[right_index * 2 + 1];

        bbox[current * 2 + 0] = min3(bbox[left_index * 2 + 0], bbox[right_index * 2 + 0]);
        bbox[current * 2 + 1] = max3(bbox[left_index * 2 + 1], bbox[right_index * 2 + 1]);

        __threadfence();
        current = nodes[current * 3 + 2];
    }
}

}  // namespace

BVH build_bvh(at::Tensor points, at::Tensor item_bbox, cudaStream_t stream) {
    auto points_contig = points.contiguous();
    const int64_t n_points = points.size(0);
    auto device = points.device();
    auto int_opts = at::TensorOptions().dtype(at::kInt).device(device);
    auto long_opts = at::TensorOptions().dtype(at::kLong).device(device);
    auto double_opts = at::TensorOptions().dtype(at::kDouble).device(device);

    if (n_points == 0) {
        return {
            at::empty({0, 3}, int_opts),
            at::empty({0, 2}, int_opts),
            at::empty({0, 6}, double_opts),
            points_contig.clone(),
            at::empty({0}, long_opts),
        };
    }

    if (item_bbox.dim() == 2 && item_bbox.size(1) == 3) {
        item_bbox = at::cat({item_bbox, item_bbox}, 1);
    }
    item_bbox = item_bbox.contiguous();

    if (n_points == 1) {
        auto nodes = at::full({1, 3}, -1, int_opts);
        auto ranges = at::zeros({1, 2}, int_opts);
        auto bbox = item_bbox.clone();
        auto orig_idx = at::zeros({1}, long_opts);
        return {nodes, ranges, bbox, points_contig.clone(), orig_idx};
    }

    const int threads = 128;
    auto scene_min = std::get<0>(points_contig.min(0));
    auto scene_max = std::get<0>(points_contig.max(0));
    auto scene_extent = (scene_max - scene_min).contiguous();
    auto scene_min_cpu = scene_min.to(at::kCPU).contiguous();
    auto scene_extent_cpu = scene_extent.to(at::kCPU).contiguous();

    auto codes = at::empty({n_points}, long_opts);
    morton_code_kernel<<<(n_points + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<int>(n_points),
        reinterpret_cast<double3*>(points_contig.data_ptr<double>()),
        *reinterpret_cast<double3*>(scene_min_cpu.data_ptr<double>()),
        *reinterpret_cast<double3*>(scene_extent_cpu.data_ptr<double>()),
        codes.data_ptr<int64_t>()
    );

    auto sort_out = at::sort(codes, 0, false);
    codes = std::get<0>(sort_out).contiguous();
    auto sorted_idx = std::get<1>(sort_out).contiguous();
    auto sorted_points = points_contig.index_select(0, sorted_idx).contiguous();
    auto sorted_bbox = item_bbox.index_select(0, sorted_idx).contiguous();

    auto leaf_nodes = at::empty({n_points, 3}, int_opts);
    auto leaf_ranges = at::empty({n_points, 2}, int_opts);
    leaf_kernel<<<(n_points + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<int>(n_points),
        reinterpret_cast<int3*>(leaf_nodes.data_ptr<int>()),
        reinterpret_cast<int2*>(leaf_ranges.data_ptr<int>())
    );

    auto internal_nodes = at::empty({n_points - 1, 3}, int_opts);
    auto internal_ranges = at::empty({n_points - 1, 2}, int_opts);
    auto internal_bbox = at::empty({n_points - 1, 6}, double_opts);
    auto nodes = at::cat({internal_nodes, leaf_nodes}, 0).contiguous();
    auto ranges = at::cat({internal_ranges, leaf_ranges}, 0).contiguous();
    auto bbox = at::cat({internal_bbox, sorted_bbox}, 0).contiguous();

    build_tree_kernel<<<((n_points - 1) + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<int>(n_points),
        codes.data_ptr<int64_t>(),
        nodes.data_ptr<int>()
    );

    auto flags = at::zeros({n_points - 1}, int_opts);
    internal_node_kernel<<<(n_points + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<int>(n_points),
        nodes.data_ptr<int>(),
        ranges.data_ptr<int>(),
        reinterpret_cast<double3*>(bbox.data_ptr<double>()),
        flags.data_ptr<int>()
    );

    return {nodes, ranges, bbox, sorted_points, sorted_idx};
}

BVH build_tri_bvh(at::Tensor triangles, cudaStream_t stream) {
    auto bbox_min = std::get<0>(triangles.min(1));
    auto bbox_max = std::get<0>(triangles.max(1));
    auto bbox = at::cat({bbox_min, bbox_max}, 1).contiguous();
    auto centers = triangles.mean(1).contiguous();
    return build_bvh(centers, bbox, stream);
}
