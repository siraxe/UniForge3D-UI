#include <algorithm>
#include <cmath>
#include <type_traits>
#include <limits>
#include <vector>

#include <torch/extension.h>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda/atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cutil_math.h>

#include <bvh.h>
#include <pcd_attn.h>

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 4
#define FULL_MASK 0xFFFFFFFFu
__host__ __device__ __forceinline__ size_t align16(size_t x) {
    return (x + 15) & ~size_t(15);
}

#define MAX_STACK_DEPTH 16

__device__ __forceinline__ float bbox_dist2(const float3 p, const float3 mn, const float3 mx) {
    float dx = fmaxf(fmaxf(mn.x - p.x, 0.f), p.x - mx.x);
    float dy = fmaxf(fmaxf(mn.y - p.y, 0.f), p.y - mx.y);
    float dz = fmaxf(fmaxf(mn.z - p.z, 0.f), p.z - mx.z);
    return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ void heap_swap(float &a, float &b) {
    float t = a;
    a = b;
    b = t;
}
__device__ __forceinline__ void heap_swap(int &a, int &b) {
    int t = a;
    a = b;
    b = t;
}

__device__ __forceinline__ void heap_sift_up(float *hd2, int *hidx, int i) {
    while (i > 0) {
        int p = (i - 1) >> 1;
        if (hd2[p] >= hd2[i])
            break;
        heap_swap(hd2[p], hd2[i]);
        heap_swap(hidx[p], hidx[i]);
        i = p;
    }
}
__device__ __forceinline__ void heap_sift_down(float *hd2, int *hidx, int n, int i) {
    while (true) {
        int l = i * 2 + 1;
        if (l >= n)
            break;
        int r = l + 1;
        int m = (r < n && hd2[r] > hd2[l]) ? r : l;
        if (hd2[i] >= hd2[m])
            break;
        heap_swap(hd2[i], hd2[m]);
        heap_swap(hidx[i], hidx[m]);
        i = m;
    }
}
__device__ __forceinline__ void heap_try_insert(float *hd2, int *hidx, int &hn, int K, float d2, int pid) {
    if (hn < K) {
        hd2[hn] = d2;
        hidx[hn] = pid;
        heap_sift_up(hd2, hidx, hn);
        hn++;
    } else {
        if (d2 >= hd2[0])
            return; // worse than current worst
        hd2[0] = d2;
        hidx[0] = pid;
        heap_sift_down(hd2, hidx, hn, 0);
    }
}

template <bool SORT_IDS, bool MARK_SUPPORT = false>
__global__ void pcd_knn_kernel(const int M_TOTAL, const int K, const float radius,
                               const float3 *__restrict__ key_pos, const float3 *__restrict__ sorted_pts,
                               const int *__restrict__ sorted_to_orig, const int3 *__restrict__ nodes,
                               const int2 *__restrict__ ranges, const float3 *__restrict__ bbox,
                               int *__restrict__ nn_idx, int *__restrict__ nn_count, const int64_t *subset) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int query_index = blockIdx.x * WARPS_PER_BLOCK + warp_in_block;
    if (query_index >= M_TOTAL)
        return;
    const int warp_id = subset ? static_cast<int>(subset[query_index]) : query_index;

    // ---- dynamic shared memory: [hd2 floats][hpid ints] ----
    extern __shared__ __align__(16) unsigned char smem_raw[];
    unsigned char *smem = smem_raw;

    float *sh_d2 = reinterpret_cast<float *>(smem);
    smem += align16(static_cast<size_t>(WARPS_PER_BLOCK) * K * sizeof(float));

    int *sh_pid = reinterpret_cast<int *>(smem);

    float *hd2 = sh_d2 + static_cast<size_t>(warp_in_block) * K;
    int *hpid = sh_pid + static_cast<size_t>(warp_in_block) * K;

    // init heap (warp-parallel)
    for (int i = lane; i < K; i += WARP_SIZE) {
        hd2[i] = 1e30f;
        hpid[i] = -1;
    }
    __syncwarp();

    const float3 qpos = key_pos[warp_id];
    float r2_cap = (radius > 0.f) ? radius * radius : 1e30f;

    // A depth-first traversal needs at most one deferred sibling per depth.
    // The small-K variant stores one pending node and depth per warp lane.
    static_assert(MAX_STACK_DEPTH + 1 <= WARP_SIZE);
    int warp_node = 0, warp_depth = 0;
    int stack_size = 1;
    int heap_n = 0;
    while (stack_size > 0) {
        --stack_size;
        const int node = __shfl_sync(FULL_MASK, warp_node, stack_size);
        const int depth = __shfl_sync(FULL_MASK, warp_depth, stack_size);
        int left = -1, right = -1;
        if (lane == 0) {
            int3 c = nodes[node];
            left = c.x;
            right = c.y;
        }
        left = __shfl_sync(FULL_MASK, left, 0);
        right = __shfl_sync(FULL_MASK, right, 0);

        const bool is_leaf = ((left < 0 && right < 0) || (depth >= MAX_STACK_DEPTH));

        if (is_leaf) {
            int lb = 0, rb = -1;
            if (lane == 0) {
                int2 b = ranges[node];
                lb = b.x;
                rb = b.y;
            }
            lb = __shfl_sync(FULL_MASK, lb, 0);
            rb = __shfl_sync(FULL_MASK, rb, 0);

            for (int base = lb; base <= rb; base += WARP_SIZE) {

                int p = base + lane;

                float d2 = 1e30f;
                if (p <= rb) {
                    const float3 pp = sorted_pts[p];
                    float dx = pp.x - qpos.x, dy = pp.y - qpos.y, dz = pp.z - qpos.z;
                    d2 = dx * dx + dy * dy + dz * dz;
                }

                unsigned int m = __ballot_sync(FULL_MASK, static_cast<int>(p <= rb && d2 < r2_cap));

                while (m) {
                    int l = __ffs(m) - 1;
                    float d2_l = __shfl_sync(FULL_MASK, d2, l);
                    int p_l = __shfl_sync(FULL_MASK, p, l);
                    if (lane == 0) {
                        heap_try_insert(hd2, hpid, heap_n, K, d2_l, p_l);
                        if (heap_n >= K)
                            r2_cap = fminf(r2_cap, hd2[0]);
                    }
                    m = m & (~(1u << l));
                }
                r2_cap = __shfl_sync(FULL_MASK, r2_cap, 0);
            }
        } else {
            const int child = lane == 0 ? left : right;
            float distance = 1e30f;
            if (lane < 2 && child >= 0) {
                const int box = (child) * 2;
                distance = bbox_dist2(qpos, bbox[box], bbox[box + 1]);
            }
            const float dl = __shfl_sync(FULL_MASK, distance, 0);
            const float dr = __shfl_sync(FULL_MASK, distance, 1);
            const bool visit_l = left >= 0 && dl < r2_cap;
            const bool visit_r = right >= 0 && dr < r2_cap;
            if (visit_l || visit_r) {
                const bool both = visit_l && visit_r;
                // Push the farther child first and preserve the original right-first tie.
                const int first = both ? (dl < dr ? right : left) : (visit_l ? left : right);
                const int second = dl < dr ? left : right;
                if (lane == stack_size) {
                    warp_node = first;
                    warp_depth = depth + 1;
                }
                if (both && lane == stack_size + 1) {
                    warp_node = second;
                    warp_depth = depth + 1;
                }
                stack_size += 1 + int(both);
            }
        }
    }
    __syncwarp();

    // write found neighbours
    int count = __shfl_sync(FULL_MASK, heap_n, 0);
    if constexpr (MARK_SUPPORT) {
        if (lane < count) {
            const int id = sorted_to_orig[hpid[lane]];
            cuda::atomic_ref<int, cuda::thread_scope_device> flag(nn_idx[id]);
            if (flag.load(cuda::memory_order_relaxed) == 0)
                flag.store(1, cuda::memory_order_relaxed);
        }
        return;
    }
    if (lane == 0)
        nn_count[warp_id] = count;
    int id = lane < count ? sorted_to_orig[hpid[lane]] : -1;
    if constexpr (SORT_IDS) {
        // The attention wrapper needs descending global IDs, including -1 padding.
        // Selection and distance tie handling have already finished.
#pragma unroll
        for (int span = 2; span <= 32; span <<= 1) {
#pragma unroll
            for (int distance = span >> 1; distance; distance >>= 1) {
                const int other = __shfl_xor_sync(FULL_MASK, id, distance);
                const bool keep_max = ((lane & span) == 0) == ((lane & distance) == 0);
                id = keep_max ? max(id, other) : min(id, other);
            }
        }
    }
    if (lane < K)
        nn_idx[size_t(warp_id) * K + lane] = id;
}

static bvh build_corner_support_tree(const torch::Tensor &points) {
    TORCH_CHECK(points.is_cuda() && points.is_contiguous() && points.scalar_type() == torch::kFloat &&
                    points.dim() == 2 && points.size(1) == 3 && points.size(0) >= 1 &&
                    points.size(0) <= std::numeric_limits<int>::max() / 2,
                "expected contiguous CUDA float32 support points [N,3], N >= 1");
    auto batched = points.unsqueeze(0);
    auto tree = build_bvh(batched, batched);
    tree.orig_idx = tree.orig_idx.to(torch::kInt32);
    return tree;
}

CornerSupportTree::CornerSupportTree(torch::Tensor points)
    : tree(build_corner_support_tree(points)), stream(at::cuda::getCurrentCUDAStream(points.get_device())) {}

void CornerSupportTree::mark(torch::Tensor queries, torch::Tensor used, float radius) const {
    const int n = tree.points.size(1);
    TORCH_CHECK(queries.device() == tree.points.device() && queries.scalar_type() == torch::kFloat &&
                    queries.is_contiguous() && queries.dim() == 2 && queries.size(1) == 3 &&
                    queries.size(0) <= std::numeric_limits<int>::max() - WARPS_PER_BLOCK,
                "expected contiguous float32 queries [M,3] on the support device");
    TORCH_CHECK(used.device() == queries.device() && used.scalar_type() == torch::kInt32 &&
                    used.is_contiguous() && used.dim() == 1 && used.numel() == n,
                "expected one int32 flag per support point on the query device");
    TORCH_CHECK(radius > 0 && radius <= 1.733f, "invalid support radius");
    c10::cuda::CUDAGuard guard(queries.device());
    TORCH_CHECK(at::cuda::getCurrentCUDAStream() == stream,
                "use the support tree on its construction stream");
    const int m = queries.size(0);
    if (!m)
        return;
    constexpr int k = 32;
    constexpr int bytes = WARPS_PER_BLOCK * k * (sizeof(float) + sizeof(int));
    pcd_knn_kernel<false, true>
        <<<(m + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK, WARPS_PER_BLOCK * 32, bytes, stream>>>(
            m, k, radius, reinterpret_cast<const float3 *>(queries.data_ptr<float>()),
            reinterpret_cast<const float3 *>(tree.points.data_ptr<float>()), tree.orig_idx.data_ptr<int>(),
            reinterpret_cast<const int3 *>(tree.nodes.data_ptr<int>()),
            reinterpret_cast<const int2 *>(tree.ranges.data_ptr<int>()),
            reinterpret_cast<const float3 *>(tree.bbox.data_ptr<float>()), used.data_ptr<int>(), nullptr,
            nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

#include "grid_knn.cuh"

std::vector<torch::Tensor> cuda_pcd_knn(torch::Tensor keypoints, torch::Tensor points, int K, float radius,
                                        bool sort_ids) {
    TORCH_CHECK(points.device() == keypoints.device(), "points must share the query device");
    const c10::cuda::CUDAGuard guard(keypoints.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(keypoints.size(0) <= std::numeric_limits<int>::max() - 32 &&
                    points.size(0) <= std::numeric_limits<int>::max() / 2,
                "point count exceeds int32 indexing");
    const int N = points.size(0), M = keypoints.size(0);
    auto neighbor_ids =
        torch::full({M, K}, -1, torch::TensorOptions().device(keypoints.device()).dtype(torch::kInt32));
    auto neighbor_counts =
        torch::zeros({M}, torch::TensorOptions().device(keypoints.device()).dtype(torch::kInt32));

    if (!M || !N)
        return {neighbor_ids, neighbor_counts};
    auto tree = build_corner_support_tree(points);
    const auto &sorted_pts = tree.points;
    const auto &sorted_to_orig = tree.orig_idx;
    const auto &nodes = tree.nodes;
    const auto &ranges = tree.ranges;
    const auto &bbox = tree.bbox;
    const int threads = WARPS_PER_BLOCK * 32;

    size_t shmem = align16(static_cast<size_t>(WARPS_PER_BLOCK) * K * sizeof(float)) + // hd2
                   align16(static_cast<size_t>(WARPS_PER_BLOCK) * K * sizeof(int));    // hpid

    auto launch = [&](auto sorted, int count, const int64_t *subset) {
        const int blocks = (count + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
        pcd_knn_kernel<decltype(sorted)::value><<<blocks, threads, shmem, stream>>>(
            count, K, radius, reinterpret_cast<float3 *>(keypoints.data_ptr<float>()),
            reinterpret_cast<float3 *>(sorted_pts.data_ptr<float>()), sorted_to_orig.data_ptr<int>(),
            reinterpret_cast<int3 *>(nodes.data_ptr<int>()), reinterpret_cast<int2 *>(ranges.data_ptr<int>()),
            reinterpret_cast<float3 *>(bbox.data_ptr<float>()), neighbor_ids.data_ptr<int>(),
            neighbor_counts.data_ptr<int>(), subset);
    };
    const float scaled_radius = radius * 2048.f;
    if (sort_ids && K == 32 && N >= 2 && N < (1 << 25) && M >= 32 && scaled_radius > sqrtf(26.f) &&
        scaled_radius < sqrtf(27.f)) {
        auto opts = neighbor_counts.options();
        auto packed = torch::empty({N, 4}, opts);
        auto cells = torch::empty({N}, opts);
        auto invalid = torch::zeros({1}, opts);
        compact_grid::prepare<<<(N + 255) / 256, 256, 0, stream>>>(
            N, reinterpret_cast<const float3 *>(sorted_pts.data_ptr<float>()),
            reinterpret_cast<const int3 *>(nodes.data_ptr<int>()),
            reinterpret_cast<const float3 *>(bbox.data_ptr<float>()),
            reinterpret_cast<uint4 *>(packed.data_ptr<int>()),
            reinterpret_cast<unsigned *>(cells.data_ptr<int>()), invalid.data_ptr<int>());
        compact_grid::knn<4><<<(M + 31) / 32, 128, 0, stream>>>(
            M, N, reinterpret_cast<const float3 *>(keypoints.data_ptr<float>()),
            sorted_to_orig.data_ptr<int>(), reinterpret_cast<const int3 *>(nodes.data_ptr<int>()),
            reinterpret_cast<const int2 *>(ranges.data_ptr<int>()),
            reinterpret_cast<const uint4 *>(packed.data_ptr<int>()),
            reinterpret_cast<const unsigned *>(cells.data_ptr<int>()), invalid.data_ptr<int>(),
            neighbor_ids.data_ptr<int>(), neighbor_counts.data_ptr<int>());
        // Non-lattice queries (or a non-lattice support) retain the original FP32 traversal.
        auto fallback = torch::nonzero(neighbor_counts < 0).view({-1});
        if (fallback.numel())
            launch(std::true_type{}, fallback.numel(), fallback.data_ptr<int64_t>());
    } else if (sort_ids) {
        launch(std::true_type{}, M, nullptr);
    } else {
        launch(std::false_type{}, M, nullptr);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {neighbor_ids, neighbor_counts};
}

// At the detail decoder's two extraction resolutions, most edges have offsets
// on the same small lattice. The projection is a pure function of the offset
// and weights. Build it once per call, with the original FP32/FMA -> FP16 order.
namespace grid24 {
constexpr int kRadius = 5; // floor(3 * sqrt(3)) at the native search radius
constexpr int kSide = 2 * kRadius + 1;
constexpr int kOffsets = kSide * kSide * kSide;
constexpr int kChannels = 96;
constexpr int kHead = 24;
constexpr int kColumns = 3 * kChannels;

// Relative coordinates, five Fourier pairs per axis and two distance terms.
// The checkpoint reserves four additional inputs, always zero for inference.
constexpr int kFeatures = 35;
constexpr int kWeightRows = 39;

__device__ __forceinline__ float smooth_rel_clamp_value(float x, float clamp_max) {
    if (clamp_max <= 0.0f)
        return x;

    const float shift = 0.1f * clamp_max;
    const float linear_limit = clamp_max - shift;

    const float ax = fabsf(x);
    if (ax <= linear_limit)
        return x;
    if (ax >= clamp_max)
        return copysignf(clamp_max, x);

    const float t = (ax - linear_limit) / shift;
    const float eased_t = t * (1.0f + t - t * t);
    return copysignf(linear_limit + shift * eased_t, x);
}

__device__ void encode_offset(float3 offset, float coord_scale, float rel_clamp, float *features) {
    const float x = smooth_rel_clamp_value(offset.x, rel_clamp) * coord_scale;
    const float y = smooth_rel_clamp_value(offset.y, rel_clamp) * coord_scale;
    const float z = smooth_rel_clamp_value(offset.z, rel_clamp) * coord_scale;
    features[0] = x;
    features[1] = y;
    features[2] = z;
#pragma unroll
    for (int axis = 0; axis < 3; ++axis) {
#pragma unroll
        for (int i = 0; i < 5; ++i) {
            const int f = 3 + (5 * axis + i) * 2;
            sincosf(features[axis] * (1 << i), &features[f], &features[f + 1]);
        }
    }
    const float dist2 = x * x + y * y + z * z;
    features[33] = sqrtf(dist2);
    features[34] = dist2;
    for (int f = kFeatures; f < kWeightRows; ++f)
        features[f] = 0.f;
}

__device__ __forceinline__ __half project(const float *features, const float *weights, int column) {
    const int projection = column / kChannels;
    const int channel = column % kChannels;
    const float *w = weights + ((channel / kHead * 3 + projection) * kWeightRows * kHead) + channel % kHead;
    float sum = 0.f;
#pragma unroll
    for (int f = 0; f < kFeatures; ++f)
        sum = __fmaf_rn(w[f * kHead], features[f], sum);
    if (projection != 0) {
#pragma unroll
        for (int f = kFeatures; f < kWeightRows; ++f)
            sum = __fmaf_rn(w[f * kHead], features[f], sum);
    }

    return __float2half_rn(sum);
}

__global__ void project_offsets(float step, float coord_scale, float rel_clamp,
                                const float *__restrict__ weights, __half *__restrict__ table) {
    const int row = blockIdx.x;
    const int column = threadIdx.x; // [projection, head, channel]
    __shared__ float features[kWeightRows];
    if (column == 0) {
        const float3 offset =
            make_float3((row / (kSide * kSide) - kRadius) * step, ((row / kSide) % kSide - kRadius) * step,
                        (row % kSide - kRadius) * step);

        encode_offset(offset, coord_scale, rel_clamp, features);
    }
    __syncthreads();
    table[row * kColumns + column] = project(features, weights, column);
}

__device__ __forceinline__ int offset_row(float3 q, float3 p, float resolution) {
    // Match the original conversion back to world coordinates before subtracting.
    const float x = ((p.x * 2.f - 1.f) - (q.x * 2.f - 1.f)) * resolution;
    const float y = ((p.y * 2.f - 1.f) - (q.y * 2.f - 1.f)) * resolution;
    const float z = ((p.z * 2.f - 1.f) - (q.z * 2.f - 1.f)) * resolution;
    const int i = __float2int_rn(x), j = __float2int_rn(y), k = __float2int_rn(z);
    if (x != i || y != j || z != k || fabsf(x) > kRadius || fabsf(y) > kRadius || fabsf(z) > kRadius)
        return -1;
    return ((i + kRadius) * kSide + j + kRadius) * kSide + k + kRadius;
}

struct Attention {
    const float3 *query_pos;
    const float *query_feat;
    const float3 *point_pos;
    const float *point_key;
    const float *point_value;
    const int *ids;
    const int *counts;
    float *out;
};

// One warp per query. Each eight-lane group handles one 24-channel head.
__device__ __forceinline__ void attend(Attention a, int query, int pid, int row, const __half *table) {
    const int lane = threadIdx.x % WARP_SIZE;
    const int head = lane / 8;
    const int d = lane % 8;
    const int count = a.counts[query];

    const int channel = head * kHead + d;
    const size_t query_base = size_t(query) * kChannels + channel;
    float acc[3] = {}, q[3];
#pragma unroll
    for (int i = 0; i < 3; ++i)
        q[i] = a.query_feat[query_base + 8 * i];
    float maximum = -1.e30f, denominator = 0.f;
#pragma unroll 1
    for (int j = 0; j < count; ++j) {
        const int point = __shfl_sync(FULL_MASK, pid, j);
        const int offset = __shfl_sync(FULL_MASK, row, j);
        const size_t base = size_t(point) * kChannels + channel;
        const __half *proj = table + offset * kColumns + channel;
        float product[3], value[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int c = 8 * i;
            product[i] = __fmul_rn(q[i] + __half2float(proj[c]),
                                   a.point_key[base + c] + __half2float(proj[kChannels + c]));
            value[i] = a.point_value[base + c] + __half2float(proj[2 * kChannels + c]);
        }
        // Recreate the 32-lane reduction tree for 24 channels and eight zero lanes.
        float dot = (product[0] + product[2]) + product[1];
#pragma unroll
        for (int shift = 4; shift; shift >>= 1)
            dot += __shfl_down_sync(FULL_MASK, dot, shift, 8);
        const float logit = __shfl_sync(FULL_MASK, dot, 0, 8) * rsqrtf(float(kHead));
        const float next = fmaxf(maximum, logit);
        const float alpha = expf(maximum - next), p = expf(logit - next);
        maximum = next;
        denominator = __fmaf_rn(denominator, alpha, p);
#pragma unroll
        for (int i = 0; i < 3; ++i)
            acc[i] = __fmaf_rn(p, value[i], __fmul_rn(acc[i], alpha));
    }
    denominator = count ? fmaxf(denominator, 1.e-12f) : 1.f;
    const float inverse = 1.f / denominator;
#pragma unroll
    for (int i = 0; i < 3; ++i)
        a.out[query_base + 8 * i] = acc[i] * inverse;
}

__global__ void attend_lattice(Attention a, int num_queries, int k, float resolution,
                               const __half *__restrict__ table, int *__restrict__ misses) {
    const int query = blockIdx.x * WARPS_PER_BLOCK + threadIdx.x / WARP_SIZE;
    if (query >= num_queries)
        return;
    const int lane = threadIdx.x % WARP_SIZE;
    const int count = a.counts[query];

    // Lanes read consecutive neighbor IDs, then broadcast them in their original order.
    int pid = 0, row = 0;
    if (lane < count) {
        pid = a.ids[size_t(query) * k + lane];
        row = offset_row(a.query_pos[query], a.point_pos[pid], resolution);
    }
    if (__any_sync(FULL_MASK, row < 0)) {
        if (lane == 0) {
            const int slot = atomicAdd(misses, 1);
            misses[1 + slot] = query;
        }
        return;
    }

    attend(a, query, pid, row, table);
}

// Off-grid queries and small batches use the same projections and reduction.
// Build a private table of at most 32 rows per query in shared memory.
__global__ void attend_direct(Attention a, int num_queries, int k, float scale, float clamp,
                              const float *weights, const int *misses) {
    __shared__ float features[WARP_SIZE][kWeightRows];
    __shared__ __half table[WARP_SIZE * kColumns];
    const int total = misses ? misses[0] : num_queries;
    const int t = threadIdx.x;
    for (int i = blockIdx.x; i < total; i += gridDim.x) {
        const int query = misses ? misses[i + 1] : i;
        const int count = a.counts[query];
        int pid = 0;
        if (t < count) {
            pid = a.ids[size_t(query) * k + t];
            const float3 p = a.point_pos[pid], q = a.query_pos[query];
            encode_offset((p * 2.f - 1.f) - (q * 2.f - 1.f), scale, clamp, features[t]);
        }
        __syncthreads();
        for (int row = 0; row < count; ++row)
            table[row * kColumns + t] = project(features[row], weights, t);
        __syncthreads();
        if (t < WARP_SIZE)
            attend(a, query, pid, t, table);
        __syncthreads();
    }
}
} // namespace grid24

torch::Tensor cuda_pcd_attn_fwd(torch::Tensor keypoints, torch::Tensor key_feat, torch::Tensor points,
                                torch::Tensor point_kfeat, torch::Tensor point_vfeat, torch::Tensor weights,
                                int k, float radius, float coord_scale, float rel_clamp) {
    using namespace grid24;
    c10::cuda::CUDAGuard device_guard(keypoints.device());
    const int m = keypoints.size(0);
    if (!m || !points.size(0))
        return torch::zeros_like(key_feat);
    auto neighbors = cuda_pcd_knn(keypoints, points, k, radius, true);
    auto out = torch::empty_like(key_feat);
    const Attention args{reinterpret_cast<const float3 *>(keypoints.data_ptr<float>()),
                         key_feat.data_ptr<float>(),
                         reinterpret_cast<const float3 *>(points.data_ptr<float>()),
                         point_kfeat.data_ptr<float>(),
                         point_vfeat.data_ptr<float>(),
                         neighbors[0].data_ptr<int>(),
                         neighbors[1].data_ptr<int>(),
                         out.data_ptr<float>()};

    auto stream = at::cuda::getCurrentCUDAStream();
    const float *w = weights.data_ptr<float>();
    torch::Tensor misses;
    int *missed = nullptr;
    // The trained scale is a power-of-two resolution divided by sqrt(3).
    if (m >= 1024 && coord_scale >= 1.f && coord_scale <= 8192.f) {
        const float resolution = std::ldexp(1.f, std::ilogb(coord_scale) + 1);
        if (coord_scale == static_cast<float>(resolution / std::sqrt(3.0))) {
            auto table = torch::empty({kOffsets, kColumns}, weights.options().dtype(torch::kFloat16));
            auto *projection = reinterpret_cast<__half *>(table.data_ptr<at::Half>());
            misses = torch::empty({int64_t(m) + 1}, neighbors[1].options());
            missed = misses.data_ptr<int>();
            C10_CUDA_CHECK(cudaMemsetAsync(missed, 0, sizeof(int), stream));
            project_offsets<<<kOffsets, kColumns, 0, stream>>>(1.f / resolution, coord_scale, rel_clamp, w,
                                                               projection);
            attend_lattice<<<1 + (m - 1) / WARPS_PER_BLOCK, WARPS_PER_BLOCK * WARP_SIZE, 0, stream>>>(
                args, m, k, resolution, projection, missed);
        }
    }
    attend_direct<<<std::min(m, 4096), kColumns, 0, stream>>>(args, m, k, coord_scale, rel_clamp, w, missed);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
