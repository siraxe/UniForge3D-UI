// Inner 32-neighbour search for the 2048-grid decoder. Cell centers and queries
// have exact integer coordinates in units of 1/2048. Traverse the original
// BVH and heap in reference order, including equal-distance candidates.
namespace compact_grid {
constexpr unsigned index_mask = (1u << 26) - 1;
__device__ __forceinline__ unsigned pack(float3 p) {
    unsigned x = min(1023u, __float2uint_rz(p.x * 1024));
    unsigned y = min(1023u, __float2uint_rz(p.y * 1024));
    unsigned z = min(1023u, __float2uint_rz(p.z * 1024));
    return (x << 20) | (y << 10) | z;
}
__device__ __forceinline__ bool is_cell_center(float v) {
    int q = __float2int_rn(v * 2048);
    return (unsigned)q < 2048 && (q & 1) && q == v * 2048;
}
__device__ __forceinline__ int squared_distance(int x, int y, int z, unsigned p) {
    int a = 2 * int(p >> 20) + 1 - x, b = 2 * int((p >> 10) & 1023) + 1 - y, c = 2 * int(p & 1023) + 1 - z;
    return a * a + b * b + c * c;
}
__device__ __forceinline__ int axis_distance(int q, int l, int h) {
    int d = max(0, max(2 * l + 1 - q, q - (2 * h + 1)));
    return d * d;
}
__device__ __forceinline__ int box_distance(int x, int y, int z, unsigned lo, unsigned hi) {
    return axis_distance(x, lo >> 20, hi >> 20) + axis_distance(y, (lo >> 10) & 1023, (hi >> 10) & 1023) +
           axis_distance(z, lo & 1023, hi & 1023);
}
__global__ void prepare(int n, const float3* points, const int3* nodes, const float3* bbox, uint4* bounds,
                        unsigned* cells, int* invalid) {
    int i = blockDim.x * blockIdx.x + threadIdx.x;
    if (i < n) {
        float3 v = points[i];
        if (!is_cell_center(v.x) || !is_cell_center(v.y) || !is_cell_center(v.z)) {
            atomicExch(invalid, 1);
            cells[i] = 0;
        } else
            cells[i] = pack(v);
    }
    if (i < n - 1) {
        int3 c = nodes[i];
        if (c.x < 0 || c.y < 0) {
            atomicExch(invalid, 1);
            return;
        }
        bounds[i] = make_uint4(pack(bbox[2 * c.x]), pack(bbox[2 * c.x + 1]), pack(bbox[2 * c.y]),
                               pack(bbox[2 * c.y + 1]));
    }
}
// The heap compares distances only. Preserve the reference left tie and shift
// one packed record per level instead of swapping separate distance/ID arrays.
template <int stride> __device__ __forceinline__ void insert(unsigned* h, int& heap_size, int d, int j) {
    unsigned v = (unsigned(d) << 26) | j;
    int index = 0;
    if (heap_size < 32) {
        index = heap_size++;
        while (index) {
            int p = (index - 1) / 2;
            unsigned old = h[p * stride];
            if (int(old >> 26) >= d)
                break;
            h[index * stride] = old;
            index = p;
        }
    } else {
        if (int(h[0] >> 26) <= d)
            return;
        while (2 * index + 1 < 32) {
            int child = 2 * index + 1;
            unsigned old = h[child * stride];
            if (child + 1 < 32) {
                unsigned right = h[(child + 1) * stride];
                if ((right >> 26) > (old >> 26)) {
                    ++child;
                    old = right;
                }
            }
            if (d >= int(old >> 26))
                break;
            h[index * stride] = old;
            index = child;
        }
    }
    h[index * stride] = v;
}
template <int W>
__global__ void knn(int m, int n, const float3* queries, const int* original_ids, const int3* nodes,
                    const int2* ranges, const uint4* bounds, const unsigned* cells, const int* invalid,
                    int* out, int* counts) {
    constexpr int groups = 128 / W;
    int lane = threadIdx.x % W, g = threadIdx.x / W, i = blockIdx.x * groups + g;
    if (i >= m)
        return;
    const unsigned mask = (~0u >> (32 - W)) << (threadIdx.x % 32 / W * W);
    float3 q = queries[i];
    int x = __float2int_rn(q.x * 2048), y = __float2int_rn(q.y * 2048), z = __float2int_rn(q.z * 2048);
    if (*invalid || x != q.x * 2048 || y != q.y * 2048 || z != q.z * 2048 || (unsigned)x > 2048 ||
        (unsigned)y > 2048 || (unsigned)z > 2048) {
        if (!lane)
            counts[i] = -1;
        return;
    }
    // Interleave private heaps and deferred nodes by query, keeping equal stack depths bank-friendly.
    __shared__ unsigned heaps[32 * groups], deferred[17 * groups];
    unsigned* heap = heaps + g;
    int node = 0, depth = 0, top = 0, heap_size = 0, cutoff = 27;
    while (true) {
        if (node >= n - 1 || depth == 16) {
            int2 r = ranges[node];
            for (int j = r.x; j <= r.y; j += W) {
                int distance = j + lane <= r.y ? squared_distance(x, y, z, cells[j + lane]) : 27;
                unsigned hits = (__ballot_sync(mask, distance < cutoff) & mask) >> (threadIdx.x % 32 / W * W);
                while (hits) {
                    int l = __ffs(hits) - 1, d = __shfl_sync(mask, distance, l, W);
                    if (!lane)
                        insert<groups>(heap, heap_size, d, j + l);
                    hits &= hits - 1;
                }
                if (!lane && heap_size == 32)
                    cutoff = heap[0] >> 26;
                cutoff = __shfl_sync(mask, cutoff, 0, W);
            }
        } else {
            uint4 b = bounds[node];
            int left_distance = box_distance(x, y, z, b.x, b.y),
                right_distance = box_distance(x, y, z, b.z, b.w);
            if (min(left_distance, right_distance) < cutoff) {
                int3 child = nodes[node];
                int nearer_child = left_distance < right_distance ? child.x : child.y;
                if (max(left_distance, right_distance) < cutoff) {
                    if (!lane)
                        deferred[top * groups + g] = (unsigned(depth + 1) << 26) |
                                                     (left_distance < right_distance ? child.y : child.x);
                    ++top;
                }
                node = nearer_child;
                ++depth;
                continue;
            }
        }
        if (!top)
            break;
        --top;
        int frame = !lane ? deferred[top * groups + g] : 0;
        frame = __shfl_sync(mask, frame, 0, W);
        node = unsigned(frame) & index_mask;
        depth = unsigned(frame) >> 26;
    }
    __syncwarp(mask);
    heap_size = __shfl_sync(mask, heap_size, 0, W);
    int vals[32 / W];
#pragma unroll
    for (int t = 0; t < 32 / W; ++t) {
        int j = t * W + lane;
        vals[t] = j < heap_size ? original_ids[heap[j * groups] & index_mask] : -1;
    }
#pragma unroll
    for (int span = 2; span <= 32; span *= 2) {
#pragma unroll
        for (int dist = span / 2; dist; dist /= 2) {
            int next[32 / W];
#pragma unroll
            for (int t = 0; t < 32 / W; t++) {
                int j = t * W + lane;
                int other = dist < W ? __shfl_xor_sync(mask, vals[t], dist, W) : vals[t ^ (dist / W)];
                next[t] =
                    (((j & span) == 0) == ((j & dist) == 0)) ? max(vals[t], other) : min(vals[t], other);
            }
#pragma unroll
            for (int t = 0; t < 32 / W; t++)
                vals[t] = next[t];
        }
    }
#pragma unroll
    for (int t = 0; t < 32 / W; t++)
        out[size_t(i) * 32 + t * W + lane] = vals[t];
    if (!lane)
        counts[i] = heap_size;
}
} // namespace compact_grid
