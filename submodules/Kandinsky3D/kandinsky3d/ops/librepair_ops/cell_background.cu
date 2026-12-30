// Exact inactive-cell equality connectivity for q=2, with z-run compression.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <climits>
#include <cmath>

namespace {
// Compress each empty z interval to a single union-find node. Node zero
// represents the exterior, followed by empty runs and then partial cells.
// A partial cell uses eight bits for the background voxels in its 2x2x2 block.
constexpr int kThreads = 256;
int blocks(int64_t n) {
    return std::max<int64_t>(1, std::min<int64_t>(65535, (n + kThreads - 1) / kThreads));
}
__device__ int64_t lower_bound_index(const int64_t *a, int64_t n, int64_t key) {
    int64_t l = 0, r = n;
    while (l < r) {
        auto m = (l + r) / 2;
        if (a[m] < key)
            l = m + 1;
        else
            r = m;
    }
    return l;
}
__device__ int root(int a, int *parents) {
    // Every parent link decreases and zero is the exterior root.
    while (a != 0) {
        int b = cuda::atomic_ref<int, cuda::thread_scope_device>(parents[a]).load(cuda::memory_order_relaxed);
        if (b == a || b == 0)
            return b;
        int c = cuda::atomic_ref<int, cuda::thread_scope_device>(parents[b]).load(cuda::memory_order_relaxed);
        if (c != b)
            atomicCAS(parents + a, b, c);
        a = b;
    }
    return 0;
}
__device__ void join(int a, int b, int *parents) {
    while (true) {
        a = root(a, parents);
        b = root(b, parents);
        if (a == b)
            return;
        int hi = max(a, b), lo = min(a, b);
        int prev = atomicCAS(parents + hi, hi, lo);
        if (prev == hi)
            return;
        a = prev;
        b = lo;
    }
}
__global__ void init_parents(int n, int *parents) {
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t)gridDim.x * kThreads)
        parents[i] = i;
}
__global__ void write_roots(int n, int *parents, int64_t *roots) {
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t)gridDim.x * kThreads)
        roots[i] = root(i, parents);
}
__global__ void count_runs(const bool *occupied, int grid_size, int64_t *counts) {
    for (int row = blockIdx.x * kThreads + threadIdx.x; row < grid_size * grid_size;
         row += gridDim.x * kThreads) {
        int c = 0;
        bool prev = true;
        for (int z = 0; z < grid_size; ++z) {
            bool now = occupied[(int64_t)row * grid_size + z];
            c += prev && !now;
            prev = now;
        }
        counts[row] = c;
    }
}
__global__ void fill_runs(const bool *occupied, int grid_size, const int64_t *offsets, int64_t *starts,
                          int64_t *ends) {
    for (int row = blockIdx.x * kThreads + threadIdx.x; row < grid_size * grid_size;
         row += gridDim.x * kThreads) {
        int64_t next = offsets[row];
        bool prev = true;
        for (int z = 0; z <= grid_size; ++z) {
            bool now = z == grid_size || occupied[(int64_t)row * grid_size + z];
            if (prev && !now)
                starts[next] = (int64_t)row * grid_size + z;
            if (!prev && now)
                ends[next++] = (int64_t)row * grid_size + z;
            prev = now;
        }
    }
}
__device__ int lookup(int64_t key, const int64_t *starts, const int64_t *ends, int num_runs,
                      const int64_t *partial, int num_partial) {
    auto k = lower_bound_index(partial, num_partial, key);
    if (k < num_partial && partial[k] == key)
        return num_runs + k + 1;
    k = lower_bound_index(starts, num_runs, key + 1) - 1;
    if (k >= 0 && key < ends[k])
        return k + 1;
    return -1;
}
__device__ int contact_mask(int dx, int dy, int dz) {
    int mask = 0;
    for (int b = 0; b < 8; ++b) {
        int x = b / 4, y = (b / 2) % 2, z = b % 2;
        if ((!dx || x == (dx > 0)) && (!dy || y == (dy > 0)) && (!dz || z == (dz > 0)))
            mask |= 1 << b;
    }
    return mask;
}
__global__ void union_runs(const int64_t *starts, const int64_t *ends, const int64_t *row_offsets,
                           int num_runs, int grid_size, int *parents) {
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < num_runs; i += gridDim.x * kThreads) {
        int64_t run_start = starts[i], run_end = ends[i];
        int row = run_start / grid_size, x = row / grid_size, y = row % grid_size,
            z_begin = run_start % grid_size, z_end = (run_end - 1) % grid_size + 1;
        if (x == 0 || x == grid_size - 1 || y == 0 || y == grid_size - 1 || z_begin == 0 ||
            z_end == grid_size)
            join(0, i + 1, parents);
        const int dxs[4] = {1, 0, 1, 1}, dys[4] = {0, 1, 1, -1};
        for (int d = 0; d < 4; ++d) {
            int xx = x + dxs[d], yy = y + dys[d];
            if (xx >= grid_size || yy < 0 || yy >= grid_size)
                continue;
            int64_t base = ((int64_t)xx * grid_size + yy) * grid_size;
            // First run whose exclusive end is >= z_begin. Equality means diagonal contact.
            int neighbor = xx * grid_size + yy;
            int j = row_offsets[neighbor], last = row_offsets[neighbor + 1];
            while (j < last && ends[j] < base + z_begin)
                ++j;
            for (; j < last && starts[j] <= base + z_end; ++j)
                join(i + 1, j + 1, parents);
        }
    }
}
// Only exposed faces with at least one background voxel reach the exterior.
__device__ bool touches_exterior(int x, int y, int z, int grid_size, int mask) {
    return ((x == 0 && (mask & contact_mask(-1, 0, 0))) ||
            (x == grid_size - 1 && (mask & contact_mask(1, 0, 0))) ||
            (y == 0 && (mask & contact_mask(0, -1, 0))) ||
            (y == grid_size - 1 && (mask & contact_mask(0, 1, 0))) ||
            (z == 0 && (mask & contact_mask(0, 0, -1))) ||
            (z == grid_size - 1 && (mask & contact_mask(0, 0, 1))));
}

__global__ void union_partial(const int64_t *keys, const int *masks, int num_partial, const int64_t *starts,
                              const int64_t *ends, int num_runs, int grid_size, int *parents) {
    for (int i = blockIdx.x * kThreads + threadIdx.x; i < num_partial; i += gridDim.x * kThreads) {
        int mask = masks[i];
        if (!mask)
            continue;
        int64_t key = keys[i];
        int z = key % grid_size, y = (key / grid_size) % grid_size, x = key / grid_size / grid_size;
        if (touches_exterior(x, y, z, grid_size, mask))
            join(0, num_runs + i + 1, parents);
        for (int dx = -1; dx <= 1; ++dx)
            for (int dy = -1; dy <= 1; ++dy)
                for (int dz = -1; dz <= 1; ++dz) {
                    if (!dx && !dy && !dz)
                        continue;
                    if (!(mask & contact_mask(dx, dy, dz)))
                        continue;
                    int xx = x + dx, yy = y + dy, zz = z + dz;
                    if (xx < 0 || xx >= grid_size || yy < 0 || yy >= grid_size || zz < 0 || zz >= grid_size)
                        continue;
                    int other = lookup(((int64_t)xx * grid_size + yy) * grid_size + zz, starts, ends,
                                       num_runs, keys, num_partial);
                    if (other < 0)
                        continue;
                    if (other > num_runs && !(masks[other - num_runs - 1] & contact_mask(-dx, -dy, -dz)))
                        continue;
                    join(num_runs + i + 1, other, parents);
                }
    }
}
// One incident background root per corner: all remaining incident fine cells
// touch this corner, and are therefore in one 26-connected equality class.
__device__ int corner_root(int64_t key, int grid_size, const int64_t *starts, const int64_t *ends,
                           int num_runs, const int64_t *partial, const int *masks, int num_partial,
                           const int64_t *roots) {
    int fine = 2 * grid_size, gp = fine + 1, z = key % gp, y = (key / gp) % gp, x = key / gp / gp;
    for (int dx = -1; dx <= 0; ++dx)
        for (int dy = -1; dy <= 0; ++dy)
            for (int dz = -1; dz <= 0; ++dz) {
                int xx = x + dx, yy = y + dy, zz = z + dz;
                if (xx < 0 || xx >= fine || yy < 0 || yy >= fine || zz < 0 || zz >= fine)
                    return 0;
                int node = lookup(((int64_t)(xx / 2) * grid_size + yy / 2) * grid_size + zz / 2, starts, ends,
                                  num_runs, partial, num_partial);
                if (node < 0)
                    continue;
                if (node > num_runs) {
                    int bit = ((xx % 2) * 2 + yy % 2) * 2 + zz % 2;
                    if (!(masks[node - num_runs - 1] & (1 << bit)))
                        continue;
                }
                return roots[node];
            }
    return -1;
}
__global__ void map_corners(const int64_t *keys, int64_t n, int grid_size, const int64_t *starts,
                            const int64_t *ends, int num_runs, const int64_t *partial, const int *masks,
                            int num_partial, const int64_t *roots, int64_t *out) {
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t)gridDim.x * kThreads)
        out[i] = corner_root(keys[i], grid_size, starts, ends, num_runs, partial, masks, num_partial, roots);
}
__global__ void seed_corners(const int64_t *keys, const float *values, int64_t n, float iso, int grid_size,
                             const int64_t *starts, const int64_t *ends, int num_runs, const int64_t *partial,
                             const int *masks, int num_partial, const int64_t *roots, int *seeds,
                             int *counts) {
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * kThreads) {
        int r = corner_root(keys[i], grid_size, starts, ends, num_runs, partial, masks, num_partial, roots);
        if (r < 0)
            continue;
        // Track below, above, and exactly on the isosurface separately.
        int bit = values[i] < iso ? 1 : values[i] > iso ? 2 : 4;
        atomicOr(seeds + r, bit);
        atomicAdd(counts + r, 1);
    }
}

void check_tensor(const torch::Tensor &t, torch::ScalarType dtype, const c10::Device &device, int dim) {
    TORCH_CHECK(t.is_cuda() && t.device() == device, "all inputs must share one CUDA device");
    TORCH_CHECK(t.scalar_type() == dtype && t.is_contiguous() && t.dim() == dim,
                "invalid dtype, shape or contiguity");
}
void check_bounds(const torch::Tensor &t, int64_t lower_bound_index, int64_t upper) {
    TORCH_CHECK(t.numel() == 0 ||
                    (t.min().item<int64_t>() >= lower_bound_index && t.max().item<int64_t>() < upper),
                "index out of range");
}
void check_sorted(const torch::Tensor &t) {
    TORCH_CHECK(t.numel() < 2 || (t.slice(0, 1) > t.slice(0, 0, -1)).all().item<bool>(),
                "indices must be check_sorted and unique");
}
void validate_background(torch::Tensor keys, int64_t grid_size, torch::Tensor starts, torch::Tensor ends,
                         torch::Tensor partial, torch::Tensor masks, torch::Tensor roots) {
    TORCH_CHECK(keys.is_cuda());
    auto d = keys.device();
    check_tensor(keys, torch::kInt64, d, 1);
    check_tensor(starts, torch::kInt64, d, 1);
    check_tensor(ends, torch::kInt64, d, 1);
    check_tensor(partial, torch::kInt64, d, 1);
    check_tensor(masks, torch::kInt32, d, 1);
    check_tensor(roots, torch::kInt64, d, 1);
    TORCH_CHECK(grid_size > 0 && grid_size <= 1024 && starts.numel() == ends.numel() &&
                partial.numel() == masks.numel());
    TORCH_CHECK(roots.numel() == starts.numel() + partial.numel() + 1 && roots.numel() < INT_MAX);
    const int64_t gp = 2 * grid_size + 1, macro = grid_size * grid_size * grid_size;
    check_bounds(keys, 0, gp * gp * gp);
    check_bounds(partial, 0, macro);
    check_bounds(masks, 0, 256);
    check_bounds(roots, 0, roots.numel());
    check_bounds(starts, 0, macro);
    check_bounds(ends, 1, macro + 1);
    check_sorted(starts);
    check_sorted(partial);
    TORCH_CHECK((ends > starts).all().item<bool>());
    TORCH_CHECK(starts.numel() < 2 || (starts.slice(0, 1) >= ends.slice(0, 0, -1)).all().item<bool>());
}
} // namespace
std::vector<torch::Tensor> background(torch::Tensor occupied, torch::Tensor partial, torch::Tensor masks,
                                      int64_t grid_size) {
    TORCH_CHECK(occupied.is_cuda());
    const auto d = occupied.device();
    check_tensor(occupied, torch::kBool, d, 1);
    check_tensor(partial, torch::kInt64, d, 1);
    check_tensor(masks, torch::kInt32, d, 1);
    TORCH_CHECK(grid_size > 0 && grid_size <= 1024 && occupied.numel() == grid_size * grid_size * grid_size &&
                partial.numel() == masks.numel());
    TORCH_CHECK(partial.numel() < INT_MAX);
    check_bounds(partial, 0, grid_size * grid_size * grid_size);
    check_bounds(masks, 0, 256);
    check_sorted(partial);
    const c10::cuda::CUDAGuard guard(d);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto opts = partial.options();
    auto counts = torch::empty({grid_size * grid_size}, opts);
    count_runs<<<blocks(grid_size * grid_size), kThreads, 0, stream>>>(occupied.data_ptr<bool>(), grid_size,
                                                                       counts.data_ptr<int64_t>());
    auto offsets = torch::cat({torch::zeros({1}, opts), counts.cumsum(0)});
    // The prefix sum gives each row a disjoint range of run IDs.
    int64_t num_runs = offsets[-1].item<int64_t>(), num_partial = partial.numel(),
            n = num_runs + num_partial + 1;
    TORCH_CHECK(n < INT_MAX, "background node count exceeds int32");
    auto starts = torch::empty({num_runs}, opts), ends = torch::empty({num_runs}, opts);
    auto parents = torch::empty({n}, opts.dtype(torch::kInt32)), roots = torch::empty({n}, opts);
    fill_runs<<<blocks(grid_size * grid_size), kThreads, 0, stream>>>(
        occupied.data_ptr<bool>(), grid_size, offsets.data_ptr<int64_t>(), starts.data_ptr<int64_t>(),
        ends.data_ptr<int64_t>());
    init_parents<<<blocks(n), kThreads, 0, stream>>>(n, parents.data_ptr<int>());
    union_runs<<<blocks(num_runs), kThreads, 0, stream>>>(
        starts.data_ptr<int64_t>(), ends.data_ptr<int64_t>(), offsets.data_ptr<int64_t>(), num_runs,
        grid_size, parents.data_ptr<int>());
    union_partial<<<blocks(num_partial), kThreads, 0, stream>>>(
        partial.data_ptr<int64_t>(), masks.data_ptr<int>(), num_partial, starts.data_ptr<int64_t>(),
        ends.data_ptr<int64_t>(), num_runs, grid_size, parents.data_ptr<int>());
    write_roots<<<blocks(n), kThreads, 0, stream>>>(n, parents.data_ptr<int>(), roots.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {starts, ends, roots};
}
torch::Tensor map_corners_api(torch::Tensor keys, int64_t grid_size, torch::Tensor starts, torch::Tensor ends,
                              torch::Tensor partial, torch::Tensor masks, torch::Tensor roots) {
    TORCH_CHECK(keys.is_cuda());
    const c10::cuda::CUDAGuard guard(keys.device());
    validate_background(keys, grid_size, starts, ends, partial, masks, roots);
    auto out = torch::empty_like(keys);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    map_corners<<<blocks(keys.numel()), kThreads, 0, stream>>>(
        keys.data_ptr<int64_t>(), keys.numel(), grid_size, starts.data_ptr<int64_t>(),
        ends.data_ptr<int64_t>(), starts.numel(), partial.data_ptr<int64_t>(), masks.data_ptr<int>(),
        partial.numel(), roots.data_ptr<int64_t>(), out.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
std::vector<torch::Tensor> seed_api(torch::Tensor keys, torch::Tensor values, double iso, int64_t grid_size,
                                    torch::Tensor starts, torch::Tensor ends, torch::Tensor partial,
                                    torch::Tensor masks, torch::Tensor roots) {
    TORCH_CHECK(keys.is_cuda());
    const c10::cuda::CUDAGuard guard(keys.device());
    validate_background(keys, grid_size, starts, ends, partial, masks, roots);
    check_tensor(values, torch::kFloat32, keys.device(), 1);
    TORCH_CHECK(values.numel() == keys.numel() && std::isfinite(iso) && std::isfinite((float)iso));
    TORCH_CHECK(torch::isfinite(values).all().item<bool>());
    auto seeds = torch::zeros({roots.numel()}, roots.options().dtype(torch::kInt32)),
         counts = torch::zeros_like(seeds);
    seeds[0] = 2;
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    seed_corners<<<blocks(keys.numel()), kThreads, 0, stream>>>(
        keys.data_ptr<int64_t>(), values.data_ptr<float>(), keys.numel(), iso, grid_size,
        starts.data_ptr<int64_t>(), ends.data_ptr<int64_t>(), starts.numel(), partial.data_ptr<int64_t>(),
        masks.data_ptr<int>(), partial.numel(), roots.data_ptr<int64_t>(), seeds.data_ptr<int>(),
        counts.data_ptr<int>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {seeds, counts};
}
__global__ void union_cell_corners(const int64_t *cells, int64_t n, int *parents) {
    for (int64_t i = (int64_t)blockIdx.x * kThreads + threadIdx.x; i < n; i += (int64_t)gridDim.x * kThreads)
        for (int j = 1; j < 8; ++j)
            join(cells[8 * i], cells[8 * i + j], parents);
}
torch::Tensor cell_components(torch::Tensor cells, int64_t n) {
    TORCH_CHECK(cells.is_cuda());
    check_tensor(cells, torch::kInt64, cells.device(), 2);
    TORCH_CHECK(cells.size(1) == 8 && n >= 0 && n < INT_MAX);
    const c10::cuda::CUDAGuard guard(cells.device());
    check_bounds(cells, 0, n);
    auto stream = c10::cuda::getCurrentCUDAStream().stream();
    auto parents = torch::empty({n}, cells.options().dtype(torch::kInt32)),
         roots = torch::empty({n}, cells.options());
    init_parents<<<blocks(n), kThreads, 0, stream>>>(n, parents.data_ptr<int>());
    union_cell_corners<<<blocks(cells.size(0)), kThreads, 0, stream>>>(
        cells.data_ptr<int64_t>(), cells.size(0), parents.data_ptr<int>());
    write_roots<<<blocks(n), kThreads, 0, stream>>>(n, parents.data_ptr<int>(), roots.data_ptr<int64_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return roots;
}
void bind_cell_bk(pybind11::module_ &);
void bind_cell_repair_ops(pybind11::module_ &m) {
    m.def("background", &background);
    m.def("map_corners", &map_corners_api);
    m.def("seed", &seed_api);
    m.def("cell_components", &cell_components);
    bind_cell_bk(m);
}
