// Greedy farthest-point sampling on an integer voxel lattice. A larger key
// wins on distance, then on the smaller original index (torch.argmax).
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <climits>
#include <torch/types.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/cuda/CUDAContext.h>
namespace voxel_fps {
using Key = unsigned long long;
__device__ __forceinline__ Key pack_candidate(int distance, int index) {
    return (Key(distance) << 32) | (UINT_MAX - unsigned(index));
}
__device__ __forceinline__ Key warp_max(Key k) {
    for (int offset = 16; offset; offset /= 2)
        k = max(k, __shfl_down_sync(~0u, k, offset));
    return k;
}
__device__ __forceinline__ int squared_distance(int3 a, int3 b) {
    const int dx = a.x - b.x, dy = a.y - b.y, dz = a.z - b.z;
    return dx * dx + dy * dy + dz * dz;
}

// All blocks are resident. Each owns a contiguous tile, so nearest distances
// survive in registers across the entire greedy sequence.
template <int Threads, int Items>
__global__ void sample(const int3 *__restrict__ voxels, int n, int count, Key *scratch, int64_t *out) {
    __shared__ Key warp_winners[Threads / 32], grid_winner;
    auto grid = cooperative_groups::this_grid();
    const int tid = threadIdx.x, first = int(blockIdx.x) * Threads * Items + tid;
    int3 points[Items];
    int nearest_sq[Items];
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        int i = first + j * Threads;
        points[j] = i < n ? voxels[i] : make_int3(0, 0, 0);
        nearest_sq[j] = INT_MAX;
    }
    int selected = 0;
    if (!blockIdx.x && !tid)
        out[0] = selected;
    for (int step = 1; step < count; step++) {
        int3 selected_point = voxels[selected];
        Key best = 0;
#pragma unroll
        for (int j = 0; j < Items; j++) {
            int i = first + j * Threads;
            if (i < n) {
                nearest_sq[j] = min(nearest_sq[j], squared_distance(selected_point, points[j]));
                best = max(best, pack_candidate(nearest_sq[j], i));
            }
        }
        Key *block_winners = scratch + (step & 1) * gridDim.x;
        best = warp_max(best);
        if (tid % 32 == 0)
            warp_winners[tid / 32] = best;
        __syncthreads();
        if (tid < 32) {
            best = warp_max(tid < Threads / 32 ? warp_winners[tid] : 0);
            if (tid == 0)
                block_winners[blockIdx.x] = best;
        }
        // Alternating slots keep the previous grid winner readable until every
        // block has finished selecting the next point.
        grid.sync();
        if (tid < 32) {
            best = 0;
            for (unsigned b = tid; b < gridDim.x; b += 32)
                best = max(best, block_winners[b]);
            best = warp_max(best);
            if (!tid)
                grid_winner = best;
        }
        __syncthreads();
        selected = UINT_MAX - unsigned(grid_winner);
        if (!tid && !blockIdx.x)
            out[step] = selected;
    }
}

} // namespace voxel_fps

// An empty result requests the general PyTorch implementation.
torch::Tensor cuda_voxel_fps(torch::Tensor voxels, int count, int resolution) {
    TORCH_CHECK(voxels.is_cuda() && voxels.scalar_type() == torch::kInt32 && voxels.is_contiguous() &&
                    voxels.dim() == 2 && voxels.size(1) == 3,
                "expected contiguous CUDA int32 voxel coordinates [N,3]");
    auto options = voxels.options().dtype(torch::kInt64);
    auto fallback = [&]() { return torch::empty({0}, options); };
    if (count < 2 || count > voxels.size(0) || voxels.size(0) > INT_MAX || resolution < 1 ||
        resolution > 2048 || (resolution & (resolution - 1)))
        return fallback();
    const c10::cuda::CUDAGuard guard(voxels.device());
    const auto *props = at::cuda::getCurrentDeviceProperties();
    constexpr int threads = 256, items = 4;
    int n = voxels.size(0), blocks = 1 + (n - 1) / (threads * items);
    if (!props->cooperativeLaunch)
        return fallback();
    auto kernel = voxel_fps::sample<threads, items>;
    int resident;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kernel, threads, 0));
    if (blocks > resident * props->multiProcessorCount)
        return fallback();
    // In this range the squared integer distance is below 2^24, so all
    // three scaled FP32 terms and their sum in the reference are exact.
    auto limits = at::aminmax(voxels);
    if (std::get<0>(limits).item<int>() < 0 || std::get<1>(limits).item<int>() >= resolution)
        return fallback();
    auto result = torch::empty({count}, options);
    auto workspace = torch::empty({2 * blocks}, options);
    auto points = reinterpret_cast<const int3 *>(voxels.data_ptr<int>());
    auto keys = reinterpret_cast<voxel_fps::Key *>(workspace.data_ptr<int64_t>());
    auto output = result.data_ptr<int64_t>();
    void *args[] = {&points, &n, &count, &keys, &output};
    C10_CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void *>(kernel), dim3(blocks), dim3(threads),
                                               args, 0, at::cuda::getCurrentCUDAStream()));
    return result;
}
