#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "attention.cuh"

// Each block rotates all heads of one token. Compute angles in double precision.
template <typename scalar_t>
__global__ void rope_nd_cuda_kernel(const int N, const int H, const int D,
                                    const scalar_t *__restrict__ tokens, const float *__restrict__ pos,
                                    const int dim, const float base, const float fwd,
                                    scalar_t *__restrict__ out) {

    extern __shared__ double shared[];
    double *shared_inv_freq = shared + D;

    const int b = blockIdx.x / N;
    const int n = blockIdx.x % N;

    const int Q = D / (2 * dim);

    if (threadIdx.x < Q) {
        shared_inv_freq[threadIdx.x] = static_cast<double>(
            fwd * exp(-log(static_cast<double>(base)) * (static_cast<double>(threadIdx.x) / Q)));
    }
    __syncthreads();

    // start of X or Y part
    const int X = threadIdx.x / (D / dim);
    const int m = (X * D / dim) + (threadIdx.x % Q); // index of u_Y or u_X

    // grab the cos,sin appropriate for me
    const double freq = pos[blockIdx.x * dim + X] * shared_inv_freq[threadIdx.x % Q];
    const double freq_cos = cos(freq);
    const double freq_sin = sin(freq);

    for (int h = 0; h < H; h++) {
        shared[threadIdx.x] =
            static_cast<double>(tokens[static_cast<size_t>(b) * N * H * D + static_cast<size_t>(n) * H * D +
                                       h * D + threadIdx.x]);
        __syncthreads();

        const double u = shared[m];
        const double v = shared[m + Q];

        scalar_t *out_item =
            out + (static_cast<size_t>(b) * N * H * D + static_cast<size_t>(n) * H * D + h * D + threadIdx.x);
        if ((threadIdx.x % (D / dim)) < Q)
            *out_item = static_cast<scalar_t>(u * freq_cos - v * freq_sin);
        else
            *out_item = static_cast<scalar_t>(v * freq_cos + u * freq_sin);
        __syncthreads();
    }
}

void rope_nd_cuda(torch::Tensor tokens, torch::Tensor positions, float base, float fwd, torch::Tensor out) {
    TORCH_CHECK(tokens.is_cuda() && positions.device() == tokens.device() && out.device() == tokens.device(),
                "tokens, positions and output must be on the same CUDA device");
    TORCH_CHECK(tokens.dim() == 4 && positions.dim() == 3 && positions.size(0) == tokens.size(0) &&
                    positions.size(1) == tokens.size(1),
                "expected tokens [B,N,H,D] and positions [B,N,axes]");
    TORCH_CHECK(positions.scalar_type() == torch::kFloat, "positions must be float32");
    TORCH_CHECK(out.sizes() == tokens.sizes() && out.scalar_type() == tokens.scalar_type(),
                "output must have the same shape and dtype as tokens");
    TORCH_CHECK(tokens.is_contiguous() && positions.is_contiguous() && out.is_contiguous(),
                "RoPE requires contiguous tensors");

    const int dim = positions.size(2);
    const int width = tokens.size(3);
    TORCH_CHECK(dim > 0 && width > 0 && width <= 1024 && width % (2 * dim) == 0,
                "head width must be a positive multiple of twice the number of axes and at most 1024");
    if (tokens.numel() == 0)
        return;

    const c10::cuda::CUDAGuard guard(tokens.device());
    const int blocks = tokens.size(0) * tokens.size(1);
    const int shared_bytes = sizeof(double) * (width + width / (2 * dim));
    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, tokens.scalar_type(), "rope_nd_cuda", [&] {
            rope_nd_cuda_kernel<scalar_t><<<blocks, width, shared_bytes, at::cuda::getCurrentCUDAStream()>>>(
                tokens.size(1), tokens.size(2), width, tokens.data_ptr<scalar_t>(),
                positions.data_ptr<float>(), dim, base, fwd, out.data_ptr<scalar_t>());
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// FP16 inference views are slices of wider projections. Keep the row strides
// so Q/K and the SwiGLU halves do not need contiguous copies.
struct alignas(16) Half8 {
    at::Half v[8];
};

struct Rows {
    const Half8 *data;
    int64_t outer, inner;
    int rows;

    __device__ const Half8 *operator[](int row) const {
        return data + (row / rows) * outer + (row % rows) * inner;
    }
};

static Rows packed_rows(const at::Tensor &x) {
    TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 3 &&
                x.stride(2) == 1 && x.size(2) % 8 == 0 &&
                x.stride(0) % 8 == 0 && x.stride(1) % 8 == 0 &&
                reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
                "expected aligned FP16 CUDA rows [groups, rows, width]");
    return {static_cast<const Half8 *>(x.data_ptr()), x.stride(0) / 8,
            x.stride(1) / 8, static_cast<int>(x.size(1))};
}

__device__ float warp_sum(float x) {
    #pragma unroll
    for (int delta = 16; delta; delta /= 2)
        x += __shfl_xor_sync(0xffffffff, x, delta);
    return x;
}

template <int Threads>
__device__ float row_sum(float sum) {
    sum = warp_sum(sum);
    if constexpr (Threads == 256) {
        __shared__ float partial[8];
        if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = sum;
        __syncthreads();
        sum = warp_sum(threadIdx.x % 32 < 8 ? partial[threadIdx.x % 32] : 0.f);
    }
    return sum;
}

template <int Threads, bool Center>
__global__ void norm_kernel(Rows x, const at::Half *weight, const at::Half *bias,
                            Half8 *out, int count, int packs, float eps) {
    const int row = blockIdx.x * (256 / Threads) + threadIdx.x / Threads;
    if (row >= count) return;
    const int col = threadIdx.x % Threads;
    Half8 data;
    if (col < packs) data = x[row][col];
    float mean = 0.f;
    if constexpr (Center) {
        if (col < packs) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) mean += float(data.v[i]);
        }
        mean = row_sum<Threads>(mean) / (8 * packs);
        // All warps must finish reading the partial means before reuse.
        if constexpr (Threads == 256) __syncthreads();
    }
    float sum = 0.f;
    if (col < packs) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = float(data.v[i]) - mean;
            sum = fmaf(v, v, sum);
        }
    }
    sum = row_sum<Threads>(sum);
    if (col < packs) {
        const float inv = rsqrtf(sum / (8 * packs) + eps);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = (float(data.v[i]) - mean) * inv;
            const float scale = weight ? float(weight[8 * col + i]) : 1.f;
            if (Center && bias)
                v = __fmaf_rn(v, scale, float(bias[8 * col + i]));
            else
                v *= scale;
            data.v[i] = v;
        }
        out[int64_t(row) * packs + col] = data;
    }
}

template <bool Center>
static at::Tensor norm_cuda(const at::Tensor &x, const std::optional<at::Tensor> &weight,
                            const std::optional<at::Tensor> &bias, float eps) {
    auto input = packed_rows(x);
    TORCH_CHECK(x.size(2) > 0 && x.size(2) <= 2048, "expected norm width in [8, 2048]");
    for (const auto *param : {&weight, &bias}) {
        if (!*param) continue;
        const auto &t = **param;
        TORCH_CHECK(t.device() == x.device() && t.is_contiguous() && t.scalar_type() == at::kHalf &&
                    t.dim() == 1 && t.numel() == x.size(2), "invalid norm weight or bias");
    }
    const c10::cuda::CUDAGuard guard(x.device());
    auto y = at::empty(x.sizes(), x.options());
    if (!x.numel()) return y;
    const int rows = x.numel() / x.size(2), packs = x.size(2) / 8;
    const auto *w = weight ? weight->data_ptr<at::Half>() : nullptr;
    const auto *b = bias ? bias->data_ptr<at::Half>() : nullptr;
    auto *out = static_cast<Half8 *>(y.data_ptr());
    auto stream = at::cuda::getCurrentCUDAStream();
    if (packs <= 32)
        norm_kernel<32, Center><<<(rows + 7) / 8, 256, 0, stream>>>(input, w, b, out, rows, packs, eps);
    else
        norm_kernel<256, Center><<<rows, 256, 0, stream>>>(input, w, b, out, rows, packs, eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

__global__ void swiglu_kernel(Rows gate, Rows value, Half8 *out, int64_t count, int packs) {
    const int64_t idx = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    const int row = idx / packs, col = idx % packs;
    Half8 a = gate[row][col], b = value[row][col];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = a.v[i];
        a.v[i] = (g / (1.f + expf(-g))) * float(b.v[i]);
    }
    out[idx] = a;
}

static at::Tensor swiglu_cuda(const at::Tensor &gate, const at::Tensor &value) {
    TORCH_CHECK(gate.sizes() == value.sizes() && gate.device() == value.device(),
                "SwiGLU inputs must have the same shape and device");
    const c10::cuda::CUDAGuard guard(gate.device());
    auto a = packed_rows(gate), b = packed_rows(value);
    auto y = at::empty(gate.sizes(), gate.options());
    const int64_t count = gate.numel() / 8;
    if (!count) return y;
    swiglu_kernel<<<(count + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        a, b, static_cast<Half8 *>(y.data_ptr()), count, gate.size(2) / 8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rope_nd", &rope_nd_cuda, "Apply rotary position embeddings on CUDA");
    m.def("rms_norm", [](const at::Tensor &x, const std::optional<at::Tensor> &weight, float eps) {
        return norm_cuda<false>(x, weight, std::nullopt, eps);
    });
    m.def("layer_norm", &norm_cuda<true>);
    m.def("swiglu", &swiglu_cuda);
    m.def("attention", &kandi::attention);
    m.def("windowed_attention", &kandi::windowed_attention);
}
