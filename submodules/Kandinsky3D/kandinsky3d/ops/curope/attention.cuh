
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <climits>
#include <optional>

namespace kandi {
using U = unsigned;
constexpr int B = 32, W = 4, T = W * 32; // Keys per tile, warps and threads per block.
__host__ __device__ constexpr int heads(int d) { return d == 48 ? 24 : 12; }
__device__ __forceinline__ void mma(float4 &c, uint4 a, U b0, U b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ U pack(float a, float b) {
    U p;
    asm("cvt.rn.f16x2.f32 %0,%1,%2;" : "=r"(p) : "f"(b), "f"(a));
    return p;
}
__device__ __forceinline__ float reduce_max(float m) {
    m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, 1));
    return fmaxf(m, __shfl_xor_sync(0xffffffff, m, 2));
}
__device__ __forceinline__ float reduce_sum(float m) {
    m += __shfl_xor_sync(0xffffffff, m, 1);
    return m + __shfl_xor_sync(0xffffffff, m, 2);
}
// Each full 64-column group uses an XOR swizzle within a 128-byte row.
// The remaining 16 or 32 columns occupy separate stripes.
template <int D> __device__ __forceinline__ U addr(U sm, int row, int stripe) {
    if (stripe < (D / 64) * 8) return sm + 16 * ((stripe / 8) * B * 8 + row * 8 + ((stripe ^ row) & 7));
    return sm + 16 * (stripe * B + (row ^ stripe));
}
template <bool transpose> __device__ __forceinline__ uint4 load4(U p) {
    uint4 b;
    if constexpr (transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                     : "r"(p));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
                     : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                     : "r"(p));
    return b;
}
template <int D> __device__ __forceinline__ void fetch(U sm, const half *x, int pitch, int remaining) {
    constexpr int full = D / 64 * 8, rest = D / 8 - full;
#pragma unroll
    for (int part = 0; part < 2; part++) {
        const int width = part ? rest : full;
#pragma unroll
        for (int i = 0; i < width * B; i += T) {
            int t = i + threadIdx.x;
            if (t < width * B) {
                int r = t / width, s = (part ? full : 0) + t % width;
                bool valid = r < remaining;
                U to = addr<D>(sm, r, s);
                auto from = x + (valid ? r * pitch : 0) + s * 8;
                asm volatile("cp.async.ca.shared.global [%0],[%1],16,%2;" ::"r"(to), "l"(from),
                             "r"(valid ? 16 : 0)
                             : "memory");
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void partial(uint2 &c, uint4 a, U u, U v) {
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 "
        "{%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
        : "+r"(c.x), "+r"(c.y)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(u), "r"(v));
}
__device__ __forceinline__ void promote(float4 &c, uint2 a) {
    const auto x = __half22float2(*reinterpret_cast<half2 *>(&a.x));
    const auto y = __half22float2(*reinterpret_cast<half2 *>(&a.y));
    c.x += x.x;
    c.y += x.y;
    c.z += y.x;
    c.w += y.y;
}
// Keep fast math local to attention. RoPE and normalization also use this extension.
__device__ __forceinline__ float exp2_fast(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float reciprocal(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(y) : "f"(x));
    return y;
}

// The sparse VAE has a runtime sequence length and interleaved [Q,K,V] rows.
template <int Rows, int Cols, int D, bool Local = false>
__global__ void __launch_bounds__(T) kandi_attention(const half *__restrict__ q, const half *__restrict__ k,
                                                     const half *__restrict__ v, half *out, int vpitch,
                                                     int length, int window) {
    extern __shared__ __align__(128) unsigned char storage[];
    constexpr int size = B * D * 2, S = (Local ? 16 : heads(D)) * D, pitch = Local ? 3 * S : S;
    const int M = Local ? length : Rows, N = Local ? length : Cols;
    const int base = blockIdx.x * W * 16;
    const int first = Local ? max(0, base - window) : 0;
    const int stop = Local ? min(N, base + W * 16 + window) : N;
    constexpr float logscale = 1.4426950408889634f / (D == 144 ? 12.f : D == 96 ? 9.797958971132712f : 6.928203230275509f);
    U sm = __cvta_generic_to_shared(storage);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = (blockIdx.x * W + warp) * 16 + lane / 4;
    int h = blockIdx.y * D;
    q += h + 2 * (lane % 4);
    k += h;
    v += h;
    out += h + 2 * (lane % 4);
    fetch<D>(sm, k + first * pitch, pitch, N - first);
    fetch<D>(sm + size, v + first * vpitch, vpitch, N - first);
    uint4 qr[D / 16];
#pragma unroll
    for (int d = 0; d < D / 16; d++) {
        auto a = (const U *)(q + 16 * d + (row < M ? row : 0) * pitch);
        auto b = (const U *)(q + 16 * d + (row + 8 < M ? row + 8 : 0) * pitch);
        qr[d] = {a[0], b[0], a[4], b[4]};
    }
    float4 o[D / 8] = {};
    // A row's first tile can be fully masked. Keep its initial max finite so
    // masked probabilities are zero until the first valid key arrives.
    const float initial = Local ? -FLT_MAX : -INFINITY;
    float2 m = {initial, initial}, z = {};
#pragma unroll 1
    for (int i = 0, col = first; col < stop; i++, col += B) {
        int next = col + B < stop ? col + B : first;
        U here = sm + (i & 1) * 2 * size, other = sm + ((i + 1) & 1) * 2 * size;
        // Committed groups alternate K and V. Wait for the current K,
        // leaving the current V and next K in flight.
        fetch<D>(other, k + next * pitch, pitch, !Local && Cols % B == 0 ? B : N - next);
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        float4 s[B / 8] = {};
#pragma unroll
        for (int d = 0; d < D / 16; d++) {
#pragma unroll
            for (int j = 0; j < B / 16; j++) {
                uint4 key = load4<false>(
                    addr<D>(here, j * 16 + (lane & 7) + ((lane >> 4) * 8), 2 * d + ((lane >> 3) & 1)));
                mma(s[2 * j], qr[d], key.x, key.y);
                mma(s[2 * j + 1], qr[d], key.z, key.w);
            }
        }
        fetch<D>(other + size, v + next * vpitch, vpitch, !Local && Cols % B == 0 ? B : N - next);
        if constexpr (Local) {
            if (col < base + W * 16 - 1 - window || col + B > min(N, base + window + 1)) {
#pragma unroll
                for (int j = 0; j < B / 8; j++) {
                    int c = col + j * 8 + 2 * (lane % 4);
                    if (c >= N || abs(c - row) > window) s[j].x = -INFINITY;
                    if (c + 1 >= N || abs(c + 1 - row) > window) s[j].y = -INFINITY;
                    if (c >= N || abs(c - row - 8) > window) s[j].z = -INFINITY;
                    if (c + 1 >= N || abs(c + 1 - row - 8) > window) s[j].w = -INFINITY;
                }
            }
        } else if constexpr (Cols % B) {
            if (i == Cols / B) {
#pragma unroll
                for (int j = 0; j < B / 8; j++) {
                    if (j * 8 + 2 * (lane % 4) >= N % B) s[j].x = s[j].z = -INFINITY;
                    if (j * 8 + 2 * (lane % 4) + 1 >= N % B) s[j].y = s[j].w = -INFINITY;
                }
            }
        }
        float2 peak = m;
#pragma unroll
        for (int j = 0; j < B / 8; j++) {
            peak.x = fmaxf(peak.x, fmaxf(s[j].x, s[j].y));
            peak.y = fmaxf(peak.y, fmaxf(s[j].z, s[j].w));
        }
        peak.x = reduce_max(peak.x);
        peak.y = reduce_max(peak.y);
        // Skip rescaling only when the entire warp's maxima are unchanged.
        if (__any_sync(0xffffffff, peak.x > m.x || peak.y > m.y)) {
            float ax = exp2_fast((m.x - peak.x) * logscale), ay = exp2_fast((m.y - peak.y) * logscale);
            m = peak;
            z.x *= ax;
            z.y *= ay;
#pragma unroll
            for (int j = 0; j < D / 8; j++) {
                o[j].x *= ax;
                o[j].y *= ax;
                o[j].z *= ay;
                o[j].w *= ay;
            }
        }
        uint4 prob[B / 16];
#pragma unroll
        for (int j = 0; j < B / 16; j++) {
            float4 a = s[2 * j], b = s[2 * j + 1];
            a.x = exp2_fast(a.x * logscale - m.x * logscale);
            a.y = exp2_fast(a.y * logscale - m.x * logscale);
            a.z = exp2_fast(a.z * logscale - m.y * logscale);
            a.w = exp2_fast(a.w * logscale - m.y * logscale);
            b.x = exp2_fast(b.x * logscale - m.x * logscale);
            b.y = exp2_fast(b.y * logscale - m.x * logscale);
            b.z = exp2_fast(b.z * logscale - m.y * logscale);
            b.w = exp2_fast(b.w * logscale - m.y * logscale);
            z.x += (a.x + a.y) + (b.x + b.y);
            z.y += (a.z + a.w) + (b.z + b.w);
            prob[j] = {pack(a.x, a.y), pack(a.z, a.w), pack(b.x, b.y), pack(b.z, b.w)};
        }
        asm volatile("cp.async.wait_group 2;" ::: "memory");
        __syncthreads();
        // Object self-attention and occupancy use FP16 partial sums. Promote after
        // each 32-key tile so the long reduction and rescaling stay FP32.
        if constexpr (!Local && (Rows == Cols || D == 48)) {
#pragma unroll
            for (int d = 0; d < D / 16; d++) {
                uint2 x = {}, y = {};
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    uint4 value =
                        load4<true>(addr<D>(here + size, j * 16 + (lane & 15), 2 * d + (lane >> 4)));
                    partial(x, prob[j], value.x, value.y);
                    partial(y, prob[j], value.z, value.w);
                }
                promote(o[2 * d], x);
                promote(o[2 * d + 1], y);
            }
        } else {
#pragma unroll
            for (int j = 0; j < B / 16; j++) {
#pragma unroll
                for (int d = 0; d < D / 16; d++) {
                    uint4 value =
                        load4<true>(addr<D>(here + size, j * 16 + (lane & 15), 2 * d + (lane >> 4)));
                    mma(o[2 * d], prob[j], value.x, value.y);
                    mma(o[2 * d + 1], prob[j], value.z, value.w);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    float x = reciprocal(reduce_sum(z.x)), y = reciprocal(reduce_sum(z.y));
#pragma unroll
    for (int d = 0; d < D / 8; d++) {
        if (row < M) *(U *)(out + 8 * d + row * S) = pack(o[d].x * x, o[d].y * x);
        if (row + 8 < M)
            *(U *)(out + 8 * d + (row + 8) * S) = pack(o[d].z * y, o[d].w * y);
    }
}

template <int M, int N, int D>
static at::Tensor run(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v) {
    auto out = at::empty(q.sizes(), q.options());
    constexpr int bytes = 4 * B * D * sizeof(half);
    kandi_attention<M, N, D><<<dim3((M + 63) / 64, heads(D)), T, bytes, at::cuda::getCurrentCUDAStream()>>>(
        static_cast<const half *>(q.data_ptr()), static_cast<const half *>(k.data_ptr()),
        static_cast<const half *>(v.data_ptr()), static_cast<half *>(out.data_ptr()), v.stride(0), 0, 0);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Empty means the caller should use its fallback. Never make contiguous copies.
static std::optional<at::Tensor> attention(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v) {
    if (!q.is_cuda() || k.device() != q.device() || v.device() != q.device() || q.dim() != 3 ||
        k.dim() != 3 || v.sizes() != k.sizes() || q.size(1) != heads(q.size(2)) || k.size(1) != q.size(1) ||
        q.size(2) != k.size(2) || !q.is_contiguous() || !k.is_contiguous() || v.stride(2) != 1 ||
        v.stride(1) != v.size(2) || v.stride(0) % 8 || v.stride(0) > 23040)
        return std::nullopt;
    for (const auto *t : {&q, &k, &v}) {
        if (t->scalar_type() != at::kHalf || t->is_neg() || reinterpret_cast<uintptr_t>(t->data_ptr()) % 16)
            return std::nullopt;
    }
    const c10::cuda::CUDAGuard guard(q.device());
    if (at::cuda::getCurrentDeviceProperties()->major < 8) return std::nullopt;
    const auto m = q.size(0), n = k.size(0), d = q.size(2);
    if (d == 48 && m == 262144) {
        if (n == 32768) return run<262144, 32768, 48>(q, k, v);
        if (n == 7471) return run<262144, 7471, 48>(q, k, v);
    }
    if (d == 144 && m == 32768) {
        if (n == 32768) return run<32768, 32768, 144>(q, k, v);
        if (n == 1951) return run<32768, 1951, 144>(q, k, v);
    }
    if (d == 96 && m == 7471) {
        if (n == 7471) return run<7471, 7471, 96>(q, k, v);
        if (n == 2309) return run<7471, 2309, 96>(q, k, v);
    }
    if (d == 96 && m == 1951 && n == 32768) return run<1951, 32768, 96>(q, k, v);
    return std::nullopt;
}

static std::optional<at::Tensor> windowed_attention(const at::Tensor &qkv, int window) {
    constexpr int H = 16, D = 48, S = H * D;
    if (!qkv.is_cuda() || qkv.scalar_type() != at::kHalf || qkv.dim() != 4 ||
        qkv.size(1) != 3 || qkv.size(2) != H || qkv.size(3) != D || !qkv.is_contiguous() ||
        qkv.is_neg() || !qkv.numel() || qkv.numel() > INT_MAX || window < 0 ||
        reinterpret_cast<uintptr_t>(qkv.data_ptr()) % 16)
        return std::nullopt;
    const c10::cuda::CUDAGuard guard(qkv.device());
    if (at::cuda::getCurrentDeviceProperties()->major < 8) return std::nullopt;
    const int n = qkv.size(0);
    const auto *q = static_cast<const half *>(qkv.data_ptr());
    auto out = at::empty({n, H, D}, qkv.options());
    kandi_attention<0, 0, D, true><<<dim3((n + 63) / 64, H), T, 4 * B * D * sizeof(half),
                                     at::cuda::getCurrentCUDAStream()>>>(
        q, q + S, q + 2 * S, static_cast<half *>(out.data_ptr()), 3 * S, n, std::min(window, n));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace kandi
