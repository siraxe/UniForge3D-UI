#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>

// Canonical stencil priority chooses equal-distance neighbors at rank 32.
// The attention sum uses descending support IDs after selection.
static __global__ void build(const int4* coords, int n, int f,
                                 unsigned long long* bits, int* base, int* invalid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int4 p = coords[i];
    if (p.x != 0 || unsigned(p.y) >= f || unsigned(p.z) >= f || unsigned(p.w) >= f) {
        atomicOr(invalid, 1);
        return;
    }
    int key = (p.y * f + p.z) * f + p.w;
    int previous = -1;
    if (i) {
        int4 a = coords[i - 1];
        // An invalid preceding row sets the flag in its own thread.
        if (unsigned(a.y) < f && unsigned(a.z) < f && unsigned(a.w) < f) {
            previous = (a.y * f + a.z) * f + a.w;
        }
    }
    if (key <= previous) atomicOr(invalid, 1);
    if (!i || key / 64 != previous / 64) base[key / 64] = i;
    atomicOr(bits + key / 64, 1ull << (key % 64));
}

__device__ int lookup(int x, int y, int z, int f, const unsigned long long* bits,
                      const int* base) {
    if (unsigned(x) >= f || unsigned(y) >= f || unsigned(z) >= f) return -1;
    int key = (x*f + y)*f + z;
    unsigned long long word = bits[key / 64], mask = 1ull << (key % 64);
    return (word & mask) ? base[key / 64] + __popcll(word & (mask - 1)) : -1;
}

__device__ int select_ids(int lane, int3 q, int f, const char4* offsets,
                          const unsigned long long* bits, const int* base, int start,
                          int* scratch, int& count) {
    int parity = ((q.x & 1)*2 + (q.y & 1))*2 + (q.z & 1);
    count = 0;
    for (int j = 0; j < 96 && count < 32; j += 32) {
        char4 o = offsets[parity*128 + j + lane];
        int id = o.w == 127 ? -1 : lookup(q.x/2 + o.x, q.y/2 + o.y, q.z/2 + o.z, f, bits, base);
        unsigned valid = __ballot_sync(0xffffffff, id >= 0);
        int slot = count + __popc(valid & ((1u << lane) - 1));
        if (id >= 0 && slot < 32) scratch[slot] = id - start;
        count += __popc(valid);
    }
    __syncwarp();
    count = min(32, count);
    int id = lane < count ? scratch[lane] : -1;
    for (int k = 2; k <= 32; k *= 2) {
        for (int j = k/2; j; j /= 2) {
            int peer = __shfl_xor_sync(0xffffffff, id, j);
            id = (((lane & k) == 0) == ((lane & j) == 0)) ? max(id, peer) : min(id, peer);
        }
    }
    return id;
}
#define MODE_REL 39
#define NUM_REL 35
#define BIAS_Q 0
#define FULL_MASK 0xffffffffu
__device__ __forceinline__ float smooth_rel_clamp_value(float x, float clamp_max) {
    if (clamp_max <= 0.0f) return x;

    const float shift = 0.1f * clamp_max;
    const float linear_limit = clamp_max - shift;

    const float ax = fabsf(x);
    if (ax <= linear_limit) return x;
    if (ax >= clamp_max) return copysignf(clamp_max, x);

    const float t = (ax - linear_limit) / shift;
    const float eased_t = t * (1.0f + t - t * t);
    return copysignf(linear_limit + shift * eased_t, x);
}

constexpr int kRadius = 5;  // floor(3 * sqrt(3)) at the native search radius
constexpr int kSide = 2 * kRadius + 1;
constexpr int kChannels = 96;
constexpr int kHead = 24;
constexpr int kColumns = 3 * kChannels;

static __global__ void project_offsets(
    float step, float coord_scale, float rel_clamp,
    const float* __restrict__ weights, __half* __restrict__ table
) {
    const int row = blockIdx.x;
    const int column = threadIdx.x;  // [projection, head, channel]
    __shared__ float features[MODE_REL];
    if (column == 0) {
        const float3 offset = make_float3((row / (kSide * kSide) - kRadius) * step,
            ((row / kSide) % kSide - kRadius) * step, (row % kSide - kRadius) * step);
        const float x = smooth_rel_clamp_value(offset.x, rel_clamp) * coord_scale;
        const float y = smooth_rel_clamp_value(offset.y, rel_clamp) * coord_scale;
        const float z = smooth_rel_clamp_value(offset.z, rel_clamp) * coord_scale;
        features[0] = x; features[1] = y; features[2] = z;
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
        for (int f = NUM_REL; f < MODE_REL; ++f) features[f] = 0.f;
    }
    __syncthreads();
    const int projection = column / kChannels;
    const int channel = column % kChannels;
    const float* w = weights + ((channel / kHead * 3 + projection) * MODE_REL * kHead) + channel % kHead;
    float sum = 0.f;
#pragma unroll
    for (int f = 0; f < NUM_REL; ++f) sum = __fmaf_rn(w[f * kHead], features[f], sum);
    if (projection != BIAS_Q) {
#pragma unroll
        for (int f = NUM_REL; f < MODE_REL; ++f) sum = __fmaf_rn(w[f * kHead], features[f], sum);
    }
    table[row * kColumns + column] = __float2half_rn(sum);
}


static __global__ void fused(const float3 *queries,int n,int f,const char4* off,const unsigned long long* bits,const int* base,
    int start,const float3* pos,const __half *qfeat,const __half *key,const __half *value_feat,int sk,int sv,
    const __half* table,float* out){
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    const int query = blockIdx.x * 4 + warp;
    if (query >= n) return;
    __shared__ int scratch[4][32];
    float3 x = queries[query];
    int3 iq = make_int3((x.x+1)*f,(x.y+1)*f,(x.z+1)*f);
    const int head=lane/8,d=lane%8;
    int count,pid=select_ids(lane,iq,f,off,bits,base,start,scratch[warp],count);
    int row=0;
    if(pid>=0){
        float3 p=pos[pid];
        int i=__float2int_rn((p.x-x.x)*f)+5,j=__float2int_rn((p.y-x.y)*f)+5,k=__float2int_rn((p.z-x.z)*f)+5;
        row=(i*11+j)*11+k;
    }
    const int channel = head * kHead + d;
    const size_t query_base = size_t(query) * kChannels + channel;
    float acc[3] = {}, q[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) q[i] = __half2float(qfeat[query_base + 8 * i]);
    float maximum = -1.e30f, denominator = 0.f;
#pragma unroll 1
    for (int j = 0; j < count; ++j) {
        const int point = __shfl_sync(FULL_MASK, pid, j);
        const int offset = __shfl_sync(FULL_MASK, row, j);
        const __half* proj = table + offset * kColumns + channel;
        float product[3], value[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const int c = 8 * i;
            product[i] = __fmul_rn(q[i] + __half2float(proj[c]),
                __half2float(key[size_t(point)*sk+channel+c]) + __half2float(proj[kChannels + c]));
            value[i] = __half2float(value_feat[size_t(point)*sv+channel+c]) + __half2float(proj[2 * kChannels + c]);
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
    for (int i = 0; i < 3; ++i) out[query_base + 8 * i] = acc[i] * inverse;
}

// Called only by the sorted 1024-grid, 4x24 FP16 inference specialization.
std::vector<at::Tensor> lattice_index(at::Tensor coords, at::Tensor weights, double scale, double clamp) {
    constexpr int f = 1024;
    const c10::cuda::CUDAGuard guard(coords.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(coords.is_cuda() && coords.is_contiguous() && coords.dim() == 2 && coords.size(1) == 4 &&
                coords.size(0) > 0 && coords.size(0) < INT_MAX && weights.device() == coords.device() &&
                weights.is_contiguous() && weights.numel() >= 3 * 4 * MODE_REL * kHead, "invalid lattice index inputs");
    auto bits = at::zeros({f*f*f/64}, coords.options().dtype(at::kLong));
    auto base = at::empty_like(bits, coords.options());
    auto invalid = at::zeros({1}, coords.options());
    auto table = at::empty({kSide*kSide*kSide, kColumns}, coords.options().dtype(at::kHalf));
    build<<<(coords.size(0)+255)/256, 256, 0, stream>>>(
        reinterpret_cast<const int4*>(coords.data_ptr<int>()), coords.size(0), f,
        reinterpret_cast<unsigned long long*>(bits.data_ptr<int64_t>()), base.data_ptr<int>(), invalid.data_ptr<int>());
    project_offsets<<<table.size(0), kColumns, 0, stream>>>(1.0f/f, scale, clamp, weights.data_ptr<float>(),
        reinterpret_cast<__half*>(table.data_ptr<at::Half>()));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {bits, base, table, invalid};
}

at::Tensor lattice_attention(at::Tensor x, at::Tensor stencil, at::Tensor bits, at::Tensor base, int start,
        at::Tensor pos, at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor table) {
    const c10::cuda::CUDAGuard guard(x.device());
    auto out = at::empty_like(q, q.options().dtype(at::kFloat));
    if (x.size(0)) {
        fused<<<(x.size(0)+3)/4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const float3*>(x.data_ptr<float>()), x.size(0), 1024,
            reinterpret_cast<const char4*>(stencil.data_ptr<int8_t>()),
            reinterpret_cast<const unsigned long long*>(bits.data_ptr<int64_t>()), base.data_ptr<int>(), start,
            reinterpret_cast<const float3*>(pos.data_ptr<float>()), reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(k.data_ptr<at::Half>()), reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
            k.stride(0), v.stride(0), reinterpret_cast<const __half*>(table.data_ptr<at::Half>()), out.data_ptr<float>());
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}
