// Qwen2.5-0.5B decode. One CTA per (request, query head).
// Eight threads co-operate on each 64-element dot product. Scores stay
// in shared memory. Warp-sized groups then reduce weighted values.
using half_bits = unsigned short;
using index_t = long long;

__device__ __forceinline__ float fp32(half_bits x) {
    float y;
    asm("cvt.f32.f16 %0, %1;" : "=f"(y) : "h"(x));
    return y;
}

__device__ __forceinline__ half_bits fp16(float x) {
    half_bits y;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ int offset(const index_t* pages, int t, int head, int count) {
    index_t page = pages[t / 16];
    if (page < 0 || page >= count) asm("trap;");
    return ((int(page) * 16 + t % 16) * 2 + head / 7) * 64;
}

template<bool Max>
__device__ float reduce(float x, float* shared) {
    int tid = threadIdx.x;
    for (int d = 16; d; d >>= 1) {
        float y = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if ((tid & 31) == 0) shared[tid / 32] = x;
    __syncthreads();
    float result = shared[0];
    #pragma unroll
    for (int w = 1; w < 4; ++w)
        result = Max ? fmaxf(result, shared[w]) : result + shared[w];
    __syncthreads();
    return result;
}

extern "C" __global__ void decode(
    const half_bits* q, const half_bits* k, const half_bits* v,
    const index_t* table, const index_t* positions, half_bits* out,
    int stride, int page_count, int bound) {
    int row = blockIdx.y, head = blockIdx.x, tid = threadIdx.x;
    if (positions[row] < 0 || positions[row] >= bound) asm("trap;");
    int length = int(positions[row]) + 1;
    const index_t* pages = table + row * stride;
    int base = (row * 14 + head) * 64;
    extern __shared__ float scores[];
    __shared__ float tmp[256];

    int col = (tid % 8) * 8;
    float query[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) query[j] = fp32(q[base + col + j]);

    // All lanes in an 8-thread group have the same loop trip count.
    float peak = -3.402823466e38f;
    for (int t = tid / 8; t < length; t += 16) {
        const half_bits* key = k + offset(pages, t, head, page_count) + col;
        uint4 vec = *reinterpret_cast<const uint4*>(key);
        unsigned words[4] = {vec.x, vec.y, vec.z, vec.w};
        float dot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dot += query[2*j] * fp32(words[j]);
            dot += query[2*j+1] * fp32(words[j] >> 16);
        }
        unsigned group = 0xffu << (tid & 24);
        for (int d = 4; d; d >>= 1) dot += __shfl_xor_sync(group, dot, d, 8);
        dot *= 0.125f;
        if ((tid % 8) == 0) scores[t] = dot;
        peak = fmaxf(peak, dot);
    }
    peak = reduce<true>(peak, tmp);
    float denom = 0;
    for (int t = tid; t < length; t += 128) {
        float weight = expf(scores[t] - peak);
        scores[t] = weight;
        denom += weight;
    }
    denom = reduce<false>(denom, tmp);
    int lane = tid % 32;
    float a = 0, b = 0;
    for (int t = tid / 32; t < length; t += 4) {
        const half_bits* val = v + offset(pages, t, head, page_count);
        unsigned pair = reinterpret_cast<const unsigned*>(val)[lane];
        a += scores[t] * fp32(pair);
        b += scores[t] * fp32(pair >> 16);
    }
    tmp[2*tid] = a;
    tmp[2*tid+1] = b;
    __syncthreads();
    if (tid < 64) {
        float total = (tmp[tid] + tmp[tid+64]) + (tmp[tid+128] + tmp[tid+192]);
        out[base + tid] = fp16(total / denom);
    }
}
