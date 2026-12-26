/*
 * SubFP4 E2E Production Ops (`sm_103a` / `sm_120a`):
 *   1. Fused BF16 -> NVFP4 (E2M1 + UE4M3 vec16) activation quantizer
 *   2. Fused BF16 -> FP8 (E4M3 + GS=128 FP32 scale) activation quantizer
 *   3. Fused BF16 -> INT8 per-token quantizer (unpacked W8A8 INT8 baseline)
 *   4. Fused Add+RMSNorm, RMSNorm+Quant (NVFP4/FP8), SwiGLU/ReLU2+Quant,
 *      Qwen3 QK-Norm+RoPE+KV-Write, Warp-Parallel FlashDecoding GQA (hd=128)
 *   5. Fast GPU GGUF `Q1_0` / `TQ2_0` / `PTQ1_0` direct block unpackers
 *   6. Native C++ best-of-32 autotuned `cublasLtMatmul` plans (NVFP4, FP8, INT8)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cublasLt.h>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <algorithm>

// =============================================================================
// 1. Fused BF16 -> NVFP4 / FP8 / INT8 Activation Quantizers
// =============================================================================
__global__ void quantize_bf16_to_nvfp4_vec16_kernel(
    const __nv_bfloat16 * __restrict__ X,
    uint8_t * __restrict__ X_fp4,
    uint8_t * __restrict__ X_sf,
    int B, int K
) {
    int total_blks = B * (K >> 4);
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int sub    = threadIdx.x & 15;
    if (blk_id >= total_blks) return;

    int num_k16 = K >> 4;
    int row     = blk_id / num_k16;
    int k16     = blk_id % num_k16;

    float v = __bfloat162float(X[(size_t)row * K + (size_t)k16 * 16 + sub]);
    float m = fabsf(v);
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off, 16));
    float sf_raw = fminf(fmaxf(m / 6.0f, 1e-6f), 448.0f);
    uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);

    float q = fminf(fmaxf(v / sf_val, -6.0f), 6.0f);
    float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1, 16);

    if ((sub & 1) == 0) {
        __nv_fp4x2_storage_t p2 = __nv_cvt_float2_to_fp4x2(make_float2(q, q_odd), __NV_E2M1, cudaRoundNearest);
        X_fp4[(size_t)row * (K >> 1) + (size_t)k16 * 8 + (sub >> 1)] = static_cast<uint8_t>(p2);
    }
    if (sub == 0) X_sf[(size_t)row * num_k16 + k16] = sf_byte;
}

__global__ void quantize_bf16_to_fp8_gs128_kernel(
    const __nv_bfloat16 * __restrict__ X,
    uint8_t * __restrict__ X_fp8,
    float * __restrict__ X_scale,
    int B, int K
) {
    int num_g = K >> 7;
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gid >= B * num_g) return;

    int row = gid / num_g;
    int g   = gid % num_g;
    const __nv_bfloat16 *src = X + (size_t)row * K + (size_t)g * 128;
    uint8_t *dst = X_fp8 + (size_t)row * K + (size_t)g * 128;

    float v0 = __bfloat162float(src[lane + 0]);
    float v1 = __bfloat162float(src[lane + 32]);
    float v2 = __bfloat162float(src[lane + 64]);
    float v3 = __bfloat162float(src[lane + 96]);
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float sc = fmaxf(m / 448.0f, 1e-7f);
    float inv_sc = 1.0f / sc;
    dst[lane + 0]  = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0 * inv_sc, __NV_SATFINITE, __NV_E4M3));
    dst[lane + 32] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1 * inv_sc, __NV_SATFINITE, __NV_E4M3));
    dst[lane + 64] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2 * inv_sc, __NV_SATFINITE, __NV_E4M3));
    dst[lane + 96] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v3 * inv_sc, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) X_scale[(size_t)row * num_g + g] = sc;
}

__global__ void quantize_bf16_to_int8_kernel(
    const __nv_bfloat16 * __restrict__ X,
    int8_t * __restrict__ X_i8,
    int B, int K
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    const __nv_bfloat16 *src = X + (size_t)row * K;
    int8_t *dst = X_i8 + (size_t)row * K;
    float m = 1e-6f;
    for (int i = tid; i < K; i += blockDim.x) m = fmaxf(m, fabsf(__bfloat162float(src[i])));
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    if (lane == 0) sm[wid] = m;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 1e-6f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        sm[0] = 127.0f / v;
    }
    __syncthreads();
    float inv = sm[0];
    for (int i = tid; i < K; i += blockDim.x) {
        float q = rintf(fminf(fmaxf(__bfloat162float(src[i]) * inv, -127.0f), 127.0f));
        dst[i] = static_cast<int8_t>(q);
    }
}

// =============================================================================
// 2. Fused Decoder Ops (Add+RMSNorm, RMSNorm+Quant, SwiGLU/ReLU2+Quant,
//    Qwen3 QK-Norm+RoPE+KV-Write, FlashDecoding GQA)
// =============================================================================
__global__ void fused_add_rmsnorm_bf16_kernel(
    __nv_bfloat16 * __restrict__ X,
    const __nv_bfloat16 * __restrict__ R_add,
    const __nv_bfloat16 * __restrict__ W,
    __nv_bfloat16 * __restrict__ Y,
    int B, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    __nv_bfloat16 *x = X + (size_t)row * D;
    const __nv_bfloat16 *r = R_add ? (R_add + (size_t)row * D) : nullptr;
    __nv_bfloat16 *y = Y + (size_t)row * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        if (r) {
            v += __bfloat162float(r[i]);
            __nv_bfloat16 bv = __float2bfloat16(v);
            x[i] = bv;
            v = __bfloat162float(bv);
        }
        sum += v * v;
    }
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rrms = sm[0];
    for (int i = tid; i < D; i += blockDim.x) {
        y[i] = __float2bfloat16(__bfloat162float(x[i]) * rrms * __bfloat162float(W[i]));
    }
}

__global__ void fused_rmsnorm_quant_nvfp4_kernel(
    __nv_bfloat16 * __restrict__ X,
    const __nv_bfloat16 * __restrict__ R_add,
    const __nv_bfloat16 * __restrict__ W,
    uint8_t * __restrict__ X_fp4,
    uint8_t * __restrict__ X_sf,
    int B, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    __nv_bfloat16 *x = X + (size_t)row * D;
    const __nv_bfloat16 *r = R_add ? (R_add + (size_t)row * D) : nullptr;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        if (r) {
            v += __bfloat162float(r[i]);
            __nv_bfloat16 bv = __float2bfloat16(v);
            x[i] = bv;
            v = __bfloat162float(bv);
        }
        sum += v * v;
    }
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rrms = sm[0];
    int sub = tid & 15;
    int num_k16 = D >> 4;
    for (int base = 0; base < D; base += blockDim.x) {
        int idx = base + tid;
        int k16 = idx >> 4;
        float v = __bfloat162float(__float2bfloat16(__bfloat162float(x[idx]) * rrms * __bfloat162float(W[idx])));
        float m = fabsf(v);
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off, 16));
        float sf_raw = fminf(fmaxf(m / 6.0f, 1e-6f), 448.0f);
        uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
        float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
        float q = fminf(fmaxf(v / sf_val, -6.0f), 6.0f);
        float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1, 16);
        if ((sub & 1) == 0) {
            __nv_fp4x2_storage_t p2 = __nv_cvt_float2_to_fp4x2(make_float2(q, q_odd), __NV_E2M1, cudaRoundNearest);
            X_fp4[(size_t)row * (D >> 1) + (idx >> 1)] = static_cast<uint8_t>(p2);
        }
        if (sub == 0) X_sf[(size_t)row * num_k16 + k16] = sf_byte;
    }
}

__global__ void fused_rmsnorm_quant_fp8_kernel(
    __nv_bfloat16 * __restrict__ X,
    const __nv_bfloat16 * __restrict__ R_add,
    const __nv_bfloat16 * __restrict__ W,
    uint8_t * __restrict__ X_fp8,
    float * __restrict__ X_scale,
    int B, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= B) return;
    int tid = threadIdx.x;
    __nv_bfloat16 *x = X + (size_t)row * D;
    const __nv_bfloat16 *r = R_add ? (R_add + (size_t)row * D) : nullptr;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        if (r) {
            v += __bfloat162float(r[i]);
            __nv_bfloat16 bv = __float2bfloat16(v);
            x[i] = bv;
            v = __bfloat162float(bv);
        }
        sum += v * v;
    }
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rrms = sm[0];
    int num_g = D >> 7;
    int nwarps = blockDim.x >> 5;
    for (int g = wid; g < num_g; g += nwarps) {
        int base = g * 128;
        float v0 = __bfloat162float(__float2bfloat16(__bfloat162float(x[base + lane + 0])  * rrms * __bfloat162float(W[base + lane + 0])));
        float v1 = __bfloat162float(__float2bfloat16(__bfloat162float(x[base + lane + 32]) * rrms * __bfloat162float(W[base + lane + 32])));
        float v2 = __bfloat162float(__float2bfloat16(__bfloat162float(x[base + lane + 64]) * rrms * __bfloat162float(W[base + lane + 64])));
        float v3 = __bfloat162float(__float2bfloat16(__bfloat162float(x[base + lane + 96]) * rrms * __bfloat162float(W[base + lane + 96])));
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        float sc = fmaxf(m / 448.0f, 1e-7f);
        float inv = 1.0f / sc;
        uint8_t *dst = X_fp8 + (size_t)row * D + base;
        dst[lane + 0]  = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3));
        dst[lane + 32] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3));
        dst[lane + 64] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2 * inv, __NV_SATFINITE, __NV_E4M3));
        dst[lane + 96] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v3 * inv, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) X_scale[(size_t)row * num_g + g] = sc;
    }
}

__device__ __forceinline__ float eval_gated_act(float g, float u, int is_relu2) {
    if (is_relu2) {
        float r = fmaxf(g, 0.0f);
        return (r * r) * u;
    }
    return (g / (1.0f + expf(-g))) * u;
}

__global__ void swiglu_bf16_kernel(const __nv_bfloat16 * __restrict__ GU, __nv_bfloat16 * __restrict__ Out, int B, int Dff, int is_relu2) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * Dff;
    if (idx >= tot) return;
    int row = idx / Dff;
    int col = idx % Dff;
    float g = __bfloat162float(GU[(size_t)row * (2 * Dff) + col]);
    float u = __bfloat162float(GU[(size_t)row * (2 * Dff) + Dff + col]);
    Out[idx] = __float2bfloat16(eval_gated_act(g, u, is_relu2));
}

__global__ void fused_act_quant_nvfp4_kernel(
    const __nv_bfloat16 * __restrict__ GU,
    uint8_t * __restrict__ X_fp4,
    uint8_t * __restrict__ X_sf,
    int B, int Dff, int is_relu2
) {
    int total_blks = B * (Dff >> 4);
    int blk_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    int sub    = threadIdx.x & 15;
    if (blk_id >= total_blks) return;
    int num_k16 = Dff >> 4;
    int row = blk_id / num_k16;
    int k16 = blk_id % num_k16;
    int col = k16 * 16 + sub;
    float g = __bfloat162float(GU[(size_t)row * (2 * Dff) + col]);
    float u = __bfloat162float(GU[(size_t)row * (2 * Dff) + Dff + col]);
    float v = __bfloat162float(__float2bfloat16(eval_gated_act(g, u, is_relu2)));
    float m = fabsf(v);
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off, 16));
    float sf_raw = fminf(fmaxf(m / 6.0f, 1e-6f), 448.0f);
    uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
    float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
    float q = fminf(fmaxf(v / sf_val, -6.0f), 6.0f);
    float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1, 16);
    if ((sub & 1) == 0) {
        __nv_fp4x2_storage_t p2 = __nv_cvt_float2_to_fp4x2(make_float2(q, q_odd), __NV_E2M1, cudaRoundNearest);
        X_fp4[(size_t)row * (Dff >> 1) + (col >> 1)] = static_cast<uint8_t>(p2);
    }
    if (sub == 0) X_sf[(size_t)row * num_k16 + k16] = sf_byte;
}

__global__ void fused_act_quant_fp8_kernel(
    const __nv_bfloat16 * __restrict__ GU,
    uint8_t * __restrict__ X_fp8,
    float * __restrict__ X_scale,
    int B, int Dff, int is_relu2
) {
    int num_g = Dff >> 7;
    int gid = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (gid >= B * num_g) return;
    int row = gid / num_g;
    int gr  = gid % num_g;
    int base = gr * 128;
    const __nv_bfloat16 *gptr = GU + (size_t)row * (2 * Dff) + base;
    const __nv_bfloat16 *uptr = gptr + Dff;
    float v0 = __bfloat162float(__float2bfloat16(eval_gated_act(__bfloat162float(gptr[lane + 0]),  __bfloat162float(uptr[lane + 0]),  is_relu2)));
    float v1 = __bfloat162float(__float2bfloat16(eval_gated_act(__bfloat162float(gptr[lane + 32]), __bfloat162float(uptr[lane + 32]), is_relu2)));
    float v2 = __bfloat162float(__float2bfloat16(eval_gated_act(__bfloat162float(gptr[lane + 64]), __bfloat162float(uptr[lane + 64]), is_relu2)));
    float v3 = __bfloat162float(__float2bfloat16(eval_gated_act(__bfloat162float(gptr[lane + 96]), __bfloat162float(uptr[lane + 96]), is_relu2)));
    float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
    float sc = fmaxf(m / 448.0f, 1e-7f);
    float inv = 1.0f / sc;
    uint8_t *dst = X_fp8 + (size_t)row * Dff + base;
    dst[lane + 0]  = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3));
    dst[lane + 32] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3));
    dst[lane + 64] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2 * inv, __NV_SATFINITE, __NV_E4M3));
    dst[lane + 96] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v3 * inv, __NV_SATFINITE, __NV_E4M3));
    if (lane == 0) X_scale[(size_t)row * num_g + gr] = sc;
}

// Fused Qwen3 QK-Norm (optional: q_norm_w / k_norm_w can be nullptr!) + RoPE + KV-Write
// One warp (32 lanes) per (token, head) for hd=128 (4 elems/lane -> warp-reduce RMSNorm -> RoPE -> store!)
__global__ void fused_qknorm_rope_kv_write_hd128_kernel(
    const __nv_bfloat16 * __restrict__ QKV,    // [B*S, (n_h + 2*n_kv) * 128]
    const __nv_bfloat16 * __restrict__ QN_w,   // [128] or nullptr
    const __nv_bfloat16 * __restrict__ KN_w,   // [128] or nullptr
    __nv_bfloat16 * __restrict__ Q_out,        // [B, n_h, S, 128]
    __nv_bfloat16 * __restrict__ KV_k,         // [B, n_kv, max_kv, 128]
    __nv_bfloat16 * __restrict__ KV_v,         // [B, n_kv, max_kv, 128]
    const __nv_bfloat16 * __restrict__ cos_t,  // [S, 64]
    const __nv_bfloat16 * __restrict__ sin_t,  // [S, 64]
    int B, int S, int n_h, int n_kv, int max_kv, int pos_offset, float eps
) {
    int tot_h = n_h + 2 * n_kv;
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_warps = B * S * tot_h;
    if (warp_global >= total_warps) return;

    int h = warp_global % tot_h;
    int tmp = warp_global / tot_h;
    int s = tmp % S;
    int b = tmp / S;

    const __nv_bfloat16 *src = QKV + ((size_t)(b * S + s) * tot_h + h) * 128;

    // Pairs (lane, lane+64) and (lane+32, lane+96) for standard NeoX half-split RoPE!
    int d0 = lane;
    int d1 = lane + 32;
    float x0_lo = __bfloat162float(src[d0]);
    float x0_hi = __bfloat162float(src[d0 + 64]);
    float x1_lo = __bfloat162float(src[d1]);
    float x1_hi = __bfloat162float(src[d1 + 64]);

    if (h < n_h) {
        if (QN_w) {
            float ss = x0_lo*x0_lo + x0_hi*x0_hi + x1_lo*x1_lo + x1_hi*x1_hi;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
            float rrms = rsqrtf(ss * (1.0f / 128.0f) + eps);
            x0_lo *= rrms * __bfloat162float(QN_w[d0]);
            x0_hi *= rrms * __bfloat162float(QN_w[d0 + 64]);
            x1_lo *= rrms * __bfloat162float(QN_w[d1]);
            x1_hi *= rrms * __bfloat162float(QN_w[d1 + 64]);
        }
        float c0 = __bfloat162float(cos_t[s * 64 + d0]);
        float s0 = __bfloat162float(sin_t[s * 64 + d0]);
        float c1 = __bfloat162float(cos_t[s * 64 + d1]);
        float s1 = __bfloat162float(sin_t[s * 64 + d1]);
        __nv_bfloat16 *dst = Q_out + ((((size_t)b * n_h + h) * S) + s) * 128;
        dst[d0]      = __float2bfloat16(x0_lo * c0 - x0_hi * s0);
        dst[d0 + 64] = __float2bfloat16(x0_hi * c0 + x0_lo * s0);
        dst[d1]      = __float2bfloat16(x1_lo * c1 - x1_hi * s1);
        dst[d1 + 64] = __float2bfloat16(x1_hi * c1 + x1_lo * s1);
    } else if (h < n_h + n_kv) {
        int kh = h - n_h;
        if (KN_w) {
            float ss = x0_lo*x0_lo + x0_hi*x0_hi + x1_lo*x1_lo + x1_hi*x1_hi;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, off);
            float rrms = rsqrtf(ss * (1.0f / 128.0f) + eps);
            x0_lo *= rrms * __bfloat162float(KN_w[d0]);
            x0_hi *= rrms * __bfloat162float(KN_w[d0 + 64]);
            x1_lo *= rrms * __bfloat162float(KN_w[d1]);
            x1_hi *= rrms * __bfloat162float(KN_w[d1 + 64]);
        }
        float c0 = __bfloat162float(cos_t[s * 64 + d0]);
        float s0 = __bfloat162float(sin_t[s * 64 + d0]);
        float c1 = __bfloat162float(cos_t[s * 64 + d1]);
        float s1 = __bfloat162float(sin_t[s * 64 + d1]);
        int pos = pos_offset + s;
        __nv_bfloat16 *dst = KV_k + ((((size_t)b * n_kv + kh) * max_kv) + pos) * 128;
        dst[d0]      = __float2bfloat16(x0_lo * c0 - x0_hi * s0);
        dst[d0 + 64] = __float2bfloat16(x0_hi * c0 + x0_lo * s0);
        dst[d1]      = __float2bfloat16(x1_lo * c1 - x1_hi * s1);
        dst[d1 + 64] = __float2bfloat16(x1_hi * c1 + x1_lo * s1);
    } else {
        int vh = h - n_h - n_kv;
        int pos = pos_offset + s;
        __nv_bfloat16 *dst = KV_v + ((((size_t)b * n_kv + vh) * max_kv) + pos) * 128;
        dst[d0]      = src[d0];
        dst[d0 + 64] = src[d0 + 64];
        dst[d1]      = src[d1];
        dst[d1 + 64] = src[d1 + 64];
    }
}

__global__ void fused_gqa_decode_hd128_bf16_kernel(
    const __nv_bfloat16 * __restrict__ Q,
    const __nv_bfloat16 * __restrict__ KV_k,
    const __nv_bfloat16 * __restrict__ KV_v,
    __nv_bfloat16 * __restrict__ Out,
    int B, int n_h, int n_kv, int max_kv, int kv_len, float scale
) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    if (h >= n_h || b >= B) return;
    int kh = h / (n_h / n_kv);

    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid  = tid >> 5;

    const __nv_bfloat16 *qptr = Q + ((size_t)b * n_h + h) * 128 + lane * 4;
    float q0 = __bfloat162float(qptr[0]), q1 = __bfloat162float(qptr[1]);
    float q2 = __bfloat162float(qptr[2]), q3 = __bfloat162float(qptr[3]);

    const __nv_bfloat16 *kbase = KV_k + (((size_t)b * n_kv + kh) * max_kv) * 128;
    const __nv_bfloat16 *vbase = KV_v + (((size_t)b * n_kv + kh) * max_kv) * 128;

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int t = wid; t < kv_len; t += 8) {
        const uint2 k4 = *reinterpret_cast<const uint2*>(kbase + (size_t)t * 128 + lane * 4);
        const __nv_bfloat16 *kp = reinterpret_cast<const __nv_bfloat16*>(&k4);
        float dot = q0 * __bfloat162float(kp[0]) + q1 * __bfloat162float(kp[1])
                  + q2 * __bfloat162float(kp[2]) + q3 * __bfloat162float(kp[3]);
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        dot *= scale;

        float m_new = fmaxf(m, dot);
        float alpha = expf(m - m_new);
        float beta  = expf(dot - m_new);
        l = l * alpha + beta;

        const uint2 v4 = *reinterpret_cast<const uint2*>(vbase + (size_t)t * 128 + lane * 4);
        const __nv_bfloat16 *vp = reinterpret_cast<const __nv_bfloat16*>(&v4);
        a0 = a0 * alpha + beta * __bfloat162float(vp[0]);
        a1 = a1 * alpha + beta * __bfloat162float(vp[1]);
        a2 = a2 * alpha + beta * __bfloat162float(vp[2]);
        a3 = a3 * alpha + beta * __bfloat162float(vp[3]);
        m = m_new;
    }

    __shared__ float sm_m[8], sm_l[8], sm_o[8][128];
    if (lane == 0) { sm_m[wid] = m; sm_l[wid] = l; }
    sm_o[wid][lane * 4 + 0] = a0; sm_o[wid][lane * 4 + 1] = a1;
    sm_o[wid][lane * 4 + 2] = a2; sm_o[wid][lane * 4 + 3] = a3;
    __syncthreads();

    if (wid == 0) {
        float mg = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) mg = fmaxf(mg, sm_m[w]);
        float lg = 0.0f, o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            float sc = expf(sm_m[w] - mg);
            lg += sm_l[w] * sc;
            o0 += sm_o[w][lane * 4 + 0] * sc;
            o1 += sm_o[w][lane * 4 + 1] * sc;
            o2 += sm_o[w][lane * 4 + 2] * sc;
            o3 += sm_o[w][lane * 4 + 3] * sc;
        }
        float inv_l = 1.0f / fmaxf(lg, 1e-12f);
        __nv_bfloat16 *optr = Out + ((size_t)b * n_h + h) * 128 + lane * 4;
        optr[0] = __float2bfloat16(o0 * inv_l);
        optr[1] = __float2bfloat16(o1 * inv_l);
        optr[2] = __float2bfloat16(o2 * inv_l);
        optr[3] = __float2bfloat16(o3 * inv_l);
    }
}

// =============================================================================
// 3. Fast GPU GGUF `Q1_0` Block Unpacker (`[N, K/128, 18B]` -> `signs_i8 [N,K]` + `scales_f16 [N,K/128]`)
// =============================================================================
__global__ void unpack_q1_0_gpu_kernel(
    const uint8_t * __restrict__ raw_q1_0,   // [num_blocks * 18]
    int8_t * __restrict__ signs_out,         // [num_blocks * 128] in {-1, +1}
    __half * __restrict__ scales_out,        // [num_blocks]
    int num_blocks
) {
    int blk = blockIdx.x;
    int tid = threadIdx.x; // 0 .. 127
    if (blk >= num_blocks) return;
    const uint8_t *bptr = raw_q1_0 + (size_t)blk * 18;
    if (tid == 0) {
        uint16_t raw_h = static_cast<uint16_t>(bptr[0]) | (static_cast<uint16_t>(bptr[1]) << 8);
        scales_out[blk] = *reinterpret_cast<__half*>(&raw_h);
    }
    uint8_t byte_val = bptr[2 + (tid >> 3)];
    int bit = (byte_val >> (tid & 7)) & 1;
    signs_out[(size_t)blk * 128 + tid] = bit ? (int8_t)1 : (int8_t)-1;
}

// =============================================================================
// 3b. Zero-Host-Sync Fused MoE Routing Alignment, TMA Gather & Combine Kernels
// =============================================================================
__global__ void moe_align_block_size_kernel(
    const int32_t * __restrict__ expert_ids,
    int32_t * __restrict__ sorted_token_ids,
    int32_t * __restrict__ block_expert_ids,
    int32_t * __restrict__ num_active_blocks,
    int M, int E, int block_size
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_blk_off[513];
    __shared__ int32_t s_cur[512];

    int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
        int e = expert_ids[i];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int blk_acc = 0;
        for (int e = 0; e < E; ++e) {
            s_blk_off[e] = blk_acc;
            s_cur[e] = blk_acc * block_size;
            int c = s_cnt[e];
            int nb = (c + block_size - 1) / block_size;
            for (int b = 0; b < nb; ++b) {
                block_expert_ids[blk_acc + b] = e;
            }
            blk_acc += nb;
        }
        s_blk_off[E] = blk_acc;
        *num_active_blocks = blk_acc;
    }
    __syncthreads();

    int total_slots = s_blk_off[E] * block_size;
    for (int i = tid; i < total_slots; i += 256) {
        sorted_token_ids[i] = -1;
    }
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
        int e = expert_ids[i];
        if (e >= 0 && e < E) {
            int pos = atomicAdd(&s_cur[e], 1);
            sorted_token_ids[pos] = i;
        }
    }
}

__global__ void moe_gather_fp8_kernel(
    const uint32_t * __restrict__ X_fp8,
    const float * __restrict__ X_scale,
    const int32_t * __restrict__ sorted_ids,
    const int32_t * __restrict__ num_active_blocks,
    uint32_t * __restrict__ X_out_fp8,
    float * __restrict__ X_out_scale,
    int block_size, int top_k_div, int K
) {
    int slot = blockIdx.x;
    if (slot >= num_active_blocks[0] * block_size) return;
    int pid = sorted_ids[slot];
    int in_row = (pid >= 0) ? ((top_k_div > 1) ? (pid / top_k_div) : pid) : -1;
    int k_u32 = K >> 2;
    int num_g = K >> 7;
    uint32_t *dst_x = X_out_fp8 + (size_t)slot * k_u32;
    float *dst_s = X_out_scale + (size_t)slot * num_g;
    if (in_row >= 0) {
        const uint32_t *src_x = X_fp8 + (size_t)in_row * k_u32;
        for (int i = threadIdx.x; i < k_u32; i += 256) dst_x[i] = __ldg(&src_x[i]);
        const float *src_s = X_scale + (size_t)in_row * num_g;
        for (int i = threadIdx.x; i < num_g; i += 256) dst_s[i] = __ldg(&src_s[i]);
    } else {
        for (int i = threadIdx.x; i < k_u32; i += 256) dst_x[i] = 0u;
        for (int i = threadIdx.x; i < num_g; i += 256) dst_s[i] = 0.0f;
    }
}

__global__ void moe_gather_nvfp4_kernel(
    const uint32_t * __restrict__ X_fp4,
    const uint32_t * __restrict__ X_sf,
    const int32_t * __restrict__ sorted_ids,
    const int32_t * __restrict__ num_active_blocks,
    uint32_t * __restrict__ X_out_fp4,
    uint32_t * __restrict__ X_out_sf,
    int block_size, int top_k_div, int K
) {
    int slot = blockIdx.x;
    if (slot >= num_active_blocks[0] * block_size) return;
    int pid = sorted_ids[slot];
    int in_row = (pid >= 0) ? ((top_k_div > 1) ? (pid / top_k_div) : pid) : -1;
    int k_u32 = K >> 3;
    int k_sfu32 = K >> 6;
    uint32_t *dst_x = X_out_fp4 + (size_t)slot * k_u32;
    uint32_t *dst_s = X_out_sf + (size_t)slot * k_sfu32;
    if (in_row >= 0) {
        const uint32_t *src_x = X_fp4 + (size_t)in_row * k_u32;
        for (int i = threadIdx.x; i < k_u32; i += 256) dst_x[i] = __ldg(&src_x[i]);
        const uint32_t *src_s = X_sf + (size_t)in_row * k_sfu32;
        for (int i = threadIdx.x; i < k_sfu32; i += 256) dst_s[i] = __ldg(&src_s[i]);
    } else {
        for (int i = threadIdx.x; i < k_u32; i += 256) dst_x[i] = 0u;
        for (int i = threadIdx.x; i < k_sfu32; i += 256) dst_s[i] = 0u;
    }
}

__global__ void moe_weighted_reduce_bf16_kernel(
    const __nv_bfloat16 * __restrict__ Y_exp,
    const float * __restrict__ rw,
    const __nv_bfloat16 * __restrict__ residual,
    __nv_bfloat16 * __restrict__ Out,
    int B, int top_k, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * D;
    if (idx >= tot) return;
    int b = (int)(idx / D);
    int d = (int)(idx % D);
    float acc = residual ? __bfloat162float(residual[idx]) : 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float w = rw ? rw[(size_t)b * top_k + k] : 1.0f;
        acc += w * __bfloat162float(Y_exp[((size_t)b * top_k + k) * D + d]);
    }
    Out[idx] = __float2bfloat16(acc);
}

__global__ void fused_relu2_rmsnorm_quant_fp8_kernel(
    const __nv_bfloat16 * __restrict__ X,
    const __nv_bfloat16 * __restrict__ W,
    uint8_t * __restrict__ X_fp8,
    float * __restrict__ X_scale,
    int M, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const __nv_bfloat16 *x = X + (size_t)row * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float r = fmaxf(__bfloat162float(x[i]), 0.0f);
        float v = __bfloat162float(__float2bfloat16(r * r));
        sum += v * v;
    }
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rrms = sm[0];
    int num_g = D >> 7;
    int nwarps = blockDim.x >> 5;
    for (int g = wid; g < num_g; g += nwarps) {
        int base = g * 128;
        auto eval_i = [&](int idx) -> float {
            float r = fmaxf(__bfloat162float(x[idx]), 0.0f);
            float sq = __bfloat162float(__float2bfloat16(r * r));
            float wn = W ? __bfloat162float(W[idx]) : 1.0f;
            return __bfloat162float(__float2bfloat16(sq * rrms * wn));
        };
        float v0 = eval_i(base + lane + 0);
        float v1 = eval_i(base + lane + 32);
        float v2 = eval_i(base + lane + 64);
        float v3 = eval_i(base + lane + 96);
        float m = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off));
        float sc = fmaxf(m / 448.0f, 1e-7f);
        float inv = 1.0f / sc;
        uint8_t *dst = X_fp8 + (size_t)row * D + base;
        dst[lane + 0]  = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v0 * inv, __NV_SATFINITE, __NV_E4M3));
        dst[lane + 32] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v1 * inv, __NV_SATFINITE, __NV_E4M3));
        dst[lane + 64] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v2 * inv, __NV_SATFINITE, __NV_E4M3));
        dst[lane + 96] = static_cast<uint8_t>(__nv_cvt_float_to_fp8(v3 * inv, __NV_SATFINITE, __NV_E4M3));
        if (lane == 0) X_scale[(size_t)row * num_g + g] = sc;
    }
}

__global__ void fused_relu2_rmsnorm_quant_nvfp4_kernel(
    const __nv_bfloat16 * __restrict__ X,
    const __nv_bfloat16 * __restrict__ W,
    uint8_t * __restrict__ X_fp4,
    uint8_t * __restrict__ X_sf,
    int M, int D, float eps
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    const __nv_bfloat16 *x = X + (size_t)row * D;
    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float r = fmaxf(__bfloat162float(x[i]), 0.0f);
        float v = __bfloat162float(__float2bfloat16(r * r));
        sum += v * v;
    }
    __shared__ float sm[32];
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < (blockDim.x >> 5)) ? sm[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        sm[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float rrms = sm[0];
    int sub = tid & 15;
    int num_k16 = D >> 4;
    for (int base = 0; base < D; base += blockDim.x) {
        int idx = base + tid;
        if (idx >= D) continue;
        int k16 = idx >> 4;
        float r = fmaxf(__bfloat162float(x[idx]), 0.0f);
        float sq = __bfloat162float(__float2bfloat16(r * r));
        float wn = W ? __bfloat162float(W[idx]) : 1.0f;
        float v = __bfloat162float(__float2bfloat16(sq * rrms * wn));
        float m = fabsf(v);
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, off, 16));
        float sf_raw = fminf(fmaxf(m / 6.0f, 1e-6f), 448.0f);
        uint8_t sf_byte = static_cast<uint8_t>(__nv_cvt_float_to_fp8(sf_raw, __NV_SATFINITE, __NV_E4M3)) & 0x7Fu;
        float sf_val = fmaxf(__half2float(__nv_cvt_fp8_to_halfraw(sf_byte, __NV_E4M3)), 1e-6f);
        float q = fminf(fmaxf(v / sf_val, -6.0f), 6.0f);
        float q_odd = __shfl_down_sync(0xFFFFFFFFu, q, 1, 16);
        if ((sub & 1) == 0) {
            __nv_fp4x2_storage_t p2 = __nv_cvt_float2_to_fp4x2(make_float2(q, q_odd), __NV_E2M1, cudaRoundNearest);
            X_fp4[(size_t)row * (D >> 1) + (idx >> 1)] = static_cast<uint8_t>(p2);
        }
        if (sub == 0) X_sf[(size_t)row * num_k16 + k16] = sf_byte;
    }
}

// =============================================================================
// 4. Native C++ Best-of-32 Autotuned cuBLASLt Plans (NVFP4, FP8, INT8)
// =============================================================================
struct LtPlan {
    cublasLtHandle_t h;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t Ad, Bd, Dd;
    cublasLtMatmulAlgo_t algo;
    int mode;
    int valid;
};

static cublasLtHandle_t g_lt_handle = nullptr;
static cublasLtHandle_t get_lt() {
    if (!g_lt_handle) cublasLtCreate(&g_lt_handle);
    return g_lt_handle;
}

extern "C" {

void quantize_bf16_to_nvfp4(const __nv_bfloat16 *X, uint8_t *X_fp4, uint8_t *X_sf, int B, int K, cudaStream_t st) {
    int blocks = (B * K + 255) / 256;
    quantize_bf16_to_nvfp4_vec16_kernel<<<blocks, 256, 0, st>>>(X, X_fp4, X_sf, B, K);
}

void quantize_bf16_to_fp8(const __nv_bfloat16 *X, uint8_t *X_fp8, float *X_scale, int B, int K, cudaStream_t st) {
    int blocks = ((B * (K / 128)) * 32 + 255) / 256;
    quantize_bf16_to_fp8_gs128_kernel<<<blocks, 256, 0, st>>>(X, X_fp8, X_scale, B, K);
}

void quantize_bf16_to_int8(const __nv_bfloat16 *X, int8_t *X_i8, int B, int K, cudaStream_t st) {
    quantize_bf16_to_int8_kernel<<<B, 256, 0, st>>>(X, X_i8, B, K);
}

void fused_add_rmsnorm_bf16(__nv_bfloat16 *X, const __nv_bfloat16 *R_add, const __nv_bfloat16 *W, __nv_bfloat16 *Y, int B, int D, float eps, cudaStream_t st) {
    fused_add_rmsnorm_bf16_kernel<<<B, 256, 0, st>>>(X, R_add, W, Y, B, D, eps);
}

void fused_rmsnorm_quant_nvfp4(__nv_bfloat16 *X, const __nv_bfloat16 *R_add, const __nv_bfloat16 *W, uint8_t *X_fp4, uint8_t *X_sf, int B, int D, float eps, cudaStream_t st) {
    fused_rmsnorm_quant_nvfp4_kernel<<<B, 256, 0, st>>>(X, R_add, W, X_fp4, X_sf, B, D, eps);
}

void fused_rmsnorm_quant_fp8(__nv_bfloat16 *X, const __nv_bfloat16 *R_add, const __nv_bfloat16 *W, uint8_t *X_fp8, float *X_scale, int B, int D, float eps, cudaStream_t st) {
    fused_rmsnorm_quant_fp8_kernel<<<B, 256, 0, st>>>(X, R_add, W, X_fp8, X_scale, B, D, eps);
}

void gated_act_bf16(const __nv_bfloat16 *GU, __nv_bfloat16 *Out, int B, int Dff, int is_relu2, cudaStream_t st) {
    size_t tot = (size_t)B * Dff;
    swiglu_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(GU, Out, B, Dff, is_relu2);
}

void fused_act_quant_nvfp4(const __nv_bfloat16 *GU, uint8_t *X_fp4, uint8_t *X_sf, int B, int Dff, int is_relu2, cudaStream_t st) {
    fused_act_quant_nvfp4_kernel<<<(B * Dff + 255) / 256, 256, 0, st>>>(GU, X_fp4, X_sf, B, Dff, is_relu2);
}

void fused_act_quant_fp8(const __nv_bfloat16 *GU, uint8_t *X_fp8, float *X_scale, int B, int Dff, int is_relu2, cudaStream_t st) {
    int blocks = ((B * (Dff / 128)) * 32 + 255) / 256;
    fused_act_quant_fp8_kernel<<<blocks, 256, 0, st>>>(GU, X_fp8, X_scale, B, Dff, is_relu2);
}

void fused_qknorm_rope_kv_write_hd128(
    const __nv_bfloat16 *QKV, const __nv_bfloat16 *QN_w, const __nv_bfloat16 *KN_w,
    __nv_bfloat16 *Q_out, __nv_bfloat16 *KV_k, __nv_bfloat16 *KV_v,
    const __nv_bfloat16 *cos_t, const __nv_bfloat16 *sin_t,
    int B, int S, int n_h, int n_kv, int max_kv, int pos_offset, float eps, cudaStream_t st
) {
    int total_warps = B * S * (n_h + 2 * n_kv);
    int blocks = (total_warps * 32 + 255) / 256;
    fused_qknorm_rope_kv_write_hd128_kernel<<<blocks, 256, 0, st>>>(
        QKV, QN_w, KN_w, Q_out, KV_k, KV_v, cos_t, sin_t, B, S, n_h, n_kv, max_kv, pos_offset, eps);
}

void fused_gqa_decode_hd128_bf16(
    const __nv_bfloat16 *Q, const __nv_bfloat16 *KV_k, const __nv_bfloat16 *KV_v, __nv_bfloat16 *Out,
    int B, int n_h, int n_kv, int max_kv, int kv_len, float scale, cudaStream_t st
) {
    dim3 grid(n_h, B);
    fused_gqa_decode_hd128_bf16_kernel<<<grid, 256, 0, st>>>(Q, KV_k, KV_v, Out, B, n_h, n_kv, max_kv, kv_len, scale);
}

void unpack_q1_0_gpu(const uint8_t *raw_q1_0, int8_t *signs_out, __half *scales_out, int num_blocks, cudaStream_t st) {
    unpack_q1_0_gpu_kernel<<<num_blocks, 128, 0, st>>>(raw_q1_0, signs_out, scales_out, num_blocks);
}

void moe_align_block_size(
    const int32_t *expert_ids, int32_t *sorted_token_ids, int32_t *block_expert_ids, int32_t *num_active_blocks,
    int M, int E, int block_size, cudaStream_t st
) {
    moe_align_block_size_kernel<<<1, 256, 0, st>>>(
        expert_ids, sorted_token_ids, block_expert_ids, num_active_blocks, M, E, block_size);
}

void moe_gather_fp8(
    const uint32_t *X_fp8, const float *X_scale, const int32_t *sorted_ids, const int32_t *num_active_blocks,
    uint32_t *X_out_fp8, float *X_out_scale, int max_slots, int block_size, int top_k_div, int K, cudaStream_t st
) {
    moe_gather_fp8_kernel<<<max_slots, 256, 0, st>>>(
        X_fp8, X_scale, sorted_ids, num_active_blocks, X_out_fp8, X_out_scale, block_size, top_k_div, K);
}

void moe_gather_nvfp4(
    const uint32_t *X_fp4, const uint32_t *X_sf, const int32_t *sorted_ids, const int32_t *num_active_blocks,
    uint32_t *X_out_fp4, uint32_t *X_out_sf, int max_slots, int block_size, int top_k_div, int K, cudaStream_t st
) {
    moe_gather_nvfp4_kernel<<<max_slots, 256, 0, st>>>(
        X_fp4, X_sf, sorted_ids, num_active_blocks, X_out_fp4, X_out_sf, block_size, top_k_div, K);
}

void moe_weighted_reduce_bf16(
    const __nv_bfloat16 *Y_exp, const float *rw, const __nv_bfloat16 *residual, __nv_bfloat16 *Out,
    int B, int top_k, int D, cudaStream_t st
) {
    size_t tot = (size_t)B * D;
    moe_weighted_reduce_bf16_kernel<<<(int)((tot + 255) / 256), 256, 0, st>>>(Y_exp, rw, residual, Out, B, top_k, D);
}

void fused_relu2_rmsnorm_quant_fp8(
    const __nv_bfloat16 *X, const __nv_bfloat16 *W, uint8_t *X_fp8, float *X_scale,
    int M, int D, float eps, cudaStream_t st
) {
    fused_relu2_rmsnorm_quant_fp8_kernel<<<M, 256, 0, st>>>(X, W, X_fp8, X_scale, M, D, eps);
}

void fused_relu2_rmsnorm_quant_nvfp4(
    const __nv_bfloat16 *X, const __nv_bfloat16 *W, uint8_t *X_fp4, uint8_t *X_sf,
    int M, int D, float eps, cudaStream_t st
) {
    fused_relu2_rmsnorm_quant_nvfp4_kernel<<<M, 256, 0, st>>>(X, W, X_fp4, X_sf, M, D, eps);
}

void* cublaslt_create_plan(
    int mode, int B, int N, int K,
    void *dW, void *dX, void *dY, void *sW, void *sX,
    void *ws, size_t ws_bytes
) {
    LtPlan *p = new LtPlan();
    p->h = get_lt();
    p->mode = mode;
    p->valid = 0;

    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (mode == 0) {
        cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sW, sizeof(sW));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sX, sizeof(sX));
        cublasLtMatrixLayoutCreate(&p->Ad, CUDA_R_4F_E2M1, K, N, K);
        cublasLtMatrixLayoutCreate(&p->Bd, CUDA_R_4F_E2M1, K, B, K);
        cublasLtMatrixLayoutCreate(&p->Dd, CUDA_R_16BF, N, B, N);
    } else if (mode == 1) {
        cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sW, sizeof(sW));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sX, sizeof(sX));
        cublasLtMatrixLayoutCreate(&p->Ad, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&p->Bd, CUDA_R_8F_E4M3, K, B, K);
        cublasLtMatrixLayoutCreate(&p->Dd, CUDA_R_16BF, N, B, N);
    } else {
        cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32I, CUDA_R_32I);
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatrixLayoutCreate(&p->Ad, CUDA_R_8I, K, N, K);
        cublasLtMatrixLayoutCreate(&p->Bd, CUDA_R_8I, K, B, K);
        cublasLtMatrixLayoutCreate(&p->Dd, CUDA_R_32I, N, B, N);
    }

    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
    cublasLtMatmulHeuristicResult_t heur[32];
    int ret = 0;
    cublasLtMatmulAlgoGetHeuristic(p->h, p->op, p->Ad, p->Bd, p->Dd, p->Dd, pref, 32, heur, &ret);
    cublasLtMatmulPreferenceDestroy(pref);

    float alpha_f = 1.0f, beta_f = 0.0f;
    int32_t alpha_i = 1, beta_i = 0;
    const void *pa = (mode == 2) ? (const void*)&alpha_i : (const void*)&alpha_f;
    const void *pb = (mode == 2) ? (const void*)&beta_i  : (const void*)&beta_f;

    cudaEvent_t es, ee; cudaEventCreate(&es); cudaEventCreate(&ee);
    double best = 1e18;
    for (int i = 0; i < ret; ++i) {
        if (heur[i].state != CUBLAS_STATUS_SUCCESS) continue;
        cublasStatus_t st = cublasLtMatmul(p->h, p->op, pa, dW, p->Ad, dX, p->Bd, pb, dY, p->Dd, dY, p->Dd, &heur[i].algo, ws, ws_bytes, 0);
        if (st != CUBLAS_STATUS_SUCCESS) continue;
        if (cudaDeviceSynchronize() != cudaSuccess) { cudaGetLastError(); continue; }
        cudaEventRecord(es);
        for (int it = 0; it < 5; ++it) {
            cublasLtMatmul(p->h, p->op, pa, dW, p->Ad, dX, p->Bd, pb, dY, p->Dd, dY, p->Dd, &heur[i].algo, ws, ws_bytes, 0);
        }
        cudaEventRecord(ee); cudaEventSynchronize(ee);
        float ms = 0; cudaEventElapsedTime(&ms, es, ee);
        if (ms < best) {
            best = ms;
            p->algo = heur[i].algo;
            p->valid = 1;
        }
    }
    cudaEventDestroy(es); cudaEventDestroy(ee);
    if (!p->valid) {
        fprintf(stderr, "[cuBLASLt] No valid algo for mode=%d B=%d N=%d K=%d (ret=%d)\n", mode, B, N, K, ret);
        cublasLtMatrixLayoutDestroy(p->Ad);
        cublasLtMatrixLayoutDestroy(p->Bd);
        cublasLtMatrixLayoutDestroy(p->Dd);
        cublasLtMatmulDescDestroy(p->op);
        delete p;
        return nullptr;
    }
    return (void*)p;
}

void cublaslt_run_plan(
    void *plan_ptr, void *dW, void *dX, void *dY, void *sW, void *sX,
    void *ws, size_t ws_bytes, cudaStream_t stream
) {
    LtPlan *p = static_cast<LtPlan*>(plan_ptr);
    if (!p || !p->valid) return;
    if (p->mode == 0 || p->mode == 1) {
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sW, sizeof(sW));
        cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sX, sizeof(sX));
    }
    float alpha_f = 1.0f, beta_f = 0.0f;
    int32_t alpha_i = 1, beta_i = 0;
    const void *pa = (p->mode == 2) ? (const void*)&alpha_i : (const void*)&alpha_f;
    const void *pb = (p->mode == 2) ? (const void*)&beta_i  : (const void*)&beta_f;
    cublasLtMatmul(p->h, p->op, pa, dW, p->Ad, dX, p->Bd, pb, dY, p->Dd, dY, p->Dd, &p->algo, ws, ws_bytes, stream);
}

void cublaslt_destroy_plan(void *plan_ptr) {
    LtPlan *p = static_cast<LtPlan*>(plan_ptr);
    if (!p) return;
    cublasLtMatrixLayoutDestroy(p->Ad);
    cublasLtMatrixLayoutDestroy(p->Bd);
    cublasLtMatrixLayoutDestroy(p->Dd);
    cublasLtMatmulDescDestroy(p->op);
    delete p;
}

} // extern "C"
