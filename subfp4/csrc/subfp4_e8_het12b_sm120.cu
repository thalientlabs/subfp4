/*
 * SubFP4 v0.6.0 (`subfp4_e8_het12b_sm120.cu`):
 * Zero-Spill Blackwell `sm_120a` Unified `12b/16b` Heterogeneous MoE & Dense Engine
 * ====================================================================================
 * Powers ALL THREE V2 Blackwell `sm_120a` (`RTX PRO 6000` / `RTX 5090`) products from
 * ONE zero-spill translation unit (0 bytes stack, 0 spill stores, 0 spill loads):
 *   1. `552B DeepSeek-V4.1` on ONE `96 GB RTX PRO 6000` (`#2c` / `Tier A-DD` 4-bucket
 *      heterogeneous `{1024, 1536, 2048, 2304} x {12b, 16b}` + `TP=2` `{512, 768, 1024, 1152}`)
 *   2. `DeepSeek-V4.1 v3-CodeMath` (`2304 @ 12b/16b` Hot-Cold MoE)
 *   3. `Glimmer-12b` (`6.28 GB` `1.5625 bpw` Dense `Muse-Glimmer-1.5-30B`)
 *
 * Key Hardware-Verified Invariants (Z3 `E8_HET_T1..T3` + PTXAS Certified):
 *   - Exact `4,096`-entry `16.0 KiB` SMEM `12b` LUT (`s_lut12[4096]`, `shell4_plus_int6`,
 *     SHA-256 `60c65a84...d27f6`): 1 single `LDS.U32` decode, ZERO POPC/algebraic math!
 *   - Coalesced planar `3 x uint32` (`[E, N/64, K/128, 4, 3, 32]`, `384 B` = 3 exact `128 B`
 *     cache lines per warp): `12 B/lane` (`0.75x` code bandwidth vs `16b`'s `16 B/lane`),
 *     0 unaligned loads, 0 bank conflicts, 0 weight duplication across GEMV + `W2A8` + dequant!
 *   - 100% GPU-driven, zero-host-sync, `FULL_AND_PIECEWISE` CUDA-Graph-safe 4-bucket dispatch:
 *       * `B <= 32`: Persistent multi-bucket `W2A16` GEMV (`s_lut12` loaded ONCE per CTA!)
 *       * `B >  32`: Native `kind::mxf8f6f4` `m16n8k32` (`K_STAGE=128`) Stream-K (`W2A8`)
 *       * Fused Heterogeneous Clamped SwiGLU + online `RHT_128` -> FP16 / MXFP8 (`0` padding!)
 */

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <type_traits>

#include "e8_12b_lut_const.cuh"
#include "e8_lut_const.cuh"

namespace e8het12b {

// =============================================================================
// PART 0: Shared Device Helpers (`12b` LUT, `16b` RM13, `RHT_128`, `mxf8f6f4`)
// =============================================================================

__device__ __forceinline__ uint32_t decode_e8_16b_2kb(const uint32_t * __restrict__ s_tbl, uint32_t code) {
    uint32_t is_m1 = code & 0x8000u;
    uint32_t idx0  = is_m1 ? (code >> 7)            : (code & 0xFFu);
    uint32_t idx1  = is_m1 ? (512u | (code & 0xFu)) : (code >> 8);
    uint32_t t0    = s_tbl[idx0];
    uint32_t t1    = s_tbl[idx1];
    uint32_t w0    = t0 ^ (t1 & 0x80000000u) ^ (t1 << 16);
    uint32_t w1    = __funnelshift_l(t0, t0, (code >> 2) & 28u) ^ t1;
    return is_m1 ? w1 : w0;
}

// On-the-fly pair extraction from planar `(w0, w1, w2)` for `P in {0, 1, 2, 3}` (saves 6 live regs!)
template <int P>
__device__ __forceinline__ void extract_12b_pair(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t &c_lo, uint32_t &c_hi
) {
    if constexpr (P == 0) {
        c_lo = w0 & 0xFFFu;
        c_hi = (w0 >> 12) & 0xFFFu;
    } else if constexpr (P == 1) {
        c_lo = (w0 >> 24) | ((w1 & 0xFu) << 8);
        c_hi = (w1 >> 4) & 0xFFFu;
    } else if constexpr (P == 2) {
        c_lo = (w1 >> 16) & 0xFFFu;
        c_hi = (w1 >> 28) | ((w2 & 0xFFu) << 4);
    } else {
        c_lo = (w2 >> 8) & 0xFFFu;
        c_hi = w2 >> 20;
    }
}

__device__ __forceinline__ void e2m1x8_to_mxf8f6f4_pair(uint32_t u, uint32_t &r_lo, uint32_t &r_hi) {
    uint32_t plo = __byte_perm(u, 0u, 0x1100u);
    uint32_t phi = __byte_perm(u, 0u, 0x3322u);
    r_lo = ((plo << 2) & 0x003C003Cu) | ((plo >> 2) & 0x3C003C00u);
    r_hi = ((phi << 2) & 0x003C003Cu) | ((phi >> 2) & 0x3C003C00u);
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) { __half2 h; memcpy(&h, &u, 4); return h; }
__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) { uint32_t u; memcpy(&u, &h, 4); return u; }
__device__ __forceinline__ __nv_bfloat162 u32_to_bf162(uint32_t u) { __nv_bfloat162 b; memcpy(&b, &u, 4); return b; }

__device__ __forceinline__ __half2 e2m1x2_to_h2_hw(uint32_t byte8) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
}

__device__ __forceinline__ float ue4m3_byte_to_float(uint8_t b) {
    __nv_fp8_storage_t s = static_cast<__nv_fp8_storage_t>(b & 0x7Fu);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ void rht128_halfwarp8(float v[8], int sub16) {
    float a0 = v[0], a1 = v[1], a2 = v[2], a3 = v[3], a4 = v[4], a5 = v[5], a6 = v[6], a7 = v[7];
    v[0] = a0 + a1; v[1] = a0 - a1;
    v[2] = a2 + a3; v[3] = a2 - a3;
    v[4] = a4 + a5; v[5] = a4 - a5;
    v[6] = a6 + a7; v[7] = a6 - a7;
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3]; a4 = v[4]; a5 = v[5]; a6 = v[6]; a7 = v[7];
    v[0] = a0 + a2; v[2] = a0 - a2;
    v[1] = a1 + a3; v[3] = a1 - a3;
    v[4] = a4 + a6; v[6] = a4 - a6;
    v[5] = a5 + a7; v[7] = a5 - a7;
    a0 = v[0]; a1 = v[1]; a2 = v[2]; a3 = v[3]; a4 = v[4]; a5 = v[5]; a6 = v[6]; a7 = v[7];
    v[0] = a0 + a4; v[4] = a0 - a4;
    v[1] = a1 + a5; v[5] = a1 - a5;
    v[2] = a2 + a6; v[6] = a2 - a6;
    v[3] = a3 + a7; v[7] = a3 - a7;
    #pragma unroll
    for (int mask = 1; mask <= 8; mask <<= 1) {
        float sgn = (sub16 & mask) ? -1.0f : 1.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float peer = __shfl_xor_sync(0xFFFFFFFFu, v[i], mask, 16);
            v[i] = peer + sgn * v[i];
        }
    }
    constexpr float INV_SQRT128 = 0.08838834764831845f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] *= INV_SQRT128;
}

__device__ __forceinline__ void load_bf16x8_apply_signs(
    const __nv_bfloat16 * __restrict__ src_ptr,
    const float * __restrict__ rht_signs_ptr,
    float v[8]
) {
    uint4 raw = __ldg(reinterpret_cast<const uint4*>(src_ptr));
    float2 f01 = __bfloat1622float2(u32_to_bf162(raw.x));
    float2 f23 = __bfloat1622float2(u32_to_bf162(raw.y));
    float2 f45 = __bfloat1622float2(u32_to_bf162(raw.z));
    float2 f67 = __bfloat1622float2(u32_to_bf162(raw.w));
    v[0] = f01.x; v[1] = f01.y; v[2] = f23.x; v[3] = f23.y;
    v[4] = f45.x; v[5] = f45.y; v[6] = f67.x; v[7] = f67.y;
    if (rht_signs_ptr != nullptr) {
        float4 s0 = __ldg(reinterpret_cast<const float4*>(rht_signs_ptr));
        float4 s1 = __ldg(reinterpret_cast<const float4*>(rht_signs_ptr + 4));
        v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
        v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
    }
}

__device__ __forceinline__ void quant_block32_mxfp8_store(
    const float v[8],
    int sub16,
    int g,
    uint32_t * __restrict__ dst_x_u32,
    uint32_t * __restrict__ dst_sf_u32
) {
    float m = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 1, 4));
    m = fmaxf(m, __shfl_xor_sync(0xFFFFFFFFu, m, 2, 4));

    uint32_t exp_u8;
    float inv_sf;
    if (m <= 1e-30f) {
        exp_u8 = 127u;
        inv_sf = 0.0f;
    } else {
        float sf = m * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(sf);
        uint32_t e_raw = (bits >> 23) & 0xFFu;
        if (bits & 0x007FFFFFu) e_raw += 1u;
        exp_u8 = (e_raw < 2u) ? 2u : ((e_raw > 252u) ? 252u : e_raw);
        inv_sf = __uint_as_float((254u - exp_u8) << 23);
    }

    auto cvt4 = [&](float x0, float x1, float x2, float x3) -> uint32_t {
        __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(
            make_float2(x0 * inv_sf, x1 * inv_sf), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(
            make_float2(x2 * inv_sf, x3 * inv_sf), __NV_SATFINITE, __NV_E4M3);
        return static_cast<uint32_t>(p01) | (static_cast<uint32_t>(p23) << 16);
    };

    int p  = sub16 >> 2;
    int tg = sub16 & 3;
    int u32_base = g * 32 + p * 8;
    dst_x_u32[u32_base + tg]     = cvt4(v[0], v[1], v[2], v[3]);
    dst_x_u32[u32_base + 4 + tg] = cvt4(v[4], v[5], v[6], v[7]);

    uint32_t s0 = exp_u8;
    uint32_t s1 = __shfl_down_sync(0xFFFFFFFFu, s0, 4, 16);
    uint32_t s2 = __shfl_down_sync(0xFFFFFFFFu, s0, 8, 16);
    uint32_t s3 = __shfl_down_sync(0xFFFFFFFFu, s0, 12, 16);
    if (sub16 == 0) {
        dst_sf_u32[g] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

template <int BYTE_ID_B>
__device__ __forceinline__ void mma_sm120_mxf8f6f4_m16n8k32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e2m1.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%16, %17}, %15, {%18, %19};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3),
          "r"(sfa), "r"(sfb),
          "n"(0), "n"(0), "n"(BYTE_ID_B), "n"(0));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t &r0, uint32_t &r1, const void *smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(addr));
}

__device__ __forceinline__ void cp_async_cg_16_z(void *smem_dst, const void *gmem_src, int src_bytes) {
    uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(dst), "l"(gmem_src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory"); }

struct StreamKIter {
    int total_tiles, dp_tiles, sk_tiles, num_k, sk_iters, active_p, my_p, total_p;
    int dp_cur, sk_cur, sk_end;

    __device__ __forceinline__ void init(
        int active_m_tiles, int num_n_tiles, int k_units, int p_id, int p_count, int enable_sk
    ) {
        total_tiles = active_m_tiles * num_n_tiles;
        num_k       = k_units;
        my_p        = p_id;
        total_p     = p_count;
        if (total_tiles <= 0 || k_units <= 0) {
            dp_tiles = sk_tiles = sk_iters = active_p = dp_cur = sk_cur = sk_end = 0;
            return;
        }
        int full_waves = total_tiles / p_count;
        int rem_tiles  = total_tiles % p_count;
        if (!enable_sk || rem_tiles == 0) {
            dp_tiles = total_tiles;
            sk_tiles = 0;
        } else if (full_waves == 0) {
            dp_tiles = 0;
            sk_tiles = total_tiles;
        } else if (enable_sk == 1) {
            if (rem_tiles * 10 >= p_count * 7) {
                dp_tiles = total_tiles;
                sk_tiles = 0;
            } else {
                dp_tiles = full_waves * p_count;
                sk_tiles = rem_tiles;
            }
        } else {
            dp_tiles = (full_waves - 1) * p_count;
            sk_tiles = p_count + rem_tiles;
        }
        sk_iters = sk_tiles * num_k;
        active_p = (sk_iters < p_count) ? sk_iters : p_count;
        dp_cur   = p_id;
        if (sk_tiles > 0 && p_id < active_p) {
            sk_cur = static_cast<int>((static_cast<uint64_t>(p_id) * sk_iters) / active_p);
            sk_end = static_cast<int>((static_cast<uint64_t>(p_id + 1) * sk_iters) / active_p);
        } else {
            sk_cur = sk_end = 0;
        }
    }

    __device__ __forceinline__ bool next(
        int &t_idx, int &k_beg, int &k_end, bool &is_split, int &t_local, int &p_first, int &p_last
    ) {
        if (dp_cur < dp_tiles) {
            t_idx    = dp_cur;
            k_beg    = 0;
            k_end    = num_k;
            is_split = false;
            t_local  = -1;
            p_first  = p_last = 0;
            dp_cur  += total_p;
            return true;
        }
        if (sk_cur < sk_end) {
            t_local      = sk_cur / num_k;
            int t_beg    = t_local * num_k;
            int t_end    = t_beg + num_k;
            k_beg        = sk_cur - t_beg;
            int e_abs    = (sk_end < t_end) ? sk_end : t_end;
            k_end        = e_abs - t_beg;
            is_split     = (k_beg > 0) || (k_end < num_k);
            if (is_split) {
                p_first = static_cast<int>((static_cast<uint64_t>(t_beg + 1) * active_p - 1) / sk_iters);
                p_last  = static_cast<int>((static_cast<uint64_t>(t_end)     * active_p - 1) / sk_iters);
            } else {
                p_first = p_last = 0;
            }
            t_idx  = dp_tiles + t_local;
            sk_cur = e_abs;
            return true;
        }
        return false;
    }
};

// =============================================================================
// PART 1: Zero-Spill `12b` Packers (`u16`, `schema_2c`, `Glimmer u8`) & Dequant
// =============================================================================

// 1A. Pack canonical `[E, N, K/8]` uint16 -> `sm_120a` MMA-planar `[E, N/64, K/128, 4, 3, 32]` uint32
__global__ void __launch_bounds__(128)
pack_e8_12b_u16_to_sm120_kernel(
    const uint16_t * __restrict__ codes_row,  // [E, N, K/8]
    const uint8_t  * __restrict__ s128_ue_in, // [E, N, K/128] or nullptr
    uint32_t * __restrict__ W_12b_out,        // [E, N/64, K/128, 4, 3, 32]
    uint16_t * __restrict__ S128_ue_out,      // [E, N/64, K/128, 4, 8] or nullptr
    int E, int N, int K
) {
    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    if (e >= E || nt >= num_nt || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    int k8_stride = K >> 3;

    const uint16_t *ce  = codes_row + (size_t)e * N * k8_stride;
    const uint16_t *plo = ce + (size_t)row_lo * k8_stride + gk * 16;
    const uint16_t *phi = ce + (size_t)row_hi * k8_stride + gk * 16;

    uint32_t w0, w1, w2;
    pack_8x12b_to_3xu32(
        plo[tg],      phi[tg],
        plo[4 + tg],  phi[4 + tg],
        plo[8 + tg],  phi[8 + tg],
        plo[12 + tg], phi[12 + tg],
        w0, w1, w2
    );

    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + gk;
    uint32_t *dst = W_12b_out + ((tile_idx * 4 + wid) * 3) * 32;
    dst[0 * 32 + lane] = w0;
    dst[1 * 32 + lane] = w1;
    dst[2 * 32 + lane] = w2;

    if (S128_ue_out && s128_ue_in && tg == 0) {
        const uint8_t *se = s128_ue_in + (size_t)e * N * num_g;
        uint32_t ql = static_cast<uint32_t>(se[(size_t)row_lo * num_g + gk] & 0x7Fu);
        uint32_t qh = static_cast<uint32_t>(se[(size_t)row_hi * num_g + gk] & 0x7Fu);
        S128_ue_out[(tile_idx * 4 + wid) * 8 + g] = static_cast<uint16_t>(ql | (qh << 8));
    }
}

// 1B. Direct ZERO-BUFFER-EXPANSION GPU Repacker: `schema_2c` planar `[E, (N_src/16)*(K_src/128), 3, 32]`
//     -> `sm_120a` MMA-planar `[E, n_dst_total_tiles64, k_dst_g, 4, 3, 32]` (supports TP=1 & TP=2 gate/up slicing!)
__global__ void __launch_bounds__(128)
repack_e8_12b_schema2c_to_sm120_kernel(
    const uint32_t * __restrict__ W_2c_in,    // [E, (N_src/16)*(K_src/128), 3, 32]
    uint32_t * __restrict__ W_12b_out,        // [E, n_dst_total_tiles64, k_dst_g, 4, 3, 32]
    int E, int n_dst_tiles64, int k_dst_g,
    int n_dst_off_tiles64, int n_dst_total_tiles64,
    int n_src_tiles16, int k_src_g,
    int n_off_tiles16, int k_off_g
) {
    __shared__ uint16_t s_c[4][16][16];

    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    if (e >= E || nt >= n_dst_tiles64 || gk >= k_dst_g) return;

    int src_r16 = n_off_tiles16 + nt * 4 + wid;
    int src_gk  = k_off_g + gk;
    size_t src_tile = ((size_t)e * n_src_tiles16 + src_r16) * k_src_g + src_gk;
    const uint32_t *src = W_2c_in + src_tile * 96;

    uint32_t w0 = __ldg(&src[0 * 32 + lane]);
    uint32_t w1 = __ldg(&src[1 * 32 + lane]);
    uint32_t w2 = __ldg(&src[2 * 32 + lane]);
    uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
    unpack_3xu32_to_8x12b(w0, w1, w2, c0, c1, c2, c3, c4, c5, c6, c7);

    // schema_2c layout: lane = 2*r + half -> row r in [0..15], cols [half*8 .. half*8+7]
    int r_in   = lane >> 1;
    int c_base = (lane & 1) * 8;
    s_c[wid][r_in][c_base + 0] = static_cast<uint16_t>(c0);
    s_c[wid][r_in][c_base + 1] = static_cast<uint16_t>(c1);
    s_c[wid][r_in][c_base + 2] = static_cast<uint16_t>(c2);
    s_c[wid][r_in][c_base + 3] = static_cast<uint16_t>(c3);
    s_c[wid][r_in][c_base + 4] = static_cast<uint16_t>(c4);
    s_c[wid][r_in][c_base + 5] = static_cast<uint16_t>(c5);
    s_c[wid][r_in][c_base + 6] = static_cast<uint16_t>(c6);
    s_c[wid][r_in][c_base + 7] = static_cast<uint16_t>(c7);
    __syncwarp();

    int g  = lane >> 2;
    int tg = lane & 3;
    uint32_t o0, o1, o2;
    pack_8x12b_to_3xu32(
        s_c[wid][g][tg],          s_c[wid][g + 8][tg],
        s_c[wid][g][4 + tg],      s_c[wid][g + 8][4 + tg],
        s_c[wid][g][8 + tg],      s_c[wid][g + 8][8 + tg],
        s_c[wid][g][12 + tg],     s_c[wid][g + 8][12 + tg],
        o0, o1, o2
    );

    size_t dst_tile = ((size_t)e * n_dst_total_tiles64 + (n_dst_off_tiles64 + nt)) * k_dst_g + gk;
    uint32_t *dst = W_12b_out + ((dst_tile * 4 + wid) * 3) * 32;
    dst[0 * 32 + lane] = o0;
    dst[1 * 32 + lane] = o1;
    dst[2 * 32 + lane] = o2;
}

// 1B2. Pack `16b` row-major `[E, N_src, K_src/8]` uint16 -> `sm_120a` `[E, n_dst_total_tiles64, k_dst_g, 4, 32]` uint4
__global__ void __launch_bounds__(128)
pack_e8_16b_u16_to_sm120_kernel(
    const uint16_t * __restrict__ codes_row,  // [E, N_src, K_src/8]
    uint4    * __restrict__ W_16b_out,        // [E, n_dst_total_tiles64, k_dst_g, 4, 32]
    int E, int n_dst_tiles64, int k_dst_g,
    int n_dst_off_tiles64, int n_dst_total_tiles64,
    int N_src, int K_src, int n_off, int k_off
) {
    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    if (e >= E || nt >= n_dst_tiles64 || gk >= k_dst_g) return;

    int row_lo = n_off + nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    int k8_src = K_src >> 3;
    int k8_base = (k_off >> 3) + gk * 16;

    const uint16_t *ce  = codes_row + (size_t)e * N_src * k8_src;
    const uint16_t *plo = ce + (size_t)row_lo * k8_src + k8_base;
    const uint16_t *phi = ce + (size_t)row_hi * k8_src + k8_base;

    uint4 out;
    out.x = static_cast<uint32_t>(plo[tg])      | (static_cast<uint32_t>(phi[tg])      << 16);
    out.y = static_cast<uint32_t>(plo[4 + tg])  | (static_cast<uint32_t>(phi[4 + tg])  << 16);
    out.z = static_cast<uint32_t>(plo[8 + tg])  | (static_cast<uint32_t>(phi[8 + tg])  << 16);
    out.w = static_cast<uint32_t>(plo[12 + tg]) | (static_cast<uint32_t>(phi[12 + tg]) << 16);

    size_t dst_tile = ((size_t)e * n_dst_total_tiles64 + (n_dst_off_tiles64 + nt)) * k_dst_g + gk;
    W_16b_out[(dst_tile * 4 + wid) * 32 + lane] = out;
}

// 1B3. Pack `S128` UE4M3 `[E, N_src, K_src/128]` uint8 -> `sm_120a` `[E, n_dst_total_tiles64, k_dst_g, 4, 8]` uint16
__global__ void __launch_bounds__(128)
pack_s128_ue_to_sm120_kernel(
    const uint8_t * __restrict__ s128_ue_in,  // [E, N_src, K_src/128]
    uint16_t * __restrict__ S128_ue_out,      // [E, n_dst_total_tiles64, k_dst_g, 4, 8]
    int E, int n_dst_tiles64, int k_dst_g,
    int n_dst_off_tiles64, int n_dst_total_tiles64,
    int N_src, int k_src_g, int n_off, int k_off_g
) {
    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    if (e >= E || nt >= n_dst_tiles64 || gk >= k_dst_g || lane >= 8) return;

    int row_lo = n_off + nt * 64 + wid * 16 + lane;
    int row_hi = row_lo + 8;
    const uint8_t *se = s128_ue_in + (size_t)e * N_src * k_src_g;
    uint32_t ql = static_cast<uint32_t>(se[(size_t)row_lo * k_src_g + (k_off_g + gk)] & 0x7Fu);
    uint32_t qh = static_cast<uint32_t>(se[(size_t)row_hi * k_src_g + (k_off_g + gk)] & 0x7Fu);

    size_t dst_tile = ((size_t)e * n_dst_total_tiles64 + (n_dst_off_tiles64 + nt)) * k_dst_g + gk;
    S128_ue_out[(dst_tile * 4 + wid) * 8 + lane] = static_cast<uint16_t>(ql | (qh << 8));
}

// 1C. Direct GPU Packer for `Glimmer-12b` byte-packed `[N, (K/8)*3/2]` uint8 -> `sm_120a` MMA-planar `[N/64, K/128, 4, 3, 32]`
__global__ void __launch_bounds__(128)
pack_e8_12b_u8_to_sm120_kernel(
    const uint8_t  * __restrict__ codes_u8,   // [N, (K/8)*3/2]
    const uint8_t  * __restrict__ s128_ue_in, // [N, K/128] or nullptr
    uint32_t * __restrict__ W_12b_out,        // [N/64, K/128, 4, 3, 32]
    uint16_t * __restrict__ S128_ue_out,      // [N/64, K/128, 4, 8] or nullptr
    int N, int K
) {
    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int num_nt = N >> 6;
    int num_g  = K >> 7;
    if (nt >= num_nt || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    size_t row_bytes = (size_t)(K >> 4) * 3;  // (K/8)/2 * 3 = (K/16)*3 bytes/row
    const uint8_t *plo = codes_u8 + (size_t)row_lo * row_bytes + (size_t)gk * 24;
    const uint8_t *phi = codes_u8 + (size_t)row_hi * row_bytes + (size_t)gk * 24;

    auto read_code = [](const uint8_t *row_g24, int code_idx) -> uint32_t {
        int pair = code_idx >> 1;
        int off  = pair * 3;
        uint32_t b0 = row_g24[off + 0];
        uint32_t b1 = row_g24[off + 1];
        uint32_t b2 = row_g24[off + 2];
        if ((code_idx & 1) == 0) {
            return b0 | ((b1 & 0xFu) << 8);
        }
        return (b1 >> 4) | (b2 << 4);
    };

    uint32_t w0, w1, w2;
    pack_8x12b_to_3xu32(
        read_code(plo, tg),      read_code(phi, tg),
        read_code(plo, 4 + tg),  read_code(phi, 4 + tg),
        read_code(plo, 8 + tg),  read_code(phi, 8 + tg),
        read_code(plo, 12 + tg), read_code(phi, 12 + tg),
        w0, w1, w2
    );

    size_t tile_idx = (size_t)nt * num_g + gk;
    uint32_t *dst = W_12b_out + ((tile_idx * 4 + wid) * 3) * 32;
    dst[0 * 32 + lane] = w0;
    dst[1 * 32 + lane] = w1;
    dst[2 * 32 + lane] = w2;

    if (S128_ue_out && s128_ue_in && tg == 0) {
        uint32_t ql = static_cast<uint32_t>(s128_ue_in[(size_t)row_lo * num_g + gk] & 0x7Fu);
        uint32_t qh = static_cast<uint32_t>(s128_ue_in[(size_t)row_hi * num_g + gk] & 0x7Fu);
        S128_ue_out[(tile_idx * 4 + wid) * 8 + g] = static_cast<uint16_t>(ql | (qh << 8));
    }
}

// 1D. Direct `sm_120a` `12b` Dequantizer -> `[E, N, K]` BF16 (exact oracle verifier!)
__global__ void __launch_bounds__(128)
e8_12b_dequant_sm120_to_bf16_kernel(
    const uint32_t * __restrict__ W_12b,      // [E, N/64, K/128, 4, 3, 32]
    const uint16_t * __restrict__ S128_ue,    // [E, N/64, K/128, 4, 8]
    const float    * __restrict__ alpha_row,  // [E, N]
    __nv_bfloat16  * __restrict__ W_bf16_out, // [E, N, K]
    int E, int N, int K
) {
    __shared__ uint32_t s_lut12[4096];
    int tid = threadIdx.x;
    load_e8_12b_lut_smem<128>(s_lut12, tid);
    __syncthreads();

    int nt   = blockIdx.x;
    int gk   = blockIdx.y;
    int e    = blockIdx.z;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int num_nt = N >> 6;
    int num_g  = K >> 7;
    if (e >= E || nt >= num_nt || gk >= num_g) return;

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    size_t tile_idx = ((size_t)e * num_nt + nt) * num_g + gk;
    const uint32_t *wp = W_12b + ((tile_idx * 4 + wid) * 3) * 32;
    uint32_t w0 = __ldg(&wp[0 * 32 + lane]);
    uint32_t w1 = __ldg(&wp[1 * 32 + lane]);
    uint32_t w2 = __ldg(&wp[2 * 32 + lane]);

    uint16_t su = __ldg(&S128_ue[(tile_idx * 4 + wid) * 8 + g]);
    float scl = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu)) * __ldg(&alpha_row[(size_t)e * N + row_lo]);
    float sch = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8))    * __ldg(&alpha_row[(size_t)e * N + row_hi]);

    auto store8 = [](uint32_t u, float sc, __nv_bfloat16 *dst) {
        float2 f0 = __half22float2(e2m1x2_to_h2_hw(u));
        float2 f1 = __half22float2(e2m1x2_to_h2_hw(u >> 8));
        float2 f2 = __half22float2(e2m1x2_to_h2_hw(u >> 16));
        float2 f3 = __half22float2(e2m1x2_to_h2_hw(u >> 24));
        __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x * sc, f0.y * sc);
        __nv_bfloat162 b1 = __floats2bfloat162_rn(f1.x * sc, f1.y * sc);
        __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * sc, f2.y * sc);
        __nv_bfloat162 b3 = __floats2bfloat162_rn(f3.x * sc, f3.y * sc);
        uint4 st;
        memcpy(&st.x, &b0, 4); memcpy(&st.y, &b1, 4);
        memcpy(&st.z, &b2, 4); memcpy(&st.w, &b3, 4);
        *reinterpret_cast<uint4*>(dst) = st;
    };

    __nv_bfloat16 *out_e = W_bf16_out + (size_t)e * N * K;
    auto do_p = [&](auto p_tag) {
        constexpr int P = decltype(p_tag)::value;
        uint32_t c_lo, c_hi;
        extract_12b_pair<P>(w0, w1, w2, c_lo, c_hi);
        int k_col = gk * 128 + P * 32 + tg * 8;
        store8(decode_e8_12b_lut(s_lut12, c_lo), scl, out_e + (size_t)row_lo * K + k_col);
        store8(decode_e8_12b_lut(s_lut12, c_hi), sch, out_e + (size_t)row_hi * K + k_col);
    };
    do_p(std::integral_constant<int, 0>{});
    do_p(std::integral_constant<int, 1>{});
    do_p(std::integral_constant<int, 2>{});
    do_p(std::integral_constant<int, 3>{});
}

// =============================================================================
// PART 2: Self-Contained Activation Prep (`RHT_128 -> FP16` & `RHT_128 -> MXFP8`)
// =============================================================================

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_het_prepare_f16_kernel(
    const __nv_bfloat16 * __restrict__ src,
    const float * __restrict__ rht_signs,
    __half * __restrict__ dst,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row   = static_cast<int>(hw_id / num_g);
    int g     = static_cast<int>(hw_id % num_g);
    int k_off = g * 128 + sub16 * 8;

    float v[8];
    load_bf16x8_apply_signs(
        src + (size_t)row * K + k_off,
        (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
        v
    );
    if constexpr (APPLY_RHT) rht128_halfwarp8(v, sub16);

    uint4 out;
    out.x = h2_to_u32(__floats2half2_rn(v[0], v[1]));
    out.y = h2_to_u32(__floats2half2_rn(v[2], v[3]));
    out.z = h2_to_u32(__floats2half2_rn(v[4], v[5]));
    out.w = h2_to_u32(__floats2half2_rn(v[6], v[7]));
    *reinterpret_cast<uint4*>(dst + (size_t)row * K + k_off) = out;
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_het_quant_mxfp8_dense_kernel(
    const __nv_bfloat16 * __restrict__ X,
    const float * __restrict__ rht_signs,
    uint32_t * __restrict__ X_fp8_u32,
    uint32_t * __restrict__ X_sf_u32,
    int M, int K
) {
    int num_g = K >> 7;
    size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    if (hw_id >= (size_t)M * num_g) return;
    int sub16 = threadIdx.x & 15;
    int row   = static_cast<int>(hw_id / num_g);
    int g     = static_cast<int>(hw_id % num_g);
    int k_off = g * 128 + sub16 * 8;

    float v[8];
    load_bf16x8_apply_signs(
        X + (size_t)row * K + k_off,
        (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
        v
    );
    if constexpr (APPLY_RHT) rht128_halfwarp8(v, sub16);

    quant_block32_mxfp8_store(
        v, sub16, g,
        X_fp8_u32 + (size_t)row * (K >> 2),
        X_sf_u32  + (size_t)row * num_g
    );
}

template <bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_het_moe_gather_quant_mxfp8_kernel(
    const __nv_bfloat16 * __restrict__ X_bf16,
    const float   * __restrict__ rht_signs,
    const int32_t * __restrict__ sorted_in_row,  // [M]
    uint32_t * __restrict__ X_out_fp8_u32,       // [M, K/4]
    uint32_t * __restrict__ X_out_sf_u32,        // [M, K/128]
    int M, int K
) {
    int slot = blockIdx.x;
    if (slot >= M) return;
    int in_row = __ldg(&sorted_in_row[slot]);
    int tid    = threadIdx.x;
    int num_g  = K >> 7;
    int hw     = tid >> 4;
    int sub16  = tid & 15;
    const __nv_bfloat16 *src = X_bf16 + (size_t)in_row * K;
    uint32_t *dst_x  = X_out_fp8_u32 + (size_t)slot * (K >> 2);
    uint32_t *dst_sf = X_out_sf_u32  + (size_t)slot * num_g;

    for (int g = hw; g < num_g; g += 16) {
        int k_off = g * 128 + sub16 * 8;
        float v[8];
        load_bf16x8_apply_signs(
            src + k_off,
            (APPLY_RHT && rht_signs) ? (rht_signs + k_off) : nullptr,
            v
        );
        if constexpr (APPLY_RHT) rht128_halfwarp8(v, sub16);
        quant_block32_mxfp8_store(v, sub16, g, dst_x, dst_sf);
    }
}

__global__ void __launch_bounds__(256)
e8_het_moe_reduce_bf16_kernel(
    const __nv_bfloat16 * __restrict__ Y_exp,  // [B, top_k, D] (already routing-weighted!)
    __nv_bfloat16 * __restrict__ Out,          // [B, D]
    int B, int top_k, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)B * D;
    if (idx >= tot) return;
    int b = static_cast<int>(idx / D);
    int d = static_cast<int>(idx % D);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < top_k; ++k) {
        acc += __bfloat162float(Y_exp[((size_t)b * top_k + k) * D + d]);
    }
    Out[idx] = __float2bfloat16(acc);
}

// =============================================================================
// PART 3: Dense `12b` Kernels (`Glimmer-12b` `Muse-30B`: `W2A16` GEMV + `W2A8`)
// =============================================================================

// 3A. Persistent `sm_120a` Dense `12b` `W2A16` GEMV (`s_lut12` loaded ONCE per CTA! `0` spills!)
template <int B_MAX, int KW>
__global__ void __launch_bounds__(128, (B_MAX <= 2 ? 4 : 3))
e8_12b_dense_sm120_gemv_h2_kernel(
    const uint32_t * __restrict__ W_12b,      // [N/64, K/128, 4, 3, 32]
    const uint16_t * __restrict__ S128_ue,    // [N/64, K/128, 4, 8]
    const float    * __restrict__ alpha_row,  // [N]
    const uint4    * __restrict__ X_f16_u4,   // [B, K/8] uint4
    __nv_bfloat16  * __restrict__ Y_bf16,     // [B, N]
    int B, int N, int K
) {
    __shared__ uint32_t s_lut12[4096];
    __shared__ float    s_red[KW > 1 ? KW : 1][16][B_MAX];

    int total_work = (KW == 1) ? (N >> 6) : (N >> 4);
    if (blockIdx.x >= total_work) return;

    int tid = threadIdx.x;
    load_e8_12b_lut_smem<128>(s_lut12, tid);
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int num_g = K >> 7;
    int k_u4  = K >> 3;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        int nt, wsub, kw_id;
        if constexpr (KW == 1) {
            nt    = work;
            wsub  = wid;
            kw_id = 0;
        } else {
            nt    = work >> 2;
            wsub  = work & 3;
            kw_id = wid;
        }

        const uint32_t *W_base  = W_12b   + ((size_t)nt * num_g) * 384 + wsub * 96 + lane;
        const uint16_t *S128u_b = S128_ue + ((size_t)nt * num_g) * 32  + wsub * 8  + g;

        float acc_lo[B_MAX], acc_hi[B_MAX];
        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) { acc_lo[b] = 0.0f; acc_hi[b] = 0.0f; }

        for (int gk = kw_id; gk < num_g; gk += KW) {
            const uint32_t *wp = W_base + (size_t)gk * 384;
            uint32_t w0 = __ldg(wp);
            uint32_t w1 = __ldg(wp + 32);
            uint32_t w2 = __ldg(wp + 64);

            uint16_t su = __ldg(S128u_b + (size_t)gk * 32);
            float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu));
            float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8));

            __half2 glo[B_MAX], ghi[B_MAX];
            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                glo[b] = __float2half2_rn(0.0f);
                ghi[b] = __float2half2_rn(0.0f);
            }

            auto step_p = [&](auto p_tag) {
                constexpr int P = decltype(p_tag)::value;
                uint32_t c_lo, c_hi;
                extract_12b_pair<P>(w0, w1, w2, c_lo, c_hi);
                uint32_t u_lo = decode_e8_12b_lut(s_lut12, c_lo);
                uint32_t u_hi = decode_e8_12b_lut(s_lut12, c_hi);
                __half2 wl0 = e2m1x2_to_h2_hw(u_lo);
                __half2 wl1 = e2m1x2_to_h2_hw(u_lo >> 8);
                __half2 wl2 = e2m1x2_to_h2_hw(u_lo >> 16);
                __half2 wl3 = e2m1x2_to_h2_hw(u_lo >> 24);
                __half2 wh0 = e2m1x2_to_h2_hw(u_hi);
                __half2 wh1 = e2m1x2_to_h2_hw(u_hi >> 8);
                __half2 wh2 = e2m1x2_to_h2_hw(u_hi >> 16);
                __half2 wh3 = e2m1x2_to_h2_hw(u_hi >> 24);
                int x_off = gk * 16 + P * 4 + tg;
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        uint4 xv = __ldg(&X_f16_u4[(size_t)b * k_u4 + x_off]);
                        __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                        __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                        glo[b] = __hfma2(wl0, x0, glo[b]);
                        glo[b] = __hfma2(wl1, x1, glo[b]);
                        glo[b] = __hfma2(wl2, x2, glo[b]);
                        glo[b] = __hfma2(wl3, x3, glo[b]);
                        ghi[b] = __hfma2(wh0, x0, ghi[b]);
                        ghi[b] = __hfma2(wh1, x1, ghi[b]);
                        ghi[b] = __hfma2(wh2, x2, ghi[b]);
                        ghi[b] = __hfma2(wh3, x3, ghi[b]);
                    }
                }
            };
            step_p(std::integral_constant<int, 0>{});
            step_p(std::integral_constant<int, 1>{});
            step_p(std::integral_constant<int, 2>{});
            step_p(std::integral_constant<int, 3>{});

            #pragma unroll
            for (int b = 0; b < B_MAX; ++b) {
                if (b < B) {
                    float2 fl = __half22float2(glo[b]);
                    float2 fh = __half22float2(ghi[b]);
                    acc_lo[b] = fmaf(fl.x + fl.y, sw_lo, acc_lo[b]);
                    acc_hi[b] = fmaf(fh.x + fh.y, sw_hi, acc_hi[b]);
                }
            }
        }

        int row_lo = nt * 64 + wsub * 16 + g;
        int row_hi = row_lo + 8;

        #pragma unroll
        for (int b = 0; b < B_MAX; ++b) {
            if (b < B) {
                float vl = acc_lo[b], vh = acc_hi[b];
                vl += __shfl_xor_sync(0xFFFFFFFFu, vl, 2, 4);
                vl += __shfl_xor_sync(0xFFFFFFFFu, vl, 1, 4);
                vh += __shfl_xor_sync(0xFFFFFFFFu, vh, 2, 4);
                vh += __shfl_xor_sync(0xFFFFFFFFu, vh, 1, 4);
                if constexpr (KW == 1) {
                    if (tg == 0) {
                        vl *= __ldg(&alpha_row[row_lo]);
                        vh *= __ldg(&alpha_row[row_hi]);
                        Y_bf16[(size_t)b * N + row_lo] = __float2bfloat16(vl);
                        Y_bf16[(size_t)b * N + row_hi] = __float2bfloat16(vh);
                    }
                } else {
                    if (tg == 0) {
                        s_red[kw_id][g][b]     = vl;
                        s_red[kw_id][g + 8][b] = vh;
                    }
                }
            }
        }

        if constexpr (KW > 1) {
            __syncthreads();
            if (tid < 16) {
                int row = nt * 64 + wsub * 16 + tid;
                float ar = __ldg(&alpha_row[row]);
                #pragma unroll
                for (int b = 0; b < B_MAX; ++b) {
                    if (b < B) {
                        float sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < KW; ++w) sum += s_red[w][tid][b];
                        Y_bf16[(size_t)b * N + row] = __float2bfloat16(sum * ar);
                    }
                }
            }
            if (work + gridDim.x < total_work) __syncthreads();
        }
    }
}

// 3B. Native Blackwell `sm_120a` Dense `12b` `W2A8` (`kind::mxf8f6f4.m16n8k32`, `K_STAGE=128`, `0` spills!)
template <int B_T>
__global__ void __launch_bounds__(128, (B_T <= 16 ? 4 : (B_T == 32 ? 3 : 2)))
e8_12b_dense_sm120_a8_kernel(
    const uint32_t * __restrict__ W_12b,      // [N/64, K/128, 4, 3, 32]
    const uint16_t * __restrict__ S_gs128,    // [N/64, K/128, 4, 8]
    const float    * __restrict__ alpha_row,  // [N]
    const uint32_t * __restrict__ X_fp8_u32,  // [B, K/4]
    const uint32_t * __restrict__ X_sf_u32,   // [B, K/128]
    __nv_bfloat16  * __restrict__ Y_bf16,     // [B, N]
    float * __restrict__ sk_partials,
    int   * __restrict__ tile_counters,
    int B, int N, int K
) {
    constexpr int NB = B_T / 8;
    constexpr int X_STRIDE = 36;

    __shared__ uint32_t s_lut12[4096];
    __shared__ uint32_t X_smem[2][B_T][X_STRIDE];
    __shared__ uint32_t Xsf_smem[2][B_T];
    __shared__ int      is_last_cta;

    int tid = threadIdx.x;
    load_e8_12b_lut_smem<128>(s_lut12, tid);
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    int nt      = blockIdx.x;
    int sk      = blockIdx.y;
    int bt      = blockIdx.z;
    int num_nt  = gridDim.x;
    int split_k = gridDim.y;
    int b0      = bt * B_T;

    int num_g   = K >> 7;
    int base_k  = num_g / split_k;
    int rem_k   = num_g % split_k;
    int k_start = sk * base_k + min(sk, rem_k);
    int k_steps = base_k + (sk < rem_k ? 1 : 0);
    if (k_steps <= 0) return;

    int k_u32 = K >> 2;

    auto load_x128 = [&](int stage, int kt) {
        int col0 = kt * 32;
        constexpr int TOT_X = B_T * 32;
        #pragma unroll
        for (int idx = tid; idx < TOT_X; idx += 128) {
            int br = idx >> 5;
            int xc = idx & 31;
            int gb = b0 + br;
            int gx = col0 + xc;
            X_smem[stage][br][xc] = (gb < B && gx < k_u32) ? __ldg(&X_fp8_u32[(size_t)gb * k_u32 + gx]) : 0u;
        }
        if (tid < B_T) {
            int gb = b0 + tid;
            Xsf_smem[stage][tid] = (gb < B) ? __ldg(&X_sf_u32[(size_t)gb * num_g + kt]) : 0x7F7F7F7Fu;
        }
    };

    float acc[NB][4];
    #pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        acc[nb][0] = 0.0f; acc[nb][1] = 0.0f; acc[nb][2] = 0.0f; acc[nb][3] = 0.0f;
    }

    const uint32_t *W_base = W_12b   + ((size_t)nt * num_g) * 384 + wid * 96 + lane;
    const uint16_t *S128_b = S_gs128 + ((size_t)nt * num_g) * 32  + wid * 8  + g;

    load_x128(0, k_start);
    const uint32_t *wp0 = W_base + (size_t)k_start * 384;
    uint32_t w0_c = __ldg(wp0), w1_c = __ldg(wp0 + 32), w2_c = __ldg(wp0 + 64);
    uint16_t s128_c = __ldg(S128_b + (size_t)k_start * 32);
    __syncthreads();

    for (int ks = 0; ks < k_steps; ++ks) {
        int cur = ks & 1;
        int nxt = cur ^ 1;

        uint32_t w0_n = 0u, w1_n = 0u, w2_n = 0u;
        uint16_t s128_n = 0;
        if (ks + 1 < k_steps) {
            int kt_nxt = k_start + ks + 1;
            load_x128(nxt, kt_nxt);
            const uint32_t *wpn = W_base + (size_t)kt_nxt * 384;
            w0_n   = __ldg(wpn);
            w1_n   = __ldg(wpn + 32);
            w2_n   = __ldg(wpn + 64);
            s128_n = __ldg(S128_b + (size_t)kt_nxt * 32);
        }

        float t[NB][4];
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
        }

        auto run_p = [&](auto p_tag) {
            constexpr int P = decltype(p_tag)::value;
            uint32_t c_lo, c_hi;
            extract_12b_pair<P>(w0_c, w1_c, w2_c, c_lo, c_hi);
            uint32_t u_lo = decode_e8_12b_lut(s_lut12, c_lo);
            uint32_t u_hi = decode_e8_12b_lut(s_lut12, c_hi);
            uint32_t a0, a1, a2, a3;
            e2m1x8_to_mxf8f6f4_pair(u_lo, a0, a2);
            e2m1x8_to_mxf8f6f4_pair(u_hi, a1, a3);
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int br = nb * 8 + g;
                uint32_t b0  = X_smem[cur][br][P * 8 + tg];
                uint32_t b1  = X_smem[cur][br][P * 8 + 4 + tg];
                uint32_t sfb = Xsf_smem[cur][br];
                mma_sm120_mxf8f6f4_m16n8k32<P>(
                    t[nb][0], t[nb][1], t[nb][2], t[nb][3],
                    a0, a1, a2, a3, b0, b1,
                    t[nb][0], t[nb][1], t[nb][2], t[nb][3],
                    0x7F7F7F7Fu, sfb);
            }
        };
        run_p(std::integral_constant<int, 0>{});
        run_p(std::integral_constant<int, 1>{});
        run_p(std::integral_constant<int, 2>{});
        run_p(std::integral_constant<int, 3>{});

        float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(s128_c & 0xFFu));
        float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(s128_c >> 8));
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            acc[nb][0] = fmaf(t[nb][0], sw_lo, acc[nb][0]);
            acc[nb][1] = fmaf(t[nb][1], sw_lo, acc[nb][1]);
            acc[nb][2] = fmaf(t[nb][2], sw_hi, acc[nb][2]);
            acc[nb][3] = fmaf(t[nb][3], sw_hi, acc[nb][3]);
        }

        if (ks + 1 < k_steps) {
            w0_c = w0_n; w1_c = w1_n; w2_c = w2_n;
            s128_c = s128_n;
            __syncthreads();
        }
    }

    int row_lo = nt * 64 + wid * 16 + g;
    int row_hi = row_lo + 8;
    float ar_lo = __ldg(&alpha_row[row_lo]);
    float ar_hi = __ldg(&alpha_row[row_hi]);

    if (split_k == 1) {
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int c0 = b0 + nb * 8 + tg * 2;
            int c1 = c0 + 1;
            if (c0 < B) {
                Y_bf16[(size_t)c0 * N + row_lo] = __float2bfloat16(acc[nb][0] * ar_lo);
                Y_bf16[(size_t)c0 * N + row_hi] = __float2bfloat16(acc[nb][2] * ar_hi);
            }
            if (c1 < B) {
                Y_bf16[(size_t)c1 * N + row_lo] = __float2bfloat16(acc[nb][1] * ar_lo);
                Y_bf16[(size_t)c1 * N + row_hi] = __float2bfloat16(acc[nb][3] * ar_hi);
            }
        }
    } else {
        int tile_id = bt * num_nt + nt;
        size_t sk_stride = (size_t)NB * 128 * 4;
        float *my_p = sk_partials + ((size_t)tile_id * split_k + sk) * sk_stride + (size_t)tid * 4;
        #pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            float *dst = my_p + (size_t)nb * 128 * 4;
            dst[0] = acc[nb][0] * ar_lo;
            dst[1] = acc[nb][1] * ar_lo;
            dst[2] = acc[nb][2] * ar_hi;
            dst[3] = acc[nb][3] * ar_hi;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence();
            int arrived = atomicAdd(&tile_counters[tile_id], 1) + 1;
            is_last_cta = (arrived == split_k) ? 1 : 0;
            if (is_last_cta) tile_counters[tile_id] = 0;
        }
        __syncthreads();
        if (is_last_cta) {
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
                for (int ss = 0; ss < split_k; ++ss) {
                    const float *sp = sk_partials + ((size_t)tile_id * split_k + ss) * sk_stride + (size_t)nb * 128 * 4 + (size_t)tid * 4;
                    s0 += __ldcg(&sp[0]); s1 += __ldcg(&sp[1]); s2 += __ldcg(&sp[2]); s3 += __ldcg(&sp[3]);
                }
                int c0 = b0 + nb * 8 + tg * 2;
                int c1 = c0 + 1;
                if (c0 < B) {
                    Y_bf16[(size_t)c0 * N + row_lo] = __float2bfloat16(s0);
                    Y_bf16[(size_t)c0 * N + row_hi] = __float2bfloat16(s2);
                }
                if (c1 < B) {
                    Y_bf16[(size_t)c1 * N + row_lo] = __float2bfloat16(s1);
                    Y_bf16[(size_t)c1 * N + row_hi] = __float2bfloat16(s3);
                }
            }
        }
    }
}

// =============================================================================
// PART 4: Zero-Divergence 4-Bucket Heterogeneous MoE Engine (`12b/16b`, `0` Spills!)
// =============================================================================

struct HetMoEDesc {
    const void     *W[4];
    const uint16_t *S128[4];
    const float    *alpha[4];
    const float    *rht2[4];
    int start_e[4];
    int end_e[4];
    int width[4];     // I_t in {512, 768, 1024, 1152, 1536, 2048, 2304}
    int bits[4];      // 12 or 16
    int n_buckets;    // 1..4
};

// 4A. Zero-Host-Sync GPU Bucket Aligner & Tile Planner (1 CTA, 256 threads, supports E <= 512!)
//     Computes compact expert-sorted routing, flat zero-padding gu/mid/sf offsets, AND
//     both GEMV persistent work totals AND Stream-K tile lists in ONE single launch!
__global__ void __launch_bounds__(256)
e8_het_moe_align_buckets_kernel(
    const int32_t * __restrict__ expert_ids,       // [M]
    const float   * __restrict__ routing_weights,  // [M] or nullptr
    int32_t * __restrict__ sorted_token_ids,       // [M]
    int32_t * __restrict__ sorted_local_eid,       // [M]
    int32_t * __restrict__ sorted_in_row,          // [M]
    float   * __restrict__ sorted_rw,              // [M]
    int32_t * __restrict__ bkt_row_start,          // [4]
    int32_t * __restrict__ bkt_row_count,          // [4]
    int64_t * __restrict__ bkt_gu_off,             // [4]
    int64_t * __restrict__ bkt_mid_off,            // [4]
    int64_t * __restrict__ bkt_sf_off,             // [4]
    int32_t * __restrict__ bkt_work_w13_off,       // [4]
    int32_t * __restrict__ bkt_work_w2_off,        // [4]
    int32_t * __restrict__ work_totals,            // [4]: [w13_12b, w13_16b, w2_12b, w2_16b]
    int32_t * __restrict__ tile_expert,            // [max_tiles] or nullptr (when M_T == 0)
    int32_t * __restrict__ tile_row_start,         // [max_tiles] or nullptr
    int32_t * __restrict__ tile_row_count,         // [max_tiles] or nullptr
    int32_t * __restrict__ bkt_tile_off,           // [4] or nullptr
    int32_t * __restrict__ bkt_num_tiles,          // [4] or nullptr
    HetMoEDesc desc,
    int M, int top_k_div, int E, int D, int M_T, int kw_w13, int kw_w2
) {
    __shared__ int32_t s_cnt[512];
    __shared__ int32_t s_off[513];
    __shared__ int32_t s_cur[512];
    __shared__ int32_t s_e_bucket[512];
    __shared__ int32_t s_e_start[512];
    __shared__ int32_t s_t_off[513];

    int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) {
        s_cnt[e] = 0;
        int b_id = 0, b_se = 0;
        for (int t = 0; t < desc.n_buckets; ++t) {
            if (e >= desc.start_e[t] && e < desc.end_e[t]) {
                b_id = t;
                b_se = desc.start_e[t];
                break;
            }
        }
        s_e_bucket[e] = b_id;
        s_e_start[e]  = b_se;
    }
    __syncthreads();

    for (int i = tid; i < M; i += 256) {
        int e = expert_ids[i];
        int ee = (e >= 0 && e < E) ? e : 0;
        atomicAdd(&s_cnt[ee], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int acc = 0;
        int t_acc = 0;
        for (int e = 0; e < E; ++e) {
            s_off[e] = acc;
            s_cur[e] = acc;
            int c = s_cnt[e];
            acc += c;
            if (M_T > 0) {
                s_t_off[e] = t_acc;
                t_acc += (c > 0) ? ((c + M_T - 1) / M_T) : 0;
            }
        }
        s_off[E] = acc;
        if (M_T > 0) s_t_off[E] = t_acc;

        int64_t gu_acc = 0, mid_acc = 0, sf_acc = 0;
        int w13_12 = 0, w13_16 = 0, w2_12 = 0, w2_16 = 0;
        int d_tiles = (kw_w2 > 1) ? (D >> 4) : (D >> 6);

        for (int t = 0; t < 4; ++t) {
            if (t < desc.n_buckets) {
                int r0 = s_off[desc.start_e[t]];
                int r1 = s_off[desc.end_e[t]];
                int cnt_t = r1 - r0;
                int I_t = desc.width[t];
                bkt_row_start[t] = r0;
                bkt_row_count[t] = cnt_t;
                bkt_gu_off[t]    = gu_acc;
                bkt_mid_off[t]   = mid_acc;
                bkt_sf_off[t]    = sf_acc;
                gu_acc  += (int64_t)cnt_t * (2 * I_t);
                mid_acc += (int64_t)cnt_t * I_t;
                sf_acc  += (int64_t)cnt_t * (I_t >> 7);

                int n13_tiles = (kw_w13 > 1) ? ((2 * I_t) >> 4) : ((2 * I_t) >> 6);
                if (desc.bits[t] == 12) {
                    bkt_work_w13_off[t] = w13_12;
                    w13_12 += cnt_t * n13_tiles;
                    bkt_work_w2_off[t] = w2_12;
                    w2_12 += cnt_t * d_tiles;
                } else {
                    bkt_work_w13_off[t] = w13_16;
                    w13_16 += cnt_t * n13_tiles;
                    bkt_work_w2_off[t] = w2_16;
                    w2_16 += cnt_t * d_tiles;
                }
                if (M_T > 0 && bkt_tile_off && bkt_num_tiles) {
                    int t0 = s_t_off[desc.start_e[t]];
                    int t1 = s_t_off[desc.end_e[t]];
                    bkt_tile_off[t]  = t0;
                    bkt_num_tiles[t] = t1 - t0;
                }
            } else {
                bkt_row_start[t] = acc;
                bkt_row_count[t] = 0;
                bkt_gu_off[t]    = gu_acc;
                bkt_mid_off[t]   = mid_acc;
                bkt_sf_off[t]    = sf_acc;
                bkt_work_w13_off[t] = 0;
                bkt_work_w2_off[t]  = 0;
                if (M_T > 0 && bkt_tile_off && bkt_num_tiles) {
                    bkt_tile_off[t]  = t_acc;
                    bkt_num_tiles[t] = 0;
                }
            }
        }
        work_totals[0] = w13_12;
        work_totals[1] = w13_16;
        work_totals[2] = w2_12;
        work_totals[3] = w2_16;
    }
    __syncthreads();

    // Scatter exact compact permutation into sorted_token_ids / local_eid / in_row / rw
    for (int i = tid; i < M; i += 256) {
        int e = expert_ids[i];
        bool ok = (e >= 0 && e < E);
        int ee = ok ? e : 0;
        int pos = atomicAdd(&s_cur[ee], 1);
        sorted_token_ids[pos] = i;
        sorted_local_eid[pos] = ee - s_e_start[ee];
        sorted_in_row[pos]    = (top_k_div > 1) ? (i / top_k_div) : i;
        sorted_rw[pos]        = ok ? (routing_weights ? routing_weights[i] : 1.0f) : 0.0f;
    }

    // Build Stream-K tile descriptors for all buckets in parallel (when M_T > 0)
    if (M_T > 0 && tile_expert && tile_row_start && tile_row_count) {
        int total_t = s_t_off[E];
        for (int t = tid; t < total_t; t += 256) {
            int lo = 0, hi = E;
            while (lo + 1 < hi) {
                int mid = (lo + hi) >> 1;
                if (s_t_off[mid] <= t) lo = mid;
                else hi = mid;
            }
            int e = lo;
            int local_t = t - s_t_off[e];
            tile_expert[t]    = e - s_e_start[e];  // LOCAL expert ID inside bucket!
            tile_row_start[t] = s_off[e] + local_t * M_T;
            tile_row_count[t] = min(M_T, s_cnt[e] - local_t * M_T);
        }
    }
}

// 4B. Fused Heterogeneous Clamped SwiGLU + Online `RHT_128` -> FP16 (GEMV) or MXFP8 (`W2A8`)
//     ZERO padding waste across `{512, 768, 1024, 1152, 1536, 2048, 2304}`, 0 SMEM, 0 spills!
template <int OUT_MODE, bool APPLY_RHT>
__global__ void __launch_bounds__(256)
e8_het_swiglu_rht_sm120_kernel(
    const __nv_bfloat16 * __restrict__ gu_buf,
    const int32_t * __restrict__ bkt_row_start,
    const int32_t * __restrict__ bkt_row_count,
    const int64_t * __restrict__ bkt_gu_off,
    const int64_t * __restrict__ bkt_mid_off,
    const int64_t * __restrict__ bkt_sf_off,
    __half   * __restrict__ mid_f16_out,   // OUT_MODE == 0
    uint32_t * __restrict__ mid_fp8_u32,   // OUT_MODE == 1
    uint32_t * __restrict__ mid_sf_u32,    // OUT_MODE == 1
    HetMoEDesc desc,
    int M, float clamp_lim
) {
    int grow = blockIdx.x;
    if (grow >= M) return;

    // Uniform across all 256 threads in this CTA -> 0% divergence!
    int t = 0;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < desc.n_buckets) {
            int rs = bkt_row_start[k];
            if (grow >= rs && grow < rs + bkt_row_count[k]) {
                t = k;
            }
        }
    }
    int local_r  = grow - bkt_row_start[t];
    int I_t      = desc.width[t];
    int num_g    = I_t >> 7;
    int64_t gu0  = bkt_gu_off[t] + (int64_t)local_r * (2 * I_t);
    int64_t mid0 = bkt_mid_off[t] + (int64_t)local_r * I_t;
    int64_t sf0  = bkt_sf_off[t] + (int64_t)local_r * num_g;
    const float *r2_ptr = APPLY_RHT ? desc.rht2[t] : nullptr;

    int tid   = threadIdx.x;
    int hw    = tid >> 4;
    int sub16 = tid & 15;

    for (int g = hw; g < num_g; g += 16) {
        int k_off = g * 128 + sub16 * 8;
        uint4 g_raw = __ldg(reinterpret_cast<const uint4*>(gu_buf + gu0 + k_off));
        uint4 u_raw = __ldg(reinterpret_cast<const uint4*>(gu_buf + gu0 + I_t + k_off));
        float2 g01 = __bfloat1622float2(u32_to_bf162(g_raw.x));
        float2 g23 = __bfloat1622float2(u32_to_bf162(g_raw.y));
        float2 g45 = __bfloat1622float2(u32_to_bf162(g_raw.z));
        float2 g67 = __bfloat1622float2(u32_to_bf162(g_raw.w));
        float2 u01 = __bfloat1622float2(u32_to_bf162(u_raw.x));
        float2 u23 = __bfloat1622float2(u32_to_bf162(u_raw.y));
        float2 u45 = __bfloat1622float2(u32_to_bf162(u_raw.z));
        float2 u67 = __bfloat1622float2(u32_to_bf162(u_raw.w));

        auto eval_sw = [&](float gv, float uv) -> float {
            if (clamp_lim > 0.0f) {
                gv = fminf(gv, clamp_lim);
                uv = fminf(fmaxf(uv, -clamp_lim), clamp_lim);
            }
            return (gv / (1.0f + expf(-gv))) * uv;
        };

        float v[8];
        v[0] = eval_sw(g01.x, u01.x); v[1] = eval_sw(g01.y, u01.y);
        v[2] = eval_sw(g23.x, u23.x); v[3] = eval_sw(g23.y, u23.y);
        v[4] = eval_sw(g45.x, u45.x); v[5] = eval_sw(g45.y, u45.y);
        v[6] = eval_sw(g67.x, u67.x); v[7] = eval_sw(g67.y, u67.y);

        if constexpr (APPLY_RHT) {
            if (r2_ptr != nullptr) {
                float4 s0 = __ldg(reinterpret_cast<const float4*>(r2_ptr + k_off));
                float4 s1 = __ldg(reinterpret_cast<const float4*>(r2_ptr + k_off + 4));
                v[0] *= s0.x; v[1] *= s0.y; v[2] *= s0.z; v[3] *= s0.w;
                v[4] *= s1.x; v[5] *= s1.y; v[6] *= s1.z; v[7] *= s1.w;
            }
            rht128_halfwarp8(v, sub16);
        }

        if constexpr (OUT_MODE == 0) {
            uint4 out;
            out.x = h2_to_u32(__floats2half2_rn(v[0], v[1]));
            out.y = h2_to_u32(__floats2half2_rn(v[2], v[3]));
            out.z = h2_to_u32(__floats2half2_rn(v[4], v[5]));
            out.w = h2_to_u32(__floats2half2_rn(v[6], v[7]));
            *reinterpret_cast<uint4*>(mid_f16_out + mid0 + k_off) = out;
        } else {
            quant_block32_mxfp8_store(
                v, sub16, g,
                mid_fp8_u32 + (mid0 >> 2),
                mid_sf_u32  + sf0
            );
        }
    }
}

// 4C. Persistent Zero-Divergence Multi-Bucket `W2A16` MoE GEMV (`BITS in {12, 16}`, `IS_W2`, `KW in {1, 4}`)
//     `12b` loads `16.0 KiB` `s_lut12[4096]` ONCE per persistent CTA; `16b` loads `2.06 KiB` `s_tbl[528]` ONCE!
template <int BITS, bool IS_W2, int KW>
__global__ void __launch_bounds__(128, (BITS == 12 ? 4 : 8))
e8_het_moe_sm120_gemv_kernel(
    const uint4   * __restrict__ X_f16_u4,          // w13: [B, D/8]; w2: flat mid_f16 (uint4)
    const int32_t * __restrict__ sorted_token_ids,
    const int32_t * __restrict__ sorted_local_eid,
    const int32_t * __restrict__ sorted_in_row,
    const float   * __restrict__ sorted_rw,
    const int32_t * __restrict__ bkt_row_start,
    const int32_t * __restrict__ bkt_row_count,
    const int64_t * __restrict__ bkt_gu_off,
    const int64_t * __restrict__ bkt_mid_off,
    const int32_t * __restrict__ bkt_work_off,
    const int32_t * __restrict__ work_totals,       // [4]
    __nv_bfloat16 * __restrict__ Y_out,             // w13: flat gu_buf; w2: [M, D]
    HetMoEDesc desc,
    int D
) {
    __shared__ uint32_t s_lut[BITS == 12 ? 4096 : 528];
    __shared__ float    s_red[KW > 1 ? KW : 1][17];

    constexpr int TOT_IDX = (IS_W2 ? 2 : 0) + (BITS == 12 ? 0 : 1);
    int total_work = work_totals[TOT_IDX];
    if (blockIdx.x >= total_work) return;

    int tid = threadIdx.x;
    if constexpr (BITS == 12) {
        load_e8_12b_lut_smem<128>(s_lut, tid);
    } else {
        for (int i = tid; i < 528; i += 128) s_lut[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;

    for (int work = blockIdx.x; work < total_work; work += gridDim.x) {
        // Resolve bucket t uniformly across all 128 threads -> ZERO divergence!
        int t = 0;
        int w_loc = 0;
        int tiles_per_row = 1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if (k < desc.n_buckets && desc.bits[k] == BITS) {
                int cnt_k = bkt_row_count[k];
                if (cnt_k > 0) {
                    int N_k = IS_W2 ? D : (2 * desc.width[k]);
                    int tpr = (KW > 1) ? (N_k >> 4) : (N_k >> 6);
                    int w0  = bkt_work_off[k];
                    if (work >= w0 && work < w0 + cnt_k * tpr) {
                        t = k;
                        w_loc = work - w0;
                        tiles_per_row = tpr;
                    }
                }
            }
        }

        int loc_m    = w_loc / tiles_per_row;
        int strip    = w_loc % tiles_per_row;
        int grow     = bkt_row_start[t] + loc_m;
        int e_loc    = __ldg(&sorted_local_eid[grow]);
        int I_t      = desc.width[t];
        int N        = IS_W2 ? D : (2 * I_t);
        int K        = IS_W2 ? I_t : D;
        int num_nt   = N >> 6;
        int num_g    = K >> 7;

        int nt, wsub, kw_id;
        if constexpr (KW == 1) {
            nt = strip; wsub = wid; kw_id = 0;
        } else {
            nt = strip >> 2; wsub = strip & 3; kw_id = wid;
        }

        const uint4 *X_row;
        if constexpr (!IS_W2) {
            int in_r = __ldg(&sorted_in_row[grow]);
            X_row = X_f16_u4 + (size_t)in_r * (D >> 3);
        } else {
            int64_t mid0 = bkt_mid_off[t] + (int64_t)loc_m * I_t;
            X_row = X_f16_u4 + (mid0 >> 3);
        }

        size_t exp_nt_g = ((size_t)e_loc * num_nt + nt) * num_g;
        const uint16_t *S128u_b = desc.S128[t] + exp_nt_g * 32 + wsub * 8 + g;

        float acc_lo = 0.0f, acc_hi = 0.0f;
        if constexpr (BITS == 12) {
            const uint32_t *W_base = static_cast<const uint32_t*>(desc.W[t]) + exp_nt_g * 384 + wsub * 96 + lane;
            for (int gk = kw_id; gk < num_g; gk += KW) {
                const uint32_t *wp = W_base + (size_t)gk * 384;
                uint32_t w0 = __ldg(wp);
                uint32_t w1 = __ldg(wp + 32);
                uint32_t w2 = __ldg(wp + 64);

                uint16_t su = __ldg(S128u_b + (size_t)gk * 32);
                float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu));
                float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8));

                __half2 glo = __float2half2_rn(0.0f);
                __half2 ghi = __float2half2_rn(0.0f);
                auto step_p = [&](auto p_tag) {
                    constexpr int P = decltype(p_tag)::value;
                    uint32_t c_lo, c_hi;
                    extract_12b_pair<P>(w0, w1, w2, c_lo, c_hi);
                    uint32_t u_lo = decode_e8_12b_lut(s_lut, c_lo);
                    uint32_t u_hi = decode_e8_12b_lut(s_lut, c_hi);
                    uint4 xv = __ldg(&X_row[gk * 16 + P * 4 + tg]);
                    __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                    __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo),       x0, glo);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 8),  x1, glo);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 16), x2, glo);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 24), x3, glo);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi),       x0, ghi);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 8),  x1, ghi);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 16), x2, ghi);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 24), x3, ghi);
                };
                step_p(std::integral_constant<int, 0>{});
                step_p(std::integral_constant<int, 1>{});
                step_p(std::integral_constant<int, 2>{});
                step_p(std::integral_constant<int, 3>{});
                float2 fl = __half22float2(glo), fh = __half22float2(ghi);
                acc_lo = fmaf(fl.x + fl.y, sw_lo, acc_lo);
                acc_hi = fmaf(fh.x + fh.y, sw_hi, acc_hi);
            }
        } else {
            const uint4 *W_base = static_cast<const uint4*>(desc.W[t]) + exp_nt_g * 128 + wsub * 32 + lane;
            for (int gk = kw_id; gk < num_g; gk += KW) {
                uint4 w4 = __ldg(W_base + (size_t)gk * 128);
                uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
                uint16_t su = __ldg(S128u_b + (size_t)gk * 32);
                float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(su & 0xFFu));
                float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(su >> 8));
                __half2 glo = __float2half2_rn(0.0f);
                __half2 ghi = __float2half2_rn(0.0f);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint32_t u_lo = decode_e8_16b_2kb(s_lut, ww[p] & 0xFFFFu);
                    uint32_t u_hi = decode_e8_16b_2kb(s_lut, ww[p] >> 16);
                    uint4 xv = __ldg(&X_row[gk * 16 + p * 4 + tg]);
                    __half2 x0 = u32_to_h2(xv.x), x1 = u32_to_h2(xv.y);
                    __half2 x2 = u32_to_h2(xv.z), x3 = u32_to_h2(xv.w);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo),       x0, glo);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 8),  x1, glo);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 16), x2, glo);
                    glo = __hfma2(e2m1x2_to_h2_hw(u_lo >> 24), x3, glo);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi),       x0, ghi);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 8),  x1, ghi);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 16), x2, ghi);
                    ghi = __hfma2(e2m1x2_to_h2_hw(u_hi >> 24), x3, ghi);
                }
                float2 fl = __half22float2(glo), fh = __half22float2(ghi);
                acc_lo = fmaf(fl.x + fl.y, sw_lo, acc_lo);
                acc_hi = fmaf(fh.x + fh.y, sw_hi, acc_hi);
            }
        }

        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 2, 4);
        acc_lo += __shfl_xor_sync(0xFFFFFFFFu, acc_lo, 1, 4);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 2, 4);
        acc_hi += __shfl_xor_sync(0xFFFFFFFFu, acc_hi, 1, 4);

        const float *alpha_e = desc.alpha[t] + (size_t)e_loc * N;
        __nv_bfloat16 *dst_row;
        float rw = 1.0f;
        if constexpr (!IS_W2) {
            dst_row = Y_out + bkt_gu_off[t] + (int64_t)loc_m * N;
        } else {
            int orig_slot = __ldg(&sorted_token_ids[grow]);
            rw = __ldg(&sorted_rw[grow]);
            dst_row = Y_out + (size_t)orig_slot * N;
        }

        if constexpr (KW == 1) {
            if (tg == 0) {
                int row_lo = nt * 64 + wsub * 16 + g;
                int row_hi = row_lo + 8;
                acc_lo *= __ldg(&alpha_e[row_lo]) * rw;
                acc_hi *= __ldg(&alpha_e[row_hi]) * rw;
                dst_row[row_lo] = __float2bfloat16(acc_lo);
                dst_row[row_hi] = __float2bfloat16(acc_hi);
            }
        } else {
            if (tg == 0) {
                s_red[kw_id][g]     = acc_lo;
                s_red[kw_id][g + 8] = acc_hi;
            }
            __syncthreads();
            if (tid < 16) {
                int row = nt * 64 + wsub * 16 + tid;
                float sum = 0.0f;
                #pragma unroll
                for (int w = 0; w < KW; ++w) sum += s_red[w][tid];
                dst_row[row] = __float2bfloat16(sum * __ldg(&alpha_e[row]) * rw);
            }
            if (work + gridDim.x < total_work) __syncthreads();
        }
    }
}

// 4D. Zero-Spill Persistent Stream-K `sm_120a` `W2A8` (`kind::mxf8f6f4`) Bucket Kernel (`BITS in {12, 16}`)
//     Handles ANY bucket `(W, S128, alpha, N, K)` with ZERO host syncs and ZERO padding waste!
template <int N_T, int M_T, int WARPS_N, int WARPS_M, int BITS>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, (WARPS_N * WARPS_M == 8) ? 2 : 4)
e8_het_moe_streamk_sm120_a8_kernel(
    const void     * __restrict__ W_ptr,
    const uint16_t * __restrict__ S128_ue,
    const float    * __restrict__ alpha_row,
    const uint4    * __restrict__ X_fp8_u4,          // base of X_sorted_fp8 (w13) or mid_fp8 (w2)
    const uint32_t * __restrict__ X_sf_u32,          // base of X_sorted_sf  (w13) or mid_sf  (w2)
    const int32_t  * __restrict__ tile_expert,
    const int32_t  * __restrict__ tile_row_start,
    const int32_t  * __restrict__ tile_row_count,
    const int32_t  * __restrict__ bkt_tile_off,      // [4]
    const int32_t  * __restrict__ bkt_num_tiles,     // [4]
    const int32_t  * __restrict__ bkt_row_start,     // [4]
    const int64_t  * __restrict__ bkt_in_off,        // [4] element offset for w2 (nullptr for w13)
    const int64_t  * __restrict__ bkt_sf_off,        // [4] uint32 offset for w2  (nullptr for w13)
    const int64_t  * __restrict__ bkt_out_off,       // [4] element offset for w13 (nullptr for w2)
    const int32_t  * __restrict__ sorted_token_ids,
    const float    * __restrict__ sorted_rw,         // routing weight in sorted order (nullptr for w13)
    __nv_bfloat16  * __restrict__ Y_bf16,
    float * __restrict__ sk_partials,
    int   * __restrict__ tile_counters,
    int bucket_id, int N, int K, int sorted_out, int enable_sk
) {
    constexpr int NUM_WARPS = WARPS_N * WARPS_M;
    constexpr int THREADS   = NUM_WARPS * 32;
    constexpr int WN        = N_T / WARPS_N;
    constexpr int WM        = M_T / WARPS_M;
    constexpr int RN        = WN / 16;
    constexpr int NB        = WM / 8;
    // Exact occupancy-certified STAGES: for 12b + M_T>=32 use STAGES=2 (24.8 KiB / 33.8 KiB < 48 KiB!)
    constexpr int STAGES    = (M_T == 64 || (BITS == 12 && M_T >= 32)) ? 2 : 3;
    constexpr int EPI_M_BLK = (M_T >= 32) ? ((BITS == 12 && M_T == 32) ? 16 : 32) : M_T;

    constexpr size_t X_BYTES        = STAGES * M_T * 8 * sizeof(uint4);
    constexpr size_t XSF_BYTES      = STAGES * M_T * sizeof(uint32_t);
    constexpr size_t EPI_STRIDE_U16 = N_T + 8;
    constexpr size_t EPI_BYTES      = EPI_M_BLK * EPI_STRIDE_U16 * sizeof(uint16_t);
    constexpr size_t MAIN_BYTES     = (X_BYTES + XSF_BYTES > EPI_BYTES) ? (X_BYTES + XSF_BYTES) : EPI_BYTES;

    __shared__ alignas(128) uint8_t smem_raw[MAIN_BYTES];
    __shared__ uint32_t s_lut[BITS == 12 ? 4096 : 528];
    __shared__ int32_t  s_out_ids[M_T];
    __shared__ float    s_rw[M_T];
    __shared__ int      s_is_last;

    int active_m = bkt_num_tiles[bucket_id];
    if (active_m <= 0) return;

    auto X_smem   = reinterpret_cast<uint4(*)[M_T][8]>(smem_raw);
    auto Xsf_smem = reinterpret_cast<uint32_t(*)[M_T]>(smem_raw + X_BYTES);
    auto EPI_u16  = reinterpret_cast<uint16_t(*)[EPI_STRIDE_U16]>(smem_raw);

    int tid = threadIdx.x;
    if constexpr (BITS == 12) {
        load_e8_12b_lut_smem<THREADS>(s_lut, tid);
    } else {
        for (int i = tid; i < 528; i += THREADS) s_lut[i] = E8_UNIFIED_TBL_CONST[i];
    }
    __syncthreads();

    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int tg   = lane & 3;
    int wn   = wid % WARPS_N;
    int wm   = wid / WARPS_N;

    int num_nt64 = N >> 6;
    int num_nt   = N / N_T;
    int num_g    = K >> 7;
    int k_u4     = K >> 4;
    int tile_off = bkt_tile_off[bucket_id];
    int row_base = bkt_row_start[bucket_id];

    const uint4    *X_bkt_u4 = X_fp8_u4 + (bkt_in_off  ? (bkt_in_off[bucket_id] >> 4) : 0);
    const uint32_t *X_bkt_sf = X_sf_u32 + (bkt_sf_off  ?  bkt_sf_off[bucket_id]       : 0);
    __nv_bfloat16  *Y_bkt    = Y_bf16   + (bkt_out_off ?  bkt_out_off[bucket_id]      : 0);

    StreamKIter iter;
    iter.init(active_m, num_nt, num_g, blockIdx.x, gridDim.x, enable_sk);
    if (iter.total_tiles <= 0) return;

    int ldm_sub_m = lane >> 4;
    int ldm_sub_k = (lane >> 3) & 1;
    int ldm_r7    = lane & 7;

    int t_idx, k_beg, k_end, t_local, p_first, p_last;
    bool is_split;
    while (iter.next(t_idx, k_beg, k_end, is_split, t_local, p_first, p_last)) {
        int bt_loc    = t_idx / num_nt;
        int nt        = t_idx % num_nt;
        int tile_glob = tile_off + bt_loc;
        int e_loc     = tile_expert[tile_glob];
        int row_glob  = tile_row_start[tile_glob];
        int row_count = tile_row_count[tile_glob];
        // w13 (`sorted_out==1`): X is indexed globally [0..M); w2 (`sorted_out==0`): X is indexed locally inside bucket!
        int x_row0    = sorted_out ? row_glob : (row_glob - row_base);
        int seg_k     = k_end - k_beg;

        auto issue_load_k128 = [&](int stg, int gk) {
            constexpr int TOT_U4 = M_T * 8;
            #pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += THREADS) {
                int r    = idx >> 3;
                int c    = idx & 7;
                int sw_c = c ^ (r & 7);
                bool valid = (r < row_count);
                const uint4 *src = valid ? (X_bkt_u4 + (size_t)(x_row0 + r) * k_u4 + (size_t)gk * 8 + c) : X_bkt_u4;
                cp_async_cg_16_z(&X_smem[stg][r][sw_c], src, valid ? 16 : 0);
            }
            #pragma unroll
            for (int r = tid; r < M_T; r += THREADS) {
                bool valid = (r < row_count);
                Xsf_smem[stg][r] = valid ? __ldg(&X_bkt_sf[(size_t)(x_row0 + r) * num_g + gk]) : 0x7F7F7F7Fu;
            }
        };

        int strip0 = nt * (N_T >> 4) + wn * RN;
        int nt64_i = strip0 >> 2;
        int wsub0  = strip0 & 3;
        size_t base_tile = ((size_t)e_loc * num_nt64 + nt64_i) * num_g;
        const uint16_t *S128_b = S128_ue + base_tile * 32 + wsub0 * 8 + g;

        float acc[RN][NB][4];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn)
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb)
                acc[rn][nb][0] = acc[rn][nb][1] = acc[rn][nb][2] = acc[rn][nb][3] = 0.0f;

        int preload = (seg_k < (STAGES - 1)) ? seg_k : (STAGES - 1);
        for (int p = 0; p < preload; ++p) {
            issue_load_k128(p, k_beg + p);
            cp_async_commit();
        }

        for (int ks = 0; ks < seg_k; ++ks) {
            int cur = ks % STAGES;
            int gk  = k_beg + ks;

            if constexpr (STAGES == 3) {
                if (ks + 1 < seg_k) cp_async_wait<1>();
                else cp_async_wait<0>();
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            if (ks + preload < seg_k) {
                issue_load_k128((ks + preload) % STAGES, k_beg + ks + preload);
                cp_async_commit();
            }

            const uint16_t *S128g = S128_b + (size_t)gk * 32;
            uint32_t sfb[NB];
            #pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                sfb[nb] = Xsf_smem[cur][wm * WM + nb * 8 + g];
            }

            if constexpr (BITS == 12) {
                const uint32_t *W_g = static_cast<const uint32_t*>(W_ptr) + (base_tile + gk) * 384 + wsub0 * 96 + lane;
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    const uint32_t *wp = W_g + rn * 96;
                    uint32_t w0 = __ldg(wp);
                    uint32_t w1 = __ldg(wp + 32);
                    uint32_t w2 = __ldg(wp + 64);

                    float t[NB][4];
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
                    }

                    auto run_p = [&](auto p_tag) {
                        constexpr int P = decltype(p_tag)::value;
                        uint32_t c_lo, c_hi;
                        extract_12b_pair<P>(w0, w1, w2, c_lo, c_hi);
                        uint32_t u_lo = decode_e8_12b_lut(s_lut, c_lo);
                        uint32_t u_hi = decode_e8_12b_lut(s_lut, c_hi);
                        uint32_t a0, a1, a2, a3;
                        e2m1x8_to_mxf8f6f4_pair(u_lo, a0, a2);
                        e2m1x8_to_mxf8f6f4_pair(u_hi, a1, a3);

                        if constexpr (NB == 1) {
                            int r_loc = wm * WM + ldm_r7;
                            int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                            uint32_t b0, b1;
                            ldmatrix_x2(b0, b1, &X_smem[cur][r_loc][c_loc]);
                            mma_sm120_mxf8f6f4_m16n8k32<P>(
                                t[0][0], t[0][1], t[0][2], t[0][3],
                                a0, a1, a2, a3, b0, b1,
                                t[0][0], t[0][1], t[0][2], t[0][3],
                                0x7F7F7F7Fu, sfb[0]);
                        } else {
                            #pragma unroll
                            for (int np = 0; np < NB; np += 2) {
                                int r_loc = wm * WM + (np + ldm_sub_m) * 8 + ldm_r7;
                                int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                                uint32_t b00, b10, b01, b11;
                                ldmatrix_x4(b00, b10, b01, b11, &X_smem[cur][r_loc][c_loc]);
                                mma_sm120_mxf8f6f4_m16n8k32<P>(
                                    t[np][0], t[np][1], t[np][2], t[np][3],
                                    a0, a1, a2, a3, b00, b10,
                                    t[np][0], t[np][1], t[np][2], t[np][3],
                                    0x7F7F7F7Fu, sfb[np]);
                                mma_sm120_mxf8f6f4_m16n8k32<P>(
                                    t[np + 1][0], t[np + 1][1], t[np + 1][2], t[np + 1][3],
                                    a0, a1, a2, a3, b01, b11,
                                    t[np + 1][0], t[np + 1][1], t[np + 1][2], t[np + 1][3],
                                    0x7F7F7F7Fu, sfb[np + 1]);
                            }
                        }
                    };
                    run_p(std::integral_constant<int, 0>{});
                    run_p(std::integral_constant<int, 1>{});
                    run_p(std::integral_constant<int, 2>{});
                    run_p(std::integral_constant<int, 3>{});

                    uint16_t s16 = __ldg(S128g + rn * 8);
                    float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(s16 & 0xFFu));
                    float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(s16 >> 8));
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        acc[rn][nb][0] = fmaf(t[nb][0], sw_lo, acc[rn][nb][0]);
                        acc[rn][nb][1] = fmaf(t[nb][1], sw_lo, acc[rn][nb][1]);
                        acc[rn][nb][2] = fmaf(t[nb][2], sw_hi, acc[rn][nb][2]);
                        acc[rn][nb][3] = fmaf(t[nb][3], sw_hi, acc[rn][nb][3]);
                    }
                }
            } else {
                const uint4 *W_g = static_cast<const uint4*>(W_ptr) + (base_tile + gk) * 128 + wsub0 * 32 + lane;
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) {
                    uint4 w4 = __ldg(W_g + rn * 32);
                    uint32_t ww[4] = {w4.x, w4.y, w4.z, w4.w};
                    float t[NB][4];
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        t[nb][0] = 0.0f; t[nb][1] = 0.0f; t[nb][2] = 0.0f; t[nb][3] = 0.0f;
                    }

                    auto run_p = [&](auto p_tag, uint32_t wword) {
                        constexpr int P = decltype(p_tag)::value;
                        uint32_t u_lo = decode_e8_16b_2kb(s_lut, wword & 0xFFFFu);
                        uint32_t u_hi = decode_e8_16b_2kb(s_lut, wword >> 16);
                        uint32_t a0, a1, a2, a3;
                        e2m1x8_to_mxf8f6f4_pair(u_lo, a0, a2);
                        e2m1x8_to_mxf8f6f4_pair(u_hi, a1, a3);

                        if constexpr (NB == 1) {
                            int r_loc = wm * WM + ldm_r7;
                            int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                            uint32_t b0, b1;
                            ldmatrix_x2(b0, b1, &X_smem[cur][r_loc][c_loc]);
                            mma_sm120_mxf8f6f4_m16n8k32<P>(
                                t[0][0], t[0][1], t[0][2], t[0][3],
                                a0, a1, a2, a3, b0, b1,
                                t[0][0], t[0][1], t[0][2], t[0][3],
                                0x7F7F7F7Fu, sfb[0]);
                        } else {
                            #pragma unroll
                            for (int np = 0; np < NB; np += 2) {
                                int r_loc = wm * WM + (np + ldm_sub_m) * 8 + ldm_r7;
                                int c_loc = (P * 2 + ldm_sub_k) ^ (r_loc & 7);
                                uint32_t b00, b10, b01, b11;
                                ldmatrix_x4(b00, b10, b01, b11, &X_smem[cur][r_loc][c_loc]);
                                mma_sm120_mxf8f6f4_m16n8k32<P>(
                                    t[np][0], t[np][1], t[np][2], t[np][3],
                                    a0, a1, a2, a3, b00, b10,
                                    t[np][0], t[np][1], t[np][2], t[np][3],
                                    0x7F7F7F7Fu, sfb[np]);
                                mma_sm120_mxf8f6f4_m16n8k32<P>(
                                    t[np + 1][0], t[np + 1][1], t[np + 1][2], t[np + 1][3],
                                    a0, a1, a2, a3, b01, b11,
                                    t[np + 1][0], t[np + 1][1], t[np + 1][2], t[np + 1][3],
                                    0x7F7F7F7Fu, sfb[np + 1]);
                            }
                        }
                    };
                    run_p(std::integral_constant<int, 0>{}, ww[0]);
                    run_p(std::integral_constant<int, 1>{}, ww[1]);
                    run_p(std::integral_constant<int, 2>{}, ww[2]);
                    run_p(std::integral_constant<int, 3>{}, ww[3]);

                    uint16_t s16 = __ldg(S128g + rn * 8);
                    float sw_lo = ue4m3_byte_to_float(static_cast<uint8_t>(s16 & 0xFFu));
                    float sw_hi = ue4m3_byte_to_float(static_cast<uint8_t>(s16 >> 8));
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        acc[rn][nb][0] = fmaf(t[nb][0], sw_lo, acc[rn][nb][0]);
                        acc[rn][nb][1] = fmaf(t[nb][1], sw_lo, acc[rn][nb][1]);
                        acc[rn][nb][2] = fmaf(t[nb][2], sw_hi, acc[rn][nb][2]);
                        acc[rn][nb][3] = fmaf(t[nb][3], sw_hi, acc[rn][nb][3]);
                    }
                }
            }
        }

        float ar_lo[RN], ar_hi[RN];
        #pragma unroll
        for (int rn = 0; rn < RN; ++rn) {
            int row_lo = nt * N_T + wn * WN + rn * 16 + g;
            ar_lo[rn] = __ldg(&alpha_row[(size_t)e_loc * N + row_lo]);
            ar_hi[rn] = __ldg(&alpha_row[(size_t)e_loc * N + row_lo + 8]);
        }
        __syncthreads();

        bool do_write_output = true;
        if (is_split) {
            int my_slot = 2 * iter.my_p + ((k_beg > 0) ? 0 : 1);
            constexpr size_t TILE_ELEMS = (size_t)N_T * M_T;
            float4 *dst_p4 = reinterpret_cast<float4*>(sk_partials + (size_t)my_slot * TILE_ELEMS);
            #pragma unroll
            for (int rn = 0; rn < RN; ++rn)
                #pragma unroll
                for (int nb = 0; nb < NB; ++nb)
                    dst_p4[(size_t)(rn * NB + nb) * THREADS + tid] = make_float4(
                        acc[rn][nb][0] * ar_lo[rn], acc[rn][nb][1] * ar_lo[rn],
                        acc[rn][nb][2] * ar_hi[rn], acc[rn][nb][3] * ar_hi[rn]);
            __syncthreads();
            if (tid == 0) {
                __threadfence();
                int num_peers = p_last - p_first + 1;
                int arrived = atomicAdd(&tile_counters[t_local], 1) + 1;
                s_is_last = (arrived == num_peers) ? 1 : 0;
                if (s_is_last) tile_counters[t_local] = 0;
            }
            __syncthreads();
            if (!s_is_last) {
                do_write_output = false;
            } else {
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn)
                    #pragma unroll
                    for (int nb = 0; nb < NB; ++nb)
                        acc[rn][nb][0] = acc[rn][nb][1] = acc[rn][nb][2] = acc[rn][nb][3] = 0.0f;
                for (int q = p_first; q <= p_last; ++q) {
                    int q_slot = 2 * q + ((q == p_first) ? 1 : 0);
                    const float4 *src_p4 = reinterpret_cast<const float4*>(sk_partials + (size_t)q_slot * TILE_ELEMS);
                    #pragma unroll
                    for (int rn = 0; rn < RN; ++rn)
                        #pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            float4 v = __ldcg(&src_p4[(size_t)(rn * NB + nb) * THREADS + tid]);
                            acc[rn][nb][0] += v.x; acc[rn][nb][1] += v.y;
                            acc[rn][nb][2] += v.z; acc[rn][nb][3] += v.w;
                        }
                }
                #pragma unroll
                for (int rn = 0; rn < RN; ++rn) { ar_lo[rn] = 1.0f; ar_hi[rn] = 1.0f; }
            }
        }

        if (do_write_output) {
            for (int r = tid; r < M_T; r += THREADS) {
                int out_r = -1;
                float rw  = 1.0f;
                if (r < row_count) {
                    if (sorted_out) {
                        out_r = (row_glob - row_base) + r;
                    } else {
                        out_r = sorted_token_ids[row_glob + r];
                        if (sorted_rw) rw = __ldg(&sorted_rw[row_glob + r]);
                    }
                }
                s_out_ids[r] = out_r;
                s_rw[r]      = rw;
            }
            __syncthreads();

            int n_base = nt * N_T;
            constexpr int VEC8_PER_ROW = N_T / 8;
            #pragma unroll
            for (int m_blk = 0; m_blk < M_T; m_blk += EPI_M_BLK) {
                if (wm * WM >= m_blk && wm * WM < m_blk + EPI_M_BLK) {
                    int m_off = wm * WM - m_blk;
                    #pragma unroll
                    for (int rn = 0; rn < RN; ++rn) {
                        int n_lo = wn * WN + rn * 16 + g;
                        int n_hi = n_lo + 8;
                        #pragma unroll
                        for (int nb = 0; nb < NB; ++nb) {
                            int t0 = m_off + nb * 8 + tg * 2;
                            int t1 = t0 + 1;
                            float rw0 = s_rw[m_blk + t0], rw1 = s_rw[m_blk + t1];
                            EPI_u16[t0][n_lo] = __bfloat16_as_ushort(__float2bfloat16(acc[rn][nb][0] * ar_lo[rn] * rw0));
                            EPI_u16[t1][n_lo] = __bfloat16_as_ushort(__float2bfloat16(acc[rn][nb][1] * ar_lo[rn] * rw1));
                            EPI_u16[t0][n_hi] = __bfloat16_as_ushort(__float2bfloat16(acc[rn][nb][2] * ar_hi[rn] * rw0));
                            EPI_u16[t1][n_hi] = __bfloat16_as_ushort(__float2bfloat16(acc[rn][nb][3] * ar_hi[rn] * rw1));
                        }
                    }
                }
                __syncthreads();
                constexpr int TOT_VEC = EPI_M_BLK * VEC8_PER_ROW;
                #pragma unroll
                for (int idx = tid; idx < TOT_VEC; idx += THREADS) {
                    int tr = idx / VEC8_PER_ROW;
                    int vc = idx % VEC8_PER_ROW;
                    int out_r = s_out_ids[m_blk + tr];
                    if (out_r >= 0) {
                        uint4 v8 = reinterpret_cast<const uint4*>(&EPI_u16[tr][vc * 8])[0];
                        reinterpret_cast<uint4*>(Y_bkt + (size_t)out_r * N + n_base)[vc] = v8;
                    }
                }
                __syncthreads();
            }
        }
    }
}

} // namespace e8het12b

// =============================================================================
// C ABI Exports
// =============================================================================
extern "C" {

void e8_12b_pack_u16_sm120(
    const void *codes_row, const void *s128_ue_in,
    void *W_12b_out, void *S128_ue_out,
    int E, int N, int K, cudaStream_t stream
) {
    dim3 grid(N >> 6, K >> 7, E);
    e8het12b::pack_e8_12b_u16_to_sm120_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint16_t*>(codes_row),
        static_cast<const uint8_t*>(s128_ue_in),
        static_cast<uint32_t*>(W_12b_out),
        static_cast<uint16_t*>(S128_ue_out),
        E, N, K);
}

void e8_12b_repack_schema2c_sm120(
    const void *W_2c_in, void *W_12b_out,
    int E, int n_dst_tiles64, int k_dst_g,
    int n_dst_off_tiles64, int n_dst_total_tiles64,
    int n_src_tiles16, int k_src_g,
    int n_off_tiles16, int k_off_g, cudaStream_t stream
) {
    dim3 grid(n_dst_tiles64, k_dst_g, E);
    e8het12b::repack_e8_12b_schema2c_to_sm120_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint32_t*>(W_2c_in),
        static_cast<uint32_t*>(W_12b_out),
        E, n_dst_tiles64, k_dst_g, n_dst_off_tiles64, n_dst_total_tiles64,
        n_src_tiles16, k_src_g, n_off_tiles16, k_off_g);
}

void e8_16b_pack_u16_sm120(
    const void *codes_row, void *W_16b_out,
    int E, int n_dst_tiles64, int k_dst_g,
    int n_dst_off_tiles64, int n_dst_total_tiles64,
    int N_src, int K_src, int n_off, int k_off, cudaStream_t stream
) {
    dim3 grid(n_dst_tiles64, k_dst_g, E);
    e8het12b::pack_e8_16b_u16_to_sm120_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint16_t*>(codes_row),
        static_cast<uint4*>(W_16b_out),
        E, n_dst_tiles64, k_dst_g, n_dst_off_tiles64, n_dst_total_tiles64,
        N_src, K_src, n_off, k_off);
}

void e8_pack_s128_ue_sm120(
    const void *s128_ue_in, void *S128_ue_out,
    int E, int n_dst_tiles64, int k_dst_g,
    int n_dst_off_tiles64, int n_dst_total_tiles64,
    int N_src, int k_src_g, int n_off, int k_off_g, cudaStream_t stream
) {
    dim3 grid(n_dst_tiles64, k_dst_g, E);
    e8het12b::pack_s128_ue_to_sm120_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(s128_ue_in),
        static_cast<uint16_t*>(S128_ue_out),
        E, n_dst_tiles64, k_dst_g, n_dst_off_tiles64, n_dst_total_tiles64,
        N_src, k_src_g, n_off, k_off_g);
}

void e8_12b_pack_u8_sm120(
    const void *codes_u8, const void *s128_ue_in,
    void *W_12b_out, void *S128_ue_out,
    int N, int K, cudaStream_t stream
) {
    dim3 grid(N >> 6, K >> 7, 1);
    e8het12b::pack_e8_12b_u8_to_sm120_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint8_t*>(codes_u8),
        static_cast<const uint8_t*>(s128_ue_in),
        static_cast<uint32_t*>(W_12b_out),
        static_cast<uint16_t*>(S128_ue_out),
        N, K);
}

void e8_12b_dequant_sm120_to_bf16(
    const void *W_12b, const void *S128_ue, const void *alpha_row,
    void *W_bf16_out, int E, int N, int K, cudaStream_t stream
) {
    dim3 grid(N >> 6, K >> 7, E);
    e8het12b::e8_12b_dequant_sm120_to_bf16_kernel<<<grid, 128, 0, stream>>>(
        static_cast<const uint32_t*>(W_12b),
        static_cast<const uint16_t*>(S128_ue),
        static_cast<const float*>(alpha_row),
        static_cast<__nv_bfloat16*>(W_bf16_out),
        E, N, K);
}

void e8_het_prepare_f16(
    const void *src, const void *rht_signs, void *dst,
    int M, int K, int apply_rht, cudaStream_t stream
) {
    size_t total_threads = (size_t)M * (K >> 7) * 16;
    if (total_threads == 0) return;
    int blocks = static_cast<int>((total_threads + 255) / 256);
    if (apply_rht) {
        e8het12b::e8_het_prepare_f16_kernel<true><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), static_cast<const float*>(rht_signs),
            static_cast<__half*>(dst), M, K);
    } else {
        e8het12b::e8_het_prepare_f16_kernel<false><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src), nullptr,
            static_cast<__half*>(dst), M, K);
    }
}

void e8_het_quant_mxfp8_dense(
    const void *X_bf16, const void *rht_signs, void *X_fp8, void *X_sf,
    int M, int K, int apply_rht, cudaStream_t stream
) {
    size_t total_threads = (size_t)M * (K >> 7) * 16;
    if (total_threads == 0) return;
    int blocks = static_cast<int>((total_threads + 255) / 256);
    if (apply_rht) {
        e8het12b::e8_het_quant_mxfp8_dense_kernel<true><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), static_cast<const float*>(rht_signs),
            static_cast<uint32_t*>(X_fp8), static_cast<uint32_t*>(X_sf), M, K);
    } else {
        e8het12b::e8_het_quant_mxfp8_dense_kernel<false><<<blocks, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), nullptr,
            static_cast<uint32_t*>(X_fp8), static_cast<uint32_t*>(X_sf), M, K);
    }
}

void e8_12b_dense_sm120_gemv(
    const void *W_12b, const void *S128_ue, const void *alpha_row,
    const void *X_f16, void *Y_bf16,
    int B, int N, int K, int num_ctas, int use_kw4, cudaStream_t stream
) {
    #define LAUNCH_12B_DGEMV(BM, KW) \
        e8het12b::e8_12b_dense_sm120_gemv_h2_kernel<BM, KW><<<num_ctas, 128, 0, stream>>>( \
            static_cast<const uint32_t*>(W_12b), static_cast<const uint16_t*>(S128_ue), \
            static_cast<const float*>(alpha_row), static_cast<const uint4*>(X_f16), \
            static_cast<__nv_bfloat16*>(Y_bf16), B, N, K)

    if (use_kw4) {
        if (B <= 1)      LAUNCH_12B_DGEMV(1, 4);
        else if (B <= 2) LAUNCH_12B_DGEMV(2, 4);
        else if (B <= 4) LAUNCH_12B_DGEMV(4, 4);
        else             LAUNCH_12B_DGEMV(8, 4);
    } else {
        if (B <= 1)      LAUNCH_12B_DGEMV(1, 1);
        else if (B <= 2) LAUNCH_12B_DGEMV(2, 1);
        else if (B <= 4) LAUNCH_12B_DGEMV(4, 1);
        else             LAUNCH_12B_DGEMV(8, 1);
    }
    #undef LAUNCH_12B_DGEMV
}

void e8_12b_dense_sm120_a8(
    const void *W_12b, const void *S_gs128, const void *alpha_row,
    const void *X_fp8, const void *X_sf, void *Y_bf16,
    void *sk_partials, void *tile_counters,
    int B, int N, int K, int b_tile, int split_k, cudaStream_t stream
) {
    int num_nt = N >> 6;
    int num_bt = (B + b_tile - 1) / b_tile;
    dim3 grid(num_nt, split_k, num_bt);

    #define LAUNCH_12B_DA8(BT) \
        e8het12b::e8_12b_dense_sm120_a8_kernel<BT><<<grid, 128, 0, stream>>>( \
            static_cast<const uint32_t*>(W_12b), static_cast<const uint16_t*>(S_gs128), \
            static_cast<const float*>(alpha_row), static_cast<const uint32_t*>(X_fp8), \
            static_cast<const uint32_t*>(X_sf), static_cast<__nv_bfloat16*>(Y_bf16), \
            static_cast<float*>(sk_partials), static_cast<int*>(tile_counters), B, N, K)

    if (b_tile <= 8)       LAUNCH_12B_DA8(8);
    else if (b_tile <= 16) LAUNCH_12B_DA8(16);
    else if (b_tile <= 32) LAUNCH_12B_DA8(32);
    else                   LAUNCH_12B_DA8(64);
    #undef LAUNCH_12B_DA8
}

// Helper to pack flat C arrays into `HetMoEDesc`
static e8het12b::HetMoEDesc make_het_desc(
    const void * const *W_arr, const void * const *S_arr,
    const void * const *A_arr, const void * const *R2_arr,
    const int *start_e, const int *end_e, const int *width, const int *bits, int n_buckets
) {
    e8het12b::HetMoEDesc d{};
    d.n_buckets = n_buckets;
    for (int i = 0; i < 4; ++i) {
        if (i < n_buckets) {
            d.W[i]       = W_arr ? W_arr[i] : nullptr;
            d.S128[i]    = S_arr ? static_cast<const uint16_t*>(S_arr[i]) : nullptr;
            d.alpha[i]   = A_arr ? static_cast<const float*>(A_arr[i]) : nullptr;
            d.rht2[i]    = R2_arr ? static_cast<const float*>(R2_arr[i]) : nullptr;
            d.start_e[i] = start_e[i];
            d.end_e[i]   = end_e[i];
            d.width[i]   = width[i];
            d.bits[i]    = bits[i];
        }
    }
    return d;
}

void e8_het_moe_align_buckets(
    const void *expert_ids, const void *routing_weights,
    void *sorted_token_ids, void *sorted_local_eid, void *sorted_in_row, void *sorted_rw,
    void *bkt_row_start, void *bkt_row_count,
    void *bkt_gu_off, void *bkt_mid_off, void *bkt_sf_off,
    void *bkt_work_w13_off, void *bkt_work_w2_off, void *work_totals,
    void *tile_expert, void *tile_row_start, void *tile_row_count,
    void *bkt_tile_off, void *bkt_num_tiles,
    const int *start_e, const int *end_e, const int *width, const int *bits, int n_buckets,
    int M, int top_k_div, int E, int D, int M_T, int kw_w13, int kw_w2, cudaStream_t stream
) {
    auto desc = make_het_desc(nullptr, nullptr, nullptr, nullptr, start_e, end_e, width, bits, n_buckets);
    e8het12b::e8_het_moe_align_buckets_kernel<<<1, 256, 0, stream>>>(
        static_cast<const int32_t*>(expert_ids),
        static_cast<const float*>(routing_weights),
        static_cast<int32_t*>(sorted_token_ids),
        static_cast<int32_t*>(sorted_local_eid),
        static_cast<int32_t*>(sorted_in_row),
        static_cast<float*>(sorted_rw),
        static_cast<int32_t*>(bkt_row_start),
        static_cast<int32_t*>(bkt_row_count),
        static_cast<int64_t*>(bkt_gu_off),
        static_cast<int64_t*>(bkt_mid_off),
        static_cast<int64_t*>(bkt_sf_off),
        static_cast<int32_t*>(bkt_work_w13_off),
        static_cast<int32_t*>(bkt_work_w2_off),
        static_cast<int32_t*>(work_totals),
        static_cast<int32_t*>(tile_expert),
        static_cast<int32_t*>(tile_row_start),
        static_cast<int32_t*>(tile_row_count),
        static_cast<int32_t*>(bkt_tile_off),
        static_cast<int32_t*>(bkt_num_tiles),
        desc, M, top_k_div, E, D, M_T, kw_w13, kw_w2);
}

void e8_het_moe_gather_quant_mxfp8(
    const void *X_bf16, const void *rht_signs, const void *sorted_in_row,
    void *X_out_fp8, void *X_out_sf,
    int M, int K, int apply_rht, cudaStream_t stream
) {
    if (M <= 0) return;
    if (apply_rht) {
        e8het12b::e8_het_moe_gather_quant_mxfp8_kernel<true><<<M, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), static_cast<const float*>(rht_signs),
            static_cast<const int32_t*>(sorted_in_row),
            static_cast<uint32_t*>(X_out_fp8), static_cast<uint32_t*>(X_out_sf), M, K);
    } else {
        e8het12b::e8_het_moe_gather_quant_mxfp8_kernel<false><<<M, 256, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(X_bf16), nullptr,
            static_cast<const int32_t*>(sorted_in_row),
            static_cast<uint32_t*>(X_out_fp8), static_cast<uint32_t*>(X_out_sf), M, K);
    }
}

void e8_het_swiglu_rht_sm120(
    const void *gu_buf,
    const void *bkt_row_start, const void *bkt_row_count,
    const void *bkt_gu_off, const void *bkt_mid_off, const void *bkt_sf_off,
    void *mid_f16_out, void *mid_fp8_out, void *mid_sf_out,
    const void * const *rht2_arr,
    const int *start_e, const int *end_e, const int *width, const int *bits, int n_buckets,
    int M, float clamp_lim, int out_mode, int apply_rht, cudaStream_t stream
) {
    if (M <= 0) return;
    auto desc = make_het_desc(nullptr, nullptr, nullptr, rht2_arr, start_e, end_e, width, bits, n_buckets);
    #define LAUNCH_SWIGLU(OM, RHT) \
        e8het12b::e8_het_swiglu_rht_sm120_kernel<OM, RHT><<<M, 256, 0, stream>>>( \
            static_cast<const __nv_bfloat16*>(gu_buf), \
            static_cast<const int32_t*>(bkt_row_start), static_cast<const int32_t*>(bkt_row_count), \
            static_cast<const int64_t*>(bkt_gu_off), static_cast<const int64_t*>(bkt_mid_off), \
            static_cast<const int64_t*>(bkt_sf_off), \
            static_cast<__half*>(mid_f16_out), static_cast<uint32_t*>(mid_fp8_out), \
            static_cast<uint32_t*>(mid_sf_out), desc, M, clamp_lim)

    if (out_mode == 0) {
        if (apply_rht) LAUNCH_SWIGLU(0, true);
        else           LAUNCH_SWIGLU(0, false);
    } else {
        if (apply_rht) LAUNCH_SWIGLU(1, true);
        else           LAUNCH_SWIGLU(1, false);
    }
    #undef LAUNCH_SWIGLU
}

void e8_het_moe_gemv_sm120(
    const void *X_f16,
    const void *sorted_token_ids, const void *sorted_local_eid,
    const void *sorted_in_row, const void *sorted_rw,
    const void *bkt_row_start, const void *bkt_row_count,
    const void *bkt_gu_off, const void *bkt_mid_off,
    const void *bkt_work_off, const void *work_totals,
    void *Y_out,
    const void * const *W_arr, const void * const *S_arr, const void * const *A_arr,
    const int *start_e, const int *end_e, const int *width, const int *bits, int n_buckets,
    int D, int target_bits, int is_w2, int kw, int num_ctas, cudaStream_t stream
) {
    if (num_ctas <= 0) return;
    auto desc = make_het_desc(W_arr, S_arr, A_arr, nullptr, start_e, end_e, width, bits, n_buckets);
    #define LAUNCH_HMG(B_W, W2F, KWF) \
        e8het12b::e8_het_moe_sm120_gemv_kernel<B_W, W2F, KWF><<<num_ctas, 128, 0, stream>>>( \
            static_cast<const uint4*>(X_f16), \
            static_cast<const int32_t*>(sorted_token_ids), static_cast<const int32_t*>(sorted_local_eid), \
            static_cast<const int32_t*>(sorted_in_row), static_cast<const float*>(sorted_rw), \
            static_cast<const int32_t*>(bkt_row_start), static_cast<const int32_t*>(bkt_row_count), \
            static_cast<const int64_t*>(bkt_gu_off), static_cast<const int64_t*>(bkt_mid_off), \
            static_cast<const int32_t*>(bkt_work_off), static_cast<const int32_t*>(work_totals), \
            static_cast<__nv_bfloat16*>(Y_out), desc, D)

    if (target_bits == 12) {
        if (!is_w2) { if (kw > 1) LAUNCH_HMG(12, false, 4); else LAUNCH_HMG(12, false, 1); }
        else        { if (kw > 1) LAUNCH_HMG(12, true,  4); else LAUNCH_HMG(12, true,  1); }
    } else {
        if (!is_w2) { if (kw > 1) LAUNCH_HMG(16, false, 4); else LAUNCH_HMG(16, false, 1); }
        else        { if (kw > 1) LAUNCH_HMG(16, true,  4); else LAUNCH_HMG(16, true,  1); }
    }
    #undef LAUNCH_HMG
}

void e8_het_moe_streamk_sm120_a8(
    const void *W_ptr, const void *S128_ue, const void *alpha_row,
    const void *X_fp8, const void *X_sf,
    const void *tile_expert, const void *tile_row_start, const void *tile_row_count,
    const void *bkt_tile_off, const void *bkt_num_tiles, const void *bkt_row_start,
    const void *bkt_in_off, const void *bkt_sf_off, const void *bkt_out_off,
    const void *sorted_token_ids, const void *sorted_rw,
    void *Y_bf16, void *sk_partials, void *tile_counters,
    int bucket_id, int N, int K, int M_T, int bits, int sorted_out, int num_ctas, int enable_sk,
    cudaStream_t stream
) {
    #define LAUNCH_HSK(NT, MT, WN, WM, B_W) \
        e8het12b::e8_het_moe_streamk_sm120_a8_kernel<NT, MT, WN, WM, B_W><<<num_ctas, (WN)*(WM)*32, 0, stream>>>( \
            W_ptr, static_cast<const uint16_t*>(S128_ue), static_cast<const float*>(alpha_row), \
            static_cast<const uint4*>(X_fp8), static_cast<const uint32_t*>(X_sf), \
            static_cast<const int32_t*>(tile_expert), static_cast<const int32_t*>(tile_row_start), \
            static_cast<const int32_t*>(tile_row_count), \
            static_cast<const int32_t*>(bkt_tile_off), static_cast<const int32_t*>(bkt_num_tiles), \
            static_cast<const int32_t*>(bkt_row_start), \
            static_cast<const int64_t*>(bkt_in_off), static_cast<const int64_t*>(bkt_sf_off), \
            static_cast<const int64_t*>(bkt_out_off), \
            static_cast<const int32_t*>(sorted_token_ids), static_cast<const float*>(sorted_rw), \
            static_cast<__nv_bfloat16*>(Y_bf16), static_cast<float*>(sk_partials), static_cast<int*>(tile_counters), \
            bucket_id, N, K, sorted_out, enable_sk)

    if (bits == 12) {
        if (M_T == 8)       LAUNCH_HSK(64,  8,  4, 1, 12);
        else if (M_T == 16) LAUNCH_HSK(64,  16, 4, 1, 12);
        else if (M_T == 32) LAUNCH_HSK(128, 32, 4, 2, 12);
        else                LAUNCH_HSK(128, 64, 4, 2, 12);
    } else {
        if (M_T == 8)       LAUNCH_HSK(64,  8,  4, 1, 16);
        else if (M_T == 16) LAUNCH_HSK(64,  16, 4, 1, 16);
        else if (M_T == 32) LAUNCH_HSK(128, 32, 4, 2, 16);
        else                LAUNCH_HSK(128, 64, 4, 2, 16);
    }
    #undef LAUNCH_HSK
}

void e8_het_moe_reduce_bf16(
    const void *Y_exp, void *Out, int B, int top_k, int D, cudaStream_t stream
) {
    size_t tot = (size_t)B * D;
    if (tot == 0) return;
    int blocks = static_cast<int>((tot + 255) / 256);
    e8het12b::e8_het_moe_reduce_bf16_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(Y_exp), static_cast<__nv_bfloat16*>(Out), B, top_k, D);
}

} // extern "C"
