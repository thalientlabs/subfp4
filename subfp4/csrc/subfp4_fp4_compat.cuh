#pragma once
/*
 * SubFP4 Multi-Arch FP4 (E2M1) & FP8 (E4M3FN) Compatibility Header (`subfp4_fp4_compat.cuh`)
 * ===========================================================================================
 * Enables zero-spill compilation of E8-KV (`subfp4_e8_kv_sm120.cu`) and default W2A16
 * mixed-codec kernels (`subfp4_mixed_sm120.cu`, `subfp4_q8_nvfp4_sm120.cu`,
 * `subfp4_e8_scale4_sm120.cu`) across NVIDIA Ampere (`sm_80`/`sm_86`), Ada (`sm_89`),
 * Hopper (`sm_90`), and Blackwell (`sm_100`/`sm_103`/`sm_120`/`sm_121`):
 *   - Blackwell (`__CUDA_ARCH__ >= 1000`): native `<cuda_fp4.h>` hardware intrinsics.
 *   - Ada / Hopper / Blackwell (`__CUDA_ARCH__ >= 890`): native `<cuda_fp8.h>` hardware intrinsics.
 *   - Pre-Blackwell FP4 (`< sm_100`) & Ampere FP8 (`< sm_89`): bit-exact OCP E2M1 / E4M3FN
 *     `__constant__` LUTs (1 KB + 256 B) and branchless IEEE-754 RN-satfinite software shims
 *     (verified exhaustively by Z3 SMT theorem `E8KV_APC_T2_lut_compat_exactness`).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__has_include)
#  if __has_include(<cuda_fp8.h>)
#    include <cuda_fp8.h>
#    define SUBFP4_HAS_CUDA_FP8_HEADER 1
#  else
#    define SUBFP4_HAS_CUDA_FP8_HEADER 0
#  endif
#  if __has_include(<cuda_fp4.h>)
#    include <cuda_fp4.h>
#    define SUBFP4_HAS_CUDA_FP4_HEADER 1
#  else
#    define SUBFP4_HAS_CUDA_FP4_HEADER 0
#  endif
#else
#  include <cuda_fp8.h>
#  define SUBFP4_HAS_CUDA_FP8_HEADER 1
#  if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
#    include <cuda_fp4.h>
#    define SUBFP4_HAS_CUDA_FP4_HEADER 1
#  else
#    define SUBFP4_HAS_CUDA_FP4_HEADER 0
#  endif
#endif

namespace subfp4_compat {

// Exact 1,024-byte (1 KB) OCP E2M1x2 byte -> packed IEEE-754 FP16x2 (__half2) LUT.
// Low nibble `b & 0xF` -> low 16 bits (.x); high nibble `(b >> 4) & 0xF` -> high 16 bits (.y).
static __device__ __constant__ uint32_t SUBFP4_E2M1X2_TO_H2_LUT[256] = {
    0x00000000u, 0x00003800u, 0x00003C00u, 0x00003E00u, 0x00004000u, 0x00004200u, 0x00004400u, 0x00004600u,
    0x00008000u, 0x0000B800u, 0x0000BC00u, 0x0000BE00u, 0x0000C000u, 0x0000C200u, 0x0000C400u, 0x0000C600u,
    0x38000000u, 0x38003800u, 0x38003C00u, 0x38003E00u, 0x38004000u, 0x38004200u, 0x38004400u, 0x38004600u,
    0x38008000u, 0x3800B800u, 0x3800BC00u, 0x3800BE00u, 0x3800C000u, 0x3800C200u, 0x3800C400u, 0x3800C600u,
    0x3C000000u, 0x3C003800u, 0x3C003C00u, 0x3C003E00u, 0x3C004000u, 0x3C004200u, 0x3C004400u, 0x3C004600u,
    0x3C008000u, 0x3C00B800u, 0x3C00BC00u, 0x3C00BE00u, 0x3C00C000u, 0x3C00C200u, 0x3C00C400u, 0x3C00C600u,
    0x3E000000u, 0x3E003800u, 0x3E003C00u, 0x3E003E00u, 0x3E004000u, 0x3E004200u, 0x3E004400u, 0x3E004600u,
    0x3E008000u, 0x3E00B800u, 0x3E00BC00u, 0x3E00BE00u, 0x3E00C000u, 0x3E00C200u, 0x3E00C400u, 0x3E00C600u,
    0x40000000u, 0x40003800u, 0x40003C00u, 0x40003E00u, 0x40004000u, 0x40004200u, 0x40004400u, 0x40004600u,
    0x40008000u, 0x4000B800u, 0x4000BC00u, 0x4000BE00u, 0x4000C000u, 0x4000C200u, 0x4000C400u, 0x4000C600u,
    0x42000000u, 0x42003800u, 0x42003C00u, 0x42003E00u, 0x42004000u, 0x42004200u, 0x42004400u, 0x42004600u,
    0x42008000u, 0x4200B800u, 0x4200BC00u, 0x4200BE00u, 0x4200C000u, 0x4200C200u, 0x4200C400u, 0x4200C600u,
    0x44000000u, 0x44003800u, 0x44003C00u, 0x44003E00u, 0x44004000u, 0x44004200u, 0x44004400u, 0x44004600u,
    0x44008000u, 0x4400B800u, 0x4400BC00u, 0x4400BE00u, 0x4400C000u, 0x4400C200u, 0x4400C400u, 0x4400C600u,
    0x46000000u, 0x46003800u, 0x46003C00u, 0x46003E00u, 0x46004000u, 0x46004200u, 0x46004400u, 0x46004600u,
    0x46008000u, 0x4600B800u, 0x4600BC00u, 0x4600BE00u, 0x4600C000u, 0x4600C200u, 0x4600C400u, 0x4600C600u,
    0x80000000u, 0x80003800u, 0x80003C00u, 0x80003E00u, 0x80004000u, 0x80004200u, 0x80004400u, 0x80004600u,
    0x80008000u, 0x8000B800u, 0x8000BC00u, 0x8000BE00u, 0x8000C000u, 0x8000C200u, 0x8000C400u, 0x8000C600u,
    0xB8000000u, 0xB8003800u, 0xB8003C00u, 0xB8003E00u, 0xB8004000u, 0xB8004200u, 0xB8004400u, 0xB8004600u,
    0xB8008000u, 0xB800B800u, 0xB800BC00u, 0xB800BE00u, 0xB800C000u, 0xB800C200u, 0xB800C400u, 0xB800C600u,
    0xBC000000u, 0xBC003800u, 0xBC003C00u, 0xBC003E00u, 0xBC004000u, 0xBC004200u, 0xBC004400u, 0xBC004600u,
    0xBC008000u, 0xBC00B800u, 0xBC00BC00u, 0xBC00BE00u, 0xBC00C000u, 0xBC00C200u, 0xBC00C400u, 0xBC00C600u,
    0xBE000000u, 0xBE003800u, 0xBE003C00u, 0xBE003E00u, 0xBE004000u, 0xBE004200u, 0xBE004400u, 0xBE004600u,
    0xBE008000u, 0xBE00B800u, 0xBE00BC00u, 0xBE00BE00u, 0xBE00C000u, 0xBE00C200u, 0xBE00C400u, 0xBE00C600u,
    0xC0000000u, 0xC0003800u, 0xC0003C00u, 0xC0003E00u, 0xC0004000u, 0xC0004200u, 0xC0004400u, 0xC0004600u,
    0xC0008000u, 0xC000B800u, 0xC000BC00u, 0xC000BE00u, 0xC000C000u, 0xC000C200u, 0xC000C400u, 0xC000C600u,
    0xC2000000u, 0xC2003800u, 0xC2003C00u, 0xC2003E00u, 0xC2004000u, 0xC2004200u, 0xC2004400u, 0xC2004600u,
    0xC2008000u, 0xC200B800u, 0xC200BC00u, 0xC200BE00u, 0xC200C000u, 0xC200C200u, 0xC200C400u, 0xC200C600u,
    0xC4000000u, 0xC4003800u, 0xC4003C00u, 0xC4003E00u, 0xC4004000u, 0xC4004200u, 0xC4004400u, 0xC4004600u,
    0xC4008000u, 0xC400B800u, 0xC400BC00u, 0xC400BE00u, 0xC400C000u, 0xC400C200u, 0xC400C400u, 0xC400C600u,
    0xC6000000u, 0xC6003800u, 0xC6003C00u, 0xC6003E00u, 0xC6004000u, 0xC6004200u, 0xC6004400u, 0xC6004600u,
    0xC6008000u, 0xC600B800u, 0xC600BC00u, 0xC600BE00u, 0xC600C000u, 0xC600C200u, 0xC600C400u, 0xC600C600u
};

// Exact 256-byte unsigned OCP FP8 E4M3FN magnitude (`u in 0..127`) -> IEEE-754 FP16 raw bits LUT.
// For any signed E4M3FN byte `b`, FP16 bits = `SUBFP4_UE4M3_TO_F16_LUT[b & 0x7Fu] | ((b & 0x80u) << 8)`.
static __device__ __constant__ uint16_t SUBFP4_UE4M3_TO_F16_LUT[128] = {
    0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u,
    0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
    0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u,
    0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
    0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u,
    0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
    0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u,
    0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
    0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u,
    0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
    0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u,
    0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
    0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u,
    0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
    0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u,
    0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u
};

// Unpack packed 2xE2M1 byte -> __half2 (native Blackwell intrinsic on sm_100+, 1 KB LUT on < sm_100).
__device__ __forceinline__ __half2 e2m1x2_to_half2(uint32_t byte8) {
#if SUBFP4_HAS_CUDA_FP4_HEADER && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(
        static_cast<__nv_fp4x2_storage_t>(byte8 & 0xFFu), __NV_E2M1);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
#else
    uint32_t bits = SUBFP4_E2M1X2_TO_H2_LUT[byte8 & 0xFFu];
    __half2 h;
    memcpy(&h, &bits, 4);
    return h;
#endif
}

// Branchless bit-exact IEEE-754 RN-satfinite FP32 -> single OCP E2M1 nibble (0..15).
__device__ __forceinline__ uint32_t float_to_e2m1_rn_sw(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 28) & 0x8u;
    float ax = fabsf(x);
    uint32_t mag = 0u;
    mag += (ax >  0.25f) ? 1u : 0u;
    mag += (ax >= 0.75f) ? 1u : 0u;
    mag += (ax >  1.25f) ? 1u : 0u;
    mag += (ax >= 1.75f) ? 1u : 0u;
    mag += (ax >  2.50f) ? 1u : 0u;
    mag += (ax >= 3.50f) ? 1u : 0u;
    mag += (ax >  5.00f) ? 1u : 0u;
    return sign | mag;
}

// Convert pair of FP32 values -> packed 2xE2M1 byte (low nibble = a, high nibble = b).
__device__ __forceinline__ uint8_t float2_to_e2m1x2(float a, float b) {
#if SUBFP4_HAS_CUDA_FP4_HEADER && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return static_cast<uint8_t>(
        __nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
#else
    return static_cast<uint8_t>(float_to_e2m1_rn_sw(a) | (float_to_e2m1_rn_sw(b) << 4));
#endif
}

// Unpack packed 2xE4M3FN uint16 -> __half2 (native Ada+ on sm_89+, 256 B LUT on Ampere sm_80/86).
__device__ __forceinline__ __half2 e4m3x2_to_half2(uint32_t u16) {
#if SUBFP4_HAS_CUDA_FP8_HEADER && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(u16 & 0xFFFFu), __NV_E4M3);
    __half2 h;
    memcpy(&h, &hr, 4);
    return h;
#else
    uint32_t b0 = u16 & 0xFFu;
    uint32_t b1 = (u16 >> 8) & 0xFFu;
    uint32_t lo = static_cast<uint32_t>(SUBFP4_UE4M3_TO_F16_LUT[b0 & 0x7Fu]) | ((b0 & 0x80u) << 8);
    uint32_t hi = static_cast<uint32_t>(SUBFP4_UE4M3_TO_F16_LUT[b1 & 0x7Fu]) | ((b1 & 0x80u) << 8);
    uint32_t packed = lo | (hi << 16);
    __half2 h;
    memcpy(&h, &packed, 4);
    return h;
#endif
}

// Unpack unsigned 7-bit UE4M3 (masking off bit 7) -> __half.
__device__ __forceinline__ __half ue4m3_to_half(uint8_t b) {
    uint8_t u7 = b & 0x7Fu;
#if SUBFP4_HAS_CUDA_FP8_HEADER && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u7), __NV_E4M3);
    return __half(hr);
#else
    uint16_t bits = SUBFP4_UE4M3_TO_F16_LUT[u7];
    __half h;
    memcpy(&h, &bits, 2);
    return h;
#endif
}

// Unpack unsigned 7-bit UE4M3 (masking off bit 7) -> float.
__device__ __forceinline__ float ue4m3_to_float(uint8_t b) {
    return __half2float(ue4m3_to_half(b));
}

// Bit-exact IEEE-754 RN-satfinite FP32 -> OCP FP8 E4M3FN software fallback (for Ampere sm_80/86).
__device__ __forceinline__ uint8_t float_to_e4m3_satfinite_sw(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t sign = (u >> 24) & 0x80u;
    uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint8_t>(sign | 0x7Fu);
    }
    if (abs_u >= 0x43E00000u) {
        return static_cast<uint8_t>(sign | 0x7Eu);
    }
    if (abs_u >= 0x3C800000u) {
        uint32_t res = ((abs_u - (120u << 23)) + 0x7FFFFu + ((abs_u >> 20) & 1u)) >> 20;
        return static_cast<uint8_t>(sign | res);
    }
    uint32_t q = static_cast<uint32_t>(__float2int_rn(__uint_as_float(abs_u) * 512.0f));
    return static_cast<uint8_t>(sign | q);
}

// Convert FP32 -> OCP FP8 E4M3FN (SATFINITE).
__device__ __forceinline__ uint8_t float_to_e4m3_satfinite(float x) {
#if SUBFP4_HAS_CUDA_FP8_HEADER && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
#else
    return float_to_e4m3_satfinite_sw(x);
#endif
}

// Convert pair of FP32 values -> packed 2xE4M3FN uint16 (low byte = a, high byte = b).
__device__ __forceinline__ uint16_t float2_to_e4m3x2_satfinite(float a, float b) {
#if SUBFP4_HAS_CUDA_FP8_HEADER && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    return static_cast<uint16_t>(
        __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3));
#else
    uint32_t lo = static_cast<uint32_t>(float_to_e4m3_satfinite_sw(a));
    uint32_t hi = static_cast<uint32_t>(float_to_e4m3_satfinite_sw(b));
    return static_cast<uint16_t>(lo | (hi << 8));
#endif
}

}  // namespace subfp4_compat
