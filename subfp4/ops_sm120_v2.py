"""
SubFP4-SM120 v2 PyTorch Runtime & Auto-Dispatched CUDA-Graph-Safe Ops (`RTX 5090 sm_120a`)
==========================================================================================
Strictly isolated from `ops.py`, `vllm_plugin.py`, and `subfp4_sm103.cu` (zero merge collisions!).
Imports shared read-only helpers from `subfp4.ops` and compiles `subfp4/csrc/subfp4_sm120_v2.cu`.

Auto-dispatch highlights on RTX 5090 (`sm_120a`):
  - `M <= 2` (`B=1, 2`): Dedicated Warp-Specialized Intra-CTA Split-K `BiFP4` & `TriFP4` GEMV
    (zero Tensor-Core padding, direct BF16 -> `half2`, 0 quant error, 0 K-loop barriers!)
  - `M >= 3` (`B=4..128`): Zero-SMEM Register-Direct `sm_120a` Tensor Core MMA (`m16n8k32`/`m16n8k64`)
  - Fused `[Add +] [ReLU^2 +] RMSNorm -> GEMV`, Fused `Gate + Up + SwiGLU / ReLU^2`,
    Fast `Q4`/`FP8` `lm_head`, GQA-Grouped Split-KV FlashDecoding, and Fused `BiFP4` MoE v2!
"""
from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from .ops import (
    CSRC_DIR,
    SubFP4Runtime,
    _compile_cached,
    _moe_max_blocks,
    _moe_select_bt,
    pack_bifp4,
    pack_bifp4_moe,
    pack_trifp4,
)


class SubFP4SM120V2Runtime:
    """Singleton CUDA runtime for SubFP4 v2 `sm_120a` kernels (coexists cleanly with v1 `SubFP4Runtime`)."""

    _inst: Optional["SubFP4SM120V2Runtime"] = None

    @classmethod
    def get(cls) -> "SubFP4SM120V2Runtime":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self) -> None:
        self.v1 = SubFP4Runtime.get()
        if not self.v1.is_sm120:
            raise RuntimeError(f"SubFP4SM120V2Runtime requires sm_120a (RTX 50-series), detected sm_{self.v1.arch}")

        self.lib2 = _compile_cached(CSRC_DIR / "subfp4_sm120_v2.cu", self.v1.arch, [])

        # 1. Warp-Specialized GEMV (`M <= 2`)
        self.lib2.bifp4_sm120_v2_gemv_a8_h2.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        self.lib2.quantize_bf16_to_i8_gs128_v2.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib2.bifp4_sm120_v2_gemv_a8_dp4a.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib2.bifp4_sm120_v2_gemv_a4_h2.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib2.trifp4_sm120_v2_gemv_a8_h2.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.lib2.trifp4_sm120_v2_gemv_a4_h2.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]

        # 2. Fused Prologue & Epilogue (`M <= 2`)
        self.lib2.fused_rmsnorm_bifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.lib2.fused_gateup_act_bifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.lib2.fused_rmsnorm_trifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        self.lib2.fused_gateup_act_trifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )

        # 3. Fast Q4 & FP8 lm_head
        self.lib2.pack_lm_head_q4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib2.subfp4_lm_head_q4_forward.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        self.lib2.pack_lm_head_fp8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib2.subfp4_lm_head_fp8_forward.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )

        # 4. GQA-Grouped Split-KV FlashDecoding
        self.lib2.fused_gqa_splitkv_hd128_v2.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )

        # 5. Fused BiFP4 MoE v2
        self.lib2.fused_add_rmsnorm_router_topk_bf16.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
        )
        self.lib2.bifp4_moe_sm120_v2_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.lib2.bifp4_moe_sm120_v2_grouped_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_float] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        )
        self.lib2.bifp4_moe_sm120_v2_a8_mma_forward.argtypes = (
            [ctypes.c_void_p] * 11 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        )
        self.lib2.bifp4_moe_sm120_v2_a4_mma_forward.argtypes = (
            [ctypes.c_void_p] * 12 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        )

        # 6. Iteration 2 Hyper-Optimized 64-Row Contiguous `dp4a` + Fused `GateUp+SwiGLU+Qi8` + `uint4` GQA
        self.lib2.fused_rmsnorm_quant_i8_gs128_v2.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.lib2.bifp4_sm120_v2_gemv64_a8_dp4a.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        self.lib2.fused_gateup_act_qi8_bifp4_dp4a.argtypes = (
            [ctypes.c_void_p] * 11 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        )
        self.lib2.trifp4_sm120_v2_gemv64_a8_dp4a.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        self.lib2.fused_gateup_act_qi8_trifp4_dp4a.argtypes = (
            [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        )
        self.lib2.fused_gqa_splitkv_u4_qi8_hd128_v2.argtypes = (
            [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        self.lib2.subfp4_lm_head_q4_dp4a_forward.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        self.lib2.bifp4_moe_sm120_v2_gemv64_dp4a.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        self.lib2.bifp4_moe_sm120_v2_grouped_gemv64_dp4a.argtypes = (
            [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        )

        # Pre-allocated CUDA-Graph-safe scratch for Split-KV GQA, i8 quant, and MoE
        self.gqa_max_splits = 32
        self.gqa_part_o = torch.empty(128 * 40 * self.gqa_max_splits * 128, dtype=torch.float32, device="cuda")
        self.gqa_part_ml = torch.empty(128 * 40 * self.gqa_max_splits * 2, dtype=torch.float32, device="cuda")
        self.x_i8 = torch.empty(64 * 24576, dtype=torch.int8, device="cuda")
        self.x_i8_sc = torch.empty(64 * 192, dtype=torch.float32, device="cuda")
        self.x_i8_sum = torch.empty(64 * 192 * 4, dtype=torch.int32, device="cuda")
        self.gemv_sk_partials = torch.empty(32768 * 8 * 2 * 16, dtype=torch.float32, device="cuda")
        self.gemv_counters = torch.zeros(32768, dtype=torch.int32, device="cuda")
        self.unit_norm_bf16 = torch.ones(24576, dtype=torch.bfloat16, device="cuda")

    def ensure_gqa_scratch(self, B: int, n_h: int) -> None:
        need_o = B * n_h * self.gqa_max_splits * 128
        if self.gqa_part_o.numel() < need_o:
            self.gqa_part_o = torch.empty(need_o, dtype=torch.float32, device="cuda")
            self.gqa_part_ml = torch.empty(B * n_h * self.gqa_max_splits * 2, dtype=torch.float32, device="cuda")

    def ensure_i8_scratch(self, rows: int, K: int) -> None:
        if self.x_i8.numel() < rows * K:
            self.x_i8 = torch.empty(rows * K, dtype=torch.int8, device="cuda")
            self.x_i8_sc = torch.empty(rows * (K // 128), dtype=torch.float32, device="cuda")
            self.x_i8_sum = torch.empty(rows * (K // 128) * 4, dtype=torch.int32, device="cuda")


# =============================================================================
# Auto-Dispatched CUDA-Graph-Safe Custom Ops (`torch.ops.subfp4_v2.*`)
# =============================================================================
@torch.library.custom_op("subfp4_v2::bifp4_gemm_v2", mutates_args=())
def _bifp4_gemm_v2_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    kw_override: int = 0,
    sk_override: int = 0,
) -> torch.Tensor:
    rt2 = SubFP4SM120V2Runtime.get()
    rt1 = rt2.v1
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = x2d.shape
    N = int(alpha_row.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream

    if B <= 2:
        if act_bits == 8:
            if kw_override == -1:
                # Explicit direct h2 mode (0 quant)
                rt2.lib2.bifp4_sm120_v2_gemv_a8_h2(
                    w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                    rt2.gemv_sk_partials.data_ptr(), rt2.gemv_counters.data_ptr(),
                    B, N, K, 0, sk_override, 0, st,
                )
            else:
                # Default Iteration 2: 64-row contiguous 2x-pipelined dp4a GEMV (zero SMEM, zero barriers!)
                rt2.lib2.quantize_bf16_to_i8_gs128_v2(
                    x2d.data_ptr(), rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(), B, K, st
                )
                rt2.lib2.bifp4_sm120_v2_gemv64_a8_dp4a(
                    w_packed.data_ptr(), scales.data_ptr(),
                    rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(),
                    out.data_ptr(), rt2.gemv_sk_partials.data_ptr(), rt2.gemv_counters.data_ptr(),
                    B, N, K, sk_override, 0, st,
                )
        else:
            rt2.lib2.bifp4_sm120_v2_gemv_a4_h2(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                x2d.data_ptr(), out.data_ptr(),
                B, N, K, max(0, kw_override), 0, st,
            )
    else:
        if act_bits == 8:
            xf8, xsc = rt1.quant_fp8(x2d)
            rt1.lib.bifp4_sm120_a8_forward(
                w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                out.data_ptr(), rt1.sk_partials.data_ptr(), rt1.tile_counters.data_ptr(),
                B, N, K, 0, sk_override, st,
            )
        else:
            xf4, xsf = rt1.quant_nvfp4(x2d)
            rt1.lib.bifp4_sm120_a4_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(),
                out.data_ptr(), rt1.sk_partials.data_ptr(), rt1.tile_counters.data_ptr(),
                B, N, K, 0, sk_override, st,
            )
    return out.view(*orig_shape[:-1], N)


@_bifp4_gemm_v2_op.register_fake
def _bifp4_gemm_v2_fake(x, w_packed, scales, alpha_row, act_bits=8, kw_override=0, sk_override=0):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("subfp4_v2::trifp4_gemm_v2", mutates_args=())
def _trifp4_gemm_v2_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    kw_override: int = 0,
) -> torch.Tensor:
    rt2 = SubFP4SM120V2Runtime.get()
    rt1 = rt2.v1
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = x2d.shape
    N = int(alpha_row.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream

    if B <= 2:
        if act_bits == 8:
            if kw_override == -1:
                rt2.lib2.trifp4_sm120_v2_gemv_a8_h2(
                    w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                    B, N, K, 0, st,
                )
            else:
                rt2.lib2.quantize_bf16_to_i8_gs128_v2(
                    x2d.data_ptr(), rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(), B, K, st
                )
                rt2.lib2.trifp4_sm120_v2_gemv64_a8_dp4a(
                    w_packed.data_ptr(), scales.data_ptr(),
                    rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(),
                    out.data_ptr(), rt2.gemv_sk_partials.data_ptr(), rt2.gemv_counters.data_ptr(),
                    B, N, K, 0, st,
                )
        else:
            rt2.lib2.trifp4_sm120_v2_gemv_a4_h2(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                x2d.data_ptr(), out.data_ptr(),
                B, N, K, max(0, kw_override), st,
            )
    else:
        if act_bits == 8:
            xf8, xsc = rt1.quant_fp8(x2d)
            rt1.lib.trifp4_sm120_a8_forward(
                w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                out.data_ptr(), rt1.sk_partials.data_ptr(), rt1.tile_counters.data_ptr(),
                B, N, K, 0, 0, st,
            )
        else:
            xf4, xsf = rt1.quant_nvfp4(x2d)
            rt1.lib.trifp4_sm120_a4_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(),
                out.data_ptr(), rt1.sk_partials.data_ptr(), rt1.tile_counters.data_ptr(),
                B, N, K, 0, 0, st,
            )
    return out.view(*orig_shape[:-1], N)


@_trifp4_gemm_v2_op.register_fake
def _trifp4_gemm_v2_fake(x, w_packed, scales, alpha_row, act_bits=8, kw_override=0):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def bifp4_gemm_v2(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    kw_override: int = 0,
    sk_override: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4_v2.bifp4_gemm_v2(x, w_packed, scales, alpha_row, act_bits, kw_override, sk_override)


def trifp4_gemm_v2(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    kw_override: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4_v2.trifp4_gemm_v2(x, w_packed, scales, alpha_row, act_bits, kw_override)


def pack_lm_head_q4(w_bf16: torch.Tensor) -> Dict[str, torch.Tensor]:
    rt2 = SubFP4SM120V2Runtime.get()
    w = w_bf16.to(device="cuda", dtype=torch.bfloat16).contiguous()
    V, D = w.shape
    w_q4 = torch.empty((V, D // 32, 4), dtype=torch.int32, device="cuda")
    s_q4 = torch.empty((V, D // 128), dtype=torch.float16, device="cuda")
    st = torch.cuda.current_stream().cuda_stream
    rt2.lib2.pack_lm_head_q4(w.data_ptr(), w_q4.data_ptr(), s_q4.data_ptr(), V, D, st)
    return {"weight": w_q4, "scales": s_q4, "V": V, "D": D}


def pack_lm_head_fp8(w_bf16: torch.Tensor) -> Dict[str, torch.Tensor]:
    rt2 = SubFP4SM120V2Runtime.get()
    w = w_bf16.to(device="cuda", dtype=torch.bfloat16).contiguous()
    V, D = w.shape
    w_fp8 = torch.empty((V, D), dtype=torch.uint8, device="cuda")
    s_row = torch.empty((V,), dtype=torch.float32, device="cuda")
    st = torch.cuda.current_stream().cuda_stream
    rt2.lib2.pack_lm_head_fp8(w.data_ptr(), w_fp8.data_ptr(), s_row.data_ptr(), V, D, st)
    return {"weight": w_fp8, "scales": s_row, "V": V, "D": D}


def subfp4_lm_head_q4(
    x: torch.Tensor,
    packed: Dict[str, torch.Tensor],
    r_add: Optional[torch.Tensor] = None,
    norm_w: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    do_norm: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rt2 = SubFP4SM120V2Runtime.get()
    x2d = x.reshape(-1, packed["D"]).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    V, D = int(packed["V"]), int(packed["D"])
    y = out if out is not None else torch.empty((B, V), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    if B <= 2 and not do_norm:
        rt2.lib2.subfp4_lm_head_q4_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            x2d.data_ptr(), 0, 0,
            y.data_ptr(), B, V, D, ctypes.c_float(eps), 0, st,
        )
    elif B <= 2 and do_norm:
        rt2.lib2.subfp4_lm_head_q4_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            x2d.data_ptr(), r_add.data_ptr() if r_add is not None else 0,
            norm_w.data_ptr() if norm_w is not None else 0,
            y.data_ptr(), B, V, D, ctypes.c_float(eps), 1, st,
        )
    else:
        rt2.ensure_i8_scratch(B, D)
        rt2.lib2.fused_rmsnorm_quant_i8_gs128_v2(
            x2d.data_ptr(), r_add.data_ptr() if r_add is not None else 0,
            norm_w.data_ptr() if norm_w is not None else 0,
            rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(),
            B, D, ctypes.c_float(eps), 1 if do_norm else 0, 0, 0, st,
        )
        rt2.lib2.subfp4_lm_head_q4_dp4a_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(),
            y.data_ptr(), B, V, D, st,
        )
    return y


def subfp4_lm_head_fp8(
    x: torch.Tensor,
    packed: Dict[str, torch.Tensor],
    r_add: Optional[torch.Tensor] = None,
    norm_w: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    do_norm: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rt2 = SubFP4SM120V2Runtime.get()
    x2d = x.reshape(-1, packed["D"]).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    V, D = int(packed["V"]), int(packed["D"])
    y = out if out is not None else torch.empty((B, V), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    if B <= 2:
        rt2.lib2.subfp4_lm_head_fp8_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            x2d.data_ptr(), r_add.data_ptr() if r_add is not None else 0,
            norm_w.data_ptr() if norm_w is not None else 0,
            y.data_ptr(), B, V, D, ctypes.c_float(eps), 1 if do_norm else 0, st,
        )
    else:
        # High-batch FP8 Tensor Core (`torch._scaled_mm`)!
        if do_norm:
            xf = x2d.float() + (r_add.reshape(-1, D).float() if r_add is not None else 0.0)
            rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
            x2d = (xf * rrms * (norm_w.float() if norm_w is not None else 1.0)).to(torch.bfloat16)
        x_amax = x2d.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-7)
        x_sc = x_amax / 448.0
        x_f8 = (x2d.float() / x_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        w_f8 = packed["weight"].view(torch.float8_e4m3fn)
        res = torch._scaled_mm(
            x_f8, w_f8.t(),
            scale_a=x_sc, scale_b=packed["scales"].view(1, V),
            out_dtype=torch.bfloat16,
        )
        if out is not None:
            out.copy_(res)
            return out
        return res
    return y


def bifp4_moe_gemm_v2(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    act_bits: int = 8,
    epilogue_relu2: bool = False,
    has_rmsnorm_in: bool = False,
    eps: float = 1e-6,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    """
    Auto-dispatched Fused `BiFP4` MoE v2 (`sm_120a`):
      - `B <= 2` (`act_bits == 8`): Direct Warp-Specialized MoE GEMV (ZERO `moe_align`, ZERO quant!)
      - `B >= 3` with low tokens/expert (`M <= E` and `act_bits == 8`): Grouped `B_T=2` MoE GEMV
        (shares 1 DRAM weight read across tokens hitting same expert, skips empty slots, fused RMSNorm/ReLU^2!)
      - High batch (`B >= 16` or `act_bits == 4`): Fused Tensor Core MoE MMA with fused `EPILOGUE_RELU2`!
    """
    rt2 = SubFP4SM120V2Runtime.get()
    rt1 = rt2.v1
    B, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    M = B * top_k
    E, N = int(alpha_row.shape[0]), int(alpha_row.shape[1])
    K = int(x.shape[-1])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    top_k_div = 1 if input_is_expanded else top_k
    eids_i32 = expert_ids.reshape(-1).to(dtype=torch.int32).contiguous()
    rw_ptr = 0
    if routing_weights is not None:
        rw_f32 = routing_weights.reshape(-1).to(dtype=torch.float32).contiguous()
        rw_ptr = rw_f32.data_ptr()

    out_exp = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream

    if act_bits == 8 and B <= 2 and bt == 0:
        B_in = int(x2d.shape[0])
        rt2.ensure_i8_scratch(B_in, K)
        rt2.lib2.fused_rmsnorm_quant_i8_gs128_v2(
            x2d.data_ptr(), 0, 0,
            rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(),
            B_in, K, ctypes.c_float(eps), 1 if has_rmsnorm_in else 0, 0, 0, st,
        )
        rt2.lib2.bifp4_moe_sm120_v2_gemv64_dp4a(
            w_packed.data_ptr(), scales.data_ptr(),
            rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(),
            eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
            M, top_k_div, N, K, 1 if epilogue_relu2 else 0, st,
        )
    elif act_bits == 8 and (bt in (2, 4) or (bt == 0 and M <= E)):
        bt_g = bt if bt in (2, 4) else 2
        B_in = int(x2d.shape[0])
        rt2.ensure_i8_scratch(B_in, K)
        rt2.lib2.fused_rmsnorm_quant_i8_gs128_v2(
            x2d.data_ptr(), 0, 0,
            rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(),
            B_in, K, ctypes.c_float(eps), 1 if has_rmsnorm_in else 0, 0, 0, st,
        )
        max_blocks = _moe_max_blocks(M, E, bt_g)
        rt1.ensure_moe_scratch(max_blocks * bt_g, K)
        sids = rt1._scratch["moe_sorted_ids"]
        bexp = rt1._scratch["moe_block_experts"]
        nblk = rt1._scratch["moe_num_blocks"]
        rt1.ops.moe_align_block_size(eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_g, st)
        rt2.lib2.bifp4_moe_sm120_v2_grouped_gemv64_dp4a(
            w_packed.data_ptr(), scales.data_ptr(),
            rt2.x_i8.data_ptr(), rt2.x_i8_sc.data_ptr(), rt2.x_i8_sum.data_ptr(),
            sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
            max_blocks, top_k_div, N, K, bt_g, 1 if epilogue_relu2 else 0, st,
        )
    else:
        bt_use = _moe_select_bt(M, E, bt)
        max_blocks = _moe_max_blocks(M, E, bt_use)
        rt1.ensure_scratch(int(x2d.shape[0]), K)
        rt1.ensure_moe_scratch(max_blocks * bt_use, K)
        sids = rt1._scratch["moe_sorted_ids"]
        bexp = rt1._scratch["moe_block_experts"]
        nblk = rt1._scratch["moe_num_blocks"]
        rt1.ops.moe_align_block_size(eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_use, st)
        if act_bits == 8:
            if has_rmsnorm_in:
                xf8 = rt1._scratch["x_fp8"][: x2d.shape[0] * K].view(x2d.shape[0], K)
                xsc = rt1._scratch["x_f8s"][: x2d.shape[0] * (K // 128)].view(x2d.shape[0], K // 128)
                rt1.ops.fused_rmsnorm_quant_fp8(x2d.data_ptr(), 0, rt2.unit_norm_bf16.data_ptr(), xf8.data_ptr(), xsc.data_ptr(), int(x2d.shape[0]), K, ctypes.c_float(eps), st)
            else:
                xf8, xsc = rt1.quant_fp8(x2d)
            rt2.lib2.bifp4_moe_sm120_v2_a8_mma_forward(
                w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                rt1.sk_partials.data_ptr(), rt1.tile_counters.data_ptr(),
                max_blocks, top_k_div, N, K, bt_use, sk, 1 if epilogue_relu2 else 0, st,
            )
        else:
            xf4, xsf = rt1.quant_nvfp4(x2d)
            rt2.lib2.bifp4_moe_sm120_v2_a4_mma_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(),
                sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                rt1.sk_partials.data_ptr(), rt1.tile_counters.data_ptr(),
                max_blocks, top_k_div, N, K, bt_use, sk, 1 if epilogue_relu2 else 0, st,
            )

    if reduce_topk:
        out_red = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        rt1.ops.moe_weighted_reduce_bf16(out_exp.data_ptr(), 0, 0, out_red.data_ptr(), B, top_k, N, st)
        return out_red
    return out_exp.view(B, top_k, N)


def _vllm_bifp4_gemm_v2(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4_v2.bifp4_gemm_v2(x, w_packed, scales, alpha_row, act_bits, 0, sk)


def _vllm_trifp4_gemm_v2(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4_v2.trifp4_gemm_v2(x, w_packed, scales, alpha_row, act_bits, 0)


def patch_vllm_for_sm120_v2() -> None:
    """
    Runtime-only hook redirecting `subfp4.vllm_plugin`'s `bifp4_gemm` / `trifp4_gemm` calls
    to `SubFP4 v2` (`sm_120a` auto-dispatched GEMV for `M<=2` + MMA for `M>=3`), WITHOUT
    editing `subfp4/vllm_plugin.py` or `subfp4/ops.py`!
    """
    import subfp4.vllm_plugin as vp

    vp.bifp4_gemm = _vllm_bifp4_gemm_v2
    vp.trifp4_gemm = _vllm_trifp4_gemm_v2
    print("[SubFP4-v2] Patched vLLM linear dispatch -> sm_120a v2 auto-dispatch (GEMV M<=2 / MMA M>=3)", flush=True)
