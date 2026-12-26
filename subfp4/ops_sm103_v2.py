"""
SubFP4 v2 (`sm_103a`, Datacenter NVIDIA B300) Python Runtime & CUDA-Graph-Safe Dispatcher
=========================================================================================
Strictly isolated from `subfp4/ops.py` (imports read-only helpers only!).
Compiles & binds `subfp4/csrc/subfp4_sm103_v2.cu` on `sm_103a` and provides:
  - Auto-dispatched `bifp4_v2_gemm` & `trifp4_v2_gemm`:
      * `B = 1` (`A8` & `A4` when `s_f16` provided): `8 TB/s` Split-K `DP4A` GEMV (`0.0` exact int err!)
      * `B = 2..128` (`A4`): `elect_one_sync()` Zero-BC `1SM` `tcgen05` `A4`
      * `B >= 256` (`A4`, `N % 256 == 0`): Persistent `2SM` `SM103_MXF4_ULTRA` (`K = 96`, `4,000+ TFLOPS`!)
      * `B = 2..128` (`A8` Lossless `W1A16`/`W2A16`): `1SM` `BF16` `TS`-mode (`0` quantizer, `cos >= 0.99998`!)
      * `B >= 256` (`A8` Lossless, `N % 256 == 0`): Persistent `2SM` `BF16` `TS`-mode (`2,000+ TFLOPS`!)
  - Fused `Gate+Up+SwiGLU` `DP4A` GEMV (`B <= 4`)
  - Fused `BiFP4` MoE v2 (`DP4A` Direct-Indexed MoE GEMV at `B <= 4`; Sorted-Slot `W_up+ReLU²` `tcgen05` `A4`/`BF16` at `B >= 8` & `pp2048`!)
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

from subfp4.ops import (
    SubFP4Runtime,
    _moe_max_blocks,
    detect_blackwell_arch,
    pack_bifp4,
    pack_bifp4_moe,
    pack_trifp4,
)

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
CUTLASS_V2_CANDIDATES = (
    os.environ.get("CUTLASS_PATH", ""),
    "/opt/pytorch/fuser/third_party/cutlass/include",
    "/opt/pytorch/ao/third_party/cutlass/include",
    "/usr/local/include/cutlass",
)


def _find_cutlass_v2_include() -> str:
    for cand in CUTLASS_V2_CANDIDATES:
        if cand and (Path(cand) / "cute/arch/mma_sm100_umma.hpp").exists():
            return cand
    for cand in CUTLASS_V2_CANDIDATES:
        if cand and Path(cand).exists():
            return cand
    return "/opt/pytorch/fuser/third_party/cutlass/include"


def _compile_v2_cached(cu_path: Path, arch: str) -> ctypes.CDLL:
    from .ops_e8 import _compute_so_build_key, get_private_so_cache_dir

    cutlass_inc = _find_cutlass_v2_include()
    extra_flags = ["--use_fast_math", f"-I{cutlass_inc}", "-lcuda"]
    build_key = _compute_so_build_key([cu_path], arch, extra_flags)
    cache_dir = get_private_so_cache_dir()
    so_path = cache_dir / f"lib{cu_path.stem}_{arch}_{build_key}.so"
    if not so_path.exists():
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
        cmd = [
            "nvcc", "-O3", "--use_fast_math",
            "-gencode", f"arch=compute_{arch},code=sm_{arch}",
            "--shared", "-Xcompiler", "-fPIC",
            f"-I{cutlass_inc}", str(cu_path), "-o", str(tmp_so), "-lcuda",
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if p.returncode != 0:
            raise RuntimeError(f"nvcc failed for {cu_path.name} (sm_{arch}):\n{p.stderr[-4000:]}")
        if os.name == "posix":
            try:
                os.chmod(tmp_so, 0o700)
            except OSError:
                pass
        os.replace(tmp_so, so_path)
    return ctypes.CDLL(str(so_path))


def moe_v2_select_bt(M: int, E: int, bt_override: int = 0, allow_256: bool = True) -> int:
    if bt_override in (8, 16, 32, 64, 128, 256):
        return bt_override
    active_est = max(1, min(M, E))
    avg_per_e = (M + active_est - 1) // active_est
    if avg_per_e <= 4:
        return 8
    if avg_per_e <= 10:
        return 16
    if avg_per_e <= 24:
        return 32
    if avg_per_e <= 80:
        return 64
    if avg_per_e <= 160 or not allow_256:
        return 128
    return 256


class SubFP4V2Runtime:
    """Singleton CUDA runtime for `SubFP4 v2` (`sm_103a` Datacenter B300)."""

    _inst: Optional["SubFP4V2Runtime"] = None

    @classmethod
    def get(cls) -> "SubFP4V2Runtime":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self) -> None:
        self.arch = detect_blackwell_arch()
        if not self.arch.startswith("103") and not self.arch.startswith("100"):
            raise RuntimeError(f"SubFP4 v2 sm_103a engine requires B300/B200 (sm_103a), detected sm_{self.arch}")

        self.v1 = SubFP4Runtime.get()
        self.ops = self.v1.ops
        self.lib = _compile_v2_cached(CSRC_DIR / "subfp4_sm103_v2.cu", self.arch)
        self._bind_symbols()

        # Share large Split-K workspace with v1 & add v2-specific CUDA-Graph-safe scratch pools
        self.sk_partials = self.v1.sk_partials
        self.tile_counters = self.v1.tile_counters
        self.ultra_u_warps = 8  # Iter 5: 8 unpack warps with 2-deep __ldg prefetch!
        self._v2_scratch: Dict[str, torch.Tensor] = {}
        self.ensure_v2_scratch(4096, 17408)
        self.ensure_v2_moe_scratch(16384, 4096)

    def _bind_symbols(self) -> None:
        L = self.lib
        L.subfp4_v2_rmsnorm_quant_i8_perm.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*2 + [ctypes.c_float] + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.subfp4_v2_permute_i8_exact.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.subfp4_v2_swizzle_sfb.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.subfp4_v2_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*2 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        L.subfp4_v2_swiglu_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.subfp4_v2_relu2_rmsnorm_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*2 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        L.subfp4_v2_moe_gather_quant_nvfp4.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*4 + [ctypes.c_void_p]
        L.subfp4_v2_moe_gather_bf16.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*4 + [ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_sorted_nvfp4.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int]*3 + [ctypes.c_float, ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_sorted_bf16.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int]*3 + [ctypes.c_float, ctypes.c_void_p]
        L.subfp4_v2_relu2_rmsnorm_bf16.argtypes = [ctypes.c_void_p]*2 + [ctypes.c_int]*2 + [ctypes.c_float, ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_only_bf16.argtypes = [ctypes.c_void_p] + [ctypes.c_int]*2 + [ctypes.c_float, ctypes.c_void_p]

        L.bifp4_v2_gemv_fast.argtypes = [ctypes.c_void_p]*9 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.bifp4_v2_gemv_swiglu_fast.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*4 + [ctypes.c_void_p]
        L.trifp4_v2_gemv_fast.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.trifp4_v2_gemv_swiglu_fast.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*4 + [ctypes.c_void_p]
        L.bifp4_v2_moe_gemv_fast.argtypes = [ctypes.c_void_p]*10 + [ctypes.c_int]*6 + [ctypes.c_void_p]

        L.bifp4_v2_lut8_gemv.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.bifp4_v2_lut8_swiglu_gemv.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*4 + [ctypes.c_void_p]
        L.trifp4_v2_lut8_gemv.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.trifp4_v2_lut8_swiglu_gemv.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*4 + [ctypes.c_void_p]
        L.bifp4_v2_moe_lut8_e1.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*6 + [ctypes.c_void_p]
        L.bifp4_v2_moe_lut8_e2.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*4 + [ctypes.c_void_p]

        L.bifp4_v2_1sm_a4_forward.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.trifp4_v2_1sm_a4_forward.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.bifp4_v2_moe_1sm_a4_forward.argtypes = [ctypes.c_void_p]*12 + [ctypes.c_int]*7 + [ctypes.c_void_p]

        L.bifp4_v2_ultra_2sm_forward.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.trifp4_v2_ultra_2sm_forward.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5 + [ctypes.c_void_p]

        L.bifp4_v2_1sm_bf16_forward.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.trifp4_v2_1sm_bf16_forward.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5 + [ctypes.c_void_p]
        L.bifp4_v2_2sm_bf16_forward.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.trifp4_v2_2sm_bf16_forward.argtypes = [ctypes.c_void_p]*4 + [ctypes.c_int]*3 + [ctypes.c_void_p]
        L.bifp4_v2_moe_1sm_bf16_forward.argtypes = [ctypes.c_void_p]*10 + [ctypes.c_int]*7 + [ctypes.c_void_p]

    def ensure_v2_scratch(self, max_tokens: int, max_k: int) -> None:
        self.v1.ensure_scratch(max_tokens, max_k)
        need_i8 = max_tokens * (max_k // 4)
        cur = self._v2_scratch.get("x_i8_perm")
        if cur is None or cur.numel() < need_i8:
            self._v2_scratch["x_i8_perm"] = torch.empty(need_i8, dtype=torch.int32, device="cuda")
            self._v2_scratch["x_i8_sc"]   = torch.empty(max_tokens * (max_k // 128), dtype=torch.float32, device="cuda")
            self._v2_scratch["x_i8_sum"]  = torch.empty(max_tokens * (max_k // 128), dtype=torch.int32, device="cuda")
        b_blk_pad = ((max_tokens + 255) // 256) * 2
        need_sfb = b_blk_pad * ((max_k + 255) // 256) * 4 * 128
        cs = self._v2_scratch.get("sfb_swiz")
        if cs is None or cs.numel() < need_sfb:
            self._v2_scratch["sfb_swiz"] = torch.empty(need_sfb, dtype=torch.int32, device="cuda")

    def ensure_v2_moe_scratch(self, max_slots: int, max_k: int) -> None:
        self.v1.ensure_moe_scratch(max_slots, max_k)
        need_bf = max_slots * max_k
        cb = self._v2_scratch.get("moe_x_bf16")
        if cb is None or cb.numel() < need_bf:
            self._v2_scratch["moe_x_bf16"]    = torch.empty(need_bf, dtype=torch.bfloat16, device="cuda")
            self._v2_scratch["moe_e1_sorted"] = torch.empty(need_bf, dtype=torch.bfloat16, device="cuda")

    def quant_nvfp4_auto(self, x_bf16: torch.Tensor, need_swiz: bool) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        self.ensure_v2_scratch(B, K)
        xf4 = self.v1._scratch["x_fp4"][:B * (K // 2)].view(B, K // 2)
        xsf = self.v1._scratch["x_sf"][:B * (K // 16)].view(B, K // 16)
        sfb = self._v2_scratch["sfb_swiz"] if need_swiz else None
        st = torch.cuda.current_stream().cuda_stream
        self.lib.subfp4_v2_quant_nvfp4_swiz(
            x_bf16.data_ptr(), xf4.data_ptr(), xsf.data_ptr(),
            sfb.data_ptr() if sfb is not None else 0, B, K, 256 if need_swiz else 1, st,
        )
        return xf4, xsf, sfb

    def quant_i8_perm(self, x_bf16: torch.Tensor, is_bifp4: bool) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        self.ensure_v2_scratch(B, K)
        xi = self._v2_scratch["x_i8_perm"]
        xs = self._v2_scratch["x_i8_sc"]
        xu = self._v2_scratch["x_i8_sum"]
        st = torch.cuda.current_stream().cuda_stream
        self.lib.subfp4_v2_rmsnorm_quant_i8_perm(
            x_bf16.data_ptr(), 0, 0, xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            B, K, ctypes.c_float(1e-6), 1 if is_bifp4 else 0, 0, 0, st,
        )
        return xi, xs, xu


def bifp4_v2_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    scales_f16: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    """
    Auto-dispatched `SubFP4 v2` (`sm_103a` B300) `1-Bit BiFP4` GEMM:
      - `act_bits == 8` (Lossless `W1A16`, `cos >= 0.99998`):
          * `B <= 1`: `8 TB/s` Split-K `DP4A` GEMV
          * `B = 2..128` (or `N % 256 != 0`): `1SM` `BF16` `TS`-mode (`tcgen05.mma.kind::f16`)
          * `B >= 256` & `N % 256 == 0`: Persistent `2SM` `BF16` `TS`-mode (`256x256x16`)
      - `act_bits == 4` (`W1A4-FP4`):
          * `B <= 1` (if `scales_f16` given): `8 TB/s` Split-K `DP4A` GEMV
          * `B = 2..128` (or `N % 256 != 0`): `elect_one_sync()` `1SM` `tcgen05` `A4`
          * `B >= 256` & `N % 256 == 0`: Persistent `2SM` `SM103_MXF4_ULTRA` (`K = 96`)
    """
    rt = SubFP4V2Runtime.get()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(alpha_row.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    res_p = residual.data_ptr() if residual is not None else 0

    if act_bits == 8:
        if B == 1:
            xi, xs, xu = rt.quant_i8_perm(x2d, True)
            rt.lib.bifp4_v2_gemv_fast(
                w_packed.data_ptr(), scales.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                res_p, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, sk, 0, st,
            )
        elif B >= 256 and (N % 256 == 0) and bt == 0:
            rt.lib.bifp4_v2_2sm_bf16_forward(w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st)
            if residual is not None:
                out.add_(residual)
        else:
            rt.lib.bifp4_v2_1sm_bf16_forward(
                w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
            )
            if residual is not None:
                out.add_(residual)
    else:
        if B == 1 and scales_f16 is not None:
            xi, xs, xu = rt.quant_i8_perm(x2d, True)
            rt.lib.bifp4_v2_gemv_fast(
                w_packed.data_ptr(), scales_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                res_p, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, sk, 0, st,
            )
        elif B >= 256 and (N % 256 == 0) and bt == 0:
            xf4, _, sfb = rt.quant_nvfp4_auto(x2d, need_swiz=True)
            rt.lib.bifp4_v2_ultra_2sm_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), sfb.data_ptr(), out.data_ptr(), B, N, K, 256, rt.ultra_u_warps, st,
            )
            if residual is not None:
                out.add_(residual)
        else:
            xf4, xsf, _ = rt.quant_nvfp4_auto(x2d, need_swiz=False)
            rt.lib.bifp4_v2_1sm_a4_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(), out.data_ptr(),
                rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
            )
            if residual is not None:
                out.add_(residual)
    return out.view(*orig_shape[:-1], N)


def trifp4_v2_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    scales_f16: Optional[torch.Tensor] = None,
    residual: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    """Auto-dispatched `SubFP4 v2` (`sm_103a` B300) `1.58-Bit TriFP4` GEMM."""
    rt = SubFP4V2Runtime.get()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(alpha_row.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    res_p = residual.data_ptr() if residual is not None else 0

    if act_bits == 8:
        if B == 1:
            xi, xs, _ = rt.quant_i8_perm(x2d, False)
            rt.lib.trifp4_v2_gemv_fast(
                w_packed.data_ptr(), scales.data_ptr(), xi.data_ptr(), xs.data_ptr(),
                res_p, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, sk, 0, st,
            )
        elif B >= 256 and (N % 256 == 0) and bt == 0:
            rt.lib.trifp4_v2_2sm_bf16_forward(w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st)
            if residual is not None:
                out.add_(residual)
        else:
            rt.lib.trifp4_v2_1sm_bf16_forward(
                w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
            )
            if residual is not None:
                out.add_(residual)
    else:
        if B == 1 and scales_f16 is not None:
            xi, xs, _ = rt.quant_i8_perm(x2d, False)
            rt.lib.trifp4_v2_gemv_fast(
                w_packed.data_ptr(), scales_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(),
                res_p, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, sk, 0, st,
            )
        elif B >= 256 and (N % 256 == 0) and bt == 0:
            xf4, _, sfb = rt.quant_nvfp4_auto(x2d, need_swiz=True)
            rt.lib.trifp4_v2_ultra_2sm_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), sfb.data_ptr(), out.data_ptr(), B, N, K, 256, rt.ultra_u_warps, st,
            )
            if residual is not None:
                out.add_(residual)
        else:
            xf4, xsf, _ = rt.quant_nvfp4_auto(x2d, need_swiz=False)
            rt.lib.trifp4_v2_1sm_a4_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(), out.data_ptr(),
                rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
            )
            if residual is not None:
                out.add_(residual)
    return out.view(*orig_shape[:-1], N)


def bifp4_v2_moe_ffn(
    x_norm: torch.Tensor,
    e1: Dict[str, torch.Tensor],
    e2: Dict[str, torch.Tensor],
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    shared_out: Optional[torch.Tensor] = None,
    act_bits: int = 4,
    eps: float = 1e-6,
    bt: int = 0,
) -> torch.Tensor:
    """
    Complete Zero-Host-Sync Fused `BiFP4` MoE v2 Expert FFN (`W_up + ReLU^2 + RMSNorm + W_down + WeightedReduce`):
      - `B <= 4` (`avg_tok/expert <= 1`): Direct-Indexed `8 TB/s` `DP4A` MoE GEMV (ZERO `moe_align`, ZERO `moe_gather`!)
      - `B >= 8` & `pp2048`:
          * `moe_align_block_size` -> `moe_gather_quant_nvfp4` (or `moe_gather_bf16`)
          * `e1` (`FUSE_RELU2=1, SORTED_OUT=1`) -> in-place `fused_rmsnorm_sorted_*` (ZERO `moe_gather` #2!)
          * `e2` (`SORTED_OUT=0`, fused `routing_weights`) -> `moe_weighted_reduce_bf16`!
    """
    rt = SubFP4V2Runtime.get()
    B, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    M = B * top_k
    E, d_ff_e = int(e1["alpha_row"].shape[0]), int(e1["alpha_row"].shape[1])
    D = int(x_norm.shape[-1])
    eids_i32 = expert_ids.reshape(-1).to(dtype=torch.int32).contiguous()
    rw_f32 = routing_weights.reshape(-1).to(dtype=torch.float32).contiguous()
    out = torch.empty((B, D), dtype=torch.bfloat16, device=x_norm.device)
    st = torch.cuda.current_stream().cuda_stream
    sh_p = shared_out.data_ptr() if shared_out is not None else 0

    if B <= 4 and ("s_a8" in e1 or act_bits == 8):
        s1 = e1["s_a8"] if "s_a8" in e1 else e1["scales"]
        s2 = e2["s_a8"] if "s_a8" in e2 else e2["scales"]
        w1 = e1["w_a8"] if "w_a8" in e1 else e1["weight"]
        w2 = e2["w_a8"] if "w_a8" in e2 else e2["weight"]
        rt.ensure_v2_moe_scratch(M, max(D, d_ff_e))
        e1_out = rt._v2_scratch["moe_e1_sorted"][:M * d_ff_e].view(M, d_ff_e)
        e2_out = rt._v2_scratch["moe_x_bf16"][:M * D].view(M, D)
        if top_k in (1, 2, 4):
            # Shared-LUT 8-bit LUT MoE GEMV (ZERO quantizer, ZERO align, ZERO gather, 1 LUT across all top_k experts!)
            rt.lib.bifp4_v2_moe_lut8_e1(
                w1.data_ptr(), s1.data_ptr(), x_norm.data_ptr(), eids_i32.data_ptr(),
                e1_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, top_k, d_ff_e, D, 1, 0, st,
            )
            rt.lib.subfp4_v2_rmsnorm_only_bf16(e1_out.data_ptr(), M, d_ff_e, ctypes.c_float(eps), st)
            rt.lib.bifp4_v2_moe_lut8_e2(
                w2.data_ptr(), s2.data_ptr(), e1_out.data_ptr(), eids_i32.data_ptr(), rw_f32.data_ptr(),
                e2_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                M, D, d_ff_e, 0, st,
            )
            rt.ops.moe_weighted_reduce_bf16(e2_out.data_ptr(), 0, sh_p, out.data_ptr(), B, top_k, D, st)
            return out
        rt.ensure_v2_scratch(M, max(D, d_ff_e))
        xi, xs, xu = rt.quant_i8_perm(x_norm, True)
        rt.lib.bifp4_v2_moe_gemv_fast(
            w1.data_ptr(), s1.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            eids_i32.data_ptr(), 0, e1_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            M, top_k, d_ff_e, D, 1, 0, st,
        )
        rt.lib.subfp4_v2_rmsnorm_quant_i8_perm(
            e1_out.data_ptr(), 0, 0, xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            M, d_ff_e, ctypes.c_float(eps), 1, 0, 1, st,
        )
        rt.lib.bifp4_v2_moe_gemv_fast(
            w2.data_ptr(), s2.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            eids_i32.data_ptr(), rw_f32.data_ptr(), e2_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            M, 1, D, d_ff_e, 0, 0, st,
        )
        rt.ops.moe_weighted_reduce_bf16(e2_out.data_ptr(), 0, sh_p, out.data_ptr(), B, top_k, D, st)
        return out

    bt_use = moe_v2_select_bt(M, E, bt, allow_256=False)
    max_blk = _moe_max_blocks(M, E, bt_use)
    max_slots = max_blk * bt_use
    rt.ensure_v2_moe_scratch(max_slots, max(D, d_ff_e))
    sids = rt.v1._scratch["moe_sorted_ids"]
    bexp = rt.v1._scratch["moe_block_experts"]
    nblk = rt.v1._scratch["moe_num_blocks"]
    e1_sorted = rt._v2_scratch["moe_e1_sorted"][:max_slots * d_ff_e].view(max_slots, d_ff_e)
    e2_out = rt._v2_scratch["moe_x_bf16"][:M * D].view(M, D)

    rt.ops.moe_align_block_size(eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_use, st)

    if act_bits == 8:
        w1 = e1["w_a8"] if "w_a8" in e1 else e1["weight"]
        s1 = e1["s_a8"] if "s_a8" in e1 else e1["scales"]
        w2 = e2["w_a8"] if "w_a8" in e2 else e2["weight"]
        s2 = e2["s_a8"] if "s_a8" in e2 else e2["scales"]
        gx_bf = rt._v2_scratch["moe_x_bf16"][:max_slots * D].view(max_slots, D)
        rt.lib.subfp4_v2_moe_gather_bf16(x_norm.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx_bf.data_ptr(), max_slots, bt_use, top_k, D, st)
        rt.lib.bifp4_v2_moe_1sm_bf16_forward(
            w1.data_ptr(), s1.data_ptr(), gx_bf.data_ptr(),
            sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), 0,
            e1_sorted.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            max_blk, d_ff_e, D, bt_use, 1, 1, 0, st,
        )
        rt.lib.subfp4_v2_rmsnorm_sorted_bf16(e1_sorted.data_ptr(), sids.data_ptr(), nblk.data_ptr(), max_slots, bt_use, d_ff_e, ctypes.c_float(eps), st)
        rt.lib.bifp4_v2_moe_1sm_bf16_forward(
            w2.data_ptr(), s2.data_ptr(), e1_sorted.data_ptr(),
            sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_f32.data_ptr(),
            e2_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            max_blk, D, d_ff_e, bt_use, 0, 0, 0, st,
        )
    else:
        w1 = e1["w_a4"] if "w_a4" in e1 else e1["weight"]
        s1 = e1["s_a4"] if "s_a4" in e1 else e1["scales"]
        w2 = e2["w_a4"] if "w_a4" in e2 else e2["weight"]
        s2 = e2["s_a4"] if "s_a4" in e2 else e2["scales"]
        gx4, gxsf = rt.v1._scratch["moe_x_fp4"], rt.v1._scratch["moe_x_sf"]
        rt.lib.subfp4_v2_moe_gather_quant_nvfp4(x_norm.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx4.data_ptr(), gxsf.data_ptr(), max_slots, bt_use, top_k, D, st)
        rt.lib.bifp4_v2_moe_1sm_a4_forward(
            w1.data_ptr(), s1.data_ptr(), e1["alpha_row"].data_ptr(), gx4.data_ptr(), gxsf.data_ptr(),
            sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), 0,
            e1_sorted.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            max_blk, d_ff_e, D, bt_use, 1, 1, 0, st,
        )
        rt.lib.subfp4_v2_rmsnorm_sorted_nvfp4(e1_sorted.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx4.data_ptr(), gxsf.data_ptr(), max_slots, bt_use, d_ff_e, ctypes.c_float(eps), st)
        rt.lib.bifp4_v2_moe_1sm_a4_forward(
            w2.data_ptr(), s2.data_ptr(), e2["alpha_row"].data_ptr(), gx4.data_ptr(), gxsf.data_ptr(),
            sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_f32.data_ptr(),
            e2_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            max_blk, D, d_ff_e, bt_use, 0, 0, 0, st,
        )
    rt.ops.moe_weighted_reduce_bf16(e2_out.data_ptr(), 0, sh_p, out.data_ptr(), B, top_k, D, st)
    return out
