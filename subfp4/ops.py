"""
SubFP4 v2 Production PyTorch Runtime, CUDA-Graph-Safe `torch.ops.subfp4` Custom Ops & `SubFP4Linear`
====================================================================================================
Unified production Blackwell inference runtime automatically dispatching by compute capability and
batch size `M`:
  - Consumer Blackwell (`sm_120a`, e.g. RTX 5090 / 5080 / 5070 Ti):
      * `M <= 2`: Warp-specialized 2x-pipelined `DP4A` / direct `half2` GEMV (zero-atomic `N/16`
        for body shapes, `gemv64` for large vocabs, fused `RMSNorm`, fused `Gate+Up+SwiGLU`,
        fast `Q4`/`FP8` `lm_head`, and direct/grouped `BiFP4` MoE v2!)
      * `M >= 3`: Zero-SMEM Register-Direct `mma.sync` (`m16n8k32` `E2M3` A8 / `m16n8k64` `E2M1` A4)
  - Data-Center Blackwell (`sm_103a` / `sm_100a`, e.g. B300 / B200):
      * `M == 1`: Split-K `DP4A` GEMV (`0.0` exact int err) & `Shared-LUT8` direct MoE (`B <= 4`)
      * `M = 2..128` (`A4`): `elect_one_sync()` Zero-BC `1SM` `tcgen05` `A4`
      * `M >= 256` (`A4`, `sm_103a`, `N%256==0`, `K%256==0`): Persistent `2SM` `SM103_MXF4_ULTRA` (`K=96`)
      * `M >= 2` (`A8`/`W1A16` lossless): `1SM` (`M<256`) & `2SM` (`M>=256`) `BF16` `TS`-mode `tcgen05`
        (zero activation quantizer, `cos_sim >= 0.99998`, `0.0` exact int err!)

Registers CUDA-Graph-safe custom ops under `torch.ops.subfp4`:
  - `torch.ops.subfp4.bifp4_gemm`
  - `torch.ops.subfp4.trifp4_gemm`
  - `torch.ops.subfp4.bifp4_moe_gemm`

Set `SUBFP4_USE_V2=0` to force legacy v1 dispatch for A/B debugging.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
CUTLASS_CANDIDATES = (
    os.environ.get("CUTLASS_PATH", ""),
    "/opt/pytorch/fuser/third_party/cutlass/include",
    "/opt/pytorch/ao/third_party/cutlass/include",
    "/usr/local/include/cutlass",
)


def _detect_sm_arch(
    device: Optional[int] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    """Return exact SM compile target (`120a`/`121a` on SM12x Blackwell, `100a`/`103a` on B200/B300, or `{major}{minor}`)."""
    if capability is not None:
        major, minor = int(capability[0]), int(capability[1])
    else:
        if not torch.cuda.is_available():
            return "cpu"
        dev = 0 if device is None else int(device)
        major, minor = torch.cuda.get_device_capability(dev)
    if major >= 12:
        return f"{major}{minor}a"
    if major == 10:
        return f"{major}{minor}a"
    return f"{major}{minor}"


def detect_blackwell_arch() -> str:
    """Return '120a'/'121a' for SM12x Blackwell (RTX 50-series / DGX Spark) or '103a'/'100a' for B300/B200."""
    return _detect_sm_arch(0)


def _find_cutlass_include() -> str:
    for cand in CUTLASS_CANDIDATES:
        if cand and (Path(cand) / "cute/arch/mma_sm100_umma.hpp").exists():
            return cand
    for cand in CUTLASS_CANDIDATES:
        if cand and Path(cand).exists():
            return cand
    return "/opt/pytorch/fuser/third_party/cutlass/include"


def _compile_cached(cu_path: Path, arch: str, extra_flags: list[str]) -> ctypes.CDLL:
    from .ops_e8 import _compute_so_build_key, get_private_so_cache_dir

    build_key = _compute_so_build_key([cu_path], arch, extra_flags)
    cache_dir = get_private_so_cache_dir()
    so_path = cache_dir / f"lib{cu_path.stem}_{arch}_{build_key}.so"
    if not so_path.exists():
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
        cmd = [
            "nvcc", "-O3",
            "-gencode", f"arch=compute_{arch},code=sm_{arch}",
            "--shared", "-Xcompiler", "-fPIC",
            str(cu_path), *extra_flags, "-o", str(tmp_so),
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


class SubFP4Runtime:
    """Singleton CUDA runtime compiling & binding unified SubFP4 v1 + v2 Blackwell kernels & E2E ops."""

    _inst: Optional["SubFP4Runtime"] = None

    @classmethod
    def get(cls) -> "SubFP4Runtime":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self) -> None:
        self.arch = detect_blackwell_arch()
        self.is_sm120 = self.arch.startswith("12") and self.arch.endswith("a")
        self.is_sm103 = self.arch.startswith("103")
        is_sm10x = self.arch.startswith("10") and self.arch.endswith("a")
        if not (self.is_sm120 or is_sm10x):
            raise RuntimeError(
                f"SubFP4 BiFP4/TriFP4 requires NVIDIA Blackwell (sm_100a/103a/120a/121a), detected sm_{self.arch}"
            )
        self.use_v2 = os.environ.get("SUBFP4_USE_V2", "1") != "0"
        self.use_v3 = os.environ.get("SUBFP4_USE_V3", "1") != "0"
        self.lib2: Optional[ctypes.CDLL] = None
        self.ultra_u_warps = 8

        if self.is_sm120:
            self.lib = _compile_cached(CSRC_DIR / "subfp4_sm120.cu", self.arch, [])
            self._bind_sm120_v1()
            v2_cu = CSRC_DIR / "subfp4_sm120_v2.cu"
            if self.use_v2 and v2_cu.exists():
                self.lib2 = _compile_cached(v2_cu, self.arch, [])
                self._bind_sm120_v2()
        else:
            cutlass_inc = _find_cutlass_include()
            self.lib = _compile_cached(CSRC_DIR / "subfp4_sm103.cu", self.arch, [f"-I{cutlass_inc}", "-lcuda"])
            self._bind_sm103_v1()
            v2_cu = CSRC_DIR / "subfp4_sm103_v2.cu"
            if self.use_v2 and v2_cu.exists():
                self.lib2 = _compile_cached(
                    v2_cu, self.arch, ["--use_fast_math", f"-I{cutlass_inc}", "-lcuda"]
                )
                self._bind_sm103_v2()

        self.ops = _compile_cached(CSRC_DIR / "subfp4_e2e_ops.cu", self.arch, ["-lcublasLt"])
        self._bind_e2e_ops()

        # Pre-allocated CUDA-Graph-safe Split-K workspace, activation & MoE routing scratch
        self.sk_partials = torch.empty(32768 * 8 * 128 * 4, dtype=torch.float32, device="cuda")
        self.tile_counters = torch.zeros(131072, dtype=torch.int32, device="cuda")
        self._scratch: Dict[str, torch.Tensor] = {}
        self.ensure_scratch(4096, 17408)
        self.ensure_moe_scratch(32768, 4096)

        if self.is_sm120 and self.lib2 is not None:
            self.gqa_max_splits = 32
            self.gqa_part_o = torch.empty(128 * 40 * self.gqa_max_splits * 128, dtype=torch.float32, device="cuda")
            self.gqa_part_ml = torch.empty(128 * 40 * self.gqa_max_splits * 2, dtype=torch.float32, device="cuda")
            self.x_i8 = torch.empty(64 * 24576, dtype=torch.int8, device="cuda")
            self.x_i8_sc = torch.empty(64 * 192, dtype=torch.float32, device="cuda")
            self.x_i8_sum = torch.empty(64 * 192 * 4, dtype=torch.int32, device="cuda")
            self.gemv_sk_partials = torch.empty(32768 * 8 * 2 * 16, dtype=torch.float32, device="cuda")
            self.gemv_counters = torch.zeros(65536, dtype=torch.int32, device="cuda")
            self.unit_norm_bf16 = torch.ones(24576, dtype=torch.bfloat16, device="cuda")
        elif (not self.is_sm120) and self.lib2 is not None:
            self.ensure_sm103_v2_scratch(4096, 17408)
            self.ensure_sm103_v2_moe_scratch(32768, 4096)

    def _bind_sm120_v1(self) -> None:
        self.lib.bifp4_pack_sm120.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib.bifp4_sm120_a4_forward.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.bifp4_sm120_a8_forward.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.bifp4_dequant_sm120_a8_to_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib.trifp4_pack_sm120.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib.trifp4_sm120_a4_forward.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.trifp4_sm120_a8_forward.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.trifp4_dequant_sm120_a8_to_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib.bifp4_pack_moe_sm120.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.lib.bifp4_moe_sm120_a4_forward.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        self.lib.bifp4_moe_sm120_a8_forward.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 6 + [ctypes.c_void_p]

    def _bind_sm120_v2(self) -> None:
        L = self.lib2
        assert L is not None
        L.bifp4_sm120_v2_gemv_a8_h2.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        L.quantize_bf16_to_i8_gs128_v2.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.bifp4_sm120_v2_gemv_a8_dp4a.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.bifp4_sm120_v2_gemv_a4_h2.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.trifp4_sm120_v2_gemv_a8_h2.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.trifp4_sm120_v2_gemv_a4_h2.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.fused_rmsnorm_bifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        L.fused_gateup_act_bifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        L.fused_rmsnorm_trifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        L.fused_gateup_act_trifp4_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        L.pack_lm_head_q4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_lm_head_q4_forward.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        L.pack_lm_head_fp8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_lm_head_fp8_forward.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        L.fused_gqa_splitkv_hd128_v2.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        L.fused_add_rmsnorm_router_topk_bf16.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
        )
        L.bifp4_moe_sm120_v2_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        L.bifp4_moe_sm120_v2_grouped_gemv_a8.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_float] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        )
        L.bifp4_moe_sm120_v2_a8_mma_forward.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        L.bifp4_moe_sm120_v2_a4_mma_forward.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        L.fused_rmsnorm_quant_i8_gs128_v2.argtypes = (
            [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        L.bifp4_sm120_v2_gemv64_a8_dp4a.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.fused_gateup_act_qi8_bifp4_dp4a.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        L.trifp4_sm120_v2_gemv64_a8_dp4a.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.fused_gateup_act_qi8_trifp4_dp4a.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        L.fused_gqa_splitkv_u4_qi8_hd128_v2.argtypes = (
            [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        )
        L.subfp4_lm_head_q4_dp4a_forward.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.bifp4_moe_sm120_v2_gemv64_dp4a.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.bifp4_moe_sm120_v2_grouped_gemv64_dp4a.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_void_p]

    def _bind_sm103_v1(self) -> None:
        self.lib.bifp4_pack_tcgen05.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib.bifp4_tcgen05_a4_forward.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.bifp4_tcgen05_a8_forward.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.trifp4_pack_tcgen05.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.lib.trifp4_tcgen05_a4_forward.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.trifp4_tcgen05_a8_forward.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.bifp4_pack_moe_tcgen05.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.lib.bifp4_moe_tcgen05_a4_forward.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        self.lib.bifp4_moe_tcgen05_a8_forward.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 5 + [ctypes.c_void_p]

    def _bind_sm103_v2(self) -> None:
        L = self.lib2
        assert L is not None
        L.subfp4_v2_rmsnorm_quant_i8_perm.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_float] + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_v2_permute_i8_exact.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_v2_swizzle_sfb.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_v2_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        L.subfp4_v2_swiglu_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_v2_relu2_rmsnorm_quant_nvfp4_swiz.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
        L.subfp4_v2_moe_gather_quant_nvfp4.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.subfp4_v2_moe_gather_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_sorted_nvfp4.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_sorted_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
        L.subfp4_v2_relu2_rmsnorm_bf16.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        L.subfp4_v2_rmsnorm_only_bf16.argtypes = [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]

        L.bifp4_v2_gemv_fast.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.bifp4_v2_gemv_swiglu_fast.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.trifp4_v2_gemv_fast.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.trifp4_v2_gemv_swiglu_fast.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.bifp4_v2_moe_gemv_fast.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 6 + [ctypes.c_void_p]

        L.bifp4_v2_lut8_gemv.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.bifp4_v2_lut8_swiglu_gemv.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.trifp4_v2_lut8_gemv.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.trifp4_v2_lut8_swiglu_gemv.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.bifp4_v2_moe_lut8_e1.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        L.bifp4_v2_moe_lut8_e2.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]

        L.bifp4_v2_1sm_a4_forward.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.trifp4_v2_1sm_a4_forward.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.bifp4_v2_moe_1sm_a4_forward.argtypes = [ctypes.c_void_p] * 12 + [ctypes.c_int] * 7 + [ctypes.c_void_p]

        L.bifp4_v2_ultra_2sm_forward.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.trifp4_v2_ultra_2sm_forward.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]

        L.bifp4_v2_1sm_bf16_forward.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.trifp4_v2_1sm_bf16_forward.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.bifp4_v2_2sm_bf16_forward.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.trifp4_v2_2sm_bf16_forward.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.bifp4_v2_moe_1sm_bf16_forward.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 7 + [ctypes.c_void_p]

    def _bind_e2e_ops(self) -> None:
        self.ops.quantize_bf16_to_nvfp4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.ops.quantize_bf16_to_fp8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.ops.quantize_bf16_to_int8.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        self.ops.fused_add_rmsnorm_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.fused_rmsnorm_quant_nvfp4.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.fused_rmsnorm_quant_fp8.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.gated_act_bf16.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.ops.fused_act_quant_nvfp4.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.ops.fused_act_quant_fp8.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.ops.fused_qknorm_rope_kv_write_hd128.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 6 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.fused_gqa_decode_hd128_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.unpack_q1_0_gpu.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int, ctypes.c_void_p]
        self.ops.moe_align_block_size.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.ops.moe_gather_fp8.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.ops.moe_gather_nvfp4.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        self.ops.moe_weighted_reduce_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        self.ops.fused_relu2_rmsnorm_quant_fp8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.fused_relu2_rmsnorm_quant_nvfp4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_float, ctypes.c_void_p]
        self.ops.cublaslt_create_plan.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6 + [ctypes.c_size_t]
        self.ops.cublaslt_create_plan.restype = ctypes.c_void_p
        self.ops.cublaslt_run_plan.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_size_t, ctypes.c_void_p]
        self.ops.cublaslt_destroy_plan.argtypes = [ctypes.c_void_p]

    def ensure_scratch(self, max_tokens: int, max_k: int) -> None:
        need_fp8 = max_tokens * max_k
        cur = self._scratch.get("x_fp8")
        if cur is None or cur.numel() < need_fp8:
            self._scratch["x_fp8"] = torch.empty(need_fp8, dtype=torch.uint8, device="cuda")
            self._scratch["x_f8s"] = torch.empty(max_tokens * (max_k // 128), dtype=torch.float32, device="cuda")
            self._scratch["x_fp4"] = torch.empty(max_tokens * (max_k // 2), dtype=torch.uint8, device="cuda")
            self._scratch["x_sf"] = torch.empty(max_tokens * (max_k // 16), dtype=torch.uint8, device="cuda")

    def ensure_moe_scratch(self, max_slots: int, max_k: int) -> None:
        cur = self._scratch.get("moe_sorted_ids")
        if cur is None or cur.numel() < max_slots:
            self._scratch["moe_sorted_ids"] = torch.empty(max_slots, dtype=torch.int32, device="cuda")
            self._scratch["moe_block_experts"] = torch.empty(max_slots, dtype=torch.int32, device="cuda")
            self._scratch["moe_num_blocks"] = torch.zeros(1, dtype=torch.int32, device="cuda")
        if not self.is_sm120:
            need_g = max_slots * max_k
            cg = self._scratch.get("moe_x_fp8")
            if cg is None or cg.numel() < need_g:
                self._scratch["moe_x_fp8"] = torch.empty(need_g, dtype=torch.uint8, device="cuda")
                self._scratch["moe_x_f8s"] = torch.empty(max_slots * (max_k // 128), dtype=torch.float32, device="cuda")
                self._scratch["moe_x_fp4"] = torch.empty(max_slots * (max_k // 2), dtype=torch.uint8, device="cuda")
                self._scratch["moe_x_sf"] = torch.empty(max_slots * (max_k // 16), dtype=torch.uint8, device="cuda")

    def ensure_i8_scratch(self, rows: int, K: int) -> None:
        if self.x_i8.numel() < rows * K:
            self.x_i8 = torch.empty(rows * K, dtype=torch.int8, device="cuda")
            self.x_i8_sc = torch.empty(rows * (K // 128), dtype=torch.float32, device="cuda")
            self.x_i8_sum = torch.empty(rows * (K // 128) * 4, dtype=torch.int32, device="cuda")

    def ensure_sm103_v2_scratch(self, max_tokens: int, max_k: int) -> None:
        self.ensure_scratch(max_tokens, max_k)
        need_i8 = max_tokens * (max_k // 4)
        cur = self._scratch.get("v2_x_i8_perm")
        if cur is None or cur.numel() < need_i8:
            self._scratch["v2_x_i8_perm"] = torch.empty(need_i8, dtype=torch.int32, device="cuda")
            self._scratch["v2_x_i8_sc"] = torch.empty(max_tokens * (max_k // 128), dtype=torch.float32, device="cuda")
            self._scratch["v2_x_i8_sum"] = torch.empty(max_tokens * (max_k // 128), dtype=torch.int32, device="cuda")
        b_blk_pad = ((max_tokens + 255) // 256) * 2
        need_sfb = b_blk_pad * ((max_k + 255) // 256) * 4 * 128
        cs = self._scratch.get("v2_sfb_swiz")
        if cs is None or cs.numel() < need_sfb:
            self._scratch["v2_sfb_swiz"] = torch.empty(need_sfb, dtype=torch.int32, device="cuda")

    def ensure_sm103_v2_moe_scratch(self, max_slots: int, max_k: int) -> None:
        self.ensure_moe_scratch(max_slots, max_k)
        need_bf = max_slots * max_k
        cb = self._scratch.get("v2_moe_x_bf16")
        if cb is None or cb.numel() < need_bf:
            self._scratch["v2_moe_x_bf16"] = torch.empty(need_bf, dtype=torch.bfloat16, device="cuda")
            self._scratch["v2_moe_e1_sorted"] = torch.empty(need_bf, dtype=torch.bfloat16, device="cuda")

    def ensure_tile_counters(self, n_tiles: int) -> None:
        if self.tile_counters.numel() < n_tiles:
            self.tile_counters = torch.zeros(n_tiles, dtype=torch.int32, device="cuda")

    def quant_fp8(self, x_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = x_bf16.shape
        self.ensure_scratch(B, K)
        xf8 = self._scratch["x_fp8"][: B * K].view(B, K)
        xsc = self._scratch["x_f8s"][: B * (K // 128)].view(B, K // 128)
        st = torch.cuda.current_stream().cuda_stream
        self.ops.quantize_bf16_to_fp8(x_bf16.data_ptr(), xf8.data_ptr(), xsc.data_ptr(), B, K, st)
        return xf8, xsc

    def quant_nvfp4(self, x_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, K = x_bf16.shape
        self.ensure_scratch(B, K)
        xf4 = self._scratch["x_fp4"][: B * (K // 2)].view(B, K // 2)
        xsf = self._scratch["x_sf"][: B * (K // 16)].view(B, K // 16)
        st = torch.cuda.current_stream().cuda_stream
        self.ops.quantize_bf16_to_nvfp4(x_bf16.data_ptr(), xf4.data_ptr(), xsf.data_ptr(), B, K, st)
        return xf4, xsf

    def quant_nvfp4_sm103_auto(
        self, x_bf16: torch.Tensor, need_swiz: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        assert self.lib2 is not None
        B, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        self.ensure_sm103_v2_scratch(B, K)
        xf4 = self._scratch["x_fp4"][: B * (K // 2)].view(B, K // 2)
        xsf = self._scratch["x_sf"][: B * (K // 16)].view(B, K // 16)
        sfb = self._scratch["v2_sfb_swiz"] if need_swiz else None
        st = torch.cuda.current_stream().cuda_stream
        self.lib2.subfp4_v2_quant_nvfp4_swiz(
            x_bf16.data_ptr(), xf4.data_ptr(), xsf.data_ptr(),
            sfb.data_ptr() if sfb is not None else 0, B, K, 256 if need_swiz else 1, st,
        )
        return xf4, xsf, sfb

    def quant_i8_perm_sm103(
        self, x_bf16: torch.Tensor, is_bifp4: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        assert self.lib2 is not None
        B, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        self.ensure_sm103_v2_scratch(B, K)
        xi = self._scratch["v2_x_i8_perm"]
        xs = self._scratch["v2_x_i8_sc"]
        xu = self._scratch["v2_x_i8_sum"]
        st = torch.cuda.current_stream().cuda_stream
        self.lib2.subfp4_v2_rmsnorm_quant_i8_perm(
            x_bf16.data_ptr(), 0, 0, xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            B, K, ctypes.c_float(1e-6), 1 if is_bifp4 else 0, 0, 0, st,
        )
        return xi, xs, xu


def pack_bifp4(
    signs_i8: torch.Tensor,
    scales_f16: torch.Tensor,
    act_bits: int = 8,
) -> Dict[str, torch.Tensor]:
    """Pack 1-bit binary weights `signs_i8 [N, K]` in {-1, +1} + `scales_f16 [N, K/128]` into native Blackwell format."""
    rt = SubFP4Runtime.get()
    N, K = signs_i8.shape
    signs_i8 = signs_i8.to(device="cuda", dtype=torch.int8).contiguous()
    scales_f16 = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
    alpha_row = (scales_f16.float().amax(dim=1) / 256.0).clamp(min=1e-7).contiguous()
    st = torch.cuda.current_stream().cuda_stream

    if rt.is_sm120:
        is_a4 = act_bits == 4
        num_g = K // 128
        num_k256 = (num_g + 1) // 2
        W_a4 = torch.empty((N // 64, num_k256, 4, 32, 4), dtype=torch.int32, device=signs_i8.device) if is_a4 else None
        S_a4 = torch.empty((N // 64, num_k256, 4, 8), dtype=torch.int32, device=signs_i8.device) if is_a4 else None
        W_a8 = torch.empty((N // 64, num_k256, 4, 32, 4), dtype=torch.int32, device=signs_i8.device) if not is_a4 else None
        S_a8 = torch.empty((N // 64, num_k256, 4, 8, 2), dtype=torch.int32, device=signs_i8.device) if not is_a4 else None
        rt.lib.bifp4_pack_sm120(
            signs_i8.data_ptr(), scales_f16.data_ptr(), alpha_row.data_ptr(),
            W_a4.data_ptr() if W_a4 is not None else 0,
            S_a4.data_ptr() if S_a4 is not None else 0,
            W_a8.data_ptr() if W_a8 is not None else 0,
            S_a8.data_ptr() if S_a8 is not None else 0,
            N, K, st,
        )
        return {
            "weight": W_a4 if is_a4 else W_a8,
            "scales": S_a4 if is_a4 else S_a8,
            "alpha_row": alpha_row,
            "shape": torch.tensor([N, K], dtype=torch.int64),
        }
    else:
        W_bi = torch.empty((N // 128, K // 128, 128, 4), dtype=torch.int32, device=signs_i8.device)
        S_f16 = torch.empty((N // 128, K // 128, 128), dtype=torch.float16, device=signs_i8.device)
        S_ue = torch.empty((N // 128, K // 128, 128), dtype=torch.uint8, device=signs_i8.device)
        rt.lib.bifp4_pack_tcgen05(
            signs_i8.data_ptr(), scales_f16.data_ptr(), alpha_row.data_ptr(),
            W_bi.data_ptr(), S_f16.data_ptr(), S_ue.data_ptr(), N, K, st,
        )
        return {
            "weight": W_bi,
            "scales": S_ue if act_bits == 4 else S_f16,
            "scales_f16": S_f16,
            "alpha_row": alpha_row,
            "shape": torch.tensor([N, K], dtype=torch.int64),
        }


def pack_trifp4(
    codes_i8: torch.Tensor,
    scales_f16: torch.Tensor,
    act_bits: int = 8,
) -> Dict[str, torch.Tensor]:
    """Pack 1.58-bit ternary weights `codes_i8 [N, K]` in {-1, 0, +1} + `scales_f16 [N, K/128]` into Blackwell format."""
    rt = SubFP4Runtime.get()
    N, K = codes_i8.shape
    codes_i8 = codes_i8.to(device="cuda", dtype=torch.int8).contiguous()
    scales_f16 = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
    alpha_row = (scales_f16.float().amax(dim=1) / 256.0).clamp(min=1e-7).contiguous()
    st = torch.cuda.current_stream().cuda_stream

    if rt.is_sm120:
        is_a4 = act_bits == 4
        W_a4 = torch.empty((N // 64, K // 128, 4, 32, 4), dtype=torch.int32, device=codes_i8.device) if is_a4 else None
        S_a4 = torch.empty((N // 64, K // 128, 4, 8), dtype=torch.uint16, device=codes_i8.device) if is_a4 else None
        W_a8 = torch.empty((N // 64, K // 128, 4, 32, 4), dtype=torch.int32, device=codes_i8.device) if not is_a4 else None
        S_a8 = torch.empty((N // 64, K // 128, 4, 8, 2), dtype=torch.float16, device=codes_i8.device) if not is_a4 else None
        rt.lib.trifp4_pack_sm120(
            codes_i8.data_ptr(), scales_f16.data_ptr(), alpha_row.data_ptr(),
            W_a4.data_ptr() if W_a4 is not None else 0,
            S_a4.data_ptr() if S_a4 is not None else 0,
            W_a8.data_ptr() if W_a8 is not None else 0,
            S_a8.data_ptr() if S_a8 is not None else 0,
            N, K, st,
        )
        return {
            "weight": W_a4 if is_a4 else W_a8,
            "scales": S_a4 if is_a4 else S_a8,
            "alpha_row": alpha_row,
            "shape": torch.tensor([N, K], dtype=torch.int64),
        }
    else:
        W_tc = torch.empty((N // 128, K // 128, 2, 128, 4), dtype=torch.int32, device=codes_i8.device)
        S_f16 = torch.empty((N // 128, K // 128, 128), dtype=torch.float16, device=codes_i8.device)
        S_ue = torch.empty((N // 128, K // 128, 128), dtype=torch.uint8, device=codes_i8.device)
        rt.lib.trifp4_pack_tcgen05(
            codes_i8.data_ptr(), scales_f16.data_ptr(), alpha_row.data_ptr(),
            W_tc.data_ptr(), S_f16.data_ptr(), S_ue.data_ptr(), N, K, st,
        )
        return {
            "weight": W_tc,
            "scales": S_ue if act_bits == 4 else S_f16,
            "scales_f16": S_f16,
            "alpha_row": alpha_row,
            "shape": torch.tensor([N, K], dtype=torch.int64),
        }


def pack_bifp4_moe(
    signs_i8: torch.Tensor,
    scales_f16: torch.Tensor,
    act_bits: int = 8,
) -> Dict[str, torch.Tensor]:
    """Pack `[E, N, K]` 1-bit binary expert weights + `[E, N, K/128]` scales into a single contiguous Blackwell buffer."""
    rt = SubFP4Runtime.get()
    assert signs_i8.ndim == 3, f"Expected [E, N, K], got {tuple(signs_i8.shape)}"
    E, N, K = signs_i8.shape
    signs_i8 = signs_i8.to(device="cuda", dtype=torch.int8).contiguous()
    scales_f16 = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
    alpha_row = (scales_f16.float().amax(dim=2) / 256.0).clamp(min=1e-7).contiguous()  # [E, N]
    st = torch.cuda.current_stream().cuda_stream

    if rt.is_sm120:
        is_a4 = act_bits == 4
        num_g = K // 128
        num_k256 = (num_g + 1) // 2
        W_a4 = torch.empty((E, N // 64, num_k256, 4, 32, 4), dtype=torch.int32, device=signs_i8.device) if is_a4 else None
        S_a4 = torch.empty((E, N // 64, num_k256, 4, 8), dtype=torch.int32, device=signs_i8.device) if is_a4 else None
        W_a8 = torch.empty((E, N // 64, num_k256, 4, 32, 4), dtype=torch.int32, device=signs_i8.device) if not is_a4 else None
        S_a8 = torch.empty((E, N // 64, num_k256, 4, 8, 2), dtype=torch.int32, device=signs_i8.device) if not is_a4 else None
        rt.lib.bifp4_pack_moe_sm120(
            signs_i8.data_ptr(), scales_f16.data_ptr(), alpha_row.data_ptr(),
            W_a4.data_ptr() if W_a4 is not None else 0,
            S_a4.data_ptr() if S_a4 is not None else 0,
            W_a8.data_ptr() if W_a8 is not None else 0,
            S_a8.data_ptr() if S_a8 is not None else 0,
            E, N, K, st,
        )
        return {
            "weight": W_a4 if is_a4 else W_a8,
            "scales": S_a4 if is_a4 else S_a8,
            "alpha_row": alpha_row,
            "shape": torch.tensor([E, N, K], dtype=torch.int64),
        }
    else:
        W_bi = torch.empty((E, N // 128, K // 128, 128, 4), dtype=torch.int32, device=signs_i8.device)
        S_f16 = torch.empty((E, N // 128, K // 128, 128), dtype=torch.float16, device=signs_i8.device)
        S_ue = torch.empty((E, N // 128, K // 128, 128), dtype=torch.uint8, device=signs_i8.device)
        rt.lib.bifp4_pack_moe_tcgen05(
            signs_i8.data_ptr(), scales_f16.data_ptr(), alpha_row.data_ptr(),
            W_bi.data_ptr(), S_f16.data_ptr(), S_ue.data_ptr(), E, N, K, st,
        )
        return {
            "weight": W_bi,
            "scales": S_ue if act_bits == 4 else S_f16,
            "scales_f16": S_f16,
            "alpha_row": alpha_row,
            "shape": torch.tensor([E, N, K], dtype=torch.int64),
        }


def _moe_select_bt(M: int, E: int, bt_override: int) -> int:
    if bt_override in (8, 16, 32, 64):
        return bt_override
    active_est = max(1, min(M, E))
    avg_per_e = (M + active_est - 1) // active_est
    if avg_per_e <= 4:
        return 8
    if avg_per_e <= 10:
        return 16
    if avg_per_e <= 24:
        return 32
    return 64


def _moe_select_bt_sm103_v2(M: int, E: int, bt_override: int = 0, allow_256: bool = False) -> int:
    if bt_override in (8, 16, 32, 64, 128, 256):
        return bt_override if (allow_256 or bt_override <= 128) else 128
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


def _moe_max_blocks(M: int, E: int, bt: int) -> int:
    """Exact Z3-proved tight worst-case tile count: A_max + floor((M - A_max) / bt)."""
    if M <= 0:
        return 1
    a_max = min(M, E)
    return a_max + (M - a_max) // bt


# =============================================================================
# CUDA-Graph-Safe `torch.library.custom_op` Registrations (`torch.ops.subfp4.*`)
# =============================================================================
@torch.library.custom_op("subfp4::bifp4_gemm", mutates_args=())
def _bifp4_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
    scales_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rt = SubFP4Runtime.get()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(alpha_row.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    use_v2 = rt.use_v2 and (rt.lib2 is not None)

    if rt.is_sm120:
        if use_v2 and B <= 2 and bt == 0:
            assert rt.lib2 is not None
            if act_bits == 16:
                rt.lib2.bifp4_sm120_v2_gemv_a8_h2(
                    w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                    rt.gemv_sk_partials.data_ptr(), rt.gemv_counters.data_ptr(),
                    B, N, K, 0, sk, 0, st,
                )
            elif act_bits == 8:
                rt.ensure_i8_scratch(B, K)
                rt.lib2.quantize_bf16_to_i8_gs128_v2(
                    x2d.data_ptr(), rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(), B, K, st
                )
                rt.lib2.bifp4_sm120_v2_gemv64_a8_dp4a(
                    w_packed.data_ptr(), scales.data_ptr(),
                    rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
                    out.data_ptr(), rt.gemv_sk_partials.data_ptr(), rt.gemv_counters.data_ptr(),
                    B, N, K, sk, 0, st,
                )
            else:
                rt.lib2.bifp4_sm120_v2_gemv_a4_h2(
                    w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                    x2d.data_ptr(), out.data_ptr(), B, N, K, 0, 0, st,
                )
        elif act_bits in (8, 16):
            xf8, xsc = rt.quant_fp8(x2d)
            rt.lib.bifp4_sm120_a8_forward(
                w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, bt, sk, st,
            )
        else:
            xf4, xsf = rt.quant_nvfp4(x2d)
            rt.lib.bifp4_sm120_a4_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(),
                out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, bt, sk, st,
            )
    else:
        if use_v2:
            assert rt.lib2 is not None
            if act_bits in (8, 16):
                if B == 1 and bt == 0:
                    xi, xs, xu = rt.quant_i8_perm_sm103(x2d, True)
                    rt.lib2.bifp4_v2_gemv_fast(
                        w_packed.data_ptr(), scales.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                        0, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        B, N, K, sk, 0, st,
                    )
                elif B >= 256 and (N % 256 == 0) and bt == 0:
                    rt.lib2.bifp4_v2_2sm_bf16_forward(
                        w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st
                    )
                else:
                    rt.lib2.bifp4_v2_1sm_bf16_forward(
                        w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
                    )
            else:
                if B == 1 and scales_f16 is not None and bt == 0:
                    xi, xs, xu = rt.quant_i8_perm_sm103(x2d, True)
                    rt.lib2.bifp4_v2_gemv_fast(
                        w_packed.data_ptr(), scales_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                        0, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        B, N, K, sk, 0, st,
                    )
                elif (K % 256 != 0) and scales_f16 is not None:
                    # sm_103a NVFP4 TMA scale-factor descriptor requires K%256==0 (16B-aligned K/16 stride);
                    # transparently fall back to lossless BF16 tcgen05 (which supports all K%128==0)!
                    if B >= 256 and (N % 256 == 0) and bt == 0:
                        rt.lib2.bifp4_v2_2sm_bf16_forward(
                            w_packed.data_ptr(), scales_f16.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st
                        )
                    else:
                        rt.lib2.bifp4_v2_1sm_bf16_forward(
                            w_packed.data_ptr(), scales_f16.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                            rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
                        )
                elif B >= 256 and (N % 256 == 0) and (K % 256 == 0) and bt == 0 and rt.is_sm103:
                    xf4, _, sfb = rt.quant_nvfp4_sm103_auto(x2d, need_swiz=True)
                    assert sfb is not None
                    rt.lib2.bifp4_v2_ultra_2sm_forward(
                        w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                        xf4.data_ptr(), sfb.data_ptr(), out.data_ptr(), B, N, K, 256, rt.ultra_u_warps, st,
                    )
                else:
                    xf4, xsf, _ = rt.quant_nvfp4_sm103_auto(x2d, need_swiz=False)
                    rt.lib2.bifp4_v2_1sm_a4_forward(
                        w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                        xf4.data_ptr(), xsf.data_ptr(), out.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
                    )
        else:
            if act_bits in (8, 16):
                xf8, xsc = rt.quant_fp8(x2d)
                rt.lib.bifp4_tcgen05_a8_forward(
                    w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                    out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    B, N, K, bt, sk, st,
                )
            else:
                xf4, xsf = rt.quant_nvfp4(x2d)
                rt.lib.bifp4_tcgen05_a4_forward(
                    w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                    xf4.data_ptr(), xsf.data_ptr(),
                    out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    B, N, K, bt, sk, st,
                )
    return out.view(*orig_shape[:-1], N)


@_bifp4_gemm_op.register_fake
def _bifp4_gemm_fake(x, w_packed, scales, alpha_row, act_bits=8, bt=0, sk=0, scales_f16=None):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


@torch.library.custom_op("subfp4::trifp4_gemm", mutates_args=())
def _trifp4_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
    scales_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rt = SubFP4Runtime.get()
    orig_shape = x.shape
    x2d = x.reshape(-1, orig_shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(alpha_row.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    use_v2 = rt.use_v2 and (rt.lib2 is not None)

    if rt.is_sm120:
        if use_v2 and B <= 2 and bt == 0:
            assert rt.lib2 is not None
            if act_bits == 16:
                rt.lib2.trifp4_sm120_v2_gemv_a8_h2(
                    w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                    B, N, K, 0, st,
                )
            elif act_bits == 8:
                rt.ensure_i8_scratch(B, K)
                rt.lib2.quantize_bf16_to_i8_gs128_v2(
                    x2d.data_ptr(), rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(), B, K, st
                )
                rt.lib2.trifp4_sm120_v2_gemv64_a8_dp4a(
                    w_packed.data_ptr(), scales.data_ptr(),
                    rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(),
                    out.data_ptr(), rt.gemv_sk_partials.data_ptr(), rt.gemv_counters.data_ptr(),
                    B, N, K, sk, st,
                )
            else:
                rt.lib2.trifp4_sm120_v2_gemv_a4_h2(
                    w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                    x2d.data_ptr(), out.data_ptr(), B, N, K, 0, st,
                )
        elif act_bits in (8, 16):
            xf8, xsc = rt.quant_fp8(x2d)
            rt.lib.trifp4_sm120_a8_forward(
                w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, bt, sk, st,
            )
        else:
            xf4, xsf = rt.quant_nvfp4(x2d)
            rt.lib.trifp4_sm120_a4_forward(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                xf4.data_ptr(), xsf.data_ptr(),
                out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, bt, sk, st,
            )
    else:
        if use_v2:
            assert rt.lib2 is not None
            if act_bits in (8, 16):
                if B == 1 and bt == 0:
                    xi, xs, _ = rt.quant_i8_perm_sm103(x2d, False)
                    rt.lib2.trifp4_v2_gemv_fast(
                        w_packed.data_ptr(), scales.data_ptr(), xi.data_ptr(), xs.data_ptr(),
                        0, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        B, N, K, sk, 0, st,
                    )
                elif B >= 256 and (N % 256 == 0) and bt == 0:
                    rt.lib2.trifp4_v2_2sm_bf16_forward(
                        w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st
                    )
                else:
                    rt.lib2.trifp4_v2_1sm_bf16_forward(
                        w_packed.data_ptr(), scales.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
                    )
            else:
                if B == 1 and scales_f16 is not None and bt == 0:
                    xi, xs, _ = rt.quant_i8_perm_sm103(x2d, False)
                    rt.lib2.trifp4_v2_gemv_fast(
                        w_packed.data_ptr(), scales_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(),
                        0, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        B, N, K, sk, 0, st,
                    )
                elif (K % 256 != 0) and scales_f16 is not None:
                    if B >= 256 and (N % 256 == 0) and bt == 0:
                        rt.lib2.trifp4_v2_2sm_bf16_forward(
                            w_packed.data_ptr(), scales_f16.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st
                        )
                    else:
                        rt.lib2.trifp4_v2_1sm_bf16_forward(
                            w_packed.data_ptr(), scales_f16.data_ptr(), x2d.data_ptr(), out.data_ptr(),
                            rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
                        )
                elif B >= 256 and (N % 256 == 0) and (K % 256 == 0) and bt == 0 and rt.is_sm103:
                    xf4, _, sfb = rt.quant_nvfp4_sm103_auto(x2d, need_swiz=True)
                    assert sfb is not None
                    rt.lib2.trifp4_v2_ultra_2sm_forward(
                        w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                        xf4.data_ptr(), sfb.data_ptr(), out.data_ptr(), B, N, K, 256, rt.ultra_u_warps, st,
                    )
                else:
                    xf4, xsf, _ = rt.quant_nvfp4_sm103_auto(x2d, need_swiz=False)
                    rt.lib2.trifp4_v2_1sm_a4_forward(
                        w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                        xf4.data_ptr(), xsf.data_ptr(), out.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(), B, N, K, bt, sk, st,
                    )
        else:
            if act_bits in (8, 16):
                xf8, xsc = rt.quant_fp8(x2d)
                rt.lib.trifp4_tcgen05_a8_forward(
                    w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                    out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    B, N, K, bt, sk, st,
                )
            else:
                xf4, xsf = rt.quant_nvfp4(x2d)
                rt.lib.trifp4_tcgen05_a4_forward(
                    w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                    xf4.data_ptr(), xsf.data_ptr(),
                    out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    B, N, K, bt, sk, st,
                )
    return out.view(*orig_shape[:-1], N)


@_trifp4_gemm_op.register_fake
def _trifp4_gemm_fake(x, w_packed, scales, alpha_row, act_bits=8, bt=0, sk=0, scales_f16=None):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def bifp4_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
    scales_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.subfp4.bifp4_gemm(x, w_packed, scales, alpha_row, act_bits, bt, sk, scales_f16)


def trifp4_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
    scales_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.subfp4.trifp4_gemm(x, w_packed, scales, alpha_row, act_bits, bt, sk, scales_f16)


@torch.library.custom_op("subfp4::bifp4_moe_gemm", mutates_args=())
def _bifp4_moe_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
    epilogue_relu2: bool = False,
    scales_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Auto-Dispatched Zero-Host-Sync `BiFP4` MoE GEMM (`sm_120a` RTX 5090 & `sm_103a` B300):
      - `sm_120a` v2: Direct `DP4A` MoE GEMV (`B<=2`), Grouped `B_T=2` `DP4A` MoE (`M<=E`),
        and Fused Tensor Core MoE MMA v2 (`M>E` or `A4`) with optional fused `ReLU^2` epilogue!
      - `sm_103a` v2: Direct-Indexed `Shared-LUT8` / `DP4A` MoE GEMV (`B<=4`, zero `moe_align`!),
        and `elect_one_sync()` `1SM` `tcgen05` `BF16` (`W1A16` lossless) / `A4` MoE (`B>=5`)!
      - 100% CUDA-Graph safe, zero host syncs, zero per-expert launch loops.
    """
    rt = SubFP4Runtime.get()
    assert expert_ids.ndim == 2, f"expert_ids must be [B, top_k], got {tuple(expert_ids.shape)}"
    B, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    M = B * top_k
    E, N = int(alpha_row.shape[0]), int(alpha_row.shape[1])
    K = int(x.shape[-1])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B_in = int(x2d.shape[0])
    top_k_div = 1 if input_is_expanded else top_k
    if input_is_expanded:
        assert B_in == M, f"input_is_expanded=True expects x rows={M}, got {B_in}"
    else:
        assert B_in == B, f"input_is_expanded=False expects x rows={B}, got {B_in}"

    eids_i32 = expert_ids.reshape(-1).to(dtype=torch.int32).contiguous()
    rw_ptr = 0
    if routing_weights is not None:
        rw_f32 = routing_weights.reshape(-1).to(dtype=torch.float32).contiguous()
        rw_ptr = rw_f32.data_ptr()

    out_exp = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    use_v2 = rt.use_v2 and (rt.lib2 is not None)
    use_v3 = rt.use_v3 and use_v2 and (os.environ.get("SUBFP4_USE_V3", "1") != "0")

    if rt.is_sm120:
        if use_v3 and act_bits == 4 and B >= 8 and bt == 0 and sk == 0 and (K % 256 == 0) and (N % 64 == 0):
            from .ops_moe_v3 import bifp4_moe_v3_dynamic_gemm
            bifp4_moe_v3_dynamic_gemm(
                rt, x2d, w_packed, scales, alpha_row, eids_i32, rw_ptr, out_exp,
                M, E, N, K, top_k_div, act_bits=4, epilogue_relu2=epilogue_relu2,
                scales_f16=scales_f16, bt_override=0, enable_sk=0,
            )
        elif use_v2 and act_bits in (8, 16) and B <= 2 and bt == 0:
            assert rt.lib2 is not None
            rt.ensure_i8_scratch(B_in, K)
            rt.lib2.fused_rmsnorm_quant_i8_gs128_v2(
                x2d.data_ptr(), 0, 0,
                rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
                B_in, K, ctypes.c_float(1e-6), 0, 0, 0, st,
            )
            rt.lib2.bifp4_moe_sm120_v2_gemv64_dp4a(
                w_packed.data_ptr(), scales.data_ptr(),
                rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
                eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                M, top_k_div, N, K, 1 if epilogue_relu2 else 0, st,
            )
        elif use_v2 and act_bits in (8, 16) and (bt in (2, 4) or (bt == 0 and M <= E)):
            assert rt.lib2 is not None
            bt_g = bt if bt in (2, 4) else 2
            rt.ensure_i8_scratch(B_in, K)
            rt.lib2.fused_rmsnorm_quant_i8_gs128_v2(
                x2d.data_ptr(), 0, 0,
                rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
                B_in, K, ctypes.c_float(1e-6), 0, 0, 0, st,
            )
            max_blocks = _moe_max_blocks(M, E, bt_g)
            rt.ensure_moe_scratch(max_blocks * bt_g, K)
            sids = rt._scratch["moe_sorted_ids"]
            bexp = rt._scratch["moe_block_experts"]
            nblk = rt._scratch["moe_num_blocks"]
            rt.ops.moe_align_block_size(
                eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_g, st
            )
            rt.lib2.bifp4_moe_sm120_v2_grouped_gemv64_dp4a(
                w_packed.data_ptr(), scales.data_ptr(),
                rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
                sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                max_blocks, top_k_div, N, K, bt_g, 1 if epilogue_relu2 else 0, st,
            )
        else:
            bt_use = _moe_select_bt(M, E, bt)
            max_blocks = _moe_max_blocks(M, E, bt_use)
            rt.ensure_scratch(B_in, K)
            rt.ensure_moe_scratch(max_blocks * bt_use, K)
            rt.ensure_tile_counters(max_blocks * (N // 64))
            sids = rt._scratch["moe_sorted_ids"]
            bexp = rt._scratch["moe_block_experts"]
            nblk = rt._scratch["moe_num_blocks"]
            rt.ops.moe_align_block_size(
                eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_use, st
            )
            if act_bits in (8, 16):
                xf8, xsc = rt.quant_fp8(x2d)
                if use_v2:
                    assert rt.lib2 is not None
                    rt.lib2.bifp4_moe_sm120_v2_a8_mma_forward(
                        w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                        sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        max_blocks, top_k_div, N, K, bt_use, sk, 1 if epilogue_relu2 else 0, st,
                    )
                else:
                    rt.lib.bifp4_moe_sm120_a8_forward(
                        w_packed.data_ptr(), scales.data_ptr(), xf8.data_ptr(), xsc.data_ptr(),
                        sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        max_blocks, top_k_div, N, K, bt_use, sk, st,
                    )
            else:
                xf4, xsf = rt.quant_nvfp4(x2d)
                if use_v2:
                    assert rt.lib2 is not None
                    rt.lib2.bifp4_moe_sm120_v2_a4_mma_forward(
                        w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                        xf4.data_ptr(), xsf.data_ptr(),
                        sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        max_blocks, top_k_div, N, K, bt_use, sk, 1 if epilogue_relu2 else 0, st,
                    )
                else:
                    rt.lib.bifp4_moe_sm120_a4_forward(
                        w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                        xf4.data_ptr(), xsf.data_ptr(),
                        sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr, out_exp.data_ptr(),
                        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                        max_blocks, top_k_div, N, K, bt_use, sk, st,
                    )
    else:
        if use_v2 and B <= 4 and bt == 0 and (act_bits in (8, 16) or scales_f16 is not None):
            assert rt.lib2 is not None
            s_f16 = scales_f16 if (act_bits == 4 and scales_f16 is not None) else scales
            rt.ensure_tile_counters(max(131072, M * (N // 128) * 2))
            if (not input_is_expanded) and top_k in (1, 2, 4) and routing_weights is None:
                rt.lib2.bifp4_v2_moe_lut8_e1(
                    w_packed.data_ptr(), s_f16.data_ptr(), x2d.data_ptr(), eids_i32.data_ptr(),
                    out_exp.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    B, top_k, N, K, 1 if epilogue_relu2 else 0, sk, st,
                )
            elif input_is_expanded and (not epilogue_relu2):
                rt.lib2.bifp4_v2_moe_lut8_e2(
                    w_packed.data_ptr(), s_f16.data_ptr(), x2d.data_ptr(),
                    eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                    rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    M, N, K, sk, st,
                )
            else:
                xi, xs, xu = rt.quant_i8_perm_sm103(x2d, True)
                rt.lib2.bifp4_v2_moe_gemv_fast(
                    w_packed.data_ptr(), s_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                    eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                    rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    M, top_k_div, N, K, 1 if epilogue_relu2 else 0, sk, st,
                )
        elif use_v3 and B >= 8 and bt == 0 and sk == 0 and (K % 256 == 0) and (
            act_bits == 4 or ((N % 256 == 0) and (M // max(1, min(M, E))) >= 128)
        ):
            from .ops_moe_v3 import bifp4_moe_v3_dynamic_gemm
            bifp4_moe_v3_dynamic_gemm(
                rt, x2d, w_packed, scales, alpha_row, eids_i32, rw_ptr, out_exp,
                M, E, N, K, top_k_div, act_bits=act_bits, epilogue_relu2=epilogue_relu2,
                scales_f16=scales_f16, bt_override=0, enable_sk=0,
            )
        elif use_v2:
            assert rt.lib2 is not None
            bt_use = _moe_select_bt_sm103_v2(M, E, bt, allow_256=False)
            max_blocks = _moe_max_blocks(M, E, bt_use)
            max_slots = max_blocks * bt_use
            rt.ensure_sm103_v2_moe_scratch(max_slots, K)
            rt.ensure_tile_counters(max_blocks * (N // 128))
            sids = rt._scratch["moe_sorted_ids"]
            bexp = rt._scratch["moe_block_experts"]
            nblk = rt._scratch["moe_num_blocks"]
            rt.ops.moe_align_block_size(
                eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_use, st
            )
            if act_bits in (8, 16) or ((K % 256 != 0) and scales_f16 is not None):
                s_bf = scales_f16 if (act_bits == 4 and scales_f16 is not None) else scales
                gx_bf = rt._scratch["v2_moe_x_bf16"][: max_slots * K].view(max_slots, K)
                rt.lib2.subfp4_v2_moe_gather_bf16(
                    x2d.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx_bf.data_ptr(),
                    max_slots, bt_use, top_k_div, K, st,
                )
                rt.lib2.bifp4_v2_moe_1sm_bf16_forward(
                    w_packed.data_ptr(), s_bf.data_ptr(), gx_bf.data_ptr(),
                    sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr,
                    out_exp.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    max_blocks, N, K, bt_use, 1 if epilogue_relu2 else 0, 0, sk, st,
                )
            else:
                gx4 = rt._scratch["moe_x_fp4"]
                gxsf = rt._scratch["moe_x_sf"]
                rt.lib2.subfp4_v2_moe_gather_quant_nvfp4(
                    x2d.data_ptr(), sids.data_ptr(), nblk.data_ptr(),
                    gx4.data_ptr(), gxsf.data_ptr(), max_slots, bt_use, top_k_div, K, st,
                )
                rt.lib2.bifp4_v2_moe_1sm_a4_forward(
                    w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                    gx4.data_ptr(), gxsf.data_ptr(),
                    sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr,
                    out_exp.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    max_blocks, N, K, bt_use, 1 if epilogue_relu2 else 0, 0, sk, st,
                )
        else:
            bt_use = _moe_select_bt(M, E, bt)
            max_blocks = _moe_max_blocks(M, E, bt_use)
            max_slots = max_blocks * bt_use
            rt.ensure_scratch(B_in, K)
            rt.ensure_moe_scratch(max_slots, K)
            rt.ensure_tile_counters(max_blocks * (N // 128))
            sids = rt._scratch["moe_sorted_ids"]
            bexp = rt._scratch["moe_block_experts"]
            nblk = rt._scratch["moe_num_blocks"]
            rt.ops.moe_align_block_size(
                eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_use, st
            )
            if act_bits in (8, 16):
                xf8, xsc = rt.quant_fp8(x2d)
                gx8 = rt._scratch["moe_x_fp8"]
                gxs = rt._scratch["moe_x_f8s"]
                rt.ops.moe_gather_fp8(
                    xf8.data_ptr(), xsc.data_ptr(), sids.data_ptr(), nblk.data_ptr(),
                    gx8.data_ptr(), gxs.data_ptr(), max_slots, bt_use, top_k_div, K, st,
                )
                rt.lib.bifp4_moe_tcgen05_a8_forward(
                    w_packed.data_ptr(), scales.data_ptr(), gx8.data_ptr(), gxs.data_ptr(),
                    sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr,
                    out_exp.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    max_blocks, N, K, bt_use, sk, st,
                )
            else:
                xf4, xsf = rt.quant_nvfp4(x2d)
                gx4 = rt._scratch["moe_x_fp4"]
                gxsf = rt._scratch["moe_x_sf"]
                rt.ops.moe_gather_nvfp4(
                    xf4.data_ptr(), xsf.data_ptr(), sids.data_ptr(), nblk.data_ptr(),
                    gx4.data_ptr(), gxsf.data_ptr(), max_slots, bt_use, top_k_div, K, st,
                )
                rt.lib.bifp4_moe_tcgen05_a4_forward(
                    w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                    gx4.data_ptr(), gxsf.data_ptr(),
                    sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_ptr,
                    out_exp.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    max_blocks, N, K, bt_use, sk, st,
                )

    if reduce_topk:
        out_red = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        rt.ops.moe_weighted_reduce_bf16(out_exp.data_ptr(), 0, 0, out_red.data_ptr(), B, top_k, N, st)
        return out_red
    return out_exp.view(B, top_k, N)


@_bifp4_moe_gemm_op.register_fake
def _bifp4_moe_gemm_fake(
    x, w_packed, scales, alpha_row, expert_ids,
    routing_weights=None, input_is_expanded=False, reduce_topk=False,
    act_bits=8, bt=0, sk=0, epilogue_relu2=False, scales_f16=None,
):
    B, top_k = expert_ids.shape[0], expert_ids.shape[1]
    N = alpha_row.shape[1]
    if reduce_topk:
        return torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    return torch.empty((B, top_k, N), dtype=torch.bfloat16, device=x.device)


def bifp4_moe_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    act_bits: int = 8,
    bt: int = 0,
    sk: int = 0,
    epilogue_relu2: bool = False,
    scales_f16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.subfp4.bifp4_moe_gemm(
        x, w_packed, scales, alpha_row, expert_ids,
        routing_weights, input_is_expanded, reduce_topk,
        act_bits, bt, sk, epilogue_relu2, scales_f16,
    )


from .ops_trifp4_moe import (  # noqa: E402
    SubFP4TriMoERuntime,
    pack_trifp4_moe,
    trifp4_moe_gemm,
    trifp4_moe_grouped_gemm,
    trifp4_moe_grouped_gemm_ko,
)


# =============================================================================
# Unified `SubFP4 v2` Fused Helpers (RMSNorm, Gate+Up+SwiGLU, Q4/FP8 lm_head, MoE FFN)
# =============================================================================
def fused_rmsnorm_bifp4_gemv(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Fused `[Add +] RMSNorm -> BiFP4` linear layer (`sm_120a` & `sm_103a` auto-dispatch)."""
    rt = SubFP4Runtime.get()
    x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    N = int(alpha_row.shape[0])
    st = torch.cuda.current_stream().cuda_stream
    if rt.is_sm120 and rt.lib2 is not None and B <= 2:
        rt.ensure_i8_scratch(B, K)
        out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        rt.lib2.fused_rmsnorm_quant_i8_gs128_v2(
            x2d.data_ptr(), residual.data_ptr() if residual is not None else 0, norm_w.data_ptr(),
            rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
            B, K, ctypes.c_float(eps), 1, 0, 0, st,
        )
        rt.lib2.bifp4_sm120_v2_gemv64_a8_dp4a(
            w_packed.data_ptr(), scales.data_ptr(),
            rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
            out.data_ptr(), rt.gemv_sk_partials.data_ptr(), rt.gemv_counters.data_ptr(),
            B, N, K, 0, 0, st,
        )
        return out.view(*x.shape[:-1], N)
    if (not rt.is_sm120) and rt.lib2 is not None and B == 1:
        rt.ensure_sm103_v2_scratch(B, K)
        out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        xi, xs, xu = rt._scratch["v2_x_i8_perm"], rt._scratch["v2_x_i8_sc"], rt._scratch["v2_x_i8_sum"]
        rt.lib2.subfp4_v2_rmsnorm_quant_i8_perm(
            x2d.data_ptr(), residual.data_ptr() if residual is not None else 0, norm_w.data_ptr(),
            xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            B, K, ctypes.c_float(eps), 1, 0, 1, st,
        )
        rt.lib2.bifp4_v2_gemv_fast(
            w_packed.data_ptr(), scales.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
            0, out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            B, N, K, 0, 0, st,
        )
        return out.view(*x.shape[:-1], N)
    xf = x2d.float() + (residual.reshape(-1, K).float() if residual is not None else 0.0)
    x_norm = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()).to(torch.bfloat16)
    return bifp4_gemm(x_norm, w_packed, scales, alpha_row, act_bits=8).view(*x.shape[:-1], N)


def fused_gateup_swiglu_gemv(
    x: torch.Tensor,
    w_gu_packed: torch.Tensor,
    s_gu: torch.Tensor,
    alpha_gu: torch.Tensor,
    mode: str = "bifp4",
) -> torch.Tensor:
    """Fused `Gate + Up + SwiGLU` reading `x` once (`sm_120a` `B<=2` & `sm_103a` `B==1`, auto-fallback for `B>2`)."""
    rt = SubFP4Runtime.get()
    x2d = x.reshape(-1, x.shape[-1]).to(dtype=torch.bfloat16).contiguous()
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    Dff = int(alpha_gu.shape[0]) // 2
    st = torch.cuda.current_stream().cuda_stream
    if rt.is_sm120 and rt.lib2 is not None and B <= 2:
        rt.ensure_i8_scratch(B, max(K, Dff))
        out = torch.empty((B, Dff), dtype=torch.bfloat16, device=x.device)
        rt.lib2.quantize_bf16_to_i8_gs128_v2(
            x2d.data_ptr(), rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(), B, K, st
        )
        if mode == "bifp4":
            rt.lib2.fused_gateup_act_qi8_bifp4_dp4a(
                w_gu_packed.data_ptr(), s_gu.data_ptr(),
                rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
                out.data_ptr(), 0, 0, 0, rt.gemv_sk_partials.data_ptr(), rt.gemv_counters.data_ptr(),
                B, Dff, K, 0, 0, 0, st,
            )
        else:
            rt.lib2.fused_gateup_act_qi8_trifp4_dp4a(
                w_gu_packed.data_ptr(), s_gu.data_ptr(),
                rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(),
                out.data_ptr(), 0, 0, 0, rt.gemv_sk_partials.data_ptr(), rt.gemv_counters.data_ptr(),
                B, Dff, K, 0, 0, 0, st,
            )
        return out.view(*x.shape[:-1], Dff)
    if (not rt.is_sm120) and rt.lib2 is not None and B == 1:
        out = torch.empty((B, Dff), dtype=torch.bfloat16, device=x.device)
        xi, xs, xu = rt.quant_i8_perm_sm103(x2d, mode == "bifp4")
        if mode == "bifp4":
            rt.lib2.bifp4_v2_gemv_swiglu_fast(
                w_gu_packed.data_ptr(), s_gu.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, Dff, K, 0, st,
            )
        else:
            rt.lib2.trifp4_v2_gemv_swiglu_fast(
                w_gu_packed.data_ptr(), s_gu.data_ptr(), xi.data_ptr(), xs.data_ptr(),
                out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, Dff, K, 0, st,
            )
        return out.view(*x.shape[:-1], Dff)
    gu = (
        bifp4_gemm(x2d, w_gu_packed, s_gu, alpha_gu, act_bits=8)
        if mode == "bifp4"
        else trifp4_gemm(x2d, w_gu_packed, s_gu, alpha_gu, act_bits=8)
    )
    out = torch.empty((B, Dff), dtype=torch.bfloat16, device=x.device)
    rt.ops.gated_act_bf16(gu.data_ptr(), out.data_ptr(), B, Dff, 0, st)
    return out.view(*x.shape[:-1], Dff)


def pack_lm_head_q4(w_bf16: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Pack BF16 `lm_head` `[V, D]` into `4.125 bpw` Q4 (`sm_120a` native fast GEMV; BF16 fallback on `sm_103a`)."""
    rt = SubFP4Runtime.get()
    w = w_bf16.to(device="cuda", dtype=torch.bfloat16).contiguous()
    V, D = int(w.shape[0]), int(w.shape[1])
    if rt.is_sm120 and rt.lib2 is not None:
        w_q4 = torch.empty((V, D // 32, 4), dtype=torch.int32, device="cuda")
        s_q4 = torch.empty((V, D // 128), dtype=torch.float16, device="cuda")
        st = torch.cuda.current_stream().cuda_stream
        rt.lib2.pack_lm_head_q4(w.data_ptr(), w_q4.data_ptr(), s_q4.data_ptr(), V, D, st)
        return {"weight": w_q4, "scales": s_q4, "V": V, "D": D, "format": "q4_sm120"}
    return {"weight": w, "scales": torch.ones(V, dtype=torch.float32, device="cuda"), "V": V, "D": D, "format": "bf16"}


def pack_lm_head_fp8(w_bf16: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Pack BF16 `lm_head` `[V, D]` into row-scaled FP8 E4M3 (`sm_120a` fast GEMV & `torch._scaled_mm` on Blackwell)."""
    rt = SubFP4Runtime.get()
    w = w_bf16.to(device="cuda", dtype=torch.bfloat16).contiguous()
    V, D = int(w.shape[0]), int(w.shape[1])
    if rt.is_sm120 and rt.lib2 is not None:
        w_fp8 = torch.empty((V, D), dtype=torch.uint8, device="cuda")
        s_row = torch.empty((V,), dtype=torch.float32, device="cuda")
        st = torch.cuda.current_stream().cuda_stream
        rt.lib2.pack_lm_head_fp8(w.data_ptr(), w_fp8.data_ptr(), s_row.data_ptr(), V, D, st)
        return {"weight": w_fp8, "scales": s_row, "V": V, "D": D, "format": "fp8"}
    s_row = (w.float().abs().amax(dim=-1).clamp(min=1e-7) / 448.0).contiguous()
    w_fp8 = (w.float() / s_row.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    return {"weight": w_fp8, "scales": s_row, "V": V, "D": D, "format": "fp8"}


def subfp4_lm_head_q4(
    x: torch.Tensor,
    packed: Dict[str, torch.Tensor],
    r_add: Optional[torch.Tensor] = None,
    norm_w: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
    do_norm: bool = False,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rt = SubFP4Runtime.get()
    V, D = int(packed["V"]), int(packed["D"])
    x2d = x.reshape(-1, D).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    if packed.get("format") != "q4_sm120" or (not rt.is_sm120) or rt.lib2 is None:
        if do_norm:
            xf = x2d.float() + (r_add.reshape(-1, D).float() if r_add is not None else 0.0)
            x2d = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (norm_w.float() if norm_w is not None else 1.0)).to(torch.bfloat16)
        res = torch.nn.functional.linear(x2d, packed["weight"])
        if out is not None:
            out.copy_(res)
            return out
        return res
    y = out if out is not None else torch.empty((B, V), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    if B <= 2:
        rt.lib2.subfp4_lm_head_q4_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            x2d.data_ptr(),
            r_add.data_ptr() if (do_norm and r_add is not None) else 0,
            norm_w.data_ptr() if (do_norm and norm_w is not None) else 0,
            y.data_ptr(), B, V, D, ctypes.c_float(eps), 1 if do_norm else 0, st,
        )
    else:
        rt.ensure_i8_scratch(B, D)
        rt.lib2.fused_rmsnorm_quant_i8_gs128_v2(
            x2d.data_ptr(), r_add.data_ptr() if r_add is not None else 0,
            norm_w.data_ptr() if norm_w is not None else 0,
            rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(), rt.x_i8_sum.data_ptr(),
            B, D, ctypes.c_float(eps), 1 if do_norm else 0, 0, 0, st,
        )
        rt.lib2.subfp4_lm_head_q4_dp4a_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            rt.x_i8.data_ptr(), rt.x_i8_sc.data_ptr(),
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
    rt = SubFP4Runtime.get()
    V, D = int(packed["V"]), int(packed["D"])
    x2d = x.reshape(-1, D).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    y = out if out is not None else torch.empty((B, V), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    if rt.is_sm120 and rt.lib2 is not None and B <= 2:
        rt.lib2.subfp4_lm_head_fp8_forward(
            packed["weight"].data_ptr(), packed["scales"].data_ptr(),
            x2d.data_ptr(), r_add.data_ptr() if r_add is not None else 0,
            norm_w.data_ptr() if norm_w is not None else 0,
            y.data_ptr(), B, V, D, ctypes.c_float(eps), 1 if do_norm else 0, st,
        )
        return y
    if do_norm:
        xf = x2d.float() + (r_add.reshape(-1, D).float() if r_add is not None else 0.0)
        rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        x2d = (xf * rrms * (norm_w.float() if norm_w is not None else 1.0)).to(torch.bfloat16)
    x_sc = x2d.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-7) / 448.0
    x_f8 = (x2d.float() / x_sc).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    w_f8 = packed["weight"].view(torch.float8_e4m3fn)
    res = torch._scaled_mm(
        x_f8, w_f8.t(), scale_a=x_sc, scale_b=packed["scales"].view(1, V), out_dtype=torch.bfloat16
    )
    if out is not None:
        out.copy_(res)
        return out
    return res


def bifp4_moe_ffn(
    x_norm: torch.Tensor,
    e1: Dict[str, torch.Tensor],
    e2: Dict[str, torch.Tensor],
    expert_ids: torch.Tensor,
    routing_weights: torch.Tensor,
    shared_out: Optional[torch.Tensor] = None,
    act_bits: int = 8,
    eps: float = 1e-6,
    bt: int = 0,
) -> torch.Tensor:
    """
    Complete Zero-Host-Sync Fused `BiFP4` MoE v2 Expert FFN (`W_up + ReLU^2 + RMSNorm + W_down + WeightedReduce`):
      - `sm_120a`: Auto-dispatched `DP4A` GEMV (`B<=2`), Grouped `B_T=2` (`M<=E`), or Tensor Core MoE MMA (`M>E`).
      - `sm_103a`: `Shared-LUT8` direct MoE (`B<=4, top_k in {1,2,4}`) / `DP4A` (`B<=4`) or
        Sorted-Slot `1SM tcgen05` `BF16` (`W1A16`) / `A4` MoE (`B>=5`, eliminating `moe_gather` #2!).
    """
    rt = SubFP4Runtime.get()
    B, top_k = int(expert_ids.shape[0]), int(expert_ids.shape[1])
    M = B * top_k
    E, d_ff_e = int(e1["alpha_row"].shape[0]), int(e1["alpha_row"].shape[1])
    D = int(x_norm.shape[-1])
    st = torch.cuda.current_stream().cuda_stream
    sh_p = shared_out.data_ptr() if shared_out is not None else 0

    if (not rt.is_sm120) and rt.use_v2 and rt.lib2 is not None:
        eids_i32 = expert_ids.reshape(-1).to(dtype=torch.int32).contiguous()
        rw_f32 = routing_weights.reshape(-1).to(dtype=torch.float32).contiguous()
        out = torch.empty((B, D), dtype=torch.bfloat16, device=x_norm.device)
        s1_f16 = e1.get("scales_f16", e1.get("s_a8", e1["scales"]))
        s2_f16 = e2.get("scales_f16", e2.get("s_a8", e2["scales"]))
        if B <= 4 and bt == 0 and (act_bits in (8, 16) or ("scales_f16" in e1) or ("s_a8" in e1)):
            rt.ensure_sm103_v2_moe_scratch(M, max(D, d_ff_e))
            rt.ensure_tile_counters(max(131072, M * (max(D, d_ff_e) // 128) * 2))
            e1_out = rt._scratch["v2_moe_e1_sorted"][: M * d_ff_e].view(M, d_ff_e)
            e2_out = rt._scratch["v2_moe_x_bf16"][: M * D].view(M, D)
            if top_k in (1, 2, 4):
                rt.lib2.bifp4_v2_moe_lut8_e1(
                    e1["weight"].data_ptr(), s1_f16.data_ptr(), x_norm.data_ptr(), eids_i32.data_ptr(),
                    e1_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    B, top_k, d_ff_e, D, 1, 0, st,
                )
                rt.lib2.subfp4_v2_rmsnorm_only_bf16(e1_out.data_ptr(), M, d_ff_e, ctypes.c_float(eps), st)
                rt.lib2.bifp4_v2_moe_lut8_e2(
                    e2["weight"].data_ptr(), s2_f16.data_ptr(), e1_out.data_ptr(),
                    eids_i32.data_ptr(), rw_f32.data_ptr(), e2_out.data_ptr(),
                    rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    M, D, d_ff_e, 0, st,
                )
            else:
                xi, xs, xu = rt.quant_i8_perm_sm103(x_norm, True)
                rt.lib2.bifp4_v2_moe_gemv_fast(
                    e1["weight"].data_ptr(), s1_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                    eids_i32.data_ptr(), 0, e1_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    M, top_k, d_ff_e, D, 1, 0, st,
                )
                rt.ensure_sm103_v2_scratch(M, d_ff_e)
                xi, xs, xu = rt._scratch["v2_x_i8_perm"], rt._scratch["v2_x_i8_sc"], rt._scratch["v2_x_i8_sum"]
                rt.lib2.subfp4_v2_rmsnorm_quant_i8_perm(
                    e1_out.data_ptr(), 0, 0, xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                    M, d_ff_e, ctypes.c_float(eps), 1, 0, 1, st,
                )
                rt.lib2.bifp4_v2_moe_gemv_fast(
                    e2["weight"].data_ptr(), s2_f16.data_ptr(), xi.data_ptr(), xs.data_ptr(), xu.data_ptr(),
                    eids_i32.data_ptr(), rw_f32.data_ptr(), e2_out.data_ptr(),
                    rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                    M, 1, D, d_ff_e, 0, 0, st,
                )
            rt.ops.moe_weighted_reduce_bf16(e2_out.data_ptr(), 0, sh_p, out.data_ptr(), B, top_k, D, st)
            return out

        bt_use = _moe_select_bt_sm103_v2(M, E, bt, allow_256=False)
        max_blk = _moe_max_blocks(M, E, bt_use)
        max_slots = max_blk * bt_use
        rt.ensure_sm103_v2_moe_scratch(max_slots, max(D, d_ff_e))
        rt.ensure_tile_counters(max_blk * (max(D, d_ff_e) // 128))
        sids = rt._scratch["moe_sorted_ids"]
        bexp = rt._scratch["moe_block_experts"]
        nblk = rt._scratch["moe_num_blocks"]
        e1_sorted = rt._scratch["v2_moe_e1_sorted"][: max_slots * d_ff_e].view(max_slots, d_ff_e)
        e2_out = rt._scratch["v2_moe_x_bf16"][: M * D].view(M, D)
        rt.ops.moe_align_block_size(eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, bt_use, st)
        if act_bits in (8, 16):
            gx_bf = rt._scratch["v2_moe_x_bf16"][: max_slots * D].view(max_slots, D)
            rt.lib2.subfp4_v2_moe_gather_bf16(x_norm.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx_bf.data_ptr(), max_slots, bt_use, top_k, D, st)
            rt.lib2.bifp4_v2_moe_1sm_bf16_forward(
                e1["weight"].data_ptr(), s1_f16.data_ptr(), gx_bf.data_ptr(),
                sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), 0,
                e1_sorted.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                max_blk, d_ff_e, D, bt_use, 1, 1, 0, st,
            )
            rt.lib2.subfp4_v2_rmsnorm_sorted_bf16(e1_sorted.data_ptr(), sids.data_ptr(), nblk.data_ptr(), max_slots, bt_use, d_ff_e, ctypes.c_float(eps), st)
            rt.lib2.bifp4_v2_moe_1sm_bf16_forward(
                e2["weight"].data_ptr(), s2_f16.data_ptr(), e1_sorted.data_ptr(),
                sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_f32.data_ptr(),
                e2_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                max_blk, D, d_ff_e, bt_use, 0, 0, 0, st,
            )
        else:
            gx4, gxsf = rt._scratch["moe_x_fp4"], rt._scratch["moe_x_sf"]
            rt.lib2.subfp4_v2_moe_gather_quant_nvfp4(x_norm.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx4.data_ptr(), gxsf.data_ptr(), max_slots, bt_use, top_k, D, st)
            rt.lib2.bifp4_v2_moe_1sm_a4_forward(
                e1["weight"].data_ptr(), e1["scales"].data_ptr(), e1["alpha_row"].data_ptr(),
                gx4.data_ptr(), gxsf.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), 0,
                e1_sorted.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                max_blk, d_ff_e, D, bt_use, 1, 1, 0, st,
            )
            rt.lib2.subfp4_v2_rmsnorm_sorted_nvfp4(e1_sorted.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx4.data_ptr(), gxsf.data_ptr(), max_slots, bt_use, d_ff_e, ctypes.c_float(eps), st)
            rt.lib2.bifp4_v2_moe_1sm_a4_forward(
                e2["weight"].data_ptr(), e2["scales"].data_ptr(), e2["alpha_row"].data_ptr(),
                gx4.data_ptr(), gxsf.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), rw_f32.data_ptr(),
                e2_out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                max_blk, D, d_ff_e, bt_use, 0, 0, 0, st,
            )
        rt.ops.moe_weighted_reduce_bf16(e2_out.data_ptr(), 0, sh_p, out.data_ptr(), B, top_k, D, st)
        return out

    # sm_120a (or sm_103a v1 fallback) path
    h = bifp4_moe_gemm(
        x_norm, e1["weight"], e1["scales"], e1["alpha_row"], expert_ids,
        input_is_expanded=False, reduce_topk=False, act_bits=act_bits, bt=bt, epilogue_relu2=True,
    )
    h2 = h.reshape(M, d_ff_e)
    hf = h2.float()
    h_norm = (hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(torch.bfloat16)
    out = bifp4_moe_gemm(
        h_norm, e2["weight"], e2["scales"], e2["alpha_row"], expert_ids,
        routing_weights=routing_weights, input_is_expanded=True, reduce_topk=True,
        act_bits=act_bits, bt=bt,
    )
    if shared_out is not None:
        out = out + shared_out
    return out


class SubFP4Linear(nn.Module):
    """Drop-in PyTorch nn.Module for 1-bit (`BiFP4`) and 1.58-bit (`TriFP4`) Blackwell Tensor Core linear layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        mode: str = "bifp4",
        act_bits: int = 8,
        bias: bool = False,
        hybrid_prefill_threshold: int = 128,
    ) -> None:
        super().__init__()
        assert mode in ("bifp4", "trifp4"), f"mode must be 'bifp4' or 'trifp4', got {mode}"
        assert act_bits in (4, 8, 16), f"act_bits must be 4, 8, or 16, got {act_bits}"
        self.in_features = in_features
        self.out_features = out_features
        self.mode = mode
        self.act_bits = act_bits
        self.hybrid_prefill_threshold = hybrid_prefill_threshold
        self.register_buffer("w_packed", None)
        self.register_buffer("scales", None)
        self.register_buffer("scales_f16", None)
        self.register_buffer("alpha_row", None)
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16)) if bias else None

    @classmethod
    def from_quantized(
        cls,
        codes_i8: torch.Tensor,
        scales_f16: torch.Tensor,
        mode: str = "bifp4",
        act_bits: int = 8,
        bias: Optional[torch.Tensor] = None,
    ) -> "SubFP4Linear":
        N, K = codes_i8.shape
        mod = cls(K, N, mode=mode, act_bits=act_bits, bias=(bias is not None))
        packed = (
            pack_bifp4(codes_i8, scales_f16, act_bits=act_bits)
            if mode == "bifp4"
            else pack_trifp4(codes_i8, scales_f16, act_bits=act_bits)
        )
        mod.w_packed = packed["weight"]
        mod.scales = packed["scales"]
        mod.scales_f16 = packed.get("scales_f16") if act_bits == 4 else None
        mod.alpha_row = packed["alpha_row"]
        if bias is not None:
            mod.bias = nn.Parameter(bias.to(dtype=torch.bfloat16, device=codes_i8.device))
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rt = SubFP4Runtime.get()
        n_tokens = int(x.numel() // x.shape[-1])
        if (
            self.hybrid_prefill_threshold > 0
            and n_tokens >= self.hybrid_prefill_threshold
            and self.act_bits in (8, 16)
            and rt.is_sm120
        ):
            w_dq = rt._scratch.get("dq_bf16")
            need = self.out_features * self.in_features
            if w_dq is None or w_dq.numel() < need:
                w_dq = torch.empty(need, dtype=torch.bfloat16, device=x.device)
                rt._scratch["dq_bf16"] = w_dq
            w_view = w_dq[:need].view(self.out_features, self.in_features)
            st = torch.cuda.current_stream().cuda_stream
            if self.mode == "bifp4":
                rt.lib.bifp4_dequant_sm120_a8_to_bf16(
                    self.w_packed.data_ptr(), self.scales.data_ptr(), w_view.data_ptr(),
                    self.out_features, self.in_features, st,
                )
            else:
                rt.lib.trifp4_dequant_sm120_a8_to_bf16(
                    self.w_packed.data_ptr(), self.scales.data_ptr(), w_view.data_ptr(),
                    self.out_features, self.in_features, st,
                )
            return torch.nn.functional.linear(x.to(torch.bfloat16), w_view, self.bias)

        if self.mode == "bifp4":
            y = bifp4_gemm(x, self.w_packed, self.scales, self.alpha_row, self.act_bits, 0, 0, self.scales_f16)
        else:
            y = trifp4_gemm(x, self.w_packed, self.scales, self.alpha_row, self.act_bits, 0, 0, self.scales_f16)
        if self.bias is not None:
            y = y + self.bias
        return y


# =============================================================================
# SubFP4 v0.4.0 — Additive `E8-SubFP4` Dense & Fused MoE Re-Exports
# =============================================================================
from .ops_e8 import (  # noqa: E402,F401
    SubFP4E8Linear,
    SubFP4E8MoERuntime,
    SubFP4E8Runtime,
    e8_dequant,
    e8_gemm,
    e8_moe_dequant,
    e8_moe_gemm,
    e8_moe_grouped_gemm,
    e8_moe_grouped_gemm_ko,
    pack_e8,
    pack_e8_moe,
    rht128_forward,
)
