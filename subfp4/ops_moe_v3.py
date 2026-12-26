"""
SubFP4 v0.3 — Persistent Stream-K `GROUPED_CONTIGUOUS` & Dynamic-Routed `BiFP4` MoE Runtime
===========================================================================================
Clean Python binding & auto-tuner for `subfp4/csrc/subfp4_moe_v3_streamk.cu`:
  - `sm_120a` (RTX 5090): Wide `(128x128 / 128x64 / 128x32 / 64x16 / 64x8)` persistent Stream-K
    `mma.sync.m16n8k64.kind::mxf4nvf4` with `ldmatrix.x4`, 3-stage `cp.async`, and `STG.128` epilogue.
  - `sm_103a` (B300): Persistent Stream-K `2SM SM103_MXF4_ULTRA` (`K=96`, `256 x {32,64,128,256}`),
    persistent Stream-K `1SM tcgen05 A4` (`128 x {8,16,32,64,128}`), and persistent Stream-K
    `2SM` Lossless `BF16` (`W1A16`/`A8`) `tcgen05` MoE!

100% compatible with existing `pack_bifp4_moe` weights (`GS=128`, `1.063 bpw`, zero repacking!).
Zero host syncs, 100% CUDA-Graph safe.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
CUTLASS_CANDIDATES = (
    os.environ.get("CUTLASS_PATH", ""),
    "/opt/pytorch/fuser/third_party/cutlass/include",
    "/opt/pytorch/ao/third_party/cutlass/include",
    "/usr/local/include/cutlass",
)


def _find_cutlass_include() -> str:
    for cand in CUTLASS_CANDIDATES:
        if cand and (Path(cand) / "cute/arch/mma_sm100_umma.hpp").exists():
            return cand
    for cand in CUTLASS_CANDIDATES:
        if cand and Path(cand).exists():
            return cand
    return "/opt/pytorch/fuser/third_party/cutlass/include"


def _compile_v3_cached(arch: str, verbose_ptxas: bool = False) -> Tuple[ctypes.CDLL, str]:
    cu_path = CSRC_DIR / "subfp4_moe_v3_streamk.cu"
    is_sm120 = arch.startswith("120")
    if is_sm120:
        extra_flags = ["-DSUBFP4_ARCH_SM120"]
    else:
        cutlass_inc = _find_cutlass_include()
        extra_flags = ["-DSUBFP4_ARCH_SM103", "--use_fast_math", f"-I{cutlass_inc}", "-lcuda"]
    if verbose_ptxas:
        extra_flags = [*extra_flags, "-Xptxas=-v"]

    from .ops_e8 import _compute_so_build_key, get_private_so_cache_dir

    build_key = _compute_so_build_key([cu_path], arch, extra_flags)
    cache_dir = get_private_so_cache_dir()
    so_path = cache_dir / f"libsubfp4_moe_v3_streamk_{arch}_{build_key}.so"
    ptxas_log = cache_dir / f"libsubfp4_moe_v3_streamk_{arch}_{build_key}.ptxas.txt"

    log_txt = ""
    if not so_path.exists():
        tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
        cmd = [
            "nvcc", "-O3",
            "-gencode", f"arch=compute_{arch},code=sm_{arch}",
            "--shared", "-Xcompiler", "-fPIC",
            str(cu_path), *extra_flags, "-o", str(tmp_so),
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        log_txt = (p.stderr or "") + (p.stdout or "")
        if p.returncode != 0:
            raise RuntimeError(f"nvcc failed for subfp4_moe_v3_streamk.cu (sm_{arch}):\n{log_txt[-4000:]}")
        os.replace(tmp_so, so_path)
        if verbose_ptxas:
            ptxas_log.write_text(log_txt, encoding="utf-8")
    elif ptxas_log.exists():
        log_txt = ptxas_log.read_text(encoding="utf-8")
    return ctypes.CDLL(str(so_path)), log_txt


def select_v3_tile_sm120(M: int, E: int, N: int, mt_override: int = 0) -> int:
    """Locked Iter-3 `sm_120a` (RTX 5090) heuristic: `128x32` 4-CTA/SM (`680` CTAs) won 12/12 MoE cells."""
    if mt_override in (8, 16, 32, 64):
        if mt_override >= 32 and (N % 128 != 0):
            return 16
        return mt_override
    if N % 128 != 0:
        return 16
    return 32


def select_v3_tile_sm103(M: int, E: int, N: int, nt_override: int = 0, use_2sm_override: int = -1) -> Tuple[int, bool]:
    """Locked Iter-4 `sm_103a` (B300) heuristic: `(N_T, use_2sm)` using TMA-W `1SM_4x/2x` & `2SM_ULTRA`."""
    can_2sm = (N % 256 == 0)
    if nt_override in (8, 16, 32, 64, 128, 256):
        nt = nt_override
        if use_2sm_override == 1 and can_2sm and nt >= 16:
            return nt, True
        if use_2sm_override == 0 and nt <= 64:
            return nt, False
        return nt, (can_2sm and nt >= 128)

    active_est = max(1, min(M, E))
    avg = (M + active_est - 1) // active_est
    if avg <= 5:
        return 8, False
    if avg <= 32:
        return 32, False
    if avg <= 112 or (not can_2sm):
        return 64, False
    return 128, True


def _max_grouped_tiles(M: int, E: int, mt: int) -> int:
    if M <= 0:
        return 1
    a_max = min(M, E)
    return a_max + (M - a_max) // mt


class SubFP4MoEV3Runtime:
    """Singleton CUDA runtime for SubFP4 v0.3 Persistent Stream-K MoE kernels."""

    _inst: Optional["SubFP4MoEV3Runtime"] = None

    @classmethod
    def get(cls, verbose_ptxas: bool = False) -> "SubFP4MoEV3Runtime":
        if cls._inst is None:
            cls._inst = cls(verbose_ptxas=verbose_ptxas)
        return cls._inst

    def __init__(self, verbose_ptxas: bool = False) -> None:
        major, minor = torch.cuda.get_device_capability(0)
        if major >= 12:
            self.arch = "120a"
        elif major == 10 and minor >= 3:
            self.arch = "103a"
        elif major == 10:
            self.arch = "100a"
        else:
            raise RuntimeError(f"SubFP4 v0.3 requires Blackwell (sm_120a / sm_103a), got sm_{major}{minor}")

        self.is_sm120 = self.arch.startswith("120")
        self.is_sm103 = self.arch.startswith("103")
        self.num_sms = int(torch.cuda.get_device_properties(0).multi_processor_count)
        self.num_clusters = self.num_sms // 2

        self.lib, self.ptxas_log = _compile_v3_cached(self.arch, verbose_ptxas=verbose_ptxas)
        self._bind()

        # Pre-allocated CUDA-Graph-safe scratch buffers
        self._bufs: Dict[str, torch.Tensor] = {}
        # Stream-K partials (~48 MB): covers 4x/2x sm_120a (680 CTAs), 4x 1SM sm_103a (592 CTAs), and 2SM (74 clusters x 256x128)
        max_p_elems = max(12 * 1024 * 1024, (4 * self.num_sms * 128 * 128) if self.is_sm120 else (4 * self.num_clusters * 256 * 128))
        self.sk_partials = torch.empty(max_p_elems, dtype=torch.float32, device="cuda")
        self.tile_counters = torch.zeros(max(8192, 16 * self.num_sms), dtype=torch.int32, device="cuda")
        self.ensure_tile_scratch(8192)
        self.ensure_act_scratch(32768, 4096, 2048)

    def _bind(self) -> None:
        L = self.lib
        L.subfp4_v3_build_grouped_tiles.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        if self.is_sm120:
            L.subfp4_v3_quant_nvfp4_sm120.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            L.subfp4_v3_moe_gather_quant_nvfp4_sm120.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            L.bifp4_moe_v3_streamk_sm120_a4.argtypes = [ctypes.c_void_p] * 14 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
        else:
            L.subfp4_v3_quant_nvfp4_grouped_swiz_sm103.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            L.bifp4_moe_v3_streamk_2sm_ultra_sm103.argtypes = (
                [ctypes.c_void_p] * 5 + [ctypes.c_int] + [ctypes.c_void_p] * 9 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
            )
            L.bifp4_moe_v3_streamk_1sm_a4_sm103.argtypes = (
                [ctypes.c_void_p] * 5 + [ctypes.c_int] + [ctypes.c_void_p] * 9 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
            )
            L.bifp4_moe_v3_streamk_2sm_bf16_sm103.argtypes = (
                [ctypes.c_void_p] * 3 + [ctypes.c_int] + [ctypes.c_void_p] * 9 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
            )

    def ensure_tile_scratch(self, max_tiles: int) -> None:
        cur = self._bufs.get("tile_expert")
        if cur is None or cur.numel() < max_tiles:
            cap = max(max_tiles, 4096)
            self._bufs["tile_expert"] = torch.empty(cap, dtype=torch.int32, device="cuda")
            self._bufs["tile_row_start"] = torch.empty(cap, dtype=torch.int32, device="cuda")
            self._bufs["tile_row_count"] = torch.empty(cap, dtype=torch.int32, device="cuda")
            self._bufs["num_active_tiles"] = torch.zeros(1, dtype=torch.int32, device="cuda")

    def ensure_act_scratch(self, max_rows: int, max_k: int, max_tiles: int, sfb_blks: int = 2) -> None:
        need_fp4 = max_rows * (max_k // 2)
        cur = self._bufs.get("x_fp4")
        if cur is None or cur.numel() < need_fp4:
            self._bufs["x_fp4"] = torch.empty(need_fp4, dtype=torch.uint8, device="cuda")
            self._bufs["x_sf"] = torch.empty(max_rows * (max_k // 16), dtype=torch.uint8, device="cuda")
        if not self.is_sm120:
            need_sfb = max_tiles * max(1, max_k // 256) * sfb_blks * 512
            cs = self._bufs.get("sfb_swiz")
            if cs is None or cs.numel() < need_sfb:
                self._bufs["sfb_swiz"] = torch.empty(need_sfb, dtype=torch.int32, device="cuda")

    def prepare_grouped_plan(
        self,
        expert_offs: torch.Tensor,
        M: int,
        E: int,
        M_T: int,
    ) -> Dict[str, Any]:
        """Build reusable GPU tile metadata from cumulative `expert_offs [E]` (100% CUDA-Graph safe!)."""
        max_tiles = _max_grouped_tiles(M, E, M_T)
        te = torch.empty(max_tiles, dtype=torch.int32, device=expert_offs.device)
        trs = torch.empty(max_tiles, dtype=torch.int32, device=expert_offs.device)
        trc = torch.empty(max_tiles, dtype=torch.int32, device=expert_offs.device)
        nat = torch.zeros(1, dtype=torch.int32, device=expert_offs.device)
        st = torch.cuda.current_stream().cuda_stream
        self.lib.subfp4_v3_build_grouped_tiles(
            expert_offs.data_ptr(), te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), E, M_T, st
        )
        return {
            "tile_expert": te,
            "tile_row_start": trs,
            "tile_row_count": trc,
            "num_active_tiles": nat,
            "max_tiles": max_tiles,
            "M": M,
            "E": E,
            "M_T": M_T,
        }

    def quantize_grouped(
        self,
        x_bf16: torch.Tensor,
        plan: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-quantize contiguous `x_bf16 [M, K]` for Kernel-Only (`KO`) grouped execution."""
        M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        M_T = int(plan["M_T"])
        max_tiles = int(plan["max_tiles"])
        st = torch.cuda.current_stream().cuda_stream
        x_fp4 = torch.empty((M, K // 2), dtype=torch.uint8, device=x_bf16.device)
        if self.is_sm120:
            x_sf = torch.empty((M, K // 16), dtype=torch.uint8, device=x_bf16.device)
            self.lib.subfp4_v3_quant_nvfp4_sm120(
                x_bf16.data_ptr(), x_fp4.data_ptr(), x_sf.data_ptr(), M, K, st
            )
            return x_fp4, x_sf
        else:
            sfb_blks = 2 if M_T == 256 else 1
            sfb = torch.empty((max_tiles, K // 256, sfb_blks, 4, 128), dtype=torch.int32, device=x_bf16.device)
            self.lib.subfp4_v3_quant_nvfp4_grouped_swiz_sm103(
                x_bf16.data_ptr(),
                plan["tile_row_start"].data_ptr(),
                plan["tile_row_count"].data_ptr(),
                plan["num_active_tiles"].data_ptr(),
                0,
                x_fp4.data_ptr(),
                sfb.data_ptr(),
                max_tiles, M_T, 0, 1, K, st,
            )
            return x_fp4, sfb


def _default_ctas_sm120(num_sms: int, m_t: int) -> int:
    return num_sms * (4 if m_t <= 32 else 2)


def _default_ctas_1sm_sm103(num_sms: int, n_t: int) -> int:
    return num_sms * (4 if n_t <= 32 else 2)


def bifp4_moe_v3_grouped_gemm_ko(
    x_fp4: torch.Tensor,
    x_sf_or_sfb: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    plan: Dict[str, Any],
    routing_weights: Optional[torch.Tensor] = None,
    epilogue_relu2: bool = False,
    use_2sm: Optional[bool] = None,
    u_warps: int = 4,
    use_k96: bool = True,
    num_ctas_override: int = 0,
    enable_sk: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Kernel-Only (`KO`) Persistent Stream-K `GROUPED_CONTIGUOUS` `BiFP4-A4` MoE GEMM.
    Exact apples-to-apples counterpart to `vllm-project/humming` `GROUPED_CONTIGUOUS` `W1A4` `KO`,
    operating directly on `1.063 bpw` `GS=128` weights (`21%` smaller than Humming's `GS=32`).
    """
    v3 = SubFP4MoEV3Runtime.get()
    M = int(plan["M"])
    M_T = int(plan["M_T"])
    N = int(alpha_row.shape[1])
    K = int(x_fp4.shape[1]) * 2
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x_fp4.device)
    rw_ptr = routing_weights.data_ptr() if routing_weights is not None else 0
    st = torch.cuda.current_stream().cuda_stream

    if v3.is_sm120:
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_sm120(v3.num_sms, M_T)
        v3.lib.bifp4_moe_v3_streamk_sm120_a4(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            x_fp4.data_ptr(), x_sf_or_sfb.data_ptr(),
            plan["tile_expert"].data_ptr(),
            plan["tile_row_start"].data_ptr(),
            plan["tile_row_count"].data_ptr(),
            plan["num_active_tiles"].data_ptr(),
            0, rw_ptr, y.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
    else:
        do_2sm = (N % 256 == 0 and M_T >= 128) if use_2sm is None else (use_2sm and (N % 256 == 0) and M_T >= 16)
        if do_2sm:
            nc = num_ctas_override if num_ctas_override > 0 else v3.num_clusters
            v3.lib.bifp4_moe_v3_streamk_2sm_ultra_sm103(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                x_fp4.data_ptr(), x_sf_or_sfb.data_ptr(), M,
                plan["tile_expert"].data_ptr(),
                plan["tile_row_start"].data_ptr(),
                plan["tile_row_count"].data_ptr(),
                plan["num_active_tiles"].data_ptr(),
                0, rw_ptr, y.data_ptr(),
                v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
                N, K, M_T, u_warps, 1 if use_k96 else 0, 1, 1 if epilogue_relu2 else 0, nc, enable_sk, st,
            )
        else:
            n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_1sm_sm103(v3.num_sms, M_T)
            v3.lib.bifp4_moe_v3_streamk_1sm_a4_sm103(
                w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
                x_fp4.data_ptr(), x_sf_or_sfb.data_ptr(), M,
                plan["tile_expert"].data_ptr(),
                plan["tile_row_start"].data_ptr(),
                plan["tile_row_count"].data_ptr(),
                plan["num_active_tiles"].data_ptr(),
                0, rw_ptr, y.data_ptr(),
                v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
                N, K, M_T, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
            )
    return y


def bifp4_moe_v3_grouped_gemm(
    x_bf16: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_offs: torch.Tensor,
    act_bits: int = 4,
    routing_weights: Optional[torch.Tensor] = None,
    epilogue_relu2: bool = False,
    scales_f16: Optional[torch.Tensor] = None,
    mt_override: int = 0,
    use_2sm_override: int = -1,
    u_warps: int = 4,
    use_k96: bool = True,
    num_ctas_override: int = 0,
    enable_sk: int = 0,
    out: Optional[torch.Tensor] = None,
    plan: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    End-to-End (`E2E`, BF16 -> BF16) Persistent Stream-K `GROUPED_CONTIGUOUS` `BiFP4` MoE GEMM.
    Accepts unpadded contiguous `[M, K]` BF16 input + cumulative `expert_offs [E]` (zero padding copy!).
    Optionally accepts a reusable `plan = v3.prepare_grouped_plan(...)` shared across `W_up` & `W_down`.
    """
    v3 = SubFP4MoEV3Runtime.get()
    x2d = x_bf16.reshape(-1, x_bf16.shape[-1]).to(dtype=torch.bfloat16).contiguous()
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    E, N = int(alpha_row.shape[0]), int(alpha_row.shape[1])
    st = torch.cuda.current_stream().cuda_stream
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x2d.device)
    rw_ptr = routing_weights.data_ptr() if routing_weights is not None else 0

    if v3.is_sm120:
        M_T = int(plan["M_T"]) if plan is not None else select_v3_tile_sm120(M, E, N, mt_override)
        max_tiles = int(plan["max_tiles"]) if plan is not None else _max_grouped_tiles(M, E, M_T)
        v3.ensure_act_scratch(M, K, max_tiles)
        if plan is not None:
            te, trs, trc, nat = plan["tile_expert"], plan["tile_row_start"], plan["tile_row_count"], plan["num_active_tiles"]
        else:
            v3.ensure_tile_scratch(max_tiles)
            te, trs, trc, nat = v3._bufs["tile_expert"], v3._bufs["tile_row_start"], v3._bufs["tile_row_count"], v3._bufs["num_active_tiles"]
            v3.lib.subfp4_v3_build_grouped_tiles(
                expert_offs.data_ptr(), te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), E, M_T, st
            )
        x_fp4 = v3._bufs["x_fp4"]
        x_sf = v3._bufs["x_sf"]
        v3.lib.subfp4_v3_quant_nvfp4_sm120(x2d.data_ptr(), x_fp4.data_ptr(), x_sf.data_ptr(), M, K, st)
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_sm120(v3.num_sms, M_T)
        v3.lib.bifp4_moe_v3_streamk_sm120_a4(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            x_fp4.data_ptr(), x_sf.data_ptr(),
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
        return y

    # sm_103a (B300)
    if plan is not None:
        M_T = int(plan["M_T"])
        do_2sm = (N % 256 == 0 and M_T >= 128) if use_2sm_override < 0 else (bool(use_2sm_override) and (N % 256 == 0) and M_T >= 16)
        max_tiles = int(plan["max_tiles"])
        te, trs, trc, nat = plan["tile_expert"], plan["tile_row_start"], plan["tile_row_count"], plan["num_active_tiles"]
    else:
        M_T, do_2sm = select_v3_tile_sm103(M, E, N, mt_override, use_2sm_override)
        max_tiles = _max_grouped_tiles(M, E, M_T)
        v3.ensure_tile_scratch(max_tiles)
        te, trs, trc, nat = v3._bufs["tile_expert"], v3._bufs["tile_row_start"], v3._bufs["tile_row_count"], v3._bufs["num_active_tiles"]
        v3.lib.subfp4_v3_build_grouped_tiles(
            expert_offs.data_ptr(), te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), E, M_T, st
        )

    if act_bits in (8, 16) or (K % 256 != 0):
        s_f16 = scales_f16 if (act_bits == 4 and scales_f16 is not None) else scales
        nt_bf = max(32, M_T) if (N % 256 == 0) else M_T
        if nt_bf != M_T:
            max_tiles = _max_grouped_tiles(M, E, nt_bf)
            v3.ensure_tile_scratch(max_tiles)
            te, trs, trc, nat = v3._bufs["tile_expert"], v3._bufs["tile_row_start"], v3._bufs["tile_row_count"], v3._bufs["num_active_tiles"]
            v3.lib.subfp4_v3_build_grouped_tiles(
                expert_offs.data_ptr(), te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), E, nt_bf, st
            )
        nc = num_ctas_override if num_ctas_override > 0 else v3.num_clusters
        v3.lib.bifp4_moe_v3_streamk_2sm_bf16_sm103(
            w_packed.data_ptr(), s_f16.data_ptr(), x2d.data_ptr(), M,
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, nt_bf, 1, 1 if epilogue_relu2 else 0, nc, enable_sk, st,
        )
        return y

    sfb_blks = 2 if M_T == 256 else 1
    v3.ensure_act_scratch(M, K, max_tiles, sfb_blks=sfb_blks)
    x_fp4 = v3._bufs["x_fp4"]
    sfb = v3._bufs["sfb_swiz"]
    v3.lib.subfp4_v3_quant_nvfp4_grouped_swiz_sm103(
        x2d.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), 0,
        x_fp4.data_ptr(), sfb.data_ptr(), max_tiles, M_T, 0, 1, K, st,
    )
    if do_2sm:
        nc = num_ctas_override if num_ctas_override > 0 else v3.num_clusters
        v3.lib.bifp4_moe_v3_streamk_2sm_ultra_sm103(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            x_fp4.data_ptr(), sfb.data_ptr(), M,
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, u_warps, 1 if use_k96 else 0, 1, 1 if epilogue_relu2 else 0, nc, enable_sk, st,
        )
    else:
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_1sm_sm103(v3.num_sms, M_T)
        v3.lib.bifp4_moe_v3_streamk_1sm_a4_sm103(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            x_fp4.data_ptr(), sfb.data_ptr(), M,
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
    return y


def bifp4_moe_v3_dynamic_gemm(
    rt_v2: Any,
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    eids_i32: torch.Tensor,
    rw_ptr: int,
    out_exp: torch.Tensor,
    M: int,
    E: int,
    N: int,
    K: int,
    top_k_div: int,
    act_bits: int = 4,
    epilogue_relu2: bool = False,
    scales_f16: Optional[torch.Tensor] = None,
    bt_override: int = 0,
    enable_sk: int = 0,
) -> None:
    """
    Full Dynamic-Routed E2E (`unsorted BF16 + expert_ids -> aligned gather+quant -> Stream-K -> scatter`).
    Drop-in high-batch acceleration path wired into `subfp4.ops._bifp4_moe_gemm_op`.
    """
    v3 = SubFP4MoEV3Runtime.get()
    st = torch.cuda.current_stream().cuda_stream

    if v3.is_sm120:
        M_T = select_v3_tile_sm120(M, E, N, bt_override)
        max_blocks = _max_grouped_tiles(M, E, M_T)
        max_slots = max_blocks * M_T
        rt_v2.ensure_moe_scratch(max_slots, K)
        v3.ensure_act_scratch(max_slots, K, max_blocks)
        sids = rt_v2._scratch["moe_sorted_ids"]
        bexp = rt_v2._scratch["moe_block_experts"]
        nblk = rt_v2._scratch["moe_num_blocks"]
        gx4 = v3._bufs["x_fp4"]
        gxsf = v3._bufs["x_sf"]

        rt_v2.ops.moe_align_block_size(
            eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, M_T, st
        )
        v3.lib.subfp4_v3_moe_gather_quant_nvfp4_sm120(
            x2d.data_ptr(), sids.data_ptr(), nblk.data_ptr(),
            gx4.data_ptr(), gxsf.data_ptr(), max_slots, M_T, top_k_div, K, st,
        )
        n_ctas = _default_ctas_sm120(v3.num_sms, M_T)
        v3.lib.bifp4_moe_v3_streamk_sm120_a4(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            gx4.data_ptr(), gxsf.data_ptr(),
            bexp.data_ptr(), 0, 0, nblk.data_ptr(),
            sids.data_ptr(), rw_ptr, out_exp.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 0, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
        return

    # sm_103a (B300)
    M_T, do_2sm = select_v3_tile_sm103(M, E, N, bt_override)
    if act_bits in (8, 16) or (K % 256 != 0):
        # Lossless BF16 2SM Stream-K (requires N % 256 == 0 and M_T >= 32)
        M_T = max(32, M_T)
        max_blocks = _max_grouped_tiles(M, E, M_T)
        max_slots = max_blocks * M_T
        rt_v2.ensure_sm103_v2_moe_scratch(max_slots, K)
        sids = rt_v2._scratch["moe_sorted_ids"]
        bexp = rt_v2._scratch["moe_block_experts"]
        nblk = rt_v2._scratch["moe_num_blocks"]
        gx_bf = rt_v2._scratch["v2_moe_x_bf16"][: max_slots * K].view(max_slots, K)
        rt_v2.ops.moe_align_block_size(
            eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, M_T, st
        )
        rt_v2.lib2.subfp4_v2_moe_gather_bf16(
            x2d.data_ptr(), sids.data_ptr(), nblk.data_ptr(), gx_bf.data_ptr(),
            max_slots, M_T, top_k_div, K, st,
        )
        s_f16 = scales_f16 if (act_bits == 4 and scales_f16 is not None) else scales
        v3.lib.bifp4_moe_v3_streamk_2sm_bf16_sm103(
            w_packed.data_ptr(), s_f16.data_ptr(), gx_bf.data_ptr(), max_slots,
            bexp.data_ptr(), 0, 0, nblk.data_ptr(),
            sids.data_ptr(), rw_ptr, out_exp.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 0, 1 if epilogue_relu2 else 0, v3.num_clusters, enable_sk, st,
        )
        return

    max_blocks = _max_grouped_tiles(M, E, M_T)
    max_slots = max_blocks * M_T
    sfb_blks = 2 if M_T == 256 else 1
    rt_v2.ensure_moe_scratch(max_slots, K)
    v3.ensure_act_scratch(max_slots, K, max_blocks, sfb_blks=sfb_blks)
    sids = rt_v2._scratch["moe_sorted_ids"]
    bexp = rt_v2._scratch["moe_block_experts"]
    nblk = rt_v2._scratch["moe_num_blocks"]
    gx4 = v3._bufs["x_fp4"]
    sfb = v3._bufs["sfb_swiz"]

    rt_v2.ops.moe_align_block_size(
        eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, M_T, st
    )
    v3.lib.subfp4_v3_quant_nvfp4_grouped_swiz_sm103(
        x2d.data_ptr(), 0, 0, nblk.data_ptr(), sids.data_ptr(),
        gx4.data_ptr(), sfb.data_ptr(), max_blocks, M_T, 1, top_k_div, K, st,
    )
    if do_2sm:
        v3.lib.bifp4_moe_v3_streamk_2sm_ultra_sm103(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            gx4.data_ptr(), sfb.data_ptr(), max_slots,
            bexp.data_ptr(), 0, 0, nblk.data_ptr(),
            sids.data_ptr(), rw_ptr, out_exp.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 8, 1, 0, 1 if epilogue_relu2 else 0, v3.num_clusters, enable_sk, st,
        )
    else:
        n_ctas = _default_ctas_1sm_sm103(v3.num_sms, M_T)
        v3.lib.bifp4_moe_v3_streamk_1sm_a4_sm103(
            w_packed.data_ptr(), scales.data_ptr(), alpha_row.data_ptr(),
            gx4.data_ptr(), sfb.data_ptr(), max_slots,
            bexp.data_ptr(), 0, 0, nblk.data_ptr(),
            sids.data_ptr(), rw_ptr, out_exp.data_ptr(),
            v3.sk_partials.data_ptr(), v3.tile_counters.data_ptr(),
            N, K, M_T, 0, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
