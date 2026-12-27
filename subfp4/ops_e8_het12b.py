"""
SubFP4 v0.6.0 (`ops_e8_het12b.py`):
Zero-Spill Blackwell `sm_120a` Unified `12b/16b` Heterogeneous MoE & Dense Ops
==============================================================================
Provides:
  - Deterministic `nvcc -gencode arch=compute_120a,code=sm_120a -Xptxas=-v` builder using
    user-private `~/.cache/subfp4/so_cache` (`0o700`, `flock`-serialized, SHA-256 keyed)
    and strict PTXAS zero-spill parser.
  - Zero-expansion GPU packers (`pack_e8_12b_u16`, `repack_e8_12b_schema2c`, `pack_e8_12b_u8`,
    `pack_e8_16b_u16`, `pack_s128_ue`) supporting BOTH `TP=1` and `TP=2`.
  - Exact `sm_120a` `12b` oracle dequantizer (`e8_12b_dequant`).
  - CUDA-Graph-safe (`torch.library.custom_op`) Dense `12b` GEMM (`e8_12b_dense_gemm`) and
    4-Bucket Heterogeneous MoE (`e8_het_moe_forward`) with right-sized zero-realloc scratch.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

from .ops_e8 import (
    CSRC_DIR,
    _compute_so_build_key,
    _so_compile_lock,
    _stage_precompiled_so,
    get_private_so_cache_dir,
)

CU_PATH = CSRC_DIR / "subfp4_e8_het12b_sm120.cu"
LUT12_PATH = CSRC_DIR / "e8_12b_lut_const.cuh"
LUT16_PATH = CSRC_DIR / "e8_lut_const.cuh"

_LIB_CACHE: Optional[ctypes.CDLL] = None
_PTXAS_REPORT: Optional[Dict[str, Any]] = None
_SCRATCH: Dict[Tuple[str, int], torch.Tensor] = {}


def _parse_ptxas_log(log_text: str) -> Dict[str, Any]:
    """Parse `nvcc -Xptxas=-v` output into structured per-kernel register/spill/SMEM records."""
    kernels: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    re_func = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
    re_stack = re.compile(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
    re_regs = re.compile(r"Used\s+(\d+)\s+registers(?:,\s+used\s+(\d+)\s+barrier)?")
    re_smem = re.compile(r"(\d+)\s+bytes smem")
    re_cmem = re.compile(r"(\d+)\s+bytes cmem\[(\d+)\]")

    for line in log_text.splitlines():
        m_f = re_func.search(line)
        if m_f:
            if cur is not None:
                kernels.append(cur)
            cur = {
                "mangled": m_f.group(1),
                "arch": m_f.group(2),
                "registers": 0,
                "barriers": 0,
                "stack_bytes": 0,
                "spill_store_bytes": 0,
                "spill_load_bytes": 0,
                "smem_bytes": 0,
                "cmem": {},
            }
            continue
        if cur is None:
            continue
        m_st = re_stack.search(line)
        if m_st:
            cur["stack_bytes"] = int(m_st.group(1))
            cur["spill_store_bytes"] = int(m_st.group(2))
            cur["spill_load_bytes"] = int(m_st.group(3))
        m_r = re_regs.search(line)
        if m_r:
            cur["registers"] = int(m_r.group(1))
            if m_r.group(2):
                cur["barriers"] = int(m_r.group(2))
        m_sm = re_smem.search(line)
        if m_sm:
            cur["smem_bytes"] = int(m_sm.group(1))
        for cm_b, cm_bank in re_cmem.findall(line):
            cur["cmem"][f"cmem[{cm_bank}]"] = int(cm_b)
    if cur is not None:
        kernels.append(cur)

    cfilt = shutil.which("c++filt")
    if cfilt and kernels:
        try:
            proc = subprocess.run(
                [cfilt],
                input="\n".join(k["mangled"] for k in kernels) + "\n",
                text=True,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if proc.returncode == 0:
                lines = proc.stdout.splitlines()
                if len(lines) == len(kernels):
                    for k, dm in zip(kernels, lines):
                        k["name"] = dm.strip()
        except Exception:
            pass
    for k in kernels:
        k.setdefault("name", k["mangled"])

    max_stack = max((k["stack_bytes"] for k in kernels), default=0)
    max_sstore = max((k["spill_store_bytes"] for k in kernels), default=0)
    max_sload = max((k["spill_load_bytes"] for k in kernels), default=0)
    max_regs = max((k["registers"] for k in kernels), default=0)
    max_smem = max((k["smem_bytes"] for k in kernels), default=0)
    return {
        "num_kernels": len(kernels),
        "zero_spill_certified": (len(kernels) > 0 and max_stack == 0 and max_sstore == 0 and max_sload == 0),
        "max_stack_bytes": max_stack,
        "max_spill_store_bytes": max_sstore,
        "max_spill_load_bytes": max_sload,
        "max_registers": max_regs,
        "max_smem_bytes": max_smem,
        "kernels": kernels,
    }


def _setup_argtypes(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float
    vpp = ctypes.POINTER(ctypes.c_void_p)
    cip = ctypes.POINTER(ctypes.c_int)

    lib.e8_12b_pack_u16_sm120.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]
    lib.e8_12b_repack_schema2c_sm120.argtypes = [vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp]
    lib.e8_16b_pack_u16_sm120.argtypes = [vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp]
    lib.e8_pack_s128_ue_sm120.argtypes = [vp, vp, ci, ci, ci, ci, ci, ci, ci, ci, ci, vp]
    lib.e8_12b_pack_u8_sm120.argtypes = [vp, vp, vp, vp, ci, ci, vp]
    lib.e8_12b_dequant_sm120_to_bf16.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]

    lib.e8_het_prepare_f16.argtypes = [vp, vp, vp, ci, ci, ci, vp]
    lib.e8_het_quant_mxfp8_dense.argtypes = [vp, vp, vp, vp, ci, ci, ci, vp]

    lib.e8_12b_dense_sm120_gemv.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]
    lib.e8_12b_dense_sm120_a8.argtypes = [vp, vp, vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, vp]

    lib.e8_het_moe_align_buckets.argtypes = [
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        cip, cip, cip, cip, ci,
        ci, ci, ci, ci, ci, ci, ci, vp,
    ]
    lib.e8_het_moe_gather_quant_mxfp8.argtypes = [vp, vp, vp, vp, vp, ci, ci, ci, vp]
    lib.e8_het_swiglu_rht_sm120.argtypes = [
        vp, vp, vp, vp, vp, vp, vp, vp, vp,
        vpp, cip, cip, cip, cip, ci,
        ci, cf, ci, ci, vp,
    ]
    lib.e8_het_moe_gemv_sm120.argtypes = [
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, vp,
        vpp, vpp, vpp,
        cip, cip, cip, cip, ci,
        ci, ci, ci, ci, ci, vp,
    ]
    lib.e8_het_moe_streamk_sm120_a8.argtypes = [
        vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp,
        vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, vp,
    ]
    lib.e8_het_moe_reduce_bf16.argtypes = [vp, vp, ci, ci, ci, vp]


def get_het12b_lib(force_rebuild: bool = False, require_zero_spill: bool = True) -> ctypes.CDLL:
    """Compile (with `-Xptxas=-v` zero-spill certification) or load cached `subfp4_e8_het12b_sm120.so`."""
    global _LIB_CACHE, _PTXAS_REPORT
    if _LIB_CACHE is not None and not force_rebuild:
        return _LIB_CACHE

    if not CU_PATH.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {CU_PATH}")
    if not LUT12_PATH.is_file():
        raise FileNotFoundError(f"Missing 12b E8 LUT header: {LUT12_PATH}")
    if not LUT16_PATH.is_file():
        raise FileNotFoundError(f"Missing 16b E8 LUT header: {LUT16_PATH}")

    arch = "120a"
    compile_flags = ["-O3", "--std=c++17", "-Xptxas=-v"]
    build_key = _compute_so_build_key([CU_PATH, LUT12_PATH, LUT16_PATH], arch, compile_flags)
    cache_dir = get_private_so_cache_dir()
    so_path = cache_dir / f"libsubfp4_e8_het12b_sm{arch}_{build_key}.so"
    ptx_path = cache_dir / f"libsubfp4_e8_het12b_sm{arch}_{build_key}.ptxas.json"

    if force_rebuild or not (so_path.is_file() and ptx_path.is_file()):
        with _so_compile_lock(so_path):
            if (not force_rebuild) and (not so_path.is_file()):
                _stage_precompiled_so(so_path)
            if force_rebuild or not (so_path.is_file() and ptx_path.is_file()):
                nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
                tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
                cmd = [
                    nvcc,
                    *compile_flags,
                    "-gencode", f"arch=compute_{arch},code=sm_{arch}",
                    "--shared",
                    "-Xcompiler", "-fPIC",
                    f"-I{CSRC_DIR}",
                    str(CU_PATH),
                    "-o", str(tmp_so),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=300)
                log_all = (proc.stdout or "") + "\n" + (proc.stderr or "")
                if proc.returncode != 0:
                    raise RuntimeError(f"nvcc compile failed (rc={proc.returncode}):\n{log_all}")
                rep = _parse_ptxas_log(log_all)
                rep["build_key"] = build_key
                rep["nvcc_cmd"] = " ".join(cmd)
                rep["raw_ptxas_log"] = log_all
                if require_zero_spill and not rep["zero_spill_certified"]:
                    try:
                        tmp_so.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise RuntimeError(
                        f"ZERO-SPILL CERTIFICATION FAILED for subfp4_e8_het12b_sm120.cu: "
                        f"stack={rep['max_stack_bytes']}B spill={rep['max_spill_store_bytes']}/{rep['max_spill_load_bytes']}"
                    )
                if os.name == "posix":
                    try:
                        os.chmod(tmp_so, 0o700)
                    except OSError:
                        pass
                os.replace(tmp_so, so_path)
                tmp_ptx = cache_dir / f".tmp_{os.getpid()}_{ptx_path.name}"
                tmp_ptx.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
                os.replace(tmp_ptx, ptx_path)
                _PTXAS_REPORT = rep

    if _PTXAS_REPORT is None or force_rebuild:
        _PTXAS_REPORT = json.loads(ptx_path.read_text(encoding="utf-8"))

    lib = ctypes.CDLL(str(so_path))
    _setup_argtypes(lib)
    _LIB_CACHE = lib
    return lib


def get_ptxas_report(force_rebuild: bool = False) -> Dict[str, Any]:
    get_het12b_lib(force_rebuild=force_rebuild)
    assert _PTXAS_REPORT is not None
    return _PTXAS_REPORT


def _stream(dev: torch.device) -> ctypes.c_void_p:
    return ctypes.c_void_p(torch.cuda.current_stream(dev).cuda_stream)


def _get_scratch(key: str, n_elems: int, dtype: torch.dtype, dev: torch.device, zero: bool = False) -> torch.Tensor:
    k = (f"{key}:{dtype}", dev.index or 0)
    t = _SCRATCH.get(k)
    if t is None or t.numel() < n_elems:
        t = torch.zeros(max(n_elems, 1), dtype=dtype, device=dev) if zero else torch.empty(max(n_elems, 1), dtype=dtype, device=dev)
        _SCRATCH[k] = t
    return t[:n_elems]


def preallocate_het12b_scratch(
    device: torch.device,
    max_B_moe: int = 1024,
    top_k: int = 8,
    D: int = 5120,
    max_I: int = 2304,
    E: int = 384,
    max_B_dense: int = 1024,
    max_K_dense: int = 19968,
    max_N_dense: int = 39936,
    num_ctas_sk: int = 376,
) -> None:
    """
    Pre-allocate active scratch buffers BEFORE CUDA Graph capture so replay has ZERO allocations.
    Skips MoE scratch when `max_B_moe <= 1` and skips Dense scratch when `max_B_dense <= 1`!
    """
    if int(max_B_moe) > 1:
        M = int(max_B_moe) * int(top_k)
        max_tiles = min(E, M) + M // 8 + 16
        _get_scratch("moe_x_f16", int(max_B_moe) * D, torch.float16, device)
        _get_scratch("moe_x_fp8", M * (D // 4), torch.int32, device)
        _get_scratch("moe_x_sf", M * (D // 128), torch.int32, device)
        _get_scratch("moe_gu", M * 2 * max_I, torch.bfloat16, device)
        _get_scratch("moe_mid_f16", M * max_I, torch.float16, device)
        _get_scratch("moe_mid_fp8", M * (max_I // 4), torch.int32, device)
        _get_scratch("moe_mid_sf", M * (max_I // 128), torch.int32, device)
        _get_scratch("moe_y_exp", M * D, torch.bfloat16, device)

        _get_scratch("moe_sort_tok", M, torch.int32, device)
        _get_scratch("moe_sort_eid", M, torch.int32, device)
        _get_scratch("moe_sort_inr", M, torch.int32, device)
        _get_scratch("moe_sort_rw", M, torch.float32, device)
        _get_scratch("moe_bkt_rs", 4, torch.int32, device)
        _get_scratch("moe_bkt_rc", 4, torch.int32, device)
        _get_scratch("moe_bkt_gu", 4, torch.int64, device)
        _get_scratch("moe_bkt_mid", 4, torch.int64, device)
        _get_scratch("moe_bkt_sf", 4, torch.int64, device)
        _get_scratch("moe_bkt_w13", 4, torch.int32, device)
        _get_scratch("moe_bkt_w2", 4, torch.int32, device)
        _get_scratch("moe_work_tot", 4, torch.int32, device)
        _get_scratch("moe_t_exp", max_tiles, torch.int32, device)
        _get_scratch("moe_t_rs", max_tiles, torch.int32, device)
        _get_scratch("moe_t_rc", max_tiles, torch.int32, device)
        _get_scratch("moe_bkt_toff", 4, torch.int32, device)
        _get_scratch("moe_bkt_ntil", 4, torch.int32, device)

        _get_scratch("moe_sk_part", 2 * num_ctas_sk * 128 * 64, torch.float32, device)
        _get_scratch("moe_sk_cnt", max_tiles * (max(D, 2 * max_I) // 64) + 64, torch.int32, device, zero=True)

    if int(max_B_dense) > 1:
        trim_env = os.environ.get("SUBFP4_TRIM_DENSE_SCRATCH_M", "").strip()
        b_cap = min(int(max_B_dense), int(trim_env)) if (trim_env and int(trim_env) > 0) else int(max_B_dense)
        _get_scratch("d12_x_f16", 32 * int(max_K_dense), torch.float16, device)
        _get_scratch("d12_x_fp8", b_cap * (int(max_K_dense) // 4), torch.int32, device)
        _get_scratch("d12_x_sf", b_cap * (int(max_K_dense) // 128), torch.int32, device)
        # Worst-case split-K partial for B<=1024 on 30B dense shapes is <= 11 MiB -> right-size at 16 MiB
        # (grows automatically via _get_scratch if a larger eager prefill batch requires split_k > 1).
        _get_scratch("d12_sk_part", 4 * 1024 * 1024, torch.float32, device)
        max_sk_tiles = ((b_cap + 7) // 8) * (int(max_N_dense) // 64)
        _get_scratch("d12_sk_cnt", max_sk_tiles + 64, torch.int32, device, zero=True)


# =============================================================================
# Packers & Exact Dequantizer
# =============================================================================

def pack_e8_12b_u16(
    codes_u16: torch.Tensor,
    s128_ue: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Pack `[N, K/8]` or `[E, N, K/8]` uint16 codes -> `sm_120a` MMA-planar `12b` (+ optional S128_ue)."""
    is_2d = codes_u16.ndim == 2
    if is_2d:
        codes_3d = codes_u16.unsqueeze(0)
        s_3d = s128_ue.unsqueeze(0) if s128_ue is not None else None
    else:
        codes_3d = codes_u16
        s_3d = s128_ue
    codes_3d = codes_3d.contiguous()
    if s_3d is not None:
        s_3d = s_3d.contiguous()
    E, N, K8 = codes_3d.shape
    K = K8 * 8
    assert N % 64 == 0 and K % 128 == 0, f"Invalid shape E={E}, N={N}, K={K}"
    dev = codes_3d.device
    W_out = torch.empty((E, N // 64, K // 128, 4, 3, 32), dtype=torch.int32, device=dev)
    S_out = torch.empty((E, N // 64, K // 128, 4, 8), dtype=torch.uint16, device=dev) if s_3d is not None else None

    lib = get_het12b_lib()
    lib.e8_12b_pack_u16_sm120(
        ctypes.c_void_p(codes_3d.data_ptr()),
        ctypes.c_void_p(s_3d.data_ptr()) if s_3d is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(W_out.data_ptr()),
        ctypes.c_void_p(S_out.data_ptr()) if S_out is not None else ctypes.c_void_p(0),
        E, N, K, _stream(dev),
    )
    if is_2d:
        return W_out.squeeze(0), (S_out.squeeze(0) if S_out is not None else None)
    return W_out, S_out


def repack_e8_12b_schema2c(
    w_2c: torch.Tensor,
    N_src: int,
    K_src: int,
    tp_size: int = 1,
    tp_rank: int = 0,
    is_w13: bool = False,
) -> torch.Tensor:
    """
    Zero-expansion GPU repacker from `schema_2c` planar `[E, (N_src/16)*(K_src/128), 3, 32]`
    -> `sm_120a` MMA-planar `[E, N_dst/64, K_dst/128, 4, 3, 32]`. Supports BOTH `TP=1` and `TP=2`.
    """
    w_2c = w_2c.contiguous()
    E = w_2c.shape[0]
    dev = w_2c.device
    lib = get_het12b_lib()
    n_src_t16 = N_src // 16
    k_src_g = K_src // 128

    if tp_size == 1:
        n_dst_t64 = N_src // 64
        W_out = torch.empty((E, n_dst_t64, k_src_g, 4, 3, 32), dtype=torch.int32, device=dev)
        lib.e8_12b_repack_schema2c_sm120(
            ctypes.c_void_p(w_2c.data_ptr()),
            ctypes.c_void_p(W_out.data_ptr()),
            E, n_dst_t64, k_src_g, 0, n_dst_t64, n_src_t16, k_src_g, 0, 0, _stream(dev),
        )
        return W_out

    assert tp_size == 2 and tp_rank in (0, 1)
    if is_w13:
        I_full = N_src // 2
        I_half = I_full // 2
        assert I_half % 64 == 0
        half_t64 = I_half // 64
        tot_t64 = 2 * half_t64
        W_out = torch.empty((E, tot_t64, k_src_g, 4, 3, 32), dtype=torch.int32, device=dev)
        gate_off_t16 = (tp_rank * I_half) // 16
        up_off_t16 = (I_full + tp_rank * I_half) // 16
        lib.e8_12b_repack_schema2c_sm120(
            ctypes.c_void_p(w_2c.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, half_t64, k_src_g, 0, tot_t64, n_src_t16, k_src_g, gate_off_t16, 0, _stream(dev),
        )
        lib.e8_12b_repack_schema2c_sm120(
            ctypes.c_void_p(w_2c.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, half_t64, k_src_g, half_t64, tot_t64, n_src_t16, k_src_g, up_off_t16, 0, _stream(dev),
        )
        return W_out
    else:
        k_dst_g = k_src_g // 2
        assert (K_src // 2) % 128 == 0
        n_dst_t64 = N_src // 64
        W_out = torch.empty((E, n_dst_t64, k_dst_g, 4, 3, 32), dtype=torch.int32, device=dev)
        lib.e8_12b_repack_schema2c_sm120(
            ctypes.c_void_p(w_2c.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, n_dst_t64, k_dst_g, 0, n_dst_t64, n_src_t16, k_src_g, 0, tp_rank * k_dst_g, _stream(dev),
        )
        return W_out


def pack_e8_16b_u16(
    codes_u16: torch.Tensor,
    tp_size: int = 1,
    tp_rank: int = 0,
    is_w13: bool = False,
) -> torch.Tensor:
    """Pack `[E, N_src, K_src/8]` uint16 -> `sm_120a` `[E, N_dst/64, K_dst/128, 4, 32, 4]` int32 (`uint4`)."""
    codes_u16 = codes_u16.contiguous()
    E, N_src, K8 = codes_u16.shape
    K_src = K8 * 8
    dev = codes_u16.device
    lib = get_het12b_lib()

    if tp_size == 1:
        n_t64 = N_src // 64
        k_g = K_src // 128
        W_out = torch.empty((E, n_t64, k_g, 4, 32, 4), dtype=torch.int32, device=dev)
        lib.e8_16b_pack_u16_sm120(
            ctypes.c_void_p(codes_u16.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, n_t64, k_g, 0, n_t64, N_src, K_src, 0, 0, _stream(dev),
        )
        return W_out

    assert tp_size == 2 and tp_rank in (0, 1)
    if is_w13:
        I_full = N_src // 2
        I_half = I_full // 2
        half_t64 = I_half // 64
        tot_t64 = 2 * half_t64
        k_g = K_src // 128
        W_out = torch.empty((E, tot_t64, k_g, 4, 32, 4), dtype=torch.int32, device=dev)
        lib.e8_16b_pack_u16_sm120(
            ctypes.c_void_p(codes_u16.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, half_t64, k_g, 0, tot_t64, N_src, K_src, tp_rank * I_half, 0, _stream(dev),
        )
        lib.e8_16b_pack_u16_sm120(
            ctypes.c_void_p(codes_u16.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, half_t64, k_g, half_t64, tot_t64, N_src, K_src, I_full + tp_rank * I_half, 0, _stream(dev),
        )
        return W_out
    else:
        n_t64 = N_src // 64
        k_dst = K_src // 2
        k_g = k_dst // 128
        W_out = torch.empty((E, n_t64, k_g, 4, 32, 4), dtype=torch.int32, device=dev)
        lib.e8_16b_pack_u16_sm120(
            ctypes.c_void_p(codes_u16.data_ptr()), ctypes.c_void_p(W_out.data_ptr()),
            E, n_t64, k_g, 0, n_t64, N_src, K_src, 0, tp_rank * k_dst, _stream(dev),
        )
        return W_out


def pack_s128_ue(
    s128_ue: torch.Tensor,
    tp_size: int = 1,
    tp_rank: int = 0,
    is_w13: bool = False,
) -> torch.Tensor:
    """Pack `[E, N_src, K_src/128]` uint8 UE4M3 scales -> `sm_120a` `[E, N_dst/64, K_dst/128, 4, 8]` uint16."""
    s128_ue = s128_ue.contiguous()
    E, N_src, k_src_g = s128_ue.shape
    dev = s128_ue.device
    lib = get_het12b_lib()

    if tp_size == 1:
        n_t64 = N_src // 64
        S_out = torch.empty((E, n_t64, k_src_g, 4, 8), dtype=torch.uint16, device=dev)
        lib.e8_pack_s128_ue_sm120(
            ctypes.c_void_p(s128_ue.data_ptr()), ctypes.c_void_p(S_out.data_ptr()),
            E, n_t64, k_src_g, 0, n_t64, N_src, k_src_g, 0, 0, _stream(dev),
        )
        return S_out

    assert tp_size == 2 and tp_rank in (0, 1)
    if is_w13:
        I_full = N_src // 2
        I_half = I_full // 2
        half_t64 = I_half // 64
        tot_t64 = 2 * half_t64
        S_out = torch.empty((E, tot_t64, k_src_g, 4, 8), dtype=torch.uint16, device=dev)
        lib.e8_pack_s128_ue_sm120(
            ctypes.c_void_p(s128_ue.data_ptr()), ctypes.c_void_p(S_out.data_ptr()),
            E, half_t64, k_src_g, 0, tot_t64, N_src, k_src_g, tp_rank * I_half, 0, _stream(dev),
        )
        lib.e8_pack_s128_ue_sm120(
            ctypes.c_void_p(s128_ue.data_ptr()), ctypes.c_void_p(S_out.data_ptr()),
            E, half_t64, k_src_g, half_t64, tot_t64, N_src, k_src_g, I_full + tp_rank * I_half, 0, _stream(dev),
        )
        return S_out
    else:
        n_t64 = N_src // 64
        k_dst_g = k_src_g // 2
        S_out = torch.empty((E, n_t64, k_dst_g, 4, 8), dtype=torch.uint16, device=dev)
        lib.e8_pack_s128_ue_sm120(
            ctypes.c_void_p(s128_ue.data_ptr()), ctypes.c_void_p(S_out.data_ptr()),
            E, n_t64, k_dst_g, 0, n_t64, N_src, k_src_g, 0, tp_rank * k_dst_g, _stream(dev),
        )
        return S_out


def pack_e8_12b_u8(
    codes_u8: torch.Tensor,
    s128_ue: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Direct GPU packer for byte-packed `[N, (K/8)*3/2]` uint8 -> `sm_120a` MMA-planar `[N/64, K/128, 4, 3, 32]`."""
    codes_u8 = codes_u8.contiguous()
    N, row_bytes = codes_u8.shape
    assert (row_bytes * 2) % 3 == 0
    K = (row_bytes * 2 // 3) * 8
    assert N % 64 == 0 and K % 128 == 0, f"Invalid shape N={N}, K={K}"
    dev = codes_u8.device
    W_out = torch.empty((N // 64, K // 128, 4, 3, 32), dtype=torch.int32, device=dev)
    S_out = None
    if s128_ue is not None:
        s128_ue = s128_ue.contiguous()
        S_out = torch.empty((N // 64, K // 128, 4, 8), dtype=torch.uint16, device=dev)

    lib = get_het12b_lib()
    lib.e8_12b_pack_u8_sm120(
        ctypes.c_void_p(codes_u8.data_ptr()),
        ctypes.c_void_p(s128_ue.data_ptr()) if s128_ue is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(W_out.data_ptr()),
        ctypes.c_void_p(S_out.data_ptr()) if S_out is not None else ctypes.c_void_p(0),
        N, K, _stream(dev),
    )
    return W_out, S_out


def e8_12b_dequant(
    W_12b: torch.Tensor,
    S128_ue: torch.Tensor,
    alpha_row: torch.Tensor,
) -> torch.Tensor:
    """Exact `sm_120a` `12b` dequantizer -> `[N, K]` or `[E, N, K]` BF16."""
    is_dense = W_12b.ndim == 5
    W = W_12b.unsqueeze(0) if is_dense else W_12b
    S = S128_ue.unsqueeze(0) if is_dense else S128_ue
    A = alpha_row.unsqueeze(0) if is_dense else alpha_row
    E, num_nt, num_g, _, _, _ = W.shape
    N, K = num_nt * 64, num_g * 128
    dev = W.device
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=dev)
    lib = get_het12b_lib()
    lib.e8_12b_dequant_sm120_to_bf16(
        ctypes.c_void_p(W.data_ptr()),
        ctypes.c_void_p(S.data_ptr()),
        ctypes.c_void_p(A.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        E, N, K, _stream(dev),
    )
    return out.squeeze(0) if is_dense else out


# =============================================================================
# Dense `12b` Forward (`W2A16` GEMV + `kind::mxf8f6f4` `W2A8`, CUDA-Graph-Safe)
# =============================================================================

def _select_dense_a8_params(B: int, N: int, K: int, num_sms: int = 188) -> Tuple[int, int]:
    if B <= 8:
        b_tile = 8
    elif B <= 16:
        b_tile = 16
    elif B <= 128:
        b_tile = 32
    else:
        b_tile = 64
    num_nt = N // 64
    num_bt = (B + b_tile - 1) // b_tile
    base_ctas = num_nt * num_bt
    num_g = K // 128
    target_ctas = num_sms * (4 if b_tile <= 32 else 2)
    if base_ctas >= target_ctas or num_g < 4:
        split_k = 1
    else:
        split_k = min(8, max(1, (target_ctas + base_ctas - 1) // base_ctas), max(1, num_g // 2))
    return b_tile, split_k


def _e8_12b_dense_gemm_impl(
    X: torch.Tensor,
    W_12b: torch.Tensor,
    S128_ue: torch.Tensor,
    alpha_row: torch.Tensor,
    rht_signs: Optional[torch.Tensor],
    force_mode: str,
) -> torch.Tensor:
    orig_shape = X.shape
    X2d = X.reshape(-1, orig_shape[-1]).contiguous()
    if X2d.dtype != torch.bfloat16:
        X2d = X2d.to(torch.bfloat16)
    B, K = X2d.shape
    num_nt, num_g = W_12b.shape[0], W_12b.shape[1]
    N = num_nt * 64
    assert num_g * 128 == K, f"K mismatch: X has {K}, W_12b has {num_g * 128}"
    dev = X2d.device
    Y = torch.empty((B, N), dtype=torch.bfloat16, device=dev)
    if B == 0:
        return Y.reshape(*orig_shape[:-1], N)

    lib = get_het12b_lib()
    st = _stream(dev)
    apply_rht = 1 if (rht_signs is not None and rht_signs.numel() == K) else 0
    rht_ptr = ctypes.c_void_p(rht_signs.data_ptr()) if apply_rht else ctypes.c_void_p(0)

    use_gemv = (B <= 4) if force_mode == "auto" else (force_mode == "gemv")
    if use_gemv and B <= 8:
        X_f16 = _get_scratch("d12_x_f16", B * K, torch.float16, dev)
        lib.e8_het_prepare_f16(
            ctypes.c_void_p(X2d.data_ptr()), rht_ptr,
            ctypes.c_void_p(X_f16.data_ptr()), B, K, apply_rht, st,
        )
        use_kw4 = 1 if ((N // 64) < 376 and (K // 128) >= 4) else 0
        total_work = (N // 16) if use_kw4 else (N // 64)
        num_ctas = min(total_work, 188 * 4)
        lib.e8_12b_dense_sm120_gemv(
            ctypes.c_void_p(W_12b.data_ptr()),
            ctypes.c_void_p(S128_ue.data_ptr()),
            ctypes.c_void_p(alpha_row.data_ptr()),
            ctypes.c_void_p(X_f16.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()),
            B, N, K, num_ctas, use_kw4, st,
        )
    else:
        X_fp8 = _get_scratch("d12_x_fp8", B * (K // 4), torch.int32, dev)
        X_sf = _get_scratch("d12_x_sf", B * (K // 128), torch.int32, dev)
        lib.e8_het_quant_mxfp8_dense(
            ctypes.c_void_p(X2d.data_ptr()), rht_ptr,
            ctypes.c_void_p(X_fp8.data_ptr()), ctypes.c_void_p(X_sf.data_ptr()),
            B, K, apply_rht, st,
        )
        b_tile, split_k = _select_dense_a8_params(B, N, K)
        num_bt = (B + b_tile - 1) // b_tile
        nb = b_tile // 8
        sk_part_ptr = ctypes.c_void_p(0)
        sk_cnt_ptr = ctypes.c_void_p(0)
        if split_k > 1:
            sk_part = _get_scratch("d12_sk_part", num_bt * num_nt * split_k * nb * 128 * 4, torch.float32, dev)
            sk_cnt = _get_scratch("d12_sk_cnt", num_bt * num_nt, torch.int32, dev, zero=True)
            sk_part_ptr = ctypes.c_void_p(sk_part.data_ptr())
            sk_cnt_ptr = ctypes.c_void_p(sk_cnt.data_ptr())
        lib.e8_12b_dense_sm120_a8(
            ctypes.c_void_p(W_12b.data_ptr()),
            ctypes.c_void_p(S128_ue.data_ptr()),
            ctypes.c_void_p(alpha_row.data_ptr()),
            ctypes.c_void_p(X_fp8.data_ptr()),
            ctypes.c_void_p(X_sf.data_ptr()),
            ctypes.c_void_p(Y.data_ptr()),
            sk_part_ptr, sk_cnt_ptr,
            B, N, K, b_tile, split_k, st,
        )
    return Y.reshape(*orig_shape[:-1], N)


@torch.library.custom_op("subfp4_het12b::dense_12b_gemm", mutates_args=())
def _dense_12b_gemm_op(
    X: torch.Tensor,
    W_12b: torch.Tensor,
    S128_ue: torch.Tensor,
    alpha_row: torch.Tensor,
    rht_signs: Optional[torch.Tensor],
    force_mode: str = "auto",
) -> torch.Tensor:
    return _e8_12b_dense_gemm_impl(X, W_12b, S128_ue, alpha_row, rht_signs, force_mode)


@_dense_12b_gemm_op.register_fake
def _dense_12b_gemm_fake(
    X: torch.Tensor,
    W_12b: torch.Tensor,
    S128_ue: torch.Tensor,
    alpha_row: torch.Tensor,
    rht_signs: Optional[torch.Tensor],
    force_mode: str = "auto",
) -> torch.Tensor:
    N = W_12b.shape[0] * 64
    return torch.empty((*X.shape[:-1], N), dtype=torch.bfloat16, device=X.device)


def e8_12b_dense_gemm(
    X: torch.Tensor,
    W_12b: torch.Tensor,
    S128_ue: torch.Tensor,
    alpha_row: torch.Tensor,
    rht_signs: Optional[torch.Tensor] = None,
    force_mode: str = "auto",
) -> torch.Tensor:
    return torch.ops.subfp4_het12b.dense_12b_gemm(X, W_12b, S128_ue, alpha_row, rht_signs, force_mode)


# =============================================================================
# 4-Bucket Heterogeneous MoE Engine (`12b/16b`, Zero-Divergence, CUDA-Graph-Safe)
# =============================================================================

@dataclass
class HetMoEBucket:
    start_e: int
    end_e: int
    width: int
    bits: int
    w13: torch.Tensor
    s13: torch.Tensor
    a13: torch.Tensor
    w2: torch.Tensor
    s2: torch.Tensor
    a2: torch.Tensor
    rht2_signs: Optional[torch.Tensor] = None


def _select_moe_mt(B: int, top_k: int, E: int) -> int:
    avg_per_exp = (B * top_k) / max(E, 1)
    if avg_per_exp < 4.0:
        return 8
    if avg_per_exp < 14.0:
        return 16
    if avg_per_exp < 36.0:
        return 32
    return 64


def _e8_het_moe_forward_impl(
    X: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_list: Sequence[torch.Tensor],
    s13_list: Sequence[torch.Tensor],
    a13_list: Sequence[torch.Tensor],
    w2_list: Sequence[torch.Tensor],
    s2_list: Sequence[torch.Tensor],
    a2_list: Sequence[torch.Tensor],
    rht2_list: Sequence[Optional[torch.Tensor]],
    start_e: Sequence[int],
    end_e: Sequence[int],
    widths: Sequence[int],
    bits: Sequence[int],
    rht1_signs: Optional[torch.Tensor],
    clamp_lim: float,
    force_mode: str,
    force_mt: int,
    gemv_b_thresh: int,
) -> torch.Tensor:
    X2d = X.reshape(-1, X.shape[-1]).contiguous()
    if X2d.dtype != torch.bfloat16:
        X2d = X2d.to(torch.bfloat16)
    B, D = X2d.shape
    if B == 0:
        return torch.empty_like(X)

    ids = topk_ids.reshape(-1).contiguous()
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    rw = topk_weights.reshape(-1).contiguous()
    if rw.dtype != torch.float32:
        rw = rw.to(torch.float32)

    M = ids.numel()
    top_k = M // B
    n_buckets = len(widths)
    E = max(end_e)
    max_I = max(widths)
    dev = X2d.device
    lib = get_het12b_lib()
    st = _stream(dev)

    c_se = (ctypes.c_int * 4)(*[start_e[i] if i < n_buckets else 0 for i in range(4)])
    c_ee = (ctypes.c_int * 4)(*[end_e[i] if i < n_buckets else 0 for i in range(4)])
    c_wi = (ctypes.c_int * 4)(*[widths[i] if i < n_buckets else 0 for i in range(4)])
    c_bi = (ctypes.c_int * 4)(*[bits[i] if i < n_buckets else 0 for i in range(4)])

    c_w13 = (ctypes.c_void_p * 4)(*[w13_list[i].data_ptr() if i < n_buckets else 0 for i in range(4)])
    c_s13 = (ctypes.c_void_p * 4)(*[s13_list[i].data_ptr() if i < n_buckets else 0 for i in range(4)])
    c_a13 = (ctypes.c_void_p * 4)(*[a13_list[i].data_ptr() if i < n_buckets else 0 for i in range(4)])
    c_w2  = (ctypes.c_void_p * 4)(*[w2_list[i].data_ptr()  if i < n_buckets else 0 for i in range(4)])
    c_s2  = (ctypes.c_void_p * 4)(*[s2_list[i].data_ptr()  if i < n_buckets else 0 for i in range(4)])
    c_a2  = (ctypes.c_void_p * 4)(*[a2_list[i].data_ptr()  if i < n_buckets else 0 for i in range(4)])
    has_rht2 = any((rht2_list[i] is not None and rht2_list[i].numel() > 0) for i in range(n_buckets))
    c_r2  = (ctypes.c_void_p * 4)(*[
        rht2_list[i].data_ptr() if (i < n_buckets and rht2_list[i] is not None and rht2_list[i].numel() > 0) else 0
        for i in range(4)
    ])
    has_rht1 = 1 if (rht1_signs is not None and rht1_signs.numel() == D) else 0
    rht1_ptr = ctypes.c_void_p(rht1_signs.data_ptr()) if has_rht1 else ctypes.c_void_p(0)

    has_12b = any(b == 12 for b in bits)
    has_16b = any(b == 16 for b in bits)

    use_gemv = (B <= gemv_b_thresh) if force_mode == "auto" else (force_mode == "gemv")
    M_T = 0 if use_gemv else (force_mt if force_mt > 0 else _select_moe_mt(B, top_k, E))

    kw_w13 = 4 if (use_gemv and B <= 8) else 1
    kw_w2 = 4 if (use_gemv and B <= 8 and min(widths) >= 512) else 1

    sort_tok = _get_scratch("moe_sort_tok", M, torch.int32, dev)
    sort_eid = _get_scratch("moe_sort_eid", M, torch.int32, dev)
    sort_inr = _get_scratch("moe_sort_inr", M, torch.int32, dev)
    sort_rw  = _get_scratch("moe_sort_rw",  M, torch.float32, dev)
    bkt_rs   = _get_scratch("moe_bkt_rs",   4, torch.int32, dev)
    bkt_rc   = _get_scratch("moe_bkt_rc",   4, torch.int32, dev)
    bkt_gu   = _get_scratch("moe_bkt_gu",   4, torch.int64, dev)
    bkt_mid  = _get_scratch("moe_bkt_mid",  4, torch.int64, dev)
    bkt_sf   = _get_scratch("moe_bkt_sf",   4, torch.int64, dev)
    bkt_w13  = _get_scratch("moe_bkt_w13",  4, torch.int32, dev)
    bkt_w2   = _get_scratch("moe_bkt_w2",   4, torch.int32, dev)
    work_tot = _get_scratch("moe_work_tot", 4, torch.int32, dev)

    max_tiles = (min(E, M) + M // max(M_T, 1) + 4) if M_T > 0 else 1
    t_exp    = _get_scratch("moe_t_exp",    max_tiles, torch.int32, dev) if M_T > 0 else None
    t_rs     = _get_scratch("moe_t_rs",     max_tiles, torch.int32, dev) if M_T > 0 else None
    t_rc     = _get_scratch("moe_t_rc",     max_tiles, torch.int32, dev) if M_T > 0 else None
    bkt_toff = _get_scratch("moe_bkt_toff", 4, torch.int32, dev) if M_T > 0 else None
    bkt_ntil = _get_scratch("moe_bkt_ntil", 4, torch.int32, dev) if M_T > 0 else None

    gu_buf = _get_scratch("moe_gu", M * 2 * max_I, torch.bfloat16, dev)
    y_exp  = _get_scratch("moe_y_exp", M * D, torch.bfloat16, dev)
    out    = torch.empty((B, D), dtype=torch.bfloat16, device=dev)

    lib.e8_het_moe_align_buckets(
        ctypes.c_void_p(ids.data_ptr()), ctypes.c_void_p(rw.data_ptr()),
        ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(sort_eid.data_ptr()),
        ctypes.c_void_p(sort_inr.data_ptr()), ctypes.c_void_p(sort_rw.data_ptr()),
        ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
        ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
        ctypes.c_void_p(bkt_sf.data_ptr()), ctypes.c_void_p(bkt_w13.data_ptr()),
        ctypes.c_void_p(bkt_w2.data_ptr()), ctypes.c_void_p(work_tot.data_ptr()),
        ctypes.c_void_p(t_exp.data_ptr()) if t_exp is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(t_rs.data_ptr()) if t_rs is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(t_rc.data_ptr()) if t_rc is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(bkt_toff.data_ptr()) if bkt_toff is not None else ctypes.c_void_p(0),
        ctypes.c_void_p(bkt_ntil.data_ptr()) if bkt_ntil is not None else ctypes.c_void_p(0),
        c_se, c_ee, c_wi, c_bi, n_buckets,
        M, top_k, E, D, M_T, kw_w13, kw_w2, st,
    )

    if use_gemv:
        x_f16 = _get_scratch("moe_x_f16", B * D, torch.float16, dev)
        mid_f16 = _get_scratch("moe_mid_f16", M * max_I, torch.float16, dev)
        lib.e8_het_prepare_f16(
            ctypes.c_void_p(X2d.data_ptr()), rht1_ptr,
            ctypes.c_void_p(x_f16.data_ptr()), B, D, has_rht1, st,
        )
        max_w13_ctas_12 = min(M * ((2 * max_I) // (16 if kw_w13 > 1 else 64)), 188 * 4)
        max_w13_ctas_16 = min(M * ((2 * max_I) // (16 if kw_w13 > 1 else 64)), 188 * 8)
        max_w2_ctas_12  = min(M * (D // (16 if kw_w2 > 1 else 64)), 188 * 4)
        max_w2_ctas_16  = min(M * (D // (16 if kw_w2 > 1 else 64)), 188 * 8)

        if has_12b:
            lib.e8_het_moe_gemv_sm120(
                ctypes.c_void_p(x_f16.data_ptr()),
                ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(sort_eid.data_ptr()),
                ctypes.c_void_p(sort_inr.data_ptr()), ctypes.c_void_p(sort_rw.data_ptr()),
                ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
                ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
                ctypes.c_void_p(bkt_w13.data_ptr()), ctypes.c_void_p(work_tot.data_ptr()),
                ctypes.c_void_p(gu_buf.data_ptr()),
                c_w13, c_s13, c_a13, c_se, c_ee, c_wi, c_bi, n_buckets,
                D, 12, 0, kw_w13, max_w13_ctas_12, st,
            )
        if has_16b:
            lib.e8_het_moe_gemv_sm120(
                ctypes.c_void_p(x_f16.data_ptr()),
                ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(sort_eid.data_ptr()),
                ctypes.c_void_p(sort_inr.data_ptr()), ctypes.c_void_p(sort_rw.data_ptr()),
                ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
                ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
                ctypes.c_void_p(bkt_w13.data_ptr()), ctypes.c_void_p(work_tot.data_ptr()),
                ctypes.c_void_p(gu_buf.data_ptr()),
                c_w13, c_s13, c_a13, c_se, c_ee, c_wi, c_bi, n_buckets,
                D, 16, 0, kw_w13, max_w13_ctas_16, st,
            )

        lib.e8_het_swiglu_rht_sm120(
            ctypes.c_void_p(gu_buf.data_ptr()),
            ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
            ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
            ctypes.c_void_p(bkt_sf.data_ptr()),
            ctypes.c_void_p(mid_f16.data_ptr()), ctypes.c_void_p(0), ctypes.c_void_p(0),
            c_r2, c_se, c_ee, c_wi, c_bi, n_buckets,
            M, float(clamp_lim), 0, 1 if has_rht2 else 0, st,
        )

        if has_12b:
            lib.e8_het_moe_gemv_sm120(
                ctypes.c_void_p(mid_f16.data_ptr()),
                ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(sort_eid.data_ptr()),
                ctypes.c_void_p(sort_inr.data_ptr()), ctypes.c_void_p(sort_rw.data_ptr()),
                ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
                ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
                ctypes.c_void_p(bkt_w2.data_ptr()), ctypes.c_void_p(work_tot.data_ptr()),
                ctypes.c_void_p(y_exp.data_ptr()),
                c_w2, c_s2, c_a2, c_se, c_ee, c_wi, c_bi, n_buckets,
                D, 12, 1, kw_w2, max_w2_ctas_12, st,
            )
        if has_16b:
            lib.e8_het_moe_gemv_sm120(
                ctypes.c_void_p(mid_f16.data_ptr()),
                ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(sort_eid.data_ptr()),
                ctypes.c_void_p(sort_inr.data_ptr()), ctypes.c_void_p(sort_rw.data_ptr()),
                ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
                ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
                ctypes.c_void_p(bkt_w2.data_ptr()), ctypes.c_void_p(work_tot.data_ptr()),
                ctypes.c_void_p(y_exp.data_ptr()),
                c_w2, c_s2, c_a2, c_se, c_ee, c_wi, c_bi, n_buckets,
                D, 16, 1, kw_w2, max_w2_ctas_16, st,
            )
    else:
        x_fp8 = _get_scratch("moe_x_fp8", M * (D // 4), torch.int32, dev)
        x_sf  = _get_scratch("moe_x_sf",  M * (D // 128), torch.int32, dev)
        mid_fp8 = _get_scratch("moe_mid_fp8", M * (max_I // 4), torch.int32, dev)
        mid_sf  = _get_scratch("moe_mid_sf",  M * (max_I // 128), torch.int32, dev)

        num_ctas_sk = (188 * 2) if M_T >= 32 else (188 * 4)
        n_t_cur = 128 if M_T >= 32 else 64
        sk_part = _get_scratch("moe_sk_part", 2 * num_ctas_sk * n_t_cur * M_T, torch.float32, dev)
        sk_cnt  = _get_scratch("moe_sk_cnt", max_tiles * (max(D, 2 * max_I) // 64) + 64, torch.int32, dev, zero=True)
        enable_sk = 1

        lib.e8_het_moe_gather_quant_mxfp8(
            ctypes.c_void_p(X2d.data_ptr()), rht1_ptr,
            ctypes.c_void_p(sort_inr.data_ptr()),
            ctypes.c_void_p(x_fp8.data_ptr()), ctypes.c_void_p(x_sf.data_ptr()),
            M, D, has_rht1, st,
        )

        for bi in range(n_buckets):
            N_b = 2 * widths[bi]
            lib.e8_het_moe_streamk_sm120_a8(
                ctypes.c_void_p(w13_list[bi].data_ptr()),
                ctypes.c_void_p(s13_list[bi].data_ptr()),
                ctypes.c_void_p(a13_list[bi].data_ptr()),
                ctypes.c_void_p(x_fp8.data_ptr()),
                ctypes.c_void_p(x_sf.data_ptr()),
                ctypes.c_void_p(t_exp.data_ptr()),
                ctypes.c_void_p(t_rs.data_ptr()),
                ctypes.c_void_p(t_rc.data_ptr()),
                ctypes.c_void_p(bkt_toff.data_ptr()),
                ctypes.c_void_p(bkt_ntil.data_ptr()),
                ctypes.c_void_p(bkt_rs.data_ptr()),
                ctypes.c_void_p(0), ctypes.c_void_p(0), ctypes.c_void_p(bkt_gu.data_ptr()),
                ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(0),
                ctypes.c_void_p(gu_buf.data_ptr()),
                ctypes.c_void_p(sk_part.data_ptr()), ctypes.c_void_p(sk_cnt.data_ptr()),
                bi, N_b, D, M_T, bits[bi], 1, num_ctas_sk, enable_sk, st,
            )

        lib.e8_het_swiglu_rht_sm120(
            ctypes.c_void_p(gu_buf.data_ptr()),
            ctypes.c_void_p(bkt_rs.data_ptr()), ctypes.c_void_p(bkt_rc.data_ptr()),
            ctypes.c_void_p(bkt_gu.data_ptr()), ctypes.c_void_p(bkt_mid.data_ptr()),
            ctypes.c_void_p(bkt_sf.data_ptr()),
            ctypes.c_void_p(0), ctypes.c_void_p(mid_fp8.data_ptr()), ctypes.c_void_p(mid_sf.data_ptr()),
            c_r2, c_se, c_ee, c_wi, c_bi, n_buckets,
            M, float(clamp_lim), 1, 1 if has_rht2 else 0, st,
        )

        for bi in range(n_buckets):
            K_b = widths[bi]
            lib.e8_het_moe_streamk_sm120_a8(
                ctypes.c_void_p(w2_list[bi].data_ptr()),
                ctypes.c_void_p(s2_list[bi].data_ptr()),
                ctypes.c_void_p(a2_list[bi].data_ptr()),
                ctypes.c_void_p(mid_fp8.data_ptr()),
                ctypes.c_void_p(mid_sf.data_ptr()),
                ctypes.c_void_p(t_exp.data_ptr()),
                ctypes.c_void_p(t_rs.data_ptr()),
                ctypes.c_void_p(t_rc.data_ptr()),
                ctypes.c_void_p(bkt_toff.data_ptr()),
                ctypes.c_void_p(bkt_ntil.data_ptr()),
                ctypes.c_void_p(bkt_rs.data_ptr()),
                ctypes.c_void_p(bkt_mid.data_ptr()), ctypes.c_void_p(bkt_sf.data_ptr()), ctypes.c_void_p(0),
                ctypes.c_void_p(sort_tok.data_ptr()), ctypes.c_void_p(sort_rw.data_ptr()),
                ctypes.c_void_p(y_exp.data_ptr()),
                ctypes.c_void_p(sk_part.data_ptr()), ctypes.c_void_p(sk_cnt.data_ptr()),
                bi, D, K_b, M_T, bits[bi], 0, num_ctas_sk, enable_sk, st,
            )

    lib.e8_het_moe_reduce_bf16(
        ctypes.c_void_p(y_exp.data_ptr()), ctypes.c_void_p(out.data_ptr()),
        B, top_k, D, st,
    )
    return out.reshape(X.shape)


@torch.library.custom_op("subfp4_het12b::het_moe_forward", mutates_args=())
def _het_moe_forward_op(
    X: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_list: List[torch.Tensor],
    s13_list: List[torch.Tensor],
    a13_list: List[torch.Tensor],
    w2_list: List[torch.Tensor],
    s2_list: List[torch.Tensor],
    a2_list: List[torch.Tensor],
    rht2_list: List[torch.Tensor],
    start_e: List[int],
    end_e: List[int],
    widths: List[int],
    bits: List[int],
    rht1_signs: Optional[torch.Tensor],
    clamp_lim: float = 0.0,
    force_mode: str = "auto",
    force_mt: int = 0,
    gemv_b_thresh: int = 32,
) -> torch.Tensor:
    return _e8_het_moe_forward_impl(
        X, topk_ids, topk_weights,
        w13_list, s13_list, a13_list,
        w2_list, s2_list, a2_list,
        rht2_list, start_e, end_e, widths, bits,
        rht1_signs, clamp_lim, force_mode, force_mt, gemv_b_thresh,
    )


@_het_moe_forward_op.register_fake
def _het_moe_forward_fake(
    X: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13_list: List[torch.Tensor],
    s13_list: List[torch.Tensor],
    a13_list: List[torch.Tensor],
    w2_list: List[torch.Tensor],
    s2_list: List[torch.Tensor],
    a2_list: List[torch.Tensor],
    rht2_list: List[torch.Tensor],
    start_e: List[int],
    end_e: List[int],
    widths: List[int],
    bits: List[int],
    rht1_signs: Optional[torch.Tensor],
    clamp_lim: float = 0.0,
    force_mode: str = "auto",
    force_mt: int = 0,
    gemv_b_thresh: int = 32,
) -> torch.Tensor:
    return torch.empty_like(X, dtype=torch.bfloat16)


def e8_het_moe_forward(
    X: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    buckets: Sequence[HetMoEBucket],
    rht1_signs: Optional[torch.Tensor] = None,
    clamp_lim: float = 0.0,
    force_mode: str = "auto",
    force_mt: int = 0,
    gemv_b_thresh: int = 32,
) -> torch.Tensor:
    """Zero-divergence 1..4 bucket Heterogeneous `12b/16b` MoE forward (CUDA-Graph & `torch.compile` safe)."""
    empty_f32 = torch.empty((0,), dtype=torch.float32, device=X.device)
    return torch.ops.subfp4_het12b.het_moe_forward(
        X, topk_ids, topk_weights,
        [b.w13 for b in buckets],
        [b.s13 for b in buckets],
        [b.a13 for b in buckets],
        [b.w2 for b in buckets],
        [b.s2 for b in buckets],
        [b.a2 for b in buckets],
        [b.rht2_signs if b.rht2_signs is not None else empty_f32 for b in buckets],
        [int(b.start_e) for b in buckets],
        [int(b.end_e) for b in buckets],
        [int(b.width) for b in buckets],
        [int(b.bits) for b in buckets],
        rht1_signs,
        float(clamp_lim),
        str(force_mode),
        int(force_mt),
        int(gemv_b_thresh),
    )
