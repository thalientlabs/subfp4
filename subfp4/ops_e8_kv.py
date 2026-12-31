"""
SubFP4 v0.7.0 (`ops_e8_kv.py`):
Blackwell `sm_120a` Compressed `E8-KV` Cache Engine (`1M`-Context Collision-Free Request Slots,
Flattened `13.44 MB` Split Scratch, & GQA-Native Triton FlashAttention Prefill)
==============================================================================================
Supports:
  - `e8_k4v2` (`k4v2_nvfp4_e8`):       3.3125 bpw, 106 B/head/tok, 1,696 B/sub-block (16 tokens)
  - `e8_k2v2_qjl` (`k2v2_e8_centered_qjl`): 2.6250 bpw, 84 B/head/tok, 1,344 B/sub-block (16 tokens)
  - `e8_k2v2_gt` (`k2v2_e8_centered_gt`):   2.1250 bpw, 68 B/head/tok, 1,088 B/sub-block (16 tokens)

Production architecture:
  1. Collision-free scheduler-owned `(req_slot, req_epoch)` compact side state (`0.920 MB/req`
     across 13 global layers, 64-token circular recent ring, monotonic epoch invalidation).
  2. Stream-keyed flattened Split-K scratch (`<= 13.443 MB` through `c=16`, `max(B * S(B)) <= 792`),
     with C-ABI bounds verification prior to kernel launch.
  3. GQA-native zero-`repeat_interleave` `BLOCK_M=128` Triton FlashAttention prefill in rotated
     space with O(1) tile-hoisted `+<q, mu>` restoration for native `1,048,576`-token context.
  4. Strict manifest-verified `--ptxas-options=-v` zero-spill compiler using the private
     `~/.cache/subfp4/so_cache` directory.
"""
from __future__ import annotations

import ctypes
import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .e8_codebook import CANONICAL_E8_LUT_U32, decode_all_65536_rm13
from .ops_e8 import (
    CSRC_DIR,
    _compute_so_build_key,
    _so_compile_lock,
    _stage_precompiled_so,
    get_private_so_cache_dir,
)

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:
    triton = None
    tl = None
    HAS_TRITON = False

E8_KV_CU_PATH = CSRC_DIR / "subfp4_e8_kv_sm120.cu"
E8_LUT_CUH_PATH = CSRC_DIR / "e8_lut_const.cuh"
FP4_COMPAT_CUH_PATH = CSRC_DIR / "subfp4_fp4_compat.cuh"

BLOCK_SIZE = 16
HEAD_DIM = 128
SUPPORTED_HEAD_DIMS: Tuple[int, ...] = (64, 128, 256)
PAGE_BYTES_K4V2 = 1696
PAGE_BYTES_K2V2_QJL = 1344
PAGE_BYTES_K2V2 = PAGE_BYTES_K2V2_QJL  # Backward-compatible alias
PAGE_BYTES_K2V2_GT = 1088
MU_SLOTS = 512  # Backward-compatible constant
SINK_TOKENS = 4
RECENT_TOKENS = 64
MU_START_POS = 4
MU_END_POS = 128  # Aligned to --block-size 128 for atomic block-0 APC prefix roots
CTRL_STRIDE = 32  # 128 B exact per request slot per layer
PROOT_CTRL_STRIDE = 4  # 16 B exact per prefix root per layer
DEFAULT_MAX_PREFIX_ROOTS = 256

CTRL_EPOCH = 0
CTRL_MU_COUNT = 1
CTRL_MU_VALID = 2
CTRL_SINK_MASK = 3
CTRL_RING_LO = 4
CTRL_RING_HI = 5
CTRL_OWNED_B0 = 6

PROOT_MU_COUNT = 0
PROOT_MU_VALID = 1
PROOT_SINK_MASK = 2
PROOT_FLAGS = 3
PROOT_FLAG_READY = 1

MODE_NAME_TO_ID = {
    "k4v2_nvfp4_e8": 0,
    "e8_k4v2": 0,
    "k4v2": 0,
    "k2v2_e8_centered_qjl": 1,
    "e8_k2v2_qjl": 1,
    "k2v2_qjl": 1,
    "k2v2": 1,
    "k2v2_e8_centered_gt": 2,
    "e8_k2v2_gt": 2,
    "k2v2_gt": 2,
}
MODE_ID_TO_NAME = {
    0: "k4v2_nvfp4_e8",
    1: "k2v2_e8_centered_qjl",
    2: "k2v2_e8_centered_gt",
}
MODE_ID_TO_PAGE_BYTES = {
    0: PAGE_BYTES_K4V2,
    1: PAGE_BYTES_K2V2_QJL,
    2: PAGE_BYTES_K2V2_GT,
}
MODE_ID_TO_BYTES_PER_HEAD_TOK = {0: 106, 1: 84, 2: 68}

PAGE_BYTES_BY_MODE_HEAD_DIM: Dict[Tuple[int, int], int] = {
    (0, 64): 864,
    (1, 64): 704,
    (2, 64): 544,
    (0, 128): 1696,
    (1, 128): 1344,
    (2, 128): 1088,
    (0, 256): 3392,
    (1, 256): 2688,
    (2, 256): 2176,
}


def validate_head_dim(head_dim: int) -> int:
    hd = int(head_dim)
    if hd not in SUPPORTED_HEAD_DIMS:
        raise ValueError(
            f"[SubFP4 E8-KV] Unsupported head_dim={hd}; expected one of {SUPPORTED_HEAD_DIMS}."
        )
    return hd


def _resolve_mode_id(mode: str | int) -> int:
    if isinstance(mode, int):
        if mode not in (0, 1, 2):
            raise ValueError(f"[SubFP4 E8-KV] Unsupported mode_id={mode}; expected 0, 1, or 2.")
        return int(mode)
    if mode not in MODE_NAME_TO_ID:
        raise ValueError(f"[SubFP4 E8-KV] Unsupported mode={mode!r}; expected one of {sorted(MODE_NAME_TO_ID)}.")
    return MODE_NAME_TO_ID[mode]


def page_bytes(mode: str | int, head_dim: int = HEAD_DIM) -> int:
    """Return exact 16-byte-aligned 16-token sub-block page size for `(mode, head_dim)`."""
    mid = _resolve_mode_id(mode)
    hd = validate_head_dim(head_dim)
    return PAGE_BYTES_BY_MODE_HEAD_DIM[(mid, hd)]


def bytes_per_head_tok(mode: str | int, head_dim: int = HEAD_DIM) -> int:
    """Return exact compressed KV cache bytes per head per token (`page_bytes // 16`)."""
    pb = page_bytes(mode, head_dim)
    assert pb % BLOCK_SIZE == 0
    return pb // BLOCK_SIZE


def page_layout_offsets(mode: str | int, head_dim: int = HEAD_DIM) -> Dict[str, int]:
    """Return exact 16B-aligned SoA page layout offsets matching `subfp4_e8_kv_sm120.cu`."""
    mid = _resolve_mode_id(mode)
    hd = validate_head_dim(head_dim)
    seg_dim = 64 if hd == 64 else 128
    num_segs = 2 if hd == 256 else 1
    seg_pb = PAGE_BYTES_BY_MODE_HEAD_DIM[(mid, seg_dim)]
    pb = num_segs * seg_pb

    if mid == 0:
        k_sf_off = 512 if seg_dim == 64 else 1024
        v_e8_off = 576 if seg_dim == 64 else 1152
        v_sf_off = 832 if seg_dim == 64 else 1664
        out = {
            "head_dim": hd,
            "seg_dim": seg_dim,
            "num_segs": num_segs,
            "seg_page_bytes": seg_pb,
            "page_bytes": pb,
            "bytes_per_head_tok": pb // BLOCK_SIZE,
            "k_off": 0,
            "k_sf_off": k_sf_off,
            "v_e8_off": v_e8_off,
            "v_sf_off": v_sf_off,
            "k_sf_bytes_per_tok": seg_dim // 16,
            "v_sf_bytes_per_tok": 2,
        }
    elif mid == 1:
        k_qjl_off = 256 if seg_dim == 64 else 512
        k_sf_off = 384 if seg_dim == 64 else 768
        k_gam_off = 400 if seg_dim == 64 else 784
        v_e8_off = 416 if seg_dim == 64 else 800
        v_sf_off = 672 if seg_dim == 64 else 1312
        out = {
            "head_dim": hd,
            "seg_dim": seg_dim,
            "num_segs": num_segs,
            "seg_page_bytes": seg_pb,
            "page_bytes": pb,
            "bytes_per_head_tok": pb // BLOCK_SIZE,
            "k_off": 0,
            "k_qjl_off": k_qjl_off,
            "k_sf_off": k_sf_off,
            "k_gam_off": k_gam_off,
            "v_e8_off": v_e8_off,
            "v_sf_off": v_sf_off,
            "k_sf_bytes_per_tok": 1,
            "v_sf_bytes_per_tok": 2,
        }
    else:
        k_sf_off = 256 if seg_dim == 64 else 512
        v_e8_off = 272 if seg_dim == 64 else 544
        v_sf_off = 528 if seg_dim == 64 else 1056
        out = {
            "head_dim": hd,
            "seg_dim": seg_dim,
            "num_segs": num_segs,
            "seg_page_bytes": seg_pb,
            "page_bytes": pb,
            "bytes_per_head_tok": pb // BLOCK_SIZE,
            "k_off": 0,
            "k_sf_off": k_sf_off,
            "v_e8_off": v_e8_off,
            "v_sf_off": v_sf_off,
            "k_sf_bytes_per_tok": 1 if hd == 64 else 2,
            "v_sf_bytes_per_tok": 1 if hd == 64 else 2,
        }
    return out


def _fwht_last_dim_cpu(x: torch.Tensor) -> torch.Tensor:
    """Exact orthonormal Sylvester FWHT along the last power-of-2 dimension."""
    d = int(x.shape[-1])
    y = x.float().reshape(-1, d).clone()
    step = 1
    while step < d:
        y = y.view(-1, d // (2 * step), 2, step)
        a = y[:, :, 0, :].clone()
        b = y[:, :, 1, :].clone()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, d)
        step <<= 1
    return (y * (1.0 / math.sqrt(float(d)))).reshape(x.shape)


def rht_e8kv_cpu(
    x: torch.Tensor,
    signs: Optional[torch.Tensor] = None,
    inverse: bool = False,
) -> torch.Tensor:
    """
    Exact CPU reference for E8-KV orthogonal RHT across `HEAD_DIM in {64, 128, 256}`:
      - `D=64`:  `H_64`
      - `D=128`: `H_128`
      - `D=256`: block-diagonal `2 x H_128` (exact orthogonal involution!)
    Forward (`inverse=False`): `H(x * signs)`. Inverse (`inverse=True`): `H(x) * signs`.
    """
    d = validate_head_dim(int(x.shape[-1]))
    seg_dim = 64 if d == 64 else 128
    num_segs = 2 if d == 256 else 1
    y = x.float()
    s = signs.float().view((1,) * (y.ndim - 1) + (d,)) if signs is not None else None
    if not inverse and s is not None:
        y = y * s
    y = y.reshape(*x.shape[:-1], num_segs, seg_dim)
    y = _fwht_last_dim_cpu(y).reshape(x.shape)
    if inverse and s is not None:
        y = y * s
    return y.to(dtype=x.dtype)


EXPECTED_KERNEL_SUBSTRINGS = [
    "e8_kv_build_tok_meta_kernel",
    "e8_kv_update_ctrl_and_mu_kernel",
    "e8_kv_fork_req_slot_kernel",
    *[f"e8_kv_splitk_reduce_kernelILi{hd}EE" for hd in SUPPORTED_HEAD_DIMS],
    *[f"e8_kv_rht_bf16_kernelILi{hd}EE" for hd in SUPPORTED_HEAD_DIMS],
    *[f"e8_kv_store_kernelILi{m}ELi{hd}EE" for m in (0, 1, 2) for hd in SUPPORTED_HEAD_DIMS],
    *[f"e8_kv_prep_q_kernelILi{m}ELi{hd}EE" for m in (0, 1, 2) for hd in SUPPORTED_HEAD_DIMS],
    *[f"e8_kv_flash_decode_split_kernelILi{m}ELi{hd}EE" for m in (0, 1, 2) for hd in SUPPORTED_HEAD_DIMS],
    *[f"e8_kv_dequant_range_kernelILi{m}ELi{hd}EE" for m in (0, 1, 2) for hd in SUPPORTED_HEAD_DIMS],
    *[f"e8_kv_dequant_rot_range_kernelILi{m}ELi{hd}EE" for m in (0, 1, 2) for hd in SUPPORTED_HEAD_DIMS],
]

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_PTXAS_REPORT_CACHE: Dict[str, Dict[str, Any]] = {}
_DEFAULT_LIB_SINGLETON: Optional[Tuple[ctypes.CDLL, Dict[str, Any]]] = None
_SM_COUNT_CACHE: Dict[int, int] = {}
_M1_TABLE_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
_LAYER_CONST_CACHE: Dict[Tuple[str, int, bool, int], Dict[str, Any]] = {}
_STREAM_SCRATCH_CACHE: Dict[Tuple[str, int, int], Dict[str, Any]] = {}


def _ptr(t: Optional[torch.Tensor]) -> int:
    return int(t.data_ptr()) if t is not None else 0


def _detect_sm_arch(
    device: Optional[int] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    """
    Detect CUDA compile target for E8-KV (`subfp4_e8_kv_sm120.cu`):
      - Uses standard Ampere `sm_80`+ FP16 Tensor Core MMA + `ldmatrix` (zero `a`-suffix PTX),
        paired with `subfp4_fp4_compat.cuh` LUT shims on `< sm_100` / `< sm_89`.
      - Emits plain `f"{major}{minor}"` (`80`, `86`, `89`, `90`, `100`, `103`, `120`, `121`)
        so DGX Spark GB10 (`sm_121`) never hits chip-locked `sm_120a` cubin errors.
    """
    if capability is not None:
        major, minor = int(capability[0]), int(capability[1])
    else:
        dev = torch.cuda.current_device() if device is None else int(device)
        major, minor = torch.cuda.get_device_capability(dev)
    if major < 8:
        raise RuntimeError(f"SubFP4 E8-KV requires NVIDIA Ampere or newer (sm_80+), got sm_{major}{minor}")
    return f"{major}{minor}"


# =============================================================================
# 1. Strict Manifest-Verified `ptxas -v` Zero-Spill Parser & Compiler
# =============================================================================
def parse_ptxas_verbose(stderr_text: str) -> Dict[str, Any]:
    """
    Strict `nvcc --ptxas-options=-v` parser:
      - Initializes stack/spill/reg fields to `None` (never silent `0`) so unparsed entries fail.
      - Verifies every expected kernel specialization in `EXPECTED_KERNEL_SUBSTRINGS` is present.
      - Certifies 0 stack bytes, 0 spill stores, and 0 spill loads across 100% of kernels.
    """
    kernels: List[Dict[str, Any]] = []
    cur_entry: Optional[Dict[str, Any]] = None

    for raw_ln in stderr_text.splitlines():
        ln = raw_ln.strip()
        m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
        if m_fn:
            cur_entry = {
                "name": m_fn.group(1),
                "stack_bytes": None,
                "spill_stores": None,
                "spill_loads": None,
                "registers": None,
                "smem_bytes": 0,
                "cmem_bytes": 0,
            }
            kernels.append(cur_entry)
            continue
        if cur_entry is None:
            continue
        m_sp = re.search(
            r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads",
            ln,
        )
        if m_sp:
            cur_entry["stack_bytes"] = int(m_sp.group(1))
            cur_entry["spill_stores"] = int(m_sp.group(2))
            cur_entry["spill_loads"] = int(m_sp.group(3))
        m_reg = re.search(r"Used\s+(\d+)\s+registers", ln)
        if m_reg:
            cur_entry["registers"] = int(m_reg.group(1))
        m_sm = re.search(r"(\d+)\s+bytes\s+smem", ln)
        if m_sm:
            cur_entry["smem_bytes"] = int(m_sm.group(1))
        m_cm = re.search(r"(\d+)\s+bytes\s+cmem\[0\]", ln)
        if m_cm:
            cur_entry["cmem_bytes"] = int(m_cm.group(1))

    parse_errors: List[str] = []
    for k in kernels:
        for fld in ("stack_bytes", "spill_stores", "spill_loads", "registers"):
            if k[fld] is None:
                parse_errors.append(f"{k['name']} missing parsed field {fld}")

    names = [k["name"] for k in kernels]
    missing_manifest = [sub for sub in EXPECTED_KERNEL_SUBSTRINGS if not any(sub in nm for nm in names)]
    strict_manifest_verified = (len(parse_errors) == 0) and (len(missing_manifest) == 0) and (len(kernels) > 0)

    max_stack = max((k["stack_bytes"] for k in kernels if k["stack_bytes"] is not None), default=-1)
    max_store = max((k["spill_stores"] for k in kernels if k["spill_stores"] is not None), default=-1)
    max_load = max((k["spill_loads"] for k in kernels if k["spill_loads"] is not None), default=-1)
    max_regs = max((k["registers"] for k in kernels if k["registers"] is not None), default=-1)
    zero_spill_certified = strict_manifest_verified and (max_stack == 0) and (max_store == 0) and (max_load == 0)

    return {
        "num_kernels": len(kernels),
        "strict_manifest_verified": strict_manifest_verified,
        "missing_manifest": missing_manifest,
        "parse_errors": parse_errors,
        "zero_spill_certified": zero_spill_certified,
        "max_stack_bytes": max_stack,
        "max_spill_stores": max_store,
        "max_spill_loads": max_load,
        "max_registers": max_regs,
        "kernels": kernels,
        "raw_ptxas": stderr_text,
    }


def _configure_cdll_argtypes(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    ci64 = ctypes.c_int64
    cf = ctypes.c_float

    lib.e8_kv_build_tok_meta_launch.argtypes = [vp, vp, vp, vp, ci, vp, vp, vp, vp, vp]
    lib.e8_kv_build_tok_meta_launch.restype = None

    lib.e8_kv_update_ctrl_and_mu_launch.argtypes = [
        vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci,
        vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
    ]
    lib.e8_kv_update_ctrl_and_mu_launch.restype = None

    lib.e8_kv_store_launch.argtypes = [
        ci,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, vp, ci,
        vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, vp,
    ]
    lib.e8_kv_store_launch.restype = None

    lib.e8_kv_flash_decode_launch.argtypes = [
        ci,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp,
        vp, vp, vp, vp,
        vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, ci, ci, cf, ci, ci, vp,
    ]
    lib.e8_kv_flash_decode_launch.restype = ci

    lib.e8_kv_dequant_range_launch.argtypes = [
        ci,
        vp, vp, ci, ci, ci, ci, ci, ci, ci, ci,
        vp, vp, vp,
        vp, vp,
        vp, vp, vp, vp,
        vp, vp, vp, ci, ci, vp,
    ]
    lib.e8_kv_dequant_range_launch.restype = None

    lib.e8_kv_dequant_rot_range_launch.argtypes = [
        ci,
        vp, vp, ci, ci, ci, ci, ci, ci, ci, ci,
        vp, vp,
        vp,
        vp, vp, vp, vp,
        vp,
        vp, vp, vp, vp,
        ci, ci, vp,
    ]
    lib.e8_kv_dequant_rot_range_launch.restype = None

    lib.e8_kv_rht_bf16_launch.argtypes = [vp, vp, vp, ci64, ci, ci, vp]
    lib.e8_kv_rht_bf16_launch.restype = None

    lib.e8_kv_rht128_bf16_launch.argtypes = [vp, vp, vp, ci64, ci, vp]
    lib.e8_kv_rht128_bf16_launch.restype = None

    lib.e8_kv_fork_req_slot_launch.argtypes = [ci, ci, ci, ci, ci, vp, vp, vp, vp, vp]
    lib.e8_kv_fork_req_slot_launch.restype = None


def compile_e8_kv_lib(
    arch: Optional[str] = None,
    force_rebuild: bool = False,
    require_zero_spill: bool = True,
) -> Tuple[ctypes.CDLL, Dict[str, Any]]:
    global _DEFAULT_LIB_SINGLETON
    if (not force_rebuild) and (arch is None) and (_DEFAULT_LIB_SINGLETON is not None):
        return _DEFAULT_LIB_SINGLETON
    if arch is None:
        arch = _detect_sm_arch()

    if not E8_KV_CU_PATH.is_file():
        raise FileNotFoundError(f"Missing packaged CUDA source: {E8_KV_CU_PATH}")
    deps: List[Path] = [E8_KV_CU_PATH]
    for hdr in (E8_LUT_CUH_PATH, FP4_COMPAT_CUH_PATH):
        if hdr.is_file():
            deps.append(hdr)

    compile_flags = ["-O3", "--use_fast_math", "--ptxas-options=-v", f"-I{CSRC_DIR}"]
    key = _compute_so_build_key(deps, arch, compile_flags)

    if (not force_rebuild) and (key in _LIB_CACHE) and (key in _PTXAS_REPORT_CACHE):
        res = (_LIB_CACHE[key], _PTXAS_REPORT_CACHE[key])
        if _DEFAULT_LIB_SINGLETON is None:
            _DEFAULT_LIB_SINGLETON = res
        return res

    cache_dir = get_private_so_cache_dir()
    so_path = cache_dir / f"libsubfp4_e8_kv_sm{arch}_{key}.so"
    ptx_path = cache_dir / f"libsubfp4_e8_kv_sm{arch}_{key}.ptxas.json"

    report: Optional[Dict[str, Any]] = None
    if (not force_rebuild) and so_path.is_file() and ptx_path.is_file():
        try:
            cand = json.loads(ptx_path.read_text(encoding="utf-8"))
            if cand.get("strict_manifest_verified") and (not require_zero_spill or cand.get("zero_spill_certified")):
                report = cand
        except Exception:
            report = None

    if report is None:
        with _so_compile_lock(so_path):
            if (not force_rebuild) and (not so_path.is_file()):
                _stage_precompiled_so(so_path)
            if (not force_rebuild) and so_path.is_file() and ptx_path.is_file():
                try:
                    cand = json.loads(ptx_path.read_text(encoding="utf-8"))
                    if cand.get("strict_manifest_verified") and (not require_zero_spill or cand.get("zero_spill_certified")):
                        report = cand
                except Exception:
                    report = None

            if report is None:
                nvcc_ver = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=30).stdout.strip()
                tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
                cmd = [
                    "nvcc",
                    "-O3",
                    "--use_fast_math",
                    "--ptxas-options=-v",
                    "-gencode",
                    f"arch=compute_{arch},code=sm_{arch}",
                    f"-I{CSRC_DIR}",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(E8_KV_CU_PATH),
                    "-o",
                    str(tmp_so),
                ]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
                if p.returncode != 0:
                    raise RuntimeError(
                        f"nvcc failed for subfp4_e8_kv_sm120.cu (sm_{arch}):\n{p.stderr[-4000:]}\n{p.stdout[-1000:]}"
                    )
                report = parse_ptxas_verbose((p.stderr or "") + "\n" + (p.stdout or ""))
                report["arch"] = f"sm_{arch}"
                report["so_path"] = str(so_path)
                report["nvcc_version"] = nvcc_ver.splitlines()[-1] if nvcc_ver else ""
                if require_zero_spill and not report["zero_spill_certified"]:
                    try:
                        tmp_so.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise RuntimeError(
                        f"Strict zero-spill check failed on sm_{arch}: "
                        f"manifest_ok={report['strict_manifest_verified']}, missing={report['missing_manifest']}, "
                        f"parse_errors={report['parse_errors']}, max_stack={report['max_stack_bytes']}, "
                        f"max_store={report['max_spill_stores']}, max_load={report['max_spill_loads']}\n"
                        f"{report['raw_ptxas']}"
                    )
                if os.name == "posix":
                    try:
                        os.chmod(tmp_so, 0o700)
                    except OSError:
                        pass
                os.replace(tmp_so, so_path)
                tmp_ptx = cache_dir / f".tmp_{os.getpid()}_{ptx_path.name}"
                tmp_ptx.write_text(json.dumps(report, indent=2), encoding="utf-8")
                os.replace(tmp_ptx, ptx_path)

    lib = ctypes.CDLL(str(so_path))
    _configure_cdll_argtypes(lib)
    _LIB_CACHE[key] = lib
    _PTXAS_REPORT_CACHE[key] = report
    _DEFAULT_LIB_SINGLETON = (lib, report)
    return lib, report


# =============================================================================
# 2. M1 Lookup, Layer Constants, & Split-K Policy
# =============================================================================
def get_m1_lookup_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    k = str(device)
    if k in _M1_TABLE_CACHE:
        return _M1_TABLE_CACHE[k]
    _, all_f32_np = decode_all_65536_rm13(CANONICAL_E8_LUT_U32)
    m1_i = np.round(all_f32_np[32768:]).astype(np.int64)
    a = (m1_i + 8) & 0xF
    keys = np.zeros(m1_i.shape[0], dtype=np.uint64)
    for i in range(8):
        keys |= a[:, i].astype(np.uint64) << np.uint64(4 * i)
    ukeys, ufirst = np.unique(keys, return_index=True)
    m1_keys = torch.from_numpy(ukeys.astype(np.uint32)).to(device=device).contiguous()
    m1_codes = torch.from_numpy((32768 + ufirst).astype(np.uint16)).to(device=device).contiguous()
    _M1_TABLE_CACHE[k] = (m1_keys, m1_codes)
    return m1_keys, m1_codes


def get_layer_rht_qjl_constants(
    layer_idx: int,
    device: torch.device,
    need_qjl: bool = True,
    head_dim: int = HEAD_DIM,
) -> Dict[str, Any]:
    hd = validate_head_dim(head_dim)
    qjl_dim = 64 if hd == 64 else 128
    key = (str(device), int(layer_idx), bool(need_qjl), hd)
    if key in _LAYER_CONST_CACHE:
        return _LAYER_CONST_CACHE[key]

    seed_k = 20261226 + int(layer_idx) * 17
    seed_v = 20265555 + int(layer_idx) * 17
    qjl_seed = 20269999 + int(layer_idx) * 31

    def _rht_signs(seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        bits = torch.randint(0, 2, (hd,), generator=g, dtype=torch.int8)
        return torch.where(bits == 0, -1.0, 1.0).to(device=device, dtype=torch.float32).contiguous()

    s_mat = s_t_mat = s_bf16 = None
    if need_qjl:
        g_q = torch.Generator(device="cpu")
        g_q.manual_seed(qjl_seed)
        gauss = torch.randn((qjl_dim, qjl_dim), generator=g_q, dtype=torch.float32)
        q_mat, r_mat = torch.linalg.qr(gauss)
        diag_sign = torch.sign(torch.diag(r_mat))
        diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
        s_mat = ((q_mat * diag_sign.unsqueeze(0)) * math.sqrt(float(qjl_dim))).to(
            device=device, dtype=torch.float32
        ).contiguous()
        s_t_mat = s_mat.T.contiguous()
        s_bf16 = s_mat.to(torch.bfloat16).contiguous()

    consts = {
        "head_dim": hd,
        "qjl_dim": qjl_dim,
        "rht_signs_k": _rht_signs(seed_k),
        "rht_signs_v": _rht_signs(seed_v),
        "qjl_s": s_mat,
        "qjl_s_t": s_t_mat,
        "qjl_s_bf16": s_bf16,
        "seed_k": seed_k,
        "seed_v": seed_v,
        "qjl_seed": qjl_seed,
    }
    _LAYER_CONST_CACHE[key] = consts
    return consts


def choose_num_splits(B: int, max_seq_len: int, H_kv: int = 2, sm_count: int = 188) -> int:
    num_blocks = (max(1, int(max_seq_len)) + BLOCK_SIZE - 1) // BLOCK_SIZE
    if num_blocks <= 16:
        return 4
    waves = 2 if (num_blocks * B * H_kv >= sm_count * 100) else 1
    target_ctas = sm_count * waves
    cta_splits = max(1, (target_ctas + B * H_kv - 1) // max(1, B * H_kv))
    max_ctas = max(1, num_blocks // 12)
    cta_splits = max(1, min(sm_count * 2, cta_splits, max_ctas))
    return cta_splits * 4


def compute_max_bs_product(max_b: int, max_seq_len: int, H_kv: int = 2, sm_count: int = 188) -> int:
    """Compute exact `max_{1 <= b <= max_b} b * choose_num_splits(b, max_seq_len, H_kv, sm_count)`."""
    return max(b * choose_num_splits(b, max_seq_len, H_kv, sm_count) for b in range(1, max(1, int(max_b)) + 1))


def _get_stream_scratch(device: torch.device, head_dim: int = HEAD_DIM) -> Dict[str, Any]:
    hd = validate_head_dim(head_dim)
    stream_id = int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else 0
    k = (str(device), stream_id, hd)
    sc = _STREAM_SCRATCH_CACHE.get(k)
    if sc is None and device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        def_id = int(torch.cuda.default_stream(device).cuda_stream)
        sc = _STREAM_SCRATCH_CACHE.get((str(device), def_id, hd))
        if sc is None:
            for (d_str, _sid, c_hd), cand in _STREAM_SCRATCH_CACHE.items():
                if d_str == str(device) and c_hd == hd and cand.get("partial_o") is not None:
                    sc = cand
                    break
    if sc is None:
        sc = {
            "head_dim": hd,
            "max_b": 0,
            "max_hq": 0,
            "prod_cap": 0,
            "need_qjl": False,
            "q_rot_f16": None,
            "q_qjl_f16": None,
            "q_dot_mu": None,
            "partial_o": None,
            "partial_m": None,
            "partial_l": None,
            "max_meta_toks": 0,
            "tok_pos": None,
            "tok_req_slot": None,
            "tok_req_epoch": None,
            "tok_seq_len": None,
            "pf_tile_toks": 0,
            "pf_h_kv": 0,
            "pf_k_rot": None,
            "pf_v_rot": None,
            "pf_z_scaled": None,
            "pf_is_cen": None,
            "pf_acc_o": None,
            "pf_acc_m": None,
            "pf_acc_l": None,
            "pf_acc_sq": 0,
            "pf_acc_hq": 0,
            "legacy_k": None,
            "legacy_v": None,
        }
        _STREAM_SCRATCH_CACHE[k] = sc
    return sc


def clear_stream_scratch_cache() -> None:
    _STREAM_SCRATCH_CACHE.clear()


# =============================================================================
# 3. Compact Collision-Free Request-Slot Side State (`0.920 MB/req` across 13L)
# =============================================================================
class E8KVCacheSideState:
    """
    Collision-free scheduler-assigned request-slot side state (`70,784 B/req/layer` = `0.920 MB/req`
    across 13 global layers -> `3.681 MB` @ `c=4`, `14.723 MB` @ `c=16`) + stream-keyed flattened
    `<= 13.443 MB` split scratch through `c=16`.
    """

    def __init__(
        self,
        layer_idx: int,
        H_kv: int,
        mode: str = "e8_k2v2_qjl",
        device: torch.device | str = "cuda",
        enable_bf16_window: bool = True,
        enable_mu_centering: Optional[bool] = None,
        max_reqs: int = 16,
        center_start_pos: int = MU_END_POS,
        max_prefix_roots: int = DEFAULT_MAX_PREFIX_ROOTS,
        head_dim: int = HEAD_DIM,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.H_kv = int(H_kv)
        self.head_dim = validate_head_dim(head_dim)
        self.qjl_dim = 64 if self.head_dim == 64 else 128
        self.mode_id = MODE_NAME_TO_ID[mode]
        self.mode_name = MODE_ID_TO_NAME[self.mode_id]
        self.page_bytes = page_bytes(self.mode_id, self.head_dim)
        self.bytes_per_head_tok = bytes_per_head_tok(self.mode_id, self.head_dim)
        self.max_reqs = max(1, int(max_reqs))
        self.max_prefix_roots = max(0, int(max_prefix_roots))
        self.device = torch.device(device)
        self.enable_bf16_window = bool(enable_bf16_window)
        if enable_mu_centering is None:
            self.enable_mu_centering = self.mode_id in (1, 2)
        else:
            self.enable_mu_centering = bool(enable_mu_centering)
        self.center_start_pos = int(center_start_pos)

        need_qjl = self.mode_id == 1
        consts = get_layer_rht_qjl_constants(
            self.layer_idx, self.device, need_qjl=need_qjl, head_dim=self.head_dim
        )
        self.rht_signs_k = consts["rht_signs_k"]
        self.rht_signs_v = consts["rht_signs_v"]
        self.qjl_s = consts["qjl_s"]
        self.qjl_s_t = consts["qjl_s_t"]
        self.qjl_s_bf16 = consts["qjl_s_bf16"]
        self.m1_keys, self.m1_codes = get_m1_lookup_tables(self.device)

        if self.enable_mu_centering:
            self.mu_buf = torch.zeros((self.max_reqs, H_kv, self.head_dim), dtype=torch.float32, device=self.device)
        else:
            self.mu_buf = None

        self.ctrl = torch.zeros((self.max_reqs, CTRL_STRIDE), dtype=torch.int32, device=self.device)
        self.ctrl[:, CTRL_RING_LO] = -1
        self.ctrl[:, CTRL_RING_HI] = -1
        self.ctrl[:, CTRL_OWNED_B0] = -1

        if self.enable_bf16_window:
            self.bf16_sink_k = torch.empty((self.max_reqs, SINK_TOKENS, H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device)
            self.bf16_sink_v = torch.empty((self.max_reqs, SINK_TOKENS, H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device)
            self.bf16_recent_k = torch.empty((self.max_reqs, RECENT_TOKENS, H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device)
            self.bf16_recent_v = torch.empty((self.max_reqs, RECENT_TOKENS, H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device)
        else:
            self.bf16_sink_k = self.bf16_sink_v = None
            self.bf16_recent_k = self.bf16_recent_v = None

        # Lightweight physical-block `b0`-keyed GPU Prefix-Root Table (~17.11 MB across 13 layers @ 256 roots, D=128)
        if self.max_prefix_roots > 0:
            self.prefix_root_tag: Optional[torch.Tensor] = torch.full(
                (self.max_prefix_roots,), -1, dtype=torch.int32, device=self.device
            )
            self.prefix_root_ctrl: Optional[torch.Tensor] = torch.zeros(
                (self.max_prefix_roots, PROOT_CTRL_STRIDE), dtype=torch.int32, device=self.device
            )
            if self.enable_mu_centering:
                self.prefix_root_mu: Optional[torch.Tensor] = torch.zeros(
                    (self.max_prefix_roots, H_kv, self.head_dim), dtype=torch.float32, device=self.device
                )
            else:
                self.prefix_root_mu = None
            if self.enable_bf16_window:
                self.prefix_root_sink_k: Optional[torch.Tensor] = torch.empty(
                    (self.max_prefix_roots, SINK_TOKENS, H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device
                )
                self.prefix_root_sink_v: Optional[torch.Tensor] = torch.empty(
                    (self.max_prefix_roots, SINK_TOKENS, H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device
                )
            else:
                self.prefix_root_sink_k = self.prefix_root_sink_v = None
        else:
            self.prefix_root_tag = None
            self.prefix_root_ctrl = None
            self.prefix_root_mu = None
            self.prefix_root_sink_k = None
            self.prefix_root_sink_v = None

        self.err_flag = torch.zeros((1,), dtype=torch.int32, device=self.device)

    def side_state_nbytes(self) -> int:
        tot = 0
        for t in (
            self.mu_buf,
            self.ctrl,
            self.bf16_sink_k,
            self.bf16_sink_v,
            self.bf16_recent_k,
            self.bf16_recent_v,
        ):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot

    def prefix_root_nbytes(self) -> int:
        tot = 0
        for t in (
            self.prefix_root_tag,
            self.prefix_root_ctrl,
            self.prefix_root_mu,
            self.prefix_root_sink_k,
            self.prefix_root_sink_v,
        ):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot

    def total_side_state_nbytes(self) -> int:
        return self.side_state_nbytes() + self.prefix_root_nbytes()

    def reset_side_state(self) -> None:
        self.ctrl.zero_()
        self.ctrl[:, CTRL_RING_LO] = -1
        self.ctrl[:, CTRL_RING_HI] = -1
        self.ctrl[:, CTRL_OWNED_B0] = -1
        if self.mu_buf is not None:
            self.mu_buf.zero_()
        if self.prefix_root_tag is not None:
            self.prefix_root_tag.fill_(-1)
        if self.prefix_root_ctrl is not None:
            self.prefix_root_ctrl.zero_()
        if self.prefix_root_mu is not None:
            self.prefix_root_mu.zero_()
        self.err_flag.zero_()

    def invalidate_prefix_root(self, b0: int) -> None:
        if self.max_prefix_roots > 0 and self.prefix_root_tag is not None and b0 >= 0:
            r_idx = int(b0) % self.max_prefix_roots
            if int(self.prefix_root_tag[r_idx].item()) == int(b0):
                self.prefix_root_tag[r_idx] = -1
                if self.prefix_root_ctrl is not None:
                    self.prefix_root_ctrl[r_idx, PROOT_FLAGS] = 0

    def invalidate_slot(self, req_slot: int) -> None:
        if 0 <= req_slot < self.max_reqs:
            self.ctrl[req_slot].zero_()
            self.ctrl[req_slot, CTRL_RING_LO] = -1
            self.ctrl[req_slot, CTRL_RING_HI] = -1
            self.ctrl[req_slot, CTRL_OWNED_B0] = -1

    def fork_slot(self, src_slot: int, dst_slot: int, dst_epoch: int) -> None:
        lib, _ = compile_e8_kv_lib()
        stream = int(torch.cuda.current_stream(self.device).cuda_stream)
        lib.e8_kv_fork_req_slot_launch(
            int(src_slot),
            int(dst_slot),
            int(dst_epoch),
            self.H_kv,
            self.head_dim,
            _ptr(self.mu_buf),
            _ptr(self.bf16_sink_k),
            _ptr(self.bf16_sink_v),
            _ptr(self.ctrl),
            stream,
        )

    def ensure_flattened_split_buffers(
        self,
        B: int,
        H_q: int,
        num_splits: int,
        prealloc_max_b: Optional[int] = None,
        prealloc_max_seq_len: int = 1_048_576,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Stream-keyed flattened split scratch: allocates `prod_cap = max(B * S(B))` (= 792 through
        c=16 on 188 SMs) -> `13.443 MB` total at `D=128` instead of rectangular `[max_B, H_q, 752, D]`.
        """
        total_splits = ((max(1, int(num_splits)) + 3) // 4) * 4
        need_prod = int(B) * total_splits
        need_qjl = self.mode_id == 1
        sc = _get_stream_scratch(self.device, self.head_dim)

        need_alloc = (
            sc["partial_o"] is None
            or B > sc["max_b"]
            or H_q > sc["max_hq"]
            or need_prod > sc["prod_cap"]
            or (need_qjl and sc["q_qjl_f16"] is None)
        )
        if need_alloc:
            if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"[SubFP4 E8-KV] Attempted to grow flattened split scratch during CUDA Graph capture: "
                    f"need (B={B}, H_q={H_q}, B*S={need_prod}) vs cap (max_b={sc['max_b']}, "
                    f"max_hq={sc['max_hq']}, prod_cap={sc['prod_cap']})"
                )
            if self.device.type == "cuda":
                dev_i = self.device.index if self.device.index is not None else 0
                sm_cnt = _SM_COUNT_CACHE.get(dev_i)
                if sm_cnt is None:
                    sm_cnt = torch.cuda.get_device_properties(dev_i).multi_processor_count
                    _SM_COUNT_CACHE[dev_i] = sm_cnt
            else:
                sm_cnt = 188

            target_max_b = max(sc["max_b"], int(B), int(prealloc_max_b or B))
            policy_prod = compute_max_bs_product(target_max_b, prealloc_max_seq_len, self.H_kv, sm_cnt)
            target_prod = max(sc["prod_cap"], need_prod, policy_prod)
            target_hq = max(sc["max_hq"], int(H_q))

            sc["max_b"] = target_max_b
            sc["max_hq"] = target_hq
            sc["prod_cap"] = target_prod
            sc["need_qjl"] = sc["need_qjl"] or need_qjl

            sc["q_rot_f16"] = torch.empty((target_max_b, target_hq, self.head_dim), dtype=torch.float16, device=self.device)
            sc["q_qjl_f16"] = (
                torch.empty((target_max_b, target_hq, self.head_dim), dtype=torch.float16, device=self.device)
                if sc["need_qjl"]
                else None
            )
            sc["q_dot_mu"] = torch.empty((target_max_b, target_hq), dtype=torch.float32, device=self.device)
            flat_slots = target_prod * target_hq
            sc["partial_o"] = torch.empty((flat_slots, self.head_dim), dtype=torch.float32, device=self.device)
            sc["partial_m"] = torch.empty((flat_slots,), dtype=torch.float32, device=self.device)
            sc["partial_l"] = torch.empty((flat_slots,), dtype=torch.float32, device=self.device)

        max_partial_slots = int(sc["prod_cap"]) * int(sc["max_hq"])
        return (
            sc["q_rot_f16"],
            sc["q_qjl_f16"],
            sc["q_dot_mu"],
            sc["partial_o"],
            sc["partial_m"],
            sc["partial_l"],
            max_partial_slots,
        )

    def ensure_split_buffers(
        self, B: int, H_q: int, num_splits: int
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        q_rot, q_qjl, q_mu, po, pm, pl, _ = self.ensure_flattened_split_buffers(B, H_q, num_splits)
        return q_rot, q_qjl, q_mu, po, pm, pl

    def split_scratch_nbytes(self) -> int:
        sc = _get_stream_scratch(self.device, self.head_dim)
        tot = 0
        for k in ("q_rot_f16", "q_qjl_f16", "q_dot_mu", "partial_o", "partial_m", "partial_l"):
            t = sc.get(k)
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot

    def ensure_tok_meta_buffers(self, num_tokens: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sc = _get_stream_scratch(self.device, self.head_dim)
        if num_tokens > sc["max_meta_toks"] or sc["tok_pos"] is None:
            cap = max(sc["max_meta_toks"], num_tokens, 8192)
            sc["max_meta_toks"] = cap
            sc["tok_pos"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
            sc["tok_req_slot"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
            sc["tok_req_epoch"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
            sc["tok_seq_len"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
        return (
            sc["tok_pos"][:num_tokens],
            sc["tok_req_slot"][:num_tokens],
            sc["tok_req_epoch"][:num_tokens],
            sc["tok_seq_len"][:num_tokens],
        )

    def ensure_gqa_prefill_scratch(
        self, tile_tokens: int, S_q: int, H_q: int, need_z: bool, need_cen: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        sc = _get_stream_scratch(self.device, self.head_dim)
        if sc["pf_k_rot"] is None or sc["pf_tile_toks"] < tile_tokens or sc["pf_h_kv"] != self.H_kv:
            sc["pf_tile_toks"] = tile_tokens
            sc["pf_h_kv"] = self.H_kv
            sc["pf_k_rot"] = torch.empty((self.H_kv, tile_tokens, self.head_dim), dtype=torch.bfloat16, device=self.device)
            sc["pf_v_rot"] = torch.empty((self.H_kv, tile_tokens, self.head_dim), dtype=torch.bfloat16, device=self.device)
            sc["pf_z_scaled"] = None
            sc["pf_is_cen"] = None
        if need_z and (sc["pf_z_scaled"] is None or sc["pf_z_scaled"].shape[1] < tile_tokens):
            sc["pf_z_scaled"] = torch.empty((self.H_kv, sc["pf_tile_toks"], self.head_dim), dtype=torch.bfloat16, device=self.device)
        if need_cen and (sc["pf_is_cen"] is None or sc["pf_is_cen"].shape[1] < tile_tokens):
            sc["pf_is_cen"] = torch.empty((self.H_kv, sc["pf_tile_toks"]), dtype=torch.uint8, device=self.device)
        if sc["pf_acc_o"] is None or sc["pf_acc_sq"] < S_q or sc["pf_acc_hq"] < H_q:
            cap_sq = max(sc["pf_acc_sq"], S_q)
            cap_hq = max(sc["pf_acc_hq"], H_q)
            sc["pf_acc_sq"] = cap_sq
            sc["pf_acc_hq"] = cap_hq
            sc["pf_acc_o"] = torch.empty((cap_hq, cap_sq, self.head_dim), dtype=torch.float32, device=self.device)
            sc["pf_acc_m"] = torch.empty((cap_hq, cap_sq), dtype=torch.float32, device=self.device)
            sc["pf_acc_l"] = torch.empty((cap_hq, cap_sq), dtype=torch.float32, device=self.device)
        return (
            sc["pf_k_rot"],
            sc["pf_v_rot"],
            sc["pf_z_scaled"] if need_z else None,
            sc["pf_is_cen"] if need_cen else None,
            sc["pf_acc_o"][:H_q, :S_q],
            sc["pf_acc_m"][:H_q, :S_q],
            sc["pf_acc_l"][:H_q, :S_q],
        )

    def ensure_prefill_scratch(self, tile_tokens: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
        sc = _get_stream_scratch(self.device, self.head_dim)
        if sc["legacy_k"] is None or sc["legacy_k"].shape[0] < tile_tokens or sc["legacy_k"].shape[1] != self.H_kv:
            sc["legacy_k"] = torch.empty((tile_tokens, self.H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device)
            sc["legacy_v"] = torch.empty((tile_tokens, self.H_kv, self.head_dim), dtype=torch.bfloat16, device=self.device)
        return sc["legacy_k"], sc["legacy_v"]


# =============================================================================
# 4. Python Op Wrappers (Zero Host Syncs, CUDA-Graph Safe)
# =============================================================================
def e8_kv_build_tok_meta(
    q_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    req_slots: torch.Tensor,
    req_epochs: torch.Tensor,
    num_tokens: int,
    state: E8KVCacheSideState,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    tok_pos, tok_rs, tok_re, tok_slen = state.ensure_tok_meta_buffers(num_tokens)
    num_seqs = int(seq_lens.shape[0])
    if num_seqs <= 0 or num_tokens <= 0:
        return tok_pos, tok_rs, tok_re, tok_slen
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(seq_lens.device).cuda_stream)
    lib.e8_kv_build_tok_meta_launch(
        _ptr(q_start_loc),
        _ptr(seq_lens),
        _ptr(req_slots),
        _ptr(req_epochs),
        num_seqs,
        _ptr(tok_pos),
        _ptr(tok_rs),
        _ptr(tok_re),
        _ptr(tok_slen),
        stream,
    )
    return tok_pos, tok_rs, tok_re, tok_slen


def e8_kv_update_ctrl_and_mu(
    K_in: torch.Tensor,
    q_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    req_slots: torch.Tensor,
    req_epochs: torch.Tensor,
    state: E8KVCacheSideState,
    slot_mapping: Optional[torch.Tensor] = None,
    block_tables: Optional[torch.Tensor] = None,
    block_size: int = MU_END_POS,
) -> None:
    num_seqs = int(seq_lens.shape[0])
    if num_seqs <= 0:
        return
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(K_in.device).cuda_stream)
    max_blk = int(block_tables.shape[1]) if block_tables is not None else 0
    eff_roots = state.max_prefix_roots if (int(block_size) >= MU_END_POS and max_blk > 0) else 0
    lib.e8_kv_update_ctrl_and_mu_launch(
        _ptr(K_in),
        _ptr(slot_mapping),
        _ptr(q_start_loc),
        _ptr(seq_lens),
        _ptr(block_tables),
        _ptr(req_slots),
        _ptr(req_epochs),
        num_seqs,
        max_blk,
        state.max_reqs,
        state.H_kv,
        state.head_dim,
        1 if state.enable_mu_centering else 0,
        eff_roots,
        _ptr(state.mu_buf),
        _ptr(state.ctrl),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.prefix_root_mu if eff_roots > 0 else None),
        _ptr(state.prefix_root_sink_k if eff_roots > 0 else None),
        _ptr(state.prefix_root_sink_v if eff_roots > 0 else None),
        _ptr(state.prefix_root_ctrl if eff_roots > 0 else None),
        _ptr(state.prefix_root_tag if eff_roots > 0 else None),
        stream,
    )


def e8_kv_store(
    K_in: torch.Tensor,
    V_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    paged_kv: torch.Tensor,
    state: E8KVCacheSideState,
    tok_pos: Optional[torch.Tensor] = None,
    tok_req_slot: Optional[torch.Tensor] = None,
    tok_req_epoch: Optional[torch.Tensor] = None,
    tok_seq_len: Optional[torch.Tensor] = None,
    block_size: int = BLOCK_SIZE,
    lsq_iters: int = 1,
) -> None:
    num_tokens = int(K_in.shape[0])
    if num_tokens <= 0:
        return
    assert int(K_in.shape[-1]) == state.head_dim and int(V_in.shape[-1]) == state.head_dim, (
        f"Expected K/V head_dim={state.head_dim}, got K={int(K_in.shape[-1])}, V={int(V_in.shape[-1])}"
    )
    assert block_size % BLOCK_SIZE == 0 and block_size >= BLOCK_SIZE
    sub_per_blk = block_size // BLOCK_SIZE
    eff_roots = state.max_prefix_roots if int(block_size) >= MU_END_POS else 0
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(K_in.device).cuda_stream)
    lib.e8_kv_store_launch(
        state.mode_id,
        _ptr(K_in),
        _ptr(V_in),
        _ptr(slot_mapping),
        _ptr(tok_pos),
        _ptr(tok_req_slot),
        _ptr(tok_req_epoch),
        _ptr(tok_seq_len),
        _ptr(paged_kv),
        _ptr(state.rht_signs_k),
        _ptr(state.rht_signs_v),
        _ptr(state.qjl_s if state.mode_id == 1 else None),
        _ptr(state.m1_keys),
        _ptr(state.m1_codes),
        int(state.m1_keys.numel()),
        _ptr(state.mu_buf),
        _ptr(state.ctrl),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.bf16_recent_k),
        _ptr(state.bf16_recent_v),
        _ptr(state.prefix_root_sink_k if eff_roots > 0 else None),
        _ptr(state.prefix_root_sink_v if eff_roots > 0 else None),
        _ptr(state.prefix_root_tag if eff_roots > 0 else None),
        num_tokens,
        state.H_kv,
        int(sub_per_blk),
        state.max_reqs,
        eff_roots,
        state.center_start_pos,
        int(lsq_iters),
        state.head_dim,
        stream,
    )


def e8_kv_flash_decode(
    Q_in: torch.Tensor,
    paged_kv: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    state: E8KVCacheSideState,
    req_slots: Optional[torch.Tensor] = None,
    req_epochs: Optional[torch.Tensor] = None,
    attn_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    use_bf16_window: Optional[bool] = None,
    max_seq_len_hint: Optional[int] = None,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    B, H_q, D = int(Q_in.shape[0]), int(Q_in.shape[1]), int(Q_in.shape[2])
    assert D == state.head_dim, f"Expected D={state.head_dim}, got {D}"
    assert block_size % BLOCK_SIZE == 0 and block_size >= BLOCK_SIZE
    sub_per_blk = block_size // BLOCK_SIZE
    if not Q_in.is_contiguous():
        Q_in = Q_in.contiguous()
    if not block_tables.is_contiguous():
        block_tables = block_tables.contiguous()
    if not seq_lens.is_contiguous():
        seq_lens = seq_lens.contiguous()
    if out is None:
        out = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=Q_in.device)
    out_needs_copy = not out.is_contiguous()
    out_contig = torch.empty((B, H_q, D), dtype=out.dtype, device=out.device) if out_needs_copy else out
    if attn_scale is None:
        attn_scale = 1.0 / math.sqrt(float(D))
    if req_slots is None:
        req_slots = torch.arange(B, dtype=torch.int32, device=Q_in.device) % state.max_reqs
    elif not req_slots.is_contiguous():
        req_slots = req_slots.contiguous()
    if req_epochs is None:
        req_epochs = torch.ones((B,), dtype=torch.int32, device=Q_in.device)
    elif not req_epochs.is_contiguous():
        req_epochs = req_epochs.contiguous()
    if num_splits is None:
        msl = int(max_seq_len_hint) if max_seq_len_hint is not None else int(block_tables.shape[1] * block_size)
        dev_i = Q_in.device.index if Q_in.device.index is not None else 0
        sm_cnt = _SM_COUNT_CACHE.get(dev_i)
        if sm_cnt is None:
            sm_cnt = torch.cuda.get_device_properties(dev_i).multi_processor_count
            _SM_COUNT_CACHE[dev_i] = sm_cnt
        num_splits = choose_num_splits(B, msl, state.H_kv, sm_cnt)
    num_splits = max(1, int(num_splits))
    q_rot, q_qjl, q_mu, po, pm, pl, max_partial_slots = state.ensure_flattened_split_buffers(B, H_q, num_splits)
    use_win = 1 if (state.enable_bf16_window if use_bf16_window is None else use_bf16_window) else 0

    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(Q_in.device).cuda_stream)
    rc = lib.e8_kv_flash_decode_launch(
        state.mode_id,
        _ptr(Q_in),
        _ptr(paged_kv),
        _ptr(block_tables),
        _ptr(seq_lens),
        _ptr(req_slots),
        _ptr(req_epochs),
        _ptr(state.rht_signs_k),
        _ptr(state.rht_signs_v),
        _ptr(state.qjl_s if state.mode_id == 1 else None),
        _ptr(state.mu_buf),
        _ptr(state.ctrl),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.bf16_recent_k),
        _ptr(state.bf16_recent_v),
        _ptr(state.err_flag),
        _ptr(q_rot),
        _ptr(q_qjl),
        _ptr(q_mu),
        _ptr(po),
        _ptr(pm),
        _ptr(pl),
        _ptr(out_contig),
        B,
        H_q,
        state.H_kv,
        int(block_tables.shape[1]),
        int(sub_per_blk),
        state.max_reqs,
        num_splits,
        max_partial_slots,
        float(attn_scale),
        use_win,
        state.head_dim,
        stream,
    )
    if rc != 0:
        raise RuntimeError(
            f"[SubFP4 E8-KV] C ABI decode launch rejected (rc={rc}): "
            f"B={B}, H_q={H_q}, D={D}, num_splits={num_splits}, max_partial_slots={max_partial_slots}"
        )
    if out_needs_copy:
        out.copy_(out_contig)
    return out


def e8_kv_dequant_range(
    paged_kv: torch.Tensor,
    block_table_1d: torch.Tensor,
    tok_start: int,
    n_toks: int,
    seq_len: int,
    state: E8KVCacheSideState,
    req_slot: int = 0,
    req_epoch: int = 1,
    K_out: Optional[torch.Tensor] = None,
    V_out: Optional[torch.Tensor] = None,
    use_bf16_window: Optional[bool] = None,
    block_size: int = BLOCK_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    sub_per_blk = block_size // BLOCK_SIZE
    if K_out is None:
        K_out = torch.empty((n_toks, state.H_kv, state.head_dim), dtype=torch.bfloat16, device=paged_kv.device)
    if V_out is None:
        V_out = torch.empty((n_toks, state.H_kv, state.head_dim), dtype=torch.bfloat16, device=paged_kv.device)
    use_win = 1 if (state.enable_bf16_window if use_bf16_window is None else use_bf16_window) else 0
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(paged_kv.device).cuda_stream)
    lib.e8_kv_dequant_range_launch(
        state.mode_id,
        _ptr(paged_kv),
        _ptr(block_table_1d),
        int(tok_start),
        int(n_toks),
        int(seq_len),
        state.H_kv,
        int(sub_per_blk),
        int(req_slot),
        int(req_epoch),
        state.max_reqs,
        _ptr(state.rht_signs_k),
        _ptr(state.rht_signs_v),
        _ptr(state.qjl_s_t if state.mode_id == 1 else None),
        _ptr(state.mu_buf),
        _ptr(state.ctrl),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.bf16_recent_k),
        _ptr(state.bf16_recent_v),
        _ptr(state.err_flag),
        _ptr(K_out),
        _ptr(V_out),
        use_win,
        state.head_dim,
        stream,
    )
    return K_out, V_out


def e8_kv_rht_bf16(
    x: torch.Tensor, signs: torch.Tensor, inverse: bool = False, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    hd = validate_head_dim(int(x.shape[-1]))
    assert x.dtype == torch.bfloat16 and x.is_contiguous()
    if out is None:
        out = torch.empty_like(x)
    n_vecs = x.numel() // hd
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(x.device).cuda_stream)
    lib.e8_kv_rht_bf16_launch(_ptr(x), _ptr(signs), _ptr(out), int(n_vecs), 1 if inverse else 0, hd, stream)
    return out


def e8_kv_rht128_bf16(
    x: torch.Tensor, signs: torch.Tensor, inverse: bool = False, out: Optional[torch.Tensor] = None
) -> torch.Tensor:
    assert x.shape[-1] == HEAD_DIM and x.dtype == torch.bfloat16 and x.is_contiguous()
    return e8_kv_rht_bf16(x, signs, inverse=inverse, out=out)


# =============================================================================
# 5. GQA-Native Zero-`repeat_interleave` Triton Online-LSE FlashAttention Prefill
# =============================================================================
if HAS_TRITON:
    @triton.jit
    def _e8_kv_gqa_online_flash_tile_kernel(
        Q_ptr, K_ptr, V_ptr,
        QMU_ptr, CEN_ptr,
        ACC_O_ptr, ACC_M_ptr, ACC_L_ptr,
        OUT_ptr,
        stride_qh, stride_qm, stride_qd,
        stride_kh, stride_kn, stride_kd,
        stride_vh, stride_vn, stride_vd,
        stride_qmu_h, stride_qmu_m,
        stride_cen_h, stride_cen_n,
        stride_oh, stride_om, stride_od,
        stride_ml_h, stride_ml_m,
        stride_out_m, stride_out_h, stride_out_d,
        S_q, T_k,
        scale_log2,
        GQA: tl.constexpr,
        HEAD_D: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_MU_MASKED: tl.constexpr,
        ALL_CENTERED: tl.constexpr,
        IS_CAUSAL: tl.constexpr,
        IS_FIRST: tl.constexpr,
        IS_LAST: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        h_q = tl.program_id(1)
        h_kv = h_q // GQA

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_D)
        m_mask = offs_m < S_q

        q_ptrs = Q_ptr + h_q * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        if HAS_MU_MASKED or ALL_CENTERED:
            q_mu = tl.load(QMU_ptr + h_q * stride_qmu_h + offs_m * stride_qmu_m, mask=m_mask, other=0.0)

        m_t = tl.full([BLOCK_M], -1.0e30, dtype=tl.float32)
        l_t = tl.zeros([BLOCK_M], dtype=tl.float32)
        o_t = tl.zeros([BLOCK_M, HEAD_D], dtype=tl.float32)

        n_end = T_k
        if IS_CAUSAL:
            n_end = tl.minimum(T_k, (pid_m + 1) * BLOCK_M)

        k_base = K_ptr + h_kv * stride_kh
        v_base = V_ptr + h_kv * stride_vh
        cen_base = CEN_ptr + h_kv * stride_cen_h

        for start_n in range(0, n_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < T_k

            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :] * stride_kd, mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k))

            if HAS_MU_MASKED:
                cen_u8 = tl.load(cen_base + offs_n * stride_cen_n, mask=n_mask, other=0)
                cen_f = (cen_u8 != 0).to(tl.float32)
                qk += q_mu[:, None] * cen_f[None, :]

            qk *= scale_log2
            if IS_CAUSAL:
                valid = n_mask[None, :] & (offs_n[None, :] <= offs_m[:, None])
                qk = tl.where(valid, qk, -1.0e30)
            else:
                if start_n + BLOCK_N > T_k:
                    qk = tl.where(n_mask[None, :], qk, -1.0e30)

            m_ij = tl.max(qk, axis=1)
            m_new = tl.maximum(m_t, m_ij)
            alpha = tl.exp2(m_t - m_new)
            p = tl.exp2(qk - m_new[:, None])
            if IS_CAUSAL:
                p = tl.where(valid, p, 0.0)
            elif start_n + BLOCK_N > T_k:
                p = tl.where(n_mask[None, :], p, 0.0)
            l_t = l_t * alpha + tl.sum(p, axis=1)
            o_t = o_t * alpha[:, None]

            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd, mask=n_mask[:, None], other=0.0)
            o_t += tl.dot(p.to(tl.bfloat16), v)
            m_t = m_new

        if ALL_CENTERED:
            m_t = tl.where(l_t > 0.0, m_t + q_mu * scale_log2, m_t)

        if IS_FIRST:
            m_fin = m_t
            l_fin = l_t
            o_fin = o_t
        else:
            ml_off = h_q * stride_ml_h + offs_m * stride_ml_m
            m_old = tl.load(ACC_M_ptr + ml_off, mask=m_mask, other=-1.0e30)
            l_old = tl.load(ACC_L_ptr + ml_off, mask=m_mask, other=0.0)
            o_ptrs = ACC_O_ptr + h_q * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
            o_old = tl.load(o_ptrs, mask=m_mask[:, None], other=0.0)

            m_fin = tl.maximum(m_old, m_t)
            a_old = tl.where(l_old > 0.0, tl.exp2(m_old - m_fin), 0.0)
            a_new = tl.where(l_t > 0.0, tl.exp2(m_t - m_fin), 0.0)
            l_fin = l_old * a_old + l_t * a_new
            o_fin = o_old * a_old[:, None] + o_t * a_new[:, None]

        if IS_LAST:
            inv_l = 1.0 / tl.maximum(l_fin, 1.0e-30)
            out_f = o_fin * inv_l[:, None]
            out_ptrs = OUT_ptr + offs_m[:, None] * stride_out_m + h_q * stride_out_h + offs_d[None, :] * stride_out_d
            tl.store(out_ptrs, out_f.to(tl.bfloat16), mask=m_mask[:, None])
        else:
            ml_off = h_q * stride_ml_h + offs_m * stride_ml_m
            tl.store(ACC_M_ptr + ml_off, m_fin, mask=m_mask)
            tl.store(ACC_L_ptr + ml_off, l_fin, mask=m_mask)
            o_ptrs = ACC_O_ptr + h_q * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
            tl.store(o_ptrs, o_fin, mask=m_mask[:, None])


def e8_kv_prefill_attention_single_seq(
    Q_seq: torch.Tensor,
    K_new: Optional[torch.Tensor],
    V_new: Optional[torch.Tensor],
    paged_kv: torch.Tensor,
    block_table_1d: torch.Tensor,
    seq_len: int,
    state: E8KVCacheSideState,
    req_slot: int = 0,
    req_epoch: int = 1,
    attn_scale: Optional[float] = None,
    tile_tokens: int = 8192,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    """
    GQA-native rotated-space Triton FlashAttention prefill (zero `repeat_interleave`,
    zero inverse RHT on K/V, O(1) tile-hoisted `+<q, mu>`) supporting up to `1,048,576` tokens.
    Falls back cleanly to chunked SDPA when Triton is unavailable.
    """
    S_q, H_q, D = int(Q_seq.shape[0]), int(Q_seq.shape[1]), int(Q_seq.shape[2])
    if attn_scale is None:
        attn_scale = 1.0 / math.sqrt(float(D))
    T_past = int(seq_len) - S_q

    if T_past <= 0 and K_new is not None and V_new is not None:
        qh = Q_seq.transpose(0, 1).unsqueeze(0)
        kh = K_new.transpose(0, 1).unsqueeze(0)
        vh = V_new.transpose(0, 1).unsqueeze(0)
        ao = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, scale=attn_scale, enable_gqa=True)
        return ao.squeeze(0).transpose(0, 1).contiguous()

    if not HAS_TRITON:
        return _e8_kv_prefill_sdpa_fallback(
            Q_seq, K_new, V_new, paged_kv, block_table_1d, seq_len, state,
            req_slot=req_slot, req_epoch=req_epoch, attn_scale=attn_scale,
            tile_tokens=min(tile_tokens, 4096), block_size=block_size,
        )

    gqa = H_q // state.H_kv
    sub_per_blk = block_size // BLOCK_SIZE
    scale_log2 = float(attn_scale) * 1.4426950408889634
    need_z = state.mode_id == 1
    need_mu = bool(state.enable_mu_centering) and (state.mu_buf is not None) and (0 <= req_slot < state.max_reqs)

    if need_mu:
        c_row = state.ctrl[req_slot]
        mu_active = ((c_row[CTRL_EPOCH] == int(req_epoch)) & (c_row[CTRL_MU_VALID] == 1)).to(torch.float32)
        mu_s = state.mu_buf[req_slot] * mu_active
        q_dot_mu = torch.einsum("shgd,hd->hgs", Q_seq.view(S_q, state.H_kv, gqa, D).float(), mu_s).reshape(H_q, S_q).contiguous()
    else:
        q_dot_mu = torch.empty((1, 1), dtype=torch.float32, device=Q_seq.device)

    Q_hnd = Q_seq.transpose(0, 1).contiguous()
    Q_rot = e8_kv_rht_bf16(Q_hnd, state.rht_signs_k, inverse=False)

    eff_tile = min(max(256, int(tile_tokens)), max(256, T_past))
    k_rot_buf, v_rot_buf, z_buf, cen_buf, acc_o, acc_m, acc_l = state.ensure_gqa_prefill_scratch(
        eff_tile, S_q, H_q, need_z=need_z, need_cen=need_mu
    )
    out_rot = torch.empty((S_q, H_q, D), dtype=torch.bfloat16, device=Q_seq.device)

    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(Q_seq.device).cuda_stream)
    use_win = 1 if state.enable_bf16_window else 0
    has_new = (K_new is not None) and (V_new is not None)

    BLOCK_M = 64 if (D >= 256 or S_q < 128) else 128
    BLOCK_N = 32 if D >= 256 else 64
    num_warps = 8 if BLOCK_M == 128 else 4
    num_stages = 2
    dummy_cen = torch.empty((1, 1), dtype=torch.uint8, device=Q_seq.device)
    recent_start = int(seq_len) - RECENT_TOKENS

    def _launch_gqa_tile(
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        cen_t: torch.Tensor,
        nt_cur: int,
        masked_mu: bool,
        all_cen: bool,
        is_causal: bool,
        is_first_t: bool,
        is_last_t: bool,
    ) -> None:
        nonlocal BLOCK_M, BLOCK_N, num_warps, num_stages
        for attempt in range(3):
            grid = (triton.cdiv(S_q, BLOCK_M), H_q)
            try:
                _e8_kv_gqa_online_flash_tile_kernel[grid](
                    Q_rot, k_t, v_t,
                    q_dot_mu, cen_t,
                    acc_o, acc_m, acc_l,
                    out_rot,
                    Q_rot.stride(0), Q_rot.stride(1), Q_rot.stride(2),
                    k_t.stride(0), k_t.stride(1), k_t.stride(2),
                    v_t.stride(0), v_t.stride(1), v_t.stride(2),
                    q_dot_mu.stride(0), q_dot_mu.stride(1),
                    cen_t.stride(0), cen_t.stride(1),
                    acc_o.stride(0), acc_o.stride(1), acc_o.stride(2),
                    acc_m.stride(0), acc_m.stride(1),
                    out_rot.stride(0), out_rot.stride(1), out_rot.stride(2),
                    S_q, nt_cur,
                    scale_log2,
                    GQA=gqa,
                    HEAD_D=D,
                    BLOCK_M=BLOCK_M,
                    BLOCK_N=BLOCK_N,
                    HAS_MU_MASKED=masked_mu,
                    ALL_CENTERED=all_cen,
                    IS_CAUSAL=is_causal,
                    IS_FIRST=is_first_t,
                    IS_LAST=is_last_t,
                    num_warps=num_warps,
                    num_stages=num_stages,
                )
                return
            except triton.runtime.errors.OutOfResources:
                if attempt == 0 and BLOCK_M > 64:
                    BLOCK_M = 64
                    num_warps = 4
                    num_stages = 2
                    continue
                if attempt <= 1 and BLOCK_N > 32:
                    BLOCK_N = 32
                    num_warps = 4
                    num_stages = 1
                    continue
                raise

    tile_idx = 0
    n_past_tiles = (T_past + eff_tile - 1) // eff_tile
    for t0 in range(0, T_past, eff_tile):
        nt = min(eff_tile, T_past - t0)
        kt = k_rot_buf[:, :nt, :]
        vt = v_rot_buf[:, :nt, :]
        zt = z_buf[:, :nt, :] if z_buf is not None else None
        ct = cen_buf[:, :nt] if cen_buf is not None else None
        if nt != k_rot_buf.shape[1]:
            kt = k_rot_buf.view(-1)[: state.H_kv * nt * D].view(state.H_kv, nt, D)
            vt = v_rot_buf.view(-1)[: state.H_kv * nt * D].view(state.H_kv, nt, D)
            if zt is not None:
                zt = z_buf.view(-1)[: state.H_kv * nt * D].view(state.H_kv, nt, D)
            if ct is not None:
                ct = cen_buf.view(-1)[: state.H_kv * nt].view(state.H_kv, nt)

        all_cen_tile = bool(need_mu and (t0 >= max(state.center_start_pos, MU_END_POS)) and ((t0 + nt) <= recent_start))
        masked_mu_tile = bool(need_mu and (not all_cen_tile))

        lib.e8_kv_dequant_rot_range_launch(
            state.mode_id,
            _ptr(paged_kv),
            _ptr(block_table_1d),
            int(t0),
            int(nt),
            int(seq_len),
            state.H_kv,
            int(sub_per_blk),
            int(req_slot),
            int(req_epoch),
            state.max_reqs,
            _ptr(state.rht_signs_k),
            _ptr(state.rht_signs_v),
            _ptr(state.ctrl),
            _ptr(state.bf16_sink_k),
            _ptr(state.bf16_sink_v),
            _ptr(state.bf16_recent_k),
            _ptr(state.bf16_recent_v),
            _ptr(state.err_flag),
            _ptr(kt),
            _ptr(vt),
            _ptr(zt),
            _ptr(ct if masked_mu_tile else None),
            use_win,
            state.head_dim,
            stream,
        )
        if need_z and zt is not None and state.qjl_s_bf16 is not None:
            kt.view(-1, state.qjl_dim).addmm_(zt.view(-1, state.qjl_dim), state.qjl_s_bf16)

        is_first = tile_idx == 0
        is_last = (not has_new) and (tile_idx == n_past_tiles - 1)
        cen_arg = ct if (masked_mu_tile and ct is not None) else dummy_cen
        _launch_gqa_tile(
            kt, vt, cen_arg, nt,
            masked_mu=masked_mu_tile,
            all_cen=all_cen_tile,
            is_causal=False,
            is_first_t=is_first,
            is_last_t=is_last,
        )
        tile_idx += 1

    if has_new:
        kn_hnd = K_new.transpose(0, 1).contiguous()
        vn_hnd = V_new.transpose(0, 1).contiguous()
        kn_rot = e8_kv_rht_bf16(kn_hnd, state.rht_signs_k, inverse=False)
        vn_rot = e8_kv_rht_bf16(vn_hnd, state.rht_signs_v, inverse=False)
        _launch_gqa_tile(
            kn_rot, vn_rot, dummy_cen, S_q,
            masked_mu=False,
            all_cen=False,
            is_causal=True,
            is_first_t=(tile_idx == 0),
            is_last_t=True,
        )

    return e8_kv_rht_bf16(out_rot, state.rht_signs_v, inverse=True, out=out_rot)


def _e8_kv_prefill_sdpa_fallback(
    Q_seq: torch.Tensor,
    K_new: Optional[torch.Tensor],
    V_new: Optional[torch.Tensor],
    paged_kv: torch.Tensor,
    block_table_1d: torch.Tensor,
    seq_len: int,
    state: E8KVCacheSideState,
    req_slot: int,
    req_epoch: int,
    attn_scale: float,
    tile_tokens: int,
    block_size: int,
) -> torch.Tensor:
    S_q, H_q, D = int(Q_seq.shape[0]), int(Q_seq.shape[1]), int(Q_seq.shape[2])
    T_past = int(seq_len) - S_q
    use_torch_lse = hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    qh = Q_seq.transpose(0, 1).unsqueeze(0).contiguous()
    gqa = H_q // state.H_kv
    scratch_k, scratch_v = state.ensure_prefill_scratch(min(tile_tokens, 4096))

    acc_o = torch.zeros((H_q, S_q, D), dtype=torch.float32, device=Q_seq.device)
    acc_lse = torch.full((H_q, S_q), -float("inf"), dtype=torch.float32, device=Q_seq.device)

    def _merge_tile(k_bf16: torch.Tensor, v_bf16: torch.Tensor, is_causal: bool) -> None:
        nonlocal acc_o, acc_lse
        kh_e = k_bf16.transpose(0, 1).repeat_interleave(gqa, dim=0).unsqueeze(0).contiguous()
        vh_e = v_bf16.transpose(0, 1).repeat_interleave(gqa, dim=0).unsqueeze(0).contiguous()
        if use_torch_lse:
            res = torch.ops.aten._scaled_dot_product_flash_attention(
                qh, kh_e, vh_e, dropout_p=0.0, is_causal=is_causal, return_debug_mask=False, scale=attn_scale
            )
            o_t = res[0].squeeze(0).float()
            lse_t = res[1].squeeze(0).float()
        else:
            sc = torch.bmm(qh.squeeze(0).float(), kh_e.squeeze(0).float().transpose(1, 2)) * attn_scale
            if is_causal:
                m = torch.triu(torch.ones((S_q, k_bf16.shape[0]), device=Q_seq.device, dtype=torch.bool), diagonal=1)
                sc = sc.masked_fill(m.unsqueeze(0), -float("inf"))
            lse_t = torch.logsumexp(sc, dim=-1)
            p = torch.exp(sc - lse_t.unsqueeze(-1))
            o_t = torch.bmm(p, vh_e.squeeze(0).float())
        m_new = torch.maximum(acc_lse, lse_t)
        w_old = torch.where(torch.isfinite(torch.exp(acc_lse - m_new)), torch.exp(acc_lse - m_new), torch.zeros_like(acc_lse))
        w_new = torch.where(torch.isfinite(torch.exp(lse_t - m_new)), torch.exp(lse_t - m_new), torch.zeros_like(lse_t))
        denom = (w_old + w_new).clamp(min=1e-30)
        acc_o = (acc_o * w_old.unsqueeze(-1) + o_t * w_new.unsqueeze(-1)) / denom.unsqueeze(-1)
        acc_lse = m_new + torch.log(denom)

    sub_tile = min(tile_tokens, 4096)
    for t0 in range(0, T_past, sub_tile):
        nt = min(sub_tile, T_past - t0)
        kt, vt = scratch_k[:nt], scratch_v[:nt]
        e8_kv_dequant_range(
            paged_kv, block_table_1d, t0, nt, seq_len, state,
            req_slot=req_slot, req_epoch=req_epoch,
            K_out=kt, V_out=vt, block_size=block_size,
        )
        _merge_tile(kt, vt, is_causal=False)
    if K_new is not None and V_new is not None:
        _merge_tile(K_new, V_new, is_causal=True)
    return acc_o.to(torch.bfloat16).transpose(0, 1).contiguous()
