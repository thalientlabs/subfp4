"""
SubFP4 v0.6.0 (`ops_e8_kv.py`):
Production Python Runtime, Zero-Spill `sm_120a` JIT Compiler & CUDA-Graph-Safe Ops for `2-Bit E8-KV`
====================================================================================================
Supports dual Blackwell `sm_120a` zero-spill `E8-KV` modes:
  - `k4v2_nvfp4_e8` (`mode=0`, `3.3125 bpw`, `106 B/head/tok`, `1,696 B/block`)
  - `k2v2_e8_centered_qjl` (`mode=1`, `2.625 bpw`, `84 B/head/tok`, `1,344 B/block`)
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

BLOCK_SIZE = 16
HEAD_DIM = 128
PAGE_BYTES_K4V2 = 1696
PAGE_BYTES_K2V2 = 1344
SINK_SLOTS = 64
SINK_TOKENS = 4
RECENT_SLOTS = 128
RECENT_TOKENS = 64
MU_SLOTS = 512

MODE_NAME_TO_ID = {
    "k4v2_nvfp4_e8": 0,
    "k4v2": 0,
    "k2v2_e8_centered_qjl": 1,
    "k2v2_qjl": 1,
    "k2v2": 1,
}
MODE_ID_TO_NAME = {0: "k4v2_nvfp4_e8", 1: "k2v2_e8_centered_qjl"}
MODE_ID_TO_PAGE_BYTES = {0: PAGE_BYTES_K4V2, 1: PAGE_BYTES_K2V2}
MODE_ID_TO_BYTES_PER_HEAD_TOK = {0: 106, 1: 84}

_LIB_CACHE: Dict[str, ctypes.CDLL] = {}
_PTXAS_REPORT_CACHE: Dict[str, Dict[str, Any]] = {}
_DEFAULT_LIB_SINGLETON: Optional[Tuple[ctypes.CDLL, Dict[str, Any]]] = None
_SM_COUNT_CACHE: Dict[int, int] = {}
_M1_TABLE_CACHE: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
_LAYER_CONST_CACHE: Dict[Tuple[str, int], Dict[str, torch.Tensor]] = {}
_SHARED_SCRATCH_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_shared_scratch(device: torch.device) -> Dict[str, Any]:
    k = str(device)
    sc = _SHARED_SCRATCH_CACHE.get(k)
    if sc is None:
        sc = {
            "max_b": 0,
            "max_hq": 0,
            "max_splits": 0,
            "q_rot_f16": None,
            "q_qjl_f16": None,
            "q_dot_mu": None,
            "partial_o": None,
            "partial_m": None,
            "partial_l": None,
            "max_meta_toks": 0,
            "tok_pos": None,
            "tok_b0": None,
            "tok_seq_len": None,
            "prefill_k": None,
            "prefill_v": None,
        }
        _SHARED_SCRATCH_CACHE[k] = sc
    return sc


def _detect_sm_arch(device: Optional[int] = None) -> str:
    dev = torch.cuda.current_device() if device is None else int(device)
    major, minor = torch.cuda.get_device_capability(dev)
    if major >= 12:
        return "120a"
    if major == 10 and minor >= 3:
        return "103a"
    if major == 10:
        return "100a"
    return f"{major}{minor}"


def parse_ptxas_verbose(stderr_text: str) -> Dict[str, Any]:
    """Parse `nvcc --ptxas-options=-v` output into structured per-kernel register/stack/spill audit."""
    kernels: List[Dict[str, Any]] = []
    cur_entry: Optional[Dict[str, Any]] = None

    for raw_ln in stderr_text.splitlines():
        ln = raw_ln.strip()
        m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
        if m_fn:
            cur_entry = {
                "name": m_fn.group(1),
                "stack_bytes": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "registers": 0,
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

    max_stack = max((k["stack_bytes"] for k in kernels), default=0)
    max_store = max((k["spill_stores"] for k in kernels), default=0)
    max_load = max((k["spill_loads"] for k in kernels), default=0)
    zero_spill_certified = (len(kernels) > 0) and (max_stack == 0) and (max_store == 0) and (max_load == 0)
    return {
        "num_kernels": len(kernels),
        "zero_spill_certified": zero_spill_certified,
        "max_stack_bytes": max_stack,
        "max_spill_stores": max_store,
        "max_spill_loads": max_load,
        "max_registers": max((k["registers"] for k in kernels), default=0),
        "kernels": kernels,
        "raw_ptxas": stderr_text,
    }


def _configure_cdll_argtypes(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    lib.e8_kv_build_tok_meta_launch.argtypes = [
        vp, vp, vp, ci, ci, vp, vp, vp, vp,
    ]
    lib.e8_kv_build_tok_meta_launch.restype = None

    lib.e8_kv_update_mu_launch.argtypes = [
        vp, vp, vp, vp, vp, ci, ci, ci, vp, vp, vp, vp, vp, vp,
    ]
    lib.e8_kv_update_mu_launch.restype = None

    lib.e8_kv_store_launch.argtypes = [
        ci,
        vp, vp, vp, vp, vp, vp, vp,
        vp, vp, vp, vp, vp, ci,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, vp,
    ]
    lib.e8_kv_store_launch.restype = None

    lib.e8_kv_flash_decode_launch.argtypes = [
        ci,
        vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp,
        ci, ci, ci, ci, ci, ci, cf, ci, vp,
    ]
    lib.e8_kv_flash_decode_launch.restype = None

    lib.e8_kv_dequant_range_launch.argtypes = [
        ci,
        vp, vp, ci, ci, ci, ci, ci,
        vp, vp, vp,
        vp, vp, vp,
        vp, vp, vp, vp, vp, vp,
        vp, vp, ci, vp,
    ]
    lib.e8_kv_dequant_range_launch.restype = None


def compile_e8_kv_lib(
    arch: Optional[str] = None,
    force_rebuild: bool = False,
    require_zero_spill: bool = True,
) -> Tuple[ctypes.CDLL, Dict[str, Any]]:
    """Compile (with `--ptxas-options=-v` zero-spill certification) or load cached `subfp4_e8_kv_sm120.so`."""
    global _DEFAULT_LIB_SINGLETON
    if (not force_rebuild) and (arch is None) and (_DEFAULT_LIB_SINGLETON is not None):
        return _DEFAULT_LIB_SINGLETON
    if arch is None:
        arch = _detect_sm_arch()

    cu_path = CSRC_DIR / "subfp4_e8_kv_sm120.cu"
    lut_path = CSRC_DIR / "e8_lut_const.cuh"
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing CUDA source: {cu_path}")
    if not lut_path.is_file():
        raise FileNotFoundError(f"Missing E8 LUT header: {lut_path}")

    compile_flags = ["-O3", "--use_fast_math", "--ptxas-options=-v"]
    key = _compute_so_build_key([cu_path, lut_path], arch, compile_flags)

    explicit_dir = os.environ.get("SUBFP4_E8KV_SO_DIR", "").strip()
    if explicit_dir:
        cache_dir = Path(explicit_dir).expanduser()
        cache_dir.mkdir(parents=True, exist_ok=True)
    else:
        cache_dir = get_private_so_cache_dir()

    so_path = cache_dir / f"libsubfp4_e8_kv_sm{arch}_{key}.so"
    ptx_path = cache_dir / f"libsubfp4_e8_kv_sm{arch}_{key}.ptxas.json"

    if (not force_rebuild) and (key in _LIB_CACHE) and (key in _PTXAS_REPORT_CACHE):
        res = (_LIB_CACHE[key], _PTXAS_REPORT_CACHE[key])
        if _DEFAULT_LIB_SINGLETON is None:
            _DEFAULT_LIB_SINGLETON = res
        return res

    report: Optional[Dict[str, Any]] = None
    if force_rebuild or (not so_path.is_file()) or (not ptx_path.is_file()):
        with _so_compile_lock(so_path):
            if (not force_rebuild) and (not so_path.is_file()):
                _stage_precompiled_so(so_path)
            if force_rebuild or (not so_path.is_file()) or (not ptx_path.is_file()):
                tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
                cmd = [
                    "nvcc",
                    *compile_flags,
                    "-gencode",
                    f"arch=compute_{arch},code=sm_{arch}",
                    "-I",
                    str(CSRC_DIR),
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(cu_path),
                    "-o",
                    str(tmp_so),
                ]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if p.returncode != 0:
                    raise RuntimeError(
                        f"nvcc failed for subfp4_e8_kv_sm120.cu (sm_{arch}):\n"
                        f"{p.stderr[-4000:]}\n{p.stdout[-1000:]}"
                    )
                report = parse_ptxas_verbose((p.stderr or "") + "\n" + (p.stdout or ""))
                report["arch"] = f"sm_{arch}"
                report["so_path"] = str(so_path)
                if require_zero_spill and not report["zero_spill_certified"]:
                    try:
                        tmp_so.unlink(missing_ok=True)
                    except OSError:
                        pass
                    raise RuntimeError(
                        f"ZERO-SPILL CERTIFICATION FAILED on sm_{arch}: "
                        f"max_stack={report['max_stack_bytes']}, max_store={report['max_spill_stores']}, "
                        f"max_load={report['max_spill_loads']}\n{report['raw_ptxas']}"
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

    if report is None:
        report = json.loads(ptx_path.read_text(encoding="utf-8"))

    lib = ctypes.CDLL(str(so_path))
    _configure_cdll_argtypes(lib)
    _LIB_CACHE[key] = lib
    _PTXAS_REPORT_CACHE[key] = report
    _DEFAULT_LIB_SINGLETON = (lib, report)
    return lib, report


def get_m1_lookup_tables(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build & cache exact sorted `uint32 m1_keys[30305]` + `uint16 m1_codes[30305]` from canonical E8 LUT."""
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


def get_layer_rht_qjl_constants(layer_idx: int, device: torch.device) -> Dict[str, torch.Tensor]:
    """Deterministic per-layer RHT_128 signs & Haar-orthogonal QJL projection matrix `S`."""
    key = (str(device), int(layer_idx))
    if key in _LAYER_CONST_CACHE:
        return _LAYER_CONST_CACHE[key]

    seed_k = 20261226 + int(layer_idx) * 17
    seed_v = 20265555 + int(layer_idx) * 17
    qjl_seed = 20269999 + int(layer_idx) * 31

    def _rht_signs(seed: int) -> torch.Tensor:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed)
        bits = torch.randint(0, 2, (HEAD_DIM,), generator=g, dtype=torch.int8)
        return torch.where(bits == 0, -1.0, 1.0).to(device=device, dtype=torch.float32).contiguous()

    g_q = torch.Generator(device="cpu")
    g_q.manual_seed(qjl_seed)
    gauss = torch.randn((HEAD_DIM, HEAD_DIM), generator=g_q, dtype=torch.float32)
    q_mat, r_mat = torch.linalg.qr(gauss)
    diag_sign = torch.sign(torch.diag(r_mat))
    diag_sign = torch.where(diag_sign == 0, torch.ones_like(diag_sign), diag_sign)
    s_mat = ((q_mat * diag_sign.unsqueeze(0)) * math.sqrt(float(HEAD_DIM))).to(device=device, dtype=torch.float32).contiguous()
    s_t_mat = s_mat.T.contiguous()

    consts = {
        "rht_signs_k": _rht_signs(seed_k),
        "rht_signs_v": _rht_signs(seed_v),
        "qjl_s": s_mat,
        "qjl_s_t": s_t_mat,
        "seed_k": seed_k,
        "seed_v": seed_v,
        "qjl_seed": qjl_seed,
    }
    _LAYER_CONST_CACHE[key] = consts
    return consts


def choose_num_splits(B: int, max_seq_len: int, H_kv: int = 2, sm_count: int = 188) -> int:
    """Choose wave-aligned warp-split count (multiple of 4) for Blackwell FlashDecoding (0 tail waves)."""
    num_blocks = (max(1, int(max_seq_len)) + BLOCK_SIZE - 1) // BLOCK_SIZE
    if num_blocks <= 16:
        return 4
    waves = 2 if (num_blocks * B * H_kv >= sm_count * 100) else 1
    target_ctas = sm_count * waves
    cta_splits = max(1, (target_ctas + B * H_kv - 1) // max(1, B * H_kv))
    max_ctas = max(1, num_blocks // 12)
    cta_splits = max(1, min(sm_count * 2, cta_splits, max_ctas))
    return cta_splits * 4


class E8KVCacheSideState:
    """
    Lightweight per-layer GPU side-state for causal `pos 4..255` DC-mean centering (`mu_h`, 6.5 KB/req)
    and lock-free direct-mapped BF16 sink (`0..3`) + recent (`last 64`) buffers (`~2.3 MB/layer`).
    100% fixed-address & CUDA-Graph safe.
    """

    def __init__(
        self,
        layer_idx: int,
        H_kv: int,
        mode: str = "k2v2_e8_centered_qjl",
        device: torch.device | str = "cuda",
        enable_bf16_window: bool = True,
        enable_mu_centering: bool = True,
    ) -> None:
        self.layer_idx = int(layer_idx)
        self.H_kv = int(H_kv)
        self.mode_id = MODE_NAME_TO_ID[mode]
        self.mode_name = MODE_ID_TO_NAME[self.mode_id]
        self.page_bytes = MODE_ID_TO_PAGE_BYTES[self.mode_id]
        self.device = torch.device(device)
        self.enable_bf16_window = bool(enable_bf16_window)
        self.enable_mu_centering = bool(enable_mu_centering) and (self.mode_id == 1)

        consts = get_layer_rht_qjl_constants(self.layer_idx, self.device)
        self.rht_signs_k = consts["rht_signs_k"]
        self.rht_signs_v = consts["rht_signs_v"]
        self.qjl_s = consts["qjl_s"]
        self.qjl_s_t = consts["qjl_s_t"]
        self.m1_keys, self.m1_codes = get_m1_lookup_tables(self.device)

        if self.enable_mu_centering:
            self.mu_sum = torch.zeros((MU_SLOTS, H_kv, HEAD_DIM), dtype=torch.float32, device=self.device)
            self.mu_vec = torch.zeros((MU_SLOTS, H_kv, HEAD_DIM), dtype=torch.float32, device=self.device)
            self.mu_count = torch.zeros((MU_SLOTS,), dtype=torch.int32, device=self.device)
            self.mu_tag = torch.full((MU_SLOTS,), -1, dtype=torch.int32, device=self.device)
            self.mu_valid = torch.zeros((MU_SLOTS,), dtype=torch.int32, device=self.device)
        else:
            self.mu_sum = self.mu_vec = self.mu_count = self.mu_tag = self.mu_valid = None

        if self.enable_bf16_window:
            self.bf16_sink_k = torch.empty((SINK_SLOTS, SINK_TOKENS, H_kv, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            self.bf16_sink_v = torch.empty((SINK_SLOTS, SINK_TOKENS, H_kv, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            self.sink_tok_tag = torch.full((SINK_SLOTS, SINK_TOKENS, H_kv), -1, dtype=torch.int32, device=self.device)
            self.bf16_recent_k = torch.empty((RECENT_SLOTS, BLOCK_SIZE, H_kv, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            self.bf16_recent_v = torch.empty((RECENT_SLOTS, BLOCK_SIZE, H_kv, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            self.recent_tok_tag = torch.full((RECENT_SLOTS, BLOCK_SIZE, H_kv), -1, dtype=torch.int32, device=self.device)
        else:
            self.bf16_sink_k = self.bf16_sink_v = self.sink_tok_tag = None
            self.bf16_recent_k = self.bf16_recent_v = self.recent_tok_tag = None

        self._shared = _get_shared_scratch(self.device)

    def side_state_nbytes(self) -> int:
        tot = 0
        for t in (
            self.mu_sum, self.mu_vec, self.mu_count, self.mu_tag, self.mu_valid,
            self.bf16_sink_k, self.bf16_sink_v, self.sink_tok_tag,
            self.bf16_recent_k, self.bf16_recent_v, self.recent_tok_tag,
        ):
            if t is not None:
                tot += int(t.numel() * t.element_size())
        return tot

    def reset_side_state(self) -> None:
        if self.mu_tag is not None:
            self.mu_tag.fill_(-1)
            self.mu_valid.zero_()
            self.mu_count.zero_()
            self.mu_sum.zero_()
            self.mu_vec.zero_()
        if self.sink_tok_tag is not None:
            self.sink_tok_tag.fill_(-1)
        if self.recent_tok_tag is not None:
            self.recent_tok_tag.fill_(-1)

    def ensure_split_buffers(
        self, B: int, H_q: int, num_splits: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        total_splits = ((num_splits + 3) // 4) * 4
        sc = self._shared
        if B > sc["max_b"] or H_q > sc["max_hq"] or total_splits > sc["max_splits"] or sc["partial_o"] is None:
            sc["max_b"] = max(sc["max_b"], B, 4)
            sc["max_hq"] = max(sc["max_hq"], H_q)
            sc["max_splits"] = max(sc["max_splits"], total_splits, 752)
            sc["q_rot_f16"] = torch.empty((sc["max_b"], sc["max_hq"], HEAD_DIM), dtype=torch.float16, device=self.device)
            sc["q_qjl_f16"] = torch.empty((sc["max_b"], sc["max_hq"], HEAD_DIM), dtype=torch.float16, device=self.device)
            sc["q_dot_mu"] = torch.empty((sc["max_b"], sc["max_hq"]), dtype=torch.float32, device=self.device)
            sc["partial_o"] = torch.empty((sc["max_b"], sc["max_hq"], sc["max_splits"], HEAD_DIM), dtype=torch.float32, device=self.device)
            sc["partial_m"] = torch.empty((sc["max_b"], sc["max_hq"], sc["max_splits"]), dtype=torch.float32, device=self.device)
            sc["partial_l"] = torch.empty((sc["max_b"], sc["max_hq"], sc["max_splits"]), dtype=torch.float32, device=self.device)
        return sc["q_rot_f16"], sc["q_qjl_f16"], sc["q_dot_mu"], sc["partial_o"], sc["partial_m"], sc["partial_l"]

    def ensure_tok_meta_buffers(self, num_tokens: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sc = self._shared
        if num_tokens > sc["max_meta_toks"] or sc["tok_pos"] is None:
            cap = max(sc["max_meta_toks"], num_tokens, 8192)
            sc["max_meta_toks"] = cap
            sc["tok_pos"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
            sc["tok_b0"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
            sc["tok_seq_len"] = torch.empty((cap,), dtype=torch.int32, device=self.device)
        return sc["tok_pos"][:num_tokens], sc["tok_b0"][:num_tokens], sc["tok_seq_len"][:num_tokens]

    def ensure_prefill_scratch(self, tile_tokens: int = 4096) -> Tuple[torch.Tensor, torch.Tensor]:
        sc = self._shared
        if sc["prefill_k"] is None or sc["prefill_k"].shape[0] < tile_tokens or sc["prefill_k"].shape[1] != self.H_kv:
            sc["prefill_k"] = torch.empty((tile_tokens, self.H_kv, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
            sc["prefill_v"] = torch.empty((tile_tokens, self.H_kv, HEAD_DIM), dtype=torch.bfloat16, device=self.device)
        return sc["prefill_k"], sc["prefill_v"]


def _ptr(t: Optional[torch.Tensor]) -> int:
    return int(t.data_ptr()) if t is not None else 0


def e8_kv_build_tok_meta(
    q_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    num_tokens: int,
    state: E8KVCacheSideState,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tok_pos, tok_b0, tok_seq_len = state.ensure_tok_meta_buffers(num_tokens)
    num_seqs = int(seq_lens.shape[0])
    if num_seqs <= 0 or num_tokens <= 0:
        return tok_pos, tok_b0, tok_seq_len
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(seq_lens.device).cuda_stream)
    lib.e8_kv_build_tok_meta_launch(
        _ptr(q_start_loc),
        _ptr(seq_lens),
        _ptr(block_tables),
        num_seqs,
        int(block_tables.shape[1]),
        _ptr(tok_pos),
        _ptr(tok_b0),
        _ptr(tok_seq_len),
        stream,
    )
    return tok_pos, tok_b0, tok_seq_len


def e8_kv_update_mu(
    K_in: torch.Tensor,
    q_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_tables: torch.Tensor,
    state: E8KVCacheSideState,
    slot_mapping: Optional[torch.Tensor] = None,
) -> None:
    if not state.enable_mu_centering:
        return
    num_seqs = int(seq_lens.shape[0])
    if num_seqs <= 0:
        return
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(K_in.device).cuda_stream)
    lib.e8_kv_update_mu_launch(
        _ptr(K_in),
        _ptr(slot_mapping),
        _ptr(q_start_loc),
        _ptr(seq_lens),
        _ptr(block_tables),
        num_seqs,
        int(block_tables.shape[1]),
        state.H_kv,
        _ptr(state.mu_sum),
        _ptr(state.mu_vec),
        _ptr(state.mu_count),
        _ptr(state.mu_tag),
        _ptr(state.mu_valid),
        stream,
    )


def e8_kv_store(
    K_in: torch.Tensor,
    V_in: torch.Tensor,
    slot_mapping: torch.Tensor,
    paged_kv: torch.Tensor,
    state: E8KVCacheSideState,
    tok_pos: Optional[torch.Tensor] = None,
    tok_b0: Optional[torch.Tensor] = None,
    tok_seq_len: Optional[torch.Tensor] = None,
    block_size: int = BLOCK_SIZE,
    lsq_iters: int = 1,
) -> None:
    num_tokens = int(K_in.shape[0])
    if num_tokens <= 0:
        return
    assert block_size % BLOCK_SIZE == 0 and block_size >= BLOCK_SIZE
    sub_per_blk = block_size // BLOCK_SIZE
    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(K_in.device).cuda_stream)
    lib.e8_kv_store_launch(
        state.mode_id,
        _ptr(K_in),
        _ptr(V_in),
        _ptr(slot_mapping),
        _ptr(tok_pos),
        _ptr(tok_b0),
        _ptr(tok_seq_len),
        _ptr(paged_kv),
        _ptr(state.rht_signs_k),
        _ptr(state.rht_signs_v),
        _ptr(state.qjl_s if state.mode_id == 1 else None),
        _ptr(state.m1_keys),
        _ptr(state.m1_codes),
        int(state.m1_keys.numel()),
        _ptr(state.mu_vec),
        _ptr(state.mu_tag),
        _ptr(state.mu_valid),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.sink_tok_tag),
        _ptr(state.bf16_recent_k),
        _ptr(state.bf16_recent_v),
        _ptr(state.recent_tok_tag),
        num_tokens,
        state.H_kv,
        int(sub_per_blk),
        int(lsq_iters),
        stream,
    )


def e8_kv_flash_decode(
    Q_in: torch.Tensor,
    paged_kv: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    state: E8KVCacheSideState,
    attn_scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    out: Optional[torch.Tensor] = None,
    use_bf16_window: Optional[bool] = None,
    max_seq_len_hint: Optional[int] = None,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    B, H_q, D = int(Q_in.shape[0]), int(Q_in.shape[1]), int(Q_in.shape[2])
    assert D == HEAD_DIM, f"Expected D=128, got {D}"
    assert block_size % BLOCK_SIZE == 0 and block_size >= BLOCK_SIZE
    sub_per_blk = block_size // BLOCK_SIZE
    if out is None:
        out = torch.empty((B, H_q, D), dtype=torch.bfloat16, device=Q_in.device)
    if attn_scale is None:
        attn_scale = 1.0 / math.sqrt(float(D))
    if num_splits is None:
        msl = int(max_seq_len_hint) if max_seq_len_hint is not None else int(block_tables.shape[1] * block_size)
        dev_i = Q_in.device.index if Q_in.device.index is not None else 0
        sm_cnt = _SM_COUNT_CACHE.get(dev_i)
        if sm_cnt is None:
            sm_cnt = torch.cuda.get_device_properties(dev_i).multi_processor_count
            _SM_COUNT_CACHE[dev_i] = sm_cnt
        num_splits = choose_num_splits(B, msl, state.H_kv, sm_cnt)
    num_splits = max(1, int(num_splits))
    q_rot, q_qjl, q_mu, po, pm, pl = state.ensure_split_buffers(B, H_q, num_splits)
    use_win = 1 if (state.enable_bf16_window if use_bf16_window is None else use_bf16_window) else 0

    lib, _ = compile_e8_kv_lib()
    stream = int(torch.cuda.current_stream(Q_in.device).cuda_stream)
    lib.e8_kv_flash_decode_launch(
        state.mode_id,
        _ptr(Q_in),
        _ptr(paged_kv),
        _ptr(block_tables),
        _ptr(seq_lens),
        _ptr(state.rht_signs_k),
        _ptr(state.rht_signs_v),
        _ptr(state.qjl_s if state.mode_id == 1 else None),
        _ptr(state.mu_vec),
        _ptr(state.mu_tag),
        _ptr(state.mu_valid),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.sink_tok_tag),
        _ptr(state.bf16_recent_k),
        _ptr(state.bf16_recent_v),
        _ptr(state.recent_tok_tag),
        _ptr(q_rot),
        _ptr(q_qjl),
        _ptr(q_mu),
        _ptr(po),
        _ptr(pm),
        _ptr(pl),
        _ptr(out),
        B,
        H_q,
        state.H_kv,
        int(block_tables.shape[1]),
        int(sub_per_blk),
        num_splits,
        float(attn_scale),
        use_win,
        stream,
    )
    return out


def e8_kv_dequant_range(
    paged_kv: torch.Tensor,
    block_table_1d: torch.Tensor,
    tok_start: int,
    n_toks: int,
    seq_len: int,
    state: E8KVCacheSideState,
    K_out: Optional[torch.Tensor] = None,
    V_out: Optional[torch.Tensor] = None,
    use_bf16_window: Optional[bool] = None,
    block_size: int = BLOCK_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert block_size % BLOCK_SIZE == 0 and block_size >= BLOCK_SIZE
    sub_per_blk = block_size // BLOCK_SIZE
    if K_out is None:
        K_out = torch.empty((n_toks, state.H_kv, HEAD_DIM), dtype=torch.bfloat16, device=paged_kv.device)
    if V_out is None:
        V_out = torch.empty((n_toks, state.H_kv, HEAD_DIM), dtype=torch.bfloat16, device=paged_kv.device)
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
        _ptr(state.rht_signs_k),
        _ptr(state.rht_signs_v),
        _ptr(state.qjl_s_t if state.mode_id == 1 else None),
        _ptr(state.mu_vec),
        _ptr(state.mu_tag),
        _ptr(state.mu_valid),
        _ptr(state.bf16_sink_k),
        _ptr(state.bf16_sink_v),
        _ptr(state.sink_tok_tag),
        _ptr(state.bf16_recent_k),
        _ptr(state.bf16_recent_v),
        _ptr(state.recent_tok_tag),
        _ptr(K_out),
        _ptr(V_out),
        use_win,
        stream,
    )
    return K_out, V_out


def e8_kv_prefill_attention_single_seq(
    Q_seq: torch.Tensor,
    K_new: Optional[torch.Tensor],
    V_new: Optional[torch.Tensor],
    paged_kv: torch.Tensor,
    block_table_1d: torch.Tensor,
    seq_len: int,
    state: E8KVCacheSideState,
    attn_scale: Optional[float] = None,
    tile_tokens: int = 16384,
    scratch_k: Optional[torch.Tensor] = None,
    scratch_v: Optional[torch.Tensor] = None,
    block_size: int = BLOCK_SIZE,
) -> torch.Tensor:
    """
    Exact chunked-prefill GQA attention for a single sequence (`S_q >= 1`, `seq_len` up to `262,144+`)
    using <= 16 MB scratch VRAM.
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

    use_torch_lse = hasattr(torch.ops.aten, "_scaled_dot_product_flash_attention")
    qh = Q_seq.transpose(0, 1).unsqueeze(0).contiguous()
    gqa = H_q // state.H_kv

    if scratch_k is None or scratch_v is None or scratch_k.shape[0] < min(tile_tokens, 4096):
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
                T_k = k_bf16.shape[0]
                m = torch.triu(torch.ones((S_q, T_k), device=Q_seq.device, dtype=torch.bool), diagonal=1)
                sc = sc.masked_fill(m.unsqueeze(0), -float("inf"))
            lse_t = torch.logsumexp(sc, dim=-1)
            p = torch.exp(sc - lse_t.unsqueeze(-1))
            o_t = torch.bmm(p, vh_e.squeeze(0).float())

        m_new = torch.maximum(acc_lse, lse_t)
        w_old = torch.exp(acc_lse - m_new)
        w_new = torch.exp(lse_t - m_new)
        w_old = torch.where(torch.isfinite(w_old), w_old, torch.zeros_like(w_old))
        w_new = torch.where(torch.isfinite(w_new), w_new, torch.zeros_like(w_new))
        denom = (w_old + w_new).clamp(min=1e-30)
        acc_o = (acc_o * w_old.unsqueeze(-1) + o_t * w_new.unsqueeze(-1)) / denom.unsqueeze(-1)
        acc_lse = m_new + torch.log(denom)

    sub_tile = min(tile_tokens, 4096)
    for t0 in range(0, T_past, sub_tile):
        nt = min(sub_tile, T_past - t0)
        kt = scratch_k[:nt]
        vt = scratch_v[:nt]
        e8_kv_dequant_range(paged_kv, block_table_1d, t0, nt, seq_len, state, K_out=kt, V_out=vt, block_size=block_size)
        _merge_tile(kt, vt, is_causal=False)

    if K_new is not None and V_new is not None:
        _merge_tile(K_new, V_new, is_causal=True)
    else:
        kt = scratch_k[:S_q] if S_q <= scratch_k.shape[0] else None
        vt = scratch_v[:S_q] if S_q <= scratch_v.shape[0] else None
        kt, vt = e8_kv_dequant_range(paged_kv, block_table_1d, T_past, S_q, seq_len, state, K_out=kt, V_out=vt, block_size=block_size)
        _merge_tile(kt, vt, is_causal=True)

    return acc_o.to(torch.bfloat16).transpose(0, 1).contiguous()
