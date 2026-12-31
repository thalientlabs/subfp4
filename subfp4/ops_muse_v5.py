"""
SubFP4 v0.6.0 (`ops_muse_v5.py`):
Zero-Spill Blackwell `sm_120a` `Muse v5` (`packed_e8_scale4_v5`) Runtime & CUDA-Graph-Safe Ops
==============================================================================================
Provides:
  1. `MuseV5Runtime` (per-device JIT `.so` compiler using `~/.cache/subfp4/so_cache`, mode `0o700`,
     `flock`-serialized, SHA-256 keyed, with `--ptxas-options=-v` zero-spill audit & CG-safe scratch):
       - `csrc/subfp4_e8_scale4_sm120.cu`: `4-Level 2.125 bpw` E8 pack, dequant, `W2A16` GEMV/prefill,
         and native `W2A8` `kind::mxf8f6f4` Tensor Core GEMM (`17/17` kernels `0 B` stack / `0` spills).
       - `csrc/subfp4_q8_nvfp4_sm120.cu`: `Q8_0 GS=32` K/V GEMV/prefill + `NVFP4 GS=16 + r64` `ARCHead`
         `lm_head` (`11/11` kernels `0 B` stack / `0` spills).
  2. `torch.library.custom_op` wrappers (100% `torch.compile` + FULL CUDA-Graph safe, zero host syncs):
       - `subfp4::e8_scale4_gemm_w2a16`
       - `subfp4::e8_scale4_gemm_w2a8`
       - `subfp4::q8_0_linear`
       - `subfp4::nvfp4_r64_lm_head`
  3. Bit-exact CPU packing/unpacking/reference helpers for `packed_e8_scale4_v5`:
       - `pack_idx4_u16` / `unpack_idx4_u16` (`4-Level 0.125 bpw` scale indices)
       - `dequant_e8_scale4_cpu`
       - `quantize_q8_0_gs32` / `dequant_q8_0_gs32` (`Q8_0 GS=32` K/V)
       - `pack_nvfp4_u8` / `unpack_nvfp4_u8` / `dequant_nvfp4_r64_cpu` (`NVFP4 GS=16 + r64` `ARCHead`)
"""
from __future__ import annotations

import ctypes
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from .e8_codebook import decode_all_65536_rm13
from .ops_e8 import (
    CSRC_DIR,
    _compute_so_build_key,
    _so_compile_lock,
    _stage_precompiled_so,
    get_private_so_cache_dir,
)

SCALE4_CU_PATH = CSRC_DIR / "subfp4_e8_scale4_sm120.cu"
Q8_NVFP4_CU_PATH = CSRC_DIR / "subfp4_q8_nvfp4_sm120.cu"
E8_LUT_CUH_PATH = CSRC_DIR / "e8_lut_const.cuh"
FP4_COMPAT_CUH_PATH = CSRC_DIR / "subfp4_fp4_compat.cuh"


def _detect_sm_arch(
    device: Optional[int] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    """
    Detect CUDA compile target for Muse v5 (`subfp4_e8_scale4_sm120.cu` & `subfp4_q8_nvfp4_sm120.cu`):
      - Ampere / Ada / Hopper (`sm_80`, `sm_86`, `sm_89`, `sm_90`): plain `f"{major}{minor}"` (default W2A16).
      - Blackwell (`sm_100a`, `sm_103a`, `sm_120a`, DGX Spark `sm_121a`): exact `f"{major}{minor}a"`.
    """
    if capability is not None:
        major, minor = int(capability[0]), int(capability[1])
    else:
        dev = torch.cuda.current_device() if device is None else int(device)
        major, minor = torch.cuda.get_device_capability(dev)
    if major < 8:
        raise RuntimeError(
            f"SubFP4 scale4/Q8/NVFP4 kernels require NVIDIA Ampere or newer (sm_80+), got sm_{major}{minor}"
        )
    if major >= 12 or major == 10:
        return f"{major}{minor}a"
    return f"{major}{minor}"

DEFAULT_SCALE4_LEVELS: Tuple[float, float, float, float] = (0.8125, 0.9375, 1.1250, 1.2500)
NVFP4_E2M1_LUT: Tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _get_muse_v5_so_cache_dir() -> Path:
    explicit = os.environ.get("MUSE_V5_SO_CACHE_DIR", "").strip()
    if explicit:
        d = Path(explicit).expanduser()
        d.mkdir(parents=True, exist_ok=True)
        return d
    return get_private_so_cache_dir()


def parse_ptxas_report(ptxas_log: str) -> List[Dict[str, Any]]:
    """Parse `nvcc --ptxas-options=-v` output into per-kernel register / stack / spill stats."""
    entries: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for raw in ptxas_log.splitlines():
        ln = raw.strip()
        m_fn = re.search(r"Compiling entry function '([^']+)'", ln)
        if m_fn:
            cur = {
                "kernel": m_fn.group(1),
                "registers": 0,
                "stack_frame_b": 0,
                "spill_stores_b": 0,
                "spill_loads_b": 0,
                "smem_b": 0,
                "cmem_b": 0,
            }
            entries.append(cur)
            continue
        if cur is None:
            continue
        m_sp = re.search(r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads", ln)
        if m_sp:
            cur["stack_frame_b"] = int(m_sp.group(1))
            cur["spill_stores_b"] = int(m_sp.group(2))
            cur["spill_loads_b"] = int(m_sp.group(3))
        m_reg = re.search(r"Used\s+(\d+)\s+registers", ln)
        if m_reg:
            cur["registers"] = int(m_reg.group(1))
        m_sm = re.search(r"(\d+)\s+bytes smem", ln)
        if m_sm:
            cur["smem_b"] = int(m_sm.group(1))
        m_cm = re.search(r"(\d+)\s+bytes cmem\[0\]", ln)
        if m_cm:
            cur["cmem_b"] = int(m_cm.group(1))
    return entries


def _compile_cu_cached(
    cu_path: Path,
    arch: str = "120a",
    verbose_ptxas: bool = True,
    force_rebuild: bool = False,
    require_zero_spill: bool = False,
) -> Tuple[ctypes.CDLL, str]:
    if not cu_path.is_file():
        raise FileNotFoundError(f"Missing packaged CUDA source: {cu_path}")
    deps: List[Path] = [cu_path]
    for hdr in (E8_LUT_CUH_PATH, FP4_COMPAT_CUH_PATH):
        if hdr.is_file():
            deps.append(hdr)

    compile_flags = ["-O3", f"-I{CSRC_DIR}"]
    if verbose_ptxas:
        compile_flags.append("--ptxas-options=-v")
    key = _compute_so_build_key(deps, arch, compile_flags)

    cache_dir = _get_muse_v5_so_cache_dir()
    so_path = cache_dir / f"lib{cu_path.stem}_{arch}_{key}.so"
    ptx_path = cache_dir / f"lib{cu_path.stem}_{arch}_{key}.ptxas.txt"
    log_txt = ""

    if force_rebuild or (not so_path.is_file()) or (verbose_ptxas and not ptx_path.is_file()):
        with _so_compile_lock(so_path):
            if (not force_rebuild) and (not so_path.is_file()):
                _stage_precompiled_so(so_path)
            if force_rebuild or (not so_path.is_file()) or (verbose_ptxas and not ptx_path.is_file()):
                tmp_so = cache_dir / f".tmp_{os.getpid()}_{so_path.name}"
                cmd = [
                    "nvcc",
                    "-O3",
                    "-gencode",
                    f"arch=compute_{arch},code=sm_{arch}",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(cu_path),
                    f"-I{CSRC_DIR}",
                ]
                if verbose_ptxas:
                    cmd.append("--ptxas-options=-v")
                cmd.extend(["-o", str(tmp_so)])
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
                log_txt = (p.stderr or "") + (p.stdout or "")
                if p.returncode != 0:
                    raise RuntimeError(f"nvcc failed for {cu_path.name} (sm_{arch}):\n{log_txt[-4000:]}")
                if require_zero_spill:
                    entries = parse_ptxas_report(log_txt)
                    bad = [
                        e for e in entries
                        if e["stack_frame_b"] > 0 or e["spill_stores_b"] > 0 or e["spill_loads_b"] > 0
                    ]
                    if not entries or bad:
                        try:
                            tmp_so.unlink(missing_ok=True)
                        except OSError:
                            pass
                        raise RuntimeError(f"ZERO-SPILL CERTIFICATION FAILED for {cu_path.name}: {bad}")
                if os.name == "posix":
                    try:
                        os.chmod(tmp_so, 0o700)
                    except OSError:
                        pass
                os.replace(tmp_so, so_path)
                tmp_ptx = cache_dir / f".tmp_{os.getpid()}_{ptx_path.name}"
                tmp_ptx.write_text(log_txt, encoding="utf-8")
                os.replace(tmp_ptx, ptx_path)
            elif ptx_path.is_file():
                log_txt = ptx_path.read_text(encoding="utf-8")
    elif ptx_path.is_file():
        log_txt = ptx_path.read_text(encoding="utf-8")

    return ctypes.CDLL(str(so_path)), log_txt


# =============================================================================
# Bit-Exact CPU Packing / Unpacking / Reference Helpers (`packed_e8_scale4_v5`)
# =============================================================================
def pack_idx4_u16(idx_0_to_3: torch.Tensor) -> torch.Tensor:
    """Pack `[..., G128, 8]` integer indices in `{0,1,2,3}` -> `[..., G128]` `uint16` (little-endian 2-bit slots)."""
    assert idx_0_to_3.shape[-1] == 8, f"Expected last dim 8, got {tuple(idx_0_to_3.shape)}"
    x = idx_0_to_3.to(torch.int32) & 0x3
    shifts = torch.arange(0, 16, 2, device=x.device, dtype=torch.int32)
    packed = (x << shifts).sum(dim=-1)
    return packed.to(torch.uint16).contiguous()


def unpack_idx4_u16(idx4_u16: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., G128]` `uint16` -> `[..., G128, 8]` `int64` indices in `{0,1,2,3}`."""
    x = idx4_u16.to(torch.int32).unsqueeze(-1)
    shifts = torch.arange(0, 16, 2, device=x.device, dtype=torch.int32)
    return ((x >> shifts) & 0x3).to(torch.int64)


def dequant_e8_scale4_cpu(
    codes_u16: torch.Tensor,
    scales_idx4_u16: torch.Tensor,
    alpha_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
) -> torch.Tensor:
    """Exact FP32 CPU reference dequantization of `packed_e8_scale4_v5` (rotated domain)."""
    N = int(codes_u16.shape[0])
    K = int(codes_u16.shape[1]) * 8
    g128 = K // 128
    assert tuple(scales_idx4_u16.shape) == (N, g128), f"Expected idx4 shape {(N, g128)}, got {tuple(scales_idx4_u16.shape)}"
    assert tuple(alpha_row.shape) == (N,), f"Expected alpha_row shape {(N,)}, got {tuple(alpha_row.shape)}"
    assert len(levels) == 4, f"Expected 4 levels, got {len(levels)}"
    _, all_f32_np = decode_all_65536_rm13()
    all_f32 = torch.from_numpy(all_f32_np).to(device=codes_u16.device, dtype=torch.float32)
    w_unit = all_f32[codes_u16.to(torch.int64)].reshape(N, K)
    lv = torch.tensor([float(v) for v in levels], dtype=torch.float32, device=codes_u16.device)
    idx = unpack_idx4_u16(scales_idx4_u16)  # [N, G128, 8]
    sc16 = lv[idx] * alpha_row.float().view(N, 1, 1)
    return (w_unit.view(N, g128, 8, 16) * sc16.unsqueeze(-1)).reshape(N, K)


def quantize_q8_0_gs32(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact `llama.cpp Q8_0` (`GS=32`) symmetric INT8 quantization: returns `(q8_weight[int8], q8_scales[fp16])`."""
    assert weight.ndim == 2 and int(weight.shape[1]) % 32 == 0, f"Expected 2D K%32==0, got {tuple(weight.shape)}"
    N, K = int(weight.shape[0]), int(weight.shape[1])
    wg = weight.float().view(N, K // 32, 32)
    scales_f16 = (wg.abs().amax(dim=-1) / 127.0).clamp(min=1e-12).to(torch.float16).contiguous()
    q_i8 = torch.round(wg / scales_f16.float().unsqueeze(-1)).clamp(-127.0, 127.0).to(torch.int8).reshape(N, K).contiguous()
    return q_i8, scales_f16


def dequant_q8_0_gs32(q8_weight: torch.Tensor, q8_scales: torch.Tensor) -> torch.Tensor:
    """Exact FP32 dequantization for `Q8_0` (`GS=32`)."""
    N, K = int(q8_weight.shape[0]), int(q8_weight.shape[1])
    assert tuple(q8_scales.shape) == (N, K // 32)
    return (q8_weight.float().view(N, K // 32, 32) * q8_scales.float().unsqueeze(-1)).reshape(N, K)


def pack_nvfp4_u8(nibbles_u8: torch.Tensor) -> torch.Tensor:
    """Pack `[..., K]` 4-bit E2M1 nibbles (`0..15`) -> `[..., K // 2]` `uint8` (low=even, high=odd)."""
    assert int(nibbles_u8.shape[-1]) % 2 == 0
    x = nibbles_u8.to(torch.uint8) & 0x0F
    lo = x[..., 0::2]
    hi = x[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_nvfp4_u8(q_packed_u8: torch.Tensor) -> torch.Tensor:
    """Unpack `[..., K // 2]` `uint8` -> `[..., K]` `uint8` 4-bit nibbles (`0..15`)."""
    lo = q_packed_u8 & 0x0F
    hi = (q_packed_u8 >> 4) & 0x0F
    return torch.stack((lo, hi), dim=-1).reshape(*q_packed_u8.shape[:-1], int(q_packed_u8.shape[-1]) * 2).contiguous()


def dequant_nvfp4_r64_cpu(
    q_packed_u8: torch.Tensor,
    scales_ue_u8: torch.Tensor,
    alpha: torch.Tensor,
    lr_A: Optional[torch.Tensor] = None,
    lr_B: Optional[torch.Tensor] = None,
    per_row: bool = True,
) -> torch.Tensor:
    """Exact FP32 reference reconstruction of `NVFP4 (GS=16) + r64` `ARCHead` weight matrix."""
    V = int(q_packed_u8.shape[0])
    K = int(q_packed_u8.shape[1]) * 2
    assert tuple(scales_ue_u8.shape) == (V, K // 16)
    lut = torch.tensor(NVFP4_E2M1_LUT, dtype=torch.float32, device=q_packed_u8.device)
    nib = unpack_nvfp4_u8(q_packed_u8).long()
    w_unit = lut[nib].view(V, K // 16, 16)
    sb = scales_ue_u8.view(torch.float8_e4m3fn).float()
    al = alpha.float().view(V, 1) if per_row else alpha.float().reshape(1, 1)
    w = (w_unit * (sb * al).unsqueeze(-1)).reshape(V, K)
    if lr_A is not None and lr_B is not None:
        w = w + (lr_A.float() @ lr_B.float())
    return w


# =============================================================================
# Per-Device `MuseV5Runtime`
# =============================================================================
class MuseV5Runtime:
    _insts: Dict[int, "MuseV5Runtime"] = {}

    @classmethod
    def get(
        cls,
        device: Optional[int] = None,
        *,
        force_rebuild: bool = False,
        require_zero_spill: bool = False,
    ) -> "MuseV5Runtime":
        dev = torch.cuda.current_device() if device is None else int(device)
        inst = cls._insts.get(dev)
        if inst is None or force_rebuild:
            inst = cls(dev, force_rebuild=force_rebuild, require_zero_spill=require_zero_spill)
            cls._insts[dev] = inst
        return inst

    def __init__(
        self,
        device_idx: int,
        *,
        force_rebuild: bool = False,
        require_zero_spill: bool = False,
    ) -> None:
        self.device_idx = int(device_idx)
        self.device = torch.device("cuda", self.device_idx)
        major, minor = torch.cuda.get_device_capability(self.device_idx)
        self.arch = _detect_sm_arch(self.device_idx, capability=(major, minor))
        self.supports_w2a8 = major >= 12
        self.num_sms = int(torch.cuda.get_device_properties(self.device_idx).multi_processor_count)

        self.lib_s4, self.ptxas_s4 = _compile_cu_cached(
            SCALE4_CU_PATH,
            arch=self.arch,
            verbose_ptxas=True,
            force_rebuild=force_rebuild,
            require_zero_spill=require_zero_spill,
        )
        self.lib_q8, self.ptxas_q8 = _compile_cu_cached(
            Q8_NVFP4_CU_PATH,
            arch=self.arch,
            verbose_ptxas=True,
            force_rebuild=force_rebuild,
            require_zero_spill=require_zero_spill,
        )
        self._bind()

        # Lazily-grown CUDA-Graph-safe scratch buffers (minimal footprint!)
        self._bufs: Dict[str, torch.Tensor] = {}
        self.sk_partials = torch.empty(1, dtype=torch.float32, device=self.device)
        self.tile_counters = torch.zeros(max(32768, 16 * self.num_sms), dtype=torch.int32, device=self.device)

    def _bind(self) -> None:
        S = self.lib_s4
        S.e8_scale4_rht128_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        S.e8_scale4_prepare_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        S.e8_scale4_quant_mxfp8_sm120.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        S.e8_scale4_pack_sm120.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        S.e8_scale4_dequant_sm120_to_bf16.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_float] * 4 + [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        )
        S.e8_scale4_sm120_gemv.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        S.e8_scale4_sm120_a8.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )

        Q = self.lib_q8
        Q.q8_0_sm120_gemv.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        Q.q8_0_sm120_dequant_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        Q.nvfp4_sm120_bf16_to_f16.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        Q.nvfp4_sm120_gemv.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        Q.nvfp4_sm120_dequant_rows_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]

    def ptxas_audit(self) -> Dict[str, Any]:
        s4 = parse_ptxas_report(self.ptxas_s4)
        q8 = parse_ptxas_report(self.ptxas_q8)
        all_k = s4 + q8
        max_stack = max((k["stack_frame_b"] for k in all_k), default=0)
        max_st = max((k["spill_stores_b"] for k in all_k), default=0)
        max_ld = max((k["spill_loads_b"] for k in all_k), default=0)
        return {
            "e8_scale4_kernels": s4,
            "q8_nvfp4_kernels": q8,
            "total_kernels": len(all_k),
            "zero_spill_certified": (len(all_k) > 0 and max_stack == 0 and max_st == 0 and max_ld == 0),
            "max_stack_frame_b": max_stack,
            "max_spill_stores_b": max_st,
            "max_spill_loads_b": max_ld,
        }

    def ensure_f16_scratch(self, B: int, K: int) -> torch.Tensor:
        need = max(16, B) * K
        buf = self._bufs.get("x_f16")
        if buf is None or buf.numel() < need:
            self._bufs["x_f16"] = torch.empty(need, dtype=torch.float16, device=self.device)
        return self._bufs["x_f16"]

    def ensure_dequant_scratch(self, min_elems: int) -> torch.Tensor:
        buf = self._bufs.get("dequant_bf16")
        if buf is None or buf.numel() < min_elems:
            self._bufs["dequant_bf16"] = torch.empty(min_elems, dtype=torch.bfloat16, device=self.device)
        return self._bufs["dequant_bf16"]

    def ensure_mxfp8_scratch(self, B: int, K: int) -> Tuple[torch.Tensor, torch.Tensor]:
        need_fp8 = max(16, B) * K
        cx = self._bufs.get("x_fp8")
        if cx is None or cx.numel() < need_fp8:
            self._bufs["x_fp8"] = torch.empty(need_fp8, dtype=torch.uint8, device=self.device)
        need_sf = max(16, B) * max(1, K // 128)
        cs = self._bufs.get("x_sf")
        if cs is None or cs.numel() < need_sf:
            self._bufs["x_sf"] = torch.empty(need_sf, dtype=torch.int32, device=self.device)
        return self._bufs["x_fp8"], self._bufs["x_sf"]

    def ensure_sk_scratch(self, partials_elems: int, counters_elems: int) -> None:
        if self.sk_partials.numel() < partials_elems:
            self.sk_partials = torch.empty(partials_elems, dtype=torch.float32, device=self.device)
        if self.tile_counters.numel() < counters_elems:
            self.tile_counters = torch.zeros(counters_elems, dtype=torch.int32, device=self.device)


# =============================================================================
# Public Pack / Dequant / Custom Ops API
# =============================================================================
def pack_e8_scale4_sm120(
    codes_u16: torch.Tensor,
    scales_idx4_u16: torch.Tensor,
    alpha_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
) -> Dict[str, torch.Tensor]:
    """Pack canonical `[N, K/8]` u16 codes + `[N, K/128]` u16 idx4 -> unified zero-duplication `sm_120a` buffers."""
    rt = MuseV5Runtime.get()
    assert codes_u16.ndim == 2 and scales_idx4_u16.ndim == 2
    N = int(codes_u16.shape[0])
    K = int(codes_u16.shape[1]) * 8
    num_g = K // 128
    assert N % 64 == 0 and K % 128 == 0, f"4-Level sm_120a requires N%64==0 & K%128==0, got ({N}, {K})"
    assert tuple(scales_idx4_u16.shape) == (N, num_g), f"Bad idx4 shape {tuple(scales_idx4_u16.shape)}"
    assert tuple(alpha_row.shape) == (N,), f"Bad alpha shape {tuple(alpha_row.shape)}"

    c_gpu = codes_u16.to(device=rt.device).contiguous()
    if c_gpu.dtype == torch.int16:
        c_gpu = c_gpu.view(torch.uint16)
    elif c_gpu.dtype != torch.uint16:
        c_gpu = c_gpu.to(torch.uint16)

    i_gpu = scales_idx4_u16.to(device=rt.device).contiguous()
    if i_gpu.dtype == torch.int16:
        i_gpu = i_gpu.view(torch.uint16)
    elif i_gpu.dtype != torch.uint16:
        i_gpu = i_gpu.to(torch.uint16)

    a_gpu = alpha_row.to(device=rt.device, dtype=torch.float32).contiguous()
    W_a4 = torch.empty((N // 64, num_g, 4, 32, 4), dtype=torch.int32, device=rt.device)
    S4_idx = torch.empty((N // 64, num_g, 4, 8), dtype=torch.int32, device=rt.device)
    st = torch.cuda.current_stream().cuda_stream
    rt.lib_s4.e8_scale4_pack_sm120(c_gpu.data_ptr(), i_gpu.data_ptr(), W_a4.data_ptr(), S4_idx.data_ptr(), N, K, st)
    lv_t = torch.tensor([float(x) for x in levels], dtype=torch.float32, device="cpu")
    assert lv_t.numel() == 4
    return {
        "weight": W_a4,
        "scales_idx4": S4_idx,
        "alpha_row": a_gpu,
        "levels_cpu": lv_t,
    }


def e8_scale4_dequant(
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
) -> torch.Tensor:
    rt = MuseV5Runtime.get()
    N = int(alpha_row.shape[0])
    K = int(w_packed.shape[1]) * 128
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w_packed.device)
    st = torch.cuda.current_stream().cuda_stream
    rt.lib_s4.e8_scale4_dequant_sm120_to_bf16(
        w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
        float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3]),
        out.data_ptr(), N, K, st,
    )
    return out


@torch.library.custom_op("subfp4::e8_scale4_gemm_w2a16", mutates_args=())
def _e8_scale4_gemm_w2a16_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    lv0: float,
    lv1: float,
    lv2: float,
    lv3: float,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    rt = MuseV5Runtime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    st = torch.cuda.current_stream().cuda_stream

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    if B <= 4:
        out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        xf16 = rt.ensure_f16_scratch(B, K)
        strips = N // 16
        num_g = K // 128
        target_ctas = max(1024, rt.num_sms * 6)
        gemv_sk = 1
        if strips < 450 and num_g >= 48:
            gemv_sk = min(4, max(1, (target_ctas + strips - 1) // strips), num_g // 4)
        if gemv_sk > 1:
            rt.ensure_sk_scratch(strips * gemv_sk * 16 * 4, strips)
        rt.lib_s4.e8_scale4_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        rt.lib_s4.e8_scale4_sm120_gemv(
            w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
            lv0, lv1, lv2, lv3,
            xf16.data_ptr(), out.data_ptr(),
            rt.sk_partials.data_ptr() if gemv_sk > 1 else 0,
            rt.tile_counters.data_ptr() if gemv_sk > 1 else 0,
            B, N, K, gemv_sk, st,
        )
        return out.view(*orig_shape[:-1], N)

    # Exact tiled W2A16 prefill (<= 64 MiB BF16 scratch -> cuBLAS BF16 Tensor Cores!)
    if apply_rht128:
        xf16_buf = rt._bufs.get("x_f16")
        if xf16_buf is not None and xf16_buf.numel() >= B * K:
            x_rot = xf16_buf[: B * K].view(torch.bfloat16).view(B, K)
        else:
            x_rot = torch.empty((B, K), dtype=torch.bfloat16, device=x.device)
        rt.lib_s4.e8_scale4_rht128_bf16(x2d.data_ptr(), rs_ptr, x_rot.data_ptr(), B, K, st)
    else:
        x_rot = x2d

    max_chunk_elems = 32 * 1024 * 1024  # 64 MiB BF16
    n_chunk = min(N, max(64, ((max_chunk_elems // K) // 64) * 64))
    dq_buf = rt.ensure_dequant_scratch(n_chunk * K)
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)

    for n0 in range(0, N, n_chunk):
        n1 = min(N, n0 + n_chunk)
        nc = n1 - n0
        nt0, nt1 = n0 // 64, n1 // 64
        w_tile = dq_buf[: nc * K].view(nc, K)
        rt.lib_s4.e8_scale4_dequant_sm120_to_bf16(
            w_packed[nt0:nt1].data_ptr(), scales_idx4[nt0:nt1].data_ptr(), alpha_row[n0:n1].data_ptr(),
            lv0, lv1, lv2, lv3, w_tile.data_ptr(), nc, K, st,
        )
        if n0 == 0 and n1 == N:
            torch.mm(x_rot, w_tile.t(), out=out)
        else:
            torch.mm(x_rot, w_tile.t(), out=out[:, n0:n1])
    return out.view(*orig_shape[:-1], N)


@_e8_scale4_gemm_w2a16_op.register_fake
def _e8_scale4_gemm_w2a16_fake(
    x, w_packed, scales_idx4, alpha_row, lv0, lv1, lv2, lv3, apply_rht128=True, rht_signs=None
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_scale4_gemm_w2a16(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_scale4_gemm_w2a16(
        x, w_packed, scales_idx4, alpha_row,
        float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3]),
        apply_rht128, rht_signs,
    )


@torch.library.custom_op("subfp4::e8_scale4_gemm_w2a8", mutates_args=())
def _e8_scale4_gemm_w2a8_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    lv0: float,
    lv1: float,
    lv2: float,
    lv3: float,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    rt = MuseV5Runtime.get()
    if not rt.supports_w2a8:
        return _e8_scale4_gemm_w2a16_op(
            x, w_packed, scales_idx4, alpha_row, lv0, lv1, lv2, lv3, apply_rht128, rht_signs
        )
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    if B <= 4 and bt == 0:
        xf16 = rt.ensure_f16_scratch(B, K)
        strips = N // 16
        num_g = K // 128
        target_ctas = max(1024, rt.num_sms * 6)
        gemv_sk = 1
        if strips < 450 and num_g >= 48:
            gemv_sk = min(4, max(1, (target_ctas + strips - 1) // strips), num_g // 4)
        if gemv_sk > 1:
            rt.ensure_sk_scratch(strips * gemv_sk * 16 * 4, strips)
        rt.lib_s4.e8_scale4_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        rt.lib_s4.e8_scale4_sm120_gemv(
            w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
            lv0, lv1, lv2, lv3,
            xf16.data_ptr(), out.data_ptr(),
            rt.sk_partials.data_ptr() if gemv_sk > 1 else 0,
            rt.tile_counters.data_ptr() if gemv_sk > 1 else 0,
            B, N, K, gemv_sk, st,
        )
        return out.view(*orig_shape[:-1], N)

    b_tile = bt if bt in (8, 16, 32, 64) else (8 if B <= 8 else (16 if B <= 16 else (32 if B <= 64 else 64)))
    num_nt = N // 64
    num_bt = (B + b_tile - 1) // b_tile
    num_g = K // 128
    if sk > 0:
        split_k = min(sk, num_g)
    else:
        base_ctas = num_nt * num_bt
        target = rt.num_sms * (4 if b_tile <= 32 else 2)
        split_k = max(1, min(min(8, max(1, num_g // 2)), (target + base_ctas - 1) // max(1, base_ctas)))
        if base_ctas >= target:
            split_k = 1
    xf8, xsf = rt.ensure_mxfp8_scratch(B, K)
    if split_k > 1:
        nb = b_tile // 8
        rt.ensure_sk_scratch(num_bt * num_nt * split_k * nb * 512, num_bt * num_nt)

    rt.lib_s4.e8_scale4_quant_mxfp8_sm120(
        x2d.data_ptr(), rs_ptr, xf8.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st
    )
    rt.lib_s4.e8_scale4_sm120_a8(
        w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
        lv0, lv1, lv2, lv3,
        xf8.data_ptr(), xsf.data_ptr(), out.data_ptr(),
        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
        B, N, K, b_tile, split_k, st,
    )
    return out.view(*orig_shape[:-1], N)


@_e8_scale4_gemm_w2a8_op.register_fake
def _e8_scale4_gemm_w2a8_fake(
    x, w_packed, scales_idx4, alpha_row, lv0, lv1, lv2, lv3, apply_rht128=True, rht_signs=None, bt=0, sk=0
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_scale4_gemm_w2a8(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_scale4_gemm_w2a8(
        x, w_packed, scales_idx4, alpha_row,
        float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3]),
        apply_rht128, rht_signs, bt, sk,
    )


@torch.library.custom_op("subfp4::q8_0_linear", mutates_args=())
def _q8_0_linear_op(x: torch.Tensor, q8_weight: torch.Tensor, q8_scales: torch.Tensor) -> torch.Tensor:
    rt = MuseV5Runtime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(q8_weight.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    st = torch.cuda.current_stream().cuda_stream

    if B <= 8:
        out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        rt.lib_q8.q8_0_sm120_gemv(
            q8_weight.data_ptr(), q8_scales.data_ptr(), x2d.data_ptr(), out.data_ptr(), B, N, K, st
        )
        return out.view(*orig_shape[:-1], N)

    dq = rt.ensure_dequant_scratch(N * K)[: N * K].view(N, K)
    rt.lib_q8.q8_0_sm120_dequant_bf16(q8_weight.data_ptr(), q8_scales.data_ptr(), dq.data_ptr(), N, K, st)
    out = torch.mm(x2d, dq.t())
    return out.view(*orig_shape[:-1], N)


@_q8_0_linear_op.register_fake
def _q8_0_linear_fake(x, q8_weight, q8_scales):
    return torch.empty((*x.shape[:-1], q8_weight.shape[0]), dtype=torch.bfloat16, device=x.device)


def q8_0_linear(x: torch.Tensor, q8_weight: torch.Tensor, q8_scales: torch.Tensor) -> torch.Tensor:
    return torch.ops.subfp4.q8_0_linear(x, q8_weight, q8_scales)


@torch.library.custom_op("subfp4::nvfp4_r64_lm_head", mutates_args=())
def _nvfp4_r64_lm_head_op(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    scales_ue: torch.Tensor,
    alpha: torch.Tensor,
    lr_A: torch.Tensor,
    lr_B: torch.Tensor,
    per_row: bool = True,
) -> torch.Tensor:
    rt = MuseV5Runtime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    V = int(q_packed.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    T = int(x2d.shape[0])
    st = torch.cuda.current_stream().cuda_stream
    out = torch.empty((T, V), dtype=torch.bfloat16, device=x.device)

    if T <= 16:
        xf16 = rt.ensure_f16_scratch(T, K)
        rt.lib_q8.nvfp4_sm120_bf16_to_f16(x2d.data_ptr(), xf16.data_ptr(), T, K, st)
        rt.lib_q8.nvfp4_sm120_gemv(
            q_packed.data_ptr(), scales_ue.data_ptr(), alpha.data_ptr(),
            xf16.data_ptr(), out.data_ptr(), T, V, K, 1 if per_row else 0, st,
        )
        h_r = F.linear(x2d, lr_B)
        out.add_(F.linear(h_r, lr_A))
        return out.view(*orig_shape[:-1], V)

    chunk_rows = 2048
    dq_buf = rt.ensure_dequant_scratch(chunk_rows * K)
    h_r = F.linear(x2d, lr_B)
    for r0 in range(0, V, chunk_rows):
        nr = min(chunk_rows, V - r0)
        w_tile = dq_buf[: nr * K].view(nr, K)
        rt.lib_q8.nvfp4_sm120_dequant_rows_bf16(
            q_packed.data_ptr(), scales_ue.data_ptr(), alpha.data_ptr(),
            w_tile.data_ptr(), r0, nr, K, 1 if per_row else 0, st,
        )
        torch.mm(x2d, w_tile.t(), out=out[:, r0 : r0 + nr])
        out[:, r0 : r0 + nr].add_(F.linear(h_r, lr_A[r0 : r0 + nr]))
    return out.view(*orig_shape[:-1], V)


@_nvfp4_r64_lm_head_op.register_fake
def _nvfp4_r64_lm_head_fake(x, q_packed, scales_ue, alpha, lr_A, lr_B, per_row=True):
    return torch.empty((*x.shape[:-1], q_packed.shape[0]), dtype=torch.bfloat16, device=x.device)


def nvfp4_r64_lm_head(
    x: torch.Tensor,
    q_packed: torch.Tensor,
    scales_ue: torch.Tensor,
    alpha: torch.Tensor,
    lr_A: torch.Tensor,
    lr_B: torch.Tensor,
    per_row: bool = True,
) -> torch.Tensor:
    return torch.ops.subfp4.nvfp4_r64_lm_head(x, q_packed, scales_ue, alpha, lr_A, lr_B, per_row)
