"""
SubFP4 v0.7.0 (`ops_mixed.py`):
Zero-Spill Blackwell `sm_120a` Mixed-Codec (`e8_table16`, `trellis_l14`, `e8_res24`, `e8_hot_nvfp4_r64`)
Runtime, CUDA-Graph-Safe Custom Ops, and Bit-Exact CPU Reference Packers/Unpackers
========================================================================================================
Provides:
  1. `SubFP4MixedRuntime` (per-device JIT `.so` compiler using `~/.cache/subfp4/so_cache`, mode `0o700`,
     `flock`-serialized, SHA-256 keyed, with `--ptxas-options=-v` zero-spill audit & CG-safe scratch):
       - `csrc/subfp4_mixed_sm120.cu`:
           * `e8_table16`      : 16-bit E8 + 4-level scale + 16-byte learned E4M3 magnitude table
           * `trellis_l14`     : 2-bit L=14 16x8 cyclic 1MAD E4M3 trellis (with per-token dynamic scaling)
           * `e8_res24`        : 24-bit scaled residual E8 (16b+8b, shared 4-level GS=16 * beta_row)
           * `e8_hot_nvfp4_r64`: Compact LM head (cold E8-16b GS=16 + hot NVFP4 GS=16 + rank-64 residual,
                                 zero full-vocab BF16 staging)
  2. `torch.library.custom_op` wrappers (100% `torch.compile` + FULL CUDA-Graph safe, zero host syncs):
       - `subfp4::e8_table16_gemm`
       - `subfp4::e8_table16_fused2_gemm`
       - `subfp4::trellis_l14_gemm`
       - `subfp4::e8_res24_gemm`
       - `subfp4::e8_hot_nvfp4_r64_lm_head`
  3. Bit-exact CPU reference packers & unpackers for unit tests and `subfp4 verify --deep`.
"""
from __future__ import annotations

import ctypes
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .e8_codebook import (
    CANONICAL_E8_8B_VECS_F32,
    decode_all_65536_rm13,
)
from .ops_e8 import (
    CSRC_DIR,
    _compute_so_build_key,
    _so_compile_lock,
    _stage_precompiled_so,
    get_private_so_cache_dir,
)
from .ops_muse_v5 import (
    DEFAULT_SCALE4_LEVELS,
    NVFP4_E2M1_LUT,
    pack_idx4_u16,
    pack_nvfp4_u8,
    parse_ptxas_report,
    unpack_idx4_u16,
    unpack_nvfp4_u8,
)

MIXED_CU_PATH = CSRC_DIR / "subfp4_mixed_sm120.cu"
E8_LUT_CUH_PATH = CSRC_DIR / "e8_lut_const.cuh"
E8_8B_LUT_CUH_PATH = CSRC_DIR / "e8_8b_lut_const.cuh"
FP4_COMPAT_CUH_PATH = CSRC_DIR / "subfp4_fp4_compat.cuh"


def _detect_sm_arch(
    device: Optional[int] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    """
    Detect CUDA compile target for `subfp4_mixed_sm120.cu`:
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
            f"SubFP4 mixed-codec kernels require NVIDIA Ampere or newer (sm_80+), got sm_{major}{minor}"
        )
    if major >= 12 or major == 10:
        return f"{major}{minor}a"
    return f"{major}{minor}"

# Default Gaussian 4x4 E4M3 magnitude table for `e8_table16`
DEFAULT_TABLE16_E4M3_U8: Tuple[Tuple[int, int, int, int], ...] = (
    (45, 53, 57, 60),
    (46, 55, 59, 62),
    (49, 57, 61, 64),
    (50, 58, 62, 66),
)

_CPU_CODEBOOK_CACHE: Dict[str, Any] = {}


def _get_cpu_e8_tables() -> Dict[str, torch.Tensor]:
    if not _CPU_CODEBOOK_CACHE:
        all_u32_np, all_f32_np = decode_all_65536_rm13()
        shifts = np.arange(0, 32, 4, dtype=np.uint32)[None, :]
        nibs = ((all_u32_np[:, None] >> shifts) & np.uint32(0xF)).astype(np.uint8)
        mag_idx = (nibs & np.uint8(0x7)).astype(np.int64)
        sign_f32 = np.where((nibs & np.uint8(0x8)) != 0, -1.0, 1.0).astype(np.float32)
        _CPU_CODEBOOK_CACHE["all_16b_f32"] = torch.from_numpy(all_f32_np)
        _CPU_CODEBOOK_CACHE["all_16b_mag"] = torch.from_numpy(mag_idx)
        _CPU_CODEBOOK_CACHE["all_16b_sgn"] = torch.from_numpy(sign_f32)
        _CPU_CODEBOOK_CACHE["all_8b_f32"] = torch.from_numpy(CANONICAL_E8_8B_VECS_F32.copy())
    return _CPU_CODEBOOK_CACHE


def _compile_mixed_cu_cached(
    arch: str = "120a",
    verbose_ptxas: bool = True,
    force_rebuild: bool = False,
    require_zero_spill: bool = False,
) -> Tuple[ctypes.CDLL, str]:
    if not MIXED_CU_PATH.is_file():
        raise FileNotFoundError(f"Missing packaged CUDA source: {MIXED_CU_PATH}")
    deps: List[Path] = [MIXED_CU_PATH]
    for hdr in (E8_LUT_CUH_PATH, E8_8B_LUT_CUH_PATH, FP4_COMPAT_CUH_PATH):
        if hdr.is_file():
            deps.append(hdr)

    compile_flags = ["-O3", f"-I{CSRC_DIR}"]
    if verbose_ptxas:
        compile_flags.append("--ptxas-options=-v")
    key = _compute_so_build_key(deps, arch, compile_flags)

    explicit = os.environ.get("SUBFP4_SO_CACHE_DIR", "").strip()
    cache_dir = Path(explicit).expanduser() if explicit else get_private_so_cache_dir()
    cache_dir.mkdir(parents=True, exist_ok=True)
    so_path = cache_dir / f"lib{MIXED_CU_PATH.stem}_{arch}_{key}.so"
    ptx_path = cache_dir / f"lib{MIXED_CU_PATH.stem}_{arch}_{key}.ptxas.txt"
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
                    str(MIXED_CU_PATH),
                    f"-I{CSRC_DIR}",
                ]
                if verbose_ptxas:
                    cmd.append("--ptxas-options=-v")
                cmd.extend(["-o", str(tmp_so)])
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=420)
                log_txt = (p.stderr or "") + (p.stdout or "")
                if p.returncode != 0:
                    raise RuntimeError(f"nvcc failed for {MIXED_CU_PATH.name} (sm_{arch}):\n{log_txt[-4000:]}")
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
                        raise RuntimeError(f"Zero-spill check failed for {MIXED_CU_PATH.name}: {bad}")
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
# Bit-Exact CPU Reference Helpers (`RHT_128`, `e8_table16`, `trellis_l14`,
# `e8_res24`, `e8_hot_nvfp4_r64`)
# =============================================================================
def _fwht128_lastdim(x: torch.Tensor) -> torch.Tensor:
    """Exact FP32 normalized Sylvester H_128 Walsh-Hadamard transform along last dimension."""
    orig_shape = x.shape
    K = int(orig_shape[-1])
    assert K % 128 == 0, f"H_128 requires K % 128 == 0, got K={K}"
    v = x.float().reshape(-1, K // 128, 128)
    h = 1
    while h < 128:
        v = v.view(-1, K // 128, 128 // (2 * h), 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack((a + b, a - b), dim=-2).reshape(-1, K // 128, 128)
        h *= 2
    return (v * (1.0 / math.sqrt(128.0))).reshape(orig_shape)


def apply_rht128_cpu(x: torch.Tensor, rht_signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Forward RHT_128: `(x * rht_signs) @ (I x H_128)` (matches weight quantization and activation prep)."""
    xf = x.float()
    if rht_signs is not None:
        xf = xf * rht_signs.to(device=xf.device, dtype=torch.float32).view(*([1] * (xf.ndim - 1)), -1)
    return _fwht128_lastdim(xf)


def unapply_rht128_cpu(w_rot: torch.Tensor, rht_signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Inverse RHT_128: `(w_rot @ (I x H_128)) * rht_signs` (recovers unrotated weight space)."""
    out = _fwht128_lastdim(w_rot.float())
    if rht_signs is not None:
        out = out * rht_signs.to(device=out.device, dtype=torch.float32).view(*([1] * (out.ndim - 1)), -1)
    return out


def pack_t4x4_e4m3_to_u32(t4x4_u8: torch.Tensor) -> Tuple[int, int, int, int]:
    """Pack `[4, 4]` `uint8` E4M3 magnitude table -> 4 `uint32` words `(t0, t1, t2, t3)`."""
    t = t4x4_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous()
    assert tuple(t.shape) == (4, 4), f"Expected t4x4 shape (4, 4), got {tuple(t.shape)}"
    words: List[int] = []
    for j in range(4):
        b0, b1, b2, b3 = int(t[j, 0].item()), int(t[j, 1].item()), int(t[j, 2].item()), int(t[j, 3].item())
        words.append(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
    return (words[0], words[1], words[2], words[3])


def dequant_e8_table16_cpu(
    codes_u16: torch.Tensor,
    scales_idx4_u16: torch.Tensor,
    alpha_row: torch.Tensor,
    t4x4_u8: torch.Tensor,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Bit-exact FP32 CPU reference unpacker for `e8_table16`
    (16-bit E8 + 4-level scale + 16-byte learned E4M3 magnitude table).
    Returns unrotated FP32 if `rht_signs` is provided, else rotated-domain FP32.
    """
    c = codes_u16.detach().to(device="cpu")
    if c.dtype == torch.int16:
        c = c.view(torch.uint16)
    idx_pk = scales_idx4_u16.detach().to(device="cpu")
    if idx_pk.dtype == torch.int16:
        idx_pk = idx_pk.view(torch.uint16)
    al = alpha_row.detach().to(device="cpu", dtype=torch.float32)
    t_u8 = t4x4_u8.detach().to(device="cpu", dtype=torch.uint8).contiguous()

    N = int(c.shape[0])
    K = int(c.shape[1]) * 8
    g128 = K // 128
    assert tuple(idx_pk.shape) == (N, g128), f"Expected idx4 shape {(N, g128)}, got {tuple(idx_pk.shape)}"
    assert tuple(al.shape) == (N,), f"Expected alpha_row shape {(N,)}, got {tuple(al.shape)}"
    assert tuple(t_u8.shape) == (4, 4), f"Expected t4x4 shape (4, 4), got {tuple(t_u8.shape)}"

    tbl = _get_cpu_e8_tables()
    c_i64 = c.to(torch.int64)
    mag = tbl["all_16b_mag"][c_i64].reshape(N, K // 16, 16)
    sgn = tbl["all_16b_sgn"][c_i64].reshape(N, K // 16, 16)
    idx4 = unpack_idx4_u16(idx_pk).reshape(N, K // 16)

    t_f32 = t_u8.view(torch.float8_e4m3fn).float()  # [4, 4]
    t_pad = torch.zeros((4, 5), dtype=torch.float32)
    t_pad[:, 1:5] = t_f32

    vals = sgn * t_pad[idx4.unsqueeze(-1), mag]
    w_rot = (vals * al.view(N, 1, 1)).reshape(N, K)
    if rht_signs is not None:
        return unapply_rht128_cpu(w_rot, rht_signs.detach().to(device="cpu"))
    return w_rot


def trellis_1mad_decode_u14_cpu(win14: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit CPU mirror of `trellis_1mad_c` + SATFINITE E4M3 quantization."""
    w = np.asarray(win14, dtype=np.uint32) & np.uint32(0x3FFF)
    u = (np.uint64(34038481) * w.astype(np.uint64) + np.uint64(76625530)) & np.uint64(0xFFFFFFFF)
    u32 = u.astype(np.uint32)
    s = (
        (u32 & np.uint32(0xFF))
        + ((u32 >> np.uint32(8)) & np.uint32(0xFF))
        + ((u32 >> np.uint32(16)) & np.uint32(0xFF))
        + ((u32 >> np.uint32(24)) & np.uint32(0xFF))
    ).astype(np.int32) - 510
    s_t = torch.from_numpy(s.astype(np.float32)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float()
    return s_t.numpy()


def pack_trellis_l14_cpu(src_tiles_u32: torch.Tensor) -> torch.Tensor:
    """
    Bit-exact CPU reference mirror of `subfp4_mixed_pack_trellis_l14`:
    `[N/16, K/8, 8]` uint32/int32 -> warp-coalesced `[N/64, K/128, 4, 32, 4]` int32.
    """
    src = src_tiles_u32.detach().to(device="cpu").contiguous()
    if src.dtype == torch.int32:
        arr = src.numpy().view(np.uint32)
    else:
        arr = src.numpy().astype(np.uint32)
    n16, k8, eight = arr.shape
    assert eight == 8 and n16 % 4 == 0 and k8 % 16 == 0, f"Invalid trellis tile shape {arr.shape}"
    num_nt = n16 // 4
    num_g = k8 // 16
    # Reshape [num_nt, 4(wid), num_g, 4(p), 4(tg), 8(g)] -> [num_nt, num_g, 4(wid), 8(g), 4(tg), 4(p)]
    v = arr.reshape(num_nt, 4, num_g, 4, 4, 8).transpose(0, 2, 1, 5, 4, 3).copy()
    v = v.reshape(num_nt, num_g, 4, 32, 4)
    return torch.from_numpy(v.view(np.int32).copy())


def dequant_trellis_l14_cpu(
    trellis_weights_i32: torch.Tensor,
    alpha_row: torch.Tensor,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Bit-exact FP32 CPU reference unpacker for `trellis_l14`
    (2-bit L=14 16x8 cyclic 1MAD E4M3 trellis, warp-coalesced `[N/64, K/128, 4, 32, 4]` int32).
    """
    w_t = trellis_weights_i32.detach().to(device="cpu").contiguous()
    assert w_t.ndim == 5 and w_t.shape[2:] == (4, 32, 4), f"Expected [N/64, K/128, 4, 32, 4], got {tuple(w_t.shape)}"
    num_nt, num_g = int(w_t.shape[0]), int(w_t.shape[1])
    N, K = num_nt * 64, num_g * 128
    al = alpha_row.detach().to(device="cpu", dtype=torch.float32)
    assert tuple(al.shape) == (N,), f"Expected alpha_row shape {(N,)}, got {tuple(al.shape)}"

    w_u32 = w_t.numpy().view(np.uint32).reshape(num_nt, num_g, 4, 8, 4, 4)  # [nt, gk, wid, g, tg, p]
    w_nxt = np.roll(w_u32, shift=-1, axis=3)  # nxt_lane = (((g + 1) & 7) << 2) | tg

    w_pair = (w_nxt.astype(np.uint64) << np.uint64(32)) | w_u32.astype(np.uint64)
    shifts = (2 * np.arange(16, dtype=np.uint64)).reshape(1, 1, 1, 1, 1, 1, 16)
    win14 = ((w_pair[..., None] >> shifts) & np.uint64(0x3FFF)).astype(np.uint32)
    q_f32 = trellis_1mad_decode_u14_cpu(win14)  # [nt, gk, wid, g, tg, p, 16]

    # Split 16 into lo (0..7 -> row_lo) and hi (8..15 -> row_hi):
    # [nt, gk, wid, g, tg, p, 2(hi_lo), 8(m8)] -> [nt, wid, 2(hi_lo), g, gk, p, tg, 8(m8)] -> [N, K]
    q_split = q_f32.reshape(num_nt, num_g, 4, 8, 4, 4, 2, 8)
    q_nk = q_split.transpose(0, 2, 6, 3, 1, 5, 4, 7).reshape(N, K)
    w_rot = torch.from_numpy(q_nk.copy()) * al.view(N, 1)
    if rht_signs is not None:
        return unapply_rht128_cpu(w_rot, rht_signs.detach().to(device="cpu"))
    return w_rot


def dequant_e8_res24_cpu(
    codes_u16: torch.Tensor,
    scales_idx4_u16: torch.Tensor,
    res8_codes_u8: torch.Tensor,
    alpha_row: torch.Tensor,
    beta_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Bit-exact FP32 CPU reference unpacker for `e8_res24`
    (24-bit scaled residual E8: `alpha[r] * lv[idx4] * (q1 + beta[r] * q2)`).
    """
    c = codes_u16.detach().to(device="cpu")
    if c.dtype == torch.int16:
        c = c.view(torch.uint16)
    idx_pk = scales_idx4_u16.detach().to(device="cpu")
    if idx_pk.dtype == torch.int16:
        idx_pk = idx_pk.view(torch.uint16)
    r8 = res8_codes_u8.detach().to(device="cpu", dtype=torch.uint8)
    al = alpha_row.detach().to(device="cpu", dtype=torch.float32)
    bt = beta_row.detach().to(device="cpu", dtype=torch.float32)

    N = int(c.shape[0])
    K = int(c.shape[1]) * 8
    g128 = K // 128
    assert tuple(idx_pk.shape) == (N, g128), f"Expected idx4 shape {(N, g128)}, got {tuple(idx_pk.shape)}"
    assert tuple(r8.shape) == (N, K // 8), f"Expected res8 shape {(N, K // 8)}, got {tuple(r8.shape)}"
    assert tuple(al.shape) == (N,) and tuple(bt.shape) == (N,)
    assert len(levels) == 4

    tbl = _get_cpu_e8_tables()
    q1 = tbl["all_16b_f32"][c.to(torch.int64)].reshape(N, K // 16, 16)
    q2 = tbl["all_8b_f32"][r8.to(torch.int64)].reshape(N, K // 16, 16)
    lv = torch.tensor([float(v) for v in levels], dtype=torch.float32)
    idx4 = unpack_idx4_u16(idx_pk).reshape(N, K // 16)
    sc = lv[idx4] * al.view(N, 1)
    w_rot = (sc.unsqueeze(-1) * (q1 + bt.view(N, 1, 1) * q2)).reshape(N, K)
    if rht_signs is not None:
        return unapply_rht128_cpu(w_rot, rht_signs.detach().to(device="cpu"))
    return w_rot


def compute_cold_row_ids(hot_row_ids: torch.Tensor, vocab_size: int) -> torch.Tensor:
    """Compute sorted ascending `int32` cold vocab row indices complementary to `hot_row_ids`."""
    hot = hot_row_ids.detach().to(device="cpu", dtype=torch.int64)
    mask = torch.ones((int(vocab_size),), dtype=torch.bool)
    mask[hot] = False
    return mask.nonzero(as_tuple=False).squeeze(-1).to(dtype=torch.int32).contiguous()


def dequant_e8_hot_nvfp4_r64_cpu(
    hot_row_ids: torch.Tensor,
    hot_nvfp4_q_packed: torch.Tensor,
    hot_nvfp4_scales: torch.Tensor,
    hot_nvfp4_alpha: torch.Tensor,
    cold_e8_codes: torch.Tensor,
    cold_e8_scales: torch.Tensor,
    cold_e8_alpha: torch.Tensor,
    cold_rht_signs: torch.Tensor,
    lr_A: Optional[torch.Tensor] = None,
    lr_B: Optional[torch.Tensor] = None,
    vocab_size: Optional[int] = None,
) -> torch.Tensor:
    """
    Bit-exact FP32 CPU reference reconstruction for `e8_hot_nvfp4_r64` compact LM head:
    cold E8-16b GS=16 rows (unrotated via `cold_rht_signs`) + hot NVFP4 GS=16 rows + `lr_A @ lr_B`.
    """
    hot_ids = hot_row_ids.detach().to(device="cpu", dtype=torch.int64)
    n_hot = int(hot_ids.shape[0])
    n_cold = int(cold_e8_codes.shape[0])
    V = int(vocab_size) if vocab_size is not None else (n_hot + n_cold)
    assert n_hot + n_cold == V, f"n_hot ({n_hot}) + n_cold ({n_cold}) != vocab_size ({V})"
    K = int(cold_e8_codes.shape[1]) * 8
    assert tuple(hot_nvfp4_q_packed.shape) == (n_hot, K // 2)
    assert tuple(hot_nvfp4_scales.shape) == (n_hot, K // 16)
    assert tuple(cold_e8_scales.shape) == (n_cold, K // 16)

    cold_ids = compute_cold_row_ids(hot_ids, V).to(torch.int64)
    w_full = torch.empty((V, K), dtype=torch.float32)

    # Cold rows: E8-16b GS=16 in RHT_128 domain -> unapply RHT_128
    c_u16 = cold_e8_codes.detach().to(device="cpu")
    if c_u16.dtype == torch.int16:
        c_u16 = c_u16.view(torch.uint16)
    tbl = _get_cpu_e8_tables()
    q_cold_unit = tbl["all_16b_f32"][c_u16.to(torch.int64)].reshape(n_cold, K // 16, 16)
    c_sc = cold_e8_scales.detach().to(device="cpu", dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    c_al = cold_e8_alpha.detach().to(device="cpu", dtype=torch.float32).view(n_cold, 1)
    q_cold_rot = (q_cold_unit * (c_sc * c_al).unsqueeze(-1)).reshape(n_cold, K)
    w_cold = unapply_rht128_cpu(q_cold_rot, cold_rht_signs.detach().to(device="cpu"))
    w_full[cold_ids] = w_cold

    # Hot rows: NVFP4 GS=16 in unrotated domain
    lut = torch.tensor(NVFP4_E2M1_LUT, dtype=torch.float32)
    nib = unpack_nvfp4_u8(hot_nvfp4_q_packed.detach().to(device="cpu", dtype=torch.uint8)).long()
    q_hot_unit = lut[nib].view(n_hot, K // 16, 16)
    h_sc = hot_nvfp4_scales.detach().to(device="cpu", dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    h_al = hot_nvfp4_alpha.detach().to(device="cpu", dtype=torch.float32).view(n_hot, 1)
    w_full[hot_ids] = (q_hot_unit * (h_sc * h_al).unsqueeze(-1)).reshape(n_hot, K)

    if lr_A is not None and lr_B is not None:
        w_full = w_full + (
            lr_A.detach().to(device="cpu", dtype=torch.float32)
            @ lr_B.detach().to(device="cpu", dtype=torch.float32)
        )
    return w_full


# =============================================================================
# Per-Device `SubFP4MixedRuntime` (Blackwell `sm_120a`)
# =============================================================================
class SubFP4MixedRuntime:
    _insts: Dict[int, "SubFP4MixedRuntime"] = {}

    @classmethod
    def get(
        cls,
        device: Optional[int] = None,
        *,
        force_rebuild: bool = False,
        require_zero_spill: bool = False,
    ) -> "SubFP4MixedRuntime":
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

        self.lib, self.ptxas_log = _compile_mixed_cu_cached(
            arch=self.arch,
            verbose_ptxas=True,
            force_rebuild=force_rebuild,
            require_zero_spill=require_zero_spill,
        )
        self._bind()

        self._bufs: Dict[str, torch.Tensor] = {}
        self.sk_partials = torch.empty(1, dtype=torch.float32, device=self.device)
        self.tile_counters = torch.zeros(max(32768, 16 * self.num_sms), dtype=torch.int32, device=self.device)

    def _bind(self) -> None:
        L = self.lib
        L.subfp4_mixed_rht128_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_mixed_prepare_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_mixed_quant_mxfp8.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_mixed_pack_e8_scale4.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_mixed_pack_res8b.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_mixed_pack_trellis_l14.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_int] * 2 + [ctypes.c_void_p]

        L.subfp4_e8_table16_dequant_bf16.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 4 + [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        )
        L.subfp4_e8_table16_gemv.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 4 + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        L.subfp4_e8_table16_a8.argtypes = (
            [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 4 + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        )

        L.subfp4_trellis_l14_dequant_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_trellis_l14_prepare_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.subfp4_trellis_l14_gemv.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.subfp4_trellis_l14_a8.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 5 + [ctypes.c_void_p]

        L.subfp4_e8_res24_dequant_bf16.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_float] * 4 + [ctypes.c_void_p] + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        )
        L.subfp4_e8_res24_gemv.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 4 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        L.subfp4_e8_res24_a8.argtypes = (
            [ctypes.c_void_p] * 5 + [ctypes.c_float] * 4 + [ctypes.c_void_p] * 5 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        )

        L.subfp4_e8_gs16_scattered_gemv.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.subfp4_nvfp4_scattered_gemv.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        L.subfp4_e8_gs16_dequant_rows_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_nvfp4_dequant_rows_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.subfp4_scatter_cols_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]

    def ptxas_audit(self) -> Dict[str, Any]:
        entries = parse_ptxas_report(self.ptxas_log)
        max_stack = max((k["stack_frame_b"] for k in entries), default=0)
        max_st = max((k["spill_stores_b"] for k in entries), default=0)
        max_ld = max((k["spill_loads_b"] for k in entries), default=0)
        return {
            "kernels": entries,
            "total_kernels": len(entries),
            "zero_spill_certified": (len(entries) > 0 and max_stack == 0 and max_st == 0 and max_ld == 0),
            "max_stack_frame_b": max_stack,
            "max_spill_stores_b": max_st,
            "max_spill_loads_b": max_ld,
        }

    def ensure_f16_scratch(self, key: str, B: int, K: int) -> torch.Tensor:
        need = max(16, B) * K
        buf = self._bufs.get(key)
        if buf is None or buf.numel() < need:
            self._bufs[key] = torch.empty(need, dtype=torch.float16, device=self.device)
        return self._bufs[key]

    def ensure_bf16_scratch(self, key: str, min_elems: int) -> torch.Tensor:
        buf = self._bufs.get(key)
        if buf is None or buf.numel() < min_elems:
            self._bufs[key] = torch.empty(min_elems, dtype=torch.bfloat16, device=self.device)
        return self._bufs[key]

    def ensure_f32_scratch(self, key: str, min_elems: int) -> torch.Tensor:
        buf = self._bufs.get(key)
        if buf is None or buf.numel() < min_elems:
            self._bufs[key] = torch.empty(min_elems, dtype=torch.float32, device=self.device)
        return self._bufs[key]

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


def _rht_ptr(apply_rht128: bool, rht_signs: Optional[torch.Tensor], device: torch.device) -> Tuple[int, Optional[torch.Tensor]]:
    if not apply_rht128 or rht_signs is None:
        return 0, None
    if rht_signs.device == device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
        return rht_signs.data_ptr(), rht_signs
    rs_f = rht_signs.to(device=device, dtype=torch.float32).contiguous()
    return rs_f.data_ptr(), rs_f


def _choose_gemv_sk(rt: SubFP4MixedRuntime, N: int, K: int) -> int:
    strips = N // 16
    num_g = K // 128
    target_ctas = max(1024, rt.num_sms * 6)
    gemv_sk = 1
    if strips < 450 and num_g >= 48:
        gemv_sk = min(4, max(1, (target_ctas + strips - 1) // strips), num_g // 4)
    return gemv_sk


def _choose_a8_tile_and_sk(rt: SubFP4MixedRuntime, B: int, N: int, K: int, bt: int = 0, sk: int = 0) -> Tuple[int, int]:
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
    return b_tile, split_k


# =============================================================================
# Public GPU Pack & Dequant Helpers
# =============================================================================
def pack_e8_table16_sm120(
    codes_u16: torch.Tensor,
    scales_idx4_u16: torch.Tensor,
    alpha_row: torch.Tensor,
    t4x4_u8: torch.Tensor,
) -> Dict[str, Any]:
    """Pack canonical `[N, K/8]` u16 codes + `[N, K/128]` u16 idx4 -> `sm_120a` `e8_table16` buffers."""
    rt = SubFP4MixedRuntime.get()
    N = int(codes_u16.shape[0])
    K = int(codes_u16.shape[1]) * 8
    num_g = K // 128
    assert N % 64 == 0 and K % 128 == 0, f"e8_table16 requires N%64==0 & K%128==0, got ({N}, {K})"
    assert tuple(scales_idx4_u16.shape) == (N, num_g)
    assert tuple(alpha_row.shape) == (N,)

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
    rt.lib.subfp4_mixed_pack_e8_scale4(c_gpu.data_ptr(), i_gpu.data_ptr(), W_a4.data_ptr(), S4_idx.data_ptr(), N, K, st)
    t_words = pack_t4x4_e4m3_to_u32(t4x4_u8)
    return {
        "weight": W_a4,
        "scales_idx4": S4_idx,
        "alpha_row": a_gpu,
        "t_words": t_words,
    }


def pack_e8_res24_sm120(
    codes_u16: torch.Tensor,
    scales_idx4_u16: torch.Tensor,
    res8_codes_u8: torch.Tensor,
    alpha_row: torch.Tensor,
    beta_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
) -> Dict[str, Any]:
    """Pack canonical `[N, K/8]` u16 + `[N, K/128]` u16 + `[N, K/8]` u8 -> `sm_120a` `e8_res24` buffers."""
    rt = SubFP4MixedRuntime.get()
    N = int(codes_u16.shape[0])
    K = int(codes_u16.shape[1]) * 8
    num_g = K // 128
    assert N % 64 == 0 and K % 128 == 0, f"e8_res24 requires N%64==0 & K%128==0, got ({N}, {K})"
    assert tuple(scales_idx4_u16.shape) == (N, num_g)
    assert tuple(res8_codes_u8.shape) == (N, K // 8)
    assert tuple(alpha_row.shape) == (N,) and tuple(beta_row.shape) == (N,)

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

    r8_gpu = res8_codes_u8.to(device=rt.device, dtype=torch.uint8).contiguous()
    a_gpu = alpha_row.to(device=rt.device, dtype=torch.float32).contiguous()
    b_gpu = beta_row.to(device=rt.device, dtype=torch.float32).contiguous()

    W_a4 = torch.empty((N // 64, num_g, 4, 32, 4), dtype=torch.int32, device=rt.device)
    S4_idx = torch.empty((N // 64, num_g, 4, 8), dtype=torch.int32, device=rt.device)
    W8_res = torch.empty((N // 64, num_g, 4, 32, 2), dtype=torch.int32, device=rt.device)
    st = torch.cuda.current_stream().cuda_stream
    rt.lib.subfp4_mixed_pack_e8_scale4(c_gpu.data_ptr(), i_gpu.data_ptr(), W_a4.data_ptr(), S4_idx.data_ptr(), N, K, st)
    rt.lib.subfp4_mixed_pack_res8b(r8_gpu.data_ptr(), W8_res.data_ptr(), N, K, st)
    return {
        "weight": W_a4,
        "scales_idx4": S4_idx,
        "res8_weight": W8_res,
        "alpha_row": a_gpu,
        "beta_row": b_gpu,
        "levels_cpu": torch.tensor([float(v) for v in levels], dtype=torch.float32, device="cpu"),
    }


def e8_table16_dequant_sm120(
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    t_words: Sequence[int],
) -> torch.Tensor:
    rt = SubFP4MixedRuntime.get()
    N = int(alpha_row.shape[0])
    K = int(w_packed.shape[1]) * 128
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w_packed.device)
    st = torch.cuda.current_stream().cuda_stream
    rt.lib.subfp4_e8_table16_dequant_bf16(
        w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
        int(t_words[0]), int(t_words[1]), int(t_words[2]), int(t_words[3]),
        out.data_ptr(), N, K, st,
    )
    return out


def trellis_l14_dequant_sm120(w_trellis: torch.Tensor, alpha_row: torch.Tensor) -> torch.Tensor:
    rt = SubFP4MixedRuntime.get()
    N = int(alpha_row.shape[0])
    K = int(w_trellis.shape[1]) * 128
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w_trellis.device)
    st = torch.cuda.current_stream().cuda_stream
    rt.lib.subfp4_trellis_l14_dequant_bf16(w_trellis.data_ptr(), alpha_row.data_ptr(), out.data_ptr(), N, K, st)
    return out


def e8_res24_dequant_sm120(
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    res8_packed: torch.Tensor,
    alpha_row: torch.Tensor,
    beta_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
) -> torch.Tensor:
    rt = SubFP4MixedRuntime.get()
    N = int(alpha_row.shape[0])
    K = int(w_packed.shape[1]) * 128
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w_packed.device)
    st = torch.cuda.current_stream().cuda_stream
    rt.lib.subfp4_e8_res24_dequant_bf16(
        w_packed.data_ptr(), scales_idx4.data_ptr(), res8_packed.data_ptr(),
        alpha_row.data_ptr(), beta_row.data_ptr(),
        float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3]),
        out.data_ptr(), N, K, st,
    )
    return out


def _rht128_bf16_if_needed(
    rt: SubFP4MixedRuntime,
    x2d: torch.Tensor,
    apply_rht128: bool,
    rs_ptr: int,
    st: int,
) -> torch.Tensor:
    if not apply_rht128:
        return x2d
    B, K = int(x2d.shape[0]), int(x2d.shape[1])
    need = B * K
    buf = rt._bufs.get("x_rot_bf16")
    if buf is not None and buf.numel() >= need:
        x_rot = buf[:need].view(B, K)
    elif B <= 64:
        x_rot = rt.ensure_bf16_scratch("x_rot_bf16", need)[:need].view(B, K)
    else:
        x_rot = torch.empty((B, K), dtype=torch.bfloat16, device=x2d.device)
    rt.lib.subfp4_mixed_rht128_bf16(x2d.data_ptr(), rs_ptr, x_rot.data_ptr(), B, K, st)
    return x_rot


def _tiled_w2a16_chunk_rows(N: int, K: int, max_chunk_elems: int = 16 * 1024 * 1024) -> int:
    return min(N, max(64, ((max_chunk_elems // K) // 64) * 64))


def _tiled_w2a16_mm_chunked_b(
    rt: SubFP4MixedRuntime,
    x2d: torch.Tensor,
    apply_rht128: bool,
    rs_ptr: int,
    st: int,
    N: int,
    out: torch.Tensor,
    dequant_and_mm_fn: Any,
    b_chunk: int = 2048,
) -> None:
    B = int(x2d.shape[0])
    if B <= b_chunk:
        x_rot = _rht128_bf16_if_needed(rt, x2d, apply_rht128, rs_ptr, st)
        dequant_and_mm_fn(x_rot, out)
        return
    for b0 in range(0, B, b_chunk):
        b1 = min(B, b0 + b_chunk)
        x_rot = _rht128_bf16_if_needed(rt, x2d[b0:b1], apply_rht128, rs_ptr, st)
        dequant_and_mm_fn(x_rot, out[b0:b1])


# =============================================================================
# `torch.library.custom_op` Registrations (100% CUDA-Graph & `torch.compile` Safe)
# =============================================================================
@torch.library.custom_op("subfp4::e8_table16_gemm", mutates_args=())
def _e8_table16_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    t0: int,
    t1: int,
    t2: int,
    t3: int,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    rt = SubFP4MixedRuntime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    if B == 0:
        return out.view(*orig_shape[:-1], N)
    st = torch.cuda.current_stream().cuda_stream
    rs_ptr, _rs_keep = _rht_ptr(apply_rht128, rht_signs, x.device)

    if B < w2a8_min_b:
        xf16 = rt.ensure_f16_scratch("x_f16", B, K)
        gemv_sk = _choose_gemv_sk(rt, N, K)
        if gemv_sk > 1:
            strips = N // 16
            rt.ensure_sk_scratch(strips * gemv_sk * 16 * 4, strips)
        rt.lib.subfp4_mixed_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        rt.lib.subfp4_e8_table16_gemv(
            w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
            int(t0) & 0xFFFFFFFF, int(t1) & 0xFFFFFFFF, int(t2) & 0xFFFFFFFF, int(t3) & 0xFFFFFFFF,
            xf16.data_ptr(), out.data_ptr(),
            rt.sk_partials.data_ptr() if gemv_sk > 1 else 0,
            rt.tile_counters.data_ptr() if gemv_sk > 1 else 0,
            B, N, K, gemv_sk, N, st,
        )
        return out.view(*orig_shape[:-1], N)

    if not (use_w2a8 and rt.supports_w2a8):
        n_chunk = _tiled_w2a16_chunk_rows(N, K)
        dq_buf = rt.ensure_bf16_scratch("w_dequant_bf16", n_chunk * K)

        def _mm_fn(x_rot: torch.Tensor, y_slice: torch.Tensor) -> None:
            for n0 in range(0, N, n_chunk):
                n1 = min(N, n0 + n_chunk)
                nc = n1 - n0
                nt0, nt1 = n0 // 64, n1 // 64
                w_tile = dq_buf[: nc * K].view(nc, K)
                rt.lib.subfp4_e8_table16_dequant_bf16(
                    w_packed[nt0:nt1].data_ptr(), scales_idx4[nt0:nt1].data_ptr(), alpha_row[n0:n1].data_ptr(),
                    int(t0) & 0xFFFFFFFF, int(t1) & 0xFFFFFFFF, int(t2) & 0xFFFFFFFF, int(t3) & 0xFFFFFFFF,
                    w_tile.data_ptr(), nc, K, st,
                )
                if n0 == 0 and n1 == N:
                    torch.mm(x_rot, w_tile.t(), out=y_slice)
                else:
                    torch.mm(x_rot, w_tile.t(), out=y_slice[:, n0:n1])

        _tiled_w2a16_mm_chunked_b(rt, x2d, apply_rht128, rs_ptr, st, N, out, _mm_fn)
        return out.view(*orig_shape[:-1], N)

    b_tile, split_k = _choose_a8_tile_and_sk(rt, B, N, K)
    xf8, xsf = rt.ensure_mxfp8_scratch(B, K)
    if split_k > 1:
        num_nt = N // 64
        num_bt = (B + b_tile - 1) // b_tile
        rt.ensure_sk_scratch(num_bt * num_nt * split_k * (b_tile // 8) * 512, num_bt * num_nt)
    rt.lib.subfp4_mixed_quant_mxfp8(x2d.data_ptr(), rs_ptr, xf8.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
    rt.lib.subfp4_e8_table16_a8(
        w_packed.data_ptr(), scales_idx4.data_ptr(), alpha_row.data_ptr(),
        int(t0) & 0xFFFFFFFF, int(t1) & 0xFFFFFFFF, int(t2) & 0xFFFFFFFF, int(t3) & 0xFFFFFFFF,
        xf8.data_ptr(), xsf.data_ptr(), out.data_ptr(),
        rt.sk_partials.data_ptr() if split_k > 1 else 0,
        rt.tile_counters.data_ptr() if split_k > 1 else 0,
        B, N, K, b_tile, split_k, N, st,
    )
    return out.view(*orig_shape[:-1], N)


@_e8_table16_gemm_op.register_fake
def _e8_table16_gemm_fake(x, w_packed, scales_idx4, alpha_row, t0, t1, t2, t3, apply_rht128=True, rht_signs=None, w2a8_min_b=17, use_w2a8=False):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_table16_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    t_words: Sequence[int],
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_table16_gemm(
        x, w_packed, scales_idx4, alpha_row,
        int(t_words[0]), int(t_words[1]), int(t_words[2]), int(t_words[3]),
        apply_rht128, rht_signs, int(w2a8_min_b), bool(use_w2a8),
    )


@torch.library.custom_op("subfp4::e8_table16_fused2_gemm", mutates_args=())
def _e8_table16_fused2_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    n0: int,
    t0_a: int, t1_a: int, t2_a: int, t3_a: int,
    t0_b: int, t1_b: int, t2_b: int, t3_b: int,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    """
    Fused 2-partition `e8_table16` linear (e.g., `mlp.gate_up_proj`) where both partitions share
    one activation transform (`RHT_128` + `FP16`/`BF16`/`MXFP8`) and write directly into `[B, N]` with
    distinct per-partition 16-byte E4M3 magnitude tables (zero concat/copy overhead).
    """
    rt = SubFP4MixedRuntime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    n1 = N - int(n0)
    nt0 = int(n0) // 64
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    if B == 0:
        return out.view(*orig_shape[:-1], N)
    st = torch.cuda.current_stream().cuda_stream
    rs_ptr, _rs_keep = _rht_ptr(apply_rht128, rht_signs, x.device)
    out_ptr0 = out.data_ptr()
    out_ptr1 = out_ptr0 + int(n0) * 2  # BF16 = 2 bytes

    if B < w2a8_min_b:
        xf16 = rt.ensure_f16_scratch("x_f16", B, K)
        rt.lib.subfp4_mixed_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        for p_w, p_s, p_a, p_n, p_out, tw in (
            (w_packed[:nt0], scales_idx4[:nt0], alpha_row[:n0], n0, out_ptr0, (t0_a, t1_a, t2_a, t3_a)),
            (w_packed[nt0:], scales_idx4[nt0:], alpha_row[n0:], n1, out_ptr1, (t0_b, t1_b, t2_b, t3_b)),
        ):
            gemv_sk = _choose_gemv_sk(rt, p_n, K)
            if gemv_sk > 1:
                strips = p_n // 16
                rt.ensure_sk_scratch(strips * gemv_sk * 16 * 4, strips)
            rt.lib.subfp4_e8_table16_gemv(
                p_w.data_ptr(), p_s.data_ptr(), p_a.data_ptr(),
                int(tw[0]) & 0xFFFFFFFF, int(tw[1]) & 0xFFFFFFFF, int(tw[2]) & 0xFFFFFFFF, int(tw[3]) & 0xFFFFFFFF,
                xf16.data_ptr(), p_out,
                rt.sk_partials.data_ptr() if gemv_sk > 1 else 0,
                rt.tile_counters.data_ptr() if gemv_sk > 1 else 0,
                B, p_n, K, gemv_sk, N, st,
            )
        return out.view(*orig_shape[:-1], N)

    if not (use_w2a8 and rt.supports_w2a8):
        n_chunk = _tiled_w2a16_chunk_rows(max(int(n0), n1), K)
        dq_buf = rt.ensure_bf16_scratch("w_dequant_bf16", n_chunk * K)

        def _mm_fn(x_rot: torch.Tensor, y_slice: torch.Tensor) -> None:
            for p_w, p_s, p_a, p_n, col_off, tw in (
                (w_packed[:nt0], scales_idx4[:nt0], alpha_row[:n0], int(n0), 0, (t0_a, t1_a, t2_a, t3_a)),
                (w_packed[nt0:], scales_idx4[nt0:], alpha_row[n0:], n1, int(n0), (t0_b, t1_b, t2_b, t3_b)),
            ):
                for r0 in range(0, p_n, n_chunk):
                    r1 = min(p_n, r0 + n_chunk)
                    nc = r1 - r0
                    rt0, rt1 = r0 // 64, r1 // 64
                    w_tile = dq_buf[: nc * K].view(nc, K)
                    rt.lib.subfp4_e8_table16_dequant_bf16(
                        p_w[rt0:rt1].data_ptr(), p_s[rt0:rt1].data_ptr(), p_a[r0:r1].data_ptr(),
                        int(tw[0]) & 0xFFFFFFFF, int(tw[1]) & 0xFFFFFFFF, int(tw[2]) & 0xFFFFFFFF, int(tw[3]) & 0xFFFFFFFF,
                        w_tile.data_ptr(), nc, K, st,
                    )
                    torch.mm(x_rot, w_tile.t(), out=y_slice[:, col_off + r0 : col_off + r1])

        _tiled_w2a16_mm_chunked_b(rt, x2d, apply_rht128, rs_ptr, st, N, out, _mm_fn)
        return out.view(*orig_shape[:-1], N)

    xf8, xsf = rt.ensure_mxfp8_scratch(B, K)
    rt.lib.subfp4_mixed_quant_mxfp8(x2d.data_ptr(), rs_ptr, xf8.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
    for p_w, p_s, p_a, p_n, p_out, tw in (
        (w_packed[:nt0], scales_idx4[:nt0], alpha_row[:n0], n0, out_ptr0, (t0_a, t1_a, t2_a, t3_a)),
        (w_packed[nt0:], scales_idx4[nt0:], alpha_row[n0:], n1, out_ptr1, (t0_b, t1_b, t2_b, t3_b)),
    ):
        b_tile, split_k = _choose_a8_tile_and_sk(rt, B, p_n, K)
        if split_k > 1:
            num_nt = p_n // 64
            num_bt = (B + b_tile - 1) // b_tile
            rt.ensure_sk_scratch(num_bt * num_nt * split_k * (b_tile // 8) * 512, num_bt * num_nt)
        rt.lib.subfp4_e8_table16_a8(
            p_w.data_ptr(), p_s.data_ptr(), p_a.data_ptr(),
            int(tw[0]) & 0xFFFFFFFF, int(tw[1]) & 0xFFFFFFFF, int(tw[2]) & 0xFFFFFFFF, int(tw[3]) & 0xFFFFFFFF,
            xf8.data_ptr(), xsf.data_ptr(), p_out,
            rt.sk_partials.data_ptr() if split_k > 1 else 0,
            rt.tile_counters.data_ptr() if split_k > 1 else 0,
            B, p_n, K, b_tile, split_k, N, st,
        )
    return out.view(*orig_shape[:-1], N)


@_e8_table16_fused2_gemm_op.register_fake
def _e8_table16_fused2_gemm_fake(
    x, w_packed, scales_idx4, alpha_row, n0,
    t0_a, t1_a, t2_a, t3_a, t0_b, t1_b, t2_b, t3_b,
    apply_rht128=True, rht_signs=None, w2a8_min_b=17, use_w2a8=False,
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_table16_fused2_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    alpha_row: torch.Tensor,
    n0: int,
    t_words_a: Sequence[int],
    t_words_b: Sequence[int],
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_table16_fused2_gemm(
        x, w_packed, scales_idx4, alpha_row, int(n0),
        int(t_words_a[0]), int(t_words_a[1]), int(t_words_a[2]), int(t_words_a[3]),
        int(t_words_b[0]), int(t_words_b[1]), int(t_words_b[2]), int(t_words_b[3]),
        apply_rht128, rht_signs, int(w2a8_min_b), bool(use_w2a8),
    )


@torch.library.custom_op("subfp4::trellis_l14_gemm", mutates_args=())
def _trellis_l14_gemm_op(
    x: torch.Tensor,
    w_trellis: torch.Tensor,
    alpha_row: torch.Tensor,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    rt = SubFP4MixedRuntime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    if B == 0:
        return out.view(*orig_shape[:-1], N)
    st = torch.cuda.current_stream().cuda_stream
    rs_ptr, _rs_keep = _rht_ptr(apply_rht128, rht_signs, x.device)

    if B < w2a8_min_b:
        x_rot = _rht128_bf16_if_needed(rt, x2d, apply_rht128, rs_ptr, st)
        xf16 = rt.ensure_f16_scratch("x_f16", B, K)
        tok_sc = rt.ensure_f32_scratch("tok_scales", max(16, B))
        rt.lib.subfp4_trellis_l14_prepare_f16(x_rot.data_ptr(), xf16.data_ptr(), tok_sc.data_ptr(), B, K, st)

        gemv_sk = _choose_gemv_sk(rt, N, K)
        if gemv_sk > 1:
            strips = N // 16
            rt.ensure_sk_scratch(strips * gemv_sk * 16 * 4, strips)
        rt.lib.subfp4_trellis_l14_gemv(
            w_trellis.data_ptr(), alpha_row.data_ptr(),
            xf16.data_ptr(), tok_sc.data_ptr(), out.data_ptr(),
            rt.sk_partials.data_ptr() if gemv_sk > 1 else 0,
            rt.tile_counters.data_ptr() if gemv_sk > 1 else 0,
            B, N, K, gemv_sk, st,
        )
        return out.view(*orig_shape[:-1], N)

    if not (use_w2a8 and rt.supports_w2a8):
        n_chunk = _tiled_w2a16_chunk_rows(N, K)
        dq_buf = rt.ensure_bf16_scratch("w_dequant_bf16", n_chunk * K)

        def _mm_fn(x_rot: torch.Tensor, y_slice: torch.Tensor) -> None:
            for n0 in range(0, N, n_chunk):
                n1 = min(N, n0 + n_chunk)
                nc = n1 - n0
                nt0, nt1 = n0 // 64, n1 // 64
                w_tile = dq_buf[: nc * K].view(nc, K)
                rt.lib.subfp4_trellis_l14_dequant_bf16(
                    w_trellis[nt0:nt1].data_ptr(), alpha_row[n0:n1].data_ptr(), w_tile.data_ptr(), nc, K, st
                )
                if n0 == 0 and n1 == N:
                    torch.mm(x_rot, w_tile.t(), out=y_slice)
                else:
                    torch.mm(x_rot, w_tile.t(), out=y_slice[:, n0:n1])

        _tiled_w2a16_mm_chunked_b(rt, x2d, apply_rht128, rs_ptr, st, N, out, _mm_fn)
        return out.view(*orig_shape[:-1], N)

    b_tile, split_k = _choose_a8_tile_and_sk(rt, B, N, K)
    xf8, xsf = rt.ensure_mxfp8_scratch(B, K)
    if split_k > 1:
        num_nt = N // 64
        num_bt = (B + b_tile - 1) // b_tile
        rt.ensure_sk_scratch(num_bt * num_nt * split_k * (b_tile // 8) * 512, num_bt * num_nt)
    rt.lib.subfp4_mixed_quant_mxfp8(x2d.data_ptr(), rs_ptr, xf8.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
    rt.lib.subfp4_trellis_l14_a8(
        w_trellis.data_ptr(), alpha_row.data_ptr(),
        xf8.data_ptr(), xsf.data_ptr(), out.data_ptr(),
        rt.sk_partials.data_ptr() if split_k > 1 else 0,
        rt.tile_counters.data_ptr() if split_k > 1 else 0,
        B, N, K, b_tile, split_k, st,
    )
    return out.view(*orig_shape[:-1], N)


@_trellis_l14_gemm_op.register_fake
def _trellis_l14_gemm_fake(x, w_trellis, alpha_row, apply_rht128=True, rht_signs=None, w2a8_min_b=17, use_w2a8=False):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def trellis_l14_gemm(
    x: torch.Tensor,
    w_trellis: torch.Tensor,
    alpha_row: torch.Tensor,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    return torch.ops.subfp4.trellis_l14_gemm(x, w_trellis, alpha_row, apply_rht128, rht_signs, int(w2a8_min_b), bool(use_w2a8))


@torch.library.custom_op("subfp4::e8_res24_gemm", mutates_args=())
def _e8_res24_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    res8_packed: torch.Tensor,
    alpha_row: torch.Tensor,
    beta_row: torch.Tensor,
    lv0: float,
    lv1: float,
    lv2: float,
    lv3: float,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    rt = SubFP4MixedRuntime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    if B == 0:
        return out.view(*orig_shape[:-1], N)
    st = torch.cuda.current_stream().cuda_stream
    rs_ptr, _rs_keep = _rht_ptr(apply_rht128, rht_signs, x.device)

    if B < w2a8_min_b:
        xf16 = rt.ensure_f16_scratch("x_f16", B, K)
        gemv_sk = _choose_gemv_sk(rt, N, K)
        if gemv_sk > 1:
            strips = N // 16
            rt.ensure_sk_scratch(strips * gemv_sk * 16 * 4, strips)
        rt.lib.subfp4_mixed_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        rt.lib.subfp4_e8_res24_gemv(
            w_packed.data_ptr(), scales_idx4.data_ptr(), res8_packed.data_ptr(),
            alpha_row.data_ptr(), beta_row.data_ptr(),
            float(lv0), float(lv1), float(lv2), float(lv3),
            xf16.data_ptr(), out.data_ptr(),
            rt.sk_partials.data_ptr() if gemv_sk > 1 else 0,
            rt.tile_counters.data_ptr() if gemv_sk > 1 else 0,
            B, N, K, gemv_sk, N, st,
        )
        return out.view(*orig_shape[:-1], N)

    if not (use_w2a8 and rt.supports_w2a8):
        n_chunk = _tiled_w2a16_chunk_rows(N, K)
        dq_buf = rt.ensure_bf16_scratch("w_dequant_bf16", n_chunk * K)

        def _mm_fn(x_rot: torch.Tensor, y_slice: torch.Tensor) -> None:
            for n0 in range(0, N, n_chunk):
                n1 = min(N, n0 + n_chunk)
                nc = n1 - n0
                nt0, nt1 = n0 // 64, n1 // 64
                w_tile = dq_buf[: nc * K].view(nc, K)
                rt.lib.subfp4_e8_res24_dequant_bf16(
                    w_packed[nt0:nt1].data_ptr(), scales_idx4[nt0:nt1].data_ptr(), res8_packed[nt0:nt1].data_ptr(),
                    alpha_row[n0:n1].data_ptr(), beta_row[n0:n1].data_ptr(),
                    float(lv0), float(lv1), float(lv2), float(lv3),
                    w_tile.data_ptr(), nc, K, st,
                )
                if n0 == 0 and n1 == N:
                    torch.mm(x_rot, w_tile.t(), out=y_slice)
                else:
                    torch.mm(x_rot, w_tile.t(), out=y_slice[:, n0:n1])

        _tiled_w2a16_mm_chunked_b(rt, x2d, apply_rht128, rs_ptr, st, N, out, _mm_fn)
        return out.view(*orig_shape[:-1], N)

    b_tile, split_k = _choose_a8_tile_and_sk(rt, B, N, K)
    xf8, xsf = rt.ensure_mxfp8_scratch(B, K)
    if split_k > 1:
        num_nt = N // 64
        num_bt = (B + b_tile - 1) // b_tile
        rt.ensure_sk_scratch(num_bt * num_nt * split_k * (b_tile // 8) * 512, num_bt * num_nt)
    rt.lib.subfp4_mixed_quant_mxfp8(x2d.data_ptr(), rs_ptr, xf8.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
    rt.lib.subfp4_e8_res24_a8(
        w_packed.data_ptr(), scales_idx4.data_ptr(), res8_packed.data_ptr(),
        alpha_row.data_ptr(), beta_row.data_ptr(),
        float(lv0), float(lv1), float(lv2), float(lv3),
        xf8.data_ptr(), xsf.data_ptr(), out.data_ptr(),
        rt.sk_partials.data_ptr() if split_k > 1 else 0,
        rt.tile_counters.data_ptr() if split_k > 1 else 0,
        B, N, K, b_tile, split_k, N, st,
    )
    return out.view(*orig_shape[:-1], N)


@_e8_res24_gemm_op.register_fake
def _e8_res24_gemm_fake(
    x, w_packed, scales_idx4, res8_packed, alpha_row, beta_row,
    lv0, lv1, lv2, lv3, apply_rht128=True, rht_signs=None, w2a8_min_b=17, use_w2a8=False,
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_res24_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales_idx4: torch.Tensor,
    res8_packed: torch.Tensor,
    alpha_row: torch.Tensor,
    beta_row: torch.Tensor,
    levels: Sequence[float] = DEFAULT_SCALE4_LEVELS,
    apply_rht128: bool = True,
    rht_signs: Optional[torch.Tensor] = None,
    w2a8_min_b: int = 17,
    use_w2a8: bool = False,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_res24_gemm(
        x, w_packed, scales_idx4, res8_packed, alpha_row, beta_row,
        float(levels[0]), float(levels[1]), float(levels[2]), float(levels[3]),
        apply_rht128, rht_signs, int(w2a8_min_b), bool(use_w2a8),
    )


@torch.library.custom_op("subfp4::e8_hot_nvfp4_r64_lm_head", mutates_args=())
def _e8_hot_nvfp4_r64_lm_head_op(
    x: torch.Tensor,
    hot_row_ids: torch.Tensor,
    cold_row_ids: torch.Tensor,
    hot_q_packed: torch.Tensor,
    hot_scales: torch.Tensor,
    hot_alpha: torch.Tensor,
    cold_codes: torch.Tensor,
    cold_scales: torch.Tensor,
    cold_alpha: torch.Tensor,
    cold_rht_signs: torch.Tensor,
    lr_A: Optional[torch.Tensor] = None,
    lr_B: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Zero-BF16-materialization fused LM-head GEMV (`B <= 16`) & row-chunked GEMM (`B > 16`) for
    `e8_hot_nvfp4_r64` (cold E8-16b GS=16 + hot NVFP4 GS=16 + rank-64 `A @ (B @ x)` residual).
    """
    rt = SubFP4MixedRuntime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    n_hot = int(hot_row_ids.shape[0])
    n_cold = int(cold_row_ids.shape[0])
    V = n_hot + n_cold
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, V), dtype=torch.bfloat16, device=x.device)
    if B == 0:
        return out.view(*orig_shape[:-1], V)
    st = torch.cuda.current_stream().cuda_stream
    rs_ptr, _rs_keep = _rht_ptr(True, cold_rht_signs, x.device)

    if B <= 16:
        x_f16 = rt.ensure_f16_scratch("head_x_f16", B, K)
        x_rot_f16 = rt.ensure_f16_scratch("head_x_rot_f16", B, K)
        rt.lib.subfp4_mixed_prepare_f16(x2d.data_ptr(), 0, x_f16.data_ptr(), B, K, 0, st)
        rt.lib.subfp4_mixed_prepare_f16(x2d.data_ptr(), rs_ptr, x_rot_f16.data_ptr(), B, K, 1, st)
        rt.lib.subfp4_e8_gs16_scattered_gemv(
            cold_codes.data_ptr(), cold_scales.data_ptr(), cold_alpha.data_ptr(),
            cold_row_ids.data_ptr(), x_rot_f16.data_ptr(), out.data_ptr(),
            B, n_cold, K, V, st,
        )
        rt.lib.subfp4_nvfp4_scattered_gemv(
            hot_q_packed.data_ptr(), hot_scales.data_ptr(), hot_alpha.data_ptr(),
            hot_row_ids.data_ptr(), x_f16.data_ptr(), out.data_ptr(),
            B, n_hot, K, V, st,
        )
    else:
        x_rot_bf16 = rt.ensure_bf16_scratch("head_x_rot_bf16", B * K)[: B * K].view(B, K)
        rt.lib.subfp4_mixed_rht128_bf16(x2d.data_ptr(), rs_ptr, x_rot_bf16.data_ptr(), B, K, st)
        chunk_rows = 2048
        w_buf = rt.ensure_bf16_scratch("head_w_chunk", chunk_rows * K)
        y_buf = rt.ensure_bf16_scratch("head_y_chunk", B * chunk_rows)

        for r0 in range(0, n_cold, chunk_rows):
            nc = min(chunk_rows, n_cold - r0)
            w_tile = w_buf[: nc * K].view(nc, K)
            y_tile = y_buf[: B * nc].view(B, nc)
            rt.lib.subfp4_e8_gs16_dequant_rows_bf16(
                cold_codes.data_ptr(), cold_scales.data_ptr(), cold_alpha.data_ptr(),
                w_tile.data_ptr(), r0, nc, K, st,
            )
            torch.mm(x_rot_bf16, w_tile.t(), out=y_tile)
            rt.lib.subfp4_scatter_cols_bf16(
                y_tile.data_ptr(), cold_row_ids[r0 : r0 + nc].data_ptr(), out.data_ptr(),
                B, nc, V, st,
            )

        for r0 in range(0, n_hot, chunk_rows):
            nh = min(chunk_rows, n_hot - r0)
            w_tile = w_buf[: nh * K].view(nh, K)
            y_tile = y_buf[: B * nh].view(B, nh)
            rt.lib.subfp4_nvfp4_dequant_rows_bf16(
                hot_q_packed.data_ptr(), hot_scales.data_ptr(), hot_alpha.data_ptr(),
                w_tile.data_ptr(), r0, nh, K, st,
            )
            torch.mm(x2d, w_tile.t(), out=y_tile)
            rt.lib.subfp4_scatter_cols_bf16(
                y_tile.data_ptr(), hot_row_ids[r0 : r0 + nh].data_ptr(), out.data_ptr(),
                B, nh, V, st,
            )

    if lr_A is not None and lr_B is not None:
        bx = F.linear(x2d, lr_B)
        out.add_(F.linear(bx, lr_A))

    return out.view(*orig_shape[:-1], V)


@_e8_hot_nvfp4_r64_lm_head_op.register_fake
def _e8_hot_nvfp4_r64_lm_head_fake(
    x, hot_row_ids, cold_row_ids,
    hot_q_packed, hot_scales, hot_alpha,
    cold_codes, cold_scales, cold_alpha, cold_rht_signs,
    lr_A=None, lr_B=None,
):
    V = int(hot_row_ids.shape[0]) + int(cold_row_ids.shape[0])
    return torch.empty((*x.shape[:-1], V), dtype=torch.bfloat16, device=x.device)


def e8_hot_nvfp4_r64_lm_head(
    x: torch.Tensor,
    hot_row_ids: torch.Tensor,
    cold_row_ids: torch.Tensor,
    hot_q_packed: torch.Tensor,
    hot_scales: torch.Tensor,
    hot_alpha: torch.Tensor,
    cold_codes: torch.Tensor,
    cold_scales: torch.Tensor,
    cold_alpha: torch.Tensor,
    cold_rht_signs: torch.Tensor,
    lr_A: Optional[torch.Tensor] = None,
    lr_B: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_hot_nvfp4_r64_lm_head(
        x, hot_row_ids, cold_row_ids,
        hot_q_packed, hot_scales, hot_alpha,
        cold_codes, cold_scales, cold_alpha, cold_rht_signs,
        lr_A, lr_B,
    )
