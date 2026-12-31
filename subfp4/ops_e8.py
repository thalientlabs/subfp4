"""
SubFP4 v0.4.0 — Unified Dual-Arch `E8-SubFP4` (`2.00–2.50 bpw`) Dense + Fused MoE Engine
=========================================================================================
Production Python API, packers, CUDA-Graph-safe custom ops (`torch.ops.subfp4.e8_gemm`,
`torch.ops.subfp4.e8_moe_gemm`), `GROUPED_CONTIGUOUS` (`KO` + `E2E`) MoE runtime, online
fused `RHT_128`, and `SubFP4E8Linear` nn.Module targeting BOTH:
  - Consumer Blackwell (`sm_120a`, RTX 5090):
      * Unified `[N/64, K/128, 4, 32]` / `[E, N/64, K/128, 4, 32]` `uint4` weight storage
        (ZERO weight duplication) supporting `GS=128 UE4M3` (`2.0625 bpw`), `GS=128 FP16`
        (`2.125 bpw`), and `GS=16 UE4M3` (`2.500 bpw`).
      * Direct-indexed `B<=4` GEMV + Native `NVFP4` `m16n8k64` Dense & Persistent Stream-K MoE.
  - Datacenter Blackwell (`sm_103a`, NVIDIA B300):
      * Unified `[N/128, K/128, 2, 128]` / `[E, N/128, K/128, 2, 128]` `uint4` weight storage.
      * `8 CTAs/SM` direct-on-`W_tc` interactive GEMV (`B<=4`, `e1` multi-expert shared `sx` + `e2`),
        `4 CTAs/SM` `1SM` `tcgen05` (`N_T=8..64/128`), and `2SM SM103_MXF4_ULTRA` (`K=96`,
        `U_WARPS=8` = 256 unpack threads/CTA, `N_T=64/128/256`, `cute::elect_one_sync()`).

Zero host syncs, zero per-expert launch loops, 100% CUDA-Graph safe, 0 PTXAS spills.
"""
from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib.util
import os
import stat
import subprocess
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

import torch
import torch.nn as nn

from .e8_codebook import quantize_e8_e2m1

CSRC_DIR = Path(__file__).resolve().parent / "csrc"
_NVCC_VER_CACHE: Optional[str] = None


def _get_nvcc_version_tag() -> str:
    global _NVCC_VER_CACHE
    if _NVCC_VER_CACHE is None:
        try:
            p = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=10)
            _NVCC_VER_CACHE = (p.stdout or p.stderr or "").strip()
        except Exception:
            _NVCC_VER_CACHE = "nvcc-unknown"
    return _NVCC_VER_CACHE


def get_private_so_cache_dir() -> Path:
    """
    Return the user-private `.so` JIT cache directory (`~/.cache/subfp4/so_cache`, mode `0o700`).
    Honors `SUBFP4_CACHE_DIR` or `XDG_CACHE_HOME` if explicitly set.
    """
    explicit = os.environ.get("SUBFP4_CACHE_DIR", "").strip()
    if explicit:
        cache_dir = Path(explicit).expanduser()
    else:
        xdg = os.environ.get("XDG_CACHE_HOME", "").strip()
        base = Path(xdg).expanduser() if xdg else (Path.home() / ".cache")
        cache_dir = base / "subfp4" / "so_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            st = cache_dir.stat()
            if st.st_uid == os.getuid() and (stat.S_IMODE(st.st_mode) & 0o077) != 0:
                os.chmod(cache_dir, 0o700)
        except OSError:
            pass
    return cache_dir


def _compute_so_build_key(
    source_paths: Sequence[Path],
    arch: str,
    compile_flags: Sequence[str],
) -> str:
    """Exact SHA-256 identity over `(source_sha256, arch, cuda_ver, torch_ver, compile_flags)`."""
    src_h = hashlib.sha256()
    for sp in source_paths:
        src_h.update(sp.name.encode("utf-8"))
        src_h.update(b"\0")
        src_h.update(sp.read_bytes())
        src_h.update(b"\0")
    source_sha256 = src_h.hexdigest()

    key_h = hashlib.sha256()
    payload = "\n".join([
        f"source_sha256={source_sha256}",
        f"arch={arch}",
        f"torch_cuda={torch.version.cuda}",
        f"nvcc={_get_nvcc_version_tag()}",
        f"torch_ver={torch.__version__}",
        f"flags={' '.join(compile_flags)}",
    ])
    key_h.update(payload.encode("utf-8"))
    return key_h.hexdigest()[:20]


def _find_cutlass_include() -> str:
    cands: List[Path] = []
    env_cutlass = os.environ.get("CUTLASS_PATH", "").strip()
    if env_cutlass:
        ep = Path(env_cutlass).expanduser()
        cands.extend([ep, ep / "include"])
    cands.extend([
        Path("/opt/pytorch/fuser/third_party/cutlass/include"),
        Path("/opt/pytorch/ao/third_party/cutlass/include"),
        Path("/usr/local/include/cutlass"),
        Path("/usr/local/include"),
    ])
    for pkg_name, subpaths in (
        ("flashinfer", ("data/cutlass/include", "include")),
        ("nvidia.cutlass", ("include", "source/include")),
        ("cutlass", ("include", "source/include")),
        ("cutlass_library", ("source/include", "include")),
    ):
        try:
            spec = importlib.util.find_spec(pkg_name)
        except Exception:
            spec = None
        if spec is None:
            continue
        roots: List[Path] = []
        if spec.submodule_search_locations:
            roots.extend(Path(loc) for loc in spec.submodule_search_locations)
        elif spec.origin:
            roots.append(Path(spec.origin).parent)
        for root in roots:
            for sub in subpaths:
                cands.append(root / sub)

    for cand in cands:
        if (cand / "cute/arch/mma_sm100_umma.hpp").is_file():
            return str(cand)
    raise FileNotFoundError(
        "CUTLASS/CuTe headers (`cute/arch/mma_sm100_umma.hpp`) not found for SM103/SM100 JIT compilation. "
        "Clone NVIDIA CUTLASS and set `CUTLASS_PATH=/path/to/cutlass/include` (containing `cute/arch/mma_sm100_umma.hpp`)."
    )


def _detect_sm_arch(
    device: Optional[int] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    """Detect Blackwell `a`-suffix compile target (`100a`/`103a`/`120a`/`121a`, incl. DGX Spark GB10)."""
    if capability is not None:
        major, minor = int(capability[0]), int(capability[1])
    else:
        dev = torch.cuda.current_device() if device is None else int(device)
        major, minor = torch.cuda.get_device_capability(dev)
    if major >= 12:
        return f"{major}{minor}a"
    if major == 10:
        return f"{major}{minor}a"
    raise RuntimeError(
        f"SubFP4 E8 Blackwell Tensor Core kernels require Blackwell (sm_100a / sm_103a / sm_120a / sm_121a), "
        f"got sm_{major}{minor}"
    )


def _detect_e8_arch(
    device: Optional[int] = None,
    *,
    capability: Optional[Tuple[int, int]] = None,
) -> str:
    return _detect_sm_arch(device, capability=capability)


@contextlib.contextmanager
def _so_compile_lock(so_path: Path) -> Iterator[None]:
    """Serialize concurrent multi-rank (`TP>=2`) `.so` JIT builds on POSIX via `flock`."""
    if fcntl is None:
        yield
        return
    lock_path = so_path.with_suffix(".lock")
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _stage_precompiled_so(dst_so: Path) -> Optional[Path]:
    """
    Reuse an EXACT-KEY precompiled `.so` ONLY from explicitly opted-in directories
    (`SUBFP4_SO_CACHE_DIR` or `SUBFP4_PRECOMPILED_DIRS`). Never uses wildcard globs and never
    implicitly reads `/cache/subfp4_v040_e8/so_cache`.
    """
    search_dirs: List[Path] = []
    for env_name in ("SUBFP4_SO_CACHE_DIR", "SUBFP4_PRECOMPILED_DIRS"):
        val = os.environ.get(env_name, "").strip()
        if not val:
            continue
        for d in val.split(os.pathsep):
            if d.strip():
                search_dirs.append(Path(d.strip()).expanduser())

    for sdir in search_dirs:
        if not sdir.is_dir():
            continue
        exact = sdir / dst_so.name
        if not exact.is_file():
            continue
        if exact.parent.resolve() == dst_so.parent.resolve():
            return exact
        tmp_so = dst_so.parent / f".tmp_{os.getpid()}_{dst_so.name}"
        with open(exact, "rb") as fs, open(tmp_so, "wb") as fd:
            while True:
                buf = fs.read(16 * 1024 * 1024)
                if not buf:
                    break
                fd.write(buf)
        if os.name == "posix":
            try:
                os.chmod(tmp_so, 0o700)
            except OSError:
                pass
        os.replace(tmp_so, dst_so)
        return dst_so
    return None


def _compile_e2e_ops_cached(arch: str) -> ctypes.CDLL:
    """Compile or load cached `subfp4_e2e_ops.cu` directly into user-private cache."""
    cu_path = CSRC_DIR / "subfp4_e2e_ops.cu"
    extra_flags = ["-lcublasLt"]
    build_key = _compute_so_build_key([cu_path], arch, extra_flags)
    cache_dir = get_private_so_cache_dir()
    so_path = cache_dir / f"lib{cu_path.stem}_{arch}_{build_key}.so"
    if not so_path.exists():
        with _so_compile_lock(so_path):
            if not so_path.exists():
                reused = _stage_precompiled_so(so_path)
                if reused is not None:
                    return ctypes.CDLL(str(reused))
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
                    *extra_flags,
                    "-o",
                    str(tmp_so),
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


def _compile_e8_cu_cached(cu_name: str, arch: str, verbose_ptxas: bool = False) -> Tuple[ctypes.CDLL, str]:
    cu_path = CSRC_DIR / cu_name
    cuh_path = CSRC_DIR / "e8_lut_const.cuh"
    is_sm120 = arch.startswith("12")
    if is_sm120:
        extra_flags = ["-DSUBFP4_ARCH_SM120", f"-I{CSRC_DIR}"]
    else:
        cutlass_inc = _find_cutlass_include()
        extra_flags = [
            "-DSUBFP4_ARCH_SM103",
            "--use_fast_math",
            f"-I{CSRC_DIR}",
            f"-I{cutlass_inc}",
            "-lcuda",
        ]
    if verbose_ptxas:
        extra_flags = [*extra_flags, "-Xptxas=-v"]

    build_key = _compute_so_build_key([cu_path, cuh_path], arch, extra_flags)
    cache_dir = get_private_so_cache_dir()
    stem = cu_path.stem
    so_path = cache_dir / f"lib{stem}_{arch}_{build_key}.so"
    ptxas_log = cache_dir / f"lib{stem}_{arch}_{build_key}.ptxas.txt"

    log_txt = ""
    if not so_path.exists():
        with _so_compile_lock(so_path):
            if not so_path.exists():
                if not verbose_ptxas:
                    reused = _stage_precompiled_so(so_path)
                    if reused is not None:
                        return ctypes.CDLL(str(reused)), ""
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
                    *extra_flags,
                    "-o",
                    str(tmp_so),
                ]
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
                log_txt = (p.stderr or "") + (p.stdout or "")
                if p.returncode != 0:
                    raise RuntimeError(f"nvcc failed for {cu_name} (sm_{arch}):\n{log_txt[-4000:]}")
                if os.name == "posix":
                    try:
                        os.chmod(tmp_so, 0o700)
                    except OSError:
                        pass
                os.replace(tmp_so, so_path)
                if verbose_ptxas:
                    ptxas_log.write_text(log_txt, encoding="utf-8")
            elif ptxas_log.exists():
                log_txt = ptxas_log.read_text(encoding="utf-8")
    elif ptxas_log.exists():
        log_txt = ptxas_log.read_text(encoding="utf-8")
    return ctypes.CDLL(str(so_path)), log_txt


def _as_u16_cuda(codes: torch.Tensor) -> torch.Tensor:
    if codes.dtype == torch.uint16:
        return codes.to(device="cuda").contiguous()
    if codes.dtype == torch.int16:
        return codes.to(device="cuda").contiguous().view(torch.uint16)
    return codes.to(device="cuda", dtype=torch.int32).bitwise_and(0xFFFF).to(torch.uint16).contiguous()


def _float_scales_to_ue4m3_u8(scales: torch.Tensor, alpha_row: torch.Tensor) -> torch.Tensor:
    ratio = (scales.float() / alpha_row.float().unsqueeze(-1).clamp(min=1e-12)).clamp(0.0, 448.0)
    return (ratio.to(torch.float8_e4m3fn).view(torch.uint8) & 0x7F).contiguous()


def _max_grouped_tiles(M: int, E: int, mt: int) -> int:
    """Exact Z3 Theorem T9/E8_T6 tight upper bound: A_max + floor((M - A_max) / mt)."""
    if M <= 0:
        return 1
    a_max = min(M, E)
    return a_max + (M - a_max) // mt


def select_e8_tile_sm120(M: int, E: int, N: int, mt_override: int = 0) -> int:
    if mt_override in (8, 16, 32, 64):
        if mt_override >= 32 and (N % 128 != 0):
            return 16
        return mt_override
    if N % 128 != 0:
        return 16
    active_est = max(1, min(M, E))
    avg = (M + active_est - 1) // active_est
    if avg <= 6:
        return 8
    if avg <= 14:
        return 16
    if avg <= 40:
        return 32
    return 64


def select_e8_tile_sm103(
    M: int, E: int, N: int, nt_override: int = 0, use_2sm_override: int = -1
) -> Tuple[int, bool]:
    can_2sm = (N % 256 == 0)
    if nt_override in (8, 16, 32, 64, 128, 256):
        nt = nt_override
        if use_2sm_override == 1 and can_2sm and nt >= 64:
            return nt, True
        if use_2sm_override == 0 and nt <= 64:
            return nt, False
        return nt, (can_2sm and nt >= 128)
    active_est = max(1, min(M, E))
    avg = (M + active_est - 1) // active_est
    if avg <= 6:
        return 8, False
    if avg <= 14:
        return 16, False
    if avg <= 32:
        return 32, False
    if avg <= 96 or (not can_2sm):
        return 64, False
    if avg >= 192:
        return 256, True
    return 128, True


def _default_ctas_sm120(num_sms: int, m_t: int) -> int:
    return num_sms * (4 if m_t <= 32 else 2)


def _default_ctas_1sm_sm103(num_sms: int, n_t: int) -> int:
    return num_sms * (4 if n_t <= 32 else 2)


# =============================================================================
# Dense Runtime (`subfp4_e8_dense.cu`)
# =============================================================================
class SubFP4E8Runtime:
    """Per-device CUDA runtime for SubFP4 v0.4.0 Dual-Arch `E8-SubFP4` Dense kernels."""

    _inst: Optional["SubFP4E8Runtime"] = None
    _insts: Dict[int, "SubFP4E8Runtime"] = {}

    @classmethod
    def get(cls, verbose_ptxas: bool = False) -> "SubFP4E8Runtime":
        dev = torch.cuda.current_device()
        inst = cls._insts.get(dev)
        if inst is None:
            inst = cls(verbose_ptxas=verbose_ptxas, device=dev)
            cls._insts[dev] = inst
            cls._inst = inst
        elif verbose_ptxas and not inst.ptxas_log:
            inst = cls(verbose_ptxas=True, device=dev)
            cls._insts[dev] = inst
            cls._inst = inst
        return inst

    def __init__(self, verbose_ptxas: bool = False, device: Optional[int] = None) -> None:
        self.device_idx = torch.cuda.current_device() if device is None else int(device)
        self.device = torch.device("cuda", self.device_idx)
        self.arch = _detect_e8_arch(self.device_idx)
        self.is_sm120 = self.arch.startswith("12")
        self.is_sm103 = self.arch.startswith("103")
        self.num_sms = int(torch.cuda.get_device_properties(self.device_idx).multi_processor_count)
        self.num_clusters = self.num_sms // 2

        self.lib, self.ptxas_log = _compile_e8_cu_cached("subfp4_e8_dense.cu", self.arch, verbose_ptxas=verbose_ptxas)
        self._bind()

        # Lazily-grown CUDA-Graph-safe scratch buffers on this device (avoids pre-allocating unused W2A4 buffers)
        self._bufs: Dict[str, torch.Tensor] = {}
        self.sk_partials = torch.empty(1, dtype=torch.float32, device=self.device)
        self.tile_counters = torch.zeros(max(65536, 16 * self.num_sms), dtype=torch.int32, device=self.device)

    def _bind(self) -> None:
        L = self.lib
        L.e8_rht128_bf16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.e8_prepare_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if self.is_sm120:
            L.e8_pack_dense_sm120.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            L.e8_quant_nvfp4_sm120.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            L.e8_dense_sm120_gemv.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            L.e8_dense_sm120_a4.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            L.e8_dequant_sm120_to_bf16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        else:
            L.e8_pack_dense_sm103.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
            L.e8_quant_nvfp4_swiz_sm103.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
            L.e8_dense_sm103_gemv.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            L.e8_dense_sm103_1sm_a4.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            L.e8_dense_sm103_2sm_ultra.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            L.e8_dequant_sm103_to_bf16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 3 + [ctypes.c_void_p]

    def ensure_f16_scratch(self, B: int, K: int) -> None:
        need_f16 = max(16, B) * K
        cf = self._bufs.get("x_f16")
        if cf is None or cf.numel() < need_f16:
            self._bufs["x_f16"] = torch.empty(need_f16, dtype=torch.float16, device=self.device)

    def ensure_fp4_scratch(self, B: int, K: int, tile_b: int = 8) -> None:
        need_fp4 = max(16, B) * (K // 2)
        cx = self._bufs.get("x_fp4")
        if cx is None or cx.numel() < need_fp4:
            self._bufs["x_fp4"] = torch.empty(need_fp4, dtype=torch.uint8, device=self.device)

        if self.is_sm120:
            need_sf = max(16, B) * (K // 16)
            cs = self._bufs.get("x_sf")
            if cs is None or cs.numel() < need_sf:
                self._bufs["x_sf"] = torch.empty(need_sf, dtype=torch.uint8, device=self.device)
        else:
            num_bt = (max(16, B) + tile_b - 1) // tile_b
            if tile_b == 128 and (num_bt & 1):
                num_bt += 1
            need_sfb = max(64, num_bt) * max(1, K // 256) * 512
            cs = self._bufs.get("sfb_swiz")
            if cs is None or cs.numel() < need_sfb:
                self._bufs["sfb_swiz"] = torch.empty(need_sfb, dtype=torch.int32, device=self.device)

    def ensure_act_scratch(self, B: int, K: int, tile_b: int = 8) -> None:
        self.ensure_f16_scratch(B, K)
        self.ensure_fp4_scratch(B, K, tile_b=tile_b)

    def ensure_sk_scratch(self, partials_elems: int, counters_elems: int) -> None:
        if self.sk_partials.numel() < partials_elems:
            self.sk_partials = torch.empty(partials_elems, dtype=torch.float32, device=self.device)
        if self.tile_counters.numel() < counters_elems:
            self.tile_counters = torch.zeros(counters_elems, dtype=torch.int32, device=self.device)

    def ensure_dequant_scratch(self, min_elems: int) -> torch.Tensor:
        buf = self._bufs.get("dequant_bf16")
        if buf is None or buf.numel() < min_elems:
            self._bufs["dequant_bf16"] = torch.empty(min_elems, dtype=torch.bfloat16, device=self.device)
        return self._bufs["dequant_bf16"]


# =============================================================================
# Fused MoE Runtime (`subfp4_e8_moe.cu`)
# =============================================================================
class SubFP4E8MoERuntime:
    """Per-device CUDA runtime for SubFP4 v0.4.0 Single-Launch Fused `E8-SubFP4` MoE kernels."""

    _inst: Optional["SubFP4E8MoERuntime"] = None
    _insts: Dict[int, "SubFP4E8MoERuntime"] = {}

    @classmethod
    def get(cls, verbose_ptxas: bool = False) -> "SubFP4E8MoERuntime":
        dev = torch.cuda.current_device()
        inst = cls._insts.get(dev)
        if inst is None:
            inst = cls(verbose_ptxas=verbose_ptxas, device=dev)
            cls._insts[dev] = inst
            cls._inst = inst
        elif verbose_ptxas and not inst.ptxas_log:
            inst = cls(verbose_ptxas=True, device=dev)
            cls._insts[dev] = inst
            cls._inst = inst
        return inst

    def __init__(self, verbose_ptxas: bool = False, device: Optional[int] = None) -> None:
        self.device_idx = torch.cuda.current_device() if device is None else int(device)
        self.device = torch.device("cuda", self.device_idx)
        self.arch = _detect_e8_arch(self.device_idx)
        self.is_sm120 = self.arch.startswith("12")
        self.is_sm103 = self.arch.startswith("103")
        self.num_sms = int(torch.cuda.get_device_properties(self.device_idx).multi_processor_count)
        self.num_clusters = self.num_sms // 2

        self.lib, self.ptxas_log = _compile_e8_cu_cached("subfp4_e8_moe.cu", self.arch, verbose_ptxas=verbose_ptxas)
        self.e2e_ops = _compile_e2e_ops_cached(self.arch)
        self._bind()

        # Lazily-grown CUDA-Graph-safe scratch buffers on this device (right-sized per active mode)
        self._bufs: Dict[str, torch.Tensor] = {}
        self._default_sk_elems = max(
            16 * 1024 * 1024,
            (4 * self.num_sms * 128 * 128) if self.is_sm120 else (4 * self.num_clusters * 256 * 128),
        )
        self.sk_partials = torch.empty(1, dtype=torch.float32, device=self.device)
        self.tile_counters = torch.zeros(max(65536, 16 * self.num_sms), dtype=torch.int32, device=self.device)
        self.ensure_tile_scratch(1024)
        self.ensure_moe_align_scratch(4096)

    def _bind(self) -> None:
        L = self.lib
        O = self.e2e_ops
        O.moe_align_block_size.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        O.moe_weighted_reduce_bf16.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.e8_moe_build_grouped_tiles.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 2 + [ctypes.c_void_p]
        L.e8_moe_prepare_f16.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        if self.is_sm120:
            L.e8_pack_moe_sm120.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            L.e8_moe_quant_nvfp4_sm120.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            L.e8_moe_gather_quant_nvfp4_sm120.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
            L.e8_moe_sm120_gemv.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            L.e8_moe_streamk_sm120_a4.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
            L.e8_moe_dequant_sm120_to_bf16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        else:
            L.e8_pack_moe_sm103.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            L.e8_moe_sm103_gemv_e1.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
            L.e8_moe_sm103_gemv_e2.argtypes = [ctypes.c_void_p] * 11 + [ctypes.c_int] * 7 + [ctypes.c_void_p]
            L.e8_moe_quant_nvfp4_grouped_swiz_sm103.argtypes = [ctypes.c_void_p] * 8 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
            L.e8_moe_streamk_1sm_a4_sm103.argtypes = (
                [ctypes.c_void_p] * 6 + [ctypes.c_int] + [ctypes.c_void_p] * 9 + [ctypes.c_int] * 8 + [ctypes.c_void_p]
            )
            L.e8_moe_streamk_2sm_ultra_sm103.argtypes = (
                [ctypes.c_void_p] * 6 + [ctypes.c_int] + [ctypes.c_void_p] * 9 + [ctypes.c_int] * 9 + [ctypes.c_void_p]
            )
            L.e8_moe_dequant_sm103_to_bf16.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4 + [ctypes.c_void_p]

    def ensure_tile_scratch(self, max_tiles: int) -> None:
        cur = self._bufs.get("tile_expert")
        if cur is None or cur.numel() < max_tiles:
            cap = max(max_tiles, 1024)
            self._bufs["tile_expert"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            self._bufs["tile_row_start"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            self._bufs["tile_row_count"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            self._bufs["num_active_tiles"] = torch.zeros(1, dtype=torch.int32, device=self.device)

    def ensure_moe_align_scratch(self, max_slots: int) -> None:
        cur = self._bufs.get("moe_sorted_ids")
        if cur is None or cur.numel() < max_slots:
            cap = max(max_slots, 4096)
            self._bufs["moe_sorted_ids"] = torch.empty(cap, dtype=torch.int32, device=self.device)
            self._bufs["moe_block_experts"] = torch.empty(max(cap // 4, 1024), dtype=torch.int32, device=self.device)
            self._bufs["moe_num_blocks"] = torch.zeros(1, dtype=torch.int32, device=self.device)

    def ensure_tile_counters(self, need: int) -> None:
        if self.tile_counters.numel() < need:
            self.tile_counters = torch.zeros(need, dtype=torch.int32, device=self.device)

    def ensure_sk_scratch(self, partials_elems: Optional[int] = None) -> None:
        need = self._default_sk_elems if partials_elems is None else max(int(partials_elems), self._default_sk_elems)
        if self.sk_partials.numel() < need:
            self.sk_partials = torch.empty(need, dtype=torch.float32, device=self.device)

    def ensure_f16_scratch(self, max_rows: int, max_k: int) -> None:
        need_f16 = max(64, max_rows) * max_k
        cf = self._bufs.get("x_f16")
        if cf is None or cf.numel() < need_f16:
            self._bufs["x_f16"] = torch.empty(need_f16, dtype=torch.float16, device=self.device)

    def ensure_fp4_scratch(self, max_rows: int, max_k: int, max_tiles: int, sfb_blks: int = 2) -> None:
        need_fp4 = max_rows * (max_k // 2)
        cur = self._bufs.get("x_fp4")
        if cur is None or cur.numel() < need_fp4:
            self._bufs["x_fp4"] = torch.empty(need_fp4, dtype=torch.uint8, device=self.device)
            self._bufs["x_sf"] = torch.empty(max_rows * (max_k // 16), dtype=torch.uint8, device=self.device)

        if not self.is_sm120:
            need_sfb = max_tiles * max(1, max_k // 256) * sfb_blks * 512
            cs = self._bufs.get("sfb_swiz")
            if cs is None or cs.numel() < need_sfb:
                self._bufs["sfb_swiz"] = torch.empty(need_sfb, dtype=torch.int32, device=self.device)

    def ensure_act_scratch(self, max_rows: int, max_k: int, max_tiles: int, sfb_blks: int = 2) -> None:
        self.ensure_f16_scratch(max_rows, max_k)
        self.ensure_fp4_scratch(max_rows, max_k, max_tiles, sfb_blks=sfb_blks)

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
        self.lib.e8_moe_build_grouped_tiles(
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
        apply_rht128: bool = False,
        rht_signs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pre-quantize contiguous `x_bf16 [M, K]` (with optional fused `RHT_128`) for `KO` grouped execution."""
        M, K = int(x_bf16.shape[0]), int(x_bf16.shape[1])
        M_T = int(plan["M_T"])
        max_tiles = int(plan["max_tiles"])
        rs_ptr = rht_signs.contiguous().data_ptr() if (apply_rht128 and rht_signs is not None) else 0
        st = torch.cuda.current_stream().cuda_stream
        if self.is_sm120:
            x_fp4 = torch.empty((M, K // 2), dtype=torch.uint8, device=x_bf16.device)
            x_sf = torch.empty((M, K // 16), dtype=torch.uint8, device=x_bf16.device)
            self.lib.e8_moe_quant_nvfp4_sm120(
                x_bf16.data_ptr(), rs_ptr, x_fp4.data_ptr(), x_sf.data_ptr(),
                M, K, 1 if apply_rht128 else 0, st,
            )
            return x_fp4, x_sf

        sfb_blks = 2 if M_T == 256 else 1
        x_fp4 = torch.empty((M, K // 2), dtype=torch.uint8, device=x_bf16.device)
        sfb = torch.empty((max_tiles, K // 256, sfb_blks, 4, 128), dtype=torch.int32, device=x_bf16.device)
        self.lib.e8_moe_quant_nvfp4_grouped_swiz_sm103(
            x_bf16.data_ptr(),
            rs_ptr,
            plan["tile_row_start"].data_ptr(),
            plan["tile_row_count"].data_ptr(),
            plan["num_active_tiles"].data_ptr(),
            0,
            x_fp4.data_ptr(),
            sfb.data_ptr(),
            max_tiles, M_T, 0, 1 if apply_rht128 else 0, 1, K, st,
        )
        return x_fp4, sfb


# =============================================================================
# Additive Native `W2A8` (`kind::mxf8f6f4`) Runtime (`subfp4_e8_w2a8.cu`, `sm_120a`)
# =============================================================================
class SubFP4E8W2A8Runtime:
    """
    Per-device CUDA runtime for zero-spill native Blackwell `W2A8` (`kind::mxf8f6f4`:
    `E2M1 × E4M3`, `UE8M0` per-32 activation scale, exact `UE4M3` `GS=128` & `GS=16`
    weight scale) Dense + Persistent Stream-K MoE kernels (`subfp4_e8_w2a8.cu`, `sm_120a`).
    Gracefully marks `supported=False` on non-`sm_120a` GPUs (e.g. `sm_103a` B300) so
    `e8_gemm_w2a8` / `e8_moe_gemm_w2a8` transparently fall back to exact `W2A16`.
    """

    _inst: Optional["SubFP4E8W2A8Runtime"] = None
    _insts: Dict[int, "SubFP4E8W2A8Runtime"] = {}

    @classmethod
    def get(cls, verbose_ptxas: bool = False) -> "SubFP4E8W2A8Runtime":
        dev = torch.cuda.current_device()
        inst = cls._insts.get(dev)
        if inst is None:
            inst = cls(verbose_ptxas=verbose_ptxas, device=dev)
            cls._insts[dev] = inst
            cls._inst = inst
        elif verbose_ptxas and inst.supported and not inst.ptxas_log:
            inst = cls(verbose_ptxas=True, device=dev)
            cls._insts[dev] = inst
            cls._inst = inst
        return inst

    def __init__(self, verbose_ptxas: bool = False, device: Optional[int] = None) -> None:
        self.device_idx = torch.cuda.current_device() if device is None else int(device)
        self.device = torch.device("cuda", self.device_idx)
        self.arch = _detect_e8_arch(self.device_idx)
        self.is_sm120 = self.arch.startswith("12")
        self.supported = self.is_sm120
        self.num_sms = int(torch.cuda.get_device_properties(self.device_idx).multi_processor_count)
        self._bufs: Dict[str, torch.Tensor] = {}
        self.lib: Optional[ctypes.CDLL] = None
        self.ptxas_log: str = ""

        if self.supported:
            self.lib, self.ptxas_log = _compile_e8_cu_cached(
                "subfp4_e8_w2a8.cu", self.arch, verbose_ptxas=verbose_ptxas
            )
            self._bind()

    def _bind(self) -> None:
        assert self.lib is not None
        L = self.lib
        L.e8_quant_mxfp8_sm120.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        L.e8_moe_gather_quant_mxfp8_sm120.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        L.e8_dense_sm120_a8.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        L.e8_moe_streamk_sm120_a8.argtypes = [ctypes.c_void_p] * 15 + [ctypes.c_int] * 8 + [ctypes.c_void_p]

    def ensure_dense_scratch(self, B: int, K: int) -> None:
        if not self.supported:
            return
        need_fp8 = max(16, B) * K
        cx = self._bufs.get("dense_x_fp8")
        if cx is None or cx.numel() < need_fp8:
            self._bufs["dense_x_fp8"] = torch.empty(need_fp8, dtype=torch.uint8, device=self.device)
        need_sf = max(16, B) * max(1, K // 128)
        cs = self._bufs.get("dense_x_sf")
        if cs is None or cs.numel() < need_sf:
            self._bufs["dense_x_sf"] = torch.empty(need_sf, dtype=torch.int32, device=self.device)

    def ensure_moe_scratch(self, max_slots: int, max_k: int) -> None:
        if not self.supported:
            return
        need_fp8 = max(64, max_slots) * max_k
        cx = self._bufs.get("moe_x_fp8")
        if cx is None or cx.numel() < need_fp8:
            self._bufs["moe_x_fp8"] = torch.empty(need_fp8, dtype=torch.uint8, device=self.device)
        need_sf = max(64, max_slots) * max(1, max_k // 128)
        cs = self._bufs.get("moe_x_sf")
        if cs is None or cs.numel() < need_sf:
            self._bufs["moe_x_sf"] = torch.empty(need_sf, dtype=torch.int32, device=self.device)


# =============================================================================
# Public API — Standalone Fast `RHT_128`, Dense Pack/GEMM/Dequant
# =============================================================================
def rht128_forward(x: torch.Tensor, rht_signs: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Fast zero-SMEM GPU normalized Sylvester `H_128` Walsh-Hadamard transform (`BF16 -> BF16`)."""
    rt = SubFP4E8Runtime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    assert K % 128 == 0, f"rht128_forward requires K % 128 == 0, got K={K}"
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    M = int(x2d.shape[0])
    out = torch.empty_like(x2d)
    rs_ptr = 0
    if rht_signs is not None:
        rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
        assert rs_f.numel() == K, f"rht_signs must have K={K} elements, got {rs_f.numel()}"
        rs_ptr = rs_f.data_ptr()
    st = torch.cuda.current_stream().cuda_stream
    rt.lib.e8_rht128_bf16(x2d.data_ptr(), rs_ptr, out.data_ptr(), M, K, st)
    return out.view(orig_shape)


def _pack_s128_ue_sm120(scales_ue: torch.Tensor) -> torch.Tensor:
    """Bit-identical `sm_120a` `S_gs128_ue` layout from canonical `[..., N, num_g]` uint8 UE4M3 scales."""
    s = (scales_ue.to(device="cuda", dtype=torch.uint8).contiguous() & 0x7F)
    lead = s.shape[:-2]
    N, num_g = int(s.shape[-2]), int(s.shape[-1])
    assert N % 64 == 0, f"sm_120a S128_ue requires N % 64 == 0, got N={N}"
    v = s.view(*lead, N // 64, 4, 2, 8, num_g)
    lead_idx = tuple(range(len(lead)))
    k = len(lead)
    return v.permute(*lead_idx, k, k + 4, k + 1, k + 3, k + 2).contiguous().view(torch.uint16)


def _pack_s128_ue_sm103(scales_ue: torch.Tensor) -> torch.Tensor:
    """Bit-identical `sm_103a` `S_gs128_ue_tc` layout from canonical `[..., N, num_g]` uint8 UE4M3 scales."""
    s = (scales_ue.to(device="cuda", dtype=torch.uint8).contiguous() & 0x7F)
    lead = s.shape[:-2]
    N, num_g = int(s.shape[-2]), int(s.shape[-1])
    assert N % 128 == 0, f"sm_103a S128_ue requires N % 128 == 0, got N={N}"
    v = s.view(*lead, N // 128, 4, 32, num_g)
    lead_idx = tuple(range(len(lead)))
    k = len(lead)
    return v.permute(*lead_idx, k, k + 3, k + 2, k + 1).reshape(*lead, N // 128, num_g, 128).contiguous()


def _pack_s128_f16_sm120(scales_f16: torch.Tensor) -> torch.Tensor:
    s = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
    lead = s.shape[:-2]
    N, num_g = int(s.shape[-2]), int(s.shape[-1])
    v = s.view(*lead, N // 64, 4, 2, 8, num_g)
    lead_idx = tuple(range(len(lead)))
    k = len(lead)
    return v.permute(*lead_idx, k, k + 4, k + 1, k + 3, k + 2).contiguous()


def _pack_s128_f16_sm103(scales_f16: torch.Tensor) -> torch.Tensor:
    s = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
    lead = s.shape[:-2]
    N, num_g = int(s.shape[-2]), int(s.shape[-1])
    v = s.view(*lead, N // 128, 128, num_g)
    lead_idx = tuple(range(len(lead)))
    k = len(lead)
    return v.permute(*lead_idx, k, k + 2, k + 1).contiguous()


def pack_e8(
    codes_u16: torch.Tensor,
    scales_f16: Optional[torch.Tensor] = None,
    group_size: int = 128,
    include_fp16: bool = True,
    scales_ue4m3: Optional[torch.Tensor] = None,
    alpha_row: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Pack `[N, K/8]` `uint16` E8 codes + scales (`scales_f16` OR direct zero-roundtrip
    `scales_ue4m3` + `alpha_row`) into a single unified zero-duplication Blackwell buffer:
      - `sm_120a`: `[N/64, K/128, 4, 32]` `uint4` (`2.0625 bpw` GS=128 UE4M3 / `2.500 bpw` GS=16 UE4M3).
      - `sm_103a`: `[N/128, K/128, 2, 128]` `uint4` serving GEMV, `1SM`, `2SM ULTRA`, and dequant!
    """
    rt = SubFP4E8Runtime.get()
    assert codes_u16.ndim == 2, f"Expected [N, K/8], got {tuple(codes_u16.shape)}"
    assert group_size in (16, 128), f"group_size must be 16 or 128, got {group_size}"
    N = int(codes_u16.shape[0])
    K = int(codes_u16.shape[1]) * 8
    assert K % 128 == 0, f"K must be divisible by 128, got K={K}"

    codes_c = _as_u16_cuda(codes_u16)
    st = torch.cuda.current_stream().cuda_stream
    num_g = K // 128
    direct_ue = scales_ue4m3 is not None

    if direct_ue:
        assert alpha_row is not None, "pack_e8 with scales_ue4m3 requires alpha_row [N]"
        assert tuple(scales_ue4m3.shape) == (N, K // group_size), (
            f"scales_ue4m3 must be {(N, K // group_size)}, got {tuple(scales_ue4m3.shape)}"
        )
        assert tuple(alpha_row.shape) == (N,), f"alpha_row must be {(N,)}, got {tuple(alpha_row.shape)}"
        alpha_c = alpha_row.to(device="cuda", dtype=torch.float32).contiguous()
        s_ue_c = (scales_ue4m3.to(device="cuda", dtype=torch.uint8).contiguous() & 0x7F)
        s128_in = None
        s16_in = s_ue_c if group_size == 16 else None
    else:
        assert scales_f16 is not None, "pack_e8 requires either scales_f16 or (scales_ue4m3, alpha_row)"
        assert tuple(scales_f16.shape) == (N, K // group_size), (
            f"scales_f16 must be {(N, K // group_size)}, got {tuple(scales_f16.shape)}"
        )
        scales_c = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
        alpha_c = (scales_c.float().amax(dim=1) / 256.0).clamp(min=1e-7).contiguous()
        s_ue_c = None
        if group_size == 128:
            s128_in = scales_c
            s16_in = None
        else:
            s128_in = None
            s16_in = _float_scales_to_ue4m3_u8(scales_c, alpha_c)

    if rt.is_sm120:
        assert N % 64 == 0, f"sm_120a E8 requires N % 64 == 0, got N={N}"
        W_a4 = torch.empty((N // 64, num_g, 4, 32, 4), dtype=torch.int32, device="cuda")
        S128_ue_kern = (
            torch.empty((N // 64, num_g, 4, 8), dtype=torch.uint16, device="cuda")
            if (group_size == 128 and not direct_ue)
            else None
        )
        S128_f16_kern = (
            torch.empty((N // 64, num_g, 4, 8, 2), dtype=torch.float16, device="cuda")
            if (group_size == 128 and include_fp16 and not direct_ue)
            else None
        )
        S16_ue = torch.empty((N // 64, num_g, 4, 16, 2), dtype=torch.int32, device="cuda") if group_size == 16 else None
        rt.lib.e8_pack_dense_sm120(
            codes_c.data_ptr(),
            s128_in.data_ptr() if s128_in is not None else 0,
            s16_in.data_ptr() if s16_in is not None else 0,
            alpha_c.data_ptr(),
            W_a4.data_ptr(),
            S128_ue_kern.data_ptr() if S128_ue_kern is not None else 0,
            S128_f16_kern.data_ptr() if S128_f16_kern is not None else 0,
            S16_ue.data_ptr() if S16_ue is not None else 0,
            N, K, st,
        )
        if direct_ue and group_size == 128:
            assert s_ue_c is not None
            S128_ue = _pack_s128_ue_sm120(s_ue_c)
            S128_f16 = (
                _pack_s128_f16_sm120(
                    (s_ue_c.view(torch.float8_e4m3fn).float() * alpha_c.unsqueeze(-1)).to(torch.float16)
                )
                if include_fp16
                else None
            )
        else:
            S128_ue = S128_ue_kern
            S128_f16 = S128_f16_kern
        out_d: Dict[str, torch.Tensor] = {
            "weight": W_a4,
            "scales": S128_ue if group_size == 128 else S16_ue,
            "alpha_row": alpha_c,
            "group_size": torch.tensor([group_size], dtype=torch.int64),
            "shape": torch.tensor([N, K], dtype=torch.int64),
        }
        if S128_f16 is not None:
            out_d["scales_f16"] = S128_f16
        return out_d

    assert N % 128 == 0, f"sm_103a E8 requires N % 128 == 0, got N={N}"
    W_tc = torch.empty((N // 128, num_g, 2, 128, 4), dtype=torch.int32, device="cuda")
    S128_ue_kern = (
        torch.empty((N // 128, num_g, 128), dtype=torch.uint8, device="cuda")
        if (group_size == 128 and not direct_ue)
        else None
    )
    S128_f16_kern = (
        torch.empty((N // 128, num_g, 128), dtype=torch.float16, device="cuda")
        if (group_size == 128 and include_fp16 and not direct_ue)
        else None
    )
    S16_ue = torch.empty((N // 128, num_g, 2, 128), dtype=torch.int32, device="cuda") if group_size == 16 else None
    rt.lib.e8_pack_dense_sm103(
        codes_c.data_ptr(),
        s128_in.data_ptr() if s128_in is not None else 0,
        s16_in.data_ptr() if s16_in is not None else 0,
        alpha_c.data_ptr(),
        W_tc.data_ptr(),
        S128_ue_kern.data_ptr() if S128_ue_kern is not None else 0,
        S128_f16_kern.data_ptr() if S128_f16_kern is not None else 0,
        S16_ue.data_ptr() if S16_ue is not None else 0,
        N, K, st,
    )
    if direct_ue and group_size == 128:
        assert s_ue_c is not None
        S128_ue = _pack_s128_ue_sm103(s_ue_c)
        S128_f16 = (
            _pack_s128_f16_sm103(
                (s_ue_c.view(torch.float8_e4m3fn).float() * alpha_c.unsqueeze(-1)).to(torch.float16)
            )
            if include_fp16
            else None
        )
    else:
        S128_ue = S128_ue_kern
        S128_f16 = S128_f16_kern
    out_d = {
        "weight": W_tc,
        "scales": S128_ue if group_size == 128 else S16_ue,
        "alpha_row": alpha_c,
        "group_size": torch.tensor([group_size], dtype=torch.int64),
        "shape": torch.tensor([N, K], dtype=torch.int64),
    }
    if S128_f16 is not None:
        out_d["scales_f16"] = S128_f16
    return out_d


def e8_dequant(
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    use_fp16_scales: bool = False,
) -> torch.Tensor:
    """Dequantize packed `E8-SubFP4` dense weights directly from unified Blackwell layout -> `[N, K]` BF16."""
    rt = SubFP4E8Runtime.get()
    N = int(alpha_row.shape[0])
    num_g = int(w_packed.shape[1])
    K = num_g * 128
    out = torch.empty((N, K), dtype=torch.bfloat16, device=w_packed.device)
    st = torch.cuda.current_stream().cuda_stream
    if group_size == 16:
        scale_mode = 2
        s128_f16_p, s128_ue_p, s16_ue_p = 0, 0, scales.data_ptr()
    elif use_fp16_scales and scales_f16 is not None:
        scale_mode = 0
        s128_f16_p, s128_ue_p, s16_ue_p = scales_f16.data_ptr(), 0, 0
    else:
        scale_mode = 1
        s128_f16_p, s128_ue_p, s16_ue_p = 0, scales.data_ptr(), 0

    if rt.is_sm120:
        rt.lib.e8_dequant_sm120_to_bf16(
            w_packed.data_ptr(), s128_f16_p, s128_ue_p, s16_ue_p, alpha_row.data_ptr(), out.data_ptr(), N, K, scale_mode, st
        )
    else:
        rt.lib.e8_dequant_sm103_to_bf16(
            w_packed.data_ptr(), s128_f16_p, s128_ue_p, s16_ue_p, alpha_row.data_ptr(), out.data_ptr(), N, K, scale_mode, st
        )
    return out


@torch.library.custom_op("subfp4::e8_gemm", mutates_args=())
def _e8_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    """
    Auto-Dispatched Dual-Arch `E8-SubFP4` Dense GEMM (`sm_120a` RTX 5090 & `sm_103a` B300):
      - Supports `GS=128 UE4M3` (`2.0625 bpw`), `GS=128 FP16` (`2.125 bpw` GEMV), and `GS=16 UE4M3` (`2.500 bpw`).
      - Supports fused zero-SMEM online `RHT_128` (`apply_rht128=True`) inside quant & GEMV prologues.
      - 100% CUDA-Graph safe, zero host syncs, zero weight duplication.
    """
    rt = SubFP4E8Runtime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    is_gs16 = (group_size == 16)

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    if rt.is_sm120:
        if B <= 4 and bt == 0:
            rt.ensure_f16_scratch(B, K)
            xf16 = rt._bufs["x_f16"]
            rt.lib.e8_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
            if is_gs16:
                scale_mode = 2
                s128f_p, s128u_p, s16u_p = 0, 0, scales.data_ptr()
            elif scales_f16 is not None:
                scale_mode = 0
                s128f_p, s128u_p, s16u_p = scales_f16.data_ptr(), 0, 0
            else:
                scale_mode = 1
                s128f_p, s128u_p, s16u_p = 0, scales.data_ptr(), 0
            rt.lib.e8_dense_sm120_gemv(
                w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                xf16.data_ptr(), out.data_ptr(), B, N, K, scale_mode, st,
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
        rt.ensure_fp4_scratch(B, K)
        if split_k > 1:
            nb = b_tile // 8
            rt.ensure_sk_scratch(num_bt * num_nt * split_k * nb * 512, num_bt * num_nt)
        xf4, xsf = rt._bufs["x_fp4"], rt._bufs["x_sf"]
        rt.lib.e8_quant_nvfp4_sm120(
            x2d.data_ptr(), rs_ptr, xf4.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st
        )
        rt.lib.e8_dense_sm120_a4(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            xf4.data_ptr(), xsf.data_ptr(), out.data_ptr(),
            rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            B, N, K, b_tile, split_k, 1 if is_gs16 else 0, st,
        )
        return out.view(*orig_shape[:-1], N)

    # sm_103a (NVIDIA B300)
    if (B <= 4 and bt == 0) or (K % 256 != 0):
        rt.ensure_f16_scratch(B, K)
        rt.ensure_sk_scratch((N // 128) * 8 * 4 * 128, max(65536, N // 128))
        xf16 = rt._bufs["x_f16"]
        rt.lib.e8_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        if is_gs16:
            scale_mode = 2
            s128f_p, s128u_p, s16u_p = 0, 0, scales.data_ptr()
        elif scales_f16 is not None:
            scale_mode = 0
            s128f_p, s128u_p, s16u_p = scales_f16.data_ptr(), 0, 0
        else:
            scale_mode = 1
            s128f_p, s128u_p, s16u_p = 0, scales.data_ptr(), 0
        if B <= 4:
            rt.lib.e8_dense_sm103_gemv(
                w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                xf16.data_ptr(), out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, scale_mode, sk, st,
            )
            return out.view(*orig_shape[:-1], N)
        # Fallback for K % 256 != 0 and B > 4: loop in chunks of 4 via GEMV
        for b0 in range(0, B, 4):
            b_sub = min(4, B - b0)
            rt.lib.e8_dense_sm103_gemv(
                w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                xf16[b0 * K :].data_ptr(), out[b0:].data_ptr(),
                rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                b_sub, N, K, scale_mode, sk, st,
            )
        return out.view(*orig_shape[:-1], N)

    # 2SM SM103_MXF4_ULTRA (`K=96`, `U_WARPS=8` = 256 unpack threads/CTA) for high-batch (`B >= 128`)!
    use_2sm = (
        (N % 256 == 0)
        and (sk == 0)
        and ((bt in (128, 256)) or (bt == 0 and B >= 128))
    )
    if use_2sm:
        n_tile = bt if bt in (128, 256) else (256 if B >= 512 else 128)
        rt.ensure_act_scratch(B, K, tile_b=128)
        xf4, sfb = rt._bufs["x_fp4"], rt._bufs["sfb_swiz"]
        rt.lib.e8_quant_nvfp4_swiz_sm103(
            x2d.data_ptr(), rs_ptr, xf4.data_ptr(), sfb.data_ptr(),
            B, K, 128, 1 if apply_rht128 else 0, st,
        )
        rt.lib.e8_dense_sm103_2sm_ultra(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            xf4.data_ptr(), sfb.data_ptr(), out.data_ptr(),
            B, N, K, n_tile, 1 if is_gs16 else 0, rt.num_clusters, st,
        )
        return out.view(*orig_shape[:-1], N)

    # 1SM `4 CTAs/SM` `tcgen05` (`N_T = 8, 16, 32, 64, 128`)
    n_tile = bt if bt in (8, 16, 32, 64, 128) else (
        8 if B <= 8 else (16 if B <= 16 else (32 if B <= 32 else (64 if B <= 64 else 128)))
    )
    num_nt = N // 128
    num_bt = (B + n_tile - 1) // n_tile
    num_k256 = K // 256
    if sk > 0:
        split_k = min(sk, num_k256)
    else:
        base_ctas = num_nt * num_bt
        target = rt.num_sms * (4 if n_tile <= 32 else 2)
        split_k = max(1, min(min(8, max(1, num_k256 // 2)), (target + base_ctas - 1) // max(1, base_ctas)))
        if base_ctas >= target:
            split_k = 1
    rt.ensure_act_scratch(B, K, tile_b=n_tile)
    if split_k > 1:
        rt.ensure_sk_scratch(num_bt * num_nt * split_k * n_tile * 128, num_bt * num_nt)
    xf4, sfb = rt._bufs["x_fp4"], rt._bufs["sfb_swiz"]
    rt.lib.e8_quant_nvfp4_swiz_sm103(
        x2d.data_ptr(), rs_ptr, xf4.data_ptr(), sfb.data_ptr(),
        B, K, n_tile, 1 if apply_rht128 else 0, st,
    )
    rt.lib.e8_dense_sm103_1sm_a4(
        w_packed.data_ptr(),
        0 if is_gs16 else scales.data_ptr(),
        scales.data_ptr() if is_gs16 else 0,
        alpha_row.data_ptr(),
        xf4.data_ptr(), sfb.data_ptr(), out.data_ptr(),
        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
        B, N, K, n_tile, split_k, 1 if is_gs16 else 0, st,
    )
    return out.view(*orig_shape[:-1], N)


@_e8_gemm_op.register_fake
def _e8_gemm_fake(
    x, w_packed, scales, alpha_row, group_size=128, scales_f16=None,
    apply_rht128=False, rht_signs=None, bt=0, sk=0,
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_gemm(
        x, w_packed, scales, alpha_row, group_size, scales_f16, apply_rht128, rht_signs, bt, sk
    )


@torch.library.custom_op("subfp4::e8_gemm_w2a16", mutates_args=())
def _e8_gemm_w2a16_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Exact `W2A16` Dual-Arch `E8-SubFP4` Dense GEMM (zero-spill `E8_GEMV` for `B <= 4` +
    N-tiled `<= 64 MiB` `e8_dequant -> BF16 Tensor Core matmul` for `B > 4` / long-context prefill).
    Eliminates `W2A4` activation-quantization error on long trajectories while remaining 100% CUDA-Graph safe.
    """
    rt = SubFP4E8Runtime.get()
    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    st = torch.cuda.current_stream().cuda_stream
    is_gs16 = (group_size == 16)

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    if is_gs16:
        scale_mode = 2
    elif scales_f16 is not None:
        scale_mode = 0
    else:
        scale_mode = 1

    # Small-batch interactive decode (`B <= 4`): zero-spill native `E8_GEMV` (`W2A16`!)
    if B <= 4:
        out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        rt.ensure_f16_scratch(B, K)
        xf16 = rt._bufs["x_f16"]
        rt.lib.e8_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        s128f_p = scales_f16.data_ptr() if scale_mode == 0 and scales_f16 is not None else 0
        s128u_p = scales.data_ptr() if scale_mode == 1 else 0
        s16u_p = scales.data_ptr() if scale_mode == 2 else 0
        if rt.is_sm120:
            rt.lib.e8_dense_sm120_gemv(
                w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                xf16.data_ptr(), out.data_ptr(), B, N, K, scale_mode, st,
            )
        else:
            rt.ensure_sk_scratch((N // 128) * 8 * 4 * 128, max(65536, N // 128))
            rt.lib.e8_dense_sm103_gemv(
                w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                xf16.data_ptr(), out.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
                B, N, K, scale_mode, 0, st,
            )
        return out.view(*orig_shape[:-1], N)

    # Exact tiled `W2A16` for `B > 4` (prefill & higher batches):
    # 1. Online `RHT_128` once over `[B, K]` (reusing pre-warmed `x_f16` scratch when it fits -> 0 extra VRAM)
    if apply_rht128:
        xf16_buf = rt._bufs.get("x_f16")
        if xf16_buf is not None and xf16_buf.numel() >= B * K:
            x_rot = xf16_buf[: B * K].view(torch.bfloat16).view(B, K)
        else:
            x_rot = torch.empty((B, K), dtype=torch.bfloat16, device=x.device)
        rt.lib.e8_rht128_bf16(x2d.data_ptr(), rs_ptr, x_rot.data_ptr(), B, K, st)
    else:
        x_rot = x2d

    # 2. Zero-copy N-tiled dequant (`<= 64 MiB` BF16 workspace) -> cuBLAS BF16 Tensor Core matmul
    n_unit = 64 if rt.is_sm120 else 128
    max_chunk_elems = 32 * 1024 * 1024  # 64 MiB BF16
    n_chunk = min(N, max(n_unit, ((max_chunk_elems // K) // n_unit) * n_unit))
    dq_buf = rt.ensure_dequant_scratch(n_chunk * K)
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)

    dequant_fn = rt.lib.e8_dequant_sm120_to_bf16 if rt.is_sm120 else rt.lib.e8_dequant_sm103_to_bf16
    for n0 in range(0, N, n_chunk):
        n1 = min(N, n0 + n_chunk)
        nc = n1 - n0
        nt0 = n0 // n_unit
        nt1 = n1 // n_unit
        w_sl = w_packed[nt0:nt1]
        s_sl = scales[nt0:nt1]
        a_sl = alpha_row[n0:n1]
        s128f_p = scales_f16[nt0:nt1].data_ptr() if (scale_mode == 0 and scales_f16 is not None) else 0
        s128u_p = s_sl.data_ptr() if scale_mode == 1 else 0
        s16u_p = s_sl.data_ptr() if scale_mode == 2 else 0
        w_tile = dq_buf[: nc * K].view(nc, K)
        dequant_fn(
            w_sl.data_ptr(), s128f_p, s128u_p, s16u_p, a_sl.data_ptr(), w_tile.data_ptr(), nc, K, scale_mode, st
        )
        if n0 == 0 and n1 == N:
            torch.mm(x_rot, w_tile.t(), out=out)
        else:
            torch.mm(x_rot, w_tile.t(), out=out[:, n0:n1])

    return out.view(*orig_shape[:-1], N)


@_e8_gemm_w2a16_op.register_fake
def _e8_gemm_w2a16_fake(
    x, w_packed, scales, alpha_row, group_size=128, scales_f16=None,
    apply_rht128=False, rht_signs=None,
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_gemm_w2a16(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_gemm_w2a16(
        x, w_packed, scales, alpha_row, group_size, scales_f16, apply_rht128, rht_signs
    )


@torch.library.custom_op("subfp4::e8_gemm_w2a8", mutates_args=())
def _e8_gemm_w2a8_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    """
    Zero-Spill Native Blackwell `W2A8` (`kind::mxf8f6f4`: `E2M1 × E4M3`, `UE8M0` per-32
    activation scale, exact `UE4M3` `GS=128`/`GS=16` weight scale) Dense GEMM (`sm_120a`):
      - `B <= 4` (`bt == 0`): exact `W2A16` zero-spill `e8_dense_sm120_gemv`.
      - `B > 4` (or `bt > 0`): fused FP32 `RHT_128 -> MXFP8` + native `kind::mxf8f6f4`
        `m16n8k32` Tensor Core GEMM (`K_STAGE=128`, any `K % 128 == 0`, 0 spills).
      - Non-`sm_120a` GPUs (e.g. `sm_103a` B300): safely delegates to exact `e8_gemm_w2a16`.
    """
    rt = SubFP4E8Runtime.get()
    if not rt.is_sm120:
        return e8_gemm_w2a16(
            x, w_packed, scales, alpha_row, group_size, scales_f16, apply_rht128, rht_signs
        )

    orig_shape = x.shape
    K = int(orig_shape[-1])
    N = int(alpha_row.shape[0])
    x2d = x.reshape(-1, K).to(dtype=torch.bfloat16).contiguous()
    B = int(x2d.shape[0])
    out = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    is_gs16 = (group_size == 16)

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    if (B <= 4 and bt == 0) or bt < 0:
        rt.ensure_f16_scratch(B, K)
        xf16 = rt._bufs["x_f16"]
        rt.lib.e8_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B, K, 1 if apply_rht128 else 0, st)
        if is_gs16:
            scale_mode = 2
            s128f_p, s128u_p, s16u_p = 0, 0, scales.data_ptr()
        elif scales_f16 is not None:
            scale_mode = 0
            s128f_p, s128u_p, s16u_p = scales_f16.data_ptr(), 0, 0
        else:
            scale_mode = 1
            s128f_p, s128u_p, s16u_p = 0, scales.data_ptr(), 0
        rt.lib.e8_dense_sm120_gemv(
            w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
            xf16.data_ptr(), out.data_ptr(), B, N, K, scale_mode, st,
        )
        return out.view(*orig_shape[:-1], N)

    w2a8 = SubFP4E8W2A8Runtime.get()
    assert w2a8.lib is not None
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
    w2a8.ensure_dense_scratch(B, K)
    if split_k > 1:
        nb = b_tile // 8
        rt.ensure_sk_scratch(num_bt * num_nt * split_k * nb * 512, num_bt * num_nt)
    xf8, xsf = w2a8._bufs["dense_x_fp8"], w2a8._bufs["dense_x_sf"]
    w2a8.lib.e8_quant_mxfp8_sm120(
        x2d.data_ptr(), rs_ptr, xf8.data_ptr(), xsf.data_ptr(), B, K, 1 if apply_rht128 else 0, st
    )
    w2a8.lib.e8_dense_sm120_a8(
        w_packed.data_ptr(),
        0 if is_gs16 else scales.data_ptr(),
        scales.data_ptr() if is_gs16 else 0,
        alpha_row.data_ptr(),
        xf8.data_ptr(), xsf.data_ptr(), out.data_ptr(),
        rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
        B, N, K, b_tile, split_k, 1 if is_gs16 else 0, st,
    )
    return out.view(*orig_shape[:-1], N)


@_e8_gemm_w2a8_op.register_fake
def _e8_gemm_w2a8_fake(
    x, w_packed, scales, alpha_row, group_size=128, scales_f16=None,
    apply_rht128=False, rht_signs=None, bt=0, sk=0,
):
    return torch.empty((*x.shape[:-1], alpha_row.shape[0]), dtype=torch.bfloat16, device=x.device)


def e8_gemm_w2a8(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_gemm_w2a8(
        x, w_packed, scales, alpha_row, group_size, scales_f16, apply_rht128, rht_signs, bt, sk
    )


# =============================================================================
# Public API — Single-Launch Fused `E8-SubFP4` MoE Pack / GEMM / Grouped / Dequant
# =============================================================================
def pack_e8_moe(
    codes_u16: torch.Tensor,
    scales_f16: Optional[torch.Tensor] = None,
    group_size: int = 128,
    include_fp16: bool = True,
    scales_ue4m3: Optional[torch.Tensor] = None,
    alpha_row: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Pack `[E, N, K/8]` `uint16` E8 expert codes + scales (`scales_f16` OR direct zero-roundtrip
    `scales_ue4m3` + `alpha_row`) into a single unified contiguous Blackwell MoE buffer (ZERO weight duplication!).
    """
    rt = SubFP4E8MoERuntime.get()
    assert codes_u16.ndim == 3, f"Expected [E, N, K/8], got {tuple(codes_u16.shape)}"
    assert group_size in (16, 128), f"group_size must be 16 or 128, got {group_size}"
    E, N = int(codes_u16.shape[0]), int(codes_u16.shape[1])
    K = int(codes_u16.shape[2]) * 8
    assert K % 128 == 0, f"K must be divisible by 128, got K={K}"

    codes_c = _as_u16_cuda(codes_u16)
    st = torch.cuda.current_stream().cuda_stream
    num_g = K // 128
    direct_ue = scales_ue4m3 is not None

    if direct_ue:
        assert alpha_row is not None, "pack_e8_moe with scales_ue4m3 requires alpha_row [E, N]"
        assert tuple(scales_ue4m3.shape) == (E, N, K // group_size), (
            f"scales_ue4m3 must be {(E, N, K // group_size)}, got {tuple(scales_ue4m3.shape)}"
        )
        assert tuple(alpha_row.shape) == (E, N), f"alpha_row must be {(E, N)}, got {tuple(alpha_row.shape)}"
        alpha_c = alpha_row.to(device="cuda", dtype=torch.float32).contiguous()
        s_ue_c = (scales_ue4m3.to(device="cuda", dtype=torch.uint8).contiguous() & 0x7F)
        s128_in = None
        s16_in = s_ue_c if group_size == 16 else None
    else:
        assert scales_f16 is not None, "pack_e8_moe requires either scales_f16 or (scales_ue4m3, alpha_row)"
        assert tuple(scales_f16.shape) == (E, N, K // group_size), (
            f"scales_f16 must be {(E, N, K // group_size)}, got {tuple(scales_f16.shape)}"
        )
        scales_c = scales_f16.to(device="cuda", dtype=torch.float16).contiguous()
        alpha_c = (scales_c.float().amax(dim=2) / 256.0).clamp(min=1e-7).contiguous()  # [E, N]
        s_ue_c = None
        if group_size == 128:
            s128_in = scales_c
            s16_in = None
        else:
            s128_in = None
            s16_in = _float_scales_to_ue4m3_u8(scales_c, alpha_c)

    if rt.is_sm120:
        assert N % 64 == 0, f"sm_120a E8 MoE requires N % 64 == 0, got N={N}"
        W_a4 = torch.empty((E, N // 64, num_g, 4, 32, 4), dtype=torch.int32, device="cuda")
        S128_ue_kern = (
            torch.empty((E, N // 64, num_g, 4, 8), dtype=torch.uint16, device="cuda")
            if (group_size == 128 and not direct_ue)
            else None
        )
        S128_f16_kern = (
            torch.empty((E, N // 64, num_g, 4, 8, 2), dtype=torch.float16, device="cuda")
            if (group_size == 128 and include_fp16 and not direct_ue)
            else None
        )
        S16_ue = torch.empty((E, N // 64, num_g, 4, 16, 2), dtype=torch.int32, device="cuda") if group_size == 16 else None
        rt.lib.e8_pack_moe_sm120(
            codes_c.data_ptr(),
            s128_in.data_ptr() if s128_in is not None else 0,
            s16_in.data_ptr() if s16_in is not None else 0,
            alpha_c.data_ptr(),
            W_a4.data_ptr(),
            S128_ue_kern.data_ptr() if S128_ue_kern is not None else 0,
            S128_f16_kern.data_ptr() if S128_f16_kern is not None else 0,
            S16_ue.data_ptr() if S16_ue is not None else 0,
            E, N, K, st,
        )
        if direct_ue and group_size == 128:
            assert s_ue_c is not None
            S128_ue = _pack_s128_ue_sm120(s_ue_c)
            S128_f16 = (
                _pack_s128_f16_sm120(
                    (s_ue_c.view(torch.float8_e4m3fn).float() * alpha_c.unsqueeze(-1)).to(torch.float16)
                )
                if include_fp16
                else None
            )
        else:
            S128_ue = S128_ue_kern
            S128_f16 = S128_f16_kern
        out_d: Dict[str, torch.Tensor] = {
            "weight": W_a4,
            "scales": S128_ue if group_size == 128 else S16_ue,
            "alpha_row": alpha_c,
            "group_size": torch.tensor([group_size], dtype=torch.int64),
            "shape": torch.tensor([E, N, K], dtype=torch.int64),
        }
        if S128_f16 is not None:
            out_d["scales_f16"] = S128_f16
        return out_d

    assert N % 128 == 0, f"sm_103a E8 MoE requires N % 128 == 0, got N={N}"
    W_tc = torch.empty((E, N // 128, num_g, 2, 128, 4), dtype=torch.int32, device="cuda")
    S128_ue_kern = (
        torch.empty((E, N // 128, num_g, 128), dtype=torch.uint8, device="cuda")
        if (group_size == 128 and not direct_ue)
        else None
    )
    S128_f16_kern = (
        torch.empty((E, N // 128, num_g, 128), dtype=torch.float16, device="cuda")
        if (group_size == 128 and include_fp16 and not direct_ue)
        else None
    )
    S16_ue = torch.empty((E, N // 128, num_g, 2, 128), dtype=torch.int32, device="cuda") if group_size == 16 else None
    rt.lib.e8_pack_moe_sm103(
        codes_c.data_ptr(),
        s128_in.data_ptr() if s128_in is not None else 0,
        s16_in.data_ptr() if s16_in is not None else 0,
        alpha_c.data_ptr(),
        W_tc.data_ptr(),
        S128_ue_kern.data_ptr() if S128_ue_kern is not None else 0,
        S128_f16_kern.data_ptr() if S128_f16_kern is not None else 0,
        S16_ue.data_ptr() if S16_ue is not None else 0,
        E, N, K, st,
    )
    if direct_ue and group_size == 128:
        assert s_ue_c is not None
        S128_ue = _pack_s128_ue_sm103(s_ue_c)
        S128_f16 = (
            _pack_s128_f16_sm103(
                (s_ue_c.view(torch.float8_e4m3fn).float() * alpha_c.unsqueeze(-1)).to(torch.float16)
            )
            if include_fp16
            else None
        )
    else:
        S128_ue = S128_ue_kern
        S128_f16 = S128_f16_kern
    out_d = {
        "weight": W_tc,
        "scales": S128_ue if group_size == 128 else S16_ue,
        "alpha_row": alpha_c,
        "group_size": torch.tensor([group_size], dtype=torch.int64),
        "shape": torch.tensor([E, N, K], dtype=torch.int64),
    }
    if S128_f16 is not None:
        out_d["scales_f16"] = S128_f16
    return out_d


def e8_moe_dequant(
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    use_fp16_scales: bool = False,
) -> torch.Tensor:
    """Dequantize packed `E8-SubFP4` MoE expert weights directly -> `[E, N, K]` BF16."""
    rt = SubFP4E8MoERuntime.get()
    E, N = int(alpha_row.shape[0]), int(alpha_row.shape[1])
    num_g = int(w_packed.shape[2])
    K = num_g * 128
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=w_packed.device)
    st = torch.cuda.current_stream().cuda_stream
    if group_size == 16:
        scale_mode = 2
        s128_f16_p, s128_ue_p, s16_ue_p = 0, 0, scales.data_ptr()
    elif use_fp16_scales and scales_f16 is not None:
        scale_mode = 0
        s128_f16_p, s128_ue_p, s16_ue_p = scales_f16.data_ptr(), 0, 0
    else:
        scale_mode = 1
        s128_f16_p, s128_ue_p, s16_ue_p = 0, scales.data_ptr(), 0

    if rt.is_sm120:
        rt.lib.e8_moe_dequant_sm120_to_bf16(
            w_packed.data_ptr(), s128_f16_p, s128_ue_p, s16_ue_p, alpha_row.data_ptr(), out.data_ptr(), E, N, K, scale_mode, st
        )
    else:
        rt.lib.e8_moe_dequant_sm103_to_bf16(
            w_packed.data_ptr(), s128_f16_p, s128_ue_p, s16_ue_p, alpha_row.data_ptr(), out.data_ptr(), E, N, K, scale_mode, st
        )
    return out


def e8_moe_grouped_gemm_ko(
    x_fp4: torch.Tensor,
    x_sf_or_sfb: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    plan: Dict[str, Any],
    group_size: int = 128,
    routing_weights: Optional[torch.Tensor] = None,
    epilogue_relu2: bool = False,
    use_2sm: Optional[bool] = None,
    use_k96: bool = True,
    num_ctas_override: int = 0,
    enable_sk: int = 0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Kernel-Only (`KO`) Persistent Stream-K `GROUPED_CONTIGUOUS` `E8-SubFP4` MoE GEMM."""
    rt = SubFP4E8MoERuntime.get()
    M = int(plan["M"])
    M_T = int(plan["M_T"])
    N = int(alpha_row.shape[1])
    K = int(x_fp4.shape[1]) * 2
    is_gs16 = (group_size == 16)
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x_fp4.device)
    rw_ptr = routing_weights.data_ptr() if routing_weights is not None else 0
    st = torch.cuda.current_stream().cuda_stream

    if rt.is_sm120:
        rt.ensure_sk_scratch()
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_sm120(rt.num_sms, M_T)
        rt.lib.e8_moe_streamk_sm120_a4(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            x_fp4.data_ptr(), x_sf_or_sfb.data_ptr(),
            plan["tile_expert"].data_ptr(), plan["tile_row_start"].data_ptr(),
            plan["tile_row_count"].data_ptr(), plan["num_active_tiles"].data_ptr(),
            0, rw_ptr, y.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
        return y

    rt.ensure_sk_scratch()
    do_2sm = (N % 256 == 0 and M_T >= 128) if use_2sm is None else (use_2sm and (N % 256 == 0) and M_T >= 64)
    if do_2sm:
        nc = num_ctas_override if num_ctas_override > 0 else rt.num_clusters
        rt.lib.e8_moe_streamk_2sm_ultra_sm103(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            x_fp4.data_ptr(), x_sf_or_sfb.data_ptr(), M,
            plan["tile_expert"].data_ptr(), plan["tile_row_start"].data_ptr(),
            plan["tile_row_count"].data_ptr(), plan["num_active_tiles"].data_ptr(),
            0, rw_ptr, y.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 1 if use_k96 else 0, 1, 1 if epilogue_relu2 else 0, nc, enable_sk, st,
        )
    else:
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_1sm_sm103(rt.num_sms, M_T)
        rt.lib.e8_moe_streamk_1sm_a4_sm103(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            x_fp4.data_ptr(), x_sf_or_sfb.data_ptr(), M,
            plan["tile_expert"].data_ptr(), plan["tile_row_start"].data_ptr(),
            plan["tile_row_count"].data_ptr(), plan["num_active_tiles"].data_ptr(),
            0, rw_ptr, y.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
    return y


def e8_moe_grouped_gemm(
    x_bf16: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_offs: torch.Tensor,
    group_size: int = 128,
    routing_weights: Optional[torch.Tensor] = None,
    epilogue_relu2: bool = False,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    mt_override: int = 0,
    use_2sm_override: int = -1,
    use_k96: bool = True,
    num_ctas_override: int = 0,
    enable_sk: int = 0,
    out: Optional[torch.Tensor] = None,
    plan: Optional[Dict[str, Any]] = None,
) -> torch.Tensor:
    """
    End-to-End (`E2E`, BF16 -> BF16) Persistent Stream-K `GROUPED_CONTIGUOUS` `E8-SubFP4` MoE GEMM.
    Accepts unpadded contiguous `[M, K]` BF16 input + cumulative `expert_offs [E]` (zero padding copy!),
    with optional fused `RHT_128` inside the quantizer prologue (< 1-3 us!).
    """
    rt = SubFP4E8MoERuntime.get()
    x2d = x_bf16.reshape(-1, x_bf16.shape[-1]).to(dtype=torch.bfloat16).contiguous()
    M, K = int(x2d.shape[0]), int(x2d.shape[1])
    assert K % 256 == 0, f"e8_moe_grouped_gemm requires K % 256 == 0, got K={K}"
    E, N = int(alpha_row.shape[0]), int(alpha_row.shape[1])
    is_gs16 = (group_size == 16)
    st = torch.cuda.current_stream().cuda_stream
    y = out if out is not None else torch.empty((M, N), dtype=torch.bfloat16, device=x2d.device)
    rw_ptr = routing_weights.data_ptr() if routing_weights is not None else 0
    rs_ptr = rht_signs.to(device=x2d.device, dtype=torch.float32).contiguous().data_ptr() if (apply_rht128 and rht_signs is not None) else 0

    if rt.is_sm120:
        M_T = int(plan["M_T"]) if plan is not None else select_e8_tile_sm120(M, E, N, mt_override)
        max_tiles = int(plan["max_tiles"]) if plan is not None else _max_grouped_tiles(M, E, M_T)
        rt.ensure_fp4_scratch(M, K, max_tiles)
        rt.ensure_sk_scratch()
        if plan is not None:
            te, trs, trc, nat = plan["tile_expert"], plan["tile_row_start"], plan["tile_row_count"], plan["num_active_tiles"]
        else:
            rt.ensure_tile_scratch(max_tiles)
            te, trs, trc, nat = rt._bufs["tile_expert"], rt._bufs["tile_row_start"], rt._bufs["tile_row_count"], rt._bufs["num_active_tiles"]
            rt.lib.e8_moe_build_grouped_tiles(
                expert_offs.data_ptr(), te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), E, M_T, st
            )
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_sm120(rt.num_sms, M_T)
        x_fp4, x_sf = rt._bufs["x_fp4"], rt._bufs["x_sf"]
        rt.lib.e8_moe_quant_nvfp4_sm120(
            x2d.data_ptr(), rs_ptr, x_fp4.data_ptr(), x_sf.data_ptr(), M, K, 1 if apply_rht128 else 0, st
        )
        rt.lib.e8_moe_streamk_sm120_a4(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            x_fp4.data_ptr(), x_sf.data_ptr(),
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
        return y

    # sm_103a (NVIDIA B300)
    if plan is not None:
        M_T = int(plan["M_T"])
        do_2sm = (N % 256 == 0 and M_T >= 128) if use_2sm_override < 0 else (bool(use_2sm_override) and (N % 256 == 0) and M_T >= 64)
        max_tiles = int(plan["max_tiles"])
        te, trs, trc, nat = plan["tile_expert"], plan["tile_row_start"], plan["tile_row_count"], plan["num_active_tiles"]
    else:
        M_T, do_2sm = select_e8_tile_sm103(M, E, N, mt_override, use_2sm_override)
        max_tiles = _max_grouped_tiles(M, E, M_T)
        rt.ensure_tile_scratch(max_tiles)
        te, trs, trc, nat = rt._bufs["tile_expert"], rt._bufs["tile_row_start"], rt._bufs["tile_row_count"], rt._bufs["num_active_tiles"]
        rt.lib.e8_moe_build_grouped_tiles(
            expert_offs.data_ptr(), te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), E, M_T, st
        )

    sfb_blks = 2 if M_T == 256 else 1
    rt.ensure_fp4_scratch(M, K, max_tiles, sfb_blks=sfb_blks)
    rt.ensure_sk_scratch()
    x_fp4, sfb = rt._bufs["x_fp4"], rt._bufs["sfb_swiz"]
    rt.lib.e8_moe_quant_nvfp4_grouped_swiz_sm103(
        x2d.data_ptr(), rs_ptr, trs.data_ptr(), trc.data_ptr(), nat.data_ptr(), 0,
        x_fp4.data_ptr(), sfb.data_ptr(), max_tiles, M_T, 0, 1 if apply_rht128 else 0, 1, K, st,
    )
    if do_2sm:
        nc = num_ctas_override if num_ctas_override > 0 else rt.num_clusters
        rt.lib.e8_moe_streamk_2sm_ultra_sm103(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            x_fp4.data_ptr(), sfb.data_ptr(), M,
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 1 if use_k96 else 0, 1, 1 if epilogue_relu2 else 0, nc, enable_sk, st,
        )
    else:
        n_ctas = num_ctas_override if num_ctas_override > 0 else _default_ctas_1sm_sm103(rt.num_sms, M_T)
        rt.lib.e8_moe_streamk_1sm_a4_sm103(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            x_fp4.data_ptr(), sfb.data_ptr(), M,
            te.data_ptr(), trs.data_ptr(), trc.data_ptr(), nat.data_ptr(),
            0, rw_ptr, y.data_ptr(), rt.sk_partials.data_ptr(), rt.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 1, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )
    return y


@torch.library.custom_op("subfp4::e8_moe_gemm", mutates_args=())
def _e8_moe_gemm_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
    epilogue_relu2: bool = False,
) -> torch.Tensor:
    """
    Auto-Dispatched Zero-Host-Sync Single-Launch Fused `E8-SubFP4` MoE GEMM (`sm_120a` & `sm_103a`):
      - `sm_120a`: Direct `B<=4` GEMV (zero `moe_align`) + Persistent Stream-K `m16n8k64` MoE (`B>=5`).
      - `sm_103a`: Direct-indexed `8 CTAs/SM` MoE GEMV (`B<=4`, `e1` multi-expert shared `sx` + `e2`),
        and Persistent Stream-K `1SM` (`4 CTAs/SM`) / `2SM SM103_MXF4_ULTRA` (`U_WARPS=8`, `K=96`) MoE!
      - Optional fused `RHT_128` (`apply_rht128=True`) inside gather-quant & GEMV prologues (< 1-3 us).
      - 100% CUDA-Graph safe, zero host syncs, zero per-expert launch loops.
    """
    e8m = SubFP4E8MoERuntime.get()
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

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    out_exp = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    is_gs16 = (group_size == 16)
    enable_sk = 1 if sk > 0 else 0

    if e8m.is_sm120:
        if (B <= 4 and bt == 0) or (bt < 0) or (K % 256 != 0):
            e8m.ensure_f16_scratch(B_in, K)
            xf16 = e8m._bufs["x_f16"]
            e8m.lib.e8_moe_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B_in, K, 1 if apply_rht128 else 0, st)
            if is_gs16:
                scale_mode = 2
                s128f_p, s128u_p, s16u_p = 0, 0, scales.data_ptr()
            elif scales_f16 is not None:
                scale_mode = 0
                s128f_p, s128u_p, s16u_p = scales_f16.data_ptr(), 0, 0
            else:
                scale_mode = 1
                s128f_p, s128u_p, s16u_p = 0, scales.data_ptr(), 0
            # Guard CUDA `gridDim.z <= 65535` when K % 256 != 0 runs large prefill M > 32768
            if M <= 32768:
                e8m.lib.e8_moe_sm120_gemv(
                    w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                    xf16.data_ptr(), eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                    M, top_k_div, N, K, scale_mode, 1 if epilogue_relu2 else 0, st,
                )
            else:
                step_m = (32768 // max(1, top_k_div)) * max(1, top_k_div)
                for m0 in range(0, M, step_m):
                    m1 = min(M, m0 + step_m)
                    x_off = (m0 // top_k_div) * K
                    rw_sub = rw_f32[m0:m1].data_ptr() if routing_weights is not None else 0
                    e8m.lib.e8_moe_sm120_gemv(
                        w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                        xf16[x_off:].data_ptr(), eids_i32[m0:m1].data_ptr(), rw_sub, out_exp[m0:m1].data_ptr(),
                        m1 - m0, top_k_div, N, K, scale_mode, 1 if epilogue_relu2 else 0, st,
                    )
        else:
            M_T = select_e8_tile_sm120(M, E, N, bt)
            max_blocks = _max_grouped_tiles(M, E, M_T)
            max_slots = max_blocks * M_T
            e8m.ensure_moe_align_scratch(max_slots)
            e8m.ensure_fp4_scratch(max_slots, K, max_blocks)
            e8m.ensure_sk_scratch()
            sids = e8m._bufs["moe_sorted_ids"]
            bexp = e8m._bufs["moe_block_experts"]
            nblk = e8m._bufs["moe_num_blocks"]
            e8m.e2e_ops.moe_align_block_size(
                eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, M_T, st
            )
            gx4, gxsf = e8m._bufs["x_fp4"], e8m._bufs["x_sf"]
            e8m.lib.e8_moe_gather_quant_nvfp4_sm120(
                x2d.data_ptr(), rs_ptr, sids.data_ptr(), nblk.data_ptr(),
                gx4.data_ptr(), gxsf.data_ptr(), max_slots, M_T, top_k_div, K, 1 if apply_rht128 else 0, st,
            )
            n_ctas = _default_ctas_sm120(e8m.num_sms, M_T)
            e8m.lib.e8_moe_streamk_sm120_a4(
                w_packed.data_ptr(),
                0 if is_gs16 else scales.data_ptr(),
                scales.data_ptr() if is_gs16 else 0,
                alpha_row.data_ptr(),
                gx4.data_ptr(), gxsf.data_ptr(),
                bexp.data_ptr(), 0, 0, nblk.data_ptr(), sids.data_ptr(),
                rw_ptr, out_exp.data_ptr(), e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
                N, K, M_T, 1 if is_gs16 else 0, 0, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
            )
    else:
        # sm_103a (NVIDIA B300)
        if (B <= 4 and bt == 0) or (bt < 0) or (K % 256 != 0):
            e8m.ensure_f16_scratch(B_in, K)
            e8m.ensure_sk_scratch()
            e8m.ensure_tile_counters(max(65536, M * (N // 128) * 2))
            xf16 = e8m._bufs["x_f16"]
            e8m.lib.e8_moe_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B_in, K, 1 if apply_rht128 else 0, st)
            if is_gs16:
                scale_mode = 2
                s128f_p, s128u_p, s16u_p = 0, 0, scales.data_ptr()
            elif scales_f16 is not None:
                scale_mode = 0
                s128f_p, s128u_p, s16u_p = scales_f16.data_ptr(), 0, 0
            else:
                scale_mode = 1
                s128f_p, s128u_p, s16u_p = 0, scales.data_ptr(), 0

            if (not input_is_expanded) and top_k in (1, 2, 4, 8) and B <= 32768:
                e8m.lib.e8_moe_sm103_gemv_e1(
                    w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                    xf16.data_ptr(), eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                    e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
                    B, top_k, N, K, scale_mode, 1 if epilogue_relu2 else 0, sk, st,
                )
            elif M <= 32768:
                e8m.lib.e8_moe_sm103_gemv_e2(
                    w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                    xf16.data_ptr(), eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                    e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
                    M, top_k_div, N, K, scale_mode, 1 if epilogue_relu2 else 0, sk, st,
                )
            else:
                step_m = (32768 // max(1, top_k_div)) * max(1, top_k_div)
                for m0 in range(0, M, step_m):
                    m1 = min(M, m0 + step_m)
                    x_off = (m0 // top_k_div) * K
                    rw_sub = rw_f32[m0:m1].data_ptr() if routing_weights is not None else 0
                    e8m.lib.e8_moe_sm103_gemv_e2(
                        w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                        xf16[x_off:].data_ptr(), eids_i32[m0:m1].data_ptr(), rw_sub, out_exp[m0:m1].data_ptr(),
                        e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
                        m1 - m0, top_k_div, N, K, scale_mode, 1 if epilogue_relu2 else 0, sk, st,
                    )
        else:
            M_T, do_2sm = select_e8_tile_sm103(M, E, N, bt)
            max_blocks = _max_grouped_tiles(M, E, M_T)
            max_slots = max_blocks * M_T
            sfb_blks = 2 if M_T == 256 else 1
            e8m.ensure_moe_align_scratch(max_slots)
            e8m.ensure_fp4_scratch(max_slots, K, max_blocks, sfb_blks=sfb_blks)
            e8m.ensure_sk_scratch()
            sids = e8m._bufs["moe_sorted_ids"]
            bexp = e8m._bufs["moe_block_experts"]
            nblk = e8m._bufs["moe_num_blocks"]
            e8m.e2e_ops.moe_align_block_size(
                eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, M_T, st
            )
            gx4, sfb = e8m._bufs["x_fp4"], e8m._bufs["sfb_swiz"]
            e8m.lib.e8_moe_quant_nvfp4_grouped_swiz_sm103(
                x2d.data_ptr(), rs_ptr, 0, 0, nblk.data_ptr(), sids.data_ptr(),
                gx4.data_ptr(), sfb.data_ptr(), max_blocks, M_T, 1, 1 if apply_rht128 else 0, top_k_div, K, st,
            )
            if do_2sm:
                e8m.lib.e8_moe_streamk_2sm_ultra_sm103(
                    w_packed.data_ptr(),
                    0 if is_gs16 else scales.data_ptr(),
                    scales.data_ptr() if is_gs16 else 0,
                    alpha_row.data_ptr(),
                    gx4.data_ptr(), sfb.data_ptr(), max_slots,
                    bexp.data_ptr(), 0, 0, nblk.data_ptr(), sids.data_ptr(),
                    rw_ptr, out_exp.data_ptr(), e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
                    N, K, M_T, 1 if is_gs16 else 0, 1, 0, 1 if epilogue_relu2 else 0, e8m.num_clusters, enable_sk, st,
                )
            else:
                n_ctas = _default_ctas_1sm_sm103(e8m.num_sms, M_T)
                e8m.lib.e8_moe_streamk_1sm_a4_sm103(
                    w_packed.data_ptr(),
                    0 if is_gs16 else scales.data_ptr(),
                    scales.data_ptr() if is_gs16 else 0,
                    alpha_row.data_ptr(),
                    gx4.data_ptr(), sfb.data_ptr(), max_slots,
                    bexp.data_ptr(), 0, 0, nblk.data_ptr(), sids.data_ptr(),
                    rw_ptr, out_exp.data_ptr(), e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
                    N, K, M_T, 1 if is_gs16 else 0, 0, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
                )

    if reduce_topk:
        out_red = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        e8m.e2e_ops.moe_weighted_reduce_bf16(out_exp.data_ptr(), 0, 0, out_red.data_ptr(), B, top_k, N, st)
        return out_red
    return out_exp.view(B, top_k, N)


@_e8_moe_gemm_op.register_fake
def _e8_moe_gemm_fake(
    x, w_packed, scales, alpha_row, expert_ids, routing_weights=None,
    input_is_expanded=False, reduce_topk=False, group_size=128, scales_f16=None,
    apply_rht128=False, rht_signs=None, bt=0, sk=0, epilogue_relu2=False,
):
    B, top_k = expert_ids.shape[0], expert_ids.shape[1]
    N = alpha_row.shape[1]
    if reduce_topk:
        return torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    return torch.empty((B, top_k, N), dtype=torch.bfloat16, device=x.device)


def e8_moe_gemm(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
    epilogue_relu2: bool = False,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_moe_gemm(
        x, w_packed, scales, alpha_row, expert_ids, routing_weights,
        input_is_expanded, reduce_topk, group_size, scales_f16,
        apply_rht128, rht_signs, bt, sk, epilogue_relu2,
    )


@torch.library.custom_op("subfp4::e8_moe_gemm_w2a8", mutates_args=())
def _e8_moe_gemm_w2a8_op(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
    epilogue_relu2: bool = False,
) -> torch.Tensor:
    """
    Zero-Spill Single-Launch Native Blackwell `W2A8` (`kind::mxf8f6f4`: `E2M1 × E4M3`) MoE GEMM (`sm_120a`):
      - Small/sparse decode & speculative-verify batches (`B <= 4` or `B <= 32` with `M <= E/2` when `bt == 0`):
        dispatches to direct-indexed exact `W2A16` `e8_moe_sm120_gemv` (`1.16x-1.94x` faster than padded
        `M_T=8` Stream-K at `B=5..32` on `E=384` MoE, zero `moe_align`, zero activation quantization!).
      - Prefill & dense batches (`B > 32` or `M > E/2` or explicit `bt > 0`):
        fused FP32 `RHT_128 -> MXFP8` gather-quant + Persistent Stream-K `kind::mxf8f6f4` `m16n8k32`
        (`K_STAGE=128`, natively supports ANY `K % 128 == 0` including unpadded `K=1152`, 0 spills,
        up to `8.4x` faster than `W2A16` at `B=2048`!).
      - Non-`sm_120a` GPUs (e.g. `sm_103a` B300): cleanly delegates to exact `W2A16` (`e8_moe_gemm(..., bt=-1)`).
    """
    e8m = SubFP4E8MoERuntime.get()
    if not e8m.is_sm120:
        return e8_moe_gemm(
            x, w_packed, scales, alpha_row, expert_ids, routing_weights,
            input_is_expanded, reduce_topk, group_size, scales_f16,
            apply_rht128, rht_signs, -1, sk, epilogue_relu2,
        )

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

    rs_ptr = 0
    if apply_rht128 and rht_signs is not None:
        if rht_signs.device == x.device and rht_signs.dtype == torch.float32 and rht_signs.is_contiguous():
            rs_ptr = rht_signs.data_ptr()
        else:
            rs_f = rht_signs.to(device=x.device, dtype=torch.float32).contiguous()
            rs_ptr = rs_f.data_ptr()

    out_exp = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    st = torch.cuda.current_stream().cuda_stream
    is_gs16 = (group_size == 16)
    enable_sk = 1 if sk > 0 else 0

    gemv_max_b_env = os.environ.get("SUBFP4_W2A8_MOE_GEMV_MAX_B", "").strip()
    if gemv_max_b_env:
        use_gemv = (bt < 0) or (bt == 0 and B <= int(gemv_max_b_env))
    else:
        use_gemv = (bt < 0) or (bt == 0 and (B <= 4 or (B <= 32 and M <= (E // 2))))

    if use_gemv:
        e8m.ensure_f16_scratch(B_in, K)
        xf16 = e8m._bufs["x_f16"]
        e8m.lib.e8_moe_prepare_f16(x2d.data_ptr(), rs_ptr, xf16.data_ptr(), B_in, K, 1 if apply_rht128 else 0, st)
        if is_gs16:
            scale_mode = 2
            s128f_p, s128u_p, s16u_p = 0, 0, scales.data_ptr()
        elif scales_f16 is not None:
            scale_mode = 0
            s128f_p, s128u_p, s16u_p = scales_f16.data_ptr(), 0, 0
        else:
            scale_mode = 1
            s128f_p, s128u_p, s16u_p = 0, scales.data_ptr(), 0
        if M <= 32768:
            e8m.lib.e8_moe_sm120_gemv(
                w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                xf16.data_ptr(), eids_i32.data_ptr(), rw_ptr, out_exp.data_ptr(),
                M, top_k_div, N, K, scale_mode, 1 if epilogue_relu2 else 0, st,
            )
        else:
            step_m = (32768 // max(1, top_k_div)) * max(1, top_k_div)
            for m0 in range(0, M, step_m):
                m1 = min(M, m0 + step_m)
                x_off = (m0 // top_k_div) * K
                rw_sub = rw_f32[m0:m1].data_ptr() if routing_weights is not None else 0
                e8m.lib.e8_moe_sm120_gemv(
                    w_packed.data_ptr(), s128f_p, s128u_p, s16u_p, alpha_row.data_ptr(),
                    xf16[x_off:].data_ptr(), eids_i32[m0:m1].data_ptr(), rw_sub, out_exp[m0:m1].data_ptr(),
                    m1 - m0, top_k_div, N, K, scale_mode, 1 if epilogue_relu2 else 0, st,
                )
    else:
        w2a8 = SubFP4E8W2A8Runtime.get()
        assert w2a8.lib is not None
        M_T = select_e8_tile_sm120(M, E, N, bt)
        max_blocks = _max_grouped_tiles(M, E, M_T)
        max_slots = max_blocks * M_T
        e8m.ensure_moe_align_scratch(max_slots)
        e8m.ensure_sk_scratch()
        w2a8.ensure_moe_scratch(max_slots, K)
        sids = e8m._bufs["moe_sorted_ids"]
        bexp = e8m._bufs["moe_block_experts"]
        nblk = e8m._bufs["moe_num_blocks"]
        e8m.e2e_ops.moe_align_block_size(
            eids_i32.data_ptr(), sids.data_ptr(), bexp.data_ptr(), nblk.data_ptr(), M, E, M_T, st
        )
        gx8, gxsf = w2a8._bufs["moe_x_fp8"], w2a8._bufs["moe_x_sf"]
        w2a8.lib.e8_moe_gather_quant_mxfp8_sm120(
            x2d.data_ptr(), rs_ptr, sids.data_ptr(), nblk.data_ptr(),
            gx8.data_ptr(), gxsf.data_ptr(), max_slots, M_T, top_k_div, K, 1 if apply_rht128 else 0, st,
        )
        n_ctas = _default_ctas_sm120(e8m.num_sms, M_T)
        w2a8.lib.e8_moe_streamk_sm120_a8(
            w_packed.data_ptr(),
            0 if is_gs16 else scales.data_ptr(),
            scales.data_ptr() if is_gs16 else 0,
            alpha_row.data_ptr(),
            gx8.data_ptr(), gxsf.data_ptr(),
            bexp.data_ptr(), 0, 0, nblk.data_ptr(), sids.data_ptr(),
            rw_ptr, out_exp.data_ptr(), e8m.sk_partials.data_ptr(), e8m.tile_counters.data_ptr(),
            N, K, M_T, 1 if is_gs16 else 0, 0, 1 if epilogue_relu2 else 0, n_ctas, enable_sk, st,
        )

    if reduce_topk:
        out_red = torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
        e8m.e2e_ops.moe_weighted_reduce_bf16(out_exp.data_ptr(), 0, 0, out_red.data_ptr(), B, top_k, N, st)
        return out_red
    return out_exp.view(B, top_k, N)


@_e8_moe_gemm_w2a8_op.register_fake
def _e8_moe_gemm_w2a8_fake(
    x, w_packed, scales, alpha_row, expert_ids, routing_weights=None,
    input_is_expanded=False, reduce_topk=False, group_size=128, scales_f16=None,
    apply_rht128=False, rht_signs=None, bt=0, sk=0, epilogue_relu2=False,
):
    B, top_k = expert_ids.shape[0], expert_ids.shape[1]
    N = alpha_row.shape[1]
    if reduce_topk:
        return torch.empty((B, N), dtype=torch.bfloat16, device=x.device)
    return torch.empty((B, top_k, N), dtype=torch.bfloat16, device=x.device)


def e8_moe_gemm_w2a8(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    scales: torch.Tensor,
    alpha_row: torch.Tensor,
    expert_ids: torch.Tensor,
    routing_weights: Optional[torch.Tensor] = None,
    input_is_expanded: bool = False,
    reduce_topk: bool = False,
    group_size: int = 128,
    scales_f16: Optional[torch.Tensor] = None,
    apply_rht128: bool = False,
    rht_signs: Optional[torch.Tensor] = None,
    bt: int = 0,
    sk: int = 0,
    epilogue_relu2: bool = False,
) -> torch.Tensor:
    return torch.ops.subfp4.e8_moe_gemm_w2a8(
        x, w_packed, scales, alpha_row, expert_ids, routing_weights,
        input_is_expanded, reduce_topk, group_size, scales_f16,
        apply_rht128, rht_signs, bt, sk, epilogue_relu2,
    )


# =============================================================================
# Drop-In PyTorch Module (`SubFP4E8Linear`)
# =============================================================================
class SubFP4E8Linear(nn.Module):
    """Drop-in PyTorch nn.Module for `E8-SubFP4` (`2.0625 bpw` GS=128 / `2.50 bpw` GS=16) linear layers."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        group_size: int = 128,
        apply_rht128: bool = False,
        bias: bool = False,
    ) -> None:
        super().__init__()
        assert group_size in (16, 128), f"group_size must be 16 or 128, got {group_size}"
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.apply_rht128 = apply_rht128
        self.register_buffer("w_packed", None)
        self.register_buffer("scales", None)
        self.register_buffer("scales_f16", None)
        self.register_buffer("alpha_row", None)
        self.register_buffer("rht_signs", None)
        self.bias = nn.Parameter(torch.zeros(out_features, dtype=torch.bfloat16)) if bias else None

    @classmethod
    def from_packed_ue4m3(
        cls,
        codes_u16: torch.Tensor,
        scales_ue4m3: torch.Tensor,
        alpha_row: torch.Tensor,
        group_size: int = 128,
        apply_rht128: bool = False,
        rht_signs: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> "SubFP4E8Linear":
        N = int(codes_u16.shape[0])
        K = int(codes_u16.shape[1]) * 8
        mod = cls(K, N, group_size=group_size, apply_rht128=apply_rht128, bias=(bias is not None))
        packed = pack_e8(
            codes_u16,
            group_size=group_size,
            include_fp16=False,
            scales_ue4m3=scales_ue4m3,
            alpha_row=alpha_row,
        )
        mod.w_packed = packed["weight"]
        mod.scales = packed["scales"]
        mod.scales_f16 = None
        mod.alpha_row = packed["alpha_row"]
        if rht_signs is not None:
            mod.rht_signs = rht_signs.to(device=mod.w_packed.device, dtype=torch.float32).contiguous()
        if bias is not None:
            mod.bias = nn.Parameter(bias.to(dtype=torch.bfloat16, device=mod.w_packed.device))
        return mod

    @classmethod
    def from_quantized(
        cls,
        codes_u16: torch.Tensor,
        scales_f16: torch.Tensor,
        group_size: int = 128,
        apply_rht128: bool = False,
        rht_signs: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> "SubFP4E8Linear":
        N = int(codes_u16.shape[0])
        K = int(codes_u16.shape[1]) * 8
        mod = cls(K, N, group_size=group_size, apply_rht128=apply_rht128, bias=(bias is not None))
        packed = pack_e8(codes_u16, scales_f16, group_size=group_size, include_fp16=(group_size == 128))
        mod.w_packed = packed["weight"]
        mod.scales = packed["scales"]
        mod.scales_f16 = packed.get("scales_f16")
        mod.alpha_row = packed["alpha_row"]
        if rht_signs is not None:
            mod.rht_signs = rht_signs.to(device=mod.w_packed.device, dtype=torch.float32).contiguous()
        if bias is not None:
            mod.bias = nn.Parameter(bias.to(dtype=torch.bfloat16, device=mod.w_packed.device))
        return mod

    @classmethod
    def from_float(
        cls,
        weight: torch.Tensor,
        group_size: int = 128,
        apply_rht128: bool = True,
        rht_signs: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> "SubFP4E8Linear":
        q = quantize_e8_e2m1(weight, group_size=group_size, apply_rht128=apply_rht128, rht_signs=rht_signs)
        return cls.from_quantized(
            q["codes_u16"],
            q["scales_f16"],
            group_size=group_size,
            apply_rht128=apply_rht128,
            rht_signs=q.get("rht_signs"),
            bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = e8_gemm(
            x,
            self.w_packed,
            self.scales,
            self.alpha_row,
            self.group_size,
            self.scales_f16,
            self.apply_rht128,
            self.rht_signs,
        )
        if self.bias is not None:
            y = y + self.bias
        return y
