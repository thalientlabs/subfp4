"""
SubFP4 v0.7.0 Production CLI (`subfp4 serve`, `subfp4 verify`, `subfp4 info`)
=============================================================================
One-command Blackwell serving runner wrapping `vllm serve --quantization subfp4` / `subfp4_e8`,
covering flagship dense and MoE models (`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`,
`GLM-5.3-Flash-320B`, `DeepSeek-V4.1-Flash-552B`, `gpt-oss-120b`), mixed-codec
(`e8_table16`, `trellis_l14`, `e8_res24`, `q8_0`, `e8_hot_nvfp4_r64`) checkpoints,
1M-context collision-free `E8-KV` (`e8_k4v2`, `e8_k2v2_qjl`), shared local/HuggingFace
revision-pinned snapshot resolution, 1-flag `--mtp [N]`, `--dspark [N]`, and
`--dflash <drafter_repo> [--spec-tokens N]` speculative decoding, explicit
`--trust-remote-code` opt-in, sensitive-flag log redaction, and private `.so` JIT caching.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import __version__
from .checkpoint import (
    PACKED_E8_FORMAT,
    PACKED_E8_SCALE4_V5_FORMAT,
    PACKED_MUSE_MIXED_V2_FORMAT,
    is_hf_repo_id,
    resolve_model_dir,
    verify_e8_checkpoint,
)
from .vllm_e8_kv_plugin import model_has_sliding_window

_SENSITIVE_EXACT_FLAGS = frozenset({
    "--api-key",
    "--hf-token",
    "--token",
    "--hugging-face-token",
    "--auth-token",
    "--bearer-token",
    "--password",
    "--secret",
    "--ssl-keyfile",
})
_SENSITIVE_FLAG_RE = re.compile(
    r"^--[a-z0-9_-]*(?:api[-_]?key|secret|password|auth[-_]?token|hf[-_]?token|access[-_]?token|bearer)$",
    re.IGNORECASE,
)


def _is_sensitive_flag(flag: str) -> bool:
    fl = flag.lower()
    return (fl in _SENSITIVE_EXACT_FLAGS) or bool(_SENSITIVE_FLAG_RE.match(fl))


def _redact_cmd_for_log(cmd: List[str]) -> str:
    """Format a forwarded command for logging with sensitive flag values redacted."""
    redacted: List[str] = []
    redact_next = False
    for tok in cmd:
        if redact_next:
            redacted.append("<REDACTED>")
            redact_next = False
            continue
        if "=" in tok and tok.startswith("--"):
            flag, _val = tok.split("=", 1)
            if _is_sensitive_flag(flag):
                redacted.append(f"{flag}=<REDACTED>")
                continue
        if tok.startswith("--") and _is_sensitive_flag(tok):
            redacted.append(tok)
            redact_next = True
            continue
        redacted.append(tok)
    return shlex.join(redacted) if hasattr(shlex, "join") else " ".join(shlex.quote(x) for x in redacted)


def _query_gpu_vram_gb() -> Optional[float]:
    """Query GPU 0 total VRAM in GiB via `nvidia-smi` WITHOUT initializing a CUDA context (0 MiB parent overhead)."""
    nvsmi = shutil.which("nvidia-smi")
    if nvsmi is not None:
        try:
            out = subprocess.check_output(
                [nvsmi, "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=5.0,
            ).strip()
            if out:
                first_line = out.splitlines()[0].strip()
                return float(first_line) / 1024.0
        except Exception:
            pass
    return None


def _cmd_info(_args: argparse.Namespace) -> int:
    import torch
    from .ops_e8 import _detect_e8_arch, get_private_so_cache_dir

    info: Dict[str, Any] = {
        "subfp4_version": __version__,
        "checkpoint_format": PACKED_E8_FORMAT,
        "supported_formats": [PACKED_E8_FORMAT, PACKED_E8_SCALE4_V5_FORMAT, PACKED_MUSE_MIXED_V2_FORMAT],
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "modes": ["bifp4", "trifp4", "e8", "mixed_v2"],
        "mixed_codecs": ["e8_table16", "trellis_l14", "e8_res24", "q8_0", "e8_hot_nvfp4_r64"],
        "kv_cache_dtypes": ["e8_k4v2", "e8_k2v2_qjl", "e8_k2v2_gt"],
        "kv_cache_head_dims": [64, 128, 256],
        "supported_fleet_models": [
            "Muse-Glimmer-1.5-30B-E8",
            "Qwen4-35B-A3B-E8",
            "GLM-5.3-Flash-320B-E8",
            "DeepSeek-V4.1-Flash-552B-E8",
            "gpt-oss-120b-E8",
        ],
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_count"] = int(torch.cuda.device_count())
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["compute_capability"] = f"{props.major}.{props.minor}"
        try:
            info["subfp4_arch"] = f"sm_{_detect_e8_arch()}"
        except Exception as exc:
            info["subfp4_arch"] = f"unsupported ({exc})"
    try:
        import vllm
        info["vllm_version"] = vllm.__version__
    except Exception:
        info["vllm_version"] = None

    try:
        import huggingface_hub
        info["huggingface_hub_version"] = huggingface_hub.__version__
    except Exception:
        info["huggingface_hub_version"] = None

    cache_dir = get_private_so_cache_dir()
    info["so_cache_dir"] = str(cache_dir)
    info["cached_so_count"] = len(list(cache_dir.glob("*.so"))) if cache_dir.exists() else 0

    opt_in_dir = os.environ.get("SUBFP4_SO_CACHE_DIR", "").strip()
    if opt_in_dir:
        p = Path(opt_in_dir).expanduser()
        info["opt_in_precompiled_so_dir"] = str(p)
        info["opt_in_precompiled_so_count"] = len(list(p.glob("*.so"))) if p.is_dir() else 0

    print(json.dumps(info, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    report = verify_e8_checkpoint(args.model_dir, deep_check=args.deep, revision=args.revision)
    print(json.dumps(report, indent=2))
    return 0 if report.get("ok", False) else 1


def _has_flag(argv: List[str], flag: str) -> bool:
    for tok in argv:
        if tok == flag or tok.startswith(flag + "="):
            return True
    return False


def _extract_tp_size(argv: List[str]) -> int:
    """Extract `--tensor-parallel-size` / `-tp` from forwarded vLLM args (defaults to 1)."""
    for idx, tok in enumerate(argv):
        if tok in ("--tensor-parallel-size", "-tp") and idx + 1 < len(argv):
            try:
                return max(1, int(argv[idx + 1]))
            except ValueError:
                return 1
        for prefix in ("--tensor-parallel-size=", "-tp="):
            if tok.startswith(prefix):
                try:
                    return max(1, int(tok[len(prefix) :]))
                except ValueError:
                    return 1
    return 1


def _infer_dflash_spec_tokens(drafter: str, revision: Optional[str] = None) -> int:
    """Infer default `num_speculative_tokens` (= `block_size - 1`) for a DFlash-2 drafter."""
    p = Path(drafter).expanduser()
    cfg_path: Optional[Path] = None
    if p.is_dir() and (p / "config.json").is_file():
        cfg_path = p / "config.json"
    elif is_hf_repo_id(drafter):
        try:
            snap, _ = resolve_model_dir(drafter, revision=revision, config_only=True)
            if (snap / "config.json").is_file():
                cfg_path = snap / "config.json"
        except Exception:
            pass
    if cfg_path is not None:
        try:
            dcfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            bs = (dcfg.get("dflash_config") or {}).get("block_size") or dcfg.get("block_size")
            if bs is not None and int(bs) >= 2:
                return int(bs) - 1
        except Exception:
            pass
    low = drafter.lower()
    if "muse-glimmer" in low:
        return 15
    return 7


def _detect_auto_map(model_dir: Path) -> bool:
    for fname in ("tokenizer_config.json", "config.json"):
        p = model_dir / fname
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
                if isinstance(data, dict) and "auto_map" in data:
                    return True
            except Exception:
                pass
    return False


_SUBFP4_QUANT_METHODS = frozenset({
    "subfp4",
    "subfp4_e8",
    "subfp4_muse_v5",
    "subfp4_experimental_12b",
})
_SUBFP4_E8_FORMATS = frozenset({
    PACKED_E8_SCALE4_V5_FORMAT,
    PACKED_MUSE_MIXED_V2_FORMAT,
})
_SUBFP4_12B_FORMATS = frozenset({
    "packed_e8_12b_v1",
    "packed_e8_het12_16_v1",
})


def _map_subfp4_qcfg(qcfg: Dict[str, Any]) -> Optional[str]:
    qm = str(qcfg.get("quant_method") or "").strip().lower()
    fmt = str(qcfg.get("format") or "").strip().lower()
    if qm == "subfp4_experimental_12b" or fmt in _SUBFP4_12B_FORMATS:
        return "subfp4_experimental_12b"
    if qm in ("subfp4_e8", "subfp4_muse_v5") or fmt in _SUBFP4_E8_FORMATS:
        return "subfp4_e8"
    if qm == "subfp4" or fmt == PACKED_E8_FORMAT:
        return "subfp4"
    return None


def _detect_subfp4_quantization(
    cfg: Dict[str, Any],
    resolved_dir: Optional[Path],
    orig_model_ref: str,
    *,
    standalone_e8_kv: bool = False,
) -> Optional[str]:
    """
    Detect whether `orig_model_ref` is a SubFP4 quantized checkpoint or an unmodified stock
    BF16/FP8/AWQ/GPTQ model:
      - Returns `'subfp4'`, `'subfp4_e8'`, or `'subfp4_experimental_12b'` for SubFP4 checkpoints.
      - Returns `None` for unmodified stock models when serving standalone `E8-KV` / `--coding-agent`,
        or for checkpoints with a non-SubFP4 `quantization_config` (e.g. `fp8`, `awq`, `gptq`).
    """
    qcfg_file = cfg.get("quantization_config")
    if isinstance(qcfg_file, dict) and qcfg_file:
        mapped = _map_subfp4_qcfg(qcfg_file)
        if mapped is not None:
            return mapped
        # Checkpoint explicitly declares a non-SubFP4 quantization method (e.g., fp8/awq/gptq/mxfp4).
        if qcfg_file.get("quant_method"):
            return None

    if resolved_dir is not None and (resolved_dir / "subfp4_config.json").is_file():
        try:
            scfg = json.loads((resolved_dir / "subfp4_config.json").read_text(encoding="utf-8"))
            if isinstance(scfg, dict):
                mapped = _map_subfp4_qcfg(scfg)
                if mapped is not None:
                    return mapped
        except Exception:
            pass
        return "subfp4"

    # Loaded a real non-SubFP4 HuggingFace config.json -> unmodified stock model!
    if cfg:
        return None if standalone_e8_kv else "subfp4"

    # Fallback when config.json was unavailable (e.g., offline --dry-run)
    low_ref = orig_model_ref.lower()
    is_subfp4_name = (
        "subfp4" in low_ref
        or low_ref.endswith("-e8")
        or "-e8-" in low_ref
        or "_e8_" in low_ref
        or low_ref.endswith("_e8")
    )
    if is_subfp4_name:
        if "12b" in low_ref or "het12" in low_ref:
            return "subfp4_experimental_12b"
        if "muse-glimmer" in low_ref or "muse_glimmer" in low_ref or "mixed" in low_ref:
            return "subfp4_e8"
        return "subfp4"

    if standalone_e8_kv and is_hf_repo_id(orig_model_ref):
        return None

    return "subfp4"


def _infer_model_has_swa(cfg: Dict[str, Any], orig_model_ref: str) -> bool:
    """Return True if the model has sliding-window layers; False for pure full-attention models."""
    if cfg:
        return model_has_sliding_window(cfg)
    low_ref = orig_model_ref.lower()
    if any(tok in low_ref for tok in ("muse", "gemma", "gpt-oss", "gpt_oss")):
        return True
    if any(tok in low_ref for tok in ("qwen3", "qwen2", "llama", "deepseek", "glm", "mistral")):
        return False
    return True


def _is_multimodal_checkpoint(cfg: Dict[str, Any], orig_model_ref: str) -> bool:
    """Return True when the checkpoint is a multimodal VLM (e.g. MuseGlimmerForConditionalGeneration)."""
    if cfg:
        if any(k in cfg for k in ("vision_config", "visual_config", "audio_config")):
            return True
        archs = cfg.get("architectures") or []
        if any("ConditionalGeneration" in str(a) or "VL" in str(a) for a in archs):
            return True
        return False
    low_ref = orig_model_ref.lower()
    return "muse-glimmer" in low_ref or "muse_glimmer" in low_ref


def _infer_coding_agent_parsers(cfg: Dict[str, Any], orig_model_ref: str) -> Tuple[str, Optional[str]]:
    """Return `(tool_call_parser, reasoning_parser)` for `--coding-agent` serving."""
    model_type = str(cfg.get("model_type") or "").lower()
    text_cfg = cfg.get("text_config")
    text_type = str(text_cfg.get("model_type") or "").lower() if isinstance(text_cfg, dict) else ""
    low_ref = orig_model_ref.lower()
    hint = f"{model_type} {text_type} {low_ref}"

    if "muse" in hint:
        return ("muse", "muse")
    if "gpt_oss" in hint or "gpt-oss" in hint:
        return ("openai", "openai_gptoss")
    if "deepseek" in hint:
        return ("deepseek_v3", "deepseek_r1")
    if "qwen3" in hint or "qwen4" in hint:
        return ("hermes", "qwen3")
    if "qwen" in hint:
        return ("hermes", None)
    if "glm" in hint:
        return ("glm45", "glm45")
    if "llama" in hint:
        return ("llama3_json", None)
    if "mistral" in hint:
        return ("mistral", None)
    if "gemma" in hint:
        return ("hermes", None)
    return ("hermes", None)


def _build_serve_plan(
    args: argparse.Namespace, extra_vllm_args: List[str]
) -> Tuple[int, List[str], Dict[str, str]]:
    vllm_bin = shutil.which("vllm")
    if vllm_bin is None and not args.dry_run:
        print(
            "[subfp4 serve] ERROR: `vllm` CLI not found on PATH. Install with `pip install 'subfp4[serve]'`.",
            file=sys.stderr,
        )
        return 1, [], {}
    if vllm_bin is None:
        vllm_bin = "vllm"

    spec_flags_set = sum(x is not None for x in (args.mtp, args.dspark, args.dflash))
    if spec_flags_set > 1:
        print(
            "[subfp4 serve] ERROR: Cannot combine `--mtp`, `--dspark`, and `--dflash` simultaneously.",
            file=sys.stderr,
        )
        return 2, [], {}
    if args.cpu_embed and args.no_cpu_embed:
        print("[subfp4 serve] ERROR: Cannot combine `--cpu-embed` and `--no-cpu-embed` simultaneously.", file=sys.stderr)
        return 2, [], {}
    if args.cpu_embed and args.fp8_embed:
        print("[subfp4 serve] ERROR: Cannot combine `--cpu-embed` and `--fp8-embed` simultaneously.", file=sys.stderr)
        return 2, [], {}
    if args.e8_w2a8 and args.e8_w2a16:
        print("[subfp4 serve] ERROR: Cannot combine `--e8-w2a8` and `--e8-w2a16` simultaneously.", file=sys.stderr)
        return 2, [], {}
    if args.ctx is not None and int(args.ctx) <= 0:
        print(f"[subfp4 serve] ERROR: --ctx must be positive, got {args.ctx}.", file=sys.stderr)
        return 2, [], {}

    # Shared local / HuggingFace revision-pinned snapshot resolution
    orig_model_ref = str(args.model).strip()
    resolved_dir: Optional[Path] = None
    resolved_from_hub = False
    is_hub_ref = is_hf_repo_id(orig_model_ref)

    if Path(orig_model_ref).expanduser().is_dir():
        resolved_dir = Path(orig_model_ref).expanduser().resolve()
    elif is_hub_ref:
        try:
            if args.dry_run:
                resolved_dir, resolved_from_hub = resolve_model_dir(
                    orig_model_ref, revision=args.revision, config_only=True
                )
            else:
                cfg_snap, resolved_from_hub = resolve_model_dir(
                    orig_model_ref, revision=args.revision, config_only=True
                )
                print(
                    f"[subfp4 serve] Resolving Hugging Face snapshot for `{orig_model_ref}`"
                    + (f" @ revision={args.revision}" if args.revision else "")
                    + "...",
                    flush=True,
                )
                resolved_dir, resolved_from_hub = resolve_model_dir(
                    orig_model_ref, revision=args.revision, config_only=False
                )
                del cfg_snap
        except Exception as exc:
            if args.dry_run:
                print(
                    f"[subfp4 serve] WARNING: Could not fetch Hub metadata for `{orig_model_ref}` in --dry-run ({exc}); "
                    f"falling back to name-based dry-run resolution.",
                    file=sys.stderr,
                )
            else:
                print(f"[subfp4 serve] ERROR: Failed to resolve `{orig_model_ref}`: {exc}", file=sys.stderr)
                return 1, [], {}
    else:
        if not args.dry_run:
            print(f"[subfp4 serve] ERROR: Checkpoint directory not found: {orig_model_ref}", file=sys.stderr)
            return 1, [], {}

    cfg: Dict[str, Any] = {}
    if resolved_dir is not None:
        cfg_file = resolved_dir / "config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        if not args.dry_run and not args.skip_verify and (resolved_dir / "subfp4_config.json").is_file():
            qfmt = str((cfg.get("quantization_config") or {}).get("format") or "")
            if qfmt in ("packed_e8_12b_v1", "packed_e8_het12_16_v1"):
                print(
                    f"[subfp4 serve] Detected `{qfmt}` checkpoint `{orig_model_ref}` (skipping packed_e8_v1 verifier).",
                    flush=True,
                )
            else:
                rep = verify_e8_checkpoint(resolved_dir, deep_check=False)
                if not rep.get("ok", False):
                    print(f"[subfp4 serve] Checkpoint verification failed: {rep.get('errors')}", file=sys.stderr)
                    return 1, [], {}
                if rep.get("format") == PACKED_MUSE_MIXED_V2_FORMAT:
                    print(
                        f"[subfp4 serve] Verified `{orig_model_ref}`: "
                        f"format={rep['format']} | codecs={rep.get('codec_counts')} | "
                        f"gpu_text_gb={rep.get('gpu_text_weight_gb', 0.0):.4f} | total_gb={rep['total_weight_gb']:.2f}",
                        flush=True,
                    )
                else:
                    print(
                        f"[subfp4 serve] Verified `{orig_model_ref}`: "
                        f"format={rep['format']} | dense_e8={rep['e8_dense_layers']} | "
                        f"moe_e8={rep['e8_moe_layers']} | total_gb={rep['total_weight_gb']:.2f}",
                        flush=True,
                    )

    env = dict(os.environ)
    vram_gb = _query_gpu_vram_gb()
    model_type = str(cfg.get("model_type") or "").lower()
    low_ref = orig_model_ref.lower()
    is_deepseek_v41 = (
        model_type in ("deepseek_v41", "deepseek_v4")
        or "deepseek-v4.1" in low_ref
        or "deepseek_v41" in low_ref
    )
    is_gpt_oss = (
        model_type == "gpt_oss"
        or isinstance((cfg.get("quantization_config") or {}).get("gpt_oss_padding"), dict)
        or "gpt-oss" in low_ref
    )

    coding_agent = bool(getattr(args, "coding_agent", False))

    # Resolve active E8-KV mode (`--coding-agent` defaults to `e8_k4v2` unless overridden)
    e8_kv_mode = args.e8_kv or env.get("SUBFP4_E8_KV", "").strip() or None
    if e8_kv_mode is None and coding_agent:
        e8_kv_mode = "e8_k4v2"
    if e8_kv_mode is not None and e8_kv_mode not in ("e8_k4v2", "e8_k2v2_qjl", "e8_k2v2_gt"):
        print(
            f"[subfp4 serve] ERROR: Unsupported --e8-kv / SUBFP4_E8_KV mode {e8_kv_mode!r}; "
            "expected 'e8_k4v2', 'e8_k2v2_qjl', or 'e8_k2v2_gt'.",
            file=sys.stderr,
        )
        return 2, [], {}

    # Auto-detect SubFP4 checkpoint vs unmodified stock HF model
    user_quant_flag = _has_flag(extra_vllm_args, "--quantization") or _has_flag(extra_vllm_args, "-q")
    qm_auto = (
        None
        if user_quant_flag
        else _detect_subfp4_quantization(
            cfg,
            resolved_dir,
            orig_model_ref,
            standalone_e8_kv=(e8_kv_mode is not None or coding_agent),
        )
    )
    is_subfp4_ckpt = qm_auto is not None

    # Explicit compact / kernel / Engram CLI overrides
    if args.cpu_embed:
        env["SUBFP4_CPU_EMBED"] = "1"
        print("[subfp4 serve] Enabled pinned CPU input-embedding offload (`SUBFP4_CPU_EMBED=1`).", flush=True)
    elif args.no_cpu_embed:
        env["SUBFP4_CPU_EMBED"] = "0"
    elif coding_agent and is_subfp4_ckpt and not args.fp8_embed:
        env.setdefault("SUBFP4_CPU_EMBED", "1")
        print(
            "[subfp4 serve] Enabled pinned CPU input-embedding offload (`SUBFP4_CPU_EMBED=1`, --coding-agent preset).",
            flush=True,
        )

    if args.fp8_spine:
        env["SUBFP4_FP8_SPINE"] = "1"
        env["SUBFP4_FP8_LM_HEAD"] = "1"
        print("[subfp4 serve] Enabled compact per-row FP8 E4M3 spine (`SUBFP4_FP8_SPINE=1`).", flush=True)

    if args.fp8_lm_head:
        env["SUBFP4_FP8_LM_HEAD"] = "1"
        print("[subfp4 serve] Enabled compact per-row FP8 E4M3 lm_head (`SUBFP4_FP8_LM_HEAD=1`).", flush=True)

    if args.fp8_embed:
        env["SUBFP4_FP8_EMBED"] = "1"
        print("[subfp4 serve] Enabled ON-GPU per-row FP8 E4M3 embed_tokens (`SUBFP4_FP8_EMBED=1`).", flush=True)

    if args.e8_w2a8:
        env["SUBFP4_E8_W2A8"] = "1"
        print(
            "[subfp4 serve] Enabled native Blackwell W2A8 E8 execution (`SUBFP4_E8_W2A8=1`: exact E8_GEMV for small batches + kind::mxf8f6f4 FP8xFP4 Tensor Cores for prefill).",
            flush=True,
        )

    if args.e8_w2a16:
        env["SUBFP4_E8_W2A16"] = "1"
        print(
            "[subfp4 serve] Enabled exact W2A16 E8 prefill (`SUBFP4_E8_W2A16=1`: E8_GEMV for B<=4 + tiled BF16 dequant for B>4).",
            flush=True,
        )

    if e8_kv_mode is not None:
        env["SUBFP4_E8_KV"] = e8_kv_mode
        env["SUBFP4_E8KV_DTYPE"] = e8_kv_mode
        env.setdefault("VLLM_KV_CACHE_LAYOUT", "HND")
        if coding_agent:
            env.setdefault("SUBFP4_E8_KV_ENABLE_APC", "1")
        print(
            f"[subfp4 serve] Enabled zero-spill E8-KV (`{e8_kv_mode}`, `VLLM_KV_CACHE_LAYOUT=HND`"
            + (", `SUBFP4_E8_KV_ENABLE_APC=1`" if env.get("SUBFP4_E8_KV_ENABLE_APC") == "1" else "")
            + ").",
            flush=True,
        )

    if args.pad_k3072:
        env["SUBFP4_GOSS_PAD_K3072"] = "1"
        print("[subfp4 serve] Enabled `gpt-oss` K=2944->3072 Tensor Core padding (`SUBFP4_GOSS_PAD_K3072=1`).", flush=True)

    if args.engram_stream_dir:
        env["SUBFP4_ENGRAM_STREAM_DIR"] = str(args.engram_stream_dir)
        print(
            f"[subfp4 serve] Enabled parallel `os.pread` Engram streaming from `{args.engram_stream_dir}`.",
            flush=True,
        )
    elif is_deepseek_v41 and resolved_dir is not None and not env.get("SUBFP4_ENGRAM_STREAM_DIR"):
        env["SUBFP4_ENGRAM_STREAM_DIR"] = str(resolved_dir)

    # Target model arg forwarded to `vllm serve`
    vllm_model_arg = str(resolved_dir) if (resolved_dir is not None and not (args.dry_run and resolved_from_hub)) else orig_model_ref
    cmd = [vllm_bin, "serve", vllm_model_arg]

    # Preserve requested public HF repo ID as `--served-model-name` when resolved to local snapshot
    if resolved_from_hub and not _has_flag(extra_vllm_args, "--served-model-name"):
        cmd.extend(["--served-model-name", orig_model_ref])
    if args.revision and vllm_model_arg == orig_model_ref and not _has_flag(extra_vllm_args, "--revision"):
        cmd.extend(["--revision", args.revision])

    if qm_auto is not None:
        cmd.extend(["--quantization", qm_auto])
    elif not user_quant_flag and e8_kv_mode is not None:
        print(
            f"[subfp4 serve] Detected unmodified stock model `{orig_model_ref}`: "
            f"serving native checkpoint weights with standalone E8-KV (`{e8_kv_mode}`).",
            flush=True,
        )

    if e8_kv_mode is not None:
        if not _has_flag(extra_vllm_args, "--kv-cache-dtype"):
            cmd.extend(["--kv-cache-dtype", e8_kv_mode])
        if _infer_model_has_swa(cfg, orig_model_ref) and not _has_flag(extra_vllm_args, "--kv-cache-dtype-skip-layers"):
            cmd.extend(["--kv-cache-dtype-skip-layers", "sliding_window"])
        if not _has_flag(extra_vllm_args, "--block-size"):
            cmd.extend(["--block-size", "128"])
        if not _has_flag(extra_vllm_args, "--attention-backend"):
            cmd.extend(["--attention-backend", "TRITON_ATTN"])

    if args.ctx is not None and not _has_flag(extra_vllm_args, "--max-model-len"):
        cmd.extend(["--max-model-len", str(int(args.ctx))])

    if coding_agent:
        if (
            not _has_flag(extra_vllm_args, "--gpu-memory-utilization")
            and not _has_flag(extra_vllm_args, "--kv-cache-memory-bytes")
            and not _has_flag(extra_vllm_args, "--kv-cache-memory")
        ):
            cmd.extend(["--gpu-memory-utilization", "0.80"])
        if not _has_flag(extra_vllm_args, "--enable-prefix-caching") and not _has_flag(
            extra_vllm_args, "--no-enable-prefix-caching"
        ):
            cmd.append("--enable-prefix-caching")
        if not _has_flag(extra_vllm_args, "--enable-auto-tool-choice"):
            cmd.append("--enable-auto-tool-choice")
        if (
            _is_multimodal_checkpoint(cfg, orig_model_ref)
            and not _has_flag(extra_vllm_args, "--language-model-only")
            and not _has_flag(extra_vllm_args, "--limit-mm-per-prompt")
        ):
            cmd.append("--language-model-only")
        tool_parser, reasoning_parser = _infer_coding_agent_parsers(cfg, orig_model_ref)
        if tool_parser and not _has_flag(extra_vllm_args, "--tool-call-parser"):
            cmd.extend(["--tool-call-parser", tool_parser])
        if reasoning_parser and not _has_flag(extra_vllm_args, "--reasoning-parser"):
            cmd.extend(["--reasoning-parser", reasoning_parser])

    # 1-flag speculative decoding sugar (`--mtp [N]` / `--dspark [N]` / `--dflash <drafter_repo>`)
    if not _has_flag(extra_vllm_args, "--speculative-config"):
        if args.dspark is not None:
            n_spec = int(args.spec_tokens if args.spec_tokens is not None else args.dspark)
            spec_cfg = {"method": "dspark", "num_speculative_tokens": n_spec}
            cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
            print(f"[subfp4 serve] Enabled DeepSeek-V4.1 DSpark speculative decoding: {json.dumps(spec_cfg)}", flush=True)
        elif args.mtp is not None:
            n_spec = int(args.spec_tokens if args.spec_tokens is not None else args.mtp)
            if is_deepseek_v41:
                spec_cfg = {"method": "dspark", "num_speculative_tokens": n_spec}
                print(
                    f"[subfp4 serve] Detected DeepSeek-V4.1 checkpoint: routing `--mtp {n_spec}` -> "
                    f"DSpark speculative config {json.dumps(spec_cfg)} (use `--dspark {n_spec}` directly).",
                    flush=True,
                )
            else:
                spec_cfg = {"method": "mtp", "num_speculative_tokens": n_spec}
                print(f"[subfp4 serve] Enabled native MTP speculative decoding: {json.dumps(spec_cfg)}", flush=True)
            cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
        elif args.dflash is not None:
            n_spec = int(args.spec_tokens if args.spec_tokens is not None else _infer_dflash_spec_tokens(args.dflash))
            spec_cfg = {
                "method": "dflash",
                "model": str(args.dflash),
                "num_speculative_tokens": n_spec,
            }
            if args.draft_attention_backend:
                spec_cfg["attention_backend"] = str(args.draft_attention_backend)
            cmd.extend(["--speculative-config", json.dumps(spec_cfg)])
            print(f"[subfp4 serve] Enabled DFlash-2 speculative decoding: {json.dumps(spec_cfg)}", flush=True)

    # Auto-enable disk-offloaded PLE for Qwen4-35B on <= 64 GB GPUs (e.g. RTX 5090 32 GB)
    if (
        model_type == "qwen4_exp_text"
        and cfg.get("ple_layer_ids")
        and not _has_flag(extra_vllm_args, "--engram-config")
        and vram_gb is not None
        and vram_gb < 64.0
    ):
        cmd.extend(["--engram-config", json.dumps({"disk_offload": True})])
        print(
            f"[subfp4 serve] Auto-enabled `--engram-config '{{\"disk_offload\": true}}'` "
            f"for Qwen4 PLE (40.96 GB disk-offloaded table) on {vram_gb:.1f} GiB GPU.",
            flush=True,
        )

    # Auto-enable THP host-RAM Engram offload for DeepSeek-V4.1 on < 320 GiB/GPU nodes (TP=1 or TP>=2)
    tp_size = _extract_tp_size(extra_vllm_args)
    if (
        is_deepseek_v41
        and not _has_flag(extra_vllm_args, "--engram-config")
        and (vram_gb is None or vram_gb < 320.0)
    ):
        cmd.extend(["--engram-config", json.dumps({"cpu_offload": True, "use_thp": True})])
        per_rank_gib = 97.28 / max(1, tp_size)
        print(
            "[subfp4 serve] Auto-enabled `--engram-config '{\"cpu_offload\": true, \"use_thp\": true}'` "
            f"for DeepSeek-V4.1 (97.28 GiB total pinned THP host RAM = {per_rank_gib:.2f} GiB/rank @ TP={tp_size}; "
            "0.00 GiB GPU VRAM Engram).",
            flush=True,
        )

    # Auto-configure 32 GB consumer Blackwell (dedicated idle Linux RTX 5090, TP=1) compact mode for `gpt-oss-120b`
    if is_gpt_oss and tp_size == 1 and vram_gb is not None and vram_gb < 38.0:
        env.setdefault("SUBFP4_LOWMEM_LOAD", "1")
        env.setdefault("SUBFP4_SLICE_N2_2880", "1")
        env.setdefault("SUBFP4_FP8_SPINE", "1")
        env.setdefault("SUBFP4_FP8_LM_HEAD", "1")
        env.setdefault("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE", "33554432")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        if not args.no_cpu_embed:
            env.setdefault("SUBFP4_CPU_EMBED", "1")

        auto_added: List[str] = []
        if not _has_flag(extra_vllm_args, "--attention-backend") and not _has_flag(cmd, "--attention-backend"):
            cmd.extend(["--attention-backend", "TRITON_ATTN"])
            auto_added.append("--attention-backend TRITON_ATTN")
        if not _has_flag(extra_vllm_args, "--enforce-eager"):
            cmd.append("--enforce-eager")
            auto_added.append("--enforce-eager")
        if not _has_flag(extra_vllm_args, "--disable-flashinfer-autotune"):
            cmd.append("--disable-flashinfer-autotune")
            auto_added.append("--disable-flashinfer-autotune")
        if (
            not _has_flag(extra_vllm_args, "--kv-cache-memory-bytes")
            and not _has_flag(extra_vllm_args, "--kv-cache-memory")
            and not _has_flag(extra_vllm_args, "--gpu-memory-utilization")
            and not _has_flag(cmd, "--gpu-memory-utilization")
        ):
            cmd.extend(["--kv-cache-memory-bytes", "367001600"])
            auto_added.append("--kv-cache-memory-bytes 367001600")
        if not _has_flag(extra_vllm_args, "--max-model-len") and not _has_flag(cmd, "--max-model-len"):
            cmd.extend(["--max-model-len", "4096"])
            auto_added.append("--max-model-len 4096")
        if not _has_flag(extra_vllm_args, "--max-num-seqs"):
            cmd.extend(["--max-num-seqs", "16"])
            auto_added.append("--max-num-seqs 16")
        if not _has_flag(extra_vllm_args, "--max-num-batched-tokens"):
            cmd.extend(["--max-num-batched-tokens", "512"])
            auto_added.append("--max-num-batched-tokens 512")

        print(
            f"[subfp4 serve] Auto-configured 32 GB compact mode for `gpt-oss-120b` on {vram_gb:.1f} GiB GPU "
            f"(FP8 spine + N2=2880 slice + CPU embed={env.get('SUBFP4_CPU_EMBED')}; "
            f"added: {' '.join(auto_added)}).",
            flush=True,
        )

    # Security: NEVER auto-enable --trust-remote-code! Require explicit user opt-in.
    user_trusted_remote = args.trust_remote_code or _has_flag(extra_vllm_args, "--trust-remote-code")
    if args.trust_remote_code and not _has_flag(extra_vllm_args, "--trust-remote-code"):
        cmd.append("--trust-remote-code")
    elif resolved_dir is not None and not user_trusted_remote and _detect_auto_map(resolved_dir):
        print(
            "[subfp4 serve] NOTE: Checkpoint declares custom `auto_map` code in config/tokenizer_config. "
            "Automatic `--trust-remote-code` is disabled for security. If you trust this checkpoint, pass "
            "`--trust-remote-code` explicitly (and prefer pinning `--revision <commit_sha>`).",
            file=sys.stderr,
            flush=True,
        )

    if args.host and not _has_flag(extra_vllm_args, "--host"):
        cmd.extend(["--host", args.host])
    if args.port is not None and not _has_flag(extra_vllm_args, "--port"):
        cmd.extend(["--port", str(args.port)])
    cmd.extend(extra_vllm_args)
    return 0, cmd, env


def _cmd_serve(args: argparse.Namespace, extra_vllm_args: List[str]) -> int:
    rc, cmd, env = _build_serve_plan(args, extra_vllm_args)
    if rc != 0:
        return rc
    env_notes = [
        f"{k}={env[k]}"
        for k in (
            "VLLM_KV_CACHE_LAYOUT",
            "SUBFP4_E8_KV",
            "SUBFP4_E8_KV_ENABLE_APC",
            "SUBFP4_CPU_EMBED",
        )
        if k in env and env[k] != ""
    ]
    if env_notes:
        print(f"[subfp4 serve] Env: {' '.join(env_notes)}", flush=True)
    print(f"[subfp4 serve] Launching: {_redact_cmd_for_log(cmd)}", flush=True)
    if args.dry_run:
        return 0
    if os.name == "posix":
        os.execvpe(cmd[0], cmd, env)
    return int(subprocess.call(cmd, env=env))


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="subfp4",
        description=f"SubFP4 v{__version__} Blackwell Serving & Checkpoint CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_info = sub.add_parser("info", help="Show SubFP4, GPU, CUDA, and vLLM environment info")
    p_info.set_defaults(_fn=_cmd_info)

    p_ver = sub.add_parser(
        "verify",
        help="Verify a SubFP4 checkpoint directory or HuggingFace repo ID (packed_e8_v1, packed_e8_scale4_v5, muse_mixed_v2)",
    )
    p_ver.add_argument("model_dir", type=str, help="Local checkpoint directory or HuggingFace model ID")
    p_ver.add_argument("--revision", type=str, default=None, help="Optional Git revision/commit SHA for HF repo IDs")
    p_ver.add_argument(
        "--deep",
        action="store_true",
        help="Also verify finite scales, codec tables/indices, RHT sign values, and q/k/v + gate/up sign parity",
    )
    p_ver.set_defaults(_fn=_cmd_verify)

    p_srv = sub.add_parser(
        "serve",
        help="Serve a SubFP4 checkpoint via `vllm serve --quantization subfp4`",
    )
    p_srv.add_argument("model", type=str, help="Local checkpoint directory or HuggingFace model ID")
    p_srv.add_argument("--revision", type=str, default=None, help="Optional Git revision/commit SHA for reproducible HF pinning")
    p_srv.add_argument("--host", type=str, default=None, help="Bind host (forwarded to vllm serve)")
    p_srv.add_argument("--port", type=int, default=None, help="Bind port (forwarded to vllm serve)")
    p_srv.add_argument(
        "--trust-remote-code",
        action="store_true",
        default=False,
        help="Explicitly allow executing custom remote model/tokenizer code (NEVER enabled automatically)",
    )
    p_srv.add_argument(
        "--mtp",
        nargs="?",
        const=3,
        default=None,
        type=int,
        metavar="N",
        help="Enable native MTP speculative decoding (default N=3; auto-routes to DSpark on DeepSeek-V4.1)",
    )
    p_srv.add_argument(
        "--dspark",
        nargs="?",
        const=4,
        default=None,
        type=int,
        metavar="N",
        help="Enable DeepSeek-V4.1 DSpark speculative decoding (`{\"method\":\"dspark\",\"num_speculative_tokens\":N}`, default N=4)",
    )
    p_srv.add_argument(
        "--dflash",
        type=str,
        default=None,
        metavar="DRAFTER_REPO",
        help="Enable DFlash-2 block-diffusion speculative decoding with the given HF repo or local drafter dir",
    )
    p_srv.add_argument(
        "--spec-tokens",
        type=int,
        default=None,
        metavar="N",
        help="Number of speculative tokens for --dflash, --dspark, or --mtp",
    )
    p_srv.add_argument(
        "--draft-attention-backend",
        type=str,
        default=None,
        metavar="BACKEND",
        help="Optional draft attention backend override for --dflash (e.g. FLASHINFER or TRITON_ATTN)",
    )
    p_srv.add_argument(
        "--cpu-embed",
        action="store_true",
        help="Offload input token embedding to pinned CPU RAM (0 GB GPU VRAM; UVA zero-copy CUDA-Graph safe on Blackwell)",
    )
    p_srv.add_argument(
        "--no-cpu-embed",
        action="store_true",
        help="Disable automatic pinned CPU input-embedding offload on <=36 GB GPUs",
    )
    p_srv.add_argument(
        "--fp8-spine",
        action="store_true",
        help="Quantize unquantized spine (lm_head + embed_tokens on dense models; attn + lm_head on gpt-oss) to compact per-row FP8 E4M3",
    )
    p_srv.add_argument(
        "--fp8-lm-head",
        action="store_true",
        help="Quantize lm_head to compact per-row FP8 E4M3 on load (halves lm_head VRAM with zero checkpoint rewrite)",
    )
    p_srv.add_argument(
        "--fp8-embed",
        action="store_true",
        help="Quantize input embed_tokens to ON-GPU per-row FP8 E4M3 on load (halves embed VRAM with 100%% all-GPU execution)",
    )
    p_srv.add_argument(
        "--e8-w2a8",
        action="store_true",
        help="Use native Blackwell W2A8 (`kind::mxf8f6f4` FP8 E4M3 x FP4 E2M1) E8 Tensor Cores + exact GEMV small-batch decode (eliminates W2A4 activation loss at Tensor Core speed)",
    )
    p_srv.add_argument(
        "--e8-w2a16",
        action="store_true",
        help="Use exact W2A16 E8 execution (E8_GEMV for B<=4 + <=64 MiB tiled e8_dequant->BF16 matmul for B>4) to eliminate W2A4 activation error on long contexts",
    )
    p_srv.add_argument(
        "--e8-kv",
        type=str,
        choices=["e8_k4v2", "e8_k2v2_qjl", "e8_k2v2_gt"],
        default=None,
        help="Enable zero-spill multi-arch 2-Bit E8-KV cache (`e8_k4v2`, `e8_k2v2_qjl`, or `e8_k2v2_gt`; supports HEAD_DIM in {64, 128, 256} and up to 1M context on SubFP4 or stock HF models)",
    )
    p_srv.add_argument(
        "--coding-agent",
        action="store_true",
        default=False,
        help="1-command long-context coding-agent preset: auto-enables E8-KV (`e8_k4v2` default), APC (`SUBFP4_E8_KV_ENABLE_APC=1`), HND layout, block-size 128, TRITON_ATTN, gpu-memory-utilization 0.80, CPU embed offload (SubFP4 checkpoints), and auto-tool-choice + model parsers",
    )
    p_srv.add_argument(
        "--ctx",
        type=int,
        default=None,
        metavar="TOKENS",
        help="Shorthand for `--max-model-len TOKENS` (e.g. `--ctx 262144` or `--ctx 1048576`)",
    )
    p_srv.add_argument(
        "--pad-k3072",
        action="store_true",
        help="Pad gpt-oss-120b K: 2944->3072 at load time to unlock W2A4 Tensor Cores on B300/48+ GB GPUs",
    )
    p_srv.add_argument(
        "--engram-stream-dir",
        type=str,
        default=None,
        metavar="DIR",
        help="Optional override directory for DeepSeek-V4.1 parallel `os.pread` Engram streaming (auto-detected from model dir by default)",
    )
    p_srv.add_argument("--skip-verify", action="store_true", help="Skip pre-flight checkpoint verification")
    p_srv.add_argument("--dry-run", action="store_true", help="Print resolved redacted vllm serve command and exit")

    args, extra = parser.parse_known_args(argv)
    if args.command == "serve":
        return _cmd_serve(args, extra)
    if extra:
        parser.error(f"Unrecognized arguments: {' '.join(extra)}")
    return int(args._fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
