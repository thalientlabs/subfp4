"""
SubFP4 v0.5.3 Portable HuggingFace Checkpoint Format (`packed_e8_v1`)
=====================================================================
Architecture-portable pre-packed `E8-SubFP4` (`E8-E2M1-1KB-RM13`) HuggingFace safetensors
exporter, shared local/Hub snapshot resolver, verifier, and flagship fleet converters.

ONE exported `packed_e8_v1` checkpoint boots with **ZERO BF16 OOM** on BOTH:
  - Consumer Blackwell (`RTX 5090 sm_120a`)
  - Datacenter Blackwell (`NVIDIA B300 sm_103a`)

Schema (`packed_e8_v1`):
  - `config.json`: HF config + `"quantization_config"` (`quant_method: "subfp4"`, `mode: "e8"`,
    `format: "packed_e8_v1"`, `codebook: "E8-E2M1-1KB-RM13"`, `group_size: 128`,
    `scale_dtype: "ue4m3"`, `apply_rht128: true`, `act_bits: 4`, `ignored_layers: [...]`).
  - `subfp4_config.json`: mirror of `quantization_config`.
  - Dense Linear (`{prefix}`):
      `{prefix}.e8_codes` (`uint16` `[N, K//8]`),
      `{prefix}.e8_scales` (`uint8` `[N, K//gs]`, UE4M3),
      `{prefix}.e8_alpha_row` (`float32` `[N]`),
      `{prefix}.e8_rht_signs` (`int8` `[K]`, `{-1, +1}`, shared across `q/k/v` & `gate/up`).
  - MoE Experts (`{prefix}`, e.g. `model.layers.0.mlp.experts`):
      `{prefix}.w13_e8_codes` (`uint16` `[E, 2*I, D//8]`),
      `{prefix}.w13_e8_scales` (`uint8` `[E, 2*I, D//gs]`),
      `{prefix}.w13_e8_alpha_row` (`float32` `[E, 2*I]`),
      `{prefix}.w13_e8_rht_signs` (`int8` `[D]`),
      `{prefix}.w2_e8_codes` (`uint16` `[E, D, I//8]`),
      `{prefix}.w2_e8_scales` (`uint8` `[E, D, I//gs]`),
      `{prefix}.w2_e8_alpha_row` (`float32` `[E, D]`),
      `{prefix}.w2_e8_rht_signs` (`int8` `[I]`).
"""
from __future__ import annotations

import gc
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file as _st_save_file

PACKED_E8_FORMAT = "packed_e8_v1"
PACKED_E8_SCALE4_V5_FORMAT = "packed_e8_scale4_v5"
PACKED_MUSE_MIXED_V2_FORMAT = "muse_mixed_v2"
CANONICAL_CODEBOOK = "E8-E2M1-1KB-RM13"

TOKENIZER_FILENAMES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
    "chat_template.jinja",
    "chat_template.json",
    "generation_config.json",
    "tokenizer.model",
)

LEGAL_FILENAMES = (
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "NOTICE",
    "NOTICE.md",
    "NOTICE.txt",
    "USAGE_POLICY",
    "USAGE_POLICY.md",
    "USAGE_POLICY.txt",
)

_CONFIG_ONLY_PATTERNS = (
    "config.json",
    "subfp4_config.json",
    "quantize_config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "model.safetensors.index.json",
    "LICENSE",
    "LICENSE.*",
    "NOTICE",
    "NOTICE.*",
    "USAGE_POLICY",
    "USAGE_POLICY.*",
)


def is_hf_repo_id(model_ref: str | Path) -> bool:
    """Return True if `model_ref` looks like a Hugging Face repository ID rather than a local filesystem path."""
    s = str(model_ref).strip()
    if not s:
        return False
    p = Path(s).expanduser()
    if p.exists():
        return False
    if s.startswith(("/", "./", "../", "~\\", "~/", ".\\", "..\\")):
        return False
    if len(s) >= 2 and s[1] == ":" and s[0].isalpha():  # Windows drive path
        return False
    if "\\" in s:
        return False
    parts = s.split("/")
    if len(parts) not in (1, 2):
        return False
    return all(bool(part) and part not in (".", "..") for part in parts)


def resolve_model_dir(
    model_ref: str | Path,
    *,
    revision: Optional[str] = None,
    config_only: bool = False,
    local_files_only: bool = False,
) -> Tuple[Path, bool]:
    """
    Shared local/HuggingFace snapshot resolver used by BOTH `subfp4 verify` and `subfp4 serve`.

    Returns `(resolved_local_dir, is_from_hub)`:
      - If `model_ref` is an existing local directory, returns `(Path(model_ref).resolve(), False)`.
      - If `model_ref` is a Hugging Face repo ID (e.g. `ThalientLabs/Muse-Glimmer-1.5-30B-E8-SubFP4`),
        resolves it via `huggingface_hub.snapshot_download` (honoring `--revision <sha>` for
        reproducible pinning). With `config_only=True`, fetches only lightweight config/index/legal
        metadata files without pulling multi-GB weight shards.
    """
    raw = str(model_ref).strip()
    local_p = Path(raw).expanduser()
    if local_p.is_dir():
        return local_p.resolve(), False

    if not is_hf_repo_id(raw):
        raise FileNotFoundError(f"Checkpoint directory not found: {raw}")

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            f"Cannot resolve Hugging Face repository {raw!r}: `huggingface_hub>=2.0,<3.0` is not installed. "
            f"Install with `pip install 'subfp4[serve]'` or `pip install 'huggingface_hub>=2.0,<3.0'`."
        ) from exc

    dl_kwargs: Dict[str, Any] = {
        "repo_id": raw,
        "revision": revision,
        "local_files_only": local_files_only,
    }
    if config_only:
        dl_kwargs["allow_patterns"] = list(_CONFIG_ONLY_PATTERNS)

    snap_dir = snapshot_download(**dl_kwargs)
    return Path(snap_dir).resolve(), True


def _is_fuse_cache_path(path: Path) -> bool:
    return str(path).startswith("/cache/") or str(path) == "/cache"


def copy_file_chunked_safe(
    src: str | Path,
    dst: str | Path,
    chunk_mb: int = 16,
    max_retries: int = 6,
) -> int:
    """S3-FUSE-safe chunked file copy with retry/backoff (NEVER `os.replace`, `shutil.copy2`, or `chmod` on `/cache`)."""
    src_p, dst_p = Path(src), Path(dst)
    expected = int(src_p.stat().st_size)
    chunk_bytes = chunk_mb * 1024 * 1024
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            total = 0
            with open(src_p, "rb") as fs, open(dst_p, "wb") as fd:
                while True:
                    buf = fs.read(chunk_bytes)
                    if not buf:
                        break
                    fd.write(buf)
                    total += len(buf)
                fd.flush()
            if total == expected:
                return total
            raise OSError(f"Short write to {dst_p}: wrote {total} != expected {expected}")
        except OSError as exc:
            last_exc = exc
            try:
                if dst_p.exists():
                    dst_p.unlink()
            except OSError:
                pass
            time.sleep(min(2.0 * attempt, 12.0))
    raise RuntimeError(f"copy_file_chunked_safe failed after {max_retries} attempts for {dst_p}: {last_exc}")


def write_bytes_chunked_safe(
    data: bytes,
    dst: str | Path,
    chunk_mb: int = 16,
    max_retries: int = 6,
) -> int:
    dst_p = Path(dst)
    chunk_bytes = chunk_mb * 1024 * 1024
    last_exc: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        try:
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            total = 0
            with open(dst_p, "wb") as fd:
                for off in range(0, len(data), chunk_bytes):
                    chunk = data[off : off + chunk_bytes]
                    fd.write(chunk)
                    total += len(chunk)
                fd.flush()
            if total == len(data):
                return total
            raise OSError(f"Short write to {dst_p}: {total} != {len(data)}")
        except OSError as exc:
            last_exc = exc
            try:
                if dst_p.exists():
                    dst_p.unlink()
            except OSError:
                pass
            time.sleep(min(2.0 * attempt, 12.0))
    raise RuntimeError(f"write_bytes_chunked_safe failed for {dst_p}: {last_exc}")


def write_json_chunked_safe(obj: Any, dst: str | Path) -> int:
    payload = (json.dumps(obj, indent=2, sort_keys=False) + "\n").encode("utf-8")
    return write_bytes_chunked_safe(payload, dst)


def save_safetensors_chunked_safe(
    tensors: Dict[str, torch.Tensor],
    dst: str | Path,
    metadata: Optional[Dict[str, str]] = None,
    chunk_mb: int = 16,
) -> int:
    """
    Save tensors to safetensors; when targeting `/cache/...`, writes to local temp file first
    and streams `16 MB` chunks to `/cache` so S3-FUSE never sees random seeks or `os.replace`.
    """
    dst_p = Path(dst)
    seen_ptrs: set[int] = set()
    clean_tensors: Dict[str, torch.Tensor] = {}
    for k, v in tensors.items():
        t = v.detach().cpu().contiguous()
        ptr = int(t.data_ptr())
        if ptr in seen_ptrs:
            t = t.clone()
            ptr = int(t.data_ptr())
        seen_ptrs.add(ptr)
        clean_tensors[k] = t
    meta = {"format": "pt", "subfp4_format": PACKED_E8_FORMAT}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})

    if not _is_fuse_cache_path(dst_p):
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        _st_save_file(clean_tensors, str(dst_p), metadata=meta)
        return int(dst_p.stat().st_size)

    with tempfile.TemporaryDirectory(prefix="subfp4_st_") as td:
        local_tmp = Path(td) / dst_p.name
        _st_save_file(clean_tensors, str(local_tmp), metadata=meta)
        nbytes = copy_file_chunked_safe(local_tmp, dst_p, chunk_mb=chunk_mb)
    return nbytes


def make_rht_signs_i8(dim: int, seed: int) -> torch.Tensor:
    """Exact CPU deterministic `int8` `{-1, +1}` RHT_128 sign vector matching Qwen4 & GLM-5.3 solvers."""
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    return (torch.randint(0, 2, (int(dim),), generator=g, dtype=torch.int8) * 2 - 1).contiguous()


def build_quantization_config(
    *,
    group_size: int = 128,
    apply_rht128: bool = True,
    act_bits: int = 4,
    ignored_layers: Optional[List[str]] = None,
    quantize_linear: bool = True,
    quantize_moe: bool = True,
    moe_clamp_limit: Optional[float] = None,
) -> Dict[str, Any]:
    qcfg: Dict[str, Any] = {
        "quant_method": "subfp4",
        "mode": "e8",
        "format": PACKED_E8_FORMAT,
        "codebook": CANONICAL_CODEBOOK,
        "group_size": int(group_size),
        "scale_dtype": "ue4m3",
        "apply_rht128": bool(apply_rht128),
        "act_bits": int(act_bits),
        "ignored_layers": list(ignored_layers if ignored_layers is not None else ["lm_head", "embed_tokens"]),
    }
    if not quantize_linear:
        qcfg["quantize_linear"] = False
    if not quantize_moe:
        qcfg["quantize_moe"] = False
    if moe_clamp_limit is not None:
        qcfg["moe_clamp_limit"] = float(moe_clamp_limit)
    return qcfg


def copy_tokenizer_files(src_dir: str | Path, dst_dir: str | Path) -> List[str]:
    src_p, dst_p = Path(src_dir), Path(dst_dir)
    copied: List[str] = []
    for sp in sorted(src_p.iterdir()):
        if sp.is_file():
            if (
                sp.name in TOKENIZER_FILENAMES
                or sp.name in LEGAL_FILENAMES
                or sp.suffix in (".py", ".tiktoken", ".bpe", ".model", ".vocab", ".jinja")
            ):
                if sp.name not in copied:
                    copy_file_chunked_safe(sp, dst_p / sp.name)
                    copied.append(sp.name)
        elif sp.is_dir() and sp.name == "encoding":
            # Preserve nested upstream encoding packages (e.g. DeepSeek-V4.1 `encoding/`)
            for sub_f in sorted(sp.rglob("*")):
                if not sub_f.is_file():
                    continue
                rel = sub_f.relative_to(src_p)
                if any(part == "__pycache__" or part.startswith(".") for part in rel.parts):
                    continue
                copy_file_chunked_safe(sub_f, dst_p / rel)
                copied.append(rel.as_posix())
    # If tokenizer_config.json references custom auto_map without local .py files, strip auto_map cleanly
    tc_p = dst_p / "tokenizer_config.json"
    if tc_p.exists():
        try:
            tc = json.loads(tc_p.read_text(encoding="utf-8"))
            if "auto_map" in tc and not any(dst_p.glob("*.py")):
                tc.pop("auto_map", None)
                write_json_chunked_safe(tc, tc_p)
        except Exception:
            pass
    return copied


def export_e8_checkpoint(
    out_dir: str | Path,
    hf_config: Dict[str, Any],
    tensors: Dict[str, torch.Tensor],
    quantization_config: Dict[str, Any],
    tokenizer_src_dir: Optional[str | Path] = None,
    shard_max_gb: float = 4.5,
    extra_weight_map: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Export a portable `packed_e8_v1` HuggingFace checkpoint directory with sharded safetensors,
    embedded `config.json["quantization_config"]`, mirrored `subfp4_config.json`, and tokenizer files.
    """
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    cfg = dict(hf_config)
    cfg["quantization_config"] = dict(quantization_config)
    write_json_chunked_safe(cfg, out_p / "config.json")
    write_json_chunked_safe(quantization_config, out_p / "subfp4_config.json")

    if tokenizer_src_dir is not None:
        copy_tokenizer_files(tokenizer_src_dir, out_p)

    max_bytes = int(shard_max_gb * (1024**3))
    shards: List[Dict[str, torch.Tensor]] = []
    cur: Dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0
    for name, tensor in tensors.items():
        t_bytes = int(tensor.numel()) * int(tensor.element_size())
        if cur and (cur_bytes + t_bytes > max_bytes):
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[name] = tensor
        cur_bytes += t_bytes
        total_bytes += t_bytes
    if cur:
        shards.append(cur)

    weight_map: Dict[str, str] = dict(extra_weight_map or {})
    if len(shards) == 1 and not extra_weight_map:
        fname = "model.safetensors"
        save_safetensors_chunked_safe(shards[0], out_p / fname)
        for k in shards[0]:
            weight_map[k] = fname
    else:
        n_shards = len(shards)
        for idx, shard_dict in enumerate(shards, start=1):
            fname = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            save_safetensors_chunked_safe(shard_dict, out_p / fname)
            for k in shard_dict:
                weight_map[k] = fname
        index_obj = {
            "metadata": {
                "total_size": total_bytes,
                "subfp4_format": PACKED_E8_FORMAT,
            },
            "weight_map": weight_map,
        }
        write_json_chunked_safe(index_obj, out_p / "model.safetensors.index.json")

    return {
        "out_dir": str(out_p),
        "num_shards": len(shards),
        "num_tensors": len(weight_map),
        "total_weight_gb": round(total_bytes / 1e9, 4),
    }


def verify_e8_checkpoint(
    model_dir: str | Path,
    deep_check: bool = False,
    revision: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Verify a `packed_e8_v1` HuggingFace checkpoint directory OR HuggingFace Hub repository ID
    against the locked schema contract (resolving HF repo IDs via `resolve_model_dir`).
    """
    source_ref = str(model_dir)
    try:
        mdir, resolved_from_hub = resolve_model_dir(model_dir, revision=revision, config_only=False)
    except Exception as exc:
        return {
            "ok": False,
            "source_model_ref": source_ref,
            "revision": revision,
            "errors": [f"Failed to resolve checkpoint {source_ref!r}: {exc}"],
        }
    errors: List[str] = []
    warnings: List[str] = []

    cfg_p = mdir / "config.json"
    sf4_p = mdir / "subfp4_config.json"
    if not cfg_p.exists():
        return {
            "ok": False,
            "source_model_ref": source_ref,
            "model_dir": str(mdir),
            "resolved_from_hub": resolved_from_hub,
            "revision": revision,
            "errors": [f"Missing config.json in {mdir}"],
        }

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        errors.append("config.json missing 'quantization_config' dict")
        qcfg = {}

    if not sf4_p.exists():
        warnings.append("Missing subfp4_config.json mirror (recommended)")
    else:
        sf4_cfg = json.loads(sf4_p.read_text(encoding="utf-8"))
        if sf4_cfg != qcfg:
            warnings.append("subfp4_config.json differs slightly from config.json['quantization_config']")

    fmt_val = str(qcfg.get("format", ""))
    is_scale4_v5 = fmt_val == PACKED_E8_SCALE4_V5_FORMAT
    is_mixed_v2 = fmt_val == PACKED_MUSE_MIXED_V2_FORMAT
    if is_mixed_v2:
        if qcfg.get("quant_method") not in ("subfp4", "subfp4_e8"):
            errors.append(
                f"quant_method must be 'subfp4' or 'subfp4_e8' for {PACKED_MUSE_MIXED_V2_FORMAT}, "
                f"got {qcfg.get('quant_method')!r}"
            )
        lv4 = qcfg.get("scale4_levels")
        if not isinstance(lv4, (list, tuple)) or len(lv4) != 4:
            errors.append(f"scale4_levels must be a 4-float list, got {lv4!r}")
    elif is_scale4_v5:
        if qcfg.get("quant_method") not in ("subfp4", "subfp4_e8", "subfp4_muse_v5"):
            errors.append(
                f"quant_method must be 'subfp4', 'subfp4_e8', or 'subfp4_muse_v5' for {PACKED_E8_SCALE4_V5_FORMAT}, "
                f"got {qcfg.get('quant_method')!r}"
            )
        if qcfg.get("mode") not in ("e8", "e8_scale4"):
            errors.append(f"mode must be 'e8' or 'e8_scale4', got {qcfg.get('mode')!r}")
        lv4 = qcfg.get("scale4_levels")
        if not isinstance(lv4, (list, tuple)) or len(lv4) != 4:
            errors.append(f"scale4_levels must be a 4-float list, got {lv4!r}")
    else:
        if qcfg.get("quant_method") not in ("subfp4", "subfp4_e8"):
            errors.append(f"quant_method must be 'subfp4' or 'subfp4_e8', got {qcfg.get('quant_method')!r}")
        if qcfg.get("mode") != "e8":
            errors.append(f"mode must be 'e8', got {qcfg.get('mode')!r}")
        if fmt_val != PACKED_E8_FORMAT:
            errors.append(f"format must be {PACKED_E8_FORMAT!r}, got {qcfg.get('format')!r}")
        if str(qcfg.get("scale_dtype", "")).lower() != "ue4m3":
            errors.append(f"scale_dtype must be 'ue4m3', got {qcfg.get('scale_dtype')!r}")
    if qcfg.get("codebook") != CANONICAL_CODEBOOK:
        errors.append(f"codebook must be {CANONICAL_CODEBOOK!r}, got {qcfg.get('codebook')!r}")
    gs = int(qcfg.get("group_size", 16 if (is_scale4_v5 or is_mixed_v2) else 128))
    if gs not in (16, 128):
        errors.append(f"group_size must be 16 or 128, got {gs}")
    apply_rht128 = bool(qcfg.get("apply_rht128", True))
    spine_mxfp8 = bool(qcfg.get("spine_mxfp8", False))
    mxfp4_layers = frozenset(int(x) for x in (qcfg.get("mxfp4_layers") or ()))
    e8_gs16_layers = frozenset(int(x) for x in (qcfg.get("e8_gs16_layers") or ()))
    e8_w2_gs16_layers = frozenset(int(x) for x in (qcfg.get("e8_w2_gs16_layers") or ()))

    idx_p = mdir / "model.safetensors.index.json"
    single_p = mdir / "model.safetensors"
    shard_files: List[Path] = []
    if idx_p.exists():
        idx = json.loads(idx_p.read_text(encoding="utf-8"))
        wmap = idx.get("weight_map", {})
        uniq_files = sorted(set(wmap.values()))
        for rf in uniq_files:
            fp = mdir / rf
            if not fp.exists():
                errors.append(f"Missing shard referenced by index: {rf}")
            else:
                shard_files.append(fp)
    elif single_p.exists():
        shard_files.append(single_p)
    else:
        errors.append("Neither model.safetensors.index.json nor model.safetensors found")

    tensor_meta: Dict[str, Tuple[Tuple[int, ...], str, Path]] = {}
    total_bytes = 0
    e8_bytes = 0
    mxfp4_bytes = 0
    spine_bytes = 0
    dtype_bytes = {
        "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1, "F4": 1,
        "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
        "U32": 4, "I32": 4, "F32": 4,
        "U64": 8, "I64": 8, "F64": 8,
    }

    import re as _re
    _layer_re = _re.compile(r"(?:^|\.)layers\.(\d+)\.")
    _mxfp4_exp_re = _re.compile(r"(?:^|\.)layers\.(\d+)\.(?:ffn|mlp)\.experts\.(\d+)\.w[123]\.(?:weight|scale|weight_scale)$")
    mxfp4_layers_seen: set[int] = set()

    import struct as _struct

    for sf in shard_files:
        try:
            with open(sf, "rb") as fh:
                hdr_len_b = fh.read(8)
                if len(hdr_len_b) != 8:
                    raise EOFError("Short safetensors header length")
                (hdr_len,) = _struct.unpack("<Q", hdr_len_b)
                hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                shp = tuple(int(x) for x in info["shape"])
                dt = str(info["dtype"])
                tensor_meta[k] = (shp, dt, sf)
                nel = 1
                for d in shp:
                    nel *= d
                nb = nel * dtype_bytes.get(dt, 2)
                total_bytes += nb
                if any(s in k for s in (".e8_", ".w13_e8_", ".w2_e8_", ".trellis_")):
                    e8_bytes += nb
                else:
                    mm = _mxfp4_exp_re.search(k)
                    if mm is not None:
                        mxfp4_bytes += nb
                        mxfp4_layers_seen.add(int(mm.group(1)))
                    else:
                        spine_bytes += nb
        except Exception as exc:
            errors.append(f"Failed reading safetensors {sf.name}: {exc}")

    # Validate every E8 dense and MoE group
    dense_codes = [k for k in tensor_meta if k.endswith(".e8_codes")]
    moe_w13_codes = [k for k in tensor_meta if k.endswith(".w13_e8_codes")]
    moe_w2_codes = [k for k in tensor_meta if k.endswith(".w2_e8_codes")]

    def _resolve_proj_gs(base: str, tag: str, is_moe: bool) -> int:
        if not is_moe:
            return gs
        if base.startswith("mtp."):
            return int(qcfg.get("dspark_group_size", gs))
        lm = _layer_re.search(base + ".")
        if lm is None:
            return gs
        lidx = int(lm.group(1))
        if lidx in e8_gs16_layers:
            return 16
        if tag == "w2_" and lidx in e8_w2_gs16_layers:
            return 16
        return gs

    def _check_group(base: str, tag: str, is_moe: bool) -> None:
        ck = f"{base}.{tag}e8_codes"
        sk = f"{base}.{tag}e8_scales_idx4" if (is_scale4_v5 or is_mixed_v2) else f"{base}.{tag}e8_scales"
        ak = f"{base}.{tag}e8_alpha_row"
        rk = f"{base}.{tag}e8_rht_signs"
        eff_gs = _resolve_proj_gs(base, tag, is_moe)

        c_shp, c_dt, _ = tensor_meta[ck]
        if c_dt not in ("U16", "I16"):
            errors.append(f"{ck}: expected U16/I16, got {c_dt}")
        exp_ndim = 3 if is_moe else 2
        if len(c_shp) != exp_ndim:
            errors.append(f"{ck}: expected {exp_ndim}D, got {c_shp}")
            return
        lead = c_shp[:-2]
        N, K8 = c_shp[-2], c_shp[-1]
        K = K8 * 8
        if N % 64 != 0 or K % 128 != 0:
            errors.append(f"{ck}: invalid E8 dims N={N}, K={K} (need N%64==0, K%128==0)")

        if sk not in tensor_meta:
            errors.append(f"Missing {sk}")
        else:
            s_shp, s_dt, _ = tensor_meta[sk]
            if is_scale4_v5 or is_mixed_v2:
                if s_dt not in ("U16", "I16"):
                    errors.append(f"{sk}: expected U16/I16, got {s_dt}")
                if s_shp != (*lead, N, K // 128):
                    errors.append(f"{sk}: expected {(*lead, N, K // 128)}, got {s_shp}")
            else:
                if s_dt != "U8":
                    errors.append(f"{sk}: expected U8, got {s_dt}")
                if s_shp != (*lead, N, K // eff_gs):
                    errors.append(f"{sk}: expected {(*lead, N, K // eff_gs)}, got {s_shp}")

        if ak not in tensor_meta:
            errors.append(f"Missing {ak}")
        else:
            a_shp, a_dt, _ = tensor_meta[ak]
            if a_dt != "F32":
                errors.append(f"{ak}: expected F32, got {a_dt}")
            if a_shp != (*lead, N):
                errors.append(f"{ak}: expected {(*lead, N)}, got {a_shp}")

        if apply_rht128:
            if rk not in tensor_meta:
                errors.append(f"Missing {rk} (apply_rht128=True)")
            else:
                r_shp, r_dt, _ = tensor_meta[rk]
                if r_dt != "I8":
                    errors.append(f"{rk}: expected I8, got {r_dt}")
                valid_r_shapes = ((K,), (*lead, K)) if is_moe else ((K,),)
                if r_shp not in valid_r_shapes:
                    errors.append(f"{rk}: expected one of {valid_r_shapes}, got {r_shp}")

        if is_mixed_v2 and not is_moe:
            t16_k = f"{base}.e8_table16"
            r8_k = f"{base}.e8_res8_codes"
            bt_k = f"{base}.e8_beta_row"
            has_t16 = t16_k in tensor_meta
            has_res = (r8_k in tensor_meta) or (bt_k in tensor_meta)
            if has_t16 and has_res:
                errors.append(f"{base}: ambiguous codec (both e8_table16 and e8_res24 tensors present)")
            elif has_t16:
                t_shp, t_dt, _ = tensor_meta[t16_k]
                if t_dt != "U8" or t_shp != (4, 4):
                    errors.append(f"{t16_k}: expected U8 (4, 4), got {t_dt} {t_shp}")
            elif has_res:
                if r8_k not in tensor_meta:
                    errors.append(f"Missing {r8_k} for e8_res24 layer {base}")
                else:
                    r8_shp, r8_dt, _ = tensor_meta[r8_k]
                    if r8_dt != "U8" or r8_shp != (N, K // 8):
                        errors.append(f"{r8_k}: expected U8 {(N, K // 8)}, got {r8_dt} {r8_shp}")
                if bt_k not in tensor_meta:
                    errors.append(f"Missing {bt_k} for e8_res24 layer {base}")
                else:
                    b_shp, b_dt, _ = tensor_meta[bt_k]
                    if b_dt != "F32" or b_shp != (N,):
                        errors.append(f"{bt_k}: expected F32 {(N,)}, got {b_dt} {b_shp}")
            else:
                errors.append(f"{base}: missing e8_table16 or e8_res8_codes/e8_beta_row for muse_mixed_v2")

    for ck in dense_codes:
        _check_group(ck[: -len(".e8_codes")], "", is_moe=False)
    for ck in moe_w13_codes:
        _check_group(ck[: -len(".w13_e8_codes")], "w13_", is_moe=True)
    for ck in moe_w2_codes:
        _check_group(ck[: -len(".w2_e8_codes")], "w2_", is_moe=True)

    goss_pad = qcfg.get("gpt_oss_padding")
    if isinstance(goss_pad, dict) and goss_pad.get("has_expert_bias", False):
        for ck in moe_w13_codes:
            base = ck[: -len(".w13_e8_codes")]
            for bkey in (f"{base}.w13_bias", f"{base}.w2_bias"):
                if bkey not in tensor_meta:
                    errors.append(f"Missing {bkey} (gpt_oss_padding.has_expert_bias=True)")

    codec_counts: Dict[str, int] = {}
    gpu_text_bytes = 0
    embed_bytes = 0
    vision_bytes = 0
    lm_head_bytes = 0

    if is_scale4_v5 or is_mixed_v2:
        q8_weights = [k for k in tensor_meta if k.endswith(".q8_weight")]
        for qk in q8_weights:
            base_q = qk[: -len(".q8_weight")]
            qs = f"{base_q}.q8_scales"
            w_shp, w_dt, _ = tensor_meta[qk]
            if w_dt != "I8" or len(w_shp) != 2 or w_shp[1] % 32 != 0:
                errors.append(f"{qk}: expected 2D I8 with K%32==0, got {w_dt} {w_shp}")
            if qs not in tensor_meta:
                errors.append(f"Missing {qs}")
            else:
                s_shp, s_dt, _ = tensor_meta[qs]
                if s_dt != "F16" or s_shp != (w_shp[0], w_shp[1] // 32):
                    errors.append(f"{qs}: expected F16 {(w_shp[0], w_shp[1] // 32)}, got {s_dt} {s_shp}")
        if is_scale4_v5 and qcfg.get("lm_head_format") == "nvfp4_gs16_r64_archead":
            for suffix in ("nvfp4_q_packed", "nvfp4_scales", "nvfp4_alpha", "nvfp4_lr_A", "nvfp4_lr_B"):
                if not any(k.endswith(f".{suffix}") or k == suffix for k in tensor_meta):
                    errors.append(f"Missing NVFP4+r64 lm_head tensor ending with .{suffix}")

    trellis_weights_keys: List[str] = []
    if is_mixed_v2:
        trellis_weights_keys = [k for k in tensor_meta if k.endswith(".trellis_weights")]
        for tk in trellis_weights_keys:
            base_t = tk[: -len(".trellis_weights")]
            tw_shp, tw_dt, _ = tensor_meta[tk]
            if tw_dt not in ("I32", "U32") or len(tw_shp) != 5 or tw_shp[2:] != (4, 32, 4):
                errors.append(f"{tk}: expected 5D I32/U32 [N/64, K/128, 4, 32, 4], got {tw_dt} {tw_shp}")
                continue
            N_t, K_t = tw_shp[0] * 64, tw_shp[1] * 128
            ak_t = f"{base_t}.trellis_alpha_row"
            rk_t = f"{base_t}.trellis_rht_signs"
            if ak_t not in tensor_meta:
                errors.append(f"Missing {ak_t}")
            else:
                a_shp, a_dt, _ = tensor_meta[ak_t]
                if a_dt != "F32" or a_shp != (N_t,):
                    errors.append(f"{ak_t}: expected F32 {(N_t,)}, got {a_dt} {a_shp}")
            if apply_rht128:
                if rk_t not in tensor_meta:
                    errors.append(f"Missing {rk_t}")
                else:
                    r_shp, r_dt, _ = tensor_meta[rk_t]
                    if r_dt != "I8" or r_shp != (K_t,):
                        errors.append(f"{rk_t}: expected I8 {(K_t,)}, got {r_dt} {r_shp}")

        # Validate compact `e8_hot_nvfp4_r64` lm_head when declared
        if qcfg.get("lm_head_format") == "e8_hot_nvfp4_r64":
            req_head = (
                "lm_head.hot_row_ids",
                "lm_head.hot_nvfp4_q_packed",
                "lm_head.hot_nvfp4_scales",
                "lm_head.hot_nvfp4_alpha",
                "lm_head.cold_e8_codes",
                "lm_head.cold_e8_scales",
                "lm_head.cold_e8_alpha",
                "lm_head.cold_rht_signs",
                "lm_head.lr_A",
                "lm_head.lr_B",
            )
            missing_h = [hk for hk in req_head if hk not in tensor_meta]
            for hk in missing_h:
                errors.append(f"Missing compact lm_head tensor {hk}")
            if not missing_h:
                n_hot = int(tensor_meta["lm_head.hot_row_ids"][0][0])
                n_cold = int(tensor_meta["lm_head.cold_e8_codes"][0][0])
                K_h = int(tensor_meta["lm_head.cold_e8_codes"][0][1]) * 8
                V_h = n_hot + n_cold
                exp_specs = [
                    ("lm_head.hot_row_ids", (n_hot,), ("I32",)),
                    ("lm_head.hot_nvfp4_q_packed", (n_hot, K_h // 2), ("U8",)),
                    ("lm_head.hot_nvfp4_scales", (n_hot, K_h // 16), ("U8",)),
                    ("lm_head.hot_nvfp4_alpha", (n_hot,), ("F32",)),
                    ("lm_head.cold_e8_codes", (n_cold, K_h // 8), ("U16", "I16")),
                    ("lm_head.cold_e8_scales", (n_cold, K_h // 16), ("U8",)),
                    ("lm_head.cold_e8_alpha", (n_cold,), ("F32",)),
                    ("lm_head.cold_rht_signs", (K_h,), ("I8",)),
                ]
                for hk, e_shp, e_dts in exp_specs:
                    g_shp, g_dt, _ = tensor_meta[hk]
                    if g_dt not in e_dts or g_shp != e_shp:
                        errors.append(f"{hk}: expected {e_dts} {e_shp}, got {g_dt} {g_shp}")
                lrA_shp, lrA_dt, _ = tensor_meta["lm_head.lr_A"]
                lrB_shp, lrB_dt, _ = tensor_meta["lm_head.lr_B"]
                exp_rank = int(qcfg.get("lm_head_rank", lrA_shp[1] if len(lrA_shp) == 2 else 64))
                if lrA_dt != "BF16" or lrA_shp != (V_h, exp_rank):
                    errors.append(f"lm_head.lr_A: expected BF16 {(V_h, exp_rank)}, got {lrA_dt} {lrA_shp}")
                if lrB_dt != "BF16" or lrB_shp != (exp_rank, K_h):
                    errors.append(f"lm_head.lr_B: expected BF16 {(exp_rank, K_h)}, got {lrB_dt} {lrB_shp}")

        # Validate codec manifest consistency against actual tensors
        manifest_codecs = qcfg.get("codec_layers") or {}
        if isinstance(manifest_codecs, dict):
            for codec_name, sub_map in manifest_codecs.items():
                if not isinstance(sub_map, dict):
                    continue
                for subpath, layer_ids in sub_map.items():
                    if not isinstance(layer_ids, (list, tuple)):
                        continue
                    for li in layer_ids:
                        cands = (
                            f"model.language_model.layers.{int(li)}.{subpath}",
                            f"model.layers.{int(li)}.{subpath}",
                        )
                        if codec_name == "trellis_l14":
                            if not any(f"{b}.trellis_weights" in tensor_meta for b in cands):
                                errors.append(f"Manifest declares trellis_l14 at layer {li} {subpath}, missing trellis_weights")
                        elif codec_name == "e8_res24":
                            if not any(f"{b}.e8_res8_codes" in tensor_meta for b in cands):
                                errors.append(f"Manifest declares e8_res24 at layer {li} {subpath}, missing e8_res8_codes")
                        elif codec_name == "e8_table16":
                            if not any(f"{b}.e8_table16" in tensor_meta for b in cands):
                                errors.append(f"Manifest declares e8_table16 at layer {li} {subpath}, missing e8_table16")

        n_t16 = sum(1 for k in dense_codes if f"{k[:-len('.e8_codes')]}.e8_table16" in tensor_meta)
        n_r24 = sum(1 for k in dense_codes if f"{k[:-len('.e8_codes')]}.e8_res8_codes" in tensor_meta)
        n_q8 = sum(1 for k in tensor_meta if k.endswith(".q8_weight"))
        codec_counts = {
            "e8_table16": n_t16,
            "trellis_l14": len(trellis_weights_keys),
            "e8_res24": n_r24,
            "q8_0": n_q8,
        }
        for k, (shp, dt, _sf) in tensor_meta.items():
            nel = 1
            for d in shp:
                nel *= d
            nb = nel * dtype_bytes.get(dt, 2)
            low_k = k.lower()
            if "vision" in low_k:
                vision_bytes += nb
            elif "embed_tokens" in low_k:
                embed_bytes += nb
            else:
                gpu_text_bytes += nb
                if low_k.startswith("lm_head."):
                    lm_head_bytes += nb

    if len(moe_w13_codes) != len(moe_w2_codes):
        errors.append(f"Mismatched MoE w13 ({len(moe_w13_codes)}) vs w2 ({len(moe_w2_codes)}) counts")
    if not dense_codes and not moe_w13_codes and not trellis_weights_keys:
        errors.append("No E8 or trellis quantized tensors found in checkpoint")
    for ml in sorted(mxfp4_layers):
        if ml not in mxfp4_layers_seen:
            errors.append(f"mxfp4_layers declares layer {ml} but no MXFP4 expert weights were found")

    if deep_check and not errors:
        # 1. Check RHT signs are strictly {-1, +1} and q/k/v & gate/up share identical signs
        if apply_rht128:
            rht_cache: Dict[str, torch.Tensor] = {}
            rht_keys = [k for k in tensor_meta if k.endswith(("e8_rht_signs", "trellis_rht_signs", "cold_rht_signs"))]
            by_file: Dict[Path, List[str]] = {}
            for k in rht_keys:
                by_file.setdefault(tensor_meta[k][2], []).append(k)
            for sf, ks in by_file.items():
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in ks:
                        t = f.get_tensor(k)
                        if not bool(((t == 1) | (t == -1)).all().item()):
                            errors.append(f"{k}: contains values outside {{-1, +1}}")
                        rht_cache[k] = t

            for k, t in rht_cache.items():
                if ".q_proj.e8_rht_signs" in k:
                    for sib in (".k_proj.e8_rht_signs", ".v_proj.e8_rht_signs"):
                        sk = k.replace(".q_proj.e8_rht_signs", sib)
                        if sk in rht_cache and not torch.equal(t, rht_cache[sk]):
                            errors.append(f"RHT sign mismatch between {k} and {sk} (must match for QKVParallelLinear)")
                elif ".gate_proj.e8_rht_signs" in k:
                    uk = k.replace(".gate_proj.e8_rht_signs", ".up_proj.e8_rht_signs")
                    if uk in rht_cache and not torch.equal(t, rht_cache[uk]):
                        errors.append(f"RHT sign mismatch between {k} and {uk} (must match for MergedColumnParallelLinear)")

        # 2. Check finite float tensors (zero NaN/Inf), positive alphas, valid E4M3 table16, sorted hot_row_ids
        if is_mixed_v2 or is_scale4_v5:
            check_by_file: Dict[Path, List[str]] = {}
            for k, (_shp, dt, sf) in tensor_meta.items():
                if dt in ("F32", "F16", "BF16") and "vision" not in k.lower() and "embed_tokens" not in k.lower():
                    check_by_file.setdefault(sf, []).append(k)
                elif k.endswith(".e8_table16") or k == "lm_head.hot_row_ids":
                    check_by_file.setdefault(sf, []).append(k)
            for sf, ks in check_by_file.items():
                with safe_open(str(sf), framework="pt", device="cpu") as f:
                    for k in ks:
                        t = f.get_tensor(k)
                        if k == "lm_head.hot_row_ids":
                            if t.numel() > 0:
                                n_cold_chk = int(tensor_meta["lm_head.cold_e8_codes"][0][0])
                                V_chk = int(t.numel()) + n_cold_chk
                                if int(t.min().item()) < 0 or int(t.max().item()) >= V_chk:
                                    errors.append(f"{k}: indices out of [0, {V_chk})")
                                if t.numel() > 1 and not bool((t[1:] > t[:-1]).all().item()):
                                    errors.append(f"{k}: must be strictly ascending without duplicates")
                        elif k.endswith(".e8_table16"):
                            if bool((t >= 127).any().item()):
                                errors.append(f"{k}: contains invalid/negative/NaN E4M3 magnitude byte >= 127")
                        else:
                            tf = t.float()
                            if not bool(torch.isfinite(tf).all().item()):
                                errors.append(f"{k}: contains NaN or Inf")
                            elif k.endswith(("alpha_row", "nvfp4_alpha", "cold_e8_alpha")) and not bool((tf > 0).all().item()):
                                errors.append(f"{k}: contains non-positive alpha <= 0")

    report_out: Dict[str, Any] = {
        "ok": len(errors) == 0,
        "source_model_ref": source_ref,
        "model_dir": str(mdir),
        "resolved_from_hub": resolved_from_hub,
        "revision": revision,
        "architectures": cfg.get("architectures"),
        "model_type": cfg.get("model_type"),
        "format": qcfg.get("format"),
        "codebook": qcfg.get("codebook"),
        "group_size": gs,
        "apply_rht128": apply_rht128,
        "num_shards": len(shard_files),
        "num_tensors": len(tensor_meta),
        "e8_dense_layers": len(dense_codes) + len(trellis_weights_keys),
        "e8_moe_layers": len(moe_w13_codes),
        "e8_dspark": bool(qcfg.get("e8_dspark", False)),
        "e8_dspark_layers": sum(1 for k in moe_w13_codes if k.startswith("mtp.")),
        "mxfp4_moe_layers": len(mxfp4_layers_seen),
        "spine_mxfp8": spine_mxfp8,
        "e8_weight_gb": round(e8_bytes / 1e9, 4),
        "mxfp4_weight_gb": round(mxfp4_bytes / 1e9, 4),
        "spine_weight_gb": round(spine_bytes / 1e9, 4),
        "total_weight_gb": round(total_bytes / 1e9, 4),
        "errors": errors,
        "warnings": warnings,
    }
    if is_mixed_v2:
        report_out["codec_counts"] = codec_counts
        report_out["gpu_text_weight_bytes"] = gpu_text_bytes
        report_out["gpu_text_weight_gb"] = round(gpu_text_bytes / 1e9, 4)
        report_out["lm_head_weight_mb"] = round(lm_head_bytes / 1e6, 2)
        report_out["embed_weight_gb"] = round(embed_bytes / 1e9, 4)
        report_out["vision_weight_gb"] = round(vision_bytes / 1e9, 4)
    return report_out


# =============================================================================
# Flagship Fleet Converters -> Locked `packed_e8_v1` HF Safetensors Format
# =============================================================================
def export_qwen3_4b_e8_checkpoint(
    pt_path: str | Path,
    base_hf_dir: str | Path,
    out_dir: str | Path,
) -> Dict[str, Any]:
    """
    Export `/cache/e8_qat_qwen3_4b/qwen3_4b_e8_flagship.pt` -> portable `packed_e8_v1` HF directory.
    """
    pt_p = Path(pt_path)
    base_p = Path(base_hf_dir)
    out_p = Path(out_dir)

    ckpt = torch.load(str(pt_p), map_location="cpu", weights_only=False)
    base_cfg = json.loads((base_p / "config.json").read_text(encoding="utf-8"))
    base_cfg.pop("quantization_config", None)

    tensors: Dict[str, torch.Tensor] = {}
    embed = ckpt["embed_tokens"].to(torch.bfloat16).contiguous()
    lm_head_raw = ckpt.get("lm_head")
    tensors["model.embed_tokens.weight"] = embed
    tensors["model.norm.weight"] = ckpt["final_norm"].to(torch.bfloat16).contiguous()
    if lm_head_raw is None:
        base_cfg["tie_word_embeddings"] = True
    else:
        lm_head = lm_head_raw.to(torch.bfloat16).contiguous()
        if torch.equal(embed, lm_head) and bool(base_cfg.get("tie_word_embeddings", False)):
            base_cfg["tie_word_embeddings"] = True
        else:
            base_cfg["tie_word_embeddings"] = False
            tensors["lm_head.weight"] = lm_head

    rht_key_map = {
        "q_proj": "qkv",
        "k_proj": "qkv",
        "v_proj": "qkv",
        "o_proj": "o",
        "gate_proj": "gu",
        "up_proj": "gu",
        "down_proj": "down",
    }
    proj_path_map = {
        "q_proj": "self_attn.q_proj",
        "k_proj": "self_attn.k_proj",
        "v_proj": "self_attn.v_proj",
        "o_proj": "self_attn.o_proj",
        "gate_proj": "mlp.gate_proj",
        "up_proj": "mlp.up_proj",
        "down_proj": "mlp.down_proj",
    }

    layers = ckpt["layers"]
    for i, ldict in enumerate(layers):
        lp = f"model.layers.{i}"
        tensors[f"{lp}.input_layernorm.weight"] = ldict["attn_norm"].to(torch.bfloat16).contiguous()
        tensors[f"{lp}.post_attention_layernorm.weight"] = ldict["ffn_norm"].to(torch.bfloat16).contiguous()
        if ldict.get("q_norm") is not None:
            tensors[f"{lp}.self_attn.q_norm.weight"] = ldict["q_norm"].to(torch.bfloat16).contiguous()
        if ldict.get("k_norm") is not None:
            tensors[f"{lp}.self_attn.k_norm.weight"] = ldict["k_norm"].to(torch.bfloat16).contiguous()

        signs_map = ldict["rht_signs_i8"]
        for pname, subp in proj_path_map.items():
            pdict = ldict[pname]
            pref = f"{lp}.{subp}"
            codes = pdict["codes_u16"]
            if codes.dtype == torch.int16:
                codes = codes.view(torch.uint16)
            tensors[f"{pref}.e8_codes"] = codes.to(torch.uint16).contiguous()
            tensors[f"{pref}.e8_scales"] = pdict["s_ue4_u8"].to(torch.uint8).contiguous()
            tensors[f"{pref}.e8_alpha_row"] = pdict["alpha_row"].to(torch.float32).contiguous()
            tensors[f"{pref}.e8_rht_signs"] = signs_map[rht_key_map[pname]].to(torch.int8).contiguous().clone()

    qcfg = build_quantization_config(
        group_size=128,
        apply_rht128=True,
        act_bits=4,
        ignored_layers=["lm_head", "embed_tokens"],
        quantize_linear=True,
        quantize_moe=False,
    )
    res = export_e8_checkpoint(
        out_dir=out_p,
        hf_config=base_cfg,
        tensors=tensors,
        quantization_config=qcfg,
        tokenizer_src_dir=base_p,
        shard_max_gb=4.5,
    )
    del ckpt, tensors
    gc.collect()
    return res


def export_qwen4_35b_e8_checkpoint(
    ckpt_dir: str | Path,
    base_hf_dir: str | Path,
    out_dir: str | Path,
    include_ple_shards: bool = False,
    ple_shard_group_size: int = 16,
    include_mtp_shard: bool = True,
) -> Dict[str, Any]:
    """
    Export `/cache/qwen4_35b_e8_subfp4_v1/` -> portable `packed_e8_v1` HF directory
    compatible natively with `vLLM 0.35.0` `Qwen4ExpForCausalLM` (`--engram-config '{"disk_offload": true}'`).

    Reads any missing spine keys (e.g., Layer-1 PLE non-embedding projections, `model.norm`,
    `lm_head`, `hyper_connection_mixer`) cleanly from `base_hf_dir`, and optionally exports
    the 128 PLE n-gram embedding shards (`ngram_embedding.shard_0..127.weight`) into clean
    safetensors shards indexed by `model.safetensors.index.json` for zero-VRAM disk offload!
    """
    ck_p = Path(ckpt_dir)
    base_p = Path(base_hf_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((base_p / "config.json").read_text(encoding="utf-8"))
    tcfg = dict(raw_cfg.get("text_config", raw_cfg))
    tcfg.pop("quantization_config", None)
    tcfg["architectures"] = ["Qwen4ExpForCausalLM"]
    tcfg["model_type"] = "qwen4_exp_text"
    tcfg["norm_topk_prob"] = True
    if "layer_types" in tcfg:
        tcfg["layer_types"] = [
            "indexed_attention" if lt == "full_attention" else lt
            for lt in tcfg["layer_types"]
        ]

    qcfg = build_quantization_config(
        group_size=128,
        apply_rht128=True,
        act_bits=4,
        ignored_layers=[
            "lm_head",
            "embed_tokens",
            "linear_attn",
            "self_attn",
            "shared_expert",
            "shared_expert_gate",
            "mlp.gate",
            "attn_hyper_connection",
            "mlp_hyper_connection",
            "hyper_connection_mixer",
            "ple",
            "visual",
            "mtp",
        ],
        quantize_linear=False,
        quantize_moe=True,
    )
    tcfg["quantization_config"] = dict(qcfg)
    write_json_chunked_safe(tcfg, out_p / "config.json")
    write_json_chunked_safe(qcfg, out_p / "subfp4_config.json")
    copy_tokenizer_files(base_p, out_p)

    # 1. Load saved BF16 spine + fill any missing text spine keys from base HF safetensors
    spine: Dict[str, torch.Tensor] = torch.load(str(ck_p / "spine_bf16.pt"), map_location="cpu", weights_only=True)
    # Normalize `model.language_model.` -> `model.`
    norm_spine: Dict[str, torch.Tensor] = {}
    for k, v in spine.items():
        nk = k.replace("model.language_model.", "model.", 1)
        norm_spine[nk] = v.contiguous()
    del spine

    base_idx_p = base_p / "model.safetensors.index.json"
    ple_shard_keys: List[Tuple[int, str, str]] = []
    if base_idx_p.exists():
        base_wmap = json.loads(base_idx_p.read_text(encoding="utf-8")).get("weight_map", {})
        needed_by_file: Dict[str, List[Tuple[str, str]]] = {}
        for orig_k, sf_name in base_wmap.items():
            if orig_k.startswith("model.visual.") or orig_k.startswith("visual.") or orig_k.startswith("mtp."):
                continue
            nk = orig_k.replace("model.language_model.", "model.", 1)
            if ".mlp.experts." in nk:
                continue
            if ".ngram_embedding.shard_" in nk:
                tail = nk.split(".ngram_embedding.shard_", 1)[1]
                s_idx = int(tail.split(".", 1)[0])
                ple_shard_keys.append((s_idx, orig_k, sf_name))
                continue
            if nk not in norm_spine:
                needed_by_file.setdefault(sf_name, []).append((orig_k, nk))

        for sf_name, pairs in needed_by_file.items():
            with safe_open(str(base_p / sf_name), framework="pt", device="cpu") as f:
                for orig_k, nk in pairs:
                    norm_spine[nk] = f.get_tensor(orig_k).contiguous()

    weight_map: Dict[str, str] = {}
    total_bytes = 0
    shard_records: List[Tuple[str, int]] = []

    def _emit_shard(fname: str, sd: Dict[str, torch.Tensor]) -> None:
        nonlocal total_bytes
        nb = save_safetensors_chunked_safe(sd, out_p / fname)
        for k in sd:
            weight_map[k] = fname
        total_bytes += sum(int(v.numel()) * int(v.element_size()) for v in sd.values())
        shard_records.append((fname, nb))

    # Write spine into 2 balanced shards (~2.4 GB each)
    spine_keys = sorted(norm_spine.keys())
    spine_a: Dict[str, torch.Tensor] = {}
    spine_b: Dict[str, torch.Tensor] = {}
    half_b = sum(int(v.numel()) * int(v.element_size()) for v in norm_spine.values()) // 2
    acc = 0
    for k in spine_keys:
        t = norm_spine[k]
        nb = int(t.numel()) * int(t.element_size())
        if acc < half_b:
            spine_a[k] = t
            acc += nb
        else:
            spine_b[k] = t
    del norm_spine
    _emit_shard("spine-00001-of-00002.safetensors", spine_a)
    del spine_a
    _emit_shard("spine-00002-of-00002.safetensors", spine_b)
    del spine_b
    gc.collect()

    # 2. Stream all 4 E8 MoE shards (`L00..L09`, `L10..L19`, `L20..L29`, `L30..L39`)
    moe_pt_files = sorted(ck_p.glob("e8_moe_shard_*.pt"))
    assert len(moe_pt_files) == 4, f"Expected 4 Qwen4 E8 MoE shards in {ck_p}, found {len(moe_pt_files)}"
    D = int(tcfg["hidden_size"])
    I = int(tcfg["moe_intermediate_size"])
    for s_idx, mpt in enumerate(moe_pt_files, start=1):
        shard_obj = torch.load(str(mpt), map_location="cpu", weights_only=False)
        out_t: Dict[str, torch.Tensor] = {}
        def _parse_layer_id(k: Any) -> int:
            s = str(k)
            if s.startswith("layer_"):
                s = s[len("layer_") :]
            return int(s)

        for l_key, ldict in sorted(shard_obj.items(), key=lambda kv: _parse_layer_id(kv[0])):
            li = _parse_layer_id(l_key)
            pref = f"model.layers.{li}.mlp.experts"
            gu_c = ldict["gu_codes"]
            if gu_c.dtype == torch.int16:
                gu_c = gu_c.view(torch.uint16)
            d_c = ldict["d_codes"]
            if d_c.dtype == torch.int16:
                d_c = d_c.view(torch.uint16)
            out_t[f"{pref}.w13_e8_codes"] = gu_c.to(torch.uint16).contiguous()
            out_t[f"{pref}.w13_e8_scales"] = ldict["gu_scales_ue"].to(torch.uint8).contiguous()
            out_t[f"{pref}.w13_e8_alpha_row"] = ldict["gu_alpha"].to(torch.float32).contiguous()
            out_t[f"{pref}.w13_e8_rht_signs"] = make_rht_signs_i8(D, int(ldict["rht_seed_gu"]))

            out_t[f"{pref}.w2_e8_codes"] = d_c.to(torch.uint16).contiguous()
            out_t[f"{pref}.w2_e8_scales"] = ldict["d_scales_ue"].to(torch.uint8).contiguous()
            out_t[f"{pref}.w2_e8_alpha_row"] = ldict["d_alpha"].to(torch.float32).contiguous()
            out_t[f"{pref}.w2_e8_rht_signs"] = make_rht_signs_i8(I, int(ldict["rht_seed_d"]))

        _emit_shard(f"e8-moe-{s_idx:05d}-of-{len(moe_pt_files):05d}.safetensors", out_t)
        del shard_obj, out_t
        gc.collect()

    # 3. Optional: export 128 PLE shards into clean standalone safetensors shards for zero-VRAM disk offload
    n_ple_exported = 0
    if include_ple_shards and ple_shard_keys:
        ple_shard_keys.sort(key=lambda x: x[0])
        n_groups = (len(ple_shard_keys) + ple_shard_group_size - 1) // ple_shard_group_size
        for g_idx in range(n_groups):
            grp = ple_shard_keys[g_idx * ple_shard_group_size : (g_idx + 1) * ple_shard_group_size]
            by_sf: Dict[str, List[str]] = {}
            for _, orig_k, sf_name in grp:
                by_sf.setdefault(sf_name, []).append(orig_k)
            ple_t: Dict[str, torch.Tensor] = {}
            for sf_name, ks in by_sf.items():
                with safe_open(str(base_p / sf_name), framework="pt", device="cpu") as f:
                    for orig_k in ks:
                        nk = orig_k.replace("model.language_model.", "model.", 1)
                        ple_t[nk] = f.get_tensor(orig_k).contiguous()
                        n_ple_exported += 1
            _emit_shard(f"ple-{g_idx + 1:05d}-of-{n_groups:05d}.safetensors", ple_t)
            del ple_t
            gc.collect()

    index_obj = {
        "metadata": {
            "total_size": total_bytes,
            "subfp4_format": PACKED_E8_FORMAT,
            "ple_shards_included": n_ple_exported,
        },
        "weight_map": weight_map,
    }
    write_json_chunked_safe(index_obj, out_p / "model.safetensors.index.json")
    mtp_res: Optional[Dict[str, Any]] = None
    if include_mtp_shard and base_idx_p.exists():
        mtp_res = append_mtp_shard(out_p, base_p)
    return {
        "out_dir": str(out_p),
        "num_shards": len(shard_records) + (1 if (mtp_res and mtp_res.get("mtp_tensors", 0) > 0) else 0),
        "num_tensors": len(weight_map) + (int(mtp_res["mtp_tensors"]) if mtp_res else 0),
        "ple_shards_included": n_ple_exported,
        "mtp_shard": mtp_res,
        "total_weight_gb": round((total_bytes + (int(mtp_res["mtp_bytes"]) if mtp_res else 0)) / 1e9, 4),
    }


def _reverse_map_glm53_spine(
    spine_sd: Dict[str, torch.Tensor],
    layer_idx: int,
) -> Dict[str, torch.Tensor]:
    """Exact inverse of `glm53_loader.py` spine mapping -> native HF `Glm5NextForCausalLM` keys."""
    prefix = f"model.layers.{layer_idx}."
    out: Dict[str, torch.Tensor] = {}
    conv_w: Optional[torch.Tensor] = None

    for rel, v in spine_sd.items():
        if rel == "self_attn.conv1d.weight":
            conv_w = v
            continue
        mapped = rel
        if "indexer.selector.weights_proj" in mapped:
            mapped = mapped.replace("indexer.selector.weights_proj", "indexer.weights_proj")
        elif mapped.startswith("self_attn.forget_gate.f_a_proj."):
            mapped = mapped.replace("self_attn.forget_gate.f_a_proj.", "self_attn.f_a_proj.")
        elif mapped.startswith("self_attn.forget_gate.f_b_proj."):
            mapped = mapped.replace("self_attn.forget_gate.f_b_proj.", "self_attn.f_b_proj.")
        elif mapped == "self_attn.forget_gate.dt_bias":
            mapped = "self_attn.dt_bias"
        elif mapped == "self_attn.forget_gate.A_log":
            mapped = "self_attn.A_log"
        elif mapped == "attn_hc.fn":
            mapped = "hc_attn_fn"
        elif mapped == "attn_hc.base":
            mapped = "hc_attn_base"
        elif mapped == "attn_hc.scale":
            mapped = "hc_attn_scale"
        elif mapped == "ffn_hc.fn":
            mapped = "hc_ffn_fn"
        elif mapped == "ffn_hc.base":
            mapped = "hc_ffn_base"
        elif mapped == "ffn_hc.scale":
            mapped = "hc_ffn_scale"
        out[prefix + mapped] = v.contiguous()

    if conv_w is not None:
        q_dim = int(spine_sd["self_attn.q_proj.weight"].shape[0])
        k_dim = int(spine_sd["self_attn.k_proj.weight"].shape[0])
        v_dim = int(spine_sd["self_attn.v_proj.weight"].shape[0])
        assert int(conv_w.shape[0]) == q_dim + k_dim + v_dim, (
            f"Layer {layer_idx}: conv1d dim {conv_w.shape[0]} != q+k+v ({q_dim}+{k_dim}+{v_dim})"
        )
        q_c, k_c, v_c = torch.split(conv_w, [q_dim, k_dim, v_dim], dim=0)
        out[prefix + "self_attn.q_conv1d.weight"] = q_c.to(torch.bfloat16).contiguous()
        out[prefix + "self_attn.k_conv1d.weight"] = k_c.to(torch.bfloat16).contiguous()
        out[prefix + "self_attn.v_conv1d.weight"] = v_c.to(torch.bfloat16).contiguous()

    return out


def export_glm53_320b_e8_checkpoint(
    ckpt_dir: str | Path,
    base_hf_dir: str | Path,
    out_dir: str | Path,
    layers_per_shard: int = 2,
    verbose: bool = True,
    include_mtp_shard: bool = True,
) -> Dict[str, Any]:
    """
    Stream `/cache/glm53_e8_subfp4_v1/` (`non_layer.pt` + `layer_00..44.pt`, `~96.7 GB`)
    -> portable `packed_e8_v1` HF safetensors directory for `vLLM 0.35.0` `Glm5NextForCausalLM`
    with peak host RAM < 8 GB and S3-FUSE-safe `16 MB` chunked writes!
    """
    ck_p = Path(ckpt_dir)
    base_p = Path(base_hf_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((base_p / "config.json").read_text(encoding="utf-8"))
    tcfg = dict(raw_cfg.get("text_config", raw_cfg))
    tcfg.pop("quantization_config", None)
    tcfg["architectures"] = ["Glm5NextForCausalLM"]
    tcfg["model_type"] = "glm5_next_text"
    tcfg["dtype"] = "bfloat16"

    num_layers = int(tcfg["num_hidden_layers"])
    D = int(tcfg["hidden_size"])
    I = int(tcfg["moe_intermediate_size"])
    swiglu_lim = tcfg.get("swiglu_limit")

    qcfg = build_quantization_config(
        group_size=128,
        apply_rht128=True,
        act_bits=4,
        ignored_layers=[
            "lm_head",
            "embed_tokens",
            "self_attn",
            "shared_experts",
            "mlp.gate",
            "model.layers.0.mlp",
            "model.layers.1.mlp",
            "model.layers.2.mlp",
            "visual",
            "mtp",
            *[
                f"model.layers.{num_layers + i}"
                for i in range(int(tcfg.get("num_nextn_predict_layers") or 0))
            ],
        ],
        quantize_linear=False,
        quantize_moe=True,
        moe_clamp_limit=float(swiglu_lim) if swiglu_lim is not None else None,
    )
    tcfg["quantization_config"] = dict(qcfg)
    write_json_chunked_safe(tcfg, out_p / "config.json")
    write_json_chunked_safe(qcfg, out_p / "subfp4_config.json")
    copy_tokenizer_files(base_p, out_p)

    weight_map: Dict[str, str] = {}
    total_bytes = 0
    layer_groups = [
        list(range(i, min(i + layers_per_shard, num_layers)))
        for i in range(0, num_layers, layers_per_shard)
    ]
    n_total_shards = 1 + len(layer_groups)

    def _emit_shard(shard_idx: int, sd: Dict[str, torch.Tensor]) -> str:
        nonlocal total_bytes
        fname = f"model-{shard_idx:05d}-of-{n_total_shards:05d}.safetensors"
        t0 = time.perf_counter()
        nb = save_safetensors_chunked_safe(sd, out_p / fname, chunk_mb=16)
        for k in sd:
            weight_map[k] = fname
        total_bytes += sum(int(v.numel()) * int(v.element_size()) for v in sd.values())
        if verbose:
            print(
                f"  [GLM-5.3 Export] {fname}: {len(sd)} tensors, {nb / 1e9:.2f} GB ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        return fname

    # Shard 1: non_layer.pt (`embed_tokens`, `lm_head`, `norm`)
    non_layer = torch.load(str(ck_p / "non_layer.pt"), map_location="cpu", weights_only=True)
    nl_out: Dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": non_layer["embed_tokens.weight"].to(torch.bfloat16).contiguous(),
        "model.norm.weight": non_layer["norm.weight"].to(torch.bfloat16).contiguous(),
        "lm_head.weight": non_layer["lm_head.weight"].to(torch.bfloat16).contiguous(),
    }
    del non_layer
    _emit_shard(1, nl_out)
    del nl_out
    gc.collect()

    # Shards 2..N: stream 2 layers at a time (`~4.3 GB` per shard)
    for g_idx, grp in enumerate(layer_groups, start=2):
        shard_t: Dict[str, torch.Tensor] = {}
        for li in grp:
            lp = ck_p / f"layer_{li:02d}.pt"
            ld = torch.load(str(lp), map_location="cpu", weights_only=False)
            spine_mapped = _reverse_map_glm53_spine(ld["spine_sd"], li)
            shard_t.update(spine_mapped)

            if bool(ld.get("is_sparse", False)):
                pref = f"model.layers.{li}.mlp.experts"
                gu_c = ld["gu_codes"]
                if gu_c.dtype == torch.int16:
                    gu_c = gu_c.view(torch.uint16)
                d_c = ld["d_codes"]
                if d_c.dtype == torch.int16:
                    d_c = d_c.view(torch.uint16)
                shard_t[f"{pref}.w13_e8_codes"] = gu_c.to(torch.uint16).contiguous()
                shard_t[f"{pref}.w13_e8_scales"] = ld["gu_scales_ue"].to(torch.uint8).contiguous()
                shard_t[f"{pref}.w13_e8_alpha_row"] = ld["gu_alpha"].to(torch.float32).contiguous()
                shard_t[f"{pref}.w13_e8_rht_signs"] = make_rht_signs_i8(D, int(ld["rht_seed_gu"]))

                shard_t[f"{pref}.w2_e8_codes"] = d_c.to(torch.uint16).contiguous()
                shard_t[f"{pref}.w2_e8_scales"] = ld["d_scales_ue"].to(torch.uint8).contiguous()
                shard_t[f"{pref}.w2_e8_alpha_row"] = ld["d_alpha"].to(torch.float32).contiguous()
                shard_t[f"{pref}.w2_e8_rht_signs"] = make_rht_signs_i8(I, int(ld["rht_seed_d"]))
            del ld
        _emit_shard(g_idx, shard_t)
        del shard_t
        gc.collect()

    index_obj = {
        "metadata": {
            "total_size": total_bytes,
            "subfp4_format": PACKED_E8_FORMAT,
        },
        "weight_map": weight_map,
    }
    write_json_chunked_safe(index_obj, out_p / "model.safetensors.index.json")
    mtp_res: Optional[Dict[str, Any]] = None
    if include_mtp_shard and (base_p / "model.safetensors.index.json").exists():
        mtp_res = append_mtp_shard(out_p, base_p, verbose=verbose)
    return {
        "out_dir": str(out_p),
        "num_shards": n_total_shards + (1 if (mtp_res and mtp_res.get("mtp_tensors", 0) > 0) else 0),
        "num_tensors": len(weight_map) + (int(mtp_res["mtp_tensors"]) if mtp_res else 0),
        "mtp_shard": mtp_res,
        "total_weight_gb": round((total_bytes + (int(mtp_res["mtp_bytes"]) if mtp_res else 0)) / 1e9, 4),
    }


# =============================================================================
# Surgical Lossless MTP Shard Appender (`subfp4 v0.5.1`)
# =============================================================================
def _dequantize_fp8_blockwise(
    w_fp8: torch.Tensor,
    scale_inv: torch.Tensor,
    block_size: int = 128,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Exact blockwise `[128, 128]` FP8 (`e4m3fn`) -> BF16 dequantization matching GLM-5.3 / DeepSeek-V3."""
    O, I = int(w_fp8.shape[0]), int(w_fp8.shape[1])
    wf = w_fp8.to(dtype=torch.float32)
    si = scale_inv.to(device=w_fp8.device, dtype=torch.float32)
    if (O % block_size == 0) and (I % block_size == 0) and tuple(si.shape) == (O // block_size, I // block_size):
        out = (
            wf.view(O // block_size, block_size, I // block_size, block_size)
            * si[:, None, :, None]
        ).reshape(O, I)
    else:
        s_exp = si.repeat_interleave(block_size, dim=0)[:O].repeat_interleave(block_size, dim=1)[:I]
        out = wf * s_exp
    return out.to(dtype=out_dtype)


def append_mtp_shard(
    release_dir: str | Path,
    base_hf_dir: str | Path,
    *,
    repo_id: Optional[str] = None,
    dequantize_fp8: bool = True,
    fp8_block_size: int = 128,
    shard_filename: str = "mtp-00001-of-00001.safetensors",
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Surgically extract unquantized MTP weights from `base_hf_dir` (downloading only the
    required base HF shards if `repo_id` is provided and any shard is missing locally),
    write them into a dedicated `mtp-00001-of-00001.safetensors` shard in `release_dir`,
    register all keys in `model.safetensors.index.json`, preserve `mtp`/`num_nextn_predict_layers`
    config fields, and list MTP layers in `ignored_layers` — WITHOUT touching or re-exporting
    any existing MoE or dense E8 shards!

    Supports both:
      - Explicit `mtp.*` prefix models (`Qwen4-35B-A3B`: `mtp.*` -> `mtp.*`, BF16)
      - Extra-layer MTP models (`GLM-5.3-Flash`: `model.language_model.layers.45.*` -> `model.layers.45.*`,
        with automatic lossless blockwise `[128, 128]` FP8 -> BF16 dequantization so `Glm5NextMTPModel`
        runs unquantized BF16 alongside the `E8-SubFP4` main model).
    """
    rel_p = Path(release_dir)
    base_p = Path(base_hf_dir)
    base_p.mkdir(parents=True, exist_ok=True)

    cfg_p = rel_p / "config.json"
    sf4_p = rel_p / "subfp4_config.json"
    idx_p = rel_p / "model.safetensors.index.json"
    if not cfg_p.exists() or not idx_p.exists():
        raise FileNotFoundError(f"release_dir {rel_p} must contain config.json and model.safetensors.index.json")

    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
    qcfg = dict(cfg.get("quantization_config", {}))
    idx_obj = json.loads(idx_p.read_text(encoding="utf-8"))
    wmap: Dict[str, str] = dict(idx_obj.get("weight_map", {}))

    base_cfg_p = base_p / "config.json"
    base_idx_p = base_p / "model.safetensors.index.json"
    if repo_id is not None:
        from huggingface_hub import hf_hub_download

        if not base_cfg_p.exists():
            hf_hub_download(repo_id=repo_id, filename="config.json", local_dir=str(base_p))
        if not base_idx_p.exists():
            hf_hub_download(repo_id=repo_id, filename="model.safetensors.index.json", local_dir=str(base_p))

    if not base_idx_p.exists():
        raise FileNotFoundError(f"Missing {base_idx_p} (pass repo_id=... to download automatically)")

    base_raw_cfg = json.loads(base_cfg_p.read_text(encoding="utf-8")) if base_cfg_p.exists() else {}
    base_tcfg = dict(base_raw_cfg.get("text_config", base_raw_cfg))
    base_wmap: Dict[str, str] = json.loads(base_idx_p.read_text(encoding="utf-8")).get("weight_map", {})

    # Preserve MTP config fields cleanly
    for field in (
        "mtp",
        "mtp_num_hidden_layers",
        "mtp_use_dedicated_embeddings",
        "num_nextn_predict_layers",
        "index_share_for_mtp_iteration",
    ):
        if field in base_tcfg and field not in cfg:
            cfg[field] = base_tcfg[field]

    num_hidden_layers = int(cfg.get("num_hidden_layers") or base_tcfg.get("num_hidden_layers") or 0)
    num_nextn = int(cfg.get("num_nextn_predict_layers") or base_tcfg.get("num_nextn_predict_layers") or 0)
    extra_layer_ids = set(range(num_hidden_layers, num_hidden_layers + num_nextn)) if (num_hidden_layers > 0 and num_nextn > 0) else set()

    # Discover MTP keys in base HF weight_map
    mtp_entries: List[Tuple[str, str, str]] = []  # (orig_key, dst_key, shard_file)
    for orig_k, sf in base_wmap.items():
        if orig_k.startswith("mtp."):
            mtp_entries.append((orig_k, orig_k, sf))
        elif orig_k.startswith("model.mtp."):
            mtp_entries.append((orig_k, orig_k[len("model.") :], sf))
        elif orig_k.startswith("model.language_model.mtp."):
            mtp_entries.append((orig_k, orig_k[len("model.language_model.") :], sf))
        elif extra_layer_ids:
            nk = orig_k.replace("model.language_model.", "model.", 1)
            if nk.startswith("model.layers."):
                parts = nk.split(".")
                if len(parts) >= 4 and parts[2].isdigit() and int(parts[2]) in extra_layer_ids:
                    mtp_entries.append((orig_k, nk, sf))

    if not mtp_entries:
        return {
            "release_dir": str(rel_p),
            "shard_filename": shard_filename,
            "mtp_tensors": 0,
            "mtp_bytes": 0,
            "note": "No MTP keys found in base_hf_dir",
        }

    needed_shards = sorted({sf for _, _, sf in mtp_entries})
    if verbose:
        print(
            f"[append_mtp_shard] Found {len(mtp_entries)} raw MTP keys across {len(needed_shards)} base shard(s): {needed_shards}",
            flush=True,
        )

    if repo_id is not None:
        from huggingface_hub import hf_hub_download

        for sf in needed_shards:
            if not (base_p / sf).exists():
                if verbose:
                    print(f"  [append_mtp_shard] Downloading {repo_id}/{sf}...", flush=True)
                hf_hub_download(repo_id=repo_id, filename=sf, local_dir=str(base_p))

    # Load all raw MTP tensors grouped by shard
    raw_tensors: Dict[str, torch.Tensor] = {}
    by_shard: Dict[str, List[Tuple[str, str]]] = {}
    for orig_k, dst_k, sf in mtp_entries:
        by_shard.setdefault(sf, []).append((orig_k, dst_k))

    for sf, pairs in sorted(by_shard.items()):
        with safe_open(str(base_p / sf), framework="pt", device="cpu") as f:
            for orig_k, dst_k in pairs:
                raw_tensors[dst_k] = f.get_tensor(orig_k).contiguous()

    # Dequantize any blockwise FP8 tensors (e.g. GLM-5.3 layer 45) cleanly to BF16
    use_gpu = dequantize_fp8 and torch.cuda.is_available() and any(
        k.endswith(".weight_scale_inv") for k in raw_tensors
    )
    out_tensors: Dict[str, torch.Tensor] = {}
    n_dequant = 0
    for dst_k in sorted(raw_tensors.keys()):
        if dst_k.endswith(".weight_scale_inv"):
            continue
        t = raw_tensors[dst_k]
        scale_k = f"{dst_k}_scale_inv" if dst_k.endswith(".weight") else ""
        if dequantize_fp8 and scale_k and scale_k in raw_tensors and t.dtype == torch.float8_e4m3fn:
            sc = raw_tensors[scale_k]
            if use_gpu:
                dq = _dequantize_fp8_blockwise(
                    t.to("cuda"), sc.to("cuda"), block_size=fp8_block_size, out_dtype=torch.bfloat16
                ).cpu().contiguous()
            else:
                dq = _dequantize_fp8_blockwise(
                    t, sc, block_size=fp8_block_size, out_dtype=torch.bfloat16
                ).contiguous()
            out_tensors[dst_k] = dq
            n_dequant += 1
        else:
            out_tensors[dst_k] = t.contiguous()
    del raw_tensors
    if use_gpu:
        torch.cuda.empty_cache()
    gc.collect()

    # Write dedicated MTP shard using S3-FUSE-safe 16 MB chunked writes
    t0 = time.perf_counter()
    mtp_file_bytes = save_safetensors_chunked_safe(out_tensors, rel_p / shard_filename, chunk_mb=16)
    mtp_tensor_bytes = sum(int(v.numel()) * int(v.element_size()) for v in out_tensors.values())
    mtp_keys = sorted(out_tensors.keys())
    del out_tensors
    gc.collect()

    # Remove any stale entries pointing to the same shard_filename and register new MTP keys
    for k in [k for k, v in wmap.items() if v == shard_filename]:
        wmap.pop(k, None)
    for k in mtp_keys:
        wmap[k] = shard_filename

    # Update ignored_layers in both config.json and subfp4_config.json
    ign = list(qcfg.get("ignored_layers", []))
    needed_ign = ["mtp"] + [f"model.layers.{li}" for li in sorted(extra_layer_ids)]
    for entry in needed_ign:
        if entry not in ign:
            ign.append(entry)
    qcfg["ignored_layers"] = ign
    cfg["quantization_config"] = dict(qcfg)

    meta = dict(idx_obj.get("metadata", {}))
    prev_mtp_bytes = int(meta.get("mtp_bytes", 0))
    prev_total = int(meta.get("total_size", 0))
    if prev_total > 0:
        meta["total_size"] = prev_total - prev_mtp_bytes + mtp_tensor_bytes
    meta["subfp4_format"] = PACKED_E8_FORMAT
    meta["mtp_shard"] = shard_filename
    meta["mtp_tensors_included"] = len(mtp_keys)
    meta["mtp_bytes"] = mtp_tensor_bytes
    idx_obj["metadata"] = meta
    idx_obj["weight_map"] = wmap

    write_json_chunked_safe(cfg, cfg_p)
    write_json_chunked_safe(qcfg, sf4_p)
    write_json_chunked_safe(idx_obj, idx_p)

    if verbose:
        print(
            f"[append_mtp_shard] Wrote {shard_filename}: {len(mtp_keys)} tensors "
            f"(dequant_fp8={n_dequant}), {mtp_file_bytes / 1e9:.3f} GB in {time.perf_counter()-t0:.1f}s | "
            f"ignored_layers+={needed_ign}",
            flush=True,
        )
    return {
        "release_dir": str(rel_p),
        "shard_filename": shard_filename,
        "mtp_tensors": len(mtp_keys),
        "dequantized_fp8_tensors": n_dequant,
        "mtp_bytes": mtp_tensor_bytes,
        "mtp_file_gb": round(mtp_file_bytes / 1e9, 4),
        "ignored_layers_added": needed_ign,
    }
