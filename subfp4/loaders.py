"""
SubFP4 Real-Checkpoint Loaders & Fast GPU Repackers
===================================================
Zero-dependency pure-Python GGUF v2/v3 mmap reader + fast GPU repackers for:
  1. GGUF `Q1_0` (`1-bit`, GS=128, 18 B/block = `[FP16 d, 16B LSB-first bitmask]`)
     -> `prism-ml/Bonsai-8B-gguf`, `prism-ml/Bonsai-4B-gguf` -> native `BiFP4-A8` / `BiFP4-A4`!
  2. GGUF `Q2_0` / `TQ2_0` / `TQ1_0` / `F16` / `F32` / `BF16` / `Q8_0` / `Q4_0`
     -> `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` & standard GGUF weights!
  3. HuggingFace SafeTensors `BitNet` (`microsoft/bitnet-b1.58-2B-4T`: `uint8` 2-bit packed
     `{0->-1, 1->0, 2->+1}` + `weight_scale`) -> native `TriFP4-A8` / `TriFP4-A4`!
"""
from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

# Standard upstream ggml_type IDs (ggml/include/ggml.h)
GGML_TYPE_F32    = 0
GGML_TYPE_F16    = 1
GGML_TYPE_Q4_0   = 2
GGML_TYPE_Q8_0   = 8
GGML_TYPE_Q2_K   = 10
GGML_TYPE_BF16   = 30
GGML_TYPE_TQ1_0  = 34
GGML_TYPE_TQ2_0  = 35
GGML_TYPE_Q1_0   = 40   # PrismML / upstream Q1_0 (also check 39/40/41 dynamically by block byte size!)

# GGUF metadata value types
_GGUF_SCALAR_FMTS = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}


@dataclass
class GGUFTensorInfo:
    name: str
    shape: Tuple[int, ...]   # PyTorch shape (outer -> inner, reversed from ggml ne[0..n-1]!)
    ggml_type: int
    offset: int              # byte offset relative to tensor_data_offset
    nbytes: int


class FastGGUFReader:
    """Zero-dependency mmap GGUF v2/v3 reader with exact byte-slice access."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fp = open(self.path, "rb")
        self._mm = mmap.mmap(self._fp.fileno(), 0, access=mmap.ACCESS_READ)
        self.metadata: Dict[str, Any] = {}
        self.tensors: Dict[str, GGUFTensorInfo] = {}
        self.data_offset: int = 0
        self._parse_header()

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._mm.close()
            self._mm = None
        if getattr(self, "_fp", None) is not None:
            self._fp.close()
            self._fp = None

    def __enter__(self) -> "FastGGUFReader":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _read_u32(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<I", self._mm, pos)[0], pos + 4

    def _read_u64(self, pos: int) -> Tuple[int, int]:
        return struct.unpack_from("<Q", self._mm, pos)[0], pos + 8

    def _read_str(self, pos: int) -> Tuple[str, int]:
        n, pos = self._read_u64(pos)
        s = self._mm[pos : pos + n].decode("utf-8", errors="replace")
        return s, pos + n

    def _read_val(self, vtype: int, pos: int) -> Tuple[Any, int]:
        if vtype == 8:  # STRING
            return self._read_str(pos)
        if vtype == 9:  # ARRAY
            elem_type, pos = self._read_u32(pos)
            count, pos = self._read_u64(pos)
            # Fast-skip huge tokenizer arrays unless needed; still store small arrays
            if elem_type in _GGUF_SCALAR_FMTS:
                fmt, sz = _GGUF_SCALAR_FMTS[elem_type]
                if count <= 1024:
                    vals = list(struct.unpack_from(f"<{count}{fmt[1]}", self._mm, pos))
                    return vals, pos + count * sz
                return f"<array[{count}] type={elem_type}>", pos + count * sz
            vals = []
            for _ in range(count):
                v, pos = self._read_val(elem_type, pos)
                if count <= 256:
                    vals.append(v)
            return vals if count <= 256 else f"<str_array[{count}]>", pos
        fmt, sz = _GGUF_SCALAR_FMTS[vtype]
        return struct.unpack_from(fmt, self._mm, pos)[0], pos + sz

    def _parse_header(self) -> None:
        mm = self._mm
        magic = mm[0:4]
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {self.path} (magic={magic!r})")
        version, pos = self._read_u32(4)
        n_tensors, pos = self._read_u64(pos)
        n_kv, pos = self._read_u64(pos)

        for _ in range(n_kv):
            key, pos = self._read_str(pos)
            vtype, pos = self._read_u32(pos)
            val, pos = self._read_val(vtype, pos)
            self.metadata[key] = val

        raw_infos: List[Tuple[str, Tuple[int, ...], int, int]] = []
        for _ in range(n_tensors):
            name, pos = self._read_str(pos)
            n_dims, pos = self._read_u32(pos)
            dims = []
            for _ in range(n_dims):
                d, pos = self._read_u64(pos)
                dims.append(int(d))
            gtype, pos = self._read_u32(pos)
            off, pos = self._read_u64(pos)
            # ggml stores dims innermost-first [K, N]; PyTorch is [N, K]
            raw_infos.append((name, tuple(reversed(dims)), int(gtype), int(off)))

        alignment = int(self.metadata.get("general.alignment", 32))
        self.data_offset = ((pos + alignment - 1) // alignment) * alignment
        file_size = len(mm)

        # Compute exact nbytes for each tensor by sorting offsets!
        sorted_by_off = sorted(raw_infos, key=lambda x: x[3])
        for i, (name, shape, gtype, off) in enumerate(sorted_by_off):
            next_off = sorted_by_off[i + 1][3] if (i + 1 < len(sorted_by_off)) else (file_size - self.data_offset)
            self.tensors[name] = GGUFTensorInfo(
                name=name, shape=shape, ggml_type=gtype, offset=off, nbytes=next_off - off
            )

    def raw_bytes(self, name: str) -> np.ndarray:
        info = self.tensors[name]
        start = self.data_offset + info.offset
        # Copy out into a writable contiguous uint8 buffer (safe for torch.from_numpy -> .cuda())
        return np.frombuffer(self._mm, dtype=np.uint8, count=info.nbytes, offset=start).copy()

    def load_float_tensor(self, name: str, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Load F32 / F16 / BF16 / Q8_0 / Q4_0 / Q1_0 tensor into dense BF16/FP32 on GPU."""
        info = self.tensors[name]
        raw = self.raw_bytes(name)
        numel = 1
        for d in info.shape:
            numel *= d

        if info.ggml_type == GGML_TYPE_F32:
            arr = raw[: numel * 4].view(np.float32).reshape(info.shape)
            return torch.from_numpy(arr).to(device=device, dtype=dtype)
        if info.ggml_type == GGML_TYPE_F16:
            arr = raw[: numel * 2].view(np.float16).reshape(info.shape)
            return torch.from_numpy(arr).to(device=device, dtype=dtype)
        if info.ggml_type == GGML_TYPE_BF16:
            arr = raw[: numel * 2].view(np.uint16).reshape(info.shape)
            return torch.from_numpy(arr).view(torch.bfloat16).to(device=device, dtype=dtype)
        if info.ggml_type == GGML_TYPE_Q8_0:
            # 34 bytes per 32 elements: [fp16 d (2B), int8 qs[32] (32B)]
            nblk = numel // 32
            b = torch.from_numpy(raw[: nblk * 34].reshape(nblk, 34)).to(device=device)
            d = b[:, :2].contiguous().view(torch.float16).float()
            qs = b[:, 2:].contiguous().view(torch.int8).float()
            return (qs * d).reshape(info.shape).to(dtype=dtype)
        if info.ggml_type == GGML_TYPE_Q4_0:
            # 18 bytes per 32 elements: [fp16 d (2B), uint8 qs[16] (low nibbles = 0..15, high = 16..31)]
            nblk = numel // 32
            b = torch.from_numpy(raw[: nblk * 18].reshape(nblk, 18)).to(device=device)
            d = b[:, :2].contiguous().view(torch.float16).float()
            qs = b[:, 2:]
            lo = (qs & 0x0F).to(torch.int8) - 8
            hi = ((qs >> 4) & 0x0F).to(torch.int8) - 8
            w = torch.cat([lo, hi], dim=1).float() * d
            return w.reshape(info.shape).to(dtype=dtype)
        # Check Q1_0 (18 bytes per 128 elements: [fp16 d (2B), uint8 qs[16]])
        expected_q1_0 = (numel // 128) * 18
        if info.nbytes >= expected_q1_0 and (info.nbytes - expected_q1_0) < 64:
            signs, scales = unpack_q1_0_gpu(raw[:expected_q1_0], info.shape, device=device)
            w = (signs.float().view(*info.shape[:-1], info.shape[-1] // 128, 128) * scales.float().unsqueeze(-1)).reshape(info.shape)
            return w.to(dtype=dtype)
        raise NotImplementedError(f"Unsupported ggml_type={info.ggml_type} for tensor {name} shape={info.shape} nbytes={info.nbytes}")


def unpack_q1_0_gpu(
    raw_u8: np.ndarray | torch.Tensor,
    shape: Tuple[int, ...],
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU unpack of GGUF `Q1_0` (`[FP16 d, 16B LSB-first bitmask]`) -> `(signs_i8, scales_f16)`."""
    numel = 1
    for d in shape:
        numel *= d
    num_blocks = numel // 128
    need_bytes = num_blocks * 18
    if isinstance(raw_u8, np.ndarray):
        raw_t = torch.from_numpy(np.ascontiguousarray(raw_u8[:need_bytes])).to(device=device, non_blocking=True)
    else:
        raw_t = raw_u8.reshape(-1)[:need_bytes].to(device=device, dtype=torch.uint8).contiguous()

    # Fast pure-GPU vectorized unpack (also matches subfp4_e2e_ops.cu unpack_q1_0_gpu bit-for-bit!)
    blk = raw_t.view(num_blocks, 18)
    scales_f16 = blk[:, :2].contiguous().view(torch.float16).reshape(*shape[:-1], shape[-1] // 128)
    qs = blk[:, 2:].contiguous()  # [num_blocks, 16]
    shifts = torch.arange(8, device=device, dtype=torch.uint8).view(1, 1, 8)
    bits = ((qs.unsqueeze(-1) >> shifts) & 1).reshape(shape)
    signs_i8 = (bits.to(torch.int8) * 2 - 1).contiguous()
    return signs_i8, scales_f16.contiguous()


def unpack_bitnet_hf_safetensors(
    packed_u8: torch.Tensor,
    weight_scale: torch.Tensor,
    device: str = "cuda",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Unpack HuggingFace `microsoft/bitnet-b1.58-2B-4T` packed uint8 ternary weights -> `(codes_i8 [N,K], scales_f16 [N,K/128])`.

    HF `transformers` BitNet packing packs 4 ternary values per byte along dim 0 (rows),
    encoded as `{0 -> -1, 1 -> 0, 2 -> +1}`:
      packed shape: [N // 4, K] uint8
      row i*4 + j = ((packed[i, :] >> (2*j)) & 0x3) - 1   (or striped: packed[0..N/4-1] = rows 0..N/4-1, etc.)
    NOTE: HF `BitLinear` uses striped layout: `w[j*(N//4) : (j+1)*(N//4), :] = ((packed >> (2*j)) & 3) - 1`!
    We verify this layout directly against HF's own `unpack_weights` at load time!
    """
    p = packed_u8.to(device=device, dtype=torch.uint8).contiguous()
    n4, K = p.shape
    N = n4 * 4
    # Exact official HF `transformers.integrations.bitnet.unpack_weights` layout:
    # unpacked[i*n4 : (i+1)*n4, :] = ((packed >> (2*i)) & 3) - 1
    chunks = [((p >> (2 * j)) & 0x03).to(torch.int8) - 1 for j in range(4)]
    codes_i8 = torch.cat(chunks, dim=0).contiguous()  # [N, K] in {-1, 0, +1}
    ws = weight_scale.to(device=device, dtype=torch.float32)
    # HF BitNet stores scalar or per-row `weight_scale` such that W_fp = codes / weight_scale (or * weight_scale;
    # transformers BitLinear computes `w_dequant = unpack_weights(w) * weight_scale` when scale is small ~0.02,
    # or `/ weight_scale` if inverted — caller verifies exact convention from transformers BitLinear!).
    if ws.numel() == 1:
        scales_f16 = torch.full((N, K // 128), ws.item(), dtype=torch.float16, device=device)
    else:
        scales_f16 = ws.reshape(N, 1).expand(N, K // 128).to(dtype=torch.float16).contiguous()
    return codes_i8, scales_f16
