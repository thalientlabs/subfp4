"""
Canonical `E8-E2M1-1KB-RM13` (16-Bit -> 8x OCP E2M1, 1.0 KB Base / 2.06 KB Zero-SFU SMEM) Codebook & Codec
=============================================================================================================
Exact 16-bit (`2.00 bpw` payload) hardware-native Blackwell `NVFP4` (`OCP E2M1`) Gosset `E8` lattice codebook:
  - Mode 0 (`bit 15 == 0`, `32,768` codes, **0 BYTES canonical LUT**):
      100.000% of ALL half-integer `E8 ∩ E2M1^8` points (`{+-0.5, +-1.5}^8`, even sum).
      Packed as interleaved `(m_i, s_i)` pairs in `code[14:0]`, with `s_7 = popcount(code[14:0]) & 1`.
  - Mode 1 (`bit 15 == 1`, `32,768` codes, **EXACTLY `1.0 KB` base LUT = `256 x uint32_t`**):
      `code[14:7]` = `base_id` (`0..255`, indexing `uint32_t LUT[256]`)
      `code[6:4]`  = `rot`     (`0..7`, cyclic nibble rotation `ROTL(u, 4*rot)` = 1 `SHF.L.WRAP`)
      `code[3:0]`  = `s4`      (`0..15`, First-Order Reed-Muller `RM(1,3)` = `+-H_8` sign mask)
      Generates `30,305` unique exact integer `D8 ∩ E2M1^8` points (`63,073` total unique `E8` points,
      `96.24%` 16-bit codebook utilization, `0.0` `E2M1` quantization loss, `100.000%` exact `E8`).
  - Unified `2.06 KB` Zero-SFU Hardware Table (`s_tbl[528]` = `2,112` bytes):
      `[0..255]` Mode-0 4xE2M1 nibble + bit-31 parity; `[256..511]` Mode-1 bases; `[512..527]` RM(1,3) masks.
      Decodes BOTH Mode 0 & Mode 1 branchlessly in `2 LDS + 9 INT32 ops` (0 POPC/SFU, 0/65,536 bit error!).
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from typing import Any, Dict, Optional, Tuple

import numpy as np

# Exact OCP E2M1 4-bit nibble lookup table (codes 0..15)
E2M1_TABLE_F32 = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)
E2M1_POS_LIST = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
E2M1_POS_SET = set(E2M1_POS_LIST)
E2M1_POS_TO_NIB = {v: i for i, v in enumerate(E2M1_POS_LIST)}

# First-Order Reed-Muller RM(1,3) basis (4 bits -> 16 balanced weight-0/4/8 sign masks = +-rows of H_8)
RM13_BASIS_8 = [0xFF, 0xAA, 0xCC, 0xF0]
RM13_BASIS_U32 = [0x88888888, 0x80808080, 0x88008800, 0x88880000]

# Canonical Z3-Verified 256-Entry (1.0 KB) Mode-1 Base LUT (`tau = 1.85`, 63,073 unique exact E8 pts)
# Matches `subfp4/csrc/e8_lut_const.cuh` bit-for-bit!
CANONICAL_E8_LUT_U32 = np.array(
    [
        0x00000000, 0x22202000, 0x22022000, 0x20222000, 0x22200200, 0x22020200, 0x20202200, 0x22220000,
        0x20220200, 0x22222200, 0x22222A00, 0x222A2200, 0x222A2A00, 0x22222020, 0x222220A0, 0x222A2020,
        0x222A20A0, 0x22220220, 0x222202A0, 0x222A0220, 0x222A02A0, 0x2222222A, 0x42222000, 0x422A2000,
        0x24222000, 0x242A2000, 0x22422000, 0x224A2000, 0x22242000, 0x222C2000, 0x22224000, 0x222A4000,
        0x42220200, 0x422A0200, 0x24220200, 0x242A0200, 0x22420200, 0x224A0200, 0x22240200, 0x222C0200,
        0x42202200, 0x42202A00, 0x24202200, 0x24202A00, 0x22402200, 0x22402A00, 0x42022200, 0x42022A00,
        0x24022200, 0x24022A00, 0x40222200, 0x40222A00, 0x20422200, 0x20422A00, 0x22042200, 0x22042A00,
        0x20242200, 0x20242A00, 0x22204200, 0x22204A00, 0x22024200, 0x22024A00, 0x20224200, 0x20224A00,
        0x22220400, 0x222A0400, 0x22202400, 0x22202C00, 0x22022400, 0x22022C00, 0x20222400, 0x20222C00,
        0x42202020, 0x422020A0, 0x24202020, 0x242020A0, 0x22402020, 0x224020A0, 0x42022020, 0x420220A0,
        0x24022020, 0x240220A0, 0x40222020, 0x402220A0, 0x22042020, 0x220420A0, 0x22204020, 0x222040A0,
        0x22024020, 0x220240A0, 0x40220220, 0x42222220, 0x422222A0, 0x42222A20, 0x42222AA0, 0x422A2220,
        0x422A22A0, 0x422A2A20, 0x422A2AA0, 0x24222220, 0x242222A0, 0x24222A20, 0x24222AA0, 0x242A2220,
        0x242A22A0, 0x242A2A20, 0x242A2AA0, 0x22422220, 0x224222A0, 0x22422A20, 0x22422AA0, 0x224A2220,
        0x224A22A0, 0x224A2A20, 0x224A2AA0, 0x22242220, 0x222422A0, 0x22242A20, 0x22242AA0, 0x222C2220,
        0x222C22A0, 0x222C2A20, 0x222C2AA0, 0x22224220, 0x222242A0, 0x22224A20, 0x22224AA0, 0x222A4220,
        0x222A42A0, 0x222A4A20, 0x222A4AA0, 0x22222420, 0x222224A0, 0x22222C20, 0x22222CA0, 0x222A2420,
        0x222A24A0, 0x222A2C20, 0x222A2CA0, 0x22222240, 0x222222C0, 0x22222A40, 0x22222AC0, 0x222A2240,
        0x222A22C0, 0x222A2A40, 0x222A2AC0, 0x44202000, 0x42402000, 0x24402000, 0x44022000, 0x40422000,
        0x42042000, 0x24042000, 0x40242000, 0x20442000, 0x42204000, 0x24204000, 0x22404000, 0x42024000,
        0x24024000, 0x40224000, 0x20424000, 0x22044000, 0x20244000, 0x44200200, 0x42400200, 0x24400200,
        0x44020200, 0x42040200, 0x24040200, 0x40402200, 0x40042200, 0x40204200, 0x20404200, 0x40024200,
        0x22400400, 0x42020400, 0x24020400, 0x22040400, 0x40202400, 0x20402400, 0x20204400, 0x22202220,
        0x222022A0, 0x22202A20, 0x22202AA0, 0x42200000, 0x24200000, 0x22400000, 0x42020000, 0x24020000,
        0x40220000, 0x20420000, 0x22040000, 0x20240000, 0x42002000, 0x24002000, 0x40202000, 0x20402000,
        0x40022000, 0x20042000, 0x22004000, 0x20204000, 0x20024000, 0x40200200, 0x20400200, 0x40020200,
        0x22000000, 0x20200000, 0x20020000, 0x44220000, 0x42420000, 0x24420000, 0x42240000, 0x24240000,
        0x22440000, 0x40420200, 0x40240200, 0x20440200, 0x40220400, 0x20420400, 0x20240400, 0x44222200,
        0x44222A00, 0x442A2200, 0x442A2A00, 0x42422200, 0x42422A00, 0x424A2200, 0x424A2A00, 0x24422200,
        0x24422A00, 0x244A2200, 0x244A2A00, 0x42242200, 0x42242A00, 0x422C2200, 0x422C2A00, 0x24242200,
        0x24242A00, 0x242C2200, 0x242C2A00, 0x22442200, 0x22442A00, 0x224C2200, 0x224C2A00, 0x42224200,
        0x42224A00, 0x422A4200, 0x422A4A00, 0x24224200, 0x24224A00, 0x242A4200, 0x242A4A00, 0x22424200,
    ],
    dtype=np.uint32,
)


def make_rm13_sign_masks_u32() -> np.ndarray:
    """16 uint32_t nibble sign XOR masks for s4 in 0..15."""
    out = np.zeros(16, dtype=np.uint32)
    for s4 in range(16):
        m = 0
        for b in range(4):
            if (s4 >> b) & 1:
                m ^= RM13_BASIS_U32[b]
        out[s4] = np.uint32(m)
    return out


def make_unified_tbl_528(lut_u32: Optional[np.ndarray] = None) -> np.ndarray:
    """Build exact 528-entry (2.06 KB) unified zero-SFU hardware SMEM table."""
    if lut_u32 is None:
        lut_u32 = CANONICAL_E8_LUT_U32
    tbl = np.zeros(528, dtype=np.uint32)
    for b in range(256):
        p = bin(b).count("1") & 1
        x = b
        x = (x | (x << 4)) & 0x0F0F
        x = (x | (x << 2)) & 0x3333
        nibs = (((x << 2) & 0x8888) | ((x << 1) & 0x2222) | 0x1111) & 0xFFFF
        tbl[b] = np.uint32(nibs | (p << 31))
    tbl[256:512] = np.asarray(lut_u32, dtype=np.uint32)
    tbl[512:528] = make_rm13_sign_masks_u32()
    return tbl


def make_rm13_h8_matrix() -> np.ndarray:
    """8x8 unnormalized Walsh-Hadamard matrix H_8 matching s4[3:1] (s4[0]==0 -> +H_8, s4[0]==1 -> -H_8)."""
    H = np.ones((8, 8), dtype=np.float32)
    for k in range(8):
        s4 = k << 1
        m8 = 0
        for b in range(4):
            if (s4 >> b) & 1:
                m8 ^= RM13_BASIS_8[b]
        for lane in range(8):
            if (m8 >> lane) & 1:
                H[k, lane] = -1.0
    return H


def vec_to_u32_e2m1(v: np.ndarray) -> int:
    """Pack 8 exact E2M1 floats into uint32_t (lane i in bits [4i+3 : 4i])."""
    u = 0
    for i in range(8):
        val = float(v[i])
        neg = 1 if (val < 0.0) else 0
        mag = abs(val)
        if mag not in E2M1_POS_TO_NIB:
            raise ValueError(f"Non-E2M1 value {val} in {v}")
        nib = (neg << 3) | E2M1_POS_TO_NIB[mag]
        u |= nib << (4 * i)
    return int(u) & 0xFFFFFFFF


def u32_e2m1_to_vec(u: int) -> np.ndarray:
    """Unpack uint32_t (8 E2M1 nibbles) into float32[8]."""
    out = np.empty(8, dtype=np.float32)
    for i in range(8):
        out[i] = E2M1_TABLE_F32[(u >> (4 * i)) & 0xF]
    return out


def decode_mode0_u32_scalar(code: int) -> int:
    """EXACT bit-identical mirror of CUDA Mode-0 (bit 15 == 0) register unpack -> uint32 8xE2M1."""
    c15 = code & 0x7FFF
    p = bin(c15).count("1") & 1
    x = c15 | (p << 15)
    x = (x | (x << 8)) & 0x00FF00FF
    x = (x | (x << 4)) & 0x0F0F0F0F
    x = (x | (x << 2)) & 0x33333333
    return (((x << 2) & 0x88888888) | ((x << 1) & 0x22222222) | 0x11111111) & 0xFFFFFFFF


def decode_mode1_rm13_u32_scalar(code: int, lut_u32: Optional[np.ndarray] = None) -> int:
    """EXACT bit-identical mirror of CUDA Mode-1 (bit 15 == 1) 1 KB LUT + ROTL + RM(1,3) unpack."""
    if lut_u32 is None:
        lut_u32 = CANONICAL_E8_LUT_U32
    base_id = (code >> 7) & 0xFF
    rot_sh = (code >> 2) & 28
    u = int(lut_u32[base_id])
    u_rot = ((u << rot_sh) | (u >> (32 - rot_sh))) & 0xFFFFFFFF if rot_sh else u
    s4 = code & 0xF
    sm = 0
    if s4 & 1:
        sm ^= 0x88888888
    if s4 & 2:
        sm ^= 0x80808080
    if s4 & 4:
        sm ^= 0x88008800
    if s4 & 8:
        sm ^= 0x88880000
    return (u_rot ^ sm) & 0xFFFFFFFF


def decode_unified_2kb_u32_scalar(code: int, tbl_528: np.ndarray) -> int:
    """EXACT bit-identical mirror of CUDA `decode_e8_e2m1_2kb(s_tbl, code)`."""
    is_m1 = (code & 0x8000) != 0
    idx0 = (code >> 7) if is_m1 else (code & 0xFF)
    idx1 = (512 | (code & 0xF)) if is_m1 else (code >> 8)
    t0 = int(tbl_528[idx0])
    t1 = int(tbl_528[idx1])
    if not is_m1:
        return (t0 ^ (t1 & 0x80000000) ^ ((t1 << 16) & 0xFFFFFFFF)) & 0xFFFFFFFF
    rot_sh = (code >> 2) & 28
    u_rot = ((t0 << rot_sh) | (t0 >> (32 - rot_sh))) & 0xFFFFFFFF if rot_sh else t0
    return (u_rot ^ t1) & 0xFFFFFFFF


def decode_all_65536_rm13(lut_u32: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized exact decode of ALL 65,536 uint16 codes -> (u32[65536], f32[65536, 8])."""
    if lut_u32 is None:
        lut_u32 = CANONICAL_E8_LUT_U32
    codes = np.arange(65536, dtype=np.uint32)
    c0 = codes[:32768]
    p = c0.copy()
    p ^= p >> 8
    p ^= p >> 4
    p ^= p >> 2
    p ^= p >> 1
    p &= 1
    x = c0 | (p << 15)
    x = (x | (x << 8)) & np.uint32(0x00FF00FF)
    x = (x | (x << 4)) & np.uint32(0x0F0F0F0F)
    x = (x | (x << 2)) & np.uint32(0x33333333)
    w0 = ((x << 2) & np.uint32(0x88888888)) | ((x << 1) & np.uint32(0x22222222)) | np.uint32(0x11111111)

    c1 = codes[32768:]
    base_id = (c1 >> 7) & np.uint32(0xFF)
    rot_sh = (c1 >> 2) & np.uint32(28)
    u = np.asarray(lut_u32, dtype=np.uint32)[base_id]
    u64 = u.astype(np.uint64)
    r64 = rot_sh.astype(np.uint64)
    u_rot = (((u64 << r64) | (u64 >> (np.uint64(32) - r64))) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    rm_tbl = make_rm13_sign_masks_u32()
    w1 = u_rot ^ rm_tbl[c1 & np.uint32(0xF)]

    all_u32 = np.concatenate([w0, w1], axis=0)
    shifts = np.arange(0, 32, 4, dtype=np.uint32)[None, :]
    nibs = ((all_u32[:, None] >> shifts) & np.uint32(0xF)).astype(np.int64)
    all_f32 = E2M1_TABLE_F32[nibs]
    return all_u32, all_f32


def build_e8_8b_vecs() -> np.ndarray:
    """Build the canonical 256-point 8-bit E8 residual codebook (240 E8 roots + 16 axial +-2 e_i)."""
    pts = []
    for i, j in itertools.combinations(range(8), 2):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                v = np.zeros(8, dtype=np.float32)
                v[i] = si
                v[j] = sj
                pts.append(v)
    for signs in itertools.product((-0.5, 0.5), repeat=8):
        if sum(1 for s in signs if s < 0.0) % 2 == 0:
            pts.append(np.array(signs, dtype=np.float32))
    for i in range(8):
        for s in (-2.0, 2.0):
            v = np.zeros(8, dtype=np.float32)
            v[i] = s
            pts.append(v)
    return np.stack(pts, axis=0)


def build_e8_8b_lut_u32() -> np.ndarray:
    """Pack the canonical 256-point 8-bit E8 codebook into `[256]` uint32 (8x OCP E2M1 nibbles)."""
    vecs = build_e8_8b_vecs()
    return np.array([vec_to_u32_e2m1(v) for v in vecs], dtype=np.uint32)


CANONICAL_E8_8B_VECS_F32 = build_e8_8b_vecs()
CANONICAL_E8_8B_LUT_U32 = np.array([vec_to_u32_e2m1(v) for v in CANONICAL_E8_8B_VECS_F32], dtype=np.uint32)


def _unique_perms(tup):
    arr = sorted(tup)
    n = len(arr)
    yield tuple(arr)
    while True:
        i = n - 2
        while i >= 0 and arr[i] >= arr[i + 1]:
            i -= 1
        if i < 0:
            break
        j = n - 1
        while arr[j] <= arr[i]:
            j -= 1
        arr[i], arr[j] = arr[j], arr[i]
        arr[i + 1 :] = reversed(arr[i + 1 :])
        yield tuple(arr)


def _enumerate_d8_pool(max_r2: int = 12) -> np.ndarray:
    """Enumerate candidate integer D8 ∩ E2M1^8 points up to r^2 <= 10 + best r^2=12 orbits."""
    orbits = []

    def rec(idx, rem, mv, cur):
        if idx == 8:
            if sum(cur) % 2 == 0:
                r2 = max_r2 - rem
                if all(c in E2M1_POS_SET for c in cur):
                    nz = sum(1 for c in cur if c > 0)
                    orbits.append((r2, tuple(cur), nz))
            return
        for v in range(min(mv, int(math.isqrt(rem))), -1, -1):
            cur.append(v)
            rec(idx + 1, rem - v * v, v, cur)
            cur.pop()

    rec(0, max_r2, int(math.isqrt(max_r2)), [])
    orbits.sort(key=lambda x: (x[0], -x[2]))

    keep_r12 = {(3, 1, 1, 1, 0, 0, 0, 0), (2, 2, 2, 0, 0, 0, 0, 0), (2, 2, 1, 1, 1, 1, 0, 0)}
    pts = []
    for r2, tup, nz in orbits:
        if r2 <= 10 or tup in keep_r12:
            for perm in _unique_perms(tup):
                p = np.array(perm, dtype=np.int8)
                nz_idx = np.nonzero(p)[0]
                if len(nz_idx) == 0:
                    pts.append(p[None, :])
                else:
                    k = len(nz_idx)
                    arr = np.repeat(p[None, :], 1 << k, axis=0)
                    for m in range(1 << k):
                        for bi, li in enumerate(nz_idx):
                            if (m >> bi) & 1:
                                arr[m, li] = -arr[m, li]
                    pts.append(arr)
    return np.concatenate(pts, axis=0)


def build_canonical_e8_e2m1_1kb_rm13(tau: float = 1.85) -> Dict[str, Any]:
    """Build & exhaustively verify the canonical 256-entry (1.0 KB SMEM) uint32 LUT for `E8-E2M1-1KB-RM13`."""
    all_d8 = _enumerate_d8_pool(max_r2=12)
    P = all_d8.shape[0]
    r2_all = np.sum(all_d8.astype(np.float64) ** 2, axis=-1)
    wt_all = np.exp(-r2_all / (2.0 * tau * tau))

    S16 = np.ones((16, 8), dtype=np.int8)
    for s4 in range(16):
        m8 = 0
        for b in range(4):
            if (s4 >> b) & 1:
                m8 ^= RM13_BASIS_8[b]
        for lane in range(8):
            if (m8 >> lane) & 1:
                S16[s4, lane] = -1

    def pack_keys(arr: np.ndarray) -> np.ndarray:
        a = (arr.astype(np.int64) + 8) & 0xF
        k = np.zeros(arr.shape[0], dtype=np.int64)
        for i in range(8):
            k |= a[:, i] << (4 * i)
        return k

    pt_keys = pack_keys(all_d8)
    key_to_idx = {int(k): i for i, k in enumerate(pt_keys)}
    zero_key = int(pack_keys(np.zeros((1, 8), dtype=np.int8))[0])

    visited = np.zeros(P, dtype=bool)
    orbits = []
    for idx in range(P):
        if visited[idx]:
            continue
        b = all_d8[idx]
        gen = np.concatenate([np.roll(b, r)[None, :] * S16 for r in range(8)], axis=0)
        ukeys = np.unique(pack_keys(gen))
        idxs = []
        score = 0.0
        for uk in ukeys:
            ii = key_to_idx.get(int(uk))
            if ii is not None and not visited[ii]:
                idxs.append(ii)
                score += float(wt_all[ii])
        if idxs:
            for ii in idxs:
                visited[ii] = True
            bonus = 1e9 if int(pt_keys[idx]) == zero_key else 0.0
            orbits.append((score + bonus, b.copy(), len(idxs)))

    orbits.sort(key=lambda x: -x[0])
    chosen = orbits[:256]
    lut_vecs = np.stack([c[1] for c in chosen], axis=0).astype(np.float32)
    lut_u32 = np.array([vec_to_u32_e2m1(v) for v in lut_vecs], dtype=np.uint32)

    all_u32, all_f32 = decode_all_65536_rm13(lut_u32)

    v2 = np.round(all_f32 * 2.0).astype(np.int64)
    assert float(np.max(np.abs(v2 - all_f32 * 2.0))) == 0.0
    par = v2 & 1
    assert bool(np.all((np.all(par == 0, axis=-1)) | (np.all(par == 1, axis=-1))))
    assert bool(np.all((np.sum(v2, axis=-1) & 3) == 0))

    n_uniq_m0 = int(np.unique(pack_keys(v2[:32768])).shape[0])
    n_uniq_m1 = int(np.unique(pack_keys(v2[32768:])).shape[0])
    assert n_uniq_m0 == 32768
    has_zero = bool(np.any(np.all(v2[32768:] == 0, axis=-1)))
    assert has_zero

    uniq_v2 = np.unique(v2, axis=0)
    uniq_r2 = np.round(np.sum((uniq_v2.astype(np.float64) * 0.5) ** 2, axis=-1)).astype(np.int64)
    shell_cov = {int(k): int(v) for k, v in sorted(Counter(uniq_r2.tolist()).items())}

    return {
        "name": "E8-E2M1-1KB-RM13",
        "tau": tau,
        "smem_lut_entries": 256,
        "smem_lut_bytes": 1024,
        "lut_u32": lut_u32,
        "all_u32": all_u32,
        "all_f32": all_f32,
        "n_uniq_mode0_half": n_uniq_m0,
        "n_uniq_mode1_int": n_uniq_m1,
        "n_uniq_total": n_uniq_m0 + n_uniq_m1,
        "utilization_pct": round(100.0 * (n_uniq_m0 + n_uniq_m1) / 65536.0, 2),
        "has_zero_vector": has_zero,
        "e8_valid_all_65536": True,
        "max_e2m1_err": 0.0,
        "shell_coverage": shell_cov,
    }


def rht_128_reference(x: "torch.Tensor", rht_signs: Optional["torch.Tensor"] = None) -> "torch.Tensor":
    """Exact FP32 reference normalized Sylvester `H_128` Walsh-Hadamard transform on last dim."""
    import torch

    orig_shape = x.shape
    K = int(orig_shape[-1])
    assert K % 128 == 0, f"rht_128_reference requires K % 128 == 0, got K={K}"
    xf = x.float().reshape(-1, K)
    if rht_signs is not None:
        xf = xf * rht_signs.to(device=xf.device, dtype=torch.float32).view(1, K)
    v = xf.view(-1, K // 128, 128)
    h = 1
    while h < 128:
        v = v.view(-1, K // 128, 128 // (2 * h), 2, h)
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack([a + b, a - b], dim=-2).reshape(-1, K // 128, 128)
        h *= 2
    return (v * (1.0 / math.sqrt(128.0))).reshape(orig_shape)


def quantize_e8_e2m1(
    weight: "torch.Tensor",
    group_size: int = 128,
    scale_dtype: str = "ue4m3",
    apply_rht128: bool = False,
    rht_signs: Optional["torch.Tensor"] = None,
) -> Dict[str, "torch.Tensor"]:
    """
    Fast exact GPU/CPU RTN nearest-neighbor quantizer onto `E8-E2M1-1KB-RM13` (`63,073` exact E8 pts).
    Supports arbitrary `[..., N, K]` weights with `K % 128 == 0`, `group_size in {128, 16}`,
    and optional `RHT_128` column rotation (`W_rot = W @ diag(signs) @ (I x H_128)`).

    Returns dict containing:
      - `codes`: `[..., N, K//8]` `uint16` canonical E8 codes
      - `scales_f16`: `[..., N, K//128]` `float16` (if `group_size == 128`)
      - `scales_ue4m3`: `[..., N, K//16]` `uint8` (if `group_size == 16`)
      - `alpha_row`: `[..., N]` `float32`
      - `group_size`: int
    """
    import torch

    assert group_size in (128, 16), f"group_size must be 128 or 16, got {group_size}"
    lead = weight.shape[:-2]
    N, K = int(weight.shape[-2]), int(weight.shape[-1])
    assert K % 128 == 0, f"K must be divisible by 128, got K={K}"
    dev = weight.device

    wf = weight.float().reshape(-1, N, K)
    if apply_rht128:
        if rht_signs is not None:
            wf = wf * rht_signs.to(device=dev, dtype=torch.float32).view(1, 1, K)
        # Fast exact Sylvester H_128 in Torch (O(K log 128), zero matrix build overhead!)
        x = wf.view(-1, K // 128, 128)
        h = 1
        while h < 128:
            x = x.view(-1, K // 128, 128 // (2 * h), 2, h)
            a, b = x[..., 0, :], x[..., 1, :]
            x = torch.stack([a + b, a - b], dim=-2).reshape(-1, K // 128, 128)
            h *= 2
        wf = (x * (1.0 / math.sqrt(128.0))).reshape(-1, N, K)

    # Optimal Gaussian unit-variance scaling factor for E8-E2M1-1KB-RM13: s_opt ~= 1.03 / std
    B_lead = wf.shape[0]
    wg = wf.view(B_lead, N, K // group_size, group_size)
    std = wg.pow(2).mean(dim=-1).sqrt().clamp(min=1e-6)
    scales_raw = std / 1.03  # [B_lead, N, K//gs]

    if group_size == 128:
        scales_f16 = scales_raw.to(dtype=torch.float16)
        alpha_row = (scales_f16.float().amax(dim=-1) / 256.0).clamp(min=1e-7)
        if scale_dtype == "ue4m3":
            s_eff = (scales_f16.float() / alpha_row.unsqueeze(-1)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() * alpha_row.unsqueeze(-1)
        else:
            s_eff = scales_f16.float()
        scales_ue = None
    else:
        alpha_row = (scales_raw.amax(dim=-1) / 256.0).clamp(min=1e-7)
        scales_ue = (scales_raw / alpha_row.unsqueeze(-1)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)
        s_eff = scales_ue.view(torch.float8_e4m3fn).float() * alpha_row.unsqueeze(-1)
        scales_f16 = s_eff.to(dtype=torch.float16)

    Xs = (wg / s_eff.clamp(min=1e-7).unsqueeze(-1)).reshape(-1, 8)
    codes_i64 = _quantize_unit_e8_exact_torch(Xs)
    codes_u16 = codes_i64.to(torch.uint16).reshape(*lead, N, K // 8).contiguous()

    out: Dict[str, Any] = {
        "codes": codes_u16,
        "codes_u16": codes_u16,
        "alpha_row": alpha_row.reshape(*lead, N).contiguous(),
        "group_size": group_size,
        "rht_signs": rht_signs,
    }
    if scales_f16 is not None:
        out["scales_f16"] = scales_f16.reshape(*lead, N, K // group_size).contiguous()
    if scales_ue is not None:
        out["scales_ue4m3"] = scales_ue.reshape(*lead, N, K // 16).contiguous()
    return out


_E8_CACHE: Dict[str, Dict[str, Any]] = {}


def _get_e8_quant_tables(device: "torch.device") -> Dict[str, Any]:
    import torch

    key = str(device)
    if key in _E8_CACHE:
        return _E8_CACHE[key]
    _, all_f32_np = decode_all_65536_rm13(CANONICAL_E8_LUT_U32)
    rot_bases = np.empty((2048, 8), dtype=np.float32)
    for bid in range(256):
        v = u32_e2m1_to_vec(int(CANONICAL_E8_LUT_U32[bid]))
        for r in range(8):
            rot_bases[bid * 8 + r] = np.roll(v, r)
    H8 = make_rm13_h8_matrix()
    bh = (rot_bases[:, None, :] * H8[None, :, :]).reshape(16384, 8)

    m1_i = np.round(all_f32_np[32768:]).astype(np.int64)
    a = (m1_i + 8) & 0xF
    keys = np.zeros(m1_i.shape[0], dtype=np.int64)
    for i in range(8):
        keys |= a[:, i] << (4 * i)
    ukeys, ufirst = np.unique(keys, return_index=True)

    tbl = {
        "all_f32": torch.from_numpy(all_f32_np).to(device=device, dtype=torch.float32).contiguous(),
        "rb_norm2": torch.from_numpy((rot_bases ** 2).sum(axis=-1)).to(device=device, dtype=torch.float32).contiguous(),
        "BH_T_f32": torch.from_numpy(bh.T.copy()).to(device=device, dtype=torch.float32).contiguous(),
        "m1_sorted_keys": torch.from_numpy(ukeys).to(device=device, dtype=torch.int64).contiguous(),
        "m1_sorted_codes": torch.from_numpy((32768 + ufirst).astype(np.int64)).to(device=device, dtype=torch.int64).contiguous(),
        "d8_evens": torch.tensor([-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0], device=device, dtype=torch.float32),
        "d8_odds": torch.tensor([-3.0, -1.0, 1.0, 3.0], device=device, dtype=torch.float32),
        "key_shifts": torch.arange(0, 32, 4, device=device, dtype=torch.int64),
    }
    _E8_CACHE[key] = tbl
    return tbl


def _quantize_unit_e8_exact_torch(Xs: "torch.Tensor") -> "torch.Tensor":
    """Exact O(1) analytical Mode-0 + Mode-1 D8 fast-path + exact H8 FWHT fallback on tail misses."""
    import torch

    dev = Xs.device
    tbl = _get_e8_quant_tables(dev)
    N = Xs.shape[0]

    # Mode 0 analytical
    ax = Xs.abs()
    sgn = torch.where(Xs >= 0.0, 1.0, -1.0)
    q0 = sgn * torch.where(ax >= 1.0, 1.5, 0.5)
    q2 = torch.round(q0 * 2.0).to(torch.int64)
    bad = (q2.sum(dim=-1) & 3) != 0
    if bad.any():
        xb, qb = Xs[bad], q0[bad]
        q_alt = torch.where(
            qb == 1.5, 0.5,
            torch.where(
                qb == -1.5, -0.5,
                torch.where(
                    qb == 0.5,
                    torch.where(xb >= 0.5, 1.5, -0.5),
                    torch.where(xb <= -0.5, -1.5, 0.5),
                ),
            ),
        )
        k = ((xb - q_alt) ** 2 - (xb - qb) ** 2).argmin(dim=-1)
        qb[torch.arange(xb.shape[0], device=dev), k] = q_alt[torch.arange(xb.shape[0], device=dev), k]
        q0[bad] = qb
    d0 = ((Xs - q0) ** 2).sum(dim=-1)
    mb = (q0.abs() > 1.0).to(torch.int64)
    sb = (q0 < 0.0).to(torch.int64)
    c0 = (
        (mb[:, 0] << 0) | (sb[:, 0] << 1) | (mb[:, 1] << 2) | (sb[:, 1] << 3)
        | (mb[:, 2] << 4) | (sb[:, 2] << 5) | (mb[:, 3] << 6) | (sb[:, 3] << 7)
        | (mb[:, 4] << 8) | (sb[:, 4] << 9) | (mb[:, 5] << 10) | (sb[:, 5] << 11)
        | (mb[:, 6] << 12) | (sb[:, 6] << 13) | (mb[:, 7] << 14)
    )

    # Mode 1 analytical D8 + searchsorted hit check + exact FWHT miss fallback
    de = (Xs.unsqueeze(-1) - tbl["d8_evens"]) ** 2
    ce, ie = de.min(dim=-1)
    qe = tbl["d8_evens"][ie]
    do = (Xs.unsqueeze(-1) - tbl["d8_odds"]) ** 2
    co, io = do.min(dim=-1)
    qo = tbl["d8_odds"][io]
    use_o = co < ce
    q1 = torch.where(use_o, qo, qe)
    q_alt = torch.where(use_o, qe, qo)
    dcost = (co - ce).abs()
    q1_i = torch.round(q1).to(torch.int64)
    bad1 = (q1_i.sum(dim=-1) & 1) != 0
    if bad1.any():
        rows = bad1.nonzero(as_tuple=False).squeeze(-1)
        k = dcost[rows].argmin(dim=-1)
        q1[rows, k] = q_alt[rows, k]
        q1_i[rows, k] = torch.round(q1[rows, k]).to(torch.int64)

    keys = (((q1_i + 8) & 0xF) << tbl["key_shifts"]).sum(dim=-1)
    n_keys = int(tbl["m1_sorted_keys"].shape[0])
    pos = torch.searchsorted(tbl["m1_sorted_keys"], keys).clamp(max=n_keys - 1)
    hit = tbl["m1_sorted_keys"][pos] == keys

    c1 = torch.empty(N, device=dev, dtype=torch.int64)
    c1[hit] = tbl["m1_sorted_codes"][pos[hit]]
    d1 = ((Xs - q1) ** 2).sum(dim=-1)

    if not hit.all():
        miss_idx = (~hit).nonzero(as_tuple=False).squeeze(-1)
        Xm = Xs[miss_idx]
        M = Xm.shape[0]
        c_miss = torch.empty(M, device=dev, dtype=torch.int64)
        chunk = 4096
        for c_off in range(0, M, chunk):
            xc = Xm[c_off : min(c_off + chunk, M)]
            h = (xc @ tbl["BH_T_f32"]).view(-1, 2048, 8)
            max_h, best_k = h.abs().max(dim=-1)
            best_br = (tbl["rb_norm2"].unsqueeze(0) - 2.0 * max_h).argmin(dim=-1)
            ra = torch.arange(xc.shape[0], device=dev)
            k_win = best_k[ra, best_br]
            h_win = h[ra, best_br, k_win]
            s4 = (k_win << 1) | (h_win < 0.0).to(torch.int64)
            c_miss[c_off : min(c_off + chunk, M)] = 0x8000 | (best_br << 4) | s4
        q_miss = tbl["all_f32"][c_miss]
        c1[miss_idx] = c_miss
        d1[miss_idx] = ((Xm - q_miss) ** 2).sum(dim=-1)

    return torch.where(d0 <= d1, c0, c1)
