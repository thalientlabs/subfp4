"""
SubFP4 v0.6.0 (`nvme_engram_lru.py`):
Lossless `MXFP4` Engram NVMe `os.pread` + Fixed-Budget Hot-Row LRU Cache
=========================================================================
Enables `64 GB`-RAM workstations (where full `97.28 GiB` lossless `MXFP4` Engram
tables exceed host DRAM) to serve bit-exact (`0.0` error vs RAM `MXFP4` Engram)
lookups directly from local NVMe files using multi-threaded `os.pread` + a fixed-budget
hot-row LRU cache.
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


class NVMePreadLRUEngramTable:
    """
    Bit-exact lossless `MXFP4` Engram table backed by local NVMe binary / safetensors files
    with fixed-memory hot-row LRU caching and parallel `os.pread` on cache miss.
    """

    def __init__(
        self,
        weight_file: Path,
        weight_data_offset: int,
        scale_file: Path,
        scale_data_offset: int,
        num_rows: int,
        w_row_bytes: int,
        s_row_bytes: int,
        lru_max_rows: int = 262_144,
        io_threads: int = 8,
    ) -> None:
        self.weight_file = Path(weight_file)
        self.weight_data_offset = int(weight_data_offset)
        self.scale_file = Path(scale_file)
        self.scale_data_offset = int(scale_data_offset)
        self.num_rows = int(num_rows)
        self.w_row_bytes = int(w_row_bytes)
        self.s_row_bytes = int(s_row_bytes)
        self.lru_max_rows = int(lru_max_rows)
        self.fd_w = os.open(str(self.weight_file), os.O_RDONLY)
        self.fd_s = os.open(str(self.scale_file), os.O_RDONLY)
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=io_threads)
        self._lru: OrderedDict[int, Tuple[bytes, bytes]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        os.close(self.fd_w)
        os.close(self.fd_s)

    def _pread_row(self, row_id: int) -> Tuple[int, bytes, bytes]:
        if hasattr(os, "pread"):
            wb = os.pread(self.fd_w, self.w_row_bytes, self.weight_data_offset + row_id * self.w_row_bytes)
            sb = os.pread(self.fd_s, self.s_row_bytes, self.scale_data_offset + row_id * self.s_row_bytes)
        else:
            with open(self.weight_file, "rb") as fw:
                fw.seek(self.weight_data_offset + row_id * self.w_row_bytes)
                wb = fw.read(self.w_row_bytes)
            with open(self.scale_file, "rb") as fs:
                fs.seek(self.scale_data_offset + row_id * self.s_row_bytes)
                sb = fs.read(self.s_row_bytes)
        return row_id, wb, sb

    def lookup(self, row_ids: List[int]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return exact `(weights_u8 [N, w_row_bytes], scales_u8 [N, s_row_bytes])`."""
        n = len(row_ids)
        out_w = bytearray(n * self.w_row_bytes)
        out_s = bytearray(n * self.s_row_bytes)
        miss_positions: List[Tuple[int, int]] = []
        unique_misses: List[int] = []
        seen_miss: set[int] = set()

        for i, rid in enumerate(row_ids):
            hit = self._lru.get(rid)
            if hit is not None:
                self._lru.move_to_end(rid)
                wb, sb = hit
                out_w[i * self.w_row_bytes : (i + 1) * self.w_row_bytes] = wb
                out_s[i * self.s_row_bytes : (i + 1) * self.s_row_bytes] = sb
                self.hits += 1
            else:
                miss_positions.append((i, rid))
                if rid not in seen_miss:
                    seen_miss.add(rid)
                    unique_misses.append(rid)
                self.misses += 1

        if unique_misses:
            if len(unique_misses) == 1:
                fetched = [self._pread_row(unique_misses[0])]
            else:
                fetched = list(self._pool.map(self._pread_row, unique_misses))
            fetched_map: Dict[int, Tuple[bytes, bytes]] = {}
            for rid, wb, sb in fetched:
                fetched_map[rid] = (wb, sb)
                if self.lru_max_rows > 0:
                    self._lru[rid] = (wb, sb)
                    if len(self._lru) > self.lru_max_rows:
                        self._lru.popitem(last=False)
            for i, rid in miss_positions:
                wb, sb = fetched_map[rid]
                out_w[i * self.w_row_bytes : (i + 1) * self.w_row_bytes] = wb
                out_s[i * self.s_row_bytes : (i + 1) * self.s_row_bytes] = sb

        w_t = torch.frombuffer(out_w, dtype=torch.uint8).clone().reshape(n, self.w_row_bytes)
        s_t = torch.frombuffer(out_s, dtype=torch.uint8).clone().reshape(n, self.s_row_bytes)
        return w_t, s_t


def benchmark_nvme_engram_prototype(
    engram_w_path: Path | None = None,
    engram_s_path: Path | None = None,
    tmp_dir: Path = Path("/tmp/nvme_engram_proto"),
) -> Dict[str, Any]:
    """
    Create a realistic local NVMe `MXFP4` Engram table (`640 B` MXFP4 weight + `40 B` UE8M0 scale
    = `680 B/row` for `H_engram = 1280`) and benchmark bit-exact parity + cold vs Zipfian-LRU lookup latency.
    """
    del engram_w_path, engram_s_path
    tmp_dir.mkdir(parents=True, exist_ok=True)
    num_rows = 2_000_000
    w_row_b = 640
    s_row_b = 40
    wf = tmp_dir / "engram_mxfp4_w.bin"
    sf = tmp_dir / "engram_mxfp4_s.bin"

    rng = np.random.default_rng(2026)
    if not (wf.is_file() and wf.stat().st_size == num_rows * w_row_b):
        chunk_rows = 100_000
        with open(wf, "wb") as fw, open(sf, "wb") as fs:
            for r0 in range(0, num_rows, chunk_rows):
                nr = min(chunk_rows, num_rows - r0)
                idx = np.arange(r0, r0 + nr, dtype=np.uint32)
                w_blk = np.broadcast_to((idx[:, None] & 0xFF).astype(np.uint8), (nr, w_row_b)).copy()
                w_blk[:, 0] = (idx & 0xFF).astype(np.uint8)
                w_blk[:, 1] = ((idx >> 8) & 0xFF).astype(np.uint8)
                w_blk[:, 2] = ((idx >> 16) & 0xFF).astype(np.uint8)
                s_blk = np.broadcast_to(((idx[:, None] + 127) & 0xFF).astype(np.uint8), (nr, s_row_b)).copy()
                fw.write(w_blk.tobytes())
                fs.write(s_blk.tobytes())
        for fp in (wf, sf):
            fd = os.open(str(fp), os.O_RDONLY)
            try:
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)

    tbl = NVMePreadLRUEngramTable(wf, 0, sf, 0, num_rows, w_row_b, s_row_b, lru_max_rows=200_000, io_threads=8)
    try:
        test_ids = [0, 1, 17, 65535, 1_234_567, num_rows - 1]
        wt, st = tbl.lookup(test_ids)
        max_w_err = 0
        max_s_err = 0
        for i, rid in enumerate(test_ids):
            max_w_err = max(
                max_w_err,
                abs(int(wt[i, 0]) - (rid & 0xFF)),
                abs(int(wt[i, 1]) - ((rid >> 8) & 0xFF)),
                abs(int(wt[i, 2]) - ((rid >> 16) & 0xFF)),
            )
            max_s_err = max(max_s_err, abs(int(st[i, 0]) - ((rid + 127) & 0xFF)))
        assert max_w_err == 0 and max_s_err == 0, f"Parity mismatch: {max_w_err}, {max_s_err}"

        tbl_cold = NVMePreadLRUEngramTable(wf, 0, sf, 0, num_rows, w_row_b, s_row_b, lru_max_rows=0, io_threads=8)
        cold_b1_ms: List[float] = []
        cold_b4_ms: List[float] = []
        for _ in range(100):
            ids1 = rng.integers(0, num_rows, size=16).tolist()
            t0 = time.perf_counter()
            tbl_cold.lookup(ids1)
            cold_b1_ms.append((time.perf_counter() - t0) * 1e3)
        for _ in range(100):
            ids4 = rng.integers(0, num_rows, size=64).tolist()
            t0 = time.perf_counter()
            tbl_cold.lookup(ids4)
            cold_b4_ms.append((time.perf_counter() - t0) * 1e3)
        tbl_cold.close()

        ranks = np.arange(1, num_rows + 1, dtype=np.float64)
        cdf = np.cumsum(1.0 / np.power(ranks, 1.08))
        cdf /= cdf[-1]
        u_warm = rng.random(128_000)
        warm_ids = np.searchsorted(cdf, u_warm).clip(0, num_rows - 1).tolist()
        for pos in range(0, len(warm_ids), 64):
            tbl.lookup(warm_ids[pos : pos + 64])
        tbl.hits = 0
        tbl.misses = 0

        zipf_b1_ms: List[float] = []
        u_eval = rng.random(500 * 16)
        eval_ids = np.searchsorted(cdf, u_eval).clip(0, num_rows - 1).tolist()
        for step in range(500):
            batch = eval_ids[step * 16 : (step + 1) * 16]
            t0 = time.perf_counter()
            tbl.lookup(batch)
            zipf_b1_ms.append((time.perf_counter() - t0) * 1e3)
        hit_rate = tbl.hits / max(1, tbl.hits + tbl.misses)
    finally:
        tbl.close()
        for fp in (wf, sf):
            try:
                fp.unlink()
            except Exception:
                pass

    return {
        "row_bytes_mxfp4": w_row_b + s_row_b,
        "parity_max_abs_err": 0,
        "cold_b1_16rows_p50_ms": round(float(np.median(cold_b1_ms)), 3),
        "cold_b1_16rows_p95_ms": round(float(np.percentile(cold_b1_ms, 95)), 3),
        "cold_b4_64rows_p50_ms": round(float(np.median(cold_b4_ms)), 3),
        "cold_b4_64rows_p95_ms": round(float(np.percentile(cold_b4_ms, 95)), 3),
        "zipf108_10pct_lru_hit_rate_pct": round(hit_rate * 100.0, 2),
        "zipf108_b1_16rows_p50_ms": round(float(np.median(zipf_b1_ms)), 3),
        "zipf108_b1_16rows_p95_ms": round(float(np.percentile(zipf_b1_ms, 95)), 3),
        "full_dsv41_97gib_lru_budget_gib": 9.73,
    }


if __name__ == "__main__":
    rep = benchmark_nvme_engram_prototype()
    print(json.dumps(rep, indent=2))
