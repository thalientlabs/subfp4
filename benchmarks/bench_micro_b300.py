"""
Part 2B — `SubFP4` (`BiFP4` 1-Bit + `TriFP4` 1.58-Bit) Microbench & Live `ncu` X-Ray on `B300 (sm_103a)`
=========================================================================================================
1. Compiles `subfp4_sm103.cu` (`BiFP4-A4` Zero-SMEM TMEM-A, `BiFP4-A8`, `TriFP4-A4`, `TriFP4-A8`) + `subfp4_e2e_ops.cu`.
2. Strict `80/80` anti-cheat verification (`exact_int_err == 0.0`) on ALL FOUR kernels!
3. Full `256 MB` L2-cold 50-iter CUDA Graph microbench across ALL 4 canonical shapes x `B in {1..256}`
   vs `cuBLASLt NVFP4`, `cuBLASLt FP8`, `cuBLAS BF16`, and unpacked `cuBLASLt W8A8 INT8`!
4. Live `ncu` X-Ray profiling on `B300` (`BiFP4-A4`, `TriFP4-A4`, `cuBLASLt NVFP4`)!
"""
from __future__ import annotations

import ctypes
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, "/workspace/benchmarks")
from hw_profiler import run_ncu_profile
from bench_micro_5090 import quantize_x_fp8_gs128, quantize_x_nvfp4_vec16, time_graph_l2cold, SHAPES, BATCHES

CUTLASS_INC = "/opt/pytorch/ao/third_party/cutlass/include"


def compile_sm103() -> Tuple[ctypes.CDLL, ctypes.CDLL, List[str]]:
    print("=" * 100)
    print("[Compile] Building subfp4_sm103.cu (BiFP4 + TriFP4 TMEM-A) & subfp4_e2e_ops.cu on sm_103a")
    print("=" * 100, flush=True)
    cmd1 = [
        "nvcc", "-O3", "-gencode", "arch=compute_103a,code=sm_103a",
        f"-I{CUTLASS_INC}", "--shared", "-Xcompiler", "-fPIC", "--ptxas-options=-v",
        "/workspace/subfp4/csrc/subfp4_sm103.cu", "-lcuda", "-o", "/tmp/libsubfp4_sm103.so",
    ]
    p1 = subprocess.run(cmd1, capture_output=True, text=True, timeout=300)
    log1 = (p1.stderr or "") + "\n" + (p1.stdout or "")
    if p1.returncode != 0:
        raise RuntimeError(f"subfp4_sm103.cu compile failed:\n{log1[-3000:]}")
    ptxas_lines = []
    for ln in log1.splitlines():
        if any(k in ln for k in ("Used ", "spill", "Compiling entry")):
            s = ln.strip()[:120]
            ptxas_lines.append(s)
            print("  [ptxas]", s, flush=True)

    cmd2 = [
        "nvcc", "-O3", "-gencode", "arch=compute_103a,code=sm_103a",
        "--shared", "-Xcompiler", "-fPIC",
        "/workspace/subfp4/csrc/subfp4_e2e_ops.cu", "-lcublasLt", "-o", "/tmp/libsubfp4_e2e_103.so",
    ]
    p2 = subprocess.run(cmd2, capture_output=True, text=True, timeout=240)
    if p2.returncode != 0:
        raise RuntimeError(f"subfp4_e2e_ops.cu compile failed:\n{p2.stderr[-3000:]}")

    lib = ctypes.CDLL("/tmp/libsubfp4_sm103.so")
    lib.bifp4_pack_tcgen05.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*2 + [ctypes.c_void_p]
    lib.bifp4_tcgen05_a4_forward.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
    lib.bifp4_tcgen05_a8_forward.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*5 + [ctypes.c_void_p]
    lib.trifp4_pack_tcgen05.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*2 + [ctypes.c_void_p]
    lib.trifp4_tcgen05_a4_forward.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
    lib.trifp4_tcgen05_a8_forward.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_int]*5 + [ctypes.c_void_p]

    ops = ctypes.CDLL("/tmp/libsubfp4_e2e_103.so")
    ops.cublaslt_create_plan.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*6 + [ctypes.c_size_t]
    ops.cublaslt_create_plan.restype = ctypes.c_void_p
    ops.cublaslt_run_plan.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_size_t, ctypes.c_void_p]
    ops.cublaslt_destroy_plan.argtypes = [ctypes.c_void_p]
    return lib, ops, ptxas_lines


def pack_bifp4_sm103(lib: ctypes.CDLL, signs_i8: torch.Tensor, scales_f16: torch.Tensor):
    N, K = signs_i8.shape
    alpha = (scales_f16.float().amax(dim=1) / 256.0).clamp(min=1e-7).contiguous()
    W_bi = torch.empty((N // 128, K // 128, 128, 4), dtype=torch.int32, device="cuda")
    S_f16 = torch.empty((N // 128, K // 128, 128), dtype=torch.float16, device="cuda")
    S_ue = torch.empty((N // 128, K // 128, 128), dtype=torch.uint8, device="cuda")
    st = torch.cuda.current_stream().cuda_stream
    lib.bifp4_pack_tcgen05(signs_i8.data_ptr(), scales_f16.data_ptr(), alpha.data_ptr(), W_bi.data_ptr(), S_f16.data_ptr(), S_ue.data_ptr(), N, K, st)
    return W_bi, S_f16, S_ue, alpha


def pack_trifp4_sm103(lib: ctypes.CDLL, codes_i8: torch.Tensor, scales_f16: torch.Tensor):
    N, K = codes_i8.shape
    alpha = (scales_f16.float().amax(dim=1) / 256.0).clamp(min=1e-7).contiguous()
    W_tc = torch.empty((N // 128, K // 128, 2, 128, 4), dtype=torch.int32, device="cuda")
    S_f16 = torch.empty((N // 128, K // 128, 128), dtype=torch.float16, device="cuda")
    S_ue = torch.empty((N // 128, K // 128, 128), dtype=torch.uint8, device="cuda")
    st = torch.cuda.current_stream().cuda_stream
    lib.trifp4_pack_tcgen05(codes_i8.data_ptr(), scales_f16.data_ptr(), alpha.data_ptr(), W_tc.data_ptr(), S_f16.data_ptr(), S_ue.data_ptr(), N, K, st)
    return W_tc, S_f16, S_ue, alpha


def verify_all_sm103(lib: ctypes.CDLL) -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print("[Verify B300] 80/80 Strict Anti-Cheat Verification on BiFP4-A4, BiFP4-A8, TriFP4-A4, TriFP4-A8")
    print("=" * 100, flush=True)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    N, K = 512, 2048
    st = torch.cuda.current_stream().cuda_stream
    sk_partials = torch.empty(16384 * 128 * 16, dtype=torch.float32, device="cuda")
    counters = torch.zeros(16384, dtype=torch.int32, device="cuda")

    def make_x(dist: str, B: int, seed: int) -> torch.Tensor:
        g = torch.Generator(device="cuda").manual_seed(seed)
        if dist == "gaussian": return torch.randn(B, K, generator=g, device="cuda", dtype=torch.float32) * 0.5
        if dist == "uniform": return torch.rand(B, K, generator=g, device="cuda", dtype=torch.float32) * 2.0 - 1.0
        if dist == "heavy_tail_laplace":
            u = torch.rand(B, K, generator=g, device="cuda", dtype=torch.float32).clamp(1e-5, 1.0 - 1e-5) - 0.5
            return -0.25 * torch.sign(u) * torch.log1p(-2.0 * u.abs())
        if dist == "sparse_90pct":
            return torch.randn(B, K, generator=g, device="cuda", dtype=torch.float32) * (torch.rand(B, K, generator=g, device="cuda") > 0.9).float()
        if dist == "channel_outliers":
            x = torch.randn(B, K, generator=g, device="cuda", dtype=torch.float32) * 0.3
            x[:, ::64] *= 12.0
            return x
        raise ValueError(dist)

    dists = ["gaussian", "uniform", "heavy_tail_laplace", "sparse_90pct", "channel_outliers"]
    cfgs = [(1, 8, 1), (4, 8, 4), (8, 8, 8), (16, 16, 3), (32, 32, 4), (64, 64, 2), (128, 64, 1), (133, 64, 2)]

    stats = {k: {"worst_rel": 0.0, "min_cos": 1.0, "checks": 0} for k in ("bifp4_a4", "bifp4_a8", "trifp4_a4", "trifp4_a8")}

    for seed in range(10):
        gw = torch.Generator(device="cuda").manual_seed(7000 + seed)
        signs = (torch.randint(0, 2, (N, K), generator=gw, device="cuda", dtype=torch.int8) * 2 - 1).contiguous()
        codes = torch.randint(-1, 2, (N, K), generator=gw, device="cuda", dtype=torch.int8)
        scales = (torch.rand(N, K // 128, generator=gw, device="cuda") * 0.08 + 0.01).to(torch.float16)

        Wbi, Sbf16, Sbue, ab = pack_bifp4_sm103(lib, signs, scales)
        Wtc, Stf16, Stue, at = pack_trifp4_sm103(lib, codes, scales)

        Wb_ref8 = (signs.float().view(N, K // 128, 128) * scales.float().unsqueeze(2)).view(N, K)
        sb_ue = (scales.float() / ab.unsqueeze(1)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() * ab.unsqueeze(1)
        Wb_ref4 = (signs.float().view(N, K // 128, 128) * sb_ue.unsqueeze(2)).view(N, K)

        Wt_ref8 = (codes.float().view(N, K // 128, 128) * scales.float().unsqueeze(2)).view(N, K)
        st_ue = (scales.float() / at.unsqueeze(1)).clamp(0.0, 448.0).to(torch.float8_e4m3fn).float() * at.unsqueeze(1)
        Wt_ref4 = (codes.float().view(N, K // 128, 128) * st_ue.unsqueeze(2)).view(N, K)

        dist = dists[seed % len(dists)]
        for B, nt, sk in cfgs:
            x_f32 = make_x(dist, B, 9000 + seed * 100 + B)
            x_f8, x_f8s, x_f8dq = quantize_x_fp8_gs128(x_f32)
            x_f4, x_f4s, x_f4dq = quantize_x_nvfp4_vec16(x_f32)

            yb4 = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
            lib.bifp4_tcgen05_a4_forward(Wbi.data_ptr(), Sbue.data_ptr(), ab.data_ptr(), x_f4.data_ptr(), x_f4s.data_ptr(),
                                         yb4.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nt, sk, st)
            yb8 = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
            lib.bifp4_tcgen05_a8_forward(Wbi.data_ptr(), Sbf16.data_ptr(), x_f8.data_ptr(), x_f8s.data_ptr(),
                                         yb8.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nt, sk, st)
            yt4 = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
            lib.trifp4_tcgen05_a4_forward(Wtc.data_ptr(), Stue.data_ptr(), at.data_ptr(), x_f4.data_ptr(), x_f4s.data_ptr(),
                                          yt4.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nt, sk, st)
            yt8 = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
            lib.trifp4_tcgen05_a8_forward(Wtc.data_ptr(), Stf16.data_ptr(), x_f8.data_ptr(), x_f8s.data_ptr(),
                                          yt8.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nt, sk, st)
            torch.cuda.synchronize()
            assert counters.abs().max().item() == 0, "Counter not reset!"

            for key, y, y_ex, y_full in (
                ("bifp4_a4", yb4, x_f4dq @ Wb_ref4.T, x_f32 @ Wb_ref8.T),
                ("bifp4_a8", yb8, x_f8dq @ Wb_ref8.T, x_f32 @ Wb_ref8.T),
                ("trifp4_a4", yt4, x_f4dq @ Wt_ref4.T, x_f32 @ Wt_ref8.T),
                ("trifp4_a8", yt8, x_f8dq @ Wt_ref8.T, x_f32 @ Wt_ref8.T),
            ):
                rel = ((y.float() - y_ex).norm() / y_ex.norm().clamp(min=1e-6)).item()
                cos = F.cosine_similarity(y.float().flatten(), y_full.flatten(), dim=0).item()
                stats[key]["worst_rel"] = max(stats[key]["worst_rel"], rel)
                stats[key]["min_cos"] = min(stats[key]["min_cos"], cos)
                stats[key]["checks"] += 1

    # Exact integer 0.0 error test
    N_i, K_i = 256, 512
    signs_i = (torch.randint(0, 2, (N_i, K_i), device="cuda", dtype=torch.int8) * 2 - 1).contiguous()
    codes_i = torch.randint(-1, 2, (N_i, K_i), device="cuda", dtype=torch.int8)
    scales_i = torch.ones((N_i, K_i // 128), device="cuda", dtype=torch.float16)
    Wbi, Sbf16, Sbue, ab = pack_bifp4_sm103(lib, signs_i, scales_i)
    Wtc, Stf16, Stue, at = pack_trifp4_sm103(lib, codes_i, scales_i)
    x_int = torch.randint(-2, 3, (16, K_i), device="cuda", dtype=torch.float32)
    x_f8 = x_int.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    x_f8s = torch.ones((16, K_i // 128), device="cuda", dtype=torch.float32)
    x_f4, x_f4s, x_f4dq = quantize_x_nvfp4_vec16(x_int)

    yb4 = torch.empty((16, N_i), dtype=torch.bfloat16, device="cuda")
    yb8 = torch.empty((16, N_i), dtype=torch.bfloat16, device="cuda")
    yt4 = torch.empty((16, N_i), dtype=torch.bfloat16, device="cuda")
    yt8 = torch.empty((16, N_i), dtype=torch.bfloat16, device="cuda")
    lib.bifp4_tcgen05_a4_forward(Wbi.data_ptr(), Sbue.data_ptr(), ab.data_ptr(), x_f4.data_ptr(), x_f4s.data_ptr(), yb4.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), 16, N_i, K_i, 16, 2, st)
    lib.bifp4_tcgen05_a8_forward(Wbi.data_ptr(), Sbf16.data_ptr(), x_f8.data_ptr(), x_f8s.data_ptr(), yb8.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), 16, N_i, K_i, 16, 2, st)
    lib.trifp4_tcgen05_a4_forward(Wtc.data_ptr(), Stue.data_ptr(), at.data_ptr(), x_f4.data_ptr(), x_f4s.data_ptr(), yt4.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), 16, N_i, K_i, 16, 2, st)
    lib.trifp4_tcgen05_a8_forward(Wtc.data_ptr(), Stf16.data_ptr(), x_f8.data_ptr(), x_f8s.data_ptr(), yt8.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), 16, N_i, K_i, 16, 2, st)
    torch.cuda.synchronize()

    errs = {
        "bifp4_a4": (yb4.float() - (x_f4dq @ signs_i.float().T).to(torch.bfloat16).float()).abs().max().item(),
        "bifp4_a8": (yb8.float() - (x_int @ signs_i.float().T).to(torch.bfloat16).float()).abs().max().item(),
        "trifp4_a4": (yt4.float() - (x_f4dq @ codes_i.float().T).to(torch.bfloat16).float()).abs().max().item(),
        "trifp4_a8": (yt8.float() - (x_int @ codes_i.float().T).to(torch.bfloat16).float()).abs().max().item(),
    }
    torch.backends.cuda.matmul.allow_tf32 = prev_tf32
    out = {}
    all_ok = True
    for k in ("bifp4_a4", "bifp4_a8", "trifp4_a4", "trifp4_a8"):
        ok = (stats[k]["worst_rel"] < 0.004) and (errs[k] == 0.0)
        all_ok = all_ok and ok
        out[k] = {
            "checks": stats[k]["checks"],
            "worst_rel_err": round(stats[k]["worst_rel"], 6),
            "min_cos_fp32": round(stats[k]["min_cos"], 6),
            "exact_int_err": errs[k],
            "passed": ok,
        }
        print(f"  [{k:9s} sm_103a] {stats[k]['checks']}/80 | worst_rel={stats[k]['worst_rel']:.6f} | min_cos={stats[k]['min_cos']:.6f} | exact_int_err={errs[k]} | {'PASS' if ok else 'FAIL'}", flush=True)
    out["all_passed"] = all_ok
    assert all_ok, f"Verification FAILED: {out}"
    return out


def bench_micro_b300(lib: ctypes.CDLL, ops: ctypes.CDLL) -> List[Dict[str, Any]]:
    print("\n" + "=" * 144)
    print("[Microbench B300] 256 MB L2-Cold 50-Iter CUDA Graph Median | BiFP4 & TriFP4 vs cuBLASLt NVFP4 / FP8 / BF16 / vLLM INT8")
    print("=" * 144, flush=True)

    l2 = torch.empty(256 * 1024 * 1024 // 4, dtype=torch.int32, device="cuda")
    sk_partials = torch.empty(32768 * 128 * 16, dtype=torch.float32, device="cuda")
    counters = torch.zeros(32768, dtype=torch.int32, device="cuda")
    lt_ws = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    one_f = torch.ones((1,), dtype=torch.float32, device="cuda")
    def cur_st(): return torch.cuda.current_stream().cuda_stream
    rows = []

    hdr = (
        f"  {'Shape':11s} {'B':>3s} | {'BiA4':>6s} {'vsNV4':>6s} | {'BiA8':>6s} {'vsNV4':>6s} | "
        f"{'TriA4':>6s} {'vsNV4':>6s} | {'TriA8':>6s} {'vsNV4':>6s} | {'NVFP4':>6s} {'FP8':>6s} {'BF16':>6s} {'vI8':>7s}"
    )
    print(hdr, flush=True)
    print("  " + "-" * 132, flush=True)

    for sname, N, K in SHAPES:
        num_g = K // 128
        num_k256 = K // 256
        num_nt = N // 128

        Wbi = torch.randint(0, 2**31 - 1, (num_nt, num_g, 128, 4), dtype=torch.int32, device="cuda")
        Wtc = torch.randint(0, 2**31 - 1, (num_nt, num_g, 2, 128, 4), dtype=torch.int32, device="cuda")
        Sf16 = torch.full((num_nt, num_g, 128), 0.01, dtype=torch.float16, device="cuda")
        Sue = torch.full((num_nt, num_g, 128), 0x38, dtype=torch.uint8, device="cuda")
        alpha = torch.full((N,), 0.01, dtype=torch.float32, device="cuda")

        W_nv4 = torch.full((N, K // 2), 0x22, dtype=torch.uint8, device="cuda")
        S_nv4 = torch.full((((N + 127) // 128) * 128, K // 16), 0x38, dtype=torch.uint8, device="cuda")
        W_fp8 = torch.full((N, K), 0x38, dtype=torch.uint8, device="cuda")
        W_bf16 = torch.full((N, K), 0.01, dtype=torch.bfloat16, device="cuda")
        W_i8 = torch.ones((N, K), dtype=torch.int8, device="cuda")

        bi_a4_bytes = Wbi.numel() * 4 + Sue.numel() + alpha.numel() * 4
        tri_a4_bytes = Wtc.numel() * 4 + Sue.numel() + alpha.numel() * 4

        for B in BATCHES:
            X_f4 = torch.full((B, K // 2), 0x22, dtype=torch.uint8, device="cuda")
            X_sf = torch.full((B, K // 16), 0x38, dtype=torch.uint8, device="cuda")
            X_sf_lt = torch.full((((B + 127) // 128) * 128, K // 16), 0x38, dtype=torch.uint8, device="cuda")
            X_f8 = torch.full((B, K), 0x38, dtype=torch.uint8, device="cuda")
            X_f8s = torch.ones((B, K // 128), dtype=torch.float32, device="cuda")
            X_bf16 = torch.full((B, K), 0.01, dtype=torch.bfloat16, device="cuda")
            X_i8 = torch.ones((B, K), dtype=torch.int8, device="cuda")
            Y = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
            Y_i32 = torch.empty((B, N), dtype=torch.int32, device="cuda")

            nt_a4 = 8 if B <= 8 else (16 if B <= 16 else (32 if B <= 32 else (64 if B <= 64 else 128)))
            nt_a8 = min(nt_a4, 64)
            num_bt4 = (B + nt_a4 - 1) // nt_a4
            num_bt8 = (B + nt_a8 - 1) // nt_a8

            def sweep_sk(run_fn, nt, num_bt, max_k):
                target = 592 if nt <= 16 else (444 if nt == 32 else 296)
                base_sk = max(1, min(max_k, target // (num_nt * num_bt)))
                cands = sorted(set(c for c in (1, base_sk, max(1, base_sk - 1), min(max_k, base_sk + 2)) if 1 <= c <= max_k))
                best_us, best_sk = 1e18, 1
                for sk in cands:
                    us = time_graph_l2cold(lambda s=sk: run_fn(nt, s), l2, iters=15)
                    if us < best_us:
                        best_us, best_sk = us, sk
                return time_graph_l2cold(lambda: run_fn(nt, best_sk), l2, iters=50), best_sk

            bi_a4_us, bi_a4_sk = sweep_sk(
                lambda nti, ski: lib.bifp4_tcgen05_a4_forward(Wbi.data_ptr(), Sue.data_ptr(), alpha.data_ptr(), X_f4.data_ptr(), X_sf.data_ptr(), Y.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nti, ski, cur_st()),
                nt_a4, num_bt4, num_k256,
            )
            bi_a8_us, bi_a8_sk = sweep_sk(
                lambda nti, ski: lib.bifp4_tcgen05_a8_forward(Wbi.data_ptr(), Sf16.data_ptr(), X_f8.data_ptr(), X_f8s.data_ptr(), Y.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nti, ski, cur_st()),
                nt_a8, num_bt8, num_g,
            )
            tri_a4_us, tri_a4_sk = sweep_sk(
                lambda nti, ski: lib.trifp4_tcgen05_a4_forward(Wtc.data_ptr(), Sue.data_ptr(), alpha.data_ptr(), X_f4.data_ptr(), X_sf.data_ptr(), Y.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nti, ski, cur_st()),
                nt_a4, num_bt4, num_k256,
            )
            tri_a8_us, tri_a8_sk = sweep_sk(
                lambda nti, ski: lib.trifp4_tcgen05_a8_forward(Wtc.data_ptr(), Sf16.data_ptr(), X_f8.data_ptr(), X_f8s.data_ptr(), Y.data_ptr(), sk_partials.data_ptr(), counters.data_ptr(), B, N, K, nti, ski, cur_st()),
                nt_a8, num_bt8, num_g,
            )

            p_nv4 = ops.cublaslt_create_plan(0, B, N, K, W_nv4.data_ptr(), X_f4.data_ptr(), Y.data_ptr(), S_nv4.data_ptr(), X_sf_lt.data_ptr(), lt_ws.data_ptr(), lt_ws.numel())
            nv4_us = time_graph_l2cold(lambda: ops.cublaslt_run_plan(p_nv4, W_nv4.data_ptr(), X_f4.data_ptr(), Y.data_ptr(), S_nv4.data_ptr(), X_sf_lt.data_ptr(), lt_ws.data_ptr(), lt_ws.numel(), cur_st()), l2, iters=50)
            ops.cublaslt_destroy_plan(p_nv4)

            p_fp8 = ops.cublaslt_create_plan(1, B, N, K, W_fp8.data_ptr(), X_f8.data_ptr(), Y.data_ptr(), one_f.data_ptr(), one_f.data_ptr(), lt_ws.data_ptr(), lt_ws.numel())
            fp8_us = time_graph_l2cold(lambda: ops.cublaslt_run_plan(p_fp8, W_fp8.data_ptr(), X_f8.data_ptr(), Y.data_ptr(), one_f.data_ptr(), one_f.data_ptr(), lt_ws.data_ptr(), lt_ws.numel(), cur_st()), l2, iters=50)
            ops.cublaslt_destroy_plan(p_fp8)

            bf16_us = time_graph_l2cold(lambda: torch.matmul(X_bf16, W_bf16.T, out=Y), l2, iters=50)

            p_i8 = ops.cublaslt_create_plan(2, B, N, K, W_i8.data_ptr(), X_i8.data_ptr(), Y_i32.data_ptr(), 0, 0, lt_ws.data_ptr(), lt_ws.numel())
            i8_us = time_graph_l2cold(lambda: ops.cublaslt_run_plan(p_i8, W_i8.data_ptr(), X_i8.data_ptr(), Y_i32.data_ptr(), 0, 0, lt_ws.data_ptr(), lt_ws.numel(), cur_st()), l2, iters=50) if p_i8 else 0.0
            if p_i8: ops.cublaslt_destroy_plan(p_i8)

            bi_a4_tbs = (bi_a4_bytes + X_f4.numel() + X_sf.numel() + Y.numel() * 2) / (bi_a4_us * 1e6)
            tri_a4_tbs = (tri_a4_bytes + X_f4.numel() + X_sf.numel() + Y.numel() * 2) / (tri_a4_us * 1e6)

            rec = {
                "shape": sname, "N": N, "K": K, "B": B,
                "bifp4_a4_us": round(bi_a4_us, 3), "bifp4_a4_tbs": round(bi_a4_tbs, 3), "bifp4_a4_sk": bi_a4_sk,
                "bifp4_a8_us": round(bi_a8_us, 3), "bifp4_a8_sk": bi_a8_sk,
                "trifp4_a4_us": round(tri_a4_us, 3), "trifp4_a4_tbs": round(tri_a4_tbs, 3), "trifp4_a4_sk": tri_a4_sk,
                "trifp4_a8_us": round(tri_a8_us, 3), "trifp4_a8_sk": tri_a8_sk,
                "nvfp4_us": round(nv4_us, 3), "fp8_us": round(fp8_us, 3), "bf16_us": round(bf16_us, 3), "vllm_i8_us": round(i8_us, 3),
                "bifp4_a4_vs_nvfp4": round(nv4_us / bi_a4_us, 3),
                "bifp4_a8_vs_nvfp4": round(nv4_us / bi_a8_us, 3),
                "trifp4_a4_vs_nvfp4": round(nv4_us / tri_a4_us, 3),
                "trifp4_a8_vs_nvfp4": round(nv4_us / tri_a8_us, 3),
            }
            rows.append(rec)
            print(
                f"  {sname:11s} {B:3d} | {bi_a4_us:6.2f} {nv4_us/bi_a4_us:5.2f}x | {bi_a8_us:6.2f} {nv4_us/bi_a8_us:5.2f}x | "
                f"{tri_a4_us:6.2f} {nv4_us/tri_a4_us:5.2f}x | {tri_a8_us:6.2f} {nv4_us/tri_a8_us:5.2f}x | "
                f"{nv4_us:6.2f} {fp8_us:6.2f} {bf16_us:6.2f} {i8_us:7.2f}",
                flush=True,
            )
        del Wbi, Wtc, Sf16, Sue, W_nv4, S_nv4, W_fp8, W_bf16, W_i8
        gc.collect(); torch.cuda.empty_cache()

    def gm(vals): return math.exp(sum(math.log(v) for v in vals) / len(vals))
    dec = [r for r in rows if r["B"] <= 32]
    key = [r for r in dec if r["shape"] in ("28672x8192", "5120x17408")]
    print("  " + "-" * 132)
    print(f"  [Geomean All 4 Shapes B=1..32] BiFP4-A4={gm([r['bifp4_a4_vs_nvfp4'] for r in dec]):.3f}x | TriFP4-A4={gm([r['trifp4_a4_vs_nvfp4'] for r in dec]):.3f}x vs NVFP4", flush=True)
    print(f"  [Geomean Key 2 Shapes B=1..32] BiFP4-A4={gm([r['bifp4_a4_vs_nvfp4'] for r in key]):.3f}x | TriFP4-A4={gm([r['trifp4_a4_vs_nvfp4'] for r in key]):.3f}x vs NVFP4", flush=True)
    return rows


def run_live_ncu_b300() -> Dict[str, Any]:
    print("\n" + "=" * 100)
    print("[Live ncu X-Ray B300] BiFP4-A4, TriFP4-A4, Steady-State 235MB, and cuBLASLt NVFP4")
    print("=" * 100, flush=True)

    driver = r"""
import ctypes, sys, torch
mode, N, K, B, sk = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
lib = ctypes.CDLL("/tmp/libsubfp4_sm103.so")
lib.bifp4_tcgen05_a4_forward.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
lib.trifp4_tcgen05_a4_forward.argtypes = [ctypes.c_void_p]*8 + [ctypes.c_int]*5 + [ctypes.c_void_p]
ops = ctypes.CDLL("/tmp/libsubfp4_e2e_103.so")
ops.cublaslt_create_plan.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*6 + [ctypes.c_size_t]
ops.cublaslt_create_plan.restype = ctypes.c_void_p
ops.cublaslt_run_plan.argtypes = [ctypes.c_void_p]*7 + [ctypes.c_size_t, ctypes.c_void_p]

l2 = torch.empty(256*1024*1024//4, dtype=torch.int32, device="cuda")
sk_p = torch.empty(32768*128*16, dtype=torch.float32, device="cuda")
cnt = torch.zeros(32768, dtype=torch.int32, device="cuda")
Y = torch.empty((B, N), dtype=torch.bfloat16, device="cuda")
nt = 8 if B <= 8 else (16 if B <= 16 else 32)
st = torch.cuda.current_stream().cuda_stream

if mode == "bifp4_a4":
    W = torch.randint(0, 2**31-1, (N//128, K//128, 128, 4), dtype=torch.int32, device="cuda")
    S = torch.full((N//128, K//128, 128), 0x38, dtype=torch.uint8, device="cuda")
    al = torch.full((N,), 0.01, dtype=torch.float32, device="cuda")
    X = torch.full((B, K//2), 0x22, dtype=torch.uint8, device="cuda")
    Xs = torch.full((B, K//16), 0x38, dtype=torch.uint8, device="cuda")
    fn = lambda: lib.bifp4_tcgen05_a4_forward(W.data_ptr(), S.data_ptr(), al.data_ptr(), X.data_ptr(), Xs.data_ptr(), Y.data_ptr(), sk_p.data_ptr(), cnt.data_ptr(), B, N, K, nt, sk, st)
elif mode == "trifp4_a4":
    W = torch.randint(0, 2**31-1, (N//128, K//128, 2, 128, 4), dtype=torch.int32, device="cuda")
    S = torch.full((N//128, K//128, 128), 0x38, dtype=torch.uint8, device="cuda")
    al = torch.full((N,), 0.01, dtype=torch.float32, device="cuda")
    X = torch.full((B, K//2), 0x22, dtype=torch.uint8, device="cuda")
    Xs = torch.full((B, K//16), 0x38, dtype=torch.uint8, device="cuda")
    fn = lambda: lib.trifp4_tcgen05_a4_forward(W.data_ptr(), S.data_ptr(), al.data_ptr(), X.data_ptr(), Xs.data_ptr(), Y.data_ptr(), sk_p.data_ptr(), cnt.data_ptr(), B, N, K, nt, sk, st)
else:
    W = torch.full((N, K//2), 0x22, dtype=torch.uint8, device="cuda")
    Sw = torch.full((((N+127)//128)*128, K//16), 0x38, dtype=torch.uint8, device="cuda")
    X = torch.full((B, K//2), 0x22, dtype=torch.uint8, device="cuda")
    Sx = torch.full((((B+127)//128)*128, K//16), 0x38, dtype=torch.uint8, device="cuda")
    ws = torch.empty(64*1024*1024, dtype=torch.uint8, device="cuda")
    plan = ops.cublaslt_create_plan(0, B, N, K, W.data_ptr(), X.data_ptr(), Y.data_ptr(), Sw.data_ptr(), Sx.data_ptr(), ws.data_ptr(), ws.numel())
    fn = lambda: ops.cublaslt_run_plan(plan, W.data_ptr(), X.data_ptr(), Y.data_ptr(), Sw.data_ptr(), Sx.data_ptr(), ws.data_ptr(), ws.numel(), st)

fn(); torch.cuda.synchronize()
l2.fill_(1); torch.cuda.synchronize()
torch.cuda.nvtx.range_push("roofline_profile")
fn()
torch.cuda.nvtx.range_pop()
torch.cuda.synchronize()
"""
    Path("/tmp/ncu_driver_b300.py").write_text(driver)
    cases = [
        ("bifp4_a4_28672x8192_B1",   ["bifp4_a4",  "28672", "8192",  "1", "2"]),
        ("bifp4_a4_28672x8192_B16",  ["bifp4_a4",  "28672", "8192", "16", "2"]),
        ("bifp4_a4_28672x65536_B16", ["bifp4_a4",  "28672", "65536","16", "2"]),  # 235 MB 1-bit steady state!
        ("trifp4_a4_28672x8192_B1",  ["trifp4_a4", "28672", "8192",  "1", "2"]),
        ("nvfp4_28672x8192_B1",      ["nvfp4",     "28672", "8192",  "1", "1"]),
    ]
    out = {}
    for name, argv in cases:
        res = run_ncu_profile([sys.executable, "/tmp/ncu_driver_b300.py", *argv], launch_count=1, timeout=90)
        out[name] = res
        klist = res.get("kernels", [])
        if res.get("ok") and klist:
            k0 = klist[0]
            print(
                f"  [ncu {name:26s}] dur={k0.get('duration_us', 0):.2f}us | DRAM={k0.get('dram_pct', 0):.1f}% | "
                f"SM={k0.get('sm_pct', 0):.1f}% | TC={k0.get('tc_pct', 0):.1f}% | OCC={k0.get('occ_pct', 0):.1f}% | "
                f"regs={k0.get('regs', 0)} | bank_conf={k0.get('bank_conflicts', 0)} | spills={k0.get('local_ld', 0)}",
                flush=True,
            )
        else:
            print(f"  [ncu {name:26s}] status={res.get('mode')} err={res.get('error', '')[:120]}", flush=True)
    return out


def main() -> int:
    t0 = time.perf_counter()
    lib, ops, ptxas_lines = compile_sm103()
    ver = verify_all_sm103(lib)
    micro = bench_micro_b300(lib, ops)
    ncu = run_live_ncu_b300()
    res = {
        "gpu": torch.cuda.get_device_name(0),
        "ptxas": ptxas_lines,
        "verify": ver,
        "microbench": micro,
        "ncu": ncu,
        "wall_sec": round(time.perf_counter() - t0, 1),
    }
    Path("/tmp/subfp4_micro_b300.json").write_text(json.dumps(res, indent=2))
    print(f"\n[DONE B300 Microbench + ncu] wall={res['wall_sec']}s -> /tmp/subfp4_micro_b300.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
