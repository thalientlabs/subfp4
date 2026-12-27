# Changelog

All notable changes to `subfp4` are documented in this file.

## [0.6.0] — 2026-12-27

### Added
- **Zero-Spill 2-Bit `E8-KV` Paged KV Cache & Split-K GQA FlashDecoding (`subfp4_e8_kv_sm120.cu`, `ops_e8_kv.py`, `vllm_e8_kv_plugin.py`, `--e8-kv {e8_k4v2,e8_k2v2_qjl}`):**
  - `11/11` PTXAS-certified `sm_120a` kernels at **`0` register spills, `0` spill loads/stores, and `0 B` stack frame**.
  - Supports `e8_k4v2` (`106 B/head/tok`, `3.3125 bpw`, `1,696 B/page`) and `e8_k2v2_qjl` (`84 B/head/tok`, `2.625 bpw`, `1,344 B/page`), with `512`-slot non-aliasing running-mean (`MU_SLOTS=512`) tracking, exact recycled-block sink/recent tag invalidation, and automatic CLI/plugin setup of `VLLM_KV_CACHE_LAYOUT=HND`, `--block-size 128`, `--attention-backend TRITON_ATTN`, and `--kv-cache-dtype-skip-layers sliding_window`.
- **Zero-Spill `12b/16b` Heterogeneous MoE & Hybrid Dense Engine + NVMe Engram LRU (`subfp4_e8_het12b_sm120.cu`, `e8_12b_lut_const.cuh`, `ops_e8_het12b.py`, `vllm_het12b_plugin.py`, `nvme_engram_lru.py`):**
  - `46/46` PTXAS-certified `sm_120a` kernels at **`0` spills and `0 B` stack**, featuring a `16.0 KiB` `4,096`-entry `12b` SMEM LUT (`shell4_plus_int6`), coalesced `3 × uint32` planar layout (`12 B/lane`), zero-host-sync 4-bucket MoE dispatch + `W2A8` Stream-K, hybrid Dense (`packed_e8_12b_v1` / `packed_e8_het12_16_v1`) auto-detection in `subfp4 serve`, and multi-threaded `os.pread` LRU Engram streaming (`NVMePreadLRUEngramTable`).
- **`0.500 bpw` `S16_ue` Scale Deduplication + Lazy Dense & Right-Sized MoE/DSpark Scratch (`ops_e8.py`, `vllm_plugin.py`):**
  - Deduplicated `sm_120a` `GS=16` scale layout from `1.000 bpw` `(..., 32, 2)` to exact **`0.500 bpw`** `(..., 16, 2)` (`0.0` dequant max error across all 7 `Muse` shapes & MoE `GS=16`, `0.0` CUDA-Graph diff).
  - Mode-specific lazy dense scratch and right-sized MoE/DSpark scratch reclaim **`-1.92 GiB`** on `Muse v4-GS16` (`8.91 GiB` loaded GPU text weights) and **`-1.12 GiB`** on `E8-DSpark` (`1× 96 GB` `552B` preview fits at `88.96 GiB` with `3.02×` `262K` KV).
- **Expanded Z3 SMT Formal Proofs (`22/22` UNSAT) & CPU Smoke Suite (`11/11` Linux CI):**
  - Added `E8KV_T1..T3` (wire pack/unpack bijection, zero-OOB paged Split-K indexing & tag safety, `H_128` involution & softmax shift-invariance) and `E8_HET_T1..T3` (`12b` planar/byte bijection, 4-bucket zero-OOB sizing, `4,096/4,096` `E8 ∩ E2M1^8` exactness & `mxf8f6f4` unpack) -> **`22/22 PROVED (UNSAT)` with `22/22` injected bugs caught**, plus `test_v060_e8_kv_het12b_cli_and_s16_dedup` in `tests/test_cpu_smoke.py`.

### Verified (`v0.6.0` Blackwell Live Wheel Certification)
- **Zero-Spill Kernel & CPU Suites (`nvcc 13.2.86`):** **`168/168`** core `sm_120a` CUDA kernels (**`131/131`** E8+v0.6.0: `11` `E8-KV` + `46` `12b/16b` Het + `20` `W2A8` + `29` Dense + `25` MoE, plus `19` Stream-K + `18` E2E ops) certified at `0` spills and `0 B` stack; **`22/22`** Z3 SMT UNSAT; GitHub Actions CI green on Python `3.11` & `3.12`.
- **Live Enforced `< 12 GiB` `262,144`-Context `Muse-Glimmer-1.5-30B-SubFP4` (`v4-GS16` + `E8-KV`, `vLLM 0.36.0`, `subfp4-0.6.0` wheel, `1× RTX PRO 6000` under enforced `11.45 GiB` cap from `0.0 MiB` baseline):**
  - `8.91 GiB` loaded GPU text weights (`9.23 GB` pure GPU text tensors; `11.54 GB` `e8_k4v2` / `11.39 GB` `e8_k2v2_qjl` OpenEvals VRAM via proposed `gguf_memory.py` patch, PR pending).
  - `--e8-kv e8_k4v2`: `10.92 GiB` idle / `11.79 GiB` peak @ `250K`, `2.21 GiB` KV (`1.01×` `262K`), **`49.57 tok/s`** `250K` SSE, **`7/7` API**, **`12/12` native OpenAI tools**, **`3/3` Real-Prose NIAH (`32K/128K/250K`)**.
  - `--e8-kv e8_k2v2_qjl`: `10.93 GiB` idle / `11.80 GiB` peak @ `250K`, `2.21 GiB` KV (`1.28×` `262K` = `335.5K` tok), **`45.03 tok/s`** `250K` SSE, **`7/7` API**, **`12/12` tools**, **`3/3` NIAH**.
  - Quality: `WT2 7.659 / KL 0.2266` (`-22.8%` vs `v3`), `86.89%` Core-5 (`+1.86 pp` vs `v3`, `0%` loops), self-run `100`-turn capped local Docker OpenEvals `46.00 ± 6.77` (`50`-task: `TB 2.1 60.0%`, `DeepSWE 32.0%` / `71.5%` mean F2P) & `10`-task paired patched-`e8_k4v2` **`6/10` vs `v3` `5/10`** and **tying `59.6 GB Meta BF16` `6/10` (`p=1.000`)** (`0` leaks/`0` bad JSON in `3,800` calls; official PR pending).
- **Live `1× 96 GB` Single-GPU `552B` DeepSeek-V4.1 Preview (`12b/16b` Het MoE, `92.06 GB` OE VRAM):** Macro NLL **`0.640`** beating `124.2 GB UD-IQ1_S` (`0.690`, `p=1.0`); Non-MTP `84.41 GiB` / `9.87×` `262K` KV / `54.5 c=1` / `181.9 c=4`; `+E8-DSpark` `88.96 GiB` / `3.02×` `262K` KV / **`132.5 c=1` coding (`AL=4.08`)** / **`323.7 c=4` coding (`1,094 mJ` = `-45.4%` energy vs `2×` GPUs)** / `3/3` `250K` NIAH / `12/12` tools / **`7/10` live `TB 2.1`**.
- **Backward Compatibility:** Live enforced-cap smokes passed on `Muse v3` (`10.4 GiB` cap, `7.63 GiB` wts, `1.66×` `262K` KV) and hybrid `12b` Dense (`9.4 GiB` cap, `6.54 GiB` wts, `1.83×` `262K` KV), while retaining full compatibility with standalone `2× 96 GB` `DeepSeek-V4.1-Flash-SubFP4` (`165.39 / 170.19 GB` OE VRAM).

## [0.5.5] — 2026-12-25

### Added
- **Native Blackwell `W2A8` (`kind::mxf8f6f4`) Zero-Spill Kernel Suite (`subfp4_e8_w2a8.cu`, `--e8-w2a8` / `SUBFP4_E8_W2A8=1`):**
  - Strictly additive CUDA translation unit (`20/20` PTXAS-certified kernels at **`0` register spills, `0 B` stack frame, `max_regs=128`**; all `151/151` prior E8 kernels untouched -> **`171/171` total zero-spill E8 CUDA kernels**).
  - Uses `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` on `sm_120a` with online fused `RHT_128` + `FP8 E4M3` activations and exact post-`K=128` / `GS=16` `UE4M3` weight scaling (**zero checkpoint rewrites**).
  - Eliminates **`99.64%`** of `W2A4`'s True-MXFP4 KL activation tax across `49,128` tokens (`0.10806 -> 0.09893`, matching exact BF16 `W2A16` `0.09890`; `WT2-16K` NLL `1.01352 < 1.01390` `UD-IQ2_XXS`; `Top1 93.04% > 92.97%` `W2A16`).
  - Eliminates `DeepSeek-V4.1` `TP=2` `w2` `1152 -> 1280` padding (`K_STAGE=128`), reclaiming **`1.99 GiB/GPU`** live VRAM (`81.97 -> 79.98 GiB/GPU`) while running faster at non-MTP `c=4` decode (`249.56` vs `242.92 agg tok/s`) and auto-routing sparse `B <= 32, M <= E // 2` to exact `W2A16` GEMV (and cleanly falling back to `W2A16` on `sm_103a`).
- **2-Bit `E8` Quantized `DSpark` (`mtp.0..2`, `4.80 GB`, `5.93×` Compression) & Standalone Release Parity:**
  - Opt-in `_patch_deepseek_v4_dspark_e8_loader` in `vllm_plugin.py` + `e8_dspark` schema validation in `subfp4 verify --deep` (`checkpoint.py`).
  - Quantizes all `3 × 128 = 384` routed draft experts (`mtp.0..2`) with 2-bit `E8` lattice quantization (`GS=128`, `3.52 GB`) while preserving the `1.28 GB` MLA/shared/Markov draft spine in lossless `BF16` (`28.46 GB -> 4.80 GB` = **`2.23 GiB/GPU`** under `TP=2`), cutting the standalone `DeepSeek-V4.1-Flash-SubFP4` release repository by `-23.66 GB` (`298.04 GB -> 274.38 GB`, `44` contiguous shards, `0` symlinks).

### Verified (`v0.5.5` Blackwell & Standalone Certification)
- **Zero-Spill Kernel & CPU Suites:** **`171/171`** zero-spill E8 CUDA kernels (`74` `sm_120a` + `97` `sm_103a`, `0` spills, `0 B` stack), **`10/10`** `pytest` CPU smoke tests (`test_cpu_smoke.py`), and **`16/16`** CPU Z3+NumPy proofs (`PROVED UNSAT`, `16/16` injected bugs caught).
- **Live Standalone `DeepSeek-V4.1-Flash-SubFP4` (`2× RTX PRO 6000 96 GB`, `TP=2`, `vLLM 0.36.0`, `--e8-w2a8 --dspark 4 --cpu-embed --fp8-lm-head`, `0` symlinks):**
  - OpenEvals header sizing: **`165.39 GB` min VRAM / `271.17 GB` unified** (non-MTP `--e8-w2a8`, `249.6 tok/s c=4`) and **`170.19 GB` min VRAM / `275.96 GB` unified** (`--e8-w2a8 --dspark 4`, `+4.80 GB` quantized DSpark).
  - Live `TP=2` standalone boot: `82.42 GiB/GPU` loaded (`90.92 GiB/GPU` post-boot, `4.06 GiB` free), `FULL_AND_PIECEWISE` CUDA Graphs (`7s`, `0.58 GiB`), **`4.67×` `262K` KV slots (`1,225,387` tok)**, `113.24 GiB` host RSS (zero Engram dup).
  - Live standalone telemetry (`50 Hz NVML`): **`140.75 tok/s` `c=1` prose** (`AL=2.612`), **`205.09 tok/s` `c=1` coding** (`AL=4.339`, `83.47%` accept, `2,917 mJ/tok`), **`324.63 agg` (`81.16/req`) `c=4` prose**, **`368.60 agg` (`92.15/req`) `c=4` coding** (`2,005 mJ/tok`), **`7/7` API**, **`12/12` OpenAI `tools=[]`** (`0` leaks, `0` bad JSON), **`2/2` NIAH (`32K` @ `15,437 tok/s`, `250K` @ `14,923 tok/s`)**.
  - Matched head-to-head `2× PRO 6000` proof (`docs/88`): **`2.93×` faster** live SSE `Terminal-Bench 2.1` (`465.6s -> 158.7s`, `5/5` PASS, `AL=2.986`, `0` leaks/`0` bad JSON), `199.86 tok/s` `c=1` coding (`2.62×`, `2.28×` lower `mJ/tok`), `312.49 agg` (`78.12/req`) `c=4` coding (`+28.8%` vs non-MTP `W2A8`), and `6/7` bit-exact greedy parity vs non-MTP `W2A8` (`7/7` exact answers).

## [0.5.4] — 2026-12-25

### Added
- **Low-VRAM Runtime Quantization & Exact `W2A16` Mode (`docs/81`):**
  - `--fp8-lm-head` (`_SubFP4FP8LMHeadMethod`) and `--fp8-embed` (`_SubFP4FP8EmbeddingMethod`): chunked on-load per-row FP8 `E4M3` quantization with zero checkpoint rewrite and full `torch.compile` + CUDA Graph compatibility.
  - CUDA-Graph-safe UVA zero-copy `--cpu-embed` (`_SubFP4CPUEmbeddingMethod`, `subfp4::uva_cpu_embedding`): Triton zero-copy PCIe gather from pinned host RAM reading the live host address through a 1-element GPU `int64` buffer (`subfp4_cpu_host_ptr`), verified bit-exact under CUDA Graph capture and dynamic pointer swaps.
  - Exact `--e8-w2a16` (`SUBFP4_E8_W2A16=1`, `torch.ops.subfp4.e8_gemm_w2a16`): routes `B <= 4` through zero-spill `E8_GEMV` and `B > 4` through `<=64 MiB` N-tiled `e8_dequant -> torch.mm` for activation-quantization-free prefill/batched execution.
- **General Multi-GPU Tensor Parallelism (`TP >= 2`, `docs/83`):**
  - Multi-device runtime isolation (`SubFP4E8Runtime._insts` and `SubFP4E8MoERuntime._insts` keyed by `torch.cuda.current_device()`) and `fcntl.flock` concurrent cold-JIT `.so` build locking (`_so_compile_lock`).
  - Authoritative `_resolve_tp_rank_and_size` on-the-fly sharding across both `SubFP4E8MoEMethod` and `SubFP4E8LinearMethod` preserving bit-exact `RHT_128` alignment without checkpoint rewrites.
  - Automatic zero-error `w2` `K256` padding (`SUBFP4_MOE_PAD_K256=1`, default on): appends a zero `K=128` block when `K_part % 256 == 128` (e.g., `DeepSeek-V4.1` `TP=2` `I_part=1152 -> 1280`), achieving `0.000000` math error and `6.73×` faster `B=2048` prefill.
  - Zero-duplication TP-sharded Engram streaming (`_stream_safetensor_into_tensor_inplace(..., row_start=engram_vocab_start)`) + rolling 2-shard `POSIX_FADV_DONTNEED` eviction (`112.60 GiB` total host RSS across `TP=2` workers vs `~200+ GiB` duplicated).
  - Safe `M > 32768` chunking inside `_e8_moe_gemm_op` GEMV fallback to stay strictly within CUDA `gridDim.z <= 65535`.
- **Native Mixed-Precision `MXFP4` + `E8-gs16` + `MXFP8` Spine Support (`docs/85`):**
  - Extended `SubFP4Config` (`spine_mxfp8`, `mxfp4_layers`, `e8_gs16_layers`, `e8_w2_gs16_layers`) to route native `32×32` `MXFP8` MLA/shared-expert spines to `FlashInferCutlassMxfp8LinearKernel` / `DeepGemmMxfp8BmmLinearKernel`, lossless `MXFP4` MoE layers to `DeepGemmFP4Experts` (`sm_120a`) / `TrtLlmMxfp4Mxfp8ExpertsModular` (`sm_103a`), and per-layer `gs=16` E8 experts inside `FULL_AND_PIECEWISE` CUDA Graphs, with `F8_E8M0` parallel `os.pread` streaming and updated `subfp4 verify --deep`.
- **GitHub Actions CPU CI (`.github/workflows/ci.yml`):** Automated `pytest tests/test_cpu_smoke.py` and `python -m subfp4.z3_proofs --no-save` verification on push and pull requests.

### Fixed
- **AOT Compile-Cache Hash Isolation (`vLLM 0.35.0`, `docs/81`):** Patched `vllm.compilation.caching.aot_compile_hash_factors` and `vllm.compilation.backends.compute_env_and_config_hashes` to mix active `subfp4` runtime flags into compile hashes and replaced baked UVA host pointers with GPU tensor indirection, eliminating cross-mode AOT cache collisions and warm-restart illegal-address faults.

### Verified (`v0.5.4` Blackwell Certification — `0` `.cu`/`.cuh` Edits)
- **Zero Kernel Regressions:** All `151/151` zero-spill E8 CUDA kernels (`54` `sm_120a` + `97` `sm_103a`) and `16/16` CPU Z3+NumPy proofs preserved untouched; `9/9` `pytest` unit tests passing.
- **Live `DeepSeek-V4.1-Flash-SubFP4 v2` (`2× RTX PRO 6000 96 GB`, `TP=2`, `262,144` ctx, `docs/85`):** `33× E8-gs128` + `4× E8-gs16` + `3×` lossless `MXFP4` + native `MXFP8` spine (`165.39 GB` OpenEvals min VRAM / `271.17 GB` unified w/ `--cpu-embed --fp8-lm-head`), `4.99×` `262K` KV slots (`1.31M` tok), `112.60 GiB` host RSS, `73.06` `c=1` / `240.04 agg tok/s` `c=4` (`60.01/req`, `582.9 W`, `2,428 mJ/tok`), `250K` prefill in `15.96s` (`15,664 tok/s`), `3/3` NIAH, `12/12` tools, matched True KL vs 40/40 `MXFP4` cut `-39.66%` (`W2A16`) / `-39.07%` (`W2A4`) vs `v1`, and `13/19 (68.4%)` live SSE official `Terminal-Bench 2.1` (`0` leaks/`0` loops/`0` timeouts across `510` calls).
- **Live `Muse-Glimmer-1.5-30B-SubFP4 v3` (`docs/82`):** `87.52% ± 1.06%` Official `796`-task Clean-6 (`98.05%` Dense, `MMLU-Pro 74.0% +4.5 pp`, `MATH-500 86.0% +3.0 pp`, `0/796` loops), `376.21 tok/s` coding `c=1` w/ `DFlash-2` (`AL=7.068`, `7/7` PASS) on `1× RTX 5090`, and `221.75 tok/s c=4` + `3/3` NIAH + `12/12` tools at `262K` ctx on `1× RTX PRO 6000` (`8.08 GiB` text GPU weights; enforced `13 GB` cap untested).

## [0.5.3] — 2026-12-23

### Added
- **Unified Hugging Face Hub & Local Resolver (`subfp4.checkpoint.resolve_model_dir`):** Both `subfp4 verify` and `subfp4 serve` now accept Hugging Face repository IDs directly (with `--revision <sha>` pinning) while preserving `--served-model-name`.
- **Direct Public-Layout `DeepSeek-V4.1-Flash-552B` Serving & `--dspark [N]` CLI:** Boots unmodified 49-shard `packed_e8_v1` checkpoints directly with zero local staging or `--engram-stream-dir` flags, using bounded 3-shard parallel `os.pread` prefetch (`-28%` direct S3-FUSE load time) + `POSIX_FADV_DONTNEED` hints + dynamic Engram projection/table streaming.
- **Native CUTLASS Auto-Discovery (`sm_103a`):** Automatically discovers `flashinfer/data/cutlass/include` in stock `vllm/vllm-openai:latest` containers (while still honoring `CUTLASS_PATH`).
- **Pinned Optional Extras:** `[serve]` (`vllm==0.35.0`, `huggingface_hub>=2.0,<3.0`) and `[proofs]` (`z3-solver>=4.12.0`).

### Security & Hygiene
- Removed automatic `--trust-remote-code` injection in `subfp4 serve` (now explicit user opt-in only).
- Added CLI secret redaction (`--api-key`, `--hf-token`) in startup logs.
- Moved JIT `.so` cache exclusively to user-private `~/.cache/subfp4/so_cache` (`0o700`) keyed by exact 20-char SHA-256 `(source, arch, nvcc+cuda, torch, compile_flags)`.
- Defaulted `python -m subfp4.z3_proofs` output to writable `~/.cache/subfp4/z3_subfp4_proofs.json` (`--out` / `--no-save`).
- Updated `copy_tokenizer_files()` to preserve upstream `LICENSE*`, `NOTICE*`, `USAGE_POLICY*`, and nested `encoding/*` directories.

### Verified (`v0.5.3` Blackwell Certification)
- **Fresh Cold-JIT PTXAS Audit (zero precompiled cache):** `151/151` E8 CUDA kernels (`54/54` `sm_120a` + `97/97` `sm_103a`) compiled with `0` register spills and `0 B` stack frame (`nvcc 13.2.86`).
- **Live `Muse-Glimmer-1.5-30B-E8 v2` (`1× RTX 5090`):** Matched `DFlash-2 spec=15` hits `353.43 tok/s` coding (`3.42×`), `220.97 tok/s` prose (`2.13×`), and `7/7` (`100%`) live verbatim API execution (`AL=7.033`).
- **Live `DeepSeek-V4.1-Flash-552B-E8` (`1× B300`, unmodified 49 shards):** Matched `--dspark 4` hits `256.54 tok/s` coding (`2.32×`, `-58.5%` energy), `170.74 tok/s` prose (`1.53×`), `648.90 tok/s` `c=8` (`1.45×`), and `7/7` (`100%`) live verbatim API execution (`AL=4.581`).

## [0.5.2] — 2026-12-23
- Added `--cpu-embed` tight-fit `RTX 5090` serving support for large MoE checkpoints (`29.86 GiB` model allocation) and self-contained `vllm.general_plugins` entry-point registration.

## [0.5.1] — 2026-12-22
- Added 1-flag `--mtp` and `--dflash` speculative decoding presets and `append_mtp_shard` checkpoint utility.

## [0.5.0] — 2026-12-22
- Added architecture-portable `packed_e8_v1` safetensors format, zero-BF16-OOM streaming loader, `subfp4` CLI (`serve` / `verify` / `info`), and live `vLLM 0.35.0` quantization plugin.

## [0.4.0] — 2026-12-22
- Introduced SubFP4 2-bit $E_8$ lattice quantization (`E8-E2M1-1KB-RM13` structured 16-bit codebook, `2.0625 bpw` core payload + group scales, `2.06 KB` zero-SFU SMEM decoder, online zero-SMEM `RHT_128`, unified Dense + single-launch Fused MoE kernels across `sm_120a` and `sm_103a`, and `16/16` Z3+NumPy CPU correctness suite).
