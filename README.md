# SubFP4

SubFP4 is an Apache-2.0 vLLM plugin and PyTorch CUDA kernel library for NVIDIA Blackwell (`sm_120a`, `sm_103a`). It combines ~2-bit mixed-codec lattice/trellis weight quantization with collision-free `E8-KV` cache compression up to `1,048,576` (`1M`) context tokens so dense 30B-class models serve in under `10 GiB` at `250K` and under `14 GiB` at `1M`.

[Quickstart](#quickstart) · [How it works](#how-it-works) · [Reference checkpoint (`v0.7.0`)](#reference-checkpoint) · [When to use](#when-to-use-subfp4) · [Verification](#verification) · [Technical report](https://thalientlabs.ai/research/subfp4)

## Why SubFP4 (`v0.7.0`)

All `v0.7.0` serving and quality results below are measured live end-to-end with fused `subfp4==0.7.0` inside `vllm/vllm-openai:v0.36.0` on `1× NVIDIA RTX PRO 6000` (Blackwell `sm_120a`, text-only, `20 Hz` `pynvml` / `nvidia-smi`).

| Metric | Live `v0.7.0` Results (`Muse-Glimmer-1.5-30B-SubFP4`) |
|---|---|
| **GPU weights & peak VRAM** | **`7.48 GB`** GPU text weights (`7,483,735,856 B`; `~14.01 GB` full HF repo incl. pinned-CPU `2.69 GB` `embed_tokens` + `3.84 GB` preserved BF16 vision tensors).<br>**Live `250K` (`262,144`) active peak:** **`9.85 GiB`** (`9.22 GiB` `nvidia-smi`) with `e8_k4v2`, **`9.70 GiB`** (`9.08 GiB` smi) with `e8_k2v2_qjl` — **5.87× less peak VRAM (`-83.0%`)** than dense BF16 (`57.82 GiB`) and **2.09× less** than Meta NVFP4 (`20.60 GiB`) on the same GPU.<br>**Live `1M` (`1,048,576`, zero truncation) active peak:** **`13.55 GiB`** (`12.93 GiB` smi) with `e8_k4v2`, **`12.90 GiB`** (`12.28 GiB` smi) with `e8_k2v2_qjl` — **1M Passkey NIAH PASS** on both. |
| **Live quality (`408`-task unsaturated + `RULER-18`)** | **Live fused `408`-task 3-bench macro** (`GPQA Diamond 198` + `AIME 24/25 60` + `LiveCodeBench v6 150`, `T=0.0`, `reasoning_effort="medium"`, `e8_k4v2`): **`80.44% ± 2.11%`** (`323/408`: GPQA **`81.31%`**, AIME **`86.67%`**, LCB v6 **`73.33%`**) — **`+10.85 pp`** (`p = 1.25e-5`) over `v0.6.2` (`69.58%`), **`+0.94 ± 2.15 pp`** vs `ISTA IQ2_XS` (`79.49%` @ `11.62 GiB`, 95% CI `[-3.27, +5.16] pp`, `p = 1.0`), **`−2.24 ± 2.33 pp`** vs `Ora 2.5bpw` (`82.67%` @ `11.68 GiB`, 95% CI `[-6.80, +2.32] pp`, `p = 0.134`, equivalence unresolved; `14/18` vs `17/18` RULER) while using `1.78–1.83 GiB` less VRAM and decoding `+27.5%` faster, **`+22.78 pp`** over `Ternary-Bonsai-2.5` (`57.66%` @ `16.51 GiB`), and **`+59.50 pp`** over `Bonsai-27B Q1_0` (`20.94%` @ `9.68 GiB`).<br>**Live fused `64K/128K/250K` `RULER-18`:** **`14/18` (`77.8%`)** on both `e8_k4v2` (`250K: 5/6`, `128K: 5/6`, `64K: 4/6`; `19/24` MK-NIAH keys, `6/6` VarTrack, `5/6` AggSum) and `e8_k2v2_qjl` — 1 task below dense BF16 (`15/18`, `2W/3L`, `p = 1.0`, `N = 18` unresolved) and trailing `Ora`/`ISTA` (`17/18`) and `UD-IQ2_XXS`/`NVFP4` (`18/18`). |
| **Decode throughput & energy (`sm_120a`)** | **Same-GPU `1× RTX PRO 6000` (`250K`):** **`74.34 tok/s`** (`97.8 s` TTFT, **`4,867 mJ/tok`**) with `e8_k4v2` (`80.58 tok/s` short `B=1`) and **`64.22 tok/s`** (`100.1 s` TTFT, `5,248 mJ/tok`) with `e8_k2v2_qjl` — **3.06× faster** and **70.0% lower decode energy** than dense BF16 (`24.32 tok/s`, `16,239 mJ/tok`), and **1.40× faster** than Meta NVFP4 (`52.96 tok/s`, `7,436 mJ/tok`).<br>**Same-GPU `1× RTX PRO 6000` (`1M`):** **`67.36 tok/s`** (`627.6 s` TTFT) with `e8_k4v2`, **`56.71 tok/s`** (`626.0 s` TTFT) with `e8_k2v2_qjl`.<br>**Standalone RTX 5090 kernel benchmark:** Up to **2.00× faster** 30B decode vs measured `cuBLASLt NVFP4` at `B=1` (`1.63×` at `B=8`, `1.26×` at `B=32`); `cuBLASLt NVFP4` leads on compute-bound `pp2048` prefill. |
| **KV cache (`collision-free 1M E8-KV`)** | **4.3×–5.1× smaller** total Muse KV cache (`e8_k4v2` at `106 B/head/tok`, `e8_k2v2_qjl` at `84 B/head/tok`, global layers compressed while sliding-window layers stay BF16). Scheduler-owned collision-free `(req_slot, req_epoch)` tracking, flattened split scratch (`<= 13.44 MB` through `c=16`), and GQA-native fused prefill scale cleanly to `1,048,576` tokens. |
| **Kernels & formal verification** | NVIDIA Blackwell (`sm_120a`, `sm_103a`). **`71/71`** `v0.7.0` `sm_120a` CUDA kernels (`51` mixed-codec + `20` 1M E8-KV) compiled with **0 register spills and 0 B stack** (`nvcc 13.2`), **`0.346 ms`** `B=1` `461 MB E8+NVFP4+r64 head`, **`27/27` Z3 SMT theorems PROVED UNSAT** through `1M` context & `1,024` splits (`27/27` injected bugs caught). [Apache-2.0](LICENSE). |

## How it works

1. **Mixed-codec ~2-bit decoder weights:** Across the 416 decoder linear projections of `Muse-Glimmer-1.5-30B-SubFP4`, each matrix uses the codec that fits its sensitivity budget:
   - **`E8 + 16-byte E4M3 table`** (`195` matrices): 16-bit E8 lattice codes (`E8-E2M1-1KB-RM13`) decoded in registers via a 2 KB shared-memory lookup table and a 16-byte `4×4` E4M3 scale table with fused online `RHT_128`.
   - **`2-bit L=14 16×8 cyclic trellis`** (`74` matrices): zero-table 2-bit shift-register trellis decoding in registers with `RHT_128`.
   - **`24-bit scaled residual E8`** (`43` sensitive matrices): 16-bit base E8 code plus an 8-bit scaled E8 residual vector (`e8_res24`) for high-sensitivity projections.
   - **`Q8_0 K/V`** (`104` `k_proj`/`v_proj` matrices): 8-bit `GS=32` K/V projections (`188.3 MB`) preserving attention key/value fidelity.
2. **Compact `461 MB E8+NVFP4+r64 head`:** Splits the `202,048 × 6,656` output head into `8,192` hot NVFP4 rows, `193,856` cold E8 rows, and a rank-64 BF16 residual — cutting the head from `2.69 GB` BF16 to `461.45 MB` with `0.346 ms` `B=1` latency and zero full-vocab BF16 staging (`1.21 MB` `B=1` alloc delta).
3. **Accuracy-first `Tiled W2A16` default:** Uses `W2A16` GEMV for small decode batches (`B <= 16`) and accuracy-first `Tiled W2A16` for prefill/large batches (`<= 0.29%` max rel RMS vs CPU reference; opt-in `W2A8` via `SUBFP4_E8_W2A8=1`).
4. **Collision-free `1M E8-KV`:** Compresses global attention KV caches with E8 lattice quantization while leaving sliding-window layers in BF16, using scheduler-owned request slots (`E8KVRequestSlotManager`), automatic prefix-caching protection for `E8-KV` dtypes, and flattened Split-K FlashDecoding verified to `1,048,576` tokens.

## Quickstart

### Install inside Docker (`vllm/vllm-openai:v0.36.0`)

Pin vLLM to `0.36.0` (CUDA 13.2, PyTorch 2.14.0+cu132); newer builds may change `sm_120a` KV cache defaults. `nvcc`, `g++`, and `ninja` are pre-installed in this image. First startup takes ~2–3 minutes for one-time kernel compilation and CUDA graph capture (cached on subsequent boots).

```bash
docker run --rm --gpus all --ipc=host -p 8000:8000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  vllm/vllm-openai:v0.36.0 \
  bash -lc 'pip install --no-deps "subfp4==0.7.1" && \
    VLLM_KV_CACHE_LAYOUT=HND SUBFP4_CPU_EMBED=1 \
    vllm serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
      --quantization subfp4_e8 --dtype bfloat16 --language-model-only \
      --kv-cache-dtype e8_k4v2 --kv-cache-dtype-skip-layers sliding_window \
      --block-size 128 --attention-backend TRITON_ATTN \
      --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1000000000 \
      --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 512 \
      --compilation-config "{\"cudagraph_capture_sizes\": [1, 2]}" \
      --no-enable-prefix-caching --enable-auto-tool-choice \
      --tool-call-parser muse --reasoning-parser muse \
      --port 8000'
```

Or install and verify inside an existing `vllm/vllm-openai:v0.36.0` container:

```bash
pip install --no-deps "subfp4==0.7.1"
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4
```

### Serve `262K` or `1M` (`1,048,576`) context

- **`262K` compact cache (`9.70 GiB` active peak on RTX PRO 6000):** swap `--kv-cache-dtype e8_k4v2 --kv-cache-memory-bytes 1000000000` for `--kv-cache-dtype e8_k2v2_qjl --kv-cache-memory-bytes 840000000` (`299,764` KV tokens, `1.14× 262K`).
- **`1M` (`1,048,576`) context (`13.55 GiB` `e8_k4v2` / `12.90 GiB` `e8_k2v2_qjl` on RTX PRO 6000):** set `--max-model-len 1048576 --max-num-batched-tokens 4096 --kv-cache-memory-bytes 3700000000` (for `e8_k4v2`, `1,087,243` KV tokens) or `3000000000` (for `e8_k2v2_qjl`, `1,112,433` KV tokens) with `SUBFP4_E8_KV_PREFILL_TILE_TOKENS=16384`.
- **`SUBFP4_CPU_EMBED=1`:** streams the `2.69 GB` BF16 `embed_tokens` table directly into pinned host RAM (`0 MB` GPU load spike). `subfp4>=0.7.0` also automatically disables vLLM automatic prefix caching when an `E8-KV` cache dtype is active.
- **Backward compatibility (`subfp4==0.6.2`):** `subfp4==0.7.1` continues to verify and load prior `v0.6.2` checkpoints (pinned at `revision="v0.6.2"` on Hugging Face), with identical zero-spill CUDA kernels and runtime behavior to `v0.7.0`.

## Reference checkpoint

**[ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4)** (`7.48 GB` GPU text weights across 7 safetensors shards, `~14.01 GB` full HF repository).

### Live `250K` & `1M` telemetry (`1× RTX PRO 6000`, `subfp4==0.7.0`, `vLLM 0.36.0`)

Measured from a `0.0 MiB` GPU baseline with `20 Hz` `pynvml` and `nvidia-smi` polling (text-only `--language-model-only`):

| Context | KV mode | Cold peak (`pynvml`) | Active peak (`pynvml` / `smi`) | Short `B=1` decode | Long decode | TTFT | Decode energy | Live checks |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `262,144` (`250K`) | `e8_k4v2` (`1.00 GB` KV) | `9.82 GiB` | **`9.85 GiB`** / `9.22 GiB` | `80.58 tok/s` | **`74.34 tok/s`** | `97.8 s` | **`4,867 mJ/tok`** | 7/7 API · 12/12 tools · 3/3 NIAH |
| `262,144` (`250K`) | `e8_k2v2_qjl` (`0.84 GB` KV) | `9.68 GiB` | **`9.70 GiB`** / `9.08 GiB` | `69.80 tok/s` | **`64.22 tok/s`** | `100.1 s` | `5,248 mJ/tok` | 7/7 API · 12/12 tools · 3/3 NIAH |
| `1,048,576` (`1M`) | `e8_k4v2` (`3.70 GB` KV) | `12.42 GiB` | **`13.55 GiB`** / `12.93 GiB` | — | **`67.36 tok/s`** | `627.6 s` | `6,090 mJ/tok` | 0-trunc (`1,048,448`) · 1M NIAH PASS |
| `1,048,576` (`1M`) | `e8_k2v2_qjl` (`3.00 GB` KV) | `11.77 GiB` | **`12.90 GiB`** / `12.28 GiB` | — | **`56.71 tok/s`** | `626.0 s` | `6,912 mJ/tok` | 0-trunc (`1,048,448`) · 1M NIAH PASS |

### Live fused `408`-task unsaturated suite & `RULER-18` (`1× RTX PRO 6000`)

Evaluated live through the serving engine (`T=0.0`, `reasoning_effort="medium"`, exact same-prompt paired comparisons across `N=408` tasks and `18` long-context RULER tasks at `64K/128K/250K`):

| Model (KV mode) | 250K peak (PRO 6000) | GPQA Diamond (`198`) | AIME 24/25 (`60`) | LiveCodeBench v6 (`150`) | 3-Bench Macro ± SE (`408`) | Paired `p` vs `v0.7.0` | `RULER-18` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Dense BF16 (`BF16 KV`) | `57.82 GiB` | `88.38%` | `91.67%` | `81.33%` | `87.13% ± 1.77%` (`352`) | `2.04e-4` | `15/18` (`83.3%`) |
| Muse Meta NVFP4 (`BF16 KV`) | `20.60 GiB` | `83.84%` | `88.33%` | `81.33%` | `84.50% ± 1.95%` (`341`) | `0.022` | `18/18` (`100%`) |
| Muse `UD-IQ2_XXS` (`Q8_0 KV`) | `13.06 GiB` | `86.87%` | `88.33%` | `77.33%` | `84.18% ± 1.96%` (`341`) | `0.020` | `18/18` (`100%`) |
| Muse `Ora 2.5bpw` (`Q8_0 KV`) | `11.68 GiB` | `85.35%` | `86.67%` | `76.00%` | `82.67% ± 2.05%` (`335`) | `-2.24 pp` (`[-6.80,+2.32]`, `p=0.134`) | `17/18` (`94.4%`) |
| **Muse SubFP4 `v0.7.0` (`e8_k4v2`)** | **`9.85 GiB`** | **`81.31%`** (`161`) | **`86.67%`** (`52`) | **`73.33%`** (`110`) | **`80.44% ± 2.11%`** (`323`) | — | **`14/18`** (`77.8%`) |
| Muse `ISTA IQ2_XS` (`Q8_0 KV`) | `11.62 GiB` | `81.82%` | `83.33%` | `73.33%` | `79.49% ± 2.20%` (`322`) | `1.000` | `17/18` (`94.4%`) |
| Muse SubFP4 `v0.6.2` (`e8_k4v2`) | `10.13 GiB` | `74.75%` | `70.00%` | `64.00%` | `69.58% ± 2.58%` (`286`) | `1.25e-5` | `12/18` (`66.7%`) |
| `Ternary-Bonsai-2.5 27B PTQ1_0` | `16.51 GiB` (`Q4_0 KV`) | `63.64%` | `63.33%` | `46.00%` | `57.66% ± 2.73%` (`233`) | `6.01e-19` | `18/18` (`100%`) |
| `Bonsai-27B Q1_0` | `9.68 GiB` (`Q4_0 KV`) | `32.83%` | `6.67%` | `23.33%` | `20.94% ± 1.93%` (`104`) | `1.02e-60` | `8/18` (`44.4%`) |

See the [Muse-Glimmer-1.5-30B-SubFP4 model card](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) and [technical report](https://thalientlabs.ai/research/subfp4) for full latency, energy, and per-length RULER breakdowns.

## Decode vs prefill (standalone RTX 5090 NVFP4 comparison)

A standalone CUDA-graph benchmark compared a 52-layer SubFP4 30B model against measured `cuBLASLt NVFP4` on one RTX 5090 (`KV=512`, matching FP8 output heads):

| Workload | SubFP4 (tok/s) | NVFP4 (tok/s) | Faster engine |
|---|---:|---:|---|
| Decode, batch 1 | 126.0 | 63.0 | SubFP4 by 2.00× |
| Decode, batch 8 | 815.3 | 500.8 | SubFP4 by 1.63× |
| Decode, batch 32 | 2,303.8 | 1,826.6 | SubFP4 by 1.26× |
| Prefill, 2,048 tokens | 8,207 | 16,950 | NVFP4 by 2.07× |

## When to use SubFP4

- **Memory-bandwidth-bound decode on Blackwell (`sm_120a`).** Single-stream and small-batch inference (`B=1..32`) on Blackwell workstations and consumer GPUs where ~2-bit weights beat 4-bit NVFP4 on both VRAM and decode speed.
- **Ultra-long contexts (`262K`–`1M`) under tight VRAM.** Use `collision-free 1M E8-KV` when global KV cache memory limits context length.
- **Single-GPU capacity.** Use SubFP4 when 4-bit weights exceed one GPU's VRAM, including on NVIDIA B300 (`sm_103a`).

### When not to use it

- **Non-Blackwell GPUs.** Requires Blackwell `sm_120a` or `sm_103a`. B200 (`sm_100a`) dispatch is experimental and unqualified; Hopper, Ada, and Ampere are unsupported.
- **Compute-bound prefill.** Native `cuBLASLt NVFP4` is 2.07× faster on dense `pp2048` prefill (`16,950` vs `8,207 tok/s` on RTX 5090).
- **16 GB+ GPUs where 2.5 bpw GGUFs fit with `FP16 KV` at `250K`.** At `250K` on RTX PRO 6000, higher-bitrate `2.5 bpw` GGUFs with `FP16 KV` (`~13.0 GiB` peak) decode faster (`88–91 tok/s`, though prefill is slower at `~185 s`).

### Tested limits

- **Physical 12 GB (`262K`) and 16 GB (`1M`) consumer desktop cards not yet directly run on `v0.7.0`.** All `v0.7.0` serving, VRAM, and quality numbers above were measured live on `1× RTX PRO 6000` (Blackwell `sm_120a`, text-only). Direct physical desktop runs on 12 GB and 16 GB Blackwell consumer cards for `v0.7.0` are pending.
- **Text-only serving.** Only `--language-model-only` was verified; multimodal vision inference remains untested.
- **vLLM version pin.** Serving was verified with `vLLM 0.36.0` (`vllm/vllm-openai:v0.36.0`); newer upstream builds may change `sm_120a` KV cache defaults.

## Python API

```python
import torch
import subfp4
from subfp4.e8_codebook import quantize_e8_e2m1
from subfp4.checkpoint import make_rht_signs_i8

N, K, B = 4096, 4096, 32
W_bf16 = torch.randn(N, K, dtype=torch.bfloat16, device="cuda") * 0.02
x_bf16 = torch.randn(B, K, dtype=torch.bfloat16, device="cuda")
rht_signs = make_rht_signs_i8(K, seed=42).cuda()

q = quantize_e8_e2m1(W_bf16, group_size=16, apply_rht128=True, rht_signs=rht_signs, scale_dtype="ue4m3")
packed = subfp4.pack_e8(q["codes"], scales_f16=q["scales_f16"], group_size=16)
y = subfp4.e8_gemm_w2a8(
    x_bf16, packed["weight"], packed["scales"], packed["alpha_row"],
    group_size=16, scales_f16=packed.get("scales_f16"), apply_rht128=True, rht_signs=q["rht_signs"],
)
```

## Verification

All `71/71` `v0.7.0` `sm_120a` CUDA kernels (`51` mixed-codec kernels in `subfp4_mixed_sm120.cu` + `20` `1M` E8-KV kernels in `subfp4_e8_kv_sm120.cu`) compiled with zero register spills and `0 B` stack allocation under `nvcc 13.2`, with `<= 0.32%` max rel RMS vs CPU references across all weight codecs and `<= 0.49%` E8-KV prefill/decode parity. Run the `27/27` Z3 SMT formal proofs and CPU `pytest` suite from the repository root:

```bash
pip install -e ".[proofs,dev]"
python -m subfp4.z3_proofs --no-save
pytest tests/ -v
```

## Custom deployments & contact

For teams deploying long-context inference on NVIDIA Blackwell (`RTX PRO 6000` / `B200` / `B300`) or looking for custom model compression and `E8-KV` integration, reach out at [thalientlabs.ai/#contact](https://thalientlabs.ai/#contact) (`hi@thalientlabs.ai`).

## License, prior work and citation

`subfp4` is licensed under the [Apache-2.0 License](LICENSE) (Thalient Labs). `Muse-Glimmer-1.5-30B-SubFP4` retains its upstream Apache-2.0 license and Meta's `USAGE_POLICY.md`.

SubFP4 builds on QuIP#, QTIP, NestQuant, and E8-QAT.

```bibtex
@misc{thalient2026subfp4,
  title  = {SubFP4: 2-Bit E8 Lattice Quantization Directly Inside NVIDIA Blackwell NVFP4 Tensor Cores},
  author = {Thalient Labs},
  year   = {2026},
  url    = {https://thalientlabs.ai/research/subfp4}
}
```
