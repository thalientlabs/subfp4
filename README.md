# SubFP4

SubFP4 is an Apache-2.0 vLLM plugin and PyTorch CUDA kernel library for NVIDIA Blackwell. It compresses weights to ~2 bits and KV caches to ~3 bits so the GPU reads less data for each generated token.

[Quickstart](#quickstart) · [How it works](#how-it-works) · [When to use](#when-to-use-subfp4) · [Reference checkpoint](#reference-checkpoint) · [Technical report](https://thalientlabs.ai/research/subfp4)

## Why SubFP4

| Metric | Results |
|---|---|
| **Weights and peak VRAM** | **2.0625–2.125 bits/weight** including scales: **2.12×–2.18× smaller** than 4-bit NVFP4 (`4.50 bpw`) and **7.53×–7.76× smaller** than BF16.<br>On a physical consumer **16 GB RTX 5070 Ti** desktop, Muse 30B SubFP4 at 250K context peaked at **9.94 GiB** (`5.68 GiB` free) with `e8_k4v2` and **9.79 GiB** (`5.83 GiB` free) with `e8_k2v2_qjl`. In a controlled same-GPU comparison on RTX PRO 6000, total peak VRAM dropped **5.7× (82.5%)** vs dense BF16 (`10.13 GiB` vs `57.82 GiB`). |
| **Decode on GDDR7** (`sm_120a`) | **Consumer RTX 5070 Ti (16 GB)** · **63.22 tok/s** short / **57.55 tok/s** at 250K (`e8_k4v2`), and **56.94** / **50.98 tok/s** (`e8_k2v2_qjl`).<br>**Same-GPU RTX PRO 6000** · **3.19× faster** decode at 250K vs dense BF16 (`77.65` vs `24.32 tok/s`).<br>**Standalone RTX 5090 benchmark** · Up to **2.00× faster** 30B decode vs measured `cuBLASLt NVFP4` at `B=1`, `1.63×` at `B=8`, and `1.26×` at `B=32`.<br>**Dense GEMV/GEMM kernel benchmark** · **1.47×–2.31× faster** than measured `cuBLASLt NVFP4` on `28672×8192` GEMV/GEMM at `B=1..32`.<br>These gains apply to memory-bandwidth-bound decode; `cuBLASLt NVFP4` leads on compute-bound `pp2048` prefill. |
| **KV cache (`E8-KV`)** | **4.3×–5.1× smaller** total Muse KV cache at 262K (`0.835 GB` with `e8_k4v2` or `0.699 GB` with `e8_k2v2_qjl` vs `3.57 GB` BF16). Global layers alone shrink `4.8×–6.1×`.<br>Isolated `sm_120a` FlashDecoding with `e8_k4v2` ran **3.36×–4.40× faster** than PyTorch BF16 SDPA. |
| **Energy and power** | **Consumer RTX 5070 Ti (16 GB)** · **2,241 mJ/tok** short (`141.7 W`) and **3,770 mJ/tok** at 250K (`217.0 W`).<br>**Same-GPU RTX PRO 6000** · **70.5% lower** decode energy at 250K vs dense BF16 (`4,791` vs `16,239 mJ/tok`).<br>**Standalone RTX 5090 benchmark** · **1.68× lower** decode energy at `B=1` vs `cuBLASLt NVFP4` (`3,718` vs `6,250 mJ/tok`).<br>**NVIDIA B300 MoE kernel benchmark** · Up to **348 W lower** board draw vs fused BF16 at `B=128`. |
| **Hardware and verification** | NVIDIA Blackwell (`sm_120a`, `sm_103a`). `196/196` production `sm_120a` CUDA kernels compiled with zero register spills (`nvcc 13.2`), `22` CPU Z3/NumPy checks, `18` Linux `pytest` tests. [Apache-2.0](LICENSE). |

## How it works

1. Each 16-bit E8 lattice code (`E8-E2M1-1KB-RM13`) encodes eight quantized weights whose coordinates land directly on Blackwell's native `E2M1` FP4 grid.
2. Kernels unpack codes in registers through a 2 KB shared-memory lookup table, fuse the online `RHT_128` rotation, and feed Blackwell FP4 Tensor Cores directly (`mma.sync` / `tcgen05`).
3. Dequantized weights are never materialized in VRAM, roughly halving GDDR7 weight reads compared with 4-bit NVFP4.
4. `E8-KV` applies the same E8 lattice compression to global attention layers while keeping sliding-window layers in BF16.

## Quickstart

### Install

Run inside `vllm/vllm-openai:v0.36.0` with GPU access (`docker run --gpus all --ipc=host`, CUDA 13.2, PyTorch 2.14.0+cu132). Pin vLLM to `0.36.0` because newer builds may change `sm_120a` KV cache defaults. `nvcc`, `g++`, and `ninja` are pre-installed in this image; first startup takes ~3 minutes for one-time kernel compilation and CUDA graph capture (cached on subsequent boots).

```bash
pip install --no-deps "subfp4==0.6.2"
subfp4 verify --deep ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4
```

### Serve Muse 30B SubFP4

This text-only configuration serves one request at a time through 250K context on Blackwell (verified on both a 16 GB RTX 5070 Ti desktop and a 96 GB RTX PRO 6000):

```bash
VLLM_KV_CACHE_LAYOUT=HND SUBFP4_CPU_EMBED=1 \
vllm serve ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4 \
  --quantization subfp4_e8 --dtype bfloat16 --language-model-only \
  --kv-cache-dtype e8_k4v2 --kv-cache-dtype-skip-layers sliding_window \
  --block-size 128 --attention-backend TRITON_ATTN \
  --gpu-memory-utilization 0.80 --kv-cache-memory-bytes 1000000000 \
  --max-model-len 262144 --max-num-seqs 1 --max-num-batched-tokens 512 \
  --compilation-config '{"cudagraph_capture_sizes": [1, 2]}' \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser muse --reasoning-parser muse \
  --port 8000
```

Pass `--gpu-memory-utilization 0.80` on 16 GB desktop cards so vLLM's default `0.92` startup free-memory check does not trip over desktop compositor VRAM (`--kv-cache-memory-bytes` sets the `282,800`-token KV pool directly and ignores `--gpu-memory-utilization` for KV sizing). On Windows, `SUBFP4_CPU_EMBED=1` places the `2.69 GB` embedding table in pinned host RAM (reported as ~4.2 GB of Shared GPU Memory in Task Manager while dedicated VRAM stays at `9.94 GiB` with `5.68 GiB` free). For a smaller cache (`9.79 GiB` active 250K decode peak on RTX 5070 Ti, `9.997 GiB` on RTX PRO 6000), change `--kv-cache-dtype` to `e8_k2v2_qjl` and `--kv-cache-memory-bytes` to `840000000`.

## Reference checkpoint

**[ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4)**

### Consumer 16 GB desktop (`1× RTX 5070 Ti`, Windows 11 + Docker WSL2)

Verified unauthenticated from public PyPI (`subfp4==0.6.1`; `0.6.2` has identical kernels, measured on the identical `7.63 GB` E8 weight/kernel layout, `vllm/vllm-openai:v0.36.0`, `--gpu-memory-utilization 0.80`, text-only) after a 249,531-token prompt:

| Configuration | Short decode | 250K decode | Active 250K peak (free VRAM) | 250K energy | Checks |
|---|---:|---:|---:|---:|---|
| SubFP4 + `e8_k4v2` | **63.22 tok/s** | **57.55 tok/s** | **9.94 GiB** (`5.68 GiB` free) | **3,770 mJ/tok** | 7/7 API · 12/12 tools · 3/3 retrieval |
| SubFP4 + `e8_k2v2_qjl` | **56.94 tok/s** | **50.98 tok/s** | **9.79 GiB** (`5.83 GiB` free) | **4,150 mJ/tok** | 7/7 API · 12/12 tools · 3/3 retrieval |

`e8_k4v2` reached `9.67 GiB` cold peak (`+8.91 GiB` above `0.76 GiB` desktop baseline) and `370.4 s` 250K TTFT (`394.8 s` for `e8_k2v2_qjl`).

### Same-GPU comparison against dense BF16 (`1× RTX PRO 6000`, 250K prompt)

Dense BF16 requires 57.82 GiB and cannot fit on a 16 GB card, so controlled same-GPU comparisons ran on one 96 GB RTX PRO 6000 (`vLLM 0.36.0`, `subfp4==0.6.2`) after a 249,669-token prompt:

| Configuration | 250K decode | Active 250K peak | 250K TTFT | Decode energy |
|---|---:|---:|---:|---:|
| Dense BF16 | 24.32 tok/s | 57.82 GiB | 114.9 s | 16,239 mJ/tok |
| SubFP4 + `e8_k4v2` | **77.65 tok/s** | **10.13 GiB** (`9.91` cold) | 117.3 s | **4,791 mJ/tok** |
| SubFP4 + `e8_k2v2_qjl` | **66.71 tok/s** | **9.997 GiB** (`9.78` cold) | 134.1 s | **5,007 mJ/tok** |

Both cache modes passed 7/7 API checks, 12/12 native OpenAI tool calls, and 3/3 retrieval checks through 250K.

Across 5 core standard benchmarks (HumanEval+, GSM8K, MATH-500, MMLU-Pro, and IFEval; 764 paired tasks, greedy `T = 0.0`), Muse 30B SubFP4 averaged **86.59% ± 1.22%** (`657/764`) — **96.3%** of Meta QAD NVFP4 (`89.90% ± 1.08%`, `p = 0.0022`) and **96.6%** of dense BF16 (`89.61% ± 1.11%`, `p = 0.0046`; `HumanEval+` `87.80%`, `GSM8K` `98.67%`, `MATH-500` `86.00%`, `MMLU-Pro` `76.50%`, `IFEval` `84.00%`; 6-benchmark average including prompt-JSON tools `81.25%`: `85.70%`, `683/796`). On our 50-task local Docker OpenEvals slice (100-turn cap, `c=4`, `e8_k4v2`, `subfp4==0.6.2`), Muse 30B SubFP4 scored **62.00 ± 6.37** (`31/50`: **20/25** Terminal-Bench 2.1, **11/25** DeepSWE, 0 infra errors / 0 parser leaks / 0 loops) — an exact tie with `57.82 GiB` dense BF16 (`62.00`, `p = 1.0`) at **5.7× less peak VRAM** (`10.13 GiB`), and **+6.00** raw points over `Ora 2.5bpw` (`56.00`, `0` vs `11` infra crashes; Strict-37 tie `70.61` vs `73.10`, `p = 1.0`). On the same 1× RTX PRO 6000 at 250K context, it outperformed 1-bit `Bonsai-27B Q1_0` (`71.41% ± 1.58%` at `9.68 GiB` `Q4_0 KV` / `13.69 GiB` `Q8_0 KV`, `+15.18 pts`, `p = 3.0e-16`), beat a collapsed 1-bit Muse GGUF (`ScAGI IQ1_S`, `0.00%` at `9.27 GiB`, `p < 1e-100`), and statistically tied `Ternary-Bonsai-2.5 27B PTQ1_0` (`87.50% ± 1.18%`, paired `p = 0.594`) in `6.38 GiB` less peak VRAM (`10.13` vs `16.51 GiB` `Q4_0 KV` / `20.53 GiB` `Q8_0 KV`). See the [Muse model card](https://huggingface.co/ThalientLabs/Muse-Glimmer-1.5-30B-SubFP4) and [technical report](https://thalientlabs.ai/research/subfp4) for full architecture details and competitor tables.

## Decode vs prefill (standalone RTX 5090 NVFP4 comparison)

A standalone CUDA-graph benchmark compared a 52-layer SubFP4 30B model against measured `cuBLASLt NVFP4` on one RTX 5090 (`KV=512`, matching FP8 output heads):

| Workload | SubFP4 (tok/s) | NVFP4 (tok/s) | Faster engine |
|---|---:|---:|---|
| Decode, batch 1 | 126.0 | 63.0 | SubFP4 by 2.00× |
| Decode, batch 8 | 815.3 | 500.8 | SubFP4 by 1.63× |
| Decode, batch 32 | 2,303.8 | 1,826.6 | SubFP4 by 1.26× |
| Prefill, 2,048 tokens | 8,207 | 16,950 | NVFP4 by 2.07× |

The dense (`28672×8192`) and NVIDIA B300 MoE kernel numbers in the summary table measure individual kernels or layers separately from live vLLM serving; see the [technical report](https://thalientlabs.ai/research/subfp4) for complete curves.

## When to use SubFP4

- **Small-batch decode on Blackwell GDDR7.** Memory-bandwidth-bound inference (`B=1..32`) on RTX 5070 Ti, RTX 5090, or RTX PRO 6000 (`sm_120a`), where halving weight bytes beats 4-bit NVFP4.
- **Long contexts under tight VRAM.** Use `E8-KV` when global KV cache size limits how much context fits on GPU.
- **Single-GPU capacity.** Use SubFP4 when 4-bit weights exceed one GPU's VRAM, including on NVIDIA B300 (`sm_103a`).

### When not to use it

- **Non-Blackwell GPUs.** Requires Blackwell `sm_120a` or `sm_103a`. B200 (`sm_100a`) dispatch is experimental and unqualified; Hopper, Ada, and Ampere are unsupported.
- **Compute-bound prefill.** Native `cuBLASLt NVFP4` is 2.07× faster on dense `pp2048` prefill (`16,950` vs `8,207 tok/s` on RTX 5090).
- **B300 workloads that already fit in 4-bit.** On NVIDIA B300 (`8.0 TB/s` HBM3e), register unpacking hits an ALU ceiling near `2.0 TB/s` in MoE kernel benchmarks, trailing an analytical 75%-BW `tcgen05` NVFP4 roofline when 4-bit fits.
- **16 GB+ GPUs where 2.5 bpw GGUFs fit with FP16 KV.** At 250K on RTX PRO 6000, higher-bitrate 2.5 bpw GGUFs with `FP16 KV` (`~13.0 GiB` peak) decoded faster (`88–91 tok/s`, though prefill was slower at `~185 s`) and edged ahead on multi-file DeepSWE (`13/25` vs `11/25`, `p = 0.727`, while trailing `15/25` vs `20/25` on Terminal-Bench 2.1).

### Tested limits

- **Physical 12 GB cards remain untested.** Verified on a physical 16 GB consumer desktop card (RTX 5070 Ti) and a 96 GB RTX PRO 6000; physical 12 GB cards (e.g. RTX 5070) have not been tested directly.
- **Text-only serving.** Only `--language-model-only` was verified; multimodal vision inference remains untested.
- **vLLM version pin.** Serving was verified with `vLLM 0.36.0`; newer upstream builds may change `sm_120a` KV cache defaults.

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

All 196 production `sm_120a` CUDA kernels compiled with zero register spills and 0 B stack allocation under `nvcc 13.2`. Run the 22 CPU Z3/NumPy invariant checks and 18 Linux `pytest` tests from the repository root:

```bash
pip install -e ".[proofs,dev]"
python -m subfp4.z3_proofs --no-save
pytest tests/ -v
```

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
