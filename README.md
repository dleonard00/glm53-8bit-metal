# glm53-8bit-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20, Objective-C++, and Apple Metal 4.1 distributed inference engine and zero-Python native HTTP server for **GLM-5.3 (744-billion-parameter Mixture-of-Experts, 8-bit `MLX` format)** with **4-bit Multi-Token Prediction** speculative decoding and **verified 524,288-token (512K) lossless BF16 context**. It is specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**.

## Performance at a Glance

![GLM-5.3 8-Bit Performance Comparison](docs/performance.svg)

| Metric | Prior 32K Engine / `mlx-vlm` | `glm53-8bit-metal` (512K Elastic) | Improvement |
|---|---:|---:|---|
| **Maximum Lossless Context (`BF16` MLA+DSA)** | 32,768 tokens | **524,288 tokens (512K)** | **16x context** (largest power-of-2 w/ 0 swap) |
| **Single-User Generation (Deterministic, T=0)** | 21.57 prose / 31.61 structured (32K baseline) | **28.62 prose / 43.17 structured** (`24.05` at T=0.6) | **+32.7% / +36.6% faster** (+12.7% T=0.6) |
| **Multi-User (4 / 8 / 16 Simultaneous Users)** | 47.2 / 63.9 / 79.5 agg (84.4 sum, 32K baseline) | **53.5** (c4) / **70.5** (c8) / **100.5 agg** (**108.0** sum, c16) | **+10.3% to +27.9% faster** (>100 tok/s c16) |
| **Code & File Editing (Verbatim Lookup)** | ~24.6 tokens/s (no lookup) | **72.60 tokens/s** (630 tokens, 100% exact) | **3.0x faster** |
| **4K / 16K Cold Prompt Reading** | 1,898.5 (4K) / 1,748.7 (16K) | **1,886.0** (4K) / **1,750.6** (16K) tokens/s | Parity (`2.35x` vs `mlx-vlm`) |
| **4K / 16K Repeat Prompt Latency (Cached)** | 104.0 ms (4K) / 139.1 ms (16K) | **81.9 ms** (4K) / **108.8 ms** (16K) | **-21.3% / -21.8% lower TTFT** |
| **Long-Context NIAH (65K → 515,454 tokens)** | Capped at 32K | **11/11 PASS** · **562 tok/s** prefill · **21.1 tok/s** decode @ 515K | **100% retrieval** up to 98.3% of 512K |
| **Cold Start Time** | 135.97 s (`mlx-vlm`) / 49.15 s (32K) | **50.15 s** (incl. **0.40 s** 4-bit MTP RDMA transfer) | **2.7x faster** than `mlx-vlm` |
| **Peak Memory & Swap (at 515K tokens)** | 380.6 / 374.8 GiB RSS (`394.6 / 388.5` FP) | **380.7 / 374.8 GiB RSS** (**428.8 / 422.8 GiB** `phys_footprint`), **+0.00 MB swap** | **0.00 MB swap** on both 512 GB Macs |

### Long-Context Needle-in-a-Haystack Verification (524,288 Context)

| Target Context | Actual Prompt Tokens | Needle Depth | Cold Prefill | Decode Speed | Peak `phys_footprint` (R0 / R1) | Result |
|---:|---:|---:|---:|---:|---:|:---:|
| 65,536 | 63,342 – 63,346 | 10% / 50% / 90% | 1,589 – 1,592 tok/s | 28.9 – 29.3 tok/s | 428.8 / 422.8 GiB | **3/3 PASS** |
| 131,072 | 128,743 – 128,747 | 10% / 50% / 90% | 1,395 – 1,396 tok/s | 27.3 – 27.5 tok/s | 428.8 / 422.8 GiB | **3/3 PASS** |
| 262,144 | 259,442 – 259,444 | 10% / 50% / 90% | 1,033 tok/s | 24.9 – 25.2 tok/s | 428.8 / 422.8 GiB | **3/3 PASS** |
| 500,000 | 497,421 | 50% | 583.4 tok/s | 19.21 tok/s | 428.8 / 422.8 GiB | **PASS** |
| **518,000** | **515,454** | **15%** | **561.5 tok/s** | **21.07 tok/s** | **428.8 / 422.8 GiB** | **PASS** |

## What This Engine Accomplishes

- **Verified 524,288-token (512K) lossless BF16 context with zero swap:** Serves the largest power-of-2 lossless BF16 Multi-Head Latent Attention (MLA) + DeepSeek Sparse Attention (DSA) context that fits inside dual 512 GB Mac Studios without swapping (`428.8 / 422.8 GiB` peak macOS `phys_footprint`, `380.7 / 374.8 GiB` peak RSS, `+0.00 MB` swap), sustaining **21.1 tok/s** decode even at **515,454 tokens**.
- **Over 100 aggregate tokens/s on a 744B 8-bit model:** Serves up to 16 simultaneous users at **100.5 aggregate / 108.0 combined tok/s**—**+10.3% to +36.6% faster** than the prior 32K engine across every short-context concurrency level.
- **Zero-disk Multi-Token Prediction streaming:** Streams the 5.22 GiB 4-bit Multi-Token Prediction draft layer directly from the second Mac Studio to the first over Thunderbolt 5 in **0.40 seconds**—requiring zero extra disk space on the primary Mac.
- **Full OpenAI & Anthropic API parity:** Runs a native C++20 HTTP server supporting streaming and non-streaming `/v1/chat/completions` (including structured `tool_calls` and full `reasoning_effort`: `"low"`, `"high"`, `"max"`, `"none"`, plus `enable_thinking=false`), `/v1/completions`, Anthropic `/v1/messages`, clean HTTP `400` guards for over-context prompts, and Zero-Xcode runtime Metal 4.1 shader compilation on the second Mac Studio.

## How We Achieved These Improvements

- **512K Elastic Contiguous KV Pool & Hybrid Hot-Prefix Striping:** Packs all 78 MLA+DSA layers (plus Rank-0 MTP) into three contiguous **16 GiB** Metal slabs (`47.69 GiB` R0 / `47.00 GiB` R1 total) partitioned into **16 elastic 32K sub-slots** (`16×32K`, `8×64K`, `4×128K`, `2×256K`, or `1×512K` with zero kernel changes). On boot, only the first 8K tokens per slot (**11.8 GiB**) are eagerly UltraFusion dual-die striped—preserving identical cold RSS (`375.5 GiB`) and maximum short-context memory bandwidth while demand-paging the `[8K..32K)` tail on GPU as conversations grow.
- **SLC-Resident Adaptive DSA Indexing & Fast 4-Pass MTP Drafting:** Caps the sparse-attention indexer score scratchpad at **64 MiB** (100% SLC-resident on M5 Ultra) with adaptive sub-blocking up to 512K (`512` rows at 32K down to `32` rows at 512K) and tight 64-aligned strides. Upgrading the MTP draft layer from 32-pass top-k to 4-pass radix top-k (`mla_index_score_nax_4r` + `r8` top-k) delivered **+10.3% to +36.6% higher decode speed** across `c1`–`c16`, while float64 RoPE frequency initialization (`theta = 8,000,000`) preserves exact long-range positional accuracy past 515K tokens.
- **Hardware 8-Bit Matrix Math & Asymmetric Prompt Pipelining:** Adapts Apple `MLX` hardware 8-bit integer matrix kernels (230 TOPS on M5 Ultra) for dense and attention projections, paired with direct-gather Mixture-of-Experts math and an asymmetric 3-step prompt pipeline—reaching **1,886 tok/s** at 4K, **1,751 tok/s** at 16K, and **562 tok/s** even at 515K.
- **64.35 GB/s Zero-Copy Thunderbolt 5 Sync & GPU-Fused Reductions:** Uses five 12 MiB direct-memory regions to exchange prompt activations at **64.35 GB/s** directly into Metal GPU buffers and fuses addition plus normalization on all 80 GPU cores. For decode, ping-pong buffers collapse 156 barriers into one, GPU candidate filtering cuts sampling traffic **150x**, and a secondary-Mac keepalive prevents SSH GPU downclocking.
- **Bounded Zero-Copy Sub-Prefix Caching & Escalating Prompt Lookup:** Stores compact conversation snapshots (automatically skipping prompts larger than the cache budget before host allocation) and restores any matching prefix to the exact diverging token—delivering **81.9 ms** repeat 4K TTFT and **108.8 ms** repeat 16K TTFT. For verbatim code edits, escalating prompt-lookup decoding hits **72.6 tokens/s** with instant draft-cache resync.

## Quality & Accuracy (`gBench` + Capability Suite)

Evaluated end-to-end over the live HTTP server:

- **Golden Set Gate (`gBench`):** **PASS 14/14** (deterministic sanity, chat-template integrity, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **67.2%** overall (`MMLU-Redux` **100.0%**, `GSM8K` **100.0%**, `SEAL-Tools` **80.5%**, `Multilingual MMLU` **80.0%**, `AMC/AIME` **70.0%**).
- **Live Capability Parity (10/10 PASS at 512K):** Verified `reasoning_effort` ladder (`"low"` < `"high"` < `"max"`, plus `"none"` and `enable_thinking=false`), OpenAI `tool_calls` (streaming & non-streaming), Anthropic `/v1/messages` (streaming & non-streaming), `/v1/completions`, and HTTP `400` over-context rejection (`> 524,288` tokens).

## Development Methodology

This engine was built and tuned using **AI coding-agent skills**—reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Guides roofline ceiling calculation, noise-controlled A/B benchmarking, strict memory limits, and live end-to-end accuracy checks.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges entrenched assumptions once incremental tuning slows down—leading to the 512K elastic contiguous KV pool, hybrid UltraFusion hot-prefix striping, asymmetric 3-step prompt pipelining, and 0.40-second Thunderbolt drafter streaming.
- **[`tbcp`](https://github.com/dleonard00/tbcp):** A native macOS utility for copying large model checkpoints directly between two Macs over Thunderbolt at 9+ GB/s.

## Getting Started

### Hardware Requirements

- **Two Apple Mac Studios with Apple M5 Ultra** (512 GB unified memory each, 1 TB pooled; 80-core GPU with 990.7 GB/s memory bandwidth per Mac).
- **Four Thunderbolt 5 cables** connected directly between the two Mac Studios with macOS direct memory-to-memory transfers (RDMA) enabled, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`). See **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.
- **OS & Tools:** macOS 26.2+ (or macOS 27+), Command Line Tools (`clang++ -std=c++20`), and `uv` (for the prompt formatting helper on the primary Mac).

### Download Model Weights

Place the 8-bit `MLX` conversion of [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) (~368 GiB/Mac) on both Mac Studios (copy over Thunderbolt with [`tbcp`](https://github.com/dleonard00/tbcp)), and optionally place the extracted 4-bit Multi-Token Prediction layer (`GLM-5.3-MTP-MLX`, 5.22 GiB) on the second Mac Studio:

```bash
hf download zai-org/GLM-5.3 --local-dir "$HOME/models/GLM-5.3-MLX-8bit"
```

### Build & Run

```bash
# Build native server, Metal 4.1 shaders, and worker library
./start.sh build

# Create isolated Python environment for the prompt formatting helper
uv sync

# Sync to the second Mac Studio (Zero-Xcode runtime Metal 4.1 compilation supported)
PEER_HOST=mac-rank1 ./start.sh sync

# Start the dual-Mac server (defaults to 524,288 elastic context across 16 slots)
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/GLM-5.3-MLX-8bit" \
PEER_MTP_DIR="$HOME/models/GLM-5.3-MTP-MLX" \
./start.sh start

# Stop cleanly
PEER_HOST=mac-rank1 ./start.sh stop
```

Key environment variables include `PORT` (default `8125`), `MAX_CTX` (default `524288`), `SLOTS` (default `16`), `PEER_HOST` (default `mac-rank1`), `MODEL_DIR`, `PEER_MTP_DIR`, `GLM53_KV_POOL_TOKENS` (override elastic KV token pool), `GLM53_KV_LAZY=1` (skip hot-prefix first-touch), `GLM53_RUNTIME_METAL=1` (force runtime Metal 4.1 shader compilation), and `GLM53_USE_PYTHON_SERVER=1` (optional FastAPI fallback).

### Quick API Test

```bash
# OpenAI Chat Completions (streaming with reasoning_effort: low | high | max | none)
curl -sN http://127.0.0.1:8125/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GLM-5.3-8bit","reasoning_effort":"high","messages":[{"role":"user","content":"Compute 17 * 23 and explain briefly."}],"max_tokens":256,"temperature":0.0,"stream":true}'

# OpenAI Legacy Completions (streaming)
curl -sN http://127.0.0.1:8125/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GLM-5.3-8bit","prompt":"The sum of 10 and 15 is","max_tokens":16,"temperature":0.0,"stream":true}'

# Anthropic Messages API (streaming)
curl -sN http://127.0.0.1:8125/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"GLM-5.3-8bit","max_tokens":128,"stream":true,"messages":[{"role":"user","content":"What is 9 * 9? Reply with only the number."}]}'
```

## Credits & Acknowledgements

- **Apple MLX Team ([`ml-explore/mlx`](https://github.com/ml-explore/mlx)):** Hardware 8-bit integer matrix multiplication algorithm adapted for our 8-bit prompt-reading kernels.
- **`@LazyLocalLLM` (Loaf)** — [X post (M5 Ultra benchmarks)](https://x.com/LazyLocalLLM/status/2131403134408991219) and [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra): Inspired our padded direct-gather Mixture-of-Experts kernels, zero-copy attention projections, and fast byte-radix top-k selection.
- **`@u1tra_instinct` (`drowzeys`)** — [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit): Upstream Apple M5 Ultra GLM-5.3 Metal kernels.
- **`@ashxhart` (Ash Hart) & TensorFold contributors:** Apple Silicon Metal engine architecture underlying the upstream M5 Ultra GLM-5.3 work.
- **`@bonellisystems`** — [X post (M5 Ultra 8-bit matrix benchmarks)](https://x.com/bonellisystems/status/2132477881137893455) and [`bonellisystems/splash-m5-ultra`](https://github.com/bonellisystems/splash-m5-ultra): M5 Ultra Metal 4 hardware 8-bit matrix throughput insights.
- **`bleugreen` & `jundot` ([`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203)):** GPU batched candidate filtering design adapted for distributed dual-Mac sampling (150x less logit traffic).
- **Speculative Decoding, Prompt Lookup, Batching & Attention Research:** [Leviathan, Kalman & Matias (2023)](https://arxiv.org/abs/2211.17192), [Chen et al. (2023)](https://arxiv.org/abs/2302.01318), Apoorv Saxena ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)), Orca (Yu et al., OSDI '22), and [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691).
- **Zhipu / Z.ai ([`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3)):** Upstream GLM-5.3 model architecture and weights.
- **Optimization Methodology:** [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`DannyMac180/skills/move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
