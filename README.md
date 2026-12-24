# glm53-8bit-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20, Objective-C++, and Apple Metal 4.1 distributed inference engine and zero-Python native HTTP server for **GLM-5.3 (744-billion-parameter Mixture-of-Experts, 8-bit `MLX` format)** with **4-bit Multi-Token Prediction** speculative decoding. It is specifically optimized for **two Apple M5 Ultra Mac Studios (512 GB unified memory each, 1 TB pooled) connected directly via four Thunderbolt 5 cables using direct memory-to-memory transfers (RDMA)**.

## Performance at a Glance

![GLM-5.3 8-Bit Performance Comparison](docs/performance.svg)

| Metric | Stock `mlx-vlm 0.8.0` / Prior Engine | `glm53-8bit-metal` | Improvement |
|---|---:|---:|---|
| **Single-User Generation (Deterministic)** | 22.38 (`mlx-vlm`) / 35.72 CLI (prior) | **30.33 median / 36.41 peak** (**38.10** CLI) | **1.63x** vs `mlx-vlm` (**+6.7%** CLI vs prior) |
| **Thinking Mode (Deterministic / T=0.6)** | 34.38 tokens/s (prior) | **35.11 – 36.21** (T=0) / **31.03 – 33.60** (T=0.6) | **+2.1% – +5.3%** |
| **Code & File Editing (Verbatim Lookup)** | ~24.6 tokens/s (prior, no lookup) | **72.60 tokens/s** (630 tokens, 100% exact) | **3.0x faster** |
| **Multi-User (4 / 8 / 16 Simultaneous Users)** | 53.07 aggregate (4-user cap, prior) | **53.2** (4 users) / **66.8** (8 users) / **93.4 aggregate** (**101.0** combined decode, 16 users) | **1.76x higher peak** (>100 tokens/s on 744B 8-bit) |
| **4K Cold Prompt Reading** | 806.5 (`mlx-vlm`) / 1,800.1 (prior) | **1,893.9 – 1,896.0 tokens/s** (**1,903.4** CLI) | **2.35x** vs `mlx-vlm` (**+5.3%** vs prior) |
| **16K Cold Prompt Reading** | 1,626.0 tokens/s (prior) | **1,756.5 tokens/s** (**1,764.0** CLI, 3/3 needles) | **+8.0% faster** |
| **4K / 16K Repeat Prompt Latency (Exact / Appended)** | 5,083 ms (`mlx-vlm`) / 446.7 ms (prior) | **91.5 ms exact / 109.8 ms appended** (4K) · **124.0 / 128.1 ms** (16K) | **55.6x** vs `mlx-vlm`, **77x** vs cold 16K |
| **Cold Start Time** | 135.97 s (`mlx-vlm`) | **49.58 – 50.11 s** (incl. **0.39 s** drafter transfer) | **2.74x faster startup** |
| **Peak Memory & Stability** | 389.8 / 383.8 GiB (4 slots, prior) | **386.1 / 380.3 GiB** (16 slots), 0 MB swap, 0 GPU errors | **-3.75 GiB less RAM** with **4x** user slots |

## What This Engine Accomplishes

- **Over 100 combined tokens/s on a 744B 8-bit model:** Serves up to 16 simultaneous users cleanly inside two 512 GB Mac Studios while using **3.75 GiB less peak memory** than the earlier 4-user engine and zero swap growth.
- **Zero-disk Multi-Token Prediction streaming:** Streams the 5.22 GiB 4-bit Multi-Token Prediction draft layer directly from the second Mac Studio to the first over Thunderbolt 5 in **0.39 seconds**—requiring zero extra disk space on the primary Mac.
- **Zero-Python serving with full OpenAI and Anthropic APIs:** Runs a native C++20 HTTP server supporting streaming and non-streaming `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages`, with automatic Zero-Xcode runtime Metal 4.1 shader compilation on the second Mac Studio.
- **100% lossless 8-bit accuracy:** Passes 4K and 16K needle-in-a-haystack retrieval (10%, 50%, and 90% positions) with exact lossless speculative verification for both deterministic and sampled generation.

## How We Achieved These Improvements

- **Elastic Contiguous Conversation Memory Pool:** Allocating 16 static 32K user slots pushed macOS past its ~392 GiB GPU wired-memory threshold and triggered memory evictions. Partitioning a single **12.0 GiB** UltraFusion-striped memory pool into 16 elastic 8K sub-slots lets requests dynamically span 1 to 4 contiguous blocks (16 users at 8K, 8 at 16K, or 4 at 32K) with zero kernel changes—quadrupling user capacity while lowering peak RAM.
- **Hardware 8-Bit Matrix Math & Asymmetric Prompt Pipelining:** Adapts Apple `MLX` (`MLX` is Apple's open-source machine-learning framework) hardware 8-bit integer matrix kernels (capable of 230 trillion operations per second on M5 Ultra) for dense and attention projections, paired with direct-gather Mixture-of-Experts math and an asymmetric 3-step prompt pipeline that splits attention into two overlapped halves while keeping all 75 expert layers at full batch width—reaching **1,896 tokens/s** at 4K and **1,757 tokens/s** at 16K.
- **64.35 GB/s Zero-Copy Thunderbolt 5 Sync & GPU-Fused Reductions:** Uses five 12 MiB direct-memory regions to exchange prompt activations at **64.35 GB/s** directly into Metal GPU buffers and fuses addition plus normalization on all 80 GPU cores—cutting 16K inter-Mac transfer time by **54%**. For decode, ping-pong buffers collapse 156 barriers into one, GPU candidate filtering cuts sampling traffic **150x**, and a secondary-Mac keepalive prevents SSH GPU downclocking.
- **Zero-Copy Sub-Prefix Caching & Escalating Prompt Lookup:** Stores one compact conversation snapshot per prompt and restores any matching prefix right down to the exact diverging token—slashing appended 4K prompt latency by **4.1x** (**109.8 ms**) and 16K follow-ups by **77x** (**128.1 ms**). For verbatim code edits, escalating prompt-lookup decoding hits **72.6 tokens/s** with instant draft-cache resync.
- **Count-Split Multi-User Expert Scheduling:** Routes single-token experts through zero-barrier vector math and multi-token experts through double-buffered matrix acceleration, paired with batched multi-user cold prompt reading to keep 8- and 16-user throughput climbing without latency cliffs.

## Quality & Accuracy (gBench)

Evaluated end-to-end over the live HTTP server with `gBench` (`--eval-limit 10`):

- **Golden Set Gate:** **PASS 14/14** (100% pass across deterministic sanity, chat-template leak checks, structured JSON, and tool calling).
- **Tier 2 Benchmark Suite (`8/8` text suites):** **67.2%** raw overall → **67.2%** nuanced adjusted overall (**+0.0 pts**; 24 `answer_in_thinking` items under standard reasoning budget on `ARC-AGI`/`AMC/AIME`).
- **Standout Suites:** `MMLU-Redux` **100.0%**, `GSM8K` **100.0%**, `SEAL-Tools` **80.5%**, `Multilingual MMLU` **80.0%**, `AMC/AIME` **70.0%**.
- **Tool Calling & Chat Templates:** Structured OpenAI `tool_calls` (streaming and non-streaming) and `role: "tool"` / chat-template handling are verified live over HTTP.

## Development Methodology

This engine was built and tuned using **AI coding-agent skills**—reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Guides roofline ceiling calculation, noise-controlled A/B benchmarking, strict memory limits, and live end-to-end accuracy checks.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges entrenched assumptions once incremental tuning slows down—leading to the elastic 12 GiB conversation memory pool, asymmetric 3-step prompt pipelining, and 0.39-second Thunderbolt drafter streaming.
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

# Start the dual-Mac server
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/GLM-5.3-MLX-8bit" \
PEER_MTP_DIR="$HOME/models/GLM-5.3-MTP-MLX" \
./start.sh start

# Stop cleanly
PEER_HOST=mac-rank1 ./start.sh stop
```

Key environment variables include `PORT` (default `8125`), `MAX_CTX` (default `32768`), `SLOTS` (default `16`), `PEER_HOST` (default `mac-rank1`), `MODEL_DIR`, `PEER_MTP_DIR`, `GLM53_RUNTIME_METAL=1` (force runtime Metal 4.1 shader compilation), and `GLM53_USE_PYTHON_SERVER=1` (optional FastAPI fallback).

### Quick API Test

```bash
# OpenAI Chat Completions (streaming)
curl -sN http://127.0.0.1:8125/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GLM-5.3-8bit","messages":[{"role":"user","content":"Compute 17 * 23 and explain briefly."}],"max_tokens":256,"temperature":0.0,"stream":true}'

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
