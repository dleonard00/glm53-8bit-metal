# `glm53-8bit-metal` — Bare-Metal Metal 4.1 (NAX) + 4-Rail TB5 RDMA Engine for GLM-5.3-MLX-8bit + RDMA-Streamed 4-bit MTP

A custom **C++20 / Objective-C++ / Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** distributed inference engine and **zero-Python native C++20 HTTP/1.1 + SSE server** (`build/glm53-8bit-http`) for **GLM-5.3 (744B MoE, 8-bit MLX)** with **Zero-Disk RDMA-Streamed 4-bit Multi-Token Prediction (MTP)** across **dual 512 GB Apple M5 Ultra Mac Studios**.

Features single-bank Metal 4.1 TP=2 residency (zero IOGPU residency thrash), **0.39-second TB5 RDMA streaming** of the 5.22 GiB 4-bit MTP layer from Rank 1 to Rank 0 (0 bytes copied to Rank 0 SSD), **Zero-Barrier Ping-Pong Streamed RDMA** + **64.35 GB/s bidirectional Zero-Copy GPU-Fused Prefill RDMA**, **Apple MLX 230-TOPS Hardware INT8 NAX Staged QMM**, **Non-Absorbed Masked FlashMLA (`D=256+256`)**, **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG MoE**, **Bank-0 Resident Rank-1 GPU Keepalive + Layer-0 SLC Pre-Warm**, **Distributed TP=2 GPU Batched `T>0` Candidate Extraction (`150×` less logit RDMA)**, **Deferred Last-Chunk MTP KV Priming**, exact dual-Mac MLA prefix caching, and native **OpenAI `/v1/chat/completions`, `/v1/completions` & Anthropic `/v1/messages` (NS + SSE)** endpoints.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios, Live HTTP `:8125`)

| Benchmark | Control 0 (`mlx-vlm 0.8.0` TP=2) | R1 Baseline | **`glm53-8bit-metal` R2 (Winner)** | R2 vs R1 / Control 0 |
|---|---:|---:|---:|---|
| **`c1` Decode Median (`T=0.0`, 6-prompt)** | 22.38 tok/s | 25.55 tok/s *(peak 32.74)* | **30.30 tok/s** *(peak **37.75**, thinking **34.38**)* | **+18.6% med / +15.3% peak** vs R1 (**1.69×** peak vs Ctrl 0) |
| **`c1` Decode Median (`T=0.6` / `T=1.0`)** | — | 25.89 / 29.11 tok/s *(peak 31.19)* | **30.23 / 34.24 tok/s** *(peak **35.68**)* | **+16.8% / +17.6%** (Exact Leviathan-Chen `T>0` MTP) |
| **`c4` Concurrent Aggregate (`T=0.0`)** | — | 49.92 agg / 54.20 sum tok/s | **53.07 agg e2e / 56.57 sum dec tok/s** | **+6.3% agg / +4.4% sum** |
| **`c4` Concurrent Aggregate (`T=0.6`)** | — | 46.31 agg / 49.11 sum tok/s | **50.58 agg e2e / 55.36 sum dec tok/s** | **+9.2% agg / +12.7% sum** (`150×` less logit RDMA) |
| **Cold 4K Prefill (`4,414` tok)** | 806.5 tok/s | 1,069.3 tok/s (`4,130 ms`) | **1,800.1 tok/s** (`2,452 ms`) | **+68.3%** vs R1 (**2.23×** vs Ctrl 0) |
| **Warm 4K Exact Prefix TTFT (`4,413/4,414`)** | 5,083.4 ms *(no cache)* | 90.79 ms | **84.81 ms** (`446.7 ms` shared sys) | **-6.6%** vs R1 (**59.9×** vs Ctrl 0) |
| **Cold 16K Prefill (`17,675` tok)** | — | 1,087.1 tok/s (`16,258 ms`) | **1,626.0 tok/s** (`10,870 ms`) | **+49.6%** vs R1 (sustained `1,621–1,626 tok/s`) |
| **Warm 16K Exact Prefix TTFT (`17,674/17,675`)** | ~16,259 ms | 132.96 ms | **111.00 ms** *(98.2× vs cold)* | **-16.5%** vs R1 (**146.5×** vs Ctrl 0) |
| **4K & 16K Needle Retrieval (`10% / 50% / 90%`)** | — | 1/1 & 3/3 PASS | **1/1 & 3/3 PASS** (`ZIRCON`, `COBALT`, `QUARTZ`, `TOPAZ`) | 100% lossless 8-bit MLX + BF16 KV recall |
| **CLI Greedy Parity (`AR == MTP`, 128 tok)** | Off | 64/64 PASS | **128/128 PASS** (`K=4/5/6`, CLI `34.54 tok/s` `K=4`) | Exact 8-bit MLX target distribution |
| **Cold Startup Time** | 135.97 s | 52.68 s *(0.46 s MTP)* | **49.58 s** *(incl. 0.39 s RDMA MTP stream)* | **-5.9%** vs R1 (**2.74×** vs Ctrl 0) |
| **Peak Memory Footprint (Rank 0 / Rank 1)** | — | 390.0 / 383.8 GiB | **389.84 / 383.82 GiB** *(+0.00 GiB via Pool A/B aliasing)* | **0.00 MB** swap delta, **0** IOGPU errors |
| **HTTP Server & API Endpoints** | Python OpenAI | FastAPI OAI + Anth | **Native C++20 `glm53-8bit-http`** (OAI Chat, `/v1/completions`, Anthropic `/v1/messages` NS+SSE) | **5/5 API PASS**, Zero Python in hot loop, Zero-Xcode Rank 1 |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **4-rail Thunderbolt 5 RDMA** (`libibverbs`, `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`, measured **64.35 GB/s** bidirectional at 54 MiB).
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, Command Line Tools (`clang++ -std=c++20`), optional Xcode (`xcrun metal -std=metal4.1`; **Zero-Xcode runtime Metal 4.1 `.metal` compilation verified on Rank 1**), `uv` (prompt-only sidecar + optional FastAPI fallback).

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target Model (744B MoE, 8-bit MLX)** | [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) *(MLX 8-bit conversion: `GLM-5.3-MLX-8bit`)* | ~368 GiB/Mac (TP=2) |
| **Optional 4-bit MTP Layer 78 Drafter** | Extracted 4-bit MLX Layer 78 (`GLM-5.3-MTP-MLX`, 5.22 GiB) | 5.22 GiB on Rank 1 only (streamed over TB5 RDMA to Rank 0 in 0.39 s!) |

```bash
# Download or place your GLM-5.3 MLX 8-bit checkpoint on both Mac Studios
hf download zai-org/GLM-5.3 --local-dir "$HOME/models/GLM-5.3-MLX-8bit"
```

---

## Key Architectural Breakthroughs (R1 + Move 37 Round 2)

1. **Bank-0 Resident Rank-1 GPU Keepalive + Layer-0 SLC Pre-Warm (`CMD_WARM_GPU` + `NSActivityLatencyCritical`):**
   - Rank 1 launched over SSH (`Background` launchd session) drops AGX GPU P-state by 30–40% whenever idle during Rank 0's 4-bit MTP draft. Firing a non-blocking, strictly Bank-0-resident `CMD_WARM_GPU` sweep down to Layer 0 in parallel with Rank-0 MTP locks Rank 1 at peak P-state and pre-warms Layer 0 weights in M5 Ultra SLC (`AR_K0 +77.7%`, `MTP_K4 +61.6%` CLI, `c1` HTTP `25.55 → 30.30 med / 37.75 peak tok/s`).
2. **Zero-Barrier Ping-Pong Streamed RDMA + 64.35 GB/s Zero-Copy GPU-Fused Prefill RDMA (`add2_rms_norm_bf16`):**
   - Decode/verify (`<= 6 MiB`, within Apple's `< 4 MiB/rail` posted-RECV quota) runs 156 sub-CBs with **1 single initial barrier** hidden behind Layer 0 GPU compute (`8 µs` at `B=1`, `12 µs` at `B=5`).
   - Prefill (`6..60 MiB`) uses 5× `12 MiB` sub-MRs (`<= 15.625 MiB` Apple `max_mr_size` cap, 1 WQE/rail = `3 MiB/rail`) for **64.35 GB/s bidirectional** zero-copy waved exchange directly into zero-copy Metal buffers `rdma_send_gpu` / `rdma_recv_gpu`, fusing `hidden += partial_local + partial_remote + RMSNorm` on 80 GPU cores (eliminating 68 GB CPU `memcpy` + 204 GB single-thread NEON on 16K prefill, cutting 16K RDMA time by **-54.4%**!).
3. **8-bit MLX Prefill Super-Kernels (`metal/kernels_r2.metal`, `+68.3%` 4K / `+49.6%` 16K, `+0.00 GiB` RSS):**
   - **Apple MLX 230-TOPS Hardware INT8 NAX Staged QMM** (`quantize_bf16_to_int8_g64`, `gemm_mlx8_int8_nax_64x64`, `gemm_mlx8_int8_nax_128x64`) on dense/attention MLX8 projections.
   - **Non-Absorbed Masked FlashMLA (`D=256+256`)** (`mla_q_rope_inplace_32h`, `mla_kv_proj_k/v_seg128_mlx8`, `mla_build_sparse_mask`, `mla_sdpa_dense_nax_256_32h`) for `L_kv <= 4,608` + **8-SG `BM=128` Zero-`smQ` `mla_absorb8`/`unembed8_seg128`** + **Homogeneous `bf16×bf16` FlashMLA (`mla_sdpa_mpp_pf_bf_32h`)** for `L_kv > 4,608`.
   - **Direct-Gather `BM=128 BK=128` Padded `Ws[64×136]` 8-SG MoE** (`moe_pf_sort_128`, `moe_pf_up/dn_seg128_mlx8`) eliminating the 432 MB/layer `moe_pf_gather_x` copy + **8-bit 256-bin Byte-Radix DSA Top-K (`mla_index_topk_r8`)** + **4-row Batched Indexer Scoring (`mla_index_score_nax_4r`)**. *(Note: Direct-Gather INT8 NAX MoE `GLM53_INT8_MOE=1` was also built and A/B-tested; at `B=4,414` across 256 experts, 75L MLX8 MoE is DRAM-weight-bandwidth bound so BF16 `BM=128 BK=128` won by `+2.7%` and stays default.)*
   - Zero-RSS Pool A/B scratch aliasing fits `max_batch = 4,608` (4K in 1 single chunk, 16K in 4 balanced chunks) at **lower RSS than R1** (`389.84` vs `390.0 GiB`).
4. **Distributed TP=2 GPU Batched `T>0` Candidate Extraction (`topk_cands_stage2_filter`) & Smooth Affine Bayes `K*` Pruner:**
   - Filters sharded `[B, 77,440]` logits directly on GPU down to `<= 256` active candidates per row before RDMA exchange (`150×` less logit traffic, lossless overflow fallback), boosting `c1 T=0.6` to **30.23 med / 35.68 peak tok/s** and `c4 T=0.6` to **50.58 agg / 55.36 sum tok/s**.
5. **Native C++20 `build/glm53-8bit-http` + Deferred Last-Chunk MTP KV Priming + 256-Entry Turn-Boundary LRU:**
   - Zero Python / zero GIL / zero ctypes in the hot decode & SSE path; O(1) ~5 ns ByteLevel BPE detokenizer; parallel tokenizer + weight boot (`49.58 s` cold start); emit-before-prime defers last-chunk MTP KV priming and prefix snapshot until after `first_tok` streams to the client (`84.8 ms` warm 4K, `111.0 ms` warm 16K); `GLM53_USE_PYTHON_SERVER=1` preserves FastAPI `server.py` fallback.

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, Environment Variables & Usage

### 1. Build, Setup Prompt Sidecar Env & Sync

```bash
# Compile Metal 4.1 metallib (when Xcode is installed), glm53-8bit-http, glm53-8bit-test, and dylib
./start.sh build

# Create isolated Python venv on Rank 0 (prompt-only Jinja/BPE sidecar + optional FastAPI fallback)
uv sync

# Sync to Rank 1 Mac Studio (Zero-Xcode runtime .metal compilation supported automatically!)
PEER_HOST=mac-rank1 ./start.sh sync
```

### 2. Start the Dual-Mac Server

```bash
PEER_HOST=mac-rank1 \
MODEL_DIR="$HOME/models/GLM-5.3-MLX-8bit" \
PEER_MTP_DIR="$HOME/models/GLM-5.3-MTP-MLX" \
./start.sh start
```

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PEER_HOST` / `GLM53_REMOTE` | `mac-rank1` | SSH host alias for Rank 1 Mac Studio |
| `PEER_ROOT` / `GLM53_REMOTE_DIR` | `$HOME/glm53-8bit-metal` | Remote directory on Rank 1 |
| `MODEL_DIR` / `GLM53_MODEL_DIR` | `$HOME/models/GLM-5.3-MLX-8bit` | 8-bit MLX checkpoint dir on Rank 0 |
| `PEER_MODEL_DIR` / `GLM53_REMOTE_MODEL_DIR` | *(same as `MODEL_DIR`)* | 8-bit MLX checkpoint dir on Rank 1 |
| `MTP_DIR` / `GLM53_MTP_DIR` | *(empty — RDMA stream)* | Optional local 4-bit MTP dir on Rank 0 |
| `PEER_MTP_DIR` / `GLM53_REMOTE_MTP_DIR` | `$HOME/models/GLM-5.3-MTP-MLX` | 4-bit MTP dir on Rank 1 (streamed to Rank 0 over RDMA) |
| `HOST` / `PORT` / `MAX_CTX` / `SLOTS` | `0.0.0.0` / `8125` / `32768` / `4` | HTTP bind host, port, KV context, max concurrent slots |
| `RANK0_IP` / `RDMA_PORT` | `192.168.0.1` / `52565` | Rank 0 TB5 Bridge IPv4 & RDMA handshake port |
| `RDMA_DEV0..3` | `rdma_en13, rdma_en4, rdma_en3, rdma_en2` | Active RDMA HCA device names |
| `GLM53_MTP_K` / `GLM53_C4_MTP_K` | `4` / `2` | Max MTP speculative depth for `c1` / `c4` |
| `GLM53_USE_PYTHON_SERVER` | `0` | Set `1` to fall back to FastAPI `server.py` instead of native C++20 `glm53-8bit-http` |
| `GLM53_RDMA_STREAM` / `GLM53_GPU_RDMA_FUSE` | `1` / `1` | Zero-Barrier Ping-Pong RDMA (`<=6 MiB`) & Zero-Copy GPU-Fused Prefill RDMA (`<=60 MiB`) |
| `GLM53_R1_KEEPALIVE` | `16` | Rank-1 Bank-0 Resident GPU Keepalive base sweeps (scaled by `K/2`) |
| `GLM53_INT8_NAX` / `GLM53_R2_NONABS` | `1` / `1` | Apple MLX Hardware INT8 NAX QMM & Non-Absorbed Masked FlashMLA `D=256+256` |
| `GLM53_INT8_MOE` | `0` | Optional experimental INT8 NAX MoE prefill toggle (`0` = faster BF16 `BM=128 BK=128`) |
| `GLM53_PIPE_CB` / `GLM53_CPU_NORM` / `GLM53_SPIN_WAIT_MS` | `1` / `1` / `5` | 1-Ahead pipelined CBs, CPU NEON AllReduce+RMSNorm (`B<=32`), GPU event spin-wait |

### 3. API Usage Examples

**OpenAI `/v1/chat/completions` (streaming):**
```bash
curl -sN http://127.0.0.1:8125/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "GLM-5.3-8bit",
    "messages": [{"role": "user", "content": "Compute 17 * 23 and explain briefly."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**OpenAI `/v1/completions` (streaming):**
```bash
curl -sN http://127.0.0.1:8125/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"GLM-5.3-8bit","prompt":"The sum of 10 and 15 is","max_tokens":16,"temperature":0.0,"stream":true}'
```

**Anthropic `/v1/messages` (streaming):**
```bash
curl -sN http://127.0.0.1:8125/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "GLM-5.3-8bit",
    "max_tokens": 128,
    "stream": true,
    "messages": [{"role": "user", "content": "What is 9 * 9? Reply with only the number."}]
  }'
```

**Stop cleanly:**
```bash
PEER_HOST=mac-rank1 ./start.sh stop
```

---

## Acknowledgements & Credits

Move 37 Round 2 directly builds upon, adapts, and benchmarks against pioneering open-source Apple Silicon / Metal 4.1 + NAX research from the community:

- **Apple MLX Team** — [`ml-explore/mlx`](https://github.com/ml-explore/mlx): `affine_qmm_t_int_nax` (`qmm_t_int_nax_staged_impl`) 230-TOPS hardware INT8 NAX staged matrix multiplication algorithm adapted for our MLX8 prefill kernels (`quantize_bf16_to_int8_g64`, `gemm_mlx8_int8_nax_64x64`, `gemm_mlx8_int8_nax_128x64`).
- **`@LazyLocalLLM` (Loaf)** — [X post (M5 Ultra benchmarks)](https://x.com/LazyLocalLLM/status/2131403134408991219) and [`LazyLocalLLM/glm53-m5-ultra`](https://github.com/LazyLocalLLM/glm53-m5-ultra) (`engine/opt-v8b.patch`): inspired our `BM=128 BK=128` padded `Ws[64×136]` threadgroup layout, direct-gather MoE FFN with in-register SwiGLU (`moe_pf_up/dn_seg128_mlx8`), 8-SG zero-`smQ` MLA projections, and 8-bit 256-bin byte-radix top-k selection (`mla_index_topk_r8`).
- **`@u1tra_instinct` (`drowzeys`)** — [`drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit`](https://github.com/drowzeys/keys-Apple-M5U-TF-Full-GLM5.3-MLX-4bit): upstream Apple M5 Ultra full GLM-5.3 Metal/TensorFold kernels that `@LazyLocalLLM`'s patches built on.
- **`@ashxhart` (Ash Hart) & TensorFold contributors** — TensorFold Apple Silicon Metal engine architecture underlying the upstream M5 Ultra GLM-5.3 work.
- **`@bonellisystems`** — [X post (231-TOPS INT8 NAX)](https://x.com/bonellisystems/status/2132477881137893455) and [`bonellisystems/splash-m5-ultra`](https://github.com/bonellisystems/splash-m5-ultra): M5 Ultra Metal 4 hardware INT8 NAX throughput insights.
- **`bleugreen` & `jundot` (`oMLX` PR `#6203`)** — [`jundot/omlx#6203`](https://github.com/jundot/omlx/pull/6203): GPU batched candidate/top-k filtering design adapted here into Distributed TP=2 GPU Batched Candidate Extraction (`topk_cands_stage2_filter`, cutting `T>0` logit RDMA traffic by `150×`).
- **Speculative Decoding & Attention Research** — [Leviathan, Kalman & Matias (2023)](https://arxiv.org/abs/2211.17192) and [Chen et al. (2023)](https://arxiv.org/abs/2302.01318) for exact lossless `T>0` rejection sampling; [FlashAttention-2 (Dao, 2023)](https://arxiv.org/abs/2307.08691) for tiled online-softmax FlashMLA.
- **Zhipu / Z.ai** — [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) model architecture and weights.
- **Optimization Methodology & Skills** — [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (roofline modeling, noise-controlled A/B hill-climbing, JSONL ledgers, live HTTP qualification gates) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)), plus `tbcp` for native macOS Thunderbolt 5 RDMA transfers.

---

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
