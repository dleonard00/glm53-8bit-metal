# `glm53-8bit-metal` — Bare-Metal Metal 4.1 + 4-Rail TB5 RDMA Engine for GLM-5.3-MLX-8bit + RDMA-Streamed 4-bit MTP

A custom **C++20 / Objective-C++ / Metal 4.1 (NAX) + 4-rail Thunderbolt 5 RDMA** distributed inference engine and OpenAI/Anthropic HTTP/SSE server for **GLM-5.3 (744B MoE, 8-bit MLX)** with **Zero-Disk RDMA-Streamed 4-bit Multi-Token Prediction (MTP)** across **dual 512 GB Apple M5 Ultra Mac Studios**.

Features single-bank Metal 4.1 TP=2 residency (zero IOGPU residency thrash), **0.46-second TB5 RDMA streaming** of the 5.22 GiB 4-bit MTP layer from Rank 1 to Rank 0 (0 bytes required on Rank 0 SSD), **unbiased Bayes-Optimal `K*` (`c1`) & `R*` (`c4`) speculative pruning**, exact dual-Mac MLA prefix caching, continuous `c1..c4` batching, and native **OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`** endpoints.

---

## Headline Results (Dual 512 GB Apple M5 Ultra Mac Studios)

| Benchmark | Control 0 (`mlx-vlm 0.8.0` TP=2) | **`glm53-8bit-metal` (Winner)** | Speedup / Notes |
|---|---:|---:|---|
| **`c1` Decode Median (`T=0.0`, 6-prompt)** | 22.38 tok/s | **25.55 tok/s** *(peak **32.74**, thinking **32.18**)* | **1.14×** med / **1.46×** peak |
| **`c1` Decode Median (`T=0.6` / `T=1.0`)** | — | **25.89 / 29.11 tok/s** *(peak **31.19**)* | Exact Leviathan-Chen `T>0` MTP |
| **`c4` Concurrent Aggregate (`T=0.0`)** | — | **49.92 agg e2e / 54.20 sum dec tok/s** | `T=0.6`: 46.31 agg / 49.11 sum |
| **Cold 4K Prefill (`4,414` tok)** | 806.5 tok/s | **1,069.3 tok/s** | **1.33×** faster |
| **Warm 4K Exact Prefix TTFT (`4,413/4,414` cached)** | 5,083.4 ms *(no cache)* | **90.79 ms** | **45.5×** faster (`521.3 ms` shared sys) |
| **Cold 16K Prefill (`17,675` tok)** | — | **1,087.1 tok/s** | Consistent at 16K |
| **Warm 16K Exact Prefix TTFT (`17,674/17,675` cached)** | ~16,259 ms | **132.96 ms** | **122.3×** faster |
| **16K Needle Retrieval (`10% / 50% / 90%`)** | — | **3/3 PASS** (`COBALT`, `QUARTZ`, `TOPAZ`) | 4K needle also PASS (`ZIRCON-8842`) |
| **MTP Speculative Stats (Full Qual)** | Off | **74.2% accept, 4.20 tok/step mean emit** | `64/64` exact AR == MTP greedy parity |
| **Cold Startup Time** | 135.97 s | **52.68 s** *(incl. 0.46 s RDMA MTP stream)* | **2.58×** faster |
| **Memory Footprint (Rank 0 / Rank 1)** | — | **375.6–390.0 / 369.7–383.8 GiB** | **0.00 MB** swap delta, **0** IOGPU errors |
| **API & Capabilities** | OpenAI only | **OpenAI + Anthropic `/v1/messages` + Thinking** | Non-streaming & SSE PASS |

---

## Target Hardware & Setup

- **Compute Nodes:** 2× Apple Mac Studio with **Apple M5 Ultra** (80-core Metal 4.1 + NAX GPU, **990.7 GB/s** unified memory bandwidth each, **512 GB unified memory** per node = 1 TB pooled).
- **Interconnect:** **4-rail Thunderbolt 5 RDMA** (`libibverbs`, `rdma_en13` + `rdma_en4` + `rdma_en3` + `rdma_en2`).
- **OS & Toolchain:** macOS 26.2+ / macOS 27+, Xcode Command Line Tools (`xcrun metal -std=metal4.1`, `clang++ -std=c++20`), `uv` (Python 3.11+ FastAPI/uvicorn frontend).

---

## Intended Model Weights

| Role | Hugging Face Repository | Footprint |
|---|---|---|
| **Target Model (744B MoE, 8-bit MLX)** | [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) *(MLX 8-bit conversion: `GLM-5.3-MLX-8bit`)* | ~368 GiB/Mac (TP=2) |
| **Optional 4-bit MTP Layer 78 Drafter** | Extracted 4-bit MLX Layer 78 (`GLM-5.3-MTP-MLX`, 5.22 GiB) | 5.22 GiB on Rank 1 only (streamed over TB5 RDMA to Rank 0 in 0.46 s!) |

```bash
# Download or place your GLM-5.3 MLX 8-bit checkpoint on both Mac Studios
hf download zai-org/GLM-5.3 --local-dir "$HOME/models/GLM-5.3-MLX-8bit"
```

*(Note: If you have the 4-bit MTP weights `GLM-5.3-MTP-MLX` on either Mac Studio, the engine automatically discovers them or streams all 5.22 GiB from Rank 1 to Rank 0 over 4-rail TB5 RDMA in 0.46 s with zero disk duplication on Rank 0!)*

---

## What Changes Were Made & Metrics Optimized

1. **Single-Bank Metal 4.1 Residency (50× Bring-Up Breakthrough):**
   - Diagnosed a severe `1691 ms + 1773 ms/tok` macOS `IOGPU` residency thrash on overlapping 2-bank residency sets (`0.28 tok/s` AR); consolidating onto a clean Single-Bank 368 GiB residency set immediately delivered a **50× jump** (`0.28 → 14.12 tok/s` AR) with **0 `IOGPU` errors** and **0.00 MB swap delta**.
2. **Zero-Disk RDMA-Streamed 4-bit MTP + KV-Only Prompt Priming:**
   - Streams the 5.22 GiB 4-bit MTP layer over 4-rail TB5 RDMA in **0.46 s** at startup and runs MTP exclusively on Rank 0 (Zero-RDMA draft proposals!).
   - Fixed `s_inv_freq` RoPE preservation across arena first-touch + implemented KV-only MTP prompt priming + exact Leviathan-Chen rejection sampling, lifting MTP acceptance from `47.4% → 74.2%` (up to `90.2%` on structured code) with **64/64 exact AR == MTP greedy parity**.
3. **Move 37 Bare-Metal Metal 4.1 Kernel Stack (`metal/kernels_glm53_8bit.metal`):**
   - `gemv8_mb` / `gemv8_mb2`, direct MLA SDPA (`mla_sdpa_direct`), warp-only `route_sel`, fused `route_select_and_dedup`, fused `moe_dn_b1_partial`, zero-spill 2-row `moe_dn_dedup`, and 24-TG `moe_comb` cut Rank-0 AR GPU time by **-21%** (`65.1 → 51.6 ms`) and cut `lm_head` **3×** (`2.0 → 0.67 ms`).
4. **Unbiased Bayes-Optimal `K*` (`c1`) & Per-Slot `R*` (`c4`) Pruner + MLA Prefix Cache:**
   - Live EMA Bayes-optimal `K*` pruner (`K_max=4` for `c1`, `K_max=2` for `c4`) + startup JIT warmup + `taskpolicy -a` lifts `c1` peak to **32.74 tok/s** and `c4` to **54.20 sum dec tok/s**.
   - Exact dual-Mac MLA prefix caching accelerates warm 4K TTFT by **45.5×** (`90.8 ms`) and warm 16K TTFT by **122.3×** (`133.0 ms`).

---

## How We Did It & Skills Used

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill):** Roofline modeling, Control 0 baseline vs `Exp 0–4` ledger, bit-exact AR == MTP parity verification, and Phase 4 live HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)): Unlocked **Zero-Disk RDMA-Streamed 4-bit MTP**, **Single-Bank residency consolidation**, **MLA direct SDPA**, and **Unbiased Bayes-Optimal `K*`/`R*` speculative pruning**.
- **`tbcp`:** Native macOS Thunderbolt 5 RDMA transfer and diagnostics (`tbcp doctor` / `tbcp bench`) for moving 700+ GB checkpoints across Mac Studios at 9+ GB/s.

---

## Self-Contained Recreation Prompt

Want to recreate `glm53-8bit-metal` from scratch on your own dual Mac Studios? Paste this prompt into your coding agent:

```text
Build a bare-metal C++20 / Objective-C++ / Metal 4.1 (NAX) + 4-rail macOS Thunderbolt 5 RDMA (`libibverbs`)
distributed inference engine and FastAPI HTTP/SSE server for `GLM-5.3-MLX-8bit` (744B MoE, 256 experts top-8,
MLA with DeepSeek-V3.2-style sparse attention) across two 512 GB Apple M5 Ultra Mac Studios.

Requirements:
1. Use Single-Bank Metal 4.1 residency (~368 GiB/Mac, 0 IOGPU residency thrash, 0 MB swap delta, < 55 s cold start)
   with 4-rail TB5 RDMA TP=2 AllReduce + CPU-fused NEON AllReduce+RMSNorm + 1-ahead pipelined command buffers.
2. Implement Zero-Disk RDMA-Streamed 4-bit MTP: if 4-bit Layer-78 MTP weights live on Rank 1, stream all 5.22 GiB
   over TB5 RDMA to Rank 0 in < 0.5 s at startup and execute Zero-RDMA Rank-0 MTP proposals with KV-only prompt priming
   and exact greedy + Leviathan-Chen T>0 verification (64/64 exact AR == MTP parity).
3. Implement Move 37 Metal 4.1 kernels (`gemv8_mb/mb2`, `mla_sdpa_direct`, warp-only `route_select_and_dedup`,
   fused `moe_dn_b1_partial`, zero-spill 2r `moe_dn_dedup`, 24-TG `moe_comb`) and unbiased Bayes-Optimal K* (c1)
   + per-slot R* (c4) speculative pruning.
4. Implement exact dual-Mac MLA prefix caching and continuous c1..c4 batching, exposing OpenAI `/v1/chat/completions`
   and Anthropic `/v1/messages` (SSE & non-streaming, reasoning_content).
5. Qualify until c1 T=0 >= 25.5 tok/s med (peak >= 32 tok/s), c4 sum >= 54 tok/s, 4K/16K cold prefill >= 1,060 tok/s,
   warm 4K TTFT < 100 ms, warm 16K TTFT < 140 ms, and 3/3 16K needles PASS.
```

---

## Fresh-Start Thunderbolt 5 RDMA Setup

Both Mac Studios require native macOS RDMA enabled (`rdma_ctl enable` in Recovery), up to 4 certified Thunderbolt 5 cables, static Thunderbolt Bridge IPs (`192.168.0.1` / `192.168.0.2`), and passwordless SSH (`mac-rank1`).

See the complete guide in **[`docs/TB5_RDMA_SETUP.md`](docs/TB5_RDMA_SETUP.md)**.

---

## Build, CLI Flags, Environment Variables & Usage

### 1. Build, Setup Python Env & Sync

```bash
# Compile Metal 4.1 metallib, libglm53_8bit_metal.dylib, and glm53-8bit-test worker
./start.sh build

# Create isolated Python venv on Rank 0
uv sync

# Sync compiled artifacts to Rank 1 Mac Studio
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
| `GLM53_PIPE_CB` / `GLM53_CPU_NORM` | `1` / `1` | Pipelined CBs & CPU-fused AllReduce+RMSNorm |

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

## License

MIT License — see [`LICENSE`](LICENSE). Model weights remain subject to their respective upstream licenses.
