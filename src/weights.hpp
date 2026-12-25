#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
#include "arena.hpp"
#include "safetensors.hpp"
#include "rdma_transport.h"

namespace glm53 {

struct Q8Mat {
    uint64_t w = 0; // U32 [N, K/4]
    uint64_t s = 0; // BF16 [N, K/64]
    uint64_t b = 0; // BF16 [N, K/64]
    uint32_t N = 0;
    uint32_t K = 0;
};

struct Q8Batched {
    uint64_t w = 0; // U32 [E, N, K/4]
    uint64_t s = 0; // BF16 [E, N, K/64]
    uint64_t b = 0; // BF16 [E, N, K/64]
    uint32_t E = 0;
    uint32_t N = 0;
    uint32_t K = 0;
};

struct Q4Mat {
    uint64_t w = 0; // U32 [N, K/8]
    uint64_t s = 0; // BF16 [N, K/64]
    uint64_t b = 0; // BF16 [N, K/64]
    uint32_t N = 0;
    uint32_t K = 0;
};

struct Q4Batched {
    uint64_t w = 0; // U32 [E, N, K/8]
    uint64_t s = 0; // BF16 [E, N, K/64]
    uint64_t b = 0; // BF16 [E, N, K/64]
    uint32_t E = 0;
    uint32_t N = 0;
    uint32_t K = 0;
};

// Target 78L layer weights (MLX 8-bit g64, TP=2 sharded: 32H MLA, 1024 MoE inter, 6144 dense inter)
struct LayerWeights {
    int layer_idx = 0;
    int bank = 0;          // 0 = L0..38 (~177 GiB), 1 = L39..77 (~191 GiB)
    bool is_moe = false;
    bool has_indexer = false;
    int indexer_slot = -1; // 0..20 for full layers, -1 for shared

    uint64_t input_norm = 0;
    uint64_t post_norm = 0;
    const uint16_t* input_norm_cpu = nullptr;
    const uint16_t* post_norm_cpu = nullptr;

    // Fused replicated MLX8 attention input projection: [q_a_proj (2048), kv_a_proj_with_mqa (576)] = [2624, 6144]
    Q8Mat x_proj;
    uint64_t q_a_norm = 0;  // BF16 [2048]
    uint64_t kv_a_norm = 0; // BF16 [512]
    Q8Mat q_b_proj;         // [8192, 2048] (32 local heads)
    Q8Batched embed_q;      // [32, 512, 192]
    Q8Batched unembed_out;  // [32, 256, 512]
    Q8Mat o_proj;           // [6144, 8192] (col-sharded)

    // DSA Indexer (BF16 on GLM-5.3-MLX-8bit, replicated on 21 full layers!)
    uint64_t idx_x_proj = 0;   // BF16 [160, 6144] = concat(wk[128], weights_proj[32])
    uint64_t idx_wq_b = 0;     // BF16 [4096, 2048]
    uint64_t idx_k_norm_w = 0; // BF16 [128]
    uint64_t idx_k_norm_b = 0; // BF16 [128]

    // Dense MLP (layers 0..2, TP=2 sharded: inter 12288 -> 6144)
    Q8Mat dense_gate_up;    // [12288, 6144] = concat(gate[6144], up[6144])
    Q8Mat dense_down;       // [6144, 6144]

    // MoE (layers 3..77, TP=2 sharded: inter 2048 -> 1024)
    uint64_t moe_gate_w = 0;   // BF16 [256, 6144] (replicated)
    uint64_t moe_gate_bias = 0;// F32  [256] (replicated)
    Q8Mat shared_gate_up;      // [2048, 6144] = concat(shared.gate[1024], shared.up[1024])
    Q8Mat shared_down;         // [6144, 1024]
    Q8Batched sw_gate;         // [256, 1024, 6144]
    Q8Batched sw_up;           // [256, 1024, 6144]
    Q8Batched sw_down;         // [256, 6144, 1024]
};

// Rank-0 ONLY 4-bit MTP Layer (64 full heads, 256E x 2048 -> ZERO RDMA during drafting!)
struct MtpLayerWeights {
    int bank = 2;
    int indexer_slot = 21;
    uint64_t input_norm = 0;
    uint64_t post_norm = 0;
    Q4Mat x_proj;           // [2784, 6144] = concat(q_a, kv_a, idx.wk, idx.weights_proj)
    uint64_t q_a_norm = 0;
    uint64_t kv_a_norm = 0;
    Q4Mat q_b_proj;         // [16384, 2048]
    Q4Batched embed_q;      // [64, 512, 192]
    Q4Batched unembed_out;  // [64, 256, 512]
    Q4Mat o_proj;           // [6144, 16384]
    Q4Mat idx_wq_b;         // [4096, 2048]
    uint64_t idx_k_norm_w = 0;
    uint64_t idx_k_norm_b = 0;
    uint64_t moe_gate_w = 0;
    uint64_t moe_gate_bias = 0;
    Q4Mat shared_gate_up;   // [4096, 6144]
    Q4Mat shared_down;      // [6144, 2048]
    Q4Batched sw_gate;      // [256, 2048, 6144]
    Q4Batched sw_up;        // [256, 2048, 6144]
    Q4Batched sw_down;      // [256, 6144, 2048]
};

struct ModelConfig {
    uint32_t hidden_size = 6144;
    uint32_t vocab_size = 154880;
    uint32_t vocab_local = 77440; // TP=2
    uint32_t num_layers = 78;
    uint32_t first_k_dense = 3;
    uint32_t dense_inter_total = 12288;
    uint32_t dense_inter = 6144;  // TP=2
    uint32_t moe_inter_total = 2048;
    uint32_t moe_inter = 1024;    // TP=2
    uint32_t n_routed_experts = 256;
    uint32_t top_k = 8;
    float routed_scale = 2.5f;

    uint32_t num_heads_total = 64;
    uint32_t num_heads = 32;      // TP=2
    uint32_t q_lora_rank = 2048;
    uint32_t kv_lora_rank = 512;
    uint32_t qk_nope_dim = 192;
    uint32_t qk_rope_dim = 64;
    uint32_t v_head_dim = 256;

    uint32_t idx_heads = 32;
    uint32_t idx_head_dim = 128;
    uint32_t idx_topk = 2048;

    float rms_norm_eps = 1e-5f;
    float mla_eps = 1e-6f;
    float rope_theta = 8000000.0f;

    int bank_split_layer = 39;    // Bank 0: L0..38 (~177 GiB), Bank 1: L39..77 (~191 GiB)
    std::vector<bool> indexer_full;
    uint32_t num_full_indexers = 0;
};

struct LoadJob {
    int fd_idx = 0;
    uint64_t file_off = 0;
    size_t src_bytes = 0;       // contiguous bytes to pread (if strided: num_rows * src_row_bytes)
    void* dst = nullptr;
    bool bf16_to_f32 = false;
    // Optional strided column/inner-dim extraction (reads big sequential chunks, copies local TP=2 half!)
    size_t num_rows = 0;        // 0 = raw contiguous copy
    size_t src_row_bytes = 0;
    size_t dst_row_bytes = 0;
    size_t col_byte_off = 0;
};

class Weights {
public:
    ModelConfig cfg;
    int rank = 0;
    int world_size = 2;

    std::vector<LayerWeights> layers;

    // Rank-0 ONLY 4-bit MTP (loaded locally OR streamed from Rank 1 over TB5 RDMA -> 0 bytes on bottom SSD!)
    bool has_mtp = false;
    MtpLayerWeights mtp_layer;
    uint64_t mtp_enorm = 0;
    uint64_t mtp_hnorm = 0;
    uint64_t mtp_norm = 0;
    Q4Mat mtp_eh_proj;      // [6144, 12288]

    Q8Mat embed_tokens;     // [154880, 6144] replicated in shared residency
    uint64_t final_norm = 0;
    const uint16_t* final_norm_cpu = nullptr;
    Q8Mat lm_head_local;    // [77440, 6144] TP=2 local half for target verify
    Q8Mat lm_head_full;     // [154880, 6144] on Rank 0 (0.94 GiB; lm_head_local aliases first 77440 rows!)

    ergo::MetalArena* weight_arena = nullptr; // 2-bank split residency (Bank 0 L0..38, Bank 1 L39..77)
    ergo::MetalArena* mtp_arena = nullptr;    // Bank 2 on Rank 0 ONLY (~5.22 GiB)
    ergo::MetalArena* shared_arena = nullptr; // Shared residency (embed + lm_head + norms)

    ~Weights() {
        delete weight_arena;
        delete mtp_arena;
        delete shared_arena;
    }

    static bool parse_config(const std::string& dir, ModelConfig& c, int world_size) {
        std::ifstream ifs(dir + "/config.json");
        if (!ifs) return false;
        std::string text((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        auto get_int = [&](const char* key, uint32_t def) -> uint32_t {
            std::string pat = std::string("\"") + key + "\"";
            auto pos = text.find(pat);
            if (pos == std::string::npos) return def;
            pos = text.find(':', pos + pat.size());
            if (pos == std::string::npos) return def;
            return (uint32_t)strtoul(text.c_str() + pos + 1, nullptr, 10);
        };
        auto get_flt = [&](const char* key, float def) -> float {
            std::string pat = std::string("\"") + key + "\"";
            auto pos = text.find(pat);
            if (pos == std::string::npos) return def;
            pos = text.find(':', pos + pat.size());
            if (pos == std::string::npos) return def;
            return strtof(text.c_str() + pos + 1, nullptr);
        };

        c.hidden_size = get_int("hidden_size", 6144);
        c.vocab_size = get_int("vocab_size", 154880);
        c.num_layers = get_int("num_hidden_layers", 78);
        c.first_k_dense = get_int("first_k_dense_replace", 3);
        c.dense_inter_total = get_int("intermediate_size", 12288);
        c.moe_inter_total = get_int("moe_intermediate_size", 2048);
        c.n_routed_experts = get_int("n_routed_experts", 256);
        c.top_k = get_int("num_experts_per_tok", 8);
        c.routed_scale = get_flt("routed_scaling_factor", 2.5f);
        c.num_heads_total = get_int("num_attention_heads", 64);
        c.q_lora_rank = get_int("q_lora_rank", 2048);
        c.kv_lora_rank = get_int("kv_lora_rank", 512);
        c.qk_nope_dim = get_int("qk_nope_head_dim", 192);
        c.qk_rope_dim = get_int("qk_rope_head_dim", 64);
        c.v_head_dim = get_int("v_head_dim", 256);
        c.idx_heads = get_int("index_n_heads", 32);
        c.idx_head_dim = get_int("index_head_dim", 128);
        c.idx_topk = get_int("index_topk", 2048);
        c.rms_norm_eps = get_flt("rms_norm_eps", 1e-5f);
        c.rope_theta = get_flt("rope_theta", 8000000.0f);

        uint32_t tp = (uint32_t)std::max(1, world_size);
        c.vocab_local = c.vocab_size / tp;
        c.dense_inter = c.dense_inter_total / tp;
        c.moe_inter = c.moe_inter_total / tp;
        c.num_heads = c.num_heads_total / tp;

        c.indexer_full.assign(c.num_layers, true);
        auto ipos = text.find("\"indexer_types\"");
        if (ipos != std::string::npos) {
            auto lb = text.find('[', ipos);
            auto rb = text.find(']', lb);
            if (lb != std::string::npos && rb != std::string::npos) {
                std::string arr = text.substr(lb + 1, rb - lb - 1);
                size_t idx = 0, p = 0;
                while (idx < c.num_layers) {
                    auto q1 = arr.find('"', p);
                    if (q1 == std::string::npos) break;
                    auto q2 = arr.find('"', q1 + 1);
                    if (q2 == std::string::npos) break;
                    std::string val = arr.substr(q1 + 1, q2 - q1 - 1);
                    c.indexer_full[idx++] = (val == "full");
                    p = q2 + 1;
                }
            }
        }
        c.num_full_indexers = 0;
        for (bool b : c.indexer_full) if (b) c.num_full_indexers++;
        c.bank_split_layer = 39; // Bank 0: L0..38 (~177.4 GiB), Bank 1: L39..77 (~191.0 GiB)
        if (const char* ml = getenv("GLM53_MAX_LAYERS")) {
            uint32_t cap = (uint32_t)std::max(1, atoi(ml));
            if (cap < c.num_layers) {
                c.num_layers = cap;
                c.indexer_full.resize(cap);
                c.num_full_indexers = 0;
                for (bool b : c.indexer_full) if (b) c.num_full_indexers++;
                if (c.num_full_indexers == 0) c.num_full_indexers = 1;
            }
        }
        return true;
    }

    static bool run_jobs(const std::vector<std::string>& file_paths, const std::vector<LoadJob>& jobs, int n_threads) {
        std::vector<int> fds(file_paths.size(), -1);
        for (size_t i = 0; i < file_paths.size(); ++i) {
            fds[i] = ::open(file_paths[i].c_str(), O_RDONLY);
            if (fds[i] < 0) {
                fprintf(stderr, "[weights] FATAL: open(%s) failed\n", file_paths[i].c_str());
                for (int fd : fds) if (fd >= 0) ::close(fd);
                return false;
            }
            ergo::SafetensorsIndex::configure_direct_io(fds[i]);
        }

        std::atomic<size_t> next_job{0};
        std::atomic<bool> failed{false};

        auto worker = [&]() {
            ergo::SafetensorsIndex::AlignedBounce bounce(8u * 1024u * 1024u);
            std::vector<uint8_t> strided_buf;
            while (true) {
                size_t j = next_job.fetch_add(1, std::memory_order_relaxed);
                if (j >= jobs.size()) break;
                const auto& jb = jobs[j];
                int fd = fds[jb.fd_idx];
                if (jb.num_rows > 0) {
                    // Chunked sequential pread + strided column-half copy (10+ GB/s NVMe, zero tiny syscalls!)
                    size_t rows_per_chunk = std::max<size_t>(1u, (8u * 1024u * 1024u) / std::max<size_t>(1u, jb.src_row_bytes));
                    size_t chunk_bytes = std::min(jb.num_rows, rows_per_chunk) * jb.src_row_bytes;
                    if (strided_buf.size() < chunk_bytes) strided_buf.resize(chunk_bytes);
                    size_t done = 0;
                    while (done < jb.num_rows) {
                        size_t cur = std::min(rows_per_chunk, jb.num_rows - done);
                        size_t rbytes = cur * jb.src_row_bytes;
                        uint64_t off = jb.file_off + (uint64_t)done * jb.src_row_bytes;
                        if (!ergo::SafetensorsIndex::pread_exact(fd, strided_buf.data(), rbytes, off, bounce)) {
                            failed.store(true); break;
                        }
                        uint8_t* d = (uint8_t*)jb.dst + done * jb.dst_row_bytes;
                        const uint8_t* s = strided_buf.data() + jb.col_byte_off;
                        for (size_t r = 0; r < cur; ++r) {
                            std::memcpy(d + r * jb.dst_row_bytes, s + r * jb.src_row_bytes, jb.dst_row_bytes);
                        }
                        done += cur;
                    }
                    if (failed.load()) break;
                } else if (jb.bf16_to_f32) {
                    std::vector<uint16_t> tmp(jb.src_bytes / 2u);
                    if (!ergo::SafetensorsIndex::pread_exact(fd, tmp.data(), jb.src_bytes, jb.file_off, bounce)) {
                        failed.store(true); break;
                    }
                    float* dst_f = (float*)jb.dst;
                    for (size_t k = 0; k < tmp.size(); ++k) {
                        uint32_t bits = (uint32_t)tmp[k] << 16;
                        float fv; std::memcpy(&fv, &bits, 4);
                        dst_f[k] = fv;
                    }
                } else {
                    if (!ergo::SafetensorsIndex::pread_exact(fd, jb.dst, jb.src_bytes, jb.file_off, bounce)) {
                        failed.store(true); break;
                    }
                }
            }
        };

        std::vector<std::thread> pool;
        pool.reserve((size_t)n_threads);
        for (int t = 0; t < n_threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();
        for (int fd : fds) if (fd >= 0) ::close(fd);
        return !failed.load();
    }

    bool load(MMContext* ctx, MMPipeline* first_touch_pso,
              const std::string& model_dir, const std::string& mtp_dir_opt,
              int rank_in, int world_size_in, RdmaContext* rdma) {
        rank = rank_in;
        world_size = world_size_in;
        if (world_size != 2) {
            fprintf(stderr, "[weights] FATAL: glm53-8bit-metal requires TP=2 (got world_size=%d)\n", world_size);
            return false;
        }
        if (!parse_config(model_dir, cfg, world_size)) {
            fprintf(stderr, "[weights] Failed to parse config.json in %s\n", model_dir.c_str());
            return false;
        }
        fprintf(stderr, "[weights r%d] Config: H=%u L=%u (dense=%u, moe=%u x %uE top%u) V=%u->%u H_loc=%u I_loc=%u/%u idx_full=%u/%u\n",
                rank, cfg.hidden_size, cfg.num_layers, cfg.first_k_dense,
                cfg.num_layers - cfg.first_k_dense, cfg.n_routed_experts, cfg.top_k,
                cfg.vocab_size, cfg.vocab_local, cfg.num_heads, cfg.dense_inter, cfg.moe_inter,
                cfg.num_full_indexers, cfg.num_layers);

        ergo::SafetensorsIndex repo;
        if (!repo.load_directory(model_dir)) {
            fprintf(stderr, "[weights r%d] Failed to open safetensors in %s\n", rank, model_dir.c_str());
            return false;
        }
        auto lookup = [](const ergo::SafetensorsIndex& idx, const std::string& name) -> const ergo::TensorInfo* {
            auto it = idx.tensors.find(name);
            return (it != idx.tensors.end()) ? &it->second : nullptr;
        };

        std::vector<std::string> file_paths;
        std::unordered_map<std::string, int> path_to_idx;
        auto get_fd_idx = [&](const std::string& p) -> int {
            auto it = path_to_idx.find(p);
            if (it != path_to_idx.end()) return it->second;
            int id = (int)file_paths.size();
            path_to_idx[p] = id;
            file_paths.push_back(p);
            return id;
        };

        // Single-Bank Residency by default on 512 GiB M5 Ultra (matches glm53-4bit-metal: 0ms switch, 0 MB swap!).
        // Set GLM53_SPLIT_BANKS=1 to force 2-bank split residency.
        bool split_banks = (getenv("GLM53_SPLIT_BANKS") && atoi(getenv("GLM53_SPLIT_BANKS")) == 1);
        if (!split_banks) cfg.bank_split_layer = (int)cfg.num_layers;
        size_t slab_gb = getenv("GLM53_SLAB_GB") ? (size_t)std::max(1, atoi(getenv("GLM53_SLAB_GB"))) : 16u;
        weight_arena = new ergo::MetalArena(ctx, slab_gb << 30, 0, false, split_banks);
        shared_arena = new ergo::MetalArena(ctx, 2ull << 30, 0, false, false);

        std::vector<LoadJob> jobs;
        jobs.reserve(8192);

        auto req_t = [&](const std::string& name) -> const ergo::TensorInfo* {
            const auto* ti = lookup(repo, name);
            if (!ti) { fprintf(stderr, "[weights r%d] FATAL: missing tensor '%s'\n", rank, name.c_str()); std::abort(); }
            return ti;
        };

        auto sched_full = [&](ergo::MetalArena* ar, const std::string& name, bool to_f32 = false) -> ergo::Slice {
            const auto* ti = req_t(name);
            bool conv = to_f32 && (ti->dtype == "BF16");
            ergo::Slice sl = ar->alloc(conv ? ti->nbytes * 2ull : ti->nbytes);
            jobs.push_back(LoadJob{get_fd_idx(ti->file_path), ti->file_offset, ti->nbytes, sl.cpu_ptr, conv});
            return sl;
        };

        auto sched_q8_full = [&](ergo::MetalArena* ar, const std::string& pfx, uint32_t N, uint32_t K) -> Q8Mat {
            return Q8Mat{
                sched_full(ar, pfx + ".weight").gpu_addr,
                sched_full(ar, pfx + ".scales").gpu_addr,
                sched_full(ar, pfx + ".biases").gpu_addr,
                N, K
            };
        };

        // Row-sharded 50/50 slice along outer dim 0: [N_tot, ...] -> [N_tot/2, ...]
        auto sched_row_half = [&](ergo::MetalArena* ar, const std::string& name) -> ergo::Slice {
            const auto* ti = req_t(name);
            size_t half_b = ti->nbytes / 2u;
            ergo::Slice sl = ar->alloc(half_b);
            jobs.push_back(LoadJob{get_fd_idx(ti->file_path), ti->file_offset + (uint64_t)rank * half_b, half_b, sl.cpu_ptr, false});
            return sl;
        };

        auto sched_q8_row_half = [&](ergo::MetalArena* ar, const std::string& pfx, uint32_t N_loc, uint32_t K) -> Q8Mat {
            return Q8Mat{
                sched_row_half(ar, pfx + ".weight").gpu_addr,
                sched_row_half(ar, pfx + ".scales").gpu_addr,
                sched_row_half(ar, pfx + ".biases").gpu_addr,
                N_loc, K
            };
        };

        auto sched_q8_batched_heads_half = [&](ergo::MetalArena* ar, const std::string& pfx, uint32_t E_loc, uint32_t N, uint32_t K) -> Q8Batched {
            return Q8Batched{
                sched_row_half(ar, pfx + ".weight").gpu_addr,
                sched_row_half(ar, pfx + ".scales").gpu_addr,
                sched_row_half(ar, pfx + ".biases").gpu_addr,
                E_loc, N, K
            };
        };

        // Col-sharded 50/50 slice along inner dim 1: [N, K_tot] -> [N, K_tot/2]
        auto sched_col_half_raw = [&](ergo::MetalArena* ar, const std::string& name, size_t n_rows) -> ergo::Slice {
            const auto* ti = req_t(name);
            size_t src_rb = ti->nbytes / n_rows;
            size_t dst_rb = src_rb / 2u;
            ergo::Slice sl = ar->alloc(n_rows * dst_rb);
            jobs.push_back(LoadJob{
                get_fd_idx(ti->file_path), ti->file_offset, ti->nbytes, sl.cpu_ptr, false,
                n_rows, src_rb, dst_rb, (size_t)rank * dst_rb
            });
            return sl;
        };

        auto sched_q8_col_half = [&](ergo::MetalArena* ar, const std::string& pfx, uint32_t N, uint32_t K_loc) -> Q8Mat {
            return Q8Mat{
                sched_col_half_raw(ar, pfx + ".weight", N).gpu_addr,
                sched_col_half_raw(ar, pfx + ".scales", N).gpu_addr,
                sched_col_half_raw(ar, pfx + ".biases", N).gpu_addr,
                N, K_loc
            };
        };

        // Vertical concat of 2 matrices (either full or row-sharded half)
        auto sched_q8_concat = [&](ergo::MetalArena* ar, const std::vector<std::string>& pfxs, uint32_t K, bool row_half) -> Q8Mat {
            size_t tot_w = 0, tot_s = 0, tot_b = 0;
            uint32_t tot_N = 0;
            std::vector<const ergo::TensorInfo*> tw, ts, tb;
            for (const auto& pfx : pfxs) {
                const auto* iw = req_t(pfx + ".weight");
                const auto* is = req_t(pfx + ".scales");
                const auto* ib = req_t(pfx + ".biases");
                tw.push_back(iw); ts.push_back(is); tb.push_back(ib);
                size_t div = row_half ? 2u : 1u;
                tot_w += iw->nbytes / div;
                tot_s += is->nbytes / div;
                tot_b += ib->nbytes / div;
                tot_N += (uint32_t)(iw->shape[0] / div);
            }
            ergo::Slice sw = ar->alloc(tot_w);
            ergo::Slice ss = ar->alloc(tot_s);
            ergo::Slice sb = ar->alloc(tot_b);
            size_t ow = 0, os = 0, ob = 0;
            for (size_t i = 0; i < pfxs.size(); ++i) {
                size_t nw = row_half ? (tw[i]->nbytes / 2u) : tw[i]->nbytes;
                size_t ns = row_half ? (ts[i]->nbytes / 2u) : ts[i]->nbytes;
                size_t nb = row_half ? (tb[i]->nbytes / 2u) : tb[i]->nbytes;
                uint64_t fw = tw[i]->file_offset + (row_half ? (uint64_t)rank * nw : 0ull);
                uint64_t fs = ts[i]->file_offset + (row_half ? (uint64_t)rank * ns : 0ull);
                uint64_t fb = tb[i]->file_offset + (row_half ? (uint64_t)rank * nb : 0ull);
                jobs.push_back(LoadJob{get_fd_idx(tw[i]->file_path), fw, nw, (uint8_t*)sw.cpu_ptr + ow, false});
                jobs.push_back(LoadJob{get_fd_idx(ts[i]->file_path), fs, ns, (uint8_t*)ss.cpu_ptr + os, false});
                jobs.push_back(LoadJob{get_fd_idx(tb[i]->file_path), fb, nb, (uint8_t*)sb.cpu_ptr + ob, false});
                ow += nw; os += ns; ob += nb;
            }
            return Q8Mat{sw.gpu_addr, ss.gpu_addr, sb.gpu_addr, tot_N, K};
        };

        auto sched_bf16_concat = [&](ergo::MetalArena* ar, const std::vector<std::string>& names) -> uint64_t {
            size_t tot = 0;
            std::vector<const ergo::TensorInfo*> tis;
            for (const auto& nm : names) { const auto* ti = req_t(nm); tis.push_back(ti); tot += ti->nbytes; }
            ergo::Slice sl = ar->alloc(tot);
            size_t off = 0;
            for (const auto* ti : tis) {
                jobs.push_back(LoadJob{get_fd_idx(ti->file_path), ti->file_offset, ti->nbytes, (uint8_t*)sl.cpu_ptr + off, false});
                off += ti->nbytes;
            }
            return sl.gpu_addr;
        };

        // MoE Batched Gate/Up: [E=256, N_tot=2048, K=6144] -> inner-row half [E=256, N_loc=1024, K=6144]
        // Reads ONLY each Mac's contiguous 6 MiB local expert slice (saves 239 GiB SSD reads/Mac -> ~40s cold start!)
        auto sched_q8_moe_up_half = [&](ergo::MetalArena* ar, const std::string& pfx, uint32_t E, uint32_t N_loc, uint32_t K) -> Q8Batched {
            auto slice_e = [&](const std::string& nm) -> uint64_t {
                const auto* ti = req_t(nm);
                size_t exp_src_b = ti->nbytes / E;
                size_t exp_dst_b = exp_src_b / 2u;
                ergo::Slice sl = ar->alloc((size_t)E * exp_dst_b);
                int fd_i = get_fd_idx(ti->file_path);
                if (exp_dst_b >= 65536u) {
                    // Direct contiguous per-expert read (6 MiB for weights -> zero wasted SSD bandwidth!)
                    for (uint32_t e = 0; e < E; ++e) {
                        uint64_t foff = ti->file_offset + (uint64_t)e * exp_src_b + (uint64_t)rank * exp_dst_b;
                        jobs.push_back(LoadJob{fd_i, foff, exp_dst_b, (uint8_t*)sl.cpu_ptr + (size_t)e * exp_dst_b, false});
                    }
                } else {
                    // Small scales/biases: 1 sequential chunked read + strided copy
                    jobs.push_back(LoadJob{
                        fd_i, ti->file_offset, ti->nbytes, sl.cpu_ptr, false,
                        (size_t)E, exp_src_b, exp_dst_b, (size_t)rank * exp_dst_b
                    });
                }
                return sl.gpu_addr;
            };
            return Q8Batched{slice_e(pfx + ".weight"), slice_e(pfx + ".scales"), slice_e(pfx + ".biases"), E, N_loc, K};
        };

        // MoE Batched Down: [E=256, H=6144, K_tot=2048] -> inner-col half [E=256, H=6144, K_loc=1024]
        auto sched_q8_moe_dn_half = [&](ergo::MetalArena* ar, const std::string& pfx, uint32_t E, uint32_t H, uint32_t K_loc) -> Q8Batched {
            size_t total_rows = (size_t)E * H;
            return Q8Batched{
                sched_col_half_raw(ar, pfx + ".weight", total_rows).gpu_addr,
                sched_col_half_raw(ar, pfx + ".scales", total_rows).gpu_addr,
                sched_col_half_raw(ar, pfx + ".biases", total_rows).gpu_addr,
                E, H, K_loc
            };
        };

        // 1. Shared residency: embed_tokens (replicated 0.94 GiB), final_norm, lm_head
        embed_tokens = sched_q8_full(shared_arena, "model.embed_tokens", cfg.vocab_size, cfg.hidden_size);
        ergo::Slice fn_sl = sched_full(shared_arena, "model.norm.weight");
        final_norm = fn_sl.gpu_addr;
        final_norm_cpu = (const uint16_t*)fn_sl.cpu_ptr;

        if (rank == 0) {
            // Rank 0 keeps full 154,880 lm_head (0.94 GiB) -> serves BOTH TP=2 rows [0..77439] AND Zero-RDMA MTP full-vocab drafting!
            lm_head_full = sched_q8_full(shared_arena, "lm_head", cfg.vocab_size, cfg.hidden_size);
            lm_head_local = Q8Mat{lm_head_full.w, lm_head_full.s, lm_head_full.b, cfg.vocab_local, cfg.hidden_size};
        } else {
            lm_head_local = sched_q8_row_half(shared_arena, "lm_head", cfg.vocab_local, cfg.hidden_size);
        }

        // 2. Main 78 layers across Bank 0 (L0..38, ~177.4 GiB) and Bank 1 (L39..77, ~191.0 GiB)
        layers.resize(cfg.num_layers);
        int idx_slot = 0;
        if (split_banks) weight_arena->set_bank(0, 192ull << 30);
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            int bank = split_banks ? (((int)l < cfg.bank_split_layer) ? 0 : 1) : 0;
            if (split_banks && (int)l == cfg.bank_split_layer) {
                weight_arena->set_bank(1, 208ull << 30);
            }
            auto& lw = layers[l];
            lw.layer_idx = (int)l;
            lw.bank = bank;
            lw.is_moe = (l >= cfg.first_k_dense);
            lw.has_indexer = cfg.indexer_full[l];
            lw.indexer_slot = lw.has_indexer ? idx_slot++ : -1;

            std::string pfx = "model.layers." + std::to_string(l) + ".";
            ergo::Slice in_sl = sched_full(weight_arena, pfx + "input_layernorm.weight");
            ergo::Slice pn_sl = sched_full(weight_arena, pfx + "post_attention_layernorm.weight");
            lw.input_norm = in_sl.gpu_addr; lw.input_norm_cpu = (const uint16_t*)in_sl.cpu_ptr;
            lw.post_norm  = pn_sl.gpu_addr; lw.post_norm_cpu  = (const uint16_t*)pn_sl.cpu_ptr;

            std::string ap = pfx + "self_attn.";
            lw.x_proj = sched_q8_concat(weight_arena, {ap + "q_a_proj", ap + "kv_a_proj_with_mqa"}, cfg.hidden_size, false);
            if (lw.has_indexer) {
                lw.idx_x_proj   = sched_bf16_concat(weight_arena, {ap + "indexer.wk.weight", ap + "indexer.weights_proj.weight"});
                lw.idx_wq_b     = sched_full(weight_arena, ap + "indexer.wq_b.weight").gpu_addr;
                lw.idx_k_norm_w = sched_full(weight_arena, ap + "indexer.k_norm.weight").gpu_addr;
                lw.idx_k_norm_b = sched_full(weight_arena, ap + "indexer.k_norm.bias").gpu_addr;
            }
            lw.q_a_norm    = sched_full(weight_arena, ap + "q_a_layernorm.weight").gpu_addr;
            lw.kv_a_norm   = sched_full(weight_arena, ap + "kv_a_layernorm.weight").gpu_addr;
            lw.q_b_proj    = sched_q8_row_half(weight_arena, ap + "q_b_proj", cfg.num_heads * (cfg.qk_nope_dim + cfg.qk_rope_dim), cfg.q_lora_rank);
            lw.embed_q     = sched_q8_batched_heads_half(weight_arena, ap + "embed_q", cfg.num_heads, cfg.kv_lora_rank, cfg.qk_nope_dim);
            lw.unembed_out = sched_q8_batched_heads_half(weight_arena, ap + "unembed_out", cfg.num_heads, cfg.v_head_dim, cfg.kv_lora_rank);
            lw.o_proj      = sched_q8_col_half(weight_arena, ap + "o_proj", cfg.hidden_size, cfg.num_heads * cfg.v_head_dim);

            std::string mp = pfx + "mlp.";
            if (!lw.is_moe) {
                lw.dense_gate_up = sched_q8_concat(weight_arena, {mp + "gate_proj", mp + "up_proj"}, cfg.hidden_size, true);
                lw.dense_down    = sched_q8_col_half(weight_arena, mp + "down_proj", cfg.hidden_size, cfg.dense_inter);
            } else {
                lw.moe_gate_w     = sched_full(weight_arena, mp + "gate.weight").gpu_addr;
                lw.moe_gate_bias  = sched_full(weight_arena, mp + "gate.e_score_correction_bias", true).gpu_addr;
                lw.shared_gate_up = sched_q8_concat(weight_arena, {mp + "shared_experts.gate_proj", mp + "shared_experts.up_proj"}, cfg.hidden_size, true);
                lw.shared_down    = sched_q8_col_half(weight_arena, mp + "shared_experts.down_proj", cfg.hidden_size, cfg.moe_inter);
                lw.sw_gate = sched_q8_moe_up_half(weight_arena, mp + "switch_mlp.gate_proj", cfg.n_routed_experts, cfg.moe_inter, cfg.hidden_size);
                lw.sw_up   = sched_q8_moe_up_half(weight_arena, mp + "switch_mlp.up_proj",   cfg.n_routed_experts, cfg.moe_inter, cfg.hidden_size);
                lw.sw_down = sched_q8_moe_dn_half(weight_arena, mp + "switch_mlp.down_proj", cfg.n_routed_experts, cfg.hidden_size, cfg.moe_inter);
            }
        }

        // 3. Commit residency & GPU UltraFusion first-touch stripe BEFORE Direct-DMA pread!
        shared_arena->commit_and_first_touch(first_touch_pso);
        weight_arena->commit_and_first_touch(first_touch_pso);

        int n_threads = 16;
        if (const char* nt = getenv("GLM53_LOAD_THREADS")) {
            int v = atoi(nt);
            if (v >= 1 && v <= 16) n_threads = v;
        }
        if (!run_jobs(file_paths, jobs, n_threads)) {
            fprintf(stderr, "[weights r%d] FATAL: Direct-DMA pread error\n", rank);
            return false;
        }

        // 4. Optional Rank-0 4-bit MTP Layer (loaded locally OR streamed from Rank 1 over 4-rail TB5 RDMA -> ZERO bytes on bottom SSD!)
        bool disable_mtp = (getenv("GLM53_NO_MTP") && atoi(getenv("GLM53_NO_MTP")) == 1);
        if (!disable_mtp) {
            load_or_stream_mtp(ctx, first_touch_pso, model_dir, mtp_dir_opt, idx_slot, n_threads, rdma, split_banks);
        }

        double w_gib = (double)weight_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0);
        double s_gib = (double)shared_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0);
        double m_gib = mtp_arena ? ((double)mtp_arena->total_allocated_bytes() / (1024.0 * 1024.0 * 1024.0)) : 0.0;
        fprintf(stderr, "[weights r%d] Loaded %.2f GiB target + %.2f GiB shared + %.2f GiB MTP (%zu slabs, MTP=%s)\n",
                rank, w_gib, s_gib, m_gib,
                weight_arena->num_slabs() + shared_arena->num_slabs() + (mtp_arena ? mtp_arena->num_slabs() : 0u),
                has_mtp ? "ON" : "OFF");
        return true;
    }

private:
    static inline size_t align256(size_t x) { return (x + 255ull) & ~255ull; }

    // Deterministic MTP layout & Zero-Disk TB5 RDMA broadcast from Rank 1 (tops) -> Rank 0 (bottom)
    void load_or_stream_mtp(MMContext* ctx, MMPipeline* first_touch_pso,
                            const std::string& model_dir, const std::string& mtp_dir_opt,
                            int mtp_idx_slot, int n_threads, RdmaContext* rdma, bool split_banks) {
        auto find_local_mtp = [&]() -> std::string {
            std::vector<std::string> cands;
            if (!mtp_dir_opt.empty()) cands.push_back(mtp_dir_opt);
            if (const char* em = getenv("MTP_DIR")) if (em[0]) cands.push_back(em);
            if (const char* em = getenv("GLM53_MTP_DIR")) if (em[0]) cands.push_back(em);
            cands.push_back((std::filesystem::path(model_dir).parent_path() / "GLM-5.3-MTP-MLX").string());
            if (const char* home = getenv("HOME")) if (home[0]) {
                cands.push_back(std::string(home) + "/models/GLM-5.3-MTP-MLX");
            }
            for (const auto& c : cands) {
                if (!c.empty() && std::filesystem::exists(c + "/model-00001-of-00002.safetensors")) return c;
            }
            return "";
        };

        std::string local_dir = find_local_mtp();
        uint32_t local_found = local_dir.empty() ? 0u : 1u;
        uint32_t r0_has = 0u, r1_has = 0u;
        if (rdma) {
            if (rank == 0) {
                r0_has = local_found;
                rdma_exchange(rdma, &r0_has, &r1_has, sizeof(uint32_t));
            } else {
                r1_has = local_found;
                rdma_exchange(rdma, &r1_has, &r0_has, sizeof(uint32_t));
            }
        } else {
            r0_has = local_found;
        }

        if (!r0_has && !r1_has) {
            if (rank == 0) fprintf(stderr, "[weights r0] No MTP directory found on either rank -> pure AR mode.\n");
            return;
        }

        // Fixed deterministic layout for the 59 Q4 MTP tensors (single contiguous slab <= 5.5 GiB!)
        struct MtpLayout {
            size_t total_bytes = 0;
            size_t off_enorm, off_hnorm, off_norm;
            size_t off_eh_w, off_eh_s, off_eh_b;
            size_t off_in_norm, off_post_norm;
            size_t off_xp_w, off_xp_s, off_xp_b;
            size_t off_qa_n, off_kva_n;
            size_t off_qb_w, off_qb_s, off_qb_b;
            size_t off_eq_w, off_eq_s, off_eq_b;
            size_t off_uo_w, off_uo_s, off_uo_b;
            size_t off_op_w, off_op_s, off_op_b;
            size_t off_iwqb_w, off_iwqb_s, off_iwqb_b;
            size_t off_iknw, off_iknb;
            size_t off_mgw, off_mgb;
            size_t off_sgu_w, off_sgu_s, off_sgu_b;
            size_t off_sdn_w, off_sdn_s, off_sdn_b;
            size_t off_swg_w, off_swg_s, off_swg_b;
            size_t off_swu_w, off_swu_s, off_swu_b;
            size_t off_swd_w, off_swd_s, off_swd_b;

            size_t push(size_t nb) { size_t o = total_bytes; total_bytes = align256(total_bytes + nb); return o; }
            void q4(size_t rows, size_t cols, size_t& ow, size_t& os, size_t& ob) {
                ow = push(rows * (cols / 8u) * 4u);
                os = push(rows * (cols / 64u) * 2u);
                ob = push(rows * (cols / 64u) * 2u);
            }
            void build(const ModelConfig& c) {
                uint32_t H = c.hidden_size, I = c.moe_inter_total, E = c.n_routed_experts;
                off_enorm = push(H * 2u);
                off_hnorm = push(H * 2u);
                off_norm  = push(H * 2u);
                q4(H, H * 2u, off_eh_w, off_eh_s, off_eh_b);
                off_in_norm = push(H * 2u);
                off_post_norm = push(H * 2u);
                q4(2784u, H, off_xp_w, off_xp_s, off_xp_b);
                off_qa_n  = push(c.q_lora_rank * 2u);
                off_kva_n = push(c.kv_lora_rank * 2u);
                q4(16384u, c.q_lora_rank, off_qb_w, off_qb_s, off_qb_b);
                q4(64u * 512u, 192u, off_eq_w, off_eq_s, off_eq_b);
                q4(64u * 256u, 512u, off_uo_w, off_uo_s, off_uo_b);
                q4(H, 16384u, off_op_w, off_op_s, off_op_b);
                q4(4096u, c.q_lora_rank, off_iwqb_w, off_iwqb_s, off_iwqb_b);
                off_iknw = push(128u * 2u);
                off_iknb = push(128u * 2u);
                off_mgw  = push((size_t)E * H * 2u);
                off_mgb  = push((size_t)E * 4u); // F32
                q4(I * 2u, H, off_sgu_w, off_sgu_s, off_sgu_b);
                q4(H, I, off_sdn_w, off_sdn_s, off_sdn_b);
                q4((size_t)E * I, H, off_swg_w, off_swg_s, off_swg_b);
                q4((size_t)E * I, H, off_swu_w, off_swu_s, off_swu_b);
                q4((size_t)E * H, I, off_swd_w, off_swd_s, off_swd_b);
            }
        } lay;
        lay.build(cfg);

        auto load_into_blob = [&](const std::string& dir, uint8_t* base) -> bool {
            ergo::SafetensorsIndex mtp_repo;
            std::vector<std::string> st_files;
            for (const auto& entry : std::filesystem::directory_iterator(dir)) {
                if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
                    st_files.push_back(entry.path().string());
                }
            }
            std::sort(st_files.begin(), st_files.end());
            if (st_files.empty()) return false;
            for (const auto& f : st_files) {
                if (!mtp_repo.parse_shard_header(f)) return false;
            }
            std::vector<std::string> fps;
            std::unordered_map<std::string, int> p2i;
            auto gfd = [&](const std::string& p) -> int {
                auto it = p2i.find(p);
                if (it != p2i.end()) return it->second;
                int id = (int)fps.size(); p2i[p] = id; fps.push_back(p); return id;
            };
            std::vector<LoadJob> mjobs;
            auto req = [&](const std::string& nm) -> const ergo::TensorInfo* {
                auto it = mtp_repo.tensors.find(nm);
                if (it == mtp_repo.tensors.end()) {
                    fprintf(stderr, "[weights] FATAL: missing MTP tensor '%s' in %s\n", nm.c_str(), dir.c_str());
                    return nullptr;
                }
                return &it->second;
            };
            auto raw = [&](const std::string& nm, size_t off, bool to_f32 = false) -> bool {
                const auto* ti = req(nm); if (!ti) return false;
                bool conv = to_f32 && (ti->dtype == "BF16");
                mjobs.push_back(LoadJob{gfd(ti->file_path), ti->file_offset, ti->nbytes, base + off, conv});
                return true;
            };
            auto q4 = [&](const std::string& pfx, size_t ow, size_t os, size_t ob) -> bool {
                return raw(pfx + ".weight", ow) && raw(pfx + ".scales", os) && raw(pfx + ".biases", ob);
            };
            auto q4_cat = [&](const std::vector<std::string>& pfxs, size_t ow, size_t os, size_t ob) -> bool {
                size_t dw = ow, ds = os, db = ob;
                for (const auto& pf : pfxs) {
                    const auto* iw = req(pf + ".weight"); const auto* is = req(pf + ".scales"); const auto* ib = req(pf + ".biases");
                    if (!iw || !is || !ib) return false;
                    mjobs.push_back(LoadJob{gfd(iw->file_path), iw->file_offset, iw->nbytes, base + dw, false}); dw += iw->nbytes;
                    mjobs.push_back(LoadJob{gfd(is->file_path), is->file_offset, is->nbytes, base + ds, false}); ds += is->nbytes;
                    mjobs.push_back(LoadJob{gfd(ib->file_path), ib->file_offset, ib->nbytes, base + db, false}); db += ib->nbytes;
                }
                return true;
            };
            bool ok = true;
            ok &= raw("mtp.enorm.weight", lay.off_enorm);
            ok &= raw("mtp.hnorm.weight", lay.off_hnorm);
            ok &= raw("mtp.shared_head_norm.weight", lay.off_norm);
            ok &= q4("mtp.eh_proj", lay.off_eh_w, lay.off_eh_s, lay.off_eh_b);
            ok &= raw("mtp.input_layernorm.weight", lay.off_in_norm);
            ok &= raw("mtp.post_attention_layernorm.weight", lay.off_post_norm);
            ok &= q4_cat({"mtp.self_attn.q_a_proj", "mtp.self_attn.kv_a_proj_with_mqa",
                          "mtp.self_attn.indexer.wk", "mtp.self_attn.indexer.weights_proj"}, lay.off_xp_w, lay.off_xp_s, lay.off_xp_b);
            ok &= raw("mtp.self_attn.q_a_layernorm.weight", lay.off_qa_n);
            ok &= raw("mtp.self_attn.kv_a_layernorm.weight", lay.off_kva_n);
            ok &= q4("mtp.self_attn.q_b_proj", lay.off_qb_w, lay.off_qb_s, lay.off_qb_b);
            ok &= q4("mtp.self_attn.embed_q", lay.off_eq_w, lay.off_eq_s, lay.off_eq_b);
            ok &= q4("mtp.self_attn.unembed_out", lay.off_uo_w, lay.off_uo_s, lay.off_uo_b);
            ok &= q4("mtp.self_attn.o_proj", lay.off_op_w, lay.off_op_s, lay.off_op_b);
            ok &= q4("mtp.self_attn.indexer.wq_b", lay.off_iwqb_w, lay.off_iwqb_s, lay.off_iwqb_b);
            ok &= raw("mtp.self_attn.indexer.k_norm.weight", lay.off_iknw);
            ok &= raw("mtp.self_attn.indexer.k_norm.bias", lay.off_iknb);
            ok &= raw("mtp.mlp.gate.weight", lay.off_mgw);
            ok &= raw("mtp.mlp.gate.e_score_correction_bias", lay.off_mgb, true);
            ok &= q4_cat({"mtp.mlp.shared_experts.gate_proj", "mtp.mlp.shared_experts.up_proj"}, lay.off_sgu_w, lay.off_sgu_s, lay.off_sgu_b);
            ok &= q4("mtp.mlp.shared_experts.down_proj", lay.off_sdn_w, lay.off_sdn_s, lay.off_sdn_b);
            ok &= q4("mtp.mlp.switch_mlp.gate_proj", lay.off_swg_w, lay.off_swg_s, lay.off_swg_b);
            ok &= q4("mtp.mlp.switch_mlp.up_proj", lay.off_swu_w, lay.off_swu_s, lay.off_swu_b);
            ok &= q4("mtp.mlp.switch_mlp.down_proj", lay.off_swd_w, lay.off_swd_s, lay.off_swd_b);
            if (!ok) return false;
            return run_jobs(fps, mjobs, n_threads);
        };

        if (rank == 0) {
            // Allocate single exact-sized slab on Rank 0 ONLY (~5.25 GiB, Bank 0 in single-bank mode -> ZERO bank switch!)
            mtp_arena = new ergo::MetalArena(ctx, 6ull << 30, lay.total_bytes, false, split_banks);
            if (split_banks) mtp_arena->set_bank(2, lay.total_bytes);
            ergo::Slice blob = mtp_arena->alloc(lay.total_bytes);
            mtp_arena->commit_and_first_touch(first_touch_pso);

            bool ok = false;
            if (r0_has) {
                ok = load_into_blob(local_dir, (uint8_t*)blob.cpu_ptr);
                fprintf(stderr, "[weights r0] Loaded local 4-bit MTP (%.2f GiB) from %s\n",
                        (double)lay.total_bytes / (1024.0*1024.0*1024.0), local_dir.c_str());
            } else if (r1_has && rdma) {
                uint32_t r1_ok = 0u, dummy = 1u;
                rdma_exchange(rdma, &dummy, &r1_ok, sizeof(uint32_t));
                if (r1_ok) {
                    auto ts0 = std::chrono::steady_clock::now();
                    ok = (rdma_broadcast(rdma, blob.cpu_ptr, lay.total_bytes, 1) == 0);
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count();
                    fprintf(stderr, "[weights r0] Streamed 4-bit MTP (%.2f GiB) from Rank 1 over TB5 RDMA in %.2fs (%.1f GB/s, 0 B on bottom SSD!)\n",
                            (double)lay.total_bytes / (1024.0*1024.0*1024.0), dt, (double)lay.total_bytes / 1e9 / std::max(dt, 1e-4));
                }
            }
            if (!ok) {
                fprintf(stderr, "[weights r0] WARNING: MTP load/stream failed, continuing in pure AR mode\n");
                return;
            }
            uint64_t g = blob.gpu_addr;
            uint32_t H = cfg.hidden_size, I = cfg.moe_inter_total, E = cfg.n_routed_experts;
            mtp_enorm = g + lay.off_enorm;
            mtp_hnorm = g + lay.off_hnorm;
            mtp_norm  = g + lay.off_norm;
            mtp_eh_proj = Q4Mat{g + lay.off_eh_w, g + lay.off_eh_s, g + lay.off_eh_b, H, H * 2u};
            mtp_layer.bank = split_banks ? 2 : 0;
            mtp_layer.indexer_slot = mtp_idx_slot;
            mtp_layer.input_norm   = g + lay.off_in_norm;
            mtp_layer.post_norm    = g + lay.off_post_norm;
            mtp_layer.x_proj       = Q4Mat{g + lay.off_xp_w, g + lay.off_xp_s, g + lay.off_xp_b, 2784u, H};
            mtp_layer.q_a_norm     = g + lay.off_qa_n;
            mtp_layer.kv_a_norm    = g + lay.off_kva_n;
            mtp_layer.q_b_proj     = Q4Mat{g + lay.off_qb_w, g + lay.off_qb_s, g + lay.off_qb_b, 16384u, cfg.q_lora_rank};
            mtp_layer.embed_q      = Q4Batched{g + lay.off_eq_w, g + lay.off_eq_s, g + lay.off_eq_b, 64u, 512u, 192u};
            mtp_layer.unembed_out  = Q4Batched{g + lay.off_uo_w, g + lay.off_uo_s, g + lay.off_uo_b, 64u, 256u, 512u};
            mtp_layer.o_proj       = Q4Mat{g + lay.off_op_w, g + lay.off_op_s, g + lay.off_op_b, H, 16384u};
            mtp_layer.idx_wq_b     = Q4Mat{g + lay.off_iwqb_w, g + lay.off_iwqb_s, g + lay.off_iwqb_b, 4096u, cfg.q_lora_rank};
            mtp_layer.idx_k_norm_w = g + lay.off_iknw;
            mtp_layer.idx_k_norm_b = g + lay.off_iknb;
            mtp_layer.moe_gate_w   = g + lay.off_mgw;
            mtp_layer.moe_gate_bias= g + lay.off_mgb;
            mtp_layer.shared_gate_up = Q4Mat{g + lay.off_sgu_w, g + lay.off_sgu_s, g + lay.off_sgu_b, I * 2u, H};
            mtp_layer.shared_down    = Q4Mat{g + lay.off_sdn_w, g + lay.off_sdn_s, g + lay.off_sdn_b, H, I};
            mtp_layer.sw_gate      = Q4Batched{g + lay.off_swg_w, g + lay.off_swg_s, g + lay.off_swg_b, E, I, H};
            mtp_layer.sw_up        = Q4Batched{g + lay.off_swu_w, g + lay.off_swu_s, g + lay.off_swu_b, E, I, H};
            mtp_layer.sw_down      = Q4Batched{g + lay.off_swd_w, g + lay.off_swd_s, g + lay.off_swd_b, E, H, I};
            has_mtp = true;
        } else {
            // Rank 1: if Rank 0 didn't have local MTP, read local GLM-5.3-MTP-MLX into temporary host RAM, broadcast over TB5 RDMA, and FREE immediately!
            if (!r0_has && r1_has && rdma) {
                uint8_t* tmp = (uint8_t*)std::malloc(lay.total_bytes);
                uint32_t r1_ok = (tmp != nullptr && load_into_blob(local_dir, tmp)) ? 1u : 0u;
                uint32_t dummy = 0u;
                rdma_exchange(rdma, &r1_ok, &dummy, sizeof(uint32_t));
                if (r1_ok) {
                    rdma_broadcast(rdma, tmp, lay.total_bytes, 1);
                    fprintf(stderr, "[weights r1] Streamed %.2f GiB MTP to Rank 0 over TB5 RDMA and freed temp RAM.\n",
                            (double)lay.total_bytes / (1024.0*1024.0*1024.0));
                }
                if (tmp) std::free(tmp);
            }
            has_mtp = false; // Rank 1 never runs MTP drafting (0 RDMA during drafting!)
        }
    }
};

} // namespace glm53
