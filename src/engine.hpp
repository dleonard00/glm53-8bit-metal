#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "metal_bridge.h"
#include "rdma_transport.h"
#include "weights.hpp"
#include "prefix_cache.hpp"
#include "sampler.hpp"

namespace glm53 {

struct EngineConfig {
    uint32_t max_ctx = 32768;
    uint32_t max_slots = 4;
    uint32_t max_batch = 4608;  // Covers 4K (4,414 tok) in 1 single chunk & 16K in 4 balanced chunks (0 extra RSS via Pool A/B!)
    uint32_t mtp_k = 4;         // Rank-0 4-bit MTP K_max (Bayes-Optimal K* pruner dynamically selects 0..4!)
    uint32_t c4_mtp_k = 2;      // max per-stream MTP draft depth for c4 Multi-Stream Bayes R*
    bool enable_prefix_cache = true;
    bool use_pipe_cb = true;    // 1-Ahead GPU-Side MTLSharedEvent Pre-Submission Pipeline
    bool use_rdma_stream = true;// Zero-Barrier Ping-Pong Streamed RDMA (156 -> 1 initial barrier!)
    bool use_cpu_norm = true;   // CPU ARM64 NEON fused rdma_allreduce_add_rmsnorm for B<=32!
    uint32_t r1_keepalive = 16; // Move 37 Bank-0 Resident Rank-1 GPU Keepalive base sweeps (scaled by K/2 -> 16/24/32!)
    bool use_int8_nax = true;   // Apple MLX 230-TOPS Hardware INT8 NAX Staged QMM for MLX8 prefill
    bool use_int8_moe = false;  // Optional toggle (GLM53_INT8_MOE=1); BF16 BM=128 BK=128 wins DRAM-bound 75L MoE!
    bool use_nonabs = true;     // Non-Absorbed Masked FlashMLA (D=256+256) for L_kv<=4608
    bool use_gpu_rdma_fuse = true; // Zero-copy 56 MiB ping-pong GPU-fused add2_rms_norm_bf16 for B>32 prefill!
    bool profile = false;
};

struct StreamState {
    bool active = false;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    int32_t last_tok = -1;
    bool has_last_h = false;
    uint32_t mtp_pend_n = 0;
    int32_t mtp_pend_toks[16] = {};
    uint32_t mtp_pend_pos[16] = {};
    float acc_num = 1.8f;
    float conf_den = 2.0f;
    float cal = 0.90f;
    float acc_ema = 0.85f;
    uint32_t pending_prefix_save_len = 0;
    // Move 37 #2: Deferred last-chunk MTP KV priming (emit first token to SSE BEFORE priming MTP KV!)
    uint32_t pending_mtp_B = 0;
    uint32_t pending_mtp_start = 0;
    bool     pending_mtp_have_prev = false;
    std::vector<uint8_t> pending_mtp_prev_h;
    std::vector<int32_t> tokens;
    SampleParams sp;
    SplitMix64 rng;
};

struct StepStats {
    uint64_t total_steps = 0;
    uint64_t total_tokens = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t prefix_hits = 0;
    uint64_t prefix_saved_toks = 0;
};

// Lockstep Dual-Mac Control Message (Rank 0 -> Rank 1 over TCP side-channel, 0% idle CPU!)
enum CtrlCmd : uint32_t {
    CMD_SHUTDOWN       = 0,
    CMD_PREFILL        = 1,
    CMD_VERIFY         = 2,
    CMD_RESET_SLOT     = 3,
    CMD_PREFIX_SAVE    = 4,
    CMD_PREFIX_RESTORE = 5,
    CMD_WARM_GPU       = 6,
};

struct CtrlMsg {
    uint32_t cmd = 0;
    uint32_t slot = 0;
    uint32_t B = 0;
    uint32_t flags = 0; // bit0=compute_all_logits, bit1=gather_full_logits
    uint32_t aux0 = 0;  // start_pos, prefix_id/n_tok, or keepalive depth
    uint32_t aux1 = 0;
    float    cand_temp = 0.0f; // >0 => Distributed TP=2 GPU Batched Candidate Extraction (150x less RDMA!)
    int32_t  toks[32] = {};
    uint32_t pos[32] = {};
    uint32_t slots[32] = {};
};

class Glm53Engine {
public:
    MMContext* ctx = nullptr;
    RdmaContext* rdma = nullptr;
    bool owns_rdma = false;
    int rank = 0;
    int world_size = 2;
    bool shutdown_sent = false;

    MMArgTable* at_ring[2] = {nullptr, nullptr};
    MMArgTable* at2_ring[2] = {nullptr, nullptr};
    MMArgTable* at = nullptr;
    MMArgTable* at2 = nullptr;

    MMBuffer* rdma_send_mm[2] = {nullptr, nullptr};
    MMBuffer* rdma_recv_mm[2] = {nullptr, nullptr};
    uint64_t rdma_send_gpu[2] = {0, 0};
    uint64_t rdma_recv_gpu[2] = {0, 0};

    static constexpr uint32_t CAND_MAX = 256u;
    std::vector<bool> target_cand_valid;
    std::vector<std::vector<int32_t>> target_cand_ids;
    std::vector<std::vector<float>> target_cand_vals;
    std::vector<float> target_cand_max;

    Weights weights;
    EngineConfig ecfg;
    PrefixCache prefix_cache;
    std::vector<StreamState> streams;
    StepStats stats;

    // Smooth 2-parameter affine verify timing model (ms) — eliminates stale-bucket traps across K=0..6!
    float t_c1_base_ema = 75.0f;
    float t_c1_row_ema  = 7.5f;
    float t_mtp_ema = 5.5f;
    inline float pred_c1_verify_ms(uint32_t B) const {
        return t_c1_base_ema + (float)((B > 1u) ? (B - 1u) : 0u) * t_c1_row_ema;
    }
    inline void update_c1_verify_ema(uint32_t B, double ver_ms) {
        if (ver_ms <= 5.0 || ver_ms >= 500.0) return;
        float pred = pred_c1_verify_ms(B);
        float err = (float)ver_ms - pred;
        float x = (float)((B > 1u) ? (B - 1u) : 0u);
        float lr_b = (B <= 2u) ? 0.12f : 0.06f;
        t_c1_base_ema = std::clamp(t_c1_base_ema + lr_b * err, 30.0f, 250.0f);
        if (x > 0.5f) {
            t_c1_row_ema = std::clamp(t_c1_row_ema + (0.04f * err) / x, 1.5f, 35.0f);
        }
    }

    // Profiling accumulators (ms)
    double prof_attn_gpu = 0, prof_attn_rdma = 0, prof_moe_gpu = 0, prof_moe_rdma = 0, prof_lmh = 0, prof_mtp = 0;

    // Pipelines — shared + 4-bit MTP
    MMPipeline* p_first_touch = nullptr;
    MMPipeline* p_rms = nullptr;
    MMPipeline* p_add_rms = nullptr;
    MMPipeline* p_add2_rms = nullptr;
    MMPipeline* p_vec_add = nullptr;
    MMPipeline* p_swiglu_fused = nullptr;

    MMPipeline* p_embed8 = nullptr;
    MMPipeline* p_mtp_prep8 = nullptr;
    MMPipeline* p_mtp_chain_prep = nullptr;
    MMPipeline* p_mtp_chain_prep_prob = nullptr;
    MMPipeline* p_mtp_verify_prep = nullptr;
    MMPipeline* p_gather_rows = nullptr;

    MMPipeline* p_bf16_mb = nullptr;
    MMPipeline* p_bf16_nax = nullptr;

    MMPipeline* p_gemv8_b1 = nullptr;
    MMPipeline* p_gemv8_b1_4r = nullptr;
    MMPipeline* p_gemv8_mb = nullptr;
    MMPipeline* p_gemv8_mb2 = nullptr;
    MMPipeline* p_gemv8_mb2_hi = nullptr;
    MMPipeline* p_gemm8_m32 = nullptr;
    MMPipeline* p_gemm8_m64 = nullptr;
    MMPipeline* p_gemm8_m128 = nullptr;
    MMPipeline* p_quant_int8_g64 = nullptr;
    MMPipeline* p_gemm8_int8_64 = nullptr;
    MMPipeline* p_gemm8_int8_128 = nullptr;
    MMPipeline* p_gemm8_seg128 = nullptr;

    MMPipeline* p_gemv4_b1 = nullptr;
    MMPipeline* p_gemv4_mb = nullptr;
    MMPipeline* p_gemv4_mb2 = nullptr;
    MMPipeline* p_gemv4_mb2_hi = nullptr;
    MMPipeline* p_gemm4_m32 = nullptr;
    MMPipeline* p_gemm4_m64 = nullptr;

    MMPipeline* p_mla_prep_sep = nullptr;
    MMPipeline* p_mla_prep_q4 = nullptr;
    MMPipeline* p_mla_absorb8_dec = nullptr;
    MMPipeline* p_mla_absorb8_dec_hi = nullptr;
    MMPipeline* p_mla_absorb8_nax = nullptr;
    MMPipeline* p_mla_absorb8_seg128 = nullptr;
    MMPipeline* p_mla_unembed8_dec = nullptr;
    MMPipeline* p_mla_unembed8_dec_hi = nullptr;
    MMPipeline* p_mla_unembed8_nax = nullptr;
    MMPipeline* p_mla_unembed8_seg128 = nullptr;

    MMPipeline* p_mla_absorb4_dec = nullptr;
    MMPipeline* p_mla_absorb4_dec_hi = nullptr;
    MMPipeline* p_mla_absorb4_nax = nullptr;
    MMPipeline* p_mla_unembed4_dec = nullptr;
    MMPipeline* p_mla_unembed4_dec_hi = nullptr;
    MMPipeline* p_mla_unembed4_nax = nullptr;

    MMPipeline* p_mla_idx_qrope = nullptr;
    MMPipeline* p_mla_idx_score = nullptr;
    MMPipeline* p_mla_idx_score_4r = nullptr;
    MMPipeline* p_mla_idx_topk = nullptr;
    MMPipeline* p_mla_idx_topk_r8 = nullptr;
    MMPipeline* p_mla_sdpa_split = nullptr;
    MMPipeline* p_mla_sdpa_direct = nullptr;
    MMPipeline* p_mla_sdpa_comb = nullptr;
    MMPipeline* p_mla_sdpa_mpp_32h = nullptr;
    MMPipeline* p_mla_sdpa_bf_32h = nullptr;
    MMPipeline* p_mla_sdpa_mpp_64h = nullptr;
    MMPipeline* p_mla_q_rope_ip_32h = nullptr;
    MMPipeline* p_mla_kv_proj_k_8 = nullptr;
    MMPipeline* p_mla_kv_proj_v_8 = nullptr;
    MMPipeline* p_mla_build_mask = nullptr;
    MMPipeline* p_mla_sdpa_256_32h = nullptr;

    MMPipeline* p_router_mb = nullptr;
    MMPipeline* p_router_splitk = nullptr;
    MMPipeline* p_router_nax = nullptr;
    MMPipeline* p_route_sel = nullptr;
    MMPipeline* p_route_dedup = nullptr;
    MMPipeline* p_moe_dedup = nullptr;
    MMPipeline* p_moe8_up_b1 = nullptr;
    MMPipeline* p_moe8_dn_b1 = nullptr;
    MMPipeline* p_moe8_dn_b1_fused = nullptr;
    MMPipeline* p_moe8_up_dedup = nullptr;
    MMPipeline* p_moe8_up_dedup_hi = nullptr;
    MMPipeline* p_moe8_dn_dedup = nullptr;
    MMPipeline* p_moe_comb_partial = nullptr;

    MMPipeline* p_moe4_up_b1 = nullptr;
    MMPipeline* p_moe4_dn_b1 = nullptr;
    MMPipeline* p_moe4_up_dedup = nullptr;
    MMPipeline* p_moe4_up_dedup_hi = nullptr;
    MMPipeline* p_moe4_dn_dedup = nullptr;
    MMPipeline* p_moe_comb_norm = nullptr;

    MMPipeline* p_moe_pf_sort = nullptr;
    MMPipeline* p_moe_pf_sort_128 = nullptr;
    MMPipeline* p_moe_pf_gather = nullptr;
    MMPipeline* p_moe8_pf_up_bn32 = nullptr;
    MMPipeline* p_moe8_pf_up_seg128 = nullptr;
    MMPipeline* p_moe8_pf_up_int8 = nullptr;
    MMPipeline* p_moe8_pf_dn = nullptr;
    MMPipeline* p_moe8_pf_dn_seg128 = nullptr;
    MMPipeline* p_moe8_pf_dn_int8 = nullptr;
    MMPipeline* p_moe_pf_comb_partial = nullptr;

    MMPipeline* p_argmax1 = nullptr;
    MMPipeline* p_argmax2 = nullptr;
    MMPipeline* p_argmax_prob1 = nullptr;
    MMPipeline* p_argmax_prob2 = nullptr;
    MMPipeline* p_cand_filter_r2 = nullptr;

    // Runtime & KV Arenas
    ergo::MetalArena* rt_arena = nullptr;
    ergo::MetalArena* kv_arena = nullptr;

    std::vector<ergo::Slice> kv_caches;     // [78] target + optional [78] = MTP on Rank 0
    std::vector<ergo::Slice> idx_k_caches;  // [21] target + optional [21] = MTP on Rank 0
    uint32_t kv_slot_stride = 0;            // max_ctx * 576
    uint32_t idx_slot_stride = 0;           // max_ctx * 128

    // Scratch buffers
    ergo::Slice s_inv_freq;
    ergo::Slice s_tok_ids, s_pos_ids, s_slot_ids;
    ergo::Slice s_hidden, s_norm, s_partial;
    ergo::Slice s_x_proj, s_idx_x, s_mtp_x_proj;
    ergo::Slice s_qr, s_q_full, s_q_lat, s_o_lat, s_attn_out, s_k_full, s_v_full, s_sparse_mask;
    ergo::Slice s_xq, s_xs, s_xsum_hi, s_xsum_lo;
    ergo::Slice s_idx_q, s_idx_scores, s_idx_sel;
    ergo::Slice s_sdpa_part_o, s_sdpa_part_m, s_sdpa_part_l;
    ergo::Slice s_dense_gu, s_dense_act;
    ergo::Slice s_router_logits, s_route_idx, s_route_w;
    ergo::Slice s_sh_gu, s_sh_act, s_sh_out;
    ergo::Slice s_u_exp, s_u_cnt, s_u_rows, s_u_slots, s_u_scores, s_u_num, s_ind_up, s_ind_dn;
    ergo::Slice s_moe_act, s_moe_yslot;
    ergo::Slice s_pf_sorted_tok, s_pf_inv_pos, s_pf_tile_exp, s_pf_tile_m0, s_pf_tile_mc, s_pf_x, s_pf_act, s_pf_y;
    ergo::Slice s_logits, s_blk_val, s_blk_idx, s_blk_sum, s_am_out, s_am_prob;
    ergo::Slice s_cand_max, s_cand_cnt, s_cand_ids, s_cand_vals;

    // Rank-0 MTP scratch buffers
    ergo::Slice s_mtp_h_in, s_mtp_2h, s_mtp_h, s_mtp_norm_out;
    ergo::Slice s_mtp_toks, s_mtp_pos, s_mtp_slots;
    ergo::Slice s_mtp_draft_toks, s_mtp_draft_probs, s_mtp_ver_toks, s_mtp_ver_pos, s_mtp_ver_slots;
    ergo::Slice s_mtp_last_h;  // [max_slots, H] BF16
    ergo::Slice s_mtp_pend_h;  // [max_slots, 16, H] BF16

    // Host staging for sampling & RDMA logit gather
    std::vector<float> h_logits_r1;

    ~Glm53Engine() { shutdown(); }

    void shutdown() {
        if (rank == 0 && rdma && !shutdown_sent) {
            CtrlMsg msg{};
            msg.cmd = CMD_SHUTDOWN;
            rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
            shutdown_sent = true;
        }
        if (ctx) {
            for (int i = 0; i < 2; ++i) {
                if (rdma_send_mm[i]) { mm_buf_free(ctx, rdma_send_mm[i]); rdma_send_mm[i] = nullptr; rdma_send_gpu[i] = 0; }
                if (rdma_recv_mm[i]) { mm_buf_free(ctx, rdma_recv_mm[i]); rdma_recv_mm[i] = nullptr; rdma_recv_gpu[i] = 0; }
            }
            delete rt_arena; rt_arena = nullptr;
            delete kv_arena; kv_arena = nullptr;
            delete weights.weight_arena; weights.weight_arena = nullptr;
            delete weights.mtp_arena; weights.mtp_arena = nullptr;
            delete weights.shared_arena; weights.shared_arena = nullptr;
            for (int i = 0; i < 2; ++i) {
                if (at_ring[i])  { mm_argtable_destroy(at_ring[i]);  at_ring[i] = nullptr; }
                if (at2_ring[i]) { mm_argtable_destroy(at2_ring[i]); at2_ring[i] = nullptr; }
            }
            mm_residency_release(ctx);
            mm_destroy(ctx);
            ctx = nullptr;
        }
        if (rdma && owns_rdma) {
            rdma_destroy(rdma);
            rdma = nullptr;
        }
    }

    bool init(const std::string& model_dir, const std::string& metallib_path,
              const std::string& mtp_dir, const EngineConfig& cfg_in,
              int rank_in, int world_size_in,
              const std::string& peer_ip, uint16_t rdma_port,
              const std::string& dev0, const std::string& dev1,
              const std::string& dev2, const std::string& dev3) {
        mm_set_qos_interactive();
        ecfg = cfg_in;
        rank = rank_in;
        world_size = world_size_in;
        if (const char* ep = getenv("GLM53_PIPE_CB")) ecfg.use_pipe_cb = (atoi(ep) != 0);
        if (const char* es = getenv("GLM53_RDMA_STREAM")) ecfg.use_rdma_stream = (atoi(es) != 0);
        if (const char* ec = getenv("GLM53_CPU_NORM")) ecfg.use_cpu_norm = (atoi(ec) != 0);
        if (const char* ek = getenv("GLM53_MTP_K")) ecfg.mtp_k = (uint32_t)std::max(0, std::min(6, atoi(ek)));
        if (const char* e4 = getenv("GLM53_C4_MTP_K")) ecfg.c4_mtp_k = (uint32_t)std::max(0, std::min(4, atoi(e4)));
        if (const char* ka = getenv("GLM53_R1_KEEPALIVE")) ecfg.r1_keepalive = (uint32_t)std::max(0, std::min(78, atoi(ka)));
        if (const char* i8 = getenv("GLM53_INT8_NAX")) ecfg.use_int8_nax = (atoi(i8) != 0);
        if (const char* im = getenv("GLM53_INT8_MOE")) ecfg.use_int8_moe = (atoi(im) != 0);
        if (const char* na = getenv("GLM53_R2_NONABS")) ecfg.use_nonabs = (atoi(na) != 0);
        if (const char* gf = getenv("GLM53_GPU_RDMA_FUSE")) ecfg.use_gpu_rdma_fuse = (atoi(gf) != 0);

        // 1. Initialize 4-rail TB5 RDMA transport FIRST (binds Rank 0 TCP listener immediately!)
        if (world_size == 2) {
            rdma = rdma_init_rails(rank, world_size, peer_ip.c_str(), rdma_port,
                                   dev0.empty() ? nullptr : dev0.c_str(),
                                   dev1.empty() ? nullptr : dev1.c_str(),
                                   dev2.empty() ? nullptr : dev2.c_str(),
                                   dev3.empty() ? nullptr : dev3.c_str());
            if (!rdma) {
                fprintf(stderr, "[glm53-8bit r%d] FATAL: rdma_init_rails failed\n", rank);
                return false;
            }
            owns_rdma = true;
        }

        // 2. Initialize Metal 4.1 context & pipelines
        ctx = mm_init(metallib_path.c_str());
        if (!ctx) return false;
        MMDeviceInfo di{};
        mm_get_device_info(ctx, &di);
        fprintf(stderr, "[glm53-8bit r%d] Device: %s (%.1f GiB RAM, Metal4=%u, RDMA_rails=%d)\n",
                rank, di.device_name, (double)di.memory_size / (1024.0*1024.0*1024.0),
                di.supports_metal4, rdma ? rdma_num_rails(rdma) : 0);

        for (int i = 0; i < 2; ++i) {
            at_ring[i]  = mm_argtable_create(ctx, 16);
            at2_ring[i] = mm_argtable_create(ctx, 16);
        }
        at = at_ring[0];
        at2 = at2_ring[0];

        auto mk = [&](const char* nm) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx, nm);
            if (!p) { fprintf(stderr, "[glm53-8bit r%d] FATAL: missing pipeline '%s'\n", rank, nm); }
            return p;
        };
        p_first_touch       = mk("first_touch_stripe");
        p_rms               = mk("rms_norm_bf16");
        p_add_rms           = mk("add_rms_norm_bf16");
        p_add2_rms          = mk("add2_rms_norm_bf16");
        p_vec_add           = mk("vec_add_bf16");
        p_swiglu_fused      = mk("swiglu_fused_bf16");
        p_embed8            = mk("embed_gather_mlx8");
        p_mtp_prep8         = mk("mtp_norm_concat_mlx8");
        p_mtp_chain_prep    = mk("mtp_chain_prep");
        p_mtp_chain_prep_prob = mk("mtp_chain_prep_prob");
        p_mtp_verify_prep   = mk("mtp_verify_prep");
        p_gather_rows       = mk("gather_rows_bf16");
        p_bf16_mb           = mk("bf16_linear_mb");
        p_bf16_nax          = mk("bf16_linear_nax");

        p_gemv8_b1          = mk("gemv_mlx8_b1_g64");
        p_gemv8_b1_4r       = mk("gemv_mlx8_b1_4r");
        p_gemv8_mb          = mk("gemv_mlx8_mb");
        p_gemv8_mb2         = mk("gemv_mlx8_mb_2r");
        p_gemv8_mb2_hi      = mk("gemv_mlx8_mb_2r_hi");
        p_gemm8_m32         = mk("gemm_mlx8_nax_m32");
        p_gemm8_m64         = mk("gemm_mlx8_nax_m64");
        p_gemm8_m128        = mk("gemm_mlx8_nax_m128");
        p_quant_int8_g64    = mk("quantize_bf16_to_int8_g64");
        p_gemm8_int8_64     = mk("gemm_mlx8_int8_nax_64x64");
        p_gemm8_int8_128    = mk("gemm_mlx8_int8_nax_128x64");
        p_gemm8_seg128      = mk("gemm_mlx8_nax_seg128");

        p_gemv4_b1          = mk("gemv_mlx4_b1_g64");
        p_gemv4_mb          = mk("gemv_mlx4_mb");
        p_gemv4_mb2         = mk("gemv_mlx4_mb_2r");
        p_gemv4_mb2_hi      = mk("gemv_mlx4_mb_2r_hi");
        p_gemm4_m32         = mk("gemm_mlx4_nax_m32");
        p_gemm4_m64         = mk("gemm_mlx4_nax_m64");

        p_mla_prep_sep      = mk("mla_prep_kv_idx_write_sep");
        p_mla_prep_q4       = mk("mla_prep_kv_idx_write");
        p_mla_absorb8_dec   = mk("mla_absorb_q_rope_dec_mlx8");
        p_mla_absorb8_dec_hi= mk("mla_absorb_q_rope_dec_hi_mlx8");
        p_mla_absorb8_nax   = mk("mla_absorb_q_rope_nax_mlx8");
        p_mla_absorb8_seg128= mk("mla_absorb_q_rope_seg128_mlx8");
        p_mla_unembed8_dec  = mk("mla_unembed_out_dec_mlx8");
        p_mla_unembed8_dec_hi = mk("mla_unembed_out_dec_hi_mlx8");
        p_mla_unembed8_nax  = mk("mla_unembed_out_nax_mlx8");
        p_mla_unembed8_seg128 = mk("mla_unembed_out_seg128_mlx8");

        p_mla_absorb4_dec   = mk("mla_absorb_q_rope_dec_mlx4");
        p_mla_absorb4_dec_hi= mk("mla_absorb_q_rope_dec_hi_mlx4");
        p_mla_absorb4_nax   = mk("mla_absorb_q_rope_nax_mlx4");
        p_mla_unembed4_dec  = mk("mla_unembed_out_dec_mlx4");
        p_mla_unembed4_dec_hi = mk("mla_unembed_out_dec_hi_mlx4");
        p_mla_unembed4_nax  = mk("mla_unembed_out_nax_mlx4");

        p_mla_idx_qrope     = mk("mla_index_q_rope");
        p_mla_idx_score     = mk("mla_index_score_nax");
        p_mla_idx_score_4r  = mk("mla_index_score_nax_4r");
        p_mla_idx_topk      = mk("mla_index_topk");
        p_mla_idx_topk_r8   = mk("mla_index_topk_r8");
        p_mla_sdpa_split    = mk("mla_latent_sdpa_split");
        p_mla_sdpa_direct   = mk("mla_latent_sdpa_direct");
        p_mla_sdpa_comb     = mk("mla_latent_sdpa_combine");
        p_mla_sdpa_mpp_32h  = mk("mla_sdpa_mpp_pf_32h");
        p_mla_sdpa_bf_32h   = mk("mla_sdpa_mpp_pf_bf_32h");
        p_mla_sdpa_mpp_64h  = mk("mla_sdpa_mpp_pf");
        p_mla_q_rope_ip_32h = mk("mla_q_rope_inplace_32h");
        p_mla_kv_proj_k_8   = mk("mla_kv_proj_k_seg128_mlx8");
        p_mla_kv_proj_v_8   = mk("mla_kv_proj_v_seg128_mlx8");
        p_mla_build_mask    = mk("mla_build_sparse_mask");
        p_mla_sdpa_256_32h  = mk("mla_sdpa_dense_nax_256_32h");

        p_router_mb         = mk("moe_router_bf16_mb");
        p_router_splitk     = mk("moe_router_bf16_splitk");
        p_router_nax        = mk("moe_router_bf16_nax");
        p_route_sel         = mk("moe_route_select_noaux");
        p_route_dedup       = mk("moe_route_select_and_dedup");
        p_moe_dedup         = mk("moe_dedup_experts");
        p_moe8_up_b1        = mk("moe_up_swiglu_b1_mlx8");
        p_moe8_dn_b1        = mk("moe_dn_b1_mlx8");
        p_moe8_dn_b1_fused  = mk("moe_dn_b1_fused_partial_mlx8");
        p_moe8_up_dedup     = mk("moe_up_swiglu_mlx8_dedup");
        p_moe8_up_dedup_hi  = mk("moe_up_swiglu_mlx8_dedup_hi");
        p_moe8_dn_dedup     = mk("moe_dn_mlx8_dedup");
        p_moe_comb_partial  = mk("moe_combine_partial_bf16");

        p_moe4_up_b1        = mk("moe_up_swiglu_b1_mlx4");
        p_moe4_dn_b1        = mk("moe_dn_b1_mlx4");
        p_moe4_up_dedup     = mk("moe_up_swiglu_mlx4_dedup");
        p_moe4_up_dedup_hi  = mk("moe_up_swiglu_mlx4_dedup_hi");
        p_moe4_dn_dedup     = mk("moe_dn_mlx4_dedup");
        p_moe_comb_norm     = mk("moe_combine_add_norm_bf16");

        p_moe_pf_sort       = mk("moe_pf_sort");
        p_moe_pf_sort_128   = mk("moe_pf_sort_128");
        p_moe_pf_gather     = mk("moe_pf_gather_x");
        p_moe8_pf_up_bn32   = mk("moe_pf_up_nax_bn32_mlx8");
        p_moe8_pf_up_seg128 = mk("moe_pf_up_seg128_mlx8");
        p_moe8_pf_up_int8   = mk("moe_pf_up_int8_nax_mlx8");
        p_moe8_pf_dn        = mk("moe_pf_dn_nax_mlx8");
        p_moe8_pf_dn_seg128 = mk("moe_pf_dn_seg128_mlx8");
        p_moe8_pf_dn_int8   = mk("moe_pf_dn_int8_nax_mlx8");
        p_moe_pf_comb_partial = mk("moe_pf_combine_partial");

        p_argmax1           = mk("argmax_f32_stage1");
        p_argmax2           = mk("argmax_f32_stage2");
        p_argmax_prob1      = mk("argmax_prob_f32_stage1");
        p_argmax_prob2      = mk("argmax_prob_f32_stage2");
        p_cand_filter_r2    = mk("topk_cands_stage2_filter");

        // 3. Load TP=2 8-bit weights + optional Zero-Disk RDMA-streamed Rank-0 4-bit MTP
        if (!weights.load(ctx, p_first_touch, model_dir, mtp_dir, rank, world_size, rdma)) {
            return false;
        }

        // 4. Allocate Runtime & KV Buffers (shared residency across all banks!)
        alloc_runtime_buffers();
        if (rdma) {
            for (int i = 0; i < 2; ++i) {
                size_t sz = (i == 0) ? rdma_slot_bytes(rdma) : rdma_stream_max_bytes(rdma);
                rdma_send_mm[i] = mm_buf_wrap_nocopy(ctx, rdma_send_buf_slot(rdma, i), sz);
                rdma_recv_mm[i] = mm_buf_wrap_nocopy(ctx, rdma_recv_buf_slot(rdma, i), sz);
                rdma_send_gpu[i] = rdma_send_mm[i] ? mm_buf_gpu_addr(rdma_send_mm[i]) : 0;
                rdma_recv_gpu[i] = rdma_recv_mm[i] ? mm_buf_gpu_addr(rdma_recv_mm[i]) : 0;
            }
        }
        mm_residency_commit(ctx);
        if (rdma) rdma_barrier(rdma);

        streams.resize(ecfg.max_slots);
        h_logits_r1.resize((size_t)32u * weights.cfg.vocab_local);
        fprintf(stderr, "[glm53-8bit r%d] Engine READY (max_ctx=%u, slots=%u, mtp=%s K=%u, pipe_cb=%d, rdma_stream=%d, cpu_norm=%d, r1_keepalive=%u)\n",
                rank, ecfg.max_ctx, ecfg.max_slots, weights.has_mtp ? "ON" : "OFF", ecfg.mtp_k,
                (int)ecfg.use_pipe_cb, (int)ecfg.use_rdma_stream, (int)ecfg.use_cpu_norm, ecfg.r1_keepalive);
        return true;
    }

    // ========================================================================
    // Rank 1 Dedicated Worker Loop (0% idle CPU via TCP side-channel!)
    // ========================================================================
    void run_worker_loop() {
        if (rank != 1 || !rdma) return;
        fprintf(stderr, "[glm53-8bit r1] Entering worker loop (0%% idle CPU)...\n");
        std::vector<int32_t> big_toks;
        while (true) {
            CtrlMsg msg{};
            if (rdma_ctrl_broadcast(rdma, &msg, sizeof(msg)) != 0) break;
            if (msg.cmd == CMD_SHUTDOWN) break;
            if (msg.cmd == CMD_RESET_SLOT) {
                if (msg.slot < streams.size()) reset_slot_local((int)msg.slot);
            } else if (msg.cmd == CMD_PREFIX_SAVE) {
                if (ecfg.enable_prefix_cache) {
                    std::vector<int32_t> ptoks(msg.aux0);
                    if (msg.aux0 > 0) rdma_ctrl_broadcast(rdma, ptoks.data(), ptoks.size() * sizeof(int32_t));
                    save_prefix_local((int)msg.slot, ptoks.data(), msg.aux0);
                }
            } else if (msg.cmd == CMD_PREFIX_RESTORE) {
                if (ecfg.enable_prefix_cache) {
                    std::vector<int32_t> ptoks(msg.aux0);
                    if (msg.aux0 > 0) rdma_ctrl_broadcast(rdma, ptoks.data(), ptoks.size() * sizeof(int32_t));
                    uint32_t mlen = 0;
                    const PrefixEntry* pe = prefix_cache.match(ptoks.data(), ptoks.size(), mlen);
                    if (pe && mlen > 0) restore_prefix_local((int)msg.slot, *pe);
                }
            } else if (msg.cmd == CMD_WARM_GPU) {
                // Move 37 Bank-0 Resident Rank-1 Zero-Gap GPU Keepalive + Layer-0 SLC Pre-Warm!
                // Sweeps ONLY Bank-0 layers (2->1->0) so 100% of weights stay resident (0 residency faults!)
                // and Layer 0's o_proj + x_proj finish HOT in M5 Ultra SLC right before Layer 0 verify!
                uint32_t n_sweeps = std::min<uint32_t>(msg.aux0, 64u);
                if (n_sweeps > 0u) {
                    mm_cmd_set_bank(ctx, weights.layers[0].bank);
                    mm_cmd_begin(ctx);
                    mm_enc_begin(ctx);
                    at = at_ring[0]; at2 = at2_ring[0];
                    uint32_t bank0_layers = 1u;
                    while (bank0_layers < 3u && bank0_layers < weights.layers.size() &&
                           weights.layers[bank0_layers].bank == weights.layers[0].bank) {
                        ++bank0_layers;
                    }
                    for (uint32_t sw = 0u; sw < n_sweeps; ++sw) {
                        for (int l = (int)bank0_layers - 1; l >= 0; --l) {
                            enc_mlx8_linear(s_attn_out.gpu_addr, weights.layers[l].o_proj, 0, s_partial.gpu_addr, 4u, 1u, at, false);
                            enc_mlx8_linear(s_norm.gpu_addr, weights.layers[l].x_proj, 0, s_x_proj.gpu_addr, 4u, 1u, at2, false);
                        }
                    }
                    mm_enc_end(ctx);
                    mm_cmd_submit_pipelined(ctx, 0, 0);
                }
            } else if (msg.cmd == CMD_PREFILL) {
                uint32_t B = msg.B;
                big_toks.resize(B);
                if (B <= 32u) std::memcpy(big_toks.data(), msg.toks, B * sizeof(int32_t));
                else rdma_ctrl_broadcast(rdma, big_toks.data(), (size_t)B * sizeof(int32_t));
                run_prefill_chunk_local((int)msg.slot, big_toks.data(), B, msg.aux0, (msg.flags & 1u) != 0u, (msg.flags & 2u) != 0u, false, msg.cand_temp);
            } else if (msg.cmd == CMD_VERIFY) {
                uint32_t B = msg.B;
                std::memcpy(s_tok_ids.cpu_ptr, msg.toks, B * sizeof(int32_t));
                std::memcpy(s_pos_ids.cpu_ptr, msg.pos, B * sizeof(uint32_t));
                std::memcpy(s_slot_ids.cpu_ptr, msg.slots, B * sizeof(uint32_t));
                uint32_t max_vis = 0;
                for (uint32_t i = 0; i < B; ++i) max_vis = std::max(max_vis, msg.pos[i] + 1u);
                bool all_l = (msg.flags & 1u) != 0u;
                bool gather_l = (msg.flags & 2u) != 0u;
                run_target_forward(B, max_vis, all_l, gather_l, false, msg.cand_temp);
            }
        }
        fprintf(stderr, "[glm53-8bit r1] Worker loop exited cleanly. (prof: attn_g=%.1f attn_r=%.1f moe_g=%.1f moe_r=%.1f lmh=%.1f)\n",
                prof_attn_gpu, prof_attn_rdma, prof_moe_gpu, prof_moe_rdma, prof_lmh);
    }

    // ========================================================================
    // Public Rank 0 API (used by C API / FastAPI server & test_main)
    // ========================================================================
    void reset_slot(int slot) {
        if (rank == 0 && rdma) {
            CtrlMsg msg{};
            msg.cmd = CMD_RESET_SLOT;
            msg.slot = (uint32_t)slot;
            rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
        }
        reset_slot_local(slot);
    }

    int32_t prefill(int slot, const int32_t* tokens, uint32_t n_tok,
                    const SampleParams& sp, uint32_t* out_cached_toks = nullptr, double* out_ms = nullptr) {
        auto t0 = std::chrono::steady_clock::now();
        // Flush any deferred last-chunk MTP prime on other slots before touching shared s_norm!
        for (size_t s_i = 0; s_i < streams.size(); ++s_i) {
            if ((int)s_i != slot && streams[s_i].pending_mtp_B > 0u) flush_pending_prefix_save((int)s_i);
        }
        reset_slot(slot);
        auto& st = streams[slot];
        st.active = true;
        st.sp = sp;
        st.rng = SplitMix64(sp.seed ? sp.seed : (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count());
        st.tokens.assign(tokens, tokens + n_tok);

        uint32_t matched = 0;
        if (ecfg.enable_prefix_cache && n_tok >= 2u) {
            const PrefixEntry* pe = prefix_cache.match(tokens, n_tok, matched);
            if (pe && matched > 0) {
                if (rank == 0 && rdma) {
                    CtrlMsg msg{};
                    msg.cmd = CMD_PREFIX_RESTORE;
                    msg.slot = (uint32_t)slot;
                    msg.aux0 = n_tok;
                    rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
                    rdma_ctrl_broadcast(rdma, const_cast<int32_t*>(tokens), (size_t)n_tok * sizeof(int32_t));
                }
                restore_prefix_local(slot, *pe);
                st.pos = matched;
                st.mtp_pos = pe->n_mtp;
                if (weights.has_mtp && !pe->last_h.empty()) {
                    std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * weights.cfg.hidden_size * 2u,
                                pe->last_h.data(), weights.cfg.hidden_size * 2u);
                    st.has_last_h = true;
                }
                stats.prefix_hits++;
                stats.prefix_saved_toks += matched;
            }
        }
        if (out_cached_toks) *out_cached_toks = matched;

        // Balanced chunked prefill for remaining tokens [matched .. n_tok - 1]
        uint32_t start = matched;
        const uint32_t max_ch = getenv("GLM53_PF_CHUNK") ? (uint32_t)std::max(1, std::min<int>((int)ecfg.max_batch, atoi(getenv("GLM53_PF_CHUNK")))) : ecfg.max_batch;
        const uint32_t rem_tot = (n_tok > matched) ? (n_tok - matched) : 0u;
        const uint32_t n_chunks = (rem_tot + max_ch - 1u) / max_ch;
        const uint32_t chunk_sz = (n_chunks > 1u) ? ((rem_tot + n_chunks - 1u) / n_chunks) : max_ch;
        bool need_full = (sp.temperature > 1e-5f);
        const uint32_t H = weights.cfg.hidden_size;
        std::vector<uint8_t> prev_h;
        bool have_prev_h = false;
        if (weights.has_mtp && matched > 0 && st.has_last_h) {
            prev_h.resize((size_t)H * 2u);
            std::memcpy(prev_h.data(), (uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * H * 2u, (size_t)H * 2u);
            have_prev_h = true;
        }
        while (start < n_tok) {
            uint32_t rem = n_tok - start;
            uint32_t B = std::min(chunk_sz, rem);
            bool is_last = (start + B == n_tok);
            if (rank == 0 && rdma) {
                CtrlMsg msg{};
                msg.cmd = CMD_PREFILL;
                msg.slot = (uint32_t)slot;
                msg.B = B;
                msg.aux0 = start;
                msg.flags = (is_last ? 1u : 0u) | ((is_last && need_full) ? 2u : 0u);
                msg.cand_temp = (is_last && need_full) ? sp.temperature : 0.0f;
                if (B <= 32u) std::memcpy(msg.toks, tokens + start, B * sizeof(int32_t));
                rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
                if (B > 32u) rdma_ctrl_broadcast(rdma, const_cast<int32_t*>(tokens + start), (size_t)B * sizeof(int32_t));
            }
            bool prime_mtp = (rank == 0 && weights.has_mtp && (ecfg.mtp_k > 0 || ecfg.c4_mtp_k > 0));
            run_prefill_chunk_local(slot, tokens + start, B, start, is_last, is_last && need_full, prime_mtp, (is_last && need_full) ? sp.temperature : 0.0f);

            if (prime_mtp) {
                if (is_last) {
                    // Move 37 #2: Emit-Before-Prime! Copy only 12 KiB last_h now, defer 54 MiB copy + MTP KV prime
                    // until AFTER first_tok is streamed to client (in flush_pending_prefix_save)!
                    std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * H * 2u,
                                (uint8_t*)s_norm.cpu_ptr + (size_t)(B - 1u) * H * 2u, (size_t)H * 2u);
                    st.has_last_h = true;
                    st.mtp_pend_n = 0;
                    st.pending_mtp_B = B;
                    st.pending_mtp_start = start;
                    st.pending_mtp_have_prev = have_prev_h;
                    st.pending_mtp_prev_h = std::move(prev_h);
                } else {
                    std::vector<uint8_t> this_last_h((size_t)H * 2u);
                    std::memcpy(this_last_h.data(), (uint8_t*)s_norm.cpu_ptr + (size_t)(B - 1u) * H * 2u, (size_t)H * 2u);
                    uint32_t m_cnt = 0;
                    std::vector<int32_t> m_toks;
                    std::vector<uint32_t> m_pos;
                    m_toks.reserve(B); m_pos.reserve(B);
                    uint8_t* h_stage = (uint8_t*)s_pf_x.cpu_ptr;
                    if (have_prev_h) {
                        std::memcpy(h_stage, prev_h.data(), (size_t)H * 2u);
                        m_toks.push_back(tokens[start]);
                        m_pos.push_back(start - 1u);
                        m_cnt = 1u;
                    }
                    if (B > 1u) {
                        std::memcpy(h_stage + (size_t)m_cnt * H * 2u, s_norm.cpu_ptr, (size_t)(B - 1u) * H * 2u);
                        for (uint32_t i = 0; i < B - 1u; ++i) {
                            m_toks.push_back(tokens[start + 1u + i]);
                            m_pos.push_back(start + i);
                        }
                        m_cnt += (B - 1u);
                    }
                    if (m_cnt > 0) {
                        run_mtp_kv_prime_rank0(slot, m_cnt, m_toks.data(), m_pos.data(), s_pf_x.gpu_addr);
                        st.mtp_pos = m_pos.back() + 1u;
                    }
                    std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * H * 2u, this_last_h.data(), (size_t)H * 2u);
                    prev_h.swap(this_last_h);
                    have_prev_h = true;
                    st.has_last_h = true;
                    st.mtp_pend_n = 0;
                }
            }
            start += B;
        }

        int32_t first_tok = pick_token_from_last_forward(0, sp, st.rng, need_full);
        st.pos = n_tok;
        st.last_tok = first_tok;
        st.tokens.push_back(first_tok);
        if (weights.has_mtp && !st.has_last_h) {
            std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * H * 2u, (uint8_t*)s_norm.cpu_ptr, (size_t)H * 2u);
            st.has_last_h = true;
            st.mtp_pos = (n_tok > 0) ? (n_tok - 1u) : 0u;
            st.mtp_pend_n = 0;
        }
        // Emit-before-save: defer prefix snapshot until after first token is streamed to client!
        if (ecfg.enable_prefix_cache && n_tok >= 64u) {
            st.pending_prefix_save_len = n_tok;
        }
        if (out_ms) *out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats.total_tokens += 1;
        return first_tok;
    }

    void flush_pending_prefix_save(int slot) {
        auto& st = streams[slot];
        // Move 37 #2: Complete deferred last-chunk MTP KV priming AFTER first token was emitted to client!
        if (st.pending_mtp_B > 0u && rank == 0 && weights.has_mtp) {
            uint32_t B = st.pending_mtp_B;
            uint32_t start = st.pending_mtp_start;
            bool have_prev = st.pending_mtp_have_prev;
            st.pending_mtp_B = 0u;
            st.pending_mtp_have_prev = false;
            const uint32_t H = weights.cfg.hidden_size;
            uint32_t m_cnt = 0;
            std::vector<int32_t> m_toks;
            std::vector<uint32_t> m_pos;
            m_toks.reserve(B); m_pos.reserve(B);
            uint8_t* h_stage = (uint8_t*)s_pf_x.cpu_ptr;
            if (have_prev && st.pending_mtp_prev_h.size() == (size_t)H * 2u && start < st.tokens.size()) {
                std::memcpy(h_stage, st.pending_mtp_prev_h.data(), (size_t)H * 2u);
                m_toks.push_back(st.tokens[start]);
                m_pos.push_back(start - 1u);
                m_cnt = 1u;
            }
            if (B > 1u && start + B <= st.tokens.size()) {
                std::memcpy(h_stage + (size_t)m_cnt * H * 2u, s_norm.cpu_ptr, (size_t)(B - 1u) * H * 2u);
                for (uint32_t i = 0; i < B - 1u; ++i) {
                    m_toks.push_back(st.tokens[start + 1u + i]);
                    m_pos.push_back(start + i);
                }
                m_cnt += (B - 1u);
            }
            st.pending_mtp_prev_h.clear();
            if (m_cnt > 0u) {
                run_mtp_kv_prime_rank0(slot, m_cnt, m_toks.data(), m_pos.data(), s_pf_x.gpu_addr);
                st.mtp_pos = m_pos.back() + 1u;
            }
        }
        if (!ecfg.enable_prefix_cache || st.pending_prefix_save_len == 0) return;
        uint32_t N = st.pending_prefix_save_len;
        st.pending_prefix_save_len = 0;
        // Save exact N-1 checkpoint AND 64-aligned (N-96) checkpoint (catches shared system prompt + new user Q!)
        std::vector<uint32_t> pts;
        if (N >= 160u) {
            uint32_t align_pt = (N - 96u) & ~63u;
            if (align_pt >= 64u && align_pt < N - 1u) pts.push_back(align_pt);
        }
        pts.push_back(N - 1u);
        for (uint32_t n_save : pts) {
            if (rank == 0 && rdma) {
                CtrlMsg msg{};
                msg.cmd = CMD_PREFIX_SAVE;
                msg.slot = (uint32_t)slot;
                msg.aux0 = n_save;
                rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
                rdma_ctrl_broadcast(rdma, st.tokens.data(), (size_t)n_save * sizeof(int32_t));
            }
            save_prefix_local(slot, st.tokens.data(), n_save);
        }
    }

    // Single-stream decode step (returns 1..K+1 emitted tokens; uses Zero-RDMA Rank-0 4-bit MTP if enabled!)
    int step_single(int slot, int32_t* out_toks, int max_out) {
        flush_pending_prefix_save(slot);
        auto& st = streams[slot];
        if (!st.active || st.pos + 8u >= ecfg.max_ctx) return 0;

        bool stochastic = (st.sp.temperature > 1e-5f);
        uint32_t K = (weights.has_mtp && ecfg.mtp_k > 0 && max_out > 1 && st.has_last_h)
                     ? std::min<uint32_t>(ecfg.mtp_k, (uint32_t)max_out - 1u) : 0u;

        // Pure AR fast path (K == 0)
        if (K == 0u) {
            int32_t tok = st.last_tok;
            uint32_t pos = st.pos;
            broadcast_and_verify(1u, &tok, &pos, (uint32_t*)&slot, true, stochastic, stochastic ? st.sp.temperature : 0.0f);
            int32_t nxt = pick_token_from_last_forward(0, st.sp, st.rng, stochastic);
            st.pos += 1u;
            st.last_tok = nxt;
            st.tokens.push_back(nxt);
            out_toks[0] = nxt;
            stats.total_steps += 1;
            stats.total_tokens += 1;
            return 1;
        }

        // Move 37: Fire K-scaled non-blocking Rank-1 GPU Keepalive + Layer-0 SLC pre-warm IN PARALLEL with Rank-0 4-bit MTP!
        send_warm_gpu((ecfg.r1_keepalive > 0u) ? std::min<uint32_t>(78u, (ecfg.r1_keepalive * K + 1u) >> 1) : 0u);

        // Move 37: ZERO-RDMA Rank-0 Single-CB 4-bit MTP Drafting (K tokens) + Unbiased Bayes-Optimal K* Pruner (T=0 & T>0!)
        auto tm0 = std::chrono::steady_clock::now();
        int32_t draft_toks[8] = {};
        float draft_probs[8] = {};
        run_mtp_draft_rank0(slot, K, draft_toks, draft_probs);
        double mtp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
        prof_mtp += mtp_ms;
        t_mtp_ema = 0.90f * t_mtp_ema + 0.10f * (float)mtp_ms;

        // Unbiased Martingale / Wald's-identity Bayes-Optimal Verify Depth Pruner (smooth 2-param affine model, T=0 & T>0!)
        static const bool enable_bayes = !(getenv("GLM53_BAYES_PRUNE") && atoi(getenv("GLM53_BAYES_PRUNE")) == 0);
        uint32_t K_ver = K;
        if (enable_bayes && K > 1u) {
            float best_rate = 1.0f / (pred_c1_verify_ms(1u) + t_mtp_ema);
            uint32_t best_k = 0u;
            float surv = 1.0f, exp_em = 1.0f;
            float cal_use = st.cal;
            for (uint32_t k = 0; k < K; ++k) {
                float p_acc = std::min(0.985f, std::max(0.05f, draft_probs[k] * cal_use));
                surv *= p_acc;
                exp_em += surv;
                float tv = pred_c1_verify_ms(k + 2u);
                float rate = exp_em / (tv + t_mtp_ema);
                if (rate > best_rate) { best_rate = rate; best_k = k + 1u; }
            }
            K_ver = best_k;
        }

        uint32_t B_ver = K_ver + 1u;
        int32_t v_toks[16];
        uint32_t v_pos[16], v_slots[16];
        v_toks[0] = st.last_tok;
        v_pos[0] = st.pos;
        v_slots[0] = (uint32_t)slot;
        for (uint32_t k = 0; k < K_ver; ++k) {
            v_toks[1u + k] = draft_toks[k];
            v_pos[1u + k] = st.pos + 1u + k;
            v_slots[1u + k] = (uint32_t)slot;
        }

        // Both Macs verify B_ver tokens in parallel (156 zero-barrier ping-pong RDMA AllReduces!)
        auto tv0 = std::chrono::steady_clock::now();
        broadcast_and_verify(B_ver, v_toks, v_pos, v_slots, true, stochastic, stochastic ? st.sp.temperature : 0.0f);
        double ver_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        if (st.pos < 2048u) {
            update_c1_verify_ema(B_ver, ver_ms);
        }

        uint32_t n_acc = 0;
        int32_t bonus = 0;
        if (!stochastic) {
            for (uint32_t k = 0; k < K_ver; ++k) {
                int32_t targ = last_global_argmax[k];
                bool ok = (targ == draft_toks[k]);
                st.acc_num = 0.96f * st.acc_num + (ok ? 1.0f : 0.0f);
                st.conf_den = 0.96f * st.conf_den + std::max(draft_probs[k], 0.05f);
                st.cal = std::min(1.65f, std::max(0.35f, st.acc_num / std::max(st.conf_den, 0.1f)));
                if (ok) {
                    out_toks[n_acc++] = targ;
                } else {
                    bonus = targ;
                    break;
                }
            }
            if (n_acc == K_ver) bonus = last_global_argmax[K_ver];
            out_toks[n_acc] = bonus;
        } else {
            // 100% Mathematically Exact Leviathan-Chen lossless rejection sampling for deterministic argmax drafter (q(d)=1):
            //   Accept d with prob p(d); on reject sample from norm(p with p[d]=0). Exact target distribution!
            bool rejected = false;
            for (uint32_t k = 0; k < K_ver; ++k) {
                SparseDist p_dist;
                float p_d = compute_filtered_prob_row(k, st.sp, draft_toks[k], p_dist);
                // Unbiased Martingale calibration update (uses exact p_d vs draft_probs[k] -> zero stopping-time bias!)
                st.acc_num = 0.96f * st.acc_num + p_d;
                st.conf_den = 0.96f * st.conf_den + std::max(draft_probs[k], 0.05f);
                st.cal = std::min(1.5f, std::max(0.25f, st.acc_num / std::max(st.conf_den, 0.1f)));
                if (st.rng.next_f32() <= p_d) {
                    out_toks[n_acc++] = draft_toks[k];
                } else {
                    bonus = sample_residual_without(p_dist, draft_toks[k], st.rng);
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                bonus = pick_token_from_last_forward(K_ver, st.sp, st.rng, true);
            }
            out_toks[n_acc] = bonus;
        }

        uint32_t n_emit = n_acc + 1u;
        // Record accepted (h_norm, tok, pos) pairs for lazy MTP KV sync on next step!
        const uint32_t H = weights.cfg.hidden_size;
        uint8_t* norm_base = (uint8_t*)s_norm.cpu_ptr;
        uint8_t* pend_base = (uint8_t*)s_mtp_pend_h.cpu_ptr + (size_t)slot * 16u * H * 2u;
        st.mtp_pend_n = n_acc; // rows 0..n_acc-1 need KV sync; row n_acc is the new last_h for Draft 0!
        for (uint32_t i = 0; i < n_acc; ++i) {
            std::memcpy(pend_base + (size_t)i * H * 2u, norm_base + (size_t)i * H * 2u, H * 2u);
            st.mtp_pend_toks[i] = out_toks[i];
            st.mtp_pend_pos[i] = st.pos + i;
        }
        std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * H * 2u,
                    norm_base + (size_t)n_acc * H * 2u, H * 2u);
        st.has_last_h = true;
        st.pos += n_emit;
        st.last_tok = bonus;
        for (uint32_t i = 0; i < n_emit; ++i) st.tokens.push_back(out_toks[i]);

        stats.total_steps += 1;
        stats.total_tokens += n_emit;
        stats.mtp_drafted += K_ver;
        stats.mtp_accepted += n_acc;
        return (int)n_emit;
    }

    // Batched multi-stream decode (c2..c4, with optional Rank-0 4-bit MTP K=c4_mtp_k!)
    void step_batch(const int* slot_ids, int n_slots, int32_t* out_toks_flat, int* out_counts) {
        if (n_slots <= 0) return;
        if (n_slots == 1) {
            out_counts[0] = step_single(slot_ids[0], out_toks_flat, 8);
            return;
        }
        for (int i = 0; i < n_slots; ++i) flush_pending_prefix_save(slot_ids[i]);

        bool any_stoch = false;
        float max_temp = 0.0f;
        for (int i = 0; i < n_slots; ++i) {
            if (streams[slot_ids[i]].sp.temperature > 1e-5f) {
                any_stoch = true;
                max_temp = std::max(max_temp, streams[slot_ids[i]].sp.temperature);
            }
        }

        // Batched MTP K (enabled for BOTH T=0 greedy AND T>0 exact Leviathan-Chen with 150x less RDMA!)
        uint32_t K = (weights.has_mtp && ecfg.c4_mtp_k > 0) ? ecfg.c4_mtp_k : 0u;
        for (int i = 0; i < n_slots; ++i) {
            if (!streams[slot_ids[i]].has_last_h || streams[slot_ids[i]].pos + K + 4u >= ecfg.max_ctx) K = 0u;
        }
        if (K > 0u) send_warm_gpu(std::min<uint32_t>((ecfg.r1_keepalive * (uint32_t)n_slots * K + 1u) >> 1, 64u));

        int32_t v_toks[32];
        uint32_t v_pos[32], v_slots[32];
        int32_t drafts[8][8] = {};
        float dprobs[8][8] = {};
        uint32_t k_slot[8] = {};
        uint32_t row_off[8] = {};
        uint32_t B_tot = 0;

        for (int i = 0; i < n_slots; ++i) {
            int sl = slot_ids[i];
            auto& st = streams[sl];
            uint32_t ki = K;
            if (K > 0) {
                run_mtp_draft_rank0(sl, K, drafts[i], dprobs[i]);
                uint32_t keep = 0u;
                float surv = 1.0f;
                for (uint32_t k = 0; k < K; ++k) {
                    surv *= std::min(0.985f, std::max(0.05f, dprobs[i][k] * st.cal));
                    if (surv >= 0.35f) keep = k + 1u;
                    else break;
                }
                ki = keep;
            }
            k_slot[i] = ki;
            row_off[i] = B_tot;
            v_toks[B_tot] = st.last_tok;
            v_pos[B_tot] = st.pos;
            v_slots[B_tot] = (uint32_t)sl;
            B_tot++;
            for (uint32_t k = 0; k < ki; ++k) {
                v_toks[B_tot] = drafts[i][k];
                v_pos[B_tot] = st.pos + 1u + k;
                v_slots[B_tot] = (uint32_t)sl;
                B_tot++;
            }
        }

        broadcast_and_verify(B_tot, v_toks, v_pos, v_slots, true, any_stoch, max_temp);

        const uint32_t H = weights.cfg.hidden_size;
        uint8_t* norm_base = (uint8_t*)s_norm.cpu_ptr;
        for (int i = 0; i < n_slots; ++i) {
            int sl = slot_ids[i];
            auto& st = streams[sl];
            uint32_t off = row_off[i];
            uint32_t ki = k_slot[i];
            int32_t* out_s = out_toks_flat + i * 8;
            if (ki == 0) {
                int32_t nxt = pick_token_from_last_forward(off, st.sp, st.rng, any_stoch);
                out_s[0] = nxt;
                out_counts[i] = 1;
                if (weights.has_mtp) {
                    std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)sl * H * 2u,
                                norm_base + (size_t)off * H * 2u, H * 2u);
                    st.has_last_h = true;
                    st.mtp_pend_n = 0;
                }
                st.pos += 1u;
                st.last_tok = nxt;
                st.tokens.push_back(nxt);
                stats.total_tokens += 1;
            } else {
                uint32_t n_acc = 0;
                int32_t bonus = 0;
                if (st.sp.temperature <= 1e-5f) {
                    for (uint32_t k = 0; k < ki; ++k) {
                        int32_t targ = last_global_argmax[off + k];
                        bool ok = (targ == drafts[i][k]);
                        st.acc_num = 0.96f * st.acc_num + (ok ? 1.0f : 0.0f);
                        st.conf_den = 0.96f * st.conf_den + std::max(dprobs[i][k], 0.05f);
                        st.cal = std::min(1.65f, std::max(0.35f, st.acc_num / std::max(st.conf_den, 0.1f)));
                        if (ok) out_s[n_acc++] = targ;
                        else { bonus = targ; break; }
                    }
                    if (n_acc == ki) bonus = last_global_argmax[off + ki];
                } else {
                    bool rejected = false;
                    for (uint32_t k = 0; k < ki; ++k) {
                        SparseDist p_dist;
                        float p_d = compute_filtered_prob_row(off + k, st.sp, drafts[i][k], p_dist);
                        st.acc_num = 0.96f * st.acc_num + p_d;
                        st.conf_den = 0.96f * st.conf_den + std::max(dprobs[i][k], 0.05f);
                        st.cal = std::min(1.5f, std::max(0.25f, st.acc_num / std::max(st.conf_den, 0.1f)));
                        if (st.rng.next_f32() <= p_d) {
                            out_s[n_acc++] = drafts[i][k];
                        } else {
                            bonus = sample_residual_without(p_dist, drafts[i][k], st.rng);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) bonus = pick_token_from_last_forward(off + ki, st.sp, st.rng, true);
                }
                out_s[n_acc] = bonus;
                uint32_t n_emit = n_acc + 1u;
                out_counts[i] = (int)n_emit;

                uint8_t* pend_base = (uint8_t*)s_mtp_pend_h.cpu_ptr + (size_t)sl * 16u * H * 2u;
                st.mtp_pend_n = n_acc;
                for (uint32_t j = 0; j < n_acc; ++j) {
                    std::memcpy(pend_base + (size_t)j * H * 2u, norm_base + (size_t)(off + j) * H * 2u, H * 2u);
                    st.mtp_pend_toks[j] = out_s[j];
                    st.mtp_pend_pos[j] = st.pos + j;
                }
                std::memcpy((uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)sl * H * 2u,
                            norm_base + (size_t)(off + n_acc) * H * 2u, H * 2u);
                st.has_last_h = true;
                st.pos += n_emit;
                st.last_tok = bonus;
                for (uint32_t j = 0; j < n_emit; ++j) st.tokens.push_back(out_s[j]);
                stats.total_tokens += n_emit;
                stats.mtp_drafted += ki;
                stats.mtp_accepted += n_acc;
            }
        }
        stats.total_steps += 1;
    }

private:
    int32_t last_global_argmax[32] = {};

    struct EmbedParams { uint32_t B, H; };
    struct RmsNormParams { uint32_t B, D; float eps; };
    struct ElemParams { uint32_t n; };
    struct SwigluFusedParams { uint32_t B, I; };
    struct MtpPrepParams { uint32_t R, H; float eps; };
    struct MlxParams { uint32_t M, N, K, flags; };
    struct Bf16GemvParams { uint32_t B, N, K; };
    struct MlaPrepParams { uint32_t B, x_stride, kv_stride, idx_stride, has_indexer; float mla_eps; };
    struct MlaHeadProjParams { uint32_t B; };
    struct IdxQRopeParams { uint32_t B; };
    struct IdxScoreParams { uint32_t B, row_off, x_stride, idx_stride, score_stride, iw_offset; float wscale; };
    struct IdxTopkParams { uint32_t B, row_off, score_stride, topk; };
    struct MlaSdpaSplitParams { uint32_t B, kv_stride, topk, n_splits, num_heads; float scale; };
    struct MlaNaxPfParams { uint32_t B, kv_stride, topk; float scale; };
    struct MlaNonAbsParams { uint32_t B, L_kv, kv_stride, slot, topk, mask_words, use_mask; float scale; };
    struct QuantInt8Params { uint32_t M, K, kg, M_pad; };
    struct RouteSelParams { uint32_t B, N_exp, topk; float scale; };
    struct RouteDedupParams { uint32_t R, N_exp, topk, up_tiles, dn_tiles; float scale; };
    struct MoeDedupParams { uint32_t R, topk, up_tiles_per_u, dn_tiles_per_u; };
    struct MoeDecParams { uint32_t R, H, N, topk; };
    struct MoeCombNormParams { uint32_t R, H, has_next_norm; float eps; };
    struct MoePartialCombParams { uint32_t R, H; };
    struct MoePfSortParams { uint32_t R, topk, up_n_tiles, dn_n_tiles; };
    struct GatherXParams { uint32_t H; };
    struct ArgmaxParams { uint32_t B, V, blocks; };
    struct CandExtractParams { uint32_t B, V, chunks, max_cands, id_offset; float delta; };
    struct MtpChainPrepParams { uint32_t draft_idx, next_m_pos, slot, last_row, H, use_draft, draft_lo, draft_hi, vocab_size; };
    struct GatherRowsParams { uint32_t R, H; };

    void alloc_runtime_buffers() {
        const auto& c = weights.cfg;
        uint32_t MB = ecfg.max_batch;
        uint32_t H = c.hidden_size;
        uint32_t NH = c.num_heads; // 32 local
        uint32_t NH_max = weights.has_mtp ? c.num_heads_total : NH; // 64 on Rank 0 if MTP, else 32
        uint32_t V_alloc = (rank == 0) ? c.vocab_size : c.vocab_local;

        kv_slot_stride = ecfg.max_ctx * 576u;
        idx_slot_stride = ecfg.max_ctx * 128u;
        size_t kv_layer_bytes = (size_t)ecfg.max_slots * kv_slot_stride * 2ull;
        size_t idx_layer_bytes = (size_t)ecfg.max_slots * idx_slot_stride * 2ull;

        uint32_t n_kv = c.num_layers + (weights.has_mtp ? 1u : 0u);
        uint32_t n_idx = c.num_full_indexers + (weights.has_mtp ? 1u : 0u);
        kv_arena = new ergo::MetalArena(ctx, 2ull << 30, 0, false, false);
        kv_caches.resize(n_kv);
        for (uint32_t i = 0; i < n_kv; ++i) kv_caches[i] = kv_arena->alloc(kv_layer_bytes);
        idx_k_caches.resize(n_idx);
        for (uint32_t i = 0; i < n_idx; ++i) idx_k_caches[i] = kv_arena->alloc(idx_layer_bytes);
        kv_arena->commit_and_first_touch(p_first_touch);

        rt_arena = new ergo::MetalArena(ctx, 2ull << 30, 0, false, false);
        auto sub_slice = [](const ergo::Slice& base, size_t off, size_t sz) -> ergo::Slice {
            return ergo::Slice{base.buf, base.offset + off, sz, (uint8_t*)base.cpu_ptr + off, base.gpu_addr + off};
        };

        s_inv_freq      = rt_arena->alloc(32u * sizeof(float));
        s_tok_ids       = rt_arena->alloc(MB * sizeof(int32_t));
        s_pos_ids       = rt_arena->alloc(MB * sizeof(uint32_t));
        s_slot_ids      = rt_arena->alloc(MB * sizeof(uint32_t));
        s_hidden        = rt_arena->alloc((size_t)MB * H * 2u);
        s_norm          = rt_arena->alloc((size_t)MB * H * 2u);
        s_partial       = rt_arena->alloc((size_t)MB * H * 2u);
        s_x_proj        = rt_arena->alloc((size_t)MB * 2624u * 2u);
        s_idx_x         = rt_arena->alloc((size_t)MB * 160u * 2u);
        if (weights.has_mtp) s_mtp_x_proj = rt_arena->alloc((size_t)32u * 2784u * 2u);

        s_qr            = rt_arena->alloc((size_t)MB * 2048u * 2u);
        s_idx_q         = rt_arena->alloc((size_t)MB * 32u * 128u * 2u);
        s_idx_scores    = rt_arena->alloc((size_t)512u * ecfg.max_ctx * sizeof(float));
        s_idx_sel       = rt_arena->alloc((size_t)MB * c.idx_topk * sizeof(int32_t));
        s_sparse_mask   = rt_arena->alloc((size_t)MB * 160u * sizeof(uint32_t));

        // Hardware INT8 NAX activation quantization staging (max K = 8192 for o_proj -> ~43 MiB!)
        uint32_t mb_pad = (MB + 15u) & ~15u;
        uint32_t max_k8 = std::max<uint32_t>(H, NH * c.v_head_dim); // 8192
        s_xq            = rt_arena->alloc((size_t)mb_pad * max_k8);
        s_xs            = rt_arena->alloc((size_t)mb_pad * (max_k8 >> 6) * sizeof(float));
        s_xsum_hi       = rt_arena->alloc((size_t)mb_pad * (max_k8 >> 6) * 2u);
        s_xsum_lo       = rt_arena->alloc((size_t)mb_pad * (max_k8 >> 6) * 2u);

        s_sdpa_part_o   = rt_arena->alloc((size_t)32u * 16u * NH_max * 512u * sizeof(float));
        s_sdpa_part_m   = rt_arena->alloc((size_t)32u * 16u * NH_max * sizeof(float));
        s_sdpa_part_l   = rt_arena->alloc((size_t)32u * 16u * NH_max * sizeof(float));

        s_router_logits = rt_arena->alloc((size_t)MB * c.n_routed_experts * sizeof(float));
        s_route_idx     = rt_arena->alloc((size_t)MB * c.top_k * sizeof(uint32_t));
        s_route_w       = rt_arena->alloc((size_t)MB * c.top_k * 2u);

        uint32_t sh_I_max = weights.has_mtp ? c.moe_inter_total : c.moe_inter;
        s_u_exp         = rt_arena->alloc(256u * sizeof(uint32_t));
        s_u_cnt         = rt_arena->alloc(256u * sizeof(uint32_t));
        s_u_rows        = rt_arena->alloc(256u * 16u * sizeof(uint32_t));
        s_u_slots       = rt_arena->alloc(256u * 16u * sizeof(uint32_t));
        s_u_scores      = rt_arena->alloc(256u * 16u * 2u);
        s_u_num         = rt_arena->alloc(16u * sizeof(uint32_t));
        s_ind_up        = rt_arena->alloc(16u * sizeof(uint32_t));
        s_ind_dn        = rt_arena->alloc(16u * sizeof(uint32_t));
        s_moe_act       = rt_arena->alloc((size_t)32u * 8u * sh_I_max * 2u);
        s_moe_yslot     = rt_arena->alloc((size_t)32u * H * 8u * sizeof(float));

        uint32_t max_pf_slots = MB * 8u;
        s_pf_sorted_tok = rt_arena->alloc(max_pf_slots * sizeof(uint32_t));
        s_pf_inv_pos    = rt_arena->alloc(max_pf_slots * sizeof(uint32_t));
        s_pf_tile_exp   = rt_arena->alloc((max_pf_slots + 256u) * sizeof(uint32_t));
        s_pf_tile_m0    = rt_arena->alloc((max_pf_slots + 256u) * sizeof(uint32_t));
        s_pf_tile_mc    = rt_arena->alloc((max_pf_slots + 256u) * sizeof(uint32_t));

        // Zero-RSS Disjoint Aliased Scratch Pools (Pool A <-> Pool B never read & write same pool!)
        size_t o_full_b = (size_t)MB * NH * 256u * 2u;   // 72 MiB @ MB=4608
        size_t pool_a_bytes = std::max<size_t>((size_t)max_pf_slots * H * 2u, 3ull * o_full_b); // 432 MiB
        pool_a_bytes = std::max<size_t>(pool_a_bytes, (size_t)MB * NH * 576u * 2u);
        pool_a_bytes = std::max<size_t>(pool_a_bytes, (size_t)MB * c.dense_inter * 2u * 2u);
        size_t pf_act_b = (size_t)max_pf_slots * c.moe_inter * 2u; // 72 MiB
        size_t sh_gu_b  = std::max<size_t>((size_t)MB * c.moe_inter * 2u * 2u, (size_t)32u * sh_I_max * 2u * 2u);
        size_t sh_act_b = std::max<size_t>((size_t)MB * c.moe_inter * 2u,      (size_t)32u * sh_I_max * 2u);
        size_t sh_out_b = (size_t)MB * H * 2u;
        size_t pool_b_bytes = std::max<size_t>((size_t)MB * NH * 512u * 2u, pf_act_b + sh_gu_b + sh_act_b + sh_out_b);
        pool_b_bytes = std::max<size_t>(pool_b_bytes, (size_t)MB * c.dense_inter * 2u);

        ergo::Slice pool_a = rt_arena->alloc(pool_a_bytes);
        ergo::Slice pool_b = rt_arena->alloc(pool_b_bytes);

        // Pool A aliases: s_q_lat | s_attn_out+s_k_full+s_v_full | s_dense_gu | s_pf_y | s_pf_x (MTP prime)
        s_q_lat         = sub_slice(pool_a, 0u, (size_t)MB * NH * 576u * 2u);
        s_attn_out      = sub_slice(pool_a, 0u, o_full_b);
        s_k_full        = sub_slice(pool_a, o_full_b, o_full_b);
        s_v_full        = sub_slice(pool_a, 2ull * o_full_b, o_full_b);
        s_dense_gu      = sub_slice(pool_a, 0u, (size_t)MB * c.dense_inter * 2u * 2u);
        s_pf_y          = sub_slice(pool_a, 0u, (size_t)max_pf_slots * H * 2u);
        s_pf_x          = sub_slice(pool_a, 0u, (size_t)MB * H * 2u);

        // Pool B aliases: s_q_full | s_o_lat | s_dense_act | (s_pf_act + s_sh_gu + s_sh_act + s_sh_out)
        s_q_full        = sub_slice(pool_b, 0u, o_full_b);
        s_o_lat         = sub_slice(pool_b, 0u, (size_t)MB * NH * 512u * 2u);
        s_dense_act     = sub_slice(pool_b, 0u, (size_t)MB * c.dense_inter * 2u);
        s_pf_act        = sub_slice(pool_b, 0u, pf_act_b);
        s_sh_gu         = sub_slice(pool_b, pf_act_b, sh_gu_b);
        s_sh_act        = sub_slice(pool_b, pf_act_b + sh_gu_b, sh_act_b);
        s_sh_out        = sub_slice(pool_b, pf_act_b + sh_gu_b + sh_act_b, sh_out_b);

        s_logits        = rt_arena->alloc((size_t)32u * V_alloc * sizeof(float));
        s_blk_val       = rt_arena->alloc((size_t)32u * 256u * sizeof(float));
        s_blk_idx       = rt_arena->alloc((size_t)32u * 256u * sizeof(int32_t));
        s_blk_sum       = rt_arena->alloc((size_t)32u * 256u * sizeof(float));
        s_am_out        = rt_arena->alloc((size_t)32u * sizeof(int32_t));
        s_am_prob       = rt_arena->alloc((size_t)32u * sizeof(float));
        s_cand_max      = rt_arena->alloc((size_t)32u * sizeof(float));
        s_cand_cnt      = rt_arena->alloc((size_t)32u * sizeof(uint32_t));
        s_cand_ids      = rt_arena->alloc((size_t)32u * CAND_MAX * sizeof(int32_t));
        s_cand_vals     = rt_arena->alloc((size_t)32u * CAND_MAX * sizeof(float));

        if (weights.has_mtp) {
            s_mtp_h_in        = rt_arena->alloc((size_t)16u * H * 2u);
            s_mtp_2h          = rt_arena->alloc((size_t)16u * H * 2u * 2u);
            s_mtp_h           = rt_arena->alloc((size_t)16u * H * 2u);
            s_mtp_norm_out    = rt_arena->alloc((size_t)16u * H * 2u);
            s_mtp_toks        = rt_arena->alloc(16u * sizeof(int32_t));
            s_mtp_pos         = rt_arena->alloc(16u * sizeof(uint32_t));
            s_mtp_slots       = rt_arena->alloc(16u * sizeof(uint32_t));
            s_mtp_draft_toks  = rt_arena->alloc(16u * sizeof(int32_t));
            s_mtp_draft_probs = rt_arena->alloc(16u * sizeof(float));
            s_mtp_ver_toks    = rt_arena->alloc(16u * sizeof(int32_t));
            s_mtp_ver_pos     = rt_arena->alloc(16u * sizeof(uint32_t));
            s_mtp_ver_slots   = rt_arena->alloc(16u * sizeof(uint32_t));
            s_mtp_last_h      = rt_arena->alloc((size_t)ecfg.max_slots * H * 2u);
            s_mtp_pend_h      = rt_arena->alloc((size_t)ecfg.max_slots * 16u * H * 2u);
        }
        rt_arena->commit_and_first_touch(p_first_touch);
        // MUST initialize s_inv_freq AFTER commit_and_first_touch (which zeroes page-0 offset 0!)
        for (int i = 0; i < 32; ++i) {
            ((float*)s_inv_freq.cpu_ptr)[i] = 1.0f / std::pow(c.rope_theta, (float)(2 * i) / (float)c.qk_rope_dim);
        }
    }

    void reset_slot_local(int slot) {
        auto& st = streams[slot];
        st.active = false; st.pos = 0; st.mtp_pos = 0; st.last_tok = -1;
        st.has_last_h = false; st.mtp_pend_n = 0; st.pending_prefix_save_len = 0;
        st.pending_mtp_B = 0; st.pending_mtp_have_prev = false; st.pending_mtp_prev_h.clear();
        st.tokens.clear();
    }

    void save_prefix_local(int slot, const int32_t* tokens, uint32_t n_tok) {
        if (n_tok == 0) return;
        const uint32_t n_kv = (uint32_t)kv_caches.size();
        const uint32_t n_idx = (uint32_t)idx_k_caches.size();
        size_t kv_row_b = (size_t)n_tok * 576u * 2u;
        size_t idx_row_b = (size_t)n_tok * 128u * 2u;

        PrefixEntry pe;
        pe.tokens.assign(tokens, tokens + n_tok);
        pe.n_tok = n_tok;
        pe.n_mtp = (n_tok > 0) ? (n_tok - 1u) : 0u;
        pe.kv_data.resize((size_t)n_kv * kv_row_b);
        pe.idx_data.resize((size_t)n_idx * idx_row_b);
        if (weights.has_mtp && n_tok + 1u == streams[slot].pos) {
            pe.last_h.resize(weights.cfg.hidden_size * 2u);
            std::memcpy(pe.last_h.data(), (uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * weights.cfg.hidden_size * 2u,
                        weights.cfg.hidden_size * 2u);
        }
        // Parallel copy across 8 CPU threads (~15 ms for 16K tokens!)
        const int NT = 8;
        std::vector<std::thread> ths;
        for (int t = 0; t < NT; ++t) {
            ths.emplace_back([&, t]() {
                for (uint32_t l = (uint32_t)t; l < n_kv; l += (uint32_t)NT) {
                    const uint8_t* src = (const uint8_t*)kv_caches[l].cpu_ptr + (size_t)slot * kv_slot_stride * 2u;
                    std::memcpy(pe.kv_data.data() + (size_t)l * kv_row_b, src, kv_row_b);
                }
                for (uint32_t l = (uint32_t)t; l < n_idx; l += (uint32_t)NT) {
                    const uint8_t* src = (const uint8_t*)idx_k_caches[l].cpu_ptr + (size_t)slot * idx_slot_stride * 2u;
                    std::memcpy(pe.idx_data.data() + (size_t)l * idx_row_b, src, idx_row_b);
                }
            });
        }
        for (auto& th : ths) th.join();
        prefix_cache.insert(std::move(pe));
    }

    void restore_prefix_local(int slot, const PrefixEntry& pe) {
        const uint32_t n_kv = (uint32_t)kv_caches.size();
        const uint32_t n_idx = (uint32_t)idx_k_caches.size();
        size_t kv_row_b = (size_t)pe.n_tok * 576u * 2u;
        size_t idx_row_b = (size_t)pe.n_tok * 128u * 2u;
        const int NT = 8;
        std::vector<std::thread> ths;
        for (int t = 0; t < NT; ++t) {
            ths.emplace_back([&, t]() {
                for (uint32_t l = (uint32_t)t; l < n_kv; l += (uint32_t)NT) {
                    uint8_t* dst = (uint8_t*)kv_caches[l].cpu_ptr + (size_t)slot * kv_slot_stride * 2u;
                    std::memcpy(dst, pe.kv_data.data() + (size_t)l * kv_row_b, kv_row_b);
                }
                for (uint32_t l = (uint32_t)t; l < n_idx; l += (uint32_t)NT) {
                    uint8_t* dst = (uint8_t*)idx_k_caches[l].cpu_ptr + (size_t)slot * idx_slot_stride * 2u;
                    std::memcpy(dst, pe.idx_data.data() + (size_t)l * idx_row_b, idx_row_b);
                }
            });
        }
        for (auto& th : ths) th.join();
    }

    // ========================================================================
    // Low-Level Metal Kernel Encoders
    // ========================================================================
public:
    void enc_rms(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t D, float eps, MMArgTable* tbl = nullptr) {
        if (!tbl) tbl = at;
        RmsNormParams p{B, D, eps};
        mm_enc_set_pipeline(ctx, p_rms);
        mm_argtable_set_addr(tbl, 0, x); mm_argtable_set_addr(tbl, 1, w);
        mm_argtable_set_addr(tbl, 2, y); mm_argtable_set_addr(tbl, 3, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, tbl);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
    }

    void enc_add_rms(uint64_t h, uint64_t r, uint64_t w, uint64_t y, uint32_t B, uint32_t D, float eps) {
        RmsNormParams p{B, D, eps};
        mm_enc_set_pipeline(ctx, p_add_rms);
        mm_argtable_set_addr(at, 0, h); mm_argtable_set_addr(at, 1, r);
        mm_argtable_set_addr(at, 2, w); mm_argtable_set_addr(at, 3, y);
        mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
    }

    void enc_add2_rms(uint64_t h, uint64_t a, uint64_t b, uint64_t w, uint64_t y, uint32_t B, uint32_t D, float eps) {
        RmsNormParams p{B, D, eps};
        mm_enc_set_pipeline(ctx, p_add2_rms);
        mm_argtable_set_addr(at, 0, h); mm_argtable_set_addr(at, 1, a);
        mm_argtable_set_addr(at, 2, b); mm_argtable_set_addr(at, 3, w);
        mm_argtable_set_addr(at, 4, y); mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
    }

    void enc_bf16_linear(uint64_t x, uint64_t w, uint64_t y, uint32_t B, uint32_t N, uint32_t K, MMArgTable* tbl = nullptr) {
        if (!tbl) tbl = at;
        Bf16GemvParams p{B, N, K};
        mm_argtable_set_addr(tbl, 0, x); mm_argtable_set_addr(tbl, 1, w);
        mm_argtable_set_addr(tbl, 2, y); mm_argtable_set_addr(tbl, 3, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, tbl);
        if (B <= 16u) {
            mm_enc_set_pipeline(ctx, p_bf16_mb);
            mm_enc_dispatch_tg(ctx, (N + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_bf16_nax);
            mm_enc_dispatch_tg(ctx, (N + 63u) >> 6, (B + 31u) >> 5, 1, 128, 1, 1);
        }
    }

    void enc_quant_int8(uint64_t x, uint32_t M, uint32_t K, MMArgTable* tbl = nullptr) {
        if (!tbl) tbl = at;
        uint32_t kg = K >> 6;
        uint32_t m_pad = (M + 15u) & ~15u;
        QuantInt8Params qp{M, K, kg, m_pad};
        mm_enc_set_pipeline(ctx, p_quant_int8_g64);
        mm_argtable_set_addr(tbl, 0, x);
        mm_argtable_set_addr(tbl, 1, s_xq.gpu_addr);
        mm_argtable_set_addr(tbl, 2, s_xs.gpu_addr);
        mm_argtable_set_addr(tbl, 3, s_xsum_hi.gpu_addr);
        mm_argtable_set_addr(tbl, 4, s_xsum_lo.gpu_addr);
        mm_argtable_set_addr(tbl, 5, mm_push_constants(ctx, &qp, sizeof(qp)));
        mm_enc_set_argtable(ctx, tbl);
        mm_enc_dispatch_tg(ctx, (kg + 15u) >> 4, m_pad, 1, 128, 1, 1);
    }

    void enc_mlx8_int8_prequant(const Q8Mat& W, uint64_t aux, uint64_t y, uint32_t M, uint32_t flags, MMArgTable* tbl = nullptr) {
        if (!tbl) tbl = at;
        MlxParams p{M, W.N, W.K, flags};
        mm_argtable_set_addr(tbl, 0, s_xq.gpu_addr);
        mm_argtable_set_addr(tbl, 1, s_xs.gpu_addr);
        mm_argtable_set_addr(tbl, 2, s_xsum_hi.gpu_addr);
        mm_argtable_set_addr(tbl, 3, s_xsum_lo.gpu_addr);
        mm_argtable_set_addr(tbl, 4, W.w);
        mm_argtable_set_addr(tbl, 5, W.s);
        mm_argtable_set_addr(tbl, 6, W.b);
        mm_argtable_set_addr(tbl, 7, aux ? aux : y);
        mm_argtable_set_addr(tbl, 8, y);
        mm_argtable_set_addr(tbl, 9, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, tbl);
        if (M <= 256u) {
            mm_enc_set_pipeline(ctx, p_gemm8_int8_64);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_gemm8_int8_128);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_mlx8_linear(uint64_t x, const Q8Mat& W, uint64_t aux, uint64_t y, uint32_t M, uint32_t flags, MMArgTable* tbl = nullptr, bool allow_int8 = true) {
        if (!tbl) tbl = at;
        if (allow_int8 && ecfg.use_int8_nax && M >= 64u && (W.K & 63u) == 0u && W.K <= 8192u) {
            enc_quant_int8(x, M, W.K, tbl);
            mm_enc_barrier(ctx);
            enc_mlx8_int8_prequant(W, aux, y, M, flags, tbl);
            return;
        }
        MlxParams p{M, W.N, W.K, flags};
        mm_argtable_set_addr(tbl, 0, x);
        mm_argtable_set_addr(tbl, 1, W.w);
        mm_argtable_set_addr(tbl, 2, W.s);
        mm_argtable_set_addr(tbl, 3, W.b);
        mm_argtable_set_addr(tbl, 4, aux ? aux : y);
        mm_argtable_set_addr(tbl, 5, y);
        mm_argtable_set_addr(tbl, 6, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, tbl);
        if (M == 1u) {
            if (W.N <= 4096u) {
                mm_enc_set_pipeline(ctx, p_gemv8_mb);
                mm_enc_dispatch_tg(ctx, (W.N + 3u) >> 2, 1, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemv8_mb2);
                mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
            }
        } else if (M <= 4u) {
            static const bool use_1r = (getenv("GLM53_MB_1R") && atoi(getenv("GLM53_MB_1R")) == 1);
            if (use_1r || W.N <= 4096u) {
                mm_enc_set_pipeline(ctx, p_gemv8_mb);
                mm_enc_dispatch_tg(ctx, (W.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemv8_mb2);
                mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
            }
        } else if (M <= 12u) {
            static const bool use_1r = (getenv("GLM53_MB_1R") && atoi(getenv("GLM53_MB_1R")) == 1);
            if (use_1r || W.N <= 4096u) {
                mm_enc_set_pipeline(ctx, p_gemv8_mb);
                mm_enc_dispatch_tg(ctx, (W.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_gemv8_mb2_hi);
                mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
            }
        } else if (M <= 32u) {
            mm_enc_set_pipeline(ctx, p_gemm8_m32);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        } else if (M <= 64u || (W.K & 127u) != 0u) {
            mm_enc_set_pipeline(ctx, p_gemm8_m64);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_gemm8_seg128);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
        }
    }

    void enc_mlx4_linear(uint64_t x, const Q4Mat& W, uint64_t aux, uint64_t y, uint32_t M, uint32_t flags, MMArgTable* tbl = nullptr) {
        if (!tbl) tbl = at;
        MlxParams p{M, W.N, W.K, flags};
        mm_argtable_set_addr(tbl, 0, x);
        mm_argtable_set_addr(tbl, 1, W.w);
        mm_argtable_set_addr(tbl, 2, W.s);
        mm_argtable_set_addr(tbl, 3, W.b);
        mm_argtable_set_addr(tbl, 4, aux ? aux : y);
        mm_argtable_set_addr(tbl, 5, y);
        mm_argtable_set_addr(tbl, 6, mm_push_constants(ctx, &p, sizeof(p)));
        mm_enc_set_argtable(ctx, tbl);
        if (M == 1u) {
            mm_enc_set_pipeline(ctx, p_gemv4_b1);
            mm_enc_dispatch_tg(ctx, (W.N + 15u) >> 4, 1, 1, 128, 1, 1);
        } else if (M <= 4u) {
            mm_enc_set_pipeline(ctx, p_gemv4_mb2);
            mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (M <= 12u) {
            mm_enc_set_pipeline(ctx, p_gemv4_mb2_hi);
            mm_enc_dispatch_tg(ctx, (W.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_gemm4_m32);
            mm_enc_dispatch_tg(ctx, (W.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        }
    }

    void enc_argmax(uint64_t logits, uint32_t B, uint32_t V, bool with_prob) {
        constexpr uint32_t BLOCKS = 256u;
        ArgmaxParams ap{B, V, BLOCKS};
        uint64_t ap_a = mm_push_constants(ctx, &ap, sizeof(ap));
        if (!with_prob) {
            mm_enc_set_pipeline(ctx, p_argmax1);
            mm_argtable_set_addr(at, 0, logits);
            mm_argtable_set_addr(at, 1, s_blk_val.gpu_addr);
            mm_argtable_set_addr(at, 2, s_blk_idx.gpu_addr);
            mm_argtable_set_addr(at, 3, ap_a);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, BLOCKS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_argmax2);
            mm_argtable_set_addr(at, 0, s_blk_val.gpu_addr);
            mm_argtable_set_addr(at, 1, s_blk_idx.gpu_addr);
            mm_argtable_set_addr(at, 2, s_am_out.gpu_addr);
            mm_argtable_set_addr(at, 3, ap_a);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx, p_argmax_prob1);
            mm_argtable_set_addr(at, 0, logits);
            mm_argtable_set_addr(at, 1, s_blk_val.gpu_addr);
            mm_argtable_set_addr(at, 2, s_blk_idx.gpu_addr);
            mm_argtable_set_addr(at, 3, s_blk_sum.gpu_addr);
            mm_argtable_set_addr(at, 4, ap_a);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, BLOCKS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
            mm_enc_set_pipeline(ctx, p_argmax_prob2);
            mm_argtable_set_addr(at, 0, s_blk_val.gpu_addr);
            mm_argtable_set_addr(at, 1, s_blk_idx.gpu_addr);
            mm_argtable_set_addr(at, 2, s_blk_sum.gpu_addr);
            mm_argtable_set_addr(at, 3, s_am_out.gpu_addr);
            mm_argtable_set_addr(at, 4, s_am_prob.gpu_addr);
            mm_argtable_set_addr(at, 5, ap_a);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
        }
    }

    // ========================================================================
    // Full 78-Layer Dual-Mac TP=2 Target Forward Pass
    // 1-Ahead GPU-Side MTLSharedEvent Pre-Submission Pipeline + CPU NEON AllReduce+Add+RMSNorm!
    // ========================================================================
    void run_target_forward(uint32_t B, uint32_t max_vis, bool compute_all_logits, bool gather_full_logits,
                            bool norm_all_rows = false, float cand_temp = 0.0f) {
        const auto& c = weights.cfg;
        const uint32_t H = c.hidden_size;
        const uint32_t NL = c.num_layers; // 78
        const int total_sub = (int)(NL * 2u); // 156
        const size_t act_elems = (size_t)B * H;
        const size_t act_bytes = act_elems * 2u;
        const bool use_zc_rdma = (rdma != nullptr && rdma_send_gpu[0] != 0 && act_bytes <= rdma_slot_bytes(rdma));
        const bool use_stream_rdma = (ecfg.use_rdma_stream && ecfg.use_pipe_cb && use_zc_rdma &&
                                      act_bytes <= rdma_stream_max_bytes(rdma) && rdma_send_gpu[1] != 0);
        const uint32_t logit_B = compute_all_logits ? B : 1u;
        const bool norm_all = (compute_all_logits || norm_all_rows);
        const bool use_cpu_norm = (ecfg.use_cpu_norm && rdma != nullptr && B <= 32u);
        const bool use_gpu_rdma_fuse = (ecfg.use_gpu_rdma_fuse && use_zc_rdma && !use_cpu_norm &&
                                        rdma_recv_gpu[0] != 0 && p_add2_rms != nullptr &&
                                        (!use_stream_rdma || rdma_recv_gpu[1] != 0));
        const uint64_t partial_in_gpu = use_stream_rdma ? s_partial.gpu_addr
                                      : (use_zc_rdma ? rdma_send_gpu[0] : s_partial.gpu_addr);
        uint16_t* partial_cpu = use_zc_rdma ? static_cast<uint16_t*>(rdma_send_buf(rdma))
                                            : static_cast<uint16_t*>(s_partial.cpu_ptr);
        const float attn_scale = 1.0f / std::sqrt((float)(c.qk_nope_dim + c.qk_rope_dim)); // 1/16 = 0.0625
        const float idx_wscale = 1.0f / std::sqrt((float)c.idx_heads * (float)c.idx_head_dim); // 1/64

        auto encode_step = [&](int s) {
            if (s == total_sub) {
                mm_cmd_set_bank(ctx, weights.layers.back().bank);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                if (!use_cpu_norm) {
                    uint64_t row_off = norm_all ? 0ull : ((uint64_t)(B - 1u) * H * 2u);
                    uint64_t h_src = s_hidden.gpu_addr + row_off;
                    uint32_t n_rows = norm_all ? B : 1u;
                    if (use_gpu_rdma_fuse) {
                        int prev_sl = use_stream_rdma ? ((s - 1) & 1) : 0;
                        enc_add2_rms(h_src, rdma_send_gpu[prev_sl] + row_off, rdma_recv_gpu[prev_sl] + row_off,
                                     weights.final_norm, s_norm.gpu_addr, n_rows, H, c.rms_norm_eps);
                    } else {
                        enc_add_rms(h_src, partial_in_gpu + row_off, weights.final_norm, s_norm.gpu_addr, n_rows, H, c.rms_norm_eps);
                    }
                    mm_enc_barrier(ctx);
                }
                // Sharded TP=2 lm_head: each rank computes [logit_B, 77440] F32 logits (2x DRAM BW!)
                uint64_t lmh_in = (norm_all && !compute_all_logits)
                                  ? (s_norm.gpu_addr + (uint64_t)(B - 1u) * H * 2u)
                                  : s_norm.gpu_addr;
                enc_mlx8_linear(lmh_in, weights.lm_head_local, 0, s_logits.gpu_addr, logit_B, 0u);
                mm_enc_barrier(ctx);
                enc_argmax(s_logits.gpu_addr, logit_B, c.vocab_local, false);
                mm_enc_end(ctx);
                return;
            }
            const uint64_t partial_out_gpu = use_stream_rdma ? rdma_send_gpu[s & 1]
                                           : (use_zc_rdma ? rdma_send_gpu[0] : s_partial.gpu_addr);
            int l = s >> 1;
            const auto& L = weights.layers[l];
            mm_cmd_set_bank(ctx, L.bank);
            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            if ((s & 1) == 0) {
                // Attention Sub-CB
                if (l == 0) {
                    EmbedParams ep{B, H};
                    mm_enc_set_pipeline(ctx, p_embed8);
                    mm_argtable_set_addr(at, 0, s_tok_ids.gpu_addr);
                    mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
                    mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
                    mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
                    mm_argtable_set_addr(at, 4, s_hidden.gpu_addr);
                    mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &ep, sizeof(ep)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                    enc_rms(s_hidden.gpu_addr, L.input_norm, s_norm.gpu_addr, B, H, c.rms_norm_eps);
                    mm_enc_barrier(ctx);
                } else if (!use_cpu_norm) {
                    if (use_gpu_rdma_fuse) {
                        int prev_sl = use_stream_rdma ? ((s - 1) & 1) : 0;
                        enc_add2_rms(s_hidden.gpu_addr, rdma_send_gpu[prev_sl], rdma_recv_gpu[prev_sl], L.input_norm, s_norm.gpu_addr, B, H, c.rms_norm_eps);
                    } else {
                        enc_add_rms(s_hidden.gpu_addr, partial_in_gpu, L.input_norm, s_norm.gpu_addr, B, H, c.rms_norm_eps);
                    }
                    mm_enc_barrier(ctx);
                }

                // Parallel x_proj (MLX8 [2624, 6144]) + optional idx_x_proj (BF16 [160, 6144])!
                enc_mlx8_linear(s_norm.gpu_addr, L.x_proj, 0, s_x_proj.gpu_addr, B, 1u, at);
                if (L.has_indexer) {
                    enc_bf16_linear(s_norm.gpu_addr, L.idx_x_proj, s_idx_x.gpu_addr, B, 160u, H, at2);
                }
                mm_enc_barrier(ctx);

                // Fused MLA prep: q_a_norm, kv_a_norm, k_pe RoPE, optional idx_k LayerNorm+RoPE -> KV caches
                {
                    MlaPrepParams mp{B, 2624u, kv_slot_stride, idx_slot_stride, L.has_indexer ? 1u : 0u, c.mla_eps};
                    mm_enc_set_pipeline(ctx, p_mla_prep_sep);
                    mm_argtable_set_addr(at, 0, s_x_proj.gpu_addr);
                    mm_argtable_set_addr(at, 1, s_idx_x.gpu_addr);
                    mm_argtable_set_addr(at, 2, L.q_a_norm);
                    mm_argtable_set_addr(at, 3, L.kv_a_norm);
                    mm_argtable_set_addr(at, 4, L.has_indexer ? L.idx_k_norm_w : L.kv_a_norm);
                    mm_argtable_set_addr(at, 5, L.has_indexer ? L.idx_k_norm_b : L.kv_a_norm);
                    mm_argtable_set_addr(at, 6, s_inv_freq.gpu_addr);
                    mm_argtable_set_addr(at, 7, s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 8, s_slot_ids.gpu_addr);
                    mm_argtable_set_addr(at, 9, s_qr.gpu_addr);
                    mm_argtable_set_addr(at, 10, kv_caches[l].gpu_addr);
                    mm_argtable_set_addr(at, 11, L.has_indexer ? idx_k_caches[L.indexer_slot].gpu_addr : idx_k_caches[0].gpu_addr);
                    mm_argtable_set_addr(at, 12, mm_push_constants(ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                }

                // Parallel q_b_proj (MLX8 [8192, 2048]) + (idx_wq_b OR mla_kv_proj_k_8 on at2!)
                const bool run_sparse_idx = (L.has_indexer && max_vis > c.idx_topk);
                const bool use_nonabs = (ecfg.use_nonabs && B >= 512u && max_vis <= ecfg.max_batch && (B * 2u >= max_vis));
                const uint32_t nonabs_slot = ((const uint32_t*)s_slot_ids.cpu_ptr)[0];
                const uint32_t nonabs_mw = (max_vis + 31u) >> 5;
                enc_mlx8_linear(s_qr.gpu_addr, L.q_b_proj, 0, s_q_full.gpu_addr, B, 1u, at);
                if (run_sparse_idx) {
                    enc_bf16_linear(s_qr.gpu_addr, L.idx_wq_b, s_idx_q.gpu_addr, B, c.idx_heads * c.idx_head_dim, c.q_lora_rank, at2);
                } else if (use_nonabs) {
                    // Overlap K_full projection with q_b_proj on all 57 shared layers!
                    MlaNonAbsParams nap{B, max_vis, kv_slot_stride, nonabs_slot, c.idx_topk, nonabs_mw, (max_vis > c.idx_topk) ? 1u : 0u, attn_scale};
                    mm_enc_set_pipeline(ctx, p_mla_kv_proj_k_8);
                    mm_argtable_set_addr(at2, 0, kv_caches[l].gpu_addr);
                    mm_argtable_set_addr(at2, 1, L.embed_q.w); mm_argtable_set_addr(at2, 2, L.embed_q.s); mm_argtable_set_addr(at2, 3, L.embed_q.b);
                    mm_argtable_set_addr(at2, 4, s_k_full.gpu_addr);
                    mm_argtable_set_addr(at2, 5, mm_push_constants(ctx, &nap, sizeof(nap)));
                    mm_enc_set_argtable(ctx, at2);
                    mm_enc_dispatch_tg(ctx, 3u, (max_vis + 127u) >> 7, c.num_heads, 256, 1, 1);
                }
                mm_enc_barrier(ctx);

                // Q RoPE + K/V proj (non-absorbed) OR Per-head MLX8 embed_q + q_pe RoPE (absorbed)
                if (use_nonabs) {
                    MlaNonAbsParams nap{B, max_vis, kv_slot_stride, nonabs_slot, c.idx_topk, nonabs_mw, (max_vis > c.idx_topk) ? 1u : 0u, attn_scale};
                    uint64_t napa = mm_push_constants(ctx, &nap, sizeof(nap));
                    if (!run_sparse_idx) {
                        mm_enc_set_pipeline(ctx, p_mla_q_rope_ip_32h);
                        mm_argtable_set_addr(at, 0, s_q_full.gpu_addr);
                        mm_argtable_set_addr(at, 1, s_inv_freq.gpu_addr);
                        mm_argtable_set_addr(at, 2, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at, 3, napa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, c.num_heads, (B + 7u) >> 3, 1, 256, 1, 1);

                        mm_enc_set_pipeline(ctx, p_mla_kv_proj_v_8);
                        mm_argtable_set_addr(at2, 0, kv_caches[l].gpu_addr);
                        mm_argtable_set_addr(at2, 1, L.unembed_out.w); mm_argtable_set_addr(at2, 2, L.unembed_out.s); mm_argtable_set_addr(at2, 3, L.unembed_out.b);
                        mm_argtable_set_addr(at2, 4, s_v_full.gpu_addr);
                        mm_argtable_set_addr(at2, 5, napa);
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_tg(ctx, 4u, (max_vis + 127u) >> 7, c.num_heads, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    } else {
                        mm_enc_set_pipeline(ctx, p_mla_q_rope_ip_32h);
                        mm_argtable_set_addr(at, 0, s_q_full.gpu_addr);
                        mm_argtable_set_addr(at, 1, s_inv_freq.gpu_addr);
                        mm_argtable_set_addr(at, 2, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at, 3, napa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, c.num_heads, (B + 7u) >> 3, 1, 256, 1, 1);

                        IdxQRopeParams qrp{B};
                        mm_enc_set_pipeline(ctx, p_mla_idx_qrope);
                        mm_argtable_set_addr(at2, 0, s_idx_q.gpu_addr);
                        mm_argtable_set_addr(at2, 1, s_inv_freq.gpu_addr);
                        mm_argtable_set_addr(at2, 2, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at2, 3, mm_push_constants(ctx, &qrp, sizeof(qrp)));
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_tg(ctx, c.idx_heads, B, 1, 32, 1, 1);
                        mm_enc_barrier(ctx);

                        mm_enc_set_pipeline(ctx, p_mla_kv_proj_k_8);
                        mm_argtable_set_addr(at, 0, kv_caches[l].gpu_addr);
                        mm_argtable_set_addr(at, 1, L.embed_q.w); mm_argtable_set_addr(at, 2, L.embed_q.s); mm_argtable_set_addr(at, 3, L.embed_q.b);
                        mm_argtable_set_addr(at, 4, s_k_full.gpu_addr);
                        mm_argtable_set_addr(at, 5, napa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 3u, (max_vis + 127u) >> 7, c.num_heads, 256, 1, 1);

                        mm_enc_set_pipeline(ctx, p_mla_kv_proj_v_8);
                        mm_argtable_set_addr(at2, 0, kv_caches[l].gpu_addr);
                        mm_argtable_set_addr(at2, 1, L.unembed_out.w); mm_argtable_set_addr(at2, 2, L.unembed_out.s); mm_argtable_set_addr(at2, 3, L.unembed_out.b);
                        mm_argtable_set_addr(at2, 4, s_v_full.gpu_addr);
                        mm_argtable_set_addr(at2, 5, napa);
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_tg(ctx, 4u, (max_vis + 127u) >> 7, c.num_heads, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                } else {
                    MlaHeadProjParams hp{B};
                    uint64_t hpa = mm_push_constants(ctx, &hp, sizeof(hp));
                    mm_argtable_set_addr(at, 0, s_q_full.gpu_addr);
                    mm_argtable_set_addr(at, 1, L.embed_q.w);
                    mm_argtable_set_addr(at, 2, L.embed_q.s);
                    mm_argtable_set_addr(at, 3, L.embed_q.b);
                    mm_argtable_set_addr(at, 4, s_inv_freq.gpu_addr);
                    mm_argtable_set_addr(at, 5, s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 6, s_q_lat.gpu_addr);
                    mm_argtable_set_addr(at, 7, hpa);
                    mm_enc_set_argtable(ctx, at);
                    if (B <= 4u) {
                        mm_enc_set_pipeline(ctx, p_mla_absorb8_dec);
                        mm_enc_dispatch_tg(ctx, 1024u, 1, 1, 128, 1, 1);
                    } else if (B <= 12u) {
                        mm_enc_set_pipeline(ctx, p_mla_absorb8_dec_hi);
                        mm_enc_dispatch_tg(ctx, 1024u, 1, 1, 128, 1, 1);
                    } else if (B < 64u) {
                        mm_enc_set_pipeline(ctx, p_mla_absorb8_nax);
                        mm_enc_dispatch_tg(ctx, 8u, (B + 63u) >> 6, c.num_heads, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_mla_absorb8_seg128);
                        mm_enc_dispatch_tg(ctx, 8u, (B + 127u) >> 7, c.num_heads, 256, 1, 1);
                    }
                }
                // Run DSA sparse indexer scoring + 8-bit byte-radix top-2048 selection (skips pos<2048 subblocks!)
                if (run_sparse_idx) {
                    if (!use_nonabs) {
                        IdxQRopeParams qrp{B};
                        mm_enc_set_pipeline(ctx, p_mla_idx_qrope);
                        mm_argtable_set_addr(at2, 0, s_idx_q.gpu_addr);
                        mm_argtable_set_addr(at2, 1, s_inv_freq.gpu_addr);
                        mm_argtable_set_addr(at2, 2, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at2, 3, mm_push_constants(ctx, &qrp, sizeof(qrp)));
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_tg(ctx, c.idx_heads, B, 1, 32, 1, 1);
                        mm_enc_barrier(ctx);
                    }

                    const uint32_t* pos_cpu = (const uint32_t*)s_pos_ids.cpu_ptr;
                    for (uint32_t ro = 0; ro < B; ro += 512u) {
                        uint32_t bb = std::min(512u, B - ro);
                        uint32_t blk_max_pos = 0u;
                        for (uint32_t i = 0; i < bb; ++i) blk_max_pos = std::max(blk_max_pos, pos_cpu[ro + i]);
                        if (blk_max_pos < c.idx_topk) continue; // All rows in subblock are dense causal!
                        uint32_t blk_vis = blk_max_pos + 1u;
                        IdxScoreParams sp{bb, ro, 160u, idx_slot_stride, ecfg.max_ctx, 128u, idx_wscale};
                        if (bb >= 4u) {
                            mm_enc_set_pipeline(ctx, p_mla_idx_score_4r);
                            mm_argtable_set_addr(at2, 0, s_idx_q.gpu_addr);
                            mm_argtable_set_addr(at2, 1, s_idx_x.gpu_addr);
                            mm_argtable_set_addr(at2, 2, idx_k_caches[L.indexer_slot].gpu_addr);
                            mm_argtable_set_addr(at2, 3, s_pos_ids.gpu_addr);
                            mm_argtable_set_addr(at2, 4, s_slot_ids.gpu_addr);
                            mm_argtable_set_addr(at2, 5, s_idx_scores.gpu_addr);
                            mm_argtable_set_addr(at2, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                            mm_enc_set_argtable(ctx, at2);
                            mm_enc_dispatch_tg(ctx, (blk_vis + 63u) >> 6, (bb + 3u) >> 2, 1, 128, 1, 1);
                        } else {
                            mm_enc_set_pipeline(ctx, p_mla_idx_score);
                            mm_argtable_set_addr(at2, 0, s_idx_q.gpu_addr);
                            mm_argtable_set_addr(at2, 1, s_idx_x.gpu_addr);
                            mm_argtable_set_addr(at2, 2, idx_k_caches[L.indexer_slot].gpu_addr);
                            mm_argtable_set_addr(at2, 3, s_pos_ids.gpu_addr);
                            mm_argtable_set_addr(at2, 4, s_slot_ids.gpu_addr);
                            mm_argtable_set_addr(at2, 5, s_idx_scores.gpu_addr);
                            mm_argtable_set_addr(at2, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                            mm_enc_set_argtable(ctx, at2);
                            mm_enc_dispatch_tg(ctx, (blk_vis + 63u) >> 6, bb, 1, 128, 1, 1);
                        }
                        mm_enc_barrier(ctx);

                        IdxTopkParams tp{bb, ro, ecfg.max_ctx, c.idx_topk};
                        mm_enc_set_pipeline(ctx, p_mla_idx_topk_r8);
                        mm_argtable_set_addr(at2, 0, s_idx_scores.gpu_addr);
                        mm_argtable_set_addr(at2, 1, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at2, 2, s_idx_sel.gpu_addr);
                        mm_argtable_set_addr(at2, 3, mm_push_constants(ctx, &tp, sizeof(tp)));
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_tg(ctx, bb, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                    if (use_nonabs) {
                        MlaNonAbsParams nap{B, max_vis, kv_slot_stride, nonabs_slot, c.idx_topk, nonabs_mw, 1u, attn_scale};
                        mm_enc_set_pipeline(ctx, p_mla_build_mask);
                        mm_argtable_set_addr(at2, 0, s_idx_sel.gpu_addr);
                        mm_argtable_set_addr(at2, 1, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at2, 2, s_sparse_mask.gpu_addr);
                        mm_argtable_set_addr(at2, 3, mm_push_constants(ctx, &nap, sizeof(nap)));
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                } else {
                    mm_enc_barrier(ctx);
                }

                // MLA SDPA (32 local heads!) -> Non-Absorbed D=256+256 OR Homogeneous BF16xBF16 Absorbed!
                if (use_nonabs) {
                    MlaNonAbsParams nap{B, max_vis, kv_slot_stride, nonabs_slot, c.idx_topk, nonabs_mw, (max_vis > c.idx_topk) ? 1u : 0u, attn_scale};
                    mm_enc_set_pipeline(ctx, p_mla_sdpa_256_32h);
                    mm_argtable_set_addr(at, 0, s_q_full.gpu_addr);
                    mm_argtable_set_addr(at, 1, s_k_full.gpu_addr);
                    mm_argtable_set_addr(at, 2, s_v_full.gpu_addr);
                    mm_argtable_set_addr(at, 3, s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 4, s_sparse_mask.gpu_addr);
                    mm_argtable_set_addr(at, 5, s_attn_out.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &nap, sizeof(nap)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, c.num_heads, (B + 63u) >> 6, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else if (B >= 8u) {
                    MlaNaxPfParams np{B, kv_slot_stride, c.idx_topk, attn_scale};
                    mm_enc_set_pipeline(ctx, p_mla_sdpa_bf_32h);
                    mm_argtable_set_addr(at, 0, s_q_lat.gpu_addr);
                    mm_argtable_set_addr(at, 1, kv_caches[l].gpu_addr);
                    mm_argtable_set_addr(at, 2, s_idx_sel.gpu_addr);
                    mm_argtable_set_addr(at, 3, s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(at, 4, s_slot_ids.gpu_addr);
                    mm_argtable_set_addr(at, 5, s_o_lat.gpu_addr);
                    mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &np, sizeof(np)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_tg(ctx, 1u, B, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                } else {
                    uint32_t eff_kv = std::min(max_vis, c.idx_topk);
                    if (eff_kv <= 256u) {
                        MlaSdpaSplitParams sp{B, kv_slot_stride, c.idx_topk, 1u, c.num_heads, attn_scale};
                        mm_enc_set_pipeline(ctx, p_mla_sdpa_direct);
                        mm_argtable_set_addr(at, 0, s_q_lat.gpu_addr);
                        mm_argtable_set_addr(at, 1, kv_caches[l].gpu_addr);
                        mm_argtable_set_addr(at, 2, s_idx_sel.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at, 4, s_slot_ids.gpu_addr);
                        mm_argtable_set_addr(at, 5, s_o_lat.gpu_addr);
                        mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, c.num_heads, B, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    } else {
                        uint32_t ns = (eff_kv >= 1024u) ? 16u : ((eff_kv >= 256u) ? 8u : 4u);
                        MlaSdpaSplitParams sp{B, kv_slot_stride, c.idx_topk, ns, c.num_heads, attn_scale};
                        uint64_t spa = mm_push_constants(ctx, &sp, sizeof(sp));
                        mm_enc_set_pipeline(ctx, p_mla_sdpa_split);
                        mm_argtable_set_addr(at, 0, s_q_lat.gpu_addr);
                        mm_argtable_set_addr(at, 1, kv_caches[l].gpu_addr);
                        mm_argtable_set_addr(at, 2, s_idx_sel.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_pos_ids.gpu_addr);
                        mm_argtable_set_addr(at, 4, s_slot_ids.gpu_addr);
                        mm_argtable_set_addr(at, 5, s_sdpa_part_o.gpu_addr);
                        mm_argtable_set_addr(at, 6, s_sdpa_part_m.gpu_addr);
                        mm_argtable_set_addr(at, 7, s_sdpa_part_l.gpu_addr);
                        mm_argtable_set_addr(at, 8, spa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, c.num_heads, ns, B, 128, 1, 1);
                        mm_enc_barrier(ctx);

                        mm_enc_set_pipeline(ctx, p_mla_sdpa_comb);
                        mm_argtable_set_addr(at, 0, s_sdpa_part_o.gpu_addr);
                        mm_argtable_set_addr(at, 1, s_sdpa_part_m.gpu_addr);
                        mm_argtable_set_addr(at, 2, s_sdpa_part_l.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_o_lat.gpu_addr);
                        mm_argtable_set_addr(at, 4, spa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, c.num_heads, B, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);
                    }
                }

                // Per-head MLX8 unembed_out (skipped in non-absorbed path!) -> o_proj -> partial_out_gpu
                if (!use_nonabs) {
                    MlaHeadProjParams hp{B};
                    uint64_t hpa = mm_push_constants(ctx, &hp, sizeof(hp));
                    mm_argtable_set_addr(at, 0, s_o_lat.gpu_addr);
                    mm_argtable_set_addr(at, 1, L.unembed_out.w);
                    mm_argtable_set_addr(at, 2, L.unembed_out.s);
                    mm_argtable_set_addr(at, 3, L.unembed_out.b);
                    mm_argtable_set_addr(at, 4, s_attn_out.gpu_addr);
                    mm_argtable_set_addr(at, 5, hpa);
                    mm_enc_set_argtable(ctx, at);
                    if (B <= 4u) {
                        mm_enc_set_pipeline(ctx, p_mla_unembed8_dec);
                        mm_enc_dispatch_tg(ctx, 512u, 1, 1, 128, 1, 1);
                    } else if (B <= 12u) {
                        mm_enc_set_pipeline(ctx, p_mla_unembed8_dec_hi);
                        mm_enc_dispatch_tg(ctx, 512u, 1, 1, 128, 1, 1);
                    } else if (B < 64u) {
                        mm_enc_set_pipeline(ctx, p_mla_unembed8_nax);
                        mm_enc_dispatch_tg(ctx, 4u, (B + 63u) >> 6, c.num_heads, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_mla_unembed8_seg128);
                        mm_enc_dispatch_tg(ctx, 4u, (B + 127u) >> 7, c.num_heads, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx);
                }
                enc_mlx8_linear(s_attn_out.gpu_addr, L.o_proj, 0, partial_out_gpu, B, 1u);
            } else {
                // FFN / MoE Sub-CB
                if (!use_cpu_norm) {
                    if (use_gpu_rdma_fuse) {
                        int prev_sl = use_stream_rdma ? ((s - 1) & 1) : 0;
                        enc_add2_rms(s_hidden.gpu_addr, rdma_send_gpu[prev_sl], rdma_recv_gpu[prev_sl], L.post_norm, s_norm.gpu_addr, B, H, c.rms_norm_eps);
                    } else {
                        enc_add_rms(s_hidden.gpu_addr, partial_in_gpu, L.post_norm, s_norm.gpu_addr, B, H, c.rms_norm_eps);
                    }
                    mm_enc_barrier(ctx);
                }
                if (!L.is_moe) {
                    enc_mlx8_linear(s_norm.gpu_addr, L.dense_gate_up, 0, s_dense_gu.gpu_addr, B, 1u);
                    mm_enc_barrier(ctx);
                    SwigluFusedParams sp{B, c.dense_inter};
                    mm_enc_set_pipeline(ctx, p_swiglu_fused);
                    mm_argtable_set_addr(at, 0, s_dense_gu.gpu_addr);
                    mm_argtable_set_addr(at, 1, s_dense_act.gpu_addr);
                    mm_argtable_set_addr(at, 2, mm_push_constants(ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(ctx, at);
                    mm_enc_dispatch_threads(ctx, c.dense_inter >> 2, B, 1, 256, 1, 1);
                    mm_enc_barrier(ctx);
                    enc_mlx8_linear(s_dense_act.gpu_addr, L.dense_down, 0, partial_out_gpu, B, 1u);
                } else {
                    // Parallel Router (BF16 [256, 6144]) + Shared Expert Gate/Up (MLX8 [2048, 6144])!
                    Bf16GemvParams rp{B, c.n_routed_experts, H};
                    mm_argtable_set_addr(at, 0, s_norm.gpu_addr);
                    mm_argtable_set_addr(at, 1, L.moe_gate_w);
                    mm_argtable_set_addr(at, 2, s_router_logits.gpu_addr);
                    mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &rp, sizeof(rp)));
                    mm_enc_set_argtable(ctx, at);
                    if (B <= 4u) {
                        mm_enc_set_pipeline(ctx, p_router_splitk);
                        mm_enc_dispatch_tg(ctx, c.n_routed_experts, B, 1, 128, 1, 1);
                    } else if (B <= 16u) {
                        mm_enc_set_pipeline(ctx, p_router_mb);
                        mm_enc_dispatch_tg(ctx, (c.n_routed_experts + 7u) >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx, p_router_nax);
                        mm_enc_dispatch_tg(ctx, (c.n_routed_experts + 63u) >> 6, (B + 31u) >> 5, 1, 128, 1, 1);
                    }
                    enc_mlx8_linear(s_norm.gpu_addr, L.shared_gate_up, 0, s_sh_gu.gpu_addr, B, 1u, at2, false);
                    mm_enc_barrier(ctx);

                    // Parallel Route Selection (+ Fused Dedup for B=2..16!) + Shared SwiGLU!
                    if (B >= 2u && B <= 16u) {
                        RouteDedupParams rdp{B, c.n_routed_experts, c.top_k, c.moe_inter >> 3, H >> 3, c.routed_scale};
                        mm_enc_set_pipeline(ctx, p_route_dedup);
                        mm_argtable_set_addr(at, 0, s_router_logits.gpu_addr);
                        mm_argtable_set_addr(at, 1, L.moe_gate_bias);
                        mm_argtable_set_addr(at, 2, s_u_exp.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_u_cnt.gpu_addr);
                        mm_argtable_set_addr(at, 4, s_u_rows.gpu_addr);
                        mm_argtable_set_addr(at, 5, s_u_slots.gpu_addr);
                        mm_argtable_set_addr(at, 6, s_u_scores.gpu_addr);
                        mm_argtable_set_addr(at, 7, s_u_num.gpu_addr);
                        mm_argtable_set_addr(at, 8, s_ind_up.gpu_addr);
                        mm_argtable_set_addr(at, 9, s_ind_dn.gpu_addr);
                        mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &rdp, sizeof(rdp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                    } else {
                        RouteSelParams rsp{B, c.n_routed_experts, c.top_k, c.routed_scale};
                        mm_enc_set_pipeline(ctx, p_route_sel);
                        mm_argtable_set_addr(at, 0, s_router_logits.gpu_addr);
                        mm_argtable_set_addr(at, 1, L.moe_gate_bias);
                        mm_argtable_set_addr(at, 2, s_route_idx.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_route_w.gpu_addr);
                        mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &rsp, sizeof(rsp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, B, 1, 1, 32, 1, 1);
                    }
                    {
                        SwigluFusedParams sp{B, c.moe_inter};
                        mm_enc_set_pipeline(ctx, p_swiglu_fused);
                        mm_argtable_set_addr(at2, 0, s_sh_gu.gpu_addr);
                        mm_argtable_set_addr(at2, 1, s_sh_act.gpu_addr);
                        mm_argtable_set_addr(at2, 2, mm_push_constants(ctx, &sp, sizeof(sp)));
                        mm_enc_set_argtable(ctx, at2);
                        mm_enc_dispatch_threads(ctx, c.moe_inter >> 2, B, 1, 256, 1, 1);
                    }
                    mm_enc_barrier(ctx);

                    // Shared Down (runs in parallel with routed MoE Up; allow_int8=false avoids serializing barrier!)
                    enc_mlx8_linear(s_sh_act.gpu_addr, L.shared_down, 0, s_sh_out.gpu_addr, B, 1u, at2, false);

                    if (B == 1u) {
                        MoeDecParams mp{1u, H, c.moe_inter, c.top_k};
                        uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
                        mm_enc_set_pipeline(ctx, p_moe8_up_b1);
                        mm_argtable_set_addr(at, 0, s_norm.gpu_addr);
                        mm_argtable_set_addr(at, 1, L.sw_gate.w); mm_argtable_set_addr(at, 2, L.sw_gate.s); mm_argtable_set_addr(at, 3, L.sw_gate.b);
                        mm_argtable_set_addr(at, 4, L.sw_up.w);   mm_argtable_set_addr(at, 5, L.sw_up.s);   mm_argtable_set_addr(at, 6, L.sw_up.b);
                        mm_argtable_set_addr(at, 7, s_route_idx.gpu_addr);
                        mm_argtable_set_addr(at, 8, s_moe_act.gpu_addr);
                        mm_argtable_set_addr(at, 9, mpa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 8u * (c.moe_inter >> 3), 1, 1, 128, 1, 1);
                        mm_enc_barrier(ctx);

                        // Move 37: Fused B=1 Down + Weighted Combine + Shared Add -> partial_gpu (ELIMINATES moe_combine_partial + 1 device barrier!)
                        mm_enc_set_pipeline(ctx, p_moe8_dn_b1_fused);
                        mm_argtable_set_addr(at, 0, s_moe_act.gpu_addr);
                        mm_argtable_set_addr(at, 1, L.sw_down.w); mm_argtable_set_addr(at, 2, L.sw_down.s); mm_argtable_set_addr(at, 3, L.sw_down.b);
                        mm_argtable_set_addr(at, 4, s_route_idx.gpu_addr);
                        mm_argtable_set_addr(at, 5, s_route_w.gpu_addr);
                        mm_argtable_set_addr(at, 6, s_sh_out.gpu_addr);
                        mm_argtable_set_addr(at, 7, partial_out_gpu);
                        mm_argtable_set_addr(at, 8, mpa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, H >> 3, 1, 1, 128, 1, 1);
                    } else if (B <= 16u) {
                        // Dedup already done in p_route_dedup! Launch moe_up_dedup immediately!
                        MoeDecParams mp{B, H, c.moe_inter, c.top_k};
                        uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
                        mm_enc_set_pipeline(ctx, (B <= 4u) ? p_moe8_up_dedup : p_moe8_up_dedup_hi);
                        mm_argtable_set_addr(at, 0, s_norm.gpu_addr);
                        mm_argtable_set_addr(at, 1, L.sw_gate.w); mm_argtable_set_addr(at, 2, L.sw_gate.s); mm_argtable_set_addr(at, 3, L.sw_gate.b);
                        mm_argtable_set_addr(at, 4, L.sw_up.w);   mm_argtable_set_addr(at, 5, L.sw_up.s);   mm_argtable_set_addr(at, 6, L.sw_up.b);
                        mm_argtable_set_addr(at, 7, s_u_exp.gpu_addr); mm_argtable_set_addr(at, 8, s_u_cnt.gpu_addr);
                        mm_argtable_set_addr(at, 9, s_u_rows.gpu_addr); mm_argtable_set_addr(at, 10, s_u_slots.gpu_addr);
                        mm_argtable_set_addr(at, 11, s_u_num.gpu_addr); mm_argtable_set_addr(at, 12, s_moe_act.gpu_addr);
                        mm_argtable_set_addr(at, 13, mpa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, s_ind_up.gpu_addr, 128, 1, 1);
                        mm_enc_barrier(ctx);

                        mm_enc_set_pipeline(ctx, p_moe8_dn_dedup);
                        mm_argtable_set_addr(at, 0, s_moe_act.gpu_addr);
                        mm_argtable_set_addr(at, 1, L.sw_down.w); mm_argtable_set_addr(at, 2, L.sw_down.s); mm_argtable_set_addr(at, 3, L.sw_down.b);
                        mm_argtable_set_addr(at, 4, s_u_exp.gpu_addr); mm_argtable_set_addr(at, 5, s_u_cnt.gpu_addr);
                        mm_argtable_set_addr(at, 6, s_u_slots.gpu_addr); mm_argtable_set_addr(at, 7, s_u_scores.gpu_addr);
                        mm_argtable_set_addr(at, 8, s_u_num.gpu_addr); mm_argtable_set_addr(at, 9, s_moe_yslot.gpu_addr);
                        mm_argtable_set_addr(at, 10, mpa);
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg_indirect(ctx, s_ind_dn.gpu_addr, 128, 1, 1);
                        mm_enc_barrier(ctx);

                        MoePartialCombParams cp{B, H};
                        mm_enc_set_pipeline(ctx, p_moe_comb_partial);
                        mm_argtable_set_addr(at, 0, s_moe_yslot.gpu_addr);
                        mm_argtable_set_addr(at, 1, s_sh_out.gpu_addr);
                        mm_argtable_set_addr(at, 2, partial_out_gpu);
                        mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &cp, sizeof(cp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, (H + 255u) >> 8, B, 1, 256, 1, 1);
                    } else {
                        // Move 37 R2 Direct-Gather BM=128 BN=64(32G+32U) BK=128 Padded Ws[64*136] 8-SG MLX8 MoE!
                        // ZERO moe_pf_gather_x DRAM copy (-432 MB/layer)!
                        MoePfSortParams sp{B, c.top_k, c.moe_inter >> 5, H >> 6};
                        mm_enc_set_pipeline(ctx, p_moe_pf_sort_128);
                        mm_argtable_set_addr(at, 0, s_route_idx.gpu_addr);
                        mm_argtable_set_addr(at, 1, s_pf_sorted_tok.gpu_addr);
                        mm_argtable_set_addr(at, 2, s_pf_inv_pos.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_pf_tile_exp.gpu_addr);
                        mm_argtable_set_addr(at, 4, s_pf_tile_m0.gpu_addr);
                        mm_argtable_set_addr(at, 5, s_pf_tile_mc.gpu_addr);
                        mm_argtable_set_addr(at, 6, s_ind_up.gpu_addr);
                        mm_argtable_set_addr(at, 7, s_ind_dn.gpu_addr);
                        mm_argtable_set_addr(at, 8, mm_push_constants(ctx, &sp, sizeof(sp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
                        mm_enc_barrier(ctx);

                        if (ecfg.use_int8_moe && B >= 64u && p_moe8_pf_up_int8 && p_moe8_pf_dn_int8) {
                            // Move 37 #1: Direct-Gather 230-TOPS Hardware INT8xINT8 NAX Routed MoE Prefill (+0.00 MiB RSS!)
                            enc_quant_int8(s_norm.gpu_addr, B, H, at);
                            mm_enc_barrier(ctx);

                            mm_enc_set_pipeline(ctx, p_moe8_pf_up_int8);
                            mm_argtable_set_addr(at, 0, s_xq.gpu_addr);
                            mm_argtable_set_addr(at, 1, s_xs.gpu_addr);
                            mm_argtable_set_addr(at, 2, s_xsum_hi.gpu_addr);
                            mm_argtable_set_addr(at, 3, s_xsum_lo.gpu_addr);
                            mm_argtable_set_addr(at, 4, L.sw_gate.w); mm_argtable_set_addr(at, 5, L.sw_gate.s); mm_argtable_set_addr(at, 6, L.sw_gate.b);
                            mm_argtable_set_addr(at, 7, L.sw_up.w);   mm_argtable_set_addr(at, 8, L.sw_up.s);   mm_argtable_set_addr(at, 9, L.sw_up.b);
                            mm_argtable_set_addr(at, 10, s_pf_sorted_tok.gpu_addr);
                            mm_argtable_set_addr(at, 11, s_pf_tile_exp.gpu_addr);
                            mm_argtable_set_addr(at, 12, s_pf_tile_m0.gpu_addr);
                            mm_argtable_set_addr(at, 13, s_pf_tile_mc.gpu_addr);
                            mm_argtable_set_addr(at, 14, s_pf_act.gpu_addr);
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, s_ind_up.gpu_addr, 256, 1, 1);
                            mm_enc_barrier(ctx);

                            enc_quant_int8(s_pf_act.gpu_addr, B * c.top_k, c.moe_inter, at);
                            mm_enc_barrier(ctx);

                            mm_enc_set_pipeline(ctx, p_moe8_pf_dn_int8);
                            mm_argtable_set_addr(at, 0, s_xq.gpu_addr);
                            mm_argtable_set_addr(at, 1, s_xs.gpu_addr);
                            mm_argtable_set_addr(at, 2, s_xsum_hi.gpu_addr);
                            mm_argtable_set_addr(at, 3, s_xsum_lo.gpu_addr);
                            mm_argtable_set_addr(at, 4, L.sw_down.w); mm_argtable_set_addr(at, 5, L.sw_down.s); mm_argtable_set_addr(at, 6, L.sw_down.b);
                            mm_argtable_set_addr(at, 7, s_pf_tile_exp.gpu_addr);
                            mm_argtable_set_addr(at, 8, s_pf_tile_m0.gpu_addr);
                            mm_argtable_set_addr(at, 9, s_pf_tile_mc.gpu_addr);
                            mm_argtable_set_addr(at, 10, s_pf_y.gpu_addr);
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, s_ind_dn.gpu_addr, 256, 1, 1);
                            mm_enc_barrier(ctx);
                        } else {
                            mm_enc_set_pipeline(ctx, p_moe8_pf_up_seg128);
                            mm_argtable_set_addr(at, 0, s_norm.gpu_addr);
                            mm_argtable_set_addr(at, 1, L.sw_gate.w); mm_argtable_set_addr(at, 2, L.sw_gate.s); mm_argtable_set_addr(at, 3, L.sw_gate.b);
                            mm_argtable_set_addr(at, 4, L.sw_up.w);   mm_argtable_set_addr(at, 5, L.sw_up.s);   mm_argtable_set_addr(at, 6, L.sw_up.b);
                            mm_argtable_set_addr(at, 7, s_pf_sorted_tok.gpu_addr);
                            mm_argtable_set_addr(at, 8, s_pf_tile_exp.gpu_addr);
                            mm_argtable_set_addr(at, 9, s_pf_tile_m0.gpu_addr);
                            mm_argtable_set_addr(at, 10, s_pf_tile_mc.gpu_addr);
                            mm_argtable_set_addr(at, 11, s_pf_act.gpu_addr);
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, s_ind_up.gpu_addr, 256, 1, 1);
                            mm_enc_barrier(ctx);

                            mm_enc_set_pipeline(ctx, p_moe8_pf_dn_seg128);
                            mm_argtable_set_addr(at, 0, s_pf_act.gpu_addr);
                            mm_argtable_set_addr(at, 1, L.sw_down.w); mm_argtable_set_addr(at, 2, L.sw_down.s); mm_argtable_set_addr(at, 3, L.sw_down.b);
                            mm_argtable_set_addr(at, 4, s_pf_tile_exp.gpu_addr);
                            mm_argtable_set_addr(at, 5, s_pf_tile_m0.gpu_addr);
                            mm_argtable_set_addr(at, 6, s_pf_tile_mc.gpu_addr);
                            mm_argtable_set_addr(at, 7, s_pf_y.gpu_addr);
                            mm_enc_set_argtable(ctx, at);
                            mm_enc_dispatch_tg_indirect(ctx, s_ind_dn.gpu_addr, 256, 1, 1);
                            mm_enc_barrier(ctx);
                        }

                        MoePartialCombParams cp{B, H};
                        mm_enc_set_pipeline(ctx, p_moe_pf_comb_partial);
                        mm_argtable_set_addr(at, 0, s_pf_y.gpu_addr);
                        mm_argtable_set_addr(at, 1, s_pf_inv_pos.gpu_addr);
                        mm_argtable_set_addr(at, 2, s_route_w.gpu_addr);
                        mm_argtable_set_addr(at, 3, s_sh_out.gpu_addr);
                        mm_argtable_set_addr(at, 4, partial_out_gpu);
                        mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &cp, sizeof(cp)));
                        mm_enc_set_argtable(ctx, at);
                        mm_enc_dispatch_tg(ctx, B, 1, 1, 256, 1, 1);
                    }
                }
            }
            mm_enc_end(ctx);
        };

        auto run_rdma_step = [&](int s) {
            if (!rdma) return;
            if (!use_cpu_norm) {
                if (use_gpu_rdma_fuse) {
                    if (use_stream_rdma) rdma_stream_exchange_only(rdma, s & 1);
                    else                 rdma_zc_exchange(rdma, act_bytes);
                } else if (use_stream_rdma) {
                    rdma_stream_allreduce_sum_bf16(rdma, s & 1, static_cast<uint16_t*>(s_partial.cpu_ptr), act_elems);
                } else {
                    rdma_allreduce_sum_bf16(rdma, partial_cpu, partial_cpu, act_elems);
                }
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                return;
            }
            const uint16_t* nw = nullptr;
            uint32_t row_start = 0u, row_count = B;
            if (s < total_sub - 1) {
                int l = s >> 1;
                if ((s & 1) == 0) nw = weights.layers[l].post_norm_cpu;
                else              nw = weights.layers[l + 1].input_norm_cpu;
            } else {
                nw = weights.final_norm_cpu;
                row_start = norm_all ? 0u : (B - 1u);
                row_count = norm_all ? B : 1u;
            }
            if (use_stream_rdma) {
                rdma_stream_allreduce_add_rmsnorm_bf16(
                    rdma, s & 1,
                    static_cast<uint16_t*>(s_hidden.cpu_ptr), nw,
                    static_cast<uint16_t*>(s_norm.cpu_ptr),
                    B, H, c.rms_norm_eps, row_start, row_count
                );
            } else {
                rdma_allreduce_add_rmsnorm_bf16(
                    rdma, partial_cpu,
                    static_cast<uint16_t*>(s_hidden.cpu_ptr), nw,
                    static_cast<uint16_t*>(s_norm.cpu_ptr),
                    B, H, c.rms_norm_eps, row_start, row_count
                );
            }
            __atomic_thread_fence(__ATOMIC_SEQ_CST);
        };

        if (ecfg.use_pipe_cb) {
            uint64_t gpu_t[157], cpu_t[156];
            for (int s = 0; s <= total_sub; ++s) gpu_t[s] = mm_alloc_gpu_ticket(ctx);
            for (int s = 0; s < total_sub; ++s)  cpu_t[s] = mm_alloc_cpu_ticket(ctx);

            static const bool trace_sub = (getenv("GLM53_TRACE_SUB") && atoi(getenv("GLM53_TRACE_SUB")) == 1);
            static int trace_cnt = 0;
            bool do_trace = (trace_sub && B == 1u && (++trace_cnt == 10));

            auto t_cur = std::chrono::steady_clock::now();
            at = at_ring[0]; at2 = at2_ring[0];
            encode_step(0);
            mm_cmd_submit_pipelined(ctx, 0, gpu_t[0]);
            // Hide the SINGLE initial rdma_stream_begin barrier behind Layer 0 Attention GPU compute!
            if (use_stream_rdma) rdma_stream_begin(rdma, act_bytes);

            for (int s = 0; s < total_sub; ++s) {
                auto t_e0 = std::chrono::steady_clock::now();
                at = at_ring[(s + 1) & 1]; at2 = at2_ring[(s + 1) & 1];
                encode_step(s + 1);
                mm_cmd_submit_pipelined(ctx, cpu_t[s], gpu_t[s + 1]);
                auto t_e1 = std::chrono::steady_clock::now();

                mm_wait_gpu_event(ctx, gpu_t[s]);
                auto t_g = std::chrono::steady_clock::now();
                run_rdma_step(s);
                auto t_r = std::chrono::steady_clock::now();
                mm_signal_cpu_event(ctx, cpu_t[s]);
                // Re-arm RECV[s & 1] for step s+2 WHILE GPU executes step s+1 (0ms on critical path!)
                if (use_stream_rdma && s + 2 < total_sub) rdma_stream_repost_recv(rdma, s & 1);

                double dg = std::chrono::duration<double, std::milli>(t_g - t_cur).count();
                double dr = std::chrono::duration<double, std::milli>(t_r - t_g).count();
                if (do_trace) {
                    double de = std::chrono::duration<double, std::micro>(t_e1 - t_e0).count();
                    double dw = std::chrono::duration<double, std::micro>(t_g - t_e1).count();
                    printf("[SUB r%d] s=%2d (L%2d %s idx=%d moe=%d): enc=%5.1fus wait=%6.1fus tot_g=%6.1fus rdma=%5.1fus\n",
                           rank, s, s >> 1, (s & 1) ? "FFN " : "ATTN",
                           weights.layers[s >> 1].has_indexer ? 1 : 0, weights.layers[s >> 1].is_moe ? 1 : 0,
                           de, dw, dg * 1000.0, dr * 1000.0);
                }
                if ((s & 1) == 0) { prof_attn_gpu += dg; prof_attn_rdma += dr; }
                else              { prof_moe_gpu  += dg; prof_moe_rdma  += dr; }
                t_cur = t_r;
            }
            mm_wait_gpu_event(ctx, gpu_t[total_sub]);
            at = at_ring[0]; at2 = at2_ring[0];
            prof_lmh += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_cur).count();
        } else {
            at = at_ring[0]; at2 = at2_ring[0];
            for (int s = 0; s < total_sub; ++s) {
                encode_step(s);
                mm_cmd_submit_and_wait(ctx, nullptr);
                run_rdma_step(s);
            }
            encode_step(total_sub);
            mm_cmd_submit_and_wait(ctx, nullptr);
        }

        // Post-156 RDMA: global argmax (tiny logit_B * 8B!) + Distributed TP=2 GPU Batched T>0 Candidates (150x less RDMA!)
        if (!rdma) return;
        const uint32_t Vl = c.vocab_local;
        const float* my_lg = (const float*)s_logits.cpu_ptr;
        const int32_t* my_am = (const int32_t*)s_am_out.cpu_ptr;
        struct ValIdx { float v; int32_t i; };
        ValIdx mine[32], peer[32];
        float global_max[32];
        for (uint32_t r = 0; r < logit_B; ++r) {
            int32_t li = my_am[r];
            mine[r] = ValIdx{my_lg[(size_t)r * Vl + (uint32_t)li], li + rank * (int32_t)Vl};
        }
        rdma_exchange(rdma, mine, peer, (size_t)logit_B * sizeof(ValIdx));
        for (uint32_t r = 0; r < logit_B; ++r) {
            if (peer[r].v > mine[r].v || (peer[r].v == mine[r].v && peer[r].i < mine[r].i)) {
                last_global_argmax[r] = peer[r].i;
                global_max[r] = peer[r].v;
            } else {
                last_global_argmax[r] = mine[r].i;
                global_max[r] = mine[r].v;
            }
        }
        target_cand_valid.assign(logit_B, false);
        if (gather_full_logits) {
            bool need_full_fallback = !(cand_temp > 0.0f && p_cand_filter_r2 != nullptr);
            if (!need_full_fallback) {
                float* cmax = static_cast<float*>(s_cand_max.cpu_ptr);
                uint32_t* ccnt = static_cast<uint32_t*>(s_cand_cnt.cpu_ptr);
                for (uint32_t r = 0; r < logit_B; ++r) { cmax[r] = global_max[r]; ccnt[r] = 0u; }
                __atomic_thread_fence(__ATOMIC_SEQ_CST);
                const uint32_t chunks = (Vl + 1023u) / 1024u;
                CandExtractParams cp{logit_B, Vl, chunks, CAND_MAX, (uint32_t)(rank * (int)Vl), 20.0f * std::max(cand_temp, 1e-5f)};
                mm_cmd_set_bank(ctx, weights.layers.back().bank);
                mm_cmd_begin(ctx);
                mm_enc_begin(ctx);
                mm_enc_set_pipeline(ctx, p_cand_filter_r2);
                mm_argtable_set_addr(at, 0, s_logits.gpu_addr);
                mm_argtable_set_addr(at, 1, s_cand_max.gpu_addr);
                mm_argtable_set_addr(at, 2, s_cand_cnt.gpu_addr);
                mm_argtable_set_addr(at, 3, s_cand_ids.gpu_addr);
                mm_argtable_set_addr(at, 4, s_cand_vals.gpu_addr);
                mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, chunks, logit_B, 1, 256, 1, 1);
                mm_enc_end(ctx);
                mm_cmd_submit_and_wait(ctx, nullptr);

                struct CandRowWire {
                    uint32_t cnt;
                    int32_t ids[CAND_MAX];
                    float vals[CAND_MAX];
                };
                std::vector<CandRowWire> my_w(logit_B), peer_w(logit_B);
                const int32_t* my_ids = static_cast<const int32_t*>(s_cand_ids.cpu_ptr);
                const float* my_vals  = static_cast<const float*>(s_cand_vals.cpu_ptr);
                for (uint32_t r = 0; r < logit_B; ++r) {
                    uint32_t cnt = ccnt[r];
                    my_w[r].cnt = cnt;
                    uint32_t ncp = std::min(cnt, CAND_MAX);
                    if (ncp > 0u) {
                        std::memcpy(my_w[r].ids,  my_ids  + (size_t)r * CAND_MAX, ncp * sizeof(int32_t));
                        std::memcpy(my_w[r].vals, my_vals + (size_t)r * CAND_MAX, ncp * sizeof(float));
                    }
                }
                rdma_exchange(rdma, my_w.data(), peer_w.data(), (size_t)logit_B * sizeof(CandRowWire));
                for (uint32_t r = 0; r < logit_B; ++r) {
                    if (my_w[r].cnt > CAND_MAX || peer_w[r].cnt > CAND_MAX) need_full_fallback = true;
                }
                if (!need_full_fallback && rank == 0) {
                    target_cand_ids.resize(logit_B);
                    target_cand_vals.resize(logit_B);
                    target_cand_max.resize(logit_B);
                    for (uint32_t r = 0; r < logit_B; ++r) {
                        uint32_t c0 = my_w[r].cnt, c1 = peer_w[r].cnt;
                        target_cand_ids[r].resize(c0 + c1);
                        target_cand_vals[r].resize(c0 + c1);
                        if (c0 > 0u) {
                            std::memcpy(target_cand_ids[r].data(), my_w[r].ids, c0 * sizeof(int32_t));
                            std::memcpy(target_cand_vals[r].data(), my_w[r].vals, c0 * sizeof(float));
                        }
                        if (c1 > 0u) {
                            std::memcpy(target_cand_ids[r].data() + c0, peer_w[r].ids, c1 * sizeof(int32_t));
                            std::memcpy(target_cand_vals[r].data() + c0, peer_w[r].vals, c1 * sizeof(float));
                        }
                        target_cand_max[r] = global_max[r];
                        target_cand_valid[r] = true;
                    }
                }
            }
            if (need_full_fallback) {
                // Exact full [logit_B, 154880] F32 fallback (only if >256 candidates/shard)
                size_t half_bytes = (size_t)logit_B * Vl * sizeof(float);
                if (rank == 1) {
                    rdma_broadcast(rdma, s_logits.cpu_ptr, half_bytes, 1);
                } else {
                    rdma_broadcast(rdma, h_logits_r1.data(), half_bytes, 1);
                    float* lg = (float*)s_logits.cpu_ptr;
                    const uint32_t V = c.vocab_size;
                    for (int r = (int)logit_B - 1; r >= 0; --r) {
                        if (r > 0) std::memmove(lg + (size_t)r * V, lg + (size_t)r * Vl, (size_t)Vl * sizeof(float));
                        std::memcpy(lg + (size_t)r * V + Vl, h_logits_r1.data() + (size_t)r * Vl, (size_t)Vl * sizeof(float));
                    }
                }
            }
        }
    }

    void send_warm_gpu(uint32_t n_warm) {
        if (rank == 0 && rdma && n_warm > 0u) {
            CtrlMsg msg{};
            msg.cmd = CMD_WARM_GPU;
            msg.aux0 = n_warm;
            rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
        }
    }

    void run_prefill_chunk_local(int slot, const int32_t* toks, uint32_t B, uint32_t start_pos,
                                 bool compute_last_logits, bool gather_full_logits,
                                 bool norm_all_rows = false, float cand_temp = 0.0f) {
        std::memcpy(s_tok_ids.cpu_ptr, toks, (size_t)B * sizeof(int32_t));
        uint32_t* pi = (uint32_t*)s_pos_ids.cpu_ptr;
        uint32_t* si = (uint32_t*)s_slot_ids.cpu_ptr;
        for (uint32_t i = 0; i < B; ++i) { pi[i] = start_pos + i; si[i] = (uint32_t)slot; }
        uint32_t max_vis = start_pos + B;
        if (!compute_last_logits) {
            run_target_forward(B, max_vis, false, false, norm_all_rows, 0.0f);
        } else {
            run_target_forward(B, max_vis, false, gather_full_logits, norm_all_rows, cand_temp);
        }
    }

    void broadcast_and_verify(uint32_t B, const int32_t* toks, const uint32_t* pos, const uint32_t* slots,
                              bool compute_all_logits, bool gather_full_logits, float cand_temp = 0.0f) {
        if (rank == 0 && rdma) {
            CtrlMsg msg{};
            msg.cmd = CMD_VERIFY;
            msg.B = B;
            msg.flags = (compute_all_logits ? 1u : 0u) | (gather_full_logits ? 2u : 0u);
            msg.cand_temp = cand_temp;
            std::memcpy(msg.toks, toks, B * sizeof(int32_t));
            std::memcpy(msg.pos, pos, B * sizeof(uint32_t));
            std::memcpy(msg.slots, slots, B * sizeof(uint32_t));
            rdma_ctrl_broadcast(rdma, &msg, sizeof(msg));
        }
        std::memcpy(s_tok_ids.cpu_ptr, toks, B * sizeof(int32_t));
        std::memcpy(s_pos_ids.cpu_ptr, pos, B * sizeof(uint32_t));
        std::memcpy(s_slot_ids.cpu_ptr, slots, B * sizeof(uint32_t));
        uint32_t max_vis = 0;
        for (uint32_t i = 0; i < B; ++i) max_vis = std::max(max_vis, pos[i] + 1u);
        run_target_forward(B, max_vis, compute_all_logits, gather_full_logits, false, cand_temp);
    }

    // ========================================================================
    // Rank-0 ZERO-RDMA Single-CB 4-bit MTP Drafting (K tokens in 1 Metal CB!)
    // ========================================================================
    void enc_mtp_layer_q4(uint32_t R, uint32_t max_vis, uint64_t h_in_addr, uint64_t toks_addr, uint64_t pos_addr, uint64_t slots_addr) {
        const auto& c = weights.cfg;
        const auto& M = weights.mtp_layer;
        const uint32_t H = c.hidden_size;
        const float attn_scale = 1.0f / std::sqrt((float)(c.qk_nope_dim + c.qk_rope_dim));
        const float idx_wscale = 1.0f / std::sqrt((float)c.idx_heads * (float)c.idx_head_dim);

        // 1. MTP Norm+Concat (using 8-bit embed_tokens + h_in -> s_mtp_2h [R, 2*H]) -> eh_proj (Q4 [H, 2H]) -> s_mtp_h
        {
            MtpPrepParams pp{R, H, c.rms_norm_eps};
            mm_enc_set_pipeline(ctx, p_mtp_prep8);
            mm_argtable_set_addr(at, 0, toks_addr);
            mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
            mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
            mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
            mm_argtable_set_addr(at, 4, h_in_addr);
            mm_argtable_set_addr(at, 5, weights.mtp_enorm);
            mm_argtable_set_addr(at, 6, weights.mtp_hnorm);
            mm_argtable_set_addr(at, 7, s_mtp_2h.gpu_addr);
            mm_argtable_set_addr(at, 8, mm_push_constants(ctx, &pp, sizeof(pp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        enc_mlx4_linear(s_mtp_2h.gpu_addr, weights.mtp_eh_proj, 0, s_mtp_h.gpu_addr, R, 1u);
        mm_enc_barrier(ctx);

        // 2. Attention (64 full heads, Q4)
        enc_rms(s_mtp_h.gpu_addr, M.input_norm, s_mtp_norm_out.gpu_addr, R, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);
        enc_mlx4_linear(s_mtp_norm_out.gpu_addr, M.x_proj, 0, s_mtp_x_proj.gpu_addr, R, 1u);
        mm_enc_barrier(ctx);

        uint32_t kv_i = c.num_layers;
        uint32_t idx_i = (uint32_t)M.indexer_slot;
        {
            MlaPrepParams mp{R, 2784u, kv_slot_stride, idx_slot_stride, 1u, c.mla_eps};
            mm_enc_set_pipeline(ctx, p_mla_prep_q4);
            mm_argtable_set_addr(at, 0, s_mtp_x_proj.gpu_addr);
            mm_argtable_set_addr(at, 1, M.q_a_norm);
            mm_argtable_set_addr(at, 2, M.kv_a_norm);
            mm_argtable_set_addr(at, 3, M.idx_k_norm_w);
            mm_argtable_set_addr(at, 4, M.idx_k_norm_b);
            mm_argtable_set_addr(at, 5, s_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 6, pos_addr);
            mm_argtable_set_addr(at, 7, slots_addr);
            mm_argtable_set_addr(at, 8, s_qr.gpu_addr);
            mm_argtable_set_addr(at, 9, kv_caches[kv_i].gpu_addr);
            mm_argtable_set_addr(at, 10, idx_k_caches[idx_i].gpu_addr);
            mm_argtable_set_addr(at, 11, mm_push_constants(ctx, &mp, sizeof(mp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, R, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }

        bool run_sparse = (max_vis > c.idx_topk);
        enc_mlx4_linear(s_qr.gpu_addr, M.q_b_proj, 0, s_q_full.gpu_addr, R, 1u, at);
        if (run_sparse) enc_mlx4_linear(s_qr.gpu_addr, M.idx_wq_b, 0, s_idx_q.gpu_addr, R, 1u, at2);
        mm_enc_barrier(ctx);

        {
            MlaHeadProjParams hp{R};
            uint64_t hpa = mm_push_constants(ctx, &hp, sizeof(hp));
            mm_argtable_set_addr(at, 0, s_q_full.gpu_addr);
            mm_argtable_set_addr(at, 1, M.embed_q.w); mm_argtable_set_addr(at, 2, M.embed_q.s); mm_argtable_set_addr(at, 3, M.embed_q.b);
            mm_argtable_set_addr(at, 4, s_inv_freq.gpu_addr);
            mm_argtable_set_addr(at, 5, pos_addr);
            mm_argtable_set_addr(at, 6, s_q_lat.gpu_addr);
            mm_argtable_set_addr(at, 7, hpa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_set_pipeline(ctx, (R <= 4u) ? p_mla_absorb4_dec : p_mla_absorb4_dec_hi);
            mm_enc_dispatch_tg(ctx, 2048u, 1, 1, 128, 1, 1);
        }
        if (run_sparse) {
            IdxQRopeParams qrp{R};
            mm_enc_set_pipeline(ctx, p_mla_idx_qrope);
            mm_argtable_set_addr(at2, 0, s_idx_q.gpu_addr); mm_argtable_set_addr(at2, 1, s_inv_freq.gpu_addr);
            mm_argtable_set_addr(at2, 2, pos_addr); mm_argtable_set_addr(at2, 3, mm_push_constants(ctx, &qrp, sizeof(qrp)));
            mm_enc_set_argtable(ctx, at2);
            mm_enc_dispatch_tg(ctx, c.idx_heads, R, 1, 32, 1, 1);
            mm_enc_barrier(ctx);

            IdxScoreParams sp{R, 0u, 2784u, idx_slot_stride, ecfg.max_ctx, 2752u, idx_wscale};
            mm_enc_set_pipeline(ctx, p_mla_idx_score);
            mm_argtable_set_addr(at2, 0, s_idx_q.gpu_addr); mm_argtable_set_addr(at2, 1, s_mtp_x_proj.gpu_addr);
            mm_argtable_set_addr(at2, 2, idx_k_caches[idx_i].gpu_addr); mm_argtable_set_addr(at2, 3, pos_addr);
            mm_argtable_set_addr(at2, 4, slots_addr); mm_argtable_set_addr(at2, 5, s_idx_scores.gpu_addr);
            mm_argtable_set_addr(at2, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx, at2);
            mm_enc_dispatch_tg(ctx, (max_vis + 63u) >> 6, R, 1, 128, 1, 1);
            mm_enc_barrier(ctx);

            IdxTopkParams tp{R, 0u, ecfg.max_ctx, c.idx_topk};
            mm_enc_set_pipeline(ctx, p_mla_idx_topk);
            mm_argtable_set_addr(at2, 0, s_idx_scores.gpu_addr); mm_argtable_set_addr(at2, 1, pos_addr);
            mm_argtable_set_addr(at2, 2, s_idx_sel.gpu_addr); mm_argtable_set_addr(at2, 3, mm_push_constants(ctx, &tp, sizeof(tp)));
            mm_enc_set_argtable(ctx, at2);
            mm_enc_dispatch_tg(ctx, R, 1, 1, 256, 1, 1);
        }
        mm_enc_barrier(ctx);

        {
            uint32_t eff_kv = std::min(max_vis, c.idx_topk);
            if (eff_kv <= 256u) {
                MlaSdpaSplitParams sp{R, kv_slot_stride, c.idx_topk, 1u, 64u, attn_scale};
                mm_enc_set_pipeline(ctx, p_mla_sdpa_direct);
                mm_argtable_set_addr(at, 0, s_q_lat.gpu_addr); mm_argtable_set_addr(at, 1, kv_caches[kv_i].gpu_addr);
                mm_argtable_set_addr(at, 2, s_idx_sel.gpu_addr); mm_argtable_set_addr(at, 3, pos_addr);
                mm_argtable_set_addr(at, 4, slots_addr); mm_argtable_set_addr(at, 5, s_o_lat.gpu_addr);
                mm_argtable_set_addr(at, 6, mm_push_constants(ctx, &sp, sizeof(sp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64u, R, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            } else {
                uint32_t ns = (eff_kv >= 1024u) ? 16u : 8u;
                MlaSdpaSplitParams sp{R, kv_slot_stride, c.idx_topk, ns, 64u, attn_scale};
                uint64_t spa = mm_push_constants(ctx, &sp, sizeof(sp));
                mm_enc_set_pipeline(ctx, p_mla_sdpa_split);
                mm_argtable_set_addr(at, 0, s_q_lat.gpu_addr); mm_argtable_set_addr(at, 1, kv_caches[kv_i].gpu_addr);
                mm_argtable_set_addr(at, 2, s_idx_sel.gpu_addr); mm_argtable_set_addr(at, 3, pos_addr);
                mm_argtable_set_addr(at, 4, slots_addr); mm_argtable_set_addr(at, 5, s_sdpa_part_o.gpu_addr);
                mm_argtable_set_addr(at, 6, s_sdpa_part_m.gpu_addr); mm_argtable_set_addr(at, 7, s_sdpa_part_l.gpu_addr);
                mm_argtable_set_addr(at, 8, spa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64u, ns, R, 128, 1, 1);
                mm_enc_barrier(ctx);

                mm_enc_set_pipeline(ctx, p_mla_sdpa_comb);
                mm_argtable_set_addr(at, 0, s_sdpa_part_o.gpu_addr); mm_argtable_set_addr(at, 1, s_sdpa_part_m.gpu_addr);
                mm_argtable_set_addr(at, 2, s_sdpa_part_l.gpu_addr); mm_argtable_set_addr(at, 3, s_o_lat.gpu_addr);
                mm_argtable_set_addr(at, 4, spa);
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 64u, R, 1, 128, 1, 1);
                mm_enc_barrier(ctx);
            }
        }

        {
            MlaHeadProjParams hp{R};
            mm_argtable_set_addr(at, 0, s_o_lat.gpu_addr);
            mm_argtable_set_addr(at, 1, M.unembed_out.w); mm_argtable_set_addr(at, 2, M.unembed_out.s); mm_argtable_set_addr(at, 3, M.unembed_out.b);
            mm_argtable_set_addr(at, 4, s_attn_out.gpu_addr); mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &hp, sizeof(hp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_set_pipeline(ctx, (R <= 4u) ? p_mla_unembed4_dec : p_mla_unembed4_dec_hi);
            mm_enc_dispatch_tg(ctx, 1024u, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        }
        enc_mlx4_linear(s_attn_out.gpu_addr, M.o_proj, s_mtp_h.gpu_addr, s_mtp_h.gpu_addr, R, 3u); // add residual!
        mm_enc_barrier(ctx);

        // 3. MoE (256E x 2048, Q4) -> s_mtp_h += routed + shared -> shared_head_norm -> s_mtp_norm_out
        enc_rms(s_mtp_h.gpu_addr, M.post_norm, s_mtp_norm_out.gpu_addr, R, H, c.rms_norm_eps);
        mm_enc_barrier(ctx);

        {
            Bf16GemvParams rp{R, c.n_routed_experts, H};
            mm_argtable_set_addr(at, 0, s_mtp_norm_out.gpu_addr); mm_argtable_set_addr(at, 1, M.moe_gate_w);
            mm_argtable_set_addr(at, 2, s_router_logits.gpu_addr); mm_argtable_set_addr(at, 3, mm_push_constants(ctx, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx, at);
            if (R <= 4u) {
                mm_enc_set_pipeline(ctx, p_router_splitk);
                mm_enc_dispatch_tg(ctx, c.n_routed_experts, R, 1, 128, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx, p_router_mb);
                mm_enc_dispatch_tg(ctx, (c.n_routed_experts + 7u) >> 3, (R + 7u) >> 3, 1, 128, 1, 1);
            }
            enc_mlx4_linear(s_mtp_norm_out.gpu_addr, M.shared_gate_up, 0, s_sh_gu.gpu_addr, R, 1u, at2);
            mm_enc_barrier(ctx);
        }
        {
            if (R > 1u) {
                RouteDedupParams rdp{R, c.n_routed_experts, c.top_k, c.moe_inter_total >> 3, H >> 4, c.routed_scale};
                mm_enc_set_pipeline(ctx, p_route_dedup);
                mm_argtable_set_addr(at, 0, s_router_logits.gpu_addr); mm_argtable_set_addr(at, 1, M.moe_gate_bias);
                mm_argtable_set_addr(at, 2, s_u_exp.gpu_addr); mm_argtable_set_addr(at, 3, s_u_cnt.gpu_addr);
                mm_argtable_set_addr(at, 4, s_u_rows.gpu_addr); mm_argtable_set_addr(at, 5, s_u_slots.gpu_addr);
                mm_argtable_set_addr(at, 6, s_u_scores.gpu_addr); mm_argtable_set_addr(at, 7, s_u_num.gpu_addr);
                mm_argtable_set_addr(at, 8, s_ind_up.gpu_addr); mm_argtable_set_addr(at, 9, s_ind_dn.gpu_addr);
                mm_argtable_set_addr(at, 10, mm_push_constants(ctx, &rdp, sizeof(rdp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            } else {
                RouteSelParams rsp{R, c.n_routed_experts, c.top_k, c.routed_scale};
                mm_enc_set_pipeline(ctx, p_route_sel);
                mm_argtable_set_addr(at, 0, s_router_logits.gpu_addr); mm_argtable_set_addr(at, 1, M.moe_gate_bias);
                mm_argtable_set_addr(at, 2, s_route_idx.gpu_addr); mm_argtable_set_addr(at, 3, s_route_w.gpu_addr);
                mm_argtable_set_addr(at, 4, mm_push_constants(ctx, &rsp, sizeof(rsp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, R, 1, 1, 32, 1, 1);
            }

            SwigluFusedParams sp{R, c.moe_inter_total};
            mm_enc_set_pipeline(ctx, p_swiglu_fused);
            mm_argtable_set_addr(at2, 0, s_sh_gu.gpu_addr); mm_argtable_set_addr(at2, 1, s_sh_act.gpu_addr);
            mm_argtable_set_addr(at2, 2, mm_push_constants(ctx, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx, at2);
            mm_enc_dispatch_threads(ctx, c.moe_inter_total >> 2, R, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        enc_mlx4_linear(s_sh_act.gpu_addr, M.shared_down, 0, s_sh_out.gpu_addr, R, 1u, at2);

        if (R == 1u) {
            MoeDecParams mp{1u, H, c.moe_inter_total, c.top_k};
            uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
            mm_enc_set_pipeline(ctx, p_moe4_up_b1);
            mm_argtable_set_addr(at, 0, s_mtp_norm_out.gpu_addr);
            mm_argtable_set_addr(at, 1, M.sw_gate.w); mm_argtable_set_addr(at, 2, M.sw_gate.s); mm_argtable_set_addr(at, 3, M.sw_gate.b);
            mm_argtable_set_addr(at, 4, M.sw_up.w);   mm_argtable_set_addr(at, 5, M.sw_up.s);   mm_argtable_set_addr(at, 6, M.sw_up.b);
            mm_argtable_set_addr(at, 7, s_route_idx.gpu_addr); mm_argtable_set_addr(at, 8, s_moe_act.gpu_addr); mm_argtable_set_addr(at, 9, mpa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 8u * (c.moe_inter_total >> 3), 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_moe4_dn_b1);
            mm_argtable_set_addr(at, 0, s_moe_act.gpu_addr);
            mm_argtable_set_addr(at, 1, M.sw_down.w); mm_argtable_set_addr(at, 2, M.sw_down.s); mm_argtable_set_addr(at, 3, M.sw_down.b);
            mm_argtable_set_addr(at, 4, s_route_idx.gpu_addr); mm_argtable_set_addr(at, 5, s_route_w.gpu_addr);
            mm_argtable_set_addr(at, 6, s_moe_yslot.gpu_addr); mm_argtable_set_addr(at, 7, mpa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 8u * (H >> 4), 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx);
        } else {
            MoeDecParams mp{R, H, c.moe_inter_total, c.top_k};
            uint64_t mpa = mm_push_constants(ctx, &mp, sizeof(mp));
            mm_enc_set_pipeline(ctx, (R <= 4u) ? p_moe4_up_dedup : p_moe4_up_dedup_hi);
            mm_argtable_set_addr(at, 0, s_mtp_norm_out.gpu_addr);
            mm_argtable_set_addr(at, 1, M.sw_gate.w); mm_argtable_set_addr(at, 2, M.sw_gate.s); mm_argtable_set_addr(at, 3, M.sw_gate.b);
            mm_argtable_set_addr(at, 4, M.sw_up.w);   mm_argtable_set_addr(at, 5, M.sw_up.s);   mm_argtable_set_addr(at, 6, M.sw_up.b);
            mm_argtable_set_addr(at, 7, s_u_exp.gpu_addr); mm_argtable_set_addr(at, 8, s_u_cnt.gpu_addr);
            mm_argtable_set_addr(at, 9, s_u_rows.gpu_addr); mm_argtable_set_addr(at, 10, s_u_slots.gpu_addr);
            mm_argtable_set_addr(at, 11, s_u_num.gpu_addr); mm_argtable_set_addr(at, 12, s_moe_act.gpu_addr);
            mm_argtable_set_addr(at, 13, mpa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, s_ind_up.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx);

            mm_enc_set_pipeline(ctx, p_moe4_dn_dedup);
            mm_argtable_set_addr(at, 0, s_moe_act.gpu_addr);
            mm_argtable_set_addr(at, 1, M.sw_down.w); mm_argtable_set_addr(at, 2, M.sw_down.s); mm_argtable_set_addr(at, 3, M.sw_down.b);
            mm_argtable_set_addr(at, 4, s_u_exp.gpu_addr); mm_argtable_set_addr(at, 5, s_u_cnt.gpu_addr);
            mm_argtable_set_addr(at, 6, s_u_slots.gpu_addr); mm_argtable_set_addr(at, 7, s_u_scores.gpu_addr);
            mm_argtable_set_addr(at, 8, s_u_num.gpu_addr); mm_argtable_set_addr(at, 9, s_moe_yslot.gpu_addr);
            mm_argtable_set_addr(at, 10, mpa);
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg_indirect(ctx, s_ind_dn.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx);
        }

        // Fused combine + shared + residual add + shared_head_norm -> s_mtp_norm_out
        MoeCombNormParams cp{R, H, 1u, c.rms_norm_eps};
        mm_enc_set_pipeline(ctx, p_moe_comb_norm);
        mm_argtable_set_addr(at, 0, s_moe_yslot.gpu_addr);
        mm_argtable_set_addr(at, 1, s_sh_out.gpu_addr);
        mm_argtable_set_addr(at, 2, s_mtp_h.gpu_addr);
        mm_argtable_set_addr(at, 3, weights.mtp_norm);
        mm_argtable_set_addr(at, 4, s_mtp_norm_out.gpu_addr);
        mm_argtable_set_addr(at, 5, mm_push_constants(ctx, &cp, sizeof(cp)));
        mm_enc_set_argtable(ctx, at);
        mm_enc_dispatch_tg(ctx, R, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx);
    }

    // Move 37: KV-Only MTP Prompt Priming on Rank 0 (ZERO RDMA, skips Q/SDPA/MoE -> 10x faster, 100% exact KV!)
    void run_mtp_kv_prime_rank0(int slot, uint32_t N, const int32_t* toks, const uint32_t* pos, uint64_t h_in_base) {
        if (!weights.has_mtp || N == 0) return;
        const auto& c = weights.cfg;
        const auto& M = weights.mtp_layer;
        const uint32_t H = c.hidden_size;
        const uint32_t kv_i = c.num_layers;
        const uint32_t idx_i = (uint32_t)M.indexer_slot;
        constexpr uint32_t CH = 256u;

        // Reuse disjoint region of Pool A (+64 MiB, past s_pf_x 0..54 MiB) + Pool B (s_q_full) -> ZERO extra RAM!
        uint64_t buf_2h   = s_pf_y.gpu_addr + (64ull << 20);
        uint64_t buf_h    = buf_2h + (uint64_t)CH * (2u * H) * 2u;
        uint64_t buf_norm = buf_h + (uint64_t)CH * H * 2u;
        uint64_t buf_xp   = s_q_full.gpu_addr;

        at = at_ring[0]; at2 = at2_ring[0];
        mm_cmd_set_bank(ctx, M.bank);
        for (uint32_t off = 0; off < N; off += CH) {
            uint32_t R = std::min(CH, N - off);
            std::memcpy(s_tok_ids.cpu_ptr, toks + off, R * sizeof(int32_t));
            std::memcpy(s_pos_ids.cpu_ptr, pos + off, R * sizeof(uint32_t));
            uint32_t* si = (uint32_t*)s_slot_ids.cpu_ptr;
            for (uint32_t i = 0; i < R; ++i) si[i] = (uint32_t)slot;

            mm_cmd_begin(ctx);
            mm_enc_begin(ctx);
            {
                MtpPrepParams pp{R, H, c.rms_norm_eps};
                mm_enc_set_pipeline(ctx, p_mtp_prep8);
                mm_argtable_set_addr(at, 0, s_tok_ids.gpu_addr);
                mm_argtable_set_addr(at, 1, weights.embed_tokens.w);
                mm_argtable_set_addr(at, 2, weights.embed_tokens.s);
                mm_argtable_set_addr(at, 3, weights.embed_tokens.b);
                mm_argtable_set_addr(at, 4, h_in_base + (uint64_t)off * H * 2u);
                mm_argtable_set_addr(at, 5, weights.mtp_enorm);
                mm_argtable_set_addr(at, 6, weights.mtp_hnorm);
                mm_argtable_set_addr(at, 7, buf_2h);
                mm_argtable_set_addr(at, 8, mm_push_constants(ctx, &pp, sizeof(pp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, R, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx);
            }
            enc_mlx4_linear(buf_2h, weights.mtp_eh_proj, 0, buf_h, R, 1u);
            mm_enc_barrier(ctx);
            enc_rms(buf_h, M.input_norm, buf_norm, R, H, c.rms_norm_eps);
            mm_enc_barrier(ctx);
            enc_mlx4_linear(buf_norm, M.x_proj, 0, buf_xp, R, 1u);
            mm_enc_barrier(ctx);
            {
                MlaPrepParams mp{R, 2784u, kv_slot_stride, idx_slot_stride, 1u, c.mla_eps};
                mm_enc_set_pipeline(ctx, p_mla_prep_q4);
                mm_argtable_set_addr(at, 0, buf_xp);
                mm_argtable_set_addr(at, 1, M.q_a_norm);
                mm_argtable_set_addr(at, 2, M.kv_a_norm);
                mm_argtable_set_addr(at, 3, M.idx_k_norm_w);
                mm_argtable_set_addr(at, 4, M.idx_k_norm_b);
                mm_argtable_set_addr(at, 5, s_inv_freq.gpu_addr);
                mm_argtable_set_addr(at, 6, s_pos_ids.gpu_addr);
                mm_argtable_set_addr(at, 7, s_slot_ids.gpu_addr);
                mm_argtable_set_addr(at, 8, s_qr.gpu_addr);
                mm_argtable_set_addr(at, 9, kv_caches[kv_i].gpu_addr);
                mm_argtable_set_addr(at, 10, idx_k_caches[idx_i].gpu_addr);
                mm_argtable_set_addr(at, 11, mm_push_constants(ctx, &mp, sizeof(mp)));
                mm_enc_set_argtable(ctx, at);
                mm_enc_dispatch_tg(ctx, R, 1, 1, 256, 1, 1);
            }
            mm_enc_end(ctx);
            mm_cmd_submit_and_wait(ctx, nullptr);
        }
    }

    void run_mtp_draft_rank0(int slot, uint32_t K, int32_t* out_drafts, float* out_probs) {
        auto& st = streams[slot];
        const auto& c = weights.cfg;
        const uint32_t H = c.hidden_size;
        const uint32_t pend = st.mtp_pend_n;
        const uint32_t R0 = pend + 1u;

        // Pack [pend_h[0..pend-1], last_h] + tokens + positions into s_mtp_*
        uint8_t* h_dst = (uint8_t*)s_mtp_h_in.cpu_ptr;
        uint8_t* pend_src = (uint8_t*)s_mtp_pend_h.cpu_ptr + (size_t)slot * 16u * H * 2u;
        int32_t* t_dst = (int32_t*)s_mtp_toks.cpu_ptr;
        uint32_t* p_dst = (uint32_t*)s_mtp_pos.cpu_ptr;
        uint32_t* s_dst = (uint32_t*)s_mtp_slots.cpu_ptr;

        for (uint32_t i = 0; i < pend; ++i) {
            std::memcpy(h_dst + (size_t)i * H * 2u, pend_src + (size_t)i * H * 2u, H * 2u);
            t_dst[i] = st.mtp_pend_toks[i];
            p_dst[i] = st.mtp_pend_pos[i];
            s_dst[i] = (uint32_t)slot;
        }
        std::memcpy(h_dst + (size_t)pend * H * 2u,
                    (uint8_t*)s_mtp_last_h.cpu_ptr + (size_t)slot * H * 2u, H * 2u);
        t_dst[pend] = st.last_tok;
        p_dst[pend] = (st.pos > 0) ? (st.pos - 1u) : 0u;
        s_dst[pend] = (uint32_t)slot;
        st.mtp_pend_n = 0;

        // Single Metal CB on mtp_layer.bank (Bank 0 in single-bank mode -> ZERO bank switch, ZERO RDMA!)
        at = at_ring[0]; at2 = at2_ring[0];
        mm_cmd_set_bank(ctx, weights.mtp_layer.bank);
        mm_cmd_begin(ctx);
        mm_enc_begin(ctx);
        for (uint32_t k = 0; k < K; ++k) {
            uint32_t R = (k == 0) ? R0 : 1u;
            uint32_t cur_pos = (st.pos > 0 ? st.pos - 1u : 0u) + k;
            enc_mtp_layer_q4(R, cur_pos + 1u, s_mtp_h_in.gpu_addr, s_mtp_toks.gpu_addr, s_mtp_pos.gpu_addr, s_mtp_slots.gpu_addr);
            // Full 154,880-vocab 8-bit lm_head on last row (0 OOV misses, ZERO RDMA!)
            uint64_t norm_last = s_mtp_norm_out.gpu_addr + (uint64_t)(R - 1u) * H * 2u;
            enc_mlx8_linear(norm_last, weights.lm_head_full, 0, s_logits.gpu_addr, 1u, 0u);
            mm_enc_barrier(ctx);
            enc_argmax(s_logits.gpu_addr, 1u, c.vocab_size, true);
            mm_enc_barrier(ctx);

            // GPU-side chain prep: record draft_toks[k] & draft_probs[k] and set next step's (tok, pos, h_in)!
            MtpChainPrepParams cp{k, cur_pos + 1u, (uint32_t)slot, R - 1u, H, 0u, c.vocab_size, 0u, c.vocab_size};
            mm_enc_set_pipeline(ctx, p_mtp_chain_prep_prob);
            mm_argtable_set_addr(at, 0, s_am_out.gpu_addr);
            mm_argtable_set_addr(at, 1, s_am_prob.gpu_addr);
            mm_argtable_set_addr(at, 2, s_mtp_norm_out.gpu_addr);
            mm_argtable_set_addr(at, 3, s_mtp_draft_toks.gpu_addr);
            mm_argtable_set_addr(at, 4, s_mtp_draft_probs.gpu_addr);
            mm_argtable_set_addr(at, 5, s_mtp_toks.gpu_addr);
            mm_argtable_set_addr(at, 6, s_mtp_pos.gpu_addr);
            mm_argtable_set_addr(at, 7, s_mtp_slots.gpu_addr);
            mm_argtable_set_addr(at, 8, s_mtp_h_in.gpu_addr);
            mm_argtable_set_addr(at, 9, mm_push_constants(ctx, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx, at);
            mm_enc_dispatch_tg(ctx, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx);
        }
        mm_enc_end(ctx);
        mm_cmd_submit_and_wait(ctx, nullptr);

        std::memcpy(out_drafts, s_mtp_draft_toks.cpu_ptr, K * sizeof(int32_t));
        std::memcpy(out_probs, s_mtp_draft_probs.cpu_ptr, K * sizeof(float));
    }

    static void build_sparse_dist_from_cands(const int32_t* ids, const float* vals, uint32_t n, float mx,
                                             const SampleParams& sp, SparseDist& out) {
        out.ids.clear();
        out.probs.clear();
        if (n == 0u) { out.ids.push_back(0); out.probs.push_back(1.0f); return; }
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(n);
        for (uint32_t i = 0; i < n; ++i) cand.emplace_back(vals[i], ids[i]);
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        });
        if (sp.top_k > 0 && (size_t)sp.top_k < cand.size()) cand.resize((size_t)sp.top_k);
        float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        double sum = 0.0;
        std::vector<float> exps(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            float e = std::exp((cand[i].first - mx) * inv_t);
            exps[i] = e;
            sum += e;
        }
        float inv_s = (float)(1.0 / std::max(sum, 1e-30));
        size_t keep = cand.size();
        if (sp.top_p < 0.9999f) {
            float cum = 0.0f;
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += exps[i] * inv_s;
                if (cum >= sp.top_p) { keep = i + 1; break; }
            }
        }
        double sum2 = 0.0;
        for (size_t i = 0; i < keep; ++i) sum2 += exps[i];
        float inv_s2 = (float)(1.0 / std::max(sum2, 1e-30));
        out.ids.reserve(keep);
        out.probs.reserve(keep);
        for (size_t i = 0; i < keep; ++i) {
            out.ids.push_back(cand[i].second);
            out.probs.push_back(exps[i] * inv_s2);
        }
    }

    int32_t pick_token_from_last_forward(uint32_t row, const SampleParams& sp, SplitMix64& rng, bool full_logits_available) {
        if (sp.temperature <= 1e-5f || !full_logits_available) {
            return last_global_argmax[row];
        }
        SparseDist dist;
        if (row < target_cand_valid.size() && target_cand_valid[row]) {
            build_sparse_dist_from_cands(target_cand_ids[row].data(), target_cand_vals[row].data(),
                                         (uint32_t)target_cand_ids[row].size(), target_cand_max[row], sp, dist);
            return dist.sample(rng);
        }
        const uint32_t V = weights.cfg.vocab_size;
        const float* lg = (const float*)s_logits.cpu_ptr + (size_t)row * V;
        std::vector<std::pair<float, int32_t>> scratch;
        build_filtered_dist(lg, V, sp, dist, scratch);
        return dist.sample(rng);
    }

    float compute_filtered_prob_row(uint32_t row, const SampleParams& sp, int32_t tok, SparseDist& out_dist) const {
        if (row < target_cand_valid.size() && target_cand_valid[row]) {
            build_sparse_dist_from_cands(target_cand_ids[row].data(), target_cand_vals[row].data(),
                                         (uint32_t)target_cand_ids[row].size(), target_cand_max[row], sp, out_dist);
        } else {
            const uint32_t V = weights.cfg.vocab_size;
            const float* lg = (const float*)s_logits.cpu_ptr + (size_t)row * V;
            std::vector<std::pair<float, int32_t>> scratch;
            build_filtered_dist(lg, V, sp, out_dist, scratch);
        }
        for (size_t i = 0; i < out_dist.ids.size(); ++i) {
            if (out_dist.ids[i] == tok) return out_dist.probs[i];
        }
        return 0.0f;
    }

    static int32_t sample_residual_without(const SparseDist& dist, int32_t exclude_tok, SplitMix64& rng) {
        double sum = 0.0;
        for (size_t i = 0; i < dist.ids.size(); ++i) {
            if (dist.ids[i] != exclude_tok) sum += dist.probs[i];
        }
        if (sum <= 1e-12) return dist.ids.empty() ? 0 : dist.ids[0];
        double u = (double)rng.next_f32() * sum, acc = 0.0;
        int32_t last_ok = dist.ids[0];
        for (size_t i = 0; i < dist.ids.size(); ++i) {
            if (dist.ids[i] == exclude_tok) continue;
            last_ok = dist.ids[i];
            acc += dist.probs[i];
            if (u <= acc) return dist.ids[i];
        }
        return last_ok;
    }

    static float compute_filtered_prob(const float* logits, uint32_t V, const SampleParams& sp,
                                       int32_t tok, std::vector<float>& out_probs) {
        out_probs.assign(V, 0.0f);
        float inv_t = 1.0f / std::max(sp.temperature, 1e-5f);
        float mx = -1e30f;
        for (uint32_t i = 0; i < V; ++i) mx = std::max(mx, logits[i]);
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(256);
        float cut = mx - 25.0f * sp.temperature;
        for (uint32_t i = 0; i < V; ++i) {
            if (logits[i] >= cut) cand.emplace_back(logits[i], i);
        }
        if (cand.empty()) { out_probs[0] = 1.0f; return (tok == 0) ? 1.0f : 0.0f; }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        if (sp.top_k > 0 && (size_t)sp.top_k < cand.size()) cand.resize((size_t)sp.top_k);
        double sum = 0.0;
        std::vector<float> exps(cand.size());
        for (size_t i = 0; i < cand.size(); ++i) {
            float e = std::exp((cand[i].first - mx) * inv_t);
            exps[i] = e;
            sum += e;
        }
        float inv_s = (float)(1.0 / std::max(sum, 1e-30));
        float cum = 0.0f;
        size_t keep = cand.size();
        if (sp.top_p < 0.9999f) {
            for (size_t i = 0; i < cand.size(); ++i) {
                cum += exps[i] * inv_s;
                if (cum >= sp.top_p) { keep = i + 1; break; }
            }
        }
        double sum2 = 0.0;
        for (size_t i = 0; i < keep; ++i) sum2 += exps[i];
        float inv_s2 = (float)(1.0 / std::max(sum2, 1e-30));
        for (size_t i = 0; i < keep; ++i) out_probs[cand[i].second] = exps[i] * inv_s2;
        return ((uint32_t)tok < V) ? out_probs[(uint32_t)tok] : 0.0f;
    }

    static int32_t sample_from_unnorm(const std::vector<float>& probs, SplitMix64& rng) {
        double sum = 0.0;
        for (float v : probs) sum += v;
        if (sum <= 1e-12) return 0;
        double u = (double)rng.next_f32() * sum, acc = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            acc += probs[i];
            if (u <= acc) return (int32_t)i;
        }
        return (int32_t)(probs.size() - 1);
    }
};

} // namespace glm53
