#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    int rank = 0, world_size = 2;
    bool worker_mode = false;
    bool micro_bench = false;
    bool diag78 = false;
    bool pf_bench = false;
    uint32_t max_ctx = 524288;
    uint32_t max_slots = 16;
    uint16_t rdma_port = 52565;
    int max_new = 32;
    std::string model_dir = "models/GLM-5.3-MLX-8bit";
    std::string mtp_dir;
    std::string metallib = "build/glm53_8bit.metallib";
    std::string peer_ip = "192.168.0.1";
    std::string dev0 = "rdma_en13", dev1 = "rdma_en4", dev2 = "rdma_en3", dev3 = "rdma_en2";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--rank") rank = std::atoi(next().c_str());
        else if (a == "--world-size") world_size = std::atoi(next().c_str());
        else if (a == "--worker") worker_mode = true;
        else if (a == "--model") model_dir = next();
        else if (a == "--mtp-dir") mtp_dir = next();
        else if (a == "--metallib") metallib = next();
        else if (a == "--max-ctx") max_ctx = (uint32_t)std::atoi(next().c_str());
        else if (a == "--slots") max_slots = (uint32_t)std::atoi(next().c_str());
        else if (a == "--peer-ip") peer_ip = next();
        else if (a == "--rdma-port") rdma_port = (uint16_t)std::atoi(next().c_str());
        else if (a == "--dev0") dev0 = next();
        else if (a == "--dev1") dev1 = next();
        else if (a == "--dev2") dev2 = next();
        else if (a == "--dev3") dev3 = next();
        else if (a == "--max-new") max_new = std::atoi(next().c_str());
        else if (a == "--micro") micro_bench = true;
        else if (a == "--diag78") diag78 = true;
        else if (a == "--pf-bench") pf_bench = true;
    }

    glm53::Glm53Engine eng;
    glm53::EngineConfig cfg;
    cfg.max_ctx = max_ctx;
    cfg.max_slots = max_slots;

    auto t0 = std::chrono::steady_clock::now();
    if (!eng.init(model_dir, metallib, mtp_dir, cfg, rank, world_size, peer_ip, rdma_port, dev0, dev1, dev2, dev3)) {
        fprintf(stderr, "[test r%d] init failed\n", rank);
        return 1;
    }
    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[test r%d] init done in %.2fs\n", rank, load_s);

    if (diag78) {
        if (rank == 0) {
            const uint32_t NL = eng.weights.cfg.num_layers;
            const uint32_t H = eng.weights.cfg.hidden_size;
            auto bench78_1cb = [&](const char* name, double tot_mb, auto fn) {
                auto run = [&]() {
                    mm_cmd_set_bank(eng.ctx, 0); mm_cmd_begin(eng.ctx); mm_enc_begin(eng.ctx);
                    for (uint32_t l = 0; l < NL; ++l) { fn(l); mm_enc_barrier(eng.ctx); }
                    mm_enc_end(eng.ctx); mm_cmd_submit_and_wait(eng.ctx, nullptr);
                };
                run();
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 2; ++it) run();
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 2.0;
                printf("[DIAG78 1CB] %-22s: %6.2f ms (%6.1f us/L) | %5.0f GB/s\n", name, ms, ms * 1000.0 / NL, tot_mb / ms);
            };
            bench78_1cb("x_proj B=1 (4r)",   NL * 17.13, [&](uint32_t l) { eng.enc_mlx8_linear(eng.s_norm.gpu_addr, eng.weights.layers[l].x_proj, 0, eng.s_x_proj.gpu_addr, 1u, 1u); });
            bench78_1cb("q_b_proj B=1 (16r)",NL * 17.83, [&](uint32_t l) { eng.enc_mlx8_linear(eng.s_qr.gpu_addr, eng.weights.layers[l].q_b_proj, 0, eng.s_q_full.gpu_addr, 1u, 1u); });
            bench78_1cb("o_proj B=1 (16r)",  NL * 53.48, [&](uint32_t l) { eng.enc_mlx8_linear(eng.s_attn_out.gpu_addr, eng.weights.layers[l].o_proj, 0, eng.s_partial.gpu_addr, 1u, 1u); });
            bench78_1cb("o_proj B=4 (2r)",   NL * 53.48, [&](uint32_t l) { eng.enc_mlx8_linear(eng.s_attn_out.gpu_addr, eng.weights.layers[l].o_proj, 0, eng.s_partial.gpu_addr, 4u, 1u); });
            bench78_1cb("x_proj B=4 (1r)",   NL * 17.13, [&](uint32_t l) { eng.enc_mlx8_linear(eng.s_norm.gpu_addr, eng.weights.layers[l].x_proj, 0, eng.s_x_proj.gpu_addr, 4u, 1u); });
            bench78_1cb("q_b_proj B=4 (2r)", NL * 17.83, [&](uint32_t l) { eng.enc_mlx8_linear(eng.s_qr.gpu_addr, eng.weights.layers[l].q_b_proj, 0, eng.s_q_full.gpu_addr, 4u, 1u); });
            bench78_1cb("mla_absorb8 B=1",   NL *  3.34, [&](uint32_t l) {
                struct { uint32_t B; } hp{1u};
                mm_enc_set_pipeline(eng.ctx, eng.p_mla_absorb8_dec);
                mm_argtable_set_addr(eng.at, 0, eng.s_q_full.gpu_addr);
                mm_argtable_set_addr(eng.at, 1, eng.weights.layers[l].embed_q.w); mm_argtable_set_addr(eng.at, 2, eng.weights.layers[l].embed_q.s); mm_argtable_set_addr(eng.at, 3, eng.weights.layers[l].embed_q.b);
                mm_argtable_set_addr(eng.at, 4, eng.s_inv_freq.gpu_addr); mm_argtable_set_addr(eng.at, 5, eng.s_pos_ids.gpu_addr);
                mm_argtable_set_addr(eng.at, 6, eng.s_q_lat.gpu_addr); mm_argtable_set_addr(eng.at, 7, mm_push_constants(eng.ctx, &hp, sizeof(hp)));
                mm_enc_set_argtable(eng.ctx, eng.at);
                mm_enc_dispatch_tg(eng.ctx, 1024u, 1, 1, 128, 1, 1);
            });
            bench78_1cb("mla_unembed8 B=1",  NL *  4.46, [&](uint32_t l) {
                struct { uint32_t B; } hp{1u};
                mm_enc_set_pipeline(eng.ctx, eng.p_mla_unembed8_dec);
                mm_argtable_set_addr(eng.at, 0, eng.s_o_lat.gpu_addr);
                mm_argtable_set_addr(eng.at, 1, eng.weights.layers[l].unembed_out.w); mm_argtable_set_addr(eng.at, 2, eng.weights.layers[l].unembed_out.s); mm_argtable_set_addr(eng.at, 3, eng.weights.layers[l].unembed_out.b);
                mm_argtable_set_addr(eng.at, 4, eng.s_attn_out.gpu_addr); mm_argtable_set_addr(eng.at, 5, mm_push_constants(eng.ctx, &hp, sizeof(hp)));
                mm_enc_set_argtable(eng.ctx, eng.at);
                mm_enc_dispatch_tg(eng.ctx, 512u, 1, 1, 128, 1, 1);
            });
            uint32_t* ridx = (uint32_t*)eng.s_route_idx.cpu_ptr;
            for (int k = 0; k < 8; ++k) ridx[k] = k * 31;
            bench78_1cb("moe_up_b1 (75L)",   75 * 106.95, [&](uint32_t l) {
                const auto& L = eng.weights.layers[l]; if (!L.is_moe) return;
                struct { uint32_t R, H, N, topk; } mp{1u, H, eng.weights.cfg.moe_inter, 8u};
                mm_enc_set_pipeline(eng.ctx, eng.p_moe8_up_b1);
                mm_argtable_set_addr(eng.at, 0, eng.s_norm.gpu_addr);
                mm_argtable_set_addr(eng.at, 1, L.sw_gate.w); mm_argtable_set_addr(eng.at, 2, L.sw_gate.s); mm_argtable_set_addr(eng.at, 3, L.sw_gate.b);
                mm_argtable_set_addr(eng.at, 4, L.sw_up.w);   mm_argtable_set_addr(eng.at, 5, L.sw_up.s);   mm_argtable_set_addr(eng.at, 6, L.sw_up.b);
                mm_argtable_set_addr(eng.at, 7, eng.s_route_idx.gpu_addr); mm_argtable_set_addr(eng.at, 8, eng.s_moe_act.gpu_addr);
                mm_argtable_set_addr(eng.at, 9, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                mm_enc_set_argtable(eng.ctx, eng.at);
                mm_enc_dispatch_tg(eng.ctx, 8u * (eng.weights.cfg.moe_inter >> 3), 1, 1, 128, 1, 1);
            });
            bench78_1cb("moe_dn_b1 (75L)",   75 * 53.48, [&](uint32_t l) {
                const auto& L = eng.weights.layers[l]; if (!L.is_moe) return;
                struct { uint32_t R, H, N, topk; } mp{1u, H, eng.weights.cfg.moe_inter, 8u};
                mm_enc_set_pipeline(eng.ctx, eng.p_moe8_dn_b1);
                mm_argtable_set_addr(eng.at, 0, eng.s_moe_act.gpu_addr);
                mm_argtable_set_addr(eng.at, 1, L.sw_down.w); mm_argtable_set_addr(eng.at, 2, L.sw_down.s); mm_argtable_set_addr(eng.at, 3, L.sw_down.b);
                mm_argtable_set_addr(eng.at, 4, eng.s_route_idx.gpu_addr); mm_argtable_set_addr(eng.at, 5, eng.s_route_w.gpu_addr);
                mm_argtable_set_addr(eng.at, 6, eng.s_moe_yslot.gpu_addr); mm_argtable_set_addr(eng.at, 7, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                mm_enc_set_argtable(eng.ctx, eng.at);
                mm_enc_dispatch_tg(eng.ctx, 8u * (H >> 4), 1, 1, 128, 1, 1);
            });
            bench78_1cb("router_splitk B=1", 75 * 3.15, [&](uint32_t l) {
                const auto& L = eng.weights.layers[l]; if (!L.is_moe) return;
                struct { uint32_t B, N, K; } rp{1u, 256u, H};
                mm_enc_set_pipeline(eng.ctx, eng.p_router_splitk);
                mm_argtable_set_addr(eng.at, 0, eng.s_norm.gpu_addr); mm_argtable_set_addr(eng.at, 1, L.moe_gate_w);
                mm_argtable_set_addr(eng.at, 2, eng.s_router_logits.gpu_addr); mm_argtable_set_addr(eng.at, 3, mm_push_constants(eng.ctx, &rp, sizeof(rp)));
                mm_enc_set_argtable(eng.ctx, eng.at);
                mm_enc_dispatch_tg(eng.ctx, 256u, 1, 1, 128, 1, 1);
            });
        }
        if (eng.rdma) rdma_barrier(eng.rdma);
        eng.shutdown();
        return 0;
    }

    if (micro_bench) {
        setvbuf(stdout, nullptr, _IONBF, 0);
        // Pure RDMA micro-bench on BOTH ranks!
        const uint32_t H = eng.weights.cfg.hidden_size;
        if (eng.rdma) {
            uint16_t* p_cpu = (uint16_t*)rdma_send_buf(eng.rdma);
            uint16_t* h_cpu = (uint16_t*)eng.s_hidden.cpu_ptr;
            uint16_t* n_cpu = (uint16_t*)eng.s_norm.cpu_ptr;
            const uint16_t* nw = eng.weights.layers[0].post_norm_cpu;
            if (eng.rdma) rdma_barrier(eng.rdma);
            for (uint32_t B : {1u, 4u}) {
                for (int i = 0; i < 20; ++i)
                    rdma_allreduce_add_rmsnorm_bf16(eng.rdma, p_cpu, h_cpu, nw, n_cpu, B, H, 1e-5f, 0, B);
                if (eng.rdma) rdma_barrier(eng.rdma);
                auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < 200; ++i)
                    rdma_allreduce_add_rmsnorm_bf16(eng.rdma, p_cpu, h_cpu, nw, n_cpu, B, H, 1e-5f, 0, B);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
                if (rank == 0) printf("[MICRO] RDMA allreduce_add_rmsnorm B=%u (%u KiB): %.2f us (156x = %.2f ms)\n",
                                      B, B * H * 2 / 1024, us, us * 156.0 / 1000.0);
            }
        }
        uint64_t out_partial = eng.rdma_send_gpu[0] ? eng.rdma_send_gpu[0] : eng.s_partial.gpu_addr;
        if (rank == 0 || rank == 1) {
            // Pure GPU kernel bandwidths inside 1 CB (20x repeats -> 0 commit overhead!)
            const auto& L = eng.weights.layers[eng.weights.layers.size() - 1];
            auto bench_k = [&](const char* name, double mb, auto fn) {
                mm_cmd_set_bank(eng.ctx, L.bank); mm_cmd_begin(eng.ctx); mm_enc_begin(eng.ctx);
                fn(); mm_enc_end(eng.ctx); mm_cmd_submit_and_wait(eng.ctx, nullptr);
                auto t0 = std::chrono::steady_clock::now();
                mm_cmd_begin(eng.ctx); mm_enc_begin(eng.ctx);
                for (int r = 0; r < 20; ++r) { fn(); mm_enc_barrier(eng.ctx); }
                mm_enc_end(eng.ctx); mm_cmd_submit_and_wait(eng.ctx, nullptr);
                double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20.0;
                printf("[MICRO r%d] %-18s: %6.1f us | %5.0f GB/s (78x = %5.2f ms)\n", rank, name, us, mb * 1000.0 / us, us * 78.0 / 1000.0);
            };
            if (rank == 0) {
                bench_k("x_proj B=1",     17.13, [&]() { eng.enc_mlx8_linear(eng.s_norm.gpu_addr, L.x_proj, 0, eng.s_x_proj.gpu_addr, 1u, 1u); });
                bench_k("mla_prep_sep",    0.01, [&]() {
                    struct { uint32_t B, xs, kvs, idxs, hi; float eps; } mp{1u, 2624u, eng.kv_slot_stride, eng.idx_slot_stride, 1u, 1e-6f};
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_prep_sep);
                    mm_argtable_set_addr(eng.at, 0, eng.s_x_proj.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.s_idx_x.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, L.q_a_norm); mm_argtable_set_addr(eng.at, 3, L.kv_a_norm);
                    mm_argtable_set_addr(eng.at, 4, L.kv_a_norm); mm_argtable_set_addr(eng.at, 5, L.kv_a_norm);
                    mm_argtable_set_addr(eng.at, 6, eng.s_inv_freq.gpu_addr); mm_argtable_set_addr(eng.at, 7, eng.s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.s_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at, 9, eng.s_qr.gpu_addr);
                    mm_argtable_set_addr(eng.at, 10, eng.kv_caches[0].gpu_addr); mm_argtable_set_addr(eng.at, 11, eng.idx_k_caches[0].gpu_addr);
                    mm_argtable_set_addr(eng.at, 12, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1u, 1, 1, 256, 1, 1);
                });
                ((uint32_t*)eng.s_pos_ids.cpu_ptr)[0] = 32;
                ((uint32_t*)eng.s_slot_ids.cpu_ptr)[0] = 0;
                bench_k("mla_sdpa B=1",    0.05, [&]() {
                    struct { uint32_t B, kvs, topk, ns, nh; float sc; } sp{1u, eng.kv_slot_stride, 2048u, 1u, 32u, 0.0625f};
                    uint64_t spa = mm_push_constants(eng.ctx, &sp, sizeof(sp));
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_sdpa_split);
                    mm_argtable_set_addr(eng.at, 0, eng.s_q_lat.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.kv_caches[0].gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.s_idx_sel.gpu_addr); mm_argtable_set_addr(eng.at, 3, eng.s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.s_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at, 5, eng.s_sdpa_part_o.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.s_sdpa_part_m.gpu_addr); mm_argtable_set_addr(eng.at, 7, eng.s_sdpa_part_l.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, spa);
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 32u, 1u, 1u, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_sdpa_comb);
                    mm_argtable_set_addr(eng.at, 0, eng.s_sdpa_part_o.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.s_sdpa_part_m.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.s_sdpa_part_l.gpu_addr); mm_argtable_set_addr(eng.at, 3, eng.s_o_lat.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, spa);
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 32u, 1u, 1, 128, 1, 1);
                });
                bench_k("route_sel B=1",   0.01, [&]() {
                    struct { uint32_t B, ne, tk; float sc; } rsp{1u, 256u, 8u, 2.5f};
                    mm_enc_set_pipeline(eng.ctx, eng.p_route_sel);
                    mm_argtable_set_addr(eng.at, 0, eng.s_router_logits.gpu_addr); mm_argtable_set_addr(eng.at, 1, L.moe_gate_bias);
                    mm_argtable_set_addr(eng.at, 2, eng.s_route_idx.gpu_addr); mm_argtable_set_addr(eng.at, 3, eng.s_route_w.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, mm_push_constants(eng.ctx, &rsp, sizeof(rsp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1u, 1, 1, 32, 1, 1);
                });
                bench_k("swiglu B=1",      0.01, [&]() {
                    struct { uint32_t B, I; } sp{1u, 1024u};
                    mm_enc_set_pipeline(eng.ctx, eng.p_swiglu_fused);
                    mm_argtable_set_addr(eng.at, 0, eng.s_sh_gu.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.s_sh_act.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, mm_push_constants(eng.ctx, &sp, sizeof(sp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_threads(eng.ctx, 256u, 1u, 1, 256, 1, 1);
                });
                bench_k("moe_comb B=1",    0.20, [&]() {
                    struct { uint32_t R, H; } cp{1u, H};
                    mm_enc_set_pipeline(eng.ctx, eng.p_moe_comb_partial);
                    mm_argtable_set_addr(eng.at, 0, eng.s_moe_yslot.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.s_sh_out.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, out_partial); mm_argtable_set_addr(eng.at, 3, mm_push_constants(eng.ctx, &cp, sizeof(cp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, (H + 255u) >> 8, 1, 1, 256, 1, 1);
                });
                bench_k("FULL_ATTN_1L",   96.80, [&]() {
                    eng.enc_mlx8_linear(eng.s_norm.gpu_addr, L.x_proj, 0, eng.s_x_proj.gpu_addr, 1u, 1u);
                    mm_enc_barrier(eng.ctx);
                    struct { uint32_t B, xs, kvs, idxs, hi; float eps; } mp{1u, 2624u, eng.kv_slot_stride, eng.idx_slot_stride, 0u, 1e-6f};
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_prep_sep);
                    mm_argtable_set_addr(eng.at, 0, eng.s_x_proj.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.s_idx_x.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, L.q_a_norm); mm_argtable_set_addr(eng.at, 3, L.kv_a_norm);
                    mm_argtable_set_addr(eng.at, 4, L.kv_a_norm); mm_argtable_set_addr(eng.at, 5, L.kv_a_norm);
                    mm_argtable_set_addr(eng.at, 6, eng.s_inv_freq.gpu_addr); mm_argtable_set_addr(eng.at, 7, eng.s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.s_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at, 9, eng.s_qr.gpu_addr);
                    mm_argtable_set_addr(eng.at, 10, eng.kv_caches[0].gpu_addr); mm_argtable_set_addr(eng.at, 11, eng.idx_k_caches[0].gpu_addr);
                    mm_argtable_set_addr(eng.at, 12, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1u, 1, 1, 256, 1, 1);
                    mm_enc_barrier(eng.ctx);
                    eng.enc_mlx8_linear(eng.s_qr.gpu_addr, L.q_b_proj, 0, eng.s_q_full.gpu_addr, 1u, 1u);
                    mm_enc_barrier(eng.ctx);
                    struct { uint32_t B; } hp{1u};
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_absorb8_dec);
                    mm_argtable_set_addr(eng.at, 0, eng.s_q_full.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, L.embed_q.w); mm_argtable_set_addr(eng.at, 2, L.embed_q.s); mm_argtable_set_addr(eng.at, 3, L.embed_q.b);
                    mm_argtable_set_addr(eng.at, 4, eng.s_inv_freq.gpu_addr); mm_argtable_set_addr(eng.at, 5, eng.s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.s_q_lat.gpu_addr); mm_argtable_set_addr(eng.at, 7, mm_push_constants(eng.ctx, &hp, sizeof(hp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 1024u, 1, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                    struct { uint32_t B, kvs, topk, ns, nh; float sc; } sp{1u, eng.kv_slot_stride, 2048u, 1u, 32u, 0.0625f};
                    uint64_t spa = mm_push_constants(eng.ctx, &sp, sizeof(sp));
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_sdpa_split);
                    mm_argtable_set_addr(eng.at, 0, eng.s_q_lat.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.kv_caches[0].gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.s_idx_sel.gpu_addr); mm_argtable_set_addr(eng.at, 3, eng.s_pos_ids.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, eng.s_slot_ids.gpu_addr); mm_argtable_set_addr(eng.at, 5, eng.s_sdpa_part_o.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.s_sdpa_part_m.gpu_addr); mm_argtable_set_addr(eng.at, 7, eng.s_sdpa_part_l.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, spa);
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 32u, 1u, 1u, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_sdpa_comb);
                    mm_argtable_set_addr(eng.at, 0, eng.s_sdpa_part_o.gpu_addr); mm_argtable_set_addr(eng.at, 1, eng.s_sdpa_part_m.gpu_addr);
                    mm_argtable_set_addr(eng.at, 2, eng.s_sdpa_part_l.gpu_addr); mm_argtable_set_addr(eng.at, 3, eng.s_o_lat.gpu_addr);
                    mm_argtable_set_addr(eng.at, 4, spa);
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 32u, 1u, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                    mm_enc_set_pipeline(eng.ctx, eng.p_mla_unembed8_dec);
                    mm_argtable_set_addr(eng.at, 0, eng.s_o_lat.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, L.unembed_out.w); mm_argtable_set_addr(eng.at, 2, L.unembed_out.s); mm_argtable_set_addr(eng.at, 3, L.unembed_out.b);
                    mm_argtable_set_addr(eng.at, 4, eng.s_attn_out.gpu_addr); mm_argtable_set_addr(eng.at, 5, mm_push_constants(eng.ctx, &hp, sizeof(hp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 512u, 1, 1, 128, 1, 1);
                    mm_enc_barrier(eng.ctx);
                    eng.enc_mlx8_linear(eng.s_attn_out.gpu_addr, L.o_proj, 0, out_partial, 1u, 1u);
                });
            } else {
                bench_k("o_proj B=1 zcrd", 53.48, [&]() { eng.enc_mlx8_linear(eng.s_attn_out.gpu_addr, L.o_proj, 0, out_partial, 1u, 1u); });
            }
            if (L.is_moe) {
                uint32_t* ridx = (uint32_t*)eng.s_route_idx.cpu_ptr;
                for (int k = 0; k < 8; ++k) ridx[k] = k * 31;
                bench_k("router B=1", 3.15, [&]() {
                    struct { uint32_t B, N, K; } rp{1u, 256u, H};
                    mm_enc_set_pipeline(eng.ctx, eng.p_router_mb);
                    mm_argtable_set_addr(eng.at, 0, eng.s_norm.gpu_addr); mm_argtable_set_addr(eng.at, 1, L.moe_gate_w);
                    mm_argtable_set_addr(eng.at, 2, eng.s_router_logits.gpu_addr); mm_argtable_set_addr(eng.at, 3, mm_push_constants(eng.ctx, &rp, sizeof(rp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 32u, 1, 1, 128, 1, 1);
                });
                bench_k("sh_gu B=1", 13.37, [&]() { eng.enc_mlx8_linear(eng.s_norm.gpu_addr, L.shared_gate_up, 0, eng.s_sh_gu.gpu_addr, 1u, 1u); });
                bench_k("sh_dn B=1",  6.68, [&]() { eng.enc_mlx8_linear(eng.s_sh_act.gpu_addr, L.shared_down, 0, eng.s_sh_out.gpu_addr, 1u, 1u); });
                bench_k("moe_up_b1", 106.95, [&]() {
                    struct { uint32_t R, H, N, topk; } mp{1u, H, eng.weights.cfg.moe_inter, 8u};
                    mm_enc_set_pipeline(eng.ctx, eng.p_moe8_up_b1);
                    mm_argtable_set_addr(eng.at, 0, eng.s_norm.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, L.sw_gate.w); mm_argtable_set_addr(eng.at, 2, L.sw_gate.s); mm_argtable_set_addr(eng.at, 3, L.sw_gate.b);
                    mm_argtable_set_addr(eng.at, 4, L.sw_up.w);   mm_argtable_set_addr(eng.at, 5, L.sw_up.s);   mm_argtable_set_addr(eng.at, 6, L.sw_up.b);
                    mm_argtable_set_addr(eng.at, 7, eng.s_route_idx.gpu_addr);
                    mm_argtable_set_addr(eng.at, 8, eng.s_moe_act.gpu_addr);
                    mm_argtable_set_addr(eng.at, 9, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 8u * (eng.weights.cfg.moe_inter >> 3), 1, 1, 128, 1, 1);
                });
                bench_k("moe_dn_b1", 53.48, [&]() {
                    struct { uint32_t R, H, N, topk; } mp{1u, H, eng.weights.cfg.moe_inter, 8u};
                    mm_enc_set_pipeline(eng.ctx, eng.p_moe8_dn_b1);
                    mm_argtable_set_addr(eng.at, 0, eng.s_moe_act.gpu_addr);
                    mm_argtable_set_addr(eng.at, 1, L.sw_down.w); mm_argtable_set_addr(eng.at, 2, L.sw_down.s); mm_argtable_set_addr(eng.at, 3, L.sw_down.b);
                    mm_argtable_set_addr(eng.at, 4, eng.s_route_idx.gpu_addr);
                    mm_argtable_set_addr(eng.at, 5, eng.s_route_w.gpu_addr);
                    mm_argtable_set_addr(eng.at, 6, eng.s_moe_yslot.gpu_addr);
                    mm_argtable_set_addr(eng.at, 7, mm_push_constants(eng.ctx, &mp, sizeof(mp)));
                    mm_enc_set_argtable(eng.ctx, eng.at);
                    mm_enc_dispatch_tg(eng.ctx, 8u * (H >> 4), 1, 1, 128, 1, 1);
                });
            }
        }
        if (eng.rdma) rdma_barrier(eng.rdma);
        eng.shutdown();
        return 0;
    }

    if (worker_mode || rank == 1) {
        eng.run_worker_loop();
        eng.shutdown();
        return 0;
    }

    // Warmup 1 token on Rank 0 so cold JIT / page faults don't distort first benchmark!
    {
        int32_t wt = 154822;
        glm53::SampleParams wsp; wsp.temperature = 0.0f;
        eng.prefill(0, &wt, 1u, wsp);
        eng.reset_slot(0);
    }

    if (pf_bench) {
        glm53::SampleParams sp; sp.temperature = 0.0f;
        eng.ecfg.enable_prefix_cache = false;
        // 1. 4K Cold Prefill (4414 tokens) + 16-tok greedy output parity check
        std::vector<int32_t> p4k(4414);
        for (size_t i = 0; i < p4k.size(); ++i) p4k[i] = 1000 + (int32_t)((i * 2654435761u) % 50000u);
        p4k[0] = 154822; p4k[1] = 154824;
        eng.prof_attn_gpu = eng.prof_attn_rdma = eng.prof_moe_gpu = eng.prof_moe_rdma = eng.prof_lmh = eng.prof_mtp = 0.0;
        double ms4 = 0.0;
        int32_t t4_0 = eng.prefill(0, p4k.data(), (uint32_t)p4k.size(), sp, nullptr, &ms4);
        printf("[PF4K] %zu toks in %.1f ms = %.1f tok/s | first_tok=%d | attn_g=%.1f attn_r=%.1f moe_g=%.1f moe_r=%.1f lmh=%.1f\n",
               p4k.size(), ms4, (double)p4k.size() / (ms4 / 1000.0), t4_0,
               eng.prof_attn_gpu, eng.prof_attn_rdma, eng.prof_moe_gpu, eng.prof_moe_rdma, eng.prof_lmh);
        // Second 4K run (warm GPU clocks)
        eng.prof_attn_gpu = eng.prof_attn_rdma = eng.prof_moe_gpu = eng.prof_moe_rdma = eng.prof_lmh = eng.prof_mtp = 0.0;
        double ms4b = 0.0;
        int32_t t4_1 = eng.prefill(0, p4k.data(), (uint32_t)p4k.size(), sp, nullptr, &ms4b);
        printf("[PF4K_R2] %zu toks in %.1f ms = %.1f tok/s | first_tok=%d (match=%s) | attn_g=%.1f attn_r=%.1f moe_g=%.1f moe_r=%.1f lmh=%.1f\n",
               p4k.size(), ms4b, (double)p4k.size() / (ms4b / 1000.0), t4_1, (t4_0 == t4_1 ? "YES" : "NO"),
               eng.prof_attn_gpu, eng.prof_attn_rdma, eng.prof_moe_gpu, eng.prof_moe_rdma, eng.prof_lmh);
        // 2. 16K Cold Prefill (17675 tokens)
        std::vector<int32_t> p16k(17675);
        for (size_t i = 0; i < p16k.size(); ++i) p16k[i] = 1000 + (int32_t)((i * 2654435761u) % 50000u);
        p16k[0] = 154822; p16k[1] = 154824;
        eng.prof_attn_gpu = eng.prof_attn_rdma = eng.prof_moe_gpu = eng.prof_moe_rdma = eng.prof_lmh = eng.prof_mtp = 0.0;
        double ms16 = 0.0;
        int32_t t16 = eng.prefill(0, p16k.data(), (uint32_t)p16k.size(), sp, nullptr, &ms16);
        printf("[PF16K] %zu toks in %.1f ms = %.1f tok/s | first_tok=%d | attn_g=%.1f attn_r=%.1f moe_g=%.1f moe_r=%.1f lmh=%.1f\n",
               p16k.size(), ms16, (double)p16k.size() / (ms16 / 1000.0), t16,
               eng.prof_attn_gpu, eng.prof_attn_rdma, eng.prof_moe_gpu, eng.prof_moe_rdma, eng.prof_lmh);
        eng.reset_slot(0);
        eng.ecfg.enable_prefix_cache = true;
    }

    // Rank 0 quick bring-up benchmark (AR vs MTP exact parity!)
    // Exact GLM-5.3 chat template: "[gMASK]<sop><|system|>Reasoning Effort: Max<|user|>What is 17 * 23?<|assistant|><think>"
    std::vector<int32_t> prompt = {154822, 154824, 154826, 25062, 287, 29905, 371, 25, 7487, 154827, 3838, 374, 220, 99419, 353, 220, 99619, 30, 154828, 154841};
    glm53::SampleParams sp;
    sp.temperature = 0.0f;

    auto run_gen = [&](const char* label, uint32_t k) -> std::vector<int32_t> {
        eng.ecfg.mtp_k = k;
        eng.prof_attn_gpu = eng.prof_attn_rdma = eng.prof_moe_gpu = eng.prof_moe_rdma = eng.prof_lmh = eng.prof_mtp = 0.0;
        eng.stats.mtp_drafted = eng.stats.mtp_accepted = 0;
        uint32_t cached = 0; double pf_ms = 0;
        int32_t tok = eng.prefill(0, prompt.data(), (uint32_t)prompt.size(), sp, &cached, &pf_ms);
        eng.prof_attn_gpu = eng.prof_attn_rdma = eng.prof_moe_gpu = eng.prof_moe_rdma = eng.prof_lmh = eng.prof_mtp = 0.0;
        std::vector<int32_t> out = {tok};
        auto td0 = std::chrono::steady_clock::now();
        while ((int)out.size() < max_new) {
            int32_t buf[8];
            int n = eng.step_single(0, buf, std::min(8, max_new - (int)out.size()));
            if (n <= 0) break;
            for (int i = 0; i < n; ++i) out.push_back(buf[i]);
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        printf("[%s] pf=%.1fms | %zu toks in %.3fs = %.2f tok/s | acc=%llu/%llu (%.1f%%) | attn_g=%.1f attn_r=%.1f moe_g=%.1f moe_r=%.1f lmh=%.1f mtp=%.1f\n",
               label, pf_ms, out.size() - 1, dt, (double)(out.size() - 1) / std::max(dt, 1e-6),
               (unsigned long long)eng.stats.mtp_accepted, (unsigned long long)eng.stats.mtp_drafted,
               eng.stats.mtp_drafted ? (100.0 * (double)eng.stats.mtp_accepted / (double)eng.stats.mtp_drafted) : 0.0,
               eng.prof_attn_gpu, eng.prof_attn_rdma, eng.prof_moe_gpu, eng.prof_moe_rdma, eng.prof_lmh, eng.prof_mtp);
        printf("  toks:");
        for (size_t i = 0; i < std::min<size_t>(out.size(), 24); ++i) printf(" %d", out[i]);
        printf("\n");
        return out;
    };

    auto ar_toks = run_gen("AR_K0", 0);
    if (eng.weights.has_mtp) {
        auto mtp2_toks = run_gen("MTP_K2", 2);
        auto mtp3_toks = run_gen("MTP_K3", 3);
        auto mtp4_toks = run_gen("MTP_K4", 4);
        auto mtp5_toks = run_gen("MTP_K5", 5);
        auto mtp6_toks = run_gen("MTP_K6", 6);
        auto first_diff = [&](const std::vector<int32_t>& a, const std::vector<int32_t>& b) -> int {
            size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i) if (a[i] != b[i]) return (int)i;
            return (a.size() == b.size()) ? -1 : (int)n;
        };
        int d2 = first_diff(ar_toks, mtp2_toks), d3 = first_diff(ar_toks, mtp3_toks), d4 = first_diff(ar_toks, mtp4_toks);
        int d5 = first_diff(ar_toks, mtp5_toks), d6 = first_diff(ar_toks, mtp6_toks);
        printf("AR == MTP PARITY: K2=%s(%d) K3=%s(%d) K4=%s(%d) K5=%s(%d) K6=%s(%d) (%zu toks)\n",
               d2 < 0 ? "PASS" : "FAIL", d2, d3 < 0 ? "PASS" : "FAIL", d3, d4 < 0 ? "PASS" : "FAIL", d4,
               d5 < 0 ? "PASS" : "FAIL", d5, d6 < 0 ? "PASS" : "FAIL", d6, ar_toks.size());
    }
    eng.shutdown();
    return 0;
}
