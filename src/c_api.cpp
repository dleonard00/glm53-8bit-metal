#include "engine.hpp"
#include <cstring>

extern "C" {

void* glm53_create(const char* model_dir, const char* metallib_path, const char* mtp_dir,
                   uint32_t max_ctx, uint32_t max_slots,
                   int rank, int world_size,
                   const char* peer_ip, uint16_t rdma_port,
                   const char* dev0, const char* dev1, const char* dev2, const char* dev3) {
    auto* eng = new glm53::Glm53Engine();
    glm53::EngineConfig cfg;
    if (max_ctx > 0) cfg.max_ctx = max_ctx;
    if (max_slots > 0) cfg.max_slots = max_slots;
    if (!eng->init(model_dir, metallib_path, mtp_dir ? mtp_dir : "", cfg,
                   rank, world_size, peer_ip ? peer_ip : "192.168.0.1", rdma_port,
                   dev0 ? dev0 : "", dev1 ? dev1 : "", dev2 ? dev2 : "", dev3 ? dev3 : "")) {
        delete eng;
        return nullptr;
    }
    return eng;
}

void glm53_destroy(void* handle) {
    if (!handle) return;
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    eng->shutdown();
    delete eng;
}

int32_t glm53_prefill(void* handle, uint32_t slot, const int32_t* prompt_ids, uint32_t prompt_len,
                      float temperature, float top_p, int32_t top_k, uint64_t seed, uint32_t* out_cached_toks) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    glm53::SampleParams sp;
    sp.temperature = temperature;
    sp.top_p = top_p;
    sp.top_k = top_k;
    sp.seed = seed;
    return eng->prefill((int)slot, prompt_ids, prompt_len, sp, out_cached_toks);
}

void glm53_save_prefix(void* handle, uint32_t slot) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    eng->flush_pending_prefix_save((int)slot);
}

int glm53_decode_step(void* handle, uint32_t slot, int32_t* out_toks, int max_out, int k_override) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    uint32_t saved_k = eng->ecfg.mtp_k;
    if (k_override >= 0) eng->ecfg.mtp_k = (uint32_t)k_override;
    int n = eng->step_single((int)slot, out_toks, max_out);
    eng->ecfg.mtp_k = saved_k;
    return n;
}

int glm53_decode_batch_mtp(void* handle, const uint32_t* slots, uint32_t n_active,
                           int32_t* out_toks_flat, int* out_counts) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    int sls[4];
    for (uint32_t i = 0; i < n_active && i < 4u; ++i) sls[i] = (int)slots[i];
    int32_t tmp[32];
    eng->step_batch(sls, (int)n_active, tmp, out_counts);
    for (uint32_t i = 0; i < n_active; ++i) {
        for (int j = 0; j < 4; ++j) {
            out_toks_flat[4 * i + j] = (j < out_counts[i]) ? tmp[8 * i + j] : -1;
        }
    }
    return 0;
}

void glm53_get_stats(void* handle, uint64_t* out6) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    out6[0] = eng->stats.total_steps;
    out6[1] = eng->stats.total_tokens;
    out6[2] = eng->stats.mtp_drafted;
    out6[3] = eng->stats.mtp_accepted;
    out6[4] = eng->stats.prefix_hits;
    out6[5] = eng->stats.prefix_saved_toks;
}

void glm53_reset_stats(void* handle) {
    auto* eng = static_cast<glm53::Glm53Engine*>(handle);
    eng->stats = {};
}

uint32_t glm53_vocab_size(void* handle) {
    return static_cast<glm53::Glm53Engine*>(handle)->weights.cfg.vocab_size;
}

uint32_t glm53_max_ctx(void* handle) {
    return static_cast<glm53::Glm53Engine*>(handle)->ecfg.max_ctx;
}

int glm53_has_mtp(void* handle) {
    return static_cast<glm53::Glm53Engine*>(handle)->weights.has_mtp ? 1 : 0;
}

} // extern "C"
