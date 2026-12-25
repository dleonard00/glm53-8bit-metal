// ============================================================================
// glm53-8bit-http — Native C++20 Bare-Metal HTTP/1.1 + SSE Server for
// GLM-5.3-MLX-8bit Dual-Mac TP=2 (4-Rail TB5 RDMA + Zero-Disk RDMA MTP)
// Zero Python / Zero GIL / Zero ctypes in hot loop; O(1) BPE detokenizer;
// 256-entry Turn-Boundary LRU prompt sidecar; dedicated QOS_CLASS_USER_INTERACTIVE
// C++ GPU worker thread overlapped with per-connection SSE I/O threads.
// Supports OpenAI /v1/chat/completions, /v1/completions, /v1/models,
// Anthropic /v1/messages (NS+SSE), /health, and /stats.
// ============================================================================
#include "engine.hpp"
#include "bpe_detok.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace glm53;

static constexpr int32_t THINK_START_ID = 154841;
static constexpr int32_t THINK_END_ID   = 154842;

static inline bool is_eos_id(int32_t t) {
    return t == 154820 || t == 154827 || t == 154829;
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out.append("\\\""); break;
            case '\\': out.append("\\\\"); break;
            case '\b': out.append("\\b"); break;
            case '\f': out.append("\\f"); break;
            case '\n': out.append("\\n"); break;
            case '\r': out.append("\\r"); break;
            case '\t': out.append("\\t"); break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out.append(buf);
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

static std::string gen_hex_id(const char* prefix, size_t nhex) {
    static std::atomic<uint64_t> ctr{1};
    uint64_t x = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^
                 (ctr.fetch_add(1, std::memory_order_relaxed) * 0x9e3779b97f4a7c15ull);
    static const char hex[] = "0123456789abcdef";
    std::string s(prefix);
    for (size_t i = 0; i < nhex; ++i) {
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s.push_back(hex[(x * 0x2545F4914F6CDD1Dull >> 60) & 0xF]);
    }
    return s;
}

// ============================================================================
// Prompt-Only Tokenizer Helper Pipe (called ONCE per request before prefill!)
// ============================================================================
struct ParsedPrompt {
    bool ok = false;
    std::string error;
    std::vector<int32_t> ids;
    bool in_thinking = true;
    bool stream = false;
    int max_tokens = 1024;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    uint64_t seed = 42;
    std::vector<std::string> stop_strings;
};

class TokenizerClient {
public:
    pid_t pid_ = -1;
    int to_child_ = -1;
    int from_child_ = -1;
    FILE* from_fp_ = nullptr;
    std::mutex mu_;

    ~TokenizerClient() { stop(); }

    bool start(const std::string& py_bin, const std::string& helper_script, const std::string& model_dir) {
        int p_in[2], p_out[2];
        if (pipe(p_in) != 0 || pipe(p_out) != 0) return false;
        pid_t pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(p_in[0], STDIN_FILENO);
            dup2(p_out[1], STDOUT_FILENO);
            close(p_in[0]); close(p_in[1]);
            close(p_out[0]); close(p_out[1]);
            const char* argv[] = {py_bin.c_str(), helper_script.c_str(), model_dir.c_str(), nullptr};
            execv(py_bin.c_str(), (char* const*)argv);
            _exit(127);
        }
        close(p_in[0]);
        close(p_out[1]);
        pid_ = pid;
        to_child_ = p_in[1];
        from_child_ = p_out[0];
        from_fp_ = fdopen(from_child_, "r");
        if (!from_fp_) return false;
        char buf[256];
        if (!fgets(buf, sizeof(buf), from_fp_) || strncmp(buf, "READY", 5) != 0) {
            fprintf(stderr, "[http] tokenizer_helper failed to become READY\n");
            return false;
        }
        fprintf(stderr, "[http] Prompt tokenizer helper READY (pid=%d)\n", (int)pid_);
        return true;
    }

    void stop() {
        if (to_child_ >= 0) { close(to_child_); to_child_ = -1; }
        if (from_fp_) { fclose(from_fp_); from_fp_ = nullptr; from_child_ = -1; }
        if (pid_ > 0) {
            kill(pid_, SIGTERM);
            int st = 0;
            waitpid(pid_, &st, 0);
            pid_ = -1;
        }
    }

    static bool write_all(int fd, const char* data, size_t len) {
        size_t off = 0;
        while (off < len) {
            ssize_t w = ::write(fd, data + off, len - off);
            if (w <= 0) return false;
            off += (size_t)w;
        }
        return true;
    }

    ParsedPrompt parse_and_tokenize(const std::string& raw_body, const char* endpoint) {
        ParsedPrompt res;
        std::string line;
        line.reserve(raw_body.size() + 40);
        bool injected = false;
        for (char c : raw_body) {
            if (c == '\n' || c == '\r') {
                line.push_back(' ');
            } else {
                line.push_back(c);
                if (!injected && c == '{') {
                    line.append("\"_endpoint\":\"");
                    line.append(endpoint);
                    line.append("\",");
                    injected = true;
                }
            }
        }
        line.push_back('\n');

        std::string resp;
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (to_child_ < 0 || !from_fp_) { res.error = "tokenizer helper unavailable"; return res; }
            if (!write_all(to_child_, line.data(), line.size())) { res.error = "pipe write failed"; return res; }
            char* lbuf = nullptr;
            size_t cap = 0;
            ssize_t n = getline(&lbuf, &cap, from_fp_);
            if (n > 0) resp.assign(lbuf, (size_t)n);
            free(lbuf);
        }
        if (resp.empty()) { res.error = "empty tokenizer response"; return res; }

        if (resp.rfind("{\"error\":", 0) == 0) {
            res.error = resp;
            return res;
        }

        auto find_val = [&](const char* key) -> size_t {
            std::string pat = std::string("\"") + key + "\"";
            size_t p = resp.find(pat);
            if (p == std::string::npos) return std::string::npos;
            p = resp.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            ++p;
            BpeDetokenizer::skip_ws(resp, p);
            return p;
        };

        size_t p = find_val("ids");
        if (p == std::string::npos || resp[p] != '[') { res.error = "missing ids"; return res; }
        ++p;
        res.ids.reserve(std::max<size_t>(64u, (resp.size() - p) / 6u));
        while (p < resp.size()) {
            BpeDetokenizer::skip_ws(resp, p);
            if (p >= resp.size() || resp[p] == ']') break;
            if (resp[p] == ',') { ++p; continue; }
            char* endp = nullptr;
            long v = std::strtol(resp.c_str() + p, &endp, 10);
            if (!endp || endp == resp.c_str() + p) break;
            res.ids.push_back((int32_t)v);
            p = (size_t)(endp - resp.c_str());
        }
        if ((p = find_val("in_thinking")) != std::string::npos) res.in_thinking = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("stream")) != std::string::npos) res.stream = (resp.compare(p, 4, "true") == 0);
        if ((p = find_val("max_tokens")) != std::string::npos) res.max_tokens = std::max(1, (int)std::strtol(resp.c_str() + p, nullptr, 10));
        if ((p = find_val("temperature")) != std::string::npos) res.temperature = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_p")) != std::string::npos) res.top_p = std::strtof(resp.c_str() + p, nullptr);
        if ((p = find_val("top_k")) != std::string::npos) res.top_k = (int)std::strtol(resp.c_str() + p, nullptr, 10);
        if ((p = find_val("seed")) != std::string::npos && resp.compare(p, 4, "null") != 0) {
            res.seed = (uint64_t)std::strtoull(resp.c_str() + p, nullptr, 10);
        } else {
            res.seed = (res.temperature > 1e-6f)
                ? ((uint64_t)std::chrono::high_resolution_clock::now().time_since_epoch().count() & 0xFFFFFFFFull)
                : 42ull;
        }
        if ((p = find_val("stop")) != std::string::npos && resp[p] == '[') {
            ++p;
            while (p < resp.size()) {
                BpeDetokenizer::skip_ws(resp, p);
                if (p >= resp.size() || resp[p] == ']') break;
                if (resp[p] == ',') { ++p; continue; }
                std::string st;
                if (!BpeDetokenizer::parse_json_string(resp, p, st)) break;
                if (!st.empty()) res.stop_strings.push_back(std::move(st));
            }
        }
        res.ok = !res.ids.empty();
        return res;
    }
};

// ============================================================================
// Request / Event Queue between HTTP Threads and C++ GPU Worker Thread
// ============================================================================
struct StreamEvent {
    enum Type { TOKENS, DONE } type = TOKENS;
    int32_t toks[32] = {};
    int n_toks = 0;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
    bool finish_length = false;
};

struct GenRequest {
    std::vector<int32_t> prompt_ids;
    int max_tokens = 1024;
    SampleParams sp;
    bool in_thinking = true;
    std::vector<std::string> stop_strings;
    std::atomic<bool> cancelled{false};

    std::mutex q_mu;
    std::condition_variable q_cv;
    std::deque<StreamEvent> q;

    void push_event(const StreamEvent& ev) {
        {
            std::lock_guard<std::mutex> lk(q_mu);
            q.push_back(ev);
        }
        q_cv.notify_one();
    }

    bool pop_event(StreamEvent& out) {
        std::unique_lock<std::mutex> lk(q_mu);
        q_cv.wait(lk, [&]() { return !q.empty(); });
        out = q.front();
        q.pop_front();
        return true;
    }
};

struct ActiveSlot {
    uint32_t slot_id = 0;
    uint32_t slot_span = 1;
    std::shared_ptr<GenRequest> req;
    uint32_t prompt_tokens = 0;
    uint32_t cached_tokens = 0;
    uint32_t gen_tokens = 0;
};

class NativeEngineWorker {
public:
    Glm53Engine* eng = nullptr;
    uint32_t max_slots = 16;

    std::mutex pend_mu;
    std::condition_variable pend_cv;
    std::deque<std::shared_ptr<GenRequest>> pending;
    std::atomic<int> in_flight_tok{0};
    std::atomic<bool> stop_flag{false};

    std::map<uint32_t, ActiveSlot> active;
    uint32_t busy_mask = 0u;
    std::thread worker_thread;

    std::atomic<uint64_t> st_steps{0}, st_toks{0}, st_drafted{0}, st_acc{0}, st_phits{0}, st_psaved{0};

    void tok_enter() { in_flight_tok.fetch_add(1, std::memory_order_acq_rel); }
    void tok_leave() {
        if (in_flight_tok.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(pend_mu);
            pend_cv.notify_one();
        }
    }

    uint32_t free_slot_count() const {
        uint32_t used = (uint32_t)__builtin_popcount(busy_mask);
        return (max_slots > used) ? (max_slots - used) : 0u;
    }

    uint32_t req_span(const std::shared_ptr<GenRequest>& r) const {
        uint32_t need = (uint32_t)r->prompt_ids.size() + (uint32_t)std::max(1, r->max_tokens) + 64u;
        if (need > eng->ecfg.max_ctx) need = eng->ecfg.max_ctx;
        uint32_t sub = std::max<uint32_t>(1u, eng->kv_sub_ctx);
        uint32_t sp = (need + sub - 1u) / sub;
        return std::max<uint32_t>(1u, std::min<uint32_t>(sp, max_slots));
    }

    int find_contiguous_slots(uint32_t mask, uint32_t span) const {
        if (span == 0u || span > max_slots) return -1;
        uint32_t want = (span >= 32u) ? ~0u : ((1u << span) - 1u);
        for (uint32_t sid = 0u; sid + span <= max_slots; sid += span) {
            if ((mask & (want << sid)) == 0u) return (int)sid;
        }
        for (uint32_t sid = 0u; sid + span <= max_slots; ++sid) {
            if ((mask & (want << sid)) == 0u) return (int)sid;
        }
        return -1;
    }

    void mark_slots_busy(uint32_t sid, uint32_t span) {
        uint32_t want = (span >= 32u) ? ~0u : ((1u << span) - 1u);
        busy_mask |= (want << sid);
    }

    void release_slots(uint32_t sid, uint32_t span) {
        uint32_t want = (span >= 32u) ? ~0u : ((1u << span) - 1u);
        busy_mask &= ~(want << sid);
    }

    void start(Glm53Engine* e, uint32_t slots) {
        eng = e;
        max_slots = std::min<uint32_t>(slots, 31u);
        busy_mask = 0u;
        worker_thread = std::thread([this]() { run(); });
    }

    void shutdown() {
        stop_flag.store(true);
        pend_cv.notify_all();
        if (worker_thread.joinable()) worker_thread.join();
    }

    void submit(const std::shared_ptr<GenRequest>& req) {
        {
            std::lock_guard<std::mutex> lk(pend_mu);
            pending.push_back(req);
        }
        pend_cv.notify_one();
    }

    void sync_stats() {
        st_steps.store(eng->stats.total_steps, std::memory_order_relaxed);
        st_toks.store(eng->stats.total_tokens, std::memory_order_relaxed);
        st_drafted.store(eng->stats.mtp_drafted, std::memory_order_relaxed);
        st_acc.store(eng->stats.mtp_accepted, std::memory_order_relaxed);
        st_phits.store(eng->stats.prefix_hits, std::memory_order_relaxed);
        st_psaved.store(eng->stats.prefix_saved_toks, std::memory_order_relaxed);
    }

    bool handle_tokens(ActiveSlot& sl, const int32_t* toks, int n) {
        if (sl.req->cancelled.load(std::memory_order_relaxed)) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = false;
            sl.req->push_event(done);
            return true;
        }
        StreamEvent ev;
        ev.type = StreamEvent::TOKENS;
        ev.prompt_tokens = sl.prompt_tokens;
        ev.cached_tokens = sl.cached_tokens;
        bool finished = false;
        bool fin_len = false;
        for (int i = 0; i < n; ++i) {
            int32_t t = toks[i];
            if (is_eos_id(t)) {
                finished = true;
                fin_len = false;
                break;
            }
            sl.gen_tokens++;
            ev.toks[ev.n_toks++] = t;
            if ((int)sl.gen_tokens >= sl.req->max_tokens) {
                finished = true;
                fin_len = true;
                break;
            }
        }
        ev.gen_tokens = sl.gen_tokens;
        if (ev.n_toks > 0) sl.req->push_event(ev);
        if (finished) {
            StreamEvent done;
            done.type = StreamEvent::DONE;
            done.prompt_tokens = sl.prompt_tokens;
            done.cached_tokens = sl.cached_tokens;
            done.gen_tokens = sl.gen_tokens;
            done.finish_length = fin_len;
            sl.req->push_event(done);
            return true;
        }
        return false;
    }

    void admit_pending() {
        while (free_slot_count() > 0u) {
            std::vector<std::shared_ptr<GenRequest>> batch;
            std::vector<uint32_t> batch_sids;
            std::vector<uint32_t> batch_spans;
            {
                std::unique_lock<std::mutex> lk(pend_mu);
                if (active.empty()) {
                    pend_cv.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                        return !pending.empty() || stop_flag.load();
                    });
                }
                if (stop_flag.load()) return;
                if (pending.empty()) break;
                // Zero-penalty TokGuard burst coalescing: ONLY waits when sibling requests are mid-tokenization!
                if (in_flight_tok.load(std::memory_order_acquire) > 0 && pending.size() < free_slot_count()) {
                    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(25);
                    pend_cv.wait_until(lk, deadline, [&]() {
                        return stop_flag.load() ||
                               (in_flight_tok.load(std::memory_order_acquire) == 0) ||
                               (pending.size() >= free_slot_count());
                    });
                }
                uint32_t tmp_mask = busy_mask;
                while (!pending.empty() && batch.size() < 16u) {
                    auto r = pending.front();
                    if (r->cancelled.load(std::memory_order_relaxed)) {
                        pending.pop_front();
                        continue;
                    }
                    uint32_t sp = req_span(r);
                    int sid = find_contiguous_slots(tmp_mask, sp);
                    if (sid < 0) break;
                    uint32_t want = (sp >= 32u) ? ~0u : ((1u << sp) - 1u);
                    tmp_mask |= (want << (uint32_t)sid);
                    pending.pop_front();
                    batch.push_back(std::move(r));
                    batch_sids.push_back((uint32_t)sid);
                    batch_spans.push_back(sp);
                }
            }
            if (batch.empty()) break;
            for (size_t i = 0; i < batch.size(); ++i) mark_slots_busy(batch_sids[i], batch_spans[i]);

            // Check if we can pack >= 2 short cold prompts into ONE batched Dual-Mac prefill!
            bool can_pack = (batch.size() >= 2u);
            uint32_t sum_toks = 0u;
            if (can_pack) {
                for (size_t i = 0; i < batch.size(); ++i) {
                    const auto& r = batch[i];
                    uint32_t plen = (uint32_t)r->prompt_ids.size();
                    if (plen == 0u || plen > 512u || batch_spans[i] != 1u) { can_pack = false; break; }
                    if (eng->ecfg.enable_prefix_cache && plen >= 2u) {
                        uint32_t mlen = 0u;
                        if (eng->prefix_cache.match(r->prompt_ids.data(), plen, mlen) && mlen > 0u) {
                            can_pack = false; break;
                        }
                    }
                    sum_toks += plen;
                }
                if (sum_toks > eng->ecfg.max_batch) can_pack = false;
            }

            if (can_pack) {
                int K = (int)batch.size();
                int sids[16];
                const int32_t* tptrs[16];
                uint32_t ntoks[16];
                SampleParams sps[16];
                int32_t first_toks[16] = {};
                for (int i = 0; i < K; ++i) {
                    sids[i] = (int)batch_sids[i];
                    tptrs[i] = batch[i]->prompt_ids.data();
                    ntoks[i] = (uint32_t)batch[i]->prompt_ids.size();
                    sps[i] = batch[i]->sp;
                }
                eng->prefill_batch_cold(sids, tptrs, ntoks, sps, K, first_toks);
                for (int i = 0; i < K; ++i) {
                    uint32_t sid = batch_sids[i];
                    uint32_t sp = batch_spans[i];
                    eng->set_slot_cap((int)sid, sp * eng->kv_sub_ctx);
                    ActiveSlot sl;
                    sl.slot_id = sid;
                    sl.slot_span = sp;
                    sl.req = batch[i];
                    sl.prompt_tokens = ntoks[i];
                    sl.cached_tokens = 0;
                    sl.gen_tokens = 0;
                    if (first_toks[i] < 0) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = ntoks[i];
                        batch[i]->push_event(done);
                        eng->reset_slot((int)sid);
                        release_slots(sid, sp);
                        continue;
                    }
                    bool done_now = handle_tokens(sl, &first_toks[i], 1);
                    eng->flush_pending_prefix_save((int)sid);
                    if (done_now) {
                        eng->reset_slot((int)sid);
                        release_slots(sid, sp);
                    } else {
                        active[sid] = std::move(sl);
                    }
                }
                sync_stats();
            } else {
                for (size_t i = 0; i < batch.size(); ++i) {
                    auto& req = batch[i];
                    uint32_t sid = batch_sids[i];
                    uint32_t sp = batch_spans[i];
                    if (req->cancelled.load(std::memory_order_relaxed)) {
                        release_slots(sid, sp);
                        continue;
                    }
                    uint32_t cached = 0;
                    uint32_t plen = (uint32_t)req->prompt_ids.size();
                    int32_t first_tok = eng->prefill((int)sid, req->prompt_ids.data(), plen, req->sp, &cached);
                    eng->set_slot_cap((int)sid, sp * eng->kv_sub_ctx);
                    ActiveSlot sl;
                    sl.slot_id = sid;
                    sl.slot_span = sp;
                    sl.req = req;
                    sl.prompt_tokens = plen;
                    sl.cached_tokens = cached;
                    sl.gen_tokens = 0;

                    if (first_tok < 0) {
                        StreamEvent done;
                        done.type = StreamEvent::DONE;
                        done.prompt_tokens = plen;
                        done.cached_tokens = cached;
                        req->push_event(done);
                        eng->reset_slot((int)sid);
                        release_slots(sid, sp);
                        continue;
                    }
                    bool done_now = handle_tokens(sl, &first_tok, 1);
                    eng->flush_pending_prefix_save((int)sid);
                    sync_stats();
                    if (done_now) {
                        eng->reset_slot((int)sid);
                        release_slots(sid, sp);
                    } else {
                        active[sid] = std::move(sl);
                    }
                }
            }
        }
    }

    void run() {
        mm_set_qos_interactive();
        // Silent 2-token warmup on the USER_INTERACTIVE worker thread so cold Metal JIT never penalizes TTFT!
        {
            int32_t wtoks[2] = {154822, 154824};
            SampleParams wsp; wsp.temperature = 0.0f;
            eng->prefill(0, wtoks, 2u, wsp);
            int32_t wout[8];
            eng->step_single(0, wout, 4);
            eng->reset_slot(0);
            eng->stats = StepStats{};
            eng->t_c1_base_ema = 75.0f;
            eng->t_c1_row_ema = 7.5f;
            eng->t_mtp_ema = 5.5f;
            sync_stats();
        }
        while (!stop_flag.load()) {
            admit_pending();
            if (stop_flag.load()) break;
            if (active.empty()) continue;

            std::vector<uint32_t> drop;
            for (auto& kv : active) {
                if (kv.second.req->cancelled.load(std::memory_order_relaxed)) {
                    StreamEvent done;
                    done.type = StreamEvent::DONE;
                    done.prompt_tokens = kv.second.prompt_tokens;
                    done.cached_tokens = kv.second.cached_tokens;
                    done.gen_tokens = kv.second.gen_tokens;
                    kv.second.req->push_event(done);
                    drop.push_back(kv.first);
                }
            }
            for (uint32_t sid : drop) {
                uint32_t sp = active[sid].slot_span;
                eng->reset_slot((int)sid);
                active.erase(sid);
                release_slots(sid, sp);
            }
            if (active.empty()) continue;

            if (active.size() == 1) {
                auto it = active.begin();
                uint32_t sid = it->first;
                ActiveSlot& sl = it->second;
                int rem = sl.req->max_tokens - (int)sl.gen_tokens;
                int32_t out_buf[32];
                int n_em = eng->step_single((int)sid, out_buf, std::min(rem, 24));
                sync_stats();
                if (n_em <= 0 || handle_tokens(sl, out_buf, n_em)) {
                    uint32_t sp = sl.slot_span;
                    eng->reset_slot((int)sid);
                    active.erase(sid);
                    release_slots(sid, sp);
                }
            } else {
                int sids[16];
                int n_act = 0;
                for (auto& kv : active) {
                    if (n_act < 16) sids[n_act++] = (int)kv.first;
                }
                int32_t out_flat[16 * 8];
                int cnts[16] = {};
                eng->step_batch(sids, n_act, out_flat, cnts);
                sync_stats();
                for (int i = 0; i < n_act; ++i) {
                    uint32_t sid = (uint32_t)sids[i];
                    auto& sl = active[sid];
                    if (cnts[i] <= 0 || handle_tokens(sl, out_flat + i * 8, cnts[i])) {
                        uint32_t sp = sl.slot_span;
                        eng->reset_slot((int)sid);
                        active.erase(sid);
                        release_slots(sid, sp);
                    }
                }
            }
        }
    }
};

// ============================================================================
// Minimal High-Performance HTTP/1.1 + Chunked SSE Transport
// ============================================================================
struct ServerCtx {
    Glm53Engine* eng = nullptr;
    NativeEngineWorker* worker = nullptr;
    BpeDetokenizer* detok = nullptr;
    TokenizerClient* tok_client = nullptr;
    std::string model_name = "GLM-5.3-8bit";
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        ssize_t w = ::send(fd, data + off, len - off, 0);
        if (w <= 0) return false;
        off += (size_t)w;
    }
    return true;
}

static bool send_http_json(int fd, int status, const char* status_text, const std::string& body, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: %zu\r\n"
        "Connection: %s\r\n"
        "\r\n",
        status, status_text, body.size(), keep_alive ? "keep-alive" : "close");
    if (!send_all(fd, hdr, (size_t)n)) return false;
    return send_all(fd, body.data(), body.size());
}

static bool send_sse_headers(int fd, bool keep_alive) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream; charset=utf-8\r\n"
        "Cache-Control: no-cache\r\n"
        "Transfer-Encoding: chunked\r\n"
        "Connection: %s\r\n"
        "\r\n",
        keep_alive ? "keep-alive" : "close");
    return send_all(fd, hdr, (size_t)n);
}

static bool send_chunk(int fd, const std::string& payload) {
    if (payload.empty()) return true;
    char pre[32];
    int n = snprintf(pre, sizeof(pre), "%zx\r\n", payload.size());
    std::string frame;
    frame.reserve((size_t)n + payload.size() + 2);
    frame.append(pre, (size_t)n);
    frame.append(payload);
    frame.append("\r\n");
    return send_all(fd, frame.data(), frame.size());
}

static bool send_chunk_end(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    bool keep_alive = true;
};

static bool read_http_request(int fd, std::string& buf, HttpRequest& req) {
    size_t hdr_end = std::string::npos;
    char tmp[65536];
    while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
        ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
        if (r <= 0) return false;
        buf.append(tmp, (size_t)r);
        if (buf.size() > 64 * 1024 * 1024) return false;
    }
    std::string hdrs = buf.substr(0, hdr_end);
    buf.erase(0, hdr_end + 4);

    size_t sp1 = hdrs.find(' ');
    if (sp1 == std::string::npos) return false;
    size_t sp2 = hdrs.find(' ', sp1 + 1);
    if (sp2 == std::string::npos) return false;
    req.method = hdrs.substr(0, sp1);
    req.path = hdrs.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);

    size_t content_length = 0;
    bool chunked = false;
    req.keep_alive = true;

    size_t pos = hdrs.find("\r\n");
    while (pos != std::string::npos) {
        pos += 2;
        size_t nxt = hdrs.find("\r\n", pos);
        std::string line = (nxt == std::string::npos) ? hdrs.substr(pos) : hdrs.substr(pos, nxt - pos);
        size_t col = line.find(':');
        if (col != std::string::npos) {
            std::string k = line.substr(0, col);
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            std::string v = line.substr(col + 1);
            while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
            if (k == "content-length") {
                content_length = (size_t)std::strtoull(v.c_str(), nullptr, 10);
            } else if (k == "connection") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("close") != std::string::npos) req.keep_alive = false;
            } else if (k == "transfer-encoding") {
                std::string vl = v;
                for (char& c : vl) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                if (vl.find("chunked") != std::string::npos) chunked = true;
            }
        }
        pos = nxt;
    }

    req.body.clear();
    if (chunked) {
        while (true) {
            size_t crlf = std::string::npos;
            while ((crlf = buf.find("\r\n")) == std::string::npos) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            size_t csz = (size_t)std::strtoull(buf.substr(0, crlf).c_str(), nullptr, 16);
            buf.erase(0, crlf + 2);
            if (csz == 0) {
                while (buf.size() < 2) {
                    ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                    if (r <= 0) return false;
                    buf.append(tmp, (size_t)r);
                }
                buf.erase(0, 2);
                break;
            }
            while (buf.size() < csz + 2) {
                ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
                if (r <= 0) return false;
                buf.append(tmp, (size_t)r);
            }
            req.body.append(buf, 0, csz);
            buf.erase(0, csz + 2);
        }
    } else if (content_length > 0) {
        if (content_length > 256ull * 1024ull * 1024ull) return false;
        if (buf.capacity() < content_length) buf.reserve(content_length);
        while (buf.size() < content_length) {
            ssize_t r = ::recv(fd, tmp, sizeof(tmp), 0);
            if (r <= 0) return false;
            buf.append(tmp, (size_t)r);
        }
        req.body.assign(buf, 0, content_length);
        buf.erase(0, content_length);
    }
    return true;
}

static std::string make_health_json(ServerCtx* sc) {
    uint64_t steps = sc->worker->st_steps.load(std::memory_order_relaxed);
    uint64_t toks  = sc->worker->st_toks.load(std::memory_order_relaxed);
    uint64_t dr    = sc->worker->st_drafted.load(std::memory_order_relaxed);
    uint64_t acc   = sc->worker->st_acc.load(std::memory_order_relaxed);
    uint64_t phits = sc->worker->st_phits.load(std::memory_order_relaxed);
    uint64_t psav  = sc->worker->st_psaved.load(std::memory_order_relaxed);
    double acc_pct = dr ? (100.0 * (double)acc / (double)dr) : 0.0;
    double mean_em = steps ? ((double)toks / (double)steps) : 1.0;
    char buf[768];
    snprintf(buf, sizeof(buf),
        "{\"status\":\"ok\",\"model\":\"%s\",\"engine\":\"glm53-8bit-metal\",\"server\":\"cpp-native\","
        "\"world_size\":%d,\"max_ctx\":%u,\"kv_pool_tokens\":%u,\"kv_sub_ctx\":%u,\"slots\":%u,"
        "\"mtp\":%s,\"steps\":%llu,\"tokens\":%llu,\"mtp_accept_pct\":%.1f,"
        "\"mtp_mean_emit\":%.2f,\"prefix_hits\":%llu,\"prefix_saved_tokens\":%llu}",
        json_escape(sc->model_name).c_str(), sc->eng->world_size,
        sc->eng->ecfg.max_ctx, sc->eng->kv_pool_tokens, sc->eng->kv_sub_ctx, sc->eng->ecfg.max_slots,
        sc->eng->weights.has_mtp ? "true" : "false",
        (unsigned long long)steps, (unsigned long long)toks, acc_pct, mean_em,
        (unsigned long long)phits, (unsigned long long)psav);
    return std::string(buf);
}

static std::string make_models_json(ServerCtx* sc) {
    long long now = (long long)time(nullptr);
    char buf[512];
    snprintf(buf, sizeof(buf),
        "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"created\":%lld,\"owned_by\":\"glm53-8bit-metal\"}]}",
        json_escape(sc->model_name).c_str(), now);
    return std::string(buf);
}

struct TokGuard {
    NativeEngineWorker* w;
    explicit TokGuard(NativeEngineWorker* ww) : w(ww) { if (w) w->tok_enter(); }
    ~TokGuard() { if (w) w->tok_leave(); }
};

static bool handle_openai_completions(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "completions");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->ecfg.max_ctx) {
        std::string msg = "Prompt length (" + std::to_string(pp.ids.size()) +
                          " tokens) exceeds maximum context length (" + std::to_string(sc->eng->ecfg.max_ctx) + " tokens)";
        return send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    int max_avail = std::max(1, (int)sc->eng->ecfg.max_ctx - (int)greq->prompt_ids.size());
    greq->max_tokens = std::min(pp.max_tokens, max_avail);
    greq->sp.temperature = pp.temperature;
    greq->sp.top_p = pp.top_p;
    greq->sp.top_k = pp.top_k;
    greq->sp.seed = pp.seed;
    greq->in_thinking = false;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("cmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(sc->model_name);
    StreamDetok detok;
    std::string text_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string delta;
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                    if (!d.empty()) {
                        delta.append(d);
                        if (!greq->stop_strings.empty()) {
                            text_tail.append(d);
                            if (text_tail.size() > 256) text_tail.erase(0, text_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (text_tail.size() >= st.size() &&
                                    text_tail.compare(text_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                if (!delta.empty()) {
                    std::string chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(delta) +
                        "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, chunk)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    std::string chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"text_completion\",\"created\":" +
                        std::to_string(created) + ",\"model\":\"" + esc_model +
                        "\",\"choices\":[{\"index\":0,\"text\":\"" + json_escape(tail) +
                        "\",\"finish_reason\":null}]}\n\n";
                    if (!send_chunk(fd, chunk)) return false;
                }
                break;
            }
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"text_completion\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string text_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                std::string d = detok.push_bytes(sc->detok->bytes_of(ev.toks[i]));
                if (!d.empty()) {
                    text_acc.append(d);
                    for (const auto& st : greq->stop_strings) {
                        if (text_acc.size() >= st.size() &&
                            text_acc.compare(text_acc.size() - st.size(), st.size(), st) == 0) {
                            greq->cancelled.store(true);
                            hit_stop = true;
                            break;
                        }
                    }
                    if (hit_stop) break;
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            text_acc.append(detok.flush());
            break;
        }
    }
    std::string body;
    body.reserve(text_acc.size() + 320);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"text_completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"text\":\"").append(json_escape(text_acc))
        .append("\",\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

// ============================================================================
// GLM-5.3 XML (<tool_call>FUNC<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>)
// + JSON fallback -> OpenAI structured tool_calls parser (zero-exception C++20)
// ============================================================================
struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments;
};

static inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static std::string trim_ascii_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && is_ascii_ws(s[a])) ++a;
    while (b > a && is_ascii_ws(s[b - 1])) --b;
    return s.substr(a, b - a);
}

static bool validate_json_value(const std::string& s, size_t& pos, int depth);

static bool validate_json_string(const std::string& s, size_t& pos) {
    if (pos >= s.size() || s[pos] != '"') return false;
    ++pos;
    while (pos < s.size()) {
        unsigned char c = (unsigned char)s[pos++];
        if (c == '"') return true;
        if (c < 0x20u) return false;
        if (c == '\\') {
            if (pos >= s.size()) return false;
            char e = s[pos++];
            if (e == '"' || e == '\\' || e == '/' || e == 'b' || e == 'f' || e == 'n' || e == 'r' || e == 't') continue;
            if (e == 'u') {
                if (pos + 4 > s.size()) return false;
                for (int k = 0; k < 4; ++k) {
                    char h = s[pos++];
                    bool ok = (h >= '0' && h <= '9') || (h >= 'a' && h <= 'f') || (h >= 'A' && h <= 'F');
                    if (!ok) return false;
                }
                continue;
            }
            return false;
        }
    }
    return false;
}

static bool validate_json_value(const std::string& s, size_t& pos, int depth) {
    if (depth > 64) return false;
    while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
    if (pos >= s.size()) return false;
    char c = s[pos];
    if (c == '"') return validate_json_string(s, pos);
    if (c == 't') {
        if (s.compare(pos, 4, "true") == 0) { pos += 4; return true; }
        return false;
    }
    if (c == 'f') {
        if (s.compare(pos, 5, "false") == 0) { pos += 5; return true; }
        return false;
    }
    if (c == 'n') {
        if (s.compare(pos, 4, "null") == 0) { pos += 4; return true; }
        return false;
    }
    if (c == '[') {
        ++pos;
        while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
        if (pos < s.size() && s[pos] == ']') { ++pos; return true; }
        while (pos < s.size()) {
            if (!validate_json_value(s, pos, depth + 1)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size()) return false;
            if (s[pos] == ']') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '{') {
        ++pos;
        while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
        if (pos < s.size() && s[pos] == '}') { ++pos; return true; }
        while (pos < s.size()) {
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (!validate_json_string(s, pos)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size() || s[pos] != ':') return false;
            ++pos;
            if (!validate_json_value(s, pos, depth + 1)) return false;
            while (pos < s.size() && is_ascii_ws(s[pos])) ++pos;
            if (pos >= s.size()) return false;
            if (s[pos] == '}') { ++pos; return true; }
            if (s[pos] != ',') return false;
            ++pos;
        }
        return false;
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        if (s[pos] == '-') ++pos;
        if (pos >= s.size()) return false;
        if (s[pos] == '0') {
            ++pos;
        } else if (s[pos] >= '1' && s[pos] <= '9') {
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        } else {
            return false;
        }
        if (pos < s.size() && s[pos] == '.') {
            ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        if (pos < s.size() && (s[pos] == 'e' || s[pos] == 'E')) {
            ++pos;
            if (pos < s.size() && (s[pos] == '+' || s[pos] == '-')) ++pos;
            if (pos >= s.size() || s[pos] < '0' || s[pos] > '9') return false;
            while (pos < s.size() && s[pos] >= '0' && s[pos] <= '9') ++pos;
        }
        return true;
    }
    return false;
}

static bool is_valid_json_nonstring(const std::string& trimmed) {
    if (trimmed.empty() || trimmed[0] == '"') return false;
    size_t pos = 0;
    if (!validate_json_value(trimmed, pos, 0)) return false;
    while (pos < trimmed.size() && is_ascii_ws(trimmed[pos])) ++pos;
    return pos == trimmed.size();
}

static std::string format_arg_value_json(const std::string& raw_val) {
    std::string trimmed = trim_ascii_ws(raw_val);
    if (is_valid_json_nonstring(trimmed)) return trimmed;
    return "\"" + json_escape(raw_val) + "\"";
}

static bool parse_glm_tool_call_inner(const std::string& inner, ParsedToolCall& out) {
    std::string t = trim_ascii_ws(inner);
    if (t.empty()) return false;
    if (t[0] == '{') {
        std::string name;
        std::string args = "{}";
        size_t np = t.find("\"name\"");
        if (np != std::string::npos) {
            size_t col = t.find(':', np + 6);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(t, p);
                BpeDetokenizer::parse_json_string(t, p, name);
            }
        }
        if (name.empty()) return false;
        size_t ap = t.find("\"arguments\"");
        if (ap == std::string::npos) ap = t.find("\"args\"");
        if (ap != std::string::npos) {
            size_t col = t.find(':', ap);
            if (col != std::string::npos) {
                size_t p = col + 1;
                BpeDetokenizer::skip_ws(t, p);
                if (p < t.size() && t[p] == '{') {
                    int depth = 0;
                    bool in_s = false;
                    size_t end = p;
                    while (end < t.size()) {
                        char c = t[end++];
                        if (in_s) {
                            if (c == '\\' && end < t.size()) ++end;
                            else if (c == '"') in_s = false;
                        } else {
                            if (c == '"') in_s = true;
                            else if (c == '{') ++depth;
                            else if (c == '}' && --depth == 0) break;
                        }
                    }
                    args = t.substr(p, end - p);
                } else if (p < t.size() && t[p] == '"') {
                    std::string s_args;
                    if (BpeDetokenizer::parse_json_string(t, p, s_args) && !s_args.empty()) {
                        args = std::move(s_args);
                    }
                }
            }
        }
        out = {gen_hex_id("call_", 12), std::move(name), std::move(args)};
        return true;
    }

    static const std::string kArgK0 = "<arg_key>";
    static const std::string kArgK1 = "</arg_key>";
    static const std::string kArgV0 = "<arg_value>";
    static const std::string kArgV1 = "</arg_value>";
    size_t first_k = t.find(kArgK0);
    std::string fn_name = trim_ascii_ws(first_k == std::string::npos ? t : t.substr(0, first_k));
    if (fn_name.empty() || fn_name.find('<') != std::string::npos || fn_name.find('>') != std::string::npos) {
        return false;
    }
    std::string args = "{";
    bool first = true;
    size_t pos = (first_k == std::string::npos) ? t.size() : first_k;
    while (pos < t.size()) {
        size_t ks = t.find(kArgK0, pos);
        if (ks == std::string::npos) break;
        size_t ke = t.find(kArgK1, ks + kArgK0.size());
        if (ke == std::string::npos) break;
        std::string key = trim_ascii_ws(t.substr(ks + kArgK0.size(), ke - (ks + kArgK0.size())));
        size_t vs = t.find(kArgV0, ke + kArgK1.size());
        if (vs == std::string::npos) break;
        size_t ve = t.find(kArgV1, vs + kArgV0.size());
        if (ve == std::string::npos) break;
        std::string val = t.substr(vs + kArgV0.size(), ve - (vs + kArgV0.size()));
        if (!key.empty()) {
            if (!first) args.push_back(',');
            first = false;
            args.push_back('"');
            args.append(json_escape(key));
            args.append("\":");
            args.append(format_arg_value_json(val));
        }
        pos = ve + kArgV1.size();
    }
    args.push_back('}');
    out = {gen_hex_id("call_", 12), std::move(fn_name), std::move(args)};
    return true;
}

static void extract_glm_tool_calls(const std::string& raw, std::string& cleaned, std::vector<ParsedToolCall>& out) {
    cleaned.clear();
    out.clear();
    static const std::string kOpen = "<tool_call>";
    static const std::string kClose = "</tool_call>";
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t s = raw.find(kOpen, pos);
        if (s == std::string::npos) {
            cleaned.append(raw, pos, raw.size() - pos);
            break;
        }
        cleaned.append(raw, pos, s - pos);
        size_t body_s = s + kOpen.size();
        size_t e = raw.find(kClose, body_s);
        size_t body_e = (e == std::string::npos) ? raw.size() : e;
        size_t npos = (e == std::string::npos) ? raw.size() : (e + kClose.size());
        ParsedToolCall tc;
        if (parse_glm_tool_call_inner(raw.substr(body_s, body_e - body_s), tc)) {
            out.push_back(std::move(tc));
        } else {
            cleaned.append(raw, s, npos - s);
        }
        pos = npos;
    }
    if (!out.empty()) {
        while (!cleaned.empty() && is_ascii_ws(cleaned.back())) cleaned.pop_back();
    }
}

static std::string format_tool_calls_json(const std::vector<ParsedToolCall>& calls, bool with_index) {
    std::string out = "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i > 0) out.push_back(',');
        out.push_back('{');
        if (with_index) {
            out.append("\"index\":").append(std::to_string(i)).append(",");
        }
        out.append("\"id\":\"").append(json_escape(calls[i].id))
           .append("\",\"type\":\"function\",\"function\":{\"name\":\"")
           .append(json_escape(calls[i].name)).append("\",\"arguments\":\"")
           .append(json_escape(calls[i].arguments)).append("\"}}");
    }
    out.push_back(']');
    return out;
}

struct GlmToolStreamFilter {
    std::string pend;
    std::string tc_buf;
    bool in_tc = false;
    std::vector<ParsedToolCall> calls;

    void feed(const std::string& in_c, std::string& emit_c) {
        static const std::string kOpen = "<tool_call>";
        static const std::string kClose = "</tool_call>";
        emit_c.clear();
        if (in_c.empty()) return;
        if (in_tc) tc_buf.append(in_c);
        else pend.append(in_c);
        while (true) {
            if (!in_tc) {
                size_t pos = pend.find(kOpen);
                if (pos != std::string::npos) {
                    emit_c.append(pend, 0, pos);
                    tc_buf.assign(pend, pos + kOpen.size(), pend.size() - (pos + kOpen.size()));
                    pend.clear();
                    in_tc = true;
                    continue;
                }
                size_t keep = 0;
                size_t maxk = std::min(pend.size(), kOpen.size() - 1);
                for (size_t k = maxk; k > 0; --k) {
                    if (pend.compare(pend.size() - k, k, kOpen, 0, k) == 0) {
                        keep = k;
                        break;
                    }
                }
                if (pend.size() > keep) {
                    emit_c.append(pend, 0, pend.size() - keep);
                    pend.erase(0, pend.size() - keep);
                }
                break;
            } else {
                size_t e = tc_buf.find(kClose);
                if (e != std::string::npos) {
                    ParsedToolCall tc;
                    if (parse_glm_tool_call_inner(tc_buf.substr(0, e), tc)) {
                        calls.push_back(std::move(tc));
                    } else {
                        emit_c.append(kOpen);
                        emit_c.append(tc_buf, 0, e + kClose.size());
                    }
                    pend.assign(tc_buf, e + kClose.size(), tc_buf.size() - (e + kClose.size()));
                    tc_buf.clear();
                    in_tc = false;
                    continue;
                }
                break;
            }
        }
    }

    void finish(std::string& emit_c) {
        emit_c.clear();
        if (!pend.empty()) { emit_c.append(pend); pend.clear(); }
        if (in_tc) {
            ParsedToolCall tc;
            if (parse_glm_tool_call_inner(tc_buf, tc)) {
                calls.push_back(std::move(tc));
            } else {
                emit_c.append("<tool_call>");
                emit_c.append(tc_buf);
            }
            tc_buf.clear();
            in_tc = false;
        }
    }
};

static bool handle_openai_chat(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "openai");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->ecfg.max_ctx) {
        std::string msg = "Prompt length (" + std::to_string(pp.ids.size()) +
                          " tokens) exceeds maximum context length (" + std::to_string(sc->eng->ecfg.max_ctx) + " tokens)";
        return send_http_json(fd, 400, "Bad Request", "{\"error\":{\"message\":\"" + json_escape(msg) + "\",\"type\":\"invalid_request_error\"}}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    int max_avail = std::max(1, (int)sc->eng->ecfg.max_ctx - (int)greq->prompt_ids.size());
    greq->max_tokens = std::min(pp.max_tokens, max_avail);
    greq->sp.temperature = pp.temperature;
    greq->sp.top_p = pp.top_p;
    greq->sp.top_k = pp.top_k;
    greq->sp.seed = pp.seed;
    greq->in_thinking = pp.in_thinking;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string req_id = gen_hex_id("chatcmpl-", 12);
    long long created = (long long)time(nullptr);
    std::string esc_model = json_escape(sc->model_name);

    bool in_think = greq->in_thinking;
    StreamDetok detok;
    std::string content_tail;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* finish_reason = "length";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        bool first_delta = true;
        GlmToolStreamFilter tc_filter;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                bool cur_is_reason = in_think;
                auto emit_sse = [&](const std::string& txt, bool is_r) {
                    if (txt.empty()) return;
                    std::string esc = json_escape(txt);
                    sse_batch.append("data: {\"id\":\"");
                    sse_batch.append(req_id);
                    sse_batch.append("\",\"object\":\"chat.completion.chunk\",\"created\":");
                    sse_batch.append(std::to_string(created));
                    sse_batch.append(",\"model\":\"");
                    sse_batch.append(esc_model);
                    sse_batch.append("\",\"choices\":[{\"index\":0,\"delta\":{");
                    if (first_delta) {
                        sse_batch.append("\"role\":\"assistant\",");
                        first_delta = false;
                    }
                    sse_batch.append(is_r ? "\"reasoning_content\":\"" : "\"content\":\"");
                    sse_batch.append(esc);
                    sse_batch.append("\"},\"finish_reason\":null}]}\n\n");
                };
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (cur_is_reason) {
                        emit_sse(cur_delta, true);
                    } else {
                        std::string filtered;
                        tc_filter.feed(cur_delta, filtered);
                        emit_sse(filtered, false);
                    }
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == THINK_END_ID && in_think) {
                        std::string tail = detok.flush();
                        if (!tail.empty()) cur_delta.append(tail);
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        cur_is_reason = false;
                        continue;
                    }
                    if (tid == THINK_START_ID) {
                        if (!in_think) {
                            std::string tail = detok.flush();
                            if (!tail.empty()) cur_delta.append(tail);
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            cur_is_reason = true;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { finish_reason = "stop"; break; }
            } else {
                finish_reason = ev.finish_length ? "length" : "stop";
                std::string tail = detok.flush();
                if (!tail.empty()) {
                    if (in_think) {
                        std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                            std::to_string(created) + ",\"model\":\"" + esc_model +
                            "\",\"choices\":[{\"index\":0,\"delta\":{" +
                            std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                            "\"reasoning_content\":\"" + json_escape(tail) +
                            "\"},\"finish_reason\":null}]}\n\n";
                        first_delta = false;
                        if (!send_chunk(fd, f)) return false;
                    } else {
                        std::string filtered;
                        tc_filter.feed(tail, filtered);
                        if (!filtered.empty()) {
                            std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                                std::to_string(created) + ",\"model\":\"" + esc_model +
                                "\",\"choices\":[{\"index\":0,\"delta\":{" +
                                std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                                "\"content\":\"" + json_escape(filtered) +
                                "\"},\"finish_reason\":null}]}\n\n";
                            first_delta = false;
                            if (!send_chunk(fd, f)) return false;
                        }
                    }
                }
                break;
            }
        }
        std::string rem_c;
        tc_filter.finish(rem_c);
        if (!rem_c.empty()) {
            std::string f = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{" +
                std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                "\"content\":\"" + json_escape(rem_c) +
                "\"},\"finish_reason\":null}]}\n\n";
            first_delta = false;
            if (!send_chunk(fd, f)) return false;
        }
        if (!tc_filter.calls.empty()) {
            finish_reason = "tool_calls";
            std::string tc_chunk = "data: {\"id\":\"" + req_id + "\",\"object\":\"chat.completion.chunk\",\"created\":" +
                std::to_string(created) + ",\"model\":\"" + esc_model +
                "\",\"choices\":[{\"index\":0,\"delta\":{" +
                std::string(first_delta ? "\"role\":\"assistant\"," : "") +
                "\"tool_calls\":" + format_tool_calls_json(tc_filter.calls, true) +
                "},\"finish_reason\":null}]}\n\n";
            first_delta = false;
            if (!send_chunk(fd, tc_chunk)) return false;
        }
        char fin[512];
        snprintf(fin, sizeof(fin),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%lld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
            "\"usage\":{\"prompt_tokens\":%u,\"completion_tokens\":%u,\"total_tokens\":%u,"
            "\"prompt_tokens_details\":{\"cached_tokens\":%u}}}\n\n"
            "data: [DONE]\n\n",
            req_id.c_str(), created, esc_model.c_str(), finish_reason, pt, gt, pt + gt, ct);
        if (!send_chunk(fd, std::string(fin))) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == THINK_END_ID && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == THINK_START_ID) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { finish_reason = "stop"; break; }
        } else {
            finish_reason = ev.finish_length ? "length" : "stop";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string cleaned_content;
    std::vector<ParsedToolCall> tool_calls;
    extract_glm_tool_calls(content_acc, cleaned_content, tool_calls);
    if (!tool_calls.empty()) {
        content_acc = std::move(cleaned_content);
        finish_reason = "tool_calls";
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 512);
    body.append("{\"id\":\"").append(req_id).append("\",\"object\":\"chat.completion\",\"created\":")
        .append(std::to_string(created)).append(",\"model\":\"").append(esc_model)
        .append("\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"")
        .append(json_escape(content_acc)).append("\"");
    if (!reasoning_acc.empty()) {
        body.append(",\"reasoning_content\":\"").append(json_escape(reasoning_acc)).append("\"");
    }
    if (!tool_calls.empty()) {
        body.append(",\"tool_calls\":").append(format_tool_calls_json(tool_calls, false));
    }
    body.append("},\"finish_reason\":\"").append(finish_reason)
        .append("\"}],\"usage\":{\"prompt_tokens\":").append(std::to_string(pt))
        .append(",\"completion_tokens\":").append(std::to_string(gt))
        .append(",\"total_tokens\":").append(std::to_string(pt + gt))
        .append(",\"prompt_tokens_details\":{\"cached_tokens\":").append(std::to_string(ct)).append("}}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static bool handle_anthropic_messages(int fd, ServerCtx* sc, const HttpRequest& req) {
    ParsedPrompt pp;
    {
        TokGuard tg(sc->worker);
        pp = sc->tok_client->parse_and_tokenize(req.body, "anthropic");
    }
    if (!pp.ok) {
        return send_http_json(fd, 400, "Bad Request", "{\"error\":\"" + json_escape(pp.error) + "\"}", req.keep_alive);
    }
    if (pp.ids.size() >= sc->eng->ecfg.max_ctx) {
        std::string msg = "Prompt length (" + std::to_string(pp.ids.size()) +
                          " tokens) exceeds maximum context length (" + std::to_string(sc->eng->ecfg.max_ctx) + " tokens)";
        return send_http_json(fd, 400, "Bad Request", "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + json_escape(msg) + "\"}}", req.keep_alive);
    }

    auto greq = std::make_shared<GenRequest>();
    greq->prompt_ids = std::move(pp.ids);
    int max_avail = std::max(1, (int)sc->eng->ecfg.max_ctx - (int)greq->prompt_ids.size());
    greq->max_tokens = std::min(pp.max_tokens, max_avail);
    greq->sp.temperature = pp.temperature;
    greq->sp.top_p = pp.top_p;
    greq->sp.top_k = pp.top_k;
    greq->sp.seed = pp.seed;
    greq->in_thinking = pp.in_thinking;
    greq->stop_strings = std::move(pp.stop_strings);
    sc->worker->submit(greq);

    std::string msg_id = gen_hex_id("msg_", 16);
    std::string esc_model = json_escape(sc->model_name);
    bool in_think = greq->in_thinking;
    StreamDetok detok;
    uint32_t pt = 0, ct = 0, gt = 0;
    const char* stop_reason = "max_tokens";

    if (pp.stream) {
        if (!send_sse_headers(fd, req.keep_alive)) { greq->cancelled.store(true); return false; }
        std::string start_ev = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"" +
            msg_id + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model +
            "\",\"content\":[]}}\n\n";
        if (!send_chunk(fd, start_ev)) { greq->cancelled.store(true); return false; }

        int blk_idx = -1;
        int cur_btype = -1;
        std::string content_tail;
        StreamEvent ev;
        while (greq->pop_event(ev)) {
            pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
            if (ev.type == StreamEvent::TOKENS) {
                std::string sse_batch;
                sse_batch.reserve(512);
                std::string cur_delta;
                int delta_btype = in_think ? 0 : 1;
                auto flush_delta = [&]() {
                    if (cur_delta.empty()) return;
                    if (delta_btype != cur_btype) {
                        if (blk_idx >= 0) {
                            sse_batch.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                                     .append(std::to_string(blk_idx)).append("}\n\n");
                        }
                        ++blk_idx;
                        cur_btype = delta_btype;
                        const char* bt = (cur_btype == 0) ? "thinking" : "text";
                        sse_batch.append("event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":")
                                 .append(std::to_string(blk_idx))
                                 .append(",\"content_block\":{\"type\":\"").append(bt).append("\",\"")
                                 .append(bt).append("\":\"\"}}\n\n");
                    }
                    const char* dt = (cur_btype == 0) ? "thinking_delta" : "text_delta";
                    const char* dk = (cur_btype == 0) ? "thinking" : "text";
                    sse_batch.append("event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":")
                             .append(std::to_string(blk_idx))
                             .append(",\"delta\":{\"type\":\"").append(dt).append("\",\"")
                             .append(dk).append("\":\"").append(json_escape(cur_delta)).append("\"}}\n\n");
                    cur_delta.clear();
                };
                bool hit_stop = false;
                for (int i = 0; i < ev.n_toks; ++i) {
                    int32_t tid = ev.toks[i];
                    if (tid == THINK_END_ID && in_think) {
                        cur_delta.append(detok.flush());
                        flush_delta();
                        detok.clear();
                        in_think = false;
                        delta_btype = 1;
                        continue;
                    }
                    if (tid == THINK_START_ID) {
                        if (!in_think) {
                            cur_delta.append(detok.flush());
                            flush_delta();
                            detok.clear();
                            in_think = true;
                            delta_btype = 0;
                        }
                        continue;
                    }
                    std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                    if (!d.empty()) {
                        cur_delta.append(d);
                        if (!in_think && !greq->stop_strings.empty()) {
                            content_tail.append(d);
                            if (content_tail.size() > 256) content_tail.erase(0, content_tail.size() - 256);
                            for (const auto& st : greq->stop_strings) {
                                if (content_tail.size() >= st.size() &&
                                    content_tail.compare(content_tail.size() - st.size(), st.size(), st) == 0) {
                                    greq->cancelled.store(true);
                                    hit_stop = true;
                                    break;
                                }
                            }
                            if (hit_stop) break;
                        }
                    }
                }
                flush_delta();
                if (!sse_batch.empty()) {
                    if (!send_chunk(fd, sse_batch)) { greq->cancelled.store(true); return false; }
                }
                if (hit_stop) { stop_reason = "end_turn"; break; }
            } else {
                stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
                break;
            }
        }
        std::string tail_ev;
        if (blk_idx >= 0) {
            tail_ev.append("event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":")
                   .append(std::to_string(blk_idx)).append("}\n\n");
        }
        tail_ev.append("event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"")
               .append(stop_reason).append("\"},\"usage\":{\"output_tokens\":")
               .append(std::to_string(gt)).append("}}\n\n")
               .append("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n");
        if (!send_chunk(fd, tail_ev)) return false;
        return send_chunk_end(fd);
    }

    std::string reasoning_acc, content_acc;
    StreamEvent ev;
    while (greq->pop_event(ev)) {
        pt = ev.prompt_tokens; ct = ev.cached_tokens; gt = ev.gen_tokens;
        if (ev.type == StreamEvent::TOKENS) {
            bool hit_stop = false;
            for (int i = 0; i < ev.n_toks; ++i) {
                int32_t tid = ev.toks[i];
                if (tid == THINK_END_ID && in_think) {
                    reasoning_acc.append(detok.flush()); detok.clear(); in_think = false; continue;
                }
                if (tid == THINK_START_ID) {
                    if (!in_think) { content_acc.append(detok.flush()); detok.clear(); in_think = true; }
                    continue;
                }
                std::string d = detok.push_bytes(sc->detok->bytes_of(tid));
                if (!d.empty()) {
                    if (in_think) reasoning_acc.append(d);
                    else {
                        content_acc.append(d);
                        for (const auto& st : greq->stop_strings) {
                            if (content_acc.size() >= st.size() &&
                                content_acc.compare(content_acc.size() - st.size(), st.size(), st) == 0) {
                                greq->cancelled.store(true);
                                hit_stop = true;
                                break;
                            }
                        }
                        if (hit_stop) break;
                    }
                }
            }
            if (hit_stop) { stop_reason = "end_turn"; break; }
        } else {
            stop_reason = ev.finish_length ? "max_tokens" : "end_turn";
            std::string tail = detok.flush();
            if (!tail.empty()) (in_think ? reasoning_acc : content_acc).append(tail);
            break;
        }
    }
    std::string body;
    body.reserve(content_acc.size() + reasoning_acc.size() + 384);
    body.append("{\"id\":\"").append(msg_id).append("\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"")
        .append(esc_model).append("\",\"content\":[");
    if (!reasoning_acc.empty()) {
        body.append("{\"type\":\"thinking\",\"thinking\":\"").append(json_escape(reasoning_acc)).append("\"},");
    }
    body.append("{\"type\":\"text\",\"text\":\"").append(json_escape(content_acc))
        .append("\"}],\"stop_reason\":\"").append(stop_reason)
        .append("\",\"usage\":{\"input_tokens\":").append(std::to_string(pt))
        .append(",\"output_tokens\":").append(std::to_string(gt))
        .append(",\"cache_read_input_tokens\":").append(std::to_string(ct)).append("}}");
    return send_http_json(fd, 200, "OK", body, req.keep_alive);
}

static void handle_client(int fd, ServerCtx* sc) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    std::string rbuf;
    rbuf.reserve(16384);
    while (true) {
        HttpRequest req;
        if (!read_http_request(fd, rbuf, req)) break;
        bool ok = false;
        if (req.method == "GET" && (req.path == "/health" || req.path == "/stats")) {
            ok = send_http_json(fd, 200, "OK", make_health_json(sc), req.keep_alive);
        } else if (req.method == "GET" && req.path == "/v1/models") {
            ok = send_http_json(fd, 200, "OK", make_models_json(sc), req.keep_alive);
        } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
            ok = handle_openai_chat(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/completions") {
            ok = handle_openai_completions(fd, sc, req);
        } else if (req.method == "POST" && req.path == "/v1/messages") {
            ok = handle_anthropic_messages(fd, sc, req);
        } else {
            ok = send_http_json(fd, 404, "Not Found", "{\"error\":\"not found\"}", req.keep_alive);
        }
        if (!ok || !req.keep_alive) break;
    }
    ::close(fd);
}

static std::atomic<int> g_listen_fd{-1};
static std::atomic<bool> g_shutdown{false};

static void on_signal(int) {
    g_shutdown.store(true);
    int fd = g_listen_fd.exchange(-1);
    if (fd >= 0) ::close(fd);
}

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    setvbuf(stdout, nullptr, _IONBF, 0);

    std::string home_dir = getenv("HOME") ? getenv("HOME") : ".";
    std::string model_dir = getenv("MODEL_DIR") ? getenv("MODEL_DIR")
                          : (getenv("GLM53_MODEL_DIR") ? getenv("GLM53_MODEL_DIR") : (home_dir + "/models/zhipu/GLM-5.3-MLX-8bit"));
    std::string mtp_dir = getenv("MTP_DIR") ? getenv("MTP_DIR") : "";
    std::string model_name = getenv("MODEL_NAME") ? getenv("MODEL_NAME") : "GLM-5.3-8bit";
    std::string host = getenv("HOST") ? getenv("HOST") : "0.0.0.0";
    int port = getenv("PORT") ? atoi(getenv("PORT")) : 8125;
    const char* mc_env = getenv("MAX_CTX") ? getenv("MAX_CTX") : getenv("GLM53_MAX_CTX");
    uint32_t max_ctx = mc_env ? (uint32_t)strtoul(mc_env, nullptr, 10) : 524288u;
    uint32_t slots = getenv("SLOTS") ? (uint32_t)atoi(getenv("SLOTS")) : 16u;
    std::string peer_ip = getenv("RANK0_IP") ? getenv("RANK0_IP") : "192.168.0.1";
    uint16_t rdma_port = getenv("RDMA_PORT") ? (uint16_t)atoi(getenv("RDMA_PORT")) : 52565u;
    std::string dev0 = "rdma_en13", dev1 = "rdma_en4", dev2 = "rdma_en3", dev3 = "rdma_en2";
    std::string metallib;
    std::string repo_dir = ".";
    std::string py_bin;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : std::string{}; };
        if (a == "--model" || a == "--model-dir") model_dir = next();
        else if (a == "--mtp-dir") mtp_dir = next();
        else if (a == "--model-name") model_name = next();
        else if (a == "--host") host = next();
        else if (a == "--port") port = atoi(next().c_str());
        else if (a == "--max-ctx") max_ctx = (uint32_t)atoi(next().c_str());
        else if (a == "--slots") slots = (uint32_t)atoi(next().c_str());
        else if (a == "--peer-ip") peer_ip = next();
        else if (a == "--rdma-port") rdma_port = (uint16_t)atoi(next().c_str());
        else if (a == "--dev0") dev0 = next();
        else if (a == "--dev1") dev1 = next();
        else if (a == "--dev2") dev2 = next();
        else if (a == "--dev3") dev3 = next();
        else if (a == "--metallib") metallib = next();
        else if (a == "--repo-dir") repo_dir = next();
        else if (a == "--python") py_bin = next();
        else if (a == "--mtp-k") setenv("GLM53_MTP_K", next().c_str(), 1);
        else if (a == "--c4-mtp-k") setenv("GLM53_C4_MTP_K", next().c_str(), 1);
    }

    if (metallib.empty()) {
        std::string cand_lib = repo_dir + "/build/glm53_8bit.metallib";
        std::string cand_src = repo_dir + "/metal";
        metallib = (access(cand_lib.c_str(), R_OK) == 0) ? cand_lib : cand_src;
    }
    if (py_bin.empty()) {
        py_bin = repo_dir + "/.venv/bin/python";
    }

    auto t0 = std::chrono::steady_clock::now();

    // Parallel Boot: load O(1) BPE detokenizer + launch prompt tokenizer helper while RDMA+Weights boot!
    BpeDetokenizer detok;
    TokenizerClient tok_client;
    std::atomic<bool> tok_ok{false};
    std::string helper_py = repo_dir + "/tokenizer_helper.py";
    std::thread tok_boot([&]() {
        bool ok1 = detok.load(model_dir + "/tokenizer.json");
        bool ok2 = ok1 && tok_client.start(py_bin, helper_py, model_dir);
        tok_ok.store(ok2);
    });

    Glm53Engine eng;
    EngineConfig cfg;
    cfg.max_ctx = max_ctx;
    cfg.max_slots = slots;
    if (!eng.init(model_dir, metallib, mtp_dir, cfg, 0, 2, peer_ip, rdma_port, dev0, dev1, dev2, dev3)) {
        fprintf(stderr, "[glm53-8bit-http] FATAL: engine init failed\n");
        tok_boot.join();
        return 1;
    }
    tok_boot.join();
    if (!tok_ok.load()) {
        fprintf(stderr, "[glm53-8bit-http] FATAL: tokenizer init failed\n");
        eng.shutdown();
        return 1;
    }

    NativeEngineWorker worker;
    worker.start(&eng, slots);

    ServerCtx sc;
    sc.eng = &eng;
    sc.worker = &worker;
    sc.detok = &detok;
    sc.tok_client = &tok_client;
    sc.model_name = model_name;

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { perror("socket"); return 1; }
    int yes = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
    if (::bind(lfd, (sockaddr*)&addr, sizeof(addr)) != 0) { perror("bind"); ::close(lfd); return 1; }
    if (::listen(lfd, 128) != 0) { perror("listen"); ::close(lfd); return 1; }
    g_listen_fd.store(lfd);

    double ready_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[glm53-8bit-http] Ready on http://%s:%d in %.2fs (slots=%u, max_ctx=%u, mtp=%d, world_size=2)\n",
            host.c_str(), port, ready_s, slots, max_ctx, eng.weights.has_mtp ? 1 : 0);

    while (!g_shutdown.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(lfd, (sockaddr*)&cli, &clen);
        if (cfd < 0) {
            if (g_shutdown.load()) break;
            continue;
        }
        std::thread(handle_client, cfd, &sc).detach();
    }

    worker.shutdown();
    tok_client.stop();
    eng.shutdown();
    return 0;
}
