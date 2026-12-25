#pragma once
#include <cstdint>
#include <cstring>
#include <list>
#include <vector>

namespace glm53 {

// Exact Prefix Cache for GLM-5.3-4bit (78 MLA KV layers + 21 Full Indexer K layers + MTP KV/Idx + last h_norm)
// Stores compact host-side byte snapshots of prefix tokens up to max_bytes (default 8 GiB on 512 GiB M5 Ultra).
struct PrefixEntry {
    std::vector<int32_t> tokens;
    uint32_t n_tok = 0; // number of tokens whose KV is cached (typically prompt_len - 1)
    uint32_t n_mtp = 0; // number of MTP positions cached (typically n_tok - 1 when n_tok >= 1)
    std::vector<uint8_t> kv_data;   // [n_kv_layers, n_tok, 576 * 2]
    std::vector<uint8_t> idx_data;  // [n_idx_layers, n_tok, 128 * 2]
    std::vector<uint8_t> last_h;    // [6144 * 2] BF16 (normed hidden at n_tok - 1 for MTP sync)
    size_t total_bytes = 0;
};

class PrefixCache {
public:
    explicit PrefixCache(size_t max_bytes = 4ull * 1024ull * 1024ull * 1024ull)
        : max_bytes_(max_bytes) {}

    // Find longest cached prefix (exact OR zero-copy sub-prefix >= 64 toks) strictly shorter than tokens.size()
    const PrefixEntry* match(const int32_t* tokens, size_t len, uint32_t& out_match_len) {
        out_match_len = 0;
        if (len < 2) return nullptr;
        auto best_it = lru_.end();
        uint32_t best_len = 0;
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            uint32_t max_cmp = (uint32_t)std::min((size_t)it->n_tok, len - 1);
            if (max_cmp <= best_len) continue;
            uint32_t m = 0;
            while (m < max_cmp && it->tokens[m] == tokens[m]) ++m;
            if ((m == it->n_tok || m >= 64u) && m > best_len) {
                best_len = m;
                best_it = it;
            }
        }
        if (best_it == lru_.end() || best_len == 0) return nullptr;
        // Move to front of LRU
        if (best_it != lru_.begin()) lru_.splice(lru_.begin(), lru_, best_it);
        out_match_len = best_len;
        return &(*lru_.begin());
    }

    void insert(PrefixEntry&& entry) {
        entry.total_bytes = entry.kv_data.size() + entry.idx_data.size() + entry.last_h.size();
        if (entry.total_bytes > max_bytes_) return;
        // Remove duplicate exact key if present
        for (auto it = lru_.begin(); it != lru_.end(); ++it) {
            if (it->n_tok == entry.n_tok && it->tokens == entry.tokens) {
                used_bytes_ -= it->total_bytes;
                lru_.erase(it);
                break;
            }
        }
        while (!lru_.empty() && used_bytes_ + entry.total_bytes > max_bytes_) {
            used_bytes_ -= lru_.back().total_bytes;
            lru_.pop_back();
        }
        used_bytes_ += entry.total_bytes;
        lru_.push_front(std::move(entry));
    }

    size_t num_entries() const { return lru_.size(); }
    size_t used_bytes() const { return used_bytes_; }
    size_t max_bytes() const { return max_bytes_; }

private:
    size_t max_bytes_;
    size_t used_bytes_ = 0;
    std::list<PrefixEntry> lru_;
};

} // namespace glm53
