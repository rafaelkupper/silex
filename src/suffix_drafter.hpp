#pragma once

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace q4 {

// Wide-64 Adaptive Suffix Drafter:
// Indexes 4-gram and 3-gram suffixes of the conversation history in O(1) per token.
// On code edits, structured JSON, tool calls, or repeated spans, proposes up to K=64
// exact continuation tokens in < 5 us on CPU!
class SuffixDrafter {
public:
    static constexpr int kMaxDraft = 63; // T = 1 anchor + 63 draft = 64 max verify width

    void reset() {
        history_.clear();
        idx4_.clear();
        idx3_.clear();
    }

    void append(int32_t tok) {
        int pos = static_cast<int>(history_.size());
        history_.push_back(tok);
        if (pos >= 3) {
            uint64_t h4 = hash4(history_[pos - 3], history_[pos - 2], history_[pos - 1], history_[pos]);
            auto& v4 = idx4_[h4];
            if (v4.size() >= 8) v4.erase(v4.begin());
            v4.push_back(pos);
        }
        if (pos >= 2) {
            uint64_t h3 = hash3(history_[pos - 2], history_[pos - 1], history_[pos]);
            auto& v3 = idx3_[h3];
            if (v3.size() >= 8) v3.erase(v3.begin());
            v3.push_back(pos);
        }
    }

    void append_batch(const int32_t* toks, int n) {
        for (int i = 0; i < n; ++i) append(toks[i]);
    }

    // Attempt to draft up to `max_k` tokens following the current history tail (ending with `anchor`).
    // Note: `anchor` must ALREADY be the last token in `history_` (or pass current tail).
    // Returns drafted tokens (size 0 if no confident suffix match found).
    std::vector<int32_t> draft(int max_k = kMaxDraft, int min_match_len = 4) const {
        std::vector<int32_t> out;
        const int n = static_cast<int>(history_.size());
        if (n < 5 || max_k <= 0) return out;
        max_k = std::min(max_k, kMaxDraft);

        int best_end = -1;
        int best_mlen = 0;

        auto probe = [&](const std::vector<int>& cands, int base_match) {
            // Search most recent occurrences first (recency bias for edits/repeats!)
            for (int ci = static_cast<int>(cands.size()) - 1; ci >= 0; --ci) {
                int p = cands[ci];
                if (p >= n - 1) continue; // skip self (last position)
                int avail = (n - 1) - p;
                if (avail < 2) continue;  // need at least 2 tokens after match
                // Verify exact match backwards up to 16 tokens
                int mlen = 0;
                int max_back = std::min(16, p + 1);
                while (mlen < max_back && history_[p - mlen] == history_[n - 1 - mlen]) {
                    mlen++;
                }
                if (mlen >= base_match && mlen > best_mlen) {
                    best_mlen = mlen;
                    best_end = p;
                    if (best_mlen >= 16) return;
                }
            }
        };

        uint64_t h4 = hash4(history_[n - 4], history_[n - 3], history_[n - 2], history_[n - 1]);
        auto it4 = idx4_.find(h4);
        if (it4 != idx4_.end()) probe(it4->second, std::max(4, min_match_len));

        if (best_end < 0 && min_match_len <= 3) {
            uint64_t h3 = hash3(history_[n - 3], history_[n - 2], history_[n - 1]);
            auto it3 = idx3_.find(h3);
            if (it3 != idx3_.end()) probe(it3->second, 3);
        }

        if (best_end < 0) return out;

        // Propose continuation tokens from best_end + 1
        // Adaptive width calibrated to CUDA-Graphed verify16 vs eager T=32/64:
        // Only propose Wide-64 on long verbatim spans (>= 16); medium spans (>= 12) use 31; >= 8 uses graphed 15 (T=16)!
        int target_k = (best_mlen >= 16) ? max_k
                     : (best_mlen >= 12) ? std::min(31, max_k)
                                         : std::min(15, max_k);
        int avail = (n - 1) - best_end;
        int k = std::min(target_k, avail);
        // If suffix match is shorter than a DFlash2 block (k < 6), skip unless no better drafter
        if (min_match_len >= 8 && k < 6) return out;
        out.reserve(k);
        for (int i = 1; i <= k; ++i) {
            out.push_back(history_[best_end + i]);
        }
        return out;
    }

private:
    static uint64_t hash4(int32_t a, int32_t b, int32_t c, int32_t d) {
        uint64_t x = uint64_t(uint32_t(a)) * 0x9E3779B97F4A7C15ULL;
        x ^= uint64_t(uint32_t(b)) * 0xBF58476D1CE4E5B9ULL;
        x ^= uint64_t(uint32_t(c)) * 0x94D049BB133111EBULL;
        x ^= uint64_t(uint32_t(d)) * 0xD6E8FEB86659FD93ULL;
        return x ^ (x >> 30);
    }

    static uint64_t hash3(int32_t a, int32_t b, int32_t c) {
        uint64_t x = uint64_t(uint32_t(a)) * 0x9E3779B97F4A7C15ULL;
        x ^= uint64_t(uint32_t(b)) * 0xBF58476D1CE4E5B9ULL;
        x ^= uint64_t(uint32_t(c)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 29);
    }

    std::vector<int32_t> history_;
    std::unordered_map<uint64_t, std::vector<int>> idx4_;
    std::unordered_map<uint64_t, std::vector<int>> idx3_;
};

} // namespace q4
