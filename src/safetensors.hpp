#pragma once

#include "quant_host.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace q4 {

// =============================================================================
// Zero-Dependency Sharded Safetensors Reader + NVFP4 (E2M1) / FP8 (E4M3FN) Host Utils
// =============================================================================

enum class StDtype : uint8_t {
    UNKNOWN = 0,
    F32,
    F16,
    BF16,
    U8,
    I8,
    F8_E4M3,
    I32,
    I64,
};

inline size_t st_dtype_size(StDtype dt) {
    switch (dt) {
        case StDtype::F32:
        case StDtype::I32:     return 4;
        case StDtype::F16:
        case StDtype::BF16:    return 2;
        case StDtype::U8:
        case StDtype::I8:
        case StDtype::F8_E4M3: return 1;
        case StDtype::I64:     return 8;
        default:               return 0;
    }
}

inline StDtype parse_st_dtype(const std::string& s) {
    if (s == "F32")     return StDtype::F32;
    if (s == "F16")     return StDtype::F16;
    if (s == "BF16")    return StDtype::BF16;
    if (s == "U8")      return StDtype::U8;
    if (s == "I8")      return StDtype::I8;
    if (s == "F8_E4M3") return StDtype::F8_E4M3;
    if (s == "I32")     return StDtype::I32;
    if (s == "I64")     return StDtype::I64;
    return StDtype::UNKNOWN;
}

// OCP FP8 E4M3FN (1 sign, 4 exp bias=7, 3 mant; 0x7F/0xFF = NaN, no Inf)
inline float fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f; // NaN -> 0 for safe scale lookup
    float val;
    if (e == 0u) {
        // Subnormal: (-1)^s * 2^(-6) * (m / 8) = (-1)^s * m * 2^(-9)
        val = std::ldexp(float(m), -9);
    } else {
        // Normal: (-1)^s * 2^(e - 7) * (1 + m / 8)
        val = std::ldexp(1.0f + float(m) * 0.125f, int(e) - 7);
    }
    return s ? -val : val;
}

inline const std::array<float, 256>& fp8_e4m3_lut() {
    static const std::array<float, 256> lut = []() {
        std::array<float, 256> t{};
        for (int i = 0; i < 256; ++i) t[size_t(i)] = fp8_e4m3_to_f32(uint8_t(i));
        return t;
    }();
    return lut;
}

// Exact 2 * E2M1 integer LUT: {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
inline constexpr int8_t kE2M1x2Lut[16] = {
    0, 1, 2, 3, 4, 6, 8, 12,
    0, -1, -2, -3, -4, -6, -8, -12
};

inline float e2m1_nibble_to_f32(uint8_t nib) {
    return 0.5f * float(kE2M1x2Lut[nib & 0xFu]);
}

// Host packer: convert ONE ModelOpt NVFP4 row (K multiple of 32, group_size=16)
// into SM86 PRMT-friendly MatNVFP4_SOA layout!
//   src_u8: [K / 2] bytes (lo nibble = even elem, hi nibble = odd elem)
//   src_sc: [K / 16] raw FP8 E4M3FN bytes (1 scale per 16 weights)
//   dst_qs: [K / 2] bytes (per 32-elem sub-block: 4 uint32 words; lo16 = g0[4*w..4*w+3], hi16 = g1[4*w..4*w+3])
//   dst_ds: [K / 32] uint16_t (lo byte = g0 E4M3 scale, hi byte = g1 E4M3 scale)
inline void pack_nvfp4_row_prmt(
    const uint8_t* src_u8,
    const uint8_t* src_sc,
    int K,
    uint8_t* dst_qs,
    uint16_t* dst_ds
) {
    const int n_sub = K / 32;
    for (int sub = 0; sub < n_sub; ++sub) {
        const uint8_t* sq = src_u8 + size_t(sub) * 16ULL;
        uint32_t* dq = reinterpret_cast<uint32_t*>(dst_qs + size_t(sub) * 16ULL);
        for (int w = 0; w < 4; ++w) {
            const uint32_t lo16 = uint32_t(sq[2 * w + 0]) | (uint32_t(sq[2 * w + 1]) << 8);
            const uint32_t hi16 = uint32_t(sq[8 + 2 * w + 0]) | (uint32_t(sq[8 + 2 * w + 1]) << 8);
            dq[w] = lo16 | (hi16 << 16);
        }
        dst_ds[sub] = uint16_t(src_sc[2 * sub + 0]) | (uint16_t(src_sc[2 * sub + 1]) << 8);
    }
}

// Host reference dequantizer for one NVFP4 row (for unit tests & parity checks)
inline void dequant_nvfp4_row_f32(
    const uint8_t* src_u8,
    const uint8_t* src_sc,
    float scale2,
    int K,
    float* dst_f32
) {
    const auto& lut = fp8_e4m3_lut();
    const int n_grp = K / 16;
    for (int g = 0; g < n_grp; ++g) {
        const float sc = lut[src_sc[g]] * scale2;
        const uint8_t* sq = src_u8 + size_t(g) * 8ULL;
        float* out = dst_f32 + size_t(g) * 16ULL;
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = sq[j];
            out[2 * j + 0] = e2m1_nibble_to_f32(b & 0xFu) * sc;
            out[2 * j + 1] = e2m1_nibble_to_f32(b >> 4)   * sc;
        }
    }
}

struct StTensorView {
    std::string name;
    StDtype dtype = StDtype::UNKNOWN;
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    uint64_t numel() const {
        if (shape.empty()) return 1; // scalar []
        uint64_t n = 1;
        for (int64_t d : shape) {
            if (d <= 0) return 0;
            n *= uint64_t(d);
        }
        return n;
    }
};

struct SafetensorsShard {
    int fd = -1;
    uint8_t* base = nullptr;
    size_t file_size = 0;
    size_t data_base = 0;
    std::unordered_map<std::string, StTensorView> tensors;

    SafetensorsShard() = default;
    ~SafetensorsShard() { close(); }
    SafetensorsShard(const SafetensorsShard&) = delete;
    SafetensorsShard& operator=(const SafetensorsShard&) = delete;

    void close() {
        tensors.clear();
        if (base && base != MAP_FAILED) ::munmap(base, file_size);
        base = nullptr;
        file_size = 0;
        data_base = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }

    static bool parse_header_json(const std::string& hdr,
                                  const uint8_t* data_ptr,
                                  size_t data_avail,
                                  std::unordered_map<std::string, StTensorView>& out,
                                  std::string& err) {
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos;
        };
        auto parse_str = [&](std::string& s) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            ++pos;
            s.clear();
            while (pos < hdr.size() && hdr[pos] != '"') {
                if (hdr[pos] == '\\' && pos + 1 < hdr.size()) {
                    ++pos;
                    char c = hdr[pos++];
                    if (c == 'n') s.push_back('\n');
                    else if (c == 't') s.push_back('\t');
                    else if (c == 'r') s.push_back('\r');
                    else s.push_back(c);
                } else {
                    s.push_back(hdr[pos++]);
                }
            }
            if (pos >= hdr.size() || hdr[pos] != '"') return false;
            ++pos;
            return true;
        };
        auto parse_u64 = [&](uint64_t& v) -> bool {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] < '0' || hdr[pos] > '9') return false;
            v = 0;
            while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') {
                uint64_t d = uint64_t(hdr[pos++] - '0');
                if (v > (UINT64_MAX - d) / 10ULL) return false;
                v = v * 10ULL + d;
            }
            return true;
        };
        constexpr int kMaxJsonDepth = 64;
        auto skip_value = [&](auto&& self, int depth) -> bool {
            if (depth > kMaxJsonDepth) return false;
            skip_ws();
            if (pos >= hdr.size()) return false;
            char c = hdr[pos];
            if (c == '"') { std::string tmp; return parse_str(tmp); }
            if (c == '{') {
                ++pos;
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return true; }
                while (pos < hdr.size()) {
                    std::string k;
                    if (!parse_str(k)) return false;
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != ':') return false;
                    ++pos;
                    if (!self(self, depth + 1)) return false;
                    skip_ws();
                    if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
                    if (pos < hdr.size() && hdr[pos] == '}') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            if (c == '[') {
                ++pos;
                skip_ws();
                if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return true; }
                while (pos < hdr.size()) {
                    if (!self(self, depth + 1)) return false;
                    skip_ws();
                    if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
                    if (pos < hdr.size() && hdr[pos] == ']') { ++pos; return true; }
                    return false;
                }
                return false;
            }
            while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']' &&
                   hdr[pos] != ' ' && hdr[pos] != '\n' && hdr[pos] != '\r' && hdr[pos] != '\t') ++pos;
            return true;
        };

        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '{') { err = "safetensors header missing '{'"; return false; }
        ++pos;
        skip_ws();
        if (pos < hdr.size() && hdr[pos] == '}') return true;

        while (pos < hdr.size()) {
            std::string tname;
            if (!parse_str(tname)) { err = "safetensors header malformed key"; return false; }
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] != ':') { err = "safetensors header missing ':'"; return false; }
            ++pos;
            if (tname == "__metadata__") {
                if (!skip_value(skip_value, 0)) { err = "safetensors header malformed __metadata__"; return false; }
            } else {
                skip_ws();
                if (pos >= hdr.size() || hdr[pos] != '{') { err = "safetensors tensor entry missing '{'"; return false; }
                ++pos;
                StTensorView tv;
                tv.name = tname;
                uint64_t off0 = 0, off1 = 0;
                bool has_off = false;
                while (pos < hdr.size()) {
                    skip_ws();
                    if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
                    std::string field;
                    if (!parse_str(field)) { err = "safetensors malformed field key"; return false; }
                    skip_ws();
                    if (pos >= hdr.size() || hdr[pos] != ':') { err = "safetensors missing field ':'"; return false; }
                    ++pos;
                    if (field == "dtype") {
                        std::string ds;
                        if (!parse_str(ds)) { err = "safetensors bad dtype"; return false; }
                        tv.dtype = parse_st_dtype(ds);
                    } else if (field == "shape") {
                        skip_ws();
                        if (pos >= hdr.size() || hdr[pos] != '[') { err = "safetensors bad shape"; return false; }
                        ++pos;
                        skip_ws();
                        while (pos < hdr.size() && hdr[pos] != ']') {
                            uint64_t dim = 0;
                            if (!parse_u64(dim)) { err = "safetensors bad shape dim"; return false; }
                            tv.shape.push_back(int64_t(dim));
                            skip_ws();
                            if (pos < hdr.size() && hdr[pos] == ',') { ++pos; skip_ws(); }
                        }
                        if (pos >= hdr.size() || hdr[pos] != ']') { err = "safetensors unclosed shape"; return false; }
                        ++pos;
                    } else if (field == "data_offsets") {
                        skip_ws();
                        if (pos >= hdr.size() || hdr[pos] != '[') { err = "safetensors bad data_offsets"; return false; }
                        ++pos;
                        if (!parse_u64(off0)) { err = "safetensors bad off0"; return false; }
                        skip_ws();
                        if (pos >= hdr.size() || hdr[pos] != ',') { err = "safetensors bad offsets comma"; return false; }
                        ++pos;
                        if (!parse_u64(off1)) { err = "safetensors bad off1"; return false; }
                        skip_ws();
                        if (pos >= hdr.size() || hdr[pos] != ']') { err = "safetensors unclosed offsets"; return false; }
                        ++pos;
                        has_off = true;
                    } else {
                        if (!skip_value(skip_value, 0)) { err = "safetensors bad unknown field"; return false; }
                    }
                    skip_ws();
                    if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                }
                if (!has_off || off1 < off0 || off1 > data_avail) {
                    err = "safetensors out-of-range data_offsets for tensor: " + tname;
                    return false;
                }
                tv.data = data_ptr + off0;
                tv.nbytes = size_t(off1 - off0);
                out.emplace(std::move(tname), std::move(tv));
            }
            skip_ws();
            if (pos < hdr.size() && hdr[pos] == ',') { ++pos; continue; }
            if (pos < hdr.size() && hdr[pos] == '}') { ++pos; break; }
            err = "safetensors unexpected token in root object";
            return false;
        }
        return true;
    }

    bool open(const std::string& path, std::string& err) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) { err = "cannot open safetensors: " + path; return false; }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            err = "fstat failed or safetensors too small: " + path;
            close();
            return false;
        }
        file_size = size_t(st.st_size);
        void* p = ::mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) { err = "mmap failed: " + path; close(); return false; }
        base = reinterpret_cast<uint8_t*>(p);

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (hdr_len == 0 || hdr_len > 256ULL * 1024ULL * 1024ULL || 8ULL + hdr_len > file_size) {
            err = "corrupt safetensors header length in " + path;
            close();
            return false;
        }
        data_base = size_t(8ULL + hdr_len);
        std::string hdr(reinterpret_cast<const char*>(base + 8), size_t(hdr_len));
        if (!parse_header_json(hdr, base + data_base, file_size - data_base, tensors, err)) {
            close();
            return false;
        }
        return true;
    }
};

// Multi-shard Hugging Face safetensors directory (or single .safetensors file)
struct SafetensorsModel {
    std::string dir_path;
    std::unordered_map<std::string, std::string> weight_map; // tensor_name -> filename
    std::unordered_map<std::string, std::unique_ptr<SafetensorsShard>> shards;
    bool is_single_file = false;

    void close() {
        shards.clear();
        weight_map.clear();
        dir_path.clear();
        is_single_file = false;
    }

    static bool is_safe_shard_filename(const std::string& fn) {
        if (fn.empty() || fn == "." || fn == "..") return false;
        if (fn.find('/') != std::string::npos || fn.find('\\') != std::string::npos) return false;
        if (fn.find("..") != std::string::npos) return false;
        if (fn.find('\0') != std::string::npos) return false;
        return true;
    }

    static bool is_safetensors_path(const std::string& path) {
        struct stat st{};
        if (::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return true;
        auto ends_with = [&](const char* suf) {
            size_t sl = std::strlen(suf);
            return path.size() >= sl && path.compare(path.size() - sl, sl, suf) == 0;
        };
        return ends_with(".safetensors") || ends_with("model.safetensors.index.json");
    }

    bool open(const std::string& path, std::string& err) {
        close();
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) {
            err = "cannot stat safetensors path: " + path;
            return false;
        }
        std::string index_path;
        if (S_ISDIR(st.st_mode)) {
            dir_path = path;
            while (dir_path.size() > 1 && dir_path.back() == '/') dir_path.pop_back();
            std::string candidate_idx = dir_path + "/model.safetensors.index.json";
            std::string candidate_single = dir_path + "/model.safetensors";
            struct stat st2{};
            if (::stat(candidate_idx.c_str(), &st2) == 0) {
                index_path = candidate_idx;
            } else if (::stat(candidate_single.c_str(), &st2) == 0) {
                is_single_file = true;
                auto sh = std::make_unique<SafetensorsShard>();
                if (!sh->open(candidate_single, err)) return false;
                shards["model.safetensors"] = std::move(sh);
                return true;
            } else {
                err = "directory has neither model.safetensors.index.json nor model.safetensors: " + path;
                return false;
            }
        } else if (path.size() >= 12 && path.compare(path.size() - 12, 12, ".safetensors") == 0) {
            is_single_file = true;
            auto sh = std::make_unique<SafetensorsShard>();
            if (!sh->open(path, err)) return false;
            shards[path] = std::move(sh);
            return true;
        } else {
            // Direct path to model.safetensors.index.json
            index_path = path;
            auto slash = path.find_last_of('/');
            dir_path = (slash == std::string::npos) ? "." : path.substr(0, slash);
        }

        // Parse model.safetensors.index.json -> "weight_map": { "tensor": "shard.safetensors", ... }
        FILE* f = std::fopen(index_path.c_str(), "rb");
        if (!f) { err = "cannot open index json: " + index_path; return false; }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        if (sz <= 0 || sz > 256L * 1024L * 1024L) {
            std::fclose(f);
            err = "invalid index json size: " + index_path;
            return false;
        }
        std::string js(size_t(sz), '\0');
        if (std::fread(js.data(), 1, size_t(sz), f) != size_t(sz)) {
            std::fclose(f);
            err = "failed reading index json: " + index_path;
            return false;
        }
        std::fclose(f);

        auto wm_pos = js.find("\"weight_map\"");
        if (wm_pos == std::string::npos) {
            err = "index json missing weight_map: " + index_path;
            return false;
        }
        size_t pos = js.find('{', wm_pos);
        if (pos == std::string::npos) {
            err = "index json weight_map missing '{'";
            return false;
        }
        ++pos;
        auto skip_ws = [&]() {
            while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\n' || js[pos] == '\r' || js[pos] == '\t')) ++pos;
        };
        auto parse_str = [&](std::string& s) -> bool {
            skip_ws();
            if (pos >= js.size() || js[pos] != '"') return false;
            ++pos;
            s.clear();
            while (pos < js.size() && js[pos] != '"') {
                if (js[pos] == '\\' && pos + 1 < js.size()) { ++pos; s.push_back(js[pos++]); }
                else s.push_back(js[pos++]);
            }
            if (pos >= js.size() || js[pos] != '"') return false;
            ++pos;
            return true;
        };
        while (pos < js.size()) {
            skip_ws();
            if (pos < js.size() && js[pos] == '}') break;
            std::string k, v;
            if (!parse_str(k)) { err = "index json bad key in weight_map"; return false; }
            skip_ws();
            if (pos >= js.size() || js[pos] != ':') { err = "index json missing ':'"; return false; }
            ++pos;
            if (!parse_str(v)) { err = "index json bad val in weight_map"; return false; }
            if (!is_safe_shard_filename(v)) {
                err = "index json unsafe shard filename: " + v;
                return false;
            }
            weight_map.emplace(std::move(k), std::move(v));
            skip_ws();
            if (pos < js.size() && js[pos] == ',') ++pos;
        }
        if (weight_map.empty()) {
            err = "index json weight_map is empty: " + index_path;
            return false;
        }
        return true;
    }

    const StTensorView* find(const std::string& name, std::string& err) {
        if (is_single_file) {
            auto& sh = shards.begin()->second;
            auto it = sh->tensors.find(name);
            return (it != sh->tensors.end()) ? &it->second : nullptr;
        }
        auto wmit = weight_map.find(name);
        if (wmit == weight_map.end()) return nullptr;
        const std::string& fname = wmit->second;
        if (!is_safe_shard_filename(fname)) {
            err = "unsafe shard filename: " + fname;
            return nullptr;
        }
        auto sit = shards.find(fname);
        if (sit == shards.end()) {
            auto sh = std::make_unique<SafetensorsShard>();
            if (!sh->open(dir_path + "/" + fname, err)) return nullptr;
            sit = shards.emplace(fname, std::move(sh)).first;
        }
        auto tit = sit->second->tensors.find(name);
        return (tit != sit->second->tensors.end()) ? &tit->second : nullptr;
    }

    bool has_key(const std::string& name) const {
        if (is_single_file) {
            return shards.begin()->second->tensors.count(name) > 0;
        }
        return weight_map.count(name) > 0;
    }
};

// =============================================================================
// Host Safetensors Tensor Converters (BF16 / F16 / F32 / F8_E4M3 -> F32 / Q8_0 SOA)
// =============================================================================

inline bool read_st_scalar_f32(const StTensorView* t, float& out, std::string& err) {
    if (!t || !t->data) { err = "read_st_scalar_f32: null tensor"; return false; }
    if (t->dtype == StDtype::F32 && t->nbytes >= 4) {
        std::memcpy(&out, t->data, 4);
        return true;
    }
    if (t->dtype == StDtype::BF16 && t->nbytes >= 2) {
        uint16_t b = 0; std::memcpy(&b, t->data, 2);
        uint32_t u = uint32_t(b) << 16;
        std::memcpy(&out, &u, 4);
        return true;
    }
    if (t->dtype == StDtype::F16 && t->nbytes >= 2) {
        uint16_t b = 0; std::memcpy(&b, t->data, 2);
        out = fp16_bits_to_f32(b);
        return true;
    }
    err = "read_st_scalar_f32: unsupported dtype for " + t->name;
    return false;
}

inline bool read_st_1d_f32(const StTensorView* t, size_t count, float* dst, std::string& err, float add_offset = 0.0f) {
    if (!t || !t->data) { err = "read_st_1d_f32: null tensor"; return false; }
    const size_t esz = st_dtype_size(t->dtype);
    if (esz == 0 || t->nbytes < count * esz) {
        err = "read_st_1d_f32: insufficient bytes in " + t->name;
        return false;
    }
    if (t->dtype == StDtype::F32) {
        const float* s = reinterpret_cast<const float*>(t->data);
        for (size_t i = 0; i < count; ++i) dst[i] = s[i] + add_offset;
        return true;
    }
    if (t->dtype == StDtype::BF16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data);
        for (size_t i = 0; i < count; ++i) {
            uint32_t u = uint32_t(s[i]) << 16;
            float v; std::memcpy(&v, &u, 4);
            dst[i] = v + add_offset;
        }
        return true;
    }
    if (t->dtype == StDtype::F16) {
        const uint16_t* s = reinterpret_cast<const uint16_t*>(t->data);
        for (size_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_f32(s[i]) + add_offset;
        return true;
    }
    err = "read_st_1d_f32: unsupported dtype for " + t->name;
    return false;
}

inline bool unpack_st_rows_to_f32_checked(
    const StTensorView* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    float* dst_f32,
    std::string& err,
    float fp8_scale = 1.0f
) {
    if (!t || !t->data) { err = "unpack_st_rows_to_f32: null tensor"; return false; }
    const size_t esz = st_dtype_size(t->dtype);
    if (esz == 0 || cols <= 0) { err = "unpack_st_rows_to_f32: bad dtype/cols for " + t->name; return false; }
    const uint64_t end_row = uint64_t(start_row) + uint64_t(n_rows);
    if (end_row < uint64_t(start_row) || end_row * uint64_t(cols) * esz > t->nbytes) {
        err = "unpack_st_rows_to_f32: out-of-range rows for " + t->name;
        return false;
    }
    if (t->dtype == StDtype::BF16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data) + start_row * size_t(cols);
        const size_t total = n_rows * size_t(cols);
        for (size_t i = 0; i < total; ++i) {
            uint32_t u = uint32_t(src[i]) << 16;
            std::memcpy(dst_f32 + i, &u, 4);
        }
        return true;
    }
    if (t->dtype == StDtype::F32) {
        std::memcpy(dst_f32, reinterpret_cast<const float*>(t->data) + start_row * size_t(cols),
                    n_rows * size_t(cols) * sizeof(float));
        return true;
    }
    if (t->dtype == StDtype::F16) {
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data) + start_row * size_t(cols);
        const size_t total = n_rows * size_t(cols);
        for (size_t i = 0; i < total; ++i) dst_f32[i] = fp16_bits_to_f32(src[i]);
        return true;
    }
    if (t->dtype == StDtype::F8_E4M3) {
        const auto& lut = fp8_e4m3_lut();
        const uint8_t* src = t->data + start_row * size_t(cols);
        const size_t total = n_rows * size_t(cols);
        for (size_t i = 0; i < total; ++i) dst_f32[i] = lut[src[i]] * fp8_scale;
        return true;
    }
    err = "unpack_st_rows_to_f32: unsupported dtype for " + t->name;
    return false;
}

inline bool unpack_st_rows_to_soa_q8_checked(
    const StTensorView* t,
    size_t start_row,
    size_t n_rows,
    int cols,
    int8_t* dst_qs,
    uint16_t* dst_d,
    std::string& err,
    float fp8_scale = 1.0f
) {
    if (cols <= 0 || (cols % 32) != 0) {
        err = "unpack_st_rows_to_soa_q8: cols must be multiple of 32";
        return false;
    }
    std::vector<float> row_f(static_cast<size_t>(cols));
    const size_t nb32 = size_t(cols / 32);
    for (size_t r = 0; r < n_rows; ++r) {
        if (!unpack_st_rows_to_f32_checked(t, start_row + r, 1, cols, row_f.data(), err, fp8_scale)) {
            return false;
        }
        quantize_f32_row_to_q8_soa(row_f.data(), cols, dst_qs + r * size_t(cols), dst_d + r * nb32);
    }
    return true;
}

// Host FP8 PLE shard table (128 shards x [1250028, 128] F8_E4M3 + single global weight_scale)
struct Fp8PleTable {
    std::array<const uint8_t*, 128> shard_data{};
    size_t rows_per_shard = 1250028;
    float weight_scale = 1.0f;
    bool valid = false;

    void lookup_row(uint64_t flat_row, float* out_128) const {
        const size_t sh = size_t(flat_row / rows_per_shard);
        const size_t lr = size_t(flat_row % rows_per_shard);
        if (!valid || sh >= 128 || !shard_data[sh]) {
            std::memset(out_128, 0, 128 * sizeof(float));
            return;
        }
        const auto& lut = fp8_e4m3_lut();
        const uint8_t* row = shard_data[sh] + lr * 128ULL;
        const float sc = weight_scale;
        for (int i = 0; i < 128; ++i) out_128[i] = lut[row[i]] * sc;
    }
};

} // namespace q4
