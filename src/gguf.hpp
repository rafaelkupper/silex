#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace q4 {

enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
};

struct GgmlTypeInfo {
    const char* name;
    uint32_t block_size;
    uint32_t type_size;
};

GgmlTypeInfo ggml_type_info(GgmlType t);

struct GgufTensor {
    std::string name;
    std::vector<uint64_t> dims; // GGML order: dims[0] = ne0 (innermost/contiguous)
    GgmlType type = GgmlType::F32;
    uint64_t offset = 0;        // relative to data_offset
    uint64_t nbytes = 0;
    const uint8_t* data = nullptr; // pointer inside mmap

    uint64_t nelements() const {
        uint64_t n = 1;
        for (uint64_t d : dims) n *= d;
        return n;
    }
};

using GgufScalar = std::variant<uint64_t, int64_t, double, bool, std::string>;

class GgufFile {
public:
    GgufFile() = default;
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    bool open(const std::string& path, std::string& err);
    void close();

    uint32_t version() const { return version_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t file_size() const { return file_size_; }

    const std::unordered_map<std::string, GgufScalar>& kv() const { return kv_; }
    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const GgufTensor* find(const std::string& name) const;

    int64_t get_i64(const std::string& key, int64_t fallback = -1) const;
    double get_f64(const std::string& key, double fallback = 0.0) const;
    std::string get_str(const std::string& key, const std::string& fallback = "") const;

private:
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    uint64_t file_size_ = 0;
    uint32_t version_ = 0;
    uint64_t data_offset_ = 0;
    std::unordered_map<std::string, GgufScalar> kv_;
    std::vector<GgufTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
};

} // namespace q4
