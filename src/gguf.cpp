#include "gguf.hpp"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace q4 {

GgmlTypeInfo ggml_type_info(GgmlType t) {
    switch (t) {
        case GgmlType::F32:     return {"F32",     1,   4};
        case GgmlType::F16:     return {"F16",     1,   2};
        case GgmlType::BF16:    return {"BF16",    1,   2};
        case GgmlType::Q4_0:    return {"Q4_0",    32,  18};
        case GgmlType::Q4_1:    return {"Q4_1",    32,  20};
        case GgmlType::Q5_0:    return {"Q5_0",    32,  22};
        case GgmlType::Q5_1:    return {"Q5_1",    32,  24};
        case GgmlType::Q8_0:    return {"Q8_0",    32,  34};
        case GgmlType::Q8_1:    return {"Q8_1",    32,  36};
        case GgmlType::Q2_K:    return {"Q2_K",    256, 84};
        case GgmlType::Q3_K:    return {"Q3_K",    256, 110};
        case GgmlType::Q4_K:    return {"Q4_K",    256, 144};
        case GgmlType::Q5_K:    return {"Q5_K",    256, 176};
        case GgmlType::Q6_K:    return {"Q6_K",    256, 210};
        case GgmlType::Q8_K:    return {"Q8_K",    256, 292};
        case GgmlType::IQ2_XXS: return {"IQ2_XXS", 256, 66};
        case GgmlType::IQ2_XS:  return {"IQ2_XS",  256, 74};
        case GgmlType::IQ3_XXS: return {"IQ3_XXS", 256, 98};
        case GgmlType::IQ1_S:   return {"IQ1_S",   256, 50};
        case GgmlType::IQ4_NL:  return {"IQ4_NL",  32,  18};
        case GgmlType::IQ3_S:   return {"IQ3_S",   256, 110};
        case GgmlType::IQ2_S:   return {"IQ2_S",   256, 82};
        case GgmlType::IQ4_XS:  return {"IQ4_XS",  256, 136};
        default:                return {"UNKNOWN", 1,   1};
    }
}

namespace {

struct Cursor {
    const uint8_t* ptr;
    const uint8_t* end;

    bool need(size_t n) const { return size_t(end - ptr) >= n; }

    template <typename T>
    bool read(T& out) {
        if (!need(sizeof(T))) return false;
        std::memcpy(&out, ptr, sizeof(T));
        ptr += sizeof(T);
        return true;
    }

    bool read_string(std::string& out) {
        uint64_t len = 0;
        if (!read(len) || !need(len)) return false;
        out.assign(reinterpret_cast<const char*>(ptr), len);
        ptr += len;
        return true;
    }

    bool skip_val(uint32_t vtype) {
        static const size_t scalar_sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (vtype < 13 && scalar_sz[vtype] > 0) {
            if (!need(scalar_sz[vtype])) return false;
            ptr += scalar_sz[vtype];
            return true;
        }
        if (vtype == 8) {
            std::string tmp;
            return read_string(tmp);
        }
        if (vtype == 9) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!read(et) || !read(cnt)) return false;
            if (et < 13 && scalar_sz[et] > 0) {
                size_t bytes = scalar_sz[et] * cnt;
                if (!need(bytes)) return false;
                ptr += bytes;
                return true;
            }
            for (uint64_t i = 0; i < cnt; ++i) {
                if (!skip_val(et)) return false;
            }
            return true;
        }
        return false;
    }
};

} // namespace

GgufFile::~GgufFile() { close(); }

void GgufFile::close() {
    if (base_ && base_ != MAP_FAILED) {
        munmap(base_, file_size_);
    }
    base_ = nullptr;
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    kv_.clear();
    tensors_.clear();
    index_.clear();
}

bool GgufFile::open(const std::string& path, std::string& err) {
    close();
    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        err = "open failed: " + path;
        return false;
    }
    struct stat st {};
    if (fstat(fd_, &st) != 0 || st.st_size < 24) {
        err = "fstat failed or file too small: " + path;
        close();
        return false;
    }
    file_size_ = uint64_t(st.st_size);
    void* mapped = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (mapped == MAP_FAILED) {
        err = "mmap failed: " + path;
        close();
        return false;
    }
    base_ = static_cast<uint8_t*>(mapped);

    Cursor cur{base_, base_ + file_size_};
    char magic[4];
    if (!cur.need(4)) { err = "truncated magic"; close(); return false; }
    std::memcpy(magic, cur.ptr, 4);
    cur.ptr += 4;
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        err = "bad GGUF magic";
        close();
        return false;
    }
    uint64_t n_tensors = 0, n_kv = 0;
    if (!cur.read(version_) || !cur.read(n_tensors) || !cur.read(n_kv)) {
        err = "truncated header";
        close();
        return false;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vtype = 0;
        if (!cur.read_string(key) || !cur.read(vtype)) {
            err = "truncated kv entry";
            close();
            return false;
        }
        if (vtype == 0) { uint8_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = uint64_t(v); }
        else if (vtype == 1) { int8_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = int64_t(v); }
        else if (vtype == 2) { uint16_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = uint64_t(v); }
        else if (vtype == 3) { int16_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = int64_t(v); }
        else if (vtype == 4) { uint32_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = uint64_t(v); }
        else if (vtype == 5) { int32_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = int64_t(v); }
        else if (vtype == 6) { float v; if (!cur.read(v)) { close(); return false; } kv_[key] = double(v); }
        else if (vtype == 7) { uint8_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = (v != 0); }
        else if (vtype == 8) { std::string v; if (!cur.read_string(v)) { close(); return false; } kv_[key] = std::move(v); }
        else if (vtype == 10) { uint64_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = v; }
        else if (vtype == 11) { int64_t v; if (!cur.read(v)) { close(); return false; } kv_[key] = v; }
        else if (vtype == 12) { double v; if (!cur.read(v)) { close(); return false; } kv_[key] = v; }
        else {
            if (!cur.skip_val(vtype)) {
                err = "failed skipping array kv: " + key;
                close();
                return false;
            }
        }
        if (key == "general.alignment") {
            alignment = uint64_t(get_i64("general.alignment", 32));
        }
    }

    tensors_.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GgufTensor t;
        uint32_t nd = 0, dtype = 0;
        if (!cur.read_string(t.name) || !cur.read(nd)) {
            err = "truncated tensor header";
            close();
            return false;
        }
        t.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!cur.read(t.dims[d])) { err = "truncated dims"; close(); return false; }
        }
        if (!cur.read(dtype) || !cur.read(t.offset)) {
            err = "truncated tensor type/offset";
            close();
            return false;
        }
        t.type = static_cast<GgmlType>(dtype);
        auto info = ggml_type_info(t.type);
        t.nbytes = (t.nelements() / info.block_size) * info.type_size;
        index_[t.name] = tensors_.size();
        tensors_.push_back(std::move(t));
    }

    uint64_t pos = uint64_t(cur.ptr - base_);
    data_offset_ = (pos + alignment - 1) & ~(alignment - 1);
    for (auto& t : tensors_) {
        if (data_offset_ + t.offset + t.nbytes > file_size_) {
            err = "tensor out of file bounds: " + t.name;
            close();
            return false;
        }
        t.data = base_ + data_offset_ + t.offset;
    }
    return true;
}

const GgufTensor* GgufFile::find(const std::string& name) const {
    auto it = index_.find(name);
    return it == index_.end() ? nullptr : &tensors_[it->second];
}

int64_t GgufFile::get_i64(const std::string& key, int64_t fallback) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return fallback;
    if (auto* p = std::get_if<int64_t>(&it->second)) return *p;
    if (auto* p = std::get_if<uint64_t>(&it->second)) return int64_t(*p);
    return fallback;
}

double GgufFile::get_f64(const std::string& key, double fallback) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return fallback;
    if (auto* p = std::get_if<double>(&it->second)) return *p;
    if (auto* p = std::get_if<int64_t>(&it->second)) return double(*p);
    if (auto* p = std::get_if<uint64_t>(&it->second)) return double(*p);
    return fallback;
}

std::string GgufFile::get_str(const std::string& key, const std::string& fallback) const {
    auto it = kv_.find(key);
    if (it == kv_.end()) return fallback;
    if (auto* p = std::get_if<std::string>(&it->second)) return *p;
    return fallback;
}

} // namespace q4
