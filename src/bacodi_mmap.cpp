// src/bacodi_mmap.cpp — Cargador zero-copy mmap + SHA-256 puro C++20 + parser de manifiesto
#include "bacodi_mmap.hpp"

#include <array>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace codi {
namespace {

// SHA-256 puro C++20 (cero dependencias externas)
class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_bytes_ = 0;
        buf_len_ = 0;
    }

    void update(const uint8_t* data, size_t len) {
        total_bytes_ += len;
        size_t i = 0;
        while (i < len) {
            size_t avail = 64 - buf_len_;
            size_t take = (len - i < avail) ? (len - i) : avail;
            std::memcpy(buf_ + buf_len_, data + i, take);
            buf_len_ += take;
            i += take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() {
        uint64_t total_bits = total_bytes_ * 8ULL;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0x00;
        while (buf_len_ != 56) update(&zero, 1);
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((total_bits >> (56 - i * 8)) & 0xFFu);
        update(len_be, 8);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[i * 4 + 0] = static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
            out[i * 4 + 1] = static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
            out[i * 4 + 2] = static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
            out[i * 4 + 3] = static_cast<uint8_t>(h_[i] & 0xFFu);
        }
        return out;
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t blk[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(blk[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }

    uint32_t h_[8]{};
    uint64_t total_bytes_ = 0;
    uint8_t  buf_[64]{};
    size_t   buf_len_ = 0;
};

// Helpers mínimos para extraer campos del manifest JSON plano generado por BacodiWriter
bool find_json_value_pos(const std::string& json, const std::string& key, size_t& out_pos) {
    std::string needle = "\"" + key + "\":";
    size_t pos = json.find(needle);
    if (pos == std::string::npos) return false;
    pos += needle.size();
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos]))) ++pos;
    out_pos = pos;
    return pos < json.size();
}

uint32_t json_get_u32(const std::string& json, const std::string& key, uint32_t def) {
    size_t pos = 0;
    if (!find_json_value_pos(json, key, pos)) return def;
    return static_cast<uint32_t>(std::strtoul(json.c_str() + pos, nullptr, 10));
}

float json_get_f32(const std::string& json, const std::string& key, float def) {
    size_t pos = 0;
    if (!find_json_value_pos(json, key, pos)) return def;
    return std::strtof(json.c_str() + pos, nullptr);
}

bool json_get_bool(const std::string& json, const std::string& key, bool def) {
    size_t pos = 0;
    if (!find_json_value_pos(json, key, pos)) return def;
    if (json.compare(pos, 4, "true") == 0) return true;
    if (json.compare(pos, 5, "false") == 0) return false;
    return def;
}

std::string json_get_str(const std::string& json, const std::string& key, const std::string& def) {
    size_t pos = 0;
    if (!find_json_value_pos(json, key, pos) || json[pos] != '"') return def;
    ++pos;
    size_t end = json.find('"', pos);
    if (end == std::string::npos) return def;
    return json.substr(pos, end - pos);
}

std::vector<uint8_t> json_get_layer_types(const std::string& json) {
    std::vector<uint8_t> out;
    size_t pos = 0;
    if (!find_json_value_pos(json, "layer_types", pos) || json[pos] != '[') return out;
    size_t end = json.find(']', pos);
    if (end == std::string::npos) return out;
    std::string arr = json.substr(pos + 1, end - pos - 1);
    size_t cur = 0;
    while (cur < arr.size()) {
        size_t q1 = arr.find('"', cur);
        if (q1 == std::string::npos) break;
        size_t q2 = arr.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string tok = arr.substr(q1 + 1, q2 - q1 - 1);
        out.push_back(tok == "full_attention" ? 1 : 0);
        cur = q2 + 1;
    }
    return out;
}

} // namespace

BacodiMmap::~BacodiMmap() {
    close();
}

void BacodiMmap::close() {
    if (base_ != nullptr) {
        munmap(const_cast<uint8_t*>(base_), file_size_);
        base_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    entries_.clear();
    name_to_idx_.clear();
    has_hadamard_ = false;
    has_vocab_ = false;
}

bool BacodiMmap::open(const std::string& path, bool verify_sha256, std::string* err_out) {
    close();
    auto fail = [&](const std::string& msg) -> bool {
        if (err_out) *err_out = msg;
        close();
        return false;
    };

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) return fail("Cannot open file: " + path);

    struct stat st{};
    if (fstat(fd_, &st) != 0) return fail("fstat failed");
    file_size_ = static_cast<uint64_t>(st.st_size);
    if (file_size_ < fmt::PAGE_ALIGN) return fail("File smaller than PAGE_ALIGN");

    void* ptr = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) return fail("mmap failed");
    base_ = static_cast<const uint8_t*>(ptr);

    std::memcpy(&header_, base_, sizeof(fmt::FileHeader));
    if (std::memcmp(header_.magic, fmt::MAGIC, 4) != 0) return fail("Invalid magic");
    if (header_.version != fmt::FORMAT_VERSION) return fail("Unsupported format version");
    if (header_.total_file_bytes != file_size_) return fail("total_file_bytes mismatch");

    auto check_align = [&](uint64_t off, const char* sec) -> bool {
        if (off != 0 && (off % fmt::PAGE_ALIGN) != 0) {
            fail(std::string("Section not aligned to 16KB: ") + sec);
            return false;
        }
        return true;
    };
    if (!check_align(header_.manifest_json_off, "manifest")) return false;
    if (!check_align(header_.tensor_dir_off, "tensor_dir")) return false;
    if (!check_align(header_.hadamard_off, "hadamard")) return false;
    if (!check_align(header_.vocab_off, "vocab")) return false;
    if (!check_align(header_.weights_off, "weights")) return false;
    if (!check_align(header_.snapshot_off, "snapshot")) return false;
    if (!check_align(header_.extras_off, "extras")) return false;

    if (verify_sha256) {
        constexpr size_t kShaOff = offsetof(fmt::FileHeader, header_and_dir_sha256);
        constexpr size_t kShaLen = 32;
        uint8_t zeros[kShaLen]{};
        Sha256 sha;
        sha.update(base_, kShaOff);
        sha.update(zeros, kShaLen);
        sha.update(base_ + kShaOff + kShaLen, header_.weights_off - (kShaOff + kShaLen));
        auto digest = sha.finish();
        if (std::memcmp(digest.data(), header_.header_and_dir_sha256, kShaLen) != 0) {
            return fail("SHA-256 mismatch on header/directory");
        }
    }

    // Parsear manifest JSON
    std::string mjson(reinterpret_cast<const char*>(base_ + header_.manifest_json_off), header_.manifest_json_len);
    manifest_.profile = json_get_str(mjson, "profile", "unknown");
    manifest_.hidden_size = json_get_u32(mjson, "hidden_size", 0);
    manifest_.intermediate_size = json_get_u32(mjson, "intermediate_size", 0);
    manifest_.num_layers = json_get_u32(mjson, "num_layers", 0);
    manifest_.is_full_attn = json_get_layer_types(mjson);
    manifest_.num_attention_heads = json_get_u32(mjson, "num_attention_heads", 16);
    manifest_.num_key_value_heads = json_get_u32(mjson, "num_key_value_heads", 4);
    manifest_.head_dim = json_get_u32(mjson, "head_dim", 256);
    manifest_.attn_output_gate = json_get_bool(mjson, "attn_output_gate", true);
    manifest_.partial_rotary_factor = json_get_f32(mjson, "partial_rotary_factor", 0.25f);
    manifest_.rope_theta = json_get_f32(mjson, "rope_theta", 10000000.0f);
    manifest_.rms_norm_eps = json_get_f32(mjson, "rms_norm_eps", 1e-6f);
    manifest_.linear_num_key_heads = json_get_u32(mjson, "linear_num_key_heads", 16);
    manifest_.linear_num_value_heads = json_get_u32(mjson, "linear_num_value_heads", 32);
    manifest_.linear_key_head_dim = json_get_u32(mjson, "linear_key_head_dim", 128);
    manifest_.linear_value_head_dim = json_get_u32(mjson, "linear_value_head_dim", 128);
    manifest_.linear_conv_kernel_dim = json_get_u32(mjson, "linear_conv_kernel_dim", 4);
    manifest_.full_vocab_size = json_get_u32(mjson, "full_vocab_size", 0);
    manifest_.active_vocab_size = json_get_u32(mjson, "active_vocab_size", 0);
    manifest_.codi_k = json_get_u32(mjson, "codi_k", 0);
    manifest_.kv_int8_hadamard = json_get_bool(mjson, "kv_int8_hadamard", true);
    manifest_.prefix_num_tokens = json_get_u32(mjson, "prefix_num_tokens", 0);

    // Directorio de tensores
    entries_.resize(header_.num_tensors);
    if (header_.num_tensors > 0) {
        std::memcpy(entries_.data(), base_ + header_.tensor_dir_off, header_.num_tensors * sizeof(fmt::TensorEntry));
    }
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if ((e.data_offset % fmt::TENSOR_ALIGN) != 0) return fail("Tensor unaligned: " + std::string(e.name));
        if (e.data_offset + e.data_bytes > file_size_) return fail("Tensor out of bounds: " + std::string(e.name));
        name_to_idx_[std::string(e.name)] = i;
    }

    // Sección 2: Hadamard + puente CODI
    if (header_.hadamard_len >= sizeof(fmt::HadamardCodiMeta)) {
        const uint8_t* p = base_ + header_.hadamard_off;
        std::memcpy(&hadamard_.meta, p, sizeof(fmt::HadamardCodiMeta));
        p += sizeof(fmt::HadamardCodiMeta);
        const uint32_t D = hadamard_.meta.hidden_size;
        const size_t mask_bytes = (D + 7) / 8;
        hadamard_.signs.resize(D);
        for (uint32_t i = 0; i < D; ++i) {
            hadamard_.signs[i] = ((p[i >> 3] >> (i & 7)) & 1u) ? 1.0f : -1.0f;
        }
        p += mask_bytes;
        const size_t h_outer_elems = static_cast<size_t>(hadamard_.meta.h_outer_dim) * hadamard_.meta.h_outer_dim;
        hadamard_.h_outer.resize(h_outer_elems);
        if (h_outer_elems > 0) {
            std::memcpy(hadamard_.h_outer.data(), p, h_outer_elems * sizeof(float));
            p += h_outer_elems * sizeof(float);
        }
        hadamard_.gamma_final.resize(D);
        std::memcpy(hadamard_.gamma_final.data(), p, D * sizeof(float));
        has_hadamard_ = true;
    }

    // Sección 3: Vocabulario
    if (header_.vocab_len >= 12) {
        const uint8_t* p = base_ + header_.vocab_off;
        uint32_t full_v = 0, act_v = 0, tok_len = 0;
        std::memcpy(&full_v, p, 4);
        std::memcpy(&act_v, p + 4, 4);
        std::memcpy(&tok_len, p + 8, 4);
        p += 12;
        vocab_.full_vocab_size = full_v;
        vocab_.act_to_orig.resize(act_v);
        std::memcpy(vocab_.act_to_orig.data(), p, act_v * sizeof(uint32_t));
        p += act_v * sizeof(uint32_t);
        vocab_.orig_to_act.resize(full_v);
        std::memcpy(vocab_.orig_to_act.data(), p, full_v * sizeof(int32_t));
        has_vocab_ = true;
    }

    return true;
}

bool BacodiMmap::has_tensor(const std::string& name) const {
    return name_to_idx_.find(name) != name_to_idx_.end();
}

const fmt::TensorEntry* BacodiMmap::find_tensor(const std::string& name) const {
    auto it = name_to_idx_.find(name);
    if (it == name_to_idx_.end()) return nullptr;
    return &entries_[it->second];
}

const fmt::TensorEntry* BacodiMmap::find_scale_tensor(const fmt::TensorEntry& entry) const {
    if (entry.scale_tensor_idx == fmt::NO_SCALE_IDX) return nullptr;
    if (entry.scale_tensor_idx >= entries_.size()) return nullptr;
    return &entries_[entry.scale_tensor_idx];
}

} // namespace codi
