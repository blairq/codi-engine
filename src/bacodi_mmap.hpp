// src/bacodi_mmap.hpp — Cargador zero-copy mmap de .bacodi / .codi con validación SHA-256
#pragma once

#include "codi/format.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace codi {

struct ModelManifest {
    std::string profile;
    uint32_t hidden_size = 0;
    uint32_t intermediate_size = 0;
    uint32_t num_layers = 0;
    std::vector<uint8_t> is_full_attn; // 1 = full_attention, 0 = linear_attention
    uint32_t num_attention_heads = 16;
    uint32_t num_key_value_heads = 4;
    uint32_t head_dim = 256;
    bool     attn_output_gate = true;
    float    partial_rotary_factor = 0.25f;
    float    rope_theta = 10000000.0f;
    float    rms_norm_eps = 1e-6f;

    uint32_t linear_num_key_heads = 16;
    uint32_t linear_num_value_heads = 32;
    uint32_t linear_key_head_dim = 128;
    uint32_t linear_value_head_dim = 128;
    uint32_t linear_conv_kernel_dim = 4;

    uint32_t full_vocab_size = 0;
    uint32_t active_vocab_size = 0;
    uint32_t codi_k = 0;
    bool     kv_int8_hadamard = true;
    uint32_t prefix_num_tokens = 0;
};

struct HadamardData {
    fmt::HadamardCodiMeta meta{};
    std::vector<float> signs;         // [hidden_size] {+1.0f, -1.0f}
    std::vector<float> h_outer;       // [h_outer_dim * h_outer_dim]
    std::vector<float> gamma_final;   // [hidden_size]
};

struct VocabData {
    uint32_t full_vocab_size = 0;
    std::vector<uint32_t> act_to_orig;
    std::vector<int32_t>  orig_to_act;
};

class BacodiMmap {
public:
    BacodiMmap() = default;
    ~BacodiMmap();

    BacodiMmap(const BacodiMmap&)            = delete;
    BacodiMmap& operator=(const BacodiMmap&) = delete;

    bool open(const std::string& path, bool verify_sha256, std::string* err_out = nullptr);
    void close();

    bool is_open() const noexcept { return base_ != nullptr; }
    const uint8_t* base_ptr() const noexcept { return base_; }
    uint64_t file_size() const noexcept { return file_size_; }
    const fmt::FileHeader& header() const noexcept { return header_; }
    const ModelManifest& manifest() const noexcept { return manifest_; }
    const HadamardData& hadamard() const noexcept { return hadamard_; }
    bool has_hadamard() const noexcept { return has_hadamard_; }
    const VocabData& vocab() const noexcept { return vocab_; }
    bool has_vocab() const noexcept { return has_vocab_; }

    bool has_tensor(const std::string& name) const;
    const fmt::TensorEntry* find_tensor(const std::string& name) const;
    const fmt::TensorEntry* find_scale_tensor(const fmt::TensorEntry& entry) const;
    const uint8_t* tensor_data(const fmt::TensorEntry& entry) const noexcept {
        return base_ + entry.data_offset;
    }

private:
    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    uint64_t file_size_ = 0;

    fmt::FileHeader header_{};
    ModelManifest manifest_{};
    std::vector<fmt::TensorEntry> entries_;
    std::unordered_map<std::string, size_t> name_to_idx_;
    bool has_hadamard_ = false;
    HadamardData hadamard_{};
    bool has_vocab_ = false;
    VocabData vocab_{};
};

} // namespace codi
