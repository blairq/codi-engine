// tests/test_format_parity.cpp — Verifica tamaños, offsets, enums y lectura binaria desde C++20
#include "codi/engine.hpp"
#include "codi/format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>

using namespace codi::fmt;

static int verify_bacodi_file(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        return 2;
    }
    const auto fsize = static_cast<uint64_t>(f.tellg());
    f.seekg(0, std::ios::beg);

    FileHeader hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(FileHeader));
    if (!f) {
        std::cerr << "ERROR: failed reading FileHeader\n";
        return 3;
    }
    if (std::memcmp(hdr.magic, MAGIC, 4) != 0) {
        std::cerr << "ERROR: bad magic\n";
        return 4;
    }
    if (hdr.version != FORMAT_VERSION) {
        std::cerr << "ERROR: bad version " << hdr.version << "\n";
        return 5;
    }
    if (hdr.total_file_bytes != fsize) {
        std::cerr << "ERROR: size mismatch " << hdr.total_file_bytes << " vs " << fsize << "\n";
        return 6;
    }
    if (hdr.manifest_json_off % PAGE_ALIGN != 0 || hdr.tensor_dir_off % PAGE_ALIGN != 0 ||
        hdr.weights_off % PAGE_ALIGN != 0) {
        std::cerr << "ERROR: unaligned section\n";
        return 7;
    }

    f.seekg(static_cast<std::streamoff>(hdr.tensor_dir_off), std::ios::beg);
    std::vector<TensorEntry> entries(hdr.num_tensors);
    if (hdr.num_tensors > 0) {
        f.read(reinterpret_cast<char*>(entries.data()),
               static_cast<std::streamsize>(hdr.num_tensors * sizeof(TensorEntry)));
    }
    for (const auto& e : entries) {
        if (e.data_offset % TENSOR_ALIGN != 0) {
            std::cerr << "ERROR: unaligned tensor " << e.name << "\n";
            return 8;
        }
        if (e.data_offset + e.data_bytes > fsize) {
            std::cerr << "ERROR: tensor out of bounds " << e.name << "\n";
            return 9;
        }
    }

    if (hdr.hadamard_len > 0) {
        f.seekg(static_cast<std::streamoff>(hdr.hadamard_off), std::ios::beg);
        HadamardCodiMeta hm{};
        f.read(reinterpret_cast<char*>(&hm), sizeof(HadamardCodiMeta));
        if (hm.hidden_size == 0) {
            std::cerr << "ERROR: invalid HadamardCodiMeta\n";
            return 10;
        }
    }

    std::cout << "{\"ok\":true,\"num_tensors\":" << hdr.num_tensors
              << ",\"total_file_bytes\":" << hdr.total_file_bytes
              << ",\"flags\":" << hdr.flags << "}\n";
    return 0;
}

int main(int argc, char** argv) {
    if (argc == 3 && std::strcmp(argv[1], "--verify") == 0) {
        return verify_bacodi_file(argv[2]);
    }

    // Imprimir layout exacto en JSON para validación bit-a-bit con Python format_io.py
    std::cout << "{\n"
              << "  \"sizes\": {\n"
              << "    \"FileHeader\": " << sizeof(FileHeader) << ",\n"
              << "    \"TensorEntry\": " << sizeof(TensorEntry) << ",\n"
              << "    \"HadamardCodiMeta\": " << sizeof(HadamardCodiMeta) << ",\n"
              << "    \"TrieNodeCSR\": " << sizeof(TrieNodeCSR) << ",\n"
              << "    \"TrieEdgeCSR\": " << sizeof(TrieEdgeCSR) << "\n"
              << "  },\n"
              << "  \"aligns\": {\n"
              << "    \"FileHeader\": " << alignof(FileHeader) << ",\n"
              << "    \"TensorEntry\": " << alignof(TensorEntry) << ",\n"
              << "    \"HadamardCodiMeta\": " << alignof(HadamardCodiMeta) << ",\n"
              << "    \"TrieNodeCSR\": " << alignof(TrieNodeCSR) << ",\n"
              << "    \"TrieEdgeCSR\": " << alignof(TrieEdgeCSR) << "\n"
              << "  },\n"
              << "  \"FileHeader_offsets\": {\n"
              << "    \"magic\": " << offsetof(FileHeader, magic) << ",\n"
              << "    \"version\": " << offsetof(FileHeader, version) << ",\n"
              << "    \"flags\": " << offsetof(FileHeader, flags) << ",\n"
              << "    \"num_tensors\": " << offsetof(FileHeader, num_tensors) << ",\n"
              << "    \"total_file_bytes\": " << offsetof(FileHeader, total_file_bytes) << ",\n"
              << "    \"manifest_json_off\": " << offsetof(FileHeader, manifest_json_off) << ",\n"
              << "    \"manifest_json_len\": " << offsetof(FileHeader, manifest_json_len) << ",\n"
              << "    \"tensor_dir_off\": " << offsetof(FileHeader, tensor_dir_off) << ",\n"
              << "    \"tensor_dir_len\": " << offsetof(FileHeader, tensor_dir_len) << ",\n"
              << "    \"hadamard_off\": " << offsetof(FileHeader, hadamard_off) << ",\n"
              << "    \"hadamard_len\": " << offsetof(FileHeader, hadamard_len) << ",\n"
              << "    \"vocab_off\": " << offsetof(FileHeader, vocab_off) << ",\n"
              << "    \"vocab_len\": " << offsetof(FileHeader, vocab_len) << ",\n"
              << "    \"weights_off\": " << offsetof(FileHeader, weights_off) << ",\n"
              << "    \"weights_len\": " << offsetof(FileHeader, weights_len) << ",\n"
              << "    \"snapshot_off\": " << offsetof(FileHeader, snapshot_off) << ",\n"
              << "    \"snapshot_len\": " << offsetof(FileHeader, snapshot_len) << ",\n"
              << "    \"extras_off\": " << offsetof(FileHeader, extras_off) << ",\n"
              << "    \"extras_len\": " << offsetof(FileHeader, extras_len) << ",\n"
              << "    \"header_and_dir_sha256\": " << offsetof(FileHeader, header_and_dir_sha256) << ",\n"
              << "    \"reserved\": " << offsetof(FileHeader, reserved) << "\n"
              << "  },\n"
              << "  \"TensorEntry_offsets\": {\n"
              << "    \"name\": " << offsetof(TensorEntry, name) << ",\n"
              << "    \"data_offset\": " << offsetof(TensorEntry, data_offset) << ",\n"
              << "    \"data_bytes\": " << offsetof(TensorEntry, data_bytes) << ",\n"
              << "    \"shape\": " << offsetof(TensorEntry, shape) << ",\n"
              << "    \"ndim\": " << offsetof(TensorEntry, ndim) << ",\n"
              << "    \"dtype\": " << offsetof(TensorEntry, dtype) << ",\n"
              << "    \"group_size\": " << offsetof(TensorEntry, group_size) << ",\n"
              << "    \"scale_tensor_idx\": " << offsetof(TensorEntry, scale_tensor_idx) << ",\n"
              << "    \"xxh3_64\": " << offsetof(TensorEntry, xxh3_64) << ",\n"
              << "    \"reserved\": " << offsetof(TensorEntry, reserved) << "\n"
              << "  },\n"
              << "  \"HadamardCodiMeta_offsets\": {\n"
              << "    \"hidden_size\": " << offsetof(HadamardCodiMeta, hidden_size) << ",\n"
              << "    \"had_down_block\": " << offsetof(HadamardCodiMeta, had_down_block) << ",\n"
              << "    \"had_o_block\": " << offsetof(HadamardCodiMeta, had_o_block) << ",\n"
              << "    \"had_out_block\": " << offsetof(HadamardCodiMeta, had_out_block) << ",\n"
              << "    \"codi_k\": " << offsetof(HadamardCodiMeta, codi_k) << ",\n"
              << "    \"sign_seed\": " << offsetof(HadamardCodiMeta, sign_seed) << ",\n"
              << "    \"rms_norm_eps\": " << offsetof(HadamardCodiMeta, rms_norm_eps) << ",\n"
              << "    \"h_outer_dim\": " << offsetof(HadamardCodiMeta, h_outer_dim) << "\n"
              << "  },\n"
              << "  \"dtypes\": {\n"
              << "    \"FP32\": " << static_cast<uint16_t>(Dtype::FP32) << ",\n"
              << "    \"FP16\": " << static_cast<uint16_t>(Dtype::FP16) << ",\n"
              << "    \"BF16\": " << static_cast<uint16_t>(Dtype::BF16) << ",\n"
              << "    \"INT8\": " << static_cast<uint16_t>(Dtype::INT8) << ",\n"
              << "    \"UINT32\": " << static_cast<uint16_t>(Dtype::UINT32) << ",\n"
              << "    \"W16_FP16\": " << static_cast<uint16_t>(Dtype::W16_FP16) << ",\n"
              << "    \"W8_SYM_PC\": " << static_cast<uint16_t>(Dtype::W8_SYM_PC) << ",\n"
              << "    \"W4_SYM_G64\": " << static_cast<uint16_t>(Dtype::W4_SYM_G64) << ",\n"
              << "    \"W4_TC_G128\": " << static_cast<uint16_t>(Dtype::W4_TC_G128) << ",\n"
              << "    \"W2_E8_G64\": " << static_cast<uint16_t>(Dtype::W2_E8_G64) << ",\n"
              << "    \"W2_LLOYD_G64\": " << static_cast<uint16_t>(Dtype::W2_LLOYD_G64) << ",\n"
              << "    \"W3_LLOYD_G64\": " << static_cast<uint16_t>(Dtype::W3_LLOYD_G64) << ",\n"
              << "    \"W4_SYM_G32\": " << static_cast<uint16_t>(Dtype::W4_SYM_G32) << "\n"
              << "  }\n"
              << "}\n";
    return 0;
}
