// include/codi/toolpack.hpp — Contrato binario inmutable .toolpack (CODITP01), cargador mmap y router Tool Tree
#pragma once

#include "codi/format.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace codi::tp {

inline constexpr uint8_t  MAGIC[8]                  = {'C','O','D','I','T','P','0','1'};
inline constexpr uint32_t FORMAT_VERSION            = 1;
inline constexpr uint64_t SECTION_ALIGN             = 16384; // 16 KB (Apple Silicon + Linux 4 KB)
inline constexpr uint64_t TENSOR_ALIGN              = 256;   // 256 B (CUDA uint4 + AVX-512)
inline constexpr uint32_t MAX_LOADED_TOOLPACKS      = 64;
inline constexpr uint32_t MAX_ACTIVE_PACKS_PER_SLOT = 4;
inline constexpr uint32_t MAX_LORA_RANK             = 64;
inline constexpr uint32_t MAX_TREE_DEPTH            = 4;

enum ToolpackFlags : uint32_t {
    TP_FLAG_NONE              = 0u,
    TP_FLAG_HADAMARD_ROTATED  = 1u << 0, // A_rot, B_rot y vectores router en espacio Q_res + H_blk
    TP_FLAG_HAS_ROUTER_LINEAR = 1u << 1, // Sección 1B incluye router_w[D] (float32)
    TP_FLAG_HAS_NEG_PROTOTYPE = 1u << 2, // Sección 1B incluye neg_prototype[D] (float32)
    TP_FLAG_HAS_TRIE_CSR      = 1u << 3, // Sección 4 incluye Trie binario CSR
    TP_FLAG_HAS_TRIE_JSON     = 1u << 4, // Sección 4 incluye Trie JSON UTF-8
    TP_FLAG_IS_INTERNAL_NODE  = 1u << 5, // Nodo interno de routing (num_lora_entries puede ser 0)
};

enum class RouterMode : uint32_t {
    COSINE_PROTOTYPE  = 0,
    LINEAR_CALIBRATED = 1,
};

enum class LoraTargetId : uint16_t {
    GDN_IN_QKV   = 0,
    GDN_IN_Z     = 1,
    GDN_OUT_PROJ = 2,
    ATTN_Q_PROJ  = 3,
    ATTN_K_PROJ  = 4,
    ATTN_V_PROJ  = 5,
    ATTN_O_PROJ  = 6,
    MLP_GATE     = 7,
    MLP_UP       = 8,
    MLP_DOWN     = 9,
    GDN_IN_B     = 10,
    GDN_IN_A     = 11,
    READOUT_HEAD = 12,
    COUNT        = 13,
};

// 256 bytes fijos, alineado a 64 B. Python struct: "<8sIIQ4If5I10Q32s32s48s"
struct alignas(64) CodiToolpackHeader {
    uint8_t  magic[8];                     // 0..7     "CODITP01"
    uint32_t version;                      // 8..11    1
    uint32_t flags;                        // 12..15   Bitmask ToolpackFlags
    uint64_t total_file_bytes;             // 16..23   Tamaño exacto del archivo
    uint32_t hidden_size;                  // 24..27   2560
    uint32_t intermediate_size;            // 28..31   9216
    uint32_t num_layers;                   // 32..35   32
    uint32_t lora_rank_max;                // 36..39   ej. 8 o 16
    float    lora_alpha;                   // 40..43   Informativo (escala ya plegada en B_rot)
    uint32_t sign_seed;                    // 44..47   20260924 (debe coincidir con .bacodi si rotado)
    uint32_t had_down_block;               // 48..51   512
    uint32_t had_o_block;                  // 52..55   256
    uint32_t had_out_block;                // 56..59   128
    uint32_t num_lora_entries;             // 60..63   Cantidad de entradas CodiToolpackLoraEntry
    uint64_t metadata_json_off;            // 64..71   Sección 1A (múltiplo 16 KB)
    uint64_t metadata_json_len;            // 72..79
    uint64_t router_off;                   // 80..87   Sección 1B (múltiplo 16 KB)
    uint64_t router_len;                   // 88..95
    uint64_t lora_dir_off;                 // 96..103  Sección 2  (múltiplo 16 KB)
    uint64_t lora_dir_len;                 // 104..111
    uint64_t weights_off;                  // 112..119 Sección 3  (múltiplo 16 KB)
    uint64_t weights_len;                  // 120..127
    uint64_t trie_off;                     // 128..135 Sección 4  (múltiplo 16 KB, 0 si ausente)
    uint64_t trie_len;                     // 136..143
    uint8_t  base_fingerprint_sha256[32];  // 144..175 SHA-256 opcional de Hadamard+manifest del .bacodi (0 = ignorar)
    uint8_t  header_and_dir_sha256[32];    // 176..207 SHA-256 de [0 .. weights_off) con [176..208) en 0
    uint8_t  reserved[48];                 // 208..255 Ceros
};

static_assert(sizeof(CodiToolpackHeader) == 256);
static_assert(alignof(CodiToolpackHeader) == 64);
static_assert(std::is_standard_layout_v<CodiToolpackHeader> && std::is_trivially_copyable_v<CodiToolpackHeader>);
static_assert(offsetof(CodiToolpackHeader, total_file_bytes) == 16);
static_assert(offsetof(CodiToolpackHeader, lora_alpha) == 40);
static_assert(offsetof(CodiToolpackHeader, num_lora_entries) == 60);
static_assert(offsetof(CodiToolpackHeader, metadata_json_off) == 64);
static_assert(offsetof(CodiToolpackHeader, weights_off) == 112);
static_assert(offsetof(CodiToolpackHeader, base_fingerprint_sha256) == 144);
static_assert(offsetof(CodiToolpackHeader, header_and_dir_sha256) == 176);

// 192 bytes fijos al inicio de Sección 1B. Python struct: "<64s64sIIffffII32s"
// Seguido inmediatamente por:
//   float prototype[hidden_size];          // Obligatorio (L2-normalizado en espacio Q_res si rotado)
//   float router_w[hidden_size];           // Solo si (flags & TP_FLAG_HAS_ROUTER_LINEAR)
//   float neg_prototype[hidden_size];      // Solo si (flags & TP_FLAG_HAS_NEG_PROTOTYPE)
struct CodiToolpackRouterMeta {
    char     branch_name[64];              // 0..63    UTF-8 NUL-terminated (ej. "calendar", "devops/git")
    char     parent_branch[64];            // 64..127  "" si hijo directo de raíz
    uint32_t router_mode;                  // 128..131 0=COSINE_PROTOTYPE, 1=LINEAR_CALIBRATED
    uint32_t hidden_size;                  // 132..135 Debe coincidir con header.hidden_size
    float    threshold_tau;                // 136..139 Umbral de activación (0.35 coseno / 0.50 prob)
    float    router_bias;                  // 140..143 Bias lineal (modo 1)
    float    router_temperature;           // 144..147 Temperatura T > 0 (default 1.0 lineal, 0.05 coseno)
    float    neg_weight;                   // 148..151 Penalización neg_prototype (default 0.0)
    uint32_t tree_depth;                   // 152..155 1 = Nivel 1, 2 = Nivel 2, ...
    uint32_t priority;                     // 156..159 Desempate determinista (mayor gana)
    uint8_t  reserved[32];                 // 160..191 Ceros
};

static_assert(sizeof(CodiToolpackRouterMeta) == 192);
static_assert(std::is_standard_layout_v<CodiToolpackRouterMeta> && std::is_trivially_copyable_v<CodiToolpackRouterMeta>);
static_assert(offsetof(CodiToolpackRouterMeta, router_mode) == 128);
static_assert(offsetof(CodiToolpackRouterMeta, threshold_tau) == 136);
static_assert(offsetof(CodiToolpackRouterMeta, tree_depth) == 152);

// 64 bytes fijos por par (A_rot, B_rot) en Sección 2. Python struct: "<4H2I6Q"
struct CodiToolpackLoraEntry {
    uint16_t layer_idx;                    // 0..1     0 .. num_layers - 1
    uint16_t target_id;                    // 2..3     LoraTargetId (0..12)
    uint16_t rank;                         // 4..5     1 .. MAX_LORA_RANK
    uint16_t dtype;                        // 6..7     fmt::Dtype::FP16 (1)
    uint32_t in_features;                  // 8..11    Columnas de A_rot
    uint32_t out_features;                 // 12..15   Filas de B_rot
    uint64_t a_offset;                     // 16..23   Offset absoluto de A_rot [rank, in_f] (256B aligned)
    uint64_t a_bytes;                      // 24..31   rank * in_features * 2
    uint64_t b_offset;                     // 32..39   Offset absoluto de B_rot [out_f, rank] (256B aligned)
    uint64_t b_bytes;                      // 40..47   out_features * rank * 2
    uint64_t a_xxh3_64;                    // 48..55   XXH3-64 de A_rot (0 = omitir si flag test)
    uint64_t b_xxh3_64;                    // 56..63   XXH3-64 de B_rot
};

static_assert(sizeof(CodiToolpackLoraEntry) == 64);
static_assert(std::is_standard_layout_v<CodiToolpackLoraEntry> && std::is_trivially_copyable_v<CodiToolpackLoraEntry>);
static_assert(offsetof(CodiToolpackLoraEntry, a_offset) == 16);
static_assert(offsetof(CodiToolpackLoraEntry, b_offset) == 32);
static_assert(offsetof(CodiToolpackLoraEntry, a_xxh3_64) == 48);

// 32 bytes fijos al inicio de Sección 4. Python struct: "<4I16s"
// Seguido inmediatamente por:
//   uint8_t csr_payload[csr_len];   // Formato TrieSection de format_io.py (si csr_len > 0)
//   char    json_payload[json_len]; // JSON UTF-8 del esquema 3.3 (si json_len > 0)
struct CodiToolpackTrieHeader {
    uint32_t csr_len;                      // 0..3
    uint32_t json_len;                     // 4..7
    uint32_t num_tools;                    // 8..11
    uint32_t flags;                        // 12..15
    uint8_t  reserved[16];                 // 16..31
};

static_assert(sizeof(CodiToolpackTrieHeader) == 32);
static_assert(std::is_standard_layout_v<CodiToolpackTrieHeader> && std::is_trivially_copyable_v<CodiToolpackTrieHeader>);

// -----------------------------------------------------------------------------
// SHA-256 header-only (cero dependencias externas)
// -----------------------------------------------------------------------------
namespace detail {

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

inline std::string safe_cstr(const char* src, size_t max_len) {
    size_t n = 0;
    while (n < max_len && src[n] != '\0') ++n;
    return std::string(src, n);
}

inline bool is_all_zero_32(const uint8_t b[32]) noexcept {
    for (int i = 0; i < 32; ++i) {
        if (b[i] != 0) return false;
    }
    return true;
}

} // namespace detail

// -----------------------------------------------------------------------------
// Cargador zero-copy mmap de .toolpack (CODITP01) con validación estricta
// -----------------------------------------------------------------------------
class ToolpackFile {
public:
    ToolpackFile() = default;
    ~ToolpackFile() { close(); }

    ToolpackFile(const ToolpackFile&) = delete;
    ToolpackFile& operator=(const ToolpackFile&) = delete;

    ToolpackFile(ToolpackFile&& other) noexcept {
        move_from(other);
    }
    ToolpackFile& operator=(ToolpackFile&& other) noexcept {
        if (this != &other) {
            close();
            move_from(other);
        }
        return *this;
    }

    void close() {
        if (base_ != nullptr) {
            munmap(const_cast<uint8_t*>(base_), file_size_);
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        file_size_ = 0;
        path_.clear();
        header_ = CodiToolpackHeader{};
        router_meta_ = CodiToolpackRouterMeta{};
        branch_name_.clear();
        parent_branch_.clear();
        prototype_.clear();
        router_w_.clear();
        neg_prototype_.clear();
        entries_.clear();
        metadata_json_.clear();
        trie_json_.clear();
    }

    bool open(const std::string& path, bool verify_sha256 = true, std::string* err_out = nullptr) {
        close();
        auto fail = [&](const std::string& msg) -> bool {
            if (err_out) *err_out = msg;
            close();
            return false;
        };

        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return fail("Cannot open toolpack file: " + path);

        struct stat st{};
        if (fstat(fd_, &st) != 0) return fail("fstat failed on toolpack: " + path);
        file_size_ = static_cast<uint64_t>(st.st_size);
        if (file_size_ < SECTION_ALIGN) return fail("Toolpack file smaller than SECTION_ALIGN (16 KB)");

        void* ptr = mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (ptr == MAP_FAILED) return fail("mmap failed on toolpack: " + path);
        base_ = static_cast<const uint8_t*>(ptr);
        path_ = path;

        std::memcpy(&header_, base_, sizeof(CodiToolpackHeader));
        if (std::memcmp(header_.magic, MAGIC, 8) != 0) return fail("Invalid toolpack magic (expected CODITP01)");
        if (header_.version != FORMAT_VERSION) return fail("Unsupported toolpack format version");
        if (header_.total_file_bytes != file_size_) return fail("Toolpack total_file_bytes mismatch");
        if (header_.hidden_size == 0 || header_.num_layers == 0) return fail("Invalid toolpack geometry (hidden_size/num_layers == 0)");
        if (header_.lora_rank_max > MAX_LORA_RANK) return fail("Toolpack lora_rank_max exceeds MAX_LORA_RANK (64)");

        auto check_sec = [&](uint64_t off, uint64_t len, const char* name, bool required) -> bool {
            if (off == 0 && len == 0) {
                if (required) {
                    fail(std::string("Missing required toolpack section: ") + name);
                    return false;
                }
                return true;
            }
            if ((off % SECTION_ALIGN) != 0) {
                fail(std::string("Toolpack section not 16KB aligned: ") + name);
                return false;
            }
            if (off > file_size_ || len > file_size_ - off) {
                fail(std::string("Toolpack section out of bounds: ") + name);
                return false;
            }
            return true;
        };

        if (!check_sec(header_.metadata_json_off, header_.metadata_json_len, "metadata_json", false)) return false;
        if (!check_sec(header_.router_off, header_.router_len, "router", true)) return false;
        if (!check_sec(header_.lora_dir_off, header_.lora_dir_len, "lora_dir", header_.num_lora_entries > 0)) return false;
        if (!check_sec(header_.weights_off, header_.weights_len, "weights", true)) return false;
        if (!check_sec(header_.trie_off, header_.trie_len, "trie", false)) return false;

        if (header_.weights_off < sizeof(CodiToolpackHeader) || header_.weights_off > file_size_) {
            return fail("Invalid toolpack weights_off");
        }

        if (verify_sha256) {
            constexpr size_t kShaOff = offsetof(CodiToolpackHeader, header_and_dir_sha256);
            constexpr size_t kShaLen = 32;
            uint8_t zeros[kShaLen]{};
            detail::Sha256 sha;
            sha.update(base_, kShaOff);
            sha.update(zeros, kShaLen);
            sha.update(base_ + kShaOff + kShaLen, header_.weights_off - (kShaOff + kShaLen));
            auto digest = sha.finish();
            if (std::memcmp(digest.data(), header_.header_and_dir_sha256, kShaLen) != 0) {
                return fail("Toolpack SHA-256 mismatch on header/directory");
            }
        }

        // Sección 1A: Metadata JSON (opcional)
        if (header_.metadata_json_off != 0 && header_.metadata_json_len > 0) {
            metadata_json_.assign(reinterpret_cast<const char*>(base_ + header_.metadata_json_off),
                                  static_cast<size_t>(header_.metadata_json_len));
        }

        // Sección 1B: Router metadata + vectores
        const uint32_t D = header_.hidden_size;
        const bool has_lin = (header_.flags & TP_FLAG_HAS_ROUTER_LINEAR) != 0;
        const bool has_neg = (header_.flags & TP_FLAG_HAS_NEG_PROTOTYPE) != 0;
        const uint64_t need_router = sizeof(CodiToolpackRouterMeta) +
                                     static_cast<uint64_t>(D) * sizeof(float) * (1u + (has_lin ? 1u : 0u) + (has_neg ? 1u : 0u));
        if (header_.router_len < need_router) {
            return fail("Toolpack router section truncated");
        }
        const uint8_t* rp = base_ + header_.router_off;
        std::memcpy(&router_meta_, rp, sizeof(CodiToolpackRouterMeta));
        rp += sizeof(CodiToolpackRouterMeta);

        if (router_meta_.hidden_size != D) {
            return fail("Toolpack router_meta.hidden_size mismatch");
        }
        branch_name_ = detail::safe_cstr(router_meta_.branch_name, sizeof(router_meta_.branch_name));
        parent_branch_ = detail::safe_cstr(router_meta_.parent_branch, sizeof(router_meta_.parent_branch));
        if (branch_name_.empty()) {
            return fail("Toolpack branch_name is empty");
        }

        prototype_.resize(D);
        std::memcpy(prototype_.data(), rp, static_cast<size_t>(D) * sizeof(float));
        rp += static_cast<size_t>(D) * sizeof(float);

        if (has_lin) {
            router_w_.resize(D);
            std::memcpy(router_w_.data(), rp, static_cast<size_t>(D) * sizeof(float));
            rp += static_cast<size_t>(D) * sizeof(float);
        }
        if (has_neg) {
            neg_prototype_.resize(D);
            std::memcpy(neg_prototype_.data(), rp, static_cast<size_t>(D) * sizeof(float));
        }

        // Sección 2: Directorio LoRA
        const uint64_t need_dir = static_cast<uint64_t>(header_.num_lora_entries) * sizeof(CodiToolpackLoraEntry);
        if (header_.num_lora_entries > 0 && header_.lora_dir_len < need_dir) {
            return fail("Toolpack lora_dir section truncated");
        }
        entries_.resize(header_.num_lora_entries);
        if (header_.num_lora_entries > 0) {
            std::memcpy(entries_.data(), base_ + header_.lora_dir_off, static_cast<size_t>(need_dir));
        }
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.layer_idx >= header_.num_layers) return fail("Toolpack LoRA entry layer_idx out of range");
            if (e.target_id >= static_cast<uint16_t>(LoraTargetId::COUNT)) return fail("Toolpack LoRA entry target_id invalid");
            if (e.rank == 0 || e.rank > MAX_LORA_RANK) return fail("Toolpack LoRA entry rank invalid");
            if (e.dtype != static_cast<uint16_t>(fmt::Dtype::FP16)) return fail("Toolpack LoRA entry dtype must be FP16");
            if ((e.a_offset % TENSOR_ALIGN) != 0 || (e.b_offset % TENSOR_ALIGN) != 0) {
                return fail("Toolpack LoRA tensor offset not 256B aligned");
            }
            const uint64_t expect_a = static_cast<uint64_t>(e.rank) * e.in_features * sizeof(uint16_t);
            const uint64_t expect_b = static_cast<uint64_t>(e.out_features) * e.rank * sizeof(uint16_t);
            if (e.a_bytes != expect_a || e.b_bytes != expect_b) {
                return fail("Toolpack LoRA tensor byte size mismatch");
            }
            if (e.a_offset > file_size_ || e.a_bytes > file_size_ - e.a_offset ||
                e.b_offset > file_size_ || e.b_bytes > file_size_ - e.b_offset) {
                return fail("Toolpack LoRA tensor out of file bounds");
            }
        }

        // Sección 4: Trie embebido (opcional)
        if (header_.trie_off != 0 && header_.trie_len >= sizeof(CodiToolpackTrieHeader)) {
            CodiToolpackTrieHeader th{};
            std::memcpy(&th, base_ + header_.trie_off, sizeof(th));
            const uint64_t total_trie = sizeof(CodiToolpackTrieHeader) + static_cast<uint64_t>(th.csr_len) + th.json_len;
            if (total_trie > header_.trie_len) {
                return fail("Toolpack trie section truncated");
            }
            if (th.json_len > 0) {
                const char* jp = reinterpret_cast<const char*>(
                    base_ + header_.trie_off + sizeof(CodiToolpackTrieHeader) + th.csr_len);
                trie_json_.assign(jp, th.json_len);
            }
        }

        return true;
    }

    bool validate_against_model(uint32_t hidden_size,
                                uint32_t intermediate_size,
                                uint32_t num_layers,
                                bool is_rotated,
                                uint32_t sign_seed,
                                uint32_t had_down_block,
                                uint32_t had_o_block,
                                uint32_t had_out_block,
                                const uint8_t* base_fingerprint_or_null,
                                std::string* err_out = nullptr) const {
        auto fail = [&](const std::string& msg) -> bool {
            if (err_out) *err_out = msg;
            return false;
        };
        if (header_.hidden_size != hidden_size) return fail("Toolpack hidden_size mismatch with loaded .bacodi");
        if (header_.intermediate_size != intermediate_size) return fail("Toolpack intermediate_size mismatch with loaded .bacodi");
        if (header_.num_layers != num_layers) return fail("Toolpack num_layers mismatch with loaded .bacodi");
        const bool tp_rot = (header_.flags & TP_FLAG_HADAMARD_ROTATED) != 0;
        if (tp_rot != is_rotated) {
            return fail("Toolpack Hadamard rotation flag mismatch with loaded .bacodi");
        }
        if (is_rotated) {
            if (header_.sign_seed != sign_seed) return fail("Toolpack sign_seed mismatch with loaded .bacodi");
            if (header_.had_down_block != had_down_block) return fail("Toolpack had_down_block mismatch with loaded .bacodi");
            if (header_.had_o_block != had_o_block) return fail("Toolpack had_o_block mismatch with loaded .bacodi");
            if (header_.had_out_block != had_out_block) return fail("Toolpack had_out_block mismatch with loaded .bacodi");
        }
        if (base_fingerprint_or_null != nullptr && !detail::is_all_zero_32(header_.base_fingerprint_sha256)) {
            if (std::memcmp(header_.base_fingerprint_sha256, base_fingerprint_or_null, 32) != 0) {
                return fail("Toolpack base_fingerprint_sha256 mismatch with loaded .bacodi");
            }
        }
        return true;
    }

    bool is_open() const noexcept { return base_ != nullptr; }
    uint64_t file_size() const noexcept { return file_size_; }
    const std::string& path() const noexcept { return path_; }
    const CodiToolpackHeader& header() const noexcept { return header_; }
    const CodiToolpackRouterMeta& router_meta() const noexcept { return router_meta_; }
    const std::string& branch_name() const noexcept { return branch_name_; }
    const std::string& parent_branch() const noexcept { return parent_branch_; }
    const std::vector<float>& prototype() const noexcept { return prototype_; }
    const std::vector<float>& router_w() const noexcept { return router_w_; }
    const std::vector<float>& neg_prototype() const noexcept { return neg_prototype_; }
    const std::vector<CodiToolpackLoraEntry>& entries() const noexcept { return entries_; }
    const std::string& metadata_json() const noexcept { return metadata_json_; }
    const std::string& trie_json() const noexcept { return trie_json_; }

    const uint16_t* a_ptr(const CodiToolpackLoraEntry& e) const noexcept {
        return reinterpret_cast<const uint16_t*>(base_ + e.a_offset);
    }
    const uint16_t* b_ptr(const CodiToolpackLoraEntry& e) const noexcept {
        return reinterpret_cast<const uint16_t*>(base_ + e.b_offset);
    }

private:
    void move_from(ToolpackFile& other) noexcept {
        fd_ = other.fd_; other.fd_ = -1;
        base_ = other.base_; other.base_ = nullptr;
        file_size_ = other.file_size_; other.file_size_ = 0;
        path_ = std::move(other.path_);
        header_ = other.header_;
        router_meta_ = other.router_meta_;
        branch_name_ = std::move(other.branch_name_);
        parent_branch_ = std::move(other.parent_branch_);
        prototype_ = std::move(other.prototype_);
        router_w_ = std::move(other.router_w_);
        neg_prototype_ = std::move(other.neg_prototype_);
        entries_ = std::move(other.entries_);
        metadata_json_ = std::move(other.metadata_json_);
        trie_json_ = std::move(other.trie_json_);
    }

    int fd_ = -1;
    const uint8_t* base_ = nullptr;
    uint64_t file_size_ = 0;
    std::string path_;
    CodiToolpackHeader header_{};
    CodiToolpackRouterMeta router_meta_{};
    std::string branch_name_;
    std::string parent_branch_;
    std::vector<float> prototype_;
    std::vector<float> router_w_;
    std::vector<float> neg_prototype_;
    std::vector<CodiToolpackLoraEntry> entries_;
    std::string metadata_json_;
    std::string trie_json_;
};

// -----------------------------------------------------------------------------
// Router Jerárquico Tool Tree (Sección 2.4) — Compartido CUDA y CPU (bit-exacto)
// -----------------------------------------------------------------------------
struct RouterConfigInternal {
    float    prose_threshold    = 0.50f;
    float    multi_branch_tau   = 0.45f;
    float    multi_branch_ratio = 0.65f;
    float    merge_gain         = 1.00f;
    uint32_t max_active_packs   = 2;
    uint32_t commit_steps       = 1;
    bool     disable_prose      = false;
};

struct RouterCandidate {
    uint32_t pack_id = 0;
    uint32_t flags = 0;
    uint32_t router_mode = 0;
    uint32_t priority = 0;
    uint32_t num_lora_entries = 0;
    float    threshold_tau = 0.35f;
    float    router_bias = 0.0f;
    float    router_temperature = 1.0f;
    float    neg_weight = 0.0f;
    std::string branch_name;
    std::string parent_branch;
    const float* prototype = nullptr;      // [D]
    const float* router_w = nullptr;       // [D] o nullptr
    const float* neg_prototype = nullptr;  // [D] o nullptr
};

struct RouterResult {
    uint32_t n_selected = 0;
    uint32_t pack_ids[MAX_ACTIVE_PACKS_PER_SLOT]{};
    float    weights[MAX_ACTIVE_PACKS_PER_SLOT]{};
    float    top_confidence = 0.0f;
    float    prose_score = 1.0f;
};

namespace detail {

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    } else {
        float z = std::exp(x);
        return z / (1.0f + z);
    }
}

inline float dot_f32(const float* a, const float* b, uint32_t n) noexcept {
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return static_cast<float>(acc);
}

inline float dot_i8_f32(const int8_t* a, const float* b, uint32_t n) noexcept {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    uint32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        a0 += static_cast<float>(a[i + 0]) * b[i + 0];
        a1 += static_cast<float>(a[i + 1]) * b[i + 1];
        a2 += static_cast<float>(a[i + 2]) * b[i + 2];
        a3 += static_cast<float>(a[i + 3]) * b[i + 3];
        a4 += static_cast<float>(a[i + 4]) * b[i + 4];
        a5 += static_cast<float>(a[i + 5]) * b[i + 5];
        a6 += static_cast<float>(a[i + 6]) * b[i + 6];
        a7 += static_cast<float>(a[i + 7]) * b[i + 7];
    }
    float acc = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for (; i < n; ++i) {
        acc += static_cast<float>(a[i]) * b[i];
    }
    return acc;
}

struct ScoredCand {
    size_t idx = 0;
    float  q = 0.0f;
    float  eff_tau = 0.50f;
    float  eff_multi_tau = 0.45f;
    uint32_t priority = 0;
    uint32_t pack_id = 0;
};

inline void score_siblings(const std::vector<size_t>& sibling_idxs,
                           const std::vector<RouterCandidate>& packs,
                           const float* x_hat,
                           const float* x_unit,
                           uint32_t D,
                           const RouterConfigInternal& cfg,
                           std::vector<ScoredCand>& out,
                           float* out_prose_score = nullptr,
                           bool* out_all_linear = nullptr) {
    out.clear();
    out.reserve(sibling_idxs.size());

    bool all_linear = !sibling_idxs.empty();
    for (size_t idx : sibling_idxs) {
        const auto& c = packs[idx];
        if (!(c.router_mode == static_cast<uint32_t>(RouterMode::LINEAR_CALIBRATED) && c.router_w != nullptr)) {
            all_linear = false;
            break;
        }
    }
    if (out_all_linear) *out_all_linear = all_linear;

    if (all_linear) {
        std::vector<float> logits;
        logits.reserve(sibling_idxs.size());
        float max_l = cfg.disable_prose ? -1e30f : 0.0f; // implicit prose class at logit 0 unless disabled
        for (size_t idx : sibling_idxs) {
            const auto& c = packs[idx];
            float T = (c.router_temperature > 1e-6f) ? c.router_temperature : 1.0f;
            float l = (dot_f32(x_unit, c.router_w, D) + c.router_bias) / T;
            logits.push_back(l);
            if (l > max_l) max_l = l;
        }
        double exp_prose = cfg.disable_prose ? 0.0 : std::exp(static_cast<double>(0.0f - max_l));
        double denom = exp_prose;
        std::vector<double> exps(sibling_idxs.size());
        for (size_t i = 0; i < sibling_idxs.size(); ++i) {
            exps[i] = std::exp(static_cast<double>(logits[i] - max_l));
            denom += exps[i];
        }
        if (out_prose_score) {
            *out_prose_score = cfg.disable_prose ? 0.0f : static_cast<float>(exp_prose / denom);
        }
        for (size_t i = 0; i < sibling_idxs.size(); ++i) {
            const size_t idx = sibling_idxs[i];
            const auto& c = packs[idx];
            ScoredCand sc{};
            sc.idx = idx;
            sc.q = static_cast<float>(exps[i] / denom);
            sc.eff_tau = c.threshold_tau;
            sc.eff_multi_tau = std::max(cfg.multi_branch_tau, c.threshold_tau);
            sc.priority = c.priority;
            sc.pack_id = c.pack_id;
            out.push_back(sc);
        }
    } else {
        float max_q = 0.0f;
        for (size_t idx : sibling_idxs) {
            const auto& c = packs[idx];
            float q = 0.0f;
            float eff_tau = cfg.prose_threshold;
            float eff_multi_tau = cfg.multi_branch_tau;

            if (c.router_mode == static_cast<uint32_t>(RouterMode::LINEAR_CALIBRATED) && c.router_w != nullptr) {
                float T = (c.router_temperature > 1e-6f) ? c.router_temperature : 1.0f;
                float logit = (dot_f32(x_unit, c.router_w, D) + c.router_bias) / T;
                q = sigmoid_f32(logit);
                eff_tau = std::max(cfg.prose_threshold, c.threshold_tau);
                eff_multi_tau = std::max(cfg.multi_branch_tau, c.threshold_tau);
            } else if (c.prototype != nullptr) {
                float s = dot_f32(x_hat, c.prototype, D);
                if (c.neg_prototype != nullptr && c.neg_weight > 0.0f) {
                    float s_neg = dot_f32(x_hat, c.neg_prototype, D);
                    if (s_neg > 0.0f) s -= c.neg_weight * s_neg;
                }
                float T = (c.router_temperature > 1e-6f) ? c.router_temperature : 0.05f;
                q = sigmoid_f32((s - c.threshold_tau) / T);
                eff_tau = cfg.prose_threshold;
                eff_multi_tau = cfg.multi_branch_tau;
            }
            if (q > max_q) max_q = q;

            ScoredCand sc{};
            sc.idx = idx;
            sc.q = q;
            sc.eff_tau = eff_tau;
            sc.eff_multi_tau = eff_multi_tau;
            sc.priority = c.priority;
            sc.pack_id = c.pack_id;
            out.push_back(sc);
        }
        if (out_prose_score) {
            *out_prose_score = cfg.disable_prose ? 0.0f : std::clamp(1.0f - max_q, 0.0f, 1.0f);
        }
    }

    std::sort(out.begin(), out.end(), [](const ScoredCand& a, const ScoredCand& b) {
        if (a.q != b.q) return a.q > b.q;
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.pack_id < b.pack_id;
    });
}

} // namespace detail

inline RouterResult evaluate_tool_tree_router(const float* x_res,
                                              uint32_t D,
                                              const std::vector<RouterCandidate>& packs,
                                              const RouterConfigInternal& cfg,
                                              size_t max_k) {
    RouterResult res{};
    res.n_selected = 0;
    res.top_confidence = 0.0f;
    res.prose_score = 1.0f;

    if (!x_res || D == 0 || packs.empty() || max_k == 0 || cfg.max_active_packs == 0) {
        return res;
    }

    // 1. Calcular x_hat y x_unit en float32
    double norm_sq = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        double v = static_cast<double>(x_res[i]);
        norm_sq += v * v;
    }
    const float inv_norm = 1.0f / (static_cast<float>(std::sqrt(norm_sq)) + 1e-8f);
    const float sqrt_d = std::sqrt(static_cast<float>(D));

    std::vector<float> x_hat(D);
    std::vector<float> x_unit(D);
    for (uint32_t i = 0; i < D; ++i) {
        float h = x_res[i] * inv_norm;
        x_hat[i] = h;
        x_unit[i] = h * sqrt_d;
    }

    // 2. Nivel 1: hijos directos de la raíz (parent_branch == "")
    std::vector<size_t> root_idxs;
    for (size_t i = 0; i < packs.size(); ++i) {
        if (packs[i].parent_branch.empty()) {
            root_idxs.push_back(i);
        }
    }
    if (root_idxs.empty()) {
        return res;
    }

    std::vector<detail::ScoredCand> scored;
    float root_prose = 1.0f;
    bool root_all_linear = false;
    detail::score_siblings(root_idxs, packs, x_hat.data(), x_unit.data(), D, cfg, scored, &root_prose, &root_all_linear);

    const auto& top1 = scored[0];
    res.top_confidence = top1.q;
    res.prose_score = std::clamp(root_prose, 0.0f, 1.0f);

    // 3. Corte Prosa (omitido si cfg.disable_prose == true)
    if (!cfg.disable_prose) {
        if (root_all_linear) {
            if ((1.0f - res.prose_score) < cfg.prose_threshold || top1.q < top1.eff_tau) {
                return res;
            }
        } else {
            if (top1.q < top1.eff_tau) {
                return res;
            }
        }
    } else {
        res.prose_score = 0.0f;
    }

    // 4. Selección top-1 vs top-2 en Nivel 1
    struct SelectedBranch {
        size_t idx;
        float  score;
    };
    std::vector<SelectedBranch> selected;
    selected.push_back({top1.idx, top1.q});

    const size_t cap_k = std::min<size_t>({max_k, static_cast<size_t>(cfg.max_active_packs), MAX_ACTIVE_PACKS_PER_SLOT});
    if (cap_k >= 2 && scored.size() >= 2) {
        const auto& top2 = scored[1];
        if (top2.q >= top2.eff_multi_tau && top2.q >= cfg.multi_branch_ratio * top1.q) {
            selected.push_back({top2.idx, top2.q});
        }
    }

    // 5. Descenso jerárquico (Niveles 2..MAX_TREE_DEPTH)
    std::vector<SelectedBranch> resolved;
    for (auto br : selected) {
        bool keep = true;
        for (uint32_t depth = 1; depth < MAX_TREE_DEPTH; ++depth) {
            const std::string& cur_name = packs[br.idx].branch_name;
            std::vector<size_t> children;
            for (size_t i = 0; i < packs.size(); ++i) {
                if (packs[i].parent_branch == cur_name) {
                    children.push_back(i);
                }
            }
            if (children.empty()) break;

            std::vector<detail::ScoredCand> c_scored;
            detail::score_siblings(children, packs, x_hat.data(), x_unit.data(), D, cfg, c_scored);
            if (!c_scored.empty() && (c_scored[0].q >= c_scored[0].eff_tau || cfg.disable_prose)) {
                br.idx = c_scored[0].idx;
                br.score *= c_scored[0].q;
            } else {
                const bool is_internal = (packs[br.idx].flags & TP_FLAG_IS_INTERNAL_NODE) != 0;
                if (is_internal && packs[br.idx].num_lora_entries == 0) {
                    keep = false;
                }
                break;
            }
        }
        if (keep) {
            const bool is_internal = (packs[br.idx].flags & TP_FLAG_IS_INTERNAL_NODE) != 0;
            if (!(is_internal && packs[br.idx].num_lora_entries == 0)) {
                resolved.push_back(br);
            }
        }
    }

    if (resolved.empty()) {
        res.n_selected = 0;
        res.prose_score = 1.0f;
        return res;
    }

    // 6. Cálculo final de pesos de mezcla
    res.n_selected = static_cast<uint32_t>(resolved.size());
    if (resolved.size() == 1) {
        res.pack_ids[0] = packs[resolved[0].idx].pack_id;
        res.weights[0] = 1.0f;
    } else {
        float sum_q = 0.0f;
        for (const auto& r : resolved) sum_q += r.score;
        const float inv_sum = (sum_q > 1e-8f) ? (cfg.merge_gain / sum_q) : (cfg.merge_gain / static_cast<float>(resolved.size()));
        for (size_t i = 0; i < resolved.size(); ++i) {
            res.pack_ids[i] = packs[resolved[i].idx].pack_id;
            res.weights[i] = resolved[i].score * inv_sum;
        }
    }
    return res;
}

// -----------------------------------------------------------------------------
// Router MLP de 2 capas opcional (formato binario CODIRT01, sidecar ~2.5 MiB)
// Compatible 100% con hot-plug: mapea cada clase por branch_name a los packs cargados.
// -----------------------------------------------------------------------------
#pragma pack(push, 1)
struct CodiRouterHeader {
    char     magic[8];        // "CODIRT01" (MLP), "CODIRT02" (GBDT INT8), or "CODIRT03" (Multi-Proto K-Means INT8)
    uint32_t version;         // 1
    uint32_t hidden_size;     // D (ej. 2560)
    uint32_t mlp_hidden;      // H (MLP), num_trees_per_class (GBDT), or total_protos K (Multi-Proto)
    uint32_t num_classes;     // C = 1 (prose) + M (ramas)
    uint32_t is_rotated;      // 1 si W1/proj/protos está rotada por Q_res^T
    uint64_t sign_seed;       // debe coincidir con .bacodi si is_rotated == 1
    float    temperature;     // > 0 (default 1.0)
    uint32_t meta_json_bytes; // JSON UTF-8: {"classes": ["prose", "audio", ...]}
    uint32_t route_layer;     // 0 = last layer (default), >0 = mid-network layer (e.g. 15)
    uint16_t gbdt_nodes_per_tree; // CODIRT02: nodes per tree (e.g. 15 for depth 3)
    uint16_t gbdt_num_proj;       // CODIRT02: INT8 projections K | CODIRT03: total prototypes K
    uint8_t  reserved[12];    // reserved[0] & 0x01 => CODIRT02 linear residual shortcut (feat[c] + bias[c] + trees)
};

struct GbdtNode {
    uint16_t feat;   // feature index in [0, K) or [0, D)
    int16_t  left;   // < 0 => leaf node
    int16_t  right;  // right child index
    int16_t  val_q;  // fixed-point threshold or leaf value (value = val_q / 1024.0f)
};
#pragma pack(pop)
static_assert(sizeof(CodiRouterHeader) == 64, "CodiRouterHeader must be 64 bytes");
static_assert(sizeof(GbdtNode) == 8, "GbdtNode must be 8 bytes");

class MlpRouterFile {
public:
    bool loaded() const noexcept { return loaded_; }
    bool is_gbdt() const noexcept { return is_gbdt_; }
    bool is_mproto() const noexcept { return is_mproto_; }
    uint32_t route_layer() const noexcept { return route_layer_; }
    const std::string& parent_branch() const noexcept { return parent_branch_; }
    const std::vector<std::string>& classes() const noexcept { return classes_; }
    void unload() noexcept {
        loaded_ = false;
        is_gbdt_ = false;
        is_mproto_ = false;
        gbdt_linear_residual_ = false;
        route_layer_ = 0;
        parent_branch_.clear();
        classes_.clear();
        w1_.clear();
        b1_.clear();
        w2_.clear();
        b2_.clear();
        gbdt_proj_q_.clear();
        gbdt_proj_scales_.clear();
        gbdt_nodes_.clear();
        gbdt_bias_.clear();
        gbdt_trees_per_cls_ = 0;
        gbdt_nodes_per_tree_ = 0;
        gbdt_num_proj_ = 0;
        mproto_q_.clear();
        mproto_eff_scales_.clear();
        mproto_cls_.clear();
        mproto_bias_.clear();
        mproto_cls_bias_.clear();
        mproto_num_protos_ = 0;
    }

    bool load(const std::string& path,
              uint32_t expected_D,
              bool expected_rotated,
              uint64_t expected_sign_seed,
              std::string* err_out = nullptr) {
        unload();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err_out) *err_out = "Cannot open CODIRT01/02/03 router file: " + path;
            return false;
        }
        const size_t fsize = static_cast<size_t>(ifs.tellg());
        if (fsize < sizeof(CodiRouterHeader)) {
            if (err_out) *err_out = "Router file too small";
            return false;
        }
        ifs.seekg(0, std::ios::beg);
        CodiRouterHeader hdr{};
        if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
            if (err_out) *err_out = "Failed to read router header";
            return false;
        }
        const bool is_rt01 = (std::memcmp(hdr.magic, "CODIRT01", 8) == 0);
        const bool is_rt02 = (std::memcmp(hdr.magic, "CODIRT02", 8) == 0);
        const bool is_rt03 = (std::memcmp(hdr.magic, "CODIRT03", 8) == 0);
        if ((!is_rt01 && !is_rt02 && !is_rt03) || hdr.version != 1) {
            if (err_out) *err_out = "Invalid CODIRT01/02/03 magic or version";
            return false;
        }
        if (hdr.hidden_size != expected_D) {
            if (err_out) *err_out = "Router hidden_size mismatch";
            return false;
        }
        if ((hdr.is_rotated != 0) != expected_rotated) {
            if (err_out) *err_out = "Router rotation mode mismatch with base .bacodi";
            return false;
        }
        if (expected_rotated && hdr.sign_seed != expected_sign_seed) {
            if (err_out) *err_out = "Router sign_seed mismatch with base .bacodi";
            return false;
        }
        if (hdr.mlp_hidden == 0 || hdr.num_classes < 2) {
            if (err_out) *err_out = "Invalid router dimensions";
            return false;
        }

        std::string meta_json(hdr.meta_json_bytes, '\0');
        if (hdr.meta_json_bytes > 0 && !ifs.read(meta_json.data(), hdr.meta_json_bytes)) {
            if (err_out) *err_out = "Failed to read router metadata JSON";
            return false;
        }
        parent_branch_.clear();
        const size_t ppos = meta_json.find("\"parent\"");
        if (ppos != std::string::npos) {
            const size_t colon = meta_json.find(':', ppos);
            if (colon != std::string::npos) {
                const size_t q1 = meta_json.find('"', colon + 1);
                if (q1 != std::string::npos) {
                    const size_t q2 = meta_json.find('"', q1 + 1);
                    if (q2 != std::string::npos) {
                        parent_branch_ = meta_json.substr(q1 + 1, q2 - q1 - 1);
                    }
                }
            }
        }
        classes_.clear();
        const size_t kpos = meta_json.find("\"classes\"");
        if (kpos != std::string::npos) {
            const size_t lb = meta_json.find('[', kpos);
            const size_t rb = (lb != std::string::npos) ? meta_json.find(']', lb) : std::string::npos;
            if (lb != std::string::npos && rb != std::string::npos) {
                size_t p = lb + 1;
                while (p < rb) {
                    size_t q1 = meta_json.find('"', p);
                    if (q1 == std::string::npos || q1 >= rb) break;
                    size_t q2 = meta_json.find('"', q1 + 1);
                    if (q2 == std::string::npos || q2 >= rb) break;
                    classes_.push_back(meta_json.substr(q1 + 1, q2 - q1 - 1));
                    p = q2 + 1;
                }
            }
        }
        if (classes_.size() != hdr.num_classes) {
            if (err_out) *err_out = "Router classes count mismatch in metadata JSON";
            return false;
        }

        if (is_rt01) {
            const size_t w1_elems = static_cast<size_t>(hdr.mlp_hidden) * hdr.hidden_size;
            const size_t b1_elems = static_cast<size_t>(hdr.mlp_hidden);
            const size_t w2_elems = static_cast<size_t>(hdr.num_classes) * hdr.mlp_hidden;
            const size_t b2_elems = static_cast<size_t>(hdr.num_classes);
            const size_t expected_sz = sizeof(hdr) + hdr.meta_json_bytes +
                                       (w1_elems + b1_elems + w2_elems + b2_elems) * sizeof(float);
            if (fsize < expected_sz) {
                if (err_out) *err_out = "Truncated CODIRT01 router file";
                return false;
            }
            w1_.resize(w1_elems);
            b1_.resize(b1_elems);
            w2_.resize(w2_elems);
            b2_.resize(b2_elems);
            if (!ifs.read(reinterpret_cast<char*>(w1_.data()), static_cast<std::streamsize>(w1_elems * sizeof(float))) ||
                !ifs.read(reinterpret_cast<char*>(b1_.data()), static_cast<std::streamsize>(b1_elems * sizeof(float))) ||
                !ifs.read(reinterpret_cast<char*>(w2_.data()), static_cast<std::streamsize>(w2_elems * sizeof(float))) ||
                !ifs.read(reinterpret_cast<char*>(b2_.data()), static_cast<std::streamsize>(b2_elems * sizeof(float)))) {
                unload();
                if (err_out) *err_out = "Failed to read CODIRT01 weight tensors";
                return false;
            }
            is_gbdt_ = false;
        } else if (is_rt02) {
            // CODIRT02: compact INT8 discriminant projections + GBDT decision trees (~30-100 KB)
            const uint32_t n_trees = hdr.mlp_hidden;
            const uint32_t n_nodes = hdr.gbdt_nodes_per_tree;
            const uint32_t n_proj = hdr.gbdt_num_proj;
            if (n_nodes == 0) {
                if (err_out) *err_out = "Invalid CODIRT02 gbdt_nodes_per_tree=0";
                return false;
            }
            const size_t proj_q_bytes = static_cast<size_t>(n_proj) * hdr.hidden_size;
            const size_t proj_s_bytes = static_cast<size_t>(n_proj) * sizeof(float);
            const size_t total_nodes = static_cast<size_t>(hdr.num_classes) * n_trees * n_nodes;
            const size_t nodes_bytes = total_nodes * sizeof(GbdtNode);
            const size_t bias_bytes = static_cast<size_t>(hdr.num_classes) * sizeof(float);
            const size_t expected_sz = sizeof(hdr) + hdr.meta_json_bytes + proj_q_bytes + proj_s_bytes + nodes_bytes + bias_bytes;
            if (fsize < expected_sz) {
                if (err_out) *err_out = "Truncated CODIRT02 GBDT router file";
                return false;
            }
            gbdt_proj_q_.resize(proj_q_bytes);
            gbdt_proj_scales_.resize(n_proj);
            gbdt_nodes_.resize(total_nodes);
            gbdt_bias_.resize(hdr.num_classes);
            if ((proj_q_bytes > 0 && !ifs.read(reinterpret_cast<char*>(gbdt_proj_q_.data()), static_cast<std::streamsize>(proj_q_bytes))) ||
                (proj_s_bytes > 0 && !ifs.read(reinterpret_cast<char*>(gbdt_proj_scales_.data()), static_cast<std::streamsize>(proj_s_bytes))) ||
                !ifs.read(reinterpret_cast<char*>(gbdt_nodes_.data()), static_cast<std::streamsize>(nodes_bytes)) ||
                !ifs.read(reinterpret_cast<char*>(gbdt_bias_.data()), static_cast<std::streamsize>(bias_bytes))) {
                unload();
                if (err_out) *err_out = "Failed to read CODIRT02 GBDT payloads";
                return false;
            }
            gbdt_trees_per_cls_ = n_trees;
            gbdt_nodes_per_tree_ = n_nodes;
            gbdt_num_proj_ = n_proj;
            gbdt_linear_residual_ = ((hdr.reserved[0] & 0x01u) != 0);
            is_gbdt_ = true;
            is_mproto_ = false;
        } else if (is_rt03) {
            // CODIRT03: Multi-Prototype Spherical K-Means INT8 + LogSumExp (~15 us, ~165 KB, zero overfit)
            const uint32_t n_protos = hdr.mlp_hidden;
            if (n_protos == 0) {
                if (err_out) *err_out = "Invalid CODIRT03 n_protos=0";
                return false;
            }
            const size_t pq_bytes = static_cast<size_t>(n_protos) * hdr.hidden_size;
            const size_t ps_bytes = static_cast<size_t>(n_protos) * sizeof(float);
            const size_t pc_bytes = static_cast<size_t>(n_protos) * sizeof(uint16_t);
            const size_t pb_bytes = static_cast<size_t>(n_protos) * sizeof(float);
            const size_t cb_bytes = static_cast<size_t>(hdr.num_classes) * sizeof(float);
            const size_t expected_sz = sizeof(hdr) + hdr.meta_json_bytes + pq_bytes + ps_bytes + pc_bytes + pb_bytes + cb_bytes;
            if (fsize < expected_sz) {
                if (err_out) *err_out = "Truncated CODIRT03 Multi-Proto router file";
                return false;
            }
            mproto_q_.resize(pq_bytes);
            mproto_eff_scales_.resize(n_protos);
            mproto_cls_.resize(n_protos);
            mproto_bias_.resize(n_protos);
            mproto_cls_bias_.resize(hdr.num_classes);
            if (!ifs.read(reinterpret_cast<char*>(mproto_q_.data()), static_cast<std::streamsize>(pq_bytes)) ||
                !ifs.read(reinterpret_cast<char*>(mproto_eff_scales_.data()), static_cast<std::streamsize>(ps_bytes)) ||
                !ifs.read(reinterpret_cast<char*>(mproto_cls_.data()), static_cast<std::streamsize>(pc_bytes)) ||
                !ifs.read(reinterpret_cast<char*>(mproto_bias_.data()), static_cast<std::streamsize>(pb_bytes)) ||
                !ifs.read(reinterpret_cast<char*>(mproto_cls_bias_.data()), static_cast<std::streamsize>(cb_bytes))) {
                unload();
                if (err_out) *err_out = "Failed to read CODIRT03 Multi-Proto payloads";
                return false;
            }
            mproto_num_protos_ = n_protos;
            is_gbdt_ = false;
            is_mproto_ = true;
        }

        D_ = hdr.hidden_size;
        H_ = hdr.mlp_hidden;
        C_ = hdr.num_classes;
        route_layer_ = hdr.route_layer;
        temperature_ = (hdr.temperature > 1e-6f) ? hdr.temperature : 1.0f;
        loaded_ = true;
        return true;
    }

    void compute_all_logits(const float* x_unit, uint32_t D, std::vector<float>& logits) const {
        logits.assign(C_, 0.0f);
        if (is_mproto_) {
            // CODIRT03: INT8 Spherical K-Means Multi-Prototype LogSumExp (~15 us)
            std::vector<float> p_scores(mproto_num_protos_);
            std::vector<float> cls_max(C_, -1e30f);
            for (uint32_t k = 0; k < mproto_num_protos_; ++k) {
                const int8_t* row = mproto_q_.data() + static_cast<size_t>(k) * D;
                const float s = detail::dot_i8_f32(row, x_unit, D) * mproto_eff_scales_[k] + mproto_bias_[k];
                p_scores[k] = s;
                const uint16_t cid = mproto_cls_[k];
                if (cid < C_ && s > cls_max[cid]) {
                    cls_max[cid] = s;
                }
            }
            std::vector<float> cls_sum(C_, 0.0f);
            for (uint32_t k = 0; k < mproto_num_protos_; ++k) {
                const uint16_t cid = mproto_cls_[k];
                if (cid < C_) {
                    cls_sum[cid] += std::exp(p_scores[k] - cls_max[cid]);
                }
            }
            for (uint32_t c = 0; c < C_; ++c) {
                const float lse = (cls_sum[c] > 0.0f) ? (cls_max[c] + std::log(cls_sum[c])) : -1e9f;
                logits[c] = (lse + mproto_cls_bias_[c]) / temperature_;
            }
        } else if (!is_gbdt_) {
            std::vector<float> h(H_);
            for (uint32_t j = 0; j < H_; ++j) {
                float z = detail::dot_f32(w1_.data() + static_cast<size_t>(j) * D, x_unit, D) + b1_[j];
                h[j] = z * detail::sigmoid_f32(z);
            }
            for (uint32_t c = 0; c < C_; ++c) {
                logits[c] = (detail::dot_f32(w2_.data() + static_cast<size_t>(c) * H_, h.data(), H_) + b2_[c]) / temperature_;
            }
        } else {
            // Evaluate INT8 discriminant projections (if num_proj > 0) or direct x_unit
            std::vector<float> proj_buf;
            const float* feat_ptr = x_unit;
            uint32_t feat_dim = D;
            if (gbdt_num_proj_ > 0) {
                proj_buf.resize(gbdt_num_proj_);
                for (uint32_t k = 0; k < gbdt_num_proj_; ++k) {
                    const int8_t* row = gbdt_proj_q_.data() + static_cast<size_t>(k) * D;
                    proj_buf[k] = detail::dot_i8_f32(row, x_unit, D) * gbdt_proj_scales_[k];
                }
                feat_ptr = proj_buf.data();
                feat_dim = gbdt_num_proj_;
            }
            constexpr float INV_Q = 1.0f / 1024.0f;
            for (uint32_t c = 0; c < C_; ++c) {
                float score = gbdt_bias_[c] + ((gbdt_linear_residual_ && c < feat_dim) ? feat_ptr[c] : 0.0f);
                const size_t cls_off = static_cast<size_t>(c) * gbdt_trees_per_cls_ * gbdt_nodes_per_tree_;
                for (uint32_t t = 0; t < gbdt_trees_per_cls_; ++t) {
                    const GbdtNode* tree = gbdt_nodes_.data() + cls_off + static_cast<size_t>(t) * gbdt_nodes_per_tree_;
                    int32_t idx = 0;
                    for (int depth = 0; depth < 16; ++depth) {
                        const GbdtNode& nd = tree[idx];
                        if (nd.left < 0) {
                            score += static_cast<float>(nd.val_q) * INV_Q;
                            break;
                        }
                        const float fv = (nd.feat < feat_dim) ? feat_ptr[nd.feat] : 0.0f;
                        const float thr = static_cast<float>(nd.val_q) * INV_Q;
                        idx = (fv <= thr) ? nd.left : nd.right;
                        if (idx < 0 || static_cast<uint32_t>(idx) >= gbdt_nodes_per_tree_) break;
                    }
                }
                logits[c] = score / temperature_;
            }
        }
    }

    // Evalúa este nodo MLP sobre un conjunto de nombres elegibles (hojas o sub-ramas con descendientes cargados).
    struct NodeScore {
        std::string name;
        float prob = 0.0f;
    };

    bool score_node(const float* x_unit,
                    uint32_t D,
                    const std::vector<std::string>& eligible_names,
                    std::vector<NodeScore>& out_scores,
                    float& out_prose_score,
                    bool disable_prose = false) const {
        out_scores.clear();
        out_prose_score = 0.0f;
        if (!loaded_ || !x_unit || D != D_ || eligible_names.empty()) return false;

        std::vector<float> logits;
        compute_all_logits(x_unit, D, logits);

        const bool has_prose_class = (!classes_.empty() && classes_[0] == "prose");
        const bool include_prose = (has_prose_class && !disable_prose);
        const size_t start_c = has_prose_class ? 1 : 0;
        float prose_logit = include_prose ? logits[0] : -1e30f;

        // Global softmax over ALL C_ trained classes so unloaded sibling classes never inflate remaining probabilities.
        float max_l = -1e30f;
        for (size_t c = 0; c < C_; ++c) {
            if (c == 0 && has_prose_class && disable_prose) continue;
            if (logits[c] > max_l) max_l = logits[c];
        }

        struct RawC { std::string name; float logit; };
        std::vector<RawC> cands;
        for (size_t c = start_c; c < C_; ++c) {
            const std::string& cname = classes_[c];
            if (std::find(eligible_names.begin(), eligible_names.end(), cname) != eligible_names.end()) {
                cands.push_back({cname, logits[c]});
            }
        }
        if (cands.empty()) return false;

        double denom = 0.0;
        for (size_t c = 0; c < C_; ++c) {
            if (c == 0 && has_prose_class && disable_prose) continue;
            denom += std::exp(static_cast<double>(logits[c] - max_l));
        }
        if (denom <= 0.0) denom = 1.0;

        double exp_prose = include_prose ? std::exp(static_cast<double>(prose_logit - max_l)) : 0.0;
        out_prose_score = include_prose ? static_cast<float>(exp_prose / denom) : 0.0f;
        for (const auto& rc : cands) {
            out_scores.push_back({rc.name, static_cast<float>(std::exp(static_cast<double>(rc.logit - max_l)) / denom)});
        }
        std::sort(out_scores.begin(), out_scores.end(), [](const NodeScore& a, const NodeScore& b) {
            return a.prob > b.prob;
        });
        return true;
    }

    RouterResult evaluate(const float* x_res,
                          uint32_t D,
                          const std::vector<RouterCandidate>& packs,
                          const RouterConfigInternal& cfg,
                          size_t max_k) const {
        RouterResult res{};
        res.n_selected = 0;
        res.top_confidence = 0.0f;
        res.prose_score = 1.0f;
        if (!loaded_ || !x_res || D != D_ || packs.empty() || max_k == 0 || cfg.max_active_packs == 0) {
            return res;
        }

        // 1. x_unit = x_res / ||x_res||_2 * sqrt(D)
        double norm_sq = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            double v = static_cast<double>(x_res[i]);
            norm_sq += v * v;
        }
        const float scale = std::sqrt(static_cast<float>(D)) / (static_cast<float>(std::sqrt(norm_sq)) + 1e-8f);
        std::vector<float> x_unit(D);
        for (uint32_t i = 0; i < D; ++i) x_unit[i] = x_res[i] * scale;

        // 2. Compute class logits (MLP CODIRT01 or GBDT CODIRT02)
        std::vector<float> logits;
        compute_all_logits(x_unit.data(), D, logits);

        // 3. Global softmax over ALL C_ trained classes (masking only c==0 when cfg.disable_prose).
        // Unloaded classes remain in the denominator so hot-unplugged prompts fall back to prose instead of misrouting.
        float prose_logit = cfg.disable_prose ? -1e30f : logits[0];
        float max_l = -1e30f;
        for (size_t c = 0; c < C_; ++c) {
            if (c == 0 && cfg.disable_prose) continue;
            if (logits[c] > max_l) max_l = logits[c];
        }
        double denom = 0.0;
        for (size_t c = 0; c < C_; ++c) {
            if (c == 0 && cfg.disable_prose) continue;
            denom += std::exp(static_cast<double>(logits[c] - max_l));
        }
        if (denom <= 0.0) denom = 1.0;

        double exp_prose = cfg.disable_prose ? 0.0 : std::exp(static_cast<double>(prose_logit - max_l));
        res.prose_score = cfg.disable_prose ? 0.0f : static_cast<float>(exp_prose / denom);

        struct Cand {
            size_t pack_idx;
            float  logit;
            float  prob;
            uint32_t priority;
            uint32_t pack_id;
        };
        std::vector<Cand> cands;
        cands.reserve(packs.size());
        for (size_t c = 1; c < C_; ++c) {
            // Buscar pack cargado con branch_name == classes_[c]
            for (size_t pi = 0; pi < packs.size(); ++pi) {
                if (packs[pi].branch_name == classes_[c]) {
                    float l = logits[c];
                    float p = static_cast<float>(std::exp(static_cast<double>(l - max_l)) / denom);
                    cands.push_back({pi, l, p, packs[pi].priority, packs[pi].pack_id});
                    break;
                }
            }
        }
        if (cands.empty()) {
            return res;
        }

        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.prob != b.prob) return a.prob > b.prob;
            if (a.priority != b.priority) return a.priority > b.priority;
            return a.pack_id < b.pack_id;
        });

        const auto& top1 = cands[0];
        res.top_confidence = top1.prob;
        // Corte Prosa: si prose gana o top1.prob < prose_threshold -> 0 packs (omitido si disable_prose)
        if (!cfg.disable_prose && (res.prose_score >= top1.prob || top1.prob < cfg.prose_threshold)) {
            return res;
        }

        std::vector<Cand> selected;
        selected.push_back(top1);
        const size_t cap_k = std::min<size_t>({max_k, static_cast<size_t>(cfg.max_active_packs), MAX_ACTIVE_PACKS_PER_SLOT});
        if (cap_k >= 2 && cands.size() >= 2) {
            const auto& top2 = cands[1];
            if (top2.prob >= cfg.multi_branch_tau && top2.prob >= cfg.multi_branch_ratio * top1.prob) {
                selected.push_back(top2);
            }
        }

        res.n_selected = static_cast<uint32_t>(selected.size());
        if (selected.size() == 1) {
            res.pack_ids[0] = selected[0].pack_id;
            res.weights[0] = 1.0f;
        } else {
            float sum_q = 0.0f;
            for (const auto& s : selected) sum_q += s.prob;
            const float inv_sum = (sum_q > 1e-8f) ? (cfg.merge_gain / sum_q) : (cfg.merge_gain / static_cast<float>(selected.size()));
            for (size_t i = 0; i < selected.size(); ++i) {
                res.pack_ids[i] = selected[i].pack_id;
                res.weights[i] = selected[i].prob * inv_sum;
            }
        }
        return res;
    }

private:
    bool loaded_ = false;
    bool is_gbdt_ = false;
    bool is_mproto_ = false;
    bool gbdt_linear_residual_ = false;
    uint32_t route_layer_ = 0;
    std::string parent_branch_;
    uint32_t D_ = 0;
    uint32_t H_ = 0;
    uint32_t C_ = 0;
    float temperature_ = 1.0f;
    std::vector<std::string> classes_;
    std::vector<float> w1_;
    std::vector<float> b1_;
    std::vector<float> w2_;
    std::vector<float> b2_;
    // CODIRT02 GBDT INT8 storage
    uint32_t gbdt_trees_per_cls_ = 0;
    uint32_t gbdt_nodes_per_tree_ = 0;
    uint32_t gbdt_num_proj_ = 0;
    std::vector<int8_t> gbdt_proj_q_;
    std::vector<float> gbdt_proj_scales_;
    std::vector<GbdtNode> gbdt_nodes_;
    std::vector<float> gbdt_bias_;
    // CODIRT03 Multi-Prototype Spherical K-Means INT8 storage
    uint32_t mproto_num_protos_ = 0;
    std::vector<int8_t> mproto_q_;
    std::vector<float> mproto_eff_scales_;
    std::vector<uint16_t> mproto_cls_;
    std::vector<float> mproto_bias_;
    std::vector<float> mproto_cls_bias_;
};

// Árbol jerárquico de routers (CODIRT01 MLP o CODIRT02 GBDT) por nodo padre (Nivel 1 raíz "" -> Niveles 2..4 sub-ramas).
// Permite re-entrenar únicamente el mini-router de una sub-rama sin tocar la raíz ni otras ramas.
class MlpRouterTree {
public:
    bool has_root() const noexcept {
        auto it = nodes_.find("");
        return it != nodes_.end() && it->second.loaded();
    }
    uint32_t route_layer() const noexcept {
        auto it = nodes_.find("");
        return (it != nodes_.end() && it->second.loaded()) ? it->second.route_layer() : 0u;
    }
    void clear() noexcept { nodes_.clear(); }

    bool load_node(const std::string& path,
                   uint32_t expected_D,
                   bool expected_rotated,
                   uint64_t expected_sign_seed,
                   std::string* err_out = nullptr) {
        MlpRouterFile f;
        if (!f.load(path, expected_D, expected_rotated, expected_sign_seed, err_out)) {
            return false;
        }
        std::string key = f.parent_branch();
        nodes_[key] = std::move(f);
        return true;
    }

    RouterResult evaluate(const float* x_res,
                          uint32_t D,
                          const std::vector<RouterCandidate>& packs,
                          const RouterConfigInternal& cfg,
                          size_t max_k) const {
        RouterResult res{};
        res.n_selected = 0;
        res.top_confidence = 0.0f;
        res.prose_score = 1.0f;
        auto root_it = nodes_.find("");
        if (root_it == nodes_.end() || !root_it->second.loaded() || !x_res || D == 0 ||
            packs.empty() || max_k == 0 || cfg.max_active_packs == 0) {
            return res;
        }

        // Mapa rápido de hojas cargadas por branch_name
        std::unordered_map<std::string, size_t> pack_by_name;
        for (size_t i = 0; i < packs.size(); ++i) {
            pack_by_name[packs[i].branch_name] = i;
        }

        // Helper recursivo: ¿tiene este nodo (hoja o sub-rama) al menos un pack cargado?
        auto has_active_descendant = [&](const std::string& name, auto&& self_ref, uint32_t depth) -> bool {
            if (pack_by_name.count(name)) return true;
            if (depth >= MAX_TREE_DEPTH) return false;
            auto it = nodes_.find(name);
            if (it == nodes_.end()) return false;
            for (const auto& ch : it->second.classes()) {
                if (ch == "prose") continue;
                if (self_ref(ch, self_ref, depth + 1)) return true;
            }
            return false;
        };

        // Calcular x_unit una sola vez para todos los niveles
        double norm_sq = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            double v = static_cast<double>(x_res[i]);
            norm_sq += v * v;
        }
        const float scale = std::sqrt(static_cast<float>(D)) / (static_cast<float>(std::sqrt(norm_sq)) + 1e-8f);
        std::vector<float> x_unit(D);
        for (uint32_t i = 0; i < D; ++i) x_unit[i] = x_res[i] * scale;

        // Nivel 1 (raíz)
        std::vector<std::string> root_eligible;
        for (const auto& cname : root_it->second.classes()) {
            if (cname == "prose") continue;
            if (has_active_descendant(cname, has_active_descendant, 1)) {
                root_eligible.push_back(cname);
            }
        }
        std::vector<MlpRouterFile::NodeScore> root_scores;
        float prose_score = 1.0f;
        if (!root_it->second.score_node(x_unit.data(), D, root_eligible, root_scores, prose_score, cfg.disable_prose) || root_scores.empty()) {
            return res;
        }

        res.prose_score = cfg.disable_prose ? 0.0f : prose_score;
        res.top_confidence = root_scores[0].prob;
        if (!cfg.disable_prose && (prose_score >= root_scores[0].prob || root_scores[0].prob < cfg.prose_threshold)) {
            return res;
        }

        // Selección top-1 vs top-2 en Nivel 1
        std::vector<MlpRouterFile::NodeScore> chosen;
        chosen.push_back(root_scores[0]);
        const size_t cap_k = std::min<size_t>({max_k, static_cast<size_t>(cfg.max_active_packs), MAX_ACTIVE_PACKS_PER_SLOT});
        if (cap_k >= 2 && root_scores.size() >= 2) {
            if (root_scores[1].prob >= cfg.multi_branch_tau &&
                root_scores[1].prob >= cfg.multi_branch_ratio * root_scores[0].prob) {
                chosen.push_back(root_scores[1]);
            }
        }

        // Descenso jerárquico Niveles 2..MAX_TREE_DEPTH
        struct ResolvedLeaf { size_t pack_idx; float score; };
        std::vector<ResolvedLeaf> leaves;
        for (auto cur : chosen) {
            std::string cur_name = cur.name;
            float cur_score = cur.prob;
            for (uint32_t depth = 1; depth < MAX_TREE_DEPTH; ++depth) {
                auto nit = nodes_.find(cur_name);
                if (nit == nodes_.end() || !nit->second.loaded()) break;
                std::vector<std::string> ch_elig;
                for (const auto& ch : nit->second.classes()) {
                    if (ch == "prose") continue;
                    if (has_active_descendant(ch, has_active_descendant, depth + 1)) {
                        ch_elig.push_back(ch);
                    }
                }
                std::vector<MlpRouterFile::NodeScore> ch_scores;
                float ch_prose = 0.0f;
                if (!nit->second.score_node(x_unit.data(), D, ch_elig, ch_scores, ch_prose) || ch_scores.empty()) {
                    break;
                }
                cur_name = ch_scores[0].name;
                cur_score *= ch_scores[0].prob;
            }
            auto pit = pack_by_name.find(cur_name);
            if (pit != pack_by_name.end()) {
                leaves.push_back({pit->second, cur_score});
            }
        }

        if (leaves.empty()) {
            res.n_selected = 0;
            res.prose_score = 1.0f;
            return res;
        }
        res.n_selected = static_cast<uint32_t>(leaves.size());
        if (leaves.size() == 1) {
            res.pack_ids[0] = packs[leaves[0].pack_idx].pack_id;
            res.weights[0] = 1.0f;
        } else {
            float sum_q = 0.0f;
            for (const auto& lf : leaves) sum_q += lf.score;
            const float inv_sum = (sum_q > 1e-8f) ? (cfg.merge_gain / sum_q) : (cfg.merge_gain / static_cast<float>(leaves.size()));
            for (size_t i = 0; i < leaves.size(); ++i) {
                res.pack_ids[i] = packs[leaves[i].pack_idx].pack_id;
                res.weights[i] = leaves[i].score * inv_sum;
            }
        }
        return res;
    }

private:
    std::unordered_map<std::string, MlpRouterFile> nodes_;
};

} // namespace codi::tp
