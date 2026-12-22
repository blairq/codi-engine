// include/codi/format.hpp — Contrato binario inmutable v1 (.codi / .bacodi)
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace codi::fmt {

inline constexpr uint8_t  MAGIC[4]       = {'C', 'O', 'D', 'I'};
inline constexpr uint32_t FORMAT_VERSION = 1;
inline constexpr uint64_t PAGE_ALIGN     = 16384; // 16 KB (Apple Silicon MTLDevice zero-copy + Linux 4 KB compatible)
inline constexpr uint64_t TENSOR_ALIGN   = 256;
inline constexpr uint64_t NO_SCALE_IDX   = UINT64_MAX;

enum class Dtype : uint16_t {
    FP32         = 0,
    FP16         = 1,
    BF16         = 2,
    INT8         = 3,   // Simétrico [-127, 127] (KV cache, embed frío)
    UINT32       = 4,
    W16_FP16     = 5,   // Pesos FP16 sin cuantizar (p.ej. in_proj_a / in_proj_b de GDN)
    W8_SYM_PC    = 6,   // INT8 simétrico per-channel [-127, 127] + escala FP16/FP32 por fila
    W4_SYM_G64   = 10,  // uint4 (+8 bias), group_size=64, escala FP16 por grupo
    W4_TC_G128   = 11,  // Formato SK-60 / Marlin s8 (m16n8k32), group_size=128
    W2_E8_G64    = 12,  // Retículo vectorial E8P 2-bit (uint16 = cb8 | signs8 cada 8 pesos), group_size=64
    W3_LLOYD_G64 = 13,  // 3-bit planar (lo2 + hi1) sobre C_3b, group_size=64, std FP16 por grupo
    W4_SYM_G32   = 14,  // uint4 (+8 bias), group_size=32, escala FP16 por grupo
    W2_LLOYD_G64 = 15,  // 2-bit escalar Lloyd-Max {0..3} sobre C_2b, group_size=64 (experimental)
};

enum Flags : uint32_t {
    FLAG_NONE             = 0u,
    FLAG_HADAMARD_ROTATED = 1u << 0,  // RMSNorm absorbidas + Q_res, H512, H256, H128 plegadas
    FLAG_HAS_CODI_BRIDGE  = 1u << 1,  // Incluye gamma_final + H20 + signs para bucle K pasos
    FLAG_PRUNED_LM_HEAD   = 1u << 2,  // lm_head tiene V_act filas con tabla act_to_orig
    FLAG_HAS_PREFIX_SNAP  = 1u << 3,  // Sección 5 poblada con estado GDN + KV8 pre-calculado
    FLAG_HAS_TOOL_TRIE    = 1u << 4,  // Sección 6 incluye autómata CSR tool_trie.bin
    FLAG_HAS_MMPROJ       = 1u << 5,  // Sección 6 incluye pesos del proyector visual
};

// Ocupa los primeros 256 B de la página 0 (el resto hasta 4096 B va en 0)
struct alignas(64) FileHeader {
    uint8_t  magic[4];                  // "CODI"
    uint32_t version;                   // 1
    uint32_t flags;                     // Bitmask de Flags
    uint32_t num_tensors;               // Cantidad de entradas TensorEntry en el directorio
    uint64_t total_file_bytes;          // Tamaño exacto del archivo para validar mmap

    // Offsets y tamaños (en bytes desde 0x0) de cada sección alineada a 4096 B:
    uint64_t manifest_json_off;         // Sección 1A: JSON UTF-8 con hiperparámetros
    uint64_t manifest_json_len;
    uint64_t tensor_dir_off;            // Sección 1B: TensorEntry[num_tensors]
    uint64_t tensor_dir_len;
    uint64_t hadamard_off;              // Sección 2: HadamardCodiMeta + arrays
    uint64_t hadamard_len;
    uint64_t vocab_off;                 // Sección 3: BPE + act_to_orig + orig_to_act
    uint64_t vocab_len;
    uint64_t weights_off;               // Sección 4: Bloques cuantizados + escalas
    uint64_t weights_len;
    uint64_t snapshot_off;              // Sección 5: Prefijo GDN + KV INT8 H256
    uint64_t snapshot_len;
    uint64_t extras_off;                // Sección 6: TrieHeader + nodos CSR (+ mmproj)
    uint64_t extras_len;

    uint8_t  header_and_dir_sha256[32]; // SHA-256 de [0 .. weights_off) tras fijar este campo en 0
    uint8_t  reserved[88];              // Padding explícito a 256 bytes
};

static_assert(sizeof(FileHeader) == 256, "FileHeader must be 256 bytes");
static_assert(alignof(FileHeader) == 64, "FileHeader must be 64-byte aligned");
static_assert(std::is_standard_layout_v<FileHeader> && std::is_trivially_copyable_v<FileHeader>);
static_assert(offsetof(FileHeader, total_file_bytes) == 16);
static_assert(offsetof(FileHeader, manifest_json_off) == 24);
static_assert(offsetof(FileHeader, weights_off) == 88);
static_assert(offsetof(FileHeader, extras_len) == 128);
static_assert(offsetof(FileHeader, header_and_dir_sha256) == 136);
static_assert(offsetof(FileHeader, reserved) == 168);

// 128 bytes fijos por tensor en Sección 1B
struct TensorEntry {
    char     name[64];                  // Ej. "layers.0.gdn.w_qkvzba"
    uint64_t data_offset;               // Offset absoluto en el archivo (múltiplo de 256)
    uint64_t data_bytes;                // Bytes exactos del payload
    uint32_t shape[4];                  // Dimensiones lógicas [out_f, in_f, 1, 1] (no usadas = 1)
    uint16_t ndim;                      // 1..4
    Dtype    dtype;                     // Enum Dtype
    uint32_t group_size;                // 64, 32, 128 o 0 (si no aplica)
    uint64_t scale_tensor_idx;          // Índice en TensorEntry[] de sus escalas (NO_SCALE_IDX si no tiene)
    uint64_t xxh3_64;                   // Checksum rápido XXH3-64 para validación al cargar
    uint8_t  reserved[8];
};

static_assert(sizeof(TensorEntry) == 128, "TensorEntry must be 128 bytes");
static_assert(alignof(TensorEntry) == 8, "TensorEntry must be 8-byte aligned");
static_assert(std::is_standard_layout_v<TensorEntry> && std::is_trivially_copyable_v<TensorEntry>);
static_assert(offsetof(TensorEntry, data_offset) == 64);
static_assert(offsetof(TensorEntry, shape) == 80);
static_assert(offsetof(TensorEntry, ndim) == 96);
static_assert(offsetof(TensorEntry, dtype) == 98);
static_assert(offsetof(TensorEntry, group_size) == 100);
static_assert(offsetof(TensorEntry, scale_tensor_idx) == 104);
static_assert(offsetof(TensorEntry, xxh3_64) == 112);
static_assert(offsetof(TensorEntry, reserved) == 120);

// Inicio de Sección 2 (32 bytes fijos)
// Seguido inmediatamente en Sección 2 por:
//   uint8_t sign_bitmask[(hidden_size + 7) / 8]; // bit=1 -> +1.0f, bit=0 -> -1.0f
//   float   h_outer_matrix[outer_n * outer_n];   // p.ej. 20*20=400 floats (H20 Paley) o 0 si hidden_size es pot. de 2
//   float   gamma_final[hidden_size];            // (1 + norm.weight) para el puente CODI
struct HadamardCodiMeta {
    uint32_t hidden_size;               // 2560 (o D del modelo)
    uint32_t had_down_block;            // 512
    uint32_t had_o_block;               // 256
    uint32_t had_out_block;             // 128
    uint32_t codi_k;                    // 4 (0 si modelo sin CODI)
    uint32_t sign_seed;                 // 20260924 (semilla determinista)
    float    rms_norm_eps;              // 1e-6f
    uint32_t h_outer_dim;               // 20 para D=2560 (H20 ⊗ H128), o 0 si D es potencia de 2
};

static_assert(sizeof(HadamardCodiMeta) == 32, "HadamardCodiMeta must be 32 bytes");
static_assert(alignof(HadamardCodiMeta) == 4, "HadamardCodiMeta must be 4-byte aligned");
static_assert(std::is_standard_layout_v<HadamardCodiMeta> && std::is_trivially_copyable_v<HadamardCodiMeta>);
static_assert(offsetof(HadamardCodiMeta, codi_k) == 16);
static_assert(offsetof(HadamardCodiMeta, rms_norm_eps) == 24);
static_assert(offsetof(HadamardCodiMeta, h_outer_dim) == 28);

// Nodos y aristas del autómata determinista en Sección 6 (tool_trie.bin)
struct TrieNodeCSR {
    uint32_t first_edge_idx;            // Inicio en array edges[]
    uint16_t num_edges;                 // Si num_edges == 1 en cadena, habilita ráfaga lineal de hasta M=8
    uint16_t chain_len;                 // Largo pre-calculado del camino unívoco desde este nodo (0..8)
};

static_assert(sizeof(TrieNodeCSR) == 8, "TrieNodeCSR must be 8 bytes");
static_assert(alignof(TrieNodeCSR) == 4);
static_assert(std::is_standard_layout_v<TrieNodeCSR> && std::is_trivially_copyable_v<TrieNodeCSR>);

struct TrieEdgeCSR {
    uint32_t token_orig_id;             // ID en vocabulario Qwen3.5 (248320)
    uint32_t target_node_idx;
};

static_assert(sizeof(TrieEdgeCSR) == 8, "TrieEdgeCSR must be 8 bytes");
static_assert(alignof(TrieEdgeCSR) == 4);
static_assert(std::is_standard_layout_v<TrieEdgeCSR> && std::is_trivially_copyable_v<TrieEdgeCSR>);

} // namespace codi::fmt
