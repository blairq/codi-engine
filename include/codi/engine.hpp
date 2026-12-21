// include/codi/engine.hpp — API pública C++20 de codi-engine
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace codi {

enum class BackendKind {
    Auto,
    CudaPtx,
    MetalFp16,
    VulkanFp16,
    CpuAvx512,
};

struct EngineConfig {
    std::string model_path;              // Ruta al .bacodi / .codi (mapeado zero-copy vía mmap)
    std::string mmproj_path;             // Opcional: proyector visual externo si no viene embebido
    BackendKind backend          = BackendKind::Auto;
    uint32_t    max_context      = 32768;
    int32_t     codi_steps       = -1;   // -1 = usar codi_k del manifiesto (4); 0 = forzar sin CODI
    bool        enable_trie_spec = true; // Activa especulación determinista M<=8 cuando hay tool_trie
    int32_t     device_index     = 0;    // Índice de dispositivo GPU (p.ej. 0 o 1)
};

struct SamplingParams {
    float    temperature = 0.0f;         // 0.0f = greedy determinista exacto
    float    top_p       = 1.0f;
    uint32_t max_tokens  = 512;
    uint64_t seed        = 42;
    bool     use_codi    = true;         // true ejecuta K=4 pasos latentes antes del primer token visible
};

struct TurnStats {
    bool     prefix_cache_hit  = false;
    uint32_t prefix_tokens     = 0;
    uint32_t prompt_new_tokens = 0;
    uint32_t codi_steps_run    = 0;
    uint32_t generated_tokens  = 0;
    uint32_t trie_accepted     = 0;      // Tokens ahorrados por verificación especulativa en ráfaga
    double   ttft_ms           = 0.0;    // Incluye restauración snapshot + prefill + K=4 pasos CODI
    double   decode_tok_per_s  = 0.0;
};

struct EngineMetrics {
    uint64_t mmap_bytes        = 0;
    uint64_t vram_weights_bytes = 0;
    uint64_t vram_state_bytes  = 0;
    uint32_t active_vocab_size = 0;
    uint32_t full_vocab_size   = 0;
    uint32_t num_layers        = 0;
    uint32_t codi_k            = 0;
    uint64_t total_turns       = 0;
    uint64_t total_tokens_out  = 0;
};

class Engine {
public:
    // Abre y valida el archivo .bacodi / .codi mediante mmap zero-copy
    static std::unique_ptr<Engine> open(const EngineConfig& cfg, std::string* err_out = nullptr);
    ~Engine();

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;
    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    BackendKind   active_backend() const noexcept;
    bool          has_vision() const noexcept;
    bool          is_processing() const noexcept; // Alimenta GET /slots para política térmica
    EngineMetrics metrics() const noexcept;

    // Gestión térmica: libera VRAM/buffers pesados manteniendo fd mmap frío para despertar en <100 ms
    void hibernate();
    bool wake(std::string* err_out = nullptr);
    bool is_hibernated() const noexcept;

    // Primitivas paso a paso de bajo nivel (reseteo al snapshot, prefill, bucle latente CODI, decode)
    bool     reset_session(bool restore_prefix_snapshot = true);
    bool     prefill(std::span<const uint32_t> token_ids);
    bool     step_codi(uint32_t num_steps);
    uint32_t decode(const SamplingParams& params);

    // Generación streaming thread-safe de alto nivel (batch=1)
    TurnStats generate(std::string_view formatted_prompt,
                       const SamplingParams& params,
                       const std::function<bool(std::string_view utf8_piece, uint32_t token_id)>& on_token);

    // Acceso de bajo nivel para tests de tools/release.py (paridad de logits contra codi_dev)
    std::vector<float> eval_logits_for_test(std::span<const uint32_t> prompt_ids, bool run_codi);

private:
    friend struct CapiBridge;
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit Engine(std::unique_ptr<Impl> impl);
};

} // namespace codi
