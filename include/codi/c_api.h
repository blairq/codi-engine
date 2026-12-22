// include/codi/c_api.h — ABI C estable para FFI (Python ctypes, Rust, Qt, etc.)
#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct codi_engine_handle codi_engine_t;

typedef struct codi_model_info {
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_layers;
    uint32_t active_vocab_size;
    uint32_t full_vocab_size;
    uint32_t codi_k;
    uint32_t has_prefix_snapshot;
    uint32_t prefix_num_tokens;
    uint64_t mmap_bytes;
    uint64_t vram_weights_bytes;
    uint64_t vram_state_bytes;
} codi_model_info_t;

codi_engine_t* codi_engine_open(const char* model_path, int32_t device_index, char* err_buf, size_t err_cap);
void           codi_engine_close(codi_engine_t* eng);

int  codi_engine_get_info(codi_engine_t* eng, codi_model_info_t* out_info);
int  codi_engine_reset_session(codi_engine_t* eng, int restore_prefix_snapshot);
int  codi_engine_prefill(codi_engine_t* eng, const uint32_t* token_ids, size_t num_tokens);
int  codi_engine_step_codi(codi_engine_t* eng, uint32_t num_steps);
int  codi_engine_decode_greedy(codi_engine_t* eng, uint32_t* out_token_id);

// Evalúa prompt_ids (+ K pasos CODI si run_codi != 0) y copia V_act logits en out_logits.
// Retorna la cantidad de logits escritos (V_act), o 0 en caso de error.
size_t codi_engine_eval_logits(codi_engine_t* eng,
                               const uint32_t* prompt_ids,
                               size_t num_tokens,
                               int run_codi,
                               int use_prefix_snapshot,
                               float* out_logits,
                               size_t max_logits);

// Ejecuta K pasos CODI + lm_head + argmax en un CUDA Graph persistente (0 syncs CPU durante el grafo).
int codi_engine_run_codi_and_sample_graph(codi_engine_t* eng, uint32_t num_steps, uint32_t* out_token_id);

// Ejecuta 1 paso de decode (embed -> capas -> lm_head -> argmax) en CUDA Graph persistente.
int codi_engine_decode_step_graph(codi_engine_t* eng, uint32_t in_token_id, uint32_t* out_next_token_id);

// Copia los últimos logits calculados en VRAM [V_act] hacia host.
size_t codi_engine_copy_last_logits(codi_engine_t* eng, float* out_logits, size_t max_logits);

void codi_engine_hibernate(codi_engine_t* eng);
int  codi_engine_wake(codi_engine_t* eng, char* err_buf, size_t err_cap);
int  codi_engine_is_hibernated(codi_engine_t* eng);

typedef struct codi_profile_breakdown {
    double gemv_w4_ms;
    double gemv_w8_lm_ms;
    double gemv_fp16_ms;
    double gdn_ms;
    double qsa_ms;
    double mlp_act_ms;
    double rmsnorm_ms;
    double codi_bridge_ms;
    double total_ms;
} codi_profile_breakdown_t;

int codi_engine_profile_step(codi_engine_t* eng, codi_profile_breakdown_t* out_prof);

// Verificación especulativa exacta (100% lossless greedy) de M tokens borrador [t_0, t_1, ..., t_{M-1}]:
// - Corre un solo forward batcheado sobre los M tokens (t_0 es el último token ya confirmado).
// - Calcula argmax next_tok[i] para cada i in 0..M-1.
// - Acepta t_1..t_k mientras t_i == next_tok[i-1], más el token bonus/corrección next_tok[k].
// - Hace rollback exacto de GDN (conv_state + S) y QSA (cur_pos) al estado tras el último aceptado.
// - Escribe 1..M tokens nuevos en out_tokens (de tamaño >= n_draft) y devuelve la cantidad en *out_n_accepted.
int codi_engine_verify_tokens(codi_engine_t* eng,
                              const uint32_t* draft_tokens,
                              size_t n_draft,
                              uint32_t* out_tokens,
                              size_t* out_n_accepted);

// -----------------------------------------------------------------------------
// Concurrencia Nivel 2 — Multi-Slot & Continuous Batching (compartiendo pesos)
// -----------------------------------------------------------------------------
// Reserva max_slots (>= 1) estados independientes (24x GDN + 8x KV INT8) compartiendo
// los mismos pesos en VRAM/RAM y el mismo snapshot de prefijo.
int codi_engine_set_max_slots(codi_engine_t* eng, uint32_t max_slots);
uint32_t codi_engine_get_max_slots(codi_engine_t* eng);

// Resetea un slot específico (0..max_slots-1), restaurando opcionalmente el snapshot de prefijo.
int codi_engine_reset_slot(codi_engine_t* eng, uint32_t slot_id, int restore_prefix_snapshot);

// Prefill en un slot específico.
int codi_engine_prefill_slot(codi_engine_t* eng,
                             uint32_t slot_id,
                             const uint32_t* token_ids,
                             size_t num_tokens);

// Ejecuta K pasos CODI + lm_head + argmax en batch sobre batch_size slots simultáneos,
// leyendo los pesos del modelo una sola vez por capa para todo el batch.
int codi_engine_run_codi_batch(codi_engine_t* eng,
                               const uint32_t* slot_ids,
                               size_t batch_size,
                               uint32_t num_steps,
                               uint32_t* out_first_tokens);

// Ejecuta 1 paso de decode greedy en batch sobre batch_size slots simultáneos
// (in_tokens[b] entra al slot slot_ids[b], escribe el siguiente token en out_next_tokens[b]),
// leyendo los pesos una sola vez por capa para todo el batch.
int codi_engine_decode_batch(codi_engine_t* eng,
                             const uint32_t* slot_ids,
                             const uint32_t* in_tokens,
                             size_t batch_size,
                             uint32_t* out_next_tokens);

// -----------------------------------------------------------------------------
// MTP Recursivo Opcional para Prosa (.bacodi.mtp)
// -----------------------------------------------------------------------------
// Carga un archivo auxiliar .bacodi.mtp (formato CODIMTP1, ~65 MB FP16) compartiendo
// embed_tokens y lm_head del modelo base. Activado solo cuando el primer token no es <tool_call>.
int codi_engine_load_mtp(codi_engine_t* eng, const char* mtp_path, char* err_buf, size_t err_cap);
int codi_engine_has_mtp(codi_engine_t* eng);

// Genera n_draft (1..8) tokens borrador recursivos a partir del último hidden state del slot 0
// y el token recién confirmado cur_token_id, sin modificar el estado GDN/KV del modelo base.
int codi_engine_mtp_draft(codi_engine_t* eng,
                          uint32_t cur_token_id,
                          uint32_t n_draft,
                          uint32_t* out_draft_tokens);

#ifdef __cplusplus
}
#endif
