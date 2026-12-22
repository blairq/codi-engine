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

#ifdef __cplusplus
}
#endif
