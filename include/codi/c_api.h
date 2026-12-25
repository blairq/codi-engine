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

// Calcula entropía exacta de Shannon (en nats), máximo logit y detección NaN/Inf directamente en GPU (< 25 us).
int codi_engine_get_last_logit_entropy(codi_engine_t* eng,
                                       float* out_entropy,
                                       float* out_logit_max,
                                       int* out_has_nan_inf);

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

// Configura la capacidad máxima de contexto KV (512..32768) y re-asigna slots si ya están alocados.
int      codi_engine_set_max_context(codi_engine_t* eng, uint32_t max_context);
uint32_t codi_engine_get_max_context(codi_engine_t* eng);

// Consulta la memoria VRAM libre y total del dispositivo GPU activo (via cudaMemGetInfo).
int codi_engine_get_vram_info(codi_engine_t* eng, uint64_t* out_free_bytes, uint64_t* out_total_bytes);

// Session Prefix Snapshot Cache (Host RAM LRU, 0 VRAM extra):
// Guarda (cur_pos, prefix_len, x_res, 24x GDN, 8x KV[0..wpos)) de slot_id y retorna state_id > 0.
int  codi_engine_save_slot_state(codi_engine_t* eng, uint32_t slot_id, uint64_t* out_state_id);
// Restaura un snapshot guardado en slot_id (sin afectar toolpacks cargados; limpia slot_lora).
int  codi_engine_restore_slot_state(codi_engine_t* eng, uint32_t slot_id, uint64_t state_id);
// Libera un snapshot específico o todos los snapshots de sesión.
int  codi_engine_drop_slot_state(codi_engine_t* eng, uint64_t state_id);
void codi_engine_clear_slot_states(codi_engine_t* eng);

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

// -----------------------------------------------------------------------------
// Tool Tree Jerárquico — Hot-Plug .toolpack (CODITP01) + Router post-CODI
// -----------------------------------------------------------------------------
#define CODI_MAX_LOADED_TOOLPACKS      64
#define CODI_MAX_ACTIVE_PACKS_PER_SLOT 4

typedef struct codi_toolpack_info {
    uint32_t pack_id;              // ID estable asignado al cargar (1..UINT32_MAX; 0 = inválido)
    uint32_t flags;                // Bitmask codi::tp::ToolpackFlags
    uint32_t lora_rank_max;
    uint32_t num_lora_entries;
    uint32_t router_mode;          // 0 = COSINE_PROTOTYPE, 1 = LINEAR_CALIBRATED
    uint32_t tree_depth;           // 1 = Nivel 1 (hijo de raíz), 2..4 = sub-rama
    float    threshold_tau;
    uint32_t reserved_pad;
    uint64_t file_bytes;
    uint64_t vram_bytes;           // VRAM en GPU o RSS/mmap en CPU
    char     branch_name[64];
    char     parent_branch[64];
    char     path[256];
} codi_toolpack_info_t;

typedef struct codi_router_config {
    float    prose_threshold;      // Defecto: 0.50 (lineal) / 0.35 (coseno puro)
    float    multi_branch_tau;     // Defecto: 0.45 (score mínimo para activar 2da rama)
    float    multi_branch_ratio;   // Defecto: 0.65 (exige q2 >= ratio * q1)
    float    merge_gain;           // Defecto: 1.00 (g1+g2=1.0; hasta 1.414 para norma L2)
    uint32_t max_active_packs;     // Defecto: 2 (1 = solo top-1, 2 = top-2 compuesto)
    uint32_t commit_steps;         // Defecto: 1 (pasos CODI con LoRA tras routing)
    uint32_t disable_prose;        // Defecto: 0 (1 = bloquea clase prose y fuerza rama de tool/derivación)
    uint32_t reserved[1];
} codi_router_config_t;

// Carga en caliente un archivo .toolpack (CODITP01). Retorna 0 en éxito, -1 en error.
int codi_engine_load_toolpack(codi_engine_t* eng,
                              const char* path,
                              uint32_t* out_pack_id,
                              char* err_buf,
                              size_t err_cap);

// Descarga un .toolpack por pack_id (y lo desvincula de cualquier slot). Retorna 0 en éxito, -1 si no existe.
int codi_engine_unload_toolpack(codi_engine_t* eng, uint32_t pack_id);

// Lista todos los .toolpack cargados actualmente. Si out_infos == NULL, solo escribe *out_count.
int codi_engine_list_toolpacks(codi_engine_t* eng,
                               codi_toolpack_info_t* out_infos,
                               size_t max_infos,
                               size_t* out_count);

// Ejecuta K pasos latentes CODI sobre batch_size slots SIN correr lm_head ni argmax,
// dejando z_{K-1} en ws.x_res[slot_id] listo para codi_engine_route_slot().
int codi_engine_step_codi_batch(codi_engine_t* eng,
                                const uint32_t* slot_ids,
                                size_t batch_size,
                                uint32_t num_steps);

// Evalúa el router jerárquico sobre ws.x_res[slot_id] (read-only, post-CODI z_{K-1}).
// Escribe 0..max_k packs seleccionados en out_pack_ids y pesos en out_weights, y la cantidad en *out_n_selected.
// *out_n_selected == 0 significa PROSA (0 LoRA). Retorna 0 en éxito, -1 en error.
int codi_engine_route_slot(codi_engine_t* eng,
                           uint32_t slot_id,
                           uint32_t* out_pack_ids,
                           float* out_weights,
                           size_t max_k,
                           size_t* out_n_selected);

// Devuelve la confianza del último route_slot() ejecutado en slot_id (para telemetría/Prometheus).
int codi_engine_get_slot_route_confidence(codi_engine_t* eng,
                                          uint32_t slot_id,
                                          float* out_top_confidence,
                                          float* out_prose_score);

// Asigna 0..CODI_MAX_ACTIVE_PACKS_PER_SLOT packs activos y sus pesos a un slot específico.
// Compatible con Concurrencia Nivel 2: cada slot puede tener distintos packs o 0 packs simultáneamente.
// Nota: codi_engine_reset_slot() siempre limpia el slot a n_packs = 0.
int codi_engine_set_slot_toolpacks(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   const uint32_t* pack_ids,
                                   const float* weights,
                                   size_t n_packs);

// Configura o consulta los umbrales del router en tiempo de ejecución.
int codi_engine_set_router_config(codi_engine_t* eng, const codi_router_config_t* cfg);
int codi_engine_get_router_config(codi_engine_t* eng, codi_router_config_t* out_cfg);

// Copia el Trie JSON embebido del pack_id en out_buf (si out_buf == NULL o buf_cap == 0, retorna el tamaño requerido).
size_t codi_engine_get_toolpack_trie_json(codi_engine_t* eng,
                                          uint32_t pack_id,
                                          char* out_buf,
                                          size_t buf_cap);

// Carga (o descarga si path == NULL o "") un router MLP sidecar opcional (formato CODIRT01).
// Cuando está cargado, codi_engine_route_slot() lo usa manteniendo compatibilidad hot-plug por branch_name.
int codi_engine_load_router(codi_engine_t* eng,
                            const char* router_path,
                            char* err_buf,
                            size_t err_cap);

// Copia el estado latente residual z_{K-1} (ws.x_res[slot_id], longitud D = hidden_size) en out_buf.
// Útil para diagnóstico CDNV direccional y calibración de routers directamente sobre el .bacodi cuantizado.
size_t codi_engine_copy_slot_x_res(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   float* out_buf,
                                   size_t max_n);

// Copia el estado latente residual tras la capa `layer_idx` (p. ej. 15 para ruteo a mitad de red).
size_t codi_engine_copy_slot_x_res_layer(codi_engine_t* eng,
                                         uint32_t slot_id,
                                         uint32_t layer_idx,
                                         float* out_buf,
                                         size_t max_n);

// Ejecuta K pasos CODI con ruteo fusionado a mitad de red (capa 15/16) cuando el router tiene route_layer > 0:
// en el último paso corre capas 0..route_layer sin LoRA, evalúa el router, activa el .toolpack y continúa
// capas (route_layer+1)..31 en el MISMO forward (-50% costo de commit).
int codi_engine_step_codi_mid_route(codi_engine_t* eng,
                                    uint32_t slot_id,
                                    uint32_t num_steps,
                                    uint32_t* out_pack_ids,
                                    float* out_weights,
                                    size_t max_k,
                                    size_t* out_n_selected);

#ifdef __cplusplus
}
#endif
