// src/codi_c_api.cpp — Implementación de include/codi/c_api.h
#include "codi/c_api.h"
#include "codi/engine.hpp"

#include <cstring>
#include <memory>
#include <string>

namespace codi {
struct CapiBridge {
    static bool run_codi_graph(Engine& e, uint32_t k, uint32_t* out_tok);
    static bool decode_step_graph(Engine& e, uint32_t in_tok, uint32_t* out_tok);
    static size_t copy_last_logits(Engine& e, float* out, size_t max_n);
    static bool get_last_logit_entropy(Engine& e, float* out_entropy, float* out_logit_max, int* out_has_nan_inf);
    static void fill_info(Engine& e, codi_model_info_t* info);
    static size_t eval_logits(Engine& e, const uint32_t* ids, size_t n, int run_codi,
                              int use_prefix_snap, float* out, size_t max_n);
    static bool profile_step(Engine& e, codi_profile_breakdown_t* out_prof);
    static bool verify_tokens(Engine& e, const uint32_t* draft, size_t n_draft,
                              uint32_t* out_tokens, size_t* out_n_accepted);
    static bool set_max_slots(Engine& e, uint32_t max_slots);
    static uint32_t get_max_slots(Engine& e);
    static bool set_max_context(Engine& e, uint32_t max_context);
    static uint32_t get_max_context(Engine& e);
    static bool get_vram_info(Engine& e, uint64_t* out_free_bytes, uint64_t* out_total_bytes);
    static bool save_slot_state(Engine& e, uint32_t slot_id, uint64_t* out_state_id);
    static bool restore_slot_state(Engine& e, uint32_t slot_id, uint64_t state_id);
    static bool drop_slot_state(Engine& e, uint64_t state_id);
    static void clear_slot_states(Engine& e);
    static bool reset_slot(Engine& e, uint32_t slot_id, int restore_prefix_snapshot);
    static bool prefill_slot(Engine& e, uint32_t slot_id, const uint32_t* token_ids, size_t num_tokens);
    static bool run_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size,
                               uint32_t num_steps, uint32_t* out_first_tokens);
    static bool decode_batch(Engine& e, const uint32_t* slot_ids, const uint32_t* in_tokens,
                             size_t batch_size, uint32_t* out_next_tokens);
    static bool load_mtp(Engine& e, const char* mtp_path, std::string* err_out);
    static bool has_mtp(Engine& e);
    static bool mtp_draft(Engine& e, uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens);
    static bool load_toolpack(Engine& e, const char* path, uint32_t* out_pack_id, std::string* err_out);
    static bool unload_toolpack(Engine& e, uint32_t pack_id);
    static bool list_toolpacks(Engine& e, codi_toolpack_info_t* out_infos, size_t max_infos, size_t* out_count);
    static bool step_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps);
    static bool route_slot(Engine& e, uint32_t slot_id, uint32_t* out_pack_ids, float* out_weights,
                           size_t max_k, size_t* out_n_selected);
    static bool get_slot_route_confidence(Engine& e, uint32_t slot_id, float* out_top_confidence,
                                          float* out_prose_score);
    static bool set_slot_toolpacks(Engine& e, uint32_t slot_id, const uint32_t* pack_ids,
                                   const float* weights, size_t n_packs);
    static bool set_router_config(Engine& e, const codi_router_config_t* cfg);
    static bool get_router_config(Engine& e, codi_router_config_t* out_cfg);
    static size_t get_toolpack_trie_json(Engine& e, uint32_t pack_id, char* out_buf, size_t buf_cap);
    static bool load_router(Engine& e, const char* path, std::string* err_out);
    static size_t copy_slot_x_res(Engine& e, uint32_t slot_id, float* out_buf, size_t max_n);
    static size_t copy_slot_x_res_layer(Engine& e, uint32_t slot_id, uint32_t layer_idx, float* out_buf, size_t max_n);
    static bool step_codi_mid_route(Engine& e, uint32_t slot_id, uint32_t num_steps,
                                    uint32_t* out_pack_ids, float* out_weights, size_t max_k, size_t* out_n_selected);
};
} // namespace codi

struct codi_engine_handle {
    std::unique_ptr<codi::Engine> engine;
};

static void copy_err(const std::string& msg, char* buf, size_t cap) {
    if (!buf || cap == 0) return;
    size_t n = msg.size() < (cap - 1) ? msg.size() : (cap - 1);
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

extern "C" {

codi_engine_t* codi_engine_open(const char* model_path, int32_t device_index, char* err_buf, size_t err_cap) {
    if (!model_path) {
        copy_err("model_path is null", err_buf, err_cap);
        return nullptr;
    }
    codi::EngineConfig cfg;
    cfg.model_path = model_path;
    cfg.device_index = device_index;
    std::string err;
    auto eng = codi::Engine::open(cfg, &err);
    if (!eng) {
        copy_err(err, err_buf, err_cap);
        return nullptr;
    }
    auto* h = new codi_engine_handle{std::move(eng)};
    return h;
}

void codi_engine_close(codi_engine_t* eng) {
    delete eng;
}

int codi_engine_get_info(codi_engine_t* eng, codi_model_info_t* out_info) {
    if (!eng || !out_info) return -1;
    codi::CapiBridge::fill_info(*eng->engine, out_info);
    return 0;
}

int codi_engine_reset_session(codi_engine_t* eng, int restore_prefix_snapshot) {
    if (!eng) return -1;
    return eng->engine->reset_session(restore_prefix_snapshot != 0) ? 0 : -1;
}

int codi_engine_prefill(codi_engine_t* eng, const uint32_t* token_ids, size_t num_tokens) {
    if (!eng) return -1;
    return eng->engine->prefill(std::span<const uint32_t>(token_ids, num_tokens)) ? 0 : -1;
}

int codi_engine_step_codi(codi_engine_t* eng, uint32_t num_steps) {
    if (!eng) return -1;
    return eng->engine->step_codi(num_steps) ? 0 : -1;
}

int codi_engine_decode_greedy(codi_engine_t* eng, uint32_t* out_token_id) {
    if (!eng || !out_token_id) return -1;
    codi::SamplingParams sp{};
    *out_token_id = eng->engine->decode(sp);
    return 0;
}

size_t codi_engine_eval_logits(codi_engine_t* eng,
                               const uint32_t* prompt_ids,
                               size_t num_tokens,
                               int run_codi,
                               int use_prefix_snapshot,
                               float* out_logits,
                               size_t max_logits) {
    if (!eng || !out_logits) return 0;
    return codi::CapiBridge::eval_logits(*eng->engine, prompt_ids, num_tokens, run_codi, use_prefix_snapshot, out_logits, max_logits);
}

int codi_engine_run_codi_and_sample_graph(codi_engine_t* eng, uint32_t num_steps, uint32_t* out_token_id) {
    if (!eng) return -1;
    return codi::CapiBridge::run_codi_graph(*eng->engine, num_steps, out_token_id) ? 0 : -1;
}

int codi_engine_decode_step_graph(codi_engine_t* eng, uint32_t in_token_id, uint32_t* out_next_token_id) {
    if (!eng) return -1;
    return codi::CapiBridge::decode_step_graph(*eng->engine, in_token_id, out_next_token_id) ? 0 : -1;
}

size_t codi_engine_copy_last_logits(codi_engine_t* eng, float* out_logits, size_t max_logits) {
    if (!eng || !out_logits) return 0;
    return codi::CapiBridge::copy_last_logits(*eng->engine, out_logits, max_logits);
}

int codi_engine_get_last_logit_entropy(codi_engine_t* eng,
                                       float* out_entropy,
                                       float* out_logit_max,
                                       int* out_has_nan_inf) {
    if (!eng) return -1;
    return codi::CapiBridge::get_last_logit_entropy(*eng->engine, out_entropy, out_logit_max, out_has_nan_inf) ? 0 : -1;
}

void codi_engine_hibernate(codi_engine_t* eng) {
    if (eng) eng->engine->hibernate();
}

int codi_engine_wake(codi_engine_t* eng, char* err_buf, size_t err_cap) {
    if (!eng) return -1;
    std::string err;
    if (!eng->engine->wake(&err)) {
        copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_is_hibernated(codi_engine_t* eng) {
    return (eng && eng->engine->is_hibernated()) ? 1 : 0;
}

int codi_engine_profile_step(codi_engine_t* eng, codi_profile_breakdown_t* out_prof) {
    if (!eng || !out_prof) return -1;
    return codi::CapiBridge::profile_step(*eng->engine, out_prof) ? 0 : -1;
}

int codi_engine_verify_tokens(codi_engine_t* eng,
                              const uint32_t* draft_tokens,
                              size_t n_draft,
                              uint32_t* out_tokens,
                              size_t* out_n_accepted) {
    if (!eng || !draft_tokens || !out_tokens || !out_n_accepted) return -1;
    return codi::CapiBridge::verify_tokens(*eng->engine, draft_tokens, n_draft, out_tokens, out_n_accepted) ? 0 : -1;
}

int codi_engine_set_max_slots(codi_engine_t* eng, uint32_t max_slots) {
    if (!eng) return -1;
    return codi::CapiBridge::set_max_slots(*eng->engine, max_slots) ? 0 : -1;
}

uint32_t codi_engine_get_max_slots(codi_engine_t* eng) {
    if (!eng) return 0;
    return codi::CapiBridge::get_max_slots(*eng->engine);
}

int codi_engine_set_max_context(codi_engine_t* eng, uint32_t max_context) {
    if (!eng) return -1;
    return codi::CapiBridge::set_max_context(*eng->engine, max_context) ? 0 : -1;
}

uint32_t codi_engine_get_max_context(codi_engine_t* eng) {
    if (!eng) return 0;
    return codi::CapiBridge::get_max_context(*eng->engine);
}

int codi_engine_get_vram_info(codi_engine_t* eng, uint64_t* out_free_bytes, uint64_t* out_total_bytes) {
    if (!eng) return -1;
    return codi::CapiBridge::get_vram_info(*eng->engine, out_free_bytes, out_total_bytes) ? 0 : -1;
}

int codi_engine_save_slot_state(codi_engine_t* eng, uint32_t slot_id, uint64_t* out_state_id) {
    if (!eng || !out_state_id) return -1;
    return codi::CapiBridge::save_slot_state(*eng->engine, slot_id, out_state_id) ? 0 : -1;
}

int codi_engine_restore_slot_state(codi_engine_t* eng, uint32_t slot_id, uint64_t state_id) {
    if (!eng || state_id == 0) return -1;
    return codi::CapiBridge::restore_slot_state(*eng->engine, slot_id, state_id) ? 0 : -1;
}

int codi_engine_drop_slot_state(codi_engine_t* eng, uint64_t state_id) {
    if (!eng || state_id == 0) return -1;
    return codi::CapiBridge::drop_slot_state(*eng->engine, state_id) ? 0 : -1;
}

void codi_engine_clear_slot_states(codi_engine_t* eng) {
    if (eng) codi::CapiBridge::clear_slot_states(*eng->engine);
}

int codi_engine_reset_slot(codi_engine_t* eng, uint32_t slot_id, int restore_prefix_snapshot) {
    if (!eng) return -1;
    return codi::CapiBridge::reset_slot(*eng->engine, slot_id, restore_prefix_snapshot) ? 0 : -1;
}

int codi_engine_prefill_slot(codi_engine_t* eng,
                             uint32_t slot_id,
                             const uint32_t* token_ids,
                             size_t num_tokens) {
    if (!eng) return -1;
    return codi::CapiBridge::prefill_slot(*eng->engine, slot_id, token_ids, num_tokens) ? 0 : -1;
}

int codi_engine_run_codi_batch(codi_engine_t* eng,
                               const uint32_t* slot_ids,
                               size_t batch_size,
                               uint32_t num_steps,
                               uint32_t* out_first_tokens) {
    if (!eng || !slot_ids || !out_first_tokens || batch_size == 0) return -1;
    return codi::CapiBridge::run_codi_batch(*eng->engine, slot_ids, batch_size, num_steps, out_first_tokens) ? 0 : -1;
}

int codi_engine_decode_batch(codi_engine_t* eng,
                             const uint32_t* slot_ids,
                             const uint32_t* in_tokens,
                             size_t batch_size,
                             uint32_t* out_next_tokens) {
    if (!eng || !slot_ids || !in_tokens || !out_next_tokens || batch_size == 0) return -1;
    return codi::CapiBridge::decode_batch(*eng->engine, slot_ids, in_tokens, batch_size, out_next_tokens) ? 0 : -1;
}

int codi_engine_load_mtp(codi_engine_t* eng, const char* mtp_path, char* err_buf, size_t err_cap) {
    if (!eng || !mtp_path) {
        copy_err("eng or mtp_path is null", err_buf, err_cap);
        return -1;
    }
    std::string err;
    if (!codi::CapiBridge::load_mtp(*eng->engine, mtp_path, &err)) {
        copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_has_mtp(codi_engine_t* eng) {
    if (!eng) return 0;
    return codi::CapiBridge::has_mtp(*eng->engine) ? 1 : 0;
}

int codi_engine_mtp_draft(codi_engine_t* eng,
                          uint32_t cur_token_id,
                          uint32_t n_draft,
                          uint32_t* out_draft_tokens) {
    if (!eng || !out_draft_tokens || n_draft == 0 || n_draft > 8) return -1;
    return codi::CapiBridge::mtp_draft(*eng->engine, cur_token_id, n_draft, out_draft_tokens) ? 0 : -1;
}

int codi_engine_load_toolpack(codi_engine_t* eng,
                              const char* path,
                              uint32_t* out_pack_id,
                              char* err_buf,
                              size_t err_cap) {
    if (!eng || !path) {
        copy_err("eng or path is null", err_buf, err_cap);
        return -1;
    }
    std::string err;
    if (!codi::CapiBridge::load_toolpack(*eng->engine, path, out_pack_id, &err)) {
        copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_unload_toolpack(codi_engine_t* eng, uint32_t pack_id) {
    if (!eng || pack_id == 0) return -1;
    return codi::CapiBridge::unload_toolpack(*eng->engine, pack_id) ? 0 : -1;
}

int codi_engine_list_toolpacks(codi_engine_t* eng,
                               codi_toolpack_info_t* out_infos,
                               size_t max_infos,
                               size_t* out_count) {
    if (!eng || !out_count) return -1;
    return codi::CapiBridge::list_toolpacks(*eng->engine, out_infos, max_infos, out_count) ? 0 : -1;
}

int codi_engine_step_codi_batch(codi_engine_t* eng,
                                const uint32_t* slot_ids,
                                size_t batch_size,
                                uint32_t num_steps) {
    if (!eng || !slot_ids || batch_size == 0) return -1;
    return codi::CapiBridge::step_codi_batch(*eng->engine, slot_ids, batch_size, num_steps) ? 0 : -1;
}

int codi_engine_route_slot(codi_engine_t* eng,
                           uint32_t slot_id,
                           uint32_t* out_pack_ids,
                           float* out_weights,
                           size_t max_k,
                           size_t* out_n_selected) {
    if (!eng || !out_n_selected) return -1;
    if (max_k > 0 && (!out_pack_ids || !out_weights)) return -1;
    return codi::CapiBridge::route_slot(*eng->engine, slot_id, out_pack_ids, out_weights, max_k, out_n_selected) ? 0 : -1;
}

int codi_engine_get_slot_route_confidence(codi_engine_t* eng,
                                          uint32_t slot_id,
                                          float* out_top_confidence,
                                          float* out_prose_score) {
    if (!eng) return -1;
    return codi::CapiBridge::get_slot_route_confidence(*eng->engine, slot_id, out_top_confidence, out_prose_score) ? 0 : -1;
}

int codi_engine_set_slot_toolpacks(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   const uint32_t* pack_ids,
                                   const float* weights,
                                   size_t n_packs) {
    if (!eng || n_packs > CODI_MAX_ACTIVE_PACKS_PER_SLOT) return -1;
    if (n_packs > 0 && (!pack_ids || !weights)) return -1;
    return codi::CapiBridge::set_slot_toolpacks(*eng->engine, slot_id, pack_ids, weights, n_packs) ? 0 : -1;
}

int codi_engine_set_router_config(codi_engine_t* eng, const codi_router_config_t* cfg) {
    if (!eng || !cfg) return -1;
    return codi::CapiBridge::set_router_config(*eng->engine, cfg) ? 0 : -1;
}

int codi_engine_get_router_config(codi_engine_t* eng, codi_router_config_t* out_cfg) {
    if (!eng || !out_cfg) return -1;
    return codi::CapiBridge::get_router_config(*eng->engine, out_cfg) ? 0 : -1;
}

size_t codi_engine_get_toolpack_trie_json(codi_engine_t* eng,
                                          uint32_t pack_id,
                                          char* out_buf,
                                          size_t buf_cap) {
    if (!eng || pack_id == 0) return 0;
    return codi::CapiBridge::get_toolpack_trie_json(*eng->engine, pack_id, out_buf, buf_cap);
}

int codi_engine_load_router(codi_engine_t* eng,
                            const char* router_path,
                            char* err_buf,
                            size_t err_cap) {
    if (!eng) {
        copy_err("eng is null", err_buf, err_cap);
        return -1;
    }
    std::string err;
    if (!codi::CapiBridge::load_router(*eng->engine, router_path, &err)) {
        copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

size_t codi_engine_copy_slot_x_res(codi_engine_t* eng,
                                   uint32_t slot_id,
                                   float* out_buf,
                                   size_t max_n) {
    if (!eng || !out_buf || max_n == 0) return 0;
    return codi::CapiBridge::copy_slot_x_res(*eng->engine, slot_id, out_buf, max_n);
}

size_t codi_engine_copy_slot_x_res_layer(codi_engine_t* eng,
                                         uint32_t slot_id,
                                         uint32_t layer_idx,
                                         float* out_buf,
                                         size_t max_n) {
    if (!eng || !out_buf || max_n == 0) return 0;
    return codi::CapiBridge::copy_slot_x_res_layer(*eng->engine, slot_id, layer_idx, out_buf, max_n);
}

int codi_engine_step_codi_mid_route(codi_engine_t* eng,
                                    uint32_t slot_id,
                                    uint32_t num_steps,
                                    uint32_t* out_pack_ids,
                                    float* out_weights,
                                    size_t max_k,
                                    size_t* out_n_selected) {
    if (!eng || !out_n_selected) return -1;
    return codi::CapiBridge::step_codi_mid_route(*eng->engine, slot_id, num_steps,
                                                 out_pack_ids, out_weights, max_k, out_n_selected) ? 0 : -1;
}

} // extern "C"
