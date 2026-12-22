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
    static void fill_info(Engine& e, codi_model_info_t* info);
    static size_t eval_logits(Engine& e, const uint32_t* ids, size_t n, int run_codi,
                              int use_prefix_snap, float* out, size_t max_n);
    static bool profile_step(Engine& e, codi_profile_breakdown_t* out_prof);
    static bool verify_tokens(Engine& e, const uint32_t* draft, size_t n_draft,
                              uint32_t* out_tokens, size_t* out_n_accepted);
    static bool set_max_slots(Engine& e, uint32_t max_slots);
    static uint32_t get_max_slots(Engine& e);
    static bool reset_slot(Engine& e, uint32_t slot_id, int restore_prefix_snapshot);
    static bool prefill_slot(Engine& e, uint32_t slot_id, const uint32_t* token_ids, size_t num_tokens);
    static bool run_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size,
                               uint32_t num_steps, uint32_t* out_first_tokens);
    static bool decode_batch(Engine& e, const uint32_t* slot_ids, const uint32_t* in_tokens,
                             size_t batch_size, uint32_t* out_next_tokens);
    static bool load_mtp(Engine& e, const char* mtp_path, std::string* err_out);
    static bool has_mtp(Engine& e);
    static bool mtp_draft(Engine& e, uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens);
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

} // extern "C"
