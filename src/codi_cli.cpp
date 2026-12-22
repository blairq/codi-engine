// src/codi_cli.cpp — CLI de inspección y benchmark de codi-engine sobre .bacodi
#include "codi/c_api.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <vector>

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    int device = 0;
    int bench_decode = 0;
    int bench_codi = 0;
    bool do_profile = false;

    for (int i = 1; i < argc; ++i) {
        if ((std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) {
            device = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--bench-decode") == 0 && i + 1 < argc) {
            bench_decode = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--bench-codi") == 0 && i + 1 < argc) {
            bench_codi = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--profile") == 0) {
            do_profile = true;
        }
    }

    if (!model_path) {
        std::cerr << "Uso: codi-cli -m <modelo.bacodi> [--device 0] [--bench-decode N] [--bench-codi N]\n";
        return 1;
    }

    char err[512]{};
    auto t0 = std::chrono::steady_clock::now();
    codi_engine_t* eng = codi_engine_open(model_path, device, err, sizeof(err));
    auto t1 = std::chrono::steady_clock::now();
    if (!eng) {
        std::cerr << "Error abriendo modelo: " << err << "\n";
        return 2;
    }

    codi_model_info_t info{};
    codi_engine_get_info(eng, &info);
    double open_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::printf(
        "{\"open_ms\":%.2f,\"hidden_size\":%u,\"intermediate_size\":%u,\"num_layers\":%u,"
        "\"active_vocab_size\":%u,\"codi_k\":%u,\"vram_weights_mb\":%.2f,\"vram_state_mb\":%.2f",
        open_ms, info.hidden_size, info.intermediate_size, info.num_layers,
        info.active_vocab_size, info.codi_k,
        info.vram_weights_bytes / (1024.0 * 1024.0),
        info.vram_state_bytes / (1024.0 * 1024.0));

    if (bench_codi > 0) {
        uint32_t prompt[4] = {1, 2, 3, 4};
        uint32_t tok = 0;
        // Warmup
        codi_engine_reset_session(eng, info.has_prefix_snapshot ? 1 : 0);
        codi_engine_prefill(eng, prompt, 4);
        codi_engine_run_codi_and_sample_graph(eng, info.codi_k, &tok);

        auto c0 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_codi; ++i) {
            codi_engine_reset_session(eng, info.has_prefix_snapshot ? 1 : 0);
            codi_engine_run_codi_and_sample_graph(eng, info.codi_k, &tok);
        }
        auto c1 = std::chrono::steady_clock::now();
        double codi_ms = std::chrono::duration<double, std::milli>(c1 - c0).count() / bench_codi;
        std::printf(",\"codi_k_ms\":%.3f", codi_ms);
    }

    if (bench_decode > 0) {
        uint32_t tok = 1;
        codi_engine_reset_session(eng, info.has_prefix_snapshot ? 1 : 0);
        // Warmup
        for (int i = 0; i < 4; ++i) codi_engine_decode_step_graph(eng, tok, &tok);

        auto d0 = std::chrono::steady_clock::now();
        for (int i = 0; i < bench_decode; ++i) {
            codi_engine_decode_step_graph(eng, tok, &tok);
        }
        auto d1 = std::chrono::steady_clock::now();
        double total_s = std::chrono::duration<double>(d1 - d0).count();
        double tok_s = bench_decode / total_s;
        std::printf(",\"decode_tok_per_s\":%.2f,\"decode_ms_per_tok\":%.3f", tok_s, (total_s * 1000.0) / bench_decode);
    }

    if (do_profile) {
        codi_profile_breakdown_t pr{};
        codi_engine_profile_step(eng, &pr);
        std::printf(
            ",\"profile\":{\"gemv_w4_ms\":%.3f,\"gemv_w8_lm_ms\":%.3f,\"gemv_fp16_ms\":%.3f,"
            "\"gdn_ms\":%.3f,\"qsa_ms\":%.3f,\"mlp_act_ms\":%.3f,\"rmsnorm_ms\":%.3f,"
            "\"codi_bridge_ms\":%.3f,\"sum_ms\":%.3f}",
            pr.gemv_w4_ms, pr.gemv_w8_lm_ms, pr.gemv_fp16_ms,
            pr.gdn_ms, pr.qsa_ms, pr.mlp_act_ms, pr.rmsnorm_ms, pr.codi_bridge_ms, pr.total_ms);
    }

    std::printf("}\n");
    codi_engine_close(eng);
    return 0;
}
