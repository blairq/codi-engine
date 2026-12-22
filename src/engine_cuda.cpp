// src/engine_cuda.cpp — Runtime C++20 CUDA (sm_86) con CUDA Graph Persistente y cero syncs en CODI K=4
#include "bacodi_mmap.hpp"
#include "codi/c_api.h"
#include "codi/engine.hpp"
#include "common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace codi {

namespace {

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            if (err_out) *err_out = std::string("CUDA error: ") + cudaGetErrorString(_e);         \
            return false;                                                                         \
        }                                                                                         \
    } while (0)

struct GpuTensor {
    void* data = nullptr;
    __half* scales = nullptr;
    float* bias = nullptr;
    fmt::Dtype dtype = fmt::Dtype::FP32;
    uint32_t out_f = 0;
    uint32_t in_f = 0;
    uint64_t bytes = 0;
};

struct GdnLayerGpu {
    GpuTensor w_qkvz;
    GpuTensor w_ab;
    GpuTensor w_out;
    float* conv_w = nullptr;
    float* conv_b = nullptr;
    float* A_log = nullptr;
    float* dt_bias = nullptr;
    float* norm_w = nullptr;

    // Estado de trabajo en VRAM (FP32)
    float* conv_state = nullptr;      // [conv_dim, K-1]
    float* recurrent_state = nullptr; // [Hv, Dk, Dv]
    // Backup pre-alojado para rollback O(1) en verify_tokens especulativo (sin re-correr GEMMs ni QSA!)
    float* bak_conv_state = nullptr;
    float* bak_recurrent_state = nullptr;
    float* bak_qkvz = nullptr;        // [kPrefillTile, qkvz_out]
    float* bak_ab = nullptr;          // [kPrefillTile, 2 * Hv]
    // Copia maestra de solo lectura del snapshot de prefijo (si existe)
    float* snap_conv_state = nullptr;
    float* snap_recurrent_state = nullptr;
    size_t conv_state_elems = 0;
    size_t recurrent_state_elems = 0;
    size_t conv_state_bytes = 0;
    size_t recurrent_state_bytes = 0;
};

struct AttnLayerGpu {
    GpuTensor w_qkvg;
    GpuTensor w_o;
    float* q_norm_w = nullptr;
    float* k_norm_w = nullptr;

    // KV-cache de trabajo [max_slots, max_ctx, Hkv, D] (INT8 o FP32) + escalas [max_slots, max_ctx, Hkv]
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __half* k_scales = nullptr;
    __half* v_scales = nullptr;
    size_t kv_slot_elems = 0;
    size_t kv_slot_bytes = 0;
    size_t scale_slot_elems = 0;
    size_t scale_slot_bytes = 0;

    // Copia maestra del snapshot de prefijo (primeros prefix_num_tokens)
    void* snap_k_cache = nullptr;
    void* snap_v_cache = nullptr;
    __half* snap_k_scales = nullptr;
    __half* snap_v_scales = nullptr;
    size_t snap_kv_bytes = 0;
    size_t snap_scale_bytes = 0;
};

struct MlpLayerGpu {
    GpuTensor w_gate_up;
    GpuTensor w_down;
};

struct LayerGpu {
    bool is_full_attn = false;
    float* in_norm_w = nullptr;
    float* post_norm_w = nullptr;
    GdnLayerGpu gdn;
    AttnLayerGpu attn;
    MlpLayerGpu mlp;
};

// Workspace pre-alojado en VRAM (100% FP32 en residual/activaciones + x_norm_h2 + buffers batcheados M<=kPrefillTile)
struct CodiGpuWorkspace {
    float* x_res = nullptr;           // [D]
    float* x_norm = nullptr;          // [D]
    __half2* x_norm_h2 = nullptr;     // [D/2] pre-convertido por k_rmsnorm_f32
    float* proj_buf = nullptr;        // [max(conv_dim+val_dim, qkvg_out, 2*inter)]
    float* ab_buf = nullptr;          // [2 * num_v_heads]
    float* conv_scratch = nullptr;    // [conv_dim]
    float* gdn_out = nullptr;         // [val_dim]
    float* q_work = nullptr;          // [Hq * head_dim]
    float* gate_buf = nullptr;        // [Hq * head_dim]
    float* attn_part_o = nullptr;     // [Hq * kQsaNumSplits * head_dim]
    float* attn_part_ml = nullptr;    // [Hq * kQsaNumSplits * 2]
    float* attn_out = nullptr;        // [Hq * head_dim]
    float* mlp_act = nullptr;         // [inter]
    float* logits = nullptr;          // [V_act]
    float* argmax_vals = nullptr;     // [64]
    uint32_t* argmax_idxs = nullptr;  // [64]
    int32_t* d_cur_pos = nullptr;     // [max_slots] en GPU (permite CUDA Graph persistente!)
    int32_t* d_slot_prefix_len = nullptr; // [max_slots] en GPU (0 o prefix_num_tokens para Prefix KV Zero-Copy!)
    uint32_t* d_in_token = nullptr;   // [1] en GPU
    uint32_t* d_out_token = nullptr;  // [1] en GPU

    // Buffers batcheados para Prefill (M <= kPrefillTile = 16, ~14 MB totales)
    float* x_res_b = nullptr;         // [M, D]
    float* x_norm_b = nullptr;        // [M, D]
    float* proj_buf_b = nullptr;      // [M, max_proj]
    float* ab_buf_b = nullptr;        // [M, 2 * Hv]
    float* conv_scratch_b = nullptr;  // [M, conv_dim]
    float* gdn_out_b = nullptr;       // [M, val_dim]
    float* q_work_b = nullptr;        // [M, q_dim]
    float* gate_buf_b = nullptr;      // [M, q_dim]
    float* attn_part_o_b = nullptr;   // [M, Hq * kQsaNumSplits * head_dim]
    float* attn_part_ml_b = nullptr;  // [M, Hq * kQsaNumSplits * 2]
    float* attn_out_b = nullptr;      // [M, q_dim]
    float* mlp_act_b = nullptr;       // [M, inter]
    float* logits_b = nullptr;        // [M, V_act] para verify_tokens
    uint32_t* d_in_tokens_b = nullptr;// [M]
    uint32_t* d_slot_ids_b = nullptr; // [M] para decode_batch / run_codi_batch
    int32_t* d_pos_b = nullptr;       // [M]
    int32_t* d_pos_bak = nullptr;     // [1] backup de d_cur_pos para verify_tokens
    uint32_t* d_verify_preds = nullptr;// [M] predicciones argmax en verify_tokens / batch
};

struct CodiMtpHeader {
    char     magic[8];     // "CODIMTP1"
    uint32_t version;      // 1
    uint32_t hidden_size;  // D (ej. 2560)
    uint32_t inter_size;   // I (ej. 2560)
    uint32_t flags;        // 0 (pesos lineales FP16 [out, in], normas FP32 [D])
    float    rms_eps;      // 1e-6f
    uint8_t  reserved[36];
};
static_assert(sizeof(CodiMtpHeader) == 64);

struct MtpGpu {
    bool loaded = false;
    uint32_t hidden_size = 0;
    uint32_t inter_size = 0;
    float rms_eps = 1e-6f;
    // Pesos en VRAM
    float* norm_h = nullptr;
    float* norm_e = nullptr;
    void*  fc_fuse = nullptr;  // FP16 [D, 2*D]
    float* norm_ffn = nullptr;
    void*  w_gate = nullptr;   // FP16 [I, D]
    void*  w_up = nullptr;     // FP16 [I, D]
    void*  w_down = nullptr;   // FP16 [D, I]
    float* norm_out = nullptr;
    // Scratch exclusivo MTP (nunca modifica x_res ni GDN/KV del slot 0)
    float* h_cur = nullptr;    // [D]
    float* e = nullptr;        // [D]
    float* cat = nullptr;      // [2*D]
    float* u = nullptr;        // [D]
    float* gate = nullptr;     // [I]
    float* up = nullptr;       // [I]
    float* act = nullptr;      // [I]
    float* logits = nullptr;   // [V_act]
    uint32_t* d_tok = nullptr;        // [1]
    uint32_t* d_out_tokens = nullptr; // [8]
    std::vector<void*> allocs;
};

} // namespace

struct Engine::Impl {
    EngineConfig cfg;
    BacodiMmap file;
    int device_index = 0;
    cudaStream_t stream = nullptr;

    std::vector<void*> gpu_allocs;
    std::vector<void*> slot_allocs;
    std::vector<LayerGpu> layers;
    GpuTensor embed_tokens;
    GpuTensor lm_head;
    float* d_norm_w = nullptr;
    float* d_h_outer = nullptr;
    float* d_gamma_final = nullptr;
    uint32_t* d_act_to_orig = nullptr;
    int32_t* d_orig_to_act = nullptr;
    uint32_t embed_fallback_act_id = 0;
    CodiGpuWorkspace ws{};
    MtpGpu mtp{};
    std::string mtp_path_loaded;

    bool is_rotated = false;
    bool has_pruned_lm_head = false;
    bool has_prefix_snapshot = false;
    uint32_t max_ctx = 4096;
    uint32_t slot_kv_cap = 2048;
    uint32_t max_slots = 1;
    static constexpr uint32_t kMaxSupportedSlots = 32;
    uint32_t had_down_block = 0;
    uint32_t had_o_block = 0;
    uint32_t had_out_block = 0;
    uint32_t h_outer_dim = 0;
    uint32_t rotary_dim = 0;

    uint64_t vram_weights_bytes = 0;
    uint64_t vram_state_bytes = 0;
    uint64_t vram_slot_bytes = 0;
    std::atomic<bool> processing{false};
    bool hibernated = false;

    // CUDA Graphs persistentes
    cudaGraph_t codi_graph = nullptr;
    cudaGraphExec_t codi_graph_exec = nullptr;
    uint32_t codi_graph_k = 0;

    cudaGraph_t decode_graph = nullptr;
    cudaGraphExec_t decode_graph_exec = nullptr;

    cudaGraph_t verify_graphs[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t verify_graph_execs[cuda_kernels::kPrefillTile + 1]{};

    cudaGraph_t decode_batch_graphs[cuda_kernels::kPrefillTile + 1]{};
    cudaGraphExec_t decode_batch_graph_execs[cuda_kernels::kPrefillTile + 1]{};

    ~Impl() {
        release_gpu_resources();
    }

    void* gpu_alloc(size_t bytes, bool is_state, std::string* err_out) {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        cudaError_t e = cudaMalloc(&ptr, bytes);
        if (e != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMalloc failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        gpu_allocs.push_back(ptr);
        if (is_state) vram_state_bytes += bytes;
        else          vram_weights_bytes += bytes;
        return ptr;
    }

    void* gpu_slot_alloc(size_t bytes, std::string* err_out) {
        if (bytes == 0) return nullptr;
        void* ptr = nullptr;
        cudaError_t e = cudaMalloc(&ptr, bytes);
        if (e != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMalloc (slot) failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        slot_allocs.push_back(ptr);
        vram_slot_bytes += bytes;
        vram_state_bytes += bytes;
        return ptr;
    }

    void release_slot_allocs() {
        destroy_graphs();
        if (stream) cudaStreamSynchronize(stream);
        for (void* p : slot_allocs) {
            cudaFree(p);
        }
        slot_allocs.clear();
        vram_state_bytes -= vram_slot_bytes;
        vram_slot_bytes = 0;
        ws.x_res = nullptr;
        ws.d_cur_pos = nullptr;
        ws.d_slot_prefix_len = nullptr;
        for (auto& lg : layers) {
            lg.gdn.conv_state = nullptr;
            lg.gdn.recurrent_state = nullptr;
            lg.attn.k_cache = nullptr;
            lg.attn.v_cache = nullptr;
            lg.attn.k_scales = nullptr;
            lg.attn.v_scales = nullptr;
        }
    }

    void* upload_bytes(const void* src, size_t bytes, bool is_state, std::string* err_out) {
        void* dst = gpu_alloc(bytes, is_state, err_out);
        if (!dst) return nullptr;
        cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            if (err_out) *err_out = std::string("cudaMemcpy H2D failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return dst;
    }

    bool upload_named_tensor(const std::string& name, GpuTensor& out, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (err_out) *err_out = "Missing tensor in .bacodi: " + name;
            return false;
        }
        out.dtype = te->dtype;
        out.out_f = te->shape[0];
        out.in_f = (te->ndim >= 2) ? te->shape[1] : 1;
        out.bytes = te->data_bytes;
        if (te->dtype == fmt::Dtype::W4_SYM_G32 || te->dtype == fmt::Dtype::W4_SYM_G64) {
            const auto* se = file.find_scale_tensor(*te);
            if (!se) {
                if (err_out) *err_out = "Missing scale tensor for W4: " + name;
                return false;
            }
            // Subir a staging temporal y repacking en GPU (<3 ms) a layout transpuesto por warp (32 filas/warp)
            uint8_t* d_tmp_w = nullptr;
            __half* d_tmp_s = nullptr;
            if (cudaMalloc(&d_tmp_w, te->data_bytes) != cudaSuccess ||
                cudaMalloc(&d_tmp_s, se->data_bytes) != cudaSuccess) {
                if (d_tmp_w) cudaFree(d_tmp_w);
                if (d_tmp_s) cudaFree(d_tmp_s);
                if (err_out) *err_out = "cudaMalloc staging failed for " + name;
                return false;
            }
            cudaMemcpyAsync(d_tmp_w, file.tensor_data(*te), te->data_bytes, cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_tmp_s, file.tensor_data(*se), se->data_bytes, cudaMemcpyHostToDevice, stream);
            out.data = gpu_alloc(te->data_bytes, false, err_out);
            out.scales = static_cast<__half*>(gpu_alloc(se->data_bytes, false, err_out));
            if (!out.data || !out.scales) { cudaFree(d_tmp_w); cudaFree(d_tmp_s); return false; }
            int gs = (te->dtype == fmt::Dtype::W4_SYM_G32) ? 32 : 64;
            cuda_kernels::launch_repack_w4_for_gpu(
                d_tmp_w, d_tmp_s, static_cast<uint32_t*>(out.data), out.scales,
                static_cast<int>(out.out_f), static_cast<int>(out.in_f), gs, stream);
            cudaStreamSynchronize(stream);
            cudaFree(d_tmp_w);
            cudaFree(d_tmp_s);
        } else {
            out.data = upload_bytes(file.tensor_data(*te), te->data_bytes, false, err_out);
            if (!out.data) return false;
            const auto* se = file.find_scale_tensor(*te);
            if (se) {
                out.scales = static_cast<__half*>(upload_bytes(file.tensor_data(*se), se->data_bytes, false, err_out));
                if (!out.scales) return false;
            }
        }
        const auto* be = file.find_tensor(name + ".bias");
        if (be) {
            out.bias = static_cast<float*>(upload_bytes(file.tensor_data(*be), be->data_bytes, false, err_out));
            if (!out.bias) return false;
        }
        return true;
    }

    float* upload_f32_opt(const std::string& name, bool required, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (required && err_out) *err_out = "Missing f32 tensor: " + name;
            return nullptr;
        }
        return static_cast<float*>(upload_bytes(file.tensor_data(*te), te->data_bytes, false, err_out));
    }

    void destroy_graphs() {
        if (codi_graph_exec) { cudaGraphExecDestroy(codi_graph_exec); codi_graph_exec = nullptr; }
        if (codi_graph) { cudaGraphDestroy(codi_graph); codi_graph = nullptr; }
        codi_graph_k = 0;
        if (decode_graph_exec) { cudaGraphExecDestroy(decode_graph_exec); decode_graph_exec = nullptr; }
        if (decode_graph) { cudaGraphDestroy(decode_graph); decode_graph = nullptr; }
        for (int m = 0; m <= cuda_kernels::kPrefillTile; ++m) {
            if (verify_graph_execs[m]) { cudaGraphExecDestroy(verify_graph_execs[m]); verify_graph_execs[m] = nullptr; }
            if (verify_graphs[m]) { cudaGraphDestroy(verify_graphs[m]); verify_graphs[m] = nullptr; }
            if (decode_batch_graph_execs[m]) { cudaGraphExecDestroy(decode_batch_graph_execs[m]); decode_batch_graph_execs[m] = nullptr; }
            if (decode_batch_graphs[m]) { cudaGraphDestroy(decode_batch_graphs[m]); decode_batch_graphs[m] = nullptr; }
        }
    }

    void release_mtp_resources() {
        for (void* p : mtp.allocs) {
            cudaFree(p);
        }
        mtp = MtpGpu{};
    }

    void release_gpu_resources() {
        cudaSetDevice(device_index);
        release_slot_allocs();
        release_mtp_resources();
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        for (void* p : gpu_allocs) {
            cudaFree(p);
        }
        gpu_allocs.clear();
        layers.clear();
        ws = CodiGpuWorkspace{};
        vram_weights_bytes = 0;
        vram_state_bytes = 0;
        vram_slot_bytes = 0;
    }

    bool init_gpu(std::string* err_out) {
        CUDA_CHECK(cudaSetDevice(device_index));
        CUDA_CHECK(cudaStreamCreate(&stream));

        const auto& m = file.manifest();
        const uint32_t flags = file.header().flags;
        is_rotated = (flags & fmt::FLAG_HADAMARD_ROTATED) != 0;
        has_pruned_lm_head = (flags & fmt::FLAG_PRUNED_LM_HEAD) != 0;
        has_prefix_snapshot = (flags & fmt::FLAG_HAS_PREFIX_SNAP) != 0;

        max_ctx = std::max<uint32_t>(cfg.max_context, m.prefix_num_tokens + 1024);
        if (max_ctx > 32768) max_ctx = 32768;
        // Prefix KV Zero-Copy: si existe snapshot de prefijo, cada slot solo aloja un sufijo privado de 2048 tokens!
        slot_kv_cap = (has_prefix_snapshot && m.prefix_num_tokens > 0) ? 2048u : max_ctx;
        rotary_dim = static_cast<uint32_t>(static_cast<float>(m.head_dim) * m.partial_rotary_factor + 0.5f);

        if (file.has_hadamard()) {
            const auto& hd = file.hadamard();
            had_down_block = hd.meta.had_down_block;
            had_o_block = hd.meta.had_o_block;
            had_out_block = hd.meta.had_out_block;
            h_outer_dim = hd.meta.h_outer_dim;
            if (!hd.h_outer.empty()) {
                d_h_outer = static_cast<float*>(upload_bytes(hd.h_outer.data(), hd.h_outer.size() * sizeof(float), false, err_out));
                if (!d_h_outer) return false;
            }
            if (!hd.gamma_final.empty()) {
                d_gamma_final = static_cast<float*>(upload_bytes(hd.gamma_final.data(), hd.gamma_final.size() * sizeof(float), false, err_out));
                if (!d_gamma_final) return false;
            }
        }

        if (file.has_vocab() && has_pruned_lm_head) {
            const auto& v = file.vocab();
            d_act_to_orig = static_cast<uint32_t*>(
                upload_bytes(v.act_to_orig.data(), v.act_to_orig.size() * sizeof(uint32_t), false, err_out));
            if (!d_act_to_orig) return false;
        }

        if (!upload_named_tensor("embed_tokens", embed_tokens, err_out)) return false;
        if (!upload_named_tensor("lm_head", lm_head, err_out)) return false;
        if (file.has_vocab() && has_pruned_lm_head && embed_tokens.out_f == m.active_vocab_size) {
            const auto& v = file.vocab();
            d_orig_to_act = static_cast<int32_t*>(
                upload_bytes(v.orig_to_act.data(), v.orig_to_act.size() * sizeof(int32_t), false, err_out));
            if (!d_orig_to_act) return false;
            // Fallback seguro: token espacio (ASCII 32 -> orig_to_act[220] o 0 si no existe)
            embed_fallback_act_id = (v.orig_to_act.size() > 220 && v.orig_to_act[220] >= 0)
                                        ? static_cast<uint32_t>(v.orig_to_act[220])
                                        : 0u;
        }
        if (!is_rotated) {
            d_norm_w = upload_f32_opt("norm.weight", false, err_out);
        }

        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t q_dim = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2 : 1) * q_dim;
        const uint32_t kv_dim = m.num_key_value_heads * m.head_dim;

        layers.resize(m.num_layers);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            lg.is_full_attn = (l < m.is_full_attn.size()) ? (m.is_full_attn[l] != 0) : false;

            if (!is_rotated) {
                lg.in_norm_w = upload_f32_opt(pfx + "input_layernorm.weight", false, err_out);
                lg.post_norm_w = upload_f32_opt(pfx + "post_attention_layernorm.weight", false, err_out);
            }

            if (!lg.is_full_attn) {
                if (!upload_named_tensor(pfx + "gdn.w_qkvz", lg.gdn.w_qkvz, err_out)) return false;
                if (!upload_named_tensor(pfx + "gdn.w_ab", lg.gdn.w_ab, err_out)) return false;
                if (!upload_named_tensor(pfx + "gdn.out_proj", lg.gdn.w_out, err_out)) return false;
                lg.gdn.conv_w = upload_f32_opt(pfx + "gdn.conv1d.weight", true, err_out);
                if (!lg.gdn.conv_w) return false;
                lg.gdn.conv_b = upload_f32_opt(pfx + "gdn.conv1d.bias", false, err_out);
                lg.gdn.A_log = upload_f32_opt(pfx + "gdn.A_log", true, err_out);
                if (!lg.gdn.A_log) return false;
                lg.gdn.dt_bias = upload_f32_opt(pfx + "gdn.dt_bias", true, err_out);
                if (!lg.gdn.dt_bias) return false;
                lg.gdn.norm_w = upload_f32_opt(pfx + "gdn.norm.weight", true, err_out);
                if (!lg.gdn.norm_w) return false;

                lg.gdn.conv_state_elems = static_cast<size_t>(conv_dim) * (m.linear_conv_kernel_dim - 1);
                lg.gdn.recurrent_state_elems = static_cast<size_t>(m.linear_num_value_heads) *
                                               m.linear_key_head_dim * m.linear_value_head_dim;
                lg.gdn.conv_state_bytes = lg.gdn.conv_state_elems * sizeof(float);
                lg.gdn.recurrent_state_bytes = lg.gdn.recurrent_state_elems * sizeof(float);
                lg.gdn.bak_conv_state = static_cast<float*>(gpu_alloc(lg.gdn.conv_state_bytes, true, err_out));
                lg.gdn.bak_recurrent_state = static_cast<float*>(gpu_alloc(lg.gdn.recurrent_state_bytes, true, err_out));
                lg.gdn.bak_qkvz = static_cast<float*>(gpu_alloc(
                    static_cast<size_t>(cuda_kernels::kPrefillTile) * lg.gdn.w_qkvz.out_f * sizeof(float), true, err_out));
                lg.gdn.bak_ab = static_cast<float*>(gpu_alloc(
                    static_cast<size_t>(cuda_kernels::kPrefillTile) * lg.gdn.w_ab.out_f * sizeof(float), true, err_out));
                if (!lg.gdn.bak_conv_state || !lg.gdn.bak_recurrent_state ||
                    !lg.gdn.bak_qkvz || !lg.gdn.bak_ab) return false;

                if (has_prefix_snapshot) {
                    const auto* sc = file.find_tensor("snapshot." + pfx + "gdn.conv_state");
                    const auto* sr = file.find_tensor("snapshot." + pfx + "gdn.recurrent_state");
                    if (sc && sr) {
                        lg.gdn.snap_conv_state = static_cast<float*>(upload_bytes(file.tensor_data(*sc), sc->data_bytes, true, err_out));
                        lg.gdn.snap_recurrent_state = static_cast<float*>(upload_bytes(file.tensor_data(*sr), sr->data_bytes, true, err_out));
                        if (!lg.gdn.snap_conv_state || !lg.gdn.snap_recurrent_state) return false;
                    }
                }
            } else {
                if (!upload_named_tensor(pfx + "attn.w_qkvg", lg.attn.w_qkvg, err_out)) return false;
                if (!upload_named_tensor(pfx + "attn.o_proj", lg.attn.w_o, err_out)) return false;
                lg.attn.q_norm_w = upload_f32_opt(pfx + "attn.q_norm.weight", true, err_out);
                lg.attn.k_norm_w = upload_f32_opt(pfx + "attn.k_norm.weight", true, err_out);
                if (!lg.attn.q_norm_w || !lg.attn.k_norm_w) return false;

                size_t elem_sz = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
                lg.attn.kv_slot_elems = static_cast<size_t>(slot_kv_cap) * m.num_key_value_heads * m.head_dim;
                lg.attn.kv_slot_bytes = lg.attn.kv_slot_elems * elem_sz;
                if (m.kv_int8_hadamard) {
                    lg.attn.scale_slot_elems = static_cast<size_t>(slot_kv_cap) * m.num_key_value_heads;
                    lg.attn.scale_slot_bytes = lg.attn.scale_slot_elems * sizeof(__half);
                }

                if (has_prefix_snapshot) {
                    const auto* sk = file.find_tensor("snapshot." + pfx + "attn.k_cache");
                    const auto* sv = file.find_tensor("snapshot." + pfx + "attn.v_cache");
                    if (sk && sv) {
                        lg.attn.snap_kv_bytes = sk->data_bytes;
                        lg.attn.snap_k_cache = upload_bytes(file.tensor_data(*sk), sk->data_bytes, true, err_out);
                        lg.attn.snap_v_cache = upload_bytes(file.tensor_data(*sv), sv->data_bytes, true, err_out);
                        if (!lg.attn.snap_k_cache || !lg.attn.snap_v_cache) return false;
                    }
                    if (m.kv_int8_hadamard) {
                        const auto* sks = file.find_tensor("snapshot." + pfx + "attn.k_scales");
                        const auto* svs = file.find_tensor("snapshot." + pfx + "attn.v_scales");
                        if (sks && svs) {
                            lg.attn.snap_scale_bytes = sks->data_bytes;
                            lg.attn.snap_k_scales = static_cast<__half*>(upload_bytes(file.tensor_data(*sks), sks->data_bytes, true, err_out));
                            lg.attn.snap_v_scales = static_cast<__half*>(upload_bytes(file.tensor_data(*svs), svs->data_bytes, true, err_out));
                            if (!lg.attn.snap_k_scales || !lg.attn.snap_v_scales) return false;
                        }
                    }
                }
            }

            if (!upload_named_tensor(pfx + "mlp.w_gate_up", lg.mlp.w_gate_up, err_out)) return false;
            if (!upload_named_tensor(pfx + "mlp.down_proj", lg.mlp.w_down, err_out)) return false;
        }

        // Alojar CodiGpuWorkspace
        uint32_t max_proj = std::max({conv_dim + val_dim, q_proj_out + 2 * kv_dim, 2 * m.intermediate_size});
        ws.x_norm = static_cast<float*>(gpu_alloc(m.hidden_size * sizeof(float), true, err_out));
        ws.x_norm_h2 = static_cast<__half2*>(gpu_alloc((m.hidden_size / 2) * sizeof(__half2), true, err_out));
        ws.proj_buf = static_cast<float*>(gpu_alloc(max_proj * sizeof(float), true, err_out));
        ws.ab_buf = static_cast<float*>(gpu_alloc(2 * m.linear_num_value_heads * sizeof(float), true, err_out));
        ws.conv_scratch = static_cast<float*>(gpu_alloc(conv_dim * sizeof(float), true, err_out));
        ws.gdn_out = static_cast<float*>(gpu_alloc(val_dim * sizeof(float), true, err_out));
        ws.q_work = static_cast<float*>(gpu_alloc(q_dim * sizeof(float), true, err_out));
        ws.gate_buf = static_cast<float*>(gpu_alloc(q_dim * sizeof(float), true, err_out));
        ws.attn_part_o = static_cast<float*>(gpu_alloc(static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * m.head_dim * sizeof(float), true, err_out));
        ws.attn_part_ml = static_cast<float*>(gpu_alloc(static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * 2 * sizeof(float), true, err_out));
        ws.attn_out = static_cast<float*>(gpu_alloc(q_dim * sizeof(float), true, err_out));
        ws.mlp_act = static_cast<float*>(gpu_alloc(m.intermediate_size * sizeof(float), true, err_out));
        ws.logits = static_cast<float*>(gpu_alloc(m.active_vocab_size * sizeof(float), true, err_out));
        constexpr size_t kB = cuda_kernels::kPrefillTile;
        ws.argmax_vals = static_cast<float*>(gpu_alloc(kB * 64 * sizeof(float), true, err_out));
        ws.argmax_idxs = static_cast<uint32_t*>(gpu_alloc(kB * 64 * sizeof(uint32_t), true, err_out));
        ws.d_in_token = static_cast<uint32_t*>(gpu_alloc(sizeof(uint32_t), true, err_out));
        ws.d_out_token = static_cast<uint32_t*>(gpu_alloc(sizeof(uint32_t), true, err_out));

        ws.x_res_b = static_cast<float*>(gpu_alloc(kB * m.hidden_size * sizeof(float), true, err_out));
        ws.x_norm_b = static_cast<float*>(gpu_alloc(kB * m.hidden_size * sizeof(float), true, err_out));
        ws.proj_buf_b = static_cast<float*>(gpu_alloc(kB * max_proj * sizeof(float), true, err_out));
        ws.ab_buf_b = static_cast<float*>(gpu_alloc(kB * 2 * m.linear_num_value_heads * sizeof(float), true, err_out));
        ws.conv_scratch_b = static_cast<float*>(gpu_alloc(kB * conv_dim * sizeof(float), true, err_out));
        ws.gdn_out_b = static_cast<float*>(gpu_alloc(kB * val_dim * sizeof(float), true, err_out));
        ws.q_work_b = static_cast<float*>(gpu_alloc(kB * q_dim * sizeof(float), true, err_out));
        ws.gate_buf_b = static_cast<float*>(gpu_alloc(kB * q_dim * sizeof(float), true, err_out));
        ws.attn_part_o_b = static_cast<float*>(gpu_alloc(kB * static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * m.head_dim * sizeof(float), true, err_out));
        ws.attn_part_ml_b = static_cast<float*>(gpu_alloc(kB * static_cast<size_t>(m.num_attention_heads) * cuda_kernels::kQsaNumSplits * 2 * sizeof(float), true, err_out));
        ws.attn_out_b = static_cast<float*>(gpu_alloc(kB * q_dim * sizeof(float), true, err_out));
        ws.mlp_act_b = static_cast<float*>(gpu_alloc(kB * m.intermediate_size * sizeof(float), true, err_out));
        ws.logits_b = static_cast<float*>(gpu_alloc(kB * m.active_vocab_size * sizeof(float), true, err_out));
        ws.d_in_tokens_b = static_cast<uint32_t*>(gpu_alloc(kB * sizeof(uint32_t), true, err_out));
        ws.d_slot_ids_b = static_cast<uint32_t*>(gpu_alloc(kB * sizeof(uint32_t), true, err_out));
        ws.d_pos_b = static_cast<int32_t*>(gpu_alloc(kB * sizeof(int32_t), true, err_out));
        ws.d_pos_bak = static_cast<int32_t*>(gpu_alloc(sizeof(int32_t), true, err_out));
        ws.d_verify_preds = static_cast<uint32_t*>(gpu_alloc(kB * sizeof(uint32_t), true, err_out));
        if (!ws.d_verify_preds) return false;

        hibernated = false;
        return allocate_slot_states(max_slots, err_out);
    }

    bool allocate_slot_states(uint32_t n_slots, std::string* err_out = nullptr) {
        if (n_slots < 1 || n_slots > kMaxSupportedSlots) return false;
        CUDA_CHECK(cudaSetDevice(device_index));
        release_slot_allocs();

        const auto& m = file.manifest();
        ws.x_res = static_cast<float*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * m.hidden_size * sizeof(float), err_out));
        ws.d_cur_pos = static_cast<int32_t*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * sizeof(int32_t), err_out));
        ws.d_slot_prefix_len = static_cast<int32_t*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * sizeof(int32_t), err_out));
        if (!ws.x_res || !ws.d_cur_pos || !ws.d_slot_prefix_len) return false;

        for (auto& lg : layers) {
            if (!lg.is_full_attn) {
                lg.gdn.conv_state = static_cast<float*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.gdn.conv_state_bytes, err_out));
                lg.gdn.recurrent_state = static_cast<float*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.gdn.recurrent_state_bytes, err_out));
                if (!lg.gdn.conv_state || !lg.gdn.recurrent_state) return false;
            } else {
                lg.attn.k_cache = gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.kv_slot_bytes, err_out);
                lg.attn.v_cache = gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.kv_slot_bytes, err_out);
                if (!lg.attn.k_cache || !lg.attn.v_cache) return false;
                if (m.kv_int8_hadamard) {
                    lg.attn.k_scales = static_cast<__half*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.scale_slot_bytes, err_out));
                    lg.attn.v_scales = static_cast<__half*>(gpu_slot_alloc(static_cast<size_t>(n_slots) * lg.attn.scale_slot_bytes, err_out));
                    if (!lg.attn.k_scales || !lg.attn.v_scales) return false;
                }
            }
        }
        max_slots = n_slots;
        for (uint32_t s = 0; s < max_slots; ++s) {
            if (!reset_slot(s, false, err_out)) return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return true;
    }

    bool set_max_slots(uint32_t n_slots) {
        if (hibernated || n_slots < 1 || n_slots > kMaxSupportedSlots) return false;
        if (n_slots == max_slots && !slot_allocs.empty()) return true;
        return allocate_slot_states(n_slots);
    }

    bool reset_slot(uint32_t slot_id, bool restore_prefix, std::string* err_out = nullptr) {
        if (hibernated || slot_id >= max_slots) return false;
        CUDA_CHECK(cudaSetDevice(device_index));
        const auto& m = file.manifest();
        int32_t start_pos = 0;
        int32_t pfx_len = 0;

        if (restore_prefix && has_prefix_snapshot && m.prefix_num_tokens > 0) {
            start_pos = static_cast<int32_t>(m.prefix_num_tokens);
            pfx_len = static_cast<int32_t>(m.prefix_num_tokens);
            // Prefix KV Zero-Copy: solo copia los 24 estados GDN (~48 MB); el KV del prefijo es 100% compartido read-only!
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    if (lg.gdn.snap_conv_state && lg.gdn.snap_recurrent_state) {
                        CUDA_CHECK(cudaMemcpyAsync(
                            lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems,
                            lg.gdn.snap_conv_state, lg.gdn.conv_state_bytes, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(
                            lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems,
                            lg.gdn.snap_recurrent_state, lg.gdn.recurrent_state_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
            }
        } else {
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    CUDA_CHECK(cudaMemsetAsync(
                        lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems,
                        0, lg.gdn.conv_state_bytes, stream));
                    CUDA_CHECK(cudaMemsetAsync(
                        lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems,
                        0, lg.gdn.recurrent_state_bytes, stream));
                }
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(ws.d_cur_pos + slot_id, &start_pos, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(ws.d_slot_prefix_len + slot_id, &pfx_len, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        return true;
    }

    bool reset_session(bool restore_prefix, std::string* err_out = nullptr) {
        return reset_slot(0, restore_prefix, err_out);
    }

    // Emite las N capas completas sobre ws.x_res[slot_id] en `stream` (100% capturable en CUDA Graph)
    void enqueue_all_layers_slot(uint32_t slot_id) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        float* x_res_s = ws.x_res + static_cast<size_t>(slot_id) * D;
        int32_t* d_pos_s = ws.d_cur_pos + slot_id;
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            cuda_kernels::launch_rmsnorm(x_res_s, lg.in_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);

            if (!lg.is_full_attn) {
                float* conv_s = lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems;
                float* rec_s  = lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems;
                cuda_kernels::launch_gemv(
                    ws.x_norm, ws.x_norm_h2, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                    ws.proj_buf, static_cast<int>(lg.gdn.w_qkvz.out_f), D, lg.gdn.w_qkvz.dtype, false, stream);
                cuda_kernels::launch_gemv(
                    ws.x_norm, ws.x_norm_h2, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                    ws.ab_buf, static_cast<int>(lg.gdn.w_ab.out_f), D, lg.gdn.w_ab.dtype, false, stream);
                cuda_kernels::launch_gdn_fused(
                    ws.proj_buf, ws.ab_buf, lg.gdn.conv_w, lg.gdn.conv_b,
                    lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                    conv_s, ws.conv_scratch, rec_s, ws.gdn_out,
                    static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                    static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                    static_cast<int>(m.linear_conv_kernel_dim),
                    is_rotated ? static_cast<int>(had_out_block) : 0,
                    m.rms_norm_eps, stream);
                cuda_kernels::launch_gemv(
                    ws.gdn_out, nullptr, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                    x_res_s, D, static_cast<int>(lg.gdn.w_out.in_f), lg.gdn.w_out.dtype, true, stream);
            } else {
                void* kc_s = static_cast<uint8_t*>(lg.attn.k_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                void* vc_s = static_cast<uint8_t*>(lg.attn.v_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                __half* ks_s = lg.attn.k_scales ? (lg.attn.k_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                __half* vs_s = lg.attn.v_scales ? (lg.attn.v_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                cuda_kernels::launch_gemv(
                    ws.x_norm, ws.x_norm_h2, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                    ws.proj_buf, static_cast<int>(lg.attn.w_qkvg.out_f), D, lg.attn.w_qkvg.dtype, false, stream);
                cuda_kernels::launch_qsa_prep_write(
                    ws.proj_buf, lg.attn.q_norm_w, lg.attn.k_norm_w, d_pos_s, ws.d_slot_prefix_len + slot_id,
                    ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr,
                    kc_s, ks_s, vc_s, vs_s,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim), m.attn_output_gate, static_cast<int>(rotary_dim),
                    m.rope_theta, m.rms_norm_eps, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_qsa_decode_and_reduce(
                    ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr,
                    lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                    kc_s, ks_s, vc_s, vs_s,
                    d_pos_s, ws.d_slot_prefix_len + slot_id, ws.attn_part_o, ws.attn_part_ml, ws.attn_out,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim),
                    is_rotated ? static_cast<int>(had_o_block) : 0,
                    m.kv_int8_hadamard, stream);
                cuda_kernels::launch_gemv(
                    ws.attn_out, nullptr, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                    x_res_s, D, static_cast<int>(lg.attn.w_o.in_f), lg.attn.w_o.dtype, true, stream);
            }

            cuda_kernels::launch_rmsnorm(x_res_s, lg.post_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemv(
                ws.x_norm, ws.x_norm_h2, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                ws.proj_buf, static_cast<int>(lg.mlp.w_gate_up.out_f), D, lg.mlp.w_gate_up.dtype, false, stream);
            cuda_kernels::launch_mlp_swiglu_had(
                ws.proj_buf, ws.mlp_act, static_cast<int>(m.intermediate_size),
                is_rotated ? static_cast<int>(had_down_block) : 0, stream);
            cuda_kernels::launch_gemv(
                ws.mlp_act, nullptr, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                x_res_s, D, static_cast<int>(lg.mlp.w_down.in_f), lg.mlp.w_down.dtype, true, stream);
        }
        cuda_kernels::launch_increment_pos(d_pos_s, stream);
    }

    void enqueue_all_layers() {
        enqueue_all_layers_slot(0);
    }

    void enqueue_lm_head_and_argmax() {
        const auto& m = file.manifest();
        cuda_kernels::launch_rmsnorm(ws.x_res, d_norm_w, ws.x_norm, nullptr, static_cast<int>(m.hidden_size), m.rms_norm_eps, stream);
        cuda_kernels::launch_gemv(
            ws.x_norm, nullptr, lm_head.data, lm_head.scales, lm_head.bias,
            ws.logits, static_cast<int>(m.active_vocab_size), static_cast<int>(m.hidden_size),
            lm_head.dtype, false, stream);
        cuda_kernels::launch_argmax_deterministic(
            ws.logits, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_out_token,
            static_cast<int>(m.active_vocab_size), stream);
    }

    bool ensure_codi_graph(uint32_t k, std::string* err_out = nullptr) {
        if (codi_graph_exec && codi_graph_k == k) return true;
        if (codi_graph_exec) { cudaGraphExecDestroy(codi_graph_exec); codi_graph_exec = nullptr; }
        if (codi_graph) { cudaGraphDestroy(codi_graph); codi_graph = nullptr; }

        const auto& m = file.manifest();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint32_t step = 0; step < k; ++step) {
            cuda_kernels::launch_codi_bridge(
                ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                static_cast<int>(m.hidden_size), static_cast<int>(h_outer_dim),
                m.rms_norm_eps, is_rotated, stream);
            enqueue_all_layers();
        }
        enqueue_lm_head_and_argmax();
        CUDA_CHECK(cudaStreamEndCapture(stream, &codi_graph));
        CUDA_CHECK(cudaGraphInstantiate(&codi_graph_exec, codi_graph, nullptr, nullptr, 0));
        codi_graph_k = k;
        return true;
    }

    bool ensure_decode_graph(std::string* err_out = nullptr) {
        if (decode_graph_exec) return true;
        const auto& m = file.manifest();
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        cuda_kernels::launch_embed_lookup(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_token, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res, static_cast<int>(m.hidden_size), stream);
        enqueue_all_layers();
        enqueue_lm_head_and_argmax();
        CUDA_CHECK(cudaStreamEndCapture(stream, &decode_graph));
        CUDA_CHECK(cudaGraphInstantiate(&decode_graph_exec, decode_graph, nullptr, nullptr, 0));
        return true;
    }

    // Prefill batcheado en chunks de M <= kPrefillTile (16): lee cada peso lineal 1 SOLA VEZ por chunk!
    // Ejecuta 1 chunk de 2 <= M <= kPrefillTile tokens ya copiados en ws.d_in_tokens_b (100% capturable en CUDA Graph!).
    // Si save_gdn_inputs == true, guarda qkvz/ab de cada capa GDN en bak_qkvz/bak_ab para rollback sin GEMMs (<0.4 ms!).
    void enqueue_layers_chunk_device_slot(uint32_t slot_id, int M, bool save_gdn_inputs = false) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int q_dim = static_cast<int>(m.num_attention_heads * m.head_dim);
        const int ab_dim = static_cast<int>(2 * m.linear_num_value_heads);
        float* x_res_s = ws.x_res + static_cast<size_t>(slot_id) * D;
        int32_t* d_pos_s = ws.d_cur_pos + slot_id;

        cuda_kernels::launch_init_pos_range(d_pos_s, ws.d_pos_b, M, stream);
        cuda_kernels::launch_embed_lookup_batch(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_tokens_b, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res_b, D, M, stream);

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.in_norm_w, ws.x_norm_b, D, M, m.rms_norm_eps, stream);

            if (!lg.is_full_attn) {
                float* conv_s = lg.gdn.conv_state + static_cast<size_t>(slot_id) * lg.gdn.conv_state_elems;
                float* rec_s  = lg.gdn.recurrent_state + static_cast<size_t>(slot_id) * lg.gdn.recurrent_state_elems;
                const int qkvz_out = static_cast<int>(lg.gdn.w_qkvz.out_f);
                float* qkvz_dst = save_gdn_inputs ? lg.gdn.bak_qkvz : ws.proj_buf_b;
                float* ab_dst   = save_gdn_inputs ? lg.gdn.bak_ab   : ws.ab_buf_b;
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                    qkvz_dst, qkvz_out, D, M, lg.gdn.w_qkvz.dtype, false, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                    ab_dst, ab_dim, D, M, lg.gdn.w_ab.dtype, false, stream);
                cuda_kernels::launch_gdn_fused_batch(
                    qkvz_dst, ab_dst,
                    lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                    conv_s, ws.conv_scratch_b, rec_s, ws.gdn_out_b,
                    static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                    static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                    static_cast<int>(m.linear_conv_kernel_dim),
                    is_rotated ? static_cast<int>(had_out_block) : 0,
                    M, m.rms_norm_eps, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.gdn_out_b, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                    ws.x_res_b, D, static_cast<int>(lg.gdn.w_out.in_f), M, lg.gdn.w_out.dtype, true, stream);
            } else {
                void* kc_s = static_cast<uint8_t*>(lg.attn.k_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                void* vc_s = static_cast<uint8_t*>(lg.attn.v_cache) + static_cast<size_t>(slot_id) * lg.attn.kv_slot_bytes;
                __half* ks_s = lg.attn.k_scales ? (lg.attn.k_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                __half* vs_s = lg.attn.v_scales ? (lg.attn.v_scales + static_cast<size_t>(slot_id) * lg.attn.scale_slot_elems) : nullptr;
                const int qkvg_out = static_cast<int>(lg.attn.w_qkvg.out_f);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                    ws.proj_buf_b, qkvg_out, D, M, lg.attn.w_qkvg.dtype, false, stream);
                for (int t = 0; t < M; ++t) {
                    cuda_kernels::launch_qsa_prep_write(
                        ws.proj_buf_b + static_cast<size_t>(t) * qkvg_out,
                        lg.attn.q_norm_w, lg.attn.k_norm_w, ws.d_pos_b + t, ws.d_slot_prefix_len + slot_id,
                        ws.q_work_b + static_cast<size_t>(t) * q_dim,
                        m.attn_output_gate ? (ws.gate_buf_b + static_cast<size_t>(t) * q_dim) : nullptr,
                        kc_s, ks_s, vc_s, vs_s,
                        static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                        static_cast<int>(m.head_dim), m.attn_output_gate, static_cast<int>(rotary_dim),
                        m.rope_theta, m.rms_norm_eps, m.kv_int8_hadamard, stream);
                }
                cuda_kernels::launch_qsa_prefill_batch(
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                    kc_s, ks_s, vc_s, vs_s,
                    d_pos_s, ws.d_slot_prefix_len + slot_id, ws.attn_part_o_b, ws.attn_part_ml_b, ws.attn_out_b,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim),
                    is_rotated ? static_cast<int>(had_o_block) : 0,
                    M, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.attn_out_b, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                    ws.x_res_b, D, static_cast<int>(lg.attn.w_o.in_f), M, lg.attn.w_o.dtype, true, stream);
            }

            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.post_norm_w, ws.x_norm_b, D, M, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemm_batch(
                ws.x_norm_b, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                ws.proj_buf_b, static_cast<int>(lg.mlp.w_gate_up.out_f), D, M, lg.mlp.w_gate_up.dtype, false, stream);
            cuda_kernels::launch_mlp_swiglu_had_batch(
                ws.proj_buf_b, ws.mlp_act_b, static_cast<int>(m.intermediate_size),
                is_rotated ? static_cast<int>(had_down_block) : 0, M, stream);
            cuda_kernels::launch_gemm_batch(
                ws.mlp_act_b, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                ws.x_res_b, D, static_cast<int>(lg.mlp.w_down.in_f), M, lg.mlp.w_down.dtype, true, stream);
        }

        cudaMemcpyAsync(
            x_res_s, ws.x_res_b + static_cast<size_t>(M - 1) * D,
            static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
        cuda_kernels::launch_add_pos(d_pos_s, M, stream);
    }

    void enqueue_layers_chunk_device(int M, bool save_gdn_inputs = false) {
        enqueue_layers_chunk_device_slot(0, M, save_gdn_inputs);
    }

    void enqueue_layers_chunk_slot(uint32_t slot_id, const uint32_t* ids, int M, bool save_gdn_inputs = false) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        if (M == 1) {
            uint32_t tok = ids[0];
            cudaMemcpyAsync(ws.d_in_token, &tok, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cuda_kernels::launch_embed_lookup(
                embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
                ws.d_in_token, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
                ws.x_res + static_cast<size_t>(slot_id) * D, D, stream);
            enqueue_all_layers_slot(slot_id);
            return;
        }
        cudaMemcpyAsync(ws.d_in_tokens_b, ids, static_cast<size_t>(M) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        enqueue_layers_chunk_device_slot(slot_id, M, save_gdn_inputs);
    }

    // Forward multi-slot sobre B <= kPrefillTile slots independientes (1 sola lectura de pesos por capa!).
    // Requiere ws.d_slot_ids_b[0..B-1] y ws.x_res_b[0..B-1] ya poblados. 100% capturable en CUDA Graph!
    void enqueue_all_layers_multislot(int B) {
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int ab_dim = static_cast<int>(2 * m.linear_num_value_heads);

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.in_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);

            if (!lg.is_full_attn) {
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                    ws.proj_buf_b, static_cast<int>(lg.gdn.w_qkvz.out_f), D, B, lg.gdn.w_qkvz.dtype, false, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                    ws.ab_buf_b, ab_dim, D, B, lg.gdn.w_ab.dtype, false, stream);
                cuda_kernels::launch_gdn_fused_multislot(
                    ws.proj_buf_b, ws.ab_buf_b,
                    lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                    lg.gdn.conv_state, lg.gdn.conv_state_elems, ws.conv_scratch_b,
                    lg.gdn.recurrent_state, lg.gdn.recurrent_state_elems,
                    ws.gdn_out_b, ws.d_slot_ids_b,
                    static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                    static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                    static_cast<int>(m.linear_conv_kernel_dim),
                    is_rotated ? static_cast<int>(had_out_block) : 0,
                    B, m.rms_norm_eps, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.gdn_out_b, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                    ws.x_res_b, D, static_cast<int>(lg.gdn.w_out.in_f), B, lg.gdn.w_out.dtype, true, stream);
            } else {
                cuda_kernels::launch_gemm_batch(
                    ws.x_norm_b, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                    ws.proj_buf_b, static_cast<int>(lg.attn.w_qkvg.out_f), D, B, lg.attn.w_qkvg.dtype, false, stream);
                cuda_kernels::launch_qsa_prep_write_multislot(
                    ws.proj_buf_b, lg.attn.q_norm_w, lg.attn.k_norm_w, ws.d_cur_pos, ws.d_slot_prefix_len, ws.d_slot_ids_b,
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales,
                    lg.attn.kv_slot_elems, lg.attn.scale_slot_elems,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim), m.attn_output_gate, static_cast<int>(rotary_dim),
                    m.rope_theta, m.rms_norm_eps, B, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_qsa_decode_and_reduce_multislot(
                    ws.q_work_b, m.attn_output_gate ? ws.gate_buf_b : nullptr,
                    lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                    lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales,
                    lg.attn.kv_slot_elems, lg.attn.scale_slot_elems,
                    ws.d_cur_pos, ws.d_slot_prefix_len, ws.d_slot_ids_b,
                    ws.attn_part_o_b, ws.attn_part_ml_b, ws.attn_out_b,
                    static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                    static_cast<int>(m.head_dim),
                    is_rotated ? static_cast<int>(had_o_block) : 0,
                    B, m.kv_int8_hadamard, stream);
                cuda_kernels::launch_gemm_batch(
                    ws.attn_out_b, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                    ws.x_res_b, D, static_cast<int>(lg.attn.w_o.in_f), B, lg.attn.w_o.dtype, true, stream);
            }

            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, lg.post_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemm_batch(
                ws.x_norm_b, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                ws.proj_buf_b, static_cast<int>(lg.mlp.w_gate_up.out_f), D, B, lg.mlp.w_gate_up.dtype, false, stream);
            cuda_kernels::launch_mlp_swiglu_had_batch(
                ws.proj_buf_b, ws.mlp_act_b, static_cast<int>(m.intermediate_size),
                is_rotated ? static_cast<int>(had_down_block) : 0, B, stream);
            cuda_kernels::launch_gemm_batch(
                ws.mlp_act_b, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                ws.x_res_b, D, static_cast<int>(lg.mlp.w_down.in_f), B, lg.mlp.w_down.dtype, true, stream);
        }
        cuda_kernels::launch_increment_pos_multislot(ws.d_cur_pos, ws.d_slot_ids_b, B, stream);
    }

    bool ensure_decode_batch_graph(int B) {
        if (decode_batch_graph_execs[B]) return true;
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int V = static_cast<int>(m.active_vocab_size);

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        cuda_kernels::launch_embed_lookup_batch(
            embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
            ws.d_in_tokens_b, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
            ws.x_res_b, D, B, stream);
        enqueue_all_layers_multislot(B);
        cuda_kernels::launch_scatter_x_res_slots(ws.x_res_b, ws.d_slot_ids_b, ws.x_res, D, B, stream);
        cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, d_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);
        cuda_kernels::launch_gemm_batch(
            ws.x_norm_b, lm_head.data, lm_head.scales, lm_head.bias,
            ws.logits_b, V, D, B, lm_head.dtype, false, stream);
        cuda_kernels::launch_argmax_deterministic_batch(
            ws.logits_b, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_verify_preds, V, B, stream);
        if (cudaStreamEndCapture(stream, &decode_batch_graphs[B]) != cudaSuccess) return false;
        if (cudaGraphInstantiate(&decode_batch_graph_execs[B], decode_batch_graphs[B], nullptr, nullptr, 0) != cudaSuccess) return false;
        return true;
    }

    bool ensure_verify_graph(int M) {
        if (verify_graph_execs[M]) return true;
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int V = static_cast<int>(m.active_vocab_size);

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal) != cudaSuccess) return false;
        cudaMemcpyAsync(ws.d_pos_bak, ws.d_cur_pos, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            if (!layers[l].is_full_attn) {
                cudaMemcpyAsync(layers[l].gdn.bak_conv_state, layers[l].gdn.conv_state,
                                layers[l].gdn.conv_state_bytes, cudaMemcpyDeviceToDevice, stream);
                cudaMemcpyAsync(layers[l].gdn.bak_recurrent_state, layers[l].gdn.recurrent_state,
                                layers[l].gdn.recurrent_state_bytes, cudaMemcpyDeviceToDevice, stream);
            }
        }
        enqueue_layers_chunk_device(M, true);
        cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, d_norm_w, ws.x_norm_b, D, M, m.rms_norm_eps, stream);
        cuda_kernels::launch_gemm_batch(
            ws.x_norm_b, lm_head.data, lm_head.scales, lm_head.bias,
            ws.logits_b, V, D, M, lm_head.dtype, false, stream);
        for (int i = 0; i < M; ++i) {
            cuda_kernels::launch_argmax_deterministic(
                ws.logits_b + static_cast<size_t>(i) * V, d_act_to_orig,
                ws.argmax_vals, ws.argmax_idxs, ws.d_verify_preds + i, V, stream);
        }
        if (cudaStreamEndCapture(stream, &verify_graphs[M]) != cudaSuccess) return false;
        if (cudaGraphInstantiate(&verify_graph_execs[M], verify_graphs[M], nullptr, nullptr, 0) != cudaSuccess) return false;
        return true;
    }

    bool prefill_slot(uint32_t slot_id, const uint32_t* ids, size_t n) {
        if (hibernated || slot_id >= max_slots) return false;
        if (n == 0) return true;
        cudaSetDevice(device_index);

        size_t offset = 0;
        while (offset < n) {
            int M = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, n - offset));
            enqueue_layers_chunk_slot(slot_id, ids + offset, M);
            offset += static_cast<size_t>(M);
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool prefill_tokens(const uint32_t* ids, size_t n) {
        return prefill_slot(0, ids, n);
    }

    bool run_codi_batch(const uint32_t* slot_ids, size_t batch_size, uint32_t num_steps, uint32_t* out_first_tokens) {
        if (hibernated || !slot_ids || !out_first_tokens || batch_size == 0) return false;
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
        }
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int V = static_cast<int>(m.active_vocab_size);

        size_t off = 0;
        while (off < batch_size) {
            int B = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, batch_size - off));
            if (cudaMemcpyAsync(ws.d_slot_ids_b, slot_ids + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            cuda_kernels::launch_gather_x_res_slots(ws.x_res, ws.d_slot_ids_b, ws.x_res_b, D, B, stream);
            for (uint32_t step = 0; step < num_steps; ++step) {
                cuda_kernels::launch_codi_bridge_batch(
                    ws.x_res_b, d_h_outer, is_rotated ? d_gamma_final : d_norm_w,
                    D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, B, stream);
                enqueue_all_layers_multislot(B);
            }
            cuda_kernels::launch_scatter_x_res_slots(ws.x_res_b, ws.d_slot_ids_b, ws.x_res, D, B, stream);
            cuda_kernels::launch_rmsnorm_batch(ws.x_res_b, d_norm_w, ws.x_norm_b, D, B, m.rms_norm_eps, stream);
            cuda_kernels::launch_gemm_batch(
                ws.x_norm_b, lm_head.data, lm_head.scales, lm_head.bias,
                ws.logits_b, V, D, B, lm_head.dtype, false, stream);
            cuda_kernels::launch_argmax_deterministic_batch(
                ws.logits_b, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, ws.d_verify_preds, V, B, stream);
            if (cudaMemcpyAsync(out_first_tokens + off, ws.d_verify_preds, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            off += static_cast<size_t>(B);
        }
        return true;
    }

    bool load_mtp(const char* path, std::string* err_out) {
        if (hibernated || !path) {
            if (err_out) *err_out = "Engine hibernated or null mtp_path";
            return false;
        }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            if (err_out) *err_out = std::string("Cannot open MTP file: ") + path;
            return false;
        }
        const size_t file_sz = static_cast<size_t>(ifs.tellg());
        if (file_sz < sizeof(CodiMtpHeader)) {
            if (err_out) *err_out = "MTP file too small";
            return false;
        }
        std::vector<uint8_t> buf(file_sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(file_sz))) {
            if (err_out) *err_out = "Failed to read MTP file";
            return false;
        }

        CodiMtpHeader hdr{};
        std::memcpy(&hdr, buf.data(), sizeof(hdr));
        const auto& m = file.manifest();
        if (std::memcmp(hdr.magic, "CODIMTP1", 8) != 0 || hdr.version != 1 ||
            hdr.hidden_size != m.hidden_size || hdr.inter_size == 0 || hdr.flags != 0) {
            if (err_out) *err_out = "Invalid CODIMTP1 header or hidden_size mismatch";
            return false;
        }

        auto align64 = [](size_t off) -> size_t { return (off + 63u) & ~size_t(63u); };
        const size_t D = hdr.hidden_size;
        const size_t I = hdr.inter_size;
        const size_t V = m.active_vocab_size;

        size_t off = align64(sizeof(CodiMtpHeader));
        const size_t sz_norm = D * sizeof(float);
        const size_t sz_fuse = D * (2 * D) * sizeof(uint16_t);
        const size_t sz_gu   = I * D * sizeof(uint16_t);
        const size_t sz_dn   = D * I * sizeof(uint16_t);

        size_t off_norm_h   = off; off = align64(off + sz_norm);
        size_t off_norm_e   = off; off = align64(off + sz_norm);
        size_t off_fc_fuse  = off; off = align64(off + sz_fuse);
        size_t off_norm_ffn = off; off = align64(off + sz_norm);
        size_t off_w_gate   = off; off = align64(off + sz_gu);
        size_t off_w_up     = off; off = align64(off + sz_gu);
        size_t off_w_down   = off; off = align64(off + sz_dn);
        size_t off_norm_out = off; size_t end_off = off + sz_norm;
        if (end_off > file_sz) {
            if (err_out) *err_out = "Truncated CODIMTP1 file";
            return false;
        }

        CUDA_CHECK(cudaSetDevice(device_index));
        release_mtp_resources();

        auto mtp_alloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
            mtp.allocs.push_back(p);
            return p;
        };
        auto mtp_upload = [&](size_t src_off, size_t bytes) -> void* {
            void* p = mtp_alloc(bytes);
            if (!p) return nullptr;
            if (cudaMemcpy(p, buf.data() + src_off, bytes, cudaMemcpyHostToDevice) != cudaSuccess) return nullptr;
            return p;
        };

        mtp.norm_h   = static_cast<float*>(mtp_upload(off_norm_h, sz_norm));
        mtp.norm_e   = static_cast<float*>(mtp_upload(off_norm_e, sz_norm));
        mtp.fc_fuse  = mtp_upload(off_fc_fuse, sz_fuse);
        mtp.norm_ffn = static_cast<float*>(mtp_upload(off_norm_ffn, sz_norm));
        mtp.w_gate   = mtp_upload(off_w_gate, sz_gu);
        mtp.w_up     = mtp_upload(off_w_up, sz_gu);
        mtp.w_down   = mtp_upload(off_w_down, sz_dn);
        mtp.norm_out = static_cast<float*>(mtp_upload(off_norm_out, sz_norm));

        mtp.h_cur        = static_cast<float*>(mtp_alloc(D * sizeof(float)));
        mtp.e            = static_cast<float*>(mtp_alloc(D * sizeof(float)));
        mtp.cat          = static_cast<float*>(mtp_alloc(2 * D * sizeof(float)));
        mtp.u            = static_cast<float*>(mtp_alloc(D * sizeof(float)));
        mtp.gate         = static_cast<float*>(mtp_alloc(I * sizeof(float)));
        mtp.up           = static_cast<float*>(mtp_alloc(I * sizeof(float)));
        mtp.act          = static_cast<float*>(mtp_alloc(I * sizeof(float)));
        mtp.logits       = static_cast<float*>(mtp_alloc(V * sizeof(float)));
        mtp.d_tok        = static_cast<uint32_t*>(mtp_alloc(sizeof(uint32_t)));
        mtp.d_out_tokens = static_cast<uint32_t*>(mtp_alloc(8 * sizeof(uint32_t)));

        if (!mtp.norm_h || !mtp.norm_e || !mtp.fc_fuse || !mtp.norm_ffn ||
            !mtp.w_gate || !mtp.w_up || !mtp.w_down || !mtp.norm_out ||
            !mtp.h_cur || !mtp.e || !mtp.cat || !mtp.u || !mtp.gate ||
            !mtp.up || !mtp.act || !mtp.logits || !mtp.d_tok || !mtp.d_out_tokens) {
            release_mtp_resources();
            if (err_out) *err_out = "CUDA allocation failed for MTP";
            return false;
        }
        mtp.hidden_size = hdr.hidden_size;
        mtp.inter_size  = hdr.inter_size;
        mtp.rms_eps     = (hdr.rms_eps > 0.0f) ? hdr.rms_eps : 1e-6f;
        mtp.loaded      = true;
        mtp_path_loaded = path;
        return true;
    }

    bool mtp_draft(uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens) {
        if (hibernated || !mtp.loaded || !out_draft_tokens || n_draft == 0 || n_draft > 8) return false;
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(mtp.hidden_size);
        const int I = static_cast<int>(mtp.inter_size);
        const int V = static_cast<int>(m.active_vocab_size);

        if (cudaMemcpyAsync(mtp.h_cur, ws.x_res, static_cast<size_t>(D) * sizeof(float),
                            cudaMemcpyDeviceToDevice, stream) != cudaSuccess) return false;
        if (cudaMemcpyAsync(mtp.d_tok, &cur_token_id, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;

        for (uint32_t d = 0; d < n_draft; ++d) {
            const uint32_t* tok_ptr = (d == 0) ? mtp.d_tok : (mtp.d_out_tokens + (d - 1));
            cuda_kernels::launch_embed_lookup(
                embed_tokens.data, embed_tokens.scales, embed_tokens.dtype,
                tok_ptr, d_orig_to_act, m.full_vocab_size, embed_fallback_act_id,
                mtp.e, D, stream);
            cuda_kernels::launch_rmsnorm(mtp.h_cur, mtp.norm_h, mtp.cat,     nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_rmsnorm(mtp.e,     mtp.norm_e, mtp.cat + D, nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_gemv(
                mtp.cat, nullptr, mtp.fc_fuse, nullptr, nullptr,
                mtp.h_cur, D, 2 * D, fmt::Dtype::W16_FP16, false, stream);
            cuda_kernels::launch_rmsnorm(mtp.h_cur, mtp.norm_ffn, mtp.u, nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_gemv(
                mtp.u, nullptr, mtp.w_gate, nullptr, nullptr,
                mtp.gate, I, D, fmt::Dtype::W16_FP16, false, stream);
            cuda_kernels::launch_gemv(
                mtp.u, nullptr, mtp.w_up, nullptr, nullptr,
                mtp.up, I, D, fmt::Dtype::W16_FP16, false, stream);
            cuda_kernels::launch_silu_mul(mtp.gate, mtp.up, mtp.act, I, stream);
            cuda_kernels::launch_gemv(
                mtp.act, nullptr, mtp.w_down, nullptr, nullptr,
                mtp.h_cur, D, I, fmt::Dtype::W16_FP16, true, stream);
            cuda_kernels::launch_rmsnorm(mtp.h_cur, mtp.norm_out, mtp.u, nullptr, D, mtp.rms_eps, stream);
            cuda_kernels::launch_gemv(
                mtp.u, nullptr, lm_head.data, lm_head.scales, lm_head.bias,
                mtp.logits, V, D, lm_head.dtype, false, stream);
            cuda_kernels::launch_argmax_deterministic(
                mtp.logits, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs, mtp.d_out_tokens + d, V, stream);
        }

        if (cudaMemcpyAsync(out_draft_tokens, mtp.d_out_tokens, static_cast<size_t>(n_draft) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool decode_batch(const uint32_t* slot_ids, const uint32_t* in_tokens, size_t batch_size, uint32_t* out_next_tokens) {
        if (hibernated || !slot_ids || !in_tokens || !out_next_tokens || batch_size == 0) return false;
        for (size_t i = 0; i < batch_size; ++i) {
            if (slot_ids[i] >= max_slots) return false;
        }
        cudaSetDevice(device_index);

        size_t off = 0;
        while (off < batch_size) {
            int B = static_cast<int>(std::min<size_t>(cuda_kernels::kPrefillTile, batch_size - off));
            if (!ensure_decode_batch_graph(B)) return false;
            if (cudaMemcpyAsync(ws.d_slot_ids_b, slot_ids + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(ws.d_in_tokens_b, in_tokens + off, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            if (cudaGraphLaunch(decode_batch_graph_execs[B], stream) != cudaSuccess) return false;
            if (cudaMemcpyAsync(out_next_tokens + off, ws.d_verify_preds, static_cast<size_t>(B) * sizeof(uint32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
            off += static_cast<size_t>(B);
        }
        return true;
    }

    bool verify_tokens_speculative(const uint32_t* draft_tokens, size_t n_draft,
                                   uint32_t* out_tokens, size_t* out_n_accepted) {
        if (hibernated || !draft_tokens || !out_tokens || !out_n_accepted) return false;
        if (n_draft == 0) {
            *out_n_accepted = 0;
            return true;
        }
        if (n_draft == 1) {
            if (!decode_step_graph(draft_tokens[0], &out_tokens[0])) return false;
            *out_n_accepted = 1;
            return true;
        }

        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);
        const int M = static_cast<int>(std::min<size_t>(n_draft, cuda_kernels::kPrefillTile));

        // 1-3. Ejecutar backup + forward batcheado + lm_head + argmax en CUDA Graph persistente (0 overhead de launch!)
        if (!ensure_verify_graph(M)) return false;
        if (cudaMemcpyAsync(ws.d_in_tokens_b, draft_tokens, static_cast<size_t>(M) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        if (cudaGraphLaunch(verify_graph_execs[M], stream) != cudaSuccess) return false;

        uint32_t preds[cuda_kernels::kPrefillTile];
        if (cudaMemcpyAsync(preds, ws.d_verify_preds, static_cast<size_t>(M) * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

        // 4. Verificación greedy exacta (100% lossless)
        size_t n_acc = 0;
        for (int k = 0; k < M; ++k) {
            out_tokens[k] = preds[k];
            n_acc = static_cast<size_t>(k + 1);
            if (k + 1 < M && preds[k] != draft_tokens[k + 1]) {
                break;
            }
        }
        *out_n_accepted = n_acc;

        // 5. Rollback ultra-rápido sin GEMMs ni QSA (<0.4 ms!) solo si n_acc < M:
        //    - QSA ya tiene las entradas KV exactas en [start_pos .. start_pos + n_acc - 1]: solo fijar cur_pos!
        //    - GDN restaura conv_state + S desde backup y re-ejecuta SOLO la recurrencia sobre bak_qkvz/bak_ab[0..n_acc-1]!
        if (static_cast<int>(n_acc) < M) {
            const int na = static_cast<int>(n_acc);
            cudaMemcpyAsync(ws.d_cur_pos, ws.d_pos_bak, sizeof(int32_t), cudaMemcpyDeviceToDevice, stream);
            cuda_kernels::launch_add_pos(ws.d_cur_pos, na, stream);
            for (uint32_t l = 0; l < m.num_layers; ++l) {
                if (!layers[l].is_full_attn) {
                    auto& lg = layers[l];
                    cudaMemcpyAsync(lg.gdn.conv_state, lg.gdn.bak_conv_state,
                                    lg.gdn.conv_state_bytes, cudaMemcpyDeviceToDevice, stream);
                    cudaMemcpyAsync(lg.gdn.recurrent_state, lg.gdn.bak_recurrent_state,
                                    lg.gdn.recurrent_state_bytes, cudaMemcpyDeviceToDevice, stream);
                    cuda_kernels::launch_gdn_fused_batch(
                        lg.gdn.bak_qkvz, lg.gdn.bak_ab,
                        lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w,
                        lg.gdn.conv_state, ws.conv_scratch_b, lg.gdn.recurrent_state, ws.gdn_out_b,
                        static_cast<int>(m.linear_num_key_heads), static_cast<int>(m.linear_num_value_heads),
                        static_cast<int>(m.linear_key_head_dim), static_cast<int>(m.linear_value_head_dim),
                        static_cast<int>(m.linear_conv_kernel_dim),
                        is_rotated ? static_cast<int>(had_out_block) : 0,
                        na, m.rms_norm_eps, stream);
                }
            }
            cudaMemcpyAsync(
                ws.x_res, ws.x_res_b + static_cast<size_t>(na - 1) * D,
                static_cast<size_t>(D) * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        }
        return true;
    }

    bool run_codi_steps_eager(uint32_t k) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        const auto& m = file.manifest();
        for (uint32_t step = 0; step < k; ++step) {
            cuda_kernels::launch_codi_bridge(
                ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                static_cast<int>(m.hidden_size), static_cast<int>(h_outer_dim),
                m.rms_norm_eps, is_rotated, stream);
            enqueue_all_layers();
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    bool run_codi_and_sample_graph(uint32_t k, uint32_t* out_tok) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        if (!ensure_codi_graph(k)) return false;
        if (cudaGraphLaunch(codi_graph_exec, stream) != cudaSuccess) return false;
        uint32_t tok = 0;
        if (cudaMemcpyAsync(&tok, ws.d_out_token, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (out_tok) *out_tok = tok;
        return true;
    }

    bool decode_step_graph(uint32_t in_tok, uint32_t* out_tok) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        if (!ensure_decode_graph()) return false;
        if (cudaMemcpyAsync(ws.d_in_token, &in_tok, sizeof(uint32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        if (cudaGraphLaunch(decode_graph_exec, stream) != cudaSuccess) return false;
        uint32_t tok = 0;
        if (cudaMemcpyAsync(&tok, ws.d_out_token, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (out_tok) *out_tok = tok;
        return true;
    }

    bool copy_logits(float* dst, size_t max_n, size_t* out_n) {
        const size_t n = std::min<size_t>(max_n, file.manifest().active_vocab_size);
        if (cudaMemcpyAsync(dst, ws.logits, n * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (out_n) *out_n = n;
        return true;
    }

    bool profile_one_step(codi_profile_breakdown_t* out) {
        if (hibernated) return false;
        cudaSetDevice(device_index);
        std::memset(out, 0, sizeof(*out));
        const auto& m = file.manifest();
        const int D = static_cast<int>(m.hidden_size);

        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);

        auto measure = [&](double& bucket, auto&& fn) {
            cudaEventRecord(e0, stream);
            fn();
            cudaEventRecord(e1, stream);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            bucket += ms;
        };

        auto gemv_bucket = [&](fmt::Dtype dt) -> double& {
            if (dt == fmt::Dtype::W4_SYM_G32 || dt == fmt::Dtype::W4_SYM_G64) return out->gemv_w4_ms;
            if (dt == fmt::Dtype::W8_SYM_PC) return out->gemv_w8_lm_ms;
            return out->gemv_fp16_ms;
        };

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            measure(out->rmsnorm_ms, [&]() {
                cuda_kernels::launch_rmsnorm(ws.x_res, lg.in_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);
            });
            if (!lg.is_full_attn) {
                measure(gemv_bucket(lg.gdn.w_qkvz.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.gdn.w_qkvz.data, lg.gdn.w_qkvz.scales, lg.gdn.w_qkvz.bias,
                        ws.proj_buf, static_cast<int>(lg.gdn.w_qkvz.out_f), D, lg.gdn.w_qkvz.dtype, false, stream);
                });
                measure(gemv_bucket(lg.gdn.w_ab.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.gdn.w_ab.data, lg.gdn.w_ab.scales, lg.gdn.w_ab.bias,
                        ws.ab_buf, static_cast<int>(lg.gdn.w_ab.out_f), D, lg.gdn.w_ab.dtype, false, stream);
                });
                measure(out->gdn_ms, [&]() {
                    cuda_kernels::launch_gdn_fused(ws.proj_buf, ws.ab_buf, lg.gdn.conv_w, lg.gdn.conv_b,
                        lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.norm_w, lg.gdn.conv_state, ws.conv_scratch,
                        lg.gdn.recurrent_state, ws.gdn_out, static_cast<int>(m.linear_num_key_heads),
                        static_cast<int>(m.linear_num_value_heads), static_cast<int>(m.linear_key_head_dim),
                        static_cast<int>(m.linear_value_head_dim), static_cast<int>(m.linear_conv_kernel_dim),
                        is_rotated ? static_cast<int>(had_out_block) : 0, m.rms_norm_eps, stream);
                });
                measure(gemv_bucket(lg.gdn.w_out.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.gdn_out, nullptr, lg.gdn.w_out.data, lg.gdn.w_out.scales, lg.gdn.w_out.bias,
                        ws.x_res, D, static_cast<int>(lg.gdn.w_out.in_f), lg.gdn.w_out.dtype, true, stream);
                });
            } else {
                measure(gemv_bucket(lg.attn.w_qkvg.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.attn.w_qkvg.data, lg.attn.w_qkvg.scales, lg.attn.w_qkvg.bias,
                        ws.proj_buf, static_cast<int>(lg.attn.w_qkvg.out_f), D, lg.attn.w_qkvg.dtype, false, stream);
                });
                measure(out->qsa_ms, [&]() {
                    cuda_kernels::launch_qsa_prep_write(ws.proj_buf, lg.attn.q_norm_w, lg.attn.k_norm_w, ws.d_cur_pos,
                        ws.d_slot_prefix_len, ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr, lg.attn.k_cache,
                        lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales, static_cast<int>(m.num_attention_heads),
                        static_cast<int>(m.num_key_value_heads), static_cast<int>(m.head_dim), m.attn_output_gate,
                        static_cast<int>(rotary_dim), m.rope_theta, m.rms_norm_eps, m.kv_int8_hadamard, stream);
                    cuda_kernels::launch_qsa_decode_and_reduce(ws.q_work, m.attn_output_gate ? ws.gate_buf : nullptr,
                        lg.attn.snap_k_cache, lg.attn.snap_k_scales, lg.attn.snap_v_cache, lg.attn.snap_v_scales,
                        lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales, ws.d_cur_pos,
                        ws.d_slot_prefix_len, ws.attn_part_o, ws.attn_part_ml, ws.attn_out,
                        static_cast<int>(m.num_attention_heads), static_cast<int>(m.num_key_value_heads),
                        static_cast<int>(m.head_dim), is_rotated ? static_cast<int>(had_o_block) : 0,
                        m.kv_int8_hadamard, stream);
                });
                measure(gemv_bucket(lg.attn.w_o.dtype), [&]() {
                    cuda_kernels::launch_gemv(ws.attn_out, nullptr, lg.attn.w_o.data, lg.attn.w_o.scales, lg.attn.w_o.bias,
                        ws.x_res, D, static_cast<int>(lg.attn.w_o.in_f), lg.attn.w_o.dtype, true, stream);
                });
            }
            measure(out->rmsnorm_ms, [&]() {
                cuda_kernels::launch_rmsnorm(ws.x_res, lg.post_norm_w, ws.x_norm, ws.x_norm_h2, D, m.rms_norm_eps, stream);
            });
            measure(gemv_bucket(lg.mlp.w_gate_up.dtype), [&]() {
                cuda_kernels::launch_gemv(ws.x_norm, ws.x_norm_h2, lg.mlp.w_gate_up.data, lg.mlp.w_gate_up.scales, lg.mlp.w_gate_up.bias,
                    ws.proj_buf, static_cast<int>(lg.mlp.w_gate_up.out_f), D, lg.mlp.w_gate_up.dtype, false, stream);
            });
            measure(out->mlp_act_ms, [&]() {
                cuda_kernels::launch_mlp_swiglu_had(ws.proj_buf, ws.mlp_act, static_cast<int>(m.intermediate_size),
                    is_rotated ? static_cast<int>(had_down_block) : 0, stream);
            });
            measure(gemv_bucket(lg.mlp.w_down.dtype), [&]() {
                cuda_kernels::launch_gemv(ws.mlp_act, nullptr, lg.mlp.w_down.data, lg.mlp.w_down.scales, lg.mlp.w_down.bias,
                    ws.x_res, D, static_cast<int>(lg.mlp.w_down.in_f), lg.mlp.w_down.dtype, true, stream);
            });
        }
        measure(out->codi_bridge_ms, [&]() {
            cuda_kernels::launch_codi_bridge(ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w, ws.d_cur_pos,
                D, static_cast<int>(h_outer_dim), m.rms_norm_eps, is_rotated, stream);
        });
        measure(out->rmsnorm_ms, [&]() {
            cuda_kernels::launch_rmsnorm(ws.x_res, d_norm_w, ws.x_norm, nullptr, D, m.rms_norm_eps, stream);
        });
        measure(out->gemv_w8_lm_ms, [&]() {
            cuda_kernels::launch_gemv(ws.x_norm, nullptr, lm_head.data, lm_head.scales, lm_head.bias,
                ws.logits, static_cast<int>(m.active_vocab_size), D, lm_head.dtype, false, stream);
            cuda_kernels::launch_argmax_deterministic(ws.logits, d_act_to_orig, ws.argmax_vals, ws.argmax_idxs,
                ws.d_out_token, static_cast<int>(m.active_vocab_size), stream);
        });

        out->total_ms = out->gemv_w4_ms + out->gemv_w8_lm_ms + out->gemv_fp16_ms +
                        out->gdn_ms + out->qsa_ms + out->mlp_act_ms + out->rmsnorm_ms + out->codi_bridge_ms;
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return true;
    }
};

// ---------------------------------------------------------------------------
// Implementación de codi::Engine
// ---------------------------------------------------------------------------

Engine::Engine(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Engine::~Engine() = default;
Engine::Engine(Engine&&) noexcept = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

std::unique_ptr<Engine> Engine::open(const EngineConfig& cfg, std::string* err_out) {
    auto impl = std::make_unique<Impl>();
    impl->cfg = cfg;
    impl->device_index = cfg.device_index;
    if (!impl->file.open(cfg.model_path, true, err_out)) {
        return nullptr;
    }
    if (!impl->init_gpu(err_out)) {
        return nullptr;
    }
    return std::unique_ptr<Engine>(new Engine(std::move(impl)));
}

BackendKind Engine::active_backend() const noexcept { return BackendKind::CudaPtx; }
bool Engine::has_vision() const noexcept { return (impl_->file.header().flags & fmt::FLAG_HAS_MMPROJ) != 0; }
bool Engine::is_processing() const noexcept { return impl_->processing.load(); }

EngineMetrics Engine::metrics() const noexcept {
    const auto& m = impl_->file.manifest();
    EngineMetrics out{};
    out.mmap_bytes = impl_->file.file_size();
    out.vram_weights_bytes = impl_->vram_weights_bytes;
    out.vram_state_bytes = impl_->vram_state_bytes;
    out.active_vocab_size = m.active_vocab_size;
    out.full_vocab_size = m.full_vocab_size;
    out.num_layers = m.num_layers;
    out.codi_k = m.codi_k;
    return out;
}

void Engine::hibernate() {
    if (!impl_->hibernated) {
        impl_->release_gpu_resources();
        impl_->hibernated = true;
    }
}

bool Engine::wake(std::string* err_out) {
    if (!impl_->hibernated) return true;
    return impl_->init_gpu(err_out);
}

bool Engine::is_hibernated() const noexcept { return impl_->hibernated; }

bool Engine::reset_session(bool restore_prefix_snapshot) {
    return impl_->reset_session(restore_prefix_snapshot);
}

bool Engine::prefill(std::span<const uint32_t> token_ids) {
    return impl_->prefill_tokens(token_ids.data(), token_ids.size());
}

bool Engine::step_codi(uint32_t num_steps) {
    return impl_->run_codi_steps_eager(num_steps);
}

uint32_t Engine::decode(const SamplingParams& /*params*/) {
    impl_->enqueue_lm_head_and_argmax();
    uint32_t tok = 0;
    cudaMemcpyAsync(&tok, impl_->ws.d_out_token, sizeof(uint32_t), cudaMemcpyDeviceToHost, impl_->stream);
    cudaStreamSynchronize(impl_->stream);
    return tok;
}

TurnStats Engine::generate(std::string_view /*formatted_prompt*/,
                           const SamplingParams& /*params*/,
                           const std::function<bool(std::string_view, uint32_t)>& /*on_token*/) {
    // Tokenizer BPE completo + streaming HTTP llegan en Fase 4
    return TurnStats{};
}

std::vector<float> Engine::eval_logits_for_test(std::span<const uint32_t> prompt_ids, bool run_codi) {
    impl_->processing.store(true);
    impl_->reset_session(false);
    impl_->prefill_tokens(prompt_ids.data(), prompt_ids.size());
    uint32_t k = run_codi ? impl_->file.manifest().codi_k : 0;
    uint32_t tok = 0;
    impl_->run_codi_and_sample_graph(k, &tok);
    std::vector<float> out(impl_->file.manifest().active_vocab_size);
    size_t written = 0;
    impl_->copy_logits(out.data(), out.size(), &written);
    impl_->processing.store(false);
    return out;
}

} // namespace codi

// ---------------------------------------------------------------------------
// ABI C (include/codi/c_api.h)
// ---------------------------------------------------------------------------

// Acceso amigo vía helper interno para evitar exponer Engine::Impl en el header público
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

bool CapiBridge::run_codi_graph(Engine& e, uint32_t k, uint32_t* out_tok) {
    return e.impl_->run_codi_and_sample_graph(k, out_tok);
}
bool CapiBridge::decode_step_graph(Engine& e, uint32_t in_tok, uint32_t* out_tok) {
    return e.impl_->decode_step_graph(in_tok, out_tok);
}
size_t CapiBridge::copy_last_logits(Engine& e, float* out, size_t max_n) {
    size_t n = 0;
    if (!e.impl_->copy_logits(out, max_n, &n)) return 0;
    return n;
}
void CapiBridge::fill_info(Engine& e, codi_model_info_t* info) {
    const auto& m = e.impl_->file.manifest();
    info->hidden_size = m.hidden_size;
    info->intermediate_size = m.intermediate_size;
    info->num_layers = m.num_layers;
    info->active_vocab_size = m.active_vocab_size;
    info->full_vocab_size = m.full_vocab_size;
    info->codi_k = m.codi_k;
    info->has_prefix_snapshot = e.impl_->has_prefix_snapshot ? 1u : 0u;
    info->prefix_num_tokens = m.prefix_num_tokens;
    info->mmap_bytes = e.impl_->file.file_size();
    info->vram_weights_bytes = e.impl_->vram_weights_bytes;
    info->vram_state_bytes = e.impl_->vram_state_bytes;
}
size_t CapiBridge::eval_logits(Engine& e, const uint32_t* ids, size_t n, int run_codi,
                               int use_prefix_snap, float* out, size_t max_n) {
    e.impl_->processing.store(true);
    if (!e.impl_->reset_session(use_prefix_snap != 0)) { e.impl_->processing.store(false); return 0; }
    if (n > 0 && !e.impl_->prefill_tokens(ids, n)) { e.impl_->processing.store(false); return 0; }
    uint32_t k = (run_codi != 0) ? e.impl_->file.manifest().codi_k : 0;
    uint32_t tok = 0;
    if (!e.impl_->run_codi_and_sample_graph(k, &tok)) { e.impl_->processing.store(false); return 0; }
    size_t written = 0;
    e.impl_->copy_logits(out, max_n, &written);
    e.impl_->processing.store(false);
    return written;
}
bool CapiBridge::profile_step(Engine& e, codi_profile_breakdown_t* out_prof) {
    return e.impl_->profile_one_step(out_prof);
}
bool CapiBridge::verify_tokens(Engine& e, const uint32_t* draft, size_t n_draft,
                               uint32_t* out_tokens, size_t* out_n_accepted) {
    return e.impl_->verify_tokens_speculative(draft, n_draft, out_tokens, out_n_accepted);
}
bool CapiBridge::set_max_slots(Engine& e, uint32_t max_slots) {
    return e.impl_->set_max_slots(max_slots);
}
uint32_t CapiBridge::get_max_slots(Engine& e) {
    return e.impl_->max_slots;
}
bool CapiBridge::reset_slot(Engine& e, uint32_t slot_id, int restore_prefix_snapshot) {
    return e.impl_->reset_slot(slot_id, restore_prefix_snapshot != 0);
}
bool CapiBridge::prefill_slot(Engine& e, uint32_t slot_id, const uint32_t* token_ids, size_t num_tokens) {
    return e.impl_->prefill_slot(slot_id, token_ids, num_tokens);
}
bool CapiBridge::run_codi_batch(Engine& e, const uint32_t* slot_ids, size_t batch_size,
                                uint32_t num_steps, uint32_t* out_first_tokens) {
    return e.impl_->run_codi_batch(slot_ids, batch_size, num_steps, out_first_tokens);
}
bool CapiBridge::decode_batch(Engine& e, const uint32_t* slot_ids, const uint32_t* in_tokens,
                              size_t batch_size, uint32_t* out_next_tokens) {
    return e.impl_->decode_batch(slot_ids, in_tokens, batch_size, out_next_tokens);
}
bool CapiBridge::load_mtp(Engine& e, const char* mtp_path, std::string* err_out) {
    return e.impl_->load_mtp(mtp_path, err_out);
}
bool CapiBridge::has_mtp(Engine& e) {
    return e.impl_->mtp.loaded;
}
bool CapiBridge::mtp_draft(Engine& e, uint32_t cur_token_id, uint32_t n_draft, uint32_t* out_draft_tokens) {
    return e.impl_->mtp_draft(cur_token_id, n_draft, out_draft_tokens);
}
} // namespace codi
