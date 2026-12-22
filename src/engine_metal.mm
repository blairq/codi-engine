// src/engine_metal.mm — Runtime Objective-C++ Apple Silicon Metal (MSL 3.0+) para codi-engine
// Zero-Copy Unified Memory (newBufferWithBytesNoCopy sobre .bacodi alineado a 16 KB),
// 1 MTLCommandBuffer por paso CODI K=4 / decode / prefill / verify_tokens lossless.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine_metal.hpp"
#include "bacodi_mmap.hpp"
#include "codi/c_api.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace codi::metal_backend {
namespace {

constexpr uint32_t kQsaNumSplits = 32;
constexpr uint32_t kArgmaxBlocks = 64;
constexpr uint32_t kMaxBatch     = 16;

// Parameter structs matching kernels/metal/codi_kernels.metal 1:1
struct EmbedParams {
    uint32_t hidden_size;
    uint32_t mode;
    uint32_t is_pruned;
    uint32_t num_rows;
    uint32_t full_vocab_size;
    uint32_t batch_size;
};

struct RmsNormParams {
    uint32_t hidden_size;
    float    eps;
    uint32_t has_weight;
    uint32_t batch_size;
};

struct GemvW4Params {
    uint32_t out_f;
    uint32_t in_f;
    uint32_t group_size;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t batch_size;
};

struct FusedRmsW4Params {
    uint32_t out_f;
    uint32_t in_f;
    uint32_t group_size;
    uint32_t has_norm_w;
    uint32_t has_bias;
    uint32_t add_residual;
    float    eps;
};

struct GemvW8Params {
    uint32_t out_f;
    uint32_t in_f;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t batch_size;
};

struct GemvFpParams {
    uint32_t out_f;
    uint32_t in_f;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t batch_size;
};

struct GemvLloydParams {
    uint32_t out_f;
    uint32_t in_f;
    uint32_t bits;
    uint32_t has_bias;
    uint32_t add_residual;
    uint32_t batch_size;
};

struct GdnConvParams {
    uint32_t conv_dim;
    uint32_t conv_k;
    uint32_t has_bias;
    uint32_t batch_size;
    uint32_t qkvz_stride;
};

struct GdnDeltaParams {
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_k_dim;
    uint32_t head_v_dim;
    uint32_t batch_size;
    uint32_t conv_dim;
    uint32_t ab_stride;
};

struct GdnNormParams {
    uint32_t head_v_dim;
    uint32_t num_v_heads;
    uint32_t z_offset;
    uint32_t qkvz_stride;
    uint32_t had_out_block;
    float    eps;
    uint32_t batch_size;
};

struct QsaPrepParams {
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t attn_output_gate;
    uint32_t rotary_dim;
    float    rope_theta;
    float    eps;
    uint32_t kv_int8;
    uint32_t batch_size;
    uint32_t qkvg_stride;
};

struct QsaDecodeParams {
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    uint32_t kv_int8;
    uint32_t batch_size;
};

struct QsaReduceParams {
    uint32_t num_q_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    uint32_t has_gate;
    uint32_t had_o_block;
    uint32_t kv_int8;
    uint32_t batch_size;
};

struct MlpParams {
    uint32_t blk;
    uint32_t intermediate_size;
    uint32_t do_hadamard;
    uint32_t batch_size;
};

struct CodiBridgeParams {
    uint32_t hidden_size;
    uint32_t h_outer_dim;
    float    eps;
    uint32_t is_rotated;
    uint32_t has_gamma;
};

struct Argmax1Params {
    uint32_t vocab_size;
    uint32_t num_blocks;
    uint32_t batch_size;
};

struct Argmax2Params {
    uint32_t num_blocks;
    uint32_t has_act_to_orig;
    uint32_t batch_size;
};

static float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

static uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

// Canonical E8P 256x8 FP16 codebook (identical to tools/build_vulkan.py & e8_codebook.cuh)
static std::array<uint32_t, 256 * 4> generate_e8_codebook_u32() {
    std::vector<std::array<float, 8>> vecs;
    vecs.reserve(256);
    auto push_v = [&](const std::array<float, 8>& v) { vecs.push_back(v); };

    push_v({0, 0, 0, 0, 0, 0, 0, 0});
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j) {
            std::array<float, 8> v{};
            v[i] = 1.0f; v[j] = 1.0f;
            push_v(v);
        }
    push_v({0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f});
    for (int i = 0; i < 8; ++i) {
        std::array<float, 8> v{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        v[i] = 1.5f;
        push_v(v);
    }
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j) {
            std::array<float, 8> v{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
            v[i] = 1.5f; v[j] = 1.5f;
            push_v(v);
        }
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j)
            for (int k = j + 1; k < 8; ++k) {
                std::array<float, 8> v{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
                v[i] = 1.5f; v[j] = 1.5f; v[k] = 1.5f;
                push_v(v);
            }
    for (int i = 0; i < 8; ++i) {
        std::array<float, 8> v{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        v[i] = 2.5f;
        push_v(v);
    }
    for (int i = 0; i < 8; ++i)
        for (int j = i + 1; j < 8; ++j)
            for (int k = j + 1; k < 8; ++k)
                for (int l = k + 1; l < 8; ++l) {
                    std::array<float, 8> v{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
                    v[i] = 1.5f; v[j] = 1.5f; v[k] = 1.5f; v[l] = 1.5f;
                    push_v(v);
                }
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 8; ++j) {
            if (i == j) continue;
            std::array<float, 8> v{0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
            v[i] = 2.5f; v[j] = 1.5f;
            push_v(v);
        }

    std::array<uint32_t, 256 * 4> out{};
    for (size_t r = 0; r < 256 && r < vecs.size(); ++r) {
        for (size_t p = 0; p < 4; ++p) {
            uint16_t h0 = fp32_to_fp16(vecs[r][p * 2 + 0]);
            uint16_t h1 = fp32_to_fp16(vecs[r][p * 2 + 1]);
            out[r * 4 + p] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
    }
    return out;
}

struct MtlSlice {
    id<MTLBuffer> buf = nil;
    NSUInteger    off = 0;
    NSUInteger    len = 0;
    bool valid() const noexcept { return buf != nil && len > 0; }
};

struct MtlTensor {
    MtlSlice   data;
    MtlSlice   scales;
    MtlSlice   bias;
    fmt::Dtype dtype = fmt::Dtype::FP32;
    uint32_t   out_f = 0;
    uint32_t   in_f  = 0;
};

struct GdnLayerMtl {
    MtlTensor w_qkvz;
    MtlTensor w_ab;
    MtlTensor w_out;
    MtlSlice  conv_w;
    MtlSlice  conv_b;
    MtlSlice  A_log;
    MtlSlice  dt_bias;
    MtlSlice  norm_w;

    id<MTLBuffer> conv_state      = nil;
    id<MTLBuffer> recurrent_state = nil;
    MtlSlice      snap_conv_state;
    MtlSlice      snap_recurrent_state;

    // Lazy rollback buffers for codi_engine_verify_tokens (M > 1)
    id<MTLBuffer> conv_state_bak      = nil;
    id<MTLBuffer> recurrent_state_bak = nil;
    id<MTLBuffer> verify_qkvz         = nil;
    id<MTLBuffer> verify_ab           = nil;
};

struct AttnLayerMtl {
    MtlTensor w_qkvg;
    MtlTensor w_o;
    MtlSlice  q_norm_w;
    MtlSlice  k_norm_w;

    id<MTLBuffer> k_cache  = nil;
    id<MTLBuffer> v_cache  = nil;
    id<MTLBuffer> k_scales = nil;
    id<MTLBuffer> v_scales = nil;

    MtlSlice      snap_k_cache;
    MtlSlice      snap_v_cache;
    id<MTLBuffer> snap_k_scales = nil;
    id<MTLBuffer> snap_v_scales = nil;
};

struct MlpLayerMtl {
    MtlTensor w_gate_up;
    MtlTensor w_down;
};

struct LayerMtl {
    bool      is_full_attn = false;
    MtlSlice  in_norm_w;
    MtlSlice  post_norm_w;
    GdnLayerMtl  gdn;
    AttnLayerMtl attn;
    MlpLayerMtl  mlp;
};

struct WorkspaceMtl {
    id<MTLBuffer> x_res        = nil;
    id<MTLBuffer> x_norm       = nil;
    id<MTLBuffer> proj_buf     = nil;
    id<MTLBuffer> ab_buf       = nil;
    id<MTLBuffer> conv_scratch = nil;
    id<MTLBuffer> gdn_out      = nil;
    id<MTLBuffer> q_work       = nil;
    id<MTLBuffer> gate_buf     = nil;
    id<MTLBuffer> attn_part_o  = nil;
    id<MTLBuffer> attn_part_ml = nil;
    id<MTLBuffer> attn_out     = nil;
    id<MTLBuffer> mlp_act      = nil;
    id<MTLBuffer> logits       = nil;
    id<MTLBuffer> argmax_vals  = nil;
    id<MTLBuffer> argmax_idxs  = nil;
    id<MTLBuffer> d_cur_pos    = nil;
    id<MTLBuffer> d_in_tokens  = nil;
    id<MTLBuffer> d_out_tokens = nil;
    id<MTLBuffer> dummy        = nil;
};

static void copy_err(const std::string& msg, char* buf, size_t cap) {
    if (!buf || cap == 0) return;
    size_t n = msg.size() < (cap - 1) ? msg.size() : (cap - 1);
    std::memcpy(buf, msg.data(), n);
    buf[n] = '\0';
}

static std::string get_dylib_dir() {
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void*>(&codi_engine_open), &dli) != 0 && dli.dli_fname) {
        std::string p(dli.dli_fname);
        size_t pos = p.find_last_of('/');
        if (pos != std::string::npos) return p.substr(0, pos);
    }
    return ".";
}

} // namespace

class MetalEngine {
public:
    BacodiMmap  file;
    std::string model_path;
    int32_t     requested_device_index = -1;

    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;

    // Zero-copy mmap buffer (16 KB aligned)
    id<MTLBuffer> mmap_buf = nil;
    bool          zero_copy_active = false;

    // Pipelines
    id<MTLComputePipelineState> p_embed          = nil;
    id<MTLComputePipelineState> p_rmsnorm        = nil;
    id<MTLComputePipelineState> p_fused_rms_w4   = nil;
    id<MTLComputePipelineState> p_w4_matvec      = nil;
    id<MTLComputePipelineState> p_w4_gemm_batch  = nil;
    id<MTLComputePipelineState> p_w4_gemm_sg     = nil;
    id<MTLComputePipelineState> p_w2_e8_matvec   = nil;
    id<MTLComputePipelineState> p_w2_e8_batch    = nil;
    id<MTLComputePipelineState> p_w3_lloyd       = nil;
    id<MTLComputePipelineState> p_w8_matvec      = nil;
    id<MTLComputePipelineState> p_w8_gemm_sg     = nil;
    id<MTLComputePipelineState> p_w8_gemm_batch  = nil;
    id<MTLComputePipelineState> p_w16_matvec     = nil;
    id<MTLComputePipelineState> p_fp32_matvec    = nil;
    id<MTLComputePipelineState> p_gdn_conv       = nil;
    id<MTLComputePipelineState> p_gdn_delta      = nil;
    id<MTLComputePipelineState> p_gdn_norm       = nil;
    id<MTLComputePipelineState> p_qsa_prep       = nil;
    id<MTLComputePipelineState> p_qsa_decode     = nil;
    id<MTLComputePipelineState> p_qsa_reduce     = nil;
    id<MTLComputePipelineState> p_mlp            = nil;
    id<MTLComputePipelineState> p_codi_bridge    = nil;
    id<MTLComputePipelineState> p_argmax1        = nil;
    id<MTLComputePipelineState> p_argmax2        = nil;
    id<MTLComputePipelineState> p_inc_pos        = nil;

    // Model tensors & metadata
    std::vector<LayerMtl> layers;
    MtlTensor     embed_tokens;
    MtlTensor     lm_head;
    MtlSlice      d_norm_w;
    id<MTLBuffer> d_h_outer     = nil;
    id<MTLBuffer> d_gamma_final = nil;
    id<MTLBuffer> d_act_to_orig = nil;
    id<MTLBuffer> d_orig_to_act = nil;
    id<MTLBuffer> d_e8_cb       = nil;
    bool          embed_is_pruned = false;

    WorkspaceMtl ws{};
    bool verify_buffers_ready = false;

    uint64_t vram_weights_bytes = 0;
    uint64_t vram_state_bytes   = 0;

    bool     is_rotated          = false;
    bool     has_pruned_lm_head  = false;
    bool     has_prefix_snapshot = false;
    uint32_t max_ctx             = 4096;
    uint32_t had_down_block      = 0;
    uint32_t had_o_block         = 0;
    uint32_t had_out_block       = 0;
    uint32_t h_outer_dim         = 0;
    uint32_t rotary_dim          = 0;
    bool     hibernated          = false;
    std::atomic<bool> processing{false};

    ~MetalEngine() {
        release_gpu_resources();
    }

    id<MTLBuffer> alloc_shared(size_t bytes, bool count_as_state = true) {
        if (bytes == 0) bytes = 16;
        id<MTLBuffer> b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (b != nil) {
            std::memset(b.contents, 0, bytes);
            if (count_as_state) vram_state_bytes += bytes;
            else                vram_weights_bytes += bytes;
        }
        return b;
    }

    id<MTLBuffer> upload_shared(const void* src, size_t bytes, bool count_as_state = false) {
        if (bytes == 0) return nil;
        id<MTLBuffer> b = [device newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
        if (b != nil) {
            if (count_as_state) vram_state_bytes += bytes;
            else                vram_weights_bytes += bytes;
        }
        return b;
    }

    MtlSlice slice_tensor_entry(const fmt::TensorEntry& te, bool count_as_state = false) {
        if (zero_copy_active && mmap_buf != nil) {
            if (count_as_state) vram_state_bytes += te.data_bytes;
            else                vram_weights_bytes += te.data_bytes;
            return MtlSlice{mmap_buf, static_cast<NSUInteger>(te.data_offset), static_cast<NSUInteger>(te.data_bytes)};
        }
        id<MTLBuffer> b = upload_shared(file.tensor_data(te), te.data_bytes, count_as_state);
        return MtlSlice{b, 0, static_cast<NSUInteger>(te.data_bytes)};
    }

    bool bind_named_tensor(const std::string& name, MtlTensor& out, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (err_out) *err_out = "Missing tensor in .bacodi: " + name;
            return false;
        }
        out.dtype = te->dtype;
        out.out_f = te->shape[0];
        out.in_f  = (te->ndim >= 2) ? te->shape[1] : 1;
        out.data  = slice_tensor_entry(*te, false);
        if (!out.data.valid()) {
            if (err_out) *err_out = "Failed to bind tensor buffer: " + name;
            return false;
        }
        const auto* se = file.find_scale_tensor(*te);
        if (se) {
            out.scales = slice_tensor_entry(*se, false);
            if (!out.scales.valid()) {
                if (err_out) *err_out = "Failed to bind scale buffer: " + name;
                return false;
            }
        }
        const auto* be = file.find_tensor(name + ".bias");
        if (be) {
            out.bias = slice_tensor_entry(*be, false);
            if (!out.bias.valid()) {
                if (err_out) *err_out = "Failed to bind bias buffer: " + name;
                return false;
            }
        }
        return true;
    }

    MtlSlice bind_f32_opt(const std::string& name, bool required, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (required && err_out) *err_out = "Missing f32 tensor: " + name;
            return {};
        }
        return slice_tensor_entry(*te, false);
    }

    id<MTLComputePipelineState> make_pipeline(const char* fn_name, std::string* err_out) {
        NSString* ns_name = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> fn = [lib newFunctionWithName:ns_name];
        if (fn == nil) {
            if (err_out) *err_out = std::string("Metal function not found: ") + fn_name;
            return nil;
        }
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (pso == nil) {
            if (err_out) {
                std::string detail = err ? std::string([[err localizedDescription] UTF8String]) : "unknown error";
                *err_out = std::string("Pipeline creation failed for ") + fn_name + ": " + detail;
            }
            return nil;
        }
        return pso;
    }

    bool load_metal_library(std::string* err_out) {
        std::string dylib_dir = get_dylib_dir();
        std::vector<std::string> lib_candidates;
        if (const char* env_lib = std::getenv("CODI_METAL_LIB"); env_lib && env_lib[0] != '\0') {
            lib_candidates.emplace_back(env_lib);
        }
        lib_candidates.push_back(dylib_dir + "/codi_kernels.metallib");
        lib_candidates.push_back(dylib_dir + "/../build-metal/codi_kernels.metallib");
        lib_candidates.push_back("build-metal/codi_kernels.metallib");

        NSFileManager* fm = [NSFileManager defaultManager];
        for (const auto& cand : lib_candidates) {
            NSString* path = [NSString stringWithUTF8String:cand.c_str()];
            if ([fm fileExistsAtPath:path]) {
                NSError* err = nil;
                NSURL* url = [NSURL fileURLWithPath:path];
                lib = [device newLibraryWithURL:url error:&err];
                if (lib != nil) return true;
            }
        }

        // Automatic fallback: runtime compilation from codi_kernels.metal
        std::vector<std::string> src_candidates;
        if (const char* env_src = std::getenv("CODI_METAL_SRC"); env_src && env_src[0] != '\0') {
            src_candidates.emplace_back(env_src);
        }
        src_candidates.push_back(dylib_dir + "/codi_kernels.metal");
        src_candidates.push_back(dylib_dir + "/../kernels/metal/codi_kernels.metal");
        src_candidates.push_back("kernels/metal/codi_kernels.metal");

        for (const auto& cand : src_candidates) {
            NSString* path = [NSString stringWithUTF8String:cand.c_str()];
            if ([fm fileExistsAtPath:path]) {
                NSError* err = nil;
                NSString* src = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&err];
                if (src == nil) continue;
                MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
                opts.fastMathEnabled = YES;
                if (@available(macOS 13.0, *)) {
                    opts.languageVersion = MTLLanguageVersion3_0;
                }
                lib = [device newLibraryWithSource:src options:opts error:&err];
                if (lib != nil) return true;
                if (err_out && err != nil) {
                    *err_out = std::string("Runtime MSL compile failed: ") + [[err localizedDescription] UTF8String];
                }
                return false;
            }
        }

        if (err_out) {
            *err_out = "Could not find codi_kernels.metallib or kernels/metal/codi_kernels.metal";
        }
        return false;
    }

    bool init_gpu(std::string* err_out) {
        @autoreleasepool {
            // 1. Select Metal device
            NSArray<id<MTLDevice>>* all_devs = MTLCopyAllDevices();
            if (all_devs.count == 0) {
                device = MTLCreateSystemDefaultDevice();
            } else if (requested_device_index >= 0 &&
                       static_cast<NSUInteger>(requested_device_index) < all_devs.count) {
                device = all_devs[static_cast<NSUInteger>(requested_device_index)];
            } else {
                device = MTLCreateSystemDefaultDevice();
                if (device == nil) device = all_devs[0];
            }
            if (device == nil) {
                if (err_out) *err_out = "No Metal GPU device available";
                return false;
            }

            queue = [device newCommandQueue];
            if (queue == nil) {
                if (err_out) *err_out = "Failed to create MTLCommandQueue";
                return false;
            }

            // 2. Load .metallib (or JIT fallback from .metal)
            if (!load_metal_library(err_out)) return false;

            // 3. Create compute pipelines
            p_embed         = make_pipeline("embed_lookup", err_out);             if (!p_embed) return false;
            p_rmsnorm       = make_pipeline("rmsnorm", err_out);                  if (!p_rmsnorm) return false;
            p_fused_rms_w4  = make_pipeline("rmsnorm_hadamard_w4_matvec", err_out); if (!p_fused_rms_w4) return false;
            p_w4_matvec     = make_pipeline("w4_matvec", err_out);                if (!p_w4_matvec) return false;
            p_w4_gemm_batch = make_pipeline("w4_gemm_batch", err_out);            if (!p_w4_gemm_batch) return false;
            p_w4_gemm_sg    = make_pipeline("w4_gemm_simdgroup", err_out);        if (!p_w4_gemm_sg) return false;
            p_w2_e8_matvec  = make_pipeline("w2_e8_matvec", err_out);             if (!p_w2_e8_matvec) return false;
            p_w2_e8_batch   = make_pipeline("w2_e8_gemm_batch", err_out);         if (!p_w2_e8_batch) return false;
            p_w3_lloyd      = make_pipeline("w3_lloyd_matvec", err_out);          if (!p_w3_lloyd) return false;
            p_w8_matvec     = make_pipeline("w8_matvec", err_out);                if (!p_w8_matvec) return false;
            p_w8_gemm_sg    = make_pipeline("w8_gemm_simdgroup", err_out);        if (!p_w8_gemm_sg) return false;
            p_w8_gemm_batch = make_pipeline("w8_gemm_batch", err_out);            if (!p_w8_gemm_batch) return false;
            p_w16_matvec    = make_pipeline("w16_matvec", err_out);               if (!p_w16_matvec) return false;
            p_fp32_matvec   = make_pipeline("fp32_matvec", err_out);              if (!p_fp32_matvec) return false;
            p_gdn_conv      = make_pipeline("gdn_conv1d_silu", err_out);          if (!p_gdn_conv) return false;
            p_gdn_delta     = make_pipeline("gdn_delta", err_out);                if (!p_gdn_delta) return false;
            p_gdn_norm      = make_pipeline("gdn_norm_gate_had", err_out);        if (!p_gdn_norm) return false;
            p_qsa_prep      = make_pipeline("qsa_prep_write", err_out);           if (!p_qsa_prep) return false;
            p_qsa_decode    = make_pipeline("qsa_decode_splitk", err_out);        if (!p_qsa_decode) return false;
            p_qsa_reduce    = make_pipeline("qsa_reduce_gate_had", err_out);      if (!p_qsa_reduce) return false;
            p_mlp           = make_pipeline("swiglu_hadamard", err_out);          if (!p_mlp) return false;
            p_codi_bridge   = make_pipeline("codi_bridge", err_out);              if (!p_codi_bridge) return false;
            p_argmax1       = make_pipeline("argmax_logits_stage1", err_out);     if (!p_argmax1) return false;
            p_argmax2       = make_pipeline("argmax_logits_stage2", err_out);     if (!p_argmax2) return false;
            p_inc_pos       = make_pipeline("increment_pos", err_out);            if (!p_inc_pos) return false;

            // 4. Zero-Copy Unified Memory mapping of the 16 KB-aligned .bacodi file
            zero_copy_active = false;
            mmap_buf = nil;
            const uint8_t* base = file.base_ptr();
            const uint64_t fsz  = file.file_size();
            const size_t page_sz = static_cast<size_t>(getpagesize());
            const size_t aligned_fsz = (static_cast<size_t>(fsz) + page_sz - 1) & ~(page_sz - 1);
            if (base != nullptr &&
                (reinterpret_cast<uintptr_t>(base) % page_sz) == 0 &&
                aligned_fsz <= static_cast<size_t>(device.maxBufferLength)) {
                mmap_buf = [device newBufferWithBytesNoCopy:const_cast<uint8_t*>(base)
                                                     length:aligned_fsz
                                                    options:MTLResourceStorageModeShared
                                                deallocator:nil];
                if (mmap_buf != nil) {
                    zero_copy_active = true;
                }
            }

            // 5. Parse manifest & flags
            const auto& m = file.manifest();
            const uint32_t flags = file.header().flags;
            is_rotated          = (flags & fmt::FLAG_HADAMARD_ROTATED) != 0;
            has_pruned_lm_head  = (flags & fmt::FLAG_PRUNED_LM_HEAD) != 0;
            has_prefix_snapshot = (flags & fmt::FLAG_HAS_PREFIX_SNAP) != 0;

            max_ctx = std::max<uint32_t>(4096u, m.prefix_num_tokens + 1024u);
            if (max_ctx > 32768u) max_ctx = 32768u;
            rotary_dim = static_cast<uint32_t>(static_cast<float>(m.head_dim) * m.partial_rotary_factor + 0.5f);

            // 6. Upload 4 KB canonical E8P codebook
            auto e8_cb = generate_e8_codebook_u32();
            d_e8_cb = upload_shared(e8_cb.data(), e8_cb.size() * sizeof(uint32_t), false);
            if (!d_e8_cb) {
                if (err_out) *err_out = "Failed to allocate E8 codebook buffer";
                return false;
            }

            // 7. Hadamard / CODI bridge arrays
            if (file.has_hadamard()) {
                const auto& hd = file.hadamard();
                had_down_block = hd.meta.had_down_block;
                had_o_block    = hd.meta.had_o_block;
                had_out_block  = hd.meta.had_out_block;
                h_outer_dim    = hd.meta.h_outer_dim;
                if (!hd.h_outer.empty()) {
                    d_h_outer = upload_shared(hd.h_outer.data(), hd.h_outer.size() * sizeof(float), false);
                }
                if (!hd.gamma_final.empty()) {
                    d_gamma_final = upload_shared(hd.gamma_final.data(), hd.gamma_final.size() * sizeof(float), false);
                }
            }

            if (file.has_vocab()) {
                const auto& v = file.vocab();
                if (has_pruned_lm_head && !v.act_to_orig.empty()) {
                    d_act_to_orig = upload_shared(v.act_to_orig.data(), v.act_to_orig.size() * sizeof(uint32_t), false);
                }
                if (!v.orig_to_act.empty()) {
                    d_orig_to_act = upload_shared(v.orig_to_act.data(), v.orig_to_act.size() * sizeof(int32_t), false);
                }
            }

            // 8. Global weights
            if (!bind_named_tensor("embed_tokens", embed_tokens, err_out)) return false;
            embed_is_pruned = (embed_tokens.out_f < m.full_vocab_size) && (d_orig_to_act != nil);
            if (!bind_named_tensor("lm_head", lm_head, err_out)) return false;
            if (!is_rotated) {
                d_norm_w = bind_f32_opt("norm.weight", false, err_out);
            }

            // 9. Allocate batched workspace (supports B up to kMaxBatch = 16)
            const uint32_t conv_dim   = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                        m.linear_num_value_heads * m.linear_value_head_dim;
            const uint32_t val_dim    = m.linear_num_value_heads * m.linear_value_head_dim;
            const uint32_t q_dim      = m.num_attention_heads * m.head_dim;
            const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
            const uint32_t kv_dim     = m.num_key_value_heads * m.head_dim;
            const uint32_t max_proj   = std::max({conv_dim + val_dim, q_proj_out + 2 * kv_dim, 2 * m.intermediate_size});

            ws.x_res        = alloc_shared(static_cast<size_t>(kMaxBatch) * m.hidden_size * sizeof(float));
            ws.x_norm       = alloc_shared(static_cast<size_t>(kMaxBatch) * m.hidden_size * sizeof(float));
            ws.proj_buf     = alloc_shared(static_cast<size_t>(kMaxBatch) * max_proj * sizeof(float));
            ws.ab_buf       = alloc_shared(static_cast<size_t>(kMaxBatch) * 2 * m.linear_num_value_heads * sizeof(float));
            ws.conv_scratch = alloc_shared(static_cast<size_t>(kMaxBatch) * conv_dim * sizeof(float));
            ws.gdn_out      = alloc_shared(static_cast<size_t>(kMaxBatch) * val_dim * sizeof(float));
            ws.q_work       = alloc_shared(static_cast<size_t>(kMaxBatch) * q_dim * sizeof(float));
            ws.gate_buf     = alloc_shared(static_cast<size_t>(kMaxBatch) * q_dim * sizeof(float));
            ws.attn_part_o  = alloc_shared(static_cast<size_t>(kMaxBatch) * m.num_attention_heads * kQsaNumSplits * m.head_dim * sizeof(float));
            ws.attn_part_ml = alloc_shared(static_cast<size_t>(kMaxBatch) * m.num_attention_heads * kQsaNumSplits * 2 * sizeof(float));
            ws.attn_out     = alloc_shared(static_cast<size_t>(kMaxBatch) * q_dim * sizeof(float));
            ws.mlp_act      = alloc_shared(static_cast<size_t>(kMaxBatch) * m.intermediate_size * sizeof(float));
            ws.logits       = alloc_shared(static_cast<size_t>(kMaxBatch) * m.active_vocab_size * sizeof(float));
            ws.argmax_vals  = alloc_shared(static_cast<size_t>(kMaxBatch) * kArgmaxBlocks * sizeof(float));
            ws.argmax_idxs  = alloc_shared(static_cast<size_t>(kMaxBatch) * kArgmaxBlocks * sizeof(uint32_t));
            ws.d_cur_pos    = alloc_shared(sizeof(int32_t));
            ws.d_in_tokens  = alloc_shared(kMaxBatch * sizeof(uint32_t));
            ws.d_out_tokens = alloc_shared(kMaxBatch * sizeof(uint32_t));
            ws.dummy        = alloc_shared(64);
            if (!ws.dummy || !ws.logits) {
                if (err_out) *err_out = "Failed to allocate Metal workspace buffers";
                return false;
            }

            // 10. Bind layers & allocate recurrent/KV state
            layers.clear();
            layers.resize(m.num_layers);
            for (uint32_t l = 0; l < m.num_layers; ++l) {
                auto& lg = layers[l];
                std::string pfx = "layers." + std::to_string(l) + ".";
                lg.is_full_attn = (l < m.is_full_attn.size()) ? (m.is_full_attn[l] != 0) : false;

                if (!is_rotated) {
                    lg.in_norm_w   = bind_f32_opt(pfx + "input_layernorm.weight", false, err_out);
                    lg.post_norm_w = bind_f32_opt(pfx + "post_attention_layernorm.weight", false, err_out);
                }

                if (!lg.is_full_attn) {
                    if (!bind_named_tensor(pfx + "gdn.w_qkvz", lg.gdn.w_qkvz, err_out)) return false;
                    if (!bind_named_tensor(pfx + "gdn.w_ab", lg.gdn.w_ab, err_out)) return false;
                    if (!bind_named_tensor(pfx + "gdn.out_proj", lg.gdn.w_out, err_out)) return false;
                    lg.gdn.conv_w  = bind_f32_opt(pfx + "gdn.conv1d.weight", true, err_out);
                    if (!lg.gdn.conv_w.valid()) return false;
                    lg.gdn.conv_b  = bind_f32_opt(pfx + "gdn.conv1d.bias", false, err_out);
                    lg.gdn.A_log   = bind_f32_opt(pfx + "gdn.A_log", true, err_out);
                    if (!lg.gdn.A_log.valid()) return false;
                    lg.gdn.dt_bias = bind_f32_opt(pfx + "gdn.dt_bias", true, err_out);
                    if (!lg.gdn.dt_bias.valid()) return false;
                    lg.gdn.norm_w  = bind_f32_opt(pfx + "gdn.norm.weight", true, err_out);
                    if (!lg.gdn.norm_w.valid()) return false;

                    size_t conv_st_bytes = static_cast<size_t>(conv_dim) * (m.linear_conv_kernel_dim - 1) * sizeof(float);
                    size_t rec_st_bytes  = static_cast<size_t>(m.linear_num_value_heads) *
                                           m.linear_key_head_dim * m.linear_value_head_dim * sizeof(float);
                    lg.gdn.conv_state      = alloc_shared(conv_st_bytes, true);
                    lg.gdn.recurrent_state = alloc_shared(rec_st_bytes, true);
                    if (!lg.gdn.conv_state || !lg.gdn.recurrent_state) {
                        if (err_out) *err_out = "Failed to allocate GDN state";
                        return false;
                    }

                    if (has_prefix_snapshot) {
                        const auto* sc = file.find_tensor("snapshot." + pfx + "gdn.conv_state");
                        const auto* sr = file.find_tensor("snapshot." + pfx + "gdn.recurrent_state");
                        if (sc && sr) {
                            lg.gdn.snap_conv_state      = slice_tensor_entry(*sc, true);
                            lg.gdn.snap_recurrent_state = slice_tensor_entry(*sr, true);
                        }
                    }
                } else {
                    if (!bind_named_tensor(pfx + "attn.w_qkvg", lg.attn.w_qkvg, err_out)) return false;
                    if (!bind_named_tensor(pfx + "attn.o_proj", lg.attn.w_o, err_out)) return false;
                    lg.attn.q_norm_w = bind_f32_opt(pfx + "attn.q_norm.weight", true, err_out);
                    lg.attn.k_norm_w = bind_f32_opt(pfx + "attn.k_norm.weight", true, err_out);
                    if (!lg.attn.q_norm_w.valid() || !lg.attn.k_norm_w.valid()) return false;

                    size_t elem_sz  = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
                    size_t kv_bytes = static_cast<size_t>(max_ctx) * m.num_key_value_heads * m.head_dim * elem_sz;
                    lg.attn.k_cache = alloc_shared(kv_bytes, true);
                    lg.attn.v_cache = alloc_shared(kv_bytes, true);
                    if (!lg.attn.k_cache || !lg.attn.v_cache) {
                        if (err_out) *err_out = "Failed to allocate KV cache";
                        return false;
                    }

                    if (m.kv_int8_hadamard) {
                        size_t sc_bytes  = static_cast<size_t>(max_ctx) * m.num_key_value_heads * sizeof(float);
                        lg.attn.k_scales = alloc_shared(sc_bytes, true);
                        lg.attn.v_scales = alloc_shared(sc_bytes, true);
                        if (!lg.attn.k_scales || !lg.attn.v_scales) {
                            if (err_out) *err_out = "Failed to allocate KV scales";
                            return false;
                        }
                    }

                    if (has_prefix_snapshot) {
                        const auto* sk = file.find_tensor("snapshot." + pfx + "attn.k_cache");
                        const auto* sv = file.find_tensor("snapshot." + pfx + "attn.v_cache");
                        if (sk && sv) {
                            lg.attn.snap_k_cache = slice_tensor_entry(*sk, true);
                            lg.attn.snap_v_cache = slice_tensor_entry(*sv, true);
                        }
                        if (m.kv_int8_hadamard) {
                            const auto* sks = file.find_tensor("snapshot." + pfx + "attn.k_scales");
                            const auto* svs = file.find_tensor("snapshot." + pfx + "attn.v_scales");
                            if (sks && svs) {
                                size_t n_sc = sks->data_bytes / sizeof(uint16_t);
                                std::vector<float> ks_f32(n_sc), vs_f32(n_sc);
                                const uint16_t* ks_h = reinterpret_cast<const uint16_t*>(file.tensor_data(*sks));
                                const uint16_t* vs_h = reinterpret_cast<const uint16_t*>(file.tensor_data(*svs));
                                for (size_t i = 0; i < n_sc; ++i) {
                                    ks_f32[i] = fp16_to_fp32(ks_h[i]);
                                    vs_f32[i] = fp16_to_fp32(vs_h[i]);
                                }
                                lg.attn.snap_k_scales = upload_shared(ks_f32.data(), n_sc * sizeof(float), true);
                                lg.attn.snap_v_scales = upload_shared(vs_f32.data(), n_sc * sizeof(float), true);
                            }
                        }
                    }
                }

                if (!bind_named_tensor(pfx + "mlp.w_gate_up", lg.mlp.w_gate_up, err_out)) return false;
                if (!bind_named_tensor(pfx + "mlp.down_proj", lg.mlp.w_down, err_out)) return false;
            }

            verify_buffers_ready = false;
            hibernated = false;
            return reset_session(false);
        }
    }

    bool ensure_verify_buffers() {
        if (verify_buffers_ready) return true;
        const auto& m = file.manifest();
        const uint32_t ab_dim = 2 * m.linear_num_value_heads;
        for (auto& lg : layers) {
            if (!lg.is_full_attn) {
                lg.gdn.conv_state_bak      = alloc_shared(lg.gdn.conv_state.length, true);
                lg.gdn.recurrent_state_bak = alloc_shared(lg.gdn.recurrent_state.length, true);
                lg.gdn.verify_qkvz         = alloc_shared(static_cast<size_t>(kMaxBatch) * lg.gdn.w_qkvz.out_f * sizeof(float), true);
                lg.gdn.verify_ab           = alloc_shared(static_cast<size_t>(kMaxBatch) * ab_dim * sizeof(float), true);
                if (!lg.gdn.conv_state_bak || !lg.gdn.recurrent_state_bak ||
                    !lg.gdn.verify_qkvz || !lg.gdn.verify_ab) {
                    return false;
                }
            }
        }
        verify_buffers_ready = true;
        return true;
    }

    void release_gpu_resources() {
        @autoreleasepool {
            layers.clear();
            embed_tokens = MtlTensor{};
            lm_head      = MtlTensor{};
            d_norm_w     = MtlSlice{};
            d_h_outer     = nil;
            d_gamma_final = nil;
            d_act_to_orig = nil;
            d_orig_to_act = nil;
            d_e8_cb       = nil;
            ws            = WorkspaceMtl{};
            mmap_buf      = nil;
            zero_copy_active = false;
            verify_buffers_ready = false;

            p_embed = p_rmsnorm = p_fused_rms_w4 = nil;
            p_w4_matvec = p_w4_gemm_batch = p_w4_gemm_sg = nil;
            p_w2_e8_matvec = p_w2_e8_batch = p_w3_lloyd = nil;
            p_w8_matvec = p_w8_gemm_sg = p_w8_gemm_batch = p_w16_matvec = p_fp32_matvec = nil;
            p_gdn_conv = p_gdn_delta = p_gdn_norm = nil;
            p_qsa_prep = p_qsa_decode = p_qsa_reduce = nil;
            p_mlp = p_codi_bridge = p_argmax1 = p_argmax2 = p_inc_pos = nil;

            lib    = nil;
            queue  = nil;
            device = nil;
            vram_weights_bytes = 0;
            vram_state_bytes   = 0;
        }
    }

    // -----------------------------------------------------------------------
    // Encoding helpers (all inside a single serial MTLComputeCommandEncoder!)
    // -----------------------------------------------------------------------

    void bind_slice(id<MTLComputeCommandEncoder> enc, const MtlSlice& s, NSUInteger idx) {
        if (s.valid()) {
            [enc setBuffer:s.buf offset:s.off atIndex:idx];
        } else {
            [enc setBuffer:ws.dummy offset:0 atIndex:idx];
        }
    }

    void encode_embed_lookup(id<MTLComputeCommandEncoder> enc, uint32_t batch_size) {
        const auto& m = file.manifest();
        [enc setComputePipelineState:p_embed];
        bind_slice(enc, embed_tokens.data, 0);
        bind_slice(enc, embed_tokens.scales, 1);
        [enc setBuffer:(d_orig_to_act ? d_orig_to_act : ws.dummy) offset:0 atIndex:2];
        [enc setBuffer:ws.d_in_tokens offset:0 atIndex:3];
        [enc setBuffer:ws.x_res offset:0 atIndex:4];
        uint32_t mode = 1u;
        if (embed_tokens.dtype == fmt::Dtype::FP32) mode = 0u;
        else if (embed_tokens.dtype == fmt::Dtype::W8_SYM_PC) mode = 2u;
        EmbedParams pc{
            m.hidden_size, mode, embed_is_pruned ? 1u : 0u,
            embed_tokens.out_f,
            file.has_vocab() ? file.vocab().full_vocab_size : m.full_vocab_size,
            batch_size
        };
        [enc setBytes:&pc length:sizeof(pc) atIndex:5];
        MTLSize grid = MTLSizeMake((m.hidden_size + 255u) / 256u, batch_size, 1);
        MTLSize tg   = MTLSizeMake(256, 1, 1);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
    }

    void encode_rmsnorm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in,
                        const MtlSlice& norm_w, id<MTLBuffer> x_out, uint32_t batch_size) {
        const auto& m = file.manifest();
        [enc setComputePipelineState:p_rmsnorm];
        [enc setBuffer:x_in offset:0 atIndex:0];
        bind_slice(enc, norm_w, 1);
        [enc setBuffer:x_out offset:0 atIndex:2];
        RmsNormParams pc{m.hidden_size, m.rms_norm_eps, norm_w.valid() ? 1u : 0u, batch_size};
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_fused_rmsnorm_w4(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_res,
                                 const MtlSlice& norm_w, const MtlTensor& w, id<MTLBuffer> y_out,
                                 bool add_residual) {
        const auto& m = file.manifest();
        [enc setComputePipelineState:p_fused_rms_w4];
        [enc setBuffer:x_res offset:0 atIndex:0];
        bind_slice(enc, norm_w, 1);
        bind_slice(enc, w.data, 2);
        bind_slice(enc, w.scales, 3);
        bind_slice(enc, w.bias, 4);
        [enc setBuffer:y_out offset:0 atIndex:5];
        FusedRmsW4Params pc{
            w.out_f, w.in_f,
            (w.dtype == fmt::Dtype::W4_SYM_G32) ? 32u : 64u,
            norm_w.valid() ? 1u : 0u,
            w.bias.valid() ? 1u : 0u,
            add_residual ? 1u : 0u,
            m.rms_norm_eps
        };
        [enc setBytes:&pc length:sizeof(pc) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 7u) / 8u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
    }

    void encode_gemm(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in,
                     const MtlTensor& w, id<MTLBuffer> y_out,
                     uint32_t batch_size, bool add_residual) {
        uint32_t has_bias  = w.bias.valid() ? 1u : 0u;
        uint32_t add_res   = add_residual ? 1u : 0u;
        uint32_t b_tiles_8 = (batch_size + 7u) / 8u;
        uint32_t b_tiles_4 = (batch_size + 3u) / 4u;

        switch (w.dtype) {
            case fmt::Dtype::W4_SYM_G32:
            case fmt::Dtype::W4_SYM_G64: {
                GemvW4Params pc{
                    w.out_f, w.in_f,
                    (w.dtype == fmt::Dtype::W4_SYM_G32) ? 32u : 64u,
                    has_bias, add_res, batch_size
                };
                if (batch_size == 1u) {
                    [enc setComputePipelineState:p_w4_matvec];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 7u) / 8u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                } else if ((w.out_f % 8u) == 0u && (w.in_f % 64u) == 0u) {
                    [enc setComputePipelineState:p_w4_gemm_sg];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 31u) / 32u, b_tiles_8, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                } else {
                    [enc setComputePipelineState:p_w4_gemm_batch];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 7u) / 8u, (batch_size + 5u) / 6u, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                }
                break;
            }
            case fmt::Dtype::W2_E8_G64: {
                GemvFpParams pc{w.out_f, w.in_f, has_bias, add_res, batch_size};
                if (batch_size == 1u) {
                    [enc setComputePipelineState:p_w2_e8_matvec];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBuffer:d_e8_cb offset:0 atIndex:5];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 7u) / 8u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
                } else {
                    [enc setComputePipelineState:p_w2_e8_batch];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBuffer:d_e8_cb offset:0 atIndex:5];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 3u) / 4u, b_tiles_8, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                break;
            }
            case fmt::Dtype::W2_LLOYD_G64:
            case fmt::Dtype::W3_LLOYD_G64: {
                GemvLloydParams pc{
                    w.out_f, w.in_f,
                    (w.dtype == fmt::Dtype::W3_LLOYD_G64) ? 3u : 2u,
                    has_bias, add_res, batch_size
                };
                uint32_t rows_tg = (batch_size == 1u) ? 8u : 4u;
                [enc setComputePipelineState:p_w3_lloyd];
                [enc setBuffer:x_in offset:0 atIndex:0];
                bind_slice(enc, w.data, 1);
                bind_slice(enc, w.scales, 2);
                bind_slice(enc, w.bias, 3);
                [enc setBuffer:y_out offset:0 atIndex:4];
                [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((w.out_f + rows_tg - 1u) / rows_tg, b_tiles_8, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, rows_tg, 1)];
                break;
            }
            case fmt::Dtype::W8_SYM_PC: {
                GemvW8Params pc{w.out_f, w.in_f, has_bias, add_res, batch_size};
                if (batch_size == 1u) {
                    [enc setComputePipelineState:p_w8_matvec];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 7u) / 8u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 2, 1)];
                } else if ((w.out_f % 8u) == 0u && (w.in_f % 32u) == 0u) {
                    [enc setComputePipelineState:p_w8_gemm_sg];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 31u) / 32u, b_tiles_8, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                } else {
                    [enc setComputePipelineState:p_w8_gemm_batch];
                    [enc setBuffer:x_in offset:0 atIndex:0];
                    bind_slice(enc, w.data, 1);
                    bind_slice(enc, w.scales, 2);
                    bind_slice(enc, w.bias, 3);
                    [enc setBuffer:y_out offset:0 atIndex:4];
                    [enc setBytes:&pc length:sizeof(pc) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 3u) / 4u, b_tiles_8, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                break;
            }
            case fmt::Dtype::FP16:
            case fmt::Dtype::W16_FP16: {
                GemvFpParams pc{w.out_f, w.in_f, has_bias, add_res, batch_size};
                [enc setComputePipelineState:p_w16_matvec];
                [enc setBuffer:x_in offset:0 atIndex:0];
                bind_slice(enc, w.data, 1);
                bind_slice(enc, w.bias, 2);
                [enc setBuffer:y_out offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 3u) / 4u, b_tiles_4, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                break;
            }
            case fmt::Dtype::FP32:
            default: {
                GemvFpParams pc{w.out_f, w.in_f, has_bias, add_res, batch_size};
                [enc setComputePipelineState:p_fp32_matvec];
                [enc setBuffer:x_in offset:0 atIndex:0];
                bind_slice(enc, w.data, 1);
                bind_slice(enc, w.bias, 2);
                [enc setBuffer:y_out offset:0 atIndex:3];
                [enc setBytes:&pc length:sizeof(pc) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((w.out_f + 3u) / 4u, b_tiles_4, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                break;
            }
        }
    }

    void encode_codi_bridge(id<MTLComputeCommandEncoder> enc) {
        const auto& m = file.manifest();
        [enc setComputePipelineState:p_codi_bridge];
        [enc setBuffer:ws.x_res offset:0 atIndex:0];
        [enc setBuffer:(d_h_outer ? d_h_outer : ws.dummy) offset:0 atIndex:1];
        bool has_gamma = false;
        if (is_rotated) {
            has_gamma = (d_gamma_final != nil);
            [enc setBuffer:(d_gamma_final ? d_gamma_final : ws.dummy) offset:0 atIndex:2];
        } else {
            has_gamma = d_norm_w.valid();
            bind_slice(enc, d_norm_w, 2);
        }
        CodiBridgeParams pc{m.hidden_size, h_outer_dim, m.rms_norm_eps, is_rotated ? 1u : 0u, has_gamma ? 1u : 0u};
        [enc setBytes:&pc length:sizeof(pc) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void encode_all_layers(id<MTLComputeCommandEncoder> enc, uint32_t batch_size, bool save_gdn_verify) {
        const auto& m = file.manifest();
        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t ab_dim   = 2 * m.linear_num_value_heads;

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];

            if (!lg.is_full_attn) {
                encode_rmsnorm(enc, ws.x_res, lg.in_norm_w, ws.x_norm, batch_size);

                id<MTLBuffer> qkvz_dst = save_gdn_verify ? lg.gdn.verify_qkvz : ws.proj_buf;
                id<MTLBuffer> ab_dst   = save_gdn_verify ? lg.gdn.verify_ab   : ws.ab_buf;

                encode_gemm(enc, ws.x_norm, lg.gdn.w_qkvz, qkvz_dst, batch_size, false);
                encode_gemm(enc, ws.x_norm, lg.gdn.w_ab, ab_dst, batch_size, false);

                // GDN conv1d + SiLU
                [enc setComputePipelineState:p_gdn_conv];
                [enc setBuffer:qkvz_dst offset:0 atIndex:0];
                bind_slice(enc, lg.gdn.conv_w, 1);
                bind_slice(enc, lg.gdn.conv_b, 2);
                [enc setBuffer:lg.gdn.conv_state offset:0 atIndex:3];
                [enc setBuffer:ws.conv_scratch offset:0 atIndex:4];
                GdnConvParams pc_c{conv_dim, m.linear_conv_kernel_dim, lg.gdn.conv_b.valid() ? 1u : 0u,
                                   batch_size, lg.gdn.w_qkvz.out_f};
                [enc setBytes:&pc_c length:sizeof(pc_c) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // GDN Delta Rule FP32
                [enc setComputePipelineState:p_gdn_delta];
                [enc setBuffer:ws.conv_scratch offset:0 atIndex:0];
                [enc setBuffer:ab_dst offset:0 atIndex:1];
                bind_slice(enc, lg.gdn.A_log, 2);
                bind_slice(enc, lg.gdn.dt_bias, 3);
                [enc setBuffer:lg.gdn.recurrent_state offset:0 atIndex:4];
                [enc setBuffer:ws.gdn_out offset:0 atIndex:5];
                GdnDeltaParams pc_d{m.linear_num_key_heads, m.linear_num_value_heads,
                                    m.linear_key_head_dim, m.linear_value_head_dim,
                                    batch_size, conv_dim, ab_dim};
                [enc setBytes:&pc_d length:sizeof(pc_d) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(m.linear_num_value_heads, m.linear_value_head_dim / 32u, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                // GDN RMSNormGated + H_out
                [enc setComputePipelineState:p_gdn_norm];
                [enc setBuffer:ws.gdn_out offset:0 atIndex:0];
                [enc setBuffer:qkvz_dst offset:0 atIndex:1];
                bind_slice(enc, lg.gdn.norm_w, 2);
                GdnNormParams pc_n{m.linear_value_head_dim, m.linear_num_value_heads, conv_dim,
                                   lg.gdn.w_qkvz.out_f, is_rotated ? had_out_block : 0u, m.rms_norm_eps, batch_size};
                [enc setBytes:&pc_n length:sizeof(pc_n) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(m.linear_num_value_heads, batch_size, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                encode_gemm(enc, ws.gdn_out, lg.gdn.w_out, ws.x_res, batch_size, true);
            } else {
                encode_rmsnorm(enc, ws.x_res, lg.in_norm_w, ws.x_norm, batch_size);
                encode_gemm(enc, ws.x_norm, lg.attn.w_qkvg, ws.proj_buf, batch_size, false);

                // QSA Prep + Write KV
                [enc setComputePipelineState:p_qsa_prep];
                [enc setBuffer:ws.proj_buf offset:0 atIndex:0];
                bind_slice(enc, lg.attn.q_norm_w, 1);
                bind_slice(enc, lg.attn.k_norm_w, 2);
                [enc setBuffer:ws.d_cur_pos offset:0 atIndex:3];
                [enc setBuffer:ws.q_work offset:0 atIndex:4];
                [enc setBuffer:(m.attn_output_gate ? ws.gate_buf : ws.dummy) offset:0 atIndex:5];
                [enc setBuffer:lg.attn.k_cache offset:0 atIndex:6];
                [enc setBuffer:(lg.attn.k_scales ? lg.attn.k_scales : ws.dummy) offset:0 atIndex:7];
                [enc setBuffer:lg.attn.v_cache offset:0 atIndex:8];
                [enc setBuffer:(lg.attn.v_scales ? lg.attn.v_scales : ws.dummy) offset:0 atIndex:9];
                QsaPrepParams pc_p{
                    m.num_attention_heads, m.num_key_value_heads, m.head_dim,
                    m.attn_output_gate ? 1u : 0u, rotary_dim, m.rope_theta, m.rms_norm_eps,
                    m.kv_int8_hadamard ? 1u : 0u, batch_size, lg.attn.w_qkvg.out_f
                };
                [enc setBytes:&pc_p length:sizeof(pc_p) atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(m.num_attention_heads + 2u * m.num_key_value_heads, batch_size, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                // QSA FlashDecoding Split-K
                [enc setComputePipelineState:p_qsa_decode];
                [enc setBuffer:ws.q_work offset:0 atIndex:0];
                [enc setBuffer:lg.attn.k_cache offset:0 atIndex:1];
                [enc setBuffer:(lg.attn.k_scales ? lg.attn.k_scales : ws.dummy) offset:0 atIndex:2];
                [enc setBuffer:lg.attn.v_cache offset:0 atIndex:3];
                [enc setBuffer:(lg.attn.v_scales ? lg.attn.v_scales : ws.dummy) offset:0 atIndex:4];
                [enc setBuffer:ws.d_cur_pos offset:0 atIndex:5];
                [enc setBuffer:ws.attn_part_o offset:0 atIndex:6];
                [enc setBuffer:ws.attn_part_ml offset:0 atIndex:7];
                QsaDecodeParams pc_dec{
                    m.num_attention_heads, m.num_key_value_heads, m.head_dim,
                    kQsaNumSplits, m.kv_int8_hadamard ? 1u : 0u, batch_size
                };
                [enc setBytes:&pc_dec length:sizeof(pc_dec) atIndex:8];
                {
                    uint32_t rep = m.num_attention_heads / m.num_key_value_heads;
                    uint32_t bt_tile = std::min<uint32_t>(batch_size, 4u);
                    uint32_t tg_y = rep * bt_tile;
                    [enc dispatchThreadgroups:MTLSizeMake(m.num_key_value_heads, kQsaNumSplits, (batch_size + 3u) / 4u)
                        threadsPerThreadgroup:MTLSizeMake(32, tg_y, 1)];
                }

                // QSA Reduce + Gate + H_o
                [enc setComputePipelineState:p_qsa_reduce];
                [enc setBuffer:ws.attn_part_o offset:0 atIndex:0];
                [enc setBuffer:ws.attn_part_ml offset:0 atIndex:1];
                [enc setBuffer:(m.attn_output_gate ? ws.gate_buf : ws.dummy) offset:0 atIndex:2];
                [enc setBuffer:ws.attn_out offset:0 atIndex:3];
                QsaReduceParams pc_red{
                    m.num_attention_heads, m.head_dim, kQsaNumSplits,
                    m.attn_output_gate ? 1u : 0u, is_rotated ? had_o_block : 0u,
                    m.kv_int8_hadamard ? 1u : 0u, batch_size
                };
                [enc setBytes:&pc_red length:sizeof(pc_red) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m.num_attention_heads, batch_size, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                encode_gemm(enc, ws.attn_out, lg.attn.w_o, ws.x_res, batch_size, true);
            }

            // MLP: separate rmsnorm (1 TG) + zero-TGEM w4_matvec / simdgroup GEMM
            encode_rmsnorm(enc, ws.x_res, lg.post_norm_w, ws.x_norm, batch_size);
            encode_gemm(enc, ws.x_norm, lg.mlp.w_gate_up, ws.proj_buf, batch_size, false);

            bool do_had = is_rotated && (had_down_block > 0u) && ((m.intermediate_size % had_down_block) == 0u);
            uint32_t blk = do_had ? had_down_block : m.intermediate_size;
            uint32_t n_groups = do_had ? (m.intermediate_size / blk) : ((m.intermediate_size + 255u) / 256u);
            [enc setComputePipelineState:p_mlp];
            [enc setBuffer:ws.proj_buf offset:0 atIndex:0];
            [enc setBuffer:ws.mlp_act offset:0 atIndex:1];
            MlpParams pc_m{blk, m.intermediate_size, do_had ? 1u : 0u, batch_size};
            [enc setBytes:&pc_m length:sizeof(pc_m) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_groups, batch_size, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            encode_gemm(enc, ws.mlp_act, lg.mlp.w_down, ws.x_res, batch_size, true);
        }

        // Increment cur_pos by batch_size on GPU (0 CPU sync!)
        int32_t delta = static_cast<int32_t>(batch_size);
        [enc setComputePipelineState:p_inc_pos];
        [enc setBuffer:ws.d_cur_pos offset:0 atIndex:0];
        [enc setBytes:&delta length:sizeof(delta) atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    void encode_lm_head_and_argmax(id<MTLComputeCommandEncoder> enc, uint32_t batch_size) {
        const auto& m = file.manifest();
        encode_rmsnorm(enc, ws.x_res, d_norm_w, ws.x_norm, batch_size);
        encode_gemm(enc, ws.x_norm, lm_head, ws.logits, batch_size, false);

        uint32_t n_blocks = (m.active_vocab_size + 255u) / 256u;
        if (n_blocks > kArgmaxBlocks) n_blocks = kArgmaxBlocks;
        if (n_blocks < 1u) n_blocks = 1u;

        [enc setComputePipelineState:p_argmax1];
        [enc setBuffer:ws.logits offset:0 atIndex:0];
        [enc setBuffer:ws.argmax_vals offset:0 atIndex:1];
        [enc setBuffer:ws.argmax_idxs offset:0 atIndex:2];
        Argmax1Params pc1{m.active_vocab_size, n_blocks, batch_size};
        [enc setBytes:&pc1 length:sizeof(pc1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n_blocks, batch_size, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:p_argmax2];
        [enc setBuffer:ws.argmax_vals offset:0 atIndex:0];
        [enc setBuffer:ws.argmax_idxs offset:0 atIndex:1];
        [enc setBuffer:(d_act_to_orig ? d_act_to_orig : ws.dummy) offset:0 atIndex:2];
        [enc setBuffer:ws.d_out_tokens offset:0 atIndex:3];
        Argmax2Params pc2{n_blocks, (d_act_to_orig != nil) ? 1u : 0u, batch_size};
        [enc setBytes:&pc2 length:sizeof(pc2) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(batch_size, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    // -----------------------------------------------------------------------
    // High-level operations
    // -----------------------------------------------------------------------

    bool reset_session(bool restore_prefix) {
        if (hibernated) return false;
        @autoreleasepool {
            const auto& m = file.manifest();
            int32_t start_pos = 0;

            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];

            if (restore_prefix && has_prefix_snapshot && m.prefix_num_tokens > 0) {
                start_pos = static_cast<int32_t>(m.prefix_num_tokens);
                for (auto& lg : layers) {
                    if (!lg.is_full_attn) {
                        if (lg.gdn.snap_conv_state.valid() && lg.gdn.snap_recurrent_state.valid()) {
                            [blit copyFromBuffer:lg.gdn.snap_conv_state.buf
                                    sourceOffset:lg.gdn.snap_conv_state.off
                                        toBuffer:lg.gdn.conv_state
                               destinationOffset:0
                                            size:lg.gdn.snap_conv_state.len];
                            [blit copyFromBuffer:lg.gdn.snap_recurrent_state.buf
                                    sourceOffset:lg.gdn.snap_recurrent_state.off
                                        toBuffer:lg.gdn.recurrent_state
                               destinationOffset:0
                                            size:lg.gdn.snap_recurrent_state.len];
                        }
                    } else {
                        if (lg.attn.snap_k_cache.valid() && lg.attn.snap_v_cache.valid()) {
                            [blit copyFromBuffer:lg.attn.snap_k_cache.buf
                                    sourceOffset:lg.attn.snap_k_cache.off
                                        toBuffer:lg.attn.k_cache
                               destinationOffset:0
                                            size:lg.attn.snap_k_cache.len];
                            [blit copyFromBuffer:lg.attn.snap_v_cache.buf
                                    sourceOffset:lg.attn.snap_v_cache.off
                                        toBuffer:lg.attn.v_cache
                               destinationOffset:0
                                            size:lg.attn.snap_v_cache.len];
                        }
                        if (m.kv_int8_hadamard && lg.attn.snap_k_scales && lg.attn.snap_v_scales) {
                            [blit copyFromBuffer:lg.attn.snap_k_scales
                                    sourceOffset:0
                                        toBuffer:lg.attn.k_scales
                               destinationOffset:0
                                            size:lg.attn.snap_k_scales.length];
                            [blit copyFromBuffer:lg.attn.snap_v_scales
                                    sourceOffset:0
                                        toBuffer:lg.attn.v_scales
                               destinationOffset:0
                                            size:lg.attn.snap_v_scales.length];
                        }
                    }
                }
            } else {
                for (auto& lg : layers) {
                    if (!lg.is_full_attn) {
                        [blit fillBuffer:lg.gdn.conv_state range:NSMakeRange(0, lg.gdn.conv_state.length) value:0];
                        [blit fillBuffer:lg.gdn.recurrent_state range:NSMakeRange(0, lg.gdn.recurrent_state.length) value:0];
                    }
                }
            }

            [blit endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            std::memcpy(ws.d_cur_pos.contents, &start_pos, sizeof(int32_t));
            return true;
        }
    }

    bool prefill(const uint32_t* ids, size_t n) {
        if (hibernated) return false;
        if (n == 0) return true;
        @autoreleasepool {
            const auto& m = file.manifest();
            const uint32_t D = m.hidden_size;
            size_t offset = 0;
            uint32_t last_chunk = 1;

            while (offset < n) {
                uint32_t chunk = static_cast<uint32_t>(std::min<size_t>(n - offset, kMaxBatch));
                std::memcpy(ws.d_in_tokens.contents, ids + offset, chunk * sizeof(uint32_t));

                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                encode_embed_lookup(enc, chunk);
                encode_all_layers(enc, chunk, false);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) return false;

                last_chunk = chunk;
                offset += chunk;
            }

            // Place last token's hidden state h_0 at slot 0 of ws.x_res for subsequent CODI / decode
            if (last_chunk > 1u) {
                float* xr = static_cast<float*>(ws.x_res.contents);
                std::memmove(xr, xr + static_cast<size_t>(last_chunk - 1u) * D, D * sizeof(float));
            }
            return true;
        }
    }

    bool step_codi(uint32_t k) {
        if (hibernated) return false;
        if (k == 0) return true;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            for (uint32_t step = 0; step < k; ++step) {
                encode_codi_bridge(enc);
                encode_all_layers(enc, 1u, false);
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            return cmd.status == MTLCommandBufferStatusCompleted;
        }
    }

    bool decode_greedy(uint32_t* out_tok) {
        if (hibernated) return false;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_lm_head_and_argmax(enc, 1u);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;
            uint32_t tok = *static_cast<const uint32_t*>(ws.d_out_tokens.contents);
            if (out_tok) *out_tok = tok;
            return true;
        }
    }

    // 1 single MTLCommandBuffer for all K CODI steps + lm_head + argmax!
    bool run_codi_and_sample_graph(uint32_t k, uint32_t* out_tok) {
        if (hibernated) return false;
        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            for (uint32_t step = 0; step < k; ++step) {
                encode_codi_bridge(enc);
                encode_all_layers(enc, 1u, false);
            }
            encode_lm_head_and_argmax(enc, 1u);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;
            uint32_t tok = *static_cast<const uint32_t*>(ws.d_out_tokens.contents);
            if (out_tok) *out_tok = tok;
            return true;
        }
    }

    // 1 single MTLCommandBuffer for embed + 32 layers + lm_head + argmax!
    bool decode_step_graph(uint32_t in_tok, uint32_t* out_tok) {
        if (hibernated) return false;
        @autoreleasepool {
            std::memcpy(ws.d_in_tokens.contents, &in_tok, sizeof(uint32_t));
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_embed_lookup(enc, 1u);
            encode_all_layers(enc, 1u, false);
            encode_lm_head_and_argmax(enc, 1u);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;
            uint32_t tok = *static_cast<const uint32_t*>(ws.d_out_tokens.contents);
            if (out_tok) *out_tok = tok;
            return true;
        }
    }

    // 100% lossless greedy speculative verification of M draft tokens [t_0, d_1, ..., d_{M-1}]
    bool verify_tokens(const uint32_t* draft_tokens, size_t n_draft,
                       uint32_t* out_tokens, size_t* out_n_accepted) {
        if (hibernated || !draft_tokens || n_draft == 0 || !out_tokens || !out_n_accepted) return false;
        if (n_draft == 1) {
            if (!decode_step_graph(draft_tokens[0], &out_tokens[0])) return false;
            *out_n_accepted = 1;
            return true;
        }

        @autoreleasepool {
            const uint32_t M = static_cast<uint32_t>(std::min<size_t>(n_draft, kMaxBatch));
            const auto& m = file.manifest();
            const uint32_t D = m.hidden_size;
            const uint32_t V = m.active_vocab_size;
            const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                      m.linear_num_value_heads * m.linear_value_head_dim;
            const uint32_t ab_dim   = 2 * m.linear_num_value_heads;

            int32_t start_pos = *static_cast<const int32_t*>(ws.d_cur_pos.contents);
            if (static_cast<uint32_t>(start_pos) + M > max_ctx) return false;
            if (!ensure_verify_buffers()) return false;

            std::memcpy(ws.d_in_tokens.contents, draft_tokens, M * sizeof(uint32_t));

            // 1. Single MTLCommandBuffer: backup GDN states + batched forward over M tokens + argmax
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cmd blitCommandEncoder];
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    [blit copyFromBuffer:lg.gdn.conv_state sourceOffset:0
                                toBuffer:lg.gdn.conv_state_bak destinationOffset:0
                                    size:lg.gdn.conv_state.length];
                    [blit copyFromBuffer:lg.gdn.recurrent_state sourceOffset:0
                                toBuffer:lg.gdn.recurrent_state_bak destinationOffset:0
                                    size:lg.gdn.recurrent_state.length];
                }
            }
            [blit endEncoding];

            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            encode_embed_lookup(enc, M);
            encode_all_layers(enc, M, /*save_gdn_verify=*/true);
            encode_lm_head_and_argmax(enc, M);
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted) return false;

            // 2. Greedy lossless acceptance on CPU (zero-copy read from shared memory)
            const uint32_t* pred = static_cast<const uint32_t*>(ws.d_out_tokens.contents);
            uint32_t n_acc = 0;
            for (uint32_t k = 0; k < M; ++k) {
                out_tokens[n_acc++] = pred[k];
                if (k + 1u < M && pred[k] != draft_tokens[k + 1u]) {
                    break;
                }
            }

            // 3. Rewind cur_pos to start_pos + n_acc (QSA KV slots >= start_pos + n_acc will be overwritten)
            int32_t new_pos = start_pos + static_cast<int32_t>(n_acc);
            std::memcpy(ws.d_cur_pos.contents, &new_pos, sizeof(int32_t));

            // 4. Exact GDN rollback if n_acc < M (0 weight reads: replays saved verify_qkvz & verify_ab!)
            if (n_acc < M) {
                id<MTLCommandBuffer> rb_cmd = [queue commandBuffer];
                id<MTLBlitCommandEncoder> rb_blit = [rb_cmd blitCommandEncoder];
                for (auto& lg : layers) {
                    if (!lg.is_full_attn) {
                        [rb_blit copyFromBuffer:lg.gdn.conv_state_bak sourceOffset:0
                                       toBuffer:lg.gdn.conv_state destinationOffset:0
                                           size:lg.gdn.conv_state.length];
                        [rb_blit copyFromBuffer:lg.gdn.recurrent_state_bak sourceOffset:0
                                       toBuffer:lg.gdn.recurrent_state destinationOffset:0
                                           size:lg.gdn.recurrent_state.length];
                    }
                }
                [rb_blit endEncoding];

                id<MTLComputeCommandEncoder> rb_enc = [rb_cmd computeCommandEncoder];
                for (auto& lg : layers) {
                    if (!lg.is_full_attn) {
                        [rb_enc setComputePipelineState:p_gdn_conv];
                        [rb_enc setBuffer:lg.gdn.verify_qkvz offset:0 atIndex:0];
                        bind_slice(rb_enc, lg.gdn.conv_w, 1);
                        bind_slice(rb_enc, lg.gdn.conv_b, 2);
                        [rb_enc setBuffer:lg.gdn.conv_state offset:0 atIndex:3];
                        [rb_enc setBuffer:ws.conv_scratch offset:0 atIndex:4];
                        GdnConvParams pc_c{conv_dim, m.linear_conv_kernel_dim,
                                           lg.gdn.conv_b.valid() ? 1u : 0u, n_acc, lg.gdn.w_qkvz.out_f};
                        [rb_enc setBytes:&pc_c length:sizeof(pc_c) atIndex:5];
                        [rb_enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1)
                               threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [rb_enc setComputePipelineState:p_gdn_delta];
                        [rb_enc setBuffer:ws.conv_scratch offset:0 atIndex:0];
                        [rb_enc setBuffer:lg.gdn.verify_ab offset:0 atIndex:1];
                        bind_slice(rb_enc, lg.gdn.A_log, 2);
                        bind_slice(rb_enc, lg.gdn.dt_bias, 3);
                        [rb_enc setBuffer:lg.gdn.recurrent_state offset:0 atIndex:4];
                        [rb_enc setBuffer:ws.gdn_out offset:0 atIndex:5];
                        GdnDeltaParams pc_d{m.linear_num_key_heads, m.linear_num_value_heads,
                                            m.linear_key_head_dim, m.linear_value_head_dim,
                                            n_acc, conv_dim, ab_dim};
                        [rb_enc setBytes:&pc_d length:sizeof(pc_d) atIndex:6];
                        [rb_enc dispatchThreadgroups:MTLSizeMake(m.linear_num_value_heads, m.linear_value_head_dim / 32u, 1)
                               threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                }
                [rb_enc endEncoding];
                [rb_cmd commit];
                [rb_cmd waitUntilCompleted];
                if (rb_cmd.status != MTLCommandBufferStatusCompleted) return false;
            }

            // 5. Sync x_res[0] and logits[0] to last accepted token
            if (n_acc > 1u) {
                float* xr = static_cast<float*>(ws.x_res.contents);
                float* lg = static_cast<float*>(ws.logits.contents);
                std::memmove(xr, xr + static_cast<size_t>(n_acc - 1u) * D, D * sizeof(float));
                std::memmove(lg, lg + static_cast<size_t>(n_acc - 1u) * V, V * sizeof(float));
            }

            *out_n_accepted = static_cast<size_t>(n_acc);
            return true;
        }
    }

    size_t copy_last_logits(float* out, size_t max_n) {
        if (hibernated || !out || !ws.logits) return 0;
        size_t n = std::min<size_t>(max_n, file.manifest().active_vocab_size);
        std::memcpy(out, ws.logits.contents, n * sizeof(float));
        return n;
    }

    bool profile_one_step(codi_profile_breakdown_t* out) {
        if (hibernated || !out) return false;
        std::memset(out, 0, sizeof(*out));
        @autoreleasepool {
            const auto& m = file.manifest();
            const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                      m.linear_num_value_heads * m.linear_value_head_dim;
            const uint32_t ab_dim   = 2 * m.linear_num_value_heads;
            auto timed = [&](double& bucket, void (^fn)(id<MTLComputeCommandEncoder>)) {
                auto t0 = std::chrono::steady_clock::now();
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                fn(enc);
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                auto t1 = std::chrono::steady_clock::now();
                bucket += std::chrono::duration<double, std::milli>(t1 - t0).count();
            };
            auto bucket_for = [&](fmt::Dtype dt) -> double& {
                if (dt == fmt::Dtype::W8_SYM_PC) return out->gemv_w8_lm_ms;
                if (dt == fmt::Dtype::FP16 || dt == fmt::Dtype::W16_FP16) return out->gemv_fp16_ms;
                return out->gemv_w4_ms;
            };

            uint32_t tok = 0;
            std::memcpy(ws.d_in_tokens.contents, &tok, sizeof(uint32_t));
            auto t_all0 = std::chrono::steady_clock::now();
            timed(out->codi_bridge_ms, ^(id<MTLComputeCommandEncoder> enc) { encode_embed_lookup(enc, 1u); });
            for (uint32_t l = 0; l < m.num_layers; ++l) {
                auto& lg = layers[l];
                timed(out->rmsnorm_ms, ^(id<MTLComputeCommandEncoder> enc) {
                    encode_rmsnorm(enc, ws.x_res, lg.in_norm_w, ws.x_norm, 1u);
                });
                if (!lg.is_full_attn) {
                    timed(bucket_for(lg.gdn.w_qkvz.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                        encode_gemm(enc, ws.x_norm, lg.gdn.w_qkvz, ws.proj_buf, 1u, false);
                    });
                    timed(bucket_for(lg.gdn.w_ab.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                        encode_gemm(enc, ws.x_norm, lg.gdn.w_ab, ws.ab_buf, 1u, false);
                    });
                    timed(out->gdn_ms, ^(id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:p_gdn_conv];
                        [enc setBuffer:ws.proj_buf offset:0 atIndex:0];
                        bind_slice(enc, lg.gdn.conv_w, 1);
                        bind_slice(enc, lg.gdn.conv_b, 2);
                        [enc setBuffer:lg.gdn.conv_state offset:0 atIndex:3];
                        [enc setBuffer:ws.conv_scratch offset:0 atIndex:4];
                        GdnConvParams pc_c{conv_dim, m.linear_conv_kernel_dim, lg.gdn.conv_b.valid() ? 1u : 0u,
                                           1u, lg.gdn.w_qkvz.out_f};
                        [enc setBytes:&pc_c length:sizeof(pc_c) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((conv_dim + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setComputePipelineState:p_gdn_delta];
                        [enc setBuffer:ws.conv_scratch offset:0 atIndex:0];
                        [enc setBuffer:ws.ab_buf offset:0 atIndex:1];
                        bind_slice(enc, lg.gdn.A_log, 2);
                        bind_slice(enc, lg.gdn.dt_bias, 3);
                        [enc setBuffer:lg.gdn.recurrent_state offset:0 atIndex:4];
                        [enc setBuffer:ws.gdn_out offset:0 atIndex:5];
                        GdnDeltaParams pc_d{m.linear_num_key_heads, m.linear_num_value_heads,
                                            m.linear_key_head_dim, m.linear_value_head_dim,
                                            1u, conv_dim, ab_dim};
                        [enc setBytes:&pc_d length:sizeof(pc_d) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(m.linear_num_value_heads, m.linear_value_head_dim / 32u, 1)
                            threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];

                        [enc setComputePipelineState:p_gdn_norm];
                        [enc setBuffer:ws.gdn_out offset:0 atIndex:0];
                        [enc setBuffer:ws.proj_buf offset:0 atIndex:1];
                        bind_slice(enc, lg.gdn.norm_w, 2);
                        GdnNormParams pc_n{m.linear_value_head_dim, m.linear_num_value_heads, conv_dim,
                                           lg.gdn.w_qkvz.out_f, is_rotated ? had_out_block : 0u, m.rms_norm_eps, 1u};
                        [enc setBytes:&pc_n length:sizeof(pc_n) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(m.linear_num_value_heads, 1u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    timed(bucket_for(lg.gdn.w_out.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                        encode_gemm(enc, ws.gdn_out, lg.gdn.w_out, ws.x_res, 1u, true);
                    });
                } else {
                    timed(bucket_for(lg.attn.w_qkvg.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                        encode_gemm(enc, ws.x_norm, lg.attn.w_qkvg, ws.proj_buf, 1u, false);
                    });
                    timed(out->qsa_ms, ^(id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:p_qsa_prep];
                        [enc setBuffer:ws.proj_buf offset:0 atIndex:0];
                        bind_slice(enc, lg.attn.q_norm_w, 1);
                        bind_slice(enc, lg.attn.k_norm_w, 2);
                        [enc setBuffer:ws.d_cur_pos offset:0 atIndex:3];
                        [enc setBuffer:ws.q_work offset:0 atIndex:4];
                        [enc setBuffer:(m.attn_output_gate ? ws.gate_buf : ws.dummy) offset:0 atIndex:5];
                        [enc setBuffer:lg.attn.k_cache offset:0 atIndex:6];
                        [enc setBuffer:(lg.attn.k_scales ? lg.attn.k_scales : ws.dummy) offset:0 atIndex:7];
                        [enc setBuffer:lg.attn.v_cache offset:0 atIndex:8];
                        [enc setBuffer:(lg.attn.v_scales ? lg.attn.v_scales : ws.dummy) offset:0 atIndex:9];
                        QsaPrepParams pc_p{
                            m.num_attention_heads, m.num_key_value_heads, m.head_dim,
                            m.attn_output_gate ? 1u : 0u, rotary_dim, m.rope_theta, m.rms_norm_eps,
                            m.kv_int8_hadamard ? 1u : 0u, 1u, lg.attn.w_qkvg.out_f
                        };
                        [enc setBytes:&pc_p length:sizeof(pc_p) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(m.num_attention_heads + 2u * m.num_key_value_heads, 1u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                        [enc setComputePipelineState:p_qsa_decode];
                        [enc setBuffer:ws.q_work offset:0 atIndex:0];
                        [enc setBuffer:lg.attn.k_cache offset:0 atIndex:1];
                        [enc setBuffer:(lg.attn.k_scales ? lg.attn.k_scales : ws.dummy) offset:0 atIndex:2];
                        [enc setBuffer:lg.attn.v_cache offset:0 atIndex:3];
                        [enc setBuffer:(lg.attn.v_scales ? lg.attn.v_scales : ws.dummy) offset:0 atIndex:4];
                        [enc setBuffer:ws.d_cur_pos offset:0 atIndex:5];
                        [enc setBuffer:ws.attn_part_o offset:0 atIndex:6];
                        [enc setBuffer:ws.attn_part_ml offset:0 atIndex:7];
                        QsaDecodeParams pc_dec{
                            m.num_attention_heads, m.num_key_value_heads, m.head_dim,
                            kQsaNumSplits, m.kv_int8_hadamard ? 1u : 0u, 1u
                        };
                        [enc setBytes:&pc_dec length:sizeof(pc_dec) atIndex:8];
                        {
                            uint32_t rep = m.num_attention_heads / m.num_key_value_heads;
                            [enc dispatchThreadgroups:MTLSizeMake(m.num_key_value_heads, kQsaNumSplits, 1u)
                                threadsPerThreadgroup:MTLSizeMake(32, rep, 1)];
                        }

                        [enc setComputePipelineState:p_qsa_reduce];
                        [enc setBuffer:ws.attn_part_o offset:0 atIndex:0];
                        [enc setBuffer:ws.attn_part_ml offset:0 atIndex:1];
                        [enc setBuffer:(m.attn_output_gate ? ws.gate_buf : ws.dummy) offset:0 atIndex:2];
                        [enc setBuffer:ws.attn_out offset:0 atIndex:3];
                        QsaReduceParams pc_red{
                            m.num_attention_heads, m.head_dim, kQsaNumSplits,
                            m.attn_output_gate ? 1u : 0u, is_rotated ? had_o_block : 0u,
                            m.kv_int8_hadamard ? 1u : 0u, 1u
                        };
                        [enc setBytes:&pc_red length:sizeof(pc_red) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(m.num_attention_heads, 1u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    });
                    timed(bucket_for(lg.attn.w_o.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                        encode_gemm(enc, ws.attn_out, lg.attn.w_o, ws.x_res, 1u, true);
                    });
                }
                timed(out->rmsnorm_ms, ^(id<MTLComputeCommandEncoder> enc) {
                    encode_rmsnorm(enc, ws.x_res, lg.post_norm_w, ws.x_norm, 1u);
                });
                timed(bucket_for(lg.mlp.w_gate_up.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                    encode_gemm(enc, ws.x_norm, lg.mlp.w_gate_up, ws.proj_buf, 1u, false);
                });
                timed(out->mlp_act_ms, ^(id<MTLComputeCommandEncoder> enc) {
                    bool do_had = is_rotated && (had_down_block > 0u) && ((m.intermediate_size % had_down_block) == 0u);
                    uint32_t blk = do_had ? had_down_block : m.intermediate_size;
                    uint32_t n_groups = do_had ? (m.intermediate_size / blk) : ((m.intermediate_size + 255u) / 256u);
                    [enc setComputePipelineState:p_mlp];
                    [enc setBuffer:ws.proj_buf offset:0 atIndex:0];
                    [enc setBuffer:ws.mlp_act offset:0 atIndex:1];
                    MlpParams pc_m{blk, m.intermediate_size, do_had ? 1u : 0u, 1u};
                    [enc setBytes:&pc_m length:sizeof(pc_m) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1u, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                timed(bucket_for(lg.mlp.w_down.dtype), ^(id<MTLComputeCommandEncoder> enc) {
                    encode_gemm(enc, ws.mlp_act, lg.mlp.w_down, ws.x_res, 1u, true);
                });
            }
            timed(out->gemv_w8_lm_ms, ^(id<MTLComputeCommandEncoder> enc) {
                encode_lm_head_and_argmax(enc, 1u);
            });
            auto t_all1 = std::chrono::steady_clock::now();
            out->total_ms = std::chrono::duration<double, std::milli>(t_all1 - t_all0).count();
            return true;
        }
    }
};

} // namespace codi::metal_backend

// ---------------------------------------------------------------------------
// ABI C (include/codi/c_api.h + src/engine_metal.hpp)
// ---------------------------------------------------------------------------

struct codi_engine_handle {
    std::unique_ptr<codi::metal_backend::MetalEngine> eng;
};

extern "C" {

codi_engine_t* codi_engine_open(const char* model_path, int32_t device_index, char* err_buf, size_t err_cap) {
    if (!model_path) {
        codi::metal_backend::copy_err("model_path is null", err_buf, err_cap);
        return nullptr;
    }
    auto eng = std::make_unique<codi::metal_backend::MetalEngine>();
    eng->model_path = model_path;
    eng->requested_device_index = device_index;
    std::string err;
    if (!eng->file.open(model_path, true, &err)) {
        codi::metal_backend::copy_err(err, err_buf, err_cap);
        return nullptr;
    }
    if (!eng->init_gpu(&err)) {
        codi::metal_backend::copy_err(err, err_buf, err_cap);
        return nullptr;
    }
    return new codi_engine_handle{std::move(eng)};
}

void codi_engine_close(codi_engine_t* eng) {
    delete eng;
}

int codi_engine_get_info(codi_engine_t* eng, codi_model_info_t* out_info) {
    if (!eng || !out_info) return -1;
    const auto& e = *eng->eng;
    const auto& m = e.file.manifest();
    out_info->hidden_size         = m.hidden_size;
    out_info->intermediate_size   = m.intermediate_size;
    out_info->num_layers          = m.num_layers;
    out_info->active_vocab_size   = m.active_vocab_size;
    out_info->full_vocab_size     = m.full_vocab_size;
    out_info->codi_k              = m.codi_k;
    out_info->has_prefix_snapshot = e.has_prefix_snapshot ? 1u : 0u;
    out_info->prefix_num_tokens   = m.prefix_num_tokens;
    out_info->mmap_bytes          = e.file.file_size();
    out_info->vram_weights_bytes  = e.vram_weights_bytes;
    out_info->vram_state_bytes    = e.vram_state_bytes;
    return 0;
}

int codi_engine_reset_session(codi_engine_t* eng, int restore_prefix_snapshot) {
    if (!eng) return -1;
    return eng->eng->reset_session(restore_prefix_snapshot != 0) ? 0 : -1;
}

int codi_engine_prefill(codi_engine_t* eng, const uint32_t* token_ids, size_t num_tokens) {
    if (!eng) return -1;
    return eng->eng->prefill(token_ids, num_tokens) ? 0 : -1;
}

int codi_engine_step_codi(codi_engine_t* eng, uint32_t num_steps) {
    if (!eng) return -1;
    return eng->eng->step_codi(num_steps) ? 0 : -1;
}

int codi_engine_decode_greedy(codi_engine_t* eng, uint32_t* out_token_id) {
    if (!eng || !out_token_id) return -1;
    return eng->eng->decode_greedy(out_token_id) ? 0 : -1;
}

size_t codi_engine_eval_logits(codi_engine_t* eng,
                               const uint32_t* prompt_ids,
                               size_t num_tokens,
                               int run_codi,
                               int use_prefix_snapshot,
                               float* out_logits,
                               size_t max_logits) {
    if (!eng || !out_logits) return 0;
    auto& e = *eng->eng;
    e.processing.store(true);
    if (!e.reset_session(use_prefix_snapshot != 0)) { e.processing.store(false); return 0; }
    if (num_tokens > 0 && !e.prefill(prompt_ids, num_tokens)) { e.processing.store(false); return 0; }
    uint32_t k = (run_codi != 0) ? e.file.manifest().codi_k : 0u;
    uint32_t tok = 0;
    if (!e.run_codi_and_sample_graph(k, &tok)) { e.processing.store(false); return 0; }
    size_t written = e.copy_last_logits(out_logits, max_logits);
    e.processing.store(false);
    return written;
}

int codi_engine_run_codi_and_sample_graph(codi_engine_t* eng, uint32_t num_steps, uint32_t* out_token_id) {
    if (!eng) return -1;
    return eng->eng->run_codi_and_sample_graph(num_steps, out_token_id) ? 0 : -1;
}

int codi_engine_decode_step_graph(codi_engine_t* eng, uint32_t in_token_id, uint32_t* out_next_token_id) {
    if (!eng) return -1;
    return eng->eng->decode_step_graph(in_token_id, out_next_token_id) ? 0 : -1;
}

size_t codi_engine_copy_last_logits(codi_engine_t* eng, float* out_logits, size_t max_logits) {
    if (!eng || !out_logits) return 0;
    return eng->eng->copy_last_logits(out_logits, max_logits);
}

void codi_engine_hibernate(codi_engine_t* eng) {
    if (eng && !eng->eng->hibernated) {
        eng->eng->release_gpu_resources();
        eng->eng->hibernated = true;
    }
}

int codi_engine_wake(codi_engine_t* eng, char* err_buf, size_t err_cap) {
    if (!eng) return -1;
    if (!eng->eng->hibernated) return 0;
    std::string err;
    if (!eng->eng->init_gpu(&err)) {
        codi::metal_backend::copy_err(err, err_buf, err_cap);
        return -1;
    }
    return 0;
}

int codi_engine_is_hibernated(codi_engine_t* eng) {
    return (eng && eng->eng->hibernated) ? 1 : 0;
}

int codi_engine_profile_step(codi_engine_t* eng, codi_profile_breakdown_t* out_prof) {
    if (!eng || !out_prof) return -1;
    return eng->eng->profile_one_step(out_prof) ? 0 : -1;
}

int codi_engine_verify_tokens(codi_engine_t* eng,
                              const uint32_t* draft_tokens,
                              size_t n_draft,
                              uint32_t* out_tokens,
                              size_t* out_n_accepted) {
    if (!eng || !draft_tokens || n_draft == 0 || !out_tokens || !out_n_accepted) return -1;
    return eng->eng->verify_tokens(draft_tokens, n_draft, out_tokens, out_n_accepted) ? 0 : -1;
}

int codi_metal_get_device_info(codi_engine_t* eng,
                               char* name_buf,
                               size_t name_cap,
                               uint32_t* out_max_threads_per_threadgroup,
                               uint32_t* out_has_unified_memory,
                               uint64_t* out_recommended_max_working_set_bytes) {
    if (!eng || !eng->eng->device) return -1;
    @autoreleasepool {
        id<MTLDevice> dev = eng->eng->device;
        if (name_buf && name_cap > 0) {
            const char* cname = [[dev name] UTF8String];
            if (cname) {
                std::strncpy(name_buf, cname, name_cap - 1);
                name_buf[name_cap - 1] = '\0';
            } else {
                name_buf[0] = '\0';
            }
        }
        if (out_max_threads_per_threadgroup) {
            MTLSize mt = [dev maxThreadsPerThreadgroup];
            *out_max_threads_per_threadgroup = static_cast<uint32_t>(mt.width);
        }
        if (out_has_unified_memory) {
            *out_has_unified_memory = [dev hasUnifiedMemory] ? 1u : 0u;
        }
        if (out_recommended_max_working_set_bytes) {
            *out_recommended_max_working_set_bytes = static_cast<uint64_t>([dev recommendedMaxWorkingSetSize]);
        }
        return 0;
    }
}

} // extern "C"
