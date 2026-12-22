// src/engine_vulkan.cpp — Runtime C++20 Vulkan 1.2+ (SPIR-V) para codi-engine
// Compatible con AMD Wave64 (Vega 7 GCN5, Raphael RDNA2) y Wave32 (Radeon 780M RDNA3),
// layout canónico .bacodi sin repacking y 1 VkCommandBuffer pre-grabado por paso.

#include "engine_vulkan.hpp"
#include "bacodi_mmap.hpp"
#include "codi/c_api.h"
#include "vulkan_shaders_embedded.hpp"

#include <vulkan/vulkan.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace codi::vk_backend {
namespace {

constexpr uint32_t kQsaNumSplits = 32;
constexpr uint32_t kArgmaxBlocks = 64;
constexpr VkDeviceSize kMaxSlabBytes = 1536ULL * 1024ULL * 1024ULL; // 1.5 GiB per slab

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

static VkDeviceSize align_up(VkDeviceSize val, VkDeviceSize align) {
    return (val + align - 1) & ~(align - 1);
}

struct BufferSlice {
    VkBuffer     buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    VkDeviceSize size   = 0;
    uint8_t*     mapped = nullptr; // non-null if backed by host-visible memory
    bool valid() const noexcept { return buffer != VK_NULL_HANDLE && size > 0; }
};

struct Slab {
    VkBuffer       buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize   capacity = 0;
    VkDeviceSize   used = 0;
    uint8_t*       mapped = nullptr;
    bool           host_visible = false;
};

struct ComputePipeline {
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout      layout = VK_NULL_HANDLE;
    VkPipeline            pipeline = VK_NULL_HANDLE;
};

struct VkTensor {
    BufferSlice data;
    BufferSlice scales;
    BufferSlice bias;
    fmt::Dtype  dtype = fmt::Dtype::FP32;
    uint32_t    out_f = 0;
    uint32_t    in_f  = 0;
};

struct GemvOp {
    VkTensor*       tensor = nullptr;
    VkDescriptorSet dset   = VK_NULL_HANDLE;
    bool            add_residual = false;
};

struct GdnLayerVk {
    VkTensor w_qkvz;
    VkTensor w_ab;
    VkTensor w_out;
    BufferSlice conv_w;
    BufferSlice conv_b;
    BufferSlice A_log;
    BufferSlice dt_bias;
    BufferSlice norm_w;

    BufferSlice conv_state;
    BufferSlice recurrent_state;
    BufferSlice snap_conv_state;
    BufferSlice snap_recurrent_state;

    VkDescriptorSet ds_qkvz = VK_NULL_HANDLE;
    VkDescriptorSet ds_ab   = VK_NULL_HANDLE;
    VkDescriptorSet ds_conv = VK_NULL_HANDLE;
    VkDescriptorSet ds_delta = VK_NULL_HANDLE;
    VkDescriptorSet ds_norm_gate = VK_NULL_HANDLE;
    VkDescriptorSet ds_out  = VK_NULL_HANDLE;
};

struct AttnLayerVk {
    VkTensor w_qkvg;
    VkTensor w_o;
    BufferSlice q_norm_w;
    BufferSlice k_norm_w;

    BufferSlice k_cache;
    BufferSlice v_cache;
    BufferSlice k_scales;
    BufferSlice v_scales;

    BufferSlice snap_k_cache;
    BufferSlice snap_v_cache;
    BufferSlice snap_k_scales;
    BufferSlice snap_v_scales;

    VkDescriptorSet ds_qkvg   = VK_NULL_HANDLE;
    VkDescriptorSet ds_prep   = VK_NULL_HANDLE;
    VkDescriptorSet ds_decode = VK_NULL_HANDLE;
    VkDescriptorSet ds_reduce = VK_NULL_HANDLE;
    VkDescriptorSet ds_o      = VK_NULL_HANDLE;
};

struct MlpLayerVk {
    VkTensor w_gate_up;
    VkTensor w_down;
    VkDescriptorSet ds_gate_up = VK_NULL_HANDLE;
    VkDescriptorSet ds_act     = VK_NULL_HANDLE;
    VkDescriptorSet ds_down    = VK_NULL_HANDLE;
};

struct LayerVk {
    bool is_full_attn = false;
    BufferSlice in_norm_w;
    BufferSlice post_norm_w;
    VkDescriptorSet ds_in_norm   = VK_NULL_HANDLE;
    VkDescriptorSet ds_post_norm = VK_NULL_HANDLE;
    GdnLayerVk  gdn;
    AttnLayerVk attn;
    MlpLayerVk  mlp;
};

struct WorkspaceVk {
    BufferSlice x_res;
    BufferSlice x_norm;
    BufferSlice proj_buf;
    BufferSlice ab_buf;
    BufferSlice conv_scratch;
    BufferSlice gdn_out;
    BufferSlice q_work;
    BufferSlice gate_buf;
    BufferSlice attn_part_o;
    BufferSlice attn_part_ml;
    BufferSlice attn_out;
    BufferSlice mlp_act;
    BufferSlice logits;
    BufferSlice argmax_vals;
    BufferSlice argmax_idxs;
    BufferSlice d_cur_pos;
    BufferSlice d_in_token;
    BufferSlice d_out_token;
    BufferSlice dummy;
};

// Push constant structs (std430 / scalar, <= 128 bytes)
struct PcEmbed { uint32_t hidden_size; uint32_t mode; uint32_t is_pruned; uint32_t num_rows; uint32_t full_vocab_size; };
struct PcRmsNorm { uint32_t hidden_size; float eps; uint32_t has_weight; };
struct PcGemvW4 { uint32_t out_f; uint32_t in_f; uint32_t group_size; uint32_t has_bias; uint32_t add_residual; };
struct PcGemvW8 { uint32_t out_f; uint32_t in_f; uint32_t has_bias; uint32_t add_residual; };
struct PcGemvFp { uint32_t out_f; uint32_t in_f; uint32_t has_bias; uint32_t add_residual; };
struct PcGemvLloyd { uint32_t out_f; uint32_t in_f; uint32_t bits; uint32_t has_bias; uint32_t add_residual; };
struct PcGemmCoop { uint32_t M; uint32_t N; uint32_t K; uint32_t group_size; uint32_t has_bias; uint32_t add_residual; };
struct PcGdnConv { uint32_t conv_dim; uint32_t conv_k; uint32_t has_bias; };
struct PcGdnDelta { uint32_t num_k_heads; uint32_t num_v_heads; uint32_t head_k_dim; uint32_t head_v_dim; };
struct PcGdnNorm { uint32_t head_v_dim; uint32_t z_offset; uint32_t had_out_block; float eps; };
struct PcQsaPrep {
    uint32_t num_q_heads; uint32_t num_kv_heads; uint32_t head_dim; uint32_t attn_output_gate;
    uint32_t rotary_dim; float rope_theta; float eps; uint32_t kv_int8;
};
struct PcQsaDecode { uint32_t num_q_heads; uint32_t num_kv_heads; uint32_t head_dim; uint32_t num_splits; uint32_t kv_int8; };
struct PcQsaReduce { uint32_t head_dim; uint32_t num_splits; uint32_t has_gate; uint32_t had_o_block; uint32_t kv_int8; };
struct PcMlp { uint32_t blk; uint32_t do_hadamard; };
struct PcCodiBridge { uint32_t hidden_size; uint32_t h_outer_dim; float eps; uint32_t is_rotated; uint32_t has_gamma; };
struct PcArgmax1 { uint32_t vocab_size; uint32_t num_blocks; };
struct PcArgmax2 { uint32_t num_blocks; uint32_t has_act_to_orig; };

} // namespace

class VulkanEngine {
public:
    BacodiMmap file;
    std::string model_path;
    int32_t requested_device_index = -1;

    VkInstance       instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys_dev = VK_NULL_HANDLE;
    VkDevice         device   = VK_NULL_HANDLE;
    VkQueue          queue    = VK_NULL_HANDLE;
    uint32_t         queue_family = 0;

    VkPhysicalDeviceProperties       dev_props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint32_t subgroup_size = 32;          // Active wave/subgroup size (32 on RDNA2/3/3.5/4, 64 on Vega/GCN5)
    bool     use_required_subgroup_size = false;
    bool     fp16_supported = false;
    bool     storage_16bit = false;
    bool     storage_8bit = false;
    bool     coop_mat_supported = false;
    VkDeviceSize min_ssbo_align = 256;

    VkCommandPool    cmd_pool = VK_NULL_HANDLE;
    VkDescriptorPool desc_pool = VK_NULL_HANDLE;
    VkFence          fence = VK_NULL_HANDLE;
    VkCommandBuffer  util_cmd = VK_NULL_HANDLE;
    VkCommandBuffer  prefill_one_cmd = VK_NULL_HANDLE;
    VkCommandBuffer  codi_cmd = VK_NULL_HANDLE;
    VkCommandBuffer  decode_cmd = VK_NULL_HANDLE;
    uint32_t         codi_cmd_k = 0;
    bool             decode_cmd_recorded = false;
    bool             prefill_one_recorded = false;

    // Staging buffer (only used if device has no large DEVICE_LOCAL|HOST_VISIBLE heap)
    Slab staging_slab;

    // Slabs for weights, state, and host-visible control/logits
    std::vector<Slab> weight_slabs;
    std::vector<Slab> state_slabs;
    Slab              ctrl_slab;

    uint64_t vram_weights_bytes = 0;
    uint64_t vram_state_bytes = 0;

    // Pipelines
    ComputePipeline p_embed;
    ComputePipeline p_rmsnorm;
    ComputePipeline p_gemv_w4;
    ComputePipeline p_gemv_w8;
    ComputePipeline p_gemv_fp16;
    ComputePipeline p_gemv_fp32;
    ComputePipeline p_gemv_lloyd;
    ComputePipeline p_gemv_e8;
    ComputePipeline p_gemm_w4_coop;
    ComputePipeline p_gdn_conv;
    ComputePipeline p_gdn_delta;
    ComputePipeline p_gdn_norm;
    ComputePipeline p_qsa_prep;
    ComputePipeline p_qsa_decode;
    ComputePipeline p_qsa_reduce;
    ComputePipeline p_mlp;
    ComputePipeline p_codi_bridge;
    ComputePipeline p_argmax1;
    ComputePipeline p_argmax2;
    ComputePipeline p_inc_pos;

    // Model tensors & descriptor sets
    std::vector<LayerVk> layers;
    VkTensor    embed_tokens;
    VkTensor    lm_head;
    BufferSlice d_norm_w;
    BufferSlice d_h_outer;
    BufferSlice d_gamma_final;
    BufferSlice d_act_to_orig;
    BufferSlice d_orig_to_act;
    BufferSlice d_e8_cb;
    bool        embed_is_pruned = false;
    WorkspaceVk ws{};

    VkDescriptorSet ds_embed = VK_NULL_HANDLE;
    VkDescriptorSet ds_codi_bridge = VK_NULL_HANDLE;
    VkDescriptorSet ds_final_norm = VK_NULL_HANDLE;
    VkDescriptorSet ds_lm_head = VK_NULL_HANDLE;
    VkDescriptorSet ds_argmax1 = VK_NULL_HANDLE;
    VkDescriptorSet ds_argmax2 = VK_NULL_HANDLE;
    VkDescriptorSet ds_inc_pos = VK_NULL_HANDLE;

    bool     is_rotated = false;
    bool     has_pruned_lm_head = false;
    bool     has_prefix_snapshot = false;
    uint32_t max_ctx = 4096;
    uint32_t had_down_block = 0;
    uint32_t had_o_block = 0;
    uint32_t had_out_block = 0;
    uint32_t h_outer_dim = 0;
    uint32_t rotary_dim = 0;
    bool     hibernated = false;
    std::atomic<bool> processing{false};

    ~VulkanEngine() {
        release_gpu_resources();
        if (instance != VK_NULL_HANDLE) {
            vkDestroyInstance(instance, nullptr);
            instance = VK_NULL_HANDLE;
        }
    }

    int32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred,
                             VkDeviceSize min_heap_bytes = 0) const {
        int32_t fallback = -1;
        for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
            if ((type_bits & (1u << i)) == 0) continue;
            auto flags = mem_props.memoryTypes[i].propertyFlags;
            auto heap_sz = mem_props.memoryHeaps[mem_props.memoryTypes[i].heapIndex].size;
            if ((flags & required) != required) continue;
            if (min_heap_bytes > 0 && heap_sz < min_heap_bytes) continue;
            if ((flags & preferred) == preferred) return static_cast<int32_t>(i);
            if (fallback < 0) fallback = static_cast<int32_t>(i);
        }
        return fallback;
    }

    bool create_slab(Slab& s, VkDeviceSize bytes, bool want_host_visible, bool prefer_device_local, std::string* err_out) {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = bytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (vkCreateBuffer(device, &bci, nullptr, &s.buffer) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateBuffer failed";
            return false;
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, s.buffer, &req);

        int32_t mem_idx = -1;
        if (want_host_visible && prefer_device_local) {
            // Try unified memory (DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT) first
            mem_idx = find_memory_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                bytes);
        }
        if (mem_idx < 0 && want_host_visible) {
            mem_idx = find_memory_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0);
        }
        if (mem_idx < 0 && prefer_device_local) {
            mem_idx = find_memory_type(req.memoryTypeBits,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                0);
        }
        if (mem_idx < 0) {
            mem_idx = find_memory_type(req.memoryTypeBits, 0, 0, 0);
        }
        if (mem_idx < 0) {
            vkDestroyBuffer(device, s.buffer, nullptr);
            s.buffer = VK_NULL_HANDLE;
            if (err_out) *err_out = "No suitable Vulkan memory type found";
            return false;
        }

        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = static_cast<uint32_t>(mem_idx);
        if (vkAllocateMemory(device, &mai, nullptr, &s.memory) != VK_SUCCESS) {
            vkDestroyBuffer(device, s.buffer, nullptr);
            s.buffer = VK_NULL_HANDLE;
            if (err_out) *err_out = "vkAllocateMemory failed for " + std::to_string(bytes) + " bytes";
            return false;
        }
        if (vkBindBufferMemory(device, s.buffer, s.memory, 0) != VK_SUCCESS) {
            vkFreeMemory(device, s.memory, nullptr);
            vkDestroyBuffer(device, s.buffer, nullptr);
            s.buffer = VK_NULL_HANDLE;
            s.memory = VK_NULL_HANDLE;
            if (err_out) *err_out = "vkBindBufferMemory failed";
            return false;
        }

        s.capacity = bytes;
        s.used = 0;
        auto flags = mem_props.memoryTypes[mem_idx].propertyFlags;
        s.host_visible = (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        if (s.host_visible) {
            void* ptr = nullptr;
            if (vkMapMemory(device, s.memory, 0, bytes, 0, &ptr) == VK_SUCCESS) {
                s.mapped = static_cast<uint8_t*>(ptr);
            }
        }
        return true;
    }

    void destroy_slab(Slab& s) {
        if (s.mapped && s.memory != VK_NULL_HANDLE) {
            vkUnmapMemory(device, s.memory);
            s.mapped = nullptr;
        }
        if (s.buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, s.buffer, nullptr);
            s.buffer = VK_NULL_HANDLE;
        }
        if (s.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, s.memory, nullptr);
            s.memory = VK_NULL_HANDLE;
        }
        s.capacity = 0;
        s.used = 0;
    }

    BufferSlice alloc_from_slabs(std::vector<Slab>& slabs, VkDeviceSize bytes, bool is_state, std::string* err_out) {
        if (bytes == 0) return {};
        VkDeviceSize aligned = align_up(bytes, min_ssbo_align);
        for (auto& s : slabs) {
            VkDeviceSize off = align_up(s.used, min_ssbo_align);
            if (off + aligned <= s.capacity) {
                s.used = off + aligned;
                if (is_state) vram_state_bytes += aligned;
                else          vram_weights_bytes += aligned;
                return BufferSlice{s.buffer, off, bytes, s.mapped ? (s.mapped + off) : nullptr};
            }
        }
        // Allocate new slab: at least 64 MiB (or exact needed for small models)
        VkDeviceSize slab_cap = std::max<VkDeviceSize>(aligned, is_state ? (32ULL << 20) : (256ULL << 20));
        if (slab_cap > kMaxSlabBytes && aligned <= kMaxSlabBytes) slab_cap = kMaxSlabBytes;
        if (file.file_size() < (64ULL << 20)) {
            slab_cap = std::max<VkDeviceSize>(aligned, 16ULL << 20);
        }
        Slab ns{};
        // Prefer DEVICE_LOCAL | HOST_VISIBLE (unified iGPU memory, 0 staging copies!)
        if (!create_slab(ns, slab_cap, true, true, err_out)) {
            // Fallback to pure DEVICE_LOCAL
            if (!create_slab(ns, slab_cap, false, true, err_out)) {
                return {};
            }
        }
        slabs.push_back(ns);
        auto& s = slabs.back();
        s.used = aligned;
        if (is_state) vram_state_bytes += aligned;
        else          vram_weights_bytes += aligned;
        return BufferSlice{s.buffer, 0, bytes, s.mapped ? s.mapped : nullptr};
    }

    bool submit_and_wait(VkCommandBuffer cmd) {
        vkResetFences(device, 1, &fence);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        if (vkQueueSubmit(queue, 1, &si, fence) != VK_SUCCESS) return false;
        return vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS;
    }

    bool upload_to_slice(const BufferSlice& dst, const void* src, VkDeviceSize bytes, std::string* err_out) {
        if (bytes == 0) return true;
        if (dst.mapped != nullptr) {
            std::memcpy(dst.mapped, src, bytes);
            return true;
        }
        // Staging fallback for non-host-visible DEVICE_LOCAL memory
        constexpr VkDeviceSize kChunk = 32ULL << 20;
        if (staging_slab.buffer == VK_NULL_HANDLE) {
            if (!create_slab(staging_slab, kChunk, true, false, err_out)) return false;
        }
        const uint8_t* p = static_cast<const uint8_t*>(src);
        VkDeviceSize copied = 0;
        while (copied < bytes) {
            VkDeviceSize n = std::min<VkDeviceSize>(kChunk, bytes - copied);
            std::memcpy(staging_slab.mapped, p + copied, n);
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            vkResetCommandBuffer(util_cmd, 0);
            vkBeginCommandBuffer(util_cmd, &bi);
            VkBufferCopy region{0, dst.offset + copied, n};
            vkCmdCopyBuffer(util_cmd, staging_slab.buffer, dst.buffer, 1, &region);
            vkEndCommandBuffer(util_cmd);
            if (!submit_and_wait(util_cmd)) {
                if (err_out) *err_out = "Staging upload failed";
                return false;
            }
            copied += n;
        }
        return true;
    }

    BufferSlice upload_bytes(const void* src, VkDeviceSize bytes, bool is_state, std::string* err_out) {
        BufferSlice sl = alloc_from_slabs(is_state ? state_slabs : weight_slabs, bytes, is_state, err_out);
        if (!sl.valid()) return {};
        if (!upload_to_slice(sl, src, bytes, err_out)) return {};
        return sl;
    }

    bool upload_named_tensor(const std::string& name, VkTensor& out, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (err_out) *err_out = "Missing tensor in .bacodi: " + name;
            return false;
        }
        out.dtype = te->dtype;
        out.out_f = te->shape[0];
        out.in_f  = (te->ndim >= 2) ? te->shape[1] : 1;
        // Zero repacking: upload canonical .bacodi bytes directly!
        out.data = upload_bytes(file.tensor_data(*te), te->data_bytes, false, err_out);
        if (!out.data.valid()) return false;

        const auto* se = file.find_scale_tensor(*te);
        if (se) {
            out.scales = upload_bytes(file.tensor_data(*se), se->data_bytes, false, err_out);
            if (!out.scales.valid()) return false;
        }
        const auto* be = file.find_tensor(name + ".bias");
        if (be) {
            out.bias = upload_bytes(file.tensor_data(*be), be->data_bytes, false, err_out);
            if (!out.bias.valid()) return false;
        }
        return true;
    }

    BufferSlice upload_f32_opt(const std::string& name, bool required, std::string* err_out) {
        const auto* te = file.find_tensor(name);
        if (!te) {
            if (required && err_out) *err_out = "Missing f32 tensor: " + name;
            return {};
        }
        return upload_bytes(file.tensor_data(*te), te->data_bytes, false, err_out);
    }

    bool create_pipeline(const uint32_t* spv_code, size_t spv_bytes, uint32_t num_bindings,
                         uint32_t pc_size, ComputePipeline& out, std::string* err_out,
                         bool allow_wave32 = true) {
        std::vector<VkDescriptorSetLayoutBinding> bindings(num_bindings);
        for (uint32_t i = 0; i < num_bindings; ++i) {
            bindings[i].binding = i;
            bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount = 1;
            bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = num_bindings;
        dsl_ci.pBindings = bindings.data();
        if (vkCreateDescriptorSetLayout(device, &dsl_ci, nullptr, &out.dsl) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateDescriptorSetLayout failed";
            return false;
        }

        VkPushConstantRange pcr{};
        pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        pcr.offset = 0;
        pcr.size = pc_size;

        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &out.dsl;
        pl_ci.pushConstantRangeCount = (pc_size > 0) ? 1u : 0u;
        pl_ci.pPushConstantRanges = (pc_size > 0) ? &pcr : nullptr;
        if (vkCreatePipelineLayout(device, &pl_ci, nullptr, &out.layout) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreatePipelineLayout failed";
            return false;
        }

        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = spv_bytes;
        sm_ci.pCode = spv_code;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateShaderModule failed";
            return false;
        }

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo req_sg{};
        req_sg.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        req_sg.requiredSubgroupSize = subgroup_size;

        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = mod;
        cp_ci.stage.pName = "main";
        if (allow_wave32 && use_required_subgroup_size) {
            cp_ci.stage.pNext = &req_sg;
        }
        cp_ci.layout = out.layout;

        VkResult r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &cp_ci, nullptr, &out.pipeline);
        vkDestroyShaderModule(device, mod, nullptr);
        if (r != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateComputePipelines failed";
            return false;
        }
        return true;
    }

    void destroy_pipeline(ComputePipeline& p) {
        if (p.pipeline != VK_NULL_HANDLE) { vkDestroyPipeline(device, p.pipeline, nullptr); p.pipeline = VK_NULL_HANDLE; }
        if (p.layout != VK_NULL_HANDLE)   { vkDestroyPipelineLayout(device, p.layout, nullptr); p.layout = VK_NULL_HANDLE; }
        if (p.dsl != VK_NULL_HANDLE)      { vkDestroyDescriptorSetLayout(device, p.dsl, nullptr); p.dsl = VK_NULL_HANDLE; }
    }

    VkDescriptorSet make_dset(VkDescriptorSetLayout dsl, const std::vector<BufferSlice>& slices) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = desc_pool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &dsl;
        VkDescriptorSet ds = VK_NULL_HANDLE;
        if (vkAllocateDescriptorSets(device, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;

        std::vector<VkDescriptorBufferInfo> infos(slices.size());
        std::vector<VkWriteDescriptorSet> writes(slices.size());
        for (size_t i = 0; i < slices.size(); ++i) {
            const BufferSlice& s = slices[i].valid() ? slices[i] : ws.dummy;
            infos[i].buffer = s.buffer;
            infos[i].offset = s.offset;
            infos[i].range  = align_up(s.size, 4);
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = ds;
            writes[i].dstBinding = static_cast<uint32_t>(i);
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            writes[i].pBufferInfo = &infos[i];
        }
        vkUpdateDescriptorSets(device, static_cast<uint32_t>(writes.size()), writes.data(), 0, nullptr);
        return ds;
    }

    const ComputePipeline& gemv_pipeline_for(fmt::Dtype dt) const {
        switch (dt) {
            case fmt::Dtype::W4_SYM_G32:
            case fmt::Dtype::W4_SYM_G64:
                return p_gemv_w4;
            case fmt::Dtype::W8_SYM_PC:
                return p_gemv_w8;
            case fmt::Dtype::FP16:
            case fmt::Dtype::W16_FP16:
                return p_gemv_fp16;
            case fmt::Dtype::W2_LLOYD_G64:
            case fmt::Dtype::W3_LLOYD_G64:
                return p_gemv_lloyd;
            case fmt::Dtype::W2_E8_G64:
                return p_gemv_e8;
            case fmt::Dtype::FP32:
            default:
                return p_gemv_fp32;
        }
    }

    VkDescriptorSet make_gemv_dset(const BufferSlice& x_buf, const VkTensor& w, const BufferSlice& y_buf) {
        const auto& p = gemv_pipeline_for(w.dtype);
        if (w.dtype == fmt::Dtype::W2_E8_G64) {
            return make_dset(p.dsl, {x_buf, w.data, w.scales, w.bias, y_buf, d_e8_cb});
        }
        if (w.dtype == fmt::Dtype::W4_SYM_G32 || w.dtype == fmt::Dtype::W4_SYM_G64 ||
            w.dtype == fmt::Dtype::W8_SYM_PC ||
            w.dtype == fmt::Dtype::W2_LLOYD_G64 || w.dtype == fmt::Dtype::W3_LLOYD_G64) {
            return make_dset(p.dsl, {x_buf, w.data, w.scales, w.bias, y_buf});
        }
        return make_dset(p.dsl, {x_buf, w.data, w.bias, y_buf});
    }

    static void cmd_compute_barrier(VkCommandBuffer cmd) {
        VkMemoryBarrier mb{};
        mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
    }

    void cmd_gemv(VkCommandBuffer cmd, VkDescriptorSet ds, const VkTensor& w, bool add_residual) {
        const auto& p = gemv_pipeline_for(w.dtype);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &ds, 0, nullptr);
        uint32_t has_bias = w.bias.valid() ? 1u : 0u;
        uint32_t add_res  = add_residual ? 1u : 0u;
        if (w.dtype == fmt::Dtype::W4_SYM_G32 || w.dtype == fmt::Dtype::W4_SYM_G64) {
            PcGemvW4 pc{w.out_f, w.in_f, (w.dtype == fmt::Dtype::W4_SYM_G32) ? 32u : 64u, has_bias, add_res};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        } else if (w.dtype == fmt::Dtype::W8_SYM_PC) {
            PcGemvW8 pc{w.out_f, w.in_f, has_bias, add_res};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        } else if (w.dtype == fmt::Dtype::W2_LLOYD_G64 || w.dtype == fmt::Dtype::W3_LLOYD_G64) {
            PcGemvLloyd pc{w.out_f, w.in_f, (w.dtype == fmt::Dtype::W3_LLOYD_G64) ? 3u : 2u, has_bias, add_res};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        } else {
            PcGemvFp pc{w.out_f, w.in_f, has_bias, add_res};
            vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        }
        uint32_t rows_per_wg = 4u;
        if (w.dtype == fmt::Dtype::W4_SYM_G32 || w.dtype == fmt::Dtype::W4_SYM_G64 ||
            w.dtype == fmt::Dtype::W8_SYM_PC ||
            w.dtype == fmt::Dtype::W2_LLOYD_G64 || w.dtype == fmt::Dtype::W3_LLOYD_G64 ||
            w.dtype == fmt::Dtype::W2_E8_G64) {
            rows_per_wg = 8u;
        }
        uint32_t groups = (w.out_f + rows_per_wg - 1u) / rows_per_wg;
        vkCmdDispatch(cmd, groups, 1, 1);
        cmd_compute_barrier(cmd);
    }

    void cmd_rmsnorm(VkCommandBuffer cmd, VkDescriptorSet ds, bool has_weight) {
        const auto& m = file.manifest();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_rmsnorm.layout, 0, 1, &ds, 0, nullptr);
        PcRmsNorm pc{m.hidden_size, m.rms_norm_eps, has_weight ? 1u : 0u};
        vkCmdPushConstants(cmd, p_rmsnorm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1, 1, 1);
        cmd_compute_barrier(cmd);
    }

    void cmd_embed_lookup(VkCommandBuffer cmd) {
        const auto& m = file.manifest();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_embed.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_embed.layout, 0, 1, &ds_embed, 0, nullptr);
        uint32_t mode = 1u;
        if (embed_tokens.dtype == fmt::Dtype::FP32) mode = 0u;
        else if (embed_tokens.dtype == fmt::Dtype::W8_SYM_PC) mode = 2u;
        PcEmbed pc{
            m.hidden_size,
            mode,
            embed_is_pruned ? 1u : 0u,
            embed_tokens.out_f,
            file.has_vocab() ? file.vocab().full_vocab_size : m.full_vocab_size
        };
        vkCmdPushConstants(cmd, p_embed.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, (m.hidden_size + 255u) / 256u, 1, 1);
        cmd_compute_barrier(cmd);
    }

    void cmd_codi_bridge(VkCommandBuffer cmd) {
        const auto& m = file.manifest();
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_codi_bridge.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_codi_bridge.layout, 0, 1, &ds_codi_bridge, 0, nullptr);
        bool has_gamma = is_rotated ? d_gamma_final.valid() : d_norm_w.valid();
        PcCodiBridge pc{m.hidden_size, h_outer_dim, m.rms_norm_eps, is_rotated ? 1u : 0u, has_gamma ? 1u : 0u};
        vkCmdPushConstants(cmd, p_codi_bridge.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1, 1, 1);
        cmd_compute_barrier(cmd);
    }

    void cmd_all_layers(VkCommandBuffer cmd) {
        const auto& m = file.manifest();
        const uint32_t conv_dim = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                  m.linear_num_value_heads * m.linear_value_head_dim;

        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            cmd_rmsnorm(cmd, lg.ds_in_norm, lg.in_norm_w.valid());

            if (!lg.is_full_attn) {
                cmd_gemv(cmd, lg.gdn.ds_qkvz, lg.gdn.w_qkvz, false);
                cmd_gemv(cmd, lg.gdn.ds_ab, lg.gdn.w_ab, false);

                // GDN conv1d + SiLU
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gdn_conv.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gdn_conv.layout, 0, 1, &lg.gdn.ds_conv, 0, nullptr);
                PcGdnConv pc_c{conv_dim, m.linear_conv_kernel_dim, lg.gdn.conv_b.valid() ? 1u : 0u};
                vkCmdPushConstants(cmd, p_gdn_conv.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_c), &pc_c);
                vkCmdDispatch(cmd, (conv_dim + 255u) / 256u, 1, 1);
                cmd_compute_barrier(cmd);

                // GDN Delta Rule (FP32)
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gdn_delta.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gdn_delta.layout, 0, 1, &lg.gdn.ds_delta, 0, nullptr);
                PcGdnDelta pc_d{m.linear_num_key_heads, m.linear_num_value_heads, m.linear_key_head_dim, m.linear_value_head_dim};
                vkCmdPushConstants(cmd, p_gdn_delta.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_d), &pc_d);
                vkCmdDispatch(cmd, m.linear_num_value_heads, m.linear_value_head_dim / 32u, 1);
                cmd_compute_barrier(cmd);

                // GDN RMSNormGated + H_out
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gdn_norm.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_gdn_norm.layout, 0, 1, &lg.gdn.ds_norm_gate, 0, nullptr);
                PcGdnNorm pc_n{m.linear_value_head_dim, conv_dim, is_rotated ? had_out_block : 0u, m.rms_norm_eps};
                vkCmdPushConstants(cmd, p_gdn_norm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_n), &pc_n);
                vkCmdDispatch(cmd, m.linear_num_value_heads, 1, 1);
                cmd_compute_barrier(cmd);

                cmd_gemv(cmd, lg.gdn.ds_out, lg.gdn.w_out, true);
            } else {
                cmd_gemv(cmd, lg.attn.ds_qkvg, lg.attn.w_qkvg, false);

                // QSA Prep + Write KV
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qsa_prep.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qsa_prep.layout, 0, 1, &lg.attn.ds_prep, 0, nullptr);
                PcQsaPrep pc_p{
                    m.num_attention_heads, m.num_key_value_heads, m.head_dim,
                    m.attn_output_gate ? 1u : 0u, rotary_dim, m.rope_theta, m.rms_norm_eps,
                    m.kv_int8_hadamard ? 1u : 0u
                };
                vkCmdPushConstants(cmd, p_qsa_prep.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_p), &pc_p);
                vkCmdDispatch(cmd, m.num_attention_heads + 2u * m.num_key_value_heads, 1, 1);
                cmd_compute_barrier(cmd);

                // QSA Decode Split-K
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qsa_decode.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qsa_decode.layout, 0, 1, &lg.attn.ds_decode, 0, nullptr);
                PcQsaDecode pc_dec{
                    m.num_attention_heads, m.num_key_value_heads, m.head_dim,
                    kQsaNumSplits, m.kv_int8_hadamard ? 1u : 0u
                };
                vkCmdPushConstants(cmd, p_qsa_decode.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_dec), &pc_dec);
                vkCmdDispatch(cmd, m.num_attention_heads, kQsaNumSplits, 1);
                cmd_compute_barrier(cmd);

                // QSA Reduce + Gate + H_o
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qsa_reduce.pipeline);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_qsa_reduce.layout, 0, 1, &lg.attn.ds_reduce, 0, nullptr);
                PcQsaReduce pc_red{
                    m.head_dim, kQsaNumSplits, m.attn_output_gate ? 1u : 0u,
                    is_rotated ? had_o_block : 0u, m.kv_int8_hadamard ? 1u : 0u
                };
                vkCmdPushConstants(cmd, p_qsa_reduce.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_red), &pc_red);
                vkCmdDispatch(cmd, m.num_attention_heads, 1, 1);
                cmd_compute_barrier(cmd);

                cmd_gemv(cmd, lg.attn.ds_o, lg.attn.w_o, true);
            }

            cmd_rmsnorm(cmd, lg.ds_post_norm, lg.post_norm_w.valid());
            cmd_gemv(cmd, lg.mlp.ds_gate_up, lg.mlp.w_gate_up, false);

            // MLP SwiGLU + Hadamard
            bool do_had = is_rotated && (had_down_block > 0u) && ((m.intermediate_size % had_down_block) == 0u);
            uint32_t blk = do_had ? had_down_block : m.intermediate_size;
            uint32_t n_groups = do_had ? (m.intermediate_size / blk) : ((m.intermediate_size + 255u) / 256u);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_mlp.pipeline);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_mlp.layout, 0, 1, &lg.mlp.ds_act, 0, nullptr);
            PcMlp pc_m{blk, do_had ? 1u : 0u};
            vkCmdPushConstants(cmd, p_mlp.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_m), &pc_m);
            vkCmdDispatch(cmd, n_groups, 1, 1);
            cmd_compute_barrier(cmd);

            cmd_gemv(cmd, lg.mlp.ds_down, lg.mlp.w_down, true);
        }

        // Increment cur_pos
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_inc_pos.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_inc_pos.layout, 0, 1, &ds_inc_pos, 0, nullptr);
        vkCmdDispatch(cmd, 1, 1, 1);
        cmd_compute_barrier(cmd);
    }

    void cmd_lm_head_and_argmax(VkCommandBuffer cmd) {
        const auto& m = file.manifest();
        cmd_rmsnorm(cmd, ds_final_norm, d_norm_w.valid());
        cmd_gemv(cmd, ds_lm_head, lm_head, false);

        uint32_t n_blocks = (m.active_vocab_size + 255u) / 256u;
        if (n_blocks > kArgmaxBlocks) n_blocks = kArgmaxBlocks;
        if (n_blocks < 1u) n_blocks = 1u;

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_argmax1.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_argmax1.layout, 0, 1, &ds_argmax1, 0, nullptr);
        PcArgmax1 pc1{m.active_vocab_size, n_blocks};
        vkCmdPushConstants(cmd, p_argmax1.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc1), &pc1);
        vkCmdDispatch(cmd, n_blocks, 1, 1);
        cmd_compute_barrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_argmax2.pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p_argmax2.layout, 0, 1, &ds_argmax2, 0, nullptr);
        PcArgmax2 pc2{n_blocks, d_act_to_orig.valid() ? 1u : 0u};
        vkCmdPushConstants(cmd, p_argmax2.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc2), &pc2);
        vkCmdDispatch(cmd, 1, 1, 1);
        cmd_compute_barrier(cmd);
    }

    bool init_vulkan_instance_and_device(std::string* err_out) {
        if (instance == VK_NULL_HANDLE) {
            uint32_t loader_ver = VK_API_VERSION_1_2;
            if (auto fn_ver = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(
                    vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion"))) {
                uint32_t v = 0;
                if (fn_ver(&v) == VK_SUCCESS && v >= VK_API_VERSION_1_3) {
                    loader_ver = VK_API_VERSION_1_3;
                }
            }

            VkApplicationInfo app{};
            app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app.pApplicationName = "codi-engine-vulkan";
            app.applicationVersion = VK_MAKE_VERSION(1, 0, 0);
            app.pEngineName = "codi-engine";
            app.engineVersion = VK_MAKE_VERSION(1, 0, 0);
            app.apiVersion = loader_ver;

            VkInstanceCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            ici.pApplicationInfo = &app;
            if (vkCreateInstance(&ici, nullptr, &instance) != VK_SUCCESS) {
                if (err_out) *err_out = "vkCreateInstance failed";
                return false;
            }
        }

        uint32_t dev_count = 0;
        vkEnumeratePhysicalDevices(instance, &dev_count, nullptr);
        if (dev_count == 0) {
            if (err_out) *err_out = "No Vulkan physical devices found";
            return false;
        }
        std::vector<VkPhysicalDevice> devs(dev_count);
        vkEnumeratePhysicalDevices(instance, &dev_count, devs.data());

        int32_t idx = requested_device_index;
        if (const char* env_dev = std::getenv("CODI_VK_DEVICE"); env_dev && env_dev[0] != '\0' && idx < 0) {
            idx = std::atoi(env_dev);
        }

        auto find_compute_qf = [](VkPhysicalDevice pd, uint32_t& out_qf) -> bool {
            uint32_t qf_count = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
            std::vector<VkQueueFamilyProperties> qfs(qf_count);
            vkGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
            for (uint32_t i = 0; i < qf_count; ++i) {
                if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                    out_qf = i;
                    return true;
                }
            }
            return false;
        };

        phys_dev = VK_NULL_HANDLE;
        if (idx >= 0 && static_cast<uint32_t>(idx) < dev_count) {
            uint32_t qf = 0;
            if (find_compute_qf(devs[idx], qf)) {
                phys_dev = devs[idx];
                queue_family = qf;
            }
        } else {
            // Auto-select: prefer INTEGRATED_GPU (e.g. RADV RAPHAEL / Vega 7 / 780M / Iris Xe), fallback to DISCRETE, then any
            for (int pass = 0; pass < 3 && phys_dev == VK_NULL_HANDLE; ++pass) {
                for (uint32_t i = 0; i < dev_count; ++i) {
                    VkPhysicalDeviceProperties p{};
                    vkGetPhysicalDeviceProperties(devs[i], &p);
                    bool match = (pass == 0 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
                                 (pass == 1 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ||
                                 (pass == 2);
                    uint32_t qf = 0;
                    if (match && find_compute_qf(devs[i], qf)) {
                        phys_dev = devs[i];
                        queue_family = qf;
                        break;
                    }
                }
            }
        }
        if (phys_dev == VK_NULL_HANDLE) {
            if (err_out) *err_out = "No Vulkan compute device available";
            return false;
        }

        // Probe available device extensions dynamically (100% vendor-agnostic)
        uint32_t ext_count = 0;
        vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_count, nullptr);
        std::vector<VkExtensionProperties> avail_exts(ext_count);
        vkEnumerateDeviceExtensionProperties(phys_dev, nullptr, &ext_count, avail_exts.data());
        auto has_ext = [&](const char* name) -> bool {
            for (const auto& e : avail_exts) {
                if (std::strcmp(e.extensionName, name) == 0) return true;
            }
            return false;
        };

        const bool has_sg_ctrl_ext  = has_ext(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        const bool has_coop_mat_ext = has_ext(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

        // Query properties + subgroup properties + subgroup size control properties
        VkPhysicalDeviceSubgroupSizeControlProperties sg_ctrl_props{};
        sg_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
        VkPhysicalDeviceSubgroupProperties sg_props{};
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        sg_props.pNext = &sg_ctrl_props;
        VkPhysicalDeviceProperties2 props2{};
        props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props2.pNext = &sg_props;
        vkGetPhysicalDeviceProperties2(phys_dev, &props2);

        dev_props = props2.properties;
        const bool is_vk13_dev = (dev_props.apiVersion >= VK_API_VERSION_1_3);
        subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 32u;
        min_ssbo_align = std::max<VkDeviceSize>(256, dev_props.limits.minStorageBufferOffsetAlignment);
        vkGetPhysicalDeviceMemoryProperties(phys_dev, &mem_props);

        // Query optional Vulkan 1.2 / 1.3 / CooperativeMatrix features dynamically
        VkPhysicalDeviceVulkan12Features feat12_avail{};
        feat12_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        VkPhysicalDevice16BitStorageFeatures feat16_avail{};
        feat16_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        VkPhysicalDeviceSubgroupSizeControlFeatures sg_ctrl_feat_avail{};
        sg_ctrl_feat_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_feat_avail{};
        coop_feat_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;

        void* feat_chain = &feat12_avail;
        feat12_avail.pNext = &feat16_avail;
        void** tail_pnext = &feat16_avail.pNext;
        if (is_vk13_dev || has_sg_ctrl_ext) {
            *tail_pnext = &sg_ctrl_feat_avail;
            tail_pnext = &sg_ctrl_feat_avail.pNext;
        }
        if (has_coop_mat_ext) {
            *tail_pnext = &coop_feat_avail;
            tail_pnext = &coop_feat_avail.pNext;
        }

        VkPhysicalDeviceFeatures2 feat2_avail{};
        feat2_avail.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
        feat2_avail.pNext = feat_chain;
        vkGetPhysicalDeviceFeatures2(phys_dev, &feat2_avail);

        fp16_supported = (feat12_avail.shaderFloat16 == VK_TRUE);
        storage_16bit  = (feat16_avail.storageBuffer16BitAccess == VK_TRUE);
        storage_8bit   = (feat12_avail.storageBuffer8BitAccess == VK_TRUE);

        // Automatic Wave32 on RDNA 2/3/3.5/4 (or any GPU supporting requiredSubgroupSize=32), Wave64 on Vega/GCN5!
        use_required_subgroup_size = false;
        if ((is_vk13_dev || has_sg_ctrl_ext) &&
            sg_ctrl_feat_avail.subgroupSizeControl == VK_TRUE &&
            sg_ctrl_props.minSubgroupSize <= 32u &&
            sg_ctrl_props.maxSubgroupSize >= 32u &&
            (sg_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0) {
            subgroup_size = 32u;
            use_required_subgroup_size = true;
        }

        // Probe VK_KHR_cooperative_matrix (16x16x16 FP16 -> FP32 subgroup WMMA for RDNA 3 / 3.5 / 4 / Turing+)
        coop_mat_supported = false;
        if (has_coop_mat_ext && coop_feat_avail.cooperativeMatrix == VK_TRUE &&
            fp16_supported &&
            feat12_avail.vulkanMemoryModel == VK_TRUE &&
            feat12_avail.vulkanMemoryModelDeviceScope == VK_TRUE &&
            codi::vk_spv::k_has_gemm_w4_coop) {
            auto fn_coop_props = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
                vkGetInstanceProcAddr(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
            if (fn_coop_props) {
                uint32_t prop_count = 0;
                if (fn_coop_props(phys_dev, &prop_count, nullptr) == VK_SUCCESS && prop_count > 0) {
                    std::vector<VkCooperativeMatrixPropertiesKHR> cprops(prop_count);
                    for (auto& cp : cprops) cp.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                    if (fn_coop_props(phys_dev, &prop_count, cprops.data()) == VK_SUCCESS) {
                        for (const auto& cp : cprops) {
                            if (cp.MSize == 16u && cp.NSize == 16u && cp.KSize == 16u &&
                                cp.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cp.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                                cp.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                cp.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                                cp.scope == VK_SCOPE_SUBGROUP_KHR) {
                                coop_mat_supported = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Enable only verified extensions and features
        std::vector<const char*> enabled_exts;
        if (use_required_subgroup_size && !is_vk13_dev && has_sg_ctrl_ext) {
            enabled_exts.push_back(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);
        }
        if (coop_mat_supported) {
            enabled_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
        }

        VkPhysicalDeviceVulkan12Features feat12_enable{};
        feat12_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        feat12_enable.shaderFloat16 = fp16_supported ? VK_TRUE : VK_FALSE;
        feat12_enable.storageBuffer8BitAccess = storage_8bit ? VK_TRUE : VK_FALSE;
        feat12_enable.uniformAndStorageBuffer8BitAccess = feat12_avail.uniformAndStorageBuffer8BitAccess;
        if (coop_mat_supported) {
            feat12_enable.vulkanMemoryModel = VK_TRUE;
            feat12_enable.vulkanMemoryModelDeviceScope = VK_TRUE;
        }

        VkPhysicalDevice16BitStorageFeatures feat16_enable{};
        feat16_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
        feat16_enable.storageBuffer16BitAccess = storage_16bit ? VK_TRUE : VK_FALSE;

        VkPhysicalDeviceSubgroupSizeControlFeatures sg_ctrl_enable{};
        sg_ctrl_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES;
        sg_ctrl_enable.subgroupSizeControl = VK_TRUE;

        VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_enable{};
        coop_enable.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
        coop_enable.cooperativeMatrix = VK_TRUE;

        feat12_enable.pNext = &feat16_enable;
        void** en_tail = &feat16_enable.pNext;
        if (use_required_subgroup_size) {
            *en_tail = &sg_ctrl_enable;
            en_tail = &sg_ctrl_enable.pNext;
        }
        if (coop_mat_supported) {
            *en_tail = &coop_enable;
            en_tail = &coop_enable.pNext;
        }

        float q_prio = 1.0f;
        VkDeviceQueueCreateInfo qci{};
        qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qci.queueFamilyIndex = queue_family;
        qci.queueCount = 1;
        qci.pQueuePriorities = &q_prio;

        VkDeviceCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dci.pNext = &feat12_enable;
        dci.queueCreateInfoCount = 1;
        dci.pQueueCreateInfos = &qci;
        dci.enabledExtensionCount = static_cast<uint32_t>(enabled_exts.size());
        dci.ppEnabledExtensionNames = enabled_exts.empty() ? nullptr : enabled_exts.data();

        if (vkCreateDevice(phys_dev, &dci, nullptr, &device) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateDevice failed";
            return false;
        }
        vkGetDeviceQueue(device, queue_family, 0, &queue);
        return true;
    }

    bool init_gpu(std::string* err_out) {
        if (!init_vulkan_instance_and_device(err_out)) return false;

        // Command pool + buffers + fence
        VkCommandPoolCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cpci.queueFamilyIndex = queue_family;
        if (vkCreateCommandPool(device, &cpci, nullptr, &cmd_pool) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateCommandPool failed";
            return false;
        }

        VkCommandBuffer cbs[4]{};
        VkCommandBufferAllocateInfo cbai{};
        cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cbai.commandPool = cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 4;
        if (vkAllocateCommandBuffers(device, &cbai, cbs) != VK_SUCCESS) {
            if (err_out) *err_out = "vkAllocateCommandBuffers failed";
            return false;
        }
        util_cmd        = cbs[0];
        prefill_one_cmd = cbs[1];
        codi_cmd        = cbs[2];
        decode_cmd      = cbs[3];

        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        if (vkCreateFence(device, &fci, nullptr, &fence) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateFence failed";
            return false;
        }

        // Descriptor pool
        VkDescriptorPoolSize pool_sz{};
        pool_sz.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        pool_sz.descriptorCount = 16384;
        VkDescriptorPoolCreateInfo dpci{};
        dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dpci.maxSets = 2048;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &pool_sz;
        if (vkCreateDescriptorPool(device, &dpci, nullptr, &desc_pool) != VK_SUCCESS) {
            if (err_out) *err_out = "vkCreateDescriptorPool failed";
            return false;
        }

        // Create all compute pipelines from embedded SPIR-V
        using namespace codi::vk_spv;
        if (!create_pipeline(k_embed_lookup, k_embed_lookup_bytes, 5, sizeof(PcEmbed), p_embed, err_out)) return false;
        if (!create_pipeline(k_rmsnorm, k_rmsnorm_bytes, 3, sizeof(PcRmsNorm), p_rmsnorm, err_out)) return false;
        if (!create_pipeline(k_gemv_w4, k_gemv_w4_bytes, 5, sizeof(PcGemvW4), p_gemv_w4, err_out)) return false;
        if (!create_pipeline(k_gemv_w8, k_gemv_w8_bytes, 5, sizeof(PcGemvW8), p_gemv_w8, err_out)) return false;
        if (!create_pipeline(k_gemv_fp16, k_gemv_fp16_bytes, 4, sizeof(PcGemvFp), p_gemv_fp16, err_out)) return false;
        if (!create_pipeline(k_gemv_fp32, k_gemv_fp32_bytes, 4, sizeof(PcGemvFp), p_gemv_fp32, err_out)) return false;
        if (!create_pipeline(k_gemv_lloyd, k_gemv_lloyd_bytes, 5, sizeof(PcGemvLloyd), p_gemv_lloyd, err_out)) return false;
        if (!create_pipeline(k_gemv_e8, k_gemv_e8_bytes, 6, sizeof(PcGemvFp), p_gemv_e8, err_out)) return false;
        if (coop_mat_supported && k_has_gemm_w4_coop) {
            if (!create_pipeline(k_gemm_w4_coop, k_gemm_w4_coop_bytes, 5, sizeof(PcGemmCoop), p_gemm_w4_coop, err_out)) {
                coop_mat_supported = false; // clean fallback if driver rejects coopmat pipeline
            }
        }
        if (!create_pipeline(k_gdn_conv1d_silu, k_gdn_conv1d_silu_bytes, 5, sizeof(PcGdnConv), p_gdn_conv, err_out)) return false;
        if (!create_pipeline(k_gdn_delta, k_gdn_delta_bytes, 6, sizeof(PcGdnDelta), p_gdn_delta, err_out)) return false;
        if (!create_pipeline(k_gdn_norm_gate_had, k_gdn_norm_gate_had_bytes, 3, sizeof(PcGdnNorm), p_gdn_norm, err_out)) return false;
        if (!create_pipeline(k_qsa_prep_write, k_qsa_prep_write_bytes, 10, sizeof(PcQsaPrep), p_qsa_prep, err_out)) return false;
        if (!create_pipeline(k_qsa_decode_splitk, k_qsa_decode_splitk_bytes, 8, sizeof(PcQsaDecode), p_qsa_decode, err_out)) return false;
        if (!create_pipeline(k_qsa_reduce_gate_had, k_qsa_reduce_gate_had_bytes, 4, sizeof(PcQsaReduce), p_qsa_reduce, err_out)) return false;
        if (!create_pipeline(k_mlp_swiglu_had, k_mlp_swiglu_had_bytes, 2, sizeof(PcMlp), p_mlp, err_out)) return false;
        if (!create_pipeline(k_codi_bridge, k_codi_bridge_bytes, 3, sizeof(PcCodiBridge), p_codi_bridge, err_out)) return false;
        if (!create_pipeline(k_argmax_stage1, k_argmax_stage1_bytes, 3, sizeof(PcArgmax1), p_argmax1, err_out)) return false;
        if (!create_pipeline(k_argmax_stage2, k_argmax_stage2_bytes, 4, sizeof(PcArgmax2), p_argmax2, err_out)) return false;
        if (!create_pipeline(k_increment_pos, k_increment_pos_bytes, 1, 0, p_inc_pos, err_out, /*allow_wave32=*/false)) return false;

        // Parse manifest & flags
        const auto& m = file.manifest();
        const uint32_t flags = file.header().flags;
        is_rotated = (flags & fmt::FLAG_HADAMARD_ROTATED) != 0;
        has_pruned_lm_head = (flags & fmt::FLAG_PRUNED_LM_HEAD) != 0;
        has_prefix_snapshot = (flags & fmt::FLAG_HAS_PREFIX_SNAP) != 0;

        max_ctx = std::max<uint32_t>(4096u, m.prefix_num_tokens + 1024u);
        if (max_ctx > 32768u) max_ctx = 32768u;
        rotary_dim = static_cast<uint32_t>(static_cast<float>(m.head_dim) * m.partial_rotary_factor + 0.5f);

        // Host-visible control slab (cur_pos, in_token, out_token, dummy, logits)
        VkDeviceSize ctrl_bytes = align_up(4, min_ssbo_align) * 4 +
                                  align_up(static_cast<VkDeviceSize>(m.active_vocab_size) * sizeof(float), min_ssbo_align);
        if (!create_slab(ctrl_slab, ctrl_bytes, true, true, err_out)) return false;
        std::memset(ctrl_slab.mapped, 0, ctrl_bytes);
        auto alloc_ctrl = [&](VkDeviceSize sz) -> BufferSlice {
            VkDeviceSize off = align_up(ctrl_slab.used, min_ssbo_align);
            ctrl_slab.used = off + align_up(sz, min_ssbo_align);
            return BufferSlice{ctrl_slab.buffer, off, sz, ctrl_slab.mapped + off};
        };
        ws.d_cur_pos   = alloc_ctrl(sizeof(int32_t));
        ws.d_in_token  = alloc_ctrl(sizeof(uint32_t));
        ws.d_out_token = alloc_ctrl(sizeof(uint32_t));
        ws.dummy       = alloc_ctrl(64);
        ws.logits      = alloc_ctrl(static_cast<VkDeviceSize>(m.active_vocab_size) * sizeof(float));
        vram_state_bytes += ctrl_bytes;

        // Upload 4 KB canonical E8P codebook once for W2_E8_G64 layers
        d_e8_cb = upload_bytes(codi::vk_spv::k_e8_abs_cb_u32, sizeof(codi::vk_spv::k_e8_abs_cb_u32), false, err_out);
        if (!d_e8_cb.valid()) return false;

        // Upload Hadamard / CODI bridge arrays
        if (file.has_hadamard()) {
            const auto& hd = file.hadamard();
            had_down_block = hd.meta.had_down_block;
            had_o_block    = hd.meta.had_o_block;
            had_out_block  = hd.meta.had_out_block;
            h_outer_dim    = hd.meta.h_outer_dim;
            if (!hd.h_outer.empty()) {
                d_h_outer = upload_bytes(hd.h_outer.data(), hd.h_outer.size() * sizeof(float), false, err_out);
                if (!d_h_outer.valid()) return false;
            }
            if (!hd.gamma_final.empty()) {
                d_gamma_final = upload_bytes(hd.gamma_final.data(), hd.gamma_final.size() * sizeof(float), false, err_out);
                if (!d_gamma_final.valid()) return false;
            }
        }

        if (file.has_vocab()) {
            const auto& v = file.vocab();
            if (has_pruned_lm_head && !v.act_to_orig.empty()) {
                d_act_to_orig = upload_bytes(v.act_to_orig.data(), v.act_to_orig.size() * sizeof(uint32_t), false, err_out);
                if (!d_act_to_orig.valid()) return false;
            }
            if (!v.orig_to_act.empty()) {
                d_orig_to_act = upload_bytes(v.orig_to_act.data(), v.orig_to_act.size() * sizeof(int32_t), false, err_out);
                if (!d_orig_to_act.valid()) return false;
            }
        }

        if (!upload_named_tensor("embed_tokens", embed_tokens, err_out)) return false;
        embed_is_pruned = (embed_tokens.out_f < m.full_vocab_size) && d_orig_to_act.valid();
        if (!upload_named_tensor("lm_head", lm_head, err_out)) return false;
        if (!is_rotated) {
            d_norm_w = upload_f32_opt("norm.weight", false, err_out);
        }

        const uint32_t conv_dim   = 2 * m.linear_num_key_heads * m.linear_key_head_dim +
                                    m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t val_dim    = m.linear_num_value_heads * m.linear_value_head_dim;
        const uint32_t q_dim      = m.num_attention_heads * m.head_dim;
        const uint32_t q_proj_out = (m.attn_output_gate ? 2u : 1u) * q_dim;
        const uint32_t kv_dim     = m.num_key_value_heads * m.head_dim;

        // Allocate workspace buffers
        uint32_t max_proj = std::max({conv_dim + val_dim, q_proj_out + 2 * kv_dim, 2 * m.intermediate_size});
        ws.x_res        = alloc_from_slabs(state_slabs, m.hidden_size * sizeof(float), true, err_out);
        ws.x_norm       = alloc_from_slabs(state_slabs, m.hidden_size * sizeof(float), true, err_out);
        ws.proj_buf     = alloc_from_slabs(state_slabs, max_proj * sizeof(float), true, err_out);
        ws.ab_buf       = alloc_from_slabs(state_slabs, 2 * m.linear_num_value_heads * sizeof(float), true, err_out);
        ws.conv_scratch = alloc_from_slabs(state_slabs, conv_dim * sizeof(float), true, err_out);
        ws.gdn_out      = alloc_from_slabs(state_slabs, val_dim * sizeof(float), true, err_out);
        ws.q_work       = alloc_from_slabs(state_slabs, q_dim * sizeof(float), true, err_out);
        ws.gate_buf     = alloc_from_slabs(state_slabs, q_dim * sizeof(float), true, err_out);
        ws.attn_part_o  = alloc_from_slabs(state_slabs, static_cast<VkDeviceSize>(m.num_attention_heads) * kQsaNumSplits * m.head_dim * sizeof(float), true, err_out);
        ws.attn_part_ml = alloc_from_slabs(state_slabs, static_cast<VkDeviceSize>(m.num_attention_heads) * kQsaNumSplits * 2 * sizeof(float), true, err_out);
        ws.attn_out     = alloc_from_slabs(state_slabs, q_dim * sizeof(float), true, err_out);
        ws.mlp_act      = alloc_from_slabs(state_slabs, m.intermediate_size * sizeof(float), true, err_out);
        ws.argmax_vals  = alloc_from_slabs(state_slabs, kArgmaxBlocks * sizeof(float), true, err_out);
        ws.argmax_idxs  = alloc_from_slabs(state_slabs, kArgmaxBlocks * sizeof(uint32_t), true, err_out);
        if (!ws.argmax_idxs.valid()) return false;

        // Upload layers & create descriptor sets
        layers.resize(m.num_layers);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            auto& lg = layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            lg.is_full_attn = (l < m.is_full_attn.size()) ? (m.is_full_attn[l] != 0) : false;

            if (!is_rotated) {
                lg.in_norm_w   = upload_f32_opt(pfx + "input_layernorm.weight", false, err_out);
                lg.post_norm_w = upload_f32_opt(pfx + "post_attention_layernorm.weight", false, err_out);
            }
            lg.ds_in_norm   = make_dset(p_rmsnorm.dsl, {ws.x_res, lg.in_norm_w, ws.x_norm});
            lg.ds_post_norm = make_dset(p_rmsnorm.dsl, {ws.x_res, lg.post_norm_w, ws.x_norm});

            if (!lg.is_full_attn) {
                if (!upload_named_tensor(pfx + "gdn.w_qkvz", lg.gdn.w_qkvz, err_out)) return false;
                if (!upload_named_tensor(pfx + "gdn.w_ab", lg.gdn.w_ab, err_out)) return false;
                if (!upload_named_tensor(pfx + "gdn.out_proj", lg.gdn.w_out, err_out)) return false;
                lg.gdn.conv_w  = upload_f32_opt(pfx + "gdn.conv1d.weight", true, err_out);
                if (!lg.gdn.conv_w.valid()) return false;
                lg.gdn.conv_b  = upload_f32_opt(pfx + "gdn.conv1d.bias", false, err_out);
                lg.gdn.A_log   = upload_f32_opt(pfx + "gdn.A_log", true, err_out);
                if (!lg.gdn.A_log.valid()) return false;
                lg.gdn.dt_bias = upload_f32_opt(pfx + "gdn.dt_bias", true, err_out);
                if (!lg.gdn.dt_bias.valid()) return false;
                lg.gdn.norm_w  = upload_f32_opt(pfx + "gdn.norm.weight", true, err_out);
                if (!lg.gdn.norm_w.valid()) return false;

                VkDeviceSize conv_st_bytes = static_cast<VkDeviceSize>(conv_dim) * (m.linear_conv_kernel_dim - 1) * sizeof(float);
                VkDeviceSize rec_st_bytes  = static_cast<VkDeviceSize>(m.linear_num_value_heads) *
                                             m.linear_key_head_dim * m.linear_value_head_dim * sizeof(float);
                lg.gdn.conv_state      = alloc_from_slabs(state_slabs, conv_st_bytes, true, err_out);
                lg.gdn.recurrent_state = alloc_from_slabs(state_slabs, rec_st_bytes, true, err_out);
                if (!lg.gdn.conv_state.valid() || !lg.gdn.recurrent_state.valid()) return false;

                if (has_prefix_snapshot) {
                    const auto* sc = file.find_tensor("snapshot." + pfx + "gdn.conv_state");
                    const auto* sr = file.find_tensor("snapshot." + pfx + "gdn.recurrent_state");
                    if (sc && sr) {
                        lg.gdn.snap_conv_state = upload_bytes(file.tensor_data(*sc), sc->data_bytes, true, err_out);
                        lg.gdn.snap_recurrent_state = upload_bytes(file.tensor_data(*sr), sr->data_bytes, true, err_out);
                        if (!lg.gdn.snap_conv_state.valid() || !lg.gdn.snap_recurrent_state.valid()) return false;
                    }
                }

                lg.gdn.ds_qkvz      = make_gemv_dset(ws.x_norm, lg.gdn.w_qkvz, ws.proj_buf);
                lg.gdn.ds_ab        = make_gemv_dset(ws.x_norm, lg.gdn.w_ab, ws.ab_buf);
                lg.gdn.ds_conv      = make_dset(p_gdn_conv.dsl, {ws.proj_buf, lg.gdn.conv_w, lg.gdn.conv_b, lg.gdn.conv_state, ws.conv_scratch});
                lg.gdn.ds_delta     = make_dset(p_gdn_delta.dsl, {ws.conv_scratch, ws.ab_buf, lg.gdn.A_log, lg.gdn.dt_bias, lg.gdn.recurrent_state, ws.gdn_out});
                lg.gdn.ds_norm_gate = make_dset(p_gdn_norm.dsl, {ws.gdn_out, ws.proj_buf, lg.gdn.norm_w});
                lg.gdn.ds_out       = make_gemv_dset(ws.gdn_out, lg.gdn.w_out, ws.x_res);
            } else {
                if (!upload_named_tensor(pfx + "attn.w_qkvg", lg.attn.w_qkvg, err_out)) return false;
                if (!upload_named_tensor(pfx + "attn.o_proj", lg.attn.w_o, err_out)) return false;
                lg.attn.q_norm_w = upload_f32_opt(pfx + "attn.q_norm.weight", true, err_out);
                lg.attn.k_norm_w = upload_f32_opt(pfx + "attn.k_norm.weight", true, err_out);
                if (!lg.attn.q_norm_w.valid() || !lg.attn.k_norm_w.valid()) return false;

                size_t elem_sz = m.kv_int8_hadamard ? sizeof(int8_t) : sizeof(float);
                VkDeviceSize kv_bytes = static_cast<VkDeviceSize>(max_ctx) * m.num_key_value_heads * m.head_dim * elem_sz;
                lg.attn.k_cache = alloc_from_slabs(state_slabs, kv_bytes, true, err_out);
                lg.attn.v_cache = alloc_from_slabs(state_slabs, kv_bytes, true, err_out);
                if (!lg.attn.k_cache.valid() || !lg.attn.v_cache.valid()) return false;

                if (m.kv_int8_hadamard) {
                    VkDeviceSize sc_bytes = static_cast<VkDeviceSize>(max_ctx) * m.num_key_value_heads * sizeof(float);
                    lg.attn.k_scales = alloc_from_slabs(state_slabs, sc_bytes, true, err_out);
                    lg.attn.v_scales = alloc_from_slabs(state_slabs, sc_bytes, true, err_out);
                    if (!lg.attn.k_scales.valid() || !lg.attn.v_scales.valid()) return false;
                }

                if (has_prefix_snapshot) {
                    const auto* sk = file.find_tensor("snapshot." + pfx + "attn.k_cache");
                    const auto* sv = file.find_tensor("snapshot." + pfx + "attn.v_cache");
                    if (sk && sv) {
                        lg.attn.snap_k_cache = upload_bytes(file.tensor_data(*sk), sk->data_bytes, true, err_out);
                        lg.attn.snap_v_cache = upload_bytes(file.tensor_data(*sv), sv->data_bytes, true, err_out);
                        if (!lg.attn.snap_k_cache.valid() || !lg.attn.snap_v_cache.valid()) return false;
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
                            lg.attn.snap_k_scales = upload_bytes(ks_f32.data(), n_sc * sizeof(float), true, err_out);
                            lg.attn.snap_v_scales = upload_bytes(vs_f32.data(), n_sc * sizeof(float), true, err_out);
                            if (!lg.attn.snap_k_scales.valid() || !lg.attn.snap_v_scales.valid()) return false;
                        }
                    }
                }

                lg.attn.ds_qkvg = make_gemv_dset(ws.x_norm, lg.attn.w_qkvg, ws.proj_buf);
                lg.attn.ds_prep = make_dset(p_qsa_prep.dsl, {
                    ws.proj_buf, lg.attn.q_norm_w, lg.attn.k_norm_w, ws.d_cur_pos,
                    ws.q_work, m.attn_output_gate ? ws.gate_buf : ws.dummy,
                    lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales
                });
                lg.attn.ds_decode = make_dset(p_qsa_decode.dsl, {
                    ws.q_work, lg.attn.k_cache, lg.attn.k_scales, lg.attn.v_cache, lg.attn.v_scales,
                    ws.d_cur_pos, ws.attn_part_o, ws.attn_part_ml
                });
                lg.attn.ds_reduce = make_dset(p_qsa_reduce.dsl, {
                    ws.attn_part_o, ws.attn_part_ml,
                    m.attn_output_gate ? ws.gate_buf : ws.dummy, ws.attn_out
                });
                lg.attn.ds_o = make_gemv_dset(ws.attn_out, lg.attn.w_o, ws.x_res);
            }

            if (!upload_named_tensor(pfx + "mlp.w_gate_up", lg.mlp.w_gate_up, err_out)) return false;
            if (!upload_named_tensor(pfx + "mlp.down_proj", lg.mlp.w_down, err_out)) return false;
            lg.mlp.ds_gate_up = make_gemv_dset(ws.x_norm, lg.mlp.w_gate_up, ws.proj_buf);
            lg.mlp.ds_act     = make_dset(p_mlp.dsl, {ws.proj_buf, ws.mlp_act});
            lg.mlp.ds_down    = make_gemv_dset(ws.mlp_act, lg.mlp.w_down, ws.x_res);
        }

        // Global descriptor sets
        ds_embed       = make_dset(p_embed.dsl, {embed_tokens.data, embed_tokens.scales, d_orig_to_act, ws.d_in_token, ws.x_res});
        ds_codi_bridge = make_dset(p_codi_bridge.dsl, {ws.x_res, d_h_outer, is_rotated ? d_gamma_final : d_norm_w});
        ds_final_norm  = make_dset(p_rmsnorm.dsl, {ws.x_res, d_norm_w, ws.x_norm});
        ds_lm_head     = make_gemv_dset(ws.x_norm, lm_head, ws.logits);
        ds_argmax1     = make_dset(p_argmax1.dsl, {ws.logits, ws.argmax_vals, ws.argmax_idxs});
        ds_argmax2     = make_dset(p_argmax2.dsl, {ws.argmax_vals, ws.argmax_idxs, d_act_to_orig, ws.d_out_token});
        ds_inc_pos     = make_dset(p_inc_pos.dsl, {ws.d_cur_pos});

        // Pre-record single-token prefill and decode command buffers (1 vkQueueSubmit per step!)
        if (!record_prefill_one_cmd(err_out)) return false;
        if (!record_decode_cmd(err_out)) return false;

        hibernated = false;
        return reset_session(false);
    }

    void release_gpu_resources() {
        if (device != VK_NULL_HANDLE) {
            vkDeviceWaitIdle(device);
            destroy_pipeline(p_embed);
            destroy_pipeline(p_rmsnorm);
            destroy_pipeline(p_gemv_w4);
            destroy_pipeline(p_gemv_w8);
            destroy_pipeline(p_gemv_fp16);
            destroy_pipeline(p_gemv_fp32);
            destroy_pipeline(p_gemv_lloyd);
            destroy_pipeline(p_gemv_e8);
            destroy_pipeline(p_gemm_w4_coop);
            destroy_pipeline(p_gdn_conv);
            destroy_pipeline(p_gdn_delta);
            destroy_pipeline(p_gdn_norm);
            destroy_pipeline(p_qsa_prep);
            destroy_pipeline(p_qsa_decode);
            destroy_pipeline(p_qsa_reduce);
            destroy_pipeline(p_mlp);
            destroy_pipeline(p_codi_bridge);
            destroy_pipeline(p_argmax1);
            destroy_pipeline(p_argmax2);
            destroy_pipeline(p_inc_pos);

            for (auto& s : weight_slabs) destroy_slab(s);
            weight_slabs.clear();
            for (auto& s : state_slabs) destroy_slab(s);
            state_slabs.clear();
            destroy_slab(ctrl_slab);
            destroy_slab(staging_slab);

            if (desc_pool != VK_NULL_HANDLE) { vkDestroyDescriptorPool(device, desc_pool, nullptr); desc_pool = VK_NULL_HANDLE; }
            if (fence != VK_NULL_HANDLE)     { vkDestroyFence(device, fence, nullptr); fence = VK_NULL_HANDLE; }
            if (cmd_pool != VK_NULL_HANDLE)  { vkDestroyCommandPool(device, cmd_pool, nullptr); cmd_pool = VK_NULL_HANDLE; }
            vkDestroyDevice(device, nullptr);
            device = VK_NULL_HANDLE;
        }
        layers.clear();
        ws = WorkspaceVk{};
        vram_weights_bytes = 0;
        vram_state_bytes = 0;
        codi_cmd_k = 0;
        decode_cmd_recorded = false;
        prefill_one_recorded = false;
    }

    bool record_prefill_one_cmd(std::string* err_out = nullptr) {
        if (prefill_one_recorded) return true;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkResetCommandBuffer(prefill_one_cmd, 0);
        if (vkBeginCommandBuffer(prefill_one_cmd, &bi) != VK_SUCCESS) {
            if (err_out) *err_out = "vkBeginCommandBuffer(prefill_one) failed";
            return false;
        }
        cmd_embed_lookup(prefill_one_cmd);
        cmd_all_layers(prefill_one_cmd);
        if (vkEndCommandBuffer(prefill_one_cmd) != VK_SUCCESS) {
            if (err_out) *err_out = "vkEndCommandBuffer(prefill_one) failed";
            return false;
        }
        prefill_one_recorded = true;
        return true;
    }

    bool record_decode_cmd(std::string* err_out = nullptr) {
        if (decode_cmd_recorded) return true;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkResetCommandBuffer(decode_cmd, 0);
        if (vkBeginCommandBuffer(decode_cmd, &bi) != VK_SUCCESS) {
            if (err_out) *err_out = "vkBeginCommandBuffer(decode) failed";
            return false;
        }
        cmd_embed_lookup(decode_cmd);
        cmd_all_layers(decode_cmd);
        cmd_lm_head_and_argmax(decode_cmd);
        if (vkEndCommandBuffer(decode_cmd) != VK_SUCCESS) {
            if (err_out) *err_out = "vkEndCommandBuffer(decode) failed";
            return false;
        }
        decode_cmd_recorded = true;
        return true;
    }

    bool ensure_codi_cmd(uint32_t k) {
        if (codi_cmd_k == (k + 1u)) return true; // store k+1 so k==0 is also cached!
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        vkResetCommandBuffer(codi_cmd, 0);
        if (vkBeginCommandBuffer(codi_cmd, &bi) != VK_SUCCESS) return false;
        for (uint32_t step = 0; step < k; ++step) {
            cmd_codi_bridge(codi_cmd);
            cmd_all_layers(codi_cmd);
        }
        cmd_lm_head_and_argmax(codi_cmd);
        if (vkEndCommandBuffer(codi_cmd) != VK_SUCCESS) return false;
        codi_cmd_k = k + 1u;
        return true;
    }

    bool reset_session(bool restore_prefix) {
        if (hibernated) return false;
        const auto& m = file.manifest();
        int32_t start_pos = 0;

        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(util_cmd, 0);
        vkBeginCommandBuffer(util_cmd, &bi);

        if (restore_prefix && has_prefix_snapshot && m.prefix_num_tokens > 0) {
            start_pos = static_cast<int32_t>(m.prefix_num_tokens);
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    if (lg.gdn.snap_conv_state.valid() && lg.gdn.snap_recurrent_state.valid()) {
                        VkBufferCopy rc{lg.gdn.snap_conv_state.offset, lg.gdn.conv_state.offset, lg.gdn.snap_conv_state.size};
                        vkCmdCopyBuffer(util_cmd, lg.gdn.snap_conv_state.buffer, lg.gdn.conv_state.buffer, 1, &rc);
                        VkBufferCopy rr{lg.gdn.snap_recurrent_state.offset, lg.gdn.recurrent_state.offset, lg.gdn.snap_recurrent_state.size};
                        vkCmdCopyBuffer(util_cmd, lg.gdn.snap_recurrent_state.buffer, lg.gdn.recurrent_state.buffer, 1, &rr);
                    }
                } else {
                    if (lg.attn.snap_k_cache.valid() && lg.attn.snap_v_cache.valid()) {
                        VkBufferCopy rk{lg.attn.snap_k_cache.offset, lg.attn.k_cache.offset, lg.attn.snap_k_cache.size};
                        vkCmdCopyBuffer(util_cmd, lg.attn.snap_k_cache.buffer, lg.attn.k_cache.buffer, 1, &rk);
                        VkBufferCopy rv{lg.attn.snap_v_cache.offset, lg.attn.v_cache.offset, lg.attn.snap_v_cache.size};
                        vkCmdCopyBuffer(util_cmd, lg.attn.snap_v_cache.buffer, lg.attn.v_cache.buffer, 1, &rv);
                    }
                    if (m.kv_int8_hadamard && lg.attn.snap_k_scales.valid() && lg.attn.snap_v_scales.valid()) {
                        VkBufferCopy rks{lg.attn.snap_k_scales.offset, lg.attn.k_scales.offset, lg.attn.snap_k_scales.size};
                        vkCmdCopyBuffer(util_cmd, lg.attn.snap_k_scales.buffer, lg.attn.k_scales.buffer, 1, &rks);
                        VkBufferCopy rvs{lg.attn.snap_v_scales.offset, lg.attn.v_scales.offset, lg.attn.snap_v_scales.size};
                        vkCmdCopyBuffer(util_cmd, lg.attn.snap_v_scales.buffer, lg.attn.v_scales.buffer, 1, &rvs);
                    }
                }
            }
        } else {
            for (auto& lg : layers) {
                if (!lg.is_full_attn) {
                    vkCmdFillBuffer(util_cmd, lg.gdn.conv_state.buffer, lg.gdn.conv_state.offset,
                                    align_up(lg.gdn.conv_state.size, 4), 0);
                    vkCmdFillBuffer(util_cmd, lg.gdn.recurrent_state.buffer, lg.gdn.recurrent_state.offset,
                                    align_up(lg.gdn.recurrent_state.size, 4), 0);
                }
            }
        }

        vkEndCommandBuffer(util_cmd);
        std::memcpy(ws.d_cur_pos.mapped, &start_pos, sizeof(int32_t));
        return submit_and_wait(util_cmd);
    }

    bool prefill(const uint32_t* ids, size_t n) {
        if (hibernated) return false;
        for (size_t i = 0; i < n; ++i) {
            std::memcpy(ws.d_in_token.mapped, &ids[i], sizeof(uint32_t));
            if (!submit_and_wait(prefill_one_cmd)) return false;
        }
        return true;
    }

    bool step_codi_eager(uint32_t k) {
        if (hibernated) return false;
        if (k == 0) return true;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(util_cmd, 0);
        if (vkBeginCommandBuffer(util_cmd, &bi) != VK_SUCCESS) return false;
        for (uint32_t step = 0; step < k; ++step) {
            cmd_codi_bridge(util_cmd);
            cmd_all_layers(util_cmd);
        }
        if (vkEndCommandBuffer(util_cmd) != VK_SUCCESS) return false;
        return submit_and_wait(util_cmd);
    }

    bool decode_greedy(uint32_t* out_tok) {
        if (hibernated) return false;
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkResetCommandBuffer(util_cmd, 0);
        if (vkBeginCommandBuffer(util_cmd, &bi) != VK_SUCCESS) return false;
        cmd_lm_head_and_argmax(util_cmd);
        if (vkEndCommandBuffer(util_cmd) != VK_SUCCESS) return false;
        if (!submit_and_wait(util_cmd)) return false;
        uint32_t tok = 0;
        std::memcpy(&tok, ws.d_out_token.mapped, sizeof(uint32_t));
        if (out_tok) *out_tok = tok;
        return true;
    }

    bool run_codi_and_sample_graph(uint32_t k, uint32_t* out_tok) {
        if (hibernated) return false;
        if (!ensure_codi_cmd(k)) return false;
        if (!submit_and_wait(codi_cmd)) return false;
        uint32_t tok = 0;
        std::memcpy(&tok, ws.d_out_token.mapped, sizeof(uint32_t));
        if (out_tok) *out_tok = tok;
        return true;
    }

    bool decode_step_graph(uint32_t in_tok, uint32_t* out_tok) {
        if (hibernated) return false;
        std::memcpy(ws.d_in_token.mapped, &in_tok, sizeof(uint32_t));
        if (!submit_and_wait(decode_cmd)) return false;
        uint32_t tok = 0;
        std::memcpy(&tok, ws.d_out_token.mapped, sizeof(uint32_t));
        if (out_tok) *out_tok = tok;
        return true;
    }

    size_t copy_last_logits(float* out, size_t max_n) {
        if (hibernated || !out) return 0;
        size_t n = std::min<size_t>(max_n, file.manifest().active_vocab_size);
        std::memcpy(out, ws.logits.mapped, n * sizeof(float));
        return n;
    }

    bool profile_one_step(codi_profile_breakdown_t* out) {
        if (hibernated || !out) return false;
        std::memset(out, 0, sizeof(*out));
        auto t0 = std::chrono::steady_clock::now();
        uint32_t dummy_tok = 0;
        if (!decode_step_graph(0, &dummy_tok)) return false;
        auto t1 = std::chrono::steady_clock::now();
        out->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }
};

} // namespace codi::vk_backend

// ---------------------------------------------------------------------------
// ABI C (include/codi/c_api.h + src/engine_vulkan.hpp)
// ---------------------------------------------------------------------------

struct codi_engine_handle {
    std::unique_ptr<codi::vk_backend::VulkanEngine> eng;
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
    auto eng = std::make_unique<codi::vk_backend::VulkanEngine>();
    eng->model_path = model_path;
    eng->requested_device_index = device_index;
    std::string err;
    if (!eng->file.open(model_path, true, &err)) {
        copy_err(err, err_buf, err_cap);
        return nullptr;
    }
    if (!eng->init_gpu(&err)) {
        copy_err(err, err_buf, err_cap);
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
    out_info->hidden_size = m.hidden_size;
    out_info->intermediate_size = m.intermediate_size;
    out_info->num_layers = m.num_layers;
    out_info->active_vocab_size = m.active_vocab_size;
    out_info->full_vocab_size = m.full_vocab_size;
    out_info->codi_k = m.codi_k;
    out_info->has_prefix_snapshot = e.has_prefix_snapshot ? 1u : 0u;
    out_info->prefix_num_tokens = m.prefix_num_tokens;
    out_info->mmap_bytes = e.file.file_size();
    out_info->vram_weights_bytes = e.vram_weights_bytes;
    out_info->vram_state_bytes = e.vram_state_bytes;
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
    return eng->eng->step_codi_eager(num_steps) ? 0 : -1;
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
        copy_err(err, err_buf, err_cap);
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

int codi_vulkan_get_device_info(codi_engine_t* eng,
                                char* name_buf,
                                size_t name_cap,
                                uint32_t* out_subgroup_size,
                                uint32_t* out_fp16_supported,
                                uint32_t* out_device_type,
                                uint32_t* out_coop_mat_supported) {
    if (!eng) return -1;
    const auto& e = *eng->eng;
    if (name_buf && name_cap > 0) {
        std::strncpy(name_buf, e.dev_props.deviceName, name_cap - 1);
        name_buf[name_cap - 1] = '\0';
    }
    if (out_subgroup_size)      *out_subgroup_size      = e.subgroup_size;
    if (out_fp16_supported)     *out_fp16_supported     = e.fp16_supported ? 1u : 0u;
    if (out_device_type)        *out_device_type        = static_cast<uint32_t>(e.dev_props.deviceType);
    if (out_coop_mat_supported) *out_coop_mat_supported = e.coop_mat_supported ? 1u : 0u;
    return 0;
}

} // extern "C"
