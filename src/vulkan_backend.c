#if defined(__APPLE__)
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE
#  endif
#elif !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "gpu_backend.h"
#include "vulkan_abi.h"
#include "vulkan_loader.h"
#include "vulkan_spv_embedded.h"

#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#  include <time.h>
#endif

/* ============================================================================
 * Cross-Platform Vulkan 1.1 Compute Backend (`src/vulkan_backend.c`)
 *
 *   - Zero compile-time Vulkan SDK dependency via `include/vulkan_loader.h`
 *   - Embedded SPIR-V 1.3 modules (`mark_dead`, `spawn`, `walk`)
 *   - Supports Windows (AMD Adrenalin / NVIDIA / Intel), Linux (RADV / ANV /
 *     NVIDIA), and macOS (MoltenVK portability enumeration)
 *   - Adaptive <= 28 ms TDR-safe `vkQueueSubmit` sub-chunking + chunked
 *     spawn (`16384` walkers per submit) for Windows WDDM safety
 *   - Bounded 16 MiB host-coherent staging streaming for arbitrary walker counts
 * ============================================================================ */

#define KNG_VK_MAX_ENUM_DEVICES    32u
#define KNG_VK_SPAWN_CHUNK_WALKERS 16384u
#define KNG_VK_MARK_CHUNK_WALKERS  65536u
#define KNG_VK_STAGING_BYTES       (16u * 1024u * 1024u)
#define KNG_VK_MAX_COPY_REGIONS    32u

typedef struct {
    VkPhysicalDevice      phys_dev;
    kng_gpu_device_info_t info;
    uint32_t              compute_qf;
    uint32_t              rank;
    uint32_t              orig_index;
    bool                  has_portability_subset;
    bool                  use_i64;
    VkPhysicalDeviceType  device_type;
    uint32_t              max_wg_size_x;
    uint32_t              max_wg_invocations;
    uint32_t              max_shared_mem_bytes;
    VkDeviceSize          max_storage_buf_range;
} kng_vk_enum_dev_t;

typedef struct {
    kng_vk_instance_fn_t inst_fn;
    kng_vk_device_fn_t   dev_fn;
    VkInstance           inst;
    VkPhysicalDevice     phys_dev;
    VkDevice             device;
    VkQueue              queue;
    uint32_t             compute_qf;

    VkDescriptorSetLayout desc_layout;
    VkPipelineLayout      pipe_layout;
    VkPipeline            pipe_mark_dead;
    VkPipeline            pipe_spawn;
    VkPipeline            pipe_walk;
    VkPipeline            pipe_prefix;
    VkPipeline            pipe_inv;
    VkPipeline            pipe_step;

    VkDescriptorPool      desc_pool;
    VkDescriptorSet       desc_set;

    VkCommandPool         cmd_pool;
    VkCommandBuffer       cmd_buf;
    VkFence               fence;

    VkBuffer              pts_buf;
    VkDeviceMemory        pts_mem;
    VkBuffer              meta_buf;
    VkDeviceMemory        meta_mem;
    VkBuffer              lut_buf;
    VkDeviceMemory        lut_mem;
    VkBuffer              sched_buf;
    VkDeviceMemory        sched_mem;
    VkBuffer              dp_ring_buf;
    VkDeviceMemory        dp_ring_mem;
    VkBuffer              thread_acc_buf;
    VkDeviceMemory        thread_acc_mem;

    VkBuffer              dp_readback_buf;
    VkDeviceMemory        dp_readback_mem;
    void                 *dp_readback_ptr;

    VkBuffer              staging_buf;
    VkDeviceMemory        staging_mem;
    void                 *staging_ptr;
    size_t                staging_size;

    VkPhysicalDeviceMemoryProperties mem_props;

    kng_puzzle_config_t   puzzle;
    kng_sched_meta_t      sched_meta;
    uint32_t              num_walkers;
    size_t                pts_words;
    size_t                meta_words;
    uint32_t              local_x;
    uint32_t              b_th;
    uint32_t              use_tree_inv;
    uint32_t              k_br_mask;
    uint64_t              max_trail_ticks;
    uint64_t              batch_base;
    uint32_t              max_steps_per_submit;
    bool                  enable_micro_dp;
    bool                  use_split;
    bool                  use_w_hot;
} kng_vk_ctx_t;

/* ==================== Portable Helpers ==================== */

static double vk_now_ms(void) {
#if defined(_WIN32)
    static LARGE_INTEGER freq = {0};
    LARGE_INTEGER now;
    if (freq.QuadPart == 0) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&now);
    return ((double)now.QuadPart * 1000.0) / (double)freq.QuadPart;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static bool vk_substr_ci(const char *hay, const char *needle) {
    if (!needle || !needle[0]) return true;
    if (!hay) return false;
    size_t hlen = strlen(hay);
    size_t nlen = strlen(needle);
    if (nlen > hlen) return false;
    for (size_t i = 0; i + nlen <= hlen; ++i) {
        size_t j = 0;
        while (j < nlen && tolower((unsigned char)hay[i + j]) == tolower((unsigned char)needle[j])) {
            j++;
        }
        if (j == nlen) return true;
    }
    return false;
}

static bool vk_parse_env_u32(const char *name, uint32_t min_v, uint32_t max_v, uint32_t *out) {
    char buf[64];
    const char *s = NULL;
#if defined(_WIN32)
    DWORD len = GetEnvironmentVariableA(name, buf, (DWORD)sizeof(buf));
    if (len == 0u || len >= (DWORD)sizeof(buf)) return false;
    s = buf;
#else
    (void)buf;
    s = getenv(name);
#endif
    if (!s || !s[0]) return false;
    char *end = NULL;
    unsigned long long val = strtoull(s, &end, 10);
    if (end == s || (end && *end != '\0')) return false;
    if (val < (unsigned long long)min_v) val = (unsigned long long)min_v;
    if (val > (unsigned long long)max_v) val = (unsigned long long)max_v;
    *out = (uint32_t)val;
    return true;
}

static void vk_resolve_launch_config(
    VkPhysicalDeviceType dev_type,
    bool use_i64,
    uint32_t max_wg_x,
    uint32_t max_wg_inv,
    uint32_t *out_local_x,
    uint32_t *out_b_th,
    uint32_t *out_tree_inv
) {
    (void)dev_type;
    uint32_t local_x = KNG_VK_DEFAULT_LOCAL_X;
    uint32_t b_th = use_i64 ? 20u : KNG_VK_DEFAULT_B_TH;
    uint32_t tree_inv = 1u;
    uint32_t v = 0u;

    if (vk_parse_env_u32("KNG_VK_BLOCK_THREADS", 64u, KNG_VK_MAX_LOCAL_X, &v)) {
        if (v < 96u) local_x = 64u;
        else if (v < 192u) local_x = 128u;
        else local_x = 256u;
    }
    while (local_x > 64u && (local_x > max_wg_x || local_x > max_wg_inv)) {
        local_x >>= 1u;
    }

    if (vk_parse_env_u32("KNG_VK_B_TH", 1u, KNG_VK_MAX_B_TH, &v)) {
        b_th = v;
    }
    if (vk_parse_env_u32("KNG_VK_TREE_INV", 0u, 1u, &v)) {
        tree_inv = v;
    }

    *out_local_x = local_x;
    *out_b_th = b_th;
    *out_tree_inv = tree_inv;
}

/* ==================== Instance & Device Enumeration ==================== */

static bool vk_create_instance_internal(kng_vk_instance_fn_t *fn, VkInstance *out_inst) {
    if (!kng_vk_load_global(fn)) return false;

    uint32_t api_ver = VK_API_VERSION_1_0;
    if (fn->enumerate_instance_version) {
        uint32_t loader_ver = 0u;
        if (fn->enumerate_instance_version(&loader_ver) == VK_SUCCESS && loader_ver >= VK_API_VERSION_1_1) {
            api_ver = VK_API_VERSION_1_1;
        }
    }

    uint32_t ext_count = 0u;
    VkResult res = fn->enumerate_instance_extension_properties(NULL, &ext_count, NULL);
    bool has_portability = false;
    bool has_props2_ext = false;
    if ((res == VK_SUCCESS || res == VK_INCOMPLETE) && ext_count > 0u) {
        VkExtensionProperties *exts = (VkExtensionProperties *)calloc(ext_count, sizeof(VkExtensionProperties));
        if (exts) {
            VkResult ex_res = fn->enumerate_instance_extension_properties(NULL, &ext_count, exts);
            if (ex_res == VK_SUCCESS || ex_res == VK_INCOMPLETE) {
                for (uint32_t i = 0u; i < ext_count; ++i) {
                    if (strcmp(exts[i].extensionName, KNG_VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME) == 0) {
                        has_portability = true;
                    } else if (strcmp(exts[i].extensionName, KNG_VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME) == 0) {
                        has_props2_ext = true;
                    }
                }
            }
            free(exts);
        }
    }

    const char *enabled_exts[2];
    uint32_t enabled_ext_count = 0u;
    VkFlags inst_flags = 0u;
    if (has_portability) {
        enabled_exts[enabled_ext_count++] = KNG_VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME;
        inst_flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
    }
    if (api_ver < VK_API_VERSION_1_1 && has_props2_ext) {
        enabled_exts[enabled_ext_count++] = KNG_VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME;
    }

    VkApplicationInfo app_info;
    memset(&app_info, 0, sizeof(app_info));
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "btcroo-native";
    app_info.applicationVersion = VK_MAKE_VERSION(0u, 5u, 1u);
    app_info.pEngineName = "btcroo-vulkan";
    app_info.engineVersion = VK_MAKE_VERSION(1u, 0u, 0u);
    app_info.apiVersion = api_ver;

    VkInstanceCreateInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ci.flags = inst_flags;
    ci.pApplicationInfo = &app_info;
    ci.enabledExtensionCount = enabled_ext_count;
    ci.ppEnabledExtensionNames = (enabled_ext_count > 0u) ? enabled_exts : NULL;

    VkInstance inst = VK_NULL_HANDLE;
    res = fn->create_instance(&ci, NULL, &inst);
    if (res != VK_SUCCESS && api_ver > VK_API_VERSION_1_0) {
        app_info.apiVersion = VK_API_VERSION_1_0;
        res = fn->create_instance(&ci, NULL, &inst);
    }
    if (res != VK_SUCCESS || !inst) {
        kng_vk_unload(fn);
        return false;
    }

    if (!kng_vk_load_instance(fn, inst)) {
        if (fn->destroy_instance) fn->destroy_instance(inst, NULL);
        kng_vk_unload(fn);
        return false;
    }

    *out_inst = inst;
    return true;
}

static uint32_t vk_device_rank(uint32_t vendor_id, VkPhysicalDeviceType dev_type) {
    bool is_amd = (vendor_id == 0x1002u);
    if (is_amd && dev_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 0u;
    if (dev_type == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) return 1u;
    if (is_amd && dev_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 2u;
    if (dev_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) return 3u;
    if (dev_type == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) return 4u;
    return 5u;
}

static uint32_t vk_enumerate_sorted_devices(
    const kng_vk_instance_fn_t *fn,
    VkInstance inst,
    kng_vk_enum_dev_t *out_devs,
    uint32_t max_devs
) {
    uint32_t phys_count = 0u;
    VkResult res = fn->enumerate_physical_devices(inst, &phys_count, NULL);
    if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || phys_count == 0u) return 0u;

    VkPhysicalDevice *phys = (VkPhysicalDevice *)calloc(phys_count, sizeof(VkPhysicalDevice));
    if (!phys) return 0u;

    res = fn->enumerate_physical_devices(inst, &phys_count, phys);
    if (res != VK_SUCCESS && res != VK_INCOMPLETE) {
        free(phys);
        return 0u;
    }

    uint32_t count = 0u;
    for (uint32_t i = 0u; i < phys_count && count < max_devs; ++i) {
        uint32_t qf_count = 0u;
        fn->get_physical_device_queue_family_properties(phys[i], &qf_count, NULL);
        if (qf_count == 0u) continue;

        VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qf_count, sizeof(VkQueueFamilyProperties));
        if (!qfs) continue;
        fn->get_physical_device_queue_family_properties(phys[i], &qf_count, qfs);

        uint32_t chosen_qf = UINT32_MAX;
        for (uint32_t q = 0u; q < qf_count; ++q) {
            if ((qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u && qfs[q].queueCount > 0u) {
                if ((qfs[q].queueFlags & VK_QUEUE_GRAPHICS_BIT) == 0u) {
                    chosen_qf = q;
                    break;
                }
                if (chosen_qf == UINT32_MAX) chosen_qf = q;
            }
        }
        free(qfs);
        if (chosen_qf == UINT32_MAX) continue;

        VkPhysicalDeviceProperties props;
        memset(&props, 0, sizeof(props));
        fn->get_physical_device_properties(phys[i], &props);

        bool has_pci_bus_info = false;
        bool has_portability_subset = false;
        bool has_amd_shader_core2 = false;
        uint32_t dev_ext_count = 0u;
        VkResult eres = fn->enumerate_device_extension_properties(phys[i], NULL, &dev_ext_count, NULL);
        if ((eres == VK_SUCCESS || eres == VK_INCOMPLETE) && dev_ext_count > 0u) {
            VkExtensionProperties *dexts = (VkExtensionProperties *)calloc(dev_ext_count, sizeof(VkExtensionProperties));
            if (dexts) {
                VkResult dex_res = fn->enumerate_device_extension_properties(phys[i], NULL, &dev_ext_count, dexts);
                if (dex_res == VK_SUCCESS || dex_res == VK_INCOMPLETE) {
                    for (uint32_t e = 0u; e < dev_ext_count; ++e) {
                        if (strcmp(dexts[e].extensionName, KNG_VK_EXT_PCI_BUS_INFO_EXTENSION_NAME) == 0) {
                            has_pci_bus_info = true;
                        } else if (strcmp(dexts[e].extensionName, KNG_VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME) == 0) {
                            has_portability_subset = true;
                        } else if (strcmp(dexts[e].extensionName, KNG_VK_AMD_SHADER_CORE_PROPERTIES2_EXTENSION_NAME) == 0) {
                            has_amd_shader_core2 = true;
                        }
                    }
                }
                free(dexts);
            }
        }

        VkPhysicalDevicePCIBusInfoPropertiesEXT pci_info;
        memset(&pci_info, 0, sizeof(pci_info));
        pci_info.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT;

        VkPhysicalDeviceSubgroupProperties sg_props;
        memset(&sg_props, 0, sizeof(sg_props));
        sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;

        VkPhysicalDeviceShaderCoreProperties2AMD amd_core2;
        memset(&amd_core2, 0, sizeof(amd_core2));
        amd_core2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD;

        if (fn->get_physical_device_properties2 &&
            (props.apiVersion >= VK_API_VERSION_1_1 || has_pci_bus_info || has_amd_shader_core2)) {
            VkPhysicalDeviceProperties2 props2;
            memset(&props2, 0, sizeof(props2));
            props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            void **tail_next = &props2.pNext;
            if (props.apiVersion >= VK_API_VERSION_1_1) {
                *tail_next = &sg_props;
                tail_next = &sg_props.pNext;
            }
            if (has_pci_bus_info) {
                *tail_next = &pci_info;
                tail_next = &pci_info.pNext;
            }
            if (has_amd_shader_core2) {
                *tail_next = &amd_core2;
            }
            fn->get_physical_device_properties2(phys[i], &props2);
            props = props2.properties;
        }

        VkPhysicalDeviceFeatures feats;
        memset(&feats, 0, sizeof(feats));
        if (fn->get_physical_device_features) {
            fn->get_physical_device_features(phys[i], &feats);
        }

        uint32_t no_i64_env = 0u;
        bool no_int64 = vk_parse_env_u32("KNG_VK_NO_INT64", 0u, 1u, &no_i64_env) && (no_i64_env != 0u);
        const VkFlags req_sg_ops = VK_SUBGROUP_FEATURE_BASIC_BIT |
                                   VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                                   VK_SUBGROUP_FEATURE_BALLOT_BIT |
                                   VK_SUBGROUP_FEATURE_SHUFFLE_BIT |
                                   VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
        bool has_sg = (props.apiVersion >= VK_API_VERSION_1_1) &&
                      ((sg_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u) &&
                      ((sg_props.supportedOperations & req_sg_ops) == req_sg_ops) &&
                      (sg_props.subgroupSize >= 4u && sg_props.subgroupSize <= 64u);
        bool use_i64 = !no_int64 && (feats.shaderInt64 != VK_FALSE) && has_sg;

        VkPhysicalDeviceMemoryProperties mp;
        memset(&mp, 0, sizeof(mp));
        fn->get_physical_device_memory_properties(phys[i], &mp);

        uint64_t vram_bytes = 0ULL;
        for (uint32_t h = 0u; h < mp.memoryHeapCount && h < VK_MAX_MEMORY_HEAPS; ++h) {
            if ((mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0u) {
                vram_bytes += (uint64_t)mp.memoryHeaps[h].size;
            }
        }
        if (vram_bytes == 0ULL && mp.memoryHeapCount > 0u) {
            vram_bytes = (uint64_t)mp.memoryHeaps[0].size;
        }

        kng_vk_enum_dev_t entry;
        memset(&entry, 0, sizeof(entry));
        entry.phys_dev = phys[i];
        entry.compute_qf = chosen_qf;
        entry.rank = vk_device_rank(props.vendorID, props.deviceType);
        entry.orig_index = i;
        entry.has_portability_subset = has_portability_subset;
        entry.use_i64 = use_i64;
        entry.device_type = props.deviceType;
        entry.max_wg_size_x = props.limits.maxComputeWorkGroupSize[0];
        entry.max_wg_invocations = props.limits.maxComputeWorkGroupInvocations;
        entry.max_shared_mem_bytes = props.limits.maxComputeSharedMemorySize;
        entry.max_storage_buf_range = props.limits.maxStorageBufferRange;

        snprintf(entry.info.name, sizeof(entry.info.name), "%.127s", props.deviceName);
        entry.info.compute_major = VK_VERSION_MAJOR(props.apiVersion);
        entry.info.compute_minor = VK_VERSION_MINOR(props.apiVersion);
        entry.info.vram_bytes = vram_bytes;

        uint32_t sm = 0u;
        if (has_amd_shader_core2 && amd_core2.activeComputeUnitCount > 0u) {
            sm = amd_core2.activeComputeUnitCount;
        } else {
            sm = (uint32_t)(vram_bytes / (384ULL * 1024ULL * 1024ULL));
            if (sm < 8u) sm = 8u;
            if (sm > 128u) sm = 128u;
        }
        entry.info.sm_count = sm;

        uint32_t local_x = 0u, b_th = 0u, tree_inv = 0u;
        vk_resolve_launch_config(entry.device_type, entry.use_i64,
                                 entry.max_wg_size_x, entry.max_wg_invocations,
                                 &local_x, &b_th, &tree_inv);
        (void)tree_inv;
        entry.info.block_threads = local_x;
        entry.info.walkers_per_thread = b_th;

        const uint64_t GiB = 1024ULL * 1024ULL * 1024ULL;
        uint32_t rec = 65536u;
        if (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            if (vram_bytes >= 12ULL * GiB) rec = 655360u;
            else if (vram_bytes >= 6ULL * GiB) rec = 524288u;
            else rec = 262144u;
        } else {
            if (vram_bytes >= 12ULL * GiB) rec = 131072u;
            else rec = 65536u;
        }
        uint32_t walkers_per_wg = local_x * b_th;
        rec = ((rec + walkers_per_wg - 1u) / walkers_per_wg) * walkers_per_wg;
        entry.info.recommended_walkers = rec;

        bool valid_pci = has_pci_bus_info &&
                         (pci_info.pciDomain != 0u || pci_info.pciBus != 0u ||
                          pci_info.pciDevice != 0u || pci_info.pciFunction != 0u);
        if (valid_pci) {
            snprintf(entry.info.pci_bus_id, sizeof(entry.info.pci_bus_id),
                     "%04x:%02x:%02x.%x",
                     pci_info.pciDomain & 0xFFFFu,
                     pci_info.pciBus & 0xFFu,
                     pci_info.pciDevice & 0x1Fu,
                     pci_info.pciFunction & 0x7u);
        } else if (props.vendorID == 0x106Bu || vk_substr_ci(props.deviceName, "Apple")) {
            snprintf(entry.info.pci_bus_id, sizeof(entry.info.pci_bus_id), "apple-uma:%u", count);
        } else {
            snprintf(entry.info.pci_bus_id, sizeof(entry.info.pci_bus_id), "vulkan:%u", count);
        }

        out_devs[count++] = entry;
    }

    free(phys);

    /* Insertion sort (stable by rank, then original enumeration order) */
    for (uint32_t i = 1u; i < count; ++i) {
        kng_vk_enum_dev_t key = out_devs[i];
        uint32_t j = i;
        while (j > 0u &&
               (out_devs[j - 1u].rank > key.rank ||
                (out_devs[j - 1u].rank == key.rank && out_devs[j - 1u].orig_index > key.orig_index))) {
            out_devs[j] = out_devs[j - 1u];
            j--;
        }
        out_devs[j] = key;
    }

    for (uint32_t i = 0u; i < count; ++i) {
        out_devs[i].info.device_index = (int32_t)i;
        if (strncmp(out_devs[i].info.pci_bus_id, "apple-uma:", 10) == 0) {
            snprintf(out_devs[i].info.pci_bus_id, sizeof(out_devs[i].info.pci_bus_id), "apple-uma:%u", i);
        } else if (strncmp(out_devs[i].info.pci_bus_id, "vulkan:", 7) == 0) {
            snprintf(out_devs[i].info.pci_bus_id, sizeof(out_devs[i].info.pci_bus_id), "vulkan:%u", i);
        }
    }

    return count;
}

/* ==================== Memory, Buffer & Command Helpers ==================== */

static uint32_t vk_find_memory_type(
    const VkPhysicalDeviceMemoryProperties *mp,
    uint32_t type_bits,
    VkFlags required,
    VkFlags preferred
) {
    for (uint32_t i = 0u; i < mp->memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp->memoryTypes[i].propertyFlags & (required | preferred)) == (required | preferred)) {
            return i;
        }
    }
    for (uint32_t i = 0u; i < mp->memoryTypeCount && i < VK_MAX_MEMORY_TYPES; ++i) {
        if ((type_bits & (1u << i)) != 0u &&
            (mp->memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

static bool vk_create_buffer_and_alloc(
    kng_vk_ctx_t *ctx,
    VkDeviceSize size,
    VkFlags usage,
    VkFlags req_mem,
    VkFlags pref_mem,
    VkBuffer *out_buf,
    VkDeviceMemory *out_mem
) {
    VkBufferCreateInfo bci;
    memset(&bci, 0, sizeof(bci));
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    VkBuffer buf = VK_NULL_HANDLE;
    if (ctx->dev_fn.create_buffer(ctx->device, &bci, NULL, &buf) != VK_SUCCESS) {
        return false;
    }

    VkMemoryRequirements req;
    memset(&req, 0, sizeof(req));
    ctx->dev_fn.get_buffer_memory_requirements(ctx->device, buf, &req);

    uint32_t mem_idx = vk_find_memory_type(&ctx->mem_props, req.memoryTypeBits, req_mem, pref_mem);
    if (mem_idx == UINT32_MAX && req_mem != 0u) {
        mem_idx = vk_find_memory_type(&ctx->mem_props, req.memoryTypeBits, 0u, 0u);
    }
    if (mem_idx == UINT32_MAX) {
        ctx->dev_fn.destroy_buffer(ctx->device, buf, NULL);
        return false;
    }

    VkMemoryAllocateInfo mai;
    memset(&mai, 0, sizeof(mai));
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_idx;

    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ctx->dev_fn.allocate_memory(ctx->device, &mai, NULL, &mem) != VK_SUCCESS) {
        ctx->dev_fn.destroy_buffer(ctx->device, buf, NULL);
        return false;
    }
    if (ctx->dev_fn.bind_buffer_memory(ctx->device, buf, mem, 0u) != VK_SUCCESS) {
        ctx->dev_fn.free_memory(ctx->device, mem, NULL);
        ctx->dev_fn.destroy_buffer(ctx->device, buf, NULL);
        return false;
    }

    *out_buf = buf;
    *out_mem = mem;
    return true;
}

static bool vk_submit_and_wait(kng_vk_ctx_t *ctx) {
    if (ctx->dev_fn.reset_fences(ctx->device, 1u, &ctx->fence) != VK_SUCCESS) return false;
    VkSubmitInfo si;
    memset(&si, 0, sizeof(si));
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &ctx->cmd_buf;
    if (ctx->dev_fn.queue_submit(ctx->queue, 1u, &si, ctx->fence) != VK_SUCCESS) return false;
    if (ctx->dev_fn.wait_for_fences(ctx->device, 1u, &ctx->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    return true;
}

static bool vk_begin_cmd(kng_vk_ctx_t *ctx) {
    if (ctx->dev_fn.reset_command_buffer(ctx->cmd_buf, 0u) != VK_SUCCESS) return false;
    VkCommandBufferBeginInfo bi;
    memset(&bi, 0, sizeof(bi));
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return ctx->dev_fn.begin_command_buffer(ctx->cmd_buf, &bi) == VK_SUCCESS;
}

static void vk_cmd_buffer_barrier(
    kng_vk_ctx_t *ctx,
    VkFlags src_stage,
    VkFlags dst_stage,
    VkFlags src_access,
    VkFlags dst_access,
    VkBuffer buf,
    VkDeviceSize offset,
    VkDeviceSize size
) {
    VkBufferMemoryBarrier b;
    memset(&b, 0, sizeof(b));
    b.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    b.srcAccessMask = src_access;
    b.dstAccessMask = dst_access;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.buffer = buf;
    b.offset = offset;
    b.size = size;
    ctx->dev_fn.cmd_pipeline_barrier(ctx->cmd_buf, src_stage, dst_stage, 0u, 0u, NULL, 1u, &b, 0u, NULL);
}

static void vk_cmd_memory_barrier(
    kng_vk_ctx_t *ctx,
    VkFlags src_stage,
    VkFlags dst_stage,
    VkFlags src_access,
    VkFlags dst_access
) {
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof(mb));
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = src_access;
    mb.dstAccessMask = dst_access;
    ctx->dev_fn.cmd_pipeline_barrier(ctx->cmd_buf, src_stage, dst_stage, 0u, 1u, &mb, 0u, NULL, 0u, NULL);
}

static bool vk_upload_bytes_to_buf(
    kng_vk_ctx_t *ctx,
    VkBuffer dst_buf,
    VkDeviceSize dst_offset,
    const void *src,
    size_t total_bytes
) {
    if (total_bytes == 0u) return true;
    const uint8_t *p = (const uint8_t *)src;
    size_t done = 0u;
    while (done < total_bytes) {
        size_t chunk = total_bytes - done;
        if (chunk > ctx->staging_size) chunk = ctx->staging_size;
        memcpy(ctx->staging_ptr, p + done, chunk);
        if (!vk_begin_cmd(ctx)) return false;
        VkBufferCopy cp;
        cp.srcOffset = 0u;
        cp.dstOffset = dst_offset + (VkDeviceSize)done;
        cp.size = (VkDeviceSize)chunk;
        ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->staging_buf, dst_buf, 1u, &cp);
        vk_cmd_buffer_barrier(ctx,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              dst_buf, cp.dstOffset, cp.size);
        if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
        if (!vk_submit_and_wait(ctx)) return false;
        done += chunk;
    }
    return true;
}

static bool vk_fill_buffer_zero(kng_vk_ctx_t *ctx, VkBuffer dst_buf, VkDeviceSize size) {
    if (size == 0u) return true;
    if (!vk_begin_cmd(ctx)) return false;
    ctx->dev_fn.cmd_fill_buffer(ctx->cmd_buf, dst_buf, 0u, size, 0u);
    vk_cmd_buffer_barrier(ctx,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          dst_buf, 0u, size);
    if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
    return vk_submit_and_wait(ctx);
}

static void vk_fill_params(const kng_vk_ctx_t *ctx, kng_vk_params_t *p) {
    memset(p, 0, sizeof(*p));
    p->num_walkers        = ctx->num_walkers;
    p->dp_thresh_hi       = ctx->puzzle.dp_thresh_hi;
    p->dp_thresh_lo       = ctx->puzzle.dp_thresh_lo;
    p->micro_dp_hi        = ctx->puzzle.micro_dp_hi;
    p->micro_dp_lo        = ctx->puzzle.micro_dp_lo;
    p->enable_micro_dp    = ctx->enable_micro_dp ? 1u : 0u;
    p->k_br_mask          = ctx->k_br_mask;
    p->batch_base_lo      = (uint32_t)ctx->batch_base;
    p->batch_base_hi      = (uint32_t)(ctx->batch_base >> 32u);
    p->max_trail_ticks_lo = (uint32_t)ctx->max_trail_ticks;
    p->max_trail_ticks_hi = (uint32_t)(ctx->max_trail_ticks >> 32u);
    p->sched_L            = ctx->sched_meta.L;
    p->sched_R            = ctx->sched_meta.R;
    p->sched_NbT          = ctx->sched_meta.NbT;
    p->sched_NbW          = ctx->sched_meta.NbW;
    p->sched_S            = ctx->sched_meta.S;
    p->sched_NV           = ctx->sched_meta.NV;
    p->sched_tame_mode    = ctx->sched_meta.tame_mode;
}

static bool vk_create_shader_and_pipeline(
    kng_vk_ctx_t *ctx,
    const uint32_t *spv_words,
    size_t spv_word_count,
    const VkSpecializationInfo *spec,
    VkPipeline *out_pipe
) {
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof(smci));
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv_word_count * sizeof(uint32_t);
    smci.pCode = spv_words;

    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx->dev_fn.create_shader_module(ctx->device, &smci, NULL, &mod) != VK_SUCCESS) {
        return false;
    }

    VkComputePipelineCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = mod;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = spec;
    cpci.layout = ctx->pipe_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    VkResult res = ctx->dev_fn.create_compute_pipelines(ctx->device, VK_NULL_HANDLE, 1u, &cpci, NULL, &pipe);
    ctx->dev_fn.destroy_shader_module(ctx->device, mod, NULL);
    if (res != VK_SUCCESS) return false;

    *out_pipe = pipe;
    return true;
}

/* ==================== Vtable Implementation ==================== */

static int vk_vt_list_devices(kng_gpu_device_info_t *out_devs, int max_devices) {
    if (!out_devs || max_devices <= 0) return 0;

    kng_vk_instance_fn_t fn;
    VkInstance inst = VK_NULL_HANDLE;
    if (!vk_create_instance_internal(&fn, &inst)) return 0;

    kng_vk_enum_dev_t found[KNG_VK_MAX_ENUM_DEVICES];
    uint32_t n = vk_enumerate_sorted_devices(&fn, inst, found, KNG_VK_MAX_ENUM_DEVICES);

    fn.destroy_instance(inst, NULL);
    kng_vk_unload(&fn);

    int out_n = ((int)n < max_devices) ? (int)n : max_devices;
    for (int i = 0; i < out_n; ++i) {
        out_devs[i] = found[i].info;
    }
    return out_n;
}

static void vk_vt_destroy(void *raw) {
    if (!raw) return;
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;

    if (ctx->device && ctx->dev_fn.device_wait_idle) {
        (void)ctx->dev_fn.device_wait_idle(ctx->device);
    }

    if (ctx->device) {
        if (ctx->fence != VK_NULL_HANDLE && ctx->dev_fn.destroy_fence) {
            ctx->dev_fn.destroy_fence(ctx->device, ctx->fence, NULL);
        }
        if (ctx->cmd_pool != VK_NULL_HANDLE && ctx->dev_fn.destroy_command_pool) {
            ctx->dev_fn.destroy_command_pool(ctx->device, ctx->cmd_pool, NULL);
        }
        if (ctx->desc_pool != VK_NULL_HANDLE && ctx->dev_fn.destroy_descriptor_pool) {
            ctx->dev_fn.destroy_descriptor_pool(ctx->device, ctx->desc_pool, NULL);
        }
        if (ctx->pipe_step != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline) {
            ctx->dev_fn.destroy_pipeline(ctx->device, ctx->pipe_step, NULL);
        }
        if (ctx->pipe_inv != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline) {
            ctx->dev_fn.destroy_pipeline(ctx->device, ctx->pipe_inv, NULL);
        }
        if (ctx->pipe_prefix != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline) {
            ctx->dev_fn.destroy_pipeline(ctx->device, ctx->pipe_prefix, NULL);
        }
        if (ctx->pipe_walk != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline) {
            ctx->dev_fn.destroy_pipeline(ctx->device, ctx->pipe_walk, NULL);
        }
        if (ctx->pipe_spawn != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline) {
            ctx->dev_fn.destroy_pipeline(ctx->device, ctx->pipe_spawn, NULL);
        }
        if (ctx->pipe_mark_dead != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline) {
            ctx->dev_fn.destroy_pipeline(ctx->device, ctx->pipe_mark_dead, NULL);
        }
        if (ctx->pipe_layout != VK_NULL_HANDLE && ctx->dev_fn.destroy_pipeline_layout) {
            ctx->dev_fn.destroy_pipeline_layout(ctx->device, ctx->pipe_layout, NULL);
        }
        if (ctx->desc_layout != VK_NULL_HANDLE && ctx->dev_fn.destroy_descriptor_set_layout) {
            ctx->dev_fn.destroy_descriptor_set_layout(ctx->device, ctx->desc_layout, NULL);
        }

        if (ctx->dp_readback_ptr && ctx->dp_readback_mem != VK_NULL_HANDLE && ctx->dev_fn.unmap_memory) {
            ctx->dev_fn.unmap_memory(ctx->device, ctx->dp_readback_mem);
        }
        if (ctx->dp_readback_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->dp_readback_buf, NULL);
        }
        if (ctx->dp_readback_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->dp_readback_mem, NULL);
        }

        if (ctx->staging_ptr && ctx->staging_mem != VK_NULL_HANDLE && ctx->dev_fn.unmap_memory) {
            ctx->dev_fn.unmap_memory(ctx->device, ctx->staging_mem);
        }
        if (ctx->staging_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->staging_buf, NULL);
        }
        if (ctx->staging_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->staging_mem, NULL);
        }

        if (ctx->thread_acc_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->thread_acc_buf, NULL);
        }
        if (ctx->thread_acc_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->thread_acc_mem, NULL);
        }
        if (ctx->dp_ring_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->dp_ring_buf, NULL);
        }
        if (ctx->dp_ring_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->dp_ring_mem, NULL);
        }
        if (ctx->sched_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->sched_buf, NULL);
        }
        if (ctx->sched_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->sched_mem, NULL);
        }
        if (ctx->lut_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->lut_buf, NULL);
        }
        if (ctx->lut_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->lut_mem, NULL);
        }
        if (ctx->meta_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->meta_buf, NULL);
        }
        if (ctx->meta_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->meta_mem, NULL);
        }
        if (ctx->pts_buf != VK_NULL_HANDLE && ctx->dev_fn.destroy_buffer) {
            ctx->dev_fn.destroy_buffer(ctx->device, ctx->pts_buf, NULL);
        }
        if (ctx->pts_mem != VK_NULL_HANDLE && ctx->dev_fn.free_memory) {
            ctx->dev_fn.free_memory(ctx->device, ctx->pts_mem, NULL);
        }

        if (ctx->dev_fn.destroy_device) {
            ctx->dev_fn.destroy_device(ctx->device, NULL);
        }
    }

    if (ctx->inst && ctx->inst_fn.destroy_instance) {
        ctx->inst_fn.destroy_instance(ctx->inst, NULL);
    }
    kng_vk_unload(&ctx->inst_fn);
    free(ctx);
}

static bool vk_init_dead_and_rng_meta(kng_vk_ctx_t *ctx, uint64_t seed) {
    uint32_t nw = ctx->num_walkers;
    uint32_t dead = kng_dead_flags();
    uint32_t chunk_cap = (uint32_t)(ctx->staging_size / sizeof(uint32_t));
    if (chunk_cap > nw) chunk_cap = nw;
    if (chunk_cap == 0u) return false;

    uint32_t *st = (uint32_t *)ctx->staging_ptr;
    for (uint32_t off = 0u; off < nw; off += chunk_cap) {
        uint32_t cnt = nw - off;
        if (cnt > chunk_cap) cnt = chunk_cap;

        /* Batch up to 3 planes at once if staging buffer fits 3 * cnt u32s */
        if ((size_t)cnt * 3u * sizeof(uint32_t) <= ctx->staging_size) {
            uint32_t *p_flags = st;
            uint32_t *p_rlo   = st + cnt;
            uint32_t *p_rhi   = st + 2u * cnt;
            for (uint32_t i = 0u; i < cnt; ++i) {
                uint32_t idx = off + i;
                uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 1ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                uint32_t rlo = (uint32_t)z;
                uint32_t rhi = (uint32_t)(z >> 32u);
                if (rlo == 0u && rhi == 0u) rlo = 1u;
                p_flags[i] = dead;
                p_rlo[i]   = rlo;
                p_rhi[i]   = rhi;
            }
            if (!vk_begin_cmd(ctx)) return false;
            VkBufferCopy cps[3];
            cps[0].srcOffset = 0u;
            cps[0].dstOffset = (VkDeviceSize)(((size_t)KNG_META_FLAGS * nw + off) * sizeof(uint32_t));
            cps[0].size      = (VkDeviceSize)((size_t)cnt * sizeof(uint32_t));
            cps[1].srcOffset = (VkDeviceSize)((size_t)cnt * sizeof(uint32_t));
            cps[1].dstOffset = (VkDeviceSize)(((size_t)KNG_META_RNG_LO * nw + off) * sizeof(uint32_t));
            cps[1].size      = cps[0].size;
            cps[2].srcOffset = (VkDeviceSize)((size_t)cnt * 2u * sizeof(uint32_t));
            cps[2].dstOffset = (VkDeviceSize)(((size_t)KNG_META_RNG_HI * nw + off) * sizeof(uint32_t));
            cps[2].size      = cps[0].size;
            ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->staging_buf, ctx->meta_buf, 3u, cps);
            vk_cmd_buffer_barrier(ctx,
                                  VK_PIPELINE_STAGE_TRANSFER_BIT,
                                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                  VK_ACCESS_TRANSFER_WRITE_BIT,
                                  VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                  ctx->meta_buf, 0u, VK_WHOLE_SIZE);
            if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
            if (!vk_submit_and_wait(ctx)) return false;
        } else {
            for (uint32_t i = 0u; i < cnt; ++i) st[i] = dead;
            if (!vk_upload_bytes_to_buf(ctx, ctx->meta_buf,
                    (VkDeviceSize)(((size_t)KNG_META_FLAGS * nw + off) * sizeof(uint32_t)),
                    st, (size_t)cnt * sizeof(uint32_t))) return false;
            for (uint32_t i = 0u; i < cnt; ++i) {
                uint32_t idx = off + i;
                uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 1ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                st[i] = (uint32_t)z;
                if (st[i] == 0u && (uint32_t)(z >> 32u) == 0u) st[i] = 1u;
            }
            if (!vk_upload_bytes_to_buf(ctx, ctx->meta_buf,
                    (VkDeviceSize)(((size_t)KNG_META_RNG_LO * nw + off) * sizeof(uint32_t)),
                    st, (size_t)cnt * sizeof(uint32_t))) return false;
            for (uint32_t i = 0u; i < cnt; ++i) {
                uint32_t idx = off + i;
                uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 1ULL);
                z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                z = z ^ (z >> 31);
                st[i] = (uint32_t)(z >> 32u);
            }
            if (!vk_upload_bytes_to_buf(ctx, ctx->meta_buf,
                    (VkDeviceSize)(((size_t)KNG_META_RNG_HI * nw + off) * sizeof(uint32_t)),
                    st, (size_t)cnt * sizeof(uint32_t))) return false;
        }
    }
    return true;
}

static void *vk_vt_create(
    const kng_gpu_init_opts_t *opts,
    const kng_puzzle_config_t *puzzle,
    const kng_tables_t *tables,
    kng_gpu_device_info_t *out_selected_dev
) {
    if (!puzzle || !tables || !tables->lut_words || !tables->sched_words) return NULL;
    if (tables->lut_word_count == 0u || tables->sched_word_count == 0u) return NULL;

    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)calloc(1, sizeof(kng_vk_ctx_t));
    if (!ctx) return NULL;

    if (!vk_create_instance_internal(&ctx->inst_fn, &ctx->inst)) {
        fprintf(stderr, "[vulkan] Failed to load Vulkan 1.1 runtime or create VkInstance.\n");
        free(ctx);
        return NULL;
    }

    kng_vk_enum_dev_t devs[KNG_VK_MAX_ENUM_DEVICES];
    uint32_t n_devs = vk_enumerate_sorted_devices(&ctx->inst_fn, ctx->inst, devs, KNG_VK_MAX_ENUM_DEVICES);
    if (n_devs == 0u) {
        fprintf(stderr, "[vulkan] No compute-capable Vulkan GPU devices found.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }

    uint32_t sel_idx = 0u;
    if (opts && opts->device_index >= 0) {
        if ((uint32_t)opts->device_index >= n_devs) {
            fprintf(stderr, "[vulkan] Requested device index %d out of range (found %u).\n",
                    opts->device_index, n_devs);
            vk_vt_destroy(ctx);
            return NULL;
        }
        sel_idx = (uint32_t)opts->device_index;
    } else if (opts && opts->device_name_substr && opts->device_name_substr[0]) {
        bool matched = false;
        for (uint32_t i = 0u; i < n_devs; ++i) {
            if (vk_substr_ci(devs[i].info.name, opts->device_name_substr)) {
                sel_idx = i;
                matched = true;
                break;
            }
        }
        if (!matched) {
            fprintf(stderr, "[vulkan] No Vulkan device matching \"%s\".\n", opts->device_name_substr);
            vk_vt_destroy(ctx);
            return NULL;
        }
    }

    const kng_vk_enum_dev_t *sel = &devs[sel_idx];
    ctx->phys_dev = sel->phys_dev;
    ctx->compute_qf = sel->compute_qf;
    ctx->inst_fn.get_physical_device_memory_properties(ctx->phys_dev, &ctx->mem_props);

    vk_resolve_launch_config(sel->device_type, sel->use_i64,
                             sel->max_wg_size_x, sel->max_wg_invocations,
                             &ctx->local_x, &ctx->b_th, &ctx->use_tree_inv);
    uint32_t walkers_per_wg = ctx->local_x * ctx->b_th;

    uint32_t req_nw = sel->info.recommended_walkers;
    uint32_t env_nw = 0u;
    if (opts && opts->num_walkers > 0u) {
        req_nw = opts->num_walkers;
    } else if (vk_parse_env_u32("KNG_VK_WALKERS", 1u, KNG_MAX_GPU_WALKERS, &env_nw)) {
        req_nw = env_nw;
    } else {
        req_nw = ((req_nw + walkers_per_wg - 1u) / walkers_per_wg) * walkers_per_wg;
    }
    if (req_nw == 0u) req_nw = walkers_per_wg;
    if (req_nw > KNG_MAX_GPU_WALKERS) req_nw = KNG_MAX_GPU_WALKERS;

    size_t pts_words  = (size_t)req_nw * KNG_WALKER_PTS_WORDS_PER_WALKER;
    size_t meta_words = (size_t)req_nw * KNG_WALKER_META_WORDS;
    VkDeviceSize pts_bytes  = (VkDeviceSize)(pts_words  * sizeof(uint32_t));
    VkDeviceSize meta_bytes = (VkDeviceSize)(meta_words * sizeof(uint32_t));

    if (sel->max_storage_buf_range > 0u &&
        (pts_bytes > sel->max_storage_buf_range || meta_bytes > sel->max_storage_buf_range)) {
        fprintf(stderr,
                "[vulkan] Requested %u walkers exceeds maxStorageBufferRange (%llu bytes).\n",
                req_nw, (unsigned long long)sel->max_storage_buf_range);
        vk_vt_destroy(ctx);
        return NULL;
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci;
    memset(&qci, 0, sizeof(qci));
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = ctx->compute_qf;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &q_prio;

    VkPhysicalDeviceFeatures enabled_features;
    memset(&enabled_features, 0, sizeof(enabled_features));
    if (sel->use_i64) {
        enabled_features.shaderInt64 = VK_TRUE;
    }

    const char *dev_exts[1] = { KNG_VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME };
    VkDeviceCreateInfo dci;
    memset(&dci, 0, sizeof(dci));
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = sel->has_portability_subset ? 1u : 0u;
    dci.ppEnabledExtensionNames = sel->has_portability_subset ? dev_exts : NULL;
    dci.pEnabledFeatures = sel->use_i64 ? &enabled_features : NULL;

    if (ctx->inst_fn.create_device(ctx->phys_dev, &dci, NULL, &ctx->device) != VK_SUCCESS || !ctx->device) {
        fprintf(stderr, "[vulkan] vkCreateDevice failed on \"%s\".\n", sel->info.name);
        vk_vt_destroy(ctx);
        return NULL;
    }
    if (!kng_vk_load_device(&ctx->inst_fn, ctx->device, &ctx->dev_fn)) {
        fprintf(stderr, "[vulkan] Failed to resolve Vulkan device entrypoints.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }

    ctx->dev_fn.get_device_queue(ctx->device, ctx->compute_qf, 0u, &ctx->queue);

    ctx->puzzle               = *puzzle;
    ctx->sched_meta           = tables->meta;
    ctx->num_walkers          = req_nw;
    ctx->pts_words            = pts_words;
    ctx->meta_words           = meta_words;
    ctx->enable_micro_dp      = opts ? opts->enable_micro_dp : false;
    ctx->max_steps_per_submit = 32u;
    ctx->batch_base           = 0ULL;
    ctx->staging_size         = KNG_VK_STAGING_BYTES;

    bool use_split = false;
    if (sel->use_i64) {
        uint32_t split_env = 0u;
        if (vk_parse_env_u32("KNG_VK_SPLIT", 0u, 1u, &split_env)) {
            use_split = (split_env != 0u);
        }
    }
    ctx->use_split = use_split;
    bool use_w_hot = sel->use_i64 && !use_split;
    ctx->use_w_hot = use_w_hot;

    {
        uint32_t k_br = (ctx->puzzle.bit_width - 1u <= 48u) ? 8u : 16u;
        double max_steps = 24.0 * pow(2.0, ctx->puzzle.dp_shift);
        uint64_t max_ticks = (uint64_t)ceil(max_steps / (double)k_br);
        if (max_ticks < 1ULL) max_ticks = 1ULL;
        ctx->k_br_mask       = k_br - 1u;
        ctx->max_trail_ticks = max_ticks;
    }

    uint32_t n_wgs = (req_nw + walkers_per_wg - 1u) / walkers_per_wg;
    uint32_t n_whot_tiles = (req_nw + 31u) / 32u;
    VkDeviceSize lut_bytes        = (VkDeviceSize)(tables->lut_word_count * sizeof(uint32_t));
    VkDeviceSize sched_bytes      = (VkDeviceSize)(tables->sched_word_count * sizeof(uint32_t));
    VkDeviceSize ring_bytes       = (VkDeviceSize)sizeof(kng_vk_output_ring_t);
    VkDeviceSize thread_acc_bytes = use_split
        ? ((VkDeviceSize)n_wgs * (VkDeviceSize)ctx->local_x * 64u)
        : (use_w_hot ? ((VkDeviceSize)n_whot_tiles * 224u * 16u) : 64u);

    if (!vk_create_buffer_and_alloc(ctx, pts_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, &ctx->pts_buf, &ctx->pts_mem) ||
        !vk_create_buffer_and_alloc(ctx, meta_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, &ctx->meta_buf, &ctx->meta_mem) ||
        !vk_create_buffer_and_alloc(ctx, lut_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, &ctx->lut_buf, &ctx->lut_mem) ||
        !vk_create_buffer_and_alloc(ctx, sched_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, &ctx->sched_buf, &ctx->sched_mem) ||
        !vk_create_buffer_and_alloc(ctx, ring_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, &ctx->dp_ring_buf, &ctx->dp_ring_mem) ||
        !vk_create_buffer_and_alloc(ctx, thread_acc_bytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0u, &ctx->thread_acc_buf, &ctx->thread_acc_mem) ||
        !vk_create_buffer_and_alloc(ctx, ring_bytes,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT, &ctx->dp_readback_buf, &ctx->dp_readback_mem) ||
        !vk_create_buffer_and_alloc(ctx, (VkDeviceSize)ctx->staging_size,
            VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            0u, &ctx->staging_buf, &ctx->staging_mem)) {
        fprintf(stderr, "[vulkan] Failed to allocate Vulkan device/staging buffers.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }

    if (ctx->dev_fn.map_memory(ctx->device, ctx->dp_readback_mem, 0u, ring_bytes, 0u, &ctx->dp_readback_ptr) != VK_SUCCESS ||
        ctx->dev_fn.map_memory(ctx->device, ctx->staging_mem, 0u, (VkDeviceSize)ctx->staging_size, 0u, &ctx->staging_ptr) != VK_SUCCESS) {
        fprintf(stderr, "[vulkan] Failed to map Vulkan host-coherent buffers.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }
    memset(ctx->dp_readback_ptr, 0, (size_t)ring_bytes);

    VkCommandPoolCreateInfo cpci;
    memset(&cpci, 0, sizeof(cpci));
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = ctx->compute_qf;
    if (ctx->dev_fn.create_command_pool(ctx->device, &cpci, NULL, &ctx->cmd_pool) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    VkCommandBufferAllocateInfo cbai;
    memset(&cbai, 0, sizeof(cbai));
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = ctx->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    if (ctx->dev_fn.allocate_command_buffers(ctx->device, &cbai, &ctx->cmd_buf) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    VkFenceCreateInfo fci;
    memset(&fci, 0, sizeof(fci));
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (ctx->dev_fn.create_fence(ctx->device, &fci, NULL, &ctx->fence) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    /* Unified Descriptor Set Layout (5 storage buffers) */
    VkDescriptorSetLayoutBinding bindings[KNG_VK_DESCRIPTOR_COUNT];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t b = 0u; b < KNG_VK_DESCRIPTOR_COUNT; ++b) {
        bindings[b].binding         = b;
        bindings[b].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[b].descriptorCount = 1u;
        bindings[b].stageFlags      = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci;
    memset(&dslci, 0, sizeof(dslci));
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = KNG_VK_DESCRIPTOR_COUNT;
    dslci.pBindings = bindings;
    if (ctx->dev_fn.create_descriptor_set_layout(ctx->device, &dslci, NULL, &ctx->desc_layout) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    VkPushConstantRange pc_range;
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset = 0u;
    pc_range.size = (uint32_t)sizeof(kng_vk_params_t);

    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof(plci));
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &ctx->desc_layout;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pc_range;
    if (ctx->dev_fn.create_pipeline_layout(ctx->device, &plci, NULL, &ctx->pipe_layout) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    kng_vk_walk_spec_t walk_spec;
    walk_spec.local_x      = ctx->local_x;
    walk_spec.b_th         = ctx->b_th;
    walk_spec.use_tree_inv = ctx->use_tree_inv;
    VkSpecializationMapEntry spec_entries[3] = {
        { 0u, (uint32_t)offsetof(kng_vk_walk_spec_t, local_x),      sizeof(uint32_t) },
        { 1u, (uint32_t)offsetof(kng_vk_walk_spec_t, b_th),         sizeof(uint32_t) },
        { 2u, (uint32_t)offsetof(kng_vk_walk_spec_t, use_tree_inv), sizeof(uint32_t) }
    };
    VkSpecializationInfo spec_info;
    spec_info.mapEntryCount = 3u;
    spec_info.pMapEntries   = spec_entries;
    spec_info.dataSize      = sizeof(walk_spec);
    spec_info.pData         = &walk_spec;

    uint32_t spawn_use_whot = use_w_hot ? 1u : 0u;
    VkSpecializationMapEntry spawn_spec_entry = { 0u, 0u, sizeof(uint32_t) };
    VkSpecializationInfo spawn_spec_info;
    spawn_spec_info.mapEntryCount = 1u;
    spawn_spec_info.pMapEntries   = &spawn_spec_entry;
    spawn_spec_info.dataSize      = sizeof(uint32_t);
    spawn_spec_info.pData         = &spawn_use_whot;

    if (!vk_create_shader_and_pipeline(ctx, KNG_VK_SPV_MARK_DEAD, KNG_VK_SPV_MARK_DEAD_WORDS, NULL, &ctx->pipe_mark_dead) ||
        !vk_create_shader_and_pipeline(ctx, KNG_VK_SPV_SPAWN, KNG_VK_SPV_SPAWN_WORDS, &spawn_spec_info, &ctx->pipe_spawn)) {
        fprintf(stderr, "[vulkan] Failed to compile base SPIR-V compute pipelines.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }

    if (use_split) {
        if (!vk_create_shader_and_pipeline(ctx, KNG_VK_SPV_PREFIX_I64, KNG_VK_SPV_PREFIX_I64_WORDS, &spec_info, &ctx->pipe_prefix) ||
            !vk_create_shader_and_pipeline(ctx, KNG_VK_SPV_INV_I64, KNG_VK_SPV_INV_I64_WORDS, &spec_info, &ctx->pipe_inv) ||
            !vk_create_shader_and_pipeline(ctx, KNG_VK_SPV_STEP_I64, KNG_VK_SPV_STEP_I64_WORDS, &spec_info, &ctx->pipe_step)) {
            fprintf(stderr, "[vulkan] Failed to compile split int64 SPIR-V compute pipelines.\n");
            vk_vt_destroy(ctx);
            return NULL;
        }
    } else {
        const uint32_t *walk_spv = sel->use_i64 ? KNG_VK_SPV_WALK_I64 : KNG_VK_SPV_WALK;
        const size_t    walk_words = sel->use_i64 ? (size_t)KNG_VK_SPV_WALK_I64_WORDS : (size_t)KNG_VK_SPV_WALK_WORDS;
        if (!vk_create_shader_and_pipeline(ctx, walk_spv, walk_words, &spec_info, &ctx->pipe_walk)) {
            fprintf(stderr, "[vulkan] Failed to compile walk SPIR-V compute pipeline.\n");
            vk_vt_destroy(ctx);
            return NULL;
        }
    }

    VkDescriptorPoolSize pool_size;
    pool_size.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    pool_size.descriptorCount = KNG_VK_DESCRIPTOR_COUNT;

    VkDescriptorPoolCreateInfo dpci;
    memset(&dpci, 0, sizeof(dpci));
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 1u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &pool_size;
    if (ctx->dev_fn.create_descriptor_pool(ctx->device, &dpci, NULL, &ctx->desc_pool) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    VkDescriptorSetAllocateInfo dsai;
    memset(&dsai, 0, sizeof(dsai));
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = ctx->desc_pool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts = &ctx->desc_layout;
    if (ctx->dev_fn.allocate_descriptor_sets(ctx->device, &dsai, &ctx->desc_set) != VK_SUCCESS) {
        vk_vt_destroy(ctx);
        return NULL;
    }

    VkBuffer bufs[KNG_VK_DESCRIPTOR_COUNT] = {
        ctx->pts_buf,
        ctx->meta_buf,
        ctx->lut_buf,
        ctx->sched_buf,
        ctx->dp_ring_buf,
        ctx->thread_acc_buf
    };
    VkDescriptorBufferInfo dbi[KNG_VK_DESCRIPTOR_COUNT];
    VkWriteDescriptorSet wds[KNG_VK_DESCRIPTOR_COUNT];
    memset(wds, 0, sizeof(wds));
    for (uint32_t b = 0u; b < KNG_VK_DESCRIPTOR_COUNT; ++b) {
        dbi[b].buffer = bufs[b];
        dbi[b].offset = 0u;
        dbi[b].range  = VK_WHOLE_SIZE;

        wds[b].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wds[b].dstSet          = ctx->desc_set;
        wds[b].dstBinding      = b;
        wds[b].descriptorCount = 1u;
        wds[b].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        wds[b].pBufferInfo     = &dbi[b];
    }
    ctx->dev_fn.update_descriptor_sets(ctx->device, KNG_VK_DESCRIPTOR_COUNT, wds, 0u, NULL);

    /* Upload LUT & Schedule, zero pts/meta/ring, and seed dead flags + SplitMix64 RNG state */
    if (!vk_upload_bytes_to_buf(ctx, ctx->lut_buf, 0u, tables->lut_words, (size_t)lut_bytes) ||
        !vk_upload_bytes_to_buf(ctx, ctx->sched_buf, 0u, tables->sched_words, (size_t)sched_bytes) ||
        !vk_fill_buffer_zero(ctx, ctx->pts_buf, pts_bytes) ||
        !vk_fill_buffer_zero(ctx, ctx->meta_buf, meta_bytes) ||
        !vk_fill_buffer_zero(ctx, ctx->dp_ring_buf, ring_bytes) ||
        !vk_fill_buffer_zero(ctx, ctx->thread_acc_buf, thread_acc_bytes)) {
        fprintf(stderr, "[vulkan] Failed initial device buffer upload.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }

    uint64_t seed = (opts && opts->rng_seed) ? opts->rng_seed : 0x243F6A8885A308D3ULL;
    if (!vk_init_dead_and_rng_meta(ctx, seed)) {
        fprintf(stderr, "[vulkan] Failed to seed walker metadata.\n");
        vk_vt_destroy(ctx);
        return NULL;
    }

    if (out_selected_dev) {
        *out_selected_dev = sel->info;
        out_selected_dev->block_threads = ctx->local_x;
        out_selected_dev->walkers_per_thread = ctx->b_th;
        out_selected_dev->recommended_walkers = ctx->num_walkers;
    }
    return ctx;
}

/* ==================== Chunked State Upload & Download ==================== */

typedef struct {
    uint8_t *host_ptr;
    size_t   staging_off;
    size_t   size;
} kng_vk_dl_patch_t;

static bool vk_flush_upload_batch(
    kng_vk_ctx_t *ctx,
    VkBuffer dst_buf,
    uint32_t n_regions,
    const VkBufferCopy *regions
) {
    if (n_regions == 0u) return true;
    if (!vk_begin_cmd(ctx)) return false;
    ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->staging_buf, dst_buf, n_regions, regions);
    vk_cmd_buffer_barrier(ctx,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                          dst_buf, 0u, VK_WHOLE_SIZE);
    if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
    return vk_submit_and_wait(ctx);
}

static bool vk_flush_download_batch(
    kng_vk_ctx_t *ctx,
    VkBuffer src_buf,
    uint32_t n_regions,
    const VkBufferCopy *regions,
    const kng_vk_dl_patch_t *patches
) {
    if (n_regions == 0u) return true;
    if (!vk_begin_cmd(ctx)) return false;
    ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, src_buf, ctx->staging_buf, n_regions, regions);
    vk_cmd_buffer_barrier(ctx,
                          VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT,
                          VK_ACCESS_TRANSFER_WRITE_BIT,
                          VK_ACCESS_HOST_READ_BIT,
                          ctx->staging_buf, 0u, (VkDeviceSize)ctx->staging_size);
    if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
    if (!vk_submit_and_wait(ctx)) return false;

    const uint8_t *base = (const uint8_t *)ctx->staging_ptr;
    for (uint32_t i = 0u; i < n_regions; ++i) {
        memcpy(patches[i].host_ptr, base + patches[i].staging_off, patches[i].size);
    }
    return true;
}

static bool vk_transfer_planes_upload(
    kng_vk_ctx_t *ctx,
    VkBuffer dst_buf,
    uint32_t n_planes,
    size_t elem_bytes,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *host_words
) {
    const uint32_t nw = ctx->num_walkers;
    const uint8_t *src = (const uint8_t *)host_words;
    size_t plane_bytes = (size_t)walker_count * elem_bytes;

    VkBufferCopy regions[KNG_VK_MAX_COPY_REGIONS];
    uint32_t n_reg = 0u;
    size_t staging_used = 0u;

    for (uint32_t p = 0u; p < n_planes; ++p) {
        const uint8_t *host_plane = src + (size_t)p * plane_bytes;
        VkDeviceSize dev_plane_off = (VkDeviceSize)(((size_t)p * nw + walker_offset) * elem_bytes);
        size_t done = 0u;
        while (done < plane_bytes) {
            size_t avail = ctx->staging_size - staging_used;
            if (avail == 0u || n_reg == KNG_VK_MAX_COPY_REGIONS) {
                if (!vk_flush_upload_batch(ctx, dst_buf, n_reg, regions)) return false;
                n_reg = 0u;
                staging_used = 0u;
                avail = ctx->staging_size;
            }
            size_t chunk = plane_bytes - done;
            if (chunk > avail) chunk = avail;
            memcpy((uint8_t *)ctx->staging_ptr + staging_used, host_plane + done, chunk);
            regions[n_reg].srcOffset = (VkDeviceSize)staging_used;
            regions[n_reg].dstOffset = dev_plane_off + (VkDeviceSize)done;
            regions[n_reg].size      = (VkDeviceSize)chunk;
            n_reg++;
            staging_used += chunk;
            done += chunk;
        }
    }
    return vk_flush_upload_batch(ctx, dst_buf, n_reg, regions);
}

static bool vk_transfer_planes_download(
    kng_vk_ctx_t *ctx,
    VkBuffer src_buf,
    uint32_t n_planes,
    size_t elem_bytes,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *host_words
) {
    const uint32_t nw = ctx->num_walkers;
    uint8_t *dst = (uint8_t *)host_words;
    size_t plane_bytes = (size_t)walker_count * elem_bytes;

    VkBufferCopy regions[KNG_VK_MAX_COPY_REGIONS];
    kng_vk_dl_patch_t patches[KNG_VK_MAX_COPY_REGIONS];
    uint32_t n_reg = 0u;
    size_t staging_used = 0u;

    for (uint32_t p = 0u; p < n_planes; ++p) {
        uint8_t *host_plane = dst + (size_t)p * plane_bytes;
        VkDeviceSize dev_plane_off = (VkDeviceSize)(((size_t)p * nw + walker_offset) * elem_bytes);
        size_t done = 0u;
        while (done < plane_bytes) {
            size_t avail = ctx->staging_size - staging_used;
            if (avail == 0u || n_reg == KNG_VK_MAX_COPY_REGIONS) {
                if (!vk_flush_download_batch(ctx, src_buf, n_reg, regions, patches)) return false;
                n_reg = 0u;
                staging_used = 0u;
                avail = ctx->staging_size;
            }
            size_t chunk = plane_bytes - done;
            if (chunk > avail) chunk = avail;
            regions[n_reg].srcOffset  = dev_plane_off + (VkDeviceSize)done;
            regions[n_reg].dstOffset  = (VkDeviceSize)staging_used;
            regions[n_reg].size       = (VkDeviceSize)chunk;
            patches[n_reg].host_ptr   = host_plane + done;
            patches[n_reg].staging_off = staging_used;
            patches[n_reg].size       = chunk;
            n_reg++;
            staging_used += chunk;
            done += chunk;
        }
    }
    return vk_flush_download_batch(ctx, src_buf, n_reg, regions, patches);
}

static bool vk_whot_upload_range(
    kng_vk_ctx_t *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words
) {
    if (!ctx->use_w_hot || walker_count == 0u || (!pts_words && !meta_words)) return true;
    const size_t tile_bytes = 224u * 16u; /* 3584 B = 896 uint32s */
    uint32_t t_first = walker_offset / 32u;
    uint32_t t_last  = (walker_offset + walker_count - 1u) / 32u;
    uint32_t max_tc  = (uint32_t)(ctx->staging_size / tile_bytes);
    if (max_tc == 0u) return false;

    for (uint32_t t0 = t_first; t0 <= t_last; t0 += max_tc) {
        uint32_t tc = (t_last - t0) + 1u;
        if (tc > max_tc) tc = max_tc;
        VkDeviceSize dev_off = (VkDeviceSize)t0 * tile_bytes;
        VkDeviceSize chunk_bytes = (VkDeviceSize)tc * tile_bytes;

        bool full_overwrite = (pts_words != NULL) && (meta_words != NULL) &&
                              (t0 * 32u >= walker_offset) &&
                              ((t0 + tc) * 32u <= walker_offset + walker_count);
        if (!full_overwrite) {
            if (!vk_begin_cmd(ctx)) return false;
            VkBufferCopy cp = { dev_off, 0u, chunk_bytes };
            ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->thread_acc_buf, ctx->staging_buf, 1u, &cp);
            vk_cmd_buffer_barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                  VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                                  ctx->staging_buf, 0u, chunk_bytes);
            if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
            if (!vk_submit_and_wait(ctx)) return false;
        }

        uint32_t w_lo = t0 * 32u;
        uint32_t w_hi = (t0 + tc) * 32u;
        if (w_lo < walker_offset) w_lo = walker_offset;
        if (w_hi > walker_offset + walker_count) w_hi = walker_offset + walker_count;
        uint32_t *st = (uint32_t *)ctx->staging_ptr;

        for (uint32_t w = w_lo; w < w_hi; ++w) {
            uint32_t rel = w - walker_offset;
            uint32_t ti  = (w / 32u) - t0;
            uint32_t ln  = w & 31u;
            uint32_t *tile_u32 = st + (size_t)ti * 896u;
            if (pts_words) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t *src4 = pts_words + ((size_t)p * walker_count + rel) * 4u;
                    uint32_t *dst4 = tile_u32 + ((size_t)p * 32u + ln) * 4u;
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            }
            if (meta_words) {
                uint32_t *dst4 = tile_u32 + (128u + ln) * 4u;
                dst4[0] = meta_words[(size_t)KNG_META_DL0 * walker_count + rel];
                dst4[1] = meta_words[(size_t)KNG_META_DL1 * walker_count + rel];
                dst4[2] = meta_words[(size_t)KNG_META_DL2 * walker_count + rel];
                dst4[3] = meta_words[(size_t)KNG_META_DL3 * walker_count + rel];
            }
        }

        if (!vk_begin_cmd(ctx)) return false;
        VkBufferCopy cp = { 0u, dev_off, chunk_bytes };
        ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->staging_buf, ctx->thread_acc_buf, 1u, &cp);
        vk_cmd_buffer_barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              ctx->thread_acc_buf, dev_off, chunk_bytes);
        if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
        if (!vk_submit_and_wait(ctx)) return false;
    }
    return true;
}

static bool vk_whot_download_range(
    kng_vk_ctx_t *ctx,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words
) {
    if (!ctx->use_w_hot || walker_count == 0u || (!pts_words && !meta_words)) return true;
    const size_t tile_bytes = 224u * 16u;
    uint32_t t_first = walker_offset / 32u;
    uint32_t t_last  = (walker_offset + walker_count - 1u) / 32u;
    uint32_t max_tc  = (uint32_t)(ctx->staging_size / tile_bytes);
    if (max_tc == 0u) return false;

    for (uint32_t t0 = t_first; t0 <= t_last; t0 += max_tc) {
        uint32_t tc = (t_last - t0) + 1u;
        if (tc > max_tc) tc = max_tc;
        VkDeviceSize dev_off = (VkDeviceSize)t0 * tile_bytes;
        VkDeviceSize chunk_bytes = (VkDeviceSize)tc * tile_bytes;

        if (!vk_begin_cmd(ctx)) return false;
        VkBufferCopy cp = { dev_off, 0u, chunk_bytes };
        ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->thread_acc_buf, ctx->staging_buf, 1u, &cp);
        vk_cmd_buffer_barrier(ctx, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT,
                              ctx->staging_buf, 0u, chunk_bytes);
        if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
        if (!vk_submit_and_wait(ctx)) return false;

        uint32_t w_lo = t0 * 32u;
        uint32_t w_hi = (t0 + tc) * 32u;
        if (w_lo < walker_offset) w_lo = walker_offset;
        if (w_hi > walker_offset + walker_count) w_hi = walker_offset + walker_count;
        const uint32_t *st = (const uint32_t *)ctx->staging_ptr;

        for (uint32_t w = w_lo; w < w_hi; ++w) {
            uint32_t rel = w - walker_offset;
            uint32_t ti  = (w / 32u) - t0;
            uint32_t ln  = w & 31u;
            const uint32_t *tile_u32 = st + (size_t)ti * 896u;
            if (pts_words) {
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t *src4 = tile_u32 + ((size_t)p * 32u + ln) * 4u;
                    uint32_t *dst4 = pts_words + ((size_t)p * walker_count + rel) * 4u;
                    dst4[0] = src4[0]; dst4[1] = src4[1]; dst4[2] = src4[2]; dst4[3] = src4[3];
                }
            }
            if (meta_words) {
                const uint32_t *src4 = tile_u32 + (128u + ln) * 4u;
                meta_words[(size_t)KNG_META_DL0 * walker_count + rel] = src4[0];
                meta_words[(size_t)KNG_META_DL1 * walker_count + rel] = src4[1];
                meta_words[(size_t)KNG_META_DL2 * walker_count + rel] = src4[2];
                meta_words[(size_t)KNG_META_DL3 * walker_count + rel] = src4[3];
            }
        }
    }
    return true;
}

static bool vk_vt_upload_state_range(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count,
    const uint32_t *pts_words,
    const uint32_t *meta_words,
    uint64_t batch_base
) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    if (walker_count == 0u) {
        ctx->batch_base = batch_base;
        return true;
    }
    if (pts_words) {
        const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
        if (!vk_transfer_planes_upload(ctx, ctx->pts_buf, n_planes, 16u,
                                       walker_offset, walker_count, pts_words)) {
            return false;
        }
    }
    if (meta_words) {
        if (!vk_transfer_planes_upload(ctx, ctx->meta_buf, KNG_WALKER_META_WORDS, 4u,
                                       walker_offset, walker_count, meta_words)) {
            return false;
        }
    }
    if (ctx->use_w_hot) {
        if (!vk_whot_upload_range(ctx, walker_offset, walker_count, pts_words, meta_words)) {
            return false;
        }
    }
    ctx->batch_base = batch_base;
    return true;
}

static bool vk_vt_download_state_range(
    void *raw,
    uint32_t walker_offset,
    uint32_t walker_count,
    uint32_t *pts_words,
    uint32_t *meta_words,
    uint64_t *out_batch_base
) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    if (walker_count > 0u) {
        if (pts_words) {
            const uint32_t n_planes = KNG_WALKER_PTS_WORDS_PER_WALKER / 4u;
            if (!vk_transfer_planes_download(ctx, ctx->pts_buf, n_planes, 16u,
                                             walker_offset, walker_count, pts_words)) {
                return false;
            }
        }
        if (meta_words) {
            if (!vk_transfer_planes_download(ctx, ctx->meta_buf, KNG_WALKER_META_WORDS, 4u,
                                             walker_offset, walker_count, meta_words)) {
                return false;
            }
        }
        if (ctx->use_w_hot) {
            if (!vk_whot_download_range(ctx, walker_offset, walker_count, pts_words, meta_words)) {
                return false;
            }
        }
    }
    if (out_batch_base) *out_batch_base = ctx->batch_base;
    return true;
}

static bool vk_vt_upload_state(
    void *raw,
    const uint32_t *pts_words,
    size_t pts_word_count,
    const uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t batch_base
) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx || !pts_words || !meta_words) return false;
    if (pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    return vk_vt_upload_state_range(raw, 0u, ctx->num_walkers, pts_words, meta_words, batch_base);
}

static bool vk_vt_download_state(
    void *raw,
    uint32_t *pts_words,
    size_t pts_word_count,
    uint32_t *meta_words,
    size_t meta_word_count,
    uint64_t *out_batch_base
) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx || !pts_words || !meta_words) return false;
    if (pts_word_count != ctx->pts_words || meta_word_count != ctx->meta_words) return false;
    return vk_vt_download_state_range(raw, 0u, ctx->num_walkers, pts_words, meta_words, out_batch_base);
}

/* ==================== Execution: mark_range_dead, spawn_step, walk_slice ==================== */

static bool vk_vt_mark_range_dead(void *raw, uint32_t walker_offset, uint32_t walker_count) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx || walker_offset > ctx->num_walkers || walker_count > ctx->num_walkers - walker_offset) return false;
    if (walker_count == 0u) return true;

    for (uint32_t rel = 0u; rel < walker_count; rel += KNG_VK_MARK_CHUNK_WALKERS) {
        uint32_t cnt = walker_count - rel;
        if (cnt > KNG_VK_MARK_CHUNK_WALKERS) cnt = KNG_VK_MARK_CHUNK_WALKERS;

        kng_vk_params_t p;
        vk_fill_params(ctx, &p);
        p.mark_offset = walker_offset + rel;
        p.mark_count  = cnt;

        if (!vk_begin_cmd(ctx)) return false;
        ctx->dev_fn.cmd_bind_pipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_mark_dead);
        ctx->dev_fn.cmd_bind_descriptor_sets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                             ctx->pipe_layout, 0u, 1u, &ctx->desc_set, 0u, NULL);
        ctx->dev_fn.cmd_push_constants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0u, (uint32_t)sizeof(p), &p);
        uint32_t groups = (cnt + KNG_VK_MARK_DEAD_LOCAL_X - 1u) / KNG_VK_MARK_DEAD_LOCAL_X;
        ctx->dev_fn.cmd_dispatch(ctx->cmd_buf, groups, 1u, 1u);
        vk_cmd_memory_barrier(ctx,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
        if (!vk_submit_and_wait(ctx)) return false;
    }
    return true;
}

static bool vk_spawn_range(
    kng_vk_ctx_t *ctx,
    uint32_t stage,
    uint32_t range_offset,
    uint32_t range_count,
    double *out_ms
) {
    if (!ctx) return false;
    if (range_offset >= ctx->num_walkers || range_count == 0u) {
        if (out_ms) *out_ms = 0.0;
        return true;
    }
    if (range_count > ctx->num_walkers - range_offset) {
        range_count = ctx->num_walkers - range_offset;
    }

    double t0 = vk_now_ms();
    for (uint32_t rel = 0u; rel < range_count; rel += KNG_VK_SPAWN_CHUNK_WALKERS) {
        uint32_t cnt = range_count - rel;
        if (cnt > KNG_VK_SPAWN_CHUNK_WALKERS) cnt = KNG_VK_SPAWN_CHUNK_WALKERS;

        kng_vk_params_t p;
        vk_fill_params(ctx, &p);
        p.stage        = stage;
        p.spawn_offset = range_offset + rel;
        p.spawn_count  = cnt;

        if (!vk_begin_cmd(ctx)) return false;
        ctx->dev_fn.cmd_bind_pipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_spawn);
        ctx->dev_fn.cmd_bind_descriptor_sets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                             ctx->pipe_layout, 0u, 1u, &ctx->desc_set, 0u, NULL);
        ctx->dev_fn.cmd_push_constants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0u, (uint32_t)sizeof(p), &p);
        uint32_t groups = (cnt + KNG_VK_SPAWN_LOCAL_X - 1u) / KNG_VK_SPAWN_LOCAL_X;
        ctx->dev_fn.cmd_dispatch(ctx->cmd_buf, groups, 1u, 1u);
        vk_cmd_memory_barrier(ctx,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT);
        if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
        if (!vk_submit_and_wait(ctx)) return false;
    }

    if (out_ms) *out_ms = vk_now_ms() - t0;
    return true;
}

static bool vk_vt_spawn_step(void *raw, uint32_t stage, double *out_ms) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx) return false;
    return vk_spawn_range(ctx, stage, 0u, ctx->num_walkers, out_ms);
}

static bool vk_vt_walk_slice(
    void *raw,
    uint32_t steps_per_dispatch,
    uint32_t stage,
    kng_dp_record_t *out_dps,
    size_t max_dps,
    kng_dp_record_t *out_micro_dps,
    size_t max_micro_dps,
    kng_dispatch_stats_t *out_stats
) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx || steps_per_dispatch == 0u) return false;

    double slice_t0 = vk_now_ms();
    kng_dispatch_stats_t tot;
    memset(&tot, 0, sizeof(tot));
    size_t nf = 0u, nm = 0u;
    bool any_full_dp = false;

    uint32_t walkers_per_wg = ctx->local_x * ctx->b_th;
    uint32_t n_wgs = (ctx->num_walkers + walkers_per_wg - 1u) / walkers_per_wg;

    uint32_t done = 0u;
    while (done < steps_per_dispatch) {
        uint32_t sub = steps_per_dispatch - done;
        if (sub > ctx->max_steps_per_submit) sub = ctx->max_steps_per_submit;

        uint64_t sub_base = ctx->batch_base + (uint64_t)done;
        kng_vk_params_t p;
        vk_fill_params(ctx, &p);
        p.steps_per_dispatch = sub;
        p.batch_base_lo      = (uint32_t)sub_base;
        p.batch_base_hi      = (uint32_t)(sub_base >> 32u);
        p.stage              = stage;

        double sub_t0 = vk_now_ms();
        if (!vk_begin_cmd(ctx)) return false;

        /* 1. Zero 32-byte dp_ring header on GPU */
        ctx->dev_fn.cmd_fill_buffer(ctx->cmd_buf, ctx->dp_ring_buf, 0u, 32u, 0u);
        vk_cmd_buffer_barrier(ctx,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                              ctx->dp_ring_buf, 0u, 32u);

        /* 2. Dispatch walk kernel (3-pass split int64 or monolithic) */
        ctx->dev_fn.cmd_bind_descriptor_sets(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE,
                                             ctx->pipe_layout, 0u, 1u, &ctx->desc_set, 0u, NULL);
        if (ctx->use_split) {
            for (uint32_t s = 0u; s < sub; ++s) {
                uint64_t step_base = sub_base + (uint64_t)s;
                p.steps_per_dispatch = 1u;
                p.batch_base_lo      = (uint32_t)step_base;
                p.batch_base_hi      = (uint32_t)(step_base >> 32u);

                ctx->dev_fn.cmd_bind_pipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_prefix);
                ctx->dev_fn.cmd_push_constants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                               0u, (uint32_t)sizeof(p), &p);
                ctx->dev_fn.cmd_dispatch(ctx->cmd_buf, n_wgs, 1u, 1u);
                vk_cmd_memory_barrier(ctx,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

                ctx->dev_fn.cmd_bind_pipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_inv);
                ctx->dev_fn.cmd_push_constants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                               0u, (uint32_t)sizeof(p), &p);
                ctx->dev_fn.cmd_dispatch(ctx->cmd_buf, n_wgs, 1u, 1u);
                vk_cmd_memory_barrier(ctx,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                      VK_ACCESS_SHADER_WRITE_BIT,
                                      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

                ctx->dev_fn.cmd_bind_pipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_step);
                ctx->dev_fn.cmd_push_constants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                               0u, (uint32_t)sizeof(p), &p);
                ctx->dev_fn.cmd_dispatch(ctx->cmd_buf, n_wgs, 1u, 1u);
                if (s + 1u < sub) {
                    vk_cmd_memory_barrier(ctx,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                          VK_ACCESS_SHADER_WRITE_BIT,
                                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
                }
            }
        } else {
            ctx->dev_fn.cmd_bind_pipeline(ctx->cmd_buf, VK_PIPELINE_BIND_POINT_COMPUTE, ctx->pipe_walk);
            ctx->dev_fn.cmd_push_constants(ctx->cmd_buf, ctx->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT,
                                           0u, (uint32_t)sizeof(p), &p);
            ctx->dev_fn.cmd_dispatch(ctx->cmd_buf, n_wgs, 1u, 1u);
        }

        /* 3. Copy full output ring back to persistently mapped host-coherent readback buffer */
        vk_cmd_buffer_barrier(ctx,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_ACCESS_SHADER_WRITE_BIT,
                              VK_ACCESS_TRANSFER_READ_BIT,
                              ctx->dp_ring_buf, 0u, (VkDeviceSize)sizeof(kng_vk_output_ring_t));
        VkBufferCopy ring_copy;
        ring_copy.srcOffset = 0u;
        ring_copy.dstOffset = 0u;
        ring_copy.size      = (VkDeviceSize)sizeof(kng_vk_output_ring_t);
        ctx->dev_fn.cmd_copy_buffer(ctx->cmd_buf, ctx->dp_ring_buf, ctx->dp_readback_buf, 1u, &ring_copy);
        vk_cmd_buffer_barrier(ctx,
                              VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_HOST_BIT,
                              VK_ACCESS_TRANSFER_WRITE_BIT,
                              VK_ACCESS_HOST_READ_BIT,
                              ctx->dp_readback_buf, 0u, (VkDeviceSize)sizeof(kng_vk_output_ring_t));

        if (ctx->dev_fn.end_command_buffer(ctx->cmd_buf) != VK_SUCCESS) return false;
        if (!vk_submit_and_wait(ctx)) return false;

        double sub_ms = vk_now_ms() - sub_t0;
        if (sub_ms > 29.0 && ctx->max_steps_per_submit > 1u) {
            uint32_t next = (uint32_t)floor((double)sub * 25.0 / sub_ms);
            ctx->max_steps_per_submit = (next < 1u) ? 1u : next;
        } else if (sub_ms > 0.0 && sub_ms < 25.5 &&
                   sub == ctx->max_steps_per_submit && ctx->max_steps_per_submit < 256u) {
            uint32_t next = (sub_ms > 1.0) ? (uint32_t)floor((double)sub * 28.0 / sub_ms) : (sub * 4u);
            if (next <= ctx->max_steps_per_submit) next = ctx->max_steps_per_submit + 1u;
            ctx->max_steps_per_submit = (next > 256u) ? 256u : next;
        }

        const kng_vk_output_ring_t *ring = (const kng_vk_output_ring_t *)ctx->dp_readback_ptr;
        tot.ord_steps    += (uint64_t)ring->ord_steps;
        tot.esc_steps    += (uint64_t)ring->esc_steps;
        tot.brent_steps  += (uint64_t)ring->brent_steps;
        tot.seed_steps   += (uint64_t)ring->seed_steps;
        tot.ovf_respawns += (uint64_t)ring->ovf_respawns;

        uint32_t take_f = ring->dp_count;
        if (take_f > KNG_FULL_DP_RING_CAP) {
            fprintf(stderr, "[vulkan] WARNING: Full-DP ring overflow (%u > %u) in dispatch!\n",
                    take_f, KNG_FULL_DP_RING_CAP);
            take_f = KNG_FULL_DP_RING_CAP;
        }
        if (take_f > 0u) any_full_dp = true;
        for (uint32_t i = 0u; i < take_f && nf < max_dps; ++i) {
            if (ring->dps[i].is_micro == 0u) {
                if (out_dps) out_dps[nf] = ring->dps[i];
                nf++;
            }
        }

        uint32_t take_m = ring->micro_count;
        if (take_m > KNG_MICRO_DP_RING_CAP) take_m = KNG_MICRO_DP_RING_CAP;
        for (uint32_t i = 0u; i < take_m && nm < max_micro_dps; ++i) {
            const kng_dp_record_t *rec = &ring->dps[KNG_FULL_DP_RING_CAP + i];
            if (rec->is_micro != 0u) {
                if (out_micro_dps) out_micro_dps[nm] = *rec;
                nm++;
            }
        }

        done += sub;
    }

    ctx->batch_base += (uint64_t)steps_per_dispatch;
    tot.slice_ms       = vk_now_ms() - slice_t0;
    tot.dp_count       = nf;
    tot.micro_dp_count = nm;
    if (out_stats) *out_stats = tot;

    if (any_full_dp || tot.ovf_respawns > 0ULL) {
        double sp_ms = 0.0;
        if (!vk_vt_spawn_step(raw, stage, &sp_ms)) return false;
    }
    return true;
}

static void vk_vt_get_layout(
    void *raw,
    uint32_t *out_num_walkers,
    size_t *out_pts_words,
    size_t *out_meta_words
) {
    kng_vk_ctx_t *ctx = (kng_vk_ctx_t *)raw;
    if (!ctx) {
        if (out_num_walkers) *out_num_walkers = 0u;
        if (out_pts_words)   *out_pts_words   = 0u;
        if (out_meta_words)  *out_meta_words  = 0u;
        return;
    }
    if (out_num_walkers) *out_num_walkers = ctx->num_walkers;
    if (out_pts_words)   *out_pts_words   = ctx->pts_words;
    if (out_meta_words)  *out_meta_words  = ctx->meta_words;
}

static const kng_gpu_vtable_t VULKAN_AMD_VTABLE = {
    .engine_name          = "vulkan",
    .list_devices         = vk_vt_list_devices,
    .create               = vk_vt_create,
    .destroy              = vk_vt_destroy,
    .upload_state         = vk_vt_upload_state,
    .download_state       = vk_vt_download_state,
    .spawn_step           = vk_vt_spawn_step,
    .walk_slice           = vk_vt_walk_slice,
    .get_layout           = vk_vt_get_layout,
    .download_state_range = vk_vt_download_state_range,
    .upload_state_range   = vk_vt_upload_state_range,
    .mark_range_dead      = vk_vt_mark_range_dead
};

const kng_gpu_vtable_t *kng_vulkan_amd_backend_vtable(void) {
    return &VULKAN_AMD_VTABLE;
}
