#ifndef KNG_VULKAN_LOADER_H
#define KNG_VULKAN_LOADER_H

/* ============================================================================
 * Self-Contained Dynamic Vulkan 1.1 Compute Loader (ZERO SDK Dependency)
 *
 * - Exact Vulkan 1.1 C11 ABI types, enum values, and struct layouts.
 * - Cross-platform runtime loading:
 *     Windows: vulkan-1.dll (LOAD_LIBRARY_SEARCH_SYSTEM32 -> LoadLibraryA)
 *     Linux:   libvulkan.so.1 -> libvulkan.so
 *     macOS:   libvulkan.1.dylib -> /opt/homebrew/lib/libMoltenVK.dylib ->
 *              /usr/local/lib/libMoltenVK.dylib -> libMoltenVK.dylib
 * - Uses memcpy for function-pointer resolution to avoid -Wcast-function-type
 *   and pedantic ISO C warnings on GCC/Clang/MSVC.
 * ============================================================================ */

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <windows.h>
#  ifndef LOAD_LIBRARY_SEARCH_SYSTEM32
#    define LOAD_LIBRARY_SEARCH_SYSTEM32 0x00000800
#  endif
#  define KNG_VKAPI_PTR __stdcall
#else
#  include <dlfcn.h>
#  define KNG_VKAPI_PTR
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* ==================== Base Types & Version Macros ==================== */

typedef uint32_t VkFlags;
typedef uint32_t VkBool32;
typedef uint64_t VkDeviceSize;
typedef uint32_t VkSampleMask;

#define VK_FALSE 0u
#define VK_TRUE  1u
#define VK_WHOLE_SIZE (~0ULL)
#define VK_QUEUE_FAMILY_IGNORED (~0u)

#define VK_MAKE_VERSION(major, minor, patch) \
    ((((uint32_t)(major)) << 22u) | (((uint32_t)(minor)) << 12u) | ((uint32_t)(patch)))
#define VK_VERSION_MAJOR(version) ((uint32_t)(version) >> 22u)
#define VK_VERSION_MINOR(version) (((uint32_t)(version) >> 12u) & 0x3FFu)
#define VK_VERSION_PATCH(version) ((uint32_t)(version) & 0xFFFu)

#define VK_API_VERSION_1_0 VK_MAKE_VERSION(1u, 0u, 0u)
#define VK_API_VERSION_1_1 VK_MAKE_VERSION(1u, 1u, 0u)

#define VK_MAX_PHYSICAL_DEVICE_NAME_SIZE 256u
#define VK_UUID_SIZE                     16u
#define VK_MAX_EXTENSION_NAME_SIZE       256u
#define VK_MAX_DESCRIPTION_SIZE          256u
#define VK_MAX_MEMORY_TYPES              32u
#define VK_MAX_MEMORY_HEAPS              16u

/* ==================== Handles ==================== */

#ifndef VK_NULL_HANDLE
#  define VK_NULL_HANDLE 0
#endif

#define KNG_VK_DEFINE_HANDLE(object) typedef struct object##_T *object;
#define KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(object) typedef uint64_t object;

/* Dispatchable handles (pointers on all platforms) */
KNG_VK_DEFINE_HANDLE(VkInstance)
KNG_VK_DEFINE_HANDLE(VkPhysicalDevice)
KNG_VK_DEFINE_HANDLE(VkDevice)
KNG_VK_DEFINE_HANDLE(VkQueue)
KNG_VK_DEFINE_HANDLE(VkCommandBuffer)

/* Non-dispatchable handles (64-bit integer handles matching Vulkan spec ABI) */
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDeviceMemory)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkBuffer)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSampler)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkShaderModule)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSetLayout)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipelineLayout)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipeline)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkPipelineCache)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorPool)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkDescriptorSet)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkCommandPool)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkFence)
KNG_VK_DEFINE_NON_DISPATCHABLE_HANDLE(VkSemaphore)

/* ==================== Enums & Bitmasks ==================== */

typedef enum {
    VK_SUCCESS = 0,
    VK_NOT_READY = 1,
    VK_TIMEOUT = 2,
    VK_EVENT_SET = 3,
    VK_EVENT_RESET = 4,
    VK_INCOMPLETE = 5,
    VK_ERROR_OUT_OF_HOST_MEMORY = -1,
    VK_ERROR_OUT_OF_DEVICE_MEMORY = -2,
    VK_ERROR_INITIALIZATION_FAILED = -3,
    VK_ERROR_DEVICE_LOST = -4,
    VK_ERROR_MEMORY_MAP_FAILED = -5,
    VK_ERROR_LAYER_NOT_PRESENT = -6,
    VK_ERROR_EXTENSION_NOT_PRESENT = -7,
    VK_ERROR_FEATURE_NOT_PRESENT = -8,
    VK_ERROR_INCOMPATIBLE_DRIVER = -9,
    VK_ERROR_TOO_MANY_OBJECTS = -10,
    VK_ERROR_FORMAT_NOT_SUPPORTED = -11,
    VK_ERROR_FRAGMENTED_POOL = -12,
    VK_ERROR_OUT_OF_POOL_MEMORY = -1000069000,
    VK_ERROR_INVALID_EXTERNAL_HANDLE = -1000072003
} VkResult;

typedef enum {
    VK_STRUCTURE_TYPE_APPLICATION_INFO = 0,
    VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO = 1,
    VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO = 2,
    VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO = 3,
    VK_STRUCTURE_TYPE_SUBMIT_INFO = 4,
    VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO = 5,
    VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE = 6,
    VK_STRUCTURE_TYPE_FENCE_CREATE_INFO = 8,
    VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO = 12,
    VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO = 16,
    VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO = 17,
    VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO = 18,
    VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO = 29,
    VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO = 30,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO = 32,
    VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO = 33,
    VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO = 34,
    VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET = 35,
    VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET = 36,
    VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO = 39,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO = 40,
    VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO = 42,
    VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER = 44,
    VK_STRUCTURE_TYPE_MEMORY_BARRIER = 46,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2 = 1000059001,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES = 1000094000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT = 1000212000,
    VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD = 1000227000
} VkStructureType;

typedef enum {
    VK_PHYSICAL_DEVICE_TYPE_OTHER = 0,
    VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU = 1,
    VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU = 2,
    VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU = 3,
    VK_PHYSICAL_DEVICE_TYPE_CPU = 4
} VkPhysicalDeviceType;

typedef enum {
    VK_SHARING_MODE_EXCLUSIVE = 0,
    VK_SHARING_MODE_CONCURRENT = 1
} VkSharingMode;

typedef enum {
    VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER = 6,
    VK_DESCRIPTOR_TYPE_STORAGE_BUFFER = 7
} VkDescriptorType;

typedef enum {
    VK_COMMAND_BUFFER_LEVEL_PRIMARY = 0,
    VK_COMMAND_BUFFER_LEVEL_SECONDARY = 1
} VkCommandBufferLevel;

typedef enum {
    VK_PIPELINE_BIND_POINT_GRAPHICS = 0,
    VK_PIPELINE_BIND_POINT_COMPUTE = 1
} VkPipelineBindPoint;

/* Bitmask flag constants */
#define VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR 0x00000001u

#define VK_QUEUE_GRAPHICS_BIT       0x00000001u
#define VK_QUEUE_COMPUTE_BIT        0x00000002u
#define VK_QUEUE_TRANSFER_BIT       0x00000004u
#define VK_QUEUE_SPARSE_BINDING_BIT 0x00000008u

#define VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT     0x00000001u
#define VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT     0x00000002u
#define VK_MEMORY_PROPERTY_HOST_COHERENT_BIT    0x00000004u
#define VK_MEMORY_PROPERTY_HOST_CACHED_BIT      0x00000008u
#define VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT 0x00000010u

#define VK_MEMORY_HEAP_DEVICE_LOCAL_BIT 0x00000001u

#define VK_BUFFER_USAGE_TRANSFER_SRC_BIT   0x00000001u
#define VK_BUFFER_USAGE_TRANSFER_DST_BIT   0x00000002u
#define VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT 0x00000010u
#define VK_BUFFER_USAGE_STORAGE_BUFFER_BIT 0x00000020u

#define VK_SHADER_STAGE_COMPUTE_BIT 0x00000020u
#define VK_SHADER_STAGE_ALL         0x7FFFFFFFu

#define VK_COMMAND_POOL_CREATE_TRANSIENT_BIT            0x00000001u
#define VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT 0x00000002u

#define VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT 0x00000001u

#define VK_FENCE_CREATE_SIGNALED_BIT 0x00000001u

#define VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT    0x00000001u
#define VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT 0x00000800u
#define VK_PIPELINE_STAGE_TRANSFER_BIT       0x00001000u
#define VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT 0x00002000u
#define VK_PIPELINE_STAGE_HOST_BIT           0x00004000u
#define VK_PIPELINE_STAGE_ALL_COMMANDS_BIT   0x00010000u

#define VK_ACCESS_SHADER_READ_BIT    0x00000020u
#define VK_ACCESS_SHADER_WRITE_BIT   0x00000040u
#define VK_ACCESS_TRANSFER_READ_BIT  0x00000800u
#define VK_ACCESS_TRANSFER_WRITE_BIT 0x00001000u
#define VK_ACCESS_HOST_READ_BIT      0x00002000u
#define VK_ACCESS_HOST_WRITE_BIT     0x00004000u
#define VK_ACCESS_MEMORY_READ_BIT    0x00008000u
#define VK_ACCESS_MEMORY_WRITE_BIT   0x00010000u

#define KNG_VK_KHR_PORTABILITY_ENUMERATION_EXTENSION_NAME "VK_KHR_portability_enumeration"
#define KNG_VK_KHR_PORTABILITY_SUBSET_EXTENSION_NAME      "VK_KHR_portability_subset"
#define KNG_VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES2_NAME   "VK_KHR_get_physical_device_properties2"
#define KNG_VK_EXT_PCI_BUS_INFO_EXTENSION_NAME            "VK_EXT_pci_bus_info"
#define KNG_VK_AMD_SHADER_CORE_PROPERTIES2_EXTENSION_NAME "VK_AMD_shader_core_properties2"

#define VK_SUBGROUP_FEATURE_BASIC_BIT            0x00000001u
#define VK_SUBGROUP_FEATURE_VOTE_BIT             0x00000002u
#define VK_SUBGROUP_FEATURE_ARITHMETIC_BIT       0x00000004u
#define VK_SUBGROUP_FEATURE_BALLOT_BIT           0x00000008u
#define VK_SUBGROUP_FEATURE_SHUFFLE_BIT          0x00000010u
#define VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT 0x00000020u

/* ==================== Vulkan 1.1 Structs ==================== */

typedef struct {
    uint32_t width;
    uint32_t height;
    uint32_t depth;
} VkExtent3D;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    const char     *pApplicationName;
    uint32_t        applicationVersion;
    const char     *pEngineName;
    uint32_t        engineVersion;
    uint32_t        apiVersion;
} VkApplicationInfo;

typedef struct {
    VkStructureType          sType;
    const void              *pNext;
    VkFlags                  flags;
    const VkApplicationInfo *pApplicationInfo;
    uint32_t                 enabledLayerCount;
    const char *const       *ppEnabledLayerNames;
    uint32_t                 enabledExtensionCount;
    const char *const       *ppEnabledExtensionNames;
} VkInstanceCreateInfo;

typedef struct {
    char     extensionName[VK_MAX_EXTENSION_NAME_SIZE];
    uint32_t specVersion;
} VkExtensionProperties;

typedef struct {
    uint32_t     maxImageDimension1D;
    uint32_t     maxImageDimension2D;
    uint32_t     maxImageDimension3D;
    uint32_t     maxImageDimensionCube;
    uint32_t     maxImageArrayLayers;
    uint32_t     maxTexelBufferElements;
    uint32_t     maxUniformBufferRange;
    uint32_t     maxStorageBufferRange;
    uint32_t     maxPushConstantsSize;
    uint32_t     maxMemoryAllocationCount;
    uint32_t     maxSamplerAllocationCount;
    VkDeviceSize bufferImageGranularity;
    VkDeviceSize sparseAddressSpaceSize;
    uint32_t     maxBoundDescriptorSets;
    uint32_t     maxPerStageDescriptorSamplers;
    uint32_t     maxPerStageDescriptorUniformBuffers;
    uint32_t     maxPerStageDescriptorStorageBuffers;
    uint32_t     maxPerStageDescriptorSampledImages;
    uint32_t     maxPerStageDescriptorStorageImages;
    uint32_t     maxPerStageDescriptorInputAttachments;
    uint32_t     maxPerStageResources;
    uint32_t     maxDescriptorSetSamplers;
    uint32_t     maxDescriptorSetUniformBuffers;
    uint32_t     maxDescriptorSetUniformBuffersDynamic;
    uint32_t     maxDescriptorSetStorageBuffers;
    uint32_t     maxDescriptorSetStorageBuffersDynamic;
    uint32_t     maxDescriptorSetSampledImages;
    uint32_t     maxDescriptorSetStorageImages;
    uint32_t     maxDescriptorSetInputAttachments;
    uint32_t     maxVertexInputAttributes;
    uint32_t     maxVertexInputBindings;
    uint32_t     maxVertexInputAttributeOffset;
    uint32_t     maxVertexInputBindingStride;
    uint32_t     maxVertexOutputComponents;
    uint32_t     maxTessellationGenerationLevel;
    uint32_t     maxTessellationPatchSize;
    uint32_t     maxTessellationControlPerVertexInputComponents;
    uint32_t     maxTessellationControlPerVertexOutputComponents;
    uint32_t     maxTessellationControlPerPatchOutputComponents;
    uint32_t     maxTessellationControlTotalOutputComponents;
    uint32_t     maxTessellationEvaluationInputComponents;
    uint32_t     maxTessellationEvaluationOutputComponents;
    uint32_t     maxGeometryShaderInvocations;
    uint32_t     maxGeometryInputComponents;
    uint32_t     maxGeometryOutputComponents;
    uint32_t     maxGeometryOutputVertices;
    uint32_t     maxGeometryTotalOutputComponents;
    uint32_t     maxFragmentInputComponents;
    uint32_t     maxFragmentOutputAttachments;
    uint32_t     maxFragmentDualSrcAttachments;
    uint32_t     maxFragmentCombinedOutputResources;
    uint32_t     maxComputeSharedMemorySize;
    uint32_t     maxComputeWorkGroupCount[3];
    uint32_t     maxComputeWorkGroupInvocations;
    uint32_t     maxComputeWorkGroupSize[3];
    uint32_t     subPixelPrecisionBits;
    uint32_t     subTexelPrecisionBits;
    uint32_t     mipmapPrecisionBits;
    uint32_t     maxDrawIndexedIndexValue;
    uint32_t     maxDrawIndirectCount;
    float        maxSamplerLodBias;
    float        maxSamplerAnisotropy;
    uint32_t     maxViewports;
    uint32_t     maxViewportDimensions[2];
    float        viewportBoundsRange[2];
    uint32_t     viewportSubPixelBits;
    size_t       minMemoryMapAlignment;
    VkDeviceSize minTexelBufferOffsetAlignment;
    VkDeviceSize minUniformBufferOffsetAlignment;
    VkDeviceSize minStorageBufferOffsetAlignment;
    int32_t      minTexelOffset;
    uint32_t     maxTexelOffset;
    int32_t      minTexelGatherOffset;
    uint32_t     maxTexelGatherOffset;
    float        minInterpolationOffset;
    float        maxInterpolationOffset;
    uint32_t     subPixelInterpolationOffsetBits;
    uint32_t     maxFramebufferWidth;
    uint32_t     maxFramebufferHeight;
    uint32_t     maxFramebufferLayers;
    VkFlags      framebufferColorSampleCounts;
    VkFlags      framebufferDepthSampleCounts;
    VkFlags      framebufferStencilSampleCounts;
    VkFlags      framebufferNoAttachmentsSampleCounts;
    uint32_t     maxColorAttachments;
    VkFlags      sampledImageColorSampleCounts;
    VkFlags      sampledImageIntegerSampleCounts;
    VkFlags      sampledImageDepthSampleCounts;
    VkFlags      sampledImageStencilSampleCounts;
    VkFlags      storageImageSampleCounts;
    uint32_t     maxSampleMaskWords;
    VkBool32     timestampComputeAndGraphics;
    float        timestampPeriod;
    uint32_t     maxClipDistances;
    uint32_t     maxCullDistances;
    uint32_t     maxCombinedClipAndCullDistances;
    uint32_t     discreteQueuePriorities;
    float        pointSizeRange[2];
    float        lineWidthRange[2];
    float        pointSizeGranularity;
    float        lineWidthGranularity;
    VkBool32     strictLines;
    VkBool32     standardSampleLocations;
    VkDeviceSize optimalBufferCopyOffsetAlignment;
    VkDeviceSize optimalBufferCopyRowPitchAlignment;
    VkDeviceSize nonCoherentAtomSize;
} VkPhysicalDeviceLimits;

typedef struct {
    VkBool32 residencyStandard2DBlockShape;
    VkBool32 residencyStandard2DMultisampleBlockShape;
    VkBool32 residencyStandard3DBlockShape;
    VkBool32 residencyAlignedMipSize;
    VkBool32 residencyNonResidentStrict;
} VkPhysicalDeviceSparseProperties;

typedef struct {
    uint32_t                           apiVersion;
    uint32_t                           driverVersion;
    uint32_t                           vendorID;
    uint32_t                           deviceID;
    VkPhysicalDeviceType               deviceType;
    char                               deviceName[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
    uint8_t                            pipelineCacheUUID[VK_UUID_SIZE];
    VkPhysicalDeviceLimits             limits;
    VkPhysicalDeviceSparseProperties   sparseProperties;
} VkPhysicalDeviceProperties;

typedef struct {
    VkStructureType            sType;
    void                      *pNext;
    VkPhysicalDeviceProperties properties;
} VkPhysicalDeviceProperties2;

typedef struct {
    VkStructureType sType;
    void           *pNext;
    uint32_t        subgroupSize;
    VkFlags         supportedStages;
    VkFlags         supportedOperations;
    VkBool32        quadOperationsInAllStages;
} VkPhysicalDeviceSubgroupProperties;

typedef struct {
    VkStructureType sType;
    void           *pNext;
    uint32_t        pciDomain;
    uint32_t        pciBus;
    uint32_t        pciDevice;
    uint32_t        pciFunction;
} VkPhysicalDevicePCIBusInfoPropertiesEXT;

typedef struct {
    VkStructureType sType;
    void           *pNext;
    VkFlags         shaderCoreFeatures;
    uint32_t        activeComputeUnitCount;
} VkPhysicalDeviceShaderCoreProperties2AMD;

typedef struct {
    VkFlags    queueFlags;
    uint32_t   queueCount;
    uint32_t   timestampValidBits;
    VkExtent3D minImageTransferGranularity;
} VkQueueFamilyProperties;

typedef struct {
    VkFlags  propertyFlags;
    uint32_t heapIndex;
} VkMemoryType;

typedef struct {
    VkDeviceSize size;
    VkFlags      flags;
} VkMemoryHeap;

typedef struct {
    uint32_t     memoryTypeCount;
    VkMemoryType memoryTypes[VK_MAX_MEMORY_TYPES];
    uint32_t     memoryHeapCount;
    VkMemoryHeap memoryHeaps[VK_MAX_MEMORY_HEAPS];
} VkPhysicalDeviceMemoryProperties;

typedef struct {
    VkBool32 robustBufferAccess;
    VkBool32 fullDrawIndexUint32;
    VkBool32 imageCubeArray;
    VkBool32 independentBlend;
    VkBool32 geometryShader;
    VkBool32 tessellationShader;
    VkBool32 sampleRateShading;
    VkBool32 dualSrcBlend;
    VkBool32 logicOp;
    VkBool32 multiDrawIndirect;
    VkBool32 drawIndirectFirstInstance;
    VkBool32 depthClamp;
    VkBool32 depthBiasClamp;
    VkBool32 fillModeNonSolid;
    VkBool32 depthBounds;
    VkBool32 wideLines;
    VkBool32 largePoints;
    VkBool32 alphaToOne;
    VkBool32 multiViewport;
    VkBool32 samplerAnisotropy;
    VkBool32 textureCompressionETC2;
    VkBool32 textureCompressionASTC_LDR;
    VkBool32 textureCompressionBC;
    VkBool32 occlusionQueryPrecise;
    VkBool32 pipelineStatisticsQuery;
    VkBool32 vertexPipelineStoresAndAtomics;
    VkBool32 fragmentStoresAndAtomics;
    VkBool32 shaderTessellationAndGeometryPointSize;
    VkBool32 shaderImageGatherExtended;
    VkBool32 shaderStorageImageExtendedFormats;
    VkBool32 shaderStorageImageMultisample;
    VkBool32 shaderStorageImageReadWithoutFormat;
    VkBool32 shaderStorageImageWriteWithoutFormat;
    VkBool32 shaderUniformBufferArrayDynamicIndexing;
    VkBool32 shaderSampledImageArrayDynamicIndexing;
    VkBool32 shaderStorageBufferArrayDynamicIndexing;
    VkBool32 shaderStorageImageArrayDynamicIndexing;
    VkBool32 shaderClipDistance;
    VkBool32 shaderCullDistance;
    VkBool32 shaderFloat64;
    VkBool32 shaderInt64;
    VkBool32 shaderInt16;
    VkBool32 shaderResourceResidency;
    VkBool32 shaderResourceMinLod;
    VkBool32 sparseBinding;
    VkBool32 sparseResidencyBuffer;
    VkBool32 sparseResidencyImage2D;
    VkBool32 sparseResidencyImage3D;
    VkBool32 sparseResidency2Samples;
    VkBool32 sparseResidency4Samples;
    VkBool32 sparseResidency8Samples;
    VkBool32 sparseResidency16Samples;
    VkBool32 sparseResidencyAliased;
    VkBool32 variableMultisampleRate;
    VkBool32 inheritedQueries;
} VkPhysicalDeviceFeatures;

_Static_assert(sizeof(VkPhysicalDeviceFeatures) == 220u, "VkPhysicalDeviceFeatures size mismatch");
_Static_assert(offsetof(VkPhysicalDeviceFeatures, shaderInt64) == 160u, "shaderInt64 offset mismatch");

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
    uint32_t        queueCount;
    const float    *pQueuePriorities;
} VkDeviceQueueCreateInfo;

typedef struct {
    VkStructureType                 sType;
    const void                     *pNext;
    VkFlags                         flags;
    uint32_t                        queueCreateInfoCount;
    const VkDeviceQueueCreateInfo  *pQueueCreateInfos;
    uint32_t                        enabledLayerCount;
    const char *const              *ppEnabledLayerNames;
    uint32_t                        enabledExtensionCount;
    const char *const              *ppEnabledExtensionNames;
    const VkPhysicalDeviceFeatures *pEnabledFeatures;
} VkDeviceCreateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    VkDeviceSize    size;
    VkFlags         usage;
    VkSharingMode   sharingMode;
    uint32_t        queueFamilyIndexCount;
    const uint32_t *pQueueFamilyIndices;
} VkBufferCreateInfo;

typedef struct {
    VkDeviceSize size;
    VkDeviceSize alignment;
    uint32_t     memoryTypeBits;
} VkMemoryRequirements;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceSize    allocationSize;
    uint32_t        memoryTypeIndex;
} VkMemoryAllocateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    size_t          codeSize;
    const uint32_t *pCode;
} VkShaderModuleCreateInfo;

typedef struct {
    uint32_t constantID;
    uint32_t offset;
    size_t   size;
} VkSpecializationMapEntry;

typedef struct {
    uint32_t                        mapEntryCount;
    const VkSpecializationMapEntry *pMapEntries;
    size_t                          dataSize;
    const void                     *pData;
} VkSpecializationInfo;

typedef struct {
    VkStructureType             sType;
    const void                 *pNext;
    VkFlags                     flags;
    VkFlags                     stage;
    VkShaderModule              module;
    const char                 *pName;
    const VkSpecializationInfo *pSpecializationInfo;
} VkPipelineShaderStageCreateInfo;

typedef struct {
    uint32_t         binding;
    VkDescriptorType descriptorType;
    uint32_t         descriptorCount;
    VkFlags          stageFlags;
    const VkSampler *pImmutableSamplers;
} VkDescriptorSetLayoutBinding;

typedef struct {
    VkStructureType                     sType;
    const void                         *pNext;
    VkFlags                             flags;
    uint32_t                            bindingCount;
    const VkDescriptorSetLayoutBinding *pBindings;
} VkDescriptorSetLayoutCreateInfo;

typedef struct {
    VkFlags  stageFlags;
    uint32_t offset;
    uint32_t size;
} VkPushConstantRange;

typedef struct {
    VkStructureType              sType;
    const void                  *pNext;
    VkFlags                      flags;
    uint32_t                     setLayoutCount;
    const VkDescriptorSetLayout *pSetLayouts;
    uint32_t                     pushConstantRangeCount;
    const VkPushConstantRange   *pPushConstantRanges;
} VkPipelineLayoutCreateInfo;

typedef struct {
    VkStructureType                 sType;
    const void                     *pNext;
    VkFlags                         flags;
    VkPipelineShaderStageCreateInfo stage;
    VkPipelineLayout                layout;
    VkPipeline                      basePipelineHandle;
    int32_t                         basePipelineIndex;
} VkComputePipelineCreateInfo;

typedef struct {
    VkDescriptorType type;
    uint32_t         descriptorCount;
} VkDescriptorPoolSize;

typedef struct {
    VkStructureType             sType;
    const void                 *pNext;
    VkFlags                     flags;
    uint32_t                    maxSets;
    uint32_t                    poolSizeCount;
    const VkDescriptorPoolSize *pPoolSizes;
} VkDescriptorPoolCreateInfo;

typedef struct {
    VkStructureType              sType;
    const void                  *pNext;
    VkDescriptorPool             descriptorPool;
    uint32_t                     descriptorSetCount;
    const VkDescriptorSetLayout *pSetLayouts;
} VkDescriptorSetAllocateInfo;

typedef struct {
    VkBuffer     buffer;
    VkDeviceSize offset;
    VkDeviceSize range;
} VkDescriptorBufferInfo;

typedef struct {
    VkStructureType               sType;
    const void                   *pNext;
    VkDescriptorSet               dstSet;
    uint32_t                      dstBinding;
    uint32_t                      dstArrayElement;
    uint32_t                      descriptorCount;
    VkDescriptorType              descriptorType;
    const void                   *pImageInfo;
    const VkDescriptorBufferInfo *pBufferInfo;
    const void                   *pTexelBufferView;
} VkWriteDescriptorSet;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    uint32_t        queueFamilyIndex;
} VkCommandPoolCreateInfo;

typedef struct {
    VkStructureType      sType;
    const void          *pNext;
    VkCommandPool        commandPool;
    VkCommandBufferLevel level;
    uint32_t             commandBufferCount;
} VkCommandBufferAllocateInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
    const void     *pInheritanceInfo;
} VkCommandBufferBeginInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         srcAccessMask;
    VkFlags         dstAccessMask;
} VkMemoryBarrier;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         srcAccessMask;
    VkFlags         dstAccessMask;
    uint32_t        srcQueueFamilyIndex;
    uint32_t        dstQueueFamilyIndex;
    VkBuffer        buffer;
    VkDeviceSize    offset;
    VkDeviceSize    size;
} VkBufferMemoryBarrier;

typedef struct {
    VkDeviceSize srcOffset;
    VkDeviceSize dstOffset;
    VkDeviceSize size;
} VkBufferCopy;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkFlags         flags;
} VkFenceCreateInfo;

typedef struct {
    VkStructureType        sType;
    const void            *pNext;
    uint32_t               waitSemaphoreCount;
    const VkSemaphore     *pWaitSemaphores;
    const VkFlags         *pWaitDstStageMask;
    uint32_t               commandBufferCount;
    const VkCommandBuffer *pCommandBuffers;
    uint32_t               signalSemaphoreCount;
    const VkSemaphore     *pSignalSemaphores;
} VkSubmitInfo;

typedef struct {
    VkStructureType sType;
    const void     *pNext;
    VkDeviceMemory  memory;
    VkDeviceSize    offset;
    VkDeviceSize    size;
} VkMappedMemoryRange;

#if defined(__LP64__) || defined(_WIN64) || defined(__x86_64__) || defined(__aarch64__) || defined(_M_X64) || defined(_M_ARM64)
_Static_assert(sizeof(VkPhysicalDeviceProperties) == 824u, "VkPhysicalDeviceProperties 64-bit ABI size mismatch");
_Static_assert(sizeof(VkPhysicalDeviceMemoryProperties) == 520u, "VkPhysicalDeviceMemoryProperties 64-bit ABI size mismatch");
#endif

/* ==================== Function Pointer Typedefs ==================== */

typedef void (KNG_VKAPI_PTR *PFN_vkVoidFunction)(void);

typedef PFN_vkVoidFunction (KNG_VKAPI_PTR *PFN_vkGetInstanceProcAddr)(VkInstance instance, const char *pName);
typedef PFN_vkVoidFunction (KNG_VKAPI_PTR *PFN_vkGetDeviceProcAddr)(VkDevice device, const char *pName);

typedef VkResult (KNG_VKAPI_PTR *PFN_vkEnumerateInstanceVersion)(uint32_t *pApiVersion);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkEnumerateInstanceExtensionProperties)(const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateInstance)(const VkInstanceCreateInfo *pCreateInfo, const void *pAllocator, VkInstance *pInstance);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyInstance)(VkInstance instance, const void *pAllocator);

typedef VkResult (KNG_VKAPI_PTR *PFN_vkEnumeratePhysicalDevices)(VkInstance instance, uint32_t *pPhysicalDeviceCount, VkPhysicalDevice *pPhysicalDevices);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetPhysicalDeviceFeatures)(VkPhysicalDevice physicalDevice, VkPhysicalDeviceFeatures *pFeatures);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties)(VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties *pProperties);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetPhysicalDeviceProperties2)(VkPhysicalDevice physicalDevice, VkPhysicalDeviceProperties2 *pProperties);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetPhysicalDeviceMemoryProperties)(VkPhysicalDevice physicalDevice, VkPhysicalDeviceMemoryProperties *pMemoryProperties);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetPhysicalDeviceQueueFamilyProperties)(VkPhysicalDevice physicalDevice, uint32_t *pQueueFamilyPropertyCount, VkQueueFamilyProperties *pQueueFamilyProperties);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkEnumerateDeviceExtensionProperties)(VkPhysicalDevice physicalDevice, const char *pLayerName, uint32_t *pPropertyCount, VkExtensionProperties *pProperties);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateDevice)(VkPhysicalDevice physicalDevice, const VkDeviceCreateInfo *pCreateInfo, const void *pAllocator, VkDevice *pDevice);

typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyDevice)(VkDevice device, const void *pAllocator);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetDeviceQueue)(VkDevice device, uint32_t queueFamilyIndex, uint32_t queueIndex, VkQueue *pQueue);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateBuffer)(VkDevice device, const VkBufferCreateInfo *pCreateInfo, const void *pAllocator, VkBuffer *pBuffer);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyBuffer)(VkDevice device, VkBuffer buffer, const void *pAllocator);
typedef void     (KNG_VKAPI_PTR *PFN_vkGetBufferMemoryRequirements)(VkDevice device, VkBuffer buffer, VkMemoryRequirements *pMemoryRequirements);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkAllocateMemory)(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo, const void *pAllocator, VkDeviceMemory *pMemory);
typedef void     (KNG_VKAPI_PTR *PFN_vkFreeMemory)(VkDevice device, VkDeviceMemory memory, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkBindBufferMemory)(VkDevice device, VkBuffer buffer, VkDeviceMemory memory, VkDeviceSize memoryOffset);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkMapMemory)(VkDevice device, VkDeviceMemory memory, VkDeviceSize offset, VkDeviceSize size, VkFlags flags, void **ppData);
typedef void     (KNG_VKAPI_PTR *PFN_vkUnmapMemory)(VkDevice device, VkDeviceMemory memory);

typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateShaderModule)(VkDevice device, const VkShaderModuleCreateInfo *pCreateInfo, const void *pAllocator, VkShaderModule *pShaderModule);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyShaderModule)(VkDevice device, VkShaderModule shaderModule, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateDescriptorSetLayout)(VkDevice device, const VkDescriptorSetLayoutCreateInfo *pCreateInfo, const void *pAllocator, VkDescriptorSetLayout *pSetLayout);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyDescriptorSetLayout)(VkDevice device, VkDescriptorSetLayout descriptorSetLayout, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreatePipelineLayout)(VkDevice device, const VkPipelineLayoutCreateInfo *pCreateInfo, const void *pAllocator, VkPipelineLayout *pPipelineLayout);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyPipelineLayout)(VkDevice device, VkPipelineLayout pipelineLayout, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateComputePipelines)(VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount, const VkComputePipelineCreateInfo *pCreateInfos, const void *pAllocator, VkPipeline *pPipelines);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyPipeline)(VkDevice device, VkPipeline pipeline, const void *pAllocator);

typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateDescriptorPool)(VkDevice device, const VkDescriptorPoolCreateInfo *pCreateInfo, const void *pAllocator, VkDescriptorPool *pDescriptorPool);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyDescriptorPool)(VkDevice device, VkDescriptorPool descriptorPool, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkAllocateDescriptorSets)(VkDevice device, const VkDescriptorSetAllocateInfo *pAllocateInfo, VkDescriptorSet *pDescriptorSets);
typedef void     (KNG_VKAPI_PTR *PFN_vkUpdateDescriptorSets)(VkDevice device, uint32_t descriptorWriteCount, const VkWriteDescriptorSet *pDescriptorWrites, uint32_t descriptorCopyCount, const void *pDescriptorCopies);

typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateCommandPool)(VkDevice device, const VkCommandPoolCreateInfo *pCreateInfo, const void *pAllocator, VkCommandPool *pCommandPool);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyCommandPool)(VkDevice device, VkCommandPool commandPool, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkAllocateCommandBuffers)(VkDevice device, const VkCommandBufferAllocateInfo *pAllocateInfo, VkCommandBuffer *pCommandBuffers);
typedef void     (KNG_VKAPI_PTR *PFN_vkFreeCommandBuffers)(VkDevice device, VkCommandPool commandPool, uint32_t commandBufferCount, const VkCommandBuffer *pCommandBuffers);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkResetCommandBuffer)(VkCommandBuffer commandBuffer, VkFlags flags);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkBeginCommandBuffer)(VkCommandBuffer commandBuffer, const VkCommandBufferBeginInfo *pBeginInfo);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkEndCommandBuffer)(VkCommandBuffer commandBuffer);

typedef void     (KNG_VKAPI_PTR *PFN_vkCmdBindPipeline)(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipeline pipeline);
typedef void     (KNG_VKAPI_PTR *PFN_vkCmdBindDescriptorSets)(VkCommandBuffer commandBuffer, VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout, uint32_t firstSet, uint32_t descriptorSetCount, const VkDescriptorSet *pDescriptorSets, uint32_t dynamicOffsetCount, const uint32_t *pDynamicOffsets);
typedef void     (KNG_VKAPI_PTR *PFN_vkCmdPushConstants)(VkCommandBuffer commandBuffer, VkPipelineLayout layout, VkFlags stageFlags, uint32_t offset, uint32_t size, const void *pValues);
typedef void     (KNG_VKAPI_PTR *PFN_vkCmdDispatch)(VkCommandBuffer commandBuffer, uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ);
typedef void     (KNG_VKAPI_PTR *PFN_vkCmdCopyBuffer)(VkCommandBuffer commandBuffer, VkBuffer srcBuffer, VkBuffer dstBuffer, uint32_t regionCount, const VkBufferCopy *pRegions);
typedef void     (KNG_VKAPI_PTR *PFN_vkCmdFillBuffer)(VkCommandBuffer commandBuffer, VkBuffer dstBuffer, VkDeviceSize dstOffset, VkDeviceSize size, uint32_t data);
typedef void     (KNG_VKAPI_PTR *PFN_vkCmdPipelineBarrier)(VkCommandBuffer commandBuffer, VkFlags srcStageMask, VkFlags dstStageMask, VkFlags dependencyFlags, uint32_t memoryBarrierCount, const VkMemoryBarrier *pMemoryBarriers, uint32_t bufferMemoryBarrierCount, const VkBufferMemoryBarrier *pBufferMemoryBarriers, uint32_t imageMemoryBarrierCount, const void *pImageMemoryBarriers);

typedef VkResult (KNG_VKAPI_PTR *PFN_vkCreateFence)(VkDevice device, const VkFenceCreateInfo *pCreateInfo, const void *pAllocator, VkFence *pFence);
typedef void     (KNG_VKAPI_PTR *PFN_vkDestroyFence)(VkDevice device, VkFence fence, const void *pAllocator);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkResetFences)(VkDevice device, uint32_t fenceCount, const VkFence *pFences);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkWaitForFences)(VkDevice device, uint32_t fenceCount, const VkFence *pFences, VkBool32 waitAll, uint64_t timeout);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkQueueSubmit)(VkQueue queue, uint32_t submitCount, const VkSubmitInfo *pSubmits, VkFence fence);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkQueueWaitIdle)(VkQueue queue);
typedef VkResult (KNG_VKAPI_PTR *PFN_vkDeviceWaitIdle)(VkDevice device);

/* ==================== Loader Structs & Helpers ==================== */

typedef struct {
    void *lib_handle;

    /* Global */
    PFN_vkGetInstanceProcAddr                  get_instance_proc_addr;
    PFN_vkEnumerateInstanceVersion             enumerate_instance_version;
    PFN_vkEnumerateInstanceExtensionProperties enumerate_instance_extension_properties;
    PFN_vkCreateInstance                       create_instance;

    /* Instance */
    PFN_vkDestroyInstance                        destroy_instance;
    PFN_vkEnumeratePhysicalDevices             enumerate_physical_devices;
    PFN_vkGetPhysicalDeviceFeatures            get_physical_device_features;
    PFN_vkGetPhysicalDeviceProperties            get_physical_device_properties;
    PFN_vkGetPhysicalDeviceProperties2           get_physical_device_properties2;
    PFN_vkGetPhysicalDeviceMemoryProperties      get_physical_device_memory_properties;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_physical_device_queue_family_properties;
    PFN_vkEnumerateDeviceExtensionProperties     enumerate_device_extension_properties;
    PFN_vkCreateDevice                           create_device;
    PFN_vkGetDeviceProcAddr                      get_device_proc_addr;
} kng_vk_instance_fn_t;

typedef struct {
    PFN_vkDestroyDevice                destroy_device;
    PFN_vkGetDeviceQueue               get_device_queue;
    PFN_vkCreateBuffer                 create_buffer;
    PFN_vkDestroyBuffer                destroy_buffer;
    PFN_vkGetBufferMemoryRequirements  get_buffer_memory_requirements;
    PFN_vkAllocateMemory               allocate_memory;
    PFN_vkFreeMemory                   free_memory;
    PFN_vkBindBufferMemory             bind_buffer_memory;
    PFN_vkMapMemory                    map_memory;
    PFN_vkUnmapMemory                  unmap_memory;
    PFN_vkCreateShaderModule           create_shader_module;
    PFN_vkDestroyShaderModule          destroy_shader_module;
    PFN_vkCreateDescriptorSetLayout    create_descriptor_set_layout;
    PFN_vkDestroyDescriptorSetLayout   destroy_descriptor_set_layout;
    PFN_vkCreatePipelineLayout         create_pipeline_layout;
    PFN_vkDestroyPipelineLayout        destroy_pipeline_layout;
    PFN_vkCreateComputePipelines       create_compute_pipelines;
    PFN_vkDestroyPipeline              destroy_pipeline;
    PFN_vkCreateDescriptorPool         create_descriptor_pool;
    PFN_vkDestroyDescriptorPool        destroy_descriptor_pool;
    PFN_vkAllocateDescriptorSets       allocate_descriptor_sets;
    PFN_vkUpdateDescriptorSets         update_descriptor_sets;
    PFN_vkCreateCommandPool            create_command_pool;
    PFN_vkDestroyCommandPool           destroy_command_pool;
    PFN_vkAllocateCommandBuffers       allocate_command_buffers;
    PFN_vkFreeCommandBuffers           free_command_buffers;
    PFN_vkResetCommandBuffer           reset_command_buffer;
    PFN_vkBeginCommandBuffer           begin_command_buffer;
    PFN_vkEndCommandBuffer             end_command_buffer;
    PFN_vkCmdBindPipeline              cmd_bind_pipeline;
    PFN_vkCmdBindDescriptorSets        cmd_bind_descriptor_sets;
    PFN_vkCmdPushConstants             cmd_push_constants;
    PFN_vkCmdDispatch                  cmd_dispatch;
    PFN_vkCmdCopyBuffer                cmd_copy_buffer;
    PFN_vkCmdFillBuffer                cmd_fill_buffer;
    PFN_vkCmdPipelineBarrier           cmd_pipeline_barrier;
    PFN_vkCreateFence                  create_fence;
    PFN_vkDestroyFence                 destroy_fence;
    PFN_vkResetFences                  reset_fences;
    PFN_vkWaitForFences                wait_for_fences;
    PFN_vkQueueSubmit                  queue_submit;
    PFN_vkQueueWaitIdle                queue_wait_idle;
    PFN_vkDeviceWaitIdle               device_wait_idle;
} kng_vk_device_fn_t;

static inline void kng_vk_unload(kng_vk_instance_fn_t *fn) {
    if (!fn || !fn->lib_handle) return;
#if defined(_WIN32)
    FreeLibrary((HMODULE)fn->lib_handle);
#else
    dlclose(fn->lib_handle);
#endif
    memset(fn, 0, sizeof(*fn));
}

static inline bool kng_vk_load_global(kng_vk_instance_fn_t *fn) {
    if (!fn) return false;
    memset(fn, 0, sizeof(*fn));

    void *lib = NULL;
#if defined(_WIN32)
    lib = (void *)LoadLibraryExA("vulkan-1.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!lib) {
        lib = (void *)LoadLibraryA("vulkan-1.dll");
    }
#elif defined(__APPLE__)
    static const char *const VK_LIBS[] = {
        "libvulkan.1.dylib",
        "/opt/homebrew/lib/libMoltenVK.dylib",
        "/usr/local/lib/libMoltenVK.dylib",
        "libMoltenVK.dylib",
        NULL
    };
    for (int i = 0; VK_LIBS[i] && !lib; ++i) {
        lib = dlopen(VK_LIBS[i], RTLD_LAZY | RTLD_LOCAL);
    }
#else
    static const char *const VK_LIBS[] = {
        "libvulkan.so.1",
        "libvulkan.so",
        NULL
    };
    for (int i = 0; VK_LIBS[i] && !lib; ++i) {
        lib = dlopen(VK_LIBS[i], RTLD_LAZY | RTLD_LOCAL);
    }
#endif
    if (!lib) return false;
    fn->lib_handle = lib;

#if defined(_WIN32)
    FARPROC sym = GetProcAddress((HMODULE)lib, "vkGetInstanceProcAddr");
    if (!sym) {
        kng_vk_unload(fn);
        return false;
    }
    memcpy(&fn->get_instance_proc_addr, &sym, sizeof(fn->get_instance_proc_addr));
#else
    void *sym = dlsym(lib, "vkGetInstanceProcAddr");
    if (!sym) {
        kng_vk_unload(fn);
        return false;
    }
    memcpy(&fn->get_instance_proc_addr, &sym, sizeof(fn->get_instance_proc_addr));
#endif

    PFN_vkVoidFunction p = NULL;
    p = fn->get_instance_proc_addr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
    memcpy(&fn->enumerate_instance_version, &p, sizeof(p));

    p = fn->get_instance_proc_addr(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    memcpy(&fn->enumerate_instance_extension_properties, &p, sizeof(p));

    p = fn->get_instance_proc_addr(VK_NULL_HANDLE, "vkCreateInstance");
    memcpy(&fn->create_instance, &p, sizeof(p));

    if (!fn->create_instance || !fn->enumerate_instance_extension_properties) {
        kng_vk_unload(fn);
        return false;
    }
    return true;
}

static inline bool kng_vk_load_instance(kng_vk_instance_fn_t *fn, VkInstance inst) {
    if (!fn || !fn->get_instance_proc_addr || !inst) return false;
#define KNG_VK_LOAD_INST(field, sym_name)                                     \
    do {                                                                      \
        PFN_vkVoidFunction _p = fn->get_instance_proc_addr(inst, (sym_name)); \
        memcpy(&fn->field, &_p, sizeof(_p));                                  \
    } while (0)

    KNG_VK_LOAD_INST(destroy_instance,                        "vkDestroyInstance");
    KNG_VK_LOAD_INST(enumerate_physical_devices,              "vkEnumeratePhysicalDevices");
    KNG_VK_LOAD_INST(get_physical_device_features,            "vkGetPhysicalDeviceFeatures");
    KNG_VK_LOAD_INST(get_physical_device_properties,          "vkGetPhysicalDeviceProperties");
    KNG_VK_LOAD_INST(get_physical_device_properties2,         "vkGetPhysicalDeviceProperties2");
    if (!fn->get_physical_device_properties2) {
        KNG_VK_LOAD_INST(get_physical_device_properties2,     "vkGetPhysicalDeviceProperties2KHR");
    }
    KNG_VK_LOAD_INST(get_physical_device_memory_properties,   "vkGetPhysicalDeviceMemoryProperties");
    KNG_VK_LOAD_INST(get_physical_device_queue_family_properties, "vkGetPhysicalDeviceQueueFamilyProperties");
    KNG_VK_LOAD_INST(enumerate_device_extension_properties,   "vkEnumerateDeviceExtensionProperties");
    KNG_VK_LOAD_INST(create_device,                           "vkCreateDevice");
    KNG_VK_LOAD_INST(get_device_proc_addr,                    "vkGetDeviceProcAddr");
#undef KNG_VK_LOAD_INST

    return fn->destroy_instance &&
           fn->enumerate_physical_devices &&
           fn->get_physical_device_properties &&
           fn->get_physical_device_memory_properties &&
           fn->get_physical_device_queue_family_properties &&
           fn->enumerate_device_extension_properties &&
           fn->create_device &&
           fn->get_device_proc_addr;
}

static inline bool kng_vk_load_device(
    const kng_vk_instance_fn_t *inst_fn,
    VkDevice dev,
    kng_vk_device_fn_t *out
) {
    if (!inst_fn || !inst_fn->get_device_proc_addr || !dev || !out) return false;
    memset(out, 0, sizeof(*out));
#define KNG_VK_LOAD_DEV(field, sym_name)                                     \
    do {                                                                     \
        PFN_vkVoidFunction _p = inst_fn->get_device_proc_addr(dev, (sym_name)); \
        if (!_p) return false;                                               \
        memcpy(&out->field, &_p, sizeof(_p));                                \
    } while (0)

    KNG_VK_LOAD_DEV(destroy_device,               "vkDestroyDevice");
    KNG_VK_LOAD_DEV(get_device_queue,             "vkGetDeviceQueue");
    KNG_VK_LOAD_DEV(create_buffer,                "vkCreateBuffer");
    KNG_VK_LOAD_DEV(destroy_buffer,               "vkDestroyBuffer");
    KNG_VK_LOAD_DEV(get_buffer_memory_requirements, "vkGetBufferMemoryRequirements");
    KNG_VK_LOAD_DEV(allocate_memory,              "vkAllocateMemory");
    KNG_VK_LOAD_DEV(free_memory,                  "vkFreeMemory");
    KNG_VK_LOAD_DEV(bind_buffer_memory,           "vkBindBufferMemory");
    KNG_VK_LOAD_DEV(map_memory,                   "vkMapMemory");
    KNG_VK_LOAD_DEV(unmap_memory,                 "vkUnmapMemory");
    KNG_VK_LOAD_DEV(create_shader_module,         "vkCreateShaderModule");
    KNG_VK_LOAD_DEV(destroy_shader_module,        "vkDestroyShaderModule");
    KNG_VK_LOAD_DEV(create_descriptor_set_layout, "vkCreateDescriptorSetLayout");
    KNG_VK_LOAD_DEV(destroy_descriptor_set_layout,"vkDestroyDescriptorSetLayout");
    KNG_VK_LOAD_DEV(create_pipeline_layout,       "vkCreatePipelineLayout");
    KNG_VK_LOAD_DEV(destroy_pipeline_layout,      "vkDestroyPipelineLayout");
    KNG_VK_LOAD_DEV(create_compute_pipelines,     "vkCreateComputePipelines");
    KNG_VK_LOAD_DEV(destroy_pipeline,             "vkDestroyPipeline");
    KNG_VK_LOAD_DEV(create_descriptor_pool,       "vkCreateDescriptorPool");
    KNG_VK_LOAD_DEV(destroy_descriptor_pool,      "vkDestroyDescriptorPool");
    KNG_VK_LOAD_DEV(allocate_descriptor_sets,     "vkAllocateDescriptorSets");
    KNG_VK_LOAD_DEV(update_descriptor_sets,       "vkUpdateDescriptorSets");
    KNG_VK_LOAD_DEV(create_command_pool,          "vkCreateCommandPool");
    KNG_VK_LOAD_DEV(destroy_command_pool,         "vkDestroyCommandPool");
    KNG_VK_LOAD_DEV(allocate_command_buffers,     "vkAllocateCommandBuffers");
    KNG_VK_LOAD_DEV(free_command_buffers,         "vkFreeCommandBuffers");
    KNG_VK_LOAD_DEV(reset_command_buffer,         "vkResetCommandBuffer");
    KNG_VK_LOAD_DEV(begin_command_buffer,         "vkBeginCommandBuffer");
    KNG_VK_LOAD_DEV(end_command_buffer,           "vkEndCommandBuffer");
    KNG_VK_LOAD_DEV(cmd_bind_pipeline,            "vkCmdBindPipeline");
    KNG_VK_LOAD_DEV(cmd_bind_descriptor_sets,     "vkCmdBindDescriptorSets");
    KNG_VK_LOAD_DEV(cmd_push_constants,           "vkCmdPushConstants");
    KNG_VK_LOAD_DEV(cmd_dispatch,                 "vkCmdDispatch");
    KNG_VK_LOAD_DEV(cmd_copy_buffer,              "vkCmdCopyBuffer");
    KNG_VK_LOAD_DEV(cmd_fill_buffer,              "vkCmdFillBuffer");
    KNG_VK_LOAD_DEV(cmd_pipeline_barrier,         "vkCmdPipelineBarrier");
    KNG_VK_LOAD_DEV(create_fence,                 "vkCreateFence");
    KNG_VK_LOAD_DEV(destroy_fence,                "vkDestroyFence");
    KNG_VK_LOAD_DEV(reset_fences,                 "vkResetFences");
    KNG_VK_LOAD_DEV(wait_for_fences,              "vkWaitForFences");
    KNG_VK_LOAD_DEV(queue_submit,                 "vkQueueSubmit");
    KNG_VK_LOAD_DEV(queue_wait_idle,              "vkQueueWaitIdle");
    KNG_VK_LOAD_DEV(device_wait_idle,             "vkDeviceWaitIdle");
#undef KNG_VK_LOAD_DEV
    return true;
}

#ifdef __cplusplus
}
#endif

#endif /* KNG_VULKAN_LOADER_H */
