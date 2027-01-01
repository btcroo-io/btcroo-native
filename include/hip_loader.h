#ifndef KNG_HIP_LOADER_H
#define KNG_HIP_LOADER_H

/* ============================================================================
 * Zero-SDK Dynamic HIP Runtime Loader (`include/hip_loader.h`)
 *   - Windows: LoadLibraryExA("amdhip64_7.dll" -> "amdhip64_6.dll" -> "amdhip64.dll", LOAD_LIBRARY_SEARCH_SYSTEM32)
 *   - Linux:   dlopen("libamdhip64.so.7" -> "libamdhip64.so.6" -> "libamdhip64.so")
 *   - macOS:   safe stub returning false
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
#elif !defined(__APPLE__)
#  include <dlfcn.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef int hipError_t;
typedef int hipDevice_t;
typedef void *hipDeviceptr_t;
typedef struct ihipModule_t *hipModule_t;
typedef struct ihipModuleSymbol_t *hipFunction_t;
typedef struct ihipStream_t *hipStream_t;

#define hipSuccess           0
#define hipHostMallocDefault 0u

/* Exact verified ROCm 6.5 hipDeviceAttribute_t enum IDs */
typedef enum {
    hipDeviceAttributeL2CacheSize             = 19,
    hipDeviceAttributeComputeCapabilityMajor  = 23,
    hipDeviceAttributeMaxThreadsPerBlock      = 56,
    hipDeviceAttributeComputeCapabilityMinor  = 61,
    hipDeviceAttributeMultiprocessorCount     = 63,
    hipDeviceAttributePciBusId                = 67,
    hipDeviceAttributePciDeviceId             = 68,
    hipDeviceAttributePciDomainId             = 69,
    hipDeviceAttributeMaxSharedMemoryPerBlock = 74,
    hipDeviceAttributeWarpSize                = 87
} hipDeviceAttribute_t;

typedef struct {
    void *lib_handle;

    hipError_t (*hipInit)(unsigned int flags);
    hipError_t (*hipGetDeviceCount)(int *count);
    hipError_t (*hipDeviceGetName)(char *name, int len, hipDevice_t device);
    hipError_t (*hipDeviceGetAttribute)(int *pi, hipDeviceAttribute_t attr, int deviceId);
    hipError_t (*hipDeviceGetPCIBusId)(char *pciBusId, int len, int device);
    hipError_t (*hipDeviceTotalMem)(size_t *bytes, hipDevice_t device);
    hipError_t (*hipSetDevice)(int deviceId);

    hipError_t (*hipMalloc)(void **ptr, size_t size);
    hipError_t (*hipFree)(void *ptr);
    hipError_t (*hipHostMalloc)(void **ptr, size_t size, unsigned int flags);
    hipError_t (*hipHostFree)(void *ptr);

    hipError_t (*hipMemcpyHtoD)(hipDeviceptr_t dst, const void *src, size_t sizeBytes);
    hipError_t (*hipMemcpyDtoH)(void *dst, hipDeviceptr_t src, size_t sizeBytes);
    hipError_t (*hipMemcpyHtoDAsync)(hipDeviceptr_t dst, const void *src, size_t sizeBytes, hipStream_t stream);
    hipError_t (*hipMemcpyDtoHAsync)(void *dst, hipDeviceptr_t src, size_t sizeBytes, hipStream_t stream);
    hipError_t (*hipMemsetD32Async)(hipDeviceptr_t dst, int value, size_t count, hipStream_t stream);

    hipError_t (*hipModuleLoadData)(hipModule_t *module, const void *image);
    hipError_t (*hipModuleUnload)(hipModule_t module);
    hipError_t (*hipModuleGetFunction)(hipFunction_t *function, hipModule_t module, const char *kname);
    hipError_t (*hipModuleLaunchKernel)(
        hipFunction_t f,
        unsigned int gridDimX,
        unsigned int gridDimY,
        unsigned int gridDimZ,
        unsigned int blockDimX,
        unsigned int blockDimY,
        unsigned int blockDimZ,
        unsigned int sharedMemBytes,
        hipStream_t stream,
        void **kernelParams,
        void **extra
    );

    hipError_t (*hipStreamCreate)(hipStream_t *stream);
    hipError_t (*hipStreamSynchronize)(hipStream_t stream);
    hipError_t (*hipStreamDestroy)(hipStream_t stream);
    hipError_t (*hipRuntimeGetVersion)(int *runtimeVersion);
} kng_hip_fn_t;

static inline void kng_hip_unload(kng_hip_fn_t *fn) {
    if (!fn) return;
#if defined(_WIN32)
    if (fn->lib_handle) {
        FreeLibrary((HMODULE)fn->lib_handle);
    }
#elif !defined(__APPLE__)
    if (fn->lib_handle) {
        dlclose(fn->lib_handle);
    }
#endif
    memset(fn, 0, sizeof(*fn));
}

static inline bool kng_hip_load(kng_hip_fn_t *fn) {
    if (!fn) return false;
    memset(fn, 0, sizeof(*fn));

#if defined(__APPLE__)
    return false;
#else
    void *lib = NULL;
#  if defined(_WIN32)
    static const char *const HIP_DLLS[] = {
        "amdhip64_7.dll",
        "amdhip64_6.dll",
        "amdhip64.dll",
        NULL
    };
    for (int i = 0; HIP_DLLS[i] && !lib; ++i) {
        lib = (void *)LoadLibraryExA(HIP_DLLS[i], NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
        if (!lib) {
            lib = (void *)LoadLibraryA(HIP_DLLS[i]);
        }
    }
#  else
    static const char *const HIP_LIBS[] = {
        "libamdhip64.so.7",
        "libamdhip64.so.6",
        "libamdhip64.so",
        NULL
    };
    for (int i = 0; HIP_LIBS[i] && !lib; ++i) {
        lib = dlopen(HIP_LIBS[i], RTLD_LAZY | RTLD_LOCAL);
    }
#  endif
    if (!lib) return false;
    fn->lib_handle = lib;

#  if defined(_WIN32)
#    define KNG_HIP_SYM(sym_name)                                                    \
        do {                                                                         \
            FARPROC p_ = GetProcAddress((HMODULE)lib, #sym_name);                    \
            if (!p_) {                                                               \
                kng_hip_unload(fn);                                                  \
                return false;                                                        \
            }                                                                        \
            memcpy(&fn->sym_name, &p_, sizeof(fn->sym_name));                        \
        } while (0)
#  else
#    define KNG_HIP_SYM(sym_name)                                                    \
        do {                                                                         \
            void *p_ = dlsym(lib, #sym_name);                                        \
            if (!p_) {                                                               \
                kng_hip_unload(fn);                                                  \
                return false;                                                        \
            }                                                                        \
            memcpy(&fn->sym_name, &p_, sizeof(fn->sym_name));                        \
        } while (0)
#  endif

    KNG_HIP_SYM(hipInit);
    KNG_HIP_SYM(hipGetDeviceCount);
    KNG_HIP_SYM(hipDeviceGetName);
    KNG_HIP_SYM(hipDeviceGetAttribute);
    KNG_HIP_SYM(hipDeviceGetPCIBusId);
    KNG_HIP_SYM(hipDeviceTotalMem);
    KNG_HIP_SYM(hipSetDevice);
    KNG_HIP_SYM(hipMalloc);
    KNG_HIP_SYM(hipFree);
    KNG_HIP_SYM(hipHostMalloc);
    KNG_HIP_SYM(hipHostFree);
    KNG_HIP_SYM(hipMemcpyHtoD);
    KNG_HIP_SYM(hipMemcpyDtoH);
    KNG_HIP_SYM(hipMemcpyHtoDAsync);
    KNG_HIP_SYM(hipMemcpyDtoHAsync);
    KNG_HIP_SYM(hipMemsetD32Async);
    KNG_HIP_SYM(hipModuleLoadData);
    KNG_HIP_SYM(hipModuleUnload);
    KNG_HIP_SYM(hipModuleGetFunction);
    KNG_HIP_SYM(hipModuleLaunchKernel);
    KNG_HIP_SYM(hipStreamCreate);
    KNG_HIP_SYM(hipStreamSynchronize);
    KNG_HIP_SYM(hipStreamDestroy);
    KNG_HIP_SYM(hipRuntimeGetVersion);

#  undef KNG_HIP_SYM
    return true;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* KNG_HIP_LOADER_H */
