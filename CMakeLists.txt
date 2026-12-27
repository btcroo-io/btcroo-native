cmake_minimum_required(VERSION 3.20)
project(btcroo_native LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:C>:/utf-8>)
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

option(KNG_ENABLE_CUDA "Build NVIDIA CUDA GPU backend (sm_61..sm_120)" ON)
option(KNG_ENABLE_CURL "Use libcurl on POSIX hosts (Windows uses WinHTTP)" ON)

if(APPLE)
    enable_language(OBJC)
    set(KNG_METAL_SOURCES src/metal_backend.m)
    set_source_files_properties(src/metal_backend.m PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    find_library(APPLE_METAL_FW Metal REQUIRED)
    find_library(APPLE_FOUNDATION_FW Foundation REQUIRED)
    set(KNG_METAL_LIBS ${APPLE_METAL_FW} ${APPLE_FOUNDATION_FW})
else()
    set(KNG_METAL_SOURCES src/metal_stub.c)
    set(KNG_METAL_LIBS)
endif()

set(KNG_CORE_SOURCES
    src/secp256k1_host.c
    src/btc_addr.c
    src/embedded_k13.c
    src/jump_table.c
    src/safety_nvml.c
    src/checkpoint.c
)
set_source_files_properties(src/embedded_k13.c PROPERTIES
    COMPILE_DEFINITIONS "KNG_EMBEDDED_K13_PATH=\"${CMAKE_CURRENT_SOURCE_DIR}/assets/sched_xiii_bal_7200_nb128.k13\""
)

set(KNG_CLIENT_SOURCES
    ${KNG_CORE_SOURCES}
    src/pool_client.c
    src/supervisor.c
    src/vulkan_backend.c
    src/hip_backend.c
    src/cpu_kangaroo.c
    src/webui_bridge.c
    ${KNG_METAL_SOURCES}
    src/p71_engine.c
    src/p71_main.c
    src/glv6_engine.c
    src/glv6_main.c
    src/main.c
)

if(NOT WIN32 AND KNG_ENABLE_CURL)
    find_package(CURL QUIET)
endif()

# Standalone host parity & safety verification binary (no CUDA required)
add_executable(verify_parity
    ${KNG_CORE_SOURCES}
    src/pool_client.c
    src/supervisor.c
    src/cpu_kangaroo.c
    src/webui_bridge.c
    ${KNG_METAL_SOURCES}
    src/bsgs_engine.c
    src/p71_engine.c
    src/glv6_engine.c
    src/verify_parity.c
)
target_include_directories(verify_parity PRIVATE include)
if(WIN32)
    target_link_libraries(verify_parity PRIVATE winhttp advapi32)
else()
    target_link_libraries(verify_parity PRIVATE m pthread ${KNG_METAL_LIBS})
    if(UNIX AND NOT APPLE)
        target_link_libraries(verify_parity PRIVATE dl)
    endif()
    if(KNG_ENABLE_CURL AND CURL_FOUND)
        target_compile_definitions(verify_parity PRIVATE KNG_USE_CURL=1)
        target_link_libraries(verify_parity PRIVATE CURL::libcurl)
    endif()
endif()
if(NOT MSVC)
    target_compile_options(verify_parity PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>)
endif()

# Standalone Sub-70-Bit BSGS Engine binary (btcroo-bsgs)
add_executable(btcroo-bsgs src/secp256k1_host.c src/bsgs_engine.c src/bsgs_main.c)
target_include_directories(btcroo-bsgs PRIVATE include)
if(NOT WIN32)
    target_link_libraries(btcroo-bsgs PRIVATE m pthread)
endif()
if(NOT MSVC)
    target_compile_options(btcroo-bsgs PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>)
endif()

# Native GPU Client binary
if(KNG_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
            # Pascal (61), Volta (70), Turing (75), Ampere (80/86), Ada (89)
            # Add Hopper (90) & Blackwell (100/120) when building with CUDA 12.8+
            if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
                set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;100;120")
            elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
                set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90;100;120")
            else()
                set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89")
            endif()
        endif()
        list(APPEND KNG_CLIENT_SOURCES src/cuda_backend.cu src/p71_cuda.cu src/glv6_cuda.cu)
    else()
        message(WARNING "CUDA compiler not found — building host-only binary without CUDA.")
        set(KNG_ENABLE_CUDA OFF)
    endif()
endif()

add_executable(btcroo-native ${KNG_CLIENT_SOURCES})
target_include_directories(btcroo-native PRIVATE include)

if(KNG_ENABLE_CUDA)
    target_compile_definitions(btcroo-native PRIVATE KNG_ENABLE_CUDA=1 P71_ENABLE_CUDA=1)
    set_target_properties(btcroo-native PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(btcroo-native PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-v>)
endif()

if(WIN32)
    target_link_libraries(btcroo-native PRIVATE winhttp advapi32)
else()
    target_link_libraries(btcroo-native PRIVATE m pthread ${KNG_METAL_LIBS})
    if(UNIX AND NOT APPLE)
        target_link_libraries(btcroo-native PRIVATE dl)
    endif()
    if(KNG_ENABLE_CURL AND CURL_FOUND)
        target_compile_definitions(btcroo-native PRIVATE KNG_USE_CURL=1)
        target_link_libraries(btcroo-native PRIVATE CURL::libcurl)
    endif()
endif()

if(NOT MSVC)
    target_compile_options(btcroo-native PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>)
endif()
