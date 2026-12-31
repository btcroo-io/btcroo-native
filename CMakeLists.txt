cmake_minimum_required(VERSION 3.24)
set(CMAKE_POLICY_DEFAULT_CMP0091 NEW)

project(btcroo_native LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

if(MSVC)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    add_compile_options(
        $<$<COMPILE_LANGUAGE:C>:/utf-8>
        $<$<COMPILE_LANGUAGE:C>:/O2>
        $<$<COMPILE_LANGUAGE:C>:/fp:precise>
    )
    add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
endif()

option(KNG_ENABLE_CUDA "Build NVIDIA CUDA GPU backend (sm_61..sm_120)" ON)
option(KNG_ENABLE_CURL "Use libcurl on POSIX hosts (Windows uses WinHTTP)" ON)
option(KNG_EMBED_K13_C_ARRAY "Embed .k13 schedule as a generated C byte-array header" OFF)

if(MSVC)
    set(KNG_EMBED_K13_C_ARRAY ON CACHE BOOL "Embed .k13 schedule as a generated C byte-array header" FORCE)
endif()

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

set(KNG_K13_FILE "${CMAKE_CURRENT_SOURCE_DIR}/assets/sched_xiii_bal_7200_nb128.k13")
set(KNG_CODEGEN_OUTPUTS "")

if(KNG_EMBED_K13_C_ARRAY)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(KNG_EMBEDDED_K13_H "${CMAKE_BINARY_DIR}/embedded_k13_data.h")
    add_custom_command(
        OUTPUT "${KNG_EMBEDDED_K13_H}"
        COMMAND "${Python3_EXECUTABLE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_embedded_k13.py"
            "${KNG_K13_FILE}"
            "${KNG_EMBEDDED_K13_H}"
        DEPENDS
            "${KNG_K13_FILE}"
            "${CMAKE_CURRENT_SOURCE_DIR}/scripts/gen_embedded_k13.py"
        COMMENT "Generating embedded_k13_data.h"
        VERBATIM
    )
    list(APPEND KNG_CODEGEN_OUTPUTS "${KNG_EMBEDDED_K13_H}")
    set_source_files_properties(src/embedded_k13.c PROPERTIES
        COMPILE_DEFINITIONS "KNG_EMBEDDED_K13_HEADER=\"embedded_k13_data.h\""
        OBJECT_DEPENDS "${KNG_EMBEDDED_K13_H}"
    )
else()
    set_source_files_properties(src/embedded_k13.c PROPERTIES
        COMPILE_DEFINITIONS "KNG_EMBEDDED_K13_PATH=\"${KNG_K13_FILE}\""
    )
endif()

set(KNG_CORE_SOURCES
    src/secp256k1_host.c
    src/btc_addr.c
    src/embedded_k13.c
    src/jump_table.c
    src/safety_nvml.c
    src/checkpoint.c
)

set(KNG_CLIENT_SOURCES
    ${KNG_CORE_SOURCES}
    src/pool_client.c
    src/supervisor.c
    src/tui.c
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

# Native GPU Client CUDA configuration
set(KNG_CUDA_ASM_EMBEDDED_H "")
set(KNG_USER_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
if(KNG_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        set(CMAKE_CUDA_RUNTIME_LIBRARY "Static")
        if(NOT KNG_USER_CUDA_ARCHS)
            # Pascal (61), Volta (70), Turing (75), Ampere (80/86), Ada (89)
            # Add Hopper (90) & Blackwell (100/120) when building with CUDA 12.8+
            if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "13.0")
                set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;100;120")
            elseif(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8")
                set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89;90;100;120")
            else()
                set(CMAKE_CUDA_ARCHITECTURES "61;70;75;80;86;89")
            endif()
        else()
            set(CMAKE_CUDA_ARCHITECTURES "${KNG_USER_CUDA_ARCHS}")
        endif()

        find_package(Python3 REQUIRED COMPONENTS Interpreter)
        find_package(CUDAToolkit REQUIRED)
        find_program(PTXAS_EXECUTABLE
            NAMES ptxas
            HINTS "${CUDAToolkit_BIN_DIR}"
            REQUIRED
        )
        string(REPLACE ";" "," KNG_CUDA_ASM_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
        file(GLOB KNG_CUDA_ASM_PTX CONFIGURE_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda_asm/*.ptx"
        )
        set(KNG_CUDA_ASM_EMBEDDED_H "${CMAKE_BINARY_DIR}/cuda_asm_embedded.h")
        add_custom_command(
            OUTPUT "${KNG_CUDA_ASM_EMBEDDED_H}"
            COMMAND "${CMAKE_COMMAND}" -E env "PTXAS=${PTXAS_EXECUTABLE}"
                "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_cuda_asm.py"
                --src-dir "${CMAKE_CURRENT_SOURCE_DIR}/kernels/cuda_asm"
                --archs "${KNG_CUDA_ASM_ARCHS}"
                --out "${KNG_CUDA_ASM_EMBEDDED_H}"
            DEPENDS
                ${KNG_CUDA_ASM_PTX}
                "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_cuda_asm.py"
            COMMENT "Generating cuda_asm_embedded.h (${KNG_CUDA_ASM_ARCHS})"
            VERBATIM
        )
        list(APPEND KNG_CODEGEN_OUTPUTS "${KNG_CUDA_ASM_EMBEDDED_H}")
        set_source_files_properties(src/cuda_backend.cu src/p71_cuda.cu src/glv6_cuda.cu PROPERTIES
            OBJECT_DEPENDS "${KNG_CUDA_ASM_EMBEDDED_H}"
        )
        list(APPEND KNG_CLIENT_SOURCES src/cuda_backend.cu src/p71_cuda.cu src/glv6_cuda.cu)
    else()
        message(WARNING "CUDA compiler not found — building host-only binary without CUDA.")
        set(KNG_ENABLE_CUDA OFF)
    endif()
endif()

if(KNG_CODEGEN_OUTPUTS)
    add_custom_target(btcroo_codegen DEPENDS ${KNG_CODEGEN_OUTPUTS})
endif()

# Standalone host parity & safety verification binary (no CUDA required)
add_executable(verify_parity
    ${KNG_CORE_SOURCES}
    src/pool_client.c
    src/supervisor.c
    src/tui.c
    src/cpu_kangaroo.c
    src/webui_bridge.c
    ${KNG_METAL_SOURCES}
    src/bsgs_engine.c
    src/p71_engine.c
    src/glv6_engine.c
    src/verify_parity.c
)
if(TARGET btcroo_codegen)
    add_dependencies(verify_parity btcroo_codegen)
endif()
target_include_directories(verify_parity PRIVATE "${CMAKE_BINARY_DIR}" include)
if(WIN32)
    target_link_libraries(verify_parity PRIVATE winhttp advapi32 ws2_32 shell32)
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
if(MSVC)
    set_target_properties(verify_parity PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
else()
    target_compile_options(verify_parity PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>)
endif()

# Standalone Sub-70-Bit BSGS Engine binary (btcroo-bsgs)
add_executable(btcroo-bsgs src/secp256k1_host.c src/bsgs_engine.c src/bsgs_main.c)
target_include_directories(btcroo-bsgs PRIVATE include)
if(NOT WIN32)
    target_link_libraries(btcroo-bsgs PRIVATE m pthread)
endif()
if(MSVC)
    set_target_properties(btcroo-bsgs PROPERTIES
        MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
    )
else()
    target_compile_options(btcroo-bsgs PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>)
endif()

# Native GPU Client binary
add_executable(btcroo-native ${KNG_CLIENT_SOURCES})
if(TARGET btcroo_codegen)
    add_dependencies(btcroo-native btcroo_codegen)
endif()
target_include_directories(btcroo-native PRIVATE "${CMAKE_BINARY_DIR}" include)

if(KNG_ENABLE_CUDA)
    target_compile_definitions(btcroo-native PRIVATE
        KNG_ENABLE_CUDA=1
        P71_ENABLE_CUDA=1
        KNG_CUDA_ASM_EMBEDDED=1
    )
    set_target_properties(btcroo-native PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_ARCHITECTURES "${CMAKE_CUDA_ARCHITECTURES}"
        CUDA_RUNTIME_LIBRARY Static
    )
    if(MSVC)
        target_compile_options(btcroo-native PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
            $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/MT>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>
        )
    else()
        target_compile_options(btcroo-native PRIVATE
            $<$<COMPILE_LANGUAGE:CUDA>:-O3>
            $<$<COMPILE_LANGUAGE:CUDA>:--threads=0>
            $<$<COMPILE_LANGUAGE:CUDA>:-Wno-deprecated-gpu-targets>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>
            $<$<COMPILE_LANGUAGE:CUDA>:-Xfatbin=-compress-all>
        )
    endif()
endif()

if(WIN32)
    target_link_libraries(btcroo-native PRIVATE winhttp advapi32 ws2_32 shell32)
    if(KNG_ENABLE_CUDA)
        target_link_libraries(btcroo-native PRIVATE CUDA::cudart_static)
    endif()
    if(MSVC)
        set_target_properties(btcroo-native PROPERTIES
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>"
        )
        target_link_options(btcroo-native PRIVATE
            $<$<OR:$<CONFIG:Release>,$<CONFIG:MinSizeRel>>:/DEBUG:NONE>
        )
    endif()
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
