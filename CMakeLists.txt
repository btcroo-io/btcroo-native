cmake_minimum_required(VERSION 3.20)
project(kangaroo_native LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

option(KNG_ENABLE_CUDA "Build NVIDIA CUDA GPU backend (sm_61..sm_120)" ON)
option(KNG_ENABLE_CURL "Use libcurl on POSIX hosts (Windows uses WinHTTP)" ON)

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
    src/vulkan_amd_stub.c
    src/main.c
)

if(NOT WIN32 AND KNG_ENABLE_CURL)
    find_package(CURL QUIET)
endif()

# Standalone host parity & safety verification binary (no CUDA required)
add_executable(verify_parity ${KNG_CORE_SOURCES} src/pool_client.c src/supervisor.c src/verify_parity.c)
target_include_directories(verify_parity PRIVATE include)
if(WIN32)
    target_link_libraries(verify_parity PRIVATE winhttp)
else()
    target_link_libraries(verify_parity PRIVATE m pthread)
    if(UNIX AND NOT APPLE)
        target_link_libraries(verify_parity PRIVATE dl)
    endif()
    if(KNG_ENABLE_CURL AND CURL_FOUND)
        target_compile_definitions(verify_parity PRIVATE KNG_USE_CURL=1)
        target_link_libraries(verify_parity PRIVATE CURL::libcurl)
    endif()
endif()
if(NOT MSVC)
    target_compile_options(verify_parity PRIVATE -O3 -Wall -Wextra -Werror)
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
        list(APPEND KNG_CLIENT_SOURCES src/cuda_backend.cu)
    else()
        message(WARNING "CUDA compiler not found — building host-only binary without CUDA.")
        set(KNG_ENABLE_CUDA OFF)
    endif()
endif()

add_executable(kangaroo-native ${KNG_CLIENT_SOURCES})
target_include_directories(kangaroo-native PRIVATE include)

if(KNG_ENABLE_CUDA)
    target_compile_definitions(kangaroo-native PRIVATE KNG_ENABLE_CUDA=1)
    set_target_properties(kangaroo-native PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)
    target_compile_options(kangaroo-native PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xptxas=-v>)
endif()

if(WIN32)
    target_link_libraries(kangaroo-native PRIVATE winhttp)
else()
    target_link_libraries(kangaroo-native PRIVATE m pthread)
    if(UNIX AND NOT APPLE)
        target_link_libraries(kangaroo-native PRIVATE dl)
    endif()
    if(KNG_ENABLE_CURL AND CURL_FOUND)
        target_compile_definitions(kangaroo-native PRIVATE KNG_USE_CURL=1)
        target_link_libraries(kangaroo-native PRIVATE CURL::libcurl)
    endif()
endif()

if(NOT MSVC)
    target_compile_options(kangaroo-native PRIVATE $<$<COMPILE_LANGUAGE:C>:-O3 -Wall -Wextra -Werror>)
endif()
