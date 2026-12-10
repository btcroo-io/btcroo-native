CC      ?= cc
NVCC    ?= nvcc
CFLAGS  ?= -std=c11 -O3 -Wall -Wextra -Werror -Iinclude
SANFLAGS = -fsanitize=address,undefined -fno-omit-frame-pointer

# Single-arch default (e.g. `make cuda ARCH=sm_61`, `ARCH=sm_75`, or `ARCH=sm_120`).
# Multi-arch fatbin: `make cuda-fatbin` auto-detects nvcc version (override with ARCHS="..."):
#   - CUDA 12.8..12.9: 61 70 75 80 86 89 90 100 120 (+ compute_120 PTX)
#   - CUDA 13.0+:      75 80 86 89 90 100 120 (+ compute_120 PTX; sm_61/sm_70 dropped in CUDA 13)
#   - CUDA < 12.8:     61 70 75 80 86 89 (+ compute_89 PTX)
ARCH    ?= sm_75
ifndef ARCHS
  NVCC_VER_NUM := $(shell $(NVCC) --version 2>/dev/null | awk '/release [0-9]+\.[0-9]+/ { sub(/.*release /, ""); split($$1, v, /[.,]/); printf "%d", v[1]*100 + v[2]; exit }')
  ifeq ($(NVCC_VER_NUM),)
    ARCHS := 61 70 75 80 86 89
  else ifneq ($(shell [ "$(NVCC_VER_NUM)" -ge 1300 ] 2>/dev/null && echo 1),)
    ARCHS := 75 80 86 89 90 100 120
  else ifneq ($(shell [ "$(NVCC_VER_NUM)" -ge 1208 ] 2>/dev/null && echo 1),)
    ARCHS := 61 70 75 80 86 89 90 100 120
  else
    ARCHS := 61 70 75 80 86 89
  endif
endif
FATBIN_GENCODE = $(foreach a,$(ARCHS),-gencode arch=compute_$(a),code=sm_$(a)) \
	-gencode arch=compute_$(lastword $(ARCHS)),code=compute_$(lastword $(ARCHS))
NVCC_FLAGS        ?= -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-v -Iinclude
NVCC_FATBIN_FLAGS ?= -O3 -std=c++17 $(FATBIN_GENCODE) -Xptxas=-v -Iinclude

HOST_CORE_SRCS = \
	src/secp256k1_host.c \
	src/btc_addr.c \
	src/embedded_k13.c \
	src/jump_table.c \
	src/safety_nvml.c \
	src/checkpoint.c

VERIFY_SRCS = \
	$(HOST_CORE_SRCS) \
	src/pool_client.c \
	src/supervisor.c \
	src/bsgs_engine.c \
	src/verify_parity.c

BSGS_SRCS = \
	src/secp256k1_host.c \
	src/bsgs_engine.c \
	src/bsgs_main.c

P71_SRCS = \
	src/secp256k1_host.c \
	src/btc_addr.c \
	src/p71_engine.c \
	src/p71_main.c

CLIENT_SRCS = \
	$(HOST_CORE_SRCS) \
	src/pool_client.c \
	src/supervisor.c \
	src/vulkan_amd_stub.c \
	src/main.c

CUDA_HOST_OBJS = \
	build_secp256k1_host.o \
	build_btc_addr.o \
	build_embedded_k13.o \
	build_jump_table.o \
	build_safety_nvml.o \
	build_checkpoint.o \
	build_pool_client.o \
	build_supervisor.o \
	build_vulkan_amd_stub.o \
	build_main.o

PORTABLE ?= 0
ifeq ($(PORTABLE),1)
  NET_CFLAGS =
  NET_LIBS   =
  NVCC_LINK_EXTRA = -Xcompiler -static-libgcc -Xcompiler -static-libstdc++
else
  CURL_CFLAGS := $(shell curl-config --cflags 2>/dev/null)
  CURL_LIBS   := $(shell curl-config --libs 2>/dev/null)
  ifneq ($(strip $(CURL_LIBS)),)
    NET_CFLAGS = -DKNG_USE_CURL $(CURL_CFLAGS)
    NET_LIBS   = $(CURL_LIBS)
  else
    NET_CFLAGS =
    NET_LIBS   =
  endif
  NVCC_LINK_EXTRA =
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
  SYS_LIBS = -lm -ldl -lpthread
else
  SYS_LIBS = -lm -lpthread
endif

.PHONY: all verify host bsgs p71 p71-cuda p71-cuda-fatbin cuda cuda-fatbin clean

all: verify host bsgs p71

K13_ASSET = assets/sched_xiii_bal_7200_nb128.k13

verify: $(VERIFY_SRCS) $(K13_ASSET) include/protocol.h include/gpu_backend.h include/safety_watchdog.h include/supervisor.h include/ed25519_internal.h include/bsgs_engine.h
	$(CC) $(CFLAGS) $(SANFLAGS) $(NET_CFLAGS) $(VERIFY_SRCS) -o verify_parity $(NET_LIBS) $(SYS_LIBS)
	./verify_parity

host: $(CLIENT_SRCS) $(K13_ASSET) include/protocol.h include/gpu_backend.h include/safety_watchdog.h include/supervisor.h include/ed25519_internal.h
	$(CC) $(CFLAGS) $(NET_CFLAGS) $(CLIENT_SRCS) -o btcroo-native-host $(NET_LIBS) $(SYS_LIBS)

bsgs: $(BSGS_SRCS) include/protocol.h include/bsgs_engine.h
	$(CC) $(CFLAGS) $(BSGS_SRCS) -o btcroo-bsgs $(SYS_LIBS)

p71: $(P71_SRCS) include/protocol.h include/p71_engine.h
	$(CC) $(CFLAGS) $(P71_SRCS) -o btcroo-p71 $(SYS_LIBS)

p71-cuda: $(P71_SRCS) src/p71_cuda.cu include/protocol.h include/p71_engine.h
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/secp256k1_host.c -o build_p71_secp.o
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/btc_addr.c       -o build_p71_addr.o
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/p71_engine.c     -o build_p71_engine.o
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/p71_main.c       -o build_p71_main.o
	$(NVCC) $(NVCC_FLAGS) -DP71_ENABLE_CUDA -c src/p71_cuda.cu -o build_p71_cuda.o
	$(NVCC) -arch=$(ARCH) $(NVCC_LINK_EXTRA) \
		build_p71_secp.o build_p71_addr.o build_p71_engine.o build_p71_main.o build_p71_cuda.o \
		-o btcroo-p71-cuda $(SYS_LIBS)

p71-cuda-fatbin: $(P71_SRCS) src/p71_cuda.cu include/protocol.h include/p71_engine.h
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/secp256k1_host.c -o build_p71_secp.o
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/btc_addr.c       -o build_p71_addr.o
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/p71_engine.c     -o build_p71_engine.o
	$(CC) $(CFLAGS) -DP71_ENABLE_CUDA -c src/p71_main.c       -o build_p71_main.o
	$(NVCC) $(NVCC_FATBIN_FLAGS) -DP71_ENABLE_CUDA -c src/p71_cuda.cu -o build_p71_cuda.o
	$(NVCC) $(FATBIN_GENCODE) $(NVCC_LINK_EXTRA) \
		build_p71_secp.o build_p71_addr.o build_p71_engine.o build_p71_main.o build_p71_cuda.o \
		-o btcroo-p71-cuda $(SYS_LIBS)

cuda: $(CLIENT_SRCS) $(K13_ASSET) src/cuda_backend.cu include/protocol.h include/gpu_backend.h include/safety_watchdog.h include/supervisor.h include/ed25519_internal.h
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/secp256k1_host.c  -o build_secp256k1_host.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/btc_addr.c        -o build_btc_addr.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/embedded_k13.c    -o build_embedded_k13.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/jump_table.c      -o build_jump_table.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/safety_nvml.c     -o build_safety_nvml.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/checkpoint.c      -o build_checkpoint.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/pool_client.c     -o build_pool_client.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/supervisor.c      -o build_supervisor.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/vulkan_amd_stub.c -o build_vulkan_amd_stub.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/main.c            -o build_main.o
	$(NVCC) $(NVCC_FLAGS) -c src/cuda_backend.cu -o build_cuda_backend.o
	$(NVCC) -arch=$(ARCH) $(NVCC_LINK_EXTRA) $(CUDA_HOST_OBJS) build_cuda_backend.o \
		-o btcroo-native $(NET_LIBS) $(SYS_LIBS)

cuda-fatbin: $(CLIENT_SRCS) $(K13_ASSET) src/cuda_backend.cu include/protocol.h include/gpu_backend.h include/safety_watchdog.h include/supervisor.h include/ed25519_internal.h
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/secp256k1_host.c  -o build_secp256k1_host.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/btc_addr.c        -o build_btc_addr.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/embedded_k13.c    -o build_embedded_k13.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/jump_table.c      -o build_jump_table.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/safety_nvml.c     -o build_safety_nvml.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/checkpoint.c      -o build_checkpoint.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/pool_client.c     -o build_pool_client.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/supervisor.c      -o build_supervisor.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/vulkan_amd_stub.c -o build_vulkan_amd_stub.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/main.c            -o build_main.o
	$(NVCC) $(NVCC_FATBIN_FLAGS) -c src/cuda_backend.cu -o build_cuda_backend.o
	$(NVCC) $(FATBIN_GENCODE) $(NVCC_LINK_EXTRA) $(CUDA_HOST_OBJS) build_cuda_backend.o \
		-o btcroo-native $(NET_LIBS) $(SYS_LIBS)

clean:
	rm -f verify_parity btcroo-native-host btcroo-native btcroo-bsgs btcroo-p71 btcroo-p71-cuda kangaroo-native-host kangaroo-native build_*.o
