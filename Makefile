CC      ?= cc
NVCC    ?= nvcc
CFLAGS  ?= -std=c11 -O3 -Wall -Wextra -Werror -Iinclude
SANFLAGS = -fsanitize=address,undefined -fno-omit-frame-pointer

# Default CUDA fatbin targets RTX 2070 (sm_75) through RTX 5090 (sm_120).
# On CUDA 12.0 (e.g. RTX 2070), use: make cuda ARCH=sm_75
ARCH    ?= sm_75
NVCC_FLAGS ?= -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-v -Iinclude

HOST_CORE_SRCS = \
	src/secp256k1_host.c \
	src/btc_addr.c \
	src/jump_table.c \
	src/safety_nvml.c \
	src/checkpoint.c

CLIENT_SRCS = \
	$(HOST_CORE_SRCS) \
	src/pool_client.c \
	src/vulkan_amd_stub.c \
	src/main.c

CURL_CFLAGS := $(shell curl-config --cflags 2>/dev/null)
CURL_LIBS   := $(shell curl-config --libs 2>/dev/null)
ifneq ($(strip $(CURL_LIBS)),)
  NET_CFLAGS = -DKNG_USE_CURL $(CURL_CFLAGS)
  NET_LIBS   = $(CURL_LIBS)
else
  NET_CFLAGS =
  NET_LIBS   =
endif

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Linux)
  SYS_LIBS = -lm -ldl -lpthread
else
  SYS_LIBS = -lm -lpthread
endif

.PHONY: all verify host cuda clean

all: verify host

verify: $(HOST_CORE_SRCS) src/verify_parity.c include/protocol.h include/safety_watchdog.h include/ed25519_internal.h
	$(CC) $(CFLAGS) $(SANFLAGS) $(HOST_CORE_SRCS) src/verify_parity.c -o verify_parity $(SYS_LIBS)
	./verify_parity

host: $(CLIENT_SRCS) include/protocol.h include/gpu_backend.h include/safety_watchdog.h include/ed25519_internal.h
	$(CC) $(CFLAGS) $(NET_CFLAGS) $(CLIENT_SRCS) -o kangaroo-native-host $(NET_LIBS) $(SYS_LIBS)

cuda: $(CLIENT_SRCS) src/cuda_backend.cu include/protocol.h include/gpu_backend.h include/safety_watchdog.h include/ed25519_internal.h
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/secp256k1_host.c  -o build_secp256k1_host.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/btc_addr.c        -o build_btc_addr.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/jump_table.c      -o build_jump_table.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/safety_nvml.c     -o build_safety_nvml.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/checkpoint.c      -o build_checkpoint.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/pool_client.c     -o build_pool_client.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/vulkan_amd_stub.c -o build_vulkan_amd_stub.o
	$(CC) $(CFLAGS) -DKNG_ENABLE_CUDA $(NET_CFLAGS) -c src/main.c            -o build_main.o
	$(NVCC) $(NVCC_FLAGS) -c src/cuda_backend.cu -o build_cuda_backend.o
	$(NVCC) -arch=$(ARCH) \
		build_secp256k1_host.o build_btc_addr.o build_jump_table.o \
		build_safety_nvml.o build_checkpoint.o build_pool_client.o \
		build_vulkan_amd_stub.o build_main.o build_cuda_backend.o \
		-o kangaroo-native $(NET_LIBS) $(SYS_LIBS)

clean:
	rm -f verify_parity kangaroo-native-host kangaroo-native build_*.o
