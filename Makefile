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
NVCC_FLAGS        ?= -O3 -std=c++17 -arch=$(ARCH) -Xptxas=-v -Xfatbin=-compress-all -Iinclude
NVCC_FATBIN_FLAGS ?= -O3 -std=c++17 --threads 0 $(FATBIN_GENCODE) -Xptxas=-v -Xfatbin=-compress-all -Iinclude

HOST_CORE_SRCS = \
	src/secp256k1_host.c \
	src/btc_addr.c \
	src/embedded_k13.c \
	src/jump_table.c \
	src/safety_nvml.c \
	src/checkpoint.c

UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  METAL_SRCS   = src/metal_backend.m
  METAL_OBJ    = build_metal_backend.o
  METAL_CFLAGS = -fobjc-arc
  METAL_LIBS   = -framework Metal -framework Foundation
else
  METAL_SRCS   = src/metal_stub.c
  METAL_OBJ    = build_metal_stub.o
  METAL_CFLAGS =
  METAL_LIBS   =
endif

VERIFY_SRCS = \
	$(HOST_CORE_SRCS) \
	src/pool_client.c \
	src/supervisor.c \
	src/tui.c \
	src/cpu_kangaroo.c \
	src/webui_bridge.c \
	$(METAL_SRCS) \
	src/bsgs_engine.c \
	src/p71_engine.c \
	src/glv6_engine.c \
	src/verify_parity.c

BSGS_SRCS = \
	src/secp256k1_host.c \
	src/bsgs_engine.c \
	src/bsgs_main.c

P71_SRCS = \
	src/secp256k1_host.c \
	src/btc_addr.c \
	src/safety_nvml.c \
	src/p71_engine.c \
	src/p71_main.c

GLV6_SRCS = \
	src/secp256k1_host.c \
	src/btc_addr.c \
	src/p71_engine.c \
	src/glv6_engine.c \
	src/glv6_main.c

CLIENT_SRCS = \
	$(HOST_CORE_SRCS) \
	src/pool_client.c \
	src/supervisor.c \
	src/tui.c \
	src/vulkan_backend.c \
	src/hip_backend.c \
	src/cpu_kangaroo.c \
	src/webui_bridge.c \
	$(METAL_SRCS) \
	src/p71_engine.c \
	src/p71_main.c \
	src/glv6_engine.c \
	src/glv6_main.c \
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
	build_tui.o \
	build_vulkan_backend.o \
	build_hip_backend.o \
	build_cpu_kangaroo.o \
	build_webui_bridge.o \
	build_p71_engine.o \
	build_p71_main.o \
	build_glv6_engine.o \
	build_glv6_main.o \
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

ifeq ($(UNAME_S),Linux)
  SYS_LIBS    = -lm -ldl -lpthread
  REL_CFLAGS  = -ffunction-sections -fdata-sections -fno-plt
  REL_LDFLAGS = -Wl,--gc-sections -Wl,-s
  NVCC_REL_LD = -Xlinker --gc-sections -Xlinker -s
else
  SYS_LIBS    = -lm -lpthread
  REL_CFLAGS  = -ffunction-sections -fdata-sections
  REL_LDFLAGS = -Wl,-dead_strip
  NVCC_REL_LD = -Xlinker -dead_strip
endif

.PHONY: all verify host bsgs p71 p71-cuda p71-cuda-fatbin glv6 cuda cuda-fatbin cuda-asm cuda-asm-stub cuda-asm-maybe vulkan-shaders hip-hsaco clean

CUDA_ASM_EMPTY :=
CUDA_ASM_SPACE := $(CUDA_ASM_EMPTY) $(CUDA_ASM_EMPTY)
CUDA_ASM_COMMA := ,
CUDA_ASM_ARCHS  = $(subst $(CUDA_ASM_SPACE),$(CUDA_ASM_COMMA),$(strip $(ARCHS)))
CUDA_ASM_PREBUILT ?= 0

cuda-asm:
	python3 scripts/build_cuda_asm.py --archs "$(CUDA_ASM_ARCHS)"

cuda-asm-stub:
	python3 scripts/build_cuda_asm.py --empty-stub

cuda-asm-maybe:
ifeq ($(CUDA_ASM_PREBUILT),1)
	@test -f include/cuda_asm_embedded.h || python3 scripts/build_cuda_asm.py --empty-stub
else
	@if command -v ptxas >/dev/null 2>&1 && ls kernels/cuda_asm/*.ptx >/dev/null 2>&1; then \
		python3 scripts/build_cuda_asm.py --archs "$(CUDA_ASM_ARCHS)"; \
	else \
		python3 scripts/build_cuda_asm.py --empty-stub; \
	fi
endif

all: verify host bsgs p71 glv6

vulkan-shaders:
	python3 scripts/compile_vulkan_shaders.py

hip-hsaco:
	python3 scripts/build_hip_hsaco.py

K13_ASSET = assets/sched_xiii_bal_7200_nb128.k13
HDR_DEPS  = Makefile $(wildcard include/*.h include/*.cuh)

verify: $(VERIFY_SRCS) $(K13_ASSET) $(HDR_DEPS)
	$(CC) $(CFLAGS) $(SANFLAGS) $(NET_CFLAGS) $(METAL_CFLAGS) $(VERIFY_SRCS) -o verify_parity $(NET_LIBS) $(SYS_LIBS) $(METAL_LIBS)
	./verify_parity

host: $(CLIENT_SRCS) $(K13_ASSET) $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) $(NET_CFLAGS) $(METAL_CFLAGS) $(CLIENT_SRCS) -o btcroo-native-host $(REL_LDFLAGS) $(NET_LIBS) $(SYS_LIBS) $(METAL_LIBS)
ifeq ($(UNAME_S),Darwin)
	rm -f btcroo-native && cp -f btcroo-native-host btcroo-native
endif

bsgs: $(BSGS_SRCS) $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) $(BSGS_SRCS) -o btcroo-bsgs $(REL_LDFLAGS) $(SYS_LIBS)

p71: $(P71_SRCS) $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DP71_STANDALONE_MAIN $(P71_SRCS) -o btcroo-p71 $(REL_LDFLAGS) $(SYS_LIBS)

glv6: $(GLV6_SRCS) $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DGLV6_STANDALONE_MAIN $(GLV6_SRCS) -o btcroo-glv6 $(REL_LDFLAGS) $(SYS_LIBS)

build_p71_secp.o: src/secp256k1_host.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DP71_STANDALONE_MAIN -DP71_ENABLE_CUDA -c $< -o $@

build_p71_addr.o: src/btc_addr.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DP71_STANDALONE_MAIN -DP71_ENABLE_CUDA -c $< -o $@

build_p71_nvml.o: src/safety_nvml.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DP71_STANDALONE_MAIN -DP71_ENABLE_CUDA -c $< -o $@

build_p71_engine_sa.o: src/p71_engine.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DP71_STANDALONE_MAIN -DP71_ENABLE_CUDA -c $< -o $@

build_p71_main_sa.o: src/p71_main.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DP71_STANDALONE_MAIN -DP71_ENABLE_CUDA -c $< -o $@

build_p71_single_cuda.o: src/p71_cuda.cu $(HDR_DEPS) | cuda-asm-maybe
	$(NVCC) $(NVCC_FLAGS) -DP71_ENABLE_CUDA -DKNG_CUDA_ASM_EMBEDDED -c $< -o $@

build_p71_fatbin_cuda.o: src/p71_cuda.cu $(HDR_DEPS) | cuda-asm-maybe
	$(NVCC) $(NVCC_FATBIN_FLAGS) -DP71_ENABLE_CUDA -DKNG_CUDA_ASM_EMBEDDED -c $< -o $@

P71_CUDA_HOST_OBJS = build_p71_secp.o build_p71_addr.o build_p71_nvml.o build_p71_engine_sa.o build_p71_main_sa.o

p71-cuda: $(P71_CUDA_HOST_OBJS) build_p71_single_cuda.o
	$(NVCC) -arch=$(ARCH) -Xfatbin=-compress-all $(NVCC_LINK_EXTRA) $(NVCC_REL_LD) \
		$(P71_CUDA_HOST_OBJS) build_p71_single_cuda.o -o btcroo-p71-cuda $(SYS_LIBS)

p71-cuda-fatbin: $(P71_CUDA_HOST_OBJS) build_p71_fatbin_cuda.o
	$(NVCC) $(FATBIN_GENCODE) -Xfatbin=-compress-all $(NVCC_LINK_EXTRA) $(NVCC_REL_LD) \
		$(P71_CUDA_HOST_OBJS) build_p71_fatbin_cuda.o -o btcroo-p71-cuda $(SYS_LIBS)

CUDA_SINGLE_OBJS = build_single_cuda_backend.o build_single_p71_cuda.o build_single_glv6_cuda.o
CUDA_FATBIN_OBJS = build_cuda_backend.o build_p71_cuda.o build_glv6_cuda.o

$(CUDA_HOST_OBJS): build_%.o: src/%.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -DKNG_ENABLE_CUDA -DP71_ENABLE_CUDA $(NET_CFLAGS) -c $< -o $@

build_metal_backend.o: src/metal_backend.m $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) $(METAL_CFLAGS) -c $< -o $@

build_metal_stub.o: src/metal_stub.c $(HDR_DEPS)
	$(CC) $(CFLAGS) $(REL_CFLAGS) -c $< -o $@

build_embedded_k13.o: $(K13_ASSET)

$(CUDA_SINGLE_OBJS): build_single_%.o: src/%.cu $(HDR_DEPS) | cuda-asm-maybe
	$(NVCC) $(NVCC_FLAGS) -DP71_ENABLE_CUDA -DKNG_ENABLE_CUDA -DKNG_CUDA_ASM_EMBEDDED -c $< -o $@

$(CUDA_FATBIN_OBJS): build_%.o: src/%.cu $(HDR_DEPS) | cuda-asm-maybe
	$(NVCC) $(NVCC_FATBIN_FLAGS) -DP71_ENABLE_CUDA -DKNG_ENABLE_CUDA -DKNG_CUDA_ASM_EMBEDDED -c $< -o $@

cuda: $(CUDA_HOST_OBJS) $(METAL_OBJ) $(CUDA_SINGLE_OBJS)
	$(NVCC) -arch=$(ARCH) -Xfatbin=-compress-all $(NVCC_LINK_EXTRA) $(NVCC_REL_LD) \
		$(CUDA_HOST_OBJS) $(METAL_OBJ) $(CUDA_SINGLE_OBJS) -o btcroo-native $(NET_LIBS) $(SYS_LIBS) $(METAL_LIBS)
	ln -sf btcroo-native btcroo

cuda-fatbin: $(CUDA_HOST_OBJS) $(METAL_OBJ) $(CUDA_FATBIN_OBJS)
	$(NVCC) $(FATBIN_GENCODE) -Xfatbin=-compress-all $(NVCC_LINK_EXTRA) $(NVCC_REL_LD) \
		$(CUDA_HOST_OBJS) $(METAL_OBJ) $(CUDA_FATBIN_OBJS) -o btcroo-native $(NET_LIBS) $(SYS_LIBS) $(METAL_LIBS)
	ln -sf btcroo-native btcroo

clean:
	rm -f verify_parity btcroo btcroo-native-host btcroo-native btcroo-bsgs btcroo-p71 btcroo-glv6 btcroo-p71-cuda kangaroo-native-host kangaroo-native build_*.o
