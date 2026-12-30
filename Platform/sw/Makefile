# sw/Makefile
SHELL := /bin/bash
TARGET_PREFIX ?= riscv64-unknown-elf
CC      = $(TARGET_PREFIX)-gcc
CXX     = $(TARGET_PREFIX)-g++
OBJCOPY = $(TARGET_PREFIX)-objcopy
MKDIR   = mkdir -p

PROJECT_CONFIG ?= project.mk

USE_SOFTWARE_CFU ?= 0

-include $(PROJECT_CONFIG)

APP_EXTRA_SRCS ?=
APP_DEFINES ?=

BUILD_DIR      ?= $(abspath ../build/sw)
OBJ_DIR        := $(BUILD_DIR)/obj
LLAMA2_ASSET_DIR := $(abspath ../assets/llama2)
LLAMA2         ?= 260K
WBITS          ?= 8
CLS_BITS       ?= $(WBITS)
LLAMA2_QUANT   := $(if $(filter 8-8,$(WBITS)-$(CLS_BITS)),,-w$(WBITS)c$(CLS_BITS))
ifeq ($(LLAMA2),supra50M)
LLAMA2_MODEL_NAME := supra50M
LLAMA2_HF_DIR     ?= $(if $(wildcard $(LLAMA2_ASSET_DIR)/hf/Supra-50M-Instruct/config.json),$(LLAMA2_ASSET_DIR)/hf/Supra-50M-Instruct,$(HOME)/Downloads/supra50m-c/model/Supra-50M-Instruct)
LLAMA2_TOKENIZER  ?= $(LLAMA2_HF_DIR)/tokenizer.json
CHAT_TEMPLATE     ?= alpaca
SMOOTHQUANT       ?= 0.5
else ifeq ($(LLAMA2),smollm2-135M)
LLAMA2_MODEL_NAME := smollm2-135M
LLAMA2_HF_DIR     ?= $(LLAMA2_ASSET_DIR)/hf/SmolLM2-135M-Instruct
LLAMA2_TOKENIZER  ?= $(LLAMA2_HF_DIR)/tokenizer.json
CHAT_TEMPLATE     ?= chatml
SMOOTHQUANT       ?= 0.5
else
LLAMA2_MODEL_NAME := stories$(LLAMA2)
LLAMA2_HF_DIR     ?=
LLAMA2_TOKENIZER  ?= $(LLAMA2_ASSET_DIR)/$(if $(filter 260K,$(LLAMA2)),tok512.model,tokenizer.model)
CHAT_TEMPLATE     ?= none
SMOOTHQUANT       ?= 0.0
endif
LLAMA2_MODEL   ?= $(LLAMA2_ASSET_DIR)/$(LLAMA2_MODEL_NAME)$(LLAMA2_QUANT).lmdl
LLAMA2_REF     ?= $(LLAMA2_ASSET_DIR)/$(LLAMA2_MODEL_NAME)-fp32-ref.txt
MAX_SEQ        ?= 1024
PROFILE        ?= 0
PROFILE_FLAG   := $(if $(filter 1,$(PROFILE)),--profile,)
PYTHON         ?= python3
RUNTIME_DIR    := runtime

PROJECT_CONFIG_STATUS := $(if $(wildcard $(PROJECT_CONFIG)),$(PROJECT_CONFIG),not found)
LINKER_SCRIPT := $(RUNTIME_DIR)/linker.ld
STARTUP_SRC := $(RUNTIME_DIR)/crt0.s
STARTUP_OBJ := $(OBJ_DIR)/$(RUNTIME_DIR)/crt0.o
SYSCALLS_SRC := $(RUNTIME_DIR)/syscalls.c
SYSCALLS_OBJ := $(OBJ_DIR)/$(RUNTIME_DIR)/syscalls.o

# Auto-detect GCC >= 12 where CSR instructions require _zicsr explicitly.
RISCV_GCC_MAJOR := $(shell $(CC) -dumpversion 2>/dev/null | cut -d. -f1)
RISCV_ISA := $(if $(RISCV_GCC_MAJOR),$(if $(shell test $(RISCV_GCC_MAJOR) -ge 12 && echo yes),rv32im_zicsr,rv32im),rv32im)

# RISC-V Compiled Params
ARCH_FLAGS   := -march=$(RISCV_ISA) -mabi=ilp32 -mcmodel=medany
DEFINES      := $(APP_DEFINES)
ifeq ($(USE_SOFTWARE_CFU),1)
DEFINES      += -DCFU_SOFTWARE_DEFINED
endif
ifeq ($(PROFILE),1)
DEFINES      += -DPROFILE_SYNC_NPU
endif
COMMON_FLAGS := $(ARCH_FLAGS) -O3 -g -ffunction-sections -fdata-sections -fno-builtin \
                -Wall -Wextra --param ggc-min-expand=0 --param ggc-min-heapsize=1024000 \
                -MMD -MP
CFLAGS       := $(COMMON_FLAGS) -std=c11
CXXFLAGS     := $(COMMON_FLAGS) -std=c++17 -fno-rtti -fno-exceptions -fno-use-cxa-atexit
APP_CXXFLAGS := $(CXXFLAGS) $(DEFINES)
LDFLAGS      := $(ARCH_FLAGS) -T $(LINKER_SCRIPT) -nostartfiles -Wl,--gc-sections -Wl,--no-relax
LDLIBS       := -lm -lstdc++ -lc

INCLUDES := -I.

SRC_DIRS := hal profiling model kvcache backend engine console tests
APP_CPP_SRCS := main.cpp $(sort $(shell find $(SRC_DIRS) -name "*.cpp" 2>/dev/null) $(APP_EXTRA_SRCS))
APP_CPP_OBJS := $(patsubst %.cpp,$(OBJ_DIR)/%.o,$(APP_CPP_SRCS))
APP_OBJS := $(APP_CPP_OBJS) $(SYSCALLS_OBJ)
DEPS := $(APP_CPP_OBJS:.o=.d) $(SYSCALLS_OBJ:.o=.d)

.DEFAULT_GOAL := all

-include $(DEPS)

all: check-env
	@$(MAKE) build-binary

help:
	@printf "AAML RISC-V Platform\n"
	@printf "\n"
	@printf "Common targets:\n"
	@printf "  make                 Build firmware\n"
	@printf "  make run             Build and run (uploads the model if needed)\n"
	@printf "  make model           Quantize the selected Llama2 checkpoint\n"
	@printf "  make host_check      Check CPU GEMM/GEMV bit-exactness on the host\n"
	@printf "  make models          Show the Llama2 model path\n"
	@printf "  make config          Print resolved build configuration\n"
	@printf "  make validate        Print resolved config and available assets\n"
	@printf "  make check-env       Check toolchain and Llama2 weights\n"
	@printf "  make clean           Remove generated SW build files\n"
	@printf "\n"
	@printf "Useful overrides:\n"
	@printf "  TARGET_PREFIX=riscv64-unknown-elf\n"
	@printf "  PROJECT_CONFIG=project.mk\n"
	@printf "  LLAMA2=260K|15M|42M|110M|supra50M|smollm2-135M\n"
	@printf "  CHAT_TEMPLATE=none|alpaca|chatml\n"
	@printf "  WBITS=8|6|4 CLS_BITS=8|6|4 weight bits (layers, classifier)\n"
	@printf "  PROFILE=0|1              show per-op prefill/decode profiling tables\n"
	@printf "\n"
	@printf "See ../../README.md for Llama2 assets and menu usage.\n"

models:
	@printf "Llama2 model: %s\n" "$(LLAMA2_MODEL)"

config:
	@printf "PROJECT_CONFIG=%s\n" "$(PROJECT_CONFIG_STATUS)"
	@printf "TARGET_PREFIX=%s\n" "$(TARGET_PREFIX)"
	@printf "RISCV_ISA=%s\n" "$(RISCV_ISA)"
	@printf "LLAMA2_MODEL=%s\n" "$(LLAMA2_MODEL)"
	@printf "LLAMA2_TOKENIZER=%s\n" "$(LLAMA2_TOKENIZER)"
	@printf "CHAT_TEMPLATE=%s\n" "$(CHAT_TEMPLATE)"
	@printf "USE_SOFTWARE_CFU=%s\n" "$(USE_SOFTWARE_CFU)"
	@printf "PROFILE=%s\n" "$(PROFILE)"
	@printf "BUILD_DIR=%s\n" "$(BUILD_DIR)"

validate:
	@$(MAKE) config
	@$(MAKE) models

check-env:
	@printf "Checking SW build environment...\n"
	@command -v $(CC) >/dev/null || { printf "ERROR: missing %s in PATH\n" "$(CC)"; exit 1; }
	@command -v $(CXX) >/dev/null || { printf "ERROR: missing %s in PATH\n" "$(CXX)"; exit 1; }
	@command -v $(OBJCOPY) >/dev/null || { printf "ERROR: missing %s in PATH\n" "$(OBJCOPY)"; exit 1; }
	@printf "OK: toolchain=%s (%s)\n" "$(TARGET_PREFIX)" "$(RISCV_ISA)"

build-binary: link-binary

link-binary: $(STARTUP_OBJ) $(APP_OBJS) $(LINKER_SCRIPT)
	@$(MKDIR) $(BUILD_DIR)
	@echo ">> [LINK] Finalizing ELF..."
	$(CXX) $(LDFLAGS) -o $(BUILD_DIR)/main.elf $(filter-out $(LINKER_SCRIPT),$^) $(LDLIBS)
	$(OBJCOPY) -O binary $(BUILD_DIR)/main.elf $(BUILD_DIR)/main.bin

$(OBJ_DIR)/%.o: %.cpp
	@$(MKDIR) $(dir $@)
	$(CXX) $(APP_CXXFLAGS) $(INCLUDES) -c $< -o $@

$(SYSCALLS_OBJ): $(SYSCALLS_SRC)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(STARTUP_OBJ): $(STARTUP_SRC)
	@$(MKDIR) $(dir $@)
	$(CC) $(ARCH_FLAGS) -c $< -o $@

run: all
	@sudo chmod 666 /dev/ttyUSB1 2>/dev/null || true
	sudo python3 upload.py $(BUILD_DIR)/main.bin --model $(LLAMA2_MODEL) --tokenizer $(LLAMA2_TOKENIZER) --chat-template $(CHAT_TEMPLATE) $(PROFILE_FLAG)

model $(LLAMA2_MODEL):
ifdef LLAMA2_HF_DIR
ifneq ($(strip $(LLAMA2_HF_DIR)),)
	$(PYTHON) ../tools/quantize_llama2.py --hf-dir $(LLAMA2_HF_DIR) --name $(LLAMA2_MODEL_NAME) \
	    --max-seq $(MAX_SEQ) --prompt-style $(CHAT_TEMPLATE) --smoothquant $(SMOOTHQUANT) \
	    --wbits $(WBITS) --cls-bits $(CLS_BITS) --out $(LLAMA2_MODEL) --ref $(LLAMA2_REF)
else
	$(PYTHON) ../tools/quantize_llama2.py --size $(LLAMA2) --wbits $(WBITS) --cls-bits $(CLS_BITS) \
	    --out $(LLAMA2_MODEL) --ref $(LLAMA2_REF)
endif
else
	$(PYTHON) ../tools/quantize_llama2.py --size $(LLAMA2) --wbits $(WBITS) --cls-bits $(CLS_BITS) \
	    --out $(LLAMA2_MODEL) --ref $(LLAMA2_REF)
endif

clean:
	rm -rf $(BUILD_DIR)

.PHONY: all clean build-binary link-binary run help models config validate check-env host_check model npu_sim

HOST_CXX ?= g++
HOST_BUILD_DIR := $(BUILD_DIR)/host
HOST_SRC_DIRS := profiling model kvcache backend engine
LIB_HOST_SRCS := $(sort $(shell find $(HOST_SRC_DIRS) -name "*.cpp" 2>/dev/null)) hal/NPUDriver.cpp
LIB_HOST_HDRS := $(sort $(shell find common hal $(HOST_SRC_DIRS) -name "*.hpp" 2>/dev/null))
HOST_SRCS := $(LIB_HOST_SRCS) host/FakeNPU.cpp host/HostCheck.cpp

$(HOST_BUILD_DIR)/host_check: $(HOST_SRCS) $(LIB_HOST_HDRS)
	@$(MKDIR) $(dir $@)
	$(HOST_CXX) -O2 -std=c++17 -Wall -Wextra -fno-rtti -fno-exceptions -I. $(HOST_SRCS) -o $@

host_check: $(HOST_BUILD_DIR)/host_check $(LLAMA2_MODEL)
	$(PYTHON) ../tools/llama2_check.py $(HOST_BUILD_DIR)/host_check --model $(LLAMA2_MODEL) \
	    --ref $(LLAMA2_REF) --tokenizer $(LLAMA2_TOKENIZER)

# NPU RTL simulation & bit-exact verification (Phase 4.2)
IVERILOG    ?= iverilog
VVP         ?= vvp
STALL       ?= 0
SEED        ?= 12345
NPU_SIM_DIR := $(BUILD_DIR)/npu_sim
NPU_VEC_DIR := $(NPU_SIM_DIR)/vectors
NPU_RTL_SRCS := ../hw/srcs/NPU.v $(sort $(shell find ../hw/srcs/npu -name "*.v" 2>/dev/null))
NPU_TB_SRC  := ../hw/sim/npu_tb.v
NPU_VGEN_SRCS := $(LIB_HOST_SRCS) host/FakeNPU.cpp host/NPUVectorGen.cpp

$(HOST_BUILD_DIR)/npu_vector_gen: $(NPU_VGEN_SRCS) $(LIB_HOST_HDRS)
	@$(MKDIR) $(dir $@)
	$(HOST_CXX) -O2 -std=c++17 -Wall -Wextra -fno-rtti -fno-exceptions -I. $(NPU_VGEN_SRCS) -o $@

$(NPU_SIM_DIR)/npu_tb.vvp: $(NPU_RTL_SRCS) $(NPU_TB_SRC)
	@$(MKDIR) $(dir $@)
	$(IVERILOG) -g2012 -Wall -o $@ $(NPU_RTL_SRCS) $(NPU_TB_SRC)

npu_sim: $(HOST_BUILD_DIR)/npu_vector_gen $(NPU_SIM_DIR)/npu_tb.vvp
	@$(MKDIR) $(NPU_VEC_DIR)
	$(HOST_BUILD_DIR)/npu_vector_gen $(NPU_VEC_DIR) $(SEED)
	$(VVP) $(NPU_SIM_DIR)/npu_tb.vvp +vecdir=$(NPU_VEC_DIR) +stall=$(STALL) +seed=$(SEED)
