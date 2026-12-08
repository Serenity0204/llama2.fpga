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
LLAMA2_MODEL   := $(LLAMA2_ASSET_DIR)/stories260K-q8.bin
APP_SRC_DIR    := app
PROJECT_SRC_DIR := project
RUNTIME_DIR    := runtime

PROJECT_CONFIG_STATUS := $(if $(wildcard $(PROJECT_CONFIG)),$(PROJECT_CONFIG),not found)
LINKER_SCRIPT := $(RUNTIME_DIR)/linker.ld
STARTUP_SRC := $(RUNTIME_DIR)/crt0.s
STARTUP_OBJ := $(OBJ_DIR)/$(RUNTIME_DIR)/crt0.o
SYSCALLS_SRC := $(RUNTIME_DIR)/syscalls.c
SYSCALLS_OBJ := $(OBJ_DIR)/$(RUNTIME_DIR)/syscalls.o

# RISC-V Compiled Params
ARCH_FLAGS   := -march=rv32im -mabi=ilp32 -mcmodel=medany
DEFINES      := $(APP_DEFINES)
ifeq ($(USE_SOFTWARE_CFU),1)
DEFINES      += -DCFU_SOFTWARE_DEFINED
endif
COMMON_FLAGS := $(ARCH_FLAGS) -O3 -g -ffunction-sections -fdata-sections -fno-builtin \
                --param ggc-min-expand=0 --param ggc-min-heapsize=1024000 \
                -MMD -MP
CFLAGS        := $(COMMON_FLAGS) -std=c11
CXXFLAGS      := $(COMMON_FLAGS) -std=c++11 -fno-rtti -fno-exceptions -fpermissive
APP_CXXFLAGS  := $(CXXFLAGS) $(DEFINES)
LDFLAGS       := $(ARCH_FLAGS) -T $(LINKER_SCRIPT) -nostartfiles -Wl,--gc-sections -Wl,--no-relax
LDLIBS        := -lm -lstdc++ -lc

INCLUDES := -I. -I$(APP_SRC_DIR) -I$(PROJECT_SRC_DIR)

APP_CC_SRCS := main.cc $(sort $(shell find $(APP_SRC_DIR) $(PROJECT_SRC_DIR) llama2 -name "*.cc" 2>/dev/null) $(APP_EXTRA_SRCS))
APP_CC_OBJS := $(patsubst %.cc,$(OBJ_DIR)/%.o,$(APP_CC_SRCS))
APP_OBJS := $(APP_CC_OBJS) $(OBJ_DIR)/llama2/assets.o $(SYSCALLS_OBJ)
DEPS := $(APP_CC_OBJS:.o=.d) $(SYSCALLS_OBJ:.o=.d)

.DEFAULT_GOAL := all

-include $(DEPS)

all: check-env
	@$(MAKE) build-binary

help:
	@printf "AAML RISC-V Platform\n"
	@printf "\n"
	@printf "Common targets:\n"
	@printf "  make                 Build firmware with TinyStories 260K\n"
	@printf "  make run             Build and run\n"
	@printf "  make models          Show the Llama2 model path\n"
	@printf "  make config          Print resolved build configuration\n"
	@printf "  make validate        Print resolved config and available assets\n"
	@printf "  make check-env       Check toolchain and Llama2 weights\n"
	@printf "  make clean           Remove generated SW build files\n"
	@printf "\n"
	@printf "Useful overrides:\n"
	@printf "  TARGET_PREFIX=riscv64-unknown-elf\n"
	@printf "  PROJECT_CONFIG=project.mk\n"
	@printf "\n"
	@printf "See ../../README.md for Llama2 assets and menu usage.\n"

models:
	@printf "Llama2 model: %s\n" "$(LLAMA2_MODEL)"

config:
	@printf "PROJECT_CONFIG=%s\n" "$(PROJECT_CONFIG_STATUS)"
	@printf "TARGET_PREFIX=%s\n" "$(TARGET_PREFIX)"
	@printf "LLAMA2_MODEL=%s\n" "$(LLAMA2_MODEL)"
	@printf "APP_SRC_DIR=%s\n" "$(APP_SRC_DIR)"
	@printf "PROJECT_SRC_DIR=%s\n" "$(PROJECT_SRC_DIR)"
	@printf "USE_SOFTWARE_CFU=%s\n" "$(USE_SOFTWARE_CFU)"
	@printf "BUILD_DIR=%s\n" "$(BUILD_DIR)"

validate:
	@$(MAKE) config
	@$(MAKE) models

check-env: $(LLAMA2_MODEL)
	@printf "Checking SW build environment...\n"
	@command -v $(CC) >/dev/null || { printf "ERROR: missing %s in PATH\n" "$(CC)"; exit 1; }
	@command -v $(CXX) >/dev/null || { printf "ERROR: missing %s in PATH\n" "$(CXX)"; exit 1; }
	@command -v $(OBJCOPY) >/dev/null || { printf "ERROR: missing %s in PATH\n" "$(OBJCOPY)"; exit 1; }
	@printf "OK: toolchain=%s, Llama2 model=%s\n" "$(TARGET_PREFIX)" "$(LLAMA2_MODEL)"

build-binary: link-binary

link-binary: $(STARTUP_OBJ) $(APP_OBJS) $(LINKER_SCRIPT)
	@$(MKDIR) $(BUILD_DIR)
	@echo ">> [LINK] Finalizing ELF..."
	$(CXX) $(LDFLAGS) -o $(BUILD_DIR)/main.elf $(filter-out $(LINKER_SCRIPT),$^) $(LDLIBS)
	$(OBJCOPY) -O binary $(BUILD_DIR)/main.elf $(BUILD_DIR)/main.bin

$(OBJ_DIR)/%.o: %.cc
	@$(MKDIR) $(dir $@)
	$(CXX) $(APP_CXXFLAGS) $(INCLUDES) -c $< -o $@

$(SYSCALLS_OBJ): $(SYSCALLS_SRC)
	@$(MKDIR) $(dir $@)
	$(CC) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(STARTUP_OBJ): $(STARTUP_SRC)
	@$(MKDIR) $(dir $@)
	$(CC) $(ARCH_FLAGS) -c $< -o $@

$(APP_CC_OBJS): FORCE

run: all
	@sudo chmod 666 /dev/ttyUSB1 2>/dev/null || true
	sudo python3 upload.py $(BUILD_DIR)/main.bin

$(OBJ_DIR)/llama2/assets.o: llama2/assets.S $(LLAMA2_MODEL)
	@$(MKDIR) $(dir $@)
	$(CC) $(ARCH_FLAGS) -DLLAMA2_MODEL='"$(LLAMA2_MODEL)"' -c $< -o $@

$(LLAMA2_MODEL):
	@printf "Missing %s. Restore the asset or see ../../README.md.\n" "$@" >&2
	@exit 1

clean:
	rm -rf $(BUILD_DIR)

FORCE:

.PHONY: all clean build-binary link-binary run help models config validate check-env FORCE
