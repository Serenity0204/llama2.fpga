# Makefile
ROOT_DIR    := $(shell pwd)
BUILD_DIR   := $(ROOT_DIR)/build
SW_DIR      := $(ROOT_DIR)/sw
BOOT_DIR    := $(ROOT_DIR)/hw/boot

LLAMA2      ?= 260K
# Weight bits of the layer matrices and of the classifier (8, 6, or 4).
WBITS       ?= 8
CLS_BITS    ?= $(WBITS)
LLAMA2_QUANT := $(if $(filter 8-8,$(WBITS)-$(CLS_BITS)),,-w$(WBITS)c$(CLS_BITS))
LLAMA2_ASSET_DIR := $(ROOT_DIR)/assets/llama2
ifeq ($(LLAMA2),supra50M)
LLAMA2_MODEL_NAME := supra50M
LLAMA2_MODEL ?= $(LLAMA2_ASSET_DIR)/supra50M$(LLAMA2_QUANT).lmdl
LLAMA2_TOKENIZER ?= $(if $(wildcard $(LLAMA2_ASSET_DIR)/hf/Supra-50M-Instruct/tokenizer.json),$(LLAMA2_ASSET_DIR)/hf/Supra-50M-Instruct/tokenizer.json,$(HOME)/Downloads/supra50m-c/model/Supra-50M-Instruct/tokenizer.json)
CHAT_TEMPLATE ?= alpaca
else ifeq ($(LLAMA2),smollm2-135M)
LLAMA2_MODEL_NAME := smollm2-135M
LLAMA2_MODEL ?= $(LLAMA2_ASSET_DIR)/smollm2-135M$(LLAMA2_QUANT).lmdl
LLAMA2_TOKENIZER ?= $(LLAMA2_ASSET_DIR)/hf/SmolLM2-135M-Instruct/tokenizer.json
CHAT_TEMPLATE ?= chatml
else
LLAMA2_MODEL_NAME := stories$(LLAMA2)
LLAMA2_MODEL ?= $(LLAMA2_ASSET_DIR)/stories$(LLAMA2)$(LLAMA2_QUANT).lmdl
LLAMA2_TOKENIZER ?= $(LLAMA2_ASSET_DIR)/$(if $(filter 260K,$(LLAMA2)),tok512.model,tokenizer.model)
CHAT_TEMPLATE ?= none
endif
PROFILE     ?= 0
USE_NPU     ?= 1
PROFILE_FLAG := $(if $(filter 1,$(PROFILE)),--profile,)
export LLAMA2 WBITS CLS_BITS LLAMA2_MODEL LLAMA2_TOKENIZER CHAT_TEMPLATE PROFILE USE_NPU

VIVADO_JUNK := *.str *.debug *.log *.jou *.pb vivado*.backup.* .Xil/

.PHONY: model host_check prog run sw_build clean all_clean sw_clean hw_clean clean_logs kill_server

prog: kill_server clean_logs
	@echo ">> [BOOT] Building Bootloader (HEX for Custom CPU)..."
	$(MAKE) -C $(BOOT_DIR) all BUILD_DIR=$(BUILD_DIR)/boot
	@echo ">> [HW] Running Hardware Pipeline..."
	bash ./hw/run_hw.sh
	@$(MAKE) clean_logs

kill_server:
	@echo ">> [SERVER] Cleaning up background Vivado processes..."
	-@killall -9 vivado hw_server 2>/dev/null || true

run: kill_server
	@echo ">> [SERVER] Warming up Vivado JTAG Server in background..."
	@mkdir -p $(BUILD_DIR)
	@python3 -c "import socket; socket.create_connection(('localhost', 3122), 0.1)" 2>/dev/null || \
	(nohup vivado -mode tcl -source $(ROOT_DIR)/hw/jtag_server.tcl -notrace -nolog -nojournal > $(BUILD_DIR)/jtag_server.log 2>&1 &)
	@$(MAKE) sw_build
	@$(MAKE) -C $(SW_DIR) $(LLAMA2_MODEL)
	@echo ">> [UART] Starting pipeline..."
	@$(MAKE) clean_logs
	python3 $(SW_DIR)/upload.py $(BUILD_DIR)/sw/main.bin --model $(LLAMA2_MODEL) --tokenizer $(LLAMA2_TOKENIZER) --chat-template $(CHAT_TEMPLATE) $(PROFILE_FLAG)

model:
	$(MAKE) -C $(SW_DIR) model

host_check:
	$(MAKE) -C $(SW_DIR) host_check BUILD_DIR=$(BUILD_DIR)/sw

sw_build:
	@echo ">> [SW] Building Application..."
	@mkdir -p $(BUILD_DIR)/sw
	$(MAKE) -C $(SW_DIR) all BUILD_DIR=$(BUILD_DIR)/sw

clean_logs:
	@rm -rf $(VIVADO_JUNK)

all_clean: kill_server clean_logs
	@echo ">> Cleaning everything..."
	rm -rf $(BUILD_DIR)
	rm -rf ./hw/CUSTOM_SoC.gen

sw_clean:
	@echo ">> Cleaning Software build artifacts..."
	$(MAKE) -C $(SW_DIR) clean BUILD_DIR=$(BUILD_DIR)/sw

hw_clean:
	@echo ">> Cleaning Hardware/Bootloader build artifacts..."
	$(MAKE) -C $(BOOT_DIR) clean BUILD_DIR=$(BUILD_DIR)/boot
	rm -rf $(BUILD_DIR)/hw

clean: all_clean
