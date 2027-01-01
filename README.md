# llama2.fpga on Tiny RISC-V SoC Platform

## Table of Contents

- [Platform Overview](#platform-overview)
- [Toolchain & Platform Setup](#toolchain--platform-setup)
- [Software Architecture (`Platform/sw/`)](#software-architecture-platformsw)
- [Build, Run & Verification](#build-run--verification)
- [Llama2 on Tiny RISC-V](#llama2-on-tiny-risc-v)
- [Optimizations & Performance](#optimizations--performance)
- [Upstream Attribution & Optional Host Tools](#upstream-attribution--optional-host-tools)

## Platform Overview

This repository runs quantized Llama-family inference (`stories260K`, `stories15M`, `stories42M`, `stories110M`, `Supra-50M-Instruct`, `SmolLM2-135M-Instruct`, and other HuggingFace `LlamaForCausalLM` checkpoints fitting in 188 MiB DDR3) on an RV32IM Tiny RISC-V SoC targeting the **Arty A7-100T** FPGA, combining a bare-metal C++17 firmware stack with a modular streaming NPU connected via `CUSTOM-0` instructions and a 128-bit AXI4 master.

<img alt="SoC Architecture Diagram" src="images/SoC_Arch_Diagram.svg" />

### RISC-V CPU & SoC Structure

- **ISA**: RV32IM with M-mode `mcycle`/`mcycleh` counters, `fence.i`, and the `Zicbom` cache-block management extension (`clean` / `invalidate` for explicit DMA coherency).
- **CPU & SoC RTL (`Platform/hw/srcs/sources_1/imports/`)**: Lean **150 MHz** low-CPI RV32IM CPU (`CPU.v`, 3-cycle 4-DSP multiplier), caches, AXI bridges, and SoC top-level in a flat layout, connected to **100 MHz / 800 MT/s DDR3** (`mig_a.prj`) via a 2-clock AXI SmartConnect. Extending the accelerator does not require modifying CPU RTL.
- **Constraints (`Platform/hw/srcs/constrs_1/new/`)**: `Arty-A7-100T-Master.xdc` and `mig.xdc`.
- **Accelerator (`Platform/hw/srcs/NPU.v` + `Platform/hw/srcs/npu/`)**: Top-level structural wrapper `NPU.v` (`150 MHz`, `INFO = 0x4E08_0880`) connecting the CPU `CUSTOM-0` port and a 128-bit AXI4 master (`256`-beat / `16`-outstanding reads, `32`-beat / `8`-outstanding writes) to modular RTL submodules:
  - **Control & Command Queue (`npu/top/`, `npu/sys/`)**: Three 64-bit argument registers (`ARG_0`–`ARG_2`), a **Depth-16 asynchronous Command FIFO** (`funct7[5]=1`) allowing CPU/NPU overlap, hardware performance counters, `DMA_LOAD`/`DMA_STORE`, and `SYS_WAIT`.
  - **On-Chip Activation SRAM (`npu/memory/`)**: **`128 KiB`** shared `act_sram` (`8192 × 128b`, 32 BRAM36) holding full resident decode activations and 8-token prefill tiles on chip.
  - **Linear Engine (`npu/compute/linear/`)**: `NVEC = 8` dual-lane DSP48E1 SIMD streaming GEMV/GEMM unit (`funct3 = 4`) supporting hardware `W8`, packed `W6`, and group-scaled `W4` unpacking plus per-vector dynamic-shift `EPI_RES32` residual accumulation and fused classifier `Argmax`.
  - **Vector Processing Unit (`npu/compute/vec/`)**: Batched read-only-DMA VPU (`funct3 = 5`, `nvec = 1..8`) executing `RMSNorm` (`int16`/`int32`), `RoPE`, `SwiGLU` (`int8` & dynamic-shift `int16`), and hardware `VEC_EMBED`.
  - **Composable FlashAttention Tile Unit (`npu/compute/attn/`)**: Read-only-DMA 4-lane parallel online-softmax GQA FlashAttention datapath (`funct3 = 6`) exposing 5 composable micro-ops (`TILE_INIT`, `TILE_SCORE`, `TILE_SOFTMAX`, `TILE_VALUE`, `TILE_FINALIZE`) orchestrated by software `FlashAttention.cpp` (`TILE_K = 64` single-query decode and causal multi-query prefill, `NQ = 1..8`).

### Extended ISA (`CUSTOM-0`)

The platform uses the official RISC-V `CUSTOM-0` R-type opcode to dispatch commands from the CPU to the NPU.

![R-type](images/R-type.png)

- `funct3` selects the accelerator unit (`4` = linear, `5` = elementwise/LUT vector, `6` = attention/FlashAttention, `7` = system/DMA/counters/wait).
- `funct7`, `rs1`, and `rs2` encode the operation, argument registers, synchronous vs. asynchronous enqueue (`funct7[5]`), and operands.
- The CPU asserts `NPU_start` to issue an instruction and resumes once the NPU places the 32-bit result on `NPU_out` and asserts `NPU_done`.

```text
                      CUSTOM-0 request/result
+--------------------+ <=====================> +--------------------+
| RISC-V CPU         |                         | Modular NPU        |
| C++17 Firmware     |                         | Platform/hw/srcs/  |
+---------+----------+                         +----------+---------+
          | CPU cache / AXI                               | 128-bit AXI4 master
          +-------------------+     +---------------------+
                              v     v
                         AXI Interconnect
                                |
                           Shared DDR3
```

To run strictly on the pure CPU integer baseline without NPU acceleration (using the same bitstream), build with `USE_NPU=0`.

## Toolchain & Platform Setup

### 1. Hardware Requirements

- **Arty A7-100T** FPGA board connected over USB.

### 2. Install Vivado

Install **Vivado 2023.2** or **Vivado 2024.1** from the [Vivado Download page](https://www.xilinx.com/support/download/index.html/content/xilinx/en/downloadNav/vivado-design-tools/2023-2.html).

> **Note (Windows):** Install all toolchains inside **WSL (Ubuntu)** rather than natively on Windows to avoid environment issues.

You only need to install **Artix-7** device support to save disk space and download time.

![vivado_option](images/vivado_option.png)

Verify that `vivado` is on your `PATH`:

```bash
vivado -version
```

### 3. Install the RISC-V Toolchain

Download the SiFive RV32 toolchain (`riscv64-unknown-elf-gcc-10.1.0-2020.08.2`) from [freedom-tools v2020.08.0](https://github.com/sifive/freedom-tools/releases/tag/v2020.08.0) and unpack it:

![ToolChain](images/riscv_toolchain.png)

```bash
tar xvfz ~/Downloads/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14.tar.gz
export PATH=$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin:$PATH
```

### 4. Set Up the Host Environment

From the repository root, run `./setup_env.sh` to check the toolchain, Vivado, Llama2 assets, and serial port, and to create the Python virtual environment in `env/`:

```bash
chmod +x Platform/hw/run_hw.sh
./setup_env.sh
source env/bin/activate
```

Activate `env/` in every new shell before running `make run`. Download optional checkpoints after cloning:

- `./setup_env.sh --models` — download TinyStories `15M`, `42M`, and `110M` checkpoints (~1.3 GB) into `Platform/assets/llama2/tinyllamas/`.
- `./setup_env.sh --hf-models` — download HuggingFace Instruct models (`SupraLabs/Supra-50M-Instruct` and `HuggingFaceTB/SmolLM2-135M-Instruct`, ~360 MB total) into `Platform/assets/llama2/hf/`.
- `./setup_env.sh --all-models` — download both sets.

`stories260K.lmdl` is bundled in the repository and works immediately without downloading additional checkpoints. Larger `.lmdl` images are git-ignored and are built automatically by `make -C Platform run` (or explicitly via `make -C Platform model`) once the source checkpoints are downloaded.

## Software Architecture (`Platform/sw/`)

The bare-metal firmware is a **flat, non-virtual C++17 codebase** (zero `virtual` dispatch, zero inheritance hierarchies, zero RTTI, zero exceptions, zero floating-point math on FPGA). Every inference request enters through one concrete top-level function `InferenceEngine::run(Span<const int> promptTokens, int maxNewTokens)` and switches cleanly between NPU acceleration (`USE_NPU=1`, default) and the pure CPU integer baseline (`USE_NPU=0`):

```text
LLMConsole (@LLM1 UART, ModelLoader, CycleCounter, Profiler)
   └── InferenceEngine::run(promptTokens, maxNewTokens)
          ├── KVCache (flat [layers][maxSeq][kvDim], direct keyRow/valRow)
          ├── GreedySampler (argmax)
          └── Transformer
                ├── prefill()      : 128 KiB act_sram Resident Multi-Token Batch prefill
                │                    (NVEC=8 GEMM + Batched VPU + FlashAttention + direct KV DMA)
                ├── decode()       : 128 KiB act_sram Resident Decode (100% NPU math)
                ├── Backend        : if (useNpu) -> NPUDriver (CUSTOM-0) else -> CPUKernels
                └── FlashAttention : TILE_K=64 online softmax (5 NPU tile micro-ops or bit-exact CPU)
```

| Directory | Key Files | Responsibility |
|---|---|---|
| `common/` | `PlatformConfig.hpp`, `Types.hpp`, `FixedPoint.hpp`, `Span.hpp`, `MatrixView.hpp`, `AlignedBuffer.hpp` | Platform constants (150 MHz clock, UART, DDR map, 32 B cache lines), integer fixed-point math, typed views, and 32-byte-aligned buffers. |
| `hal/` | `UART`, `CycleCounter`, `CacheOps`, `CustomInsn`, `NPUDriver` | Low-level HAL for UART I/O, 64-bit `mcycle`/`mcycleh` reads, `Zicbom` D-cache clean/invalidate, RV32 `CUSTOM-0` emission, and NPU command submission. |
| `runtime/` | `crt0.s`, `linker.ld`, `syscalls.c` | Startup assembly, DDR memory layout linker script, and minimal C runtime stubs. |
| `profiling/` | `Profiler`, `ScopedProfile` | Per-phase (`prefill` / `decode`) and per-operator cycle accounting (`PROFILE=1`). |
| `model/` | `ModelConfig`, `ModelWeights`, `ModelLoader` | `.lmdl` image header/checksum validation and typed views over `LQI8 v4` / `v5 HDR` quantized tensors. |
| `kvcache/` | `KVCache` | Concrete single-sequence KV cache with direct `keyRow`/`valRow` and `keysSlice`/`valuesSlice` pointers for zero-copy NPU AXI DMA writes and reads. |
| `backend/` | `CPUKernels`, `Backend`, `npu/NPUSelfTest` | Flat free-function CPU integer kernels (`CPUKernels`), concrete `Backend` dispatching NPU vs. CPU via `useNpu`, and startup NPU self-test. |
| `engine/` | `FlashAttention`, `GreedySampler`, `Transformer`, `InferenceEngine` | Concrete `InferenceEngine::run()`, `Transformer` (`prefill`/`forwardBatch`/`decode`), CUDA-style `FlashAttention` (`TILE_K=64` online softmax calling 5 composable NPU tile micro-ops or bit-exact CPU fallback), and `GreedySampler`. |
| `console/` | `Menu`, `LLMConsole` | Serial interactive menu (`t`/`i`/`s`), `@LLM1` framed UART protocol, and 2 KiB non-blocking TX ring buffer for live token streaming. |
| `host/` | `HostCheck.cpp`, `FakeNPU.cpp`, `NPUVectorGen.cpp` | Host-compiled verification harness (`GEMM == GEMV` & FP32 top-1 checks), bit-exact NPU behavioral model, and RTL simulation vector generator. |

## Build, Run & Verification

### Hardware Synthesis & Programming

Connect the Arty A7-100T over USB, then synthesize the SoC bitstream and program the FPGA:

```bash
make -C Platform prog
```

### Build & Run Firmware on FPGA

```bash
make -C Platform run [LLAMA2=260K|15M|42M|110M|supra50M|smollm2-135M] [WBITS=8|6|4] [CLS_BITS=8|6|4] [CHAT_TEMPLATE=none|alpaca|chatml] [USE_NPU=1|0] [PROFILE=1]
```

#### Make Flags Reference

| Flag | Default | Description |
|---|---|---|
| `LLAMA2` | `260K` | Model preset to build/upload/run (`260K`, `15M`, `42M`, `110M`, `supra50M`, `smollm2-135M`). Automatically selects the `.lmdl` path, tokenizer, and default chat template. |
| `WBITS` | `8` | Weight quantization bit-width (`8` = `int8`, `6` = packed `int6`, `4` = group-wise `int4`) for Transformer layer matrices (`wq`, `wk`, `wv`, `wo`, `w1`, `w2`, `w3`), unpacked in hardware by the NPU (`0x4E08_0880`). |
| `CLS_BITS` | `$(WBITS)` | Weight quantization bit-width (`8`, `6`, or `4`) for the final classifier (`lm_head`). For example, `WBITS=4 CLS_BITS=8` (`w4c8`), `WBITS=4 CLS_BITS=6` (`w4c6`), or `WBITS=6 CLS_BITS=6` (`w6c6`). |
| `CHAT_TEMPLATE` | Auto per model | Prompt template applied by the host console (`none` for TinyStories, `alpaca` for `supra50M`, `chatml` for `smollm2-135M`). |
| `PROFILE` | `0` | Set `PROFILE=1` (or pass `--profile` to `upload.py`) to display detailed per-op Prefill/Decode cycle tables and NPU counters after generation. Default (`0`) shows only the generated text and compact summary table. |
| `USE_NPU` | `1` | Enable NPU acceleration (`1`, default) or run strictly on the pure CPU integer baseline (`0`) using the same bitstream for direct CPU vs. NPU comparison. |
| `MAX_SEQ` | `1024` | Maximum context length exported when quantizing HuggingFace models via `make -C Platform model`. |

#### Supported Model Presets

| `LLAMA2` Preset | Source Checkpoint | Tokenizer | Default `CHAT_TEMPLATE` | How to Obtain After Cloning |
|---|---|---|---|---|
| `260K` | `karpathy/tinyllamas` (bundled) | `tok512.model` (SentencePiece) | `none` | Included in repo (`stories260K.lmdl`) |
| `15M` / `42M` / `110M` | `karpathy/tinyllamas` | `tokenizer.model` (SentencePiece, 32K) | `none` | `./setup_env.sh --models`, then `make -C Platform run LLAMA2=<size>` (supports `w4c4`, `w4c6`, `w4c8`, `w6c6`, `int8`) |
| `supra50M` | `SupraLabs/Supra-50M-Instruct` | `tokenizer.json` (HF BPE, 32K) | `alpaca` | `./setup_env.sh --hf-models`, then `make -C Platform run LLAMA2=supra50M` (or `WBITS=4 CLS_BITS=8` for `w4c8`) |
| `smollm2-135M` | `HuggingFaceTB/SmolLM2-135M-Instruct` | `tokenizer.json` (HF BPE, 49K) | `chatml` | `./setup_env.sh --hf-models`, then `make -C Platform run LLAMA2=smollm2-135M WBITS=4 CLS_BITS=6` (or `w4c8`, `w6c6`, `int8`) |

Common invocations:

```bash
make -C Platform run                                          # stories260K (int8, bundled)
make -C Platform run LLAMA2=15M                               # stories15M (int8)
make -C Platform run LLAMA2=15M WBITS=4                       # stories15M (int4 layers & classifier)
make -C Platform run LLAMA2=42M                               # stories42M (int8)
make -C Platform run LLAMA2=42M WBITS=6                       # stories42M (int6 layers & classifier, w6c6)
make -C Platform run LLAMA2=42M WBITS=4 CLS_BITS=8            # stories42M (int4 layers + int8 classifier, w4c8)
make -C Platform run LLAMA2=110M                              # stories110M (int8)
make -C Platform run LLAMA2=110M WBITS=4 CLS_BITS=8           # stories110M (int4 layers + int8 classifier, w4c8)
make -C Platform run LLAMA2=110M WBITS=4 CLS_BITS=6           # stories110M (int4 layers + int6 classifier, w4c6)
make -C Platform run LLAMA2=110M WBITS=6                      # stories110M (int6 layers & classifier, w6c6)
make -C Platform run LLAMA2=supra50M                          # Supra-50M-Instruct (int8, Alpaca)
make -C Platform run LLAMA2=supra50M WBITS=4 CLS_BITS=8       # Supra-50M-Instruct (w4c8, Alpaca)
make -C Platform run LLAMA2=smollm2-135M WBITS=4 CLS_BITS=6   # SmolLM2-135M-Instruct (w4c6, ChatML)
make -C Platform run LLAMA2=smollm2-135M WBITS=4 CLS_BITS=8   # SmolLM2-135M-Instruct (w4c8, ChatML)
make -C Platform run LLAMA2=smollm2-135M WBITS=6              # SmolLM2-135M-Instruct (w6c6, ChatML)
make -C Platform run LLAMA2=smollm2-135M                      # SmolLM2-135M-Instruct (int8, ChatML)
make -C Platform run USE_NPU=0                                # Pure CPU integer baseline
make -C Platform run LLAMA2=15M PROFILE=1                     # Print detailed per-op profiling tables
```

- The board must be in the bootloader before each `make run`: run `make -C Platform prog` first, or press **CPU Reset** if the uploader prints `No bootloader yet`.
- The firmware verifies the NPU at startup with a self-test and falls back to the CPU backend if the NPU is unavailable or built with `USE_NPU=0`.

### Additional Build & Verification Targets

```bash
make -C Platform sw_build                                       # Build ELF/binary under Platform/build/sw/
make -C Platform model LLAMA2=supra50M                          # Quantize a preset checkpoint to .lmdl
make -C Platform host_check LLAMA2=260K                         # Verify CPU == NPU bit-exactness & FP32 agreement on host
make -C Platform host_check LLAMA2=supra50M                     # Verify Supra-50M-Instruct on host
(cd Platform/sw && python3 -m unittest test_llama2_host)        # Host UART terminal unit tests (no board needed)
make -C Platform/sw npu_sim                                     # NPU RTL simulation & vector check (iverilog + vvp)
```

## Llama2 on Tiny RISC-V

### DDR3 Memory Map

Models live in a dedicated DDR3 region separate from firmware and heap:

| Address Range | Use |
|---|---|
| `0x6000_0000`–`0x63FF_FFFF` | Firmware, then heap (KV cache and runtime buffers) |
| `0x6400_0000`–`0x6FBF_FFFF` | Model image (`*.lmdl`, up to 188 MiB) |
| `0x6FC0_0000`–`0x6FFF_FFFF` | Stack |

`make run` uploads the model image over JTAG only when DDR3 does not already hold the same image (checked via the 32-byte header containing magic `LMDL`, size, checksum, and name). Subsequent runs upload only the firmware. Pass `--force-model` to `Platform/sw/upload.py` to force a model re-upload. At startup the firmware checks the image checksum and prints `[MODEL] ... checksum ok`.

### UART Menu

After `make run` opens the serial console, use the following menu options:

| Key | Action |
|---|---|
| `t` | Run fixed-prompt inference (`Once upon a time`) and return to the menu |
| `i` | Enter interactive inference (`prompt>`, `/exit` to return to menu) |
| `s` | System info (platform constants, DDR3 range, clock, model region) |

The host terminal supports both SentencePiece (`.model` for TinyStories `260K`/`15M`/`42M`/`110M`) and HuggingFace BPE (`tokenizer.json` for `Supra-50M-Instruct`, `SmolLM2-135M-Instruct`, and other HF models). Each request accepts up to 255 bytes of prompt text and generates up to 128 new tokens (`MAX_NEW_TOKENS`). All reported timings come from the on-chip 64-bit cycle counter (`mcycle`/`mcycleh`), excluding UART transfer time.

### Integer Model Format (`Platform/tools/quantize_llama2.py`)

`quantize_llama2.py` converts both FP32 `llama2.c` `.bin` checkpoints (`LQI8 v4`) and HuggingFace `LlamaForCausalLM` safetensors directories (`LQI8 v5`) into full-integer `.lmdl` images (no floating point on the FPGA):

- Layer matmul weights are quantized to `int8` (`WBITS=8`), packed `int6` (`WBITS=6`, unpacked in hardware by the NPU), or group-wise packed `int4` (`WBITS=4`) with per-row scales.
- The token embedding table is quantized per row; the classifier supports `CLS_BITS=8|6|4` independently of `WBITS` (e.g., `w4c6`, `w6c6`, `w4c8`).
- Softmax `exp`, SiLU, and RoPE `cos`/`sin` are stored as lookup tables in the model image; `rmsnorm` uses integer square root.
- `LQI8 v5` stores per-model `bos`/`eos`/`alt_eos` token IDs and supports arbitrary `rms_norm_eps` and `rope_theta` directly from `config.json`.
- To quantize any custom HuggingFace `LlamaForCausalLM` directory (fitting within the 188 MiB DDR3 model region):

```bash
python3 Platform/tools/quantize_llama2.py \
    --hf-dir /path/to/hf-model-dir \
    --name mymodel --max-seq 1024 \
    --prompt-style chatml --wbits 4 --cls-bits 6
```

## Optimizations & Performance

Measured on the **Arty A7-100T** at **150 MHz CPU + modular NPU (`0x4E08_0880`, `128 KiB act_sram`) + DDR3-800** (`PROFILE=0`, `40,343` LUTs / `50,039` FFs / `95.5` BRAM36 / `189` DSP48E1, `WNS = +0.062 ns`, `0` failing endpoints) with **software-orchestrated `TILE_K=64` `FlashAttention`**, **128 KiB SRAM-resident multi-token batch prefill**, read-only `CacheOps::cleanRange` cleanup, and **live UART token streaming**:

| Model | Quant / Format | Backend | Prompt / Gen | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Parity vs. `FakeNPU` |
|---|---|---|---:|---:|---:|---:|---:|---|
| `stories260K` | `int8` | NPU (`USE_NPU=1`) | 5 / 128 | **0.0016** | **1,119.86** | **1,113.37** | **0.1150** | **0/128 diffs** |
| `stories260K` | `int8` | CPU (`USE_NPU=0`) | 5 / 128 | 0.3479 | 8.68 | 8.54 | 14.9840 | **0/128 diffs** |
| `supra50M` | `int8` (HDR) | NPU (`USE_NPU=1`) | 40 / 98 | **0.2479** | **24.74** | **23.51** | **4.1690** | **0/98 diffs** |
| `stories110M-w4c6` | `w4c6` | NPU (`USE_NPU=1`) | 5 / 128 | **0.0566** | **20.13** | **20.11** | **6.3643** | **0/128 diffs** |
| `smollm2-135M-w4c6` | `w4c6` (HDR) | NPU (`USE_NPU=1`) | 35 / 128 | **0.4991** | **14.69** | **14.00** | **9.1456** | **0/128 diffs** |

On `stories260K` using the exact same bitstream, NPU acceleration delivers **`223.1×` faster TTFT**, **`129.1×` faster decode**, and **`130.3×` overall speedup** with bit-exact **`CPU == NPU`** parity (`0/128` diffs).

For the full hardware architecture, post-route timing/utilization breakdown, and `PROFILE=1` sustained DDR3-800 bandwidth analysis, see **[OPTIMIZATION.md](OPTIMIZATION.md)**.

## Upstream Attribution & Optional Host Tools

The upstream tools and 32,000-token tokenizer are from [llama2.c at `350e04f`](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb). The checkpoints are from [karpathy/tinyllamas at `0bd21da`](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add). Both upstream projects declare MIT license terms.

### Install Optional Upstream Tools & Checkpoints

```bash
mkdir -p Platform/build Platform/assets/llama2/upstream
git clone https://github.com/karpathy/llama2.c.git Platform/build/llama2-upstream
git -C Platform/build/llama2-upstream archive 350e04fe35433e6d2941dce5a1f53308f87058eb \
    | tar -x -C Platform/assets/llama2/upstream
```

The `260K` FP32 `.bin` and `.pt` files are bundled under `Platform/assets/llama2/tinyllamas/stories260K/`. The optional `15M`, `42M`, and `110M` checkpoints (~1.3 GB) are git-ignored. Download them with `./setup_env.sh --models`, or manually:

```bash
assets="$PWD/Platform/assets/llama2"
source_url=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add
for size in 15M 42M 110M; do
    for ext in bin pt; do
        file="stories$size.$ext"
        curl -fL --retry 2 "$source_url/$file" -o "$assets/tinyllamas/$file" || exit 1
    done
done
```

### Run FP32 Reference on Host

```bash
assets="$PWD/Platform/assets/llama2"
work="$PWD/Platform/build/llama2-host"
mkdir -p "$work"
cp "$assets/tok512.model" "$work/tok512.model"
python3 "$assets/upstream/tokenizer.py" -t "$work/tok512.model"
cc -O3 "$assets/upstream/run.c" -lm -o "$work/run"
"$work/run" "$assets/tinyllamas/stories260K/stories260K.bin" \
    -z "$work/tok512.bin" -t 0 -i 'Once upon a time' -n 32
```

### Upstream Python Sampler

```bash
assets="$PWD/Platform/assets/llama2"
work="$PWD/Platform/build/llama2-export"
mkdir -p "$work"
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 numpy
"$work/venv/bin/python" -m pip install sentencepiece requests tqdm
(
    cd "$assets/upstream" &&
    "$work/venv/bin/python" sample.py --device=cpu \
        --checkpoint=../tinyllamas/stories260K/stories260K.pt \
        --tokenizer=../tok512.model \
        --start='Once upon a time' --temperature=0.0 --max_new_tokens=32
)
```
