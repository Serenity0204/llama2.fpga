# llama2.fpga on Tiny RISC-V SoC Platform

## Table of Contents

- [Platform Overview](#platform-overview)
- [Toolchain & Platform Setup](#toolchain--platform-setup)
- [Software Architecture (`Platform/sw/`)](#software-architecture-platformsw)
- [Build, Run & Verification](#build-run--verification)
- [Developer & Student Tutorial](TUTORIAL.md)
- [Llama2 on Tiny RISC-V](#llama2-on-tiny-risc-v)
- [Optimizations & Performance](#optimizations--performance)
- [Upstream Attribution & Optional Host Tools](#upstream-attribution--optional-host-tools)

## Platform Overview

This repository runs quantized Llama2 inference (`stories260K`, `stories15M`, `stories42M`, and `stories110M`) on an RV32IM Tiny RISC-V SoC targeting the **Arty A7-100T** FPGA, combining a bare-metal C++17 firmware stack with a modular streaming NPU connected via `CUSTOM-0` instructions and a 128-bit AXI4 master.

<img alt="SoC Architecture Diagram" src="images/SoC_Arch_Diagram.svg" />

### RISC-V CPU & SoC Structure

- **ISA**: RV32IM with M-mode `mcycle`/`mcycleh` counters, `fence.i`, and the `Zicbom` cache-block management extension (`clean` / `invalidate` for explicit DMA coherency).
- **CPU & SoC RTL (`Platform/hw/srcs/sources_1/imports/`)**: Contains the CPU pipeline, instruction/data caches, AXI bridges, and SoC top-level in a flat layout. Extending the accelerator does not require modifying CPU RTL.
- **Constraints (`Platform/hw/srcs/constrs_1/new/`)**: `Arty-A7-100T-Master.xdc` and `mig.xdc`.
- **Accelerator (`Platform/hw/srcs/NPU.v` + `Platform/hw/srcs/npu/`)**: Top-level structural wrapper `NPU.v` connecting the CPU `CUSTOM-0` interface and a 128-bit AXI4 master to modular submodules under `Platform/hw/srcs/npu/` (`top/`, `dma/`, `memory/`, `common/`, `sys/`, `compute/linear/`, `compute/attn/`).

### Extended ISA (`CUSTOM-0`)

The platform uses the official RISC-V `CUSTOM-0` R-type opcode to dispatch commands from the CPU to the NPU.

![R-type](images/R-type.png)

- `funct3` selects the accelerator unit (`4` = linear, `6` = attention, `7` = system/status/counters).
- `funct7`, `rs1`, and `rs2` encode the operation, argument registers, and operands.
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

To use the software fallback without issuing `CUSTOM-0` instructions, build with `USE_SOFTWARE_CFU=1`.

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

Activate `env/` in every new shell before running `make run`. Pass `--models` to `./setup_env.sh` to also download the optional `15M`, `42M`, and `110M` checkpoints (~1.3 GB).

## Software Architecture (`Platform/sw/`)

The bare-metal firmware is organized as a modular C++17 codebase under `Platform/sw/`:

| Directory | Key Files | Responsibility |
|---|---|---|
| `common/` | `PlatformConfig.hpp`, `Types.hpp`, `FixedPoint.hpp`, `Span.hpp`, `MatrixView.hpp`, `AlignedBuffer.hpp` | Platform constants (clock, UART, DDR map, cache line size), fixed-point helpers, typed views, and cache-line-aligned buffers. |
| `hal/` | `UART`, `CycleCounter`, `CacheOps`, `CustomInsn`, `NPUDriver` | Low-level hardware abstraction for UART I/O, 64-bit `mcycle`/`mcycleh` reads, `Zicbom` cache maintenance, `CUSTOM-0` emission, and NPU command submission. |
| `runtime/` | `crt0.s`, `linker.ld`, `syscalls.c` | Startup assembly, DDR memory layout linker script, and minimal C runtime stubs. |
| `profiling/` | `Profiler`, `ScopedProfile` | Per-phase (`prefill` / `decode`) and per-operator cycle accounting. |
| `model/` | `ModelConfig`, `ModelWeights`, `ModelLoader` | `.lmdl` image header/checksum validation and typed views over quantized model tensors. |
| `kvcache/` | `KVCacheInterface`, `ContiguousKVCache` | Abstract KV cache interface with a contiguous backing implementation. |
| `backend/` | `ComputeBackendInterface`, `cpu/` (`CPUBackend`, `CPUGemm`, `CPUGemv`, `CPUVectorOps`), `npu/` (`NPUBackend`, `NPUSelfTest`) | Pluggable compute backends for CPU integer reference kernels and NPU execution, plus startup self-test. |
| `engine/` | `SequenceState`, `AttentionInterface`, `StandardAttention`, `NPUAttention`, `SamplerInterface`, `GreedySampler`, `Transformer`, `InferenceEngine` | Transformer execution engine with explicit `prefill()` (GEMM) and `decode()` (GEMV) paths, pluggable attention and sampling, and sequence state management. |
| `console/` | `Menu`, `LLMConsole` | Serial interactive menu and `@LLM1` framed UART inference protocol. |
| `tests/` | `PlatformTest` | On-board cycle counter and platform sanity tests. |
| `host/` | `HostCheck.cpp`, `FakeNPU.cpp`, `NPUVectorGen.cpp` | Host-compiled verification harness, software NPU model, and RTL simulation vector generator. |

For step-by-step guides on implementing custom KV caches, FlashAttention, hardware accelerators, samplers, or speculative decoding, see **[TUTORIAL.md](TUTORIAL.md)**.

## Build, Run & Verification

### Hardware Synthesis & Programming

Connect the Arty A7-100T over USB, then synthesize the SoC bitstream and program the FPGA:

```bash
make -C Platform prog
```

### Build & Run Firmware on FPGA

```bash
make -C Platform run [LLAMA2=260K|15M|42M|110M] [WBITS=8|4] [CLS_BITS=8|4] [USE_SOFTWARE_CFU=1] [PROFILE=1]
```

Common invocations:

```bash
make -C Platform run                         # stories260K (int8, NPU backend)
make -C Platform run LLAMA2=15M              # stories15M (int8, NPU backend)
make -C Platform run LLAMA2=15M WBITS=4      # stories15M (int4 weights & classifier)
make -C Platform run LLAMA2=42M              # stories42M (int8, NPU backend)
make -C Platform run LLAMA2=110M             # stories110M (int8, NPU backend)
make -C Platform run USE_SOFTWARE_CFU=1      # CPU integer backend fallback
make -C Platform run LLAMA2=15M PROFILE=1    # Print detailed per-op profiling tables
```

- By default (`PROFILE=0`), only the generated text and the compact summary table are printed. Pass `PROFILE=1` (or `--profile` to `Platform/sw/upload.py`) to display the detailed per-op Prefill/Decode profiling tables and NPU hardware counters.
- The board must be in the bootloader before each `make run`: run `make -C Platform prog` first, or press **CPU Reset** if the uploader prints `No bootloader yet`.
- The firmware verifies the NPU at startup with a self-test and falls back to the CPU backend if the NPU is unavailable or built with `USE_SOFTWARE_CFU=1`.

### Additional Build & Verification Targets

```bash
make -C Platform sw_build                        # Build ELF/binary under Platform/build/sw/
make -C Platform model LLAMA2=110M               # Quantize a checkpoint to .lmdl
make -C Platform host_check LLAMA2=260K          # Verify CPU == NPU bit-exactness & FP32 agreement on host
(cd Platform/sw && python3 -m unittest test_llama2_host)  # Host UART terminal unit tests (no board needed)
make -C Platform/sw npu_sim                      # NPU RTL simulation & vector check (iverilog + vvp)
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
| `p` | Cycle counter test |
| `a` | Platform test |
| `s` | System info (platform constants, DDR3 range, clock, model region) |

The `260K` model uses `tok512.model`; `15M`, `42M`, and `110M` use the 32,000-token `tokenizer.model`. Both are stored under `Platform/assets/llama2/`. Each request accepts up to 255 bytes of prompt text and generates up to 128 new tokens (`MAX_NEW_TOKENS`). All reported timings come from the on-chip 64-bit cycle counter (`mcycle`/`mcycleh`), excluding UART transfer time.

### Integer Model Format (`Platform/tools/quantize_llama2.py`)

`quantize_llama2.py` converts FP32 `llama2.c` checkpoints into `.lmdl` full-integer images using symmetric quantization (no floating point on the FPGA):

- Layer matmul weights are quantized to `int8` (or packed `int4` with `WBITS=4`) with per-row scales.
- The token embedding table is quantized per row and shared with the classifier (`CLS_BITS=8|4`).
- Activations use static per-tensor scales calibrated over self-generated prompts.
- The residual stream is `int16`; matmul inputs, `q`/`k`/`v`, and the KV cache are `int8`.
- Softmax `exp`, SiLU, and RoPE `cos`/`sin` are stored as lookup tables in the model image; `rmsnorm` uses integer square root.
- The script also emits `stories<size>-fp32-ref.txt` containing greedy FP32 reference tokens for five test prompts.

## Optimizations & Performance

For SoC clock unification, CPU/NPU microarchitecture design, profiling analysis, post-route timing, FPGA resource utilization, and real-board benchmark results across `260K`, `15M`, `42M`, and `110M`, see **[OPTIMIZATION.md](OPTIMIZATION.md)**.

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
