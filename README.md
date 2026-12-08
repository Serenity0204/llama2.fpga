# TinyRISC-V SoC Platform 

## Table of Contents 
- [Understand the TinyRISC-V SoC platform.](#tinyrisc-v-soc-platform)
- [Set up Vivado and the RISC-V toolchain.](#toolchain-setup)
- [Clone and set up the `TinyRISC-V SoC Platform`.](#platform-setup)
- [Program the FPGA and run the Llama2 firmware.](#running-the-platform)
- [Build and test Llama2.](#llama2-on-tiny-risc-v)
## Introduction
Throughout AAML 2026, we will use the TinyRISC-V SoC Platform to explore hardware/software co-design for machine-learning acceleration. The platform integrates a RISC-V CPU and a customizable ML accelerator connected through custom instructions and AXI. In Lab 0, you will set up the required tools, program the reference SoC onto the FPGA, and run the platform tests to verify the development environment.

## TinyRISC-V SoC Platform

### RISC-V CPU
For a CPU to function, it must rely on the Instruction Set Architecture (ISA). An instruction set is a predefined list of commands that determines which operations the hardware can understand and execute. In this Lab, we use **RISC-V**, an open source ISA.  

Our CPU supports RV32IM, with M-mode only supporting `mcycle` and `mcycleh`, and it also supports the `fence.i` instructions.  

Moreover, the hardware supports `CBO` (Cache-Block Management Operations). We implement the `zicbom` extension, which allows software to manually manage cache coherence by cleaning or invalidating cache blocks.
<img alt="image" src="images/SoC_Arch_Diagram.svg" />

### Extended ISAs
ISA is divided into two levels: the Base ISA and the Extended ISAs.  

- Base ISA: For RV32I as an example. it only defines the basic integer instructions that a CPU must support, such as `add`, `lw`, `sw`, and `beq`.
- Extended ISA: Depending on specific computational needs — such as floating-point arithmetic, vector and matrix processing, or even AI tensor operations — we can selectively incorporate these extensions into CPU designs.
  
The official specification reserves blank opcodes (such as custom-0), allowing developers like us to extend R-type formatted custom instructions.  

![R-type](images/R-type.png)
- We referenced custom-0 and R-type
- Custom-0 is an opcode retained by the official
- NPU can be controlled by function3 and function7

**Adding A Custom Instruction**
1. Choose a `funct3/funct7` pair. `cfu_op0`..`cfu_op7` select `funct3=0..7`
3. Implement the hardware behavior in `../hw/srcs/NPU.v`
3. Implement the software fallback in `app/software_cfu.cc`
4. Add a functional or cycle-counting test in `project/<your own test>.cc` or another project source, then register it in the appropriate Lab submenu in `project/proj_menu.cc`  

Build with `USE_SOFTWARE_CFU=1` when you want to test the software fallback without issuing `CUSTOM-0` instructions.  
If the extension adds a new menu item, register its function in the appropriate Lab submenu in `project/proj_menu.cc`.

### NPU (block)
In this platform, `NPU` is the name of the customizable accelerator block connected to the RISC-V CPU. The CPU runs the application and remains responsible for program control. Software explicitly invokes the NPU only for selected compute-intensive operations.

The CPU communicates with the NPU through a request-response interface based on a `CUSTOM-0` instruction. `funct3` and `funct7` select the operation, while `rs1` and `rs2` provide two 32-bit operands. The CPU asserts `NPU_start` to begin an operation, which may take one or more cycles. When the operation finishes, the NPU places a 32-bit result on `NPU_out` and asserts `NPU_done`; the CPU then writes the result to `rd` and continues execution.

```
                      CUSTOM-0 request/result
+--------------------+ <=====================> +--------------------+
| RISC-V CPU         |                         | Customizable NPU   |
| Application        |                         | Compute / Control  |
+---------+----------+                         +----------+---------+
          | CPU cache / AXI                               | AXI4 master
          +-------------------+     +---------------------+
                              v     v
                         AXI Interconnect
                                |
                           Shared DDR3
```

### AXI
We provide a handy introduction to the basic concepts of AXI to help you with Lab 1 and Lab 2. </br>
Make sure to use your NYCU account to have access to these slides.

> [Learn more about AXI](https://docs.google.com/presentation/d/1PH9ZFxNuDXuPgTCY71MiiTLlWc80MGeT7lYO-IY-NLg/edit?usp=sharing)

## Porting TinyRISC-V SoC to FPGA
This section will guide you through the core three steps from installing the toolchain, cloning the platform, to running the platform.

### Toolchain Setup
#### Step 0: Get Your FPGA Board
**Arty A7-100T** is used in this course, contact the TAs if you haven't get one.
#### Step 1: Install Vivado
- Install Vivado
We recommend you use version 2023.2 or version 2024.1
> [Vivado Download page](https://www.xilinx.com/support/download/index.html/content/xilinx/en/downloadNav/vivado-design-tools/2023-2.html)

```{note}
For Windows users, please install **all of your toolchains** under **WSL (Ubuntu)** rather than on Windows to prevent any environment setup issues.
```

- Add vivado to your PATH
- Make sure vivado is installed correctly on your machine before you start by running:
``` bash
$ vivado -version
```
- Since the full package of Vivado is pretty big, you may check only the `Artix-7` option to save disk space and download time, and please note that the Vivado can take up to 8 hours to download, so plan to do that ahead of time!
![vivado_option](images/vivado_option.png)
#### Step 2: Install RISC-V toolchain ([Download linux-ubuntu](https://github.com/sifive/freedom-tools/releases/tag/v2020.08.0))
Open your terminal and execute the following commands to download and extract the toolchain:
![ToolChain](images/riscv_toolchain.png)

Download the August 2020 toolchain from freedom-tools and unpack the binaries to your home directory:
``` bash
$ tar xvfz ~/Downloads/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14.tar.gz
```

Add the toolchain to your PATH in your `.bashrc` or `.zshrc`:
``` bash
export PATH=$HOME/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin:$PATH
```

### Platform Setup

#### Step 0: Initial Preparation
Prepare a clean directory in your Linux environment and navigate into it.
#### Step 1: Clone the Repository
```bash
touch {your folder name}
cd {your folder name}
git clone git@github.com:nycu-caslab/TinyRISC-V-SoC-Platform.git
```
#### Step 2: Set Permissions
```bash
cd CUSTOM_SoC_Platform/Platform
chmod +x hw/run_hw.sh
```
#### Step 3: Set up the host environment
From the repository root, run the setup script. It checks the RISC-V toolchain,
Vivado, the Llama2 assets and the serial port, and creates a Python virtual
environment in `env/` with the packages from `requirements.txt`.
```bash
./setup_env.sh
source env/bin/activate
```
Activate `env/` in every new shell before `make run`. Pass `--models` to also
download the optional 15M/42M/110M checkpoints (about 1.3 GB).

### Running the Platform
#### Step 1: Hardware Synthesis and FPGA Bitstream Programming
- Connect the FPGA board to your machine by the USB port
- Run the following command to synthesize the hardware and program the bitstream into the FPGA board
```bash
make prog
```
- Make sure this step is done correctly before moving to the next step

#### Step 2: Running the Software

From `Platform`, build and upload the Llama2 firmware with the existing bitstream running.

```bash
make run
```

Press CPU Reset when the uploader prints `Listening on ...`. In the main menu,
press `t` for a fixed prompt or `i` for interactive inference. The bundled
weights and SentencePiece model live under `Platform/assets/llama2/` and survive
`make clean`. See [Llama2 setup and testing](#llama2-on-tiny-risc-v).

## Llama2 on Tiny-RISC-V

The firmware runs TinyStories 260K from DDR using Q8_0 weights, RV32IM integer
dot products, and software floating point. It embeds `stories260K-q8.bin`
from `Platform/assets/llama2/` in `main.bin`. The Python terminal loads
`tok512.model` from the same directory. It sends prompt token IDs over UART
and decodes the generated IDs once generation finishes.

To build the ELF and binary under `Platform/build/sw/`, run this command
from the repository root.

```sh
make -C Platform sw_build
```

### UART inference

Run `./setup_env.sh` and `source env/bin/activate` first; SentencePiece is
needed for the Llama2 menu entries.

Follow [Running the Platform](#running-the-platform) to open the UART menu.
Press `t` to run the fixed prompt `Once upon a time` and return to the menu.
Press `i` to enter `prompt>` and try `Once upon a time` followed by
`One day, Lily found`. Wait for each continuation to finish before entering
another prompt. Each request accepts up to 255 bytes and generates up to 128
new tokens (`kMaxNewTokens` in `Platform/sw/llama2/transformer.h`). The board
sends the tokens after generation finishes; the terminal then prints the prompt
and continuation character by character, followed by a statistics table. Enter
`/exit` to return to the menu or `s` at the menu for system information.
Ctrl+C closes the terminal.

All timings come from the FPGA cycle counter and the reported clock frequency,
so UART transfer is excluded. `TTFT` covers prefill and the first token.
`Decode speed` is the token rate after the first token, and `Overall speed`
divides all generated tokens by the total time. A metric without enough output
is reported as `N/A`.

Run the host terminal unit tests, which need no board, from `Platform/sw`:

```sh
python3 -m unittest test_llama2_host
```

### Optional host tools and models

The tools and 32,000-token tokenizer are from [llama2.c at `350e04f`](https://github.com/karpathy/llama2.c/tree/350e04fe35433e6d2941dce5a1f53308f87058eb).
The checkpoints are from [karpathy/tinyllamas at `0bd21da`](https://huggingface.co/karpathy/tinyllamas/tree/0bd21da7698eaf29a0d7de3992de8a46ef624add).
Both upstream projects declare MIT terms. See the [upstream license](Platform/sw/llama2/LICENSE).

To install the optional upstream tools, use these commands from the repository
root.

```sh
mkdir -p Platform/build Platform/assets/llama2/upstream
git clone https://github.com/karpathy/llama2.c.git Platform/build/llama2-upstream
git -C Platform/build/llama2-upstream archive 350e04fe35433e6d2941dce5a1f53308f87058eb \
    | tar -x -C Platform/assets/llama2/upstream
```

The original 260K FP32 `.bin` and PyTorch `.pt` are under
`Platform/assets/llama2/tinyllamas/stories260K/`. The optional 15M,
42M, and 110M checkpoints use the 32,000-token tokenizer in `upstream/`.
Those six files, about 1.3 GB, are git-ignored because GitHub rejects files
over 100 MB. Download them into the local asset directory with
`./setup_env.sh --models`, or manually:

```sh
assets="$PWD/Platform/assets/llama2"
source_url=https://huggingface.co/karpathy/tinyllamas/resolve/0bd21da7698eaf29a0d7de3992de8a46ef624add
for size in 15M 42M 110M; do
    for ext in bin pt; do
        file="stories$size.$ext"
        curl -fL --retry 2 "$source_url/$file" -o "$assets/tinyllamas/$file" || exit 1
    done
done
```

Run the 260K FP32 model on the host after installing the upstream tools.

```sh
assets="$PWD/Platform/assets/llama2"
work="$PWD/Platform/build/llama2-host"
mkdir -p "$work"
cp "$assets/tok512.model" "$work/tok512.model"
python3 "$assets/upstream/tokenizer.py" -t "$work/tok512.model"
cc -O3 "$assets/upstream/run.c" -lm -o "$work/run"
"$work/run" "$assets/tinyllamas/stories260K/stories260K.bin" \
    -z "$work/tok512.bin" -t 0 -i 'Once upon a time' -n 32
```

### Reproduce the FPGA weights

TinyStories 260K uses `dim=64` and `hidden_dim=172`. Q8_0 group size 4 divides
both matmul input widths. Use CPU PyTorch to export a new copy under `build/`
and compare it with the bundled files.

```sh
assets="$PWD/Platform/assets/llama2"
work="$PWD/Platform/build/llama2-export"
mkdir -p "$work"
python3 -m venv "$work/venv"
"$work/venv/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.5.1 numpy
PYTHONPATH="$assets/upstream" "$work/venv/bin/python" - \
    "$assets/tinyllamas/stories260K/stories260K.pt" "$work/stories260K-q8.bin" <<'PY'
import sys
import torch
from export import load_checkpoint, version2_export

torch.set_num_threads(1)
version2_export(load_checkpoint(sys.argv[1]), sys.argv[2], group_size=4)
PY
cmp "$work/stories260K-q8.bin" "$assets/stories260K-q8.bin"
```

The same environment can run the upstream Python sampler. Start it from
`upstream/` so it can load `configurator.py`.

```sh
"$work/venv/bin/python" -m pip install sentencepiece requests tqdm
(
    cd "$assets/upstream" &&
    "$work/venv/bin/python" sample.py --device=cpu \
        --checkpoint=../tinyllamas/stories260K/stories260K.pt \
        --tokenizer=../tok512.model \
        --start='Once upon a time' --temperature=0.0 --max_new_tokens=32
)
```
