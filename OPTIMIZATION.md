# Optimization & Performance Report

This document details the hardware/software co-design optimizations, **NPU v6** (`0x4E06_0840`) architecture, SoC clock unification, profiling methodology, post-route timing/resource utilization, and verified real-FPGA results for `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`).

---

## 1. Executive Summary & Headline Results

All FPGA numbers below are measured on real **Arty A7-100T** hardware using the on-chip 64-bit `mcycle`/`mcycleh` counter (excluding UART transfer), generating **128 tokens** from `"Once upon a time"` (or default Alpaca/ChatML prompt for Instruct models) with `PROFILE=0` (full async Command FIFO) unless noted otherwise.

### End-to-End Real-FPGA Comparison (81.25 MHz Single Clock)

| Configuration | Model | Quant | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Speedup vs. NPU v5 | Speedup vs. CPU / Legacy 50 MHz |
|---|---|---|---:|---:|---:|---:|---:|---|
| Legacy 50 MHz NPU | `stories260K` | int8 | 0.10 | 26.0 | — | — | — | 1.00x Legacy |
| Legacy 50 MHz NPU | `stories110M` | int8 | 17.5 | 0.26 | — | — | — | 1.00x Legacy |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories260K` | int8 | 0.240 | 13.89 | 13.64 | 9.383 | — | 1.00x CPU |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories15M` | int8 | 6.885 | 0.34 | — | 379.33 | — | 1.00x CPU |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `stories260K` | int8 | 0.015 | 136.40 | 135.29 | 0.946 | 1.00x | 9.88x CPU / 5.25x Legacy |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `stories15M` | int8 | 0.081 | 33.90 | 33.44 | 3.828 | 1.00x | 99.7x CPU |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `stories15M-w4c4` | int4 | 0.074 | 42.05 | 41.37 | 3.094 | 1.00x | 123.7x CPU |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `stories42M` | int8 | 0.193 | 14.25 | 14.05 | 9.107 | 1.00x | — |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `stories110M` | int8 | 0.456 | 5.88 | 5.80 | 22.061 | 1.00x | 22.6x decode / 38.4x TTFT Legacy |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `Supra-50M-Instruct` | int8 (`v5` HDR) | 2.760 | 8.71 | 7.13 | 14.590 | 1.00x | — |
| NPU v5 (`NVEC=4, ACT=32 KiB`) | `SmolLM2-135M-Instruct` | `w4c8` (`v5` HDR) | 6.254 | 3.67 | 3.13 | 40.853 | 1.00x | — |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `stories260K` | int8 (`v4`) | **0.008** | **908.62** | **869.05** | **0.147** | **6.66x** (TTFT **1.88x**) | **65.4x** CPU / **34.9x** Legacy |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `stories15M` | int8 (`v4`) | **0.034** | **64.02** | **63.44** | **2.018** | **1.89x** (TTFT **2.38x**) | **188.3x** CPU (TTFT **202.5x**) |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `stories15M-w4c4` | int4 (`v4`) | **0.029** | **99.95** | **98.51** | **1.299** | **2.38x** (TTFT **2.55x**) | **294.0x** CPU |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `stories42M` | int8 (`v4`) | **0.070** | **24.68** | **24.54** | **5.217** | **1.73x** (TTFT **2.76x**) | **99.8%** NPU busy |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `stories110M` | int8 (`v4`) | **0.156** | **9.70** | **9.66** | **13.246** | **1.65x** (TTFT **2.92x**) | **37.3x** decode / **112.2x** TTFT Legacy |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `stories110M-w4c8` | `w4c8` (`v4`) | **0.126** | **14.18** | **14.09** | **9.085** | **2.41x** vs v5 int8 | **54.5x** decode / **138.9x** TTFT Legacy |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `Supra-50M-Instruct` | int8 (`v5` HDR) | **1.044** (40-tok Alpaca) | **18.53** | **15.61** | **6.280** (98 tok to EOS) | **2.13x** (TTFT **2.64x**) | 12L GQA 8/4, zero FP |
| **NPU v6 (`NVEC=8, ACT=64 KiB`)** | `SmolLM2-135M-Instruct` | `w4c8` (`v5` HDR) | **2.369** (35-tok ChatML) | **9.85** | **8.38** | **15.268** | **2.68x** (TTFT **2.64x**) | 30L GQA 9/3, 49K vocab, zero FP |

> **Async Command FIFO Gain**: On `stories260K`, disabling async overlap (`PROFILE=1` per-op sync) yields `769.36 tok/s`, whereas full async FIFO execution (`PROFILE=0`) reaches **`908.62 tok/s`** (**+18.1%** pure CPU/NPU overlap speedup). On `42M` and `110M`, async FIFO keeps the NPU busy for **99.1%–99.8%** of total decode cycles, sustaining **~1,068–1,092 MB/s** end-to-end system DDR3 throughput (including all non-linear ops).

### Correctness & FP32 Agreement (`host_check` on NPU v6)

Host verification compiles the firmware's engine, backend, attention, and model code against `FakeNPU` (bit-exact with NPU v6 RTL) and verifies `GEMM == GEMV` bit-identical logits across all 5 prompts per model:

| Model | Format & Quant | FP32 Top-1 Agreement (NPU v6) | Notes |
|---|---|---:|---|
| `stories260K` | `LQI8 v4`, int8 | `607/640` (**94.8%**) | `GEMM == GEMV` 5/5 (+1.0% vs. v5 via single-divide FlashAttention) |
| `stories15M` | `LQI8 v4`, int8 | `512/640` (**80.0%**) | `GEMM == GEMV` 5/5 |
| `stories15M-w4c4` | `LQI8 v4`, int4 | `476/640` (**74.4%**) | `GEMM == GEMV` 5/5 |
| `stories42M` | `LQI8 v4`, int8 | `498/640` (**77.8%**) | `GEMM == GEMV` 5/5 (+0.8% vs. v5) |
| `stories110M` | `LQI8 v4`, int8 | `589/640` (**92.0%**) | `GEMM == GEMV` 5/5 (+0.4% vs. v5) |
| `stories110M-w4c8` | `LQI8 v4`, `w4c8` | `583/640` (**91.1%**) | `GEMM == GEMV` 5/5 (only -0.9% vs. int8 at 14.18 tok/s) |
| `Supra-50M-Instruct` | `LQI8 v5` HDR, int8 | `584/612` (**95.4%**) | `GEMM == GEMV` 5/5; real FPGA matches coherent Instruct output |
| `SmolLM2-135M-Instruct` | `LQI8 v5` HDR, `w4c8` | `105/128` (**82.0%**, P1) / `505/636` (**79.4%**, 5P) | `GEMM == GEMV` 5/5 (+2.3% on P1 vs. v5) |

---

## 2. SoC Clock Unification (50 MHz → 81.25 MHz) & Zero AXI CDC

### Eliminating Clock-Domain Crossings

Previously, the CPU and NPU ran in a separate 50 MHz clock domain from the DDR3 MIG UI clock (81.25 MHz), introducing asynchronous AXI clock-domain crossings (CDC) across the SmartConnect.

- The entire SoC—CPU, I$/D$ AXI bridges, NPU v6, AXI SmartConnect, UART, and MIG UI—runs synchronously on `mig_7series_0/ui_clk` at **81.25 MHz**.
- `smartconnect_0` uses `NUM_CLKS = 1`, with `multiple_clock = 0` and `TIMING-6 = 0` in Vivado timing checks.

### Surgical CPU RTL Timing Fixes

Seven targeted timing optimizations were applied inside the flat `Platform/hw/srcs/sources_1/imports/` layout to close timing cleanly at 81.25 MHz without restructuring CPU modules:

1. **`Register.v`**: Converted register file to posedge-triggered writes with write-first forwarding bypass.
2. **`RAS.v`**: Added `raw_predict_valid_o` fast-path to break the branch prediction critical path.
3. **`Backend_top.v` / `Exec.v`**: Moved `ForwardUnit` muxing from the EX stage back to the ID→EX pipeline boundary.
4. **`PipelineCtrl.v`**: Introduced `mem_fast_elig` and decoupled `dcache_hit_i` from `admit_stall` / `EX_clear`.
5. **`dcache_pro.v`**: Registered `data_o_sel`.
6. **`data_block32B.v`**: Decoupled `data_i` fanout.
7. **`lB_queue.v`**: Simplified queue admission to `accept = ~full`.

### Zero-Overhead D-Cache Reset Coherency Fix

Because `way_32Bx512.v` stores `vld_arr` and `dty_arr` in compact `DistributedRAM`, stale dirty lines could survive a CPU Reset + JTAG-AXI reload and corrupt newly loaded data.

- **Hardware**: Added a `RST_CLEAR` state in `dcache_pro.v` that clears all 512 sets in **512 cycles (6.3 µs)** upon `!rst_n` while holding `dcache_rdy_o = 0`. Zero extra LUT/FF cost.
- **Software**: Paired with `CacheOps::invalidateRange` (`Zicbom`) in `ModelLoader::openImage`.

---

## 3. Data-Driven Bottleneck Analysis (CPU → NPU v5 → NPU v6)

Each hardware generation directly targeted the measured `mcycle` bottleneck of the previous generation:

1. **CPU Baseline (`81.25 MHz`, `USE_SOFTWARE_CFU=1`) → NPU v5**:
   - `gemv` consumed **79.9%** (`stories260K`) and **97.7%** (`stories15M`, `232.75M` cyc/tok) of decode cycles.
   - Replacing the legacy 50 MHz 4×4 systolic array with a single-clock 128-bit streaming linear engine + block attention unit (NPU v5) saturated **89%–92%** of the Arty A7-100T's 1,300 MB/s DDR3-650 peak, delivering **99.7x–123.7x** over CPU on `15M` and **22.6x** over legacy NPU on `110M`.
2. **NPU v5 → NPU v6**:
   - After `gemv*` saturated DDR3, CPU vector ops (`rmsnorm`, `ffn_swiglu`, `attn_softmax`, `rope`) consumed **36%–39%** of decode cycles on `42M`/`110M`, **52.7%** on `SmolLM2-135M (w4c8)`, and **>75%** on `260K`, while prefill reused each weight only `NVEC=4` times.
   - NPU v6 adds an **Elementwise/LUT VPU (`funct3=5`)**, **Fused Online-Softmax FlashAttention (`funct3=6, op=2`)**, **DSP48E1-SIMD `NVEC=8`** + **`64 KiB act_sram`**, and a **Non-blocking Command FIFO**, pushing `42M`/`110M` decode to **88%–90% pure DDR3 weight streaming** and cutting prefill TTFT by **2.4x–2.9x**!

---

## 4. Modular NPU v6 Architecture (`0x4E06_0840`)

The accelerator top-level `Platform/hw/srcs/NPU.v` (`INFO = 0x4E06_0840`, `NVEC = 8`, `ACT = 64 KiB`) preserves the exact external `CUSTOM-0` + 128-bit AXI4 port list and wires **28 submodules** cleanly under `Platform/hw/srcs/npu/`:

| Directory | Modules | Role |
|---|---|---|
| `Platform/hw/srcs/` | `NPU.v` | Top-level structural wrapper (`CUSTOM-0` + 128-bit AXI4 master). |
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_cmd_fifo.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Command decoding (`funct7[5]` async bit), arg regfile, depth-8 command snapshot FIFO (`264b`), unit dispatcher (`funct3` 4/5/6/7), and perf counters. |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | 128-bit AXI4 burst read/write DMA engines and 4-unit arbiter. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | On-chip **64 KiB** activation SRAM (`4096 × 128b`, 16 BRAM36) and 4-unit arbiter. |
| `npu/common/` | `mac_lanes_pair.v`, `mac_lanes.v`, `requant_pipe.v`, `sync_fifo.v` | Dual-lane DSP48E1 SIMD MAC pair, pipelined int32→int8/16 requantizer, and sync FIFOs. |
| `npu/sys/` | `sys_unit.v` | `INFO` (`0x4E06_0840`), counters, `DMA_LOAD`/`DMA_STORE`, and `SYS_WAIT` (`op=5`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v` | Streaming GEMV/GEMM (`funct3=4`, `NVEC=8`, W8/W4, fused requant & 2-beat `argmax`). |
| `npu/compute/vec/` | `vec_unit.v`, `vec_ctrl.v`, `vec_math.v`, `vec_dp.v` | Elementwise/LUT VPU (`funct3=5`): `RMSNorm` (v4/v5 HDR), `RoPE`, `SwiGLU8`, `SwiGLU16Dyn`, `ResAdd32`, `Requant`. |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_score_dp.v`, `attn_value_dp.v`, `attn_flash_dp.v` | Block GQA attention (`funct3=6`): legacy `SCORES`/`VALUES` (`op=0/1`) + fused **FlashAttention** (`op=2`). |

### Key Hardware Features

1. **DSP48E1 Dual-Lane SIMD Linear Engine (`linear_unit`, `NVEC = 8`)**:
   - `mac_lanes_pair.v` packs two vector lanes' 8-bit activations sharing the same weight beat into a single 25×18 **DSP48E1** (`A = (x1 << 16) + x0`, exact 1-bit sign-borrow unpack), delivering **128 int8 MACs/cycle** (**256 int4 MACs/cycle**) using **128 DSP48E1s** while **reducing `linear_unit` LUTs by 2,746** compared to LUT-based `NVEC=4` (`11,837 → 9,091` LUTs).
   - 2-stage `ST_CHECK1`/`ST_CHECK2` validation in `linear_ctrl.v` brings NPU OOC WNS to **`+2.476 ns`** at 81.25 MHz.
   - Fused `requant_pipe` and fused hardware **`argmax`** (1-beat for `nvec <= 4`, 2-beat for `nvec = 5..8`) eliminate DDR3 logit writes.
2. **Elementwise / LUT Vector Unit (`vec_unit`, `funct3 = 5`)**:
   - Executes all 6 elementwise/norm/LUT ops directly on `64 KiB act_sram` with zero activation DDR3 traffic, using sequential 32-cycle `isqrt64` + 64-cycle unsigned divider (`vec_math.v`), tagged LUT cache (`257 × 16b`), and tail-byte `WSTRB` masking (supporting non-multiple-of-16 lengths such as `stories260K` `hidden=172`).
   - **100% bit-exact** with `CPUVectorOps.cpp` and `Transformer.cpp::addShiftedResidual`.
3. **Fused Online-Softmax FlashAttention (`attn_flash_dp`, `funct3 = 6, op = 2`)**:
   - Block-tiled (`TILE_LEN = 64`) hardware FlashAttention with BRAM-backed `exp_lut` (`1024 × 16b`, cached by DDR address so loaded only once per model), `score_tile` (`4 KiB`), `p_tile` (`2 KiB`), and 4-bank signed **40-bit `acc_mem`** (zero overflow up to `seq_len = 4096`).
   - Supports multi-block `first_block`/`last_block` state persistence across `KVCacheInterface::visitBlocks()`, final `inv_l = (1 << 47) / l[h]` normalization, and fused `attendRq` requantization directly to `act_sram` — eliminating `attn_softmax` and `attn_requant` completely.
4. **Non-Blocking Command FIFO (`npu_cmd_fifo`) & `SYS_WAIT`**:
   - Depth-8 FIFO (`202` LUTs) snapshots `{unit_sel, op, rs1, rs2, arg0..arg2}` on async enqueue (`funct7[5]=1`) and returns `NPU_done=1` in 1 cycle so CPU can immediately set up subsequent args and overlap execution with zero CPU RTL edits.
   - `SYS_WAIT` (`funct3=7, op=5`) drains the queue and returns `{sticky_err, last_async_val}`.
5. **RTL Simulation & Verification**:
   - Verified via `make -C Platform/sw npu_sim` (`iverilog -g2012 -Wall`, 0 warnings): **1,191 commands**, **175 memory checks**, tested at `STALL = 0` and `STALL = 35`, **0 data errors, 0 AXI protocol errors**.

---

## 5. Software Optimizations & On-Chip Resident Execution

- **On-Chip `64 KiB act_sram` Resident Decode + Async Chaining (`Transformer.cpp`, `NPUBackend.cpp`, `ContiguousKVCache.cpp`)**:
  - Keeps `x`/`x32` and all intermediate activations (`xb`, `q16`, `q`, `k16`, `k`, `v`, `attn`, `h1`, `h3`, `hp`, `hpTmp32`) resident inside `64 KiB act_sram` across every layer (`0` DDR3 round-trips for activations!).
  - Uses 32B-aligned direct-DMA KV writes (`ContiguousKVCache::directAppendPtrs` + `CacheOps::invalidateRange` + `dmaStoreAsync`) and queues the entire layer asynchronously through `npu_cmd_fifo`, synchronizing per-op only when `PROFILE=1` (`-DPROFILE_SYNC_NPU`).
  - `PREFILL_TILE_TOKENS = 8` doubles prefill weight reuse via `NVEC = 8` and pipelines chunk `dmaLoadAsync` + `linearAsync` + `dmaStoreAsync`.
- **CPU Pure-Software Micro-Optimizations (`FixedPoint.hpp`, `CPUVectorOps.cpp`)**:
  - Replaced hardware `remu` inside `ropeRotate` with nested head/frequency loops (`0` `div`/`rem` instructions in `CPUVectorOps.o`).
  - `__builtin_clzll`-accelerated `isqrt64`, power-of-2 / magic-multiply `fastDivPow2OrRecipU64`, bit-exact 128-entry LUT + Newton-Raphson `fastRecip46`/`fastRecip47`, and branchless 32-bit `abs` + O(1) `__builtin_clz` shift in `rmsNorm32`/`swiglu16Dyn`.
- **Generic `LQI8 v5` HDR Pure-Integer Pipeline + Offline SmoothQuant**:
  - Solves modern LLM attention-sink massive activations (`SmolLM2-135M` `pos=0` spikes `25,982` vs. `1.08` embedding) with zero floating-point math via offline SmoothQuant (`--smoothquant 0.5`), offline HF RoPE permutation, `int32` residual stream, and `int16` FFN + dynamic $2^k$ scaling (`swiglu16Dyn`).
- **Extensible Interfaces**: `ComputeBackendInterface`, `AttentionInterface`, `KVCacheInterface` (`visitBlocks`, `rollback`, optional `directAppendPtrs`), and `SamplerInterface` remain 100% clean and backward-compatible (`NPUDriver` also auto-detects both `v5` `0x4E05` and `v6` `0x4E06`).

---

## 6. Post-Route Timing & FPGA Resource Utilization

Measured on **`xc7a100tcsg324-1`** with **Vivado 2024.1** (`Performance_ExplorePostRoutePhysOpt`) at **81.25 MHz** (full SoC post-route, zero CPU RTL or clock changes):

### Timing Summary

| Metric | Value | Status |
|---|---:|---|
| WNS (Worst Negative Slack) | **`+0.126 ns`** | Met |
| WHS (Worst Hold Slack) | **`+0.007 ns`** | Met |
| WPWS (Worst Pulse Width Slack) | **`+0.206 ns`** | Met |
| Setup Failing Endpoints | **0 / 200,467** | Clean |
| Hold Failing Endpoints | **0 / 200,395** | Clean |
| `multiple_clock` / `TIMING-6` | **0 / 0** | Single synchronous clock |
| `smartconnect_0 NUM_CLKS` | **1** | Zero AXI CDC |
| NPU v6 OOC WNS (`12.308 ns`) | **`+2.476 ns`** | Clean (0 / 60,368 failing) |

### Resource Utilization

| Hierarchy | LUTs | FFs | BRAM36 | DSP48E1 |
|---|---:|---:|---:|---:|
| **Top SoC** (`xc7a100tcsg324-1`) | **51,718 / 63,400** (81.57%) | **49,521 / 126,800** (39.05%) | **77 / 135** (57.04%) | **200 / 240** (83.33%) |
| `MMIO_i/NPU_0/inst` (NPU v6 total) | **22,238** (35.08%) | **18,026** (14.22%) | **58** (`57` R36 + `2` R18) | **196** (81.67%) |
| ↳ `u_linear` (`NVEC=8`, DSP-SIMD) | 9,091 | 6,608 | 32 | 149 |
| ↳ `u_attn` (`SCORES` + `VALUES` + `FLASH`) | 6,913 | 6,945 | 10 (`9` R36 + `2` R18) | 32 |
| &nbsp;&nbsp;&nbsp;&nbsp;↳ `u_flash` (`attn_flash_dp`) | 3,908 | 4,066 | 8 (`7` R36 + `2` R18) | 21 |
| ↳ `u_vec` (`funct3=5` VPU) | 4,036 | 2,782 | 0 | 15 |
| ↳ `u_act_sram` (`64 KiB`) | 111 | 0 | 16 | 0 |
| ↳ `u_cmd_fifo` + `u_dispatcher` + DMA + `u_sys` | 2,087 | 1,691 | 0 | 0 |

---

## 7. Real-FPGA Decode Per-Op Breakdown (`PROFILE=1`)

Measured with `PROFILE=1` (`-DPROFILE_SYNC_NPU`) on the Arty A7-100T at 81.25 MHz (128 tokens):

### `stories260K` (int8, `92.8K` cyc/tok sync / `77.6K` cyc/tok async)

| Operator | Share | Cycles / Token | Notes |
|---|---:|---:|---|
| Linear GEMV (`qkv` + `out` + `ffn` + `cls`) | **36.7%** | `34.0K` | NPU v6 `linear_unit` |
| Fused FlashAttention (`attn_scores`) | **33.9%** | `31.5K` | **11x faster** than v5 (0% CPU softmax/requant) |
| VPU (`rmsnorm` + `ffn_swiglu` + `rope`) | **24.2%** | `22.5K` | `rmsnorm` 12.7%, `swiglu` 6.8%, `rope` 4.7% |
| `embedding` + `kv_store` | **5.2%** | `4.8K` | Direct-DMA KV store |

### `stories42M` (int8, `3.32M` cyc/tok sync / `3.27M` cyc/tok async)

| Operator | Share | Cycles / Token | Notes |
|---|---:|---:|---|
| Linear GEMV (`qkv` + `out` + `ffn` + `cls`) | **87.9%** | `2.92M` | DDR3 weight-streaming dominated |
| Fused FlashAttention (`attn_scores`) | **6.3%** | `210K` | **3.7x faster** than v5 (0% CPU softmax/requant) |
| VPU (`rmsnorm` + `ffn_swiglu` + `rope`) | **5.2%** | `170K` | `rmsnorm` 3.0% (**8.2x**), `swiglu` 1.3% (**12.0x**), `rope` 0.9% (**14.5x**) |
| `embedding` + `kv_store` | **0.7%** | `24K` | — |

### `stories110M` (int8, `8.43M` cyc/tok sync / `8.35M` cyc/tok async)

| Operator | Share | Cycles / Token | Notes |
|---|---:|---:|---|
| Linear GEMV (`qkv` + `out` + `ffn` + `cls`) | **89.7%** | `7.57M` | `rd_beats = 903.9M` (~**1,092 MB/s** system-wide average DDR3 BW) |
| Fused FlashAttention (`attn_scores`) | **5.5%** | `463K` | 0% CPU softmax/requant |
| VPU (`rmsnorm` + `ffn_swiglu` + `rope`) | **4.3%** | `364K` | Down from **28.3%** on v5 (`rmsnorm` 2.5%, `swiglu` 1.1%, `rope` 0.7%) |
| `embedding` + `kv_store` | **0.4%** | `38K` | — |

### `SmolLM2-135M-Instruct` (`w4c8`, `8.37M` cyc/tok sync / `8.20M` cyc/tok async)

| Operator | Share | Cycles / Token | Notes |
|---|---:|---:|---|
| Linear GEMV (`qkv` + `out` + `ffn` + `cls`) | **74.9%** | `6.27M` | 30 layers W4 + 49K vocab W8 (`classifier` 23.5%) |
| Fused FlashAttention (`attn_scores`) | **12.3%** | `1.03M` | 30 layers GQA 9/3, 0% CPU softmax/requant |
| VPU (`rmsnorm` + `ffn_swiglu` + `rope`) | **12.3%** | `1.03M` | Down from **40.4%** on v5 (`rmsnorm` 5.7%, `swiglu` 5.5%, `rope` 1.1%) |
| `embedding` + `kv_store` | **0.4%** | `34K` | — |

---

## 8. Future Optimization Opportunities

With **88%–90%** of `42M`/`110M` decode cycles now spent directly streaming weights from DDR3-650 (`~1,092 MB/s` end-to-end system average out of `1,300 MB/s` theoretical peak), further speedups come from reducing weight bytes per token or verifying multiple tokens per weight stream:

1. **Speculative Decoding (`Transformer::forwardBatch()` + `KVCacheInterface::rollback()`)**: Leveraging `NVEC = 8` in `linear_unit`, verifying 4–8 draft tokens takes nearly the same DDR3 read time as decoding 1 token — enabling **1.8x–2.8x** lossless decode speedups on `110M` and `SmolLM2-135M` with zero hardware changes.
2. **System Prompt KV Prefix Caching**: Retaining the Alpaca/ChatML system-prompt KV state across interactive turns cuts interactive TTFT (`1.04 s` / `2.37 s`) by >50% in pure software.
3. **Activation-Aware Low-Bit Quantization (AWQ / W4C4 / BitNet 1.58-bit)**: Improving 4-bit accuracy on `SmolLM2-135M` (`w4c8` → `w4c4`, eliminating the `23.5%` W8 classifier bottleneck) or adding ternary 1.58-bit unpacking in `linear_datapath`.
4. **Paged / INT4 KV Cache (`KVCacheInterface::visitBlocks()`)**: Halving KV memory footprint and DDR3 attention traffic for long-context (`2048+`) serving.
