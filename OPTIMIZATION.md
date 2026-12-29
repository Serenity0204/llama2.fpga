# Optimization & Performance Report

This document details the hardware/software co-design optimizations, **NPU v6** (`0x4E06_0840`) architecture, SoC clock unification, CPU software micro-optimizations, profiling methodology, post-route timing/resource utilization, and verified real-FPGA results for `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`).

---

## 1. Executive Summary & Headline Results

All FPGA numbers below are measured on real **Arty A7-100T** hardware using the on-chip 64-bit `mcycle`/`mcycleh` counter (excluding UART transfer) on the timing-closed **81.25 MHz** single-clock bitstream (`WNS = +0.126 ns`, `0 / 200,467` failing endpoints), generating **128 tokens** from `"Once upon a time"` (or Alpaca/ChatML fixed prompts) unless noted otherwise.

### End-to-End Comparison (Legacy 50 MHz → CPU 81.25 MHz → NPU v5 → NPU v6)

| Configuration | Model | Quant / Format | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Speedup vs. NPU v5 | Speedup vs. CPU / Legacy |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Legacy 50 MHz NPU | `stories260K` | int8 | 0.100 | 26.00 | — | — | — | 1.00× Legacy |
| Legacy 50 MHz NPU | `stories110M` | int8 | 17.500 | 0.26 | — | — | — | 1.00× Legacy |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories260K` | int8 | 0.240 | 13.89 | 13.64 | 9.383 | — | 1.00× CPU |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories15M` | int8 | 6.885 | 0.34 | — | 379.33 | — | 1.00× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories260K` | int8 (`v4`) | 0.015 | 136.40 | 135.29 | 0.946 | 1.00× | 9.82× CPU / 5.25× Legacy |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories15M` | int8 (`v4`) | 0.081 | 33.90 | 33.44 | 3.828 | 1.00× | 99.7× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories15M-w4c4` | int4 (`v4`) | 0.074 | 42.05 | 41.37 | 3.094 | 1.00× | 123.7× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories42M` | int8 (`v4`) | 0.193 | 14.25 | 14.05 | 9.107 | 1.00× | — |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories110M` | int8 (`v4`) | 0.456 | 5.88 | 5.80 | 22.061 | 1.00× | 22.6× Legacy |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `Supra-50M-Instruct` | int8 (`v5` HDR) | 2.760 | 8.71 | 7.13 | 14.590 | 1.00× | — |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `SmolLM2-135M-Instruct` | `w4c8` (`v5` HDR) | 6.254 | 3.67 | 3.13 | 40.853 | 1.00× | — |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `stories260K` | int8 (`v4`) | **0.008** | **908.62** | **869.05** | **0.147** | **6.66×** (TTFT **1.88×**) | **65.4×** CPU / **34.9×** Legacy |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `stories15M` | int8 (`v4`) | **0.034** | **64.02** | **63.44** | **2.018** | **1.89×** (TTFT **2.38×**) | **188.3×** CPU (TTFT **202.5×**) |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `stories15M-w4c4` | int4 (`v4`) | **0.029** | **99.95** | **98.51** | **1.299** | **2.38×** (TTFT **2.55×**) | **294.0×** CPU |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `stories42M` | int8 (`v4`) | **0.070** | **24.68** | **24.54** | **5.217** | **1.73×** (TTFT **2.76×**) | **99.8%** NPU busy |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `stories110M` | int8 (`v4`) | **0.156** | **9.70** | **9.66** | **13.246** | **1.65×** (TTFT **2.92×**) | **37.3×** decode / **112.2×** TTFT vs. Legacy |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `stories110M-w4c8` | `w4c8` (`v4`) | **0.126** | **14.18** | **14.09** | **9.085** | **2.41×** vs. v5 int8 | **54.5×** decode / **138.9×** TTFT vs. Legacy |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `Supra-50M-Instruct` | int8 (`v5` HDR) | **1.044** (40-tok Alpaca) | **18.53** | **15.61** | **6.280** (98 tok to EOS) | **2.13×** (TTFT **2.64×**) | 12L GQA 8/4, resident decode |
| **81.25 MHz NPU v6 (`0x4E06_0840`)** | `SmolLM2-135M-Instruct` | `w4c8` (`v5` HDR) | **2.369** (35-tok ChatML) | **9.85** | **8.38** | **15.268** | **2.68×** (TTFT **2.64×**) | 30L GQA 9/3, 49K vocab |

> On `stories260K`, disabling per-op sync (`PROFILE=0` async Command FIFO) yields **908.62 tok/s** vs. **769.36 tok/s** with per-op sync (`PROFILE=1`) — an **+18.1%** overlap gain purely from non-blocking async dispatch.

### Correctness & Bit-Exactness (`host_check`)

Host verification compiles the firmware's engine, backend, and model code against `FakeNPU` (which models NPU v6 bit-identically to RTL) and verifies `GEMM == GEMV` bit-identical logits across 5 prompts per model, plus FP32 teacher-forced top-1 agreement:

| Model | Format & Quant | NPU v6 FP32 Top-1 Agreement | Notes |
|---|---|---:|---|
| `stories260K` | `LQI8 v4`, int8 | `607/640` (**94.8%**) | Up from `93.8%` (v5) due to single-divide `ATTN_FLASH`; `GEMM == GEMV` 5/5 |
| `stories15M` | `LQI8 v4`, int8 | `512/640` (**80.0%**) | `GEMM == GEMV` 5/5 |
| `stories15M-w4c4` | `LQI8 v4`, int4 | `476/640` (**74.4%**) | `GEMM == GEMV` 5/5 |
| `stories42M` | `LQI8 v4`, int8 | `498/640` (**77.8%**) | Up from `77.0%` (v5); `GEMM == GEMV` 5/5 |
| `stories110M` | `LQI8 v4`, int8 | `589/640` (**92.0%**) | Up from `91.6%` (v5); `GEMM == GEMV` 5/5 |
| `stories110M-w4c8` | `LQI8 v4`, `w4c8` | `583/640` (**91.1%**) | Only `-0.9%` vs. int8 while running at **14.18 tok/s** |
| `Supra-50M-Instruct` | `LQI8 v5` HDR, int8 | `584/612` (**95.4%**) | `GEMM == GEMV` 5/5 |
| `SmolLM2-135M-Instruct` | `LQI8 v5` HDR, `w4c8` | `105/128` (**82.0%**, P1) / `505/636` (**79.4%**, 5P) | Up from `79.7%` (v5 P1); `GEMM == GEMV` 5/5 |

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

Because `way_32Bx512.v` stores `vld_arr` and `dty_arr` in compact `DistributedRAM`, stale dirty lines could survive a CPU Reset + JTAG-AXI reload.

- **Hardware**: Added a `RST_CLEAR` state in `dcache_pro.v` that clears all 512 sets in **512 cycles (6.3 µs)** upon `!rst_n` while holding `dcache_rdy_o = 0`.
- **Software**: Paired with `CacheOps::invalidateRange` (`Zicbom`) in `ModelLoader::openImage` and before direct-DMA KV cache stores.

---

## 3. Data-Driven Bottleneck Analysis (CPU → NPU v5 → NPU v6)

Profiling drove two successive rounds of hardware/software co-design:

1. **Round 1 (CPU Baseline → NPU v5)**:
   - On the 81.25 MHz CPU baseline (`USE_SOFTWARE_CFU=1`), `gemv` consumed **79.9%–80.1%** (`stories260K`) and **97.7%** (`stories15M`, `232.75M` cyc/tok) of decode cycles.
   - Because single-token decode has $O(1)$ arithmetic intensity per weight byte, it is strictly **DDR3-650 bandwidth-bound** (Arty A7-100T theoretical peak = **1,300 MB/s**). Replacing the legacy 50 MHz 4×4 systolic array with a single-clock 128-bit streaming linear engine saturated **89%–92%** of DDR3 peak during `gemv*` (`1,157–1,199 MB/s`).
2. **Round 2 (NPU v5 → NPU v6)**:
   - Once `gemv*` saturated DDR3, `PROFILE=1` revealed that **CPU vector operations** (`rmsnorm`, `ffn_swiglu`, `attn_softmax`, `rope`) and DDR3 activation round-trips had become the dominant bottleneck: **75%+** on `260K`, **36%–39%** on `42M`/`110M`, and **52.7%** on `SmolLM2-135M (w4c8)`.
   - Meanwhile, **212 DSP48E1s** and **90 BRAM36s** sat idle on the Artix-7 100T, and `NVEC=4` limited long-prompt prefill weight reuse (`TTFT = 2.76 s` on `Supra-50M`, `6.25 s` on `SmolLM2-135M`).
   - **NPU v6** directly eliminates every one of those bottlenecks via:
     1. **DSP48E1 dual-lane SIMD `NVEC=8`** + **`64 KiB act_sram`**, doubling prefill GEMM throughput while *reducing* `linear_unit` LUTs by `2,746`.
     2. **Elementwise / LUT Vector Unit (`vec_unit`, `funct3 = 5`)**, executing `RMSNorm` (v4 int16 & v5 HDR int32), `RoPE`, `SwiGLU8`, `SwiGLU16Dyn`, `ResAdd32`, and `Requant` directly on `act_sram` (8×–16× faster than CPU).
     3. **Fused Online-Softmax FlashAttention (`attn_flash_dp`, `funct3 = 6, op = 2`)**, eliminating `attn_softmax`, `attn_requant`, and `scoresBuf` DDR3 traffic while scaling to `MAX_SEQ = 2048+` in $O(1)$ SRAM.
     4. **Non-blocking Depth-8 Command FIFO (`npu_cmd_fifo`)** + **`act_sram` resident decode chaining**, keeping activations on-chip across all layers and driving **>99% NPU busy utilization**.

---

## 4. Modular NPU v6 Architecture (`0x4E06_0840`)

The accelerator top-level `Platform/hw/srcs/NPU.v` (`INFO = 0x4E06_0840`, `NVEC = 8`, `ACT = 64 KiB`) preserves the exact external CPU `CUSTOM-0` and 128-bit AXI4 master port list, structurally wiring **28 modular RTL files** under `Platform/hw/srcs/npu/`:

| Directory | Modules | Role |
|---|---|---|
| `Platform/hw/srcs/` | `NPU.v` | Top-level structural wrapper (`CUSTOM-0` + 128-bit AXI4 master, unchanged external ports). |
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_cmd_fifo.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Command decode (`funct7[5]` async flag), argument regfile, **depth-8 snapshot Command FIFO**, unit dispatch (`funct3` 4/5/6/7), `SYS_WAIT` sticky status, and hardware performance counters. |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | 128-bit AXI4 burst read/write DMA engines and 4-client arbitration. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | **64 KiB** (`4096 × 128b`, 16 BRAM36) on-chip activation SRAM and 4-client arbiter. |
| `npu/common/` | `mac_lanes.v`, `mac_lanes_pair.v`, `requant_pipe.v`, `sync_fifo.v` | **Dual-lane DSP48E1 SIMD MAC pair** (2 lanes sharing 1 weight beat per DSP48E1 with exact 1-bit sign-borrow unpack), pipelined int32→int8/int16 requantizer, and synchronous FIFOs. |
| `npu/sys/` | `sys_unit.v` | System info (`0x4E06_0840`), counters, `DMA_LOAD`/`DMA_STORE`, and `SYS_WAIT` (`funct3 = 7`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v` | **`NVEC = 8`** streaming GEMV/GEMM engine (`funct3 = 4`, **128 int8 / 256 int4 MACs/cyc**) with 2-stage `ST_CHECK1/2`, fused requantization, and 2-beat hardware `argmax`. |
| `npu/compute/vec/` | `vec_unit.v`, `vec_ctrl.v`, `vec_math.v`, `vec_dp.v` | **Elementwise / LUT Vector Unit (`funct3 = 5`)**: `VEC_RMSNORM` (int16 & int32 HDR), `VEC_ROPE`, `VEC_SWIGLU8`, `VEC_SWIGLU16_DYN`, `VEC_RES_ADD32`, `VEC_REQUANT`, tagged LUT cache, exact sequential `isqrt64` & `div64_32`, and tail-byte masking. |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_score_dp.v`, `attn_value_dp.v`, `attn_flash_dp.v` | Block GQA attention engine (`funct3 = 6`): legacy `ATTN_SCORES` / `ATTN_VALUES` (`op 0/1`) plus **fused online-softmax `ATTN_FLASH` (`op 2`)** (`TILE_LEN = 64`, cached `1024×16b` `exp_lut` BRAM, 40-bit `acc_mem` BRAMs, multi-block persistence, fused `attendRq`). |

### RTL Simulation & Verification

- Verified with `make -C Platform/sw npu_sim` (`iverilog -g2012 -Wall` — 0 warnings): **1,191 commands, 175 memory checks**, tested under both `STALL = 0` and `STALL = 35` with AXI `SLVERR` injection, **0 data errors, 0 AXI protocol errors**.
- Covers exhaustive 216-triplet DSP48E1 SIMD sign/borrow corners, `NVEC = 1..8`, `64 KiB` high SRAM offsets, depth-8 async FIFO backpressure & `SYS_WAIT` sticky errors, all 6 `vec_unit` ops (including non-16B sizes like `172` and `65`), and single-/multi-tile/multi-block `ATTN_FLASH` up to `len = 512`.
- **NPU v6 OOC Timing**: **`+2.476 ns`** OOC WNS at 81.25 MHz (0 / 60,368 failing endpoints).

---

## 5. Software Optimizations & Future-Ready Abstractions

The C++17 firmware under `Platform/sw/` complements NPU v6 while staying backward-compatible with v5 bitstreams and clean CPU fallback:

- **On-Chip `act_sram` Resident Decode + Async FIFO Chaining (`Transformer.cpp`, `ContiguousKVCache.cpp`)**:
  - Keeps `x`/`x32` and every intermediate buffer (`xb`, `q16`, `q`, `k16`, `k`, `v`, `attn`, `h1`, `h3`, `hp`, `tmp32`) resident inside `64 KiB act_sram` across all Transformer layers.
  - Writes `K`/`V` directly from `act_sram` into 32B-aligned DDR3 KV slots (`directAppendPtrs` + `Zicbom` invalidation).
  - Enqueues the entire layer asynchronously (`funct7[5] = 1`) when `PROFILE=0` (syncing at `ScopedProfile` boundaries when `PROFILE=1` for exact per-op attribution), achieving **>99% NPU utilization** on `42M`/`110M` and **+18.1%** speedup on `260K`.
- **Prefill Batching (`PREFILL_TILE_TOKENS = 8`) + Async Chunk Chaining (`NPUBackend.cpp`)**:
  - Doubles GEMM batch reuse per weight stream (`NVEC = 8`) and chains `dmaLoadAsync → linearAsync → dmaStoreAsync → wait()` per tile, cutting TTFT by **2.38×–2.92×** across `15M`–`SmolLM2-135M`.
- **CPU Pure-Software Micro-Optimizations (`FixedPoint.hpp`, `CPUVectorOps.cpp`)**:
  - Eliminated hardware `div`/`rem` instructions in `CPUVectorOps.o` (replaced `i % headDim` in `ropeRotate` with nested head loops; added `__builtin_clzll` `isqrt64`, power-of-2 / magic-multiply `fastDivPow2OrRecipU64`, and 100% bit-exact LUT + Newton-Raphson `fastRecip46`/`fastRecip47`).
- **Generic `LQI8 v5` HDR Pure-Integer Pipeline + Offline SmoothQuant**:
  - Runs modern web-trained models with attention-sink massive activations (`Supra-50M-Instruct`, `SmolLM2-135M-Instruct`) with zero floating-point math via offline SmoothQuant, offline HF RoPE permutation, `int32` residual stream (`VEC_RMSNORM` int32 + `VEC_RES_ADD32`), and `int16` FFN intermediates (`VEC_SWIGLU16_DYN` 257-entry PWL SiLU + dynamic $2^k$ scaling).
- **Extensible Interfaces for Future Work**:
  - `KVCacheInterface` (`visitBlocks()`, `rollback()`, optional `directAppendPtrs()`), `AttentionInterface`, `ComputeBackendInterface`, and `SamplerInterface` remain clean and ready for Paged KV Cache, Speculative Decoding (`forwardBatch()`), and custom student accelerators.

---

## 6. Post-Route Timing & FPGA Resource Utilization

Measured on **`xc7a100tcsg324-1`** with **Vivado 2024.1** (`Performance_ExplorePostRoutePhysOpt`) at **81.25 MHz** (full SoC post-route, untouched clock & CPU RTL):

### Timing Summary

| Metric | Value | Status |
|---|---:|---|
| WNS (Worst Negative Slack) | **`+0.126 ns`** | **Met** (`TNS = 0.000 ns`) |
| WHS (Worst Hold Slack) | **`+0.007 ns`** | **Met** (`THS = 0.000 ns`) |
| WPWS (Worst Pulse Width Slack) | **`+0.206 ns`** | **Met** (`TPWS = 0.000 ns`) |
| Failing Endpoints | **0 / 200,467** | Clean |
| `multiple_clock` / `TIMING-6` | **0 / 0** | Single synchronous clock |
| `smartconnect_0 NUM_CLKS` | **1** | Zero AXI CDC |

### Resource Utilization

| Hierarchy | LUTs (63,400) | FFs (126,800) | BRAM36 (135) | DSP48E1 (240) |
|---|---:|---:|---:|---:|
| **Top SoC** (`xc7a100tcsg324-1`) | **51,718** (81.57%) | **49,521** (39.05%) | **77** (57.04%) | **200** (83.33%) |
| `MMIO_i/NPU_0/inst` (NPU v6 total) | **22,238** (35.08%) | **18,026** (14.22%) | **58** (`57` RAMB36 + `2` RAMB18) | **196** (81.67%) |
| ↳ `u_linear` (`NVEC=8`, DSP-SIMD) | 9,091 | 6,608 | 32 | 149 |
| ↳ `u_attn` (`+ATTN_FLASH`) | 6,913 | 6,945 | 10 (`9` R36 + `2` R18) | 32 |
| ↳ `u_vec` (Elementwise/LUT VPU) | 4,036 | 2,782 | 0 | 15 |
| ↳ `u_act_sram` (`64 KiB`) | 111 | 0 | 16 | 0 |
| ↳ `u_cmd_fifo` / `u_dispatcher` / DMA / sys | 2,087 | 1,691 | 0 | 0 |

> Note: Replacing LUT-based `8×8` multipliers with dual-lane DSP48E1 SIMD reduced `u_linear` from `11,837` LUTs (`NVEC=4`) down to **`9,091` LUTs (`NVEC=8`)**, making room for both `u_vec` and `ATTN_FLASH` cleanly inside the Artix-7 100T.

---

## 7. Real-FPGA Decode Per-Op Breakdown (`PROFILE=1`, NPU v6)

Measured with `PROFILE=1` (`-DPROFILE_SYNC_NPU`) on the Arty A7-100T at 81.25 MHz (128 tokens):

### `stories260K` (int8, `92.8K` cyc/tok sync; `77.6K` cyc/tok / `908.62 tok/s` async — down from `582K` on v5)

| Operator | Share | Cycles / Token | Change vs. NPU v5 |
|---|---:|---:|---|
| Linear ops (`qkv`/`out`/`ffn`/`cls`) | **36.7%** | `34.0K` | `1.9×` faster (resident `act_sram`, no DMA bounce) |
| `attn_flash` (fused scores+softmax+values+requant) | **33.9%** | `31.5K` | **`11.0×` faster** (v5 softmax+attn was `347K`) |
| `rmsnorm` (VPU) | **12.7%** | `11.8K` | **`6.3×` faster** (was `74.5K`) |
| `ffn_swiglu` (VPU) | **6.8%** | `6.3K` | **`6.0×` faster** (was `37.8K`) |
| `rope` (VPU) | **4.7%** | `4.4K` | **`6.2×` faster** (was `27.3K`) |
| `embedding` + `kv_store` | **5.2%** | `4.8K` | Direct-DMA KV store |

### `stories42M` (int8, `3.32M` cyc/tok sync; `24.68 tok/s` async — down from `5.68M` on v5)

| Operator | Share | Cycles / Token | Change vs. NPU v5 |
|---|---:|---:|---|
| Linear ops (`qkv`/`out`/`ffn`/`cls`) | **87.9%** | `2.92M` | DDR3 weight-bandwidth bound (`1,068 MB/s` whole-run avg) |
| `attn_flash` (fused) | **6.3%** | `210K` | **`3.7×` faster** (`attn_softmax` & `attn_requant` = `0%`) |
| `rmsnorm` (VPU) | **3.0%** | `98.1K` | **`8.2×` faster** (was `14.2%` / `806K`) |
| `ffn_swiglu` (VPU) | **1.3%** | `42.6K` | **`12.0×` faster** (was `9.0%` / `511K`) |
| `rope` (VPU) | **0.9%** | `29.4K` | **`14.5×` faster** (was `7.5%` / `426K`) |
| `embedding` + `kv_store` | **0.7%** | `24.1K` | Minimal scalar overhead |

### `stories110M` (int8, `8.43M` cyc/tok sync; `9.70 tok/s` async — down from `13.79M` on v5)

| Operator | Share | Cycles / Token | Change vs. NPU v5 |
|---|---:|---:|---|
| Linear ops (`qkv`/`out`/`ffn`/`cls`) | **89.7%** | `7.57M` | `99.1%` NPU busy, **`1,092 MB/s`** whole-run DDR3 avg |
| `attn_flash` (fused) | **5.5%** | `463K` | **`4.2×` faster** (was `14.0%` / `1.93M`) |
| `rmsnorm` (VPU) | **2.5%** | `211K` | **`8.4×` faster** (was `12.9%` / `1.78M`) |
| `ffn_swiglu` (VPU) | **1.1%** | `91.1K` | **`12.6×` faster** (was `8.3%` / `1.14M`) |
| `rope` (VPU) | **0.7%** | `61.7K` | **`15.9×` faster** (was `7.1%` / `979K`) |
| `embedding` + `kv_store` | **0.4%** | `38.4K` | Minimal scalar overhead |

### `SmolLM2-135M-Instruct` (`w4c8`, v5 HDR, `8.37M` cyc/tok sync; `9.85 tok/s` async — down from `~22.1M` on v5)

| Operator | Share | Cycles / Token | Notes |
|---|---:|---:|---|
| Linear ops (`qkv`/`out`/`ffn`/`cls`) | **74.9%** | `6.27M` | Up from `30.3%` on v5; 30L `w4c8` DDR3-bound |
| `attn_flash` (fused GQA 9/3) | **12.3%** | `1.03M` | 30 layers fused in hardware (`attn_softmax = 0%`) |
| `rmsnorm` (VPU int32 HDR) | **5.7%** | `481K` | Down from `17.6%` on CPU |
| `ffn_swiglu` (VPU int16 PWL + dyn $2^k$) | **5.5%** | `459K` | Down from `16.9%` on CPU |
| `rope` (VPU) | **1.1%** | `88.2K` | Down from `5.9%` on CPU |
| `embedding` + `kv_store` | **0.4%** | `34.1K` | **99.8%** of decode executes inside NPU v6 |

---

## 8. Future Optimization Opportunities

With NPU v6 eliminating CPU vector bottlenecks (**88%–90%** of `42M`/`110M` decode is now pure DDR3 weight streaming at ~**1.1 GB/s**), the highest-leverage next steps are purely **algorithmic / weight-traffic reductions** that plug directly into the existing interfaces:

1. **Speculative Decoding (`Transformer::forwardBatch()` + `KVCacheInterface::rollback()`)**: Verify up to `NVEC = 8` draft tokens per single DDR3 weight stream on `110M` / `SmolLM2-135M`, unlocking **2×–3× lossless decode speedup**.
2. **Ultra-Low-Bit / Activation-Aware Quantization (AWQ `W4C4` / Ternary `1.58-bit`)**: Further reduces DDR3 weight bytes per parameter (`stories110M-w4c8` already reaches **14.18 tok/s** at `91.1%` FP32 agreement).
3. **System Prompt KV Prefix Caching**: Retain the 35–40 token Alpaca/ChatML system-prompt KV prefix across interactive turns to cut multi-turn TTFT by >50%.
