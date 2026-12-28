# Optimization & Performance Report

This document details the hardware/software co-design optimizations, NPU v5 architecture, SoC clock unification, profiling methodology, post-route timing/resource utilization, and verified real-FPGA results for `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`).

---

## 1. Executive Summary & Headline Results

All FPGA numbers below are measured on real **Arty A7-100T** hardware using the on-chip 64-bit `mcycle`/`mcycleh` counter (excluding UART transfer), generating **128 tokens** from `"Once upon a time"` unless noted otherwise.

### End-to-End Comparison

| Configuration | Model | Quant | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Speedup vs. 81.25 MHz CPU | Speedup vs. 50 MHz Legacy NPU |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Legacy 50 MHz NPU | `stories260K` | int8 | 0.10 | 26.0 | — | — | — | 1.00x |
| Legacy 50 MHz NPU | `stories110M` | int8 | 17.5 | 0.26 | — | — | — | 1.00x |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories260K` | int8 | 0.241 | 13.81 | — | — | 1.00x | — |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories15M` | int8 | 6.885 | 0.34 | — | 379.33 | 1.00x | — |
| **81.25 MHz NPU v5** | `stories260K` | int8 | **0.015** | **136.40** | **135.29** | **0.946** | **9.88x** (TTFT 16.1x) | **5.25x** |
| **81.25 MHz NPU v5** | `stories15M` | int8 | **0.081** | **33.90** | **33.44** | **3.828** | **99.7x** (TTFT 85.0x) | — |
| **81.25 MHz NPU v5** | `stories15M-w4c4` | int4 | **0.074** | **42.05** | **41.37** | **3.094** | **123.7x** | — |
| **81.25 MHz NPU v5** | `stories42M` | int8 | **0.193** | **14.25** | **14.05** | **9.107** | — | — |
| **81.25 MHz NPU v5** | `stories110M` | int8 (`v4`) | **0.456** | **5.88** | **5.80** | **22.061** | — | **22.6x** decode / **38.4x** TTFT |
| **81.25 MHz NPU v5** | `Supra-50M-Instruct` | int8 (`v5` HDR) | **2.760** (40-tok Alpaca) | **8.71** | **7.13** | **14.590** (104 tok to EOS) | — | Zero RTL changes |
| **81.25 MHz NPU v5** | `SmolLM2-135M-Instruct` | `w4c8` (`v5` HDR) | **6.254** (35-tok ChatML) | **3.67** | **3.13** | **40.853** | — | Zero RTL changes (30L, GQA 9/3, 49K vocab) |

> On interactive prompts, real-FPGA results were: `stories42M` (`"Once upon a time, a little dog"`) Decode **14.17 tok/s** (TTFT **0.312 s**); `SmolLM2-135M-Instruct` (`w4c8`, `"What are three benefits of exercise?"`) Decode **3.66 tok/s** (TTFT **6.623 s**).

### Correctness & Bit-Exactness (`host_check`)

Host verification compiles the firmware's engine, backend, and model code against `FakeNPU` and verifies CPU == NPU **bit-identical** logits (and GEMM == GEMV bit-identical logits):

| Model | Format & Quant | FP32 Top-1 Agreement | Notes |
|---|---|---:|---|
| `stories260K` | `LQI8 v4`, int8 | `600/640` (**93.8%**) | CPU == NPU bit-identical (5 prompts) |
| `stories42M` | `LQI8 v4`, int8 | `493/640` (**77.0%**) | CPU == NPU bit-identical (5 prompts) |
| `stories110M` | `LQI8 v4`, int8 | `586/640` (**91.6%**) | CPU == NPU bit-identical; real FPGA matches host token-for-token |
| `Supra-50M-Instruct` | `LQI8 v5` HDR, int8 | `597/612` (**97.5%**) | CPU == NPU bit-identical; real FPGA matches host token-for-token |
| `SmolLM2-135M-Instruct` | `LQI8 v5` HDR, int8 | `119/128` (**93.0%**) | CPU == NPU bit-identical (prompt 1) |
| `SmolLM2-135M-Instruct` | `LQI8 v5` HDR, `w4c8` | `102/128` (**79.7%**) | CPU == NPU bit-identical; real FPGA matches host token-for-token |

---

## 2. SoC Clock Unification (50 MHz → 81.25 MHz) & Zero AXI CDC

### Eliminating Clock-Domain Crossings

Previously, the CPU and NPU ran in a separate 50 MHz clock domain from the DDR3 MIG UI clock (81.25 MHz), introducing asynchronous AXI clock-domain crossings (CDC) across the SmartConnect and adding both latency and timing uncertainty.

In this refactor:
- The entire SoC—CPU, I$/D$ AXI bridges, NPU v5, AXI SmartConnect, UART, and MIG UI—runs synchronously on `mig_7series_0/ui_clk` at **81.25 MHz**.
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

- **Hardware**: Added a `RST_CLEAR` state in `dcache_pro.v` that clears all 512 sets in **512 cycles (6.3 µs)** upon `!rst_n` while holding `dcache_rdy_o = 0`. Zero extra LUT/FF cost compared to replacing `DistributedRAM` with resettable flip-flops.
- **Software**: Paired with `CacheOps::invalidateRange` (`Zicbom`) in `ModelLoader::openImage`.

---

## 3. Data-Driven Bottleneck Analysis (CPU Baseline Profiling)

Profiling the 81.25 MHz CPU baseline (`USE_SOFTWARE_CFU=1`) exposed the exact decode bottlenecks:

| Model | Dominant Operator | Share | Cycles / Token | Secondary Operators |
|---|---|---:|---:|---|
| `stories260K` | `gemv` | **79.9%** | `4.69M` | `attn_scores + attn_values` (`13.5%`), `attn_softmax` (`4.5%`) |
| `stories15M` | `gemv` | **97.7%** | `232.75M` | `attn_scores + attn_values` (`1.6%`) |

Decode is strictly **memory-bandwidth-bound** (`O(1)` arithmetic intensity per weight byte). The Arty A7-100T's 16-bit DDR3-650 interface has a theoretical peak bandwidth of **1,300 MB/s**. Consequently, a wide 128-bit single-clock streaming weight-stationary / activation-resident GEMV/GEMM engine with fused requantization/argmax and a block attention unit addresses the true bottleneck far more effectively than an asynchronous 4×4 systolic array.

---

## 4. Modular NPU v5 Architecture

The accelerator top-level `Platform/hw/srcs/NPU.v` (`INFO = 0x4E05_0420`, `NVEC = 4`, `ACT = 32 KiB`) is purely structural wiring over **22 modules** (top-level wrapper + 21 submodules) organized under `Platform/hw/srcs/npu/`:

| Directory | Modules | Role |
|---|---|---|
| `Platform/hw/srcs/` | `NPU.v` | Top-level structural wrapper (`CUSTOM-0` + 128-bit AXI4 master). |
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Command decoding, argument registers, unit dispatch (`funct3` 4/6/7), and hardware performance counters (`busy`, `rd_beats`, `rd_stalls`, `wr_beats`). |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | 128-bit AXI4 burst read/write DMA engines and arbitration. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | On-chip 32 KiB activation SRAM and arbiter for reusable vectors/tiles. |
| `npu/common/` | `mac_lanes.v`, `requant_pipe.v`, `sync_fifo.v` | Shared MAC lanes, pipelined int32→int8/int16 requantization, and synchronous FIFOs. |
| `npu/sys/` | `sys_unit.v` | System info, status, and performance counter readback (`funct3 = 7`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v` | Streaming GEMV/GEMM engine (`funct3 = 4`) with fused requantization and hardware `argmax`. |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_score_dp.v`, `attn_value_dp.v` | Block GQA attention engine (`funct3 = 6`) for `Q·K^T` scores and `P·V` accumulation. |

### Key Hardware Features

- **Streaming Linear Engine (`linear_unit`)**:
  - `NVEC = 4` parallel vector lanes × 16 MACs/beat = **64 int8 MACs/cycle**.
  - Supports both **int8** and packed **int4** weights.
  - 128-bit AXI4 burst read DMA (`axi_rd_dma`) sustains **~1,150–1,199 MB/s** (**89–92%** of the 1,300 MB/s theoretical DDR3 peak).
  - On-chip 32 KiB `act_sram` caches reusable activation vectors/tiles.
  - Fused `requant_pipe` (int32 → int8/int16) and fused hardware **`argmax`** (`gemvArgmax`) eliminate writing 32,000 classifier logits back to DDR3 during greedy decoding.
- **Block GQA Attention Engine (`attn_unit`)**:
  - Hardware `Q·K^T` score (`attn_score_dp`) and `P·V` value accumulation (`attn_value_dp`) with Grouped-Query Attention support and 3-stage pipelined adder trees.
- **RTL Simulation & Verification**:
  - Verified with `make -C Platform/sw npu_sim` (`iverilog` + `vvp`): **710 commands**, tested under both `STALL = 0` and `STALL = 35`, **0 errors**, achieving **99.6–99.9%** linear streaming efficiency.
- **NPU Timing Closure at 81.25 MHz**:
  - 3-stage score adder tree in `attn_score_dp`.
  - 2-cycle `ST_CHECK1`/`ST_CHECK2` control check in `attn_ctrl`.
  - `ST_CHECK` pipelining in `linear_ctrl`.
  - Split 64-bit add inside `requant_pipe`.
  - Result: **`+0.591 ns` OOC WNS**.

---

## 5. Software Optimizations & Future-Ready Abstractions

The C++17 firmware refactor under `Platform/sw/` pairs cleanly with NPU v5:

- **Explicit `prefill()` vs. `decode()`**: Separates prompt `prefill()` (GEMM, up to `NVEC = 4` tokens batched per weight stream) from single-token `decode()` (GEMV).
- **Fused Classifier Fast Path (`gemvArgmax`)**: Keeps the greedy argmax inside the NPU epilogue without materializing the full vocabulary logits vector in DDR3.
- **Zero-Copy DMA Coherency**: 32-byte cache-line-aligned `AlignedBuffer` combined with explicit `Zicbom` `CacheOps` clean/invalidate around DMA transfers avoids bounce-copy overhead.
- **Generic `LQI8 v5` High-Dynamic-Range (HDR) Pure-Integer Pipeline + Offline SmoothQuant**:
  - Modern web-trained models such as `SmolLM2-135M-Instruct` exhibit extreme attention-sink massive activations (`pos = 0` `<|im_start|>` reaching `res = 25,982` and `hp[11] = 3,164` while input embeddings are `1.08` and normal `hp[11]` is `5.7`), which causes global static `int16` residual / `int8` FFN scaling to collapse to `0%` accuracy.
  - Solved with **zero floating-point math** and **zero RTL modifications** while preserving 100% `LQI8 v4` backward compatibility:
    1. **Offline SmoothQuant (`--smoothquant 0.5`)** in `quantize_llama2.py`: folds per-channel activation smoothing scales into `RMSNorm` gains and projection input columns (verified FP32-invariant to `5.7e-6`), plus offline HF half-split → interleaved RoPE weight permutation on `wq`/`wk`.
    2. **`int32` Residual Stream (`embed32`, scale-invariant shift-safe `rmsNorm32`, `wo`/`w2` via existing NPU v5 `Out32` epilogue)**: provides 31-bit dynamic range so tiny embeddings (`1.08`) retain ~10 bits while `pos = 0` spikes (`25,982`) fit with >100× headroom.
    3. **`int16` FFN Intermediates + Dynamic Power-of-2 `hp` Scaling (`swiglu16Dyn`)**: computes `w1`/`w3` into `int16` via existing NPU v5 `Out16`, evaluates a 257-entry piecewise-linear interpolated SiLU, dynamically scales each token's `hp` by `2^k` to fill `int8` before `w2` (`Out32`), and shifts the `w2` output right by `k` into the `int32` residual.
    4. **Impact**: `Supra-50M-Instruct` jumped from `82.7%` → **`97.5%`** FP32 top-1 agreement; `SmolLM2-135M-Instruct` jumped from `0%` → **`93.0%`** (`int8`) and **`79.7%`** (`w4c8`).
  - **Row-Tiled `NPUBackend`**: automatically splits matrices with `rows > 65535` across multiple NPU calls for future >64K vocabularies (e.g., Llama-3 128K).
- **Extensible Interfaces for Future Work**:
  - `KVCacheInterface` (`visitBlocks()`, `rollback()`) — ready for Paged / Blocked KV cache and prefix sharing.
  - `AttentionInterface` — ready for FlashAttention / online-softmax tiled attention.
  - `Transformer::forwardBatch()` + `SamplerInterface` — ready for speculative decoding and top-k / top-p sampling.

---

## 6. Post-Route Timing & FPGA Resource Utilization

Measured on **`xc7a100tcsg324-1`** with **Vivado 2024.1** at **81.25 MHz** (full SoC post-route):

### Timing Summary

| Metric | Value | Status |
|---|---:|---|
| WNS (Worst Negative Slack) | **`+0.138 ns`** | Met |
| WHS (Worst Hold Slack) | **`+0.015 ns`** | Met |
| WPWS (Worst Pulse Width Slack) | **`+0.206 ns`** | Met |
| Failing Endpoints | **0 / 161,883** | Clean |
| `multiple_clock` / `TIMING-6` | **0 / 0** | Single synchronous clock |
| `smartconnect_0 NUM_CLKS` | **1** | Zero AXI CDC |

### Resource Utilization

| Hierarchy | LUTs | FFs | BRAM36 | DSP48E1 |
|---|---:|---:|---:|---:|
| **Top SoC** (`xc7a100tcsg324-1`) | **45,279 / 63,400** (71.42%) | **41,911 / 126,800** (33.05%) | **45 / 135** (33.33%) | **28 / 240** (11.67%) |
| `MMIO_i/NPU_0/inst` (NPU v5 total) | **15,821** (24.95%) | **10,489** (8.27%) | **26** (19.26%) | **24** (10.00%) |
| ↳ `linear_unit` | 11,837 | 6,656 | 16 | 13 |
| ↳ `attn_unit` | 2,698 | 2,649 | 2 | 11 |
| ↳ `act_sram` | — | — | 8 | — |
| ↳ DMA / top / sys | ~1,145 | — | — | — |

---

## 7. Real-FPGA Decode Per-Op Breakdown

Measured with `PROFILE=1` (`--profile`) on the Arty A7-100T at 81.25 MHz (128 tokens, `"Once upon a time"`):

### `stories260K` (int8, 582K cycles/token)

| Operator | Share | Notes |
|---|---:|---|
| `attn_softmax` | **51.3%** | Now CPU-dominated at small model size |
| `rmsnorm` | 12.8% | CPU vector op |
| `gemv*` | 11.0% | `63.9K` cyc/tok (**72.4x faster** than CPU baseline) |
| `ffn_swiglu` | 6.5% | CPU vector op |
| `attn_values` | 5.0% | NPU attention engine |
| `rope` | 4.7% | CPU vector op |
| `attn_scores` | 3.3% | NPU attention engine |

### `stories42M` (int8, 5.68M cycles/token)

| Operator | Share | Notes |
|---|---:|---|
| `gemv*` | **53.2%** | `3.02M` cyc/tok (~1,150 MB/s DDR3 streaming) |
| `rmsnorm` | 14.2% | CPU vector op |
| `ffn_swiglu` | 9.0% | CPU vector op |
| `attn_softmax` | 7.9% | CPU vector op |
| `rope` | 7.5% | CPU vector op |
| `attn_values` | 2.4% | NPU attention engine |
| `attn_scores` | 1.5% | NPU attention engine |

### `stories110M` (int8, 13.79M cycles/token)

| Operator | Share | Notes |
|---|---:|---|
| `gemv*` | **56.5%** | `7.79M` cyc/tok; `rd_beats = 909.2M`, `busy = 1,021.7M` (~**1,157 MB/s** = **89.0%** DDR3 peak) |
| `rmsnorm` | 12.9% | CPU vector op |
| `ffn_swiglu` | 8.3% | CPU vector op |
| `attn_softmax` | 8.1% | CPU vector op |
| `rope` | 7.1% | CPU vector op |
| `attn_requant` | 2.4% | Requantization overhead |
| `attn_values` | 2.2% | NPU attention engine |
| `attn_scores` | 1.3% | NPU attention engine |

---

## 8. Future Optimization Opportunities

With `gemv*` now saturating **89–92%** of the Arty A7-100T DDR3 bandwidth, CPU vector operations (`rmsnorm`, `ffn_swiglu`, `attn_softmax`, `rope`) account for **~36–40%** of total decode cycles on `42M` and `110M` (and over **75%** on `260K`). The two highest-leverage next steps are:

1. **Elementwise / LUT Vector Unit**: Offloading `rmsnorm`, `ffn_swiglu`, `attn_softmax`, and `rope` to a lightweight hardware vector unit eliminates the remaining CPU bottleneck across all model sizes.
2. **Broader `int4` Quantization (`WBITS=4` / `CLS_BITS=4`)**: Already supported in `linear_unit` and demonstrated on `stories15M-w4c4` (**42.05 tok/s**, **123.7x** over CPU). Applying `WBITS=4` to `42M` and `110M` directly halves DDR3 weight traffic.
