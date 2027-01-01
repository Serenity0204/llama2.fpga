# System Architecture & Performance Report

This document describes the current hardware/software architecture of `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`): a **150 MHz RV32IM CPU (`CPU.v`)**, a modular **150 MHz NPU (`0x4E08_0880`, `128 KiB act_sram`)** with 5 composable FlashAttention tile micro-ops, **100 MHz MIG DDR3-800 (`1,600 MB/s` peak)**, and bare-metal C++17 firmware featuring CUDA-style software-orchestrated **`FlashAttention.{hpp,cpp}`**, **SRAM-resident multi-token batch prefill**, and **live UART token streaming**.

---

## 1. Real-FPGA Benchmark Results (`Arty A7-100T`, `150 MHz`, `PROFILE=0`)

All numbers below are measured live on the **Arty A7-100T** (`PROFILE=0`, Prompt 0, on-chip 64-bit `mcycle`/`mcycleh` counter excluding UART transfer) with the 150 MHz bitstream (`40,343` LUTs, `50,039` FFs, `95.5` BRAM36, `189` DSP48E1, `WNS = +0.062 ns`), CUDA-style **`FlashAttention.{hpp,cpp}`** (`TILE_K = 64`), **128 KiB SRAM-resident multi-token batch prefill**, read-only `CacheOps::cleanRange` cleanup, and **non-blocking live UART token streaming**. Every run matched host `FakeNPU` token-for-token (**`0` diffs**), and both host and real silicon achieved bit-exact **`CPU == NPU`** parity.

| Model | Quant / Format | Backend | Prompt / Gen | TTFT (s) | TTFT (cycles) | Decode (tok/s) | Overall (tok/s) | Total (s) | Live Span (s) | Parity vs. `FakeNPU` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `stories260K` | `int8` | NPU (`USE_NPU=1`) | 5 / 128 | **0.0016** | `233,950` | **1,119.86** | **1,113.37** | **0.1150** | 0.128 | **0/128 diffs** |
| `stories260K` | `int8` | CPU (`USE_NPU=0`) | 5 / 128 | 0.3479 | `52,186,500` | 8.68 | 8.54 | 14.9840 | 14.624 | **0/128 diffs** |
| `supra50M` | `int8` (HDR) | NPU (`USE_NPU=1`) | 40 / 98 | **0.2479** | `37,178,001` | **24.74** | **23.51** | **4.1690** | 3.919 | **0/98 diffs** |
| `stories110M-w4c6` | `w4c6` | NPU (`USE_NPU=1`) | 5 / 128 | **0.0566** | `8,496,969` | **20.13** | **20.11** | **6.3643** | 6.320 | **0/128 diffs** |
| `smollm2-135M-w4c6` | `w4c6` (HDR) | NPU (`USE_NPU=1`) | 35 / 128 | **0.4991** | `74,859,207` | **14.69** | **14.00** | **9.1456** | 8.639 | **0/128 diffs** |

### Headline Highlights

- **`stories260K`** reaches **`1,119.86 tok/s`** decode and **`1.6 ms`** TTFT on NPU versus `8.68 tok/s` / `0.3479 s` on pure CPU (**`223.1×` TTFT / `129.1×` decode / `130.3×` overall speedup**, exact same bitstream, **`0/128` diffs**).
- **`stories110M-w4c6`** sustains **`20.13 tok/s`** decode and **`0.0566 s`** TTFT (`6.36 s` total for 128 tokens).
- **`supra50M`** (`int8`, 40-token Alpaca prompt) hits **`24.74 tok/s`** decode and **`0.2479 s`** TTFT.
- **`smollm2-135M-w4c6`** (35-token ChatML prompt) achieves **`0.4991 s`** sub-500 ms TTFT and **`14.69 tok/s`** decode (`9.15 s` total for 128 tokens).
- **Verification**:
  - `test_llama2_host.py`: **`21/21` OK**.
  - Host `CPU == NPU` & `GEMM == GEMV` bit-exactness:
    - `stories260K` (5 prompts): **bit-identical `CPU == NPU`**, `607/640 = 94.8%` FP32 top-1 agreement (`hash 2e9b0e95` on prompt 0).
    - `supra50M` (prompt 0): `GEMM == GEMV` (`hash 4e3ea5b8`).
    - `stories110M-w4c6` (prompt 0): **bit-identical `CPU == NPU` & `GEMM == GEMV`** (`hash 3e749ad1`, teacher `122/128`, 128/128 tokens).
    - `smollm2-135M-w4c6` (prompt 0): **bit-identical `CPU == NPU` & `GEMM == GEMV`** (`hash e3c41fce`, teacher `105/128`, 128/128 tokens).
  - Real Arty A7-100T silicon: **`0` diffs** across all 5 runs (`0/128` NPU `260K`, `0/128` CPU `260K`, `0/98` `supra50M`, `0/128` `110M-w4c6`, `0/128` `135M-w4c6`).

---

## 2. SoC Clocking & 150 MHz RV32IM CPU (`CPU.v`)

- **Dual-Clock SoC + DDR3-800 (`mig_a.prj`)**:
  - `clk_wiz_0` (`bd_unify_clk.tcl`) drives `clk_out1 = 200.000 MHz` into `mig_7series_0/{clk_ref_i, sys_clk_i}` and **`clk_out2 = 150.000 MHz`** (`PLATFORM_CLOCK_HZ = 150000000u`) into CPU, NPU, I$/D$ AXI bridges, `jtag_axi_0`, UART, and `smartconnect_0/aclk`.
  - `mig_a.prj` runs DDR3 at **`100.000 MHz ui_clk` / `800 MT/s` (`1,600 MB/s` peak)** across `smartconnect_0` (`NUM_CLKS = 2`) with **16 outstanding read bursts** and **4 KiB (256-beat) bursts**.
- **Lean 150 MHz RV32IM CPU (`CPU.v`)**:
  - **3-cycle 4-DSP48E1 RV32M Multiplier**: Covers `MUL`/`MULH`/`MULHSU`/`MULHU` in 3 cycles (`4` DSP48E1s).
  - **Overlapped `FETCH`/`PICK` & Fast-Path `D_READ`/`D_CHECK`**: Minimizes cache-hit turnaround for fast NPU command dispatch.
  - **Full 256 MiB I-cache Window & Reset Tag Scrubbing**: 16 KiB direct-mapped I-cache (`512 × 256b`, 14-bit tag covering `0x6000_0000`–`0x6FFF_FFFF`), full I$/D$ valid/dirty scrub on `!rst_n`, and `Zicbom` cache maintenance (`CacheOps::cleanRange` / `invalidateRange`).

---

## 3. Modular NPU Architecture (`0x4E08_0880`)

`Platform/hw/srcs/NPU.v` (`150 MHz`, `INFO = 0x4E08_0880`, `NVEC = 8`, `ACT = 128 KiB`) exposes the CPU `CUSTOM-0` port and a 128-bit AXI4 master, wiring **27 modular RTL files** under `Platform/hw/srcs/npu/`.

```text
  CPU CUSTOM-0 (rs1, rs2, funct3, funct7, start/done)
         |
         v
  +----------------------------------------------------------------------+
  | Control Plane (npu/top/)                                             |
  |  npu_cmd_decode -> npu_regfile (ARG_0..2) -> npu_cmd_fifo (Depth 16) |
  |                 -> npu_dispatcher + npu_perf_cnt                     |
  +--------+------------------+------------------+------------------+----+
           | funct3=4         | funct3=5         | funct3=6         | funct3=7
           v                  v                  v                  v
  +----------------+  +---------------+  +----------------+  +------------+
  |  linear_unit    |  vec_unit      | attn_unit      | sys_unit   |
  |  NVEC=8 DSP     |  Batched VPU   | 4-lane Flash   | INFO/CNT   |
  |  W8/W6/W4       |  (nvec=1..8)   | 5 Tile u-ops   | DMA_LOAD/  |
  |  Shifted RES32  |  RMS/RoPE/Swi  | (INIT/SCORE/   | DMA_STORE  |
  |  Fused Argmax   |  + VEC_EMBED   |  SM/VAL/FIN)   | SYS_WAIT   |
  +--------+-------+  +-------+-------+  +--------+-------+  +-----+------+
           |                  |                   |                |
           +------------------+-------------------+----------------+
                     |                                     |
                     v                                     v
       +---------------------------+         +---------------------------+
       | act_sram_arbiter          |         | axi_dma_arbiter (reg'd)   |
       |  128 KiB act_sram (32 R36)|         |  axi_rd_dma (256B, 16 os) |
       +---------------------------+         |  axi_wr_dma (32B,  8 os)  |
                                             +-------------+-------------+
                                                           | 128-bit M_AXI
                                                           v
                                               AXI SmartConnect (2-clk CDC)
                                                           |
                                                      DDR3-800 (1,600 MB/s)
```

| Directory | Key Modules | Hardware Capabilities |
|---|---|---|
| `Platform/hw/srcs/` | `NPU.v` | Top-level structural wrapper (`CUSTOM-0` + 128-bit AXI4 master, `ACT_AW = 13` for 128 KiB). |
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_cmd_fifo.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Three 64-bit argument registers (`ARG_0..ARG_2`), Depth-16 snapshot Command FIFO (`264`-bit entries), registered sync completion, sticky error tracking, and hardware performance counters. |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | 256-beat (4 KiB) / 16-outstanding `axi_rd_dma`, strided `axi_wr_dma` (muxing only `sys_unit` + `linear_unit`), and symmetric 1-cycle registered `rd_cmd_*` / `wr_cmd_*` command slices. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | **`128 KiB`** on-chip activation SRAM (`8192 × 128b`, 32 RAMB36) holding full resident decode state and 8-token prefill tiles. |
| `npu/common/` | `mac_lanes.v`, `mac_lanes_pair.v`, `requant_pipe.v`, `sync_fifo.v` | 7-stage dual-lane DSP48E1 SIMD `mac_lanes_pair` (`128` DSP48E1s across `NVEC = 8`), input-registered `requant_pipe`, sync FIFOs. |
| `npu/sys/` | `sys_unit.v` | System info `0x4E08_0880`, counters, 128 KiB-aware `DMA_LOAD`/`DMA_STORE`, and `SYS_WAIT` (`funct3 = 7`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v`, `weight_unpack_w6.v` | **`NVEC = 8`** streaming GEMV (`nvec = 1`) / Tiled GEMM (`nvec = 2..8`) engine (`funct3 = 4`) with hardware `W8` / `W6` / group-scaled `W4` unpacking, epilogues (`Out8`, `Out16`, `Residual`, `Out32`, `Argmax`, and per-vector dynamic-shift `Residual32`). |
| `npu/compute/vec/` | `vec_unit.v`, `vec_ctrl.v`, `vec_math.v`, `vec_dp.v` | Read-only-DMA batched streaming VPU (`funct3 = 5`, `nvec = 1..8`): `VEC_RMSNORM (0)`, `VEC_ROPE (1)`, `VEC_SWIGLU8 (2)`, `VEC_SWIGLU16_DYN (3)` (exporting per-vector dynamic `k` shifts via `SYS_CNT`), and `VEC_EMBED (6)`. |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_flash_dp.v` | Read-only-DMA composable GQA FlashAttention engine (`funct3 = 6`) with 4-lane parallel DSP rescale/finalize and 5 micro-ops: `TILE_INIT (0)` (load `Q[0..NQ-1]`, cache `exp_lut`, zero `m/l/acc`), `TILE_SCORE (1)` (stream `K` tile, optional causal mask & max), `TILE_SOFTMAX (2)` (optional 4-lane rescale + `P = exp(m - S)` + `l` update), `TILE_VALUE (3)` (stream `V` tile, `acc += P * V`), and `TILE_FINALIZE (4)` (`inv_l = 2^47 / l` + 4-lane norm/requant to `act_sram`). |

---

## 4. Software Architecture & Optimizations (`Platform/sw/`)

The bare-metal C++17 firmware uses a **flat, non-virtual architecture** (`0` virtual methods, `0` inheritance hierarchies, `0` RTTI, `0` exceptions, `0` floating-point math on FPGA). All inference flows through `InferenceEngine::run(Span<const int> promptTokens, int maxNewTokens)` with one mode switch (`USE_NPU=1|0`):

1. **CUDA-Style Software-Orchestrated `FlashAttention.{hpp,cpp}` (`TILE_K = 64`)**: Owns the tiled online-softmax outer loop for decode (`decodeResident`), multi-query prefill (`prefillResident`, `MQ_SUB_TILE = 16` with 64-row macro-tile max for exact `GEMM == GEMV`), and the symmetric CPU baseline (`decodeCpu`) using identical `TILE_K = 64`, `exp_lut`, 40-bit `acc`, and `inv_l = 2^47 / l` math so **`CPU == NPU` is 100% bit-exact** on both host and FPGA.
2. **128 KiB SRAM-Resident Multi-Token Batch Prefill (`Transformer::runResidentBatchLayers`)**: Keeps tile activations resident inside `act_sram` across `prefill()`, `prefillNextToken()`, and `forwardBatch()`, reading per-vector HDR `SwiGLU16Dyn` shifts via `NPUDriver::readVecShifts()` / `readVecShiftDirs()` for `w2` `EPI_RES32`, and writing K/V rows directly into DDR3 `KVCache` via zero-copy AXI DMA (`~0.5%` of prefill).
3. **128 KiB SRAM-Resident Decode (`runResidentDecodeLayers`)**: Executes every decode operator—`VEC_EMBED`, `RMSNorm`, Q/K/V GEMV, `RoPE`, direct AXI DMA KV store, composable `FlashAttention` tile loop, `OutProj + Residual`, FFN Gate/Up, `SwiGLU` / `SwiGLU16Dyn`, shifted `EPI_RES32` FFN Down, Final `RMSNorm`, and Classifier `Argmax`—on chip through the Depth-16 async Command FIFO.
4. **Read-Only `CacheOps::cleanRange` Cleanup**: Avoids unnecessary D-cache writebacks on immutable weight/table buffers (`rms*.rq`, RoPE `cos`/`sin`, SiLU LUT, softmax `exp`, `tokenTable` rows).
5. **Live UART Token Streaming**: Uses a non-blocking 2 KiB TX ring buffer (`UART::tryPutChar`) in `LLMConsole.cpp` so `@LLM1 T <id>` frames stream live during generation without stalling the NPU command queue.

---

## 5. Post-Route Timing & Resource Utilization (`xc7a100tcsg324-1`, Vivado 2024.1)

Measured directly from `Platform/build/reports/post_route_timing_summary.rpt`, `post_route_utilization_top.rpt`, and `post_route_utilization_npu.rpt`:

### Timing Summary

| Metric | 150 MHz SoC (`mig_a.prj`) | Status |
|---|---:|---|
| **CPU / NPU Clock (`clk_out2`)** | **`150.000 MHz`** (`6.667 ns`) | Met |
| **DDR3 `ui_clk` / Rate** | **`100.000 MHz` / `800 MT/s`** (`1,600 MB/s` peak) | Met (`smartconnect_0 NUM_CLKS = 2`) |
| **WNS / TNS** | **`+0.062 ns`** / `0.000 ns` | **Met (`0 / 195,208` failing endpoints)** |
| **WHS / THS** | **`+0.015 ns`** / `0.000 ns` | **Met (`0 / 195,052` failing endpoints)** |
| **WPWS / TPWS** | **`0.000 ns`** / `0.000 ns` | **Met (`0 / 60,985` failing endpoints)** |

### Resource Utilization (Full SoC & NPU Hierarchy)

| Hierarchy | LUTs (63,400) | FFs (126,800) | BRAM36 Tile (135) | DSP48E1 (240) |
|---|---:|---:|---:|---:|
| **Top SoC (150 MHz CPU + NPU + MIG)** | **40,343 (63.63%)** | **50,039 (39.46%)** | **95.5 (70.74%)** (`91` R36 + `9` R18) | **189 (78.75%)** (`185` NPU + `4` CPU) |
| `MMIO_i/NPU_0/inst` (**NPU**) | **20,437 (32.24%)** | **26,215 (20.67%)** | **83.5 (`81` R36 + `5` R18)** | **185 (77.08%)** |
| ↳ `u_linear` (`NVEC=8`, `W6`, shifted `EPI_RES32`) | 9,204 | 14,662 | 32.0 | 150 |
| &nbsp;&nbsp;↳ `u_w6_unpack` (`weight_unpack_w6`) | 166 | 195 | 0.0 | 0 |
| &nbsp;&nbsp;↳ `u_dp` (`4× mac_lanes_pair`) | 6,777 | 10,432 | 32.0 | 144 |
| &nbsp;&nbsp;↳ `u_epi` (shifted `EPI_RES32` + `pack_fifo`) | 1,739 | 2,344 | 0.0 | 4 |
| ↳ `u_attn` (5-op composable FlashAttention) | 4,851 | 5,176 | 19.5 (`17` R36 + `5` R18) | 20 |
| &nbsp;&nbsp;↳ `u_flash` (`attn_flash_dp`) | 4,246 | 4,541 | 19.5 (`17` R36 + `5` R18) | 20 |
| &nbsp;&nbsp;↳ `u_ctrl` (`attn_ctrl`) | 606 | 492 | 0.0 | 0 |
| ↳ `u_vec` (batched VPU + `VEC_EMBED` + `vec_math`) | 4,080 | 4,180 | 0.0 | 15 |
| ↳ `u_act_sram` (**`128 KiB`**) | 64 | 0 | **32.0** | 0 |
| ↳ `u_dispatcher` / `u_cmd_fifo` (D16) / `u_regfile` / DMA / sys | 2,239 | 2,197 | 0.0 | 0 |

### Headroom Summary

The SoC retains substantial headroom for future extensions:
- **23,057 free LUTs (36.4%)**
- **76,761 free FFs (60.5%)**
- **39.5 free BRAM36 tiles (29.3%)**
- **51 free DSP48E1s (21.3%)**

---

## 6. `PROFILE=1` Sustained DDR3-800 Bandwidth

Measured live on the Arty A7-100T at **150 MHz** with **`mig_a.prj` (800 MT/s DDR3, 1,600 MB/s theoretical peak)** using `PROFILE=1` (`-DPROFILE_SYNC_NPU`):

| Model | `PROFILE=1` Total Cycles / Time | `PROFILE=1` Decode | `npu_rd_beats` (16 B) | `npu_rd_stalls` | Read Eff. | **Sustained Read BW** | `npu_wr_beats` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stories260K` | `21.06M` cyc (`0.1404 s`) | `916.27 tok/s` | `2,821,224` (`45.1 MB`) | `4,854,709` | `36.8%` | **`321.5 MB/s`** *(latency-bound)* | `2,640` (`0.04 MB`) |
| `stories110M` | `1,559.21M` cyc (`10.3947 s`) | `12.32 tok/s` | `903,818,432` (`14.46 GB`) | `605,970,859` | `59.9%` | **`1,391.2 MB/s` (`86.9%` peak)** | `152,064` (`2.43 MB`) |
| `smollm2-135M-w4c6` | `1,395.88M` cyc (`9.3059 s`) | `14.43 tok/s` | `690,190,840` (`11.04 GB`) | `546,580,040` | `55.8%` | **`1,186.7 MB/s` (`74.2%` peak)** | `116,640` (`1.87 MB`) |

### Key Takeaways

- **`stories110M` decode**: **94.0%** of cycles are linear weight streaming (`ffn_gate_up` + `classifier` + `qkv_proj` + `ffn_down` + `out_proj`), sustaining **`1,391.2 MB/s`** (**`86.9%`** of DDR3-800 peak).
- **`smollm2-135M-w4c6` prefill**: Zero-copy AXI DMA KV write (`0.5%` of prefill) and 128 KiB SRAM-resident multi-token batch prefill keep total DDR3 writes to **`1.87 MB`** (`116,640` beats) and cut 35-token TTFT to **`0.4991 s`** (`PROFILE=0`).
