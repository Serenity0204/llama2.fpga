# Optimization & Performance Report

This document details the latest hardware/software co-design architecture, **150 MHz low-CPI DSP-mul CPU (`CPU.v`) + NPU v8 (`0x4E08_0880`, `128 KiB act_sram`) + 100 MHz MIG DDR3-800 (`mig_a.prj`)**, post-route timing and resource utilization, `PROFILE=1` per-operator analysis, and verified real-FPGA benchmark results for `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`).

---

## 1. Latest Real-FPGA Benchmark Results (`150 MHz NPU v8 + DDR3-800`)

All numbers below are measured live on real **Arty A7-100T** silicon (`PROFILE=0`, async Command FIFO, on-chip 64-bit `mcycle`/`mcycleh` counter excluding UART transfer) running the current flattened C++17 firmware (zero virtual dispatch + zero-copy AXI DMA prefill KV write) and the timing-closed **150 MHz CPU + NPU v8 (`0x4E08_0880`) + DDR3-800** bitstream. Every model was checked token-for-token against host `FakeNPU` v8 (**15/15 bit-exact, `0` token diffs**).

### Full Model Matrix (`USE_NPU=1`, `PROFILE=0`)

| Model | Quant / Format | Size | Prompt / Gen | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | FP32 Top-1 | Real-FPGA Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `stories260K` | `int8` (`v4`) | 0.38 MB | 5 / 128 | **0.0040** | **1,242.31** | **1,204.70** | **0.1063** | 94.8% (`607/640`) | **128/128 (`0` diffs)** |
| `stories15M` | `int8` (`v4`) | 25.52 MB | 5 / 128 | **0.0191** | **83.11** | **82.73** | **1.5473** | 80.0% (`512/640`) | **128/128 (`0` diffs)** |
| `stories15M-w4c4` | `w4c4` (`v4`) | 18.75 MB | 5 / 128 | **0.0151** | **134.41** | **133.34** | **0.9599** | 74.4% (`476/640`) | **128/128 (`0` diffs)** |
| `stories42M` | `int8` (`v4`) | 59.72 MB | 5 / 128 | **0.0440** | **31.88** | **31.78** | **4.0277** | 77.8% (`498/640`) | **128/128 (`0` diffs)** |
| `stories42M-w6c6` | `w6c6` (`v4`) | 49.34 MB | 5 / 128 | **0.0373** | **41.08** | **40.91** | **3.1292** | 76.7% (`491/640`) | **128/128 (`0` diffs)** |
| `stories42M-w4c8` | `w4c8` (`v4`) | 47.89 MB | 5 / 128 | **0.0368** | **42.76** | **42.57** | **3.0069** | 77.3% (`495/640`) | **128/128 (`0` diffs)** |
| `stories110M` | `int8` (`v4`) | 136.68 MB | 5 / 128 | **0.1036** | **12.44** | **12.41** | **10.3159** | 92.0% (`589/640`) | **128/128 (`0` diffs)** |
| `stories110M-w6c6` | `w6c6` (`v4`) | 109.30 MB | 5 / 128 | **0.0858** | **16.19** | **16.14** | **7.9315** | 92.8% (`594/640`) | **128/128 (`0` diffs)** |
| `stories110M-w4c8` | `w4c8` (`v4`) | 97.55 MB | 5 / 128 | **0.0789** | **18.58** | **18.51** | **6.9149** | 91.1% (`583/640`) | **128/128 (`0` diffs)** |
| `stories110M-w4c6` | `w4c6` (`v4`) | 91.41 MB | 5 / 128 | **0.0747** | **20.14** | **20.06** | **6.3800** | 91.7% (`587/640`) | **128/128 (`0` diffs)** |
| `supra50M` | `int8` (`v5` HDR) | 70.11 MB | 40 / 98 | **0.3700** | **24.80** | **22.89** | **4.2807** | 95.4% (`584/612`) | **98/98 (`0` diffs)** |
| `supra50M-w4c8` | `w4c8` (`v5` HDR) | 53.54 MB | 40 / 125 | **0.3277** | **34.02** | **31.46** | **3.9729** | 91.3% (`559/612`) | **125/125 (`0` diffs)** |
| `smollm2-135M-w6c6` | `w6c6` (`v5` HDR) | 133.28 MB | 35 / 128 | **0.8239** | **12.16** | **11.36** | **11.2710** | 84.9% (`540/636`) | **128/128 (`0` diffs)** |
| `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | 119.07 MB | 35 / 128 | **0.7791** | **13.77** | **12.79** | **10.0045** | 79.4% (`505/636`) | **128/128 (`0` diffs)** |
| `smollm2-135M-w4c6` | `w4c6` (`v5` HDR) | 111.99 MB | 35 / 128 | **0.7743** | **14.74** | **13.63** | **9.3882** | 78.8% (`501/636`) | **128/128 (`0` diffs)** |

### Pure CPU Baseline vs. NPU v8 Speedup (Same 150 MHz Bitstream, `stories260K`)

| Mode (`stories260K`, `int8`, 128 tok) | Backend | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Parity vs. `host_check` |
|---|---|---:|---:|---:|---:|---|
| Pure CPU (`USE_NPU=0`) | `cpu` | 0.3462 | 10.03 | 9.84 | 13.0103 | **128/128 (`0` diffs)** |
| Accelerated (`USE_NPU=1`) | `npu` | **0.0040** | **1,242.31** | **1,204.70** | **0.1063** | **128/128 (`0` diffs)** |
| **Measured Speedup** | — | **86.1×** | **123.9×** | **122.4×** | **122.4×** | — |

### Headline Highlights

- **`stories260K`** achieves **`1,242.31 tok/s`** decode (**`1,204.70 tok/s`** overall) and **`4.0 ms`** TTFT (**123.9×** decode speedup over the pure CPU baseline on the same 150 MHz bitstream).
- **`stories15M-w4c4`** runs at **`134.41 tok/s`** decode and completes all 128 tokens in **`0.96 s`**.
- **`stories110M-w4c6`** exceeds **`20 tok/s`** (**`20.14 tok/s`** decode, **`0.075 s`** TTFT, **91.7%** FP32 agreement), while `stories110M` (`int8`) sustains **`1,381.8 MB/s`** DDR3-800 read bandwidth (**`86.4%`** of the 1,600 MB/s theoretical peak).
- **`supra50M-w4c8`** (40-token Alpaca prompt) hits **`34.02 tok/s`** decode (**`0.328 s`** TTFT, **91.3%** FP32 agreement); **`supra50M`** (`int8`) hits **`24.80 tok/s`** decode (**`0.370 s`** TTFT, **95.4%** FP32 agreement).
- **`smollm2-135M-w4c6`** (35-token ChatML prompt) achieves **`0.774 s`** sub-second TTFT and **`14.74 tok/s`** decode (`9.39 s` total for 128 tokens).
- **Verification**: All 15 models passed real-FPGA parity (`0` diffs vs. `FakeNPU` v8), `GEMM == GEMV` in `host_check`, `npu_sim` (`STALL=0` and `STALL=35`, `1,618` commands / `243` memory checks, `0` errors), and `PROFILE=1` vs. `PROFILE=0` token identity (`tokens_match_p0 = True`).

---

## 2. SoC Clocking & 150 MHz Low-CPI DSP-Mul CPU (`CPU.v`)

- **Dual-Clock SoC + DDR3-800 (`mig_a.prj`)**:
  - `clk_wiz_0` (`bd_unify_clk.tcl`) drives `clk_out1 = 200.000 MHz` into `mig_7series_0/{clk_ref_i, sys_clk_i}` and **`clk_out2 = 150.000 MHz`** (`PLATFORM_CLOCK_HZ = 150000000u`) into CPU, NPU, I$/D$ AXI bridges, `jtag_axi_0`, UART, and `smartconnect_0/aclk`.
  - `mig_a.prj` runs DDR3 at **`100.000 MHz ui_clk` / `800 MT/s` (`1,600 MB/s` peak)** across `smartconnect_0` (`NUM_CLKS = 2`) with **16 outstanding read bursts** and **4 KiB (256-beat) bursts**.
- **Lean 150 MHz RV32IM CPU (`CPU.v`)**:
  - **3-cycle 4-DSP48E1 RV32M Multiplier**: Covers `MUL`/`MULH`/`MULHSU`/`MULHU` in 3 cycles (`1,753` LUTs, `4` DSP48E1s in OOC).
  - **Overlapped `FETCH`/`PICK` & Fast-Path `D_READ`/`D_CHECK`**: Overlaps instruction prefetch with register writeback and minimizes cache-hit FSM turnaround for fast NPU command dispatch.
  - **Full 256 MiB I-cache Window & Reset Tag Scrubbing**: 16 KiB direct-mapped I-cache (`512 × 256b`, 14-bit tag covering `0x6000_0000`–`0x6FFF_FFFF`), full I$/D$ valid/dirty scrub on `!rst_n`, and `Zicbom` cache maintenance (`CacheOps::cleanRange` / `invalidateRange`).

---

## 3. Modular NPU v8 Architecture (`0x4E08_0880`)

`Platform/hw/srcs/NPU.v` (`150 MHz`, `INFO = 0x4E08_0880`, `NVEC = 8`, `ACT = 128 KiB`) exposes the CPU `CUSTOM-0` port and a 128-bit AXI4 master, structurally wiring **29 modular RTL files** under `Platform/hw/srcs/npu/`:

```text
  CPU CUSTOM-0 (rs1, rs2, funct3, funct7, start/done)
         |
         v
  +----------------------------------------------------------------------+
  | Control Plane (npu/top/)                                             |
  |  npu_cmd_decode -> npu_regfile (ARG_0..3) -> npu_cmd_fifo (Depth 16) |
  |                 -> npu_dispatcher + npu_perf_cnt                     |
  +--------+------------------+------------------+------------------+----+
           | funct3=4         | funct3=5         | funct3=6         | funct3=7
           v                  v                  v                  v
  +----------------+  +---------------+  +----------------+  +------------+
  | linear_unit    |  | vec_unit      |  | attn_unit      |  | sys_unit   |
  | NVEC=8 DSP     |  | Batched VPU   |  | 4-lane Flash   |  | INFO/CNT   |
  | W8/W6/W4       |  | (nvec=1..8)   |  | ATTN_FLASH /   |  | DMA_LOAD/  |
  | Shifted RES32  |  | + VEC_EMBED   |  | ATTN_FLASH_MQ  |  | DMA_STORE  |
  | Fused Argmax   |  | RMS/RoPE/Swi  |  | Tree + PagedKV |  | SYS_WAIT   |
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
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_cmd_fifo.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Four 64-bit argument registers (`ARG_0..ARG_3`), Depth-16 snapshot Command FIFO for async CPU/NPU overlap, registered sync completion (`npu_done_o`/`npu_out_o`), sticky error tracking, and hardware performance counters (`busy`, `rd_beats`, `rd_stalls`, `wr_beats`). |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | 256-beat (4 KiB) / 16-outstanding `axi_rd_dma`, strided `axi_wr_dma`, and symmetric 1-cycle registered `rd_cmd_*` / `wr_cmd_*` command slices in `axi_dma_arbiter.v`. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | **`128 KiB`** on-chip activation SRAM (`8192 × 128b`, 32 RAMB36) holding full resident decode state and 8-token prefill tiles. |
| `npu/common/` | `mac_lanes.v`, `mac_lanes_pair.v`, `requant_pipe.v`, `sync_fifo.v` | 7-stage dual-lane DSP48E1 SIMD `mac_lanes_pair` (`128` DSP48E1s across `NVEC = 8`), input-registered `requant_pipe`, sync FIFOs. |
| `npu/sys/` | `sys_unit.v` | System info `0x4E08_0880`, counters, 128 KiB-aware `DMA_LOAD`/`DMA_STORE`, and `SYS_WAIT` (`funct3 = 7`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v`, `weight_unpack_w6.v` | **`NVEC = 8`** streaming GEMV (`nvec = 1`) / Tiled GEMM (`nvec = 2..8`) engine (`funct3 = 4`) with hardware `W8` / `W6` / group-scaled `W4` unpacking, sign-magnitude per-vector dynamic shift (`±15`) inside `EPI_RES32` (`ARG_3` carries `8 × 5-bit` shifts for HDR `ffn_down`), and fused classifier `Argmax`. |
| `npu/compute/vec/` | `vec_unit.v`, `vec_ctrl.v`, `vec_math.v`, `vec_dp.v` | Batched streaming VPU (`funct3 = 5`, `nvec = 1..8`): `VEC_RMSNORM`, `VEC_ROPE`, `VEC_SWIGLU8`, `VEC_SWIGLU16_DYN` (exporting per-vector dynamic `k` shifts via `SYS_CNT`), `VEC_RES_ADD32`, `VEC_REQUANT`, and **`VEC_EMBED` (`op = 6`)**. |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_score_dp.v`, `attn_value_dp.v`, `attn_flash_dp.v` | Fused hardware online-softmax GQA FlashAttention (`funct3 = 6`) with 4-lane parallel rescale/finalize, single-query `ATTN_FLASH`, and multi-query **`ATTN_FLASH_MQ` (`NQ = 1..8`)** supporting hardware causal masks, **28-bit Tree Attention masks**, and **64-page Hardware Paged KV Block-Table gather**. |

---

## 4. Software Architecture & Optimizations (`Platform/sw/`)

The bare-metal C++17 firmware uses a **flat, non-virtual architecture** (`0` virtual methods, `0` inheritance hierarchies, `0` kernel namespaces, `0` floating-point math on FPGA). All inference flows through a single concrete entry point `InferenceEngine::run(Span<const int> promptTokens, int maxNewTokens)` with one mode switch (`USE_NPU=1|0`):

| Layer | Concrete Modules | Role & Optimization |
|---|---|---|
| **Orchestration** | `LLMConsole`, `InferenceEngine` | `LLMConsole` handles `@LLM1` UART framing, `ModelLoader`, `CycleCounter`, and `Profiler`. `InferenceEngine::run()` resets `KVCache`, runs prompt `prefill()`, and loops `decodeNextToken()` with EOS detection and token emission via callback. |
| **Transformer** | `Transformer` | Separates **Prefill (`PREFILL_TILE_TOKENS = 8`)** and **Decode** while holding concrete `Backend`, `Attention`, and `KVCache` pointers (zero vtables, zero block-visitor callbacks). |
| **Compute & Attention** | `Backend`, `Attention`, `CPUKernels`, `GreedySampler` | `Backend` and `Attention` dispatch directly via `if (useNpu)` between NPU v8 (`NPUDriver`) and flat free-function integer baselines (`CPUKernels.cpp`), keeping pure CPU speedup comparison one flag away (`USE_NPU=0`). |
| **KV Cache** | `KVCache` | Flat 32-byte-aligned `[numLayers][maxSeqLen][kvDim]` arrays exposing direct `keyRow`/`valRow` and `keysSlice`/`valuesSlice` views for zero-copy NPU AXI DMA reads and writes. |

### Key Software-Hardware Co-Design Paths

- **128 KiB SRAM Resident Decode (`runResidentDecodeLayers`)**: Every decode operator—`VEC_EMBED`, `RMSNorm`, Q/K/V GEMV, `RoPE`, direct AXI DMA KV store, `ATTN_FLASH`, `OutProj + Residual`, FFN Gate/Up, `SwiGLU` / `SwiGLU16Dyn`, shifted `EPI_RES32` FFN Down, Final `RMSNorm`, and Classifier `Argmax`—stays on-chip inside `act_sram` and streams through the Depth-16 async Command FIFO. CPU performs **0% of decode math**, acting purely as command dispatcher and `Zicbom` cache manager.
- **Zero-Copy Tiled GEMM Prefill (`runTileLayers`, `PREFILL_TILE_TOKENS = 8`)**: Processes up to 8 prompt tokens per tile via `NVEC = 8` GEMM, batched `vec_unit`, `ATTN_FLASH_MQ`, and shifted `EPI_RES32`. Prefill `wv` GEMM and `RoPE(K)` DMA-write directly into `KVCache` slices (`prefill.kv_store = 0` cycles), eliminating intermediate `kTile`/`vTile` staging buffers and CPU `memcpy`.
- **Generic Multi-Architecture Support (`LQI8 v4` & `LQI8 v5 HDR`)**: Supports both standard `int16` residual models (`stories260K`–`110M`) and high-dynamic-range `int32` residual + dynamic-shift SwiGLU HuggingFace models (`Supra-50M-Instruct`, `SmolLM2-135M-Instruct`) with GQA, per-model `bos`/`eos`/`alt_eos`, and arbitrary `rms_norm_eps` / `rope_theta`.

---

## 5. Post-Route Timing & FPGA Resource Utilization

Measured on **`xc7a100tcsg324-1`** with **Vivado 2024.1** (`Physopt postRoute`) from `Platform/build/reports/post_route_timing_summary.rpt`, `post_route_utilization_top.rpt`, and `post_route_utilization_npu.rpt`:

### Timing Summary

| Metric | 150 MHz CPU + NPU v8 (`mig_a.prj`) | Status |
|---|---:|---|
| **CPU / NPU Clock (`clk_out2`)** | **`150.000 MHz`** (`6.667 ns`) | Met |
| **DDR3 `ui_clk` / Rate** | **`100.000 MHz` / `800 MT/s`** (`1,600 MB/s` peak) | Met (`smartconnect_0 NUM_CLKS = 2`) |
| **WNS / TNS** | **`+0.016 ns`** / `0.000 ns` | **Met (`0 / 209,295` failing endpoints)** |
| **WHS / THS** | **`+0.019 ns`** / `0.000 ns` | **Met (`0 / 209,139` failing endpoints)** |
| **WPWS / TPWS** | **`0.000 ns`** / `0.000 ns` | **Met (`0 / 65,246` failing; `clk_out2` `+2.083 ns`)** |

### Resource Utilization (Full SoC & NPU v8 Hierarchy)

| Hierarchy | LUTs (63,400) | FFs (126,800) | BRAM36 Tile (135) | DSP48E1 (240) |
|---|---:|---:|---:|---:|
| **Top SoC (150 MHz CPU + NPU v8 + MIG)** | **46,095 (72.71%)** | **53,847 (42.47%)** | **98.5 (72.96%)** (`94` R36 + `9` R18) | **199 (82.92%)** (`195` NPU + `4` CPU) |
| `MMIO_i/NPU_0/inst` (**NPU v8**) | **25,937 (40.91%)** | **30,042 (23.69%)** | **86.5 (`84` R36 + `5` R18)** | **195 (81.25%)** |
| ↳ `u_linear` (`NVEC=8`, `W6`, shifted `EPI_RES32`) | 9,756 | 14,750 | 32.0 | 150 |
| &nbsp;&nbsp;↳ `u_w6_unpack` (`weight_unpack_w6`) | 168 | 195 | 0.0 | 0 |
| &nbsp;&nbsp;↳ `u_dp` (`4× mac_lanes_pair`) | 7,318 | 10,520 | 32.0 | 144 |
| &nbsp;&nbsp;↳ `u_epi` (shifted `EPI_RES32` + `pack_fifo`) | 1,741 | 2,344 | 0.0 | 4 |
| ↳ `u_attn` (`4-lane Flash` + `ATTN_FLASH_MQ` + Paged KV) | 8,341 | 8,455 | 22.5 (`20` R36 + `5` R18) | 30 |
| &nbsp;&nbsp;↳ `u_flash` (`attn_flash_dp` 4-lane MQ/Tree/Paged) | 5,351 | 5,005 | 18.5 (`16` R36 + `5` R18) | 20 |
| ↳ `u_vec` (batched VPU + `VEC_EMBED` + `vec_math`) | 4,989 | 4,425 | 0.0 | 15 |
| ↳ `u_act_sram` (**`128 KiB`**) | 64 | 0 | **32.0** | 0 |
| ↳ `u_dispatcher` / `u_cmd_fifo` (D16+ARG3) / DMA / sys | 2,787 | 2,412 | 0.0 | 0 |

---

## 6. Real-FPGA `PROFILE=1` Breakdown & Sustained DDR3-800 Bandwidth

Measured live on the Arty A7-100T at **150 MHz** with **`mig_a.prj` (800 MT/s DDR3, 1,600 MB/s theoretical peak)** using `PROFILE=1` (`-DPROFILE_SYNC_NPU`, verifying `tokens_match_p0 = True` on all profiled models):

### Sustained End-to-End DDR3 Read Bandwidth

| Model | `PROFILE=1` Total Cycles / Time | `PROFILE=1` Decode | `tokens_match_p0` | `npu_rd_beats` (16 B) | `npu_rd_stalls` | Read Eff. | **Sustained Read BW** | `npu_wr_beats` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `stories260K` | `19.75M` cyc (`0.1316 s`) | `995.13 tok/s` | `True` | `2,823,806` (`45.2 MB`) | `4,882,444` | `36.6%` | **`343.2 MB/s`** *(latency-bound)* | `4,569` |
| `stories110M` | `1,569.90M` cyc (`10.4660 s`) | `12.26 tok/s` | `True` | `903,896,096` (`14.46 GB`) | `606,080,978` | `59.9%` | **`1,381.8 MB/s` (`86.4%` peak)** | `209,712` |
| `smollm2-135M-w4c6` | `1,448.83M` cyc (`9.6589 s`) | `14.29 tok/s` | `True` | `691,663,960` (`11.07 GB`) | `548,806,253` | `55.8%` | **`1,145.7 MB/s` (`71.6%` peak)** | `1,175,076` |

### Per-Op Cycle Breakdown (`PROFILE=1`, `mcycle` @ 150 MHz)

| Operator | `stories260K` Decode (`19.14M` cyc, 127 tok) | `stories110M` Decode (`1,554.37M` cyc, 127 tok) | `smollm2-135M-w4c6` Decode (`1,332.69M` cyc, 127 tok) | `smollm2-135M-w4c6` Prefill (`116.14M` cyc, 35 tok) |
|---|---:|---:|---:|---:|
| `embedding` | 0.07M (0.4%) | 0.21M (0.0%) | 0.17M (0.0%) | 1.65M (1.4%) |
| `rmsnorm` | 1.78M (9.3%) | 21.91M (1.4%) | 55.07M (4.1%) | 14.41M (12.4%) |
| `qkv_proj` | 1.80M (9.4%) | 283.59M (18.2%) | 132.04M (9.9%) | 9.92M (8.5%) |
| `rope` | 0.93M (4.8%) | 8.97M (0.6%) | 13.58M (1.0%) | 5.28M (4.5%) |
| `kv_store` | 0.31M (1.6%) | 2.50M (0.2%) | 2.75M (0.2%) | **0.00M (0.0%)** *(zero-copy DMA)* |
| `attn_scores` *(Flash/MQ)* | 4.93M (25.7%) | 56.84M (3.7%) | 130.20M (9.8%) | 17.09M (14.7%) |
| `out_proj` | 0.93M (4.9%) | 94.42M (6.1%) | 77.22M (5.8%) | 13.85M (11.9%) |
| `ffn_gate_up` | 2.36M (12.3%) | 500.82M (32.2%) | 404.80M (30.4%) | 22.77M (19.6%) |
| `ffn_swiglu` | 0.83M (4.3%) | 6.27M (0.4%) | 27.82M (2.1%) | 12.72M (11.0%) |
| `ffn_down` | 1.19M (6.2%) | 247.31M (15.9%) | 188.64M (14.2%) | 15.09M (13.0%) |
| `classifier` | 0.92M (4.8%) | 325.24M (20.9%) | 285.47M (21.4%) | 2.25M (1.9%) |

> Key takeaways:
> - **`stories110M` decode**: **93.3%** of cycles are linear weight streaming (`ffn_gate_up` + `classifier` + `qkv_proj` + `ffn_down` + `out_proj`), sustaining **`1,381.8 MB/s`** (**`86.4%`** of DDR3-800 peak).
> - **`smollm2-135M-w4c6` prefill**: Zero-copy AXI DMA KV write completely eliminated `prefill.kv_store` (`0` cycles), bringing total 35-token prefill down to **`116.14M` cycles (`0.774 s`)**.

---

## 7. Future Optimization Opportunities (Software Stack on NPU v8 Hardware)

With **`1,381.8 MB/s` (`86.4%`)** sustained DDR3-800 bandwidth and **17,305 free LUTs (27.3%)**, **36.5 free BRAM36 tiles (27.0%)**, **41 free DSP48E1s (17.1%)**, plus **hardware `ATTN_FLASH_MQ` (Causal/Tree masks + Paged KV Block-Tables) + `128 KiB act_sram` already built into NPU v8**, the highest-leverage next wins are purely **software-side algorithmic reductions in DDR3 weight traffic**:

1. **Speculative Decoding** (`Transformer::forwardBatch()` + `ATTN_FLASH_MQ`): Verify up to `NQ = 8` draft tokens per single DDR3 weight stream on `110M` / `SmolLM2-135M` for **2×–3× lossless decode speedup** using NPU v8's existing `NVEC = 8` linear + `ATTN_FLASH_MQ` hardware.
2. **Tree Attention**: Drive branching draft trees (`EAGLE` / `Medusa`-style masks) directly through NPU v8's **hardware 28-bit tree mask** in `ATTN_FLASH_MQ`.
3. **PagedAttention**: Replace contiguous `KVCache` with a paged block allocator feeding NPU v8's **hardware 64-page K/V block-table gather** in `ATTN_FLASH_MQ` for multi-sequence memory efficiency and prefix sharing.
4. **Prefix KV Caching**: Retain shared system-prompt KV prefixes (35–40 tokens for Alpaca/ChatML) across interactive turns to cut multi-turn TTFT by >50%.
5. **Continuous Batching**: Schedule multiple concurrent requests across `NVEC = 8` lanes to amortize DDR3 weight reads across independent sequences.
6. **INT4 KV Cache & Ultra-Low-Bit Weights**: Halve long-context KV traffic with INT4 KV dequantization, and explore activation-aware `W4C4` (AWQ), mixed-precision (`W3`/`W4`), or ternary (`1.58-bit`) weights to push `110M` / `135M` decode well past 25–35 tok/s within the 1,600 MB/s DDR3-800 envelope.
