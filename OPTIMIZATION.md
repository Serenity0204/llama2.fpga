# Optimization & Performance Report

This document details the hardware/software co-design optimizations, **NPU v7 (`0x4E07_0840`)** architecture, **150 MHz CPU/NPU + 100 MHz MIG DDR3-800** clocking upgrade, CPU micro-optimizations, profiling methodology, post-route timing/resource utilization, and verified real-FPGA results for `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`).

---

## 1. Executive Summary & Headline Results

All FPGA numbers below are measured on real **Arty A7-100T** hardware using the on-chip 64-bit `mcycle`/`mcycleh` counter (excluding UART transfer). The current **150 MHz NPU v7 v3 + `mig_a.prj` (800 MT/s DDR3)** bitstream closes timing cleanly (`WNS = +0.004 ns`, `WHS = +0.012 ns`, `WPWS = 0.000 ns`, `0 / 201,167` failing endpoints) and passes **13/13 models bit-exact (`0` token diffs)** against host `FakeNPU`.

### End-to-End Progression (Legacy 50 MHz → CPU 81.25 MHz → NPU v5 → NPU v6 → NPU v7 @ 150 MHz)

| Configuration | Model | Quant / Format | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Speedup vs. v6 | Speedup vs. CPU / Legacy |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Legacy 50 MHz NPU | `stories260K` | int8 | 0.100 | 26.00 | — | — | — | 1.00× Legacy |
| Legacy 50 MHz NPU | `stories110M` | int8 | 17.500 | 0.26 | — | — | — | 1.00× Legacy |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories260K` | int8 | 0.240 | 13.89 | 13.64 | 9.383 | — | 1.00× CPU |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories15M` | int8 | 6.885 | 0.34 | — | 379.33 | — | 1.00× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories260K` | int8 (`v4`) | 0.015 | 136.40 | 135.29 | 0.946 | — | 9.82× CPU / 5.25× Legacy |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories15M` | int8 (`v4`) | 0.081 | 33.90 | 33.44 | 3.828 | — | 99.7× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories15M-w4c4` | int4 (`v4`) | 0.074 | 42.05 | 41.37 | 3.094 | — | 123.7× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories42M` | int8 (`v4`) | 0.193 | 14.25 | 14.05 | 9.107 | — | — |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories110M` | int8 (`v4`) | 0.456 | 5.88 | 5.80 | 22.061 | — | 22.6× Legacy |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `supra50M` | int8 (`v5` HDR) | 2.760 | 8.71 | 7.13 | 14.590 | — | — |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | 6.254 | 3.67 | 3.13 | 40.853 | — | — |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories260K` | int8 (`v4`) | 0.008 | 908.63 | 869.05 | 0.147 | 1.00× | 65.4× CPU / 34.9× Legacy |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories15M` | int8 (`v4`) | 0.034 | 64.02 | 63.44 | 2.018 | 1.00× | 188.3× CPU |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories15M-w4c4` | int4 (`v4`) | 0.029 | 99.96 | 98.51 | 1.299 | 1.00× | 294.0× CPU |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories42M` | int8 (`v4`) | 0.070 | 24.68 | 24.54 | 5.217 | 1.00× | — |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories110M` | int8 (`v4`) | 0.156 | 9.70 | 9.66 | 13.246 | 1.00× | 37.3× Legacy |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories110M-w4c8` | `w4c8` (`v4`) | 0.126 | 14.18 | 14.09 | 9.085 | 1.00× | 54.5× Legacy |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `supra50M` | int8 (`v5` HDR) | 1.044 (40 tok) | 18.53 | 15.61 | 6.280 (98 tok) | 1.00× | — |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | 2.369 (35 tok) | 9.85 | 8.38 | 15.268 | 1.00× | — |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories260K` | int8 (`v4`) | **0.0091** | **1,000.04** | **940.77** | **0.1361** | **1.10×** | **72.0×** CPU / **38.5×** Legacy |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories15M` | int8 (`v4`) | **0.0323** | **79.66** | **78.69** | **1.6266** | **1.24×** (TTFT **1.05×**) | **234.3×** CPU |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories15M-w4c4` | `w4c4` (`v4`) | **0.0282** | **125.59** | **123.14** | **1.0394** | **1.26×** (TTFT **1.03×**) | **369.4×** CPU |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories42M` | int8 (`v4`) | **0.0631** | **30.94** | **30.71** | **4.1681** | **1.25×** (TTFT **1.11×**) | **2.17×** vs. v5 |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories42M-w6c6` | `w6c6` (`v4`) | **0.0565** | **39.54** | **39.16** | **3.2686** | *(1.60× vs. v6 int8)* | **2.77×** vs. v5 int8 |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories110M` | int8 (`v4`) | **0.1346** | **12.19** | **12.13** | **10.5509** | **1.26×** (TTFT **1.16×**) | **46.9×** decode / **130.0×** TTFT vs. Legacy |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories110M-w6c6` | `w6c6` (`v4`) | **0.1170** | **15.77** | **15.66** | **8.1725** | *(1.63× vs. v6 int8)* | **60.7×** decode vs. Legacy |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories110M-w4c8` | `w4c8` (`v4`) | **0.1100** | **18.04** | **17.90** | **7.1490** | **1.27×** (TTFT **1.15×**) | **69.4×** decode vs. Legacy |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `stories110M-w4c6` | `w4c6` (`v4`) | **0.1057** | **19.51** | **19.35** | **6.6140** | *(2.01× vs. v6 int8)* | **75.0×** decode / **165.6×** TTFT vs. Legacy |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `supra50M` | int8 (`v5` HDR) | **0.9113** (40 tok) | **24.02** | **19.80** | **4.9503** (98 tok) | **1.30×** (TTFT **1.15×**) | **2.76×** vs. v5 |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | **1.8619** (35 tok) | **13.28** | **11.21** | **11.4225** | **1.35×** (TTFT **1.27×**) | **3.62×** vs. v5 |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `smollm2-135M-w4c6` | `w4c6` (`v5` HDR) | **1.8568** (35 tok) | **14.19** | **11.85** | **10.8062** | *(1.44× vs. v6 w4c8)* | **3.87×** vs. v5 w4c8 |
| **150 MHz NPU v7 (`0x4E07_0840`)** | `smollm2-135M-w6c6` | `w6c6` (`v5` HDR) | **1.9244** (35 tok) | **11.76** | **10.06** | **12.7205** | *(1.19× vs. v6 w4c8)* | **3.20×** vs. v5 w4c8 |

> Highlights from the 150 MHz NPU v7 + DDR3-800 real-silicon runs (`PROFILE=0`, async Command FIFO):
> - **`stories260K`** breaks **`1,000 tok/s`** decode (**`1,000.04 tok/s`**, `0.1361 s` total).
> - **`stories15M-w4c4`** reaches **`125.59 tok/s`**.
> - **`stories110M-w4c6`** reaches **`19.51 tok/s`** (**2.01×** vs. NPU v6 int8, **75.0×** vs. Legacy 50 MHz).
> - **`smollm2-135M-w4c6`** reaches **`14.19 tok/s`** with **`1.857 s`** TTFT (**1.44×** decode and **1.28×** TTFT vs. NPU v6 `w4c8`).
> - **`mig_a.prj` (800 MT/s DDR3) stability**: 13/13 models passed checksum with `retries = 0`, zero hangs/drops; consecutive `stories110M` runs matched identically (`12.19 tok/s`, 128/128 identical tokens).

### Correctness & Bit-Exactness (`host_check` & Real-FPGA Parity)

Host verification (`host_check`) compiles the firmware's engine, backend, and model code against `FakeNPU` (modeling NPU v7 bit-identically to RTL) and verifies `GEMM == GEMV` bit-identical logits across 5 prompts per model, plus FP32 teacher-forced top-1 agreement. All 13 real-FPGA models were additionally checked token-for-token against `FakeNPU`:

| Model | Format & Quant | Size (vs. INT8) | FP32 Top-1 Agreement | Real-FPGA Parity vs. `FakeNPU` |
|---|---|---:|---:|---|
| `stories260K` | `LQI8 v4`, int8 | `0.38 MB` | `607/640` (**94.8%**) | **128/128 (`0` diffs)** |
| `stories15M` | `LQI8 v4`, int8 | `25.5 MB` | `512/640` (**80.0%**) | **128/128 (`0` diffs)** |
| `stories15M-w4c4` | `LQI8 v4`, `w4c4` | `18.8 MB` | `476/640` (**74.4%**) | **128/128 (`0` diffs)** |
| `stories42M` | `LQI8 v4`, int8 | `59.7 MB` | `498/640` (**77.8%**) | **128/128 (`0` diffs)** |
| `stories42M-w6c6` | `LQI8 v4`, `w6c6` | `49.3 MB` (`-17.4%`) | `491/640` (**76.7%**) | **128/128 (`0` diffs)** |
| `stories110M` | `LQI8 v4`, int8 | `136.7 MB` | `589/640` (**92.0%**) | **128/128 (`0` diffs)** |
| `stories110M-w6c6` | `LQI8 v4`, `w6c6` | `109.3 MB` (`-20.0%`) | `594/640` (**92.8%**) | **128/128 (`0` diffs)** |
| `stories110M-w4c8` | `LQI8 v4`, `w4c8` | `97.6 MB` | `583/640` (**91.1%**) | **128/128 (`0` diffs)** |
| `stories110M-w4c6` | `LQI8 v4`, `w4c6` | `91.4 MB` (`-33.1%`) | `587/640` (**91.7%**) | **128/128 (`0` diffs)** |
| `supra50M` | `LQI8 v5` HDR, int8 | `70.1 MB` | `584/612` (**95.4%**) | **98/98 (`0` diffs)** |
| `smollm2-135M-w4c8` | `LQI8 v5` HDR, `w4c8` | `119.1 MB` (`-28.6%`) | `505/636` (**79.4%**, 5P) | **128/128 (`0` diffs)** |
| `smollm2-135M-w4c6` | `LQI8 v5` HDR, `w4c6` | `112.0 MB` (`-32.9%`) | `501/636` (**78.8%**) | **128/128 (`0` diffs)** |
| `smollm2-135M-w6c6` | `LQI8 v5` HDR, `w6c6` | `133.3 MB` (`-20.1%`) | `540/636` (**84.9%**) | **128/128 (`0` diffs)** |

> All 13 models also passed `GEMM == GEMV` 5/5 in `host_check`, and `PROFILE=1` vs. `PROFILE=0` matched identically (`tokens_match_p0 = True`) on `stories260K`, `stories110M`, and `smollm2-135M-w4c6`. During Phase 5 bring-up, real-silicon parity caught a 1-line RTL bug in `vec_dp.v` where `OP_RMSNORM` skipped `S_NRM_EPS` for `cfg_flag_i == 0` (`int16` RMSNorm), leaving `nrm_eps_term_r` stale; registering `nrm_eps_term_r <= {32'd0, cfg_eps_or_shift_i};` restored 13/13 exact parity.

---

## 2. SoC Clocking & Lean High-Fmax CPU (`81.25 MHz → 150 MHz`)

### Clocking Evolution: 50 MHz → 81.25 MHz Unified → 150 MHz Dual-Clock + DDR3-800

1. **81.25 MHz Unified Clock (NPU v5/v6, `mig_b.prj`)**: Moved the CPU and NPU off the legacy 50 MHz domain onto `mig_7series_0/ui_clk` (`81.25 MHz`, `650 MT/s` DDR3, `1,300 MB/s` peak) with `smartconnect_0 NUM_CLKS = 1` to eliminate AXI CDC while closing the original out-of-order/pipelined CPU core at 81.25 MHz.
2. **150 MHz CPU/NPU + 100 MHz MIG DDR3-800 (NPU v7, `mig_a.prj`)**:
   - Configured `clk_wiz_0` (`bd_unify_clk.tcl`) with `clk_out1 = 200.000 MHz` feeding `mig_7series_0/{clk_ref_i, sys_clk_i}` and **`clk_out2 = 150.000 MHz`** (`PLATFORM_CLOCK_HZ = 150000000u`) driving CPU, NPU, I$/D$ AXI bridges, `jtag_axi_0`, UART, and `smartconnect_0/aclk`.
   - Switched MIG from `mig_b.prj` (`81.25 MHz ui_clk` / `650 MT/s`) to **`mig_a.prj` (`100.000 MHz ui_clk` / `800 MT/s`, `1,600 MB/s` theoretical peak — +23.1% memory bandwidth)**.
   - Configured **`smartconnect_0` with `NUM_CLKS = 2`** (`aclk = clk_out2` @ 150 MHz, `aclk1 = ui_clk` @ 100 MHz) supporting **16 outstanding read bursts** and **4 KiB (256-beat) bursts** across the asynchronous CDC boundary without stalling weight streaming.

### Lean Single-In-Flight 150 MHz `CPU.v`

Because NPU v6/v7 executes >99% of inference cycles on-chip, the control-plane RISC-V core does not need speculative superscalar complexity. Replacing the multi-stage pipelined CPU with a **lean single-in-flight FSM `CPU.v`** (`Platform/hw/srcs/sources_1/imports/CPU.v`):

- **Massive area reduction**: Cut CPU LUTs from **`12,239` → `1,687`** (`1,643` Logic LUTs + `44` LUTRAMs), **`0` DSP48E1s** (down from `4`), cutting Top SoC LUTs by **`−8,466` (−16.4%)** even after adding NPU v7 upgrades.
- **Zero forwarding/prediction critical paths**: Splitting RAM reads, ALU ops, and result selection into explicit states (`INIT`, `FETCH`, `PICK`, `DECODE`, `EXEC`, `RETIRE`, `I_*`, `D_*`, `M_*`) closes cleanly at **150.000 MHz**.
- **Full 256 MiB I-cache window**: 16 KiB direct-mapped I-cache (`512 × 256b` `ilines`, `512 × 15b` `itags`) covers the full `0x6000_0000`–`0x6FFF_FFFF` DDR3 window (`14`-bit tag `pc[27:14]` + valid bit).
- **`INIT` reset tag scrubbing**: On reset (`!rst_n`), the `INIT` state scrubs both I-cache `itags` and D-cache valid/dirty arrays (`dclear` across all 512 sets) before accepting execution, ensuring clean coherency across CPU Reset + JTAG-AXI reloads alongside `Zicbom` `CacheOps::invalidateRange`.

---

## 3. Data-Driven Bottleneck Analysis (CPU → NPU v5 → NPU v6 → NPU v7)

Profiling drove three successive rounds of hardware/software co-design:

1. **Round 1 (CPU Baseline → NPU v5)**: On 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`), `gemv` consumed **79.9%–97.7%** of decode cycles. Replacing the legacy 50 MHz 4×4 systolic array with a 128-bit streaming linear engine saturated **89%–92%** of DDR3-650 (`1,157–1,199 MB/s`).
2. **Round 2 (NPU v5 → NPU v6)**: With `gemv*` saturated, CPU vector ops (`rmsnorm`, `ffn_swiglu`, `attn_softmax`, `rope`) dominated (**75%+** on `260K`, **36%–39%** on `42M`/`110M`, **52.7%** on `SmolLM2-135M`). NPU v6 added **DSP48E1 dual-lane SIMD `NVEC=8`**, **`64 KiB act_sram`**, **`vec_unit`**, fused **`ATTN_FLASH`**, and **Depth-8 async `npu_cmd_fifo`**, shifting `42M`/`110M` decode to **88%–90%** DDR3-bound.
3. **Round 3 (NPU v6 → NPU v7 @ 150 MHz + DDR3-800)**: With NPU v6 saturating DDR3-650, throughput was capped by `mig_b.prj` (1,300 MB/s), `81.25 MHz` clock ceiling (both CPU/NPU compute latency on `260K`/`SmolLM2` and DMA dispatch overhead), and the lack of a 6-bit packed weight format between `W4` and `W8`. NPU v7 raises the SoC to **150 MHz**, unlocks **DDR3-800 (1,600 MB/s via `mig_a.prj`)**, adds a **177-LUT hardware `W6` unpacker** (`w4c6` / `w6c6` hitting **19.51 tok/s** on `110M` and **14.19 tok/s** on `SmolLM2-135M` with near-INT8 quality), and fuses `v5` HDR residual adds via **`EPI_RES32`**.

---

## 4. Modular NPU v7 Architecture (`0x4E07_0840`)

`Platform/hw/srcs/NPU.v` (`INFO = 0x4E07_0840`, `NVEC = 8`, `ACT = 64 KiB`) preserves the exact external CPU `CUSTOM-0` and 128-bit AXI4 master port list and remains backward-compatible with `0x4E05`/`0x4E06` firmware. It wires **29 modular RTL files** under `Platform/hw/srcs/npu/`:

| Directory | Key Modules | NPU v7 Role & Upgrades |
|---|---|---|
| `Platform/hw/srcs/` | `NPU.v` | Top-level structural wrapper (`CUSTOM-0` + 128-bit AXI4 master). |
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_cmd_fifo.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Command decode (`funct7[5]` async), regfile, **Depth-16 snapshot Command FIFO** (upgraded from Depth-8, 264-bit entries), unit dispatch (`funct3` 4/5/6/7), sticky error tracking, and perf counters. |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | **256-beat (4 KiB) / 16-outstanding** `axi_rd_dma` with 2-stage AR burst calculation (`AR_CALC1 -> AR_CALC2`) and 32-beat FWFT output FIFO; strided write DMA; 4-client arbitration. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | **64 KiB** (`4096 × 128b`, 16 RAMB36) on-chip activation SRAM and 4-client arbiter. |
| `npu/common/` | `mac_lanes.v`, `mac_lanes_pair.v`, `requant_pipe.v`, `sync_fifo.v` | **7-stage dual-lane DSP48E1 SIMD `mac_lanes_pair`** (`MREG=1`, `PREG=1`, registered sign-borrow unpack `s2b`, 128 DSP48E1s for `NVEC=8`); input-registered `requant_pipe` Stage 0; sync FIFOs. |
| `npu/sys/` | `sys_unit.v` | System info (`0x4E07_0840`), counters, `DMA_LOAD`/`DMA_STORE`, and `SYS_WAIT` (`funct3 = 7`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v`, **`weight_unpack_w6.v`** | **`NVEC = 8`** streaming GEMV/GEMM (`funct3 = 4`). New **`weight_unpack_w6.v` (177 LUTs, 195 FFs)** 4-phase zero-barrel-shifter 6-bit unpacker (3 input 128b beats → 4 sign-extended int8 128b beats, `mode[6]`). 3-stage validation (`ST_CHECK1..3`) and **`ST_LOAD_X` / AXI `AR` overlap** (issues read DMA while loading activations). **`EPI_RES32`** (`epi=5`) saturating int32 RMW in `act_sram` for `v5` HDR models, Depth-16 `pack_fifo`, 2-stage address pipeline, and 2-stage `EPI_ARGMAX`. |
| `npu/compute/vec/` | `vec_unit.v`, `vec_ctrl.v`, `vec_math.v`, `vec_dp.v` | **Streaming VPU (`funct3 = 5`)**: all 6 ops (`VEC_RMSNORM`, `VEC_ROPE`, `VEC_SWIGLU8`, `VEC_SWIGLU16_DYN`, `VEC_RES_ADD32`, `VEC_REQUANT`) pipelined at **~1 element/cycle** with registered DSP/BRAM boundaries, dual-copy LUT RAM, and 2-cycle/bit `isqrt64` (64 cyc) & `div64_32` (128 cyc) in `vec_math.v`. Includes the `OP_RMSNORM` `nrm_eps_term_r` fix for `flag=0` (`int16`). |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_score_dp.v`, `attn_value_dp.v`, `attn_flash_dp.v` | Block GQA attention (`funct3 = 6`) with pipelined **`ATTN_FLASH` (`op = 2`)** (`TILE_LEN = 64`, cached `1024×16b` `exp_lut` BRAM, 40-bit `acc_mem` BRAMs, balanced 4-stage K-pass / 2-stage V-pass RMW, 48-cycle restoring divider, persistent multi-block state). |

---

## 5. Software Optimizations & Future-Ready Abstractions

The C++17 firmware under `Platform/sw/` complements NPU v7 while remaining backward-compatible with v5/v6 bitstreams and CPU fallback:

- **Hardware `W6` / `W4C6` / `W6C6` & `EPI_RES32` Integration**: `NPUDriver::isV7()` enables `mode[6]` (`isInt6`) and `Epilogue::Residual32` (`5u`) in `NPUBackend.cpp` and `Transformer.cpp` (`wo` fused directly into `lay.x`, and `w2` fused whenever `hpShiftK == 0`), plus matching `wbits == 6` decoding in `CPUGemv`/`CPUGemm`, `ModelLoader`, `FakeNPU`, and `quantize_llama2.py`.
- **On-Chip `act_sram` Resident Decode + Async FIFO Chaining**: Keeps all layer activations resident in `64 KiB act_sram`, writes K/V directly to DDR3 via `directAppendPtrs`, and enqueues full layers asynchronously into the Depth-16 FIFO when `PROFILE=0`.
- **Prefill Batching (`PREFILL_TILE_TOKENS = 8`)**: Doubles GEMM weight reuse per tile (`NVEC = 8`) with async `dmaLoad -> linear -> dmaStore -> wait` chaining.
- **CPU Pure-Software Micro-Optimizations**: Eliminated hardware `div`/`rem` in `CPUVectorOps.o` via nested RoPE head loops, `__builtin_clzll` `isqrt64`, and LUT + Newton-Raphson `fastRecip46`/`fastRecip47`.
- **Generic `LQI8 v5` HDR Pure-Integer Pipeline**: Offline SmoothQuant + HF RoPE permutation + `int32` residual stream + `int16` dynamic-$2^k$ SwiGLU runs Instruct LLMs (`Supra-50M`, `SmolLM2-135M`) with zero floating point.
- **Extensible Interfaces**: `KVCacheInterface` (`visitBlocks()`, `rollback()`, `directAppendPtrs()`), `AttentionInterface`, `ComputeBackendInterface`, and `SamplerInterface` stay clean for speculative decoding, paged KV caches, and NPU v8.

---

## 6. Post-Route Timing & FPGA Resource Utilization

Measured on **`xc7a100tcsg324-1`** with **Vivado 2024.1** (`Physopt postRoute`) from `Platform/build/reports/post_route_timing_summary.rpt`, `post_route_utilization_top.rpt`, and `post_route_utilization_npu.rpt`:

### Timing Summary (NPU v6 @ 81.25 MHz vs. NPU v7 v3 @ 150 MHz)

| Metric | 81.25 MHz NPU v6 (`mig_b.prj`) | **150 MHz NPU v7 v3 (`mig_a.prj`)** | Delta / Status |
|---|---:|---:|---|
| **CPU / NPU Clock** | `81.250 MHz` (`12.308 ns`) | **`150.000 MHz` (`6.667 ns`)** | **+84.6% (1.85×)** |
| **DDR3 `ui_clk` / Rate** | `81.25 MHz` / `650 MT/s` (`1,300 MB/s`) | **`100.000 MHz` / `800 MT/s` (`1,600 MB/s`)** | **+23.1% (1.23×)** |
| **WNS / TNS** | `+0.126 ns` / `0.000 ns` | **`+0.004 ns` / `0.000 ns`** | **Met (`0 / 201,167` failing)** |
| **WHS / THS** | `+0.007 ns` / `0.000 ns` | **`+0.012 ns` / `0.000 ns`** | **Met (`0 / 201,011` failing)** |
| **WPWS / TPWS** | `+0.206 ns` / `0.000 ns` | **`0.000 ns` / `0.000 ns`** | **Met (`0 / 63,796` failing)** |
| `smartconnect_0 NUM_CLKS` | `1` (single clock) | **`2`** (150 MHz ↔ 100 MHz CDC) | All inter-clock paths met |

### Resource Utilization (Full SoC & NPU v7 Hierarchy)

| Hierarchy | LUTs (63,400) | FFs (126,800) | BRAM36 Tile (135) | DSP48E1 (240) |
|---|---:|---:|---:|---:|
| **Top SoC — NPU v6 (81.25 MHz)** | 51,718 (81.57%) | 49,521 (39.05%) | 77 (57.04%) | 200 (83.33%) |
| **Top SoC — NPU v7 v3 (150 MHz)** | **43,252 (68.22%)** | **53,402 (42.12%)** | **72 (53.33%)** | **196 (81.67%)** |
| *Change (Top SoC)* | **−8,466 (−16.4%)** | +3,881 (+7.8%) | **−5 (−6.5%)** | **−4 (−2.0%)** |
| `MMIO_i/NPU_0/inst` (NPU v6) | 22,238 (35.08%) | 18,026 (14.22%) | 58 (`57` R36 + `2` R18) | 196 (81.67%) |
| `MMIO_i/NPU_0/inst` (**NPU v7 v3**) | **23,345 (36.82%)** | **29,668 (23.40%)** | **60 (`59` R36 + `2` R18)** | **196 (81.67%)** |
| ↳ `u_linear` (`NVEC=8`, `W6`, `EPI_RES32`) | 9,139 | 14,606 | 32 | 150 |
| &nbsp;&nbsp;↳ `u_w6_unpack` (`weight_unpack_w6`) | 177 | 195 | 0 | 0 |
| &nbsp;&nbsp;↳ `u_dp` (`4× mac_lanes_pair`) | 6,896 | 10,519 | 32 | 144 |
| &nbsp;&nbsp;↳ `u_epi` (`EPI_RES32` + `pack_fifo`) | 1,551 | 2,295 | 0 | 4 |
| ↳ `u_attn` (`+ATTN_FLASH` pipelined) | 7,399 | 8,848 | 12 (`11` R36 + `2` R18) | 31 |
| ↳ `u_vec` (streaming VPU + `vec_math`) | 4,204 | 4,156 | 0 | 15 |
| ↳ `u_act_sram` (`64 KiB`) | 64 | 0 | 16 | 0 |
| ↳ `u_dispatcher` / `u_cmd_fifo` (D16) / DMA / sys | 2,539 | 2,058 | 0 | 0 |

---

## 7. Real-FPGA `PROFILE=1` Breakdown & DDR3 Bandwidth

Measured on the Arty A7-100T at **150 MHz** with **`mig_a.prj` (100 MHz `ui_clk` / 800 MT/s DDR3, 1,600 MB/s theoretical peak)** using a separate `Platform/build/sw_prof/main.bin` (`Platform/build/sw/main.bin` stays `PROFILE=0`).

### Sustained End-to-End DDR3 Read Bandwidth (`150 MHz` NPU v7)

| Model | `PROFILE=1` Total / Cycles | `PROFILE=1` Decode | `tokens_match_p0` | `npu_rd_beats` (16 B) | `npu_rd_stalls` | Read Eff. | **Sustained Read BW** | `npu_wr_beats` |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `stories260K` | `0.1716 s` (`25.74M` cyc) | `781.17 tok/s` | `True` | `2,824,514` (`45.2 MB`) | `4,831,174` | `36.9%` | **`263.3 MB/s`** *(latency-bound)* | `4,569` |
| `stories110M` | `10.7295 s` (`1,609.42M` cyc) | `11.99 tok/s` | `True` | `903,913,712` (`14.46 GB`) | `605,884,596` | `59.9%` | **`1,347.9 MB/s` (`84.2%` peak)** | `209,712` |
| `smollm2-135M-w4c6` | `11.1017 s` (`1,665.26M` cyc) | `13.74 tok/s` | `True` | `692,394,868` (`11.08 GB`) | `554,110,054` | `55.5%` | **`997.9 MB/s` (`62.4%` peak)** | `1,705,428` |

### Per-Op Cycle Breakdown (`PROFILE=1`, `mcycle` @ 150 MHz)

| Operator | `stories260K` Decode (`24.39M` cyc, 127 tok) | `stories110M` Decode (`1,589.25M` cyc, 127 tok) | `smollm2-135M-w4c6` Decode (`1,386.93M` cyc, 127 tok) | `smollm2-135M-w4c6` Prefill (`278.33M` cyc, 35 tok) |
|---|---:|---:|---:|---:|
| `embedding` | 1.60M (**6.6%**) | 18.00M (**1.1%**) | 12.45M (**0.9%**) | 3.29M (**1.2%**) |
| `rmsnorm` | 1.88M (**7.7%**) | 23.81M (**1.5%**) | 58.63M (**4.2%**) | 27.17M (**9.8%**) |
| `qkv_proj` | 1.97M (**8.1%**) | 284.08M (**17.9%**) | 133.43M (**9.6%**) | 11.83M (**4.2%**) |
| `rope` | 1.04M (**4.3%**) | 9.30M (**0.6%**) | 14.54M (**1.0%**) | 11.17M (**4.0%**) |
| `kv_store` | 0.59M (**2.4%**) | 3.29M (**0.2%**) | 4.28M (**0.3%**) | 5.33M (**1.9%**) |
| `attn_scores` *(FlashAttn)* | 5.60M (**23.0%**) | 65.61M (**4.1%**) | 146.76M (**10.6%**) | 19.10M (**6.9%**) |
| `out_proj` | 1.02M (**4.2%**) | 94.65M (**6.0%**) | 78.07M (**5.6%**) | 15.87M (**5.7%**) |
| `ffn_gate_up` | 2.45M (**10.0%**) | 501.04M (**31.5%**) | 405.57M (**29.2%**) | 26.97M (**9.7%**) |
| `ffn_swiglu` | 0.94M (**3.9%**) | 6.53M (**0.4%**) | 28.18M (**2.0%**) | 17.88M (**6.4%**) |
| `ffn_down` | 1.26M (**5.2%**) | 247.49M (**15.6%**) | 195.59M (**14.1%**) | 133.71M (**48.0%**) |
| `classifier` | 0.92M (**3.8%**) | 325.25M (**20.5%**) | 285.48M (**20.6%**) | 2.25M (**0.8%**) |

> On `stories110M` decode, **91.5%** of cycles are linear weight streaming (`ffn_gate_up` + `classifier` + `qkv_proj` + `ffn_down` + `out_proj`), confirming the accelerator is solidly **DDR3-800 bandwidth-bound at `1,347.9 MB/s` sustained** (`84.2%` of peak, up from `1,092 MB/s` on NPU v6). On `smollm2-135M-w4c6` prefill, **`ffn_down` accounts for `48.0%` (`0.89 s` of `1.86 s` TTFT)** because `hpShiftK != 0` triggers the `gemmOut32` + CPU `addShiftedResidual` fallback path.

*(For reference, NPU v6 @ 81.25 MHz `PROFILE=1` decode achieved `92.8K` cyc/tok on `stories260K`, `3.32M` cyc/tok on `stories42M`, `8.43M` cyc/tok on `stories110M`, and `8.37M` cyc/tok on `smollm2-135M-w4c8`.)*

---

## 8. Future Optimization Opportunities & NPU v8 Runway

With **~1.35 GB/s sustained DDR3-800 bandwidth**, **~20,148 free LUTs (31.8%)**, **63 free BRAM36s (46.7%)**, and **44 free DSP48E1s** remaining on the Artix-7 100T, the next wave of gains combines **algorithmic weight-traffic reductions** in software with a targeted **NPU v8 hardware runway**:

### Software & Algorithmic Optimizations (7 Key Levers)

1. **Speculative Decoding** (`Transformer::forwardBatch()` + `KVCacheInterface::rollback()`): Verify up to `NVEC = 8` draft tokens per single DDR3 weight stream on `110M` / `SmolLM2-135M` for **2×–3× lossless decode speedup**.
2. **Tree Attention**: Generalize single-chain speculative verification to branching draft trees (`EAGLE` / `Medusa`-style masks) to improve accepted tokens per DDR3 pass.
3. **PagedAttention**: Implement non-contiguous block-table KV caching behind `KVCacheInterface::visitBlocks()` to eliminate fragmentation and enable multi-sequence / long-context sharing.
4. **INT4 KV Cache**: Halve KV read/write DDR3 traffic and double max context length for long-context decode (`attn_scores` is already `10.6%` of `smollm2-135M-w4c6` decode).
5. **Prefix KV Caching**: Retain shared system-prompt KV prefixes (35–40 tokens for Alpaca/ChatML) across interactive turns to cut multi-turn TTFT by >50%.
6. **Continuous Batching**: Schedule multiple concurrent requests across `NVEC = 8` lanes to amortize DDR3 weight reads across independent users.
7. **Ultra-Low-Bit Quantization**: Explore activation-aware `W4C4` (AWQ), mixed-precision (`W3`/`W4`), or ternary (`1.58-bit`) weight formats to push `110M` / `135M` decode well past 20–30 tok/s within the 1,600 MB/s DDR3 envelope.

### Planned NPU v8 Hardware Runway

- **Eliminate the `smollm2-135M` `ffn_down` prefill hotspot (`48.0%` of TTFT)**: Add dynamic per-token shift support (`hpShiftK`) directly inside `EPI_RES32` (or fused `VEC_RES_ADD32` streaming) to remove the `gemmOut32` + CPU `addShiftedResidual` round-trip.
- **Hardware support for PagedAttention, INT4 KV, and Speculative/Tree masks**: Extend `attn_flash_dp` with per-block gather addresses, on-the-fly INT4 KV dequantization, and arbitrary causal/tree bitmasks.
- **Deeper `act_sram` / weight-stream reuse & higher utilization**: Exploit the spare ~20K LUTs / 63 BRAM36s / 44 DSPs on `xc7a100t` for wider buffering, reduced DMA/inter-op stall cycles (especially on `260K` and `SmolLM2`), and lower-bit weight unpackers (`W3` / `W2` / ternary).
