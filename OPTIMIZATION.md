# Optimization & Performance Report

This document details the hardware/software co-design optimizations, **NPU v8 (`0x4E08_0880`)** architecture, **150 MHz low-CPI DSP-mul CPU + 100 MHz MIG DDR3-800** clocking and SoC integration, profiling methodology, post-route timing/resource utilization, and verified real-FPGA results for `llama2.fpga` on the **Arty A7-100T** (`xc7a100tcsg324-1`).

---

## 1. Executive Summary & Headline Results

All FPGA numbers below are measured on real **Arty A7-100T** hardware using the on-chip 64-bit `mcycle`/`mcycleh` counter (excluding UART transfer). The current **150 MHz CPU (DSP-mul/low-CPI) + NPU v8 (`0x4E08_0880`, `128 KiB act_sram`) + `mig_a.prj` (800 MT/s DDR3)** bitstream closes timing cleanly (**`WNS = +0.016 ns`**, **`WHS = +0.019 ns`**, **`WPWS = 0.000 ns`**, **`0 / 209,295` failing endpoints**) and passes **13/13 models bit-exact (`0` token diffs)** against host `FakeNPU`.

### End-to-End Progression (Legacy 50 MHz → CPU 81.25 MHz → NPU v5 → NPU v6 → NPU v7 → NPU v8 @ 150 MHz)

| Configuration | Model | Quant / Format | TTFT (s) | Decode (tok/s) | Overall (tok/s) | Total (s) | Speedup vs. v7 | Speedup vs. v6 / Legacy |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Legacy 50 MHz NPU | `stories260K` | int8 | 0.100 | 26.00 | — | — | — | 1.00× Legacy |
| Legacy 50 MHz NPU | `stories110M` | int8 | 17.500 | 0.26 | — | — | — | 1.00× Legacy |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories260K` | int8 | 0.240 | 13.89 | 13.64 | 9.383 | — | 1.00× CPU |
| 81.25 MHz CPU (`USE_SOFTWARE_CFU=1`) | `stories15M` | int8 | 6.885 | 0.34 | — | 379.33 | — | 1.00× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories260K` | int8 (`v4`) | 0.015 | 136.40 | 135.29 | 0.946 | — | 9.82× CPU / 5.25× Legacy |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories15M` | int8 (`v4`) | 0.081 | 33.90 | 33.44 | 3.828 | — | 99.7× CPU |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `stories110M` | int8 (`v4`) | 0.456 | 5.88 | 5.80 | 22.061 | — | 22.6× Legacy |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `supra50M` | int8 (`v5` HDR) | 2.760 | 8.71 | 7.13 | 14.590 | — | — |
| 81.25 MHz NPU v5 (`0x4E05_0420`) | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | 6.254 | 3.67 | 3.13 | 40.853 | — | — |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories260K` | int8 (`v4`) | 0.008 | 908.63 | 869.05 | 0.147 | — | 1.00× v6 / 34.9× Legacy |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories15M` | int8 (`v4`) | 0.034 | 64.02 | 63.44 | 2.018 | — | 1.00× v6 / 188.3× CPU |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories15M-w4c4` | int4 (`v4`) | 0.029 | 99.96 | 98.51 | 1.299 | — | 1.00× v6 / 294.0× CPU |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories42M` | int8 (`v4`) | 0.070 | 24.68 | 24.54 | 5.217 | — | 1.00× v6 |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories110M` | int8 (`v4`) | 0.156 | 9.70 | 9.66 | 13.246 | — | 1.00× v6 / 37.3× Legacy |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `stories110M-w4c8` | `w4c8` (`v4`) | 0.126 | 14.18 | 14.09 | 9.085 | — | 1.00× v6 / 54.5× Legacy |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `supra50M` | int8 (`v5` HDR) | 1.044 (40 tok) | 18.53 | 15.61 | 6.280 (98 tok) | — | 1.00× v6 |
| 81.25 MHz NPU v6 (`0x4E06_0840`) | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | 2.369 (35 tok) | 9.85 | 8.38 | 15.268 | — | 1.00× v6 |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories260K` | int8 (`v4`) | 0.0091 | 1,000.04 | 940.77 | 0.1361 | 1.00× | 1.10× v6 / 38.5× Legacy |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories15M` | int8 (`v4`) | 0.0323 | 79.66 | 78.69 | 1.6266 | 1.00× | 1.24× v6 |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories15M-w4c4` | `w4c4` (`v4`) | 0.0282 | 125.59 | 123.14 | 1.0394 | 1.00× | 1.26× v6 |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories42M` | int8 (`v4`) | 0.0631 | 30.94 | 30.71 | 4.1681 | 1.00× | 1.25× v6 |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories42M-w6c6` | `w6c6` (`v4`) | 0.0565 | 39.54 | 39.16 | 3.2686 | 1.00× | *(1.60× vs. v6 int8)* |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories110M` | int8 (`v4`) | 0.1346 | 12.19 | 12.13 | 10.5509 | 1.00× | 1.26× v6 / 46.9× Legacy |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories110M-w6c6` | `w6c6` (`v4`) | 0.1170 | 15.77 | 15.66 | 8.1725 | 1.00× | *(1.63× vs. v6 int8)* |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories110M-w4c8` | `w4c8` (`v4`) | 0.1100 | 18.04 | 17.90 | 7.1490 | 1.00× | 1.27× v6 / 69.4× Legacy |
| 150 MHz NPU v7 (`0x4E07_0840`) | `stories110M-w4c6` | `w4c6` (`v4`) | 0.1057 | 19.51 | 19.35 | 6.6140 | 1.00× | *(2.01× vs. v6 int8)* |
| 150 MHz NPU v7 (`0x4E07_0840`) | `supra50M` | int8 (`v5` HDR) | 0.9113 (40 tok) | 24.02 | 19.80 | 4.9503 (98 tok) | 1.00× | 1.30× v6 |
| 150 MHz NPU v7 (`0x4E07_0840`) | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | 1.8619 (35 tok) | 13.28 | 11.21 | 11.4225 | 1.00× | 1.35× v6 |
| 150 MHz NPU v7 (`0x4E07_0840`) | `smollm2-135M-w4c6` | `w4c6` (`v5` HDR) | 1.8568 (35 tok) | 14.19 | 11.85 | 10.8062 | 1.00× | *(1.44× vs. v6 w4c8)* |
| 150 MHz NPU v7 (`0x4E07_0840`) | `smollm2-135M-w6c6` | `w6c6` (`v5` HDR) | 1.9244 (35 tok) | 11.76 | 10.06 | 12.7205 | 1.00× | *(1.19× vs. v6 w4c8)* |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories260K` | int8 (`v4`) | **0.0048** | **1,066.23** | **1,032.86** | **0.1239** | **1.07×** (TTFT **1.88×**) | **1.17×** v6 / **76.8×** CPU / **41.0×** Legacy |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories15M` | int8 (`v4`) | **0.0261** | **82.22** | **81.49** | **1.5708** | **1.03×** (TTFT **1.24×**) | **1.28×** v6 / **241.8×** CPU |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories15M-w4c4` | `w4c4` (`v4`) | **0.0221** | **131.98** | **130.03** | **0.9844** | **1.05×** (TTFT **1.28×**) | **1.32×** v6 / **388.2×** CPU |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories42M` | int8 (`v4`) | **0.0535** | **31.67** | **31.50** | **4.0632** | **1.02×** (TTFT **1.18×**) | **1.28×** v6 (TTFT **1.31×**) |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories42M-w6c6` | `w6c6` (`v4`) | **0.0470** | **40.75** | **40.47** | **3.1632** | **1.03×** (TTFT **1.20×**) | *(1.65× vs. v6 int8)* |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories110M` | int8 (`v4`) | **0.1179** | **12.39** | **12.34** | **10.3712** | **1.02×** (TTFT **1.14×**) | **1.28×** v6 / **47.7×** decode / **148.4×** TTFT vs. Legacy |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories110M-w6c6` | `w6c6` (`v4`) | **0.1005** | **16.09** | **16.01** | **7.9941** | **1.02×** (TTFT **1.16×**) | *(1.66× vs. v6 int8)* / **61.9×** Legacy |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories110M-w4c8` | `w4c8` (`v4`) | **0.0934** | **18.47** | **18.37** | **6.9694** | **1.02×** (TTFT **1.18×**) | **1.30×** v6 / **71.0×** Legacy |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `stories110M-w4c6` | `w4c6` (`v4`) | **0.0891** | **20.02** | **19.89** | **6.4341** | **1.03×** (TTFT **1.19×**) | *(2.06× vs. v6 int8)* / **77.0×** decode / **196.4×** TTFT vs. Legacy |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `supra50M` | int8 (`v5` HDR) | **0.4116** (40 tok) | **24.72** | **22.61** | **4.3352** (98 tok) | **1.03×** (TTFT **2.21×**) | **1.33×** v6 (TTFT **2.54×**) |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `smollm2-135M-w4c8` | `w4c8` (`v5` HDR) | **0.8629** (35 tok) | **13.71** | **12.64** | **10.1230** | **1.03×** (TTFT **2.16×**) | **1.39×** v6 (TTFT **2.75×**) |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `smollm2-135M-w4c6` | `w4c6` (`v5` HDR) | **0.8581** (35 tok) | **14.68** | **13.46** | **9.5067** | **1.03×** (TTFT **2.16×**) | *(1.49× decode / 2.76× TTFT vs. v6 w4c8)* |
| **150 MHz NPU v8 (`0x4E08_0880`)** | `smollm2-135M-w6c6` | `w6c6` (`v5` HDR) | **0.9092** (35 tok) | **12.10** | **11.22** | **11.4055** | **1.03×** (TTFT **2.12×**) | *(1.23× decode / 2.61× TTFT vs. v6 w4c8)* |

> Highlights from the **150 MHz CPU + NPU v8 (`0x4E08_0880`) + DDR3-800** real-silicon runs (`PROFILE=0`, async Command FIFO):
> - **`stories260K`** reaches **`1,066.23 tok/s`** decode and breaks **`1,000 tok/s` overall (`1,032.86 tok/s`)**, cutting TTFT nearly in half (`0.0091 s → 0.0048 s`, **1.88×**).
> - **`stories15M-w4c4`** reaches **`131.98 tok/s`** decode and generates all 128 tokens in **under 1 second (`0.9844 s`)**.
> - **`stories110M-w4c6`** breaks **`20 tok/s` (`20.02 tok/s`)** decode (**2.06×** vs. NPU v6 int8, **77.0×** vs. Legacy 50 MHz) with **`0.0891 s`** TTFT.
> - **`supra50M`** (40-token Alpaca prompt) cuts TTFT by **2.21×** (`0.9113 s → 0.4116 s`), hitting **`24.72 tok/s`** decode (`22.61 tok/s` overall).
> - **`smollm2-135M-w4c6`** (35-token ChatML prompt) breaks **sub-second TTFT (`0.8581 s`, 2.16× faster than v7 and 2.76× faster than v6)** with **`14.68 tok/s`** decode (`13.46 tok/s` overall, `9.51 s` total).
> - **`mig_a.prj` (800 MT/s DDR3) stability**: 13/13 models passed checksum with `retries = 0`, zero hangs/drops; consecutive `stories110M` runs matched identically (`12.39 tok/s`, 128/128 identical tokens).

### Correctness & Bit-Exactness (`host_check` & Real-FPGA Parity)

Host verification (`host_check`) compiles the firmware's engine, backend, and model code against `FakeNPU` (modeling NPU v8 bit-identically to RTL) and verifies `GEMM == GEMV` bit-identical logits across prompts, plus FP32 teacher-forced top-1 agreement. All 13 real-FPGA models were checked token-for-token against `FakeNPU` v8:

| Model | Format & Quant | Size (vs. INT8) | FP32 Top-1 Agreement | Real-FPGA Parity vs. `FakeNPU` v8 |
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

> All 13 models passed `GEMM == GEMV` in `host_check`, `npu_sim STALL=0 & STALL=35` passed `1,618` commands / `243` memory checks with `0` errors/warnings, `cpu_smoke_tb.v` passed all checks, and `PROFILE=1` vs. `PROFILE=0` matched identically (`tokens_match_p0 = True`) on `stories260K`, `stories110M`, and `smollm2-135M-w4c6`.

---

## 2. SoC Clocking & 150 MHz Low-CPI DSP-Mul CPU (`CPU.v`)

### Clocking Evolution: 50 MHz → 81.25 MHz Unified → 150 MHz Dual-Clock + DDR3-800

1. **81.25 MHz Unified Clock (NPU v5/v6, `mig_b.prj`)**: Moved CPU and NPU onto `mig_7series_0/ui_clk` (`81.25 MHz`, `650 MT/s` DDR3, `1,300 MB/s` peak) with `smartconnect_0 NUM_CLKS = 1`.
2. **150 MHz CPU/NPU + 100 MHz MIG DDR3-800 (NPU v7/v8, `mig_a.prj`)**:
   - `clk_wiz_0` (`bd_unify_clk.tcl`) drives `clk_out1 = 200.000 MHz` into `mig_7series_0/{clk_ref_i, sys_clk_i}` and **`clk_out2 = 150.000 MHz`** (`PLATFORM_CLOCK_HZ = 150000000u`) into CPU, NPU, I$/D$ AXI bridges, `jtag_axi_0`, UART, and `smartconnect_0/aclk`.
   - **`mig_a.prj`** runs DDR3 at **`100.000 MHz ui_clk` / `800 MT/s` (`1,600 MB/s` peak, +23.1% vs. DDR3-650)** across `smartconnect_0 NUM_CLKS = 2` with **16 outstanding read bursts** and **4 KiB (256-beat) bursts**.

### 150 MHz Low-CPI DSP-Mul `CPU.v` (Phase 2 Upgrade)

Building on the lean single-in-flight 150 MHz `CPU.v` from v7 (which cut CPU LUTs from `12,239` → `1,687`), Phase 2 upgraded `CPU.v` for markedly lower control-plane CPI at minimal area cost (**`1,753` LUTs, `4` DSP48E1s** in OOC, closing at 150 MHz):

- **3-cycle 4-DSP RV32M Multiplier**: Replaces the 33-cycle shift-and-add multiplier with a pipelined 4-DSP48E1 partial-product multiplier covering `MUL`/`MULH`/`MULHSU`/`MULHU` in **3 cycles** (**11× faster multiplies** — critical for quantization/addressing math and `USE_SOFTWARE_CFU=1` fallback).
- **Overlapped `FETCH`/`PICK` & Fast-Path `D_READ`/`D_CHECK`**: Overlaps next-instruction prefetch with register writeback and trims unnecessary FSM turnaround cycles on cache hits, cutting the 1M-iteration `nop` loop (`p` test) from **`13,000,104` cycles (`86 ms`) → `11,000,178` cycles (`73 ms`, −15.4% CPI)** and accelerating CPU-side command dispatch during `260K` and prefill.
- **Full 256 MiB I-cache window & `INIT` Reset Tag Scrubbing**: 16 KiB direct-mapped I-cache (`512 × 256b`, 14-bit tag covering `0x6000_0000`–`0x6FFF_FFFF`) and full I$/D$ valid/dirty scrub on `!rst_n` ensure clean JTAG-AXI reload coherency alongside `Zicbom` `CacheOps::invalidateRange`.

---

## 3. Data-Driven Bottleneck Analysis (CPU → NPU v5 → v6 → v7 → v8)

Four successive rounds of `PROFILE=1` profiling drove every architectural upgrade:

1. **Round 1 (CPU → NPU v5)**: `gemv` consumed **79.9%–97.7%** of CPU decode cycles; NPU v5's 128-bit streaming linear engine saturated **89%–92%** of DDR3-650.
2. **Round 2 (NPU v5 → NPU v6)**: Vector ops (`rmsnorm`, `ffn_swiglu`, `attn_softmax`, `rope`) became 36%–75% of decode; NPU v6 added **DSP48E1 dual-lane `NVEC=8`**, **`64 KiB act_sram`**, **`vec_unit`**, fused **`ATTN_FLASH`**, and async **`npu_cmd_fifo`**.
3. **Round 3 (NPU v6 → NPU v7 @ 150 MHz + DDR3-800)**: Raised SoC clock to **150 MHz**, upgraded MIG to **`mig_a.prj` (800 MT/s DDR3, 1,600 MB/s)**, added **hardware `W6` unpacking**, and added basic **`EPI_RES32`**.
4. **Round 4 (NPU v7 → NPU v8 @ 150 MHz)**: `PROFILE=1` on v7 exposed three high-leverage bottlenecks remaining within the Artix-7 100T's spare BRAM/LUT budget:
   - **`smollm2-135M-w4c6` Prefill `ffn_down` = `48.0%` of TTFT (`133.71M` cycles / `0.89 s`)**: Because `hpShiftK != 0` bypassed `EPI_RES32` and fell back to `gemmOut32` DDR3 writeback + CPU `addShiftedResidual`. **NPU v8 adds sign-magnitude per-vector shift (`±15`) directly inside `EPI_RES32`**, cutting `prefill.ffn_down` by **8.39×** (`133.71M → 15.94M` cycles)!
   - **Prefill vector & attention loop overhead (`rmsnorm` 9.8%, `rope` 4.0%, `ffn_swiglu` 6.4%, `attn_scores` 6.9% on `smollm2`, plus `embedding` 6.6% on `260K` / `18.0M` cyc on `110M`)**: **NPU v8 doubles `act_sram` to `128 KiB`**, adds **Batched `vec_unit` (`nvec = 1..8`)**, adds hardware **`VEC_EMBED`** (cutting `decode.embedding` by **9.6×–62×**!), and upgrades `attn_flash_dp` to a **4-lane parallel datapath + `ATTN_FLASH_MQ` (`NQ = 1..8` Causal/Tree + Hardware Paged KV Block-Table)**, cutting Instruct TTFT by **2.12×–2.21×** across `supra50M` and `smollm2-135M`!
   - **Decode `260K` / `110M` dispatch & residual stalls**: Combining the low-CPI 3-cycle-mul `CPU.v`, `VEC_EMBED`, and 4-lane `attn_flash_dp` pushed `stories260K` to **`1,066.23 tok/s`**, `stories110M-w4c6` past **`20 tok/s` (`20.02 tok/s`)**, and sustained DDR3-800 read bandwidth to **`1,376.4 MB/s` (`86.0%` of peak)**!

---

## 4. Modular NPU v8 Architecture (`0x4E08_0880`)

`Platform/hw/srcs/NPU.v` (`INFO = 0x4E08_0880`, `NVEC = 8`, `ACT = 128 KiB`) preserves the exact external CPU `CUSTOM-0` and 128-bit AXI4 master port list and remains backward-compatible with `0x4E05`/`0x4E06`/`0x4E07` firmware. It wires **29 modular RTL files** under `Platform/hw/srcs/npu/`:

| Directory | Key Modules | NPU v8 Role & Upgrades |
|---|---|---|
| `Platform/hw/srcs/` | `NPU.v` | Top-level structural wrapper (`CUSTOM-0` + 128-bit AXI4 master, `ACT_AW = 13` for 128 KiB). |
| `npu/top/` | `npu_cmd_decode.v`, `npu_regfile.v`, `npu_cmd_fifo.v`, `npu_dispatcher.v`, `npu_perf_cnt.v` | Added **`ARG_3`** (`64`-bit 4th argument register), Depth-16 snapshot Command FIFO (carrying `ARG_0..ARG_3`), registered `npu_done_o`/`npu_out_o` on sync completion (150 MHz timing closure), sticky error tracking, and perf counters. |
| `npu/dma/` | `axi_rd_dma.v`, `axi_wr_dma.v`, `axi_dma_arbiter.v` | **256-beat (4 KiB) / 16-outstanding** `axi_rd_dma`, strided `axi_wr_dma`, and **1-cycle registered command slices on both `rd_cmd_*` and `wr_cmd_*`** in `axi_dma_arbiter.v` breaking cross-unit fanout at 150 MHz. |
| `npu/memory/` | `act_sram.v`, `act_sram_arbiter.v` | **Doubled to `128 KiB`** (`8192 × 128b`, **32 RAMB36** — holds full 8-token prefill tiles in `act_sram`, eliminating DDR3 intermediate spills). |
| `npu/common/` | `mac_lanes.v`, `mac_lanes_pair.v`, `requant_pipe.v`, `sync_fifo.v` | 7-stage dual-lane DSP48E1 SIMD `mac_lanes_pair` (`128` DSP48E1s for `NVEC=8`), input-registered `requant_pipe` Stage 0, sync FIFOs. |
| `npu/sys/` | `sys_unit.v` | System info **`0x4E08_0880`**, counters, **128 KiB-aware `DMA_LOAD`/`DMA_STORE`** (bit 16 of `act_addr` in `rs1[0]`), 2-stage `ST_DMA_CHK`/`ST_DMA_CHK2` validation, `SYS_WAIT` (`funct3 = 7`). |
| `npu/compute/linear/` | `linear_unit.v`, `linear_ctrl.v`, `linear_datapath.v`, `linear_epilogue.v`, `weight_unpack_w6.v` | **`NVEC = 8`** streaming GEMV/GEMM (`funct3 = 4`) with `W4`/`W6`/`W8` unpacking. **Sign-magnitude per-vector shift (`±15`) in `EPI_RES32`** (`ARG_3` carries `8 × 5-bit` signed shifts for `hpShiftK != 0` HDR models), fusing `ffn_down` directly into `act_sram` int32 residual without DDR3 round-trips! Registered `cur_row_last_r` closes 150 MHz. |
| `npu/compute/vec/` | `vec_unit.v`, `vec_ctrl.v`, `vec_math.v`, `vec_dp.v` | **Batched Streaming VPU (`funct3 = 5`, `nvec = 1..8`)**: loops over up to 8 tokens in a single command (`VEC_RMSNORM`, `VEC_ROPE`, `VEC_SWIGLU8`, `VEC_SWIGLU16_DYN`, `VEC_RES_ADD32`, `VEC_REQUANT`) with per-token dynamic `k` shifts exported via `SYS_CNT`. New **`VEC_EMBED` (`op = 6`)** streams embedding lookup + requantization directly from DDR3 into `act_sram` (`int8` or `int32` HDR). |
| `npu/compute/attn/` | `attn_unit.v`, `attn_ctrl.v`, `attn_score_dp.v`, `attn_value_dp.v`, `attn_flash_dp.v` | Block GQA attention (`funct3 = 6`) upgraded with **4-lane parallel `attn_flash_dp`** (4× rescale/finalize throughput), **`ATTN_FLASH_MQ` (`op = 3`, `NQ = 1..8` queries)** with **hardware Causal & Tree bitmask (`28`-bit) support** and **hardware Paged KV Block-Table gather** (64-page K/V tables in distributed RAM), distributed-RAM split-16b `score_acc_lo`/`score_acc_hi` in `attn_flash_dp` & `attn_score_dp`, registered `attn_unit` SRAM write port, and 5-stage `attn_value_dp`. |

---

## 5. Software Optimizations & Future-Ready Abstractions

The C++17 firmware under `Platform/sw/` leverages NPU v8 automatically when `NPUDriver::isV8()` is detected while preserving full backward compatibility with v5/v6/v7 bitstreams and `USE_SOFTWARE_CFU=1`:

- **Full-Tile `128 KiB act_sram` Resident Prefill (`PREFILL_TILE_TOKENS = 8`)**: Holds all 8-token prefill activations (`x`, `xb`, `q`, `k`, `v`, `hb`, `hb2`) on-chip, fusing `VEC_EMBED`, batched `VEC_RMSNORM`/`VEC_ROPE`/`VEC_SWIGLU16_DYN`, shifted `EPI_RES32` for `ffn_down`, and **`NPUAttention::prefill()` wired directly to `ATTN_FLASH_MQ`** (eliminating DDR3 score/value materialization during prefill!).
- **Hardware `VEC_EMBED`**: Replaces CPU-side DDR3 embedding copy + dequant/requant loops on both decode (`18.00M → 0.29M` cyc on `110M`, **62×**) and prefill (`3.29M → 1.65M` cyc on `smollm2-135M`).
- **Shifted `EPI_RES32` (`hpShiftK != 0`)**: Packs per-token dynamic `k` shifts from `VEC_SWIGLU16_DYN` into `ARG_3`, fusing `ffn_down` directly into `lay.x` during both decode and prefill (`prefill.ffn_down` **133.71M → 15.94M**, **8.39×**).
- **Hardware Ready for Speculative/Tree/Paged Software**: `NPUDriver::attnFlashMq()` and `FakeNPU` already support arbitrary `NQ = 1..8` causal/tree bitmasks and non-contiguous paged KV block-table gather behind `KVCacheInterface::visitBlocks()` / `rollback()`.

---

## 6. Post-Route Timing & FPGA Resource Utilization

Measured on **`xc7a100tcsg324-1`** with **Vivado 2024.1** (`Physopt postRoute`) from `Platform/build/reports/post_route_timing_summary.rpt`, `post_route_utilization_top.rpt`, and `post_route_utilization_npu.rpt`:

### Timing Summary (NPU v6 @ 81.25 MHz → NPU v7 @ 150 MHz → **NPU v8 @ 150 MHz**)

| Metric | 81.25 MHz NPU v6 (`mig_b.prj`) | 150 MHz NPU v7 (`mig_a.prj`) | **150 MHz NPU v8 (`mig_a.prj`)** | Status |
|---|---:|---:|---:|---|
| **CPU / NPU Clock** | `81.250 MHz` (`12.308 ns`) | `150.000 MHz` (`6.667 ns`) | **`150.000 MHz` (`6.667 ns`)** | **+84.6% (1.85×) vs. v6** |
| **DDR3 `ui_clk` / Rate** | `81.25 MHz` / `650 MT/s` (`1,300 MB/s`) | `100.000 MHz` / `800 MT/s` (`1,600 MB/s`) | **`100.000 MHz` / `800 MT/s` (`1,600 MB/s`)** | **+23.1% (1.23×) vs. v6** |
| **WNS / TNS** | `+0.126 ns` / `0.000 ns` | `+0.004 ns` / `0.000 ns` | **`+0.016 ns` / `0.000 ns`** | **Met (`0 / 209,295` failing)** |
| **WHS / THS** | `+0.007 ns` / `0.000 ns` | `+0.012 ns` / `0.000 ns` | **`+0.019 ns` / `0.000 ns`** | **Met (`0 / 209,139` failing)** |
| **WPWS / TPWS** | `+0.206 ns` / `0.000 ns` | `0.000 ns` / `0.000 ns` | **`0.000 ns` / `0.000 ns`** | **Met (`0 / 65,246` failing; `clk_out2` `+2.083 ns`)** |
| `smartconnect_0 NUM_CLKS` | `1` (single clock) | `2` (150 MHz ↔ 100 MHz CDC) | **`2`** (150 MHz ↔ 100 MHz CDC) | All inter-clock paths met |

### Resource Utilization (Full SoC & NPU v8 Hierarchy)

| Hierarchy | LUTs (63,400) | FFs (126,800) | BRAM36 Tile (135) | DSP48E1 (240) |
|---|---:|---:|---:|---:|
| **Top SoC — NPU v6 (81.25 MHz)** | 51,718 (81.57%) | 49,521 (39.05%) | 77.0 (57.04%) | 200 (83.33%) |
| **Top SoC — NPU v7 (150 MHz)** | 43,252 (68.22%) | 53,402 (42.12%) | 72.0 (53.33%) | 196 (81.67%) |
| **Top SoC — NPU v8 (150 MHz)** | **46,095 (72.71%)** | **53,847 (42.47%)** | **98.5 (72.96%)** (`94` R36 + `9` R18) | **199 (82.92%)** (`195` NPU + `4` CPU) |
| *Change (Top SoC vs. v6)* | **−5,623 (−10.9%)** | +4,326 (+8.7%) | +21.5 (+27.9%) | −1 (−0.5%) |
| `MMIO_i/NPU_0/inst` (NPU v7) | 23,345 (36.82%) | 29,668 (23.40%) | 60.0 (`59` R36 + `2` R18) | 196 (81.67%) |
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

## 7. Real-FPGA `PROFILE=1` Breakdown & DDR3 Bandwidth

Measured on the Arty A7-100T at **150 MHz** with **`mig_a.prj` (100 MHz `ui_clk` / 800 MT/s DDR3, 1,600 MB/s theoretical peak)** using a separate `Platform/build/sw_prof/main.bin` (`Platform/build/sw/main.bin` stays `PROFILE=0`).

### Sustained End-to-End DDR3 Read Bandwidth (`150 MHz` NPU v8 vs. v7)

| Model | `PROFILE=1` Total / Cycles (v7 → **v8**) | `PROFILE=1` Decode | `tokens_match_p0` | `npu_rd_beats` (16 B) | `npu_rd_stalls` | Read Eff. | **Sustained Read BW (v7 → v8)** | `npu_wr_beats` (v7 → **v8**) |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `stories260K` | `25.74M` → **`22.28M` cyc (`0.1485 s`)** | `883.63 tok/s` | `True` | `2,823,806` (`45.2 MB`) | `4,889,728` | `36.6%` | `263.3` → **`304.2 MB/s`** *(latency-bound)* | `4,569` → **`4,569`** |
| `stories110M` | `1,609.42M` → **`1,576.12M` cyc (`10.5074 s`)** | `12.22 tok/s` | `True` | `903,896,096` (`14.46 GB`) | `606,080,021` | `59.9%` | `1,347.9` → **`1,376.4 MB/s` (`86.0%` peak)** | `209,712` → **`209,712`** |
| `smollm2-135M-w4c6` | `1,665.26M` → **`1,467.33M` cyc (`9.7822 s`)** | `14.23 tok/s` | `True` | `691,663,960` (`11.07 GB`) | `548,831,873` | `55.8%` | `997.9` → **`1,131.3 MB/s` (`70.7%` peak)** | `1,705,428` → **`1,175,076` (−31.1%)** |

### Per-Op Cycle Breakdown (`PROFILE=1`, `mcycle` @ 150 MHz — NPU v8 vs. v7)

| Operator | `stories260K` Decode (`21.56M` cyc, 127 tok) | `stories110M` Decode (`1,558.43M` cyc, 127 tok) | `smollm2-135M-w4c6` Decode (`1,338.62M` cyc, 127 tok) | `smollm2-135M-w4c6` Prefill (`128.71M` cyc, 35 tok; v7 `278.33M`) |
|---|---:|---:|---:|---:|
| `embedding` | **0.17M** (0.8%, *v7 1.60M — **9.6×***) | **0.29M** (0.0%, *v7 18.00M — **62×***) | **0.26M** (0.0%, *v7 12.45M — **48×***) | **1.65M** (1.3%, *v7 3.29M — **2.0×***) |
| `rmsnorm` | 1.82M (8.4%) | 22.00M (1.4%) | 55.31M (4.1%) | **15.18M** (11.8%, *v7 27.17M — **1.79×***) |
| `qkv_proj` | 1.87M (8.7%) | 283.77M (18.2%) | 132.60M (9.9%) | 10.39M (8.1%, *v7 11.83M*) |
| `rope` | 1.04M (4.8%) | 9.19M (0.6%) | 14.12M (1.1%) | **6.02M** (4.7%, *v7 11.17M — **1.86×***) |
| `kv_store` | 0.48M (2.2%) | 2.79M (0.2%) | 3.43M (0.3%) | 4.62M (3.6%, *v7 5.33M*) |
| `attn_scores` *(Flash/MQ)* | 5.64M (26.2%) | **58.47M** (3.8%, *v7 65.61M — **−10.9%***) | **131.81M** (9.8%, *v7 146.76M — **−10.2%***) | 17.54M (13.6%, *v7 19.10M*) |
| `out_proj` | 0.97M (4.5%) | 94.52M (6.1%) | 77.66M (5.8%) | 14.49M (11.3%, *v7 15.87M*) |
| `ffn_gate_up` | 2.42M (11.2%) | 500.95M (32.1%) | 405.20M (30.3%) | 25.03M (19.4%, *v7 26.97M*) |
| `ffn_swiglu` | 1.29M (6.0%) | 7.37M (0.5%) | 29.05M (2.2%) | **13.57M** (10.5%, *v7 17.88M — **1.32×***) |
| `ffn_down` | 1.23M (5.7%) | 247.41M (15.9%) | **188.93M** (14.1%, *v7 195.59M*) | **15.94M** (12.4%, *v7 133.71M — **8.39×***) |
| `classifier` | 0.96M (4.4%) | 325.26M (20.9%) | 285.50M (21.3%) | 2.25M (1.7%, *v7 2.25M*) |

> Key takeaways from NPU v8 `PROFILE=1`:
> - **`stories110M` decode**: **93.2%** of cycles are linear weight streaming (`ffn_gate_up` + `classifier` + `qkv_proj` + `ffn_down` + `out_proj`), achieving **`1,376.4 MB/s` sustained** (**`86.0%`** of DDR3-800 theoretical peak, up from `1,347.9 MB/s` on v7 and `1,092 MB/s` on v6).
> - **`smollm2-135M-w4c6` prefill**: Eliminating the `hpShiftK != 0` CPU fallback via shifted `EPI_RES32` slashed `prefill.ffn_down` from **`133.71M` (`48.0%`) → `15.94M` (`12.4%`, 8.39×)**, while Batched `vec_unit` + `VEC_EMBED` + `ATTN_FLASH_MQ` cut total prefill cycles by **2.16×** (`278.33M → 128.71M`), lifting sustained end-to-end bandwidth from `997.9` → **`1,131.3 MB/s` (`70.7%` peak)** and cutting DDR3 writes by **`-31.1%`**.
> - **`stories260K`**: Total `PROFILE=1` cycles dropped **`-13.4%`** (`25.74M → 22.28M`), driven by `VEC_EMBED` (**9.6×**) and the lower-CPI 150 MHz CPU.

---

## 8. Future Optimization Opportunities (Software Stack on NPU v8 Hardware)

With **`1,376.4 MB/s` (`86.0%`)** sustained DDR3-800 bandwidth, **17,305 free LUTs (27.3%)**, **36.5 free BRAM36 tiles (27.0%)**, **41 free DSP48E1s (17.1%)**, and **hardware `ATTN_FLASH_MQ` (Causal/Tree masks + Paged KV Block-Tables) + `128 KiB act_sram` already built into NPU v8**, the next major throughput gains come purely from **algorithmic weight-traffic reductions in software**:

1. **Speculative Decoding** (`Transformer::forwardBatch()` + `ATTN_FLASH_MQ` + `KVCacheInterface::rollback()`): Verify up to `NQ = 8` draft tokens per single DDR3 weight stream on `110M` / `SmolLM2-135M` for **2×–3× lossless decode speedup** using NPU v8's existing `NVEC=8` linear + `ATTN_FLASH_MQ` hardware!
2. **Tree Attention**: Drive branching draft trees (`EAGLE` / `Medusa`-style masks) directly through NPU v8's **hardware 28-bit tree mask** in `ATTN_FLASH_MQ` to maximize accepted tokens per DDR3 pass.
3. **PagedAttention**: Implement a `PagedKVCache` behind `KVCacheInterface::visitBlocks()` feeding NPU v8's **hardware 64-page K/V block-table gather** in `ATTN_FLASH_MQ` to eliminate fragmentation and enable multi-sequence / prefix sharing.
4. **Prefix KV Caching**: Retain shared system-prompt KV prefixes (35–40 tokens for Alpaca/ChatML) across interactive turns to cut multi-turn TTFT by >50%.
5. **Continuous Batching**: Schedule multiple concurrent requests across `NVEC = 8` lanes to amortize DDR3 weight reads across independent users.
6. **INT4 KV Cache & Ultra-Low-Bit Weights**: Halve long-context KV traffic with INT4 KV dequantization, and explore activation-aware `W4C4` (AWQ), mixed-precision (`W3`/`W4`), or ternary (`1.58-bit`) weight formats to push `110M` / `135M` decode well past 25–35 tok/s within the 1,600 MB/s DDR3-800 envelope.
