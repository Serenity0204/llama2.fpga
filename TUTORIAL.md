# Developer & Student Tutorial: Extending llama2.fpga

This tutorial walks you through extending the `llama2.fpga` bare-metal C++17 inference stack and RV32IM SoC on the Arty A7-100T FPGA. The instructions apply cleanly whether you are starting from a CPU-only baseline (`starter` branch) or building on top of an existing accelerator backend (`main` branch).

Every subsystem—compute kernels, attention, KV cache, sampling, and custom hardware—sits behind a minimal virtual interface with no dynamic exceptions, no RTTI, and no floating-point math required on the FPGA. You can swap one piece at a time, verify bit-exactness on your x86 host in seconds, simulate RTL with `iverilog`/`vvp`, and only run full Vivado synthesis once your design is verified.

## Table of Contents

- [Architecture & Extension Points](#architecture--extension-points)
- [Step 0 — Profile Before You Optimize (`PROFILE=1`)](#step-0--profile-before-you-optimize-profile1)
- [Tutorial 1 — Customizing the KV Cache (`KVCacheInterface`)](#tutorial-1--customizing-the-kv-cache-kvcacheinterface)
- [Tutorial 2 — Customizing Attention & Implementing FlashAttention (`AttentionInterface`)](#tutorial-2--customizing-attention--implementing-flashattention-attentioninterface)
- [Tutorial 3 — Adding a Hardware Accelerator (`NPU.v` + `ComputeBackendInterface`)](#tutorial-3--adding-a-hardware-accelerator-npuv--computebackendinterface)
- [Tutorial 4 — Customizing Sampling (`SamplerInterface`)](#tutorial-4--customizing-sampling-samplerinterface)
- [Tutorial 5 — Implementing Speculative Decoding & Continuous Batching](#tutorial-5--implementing-speculative-decoding--continuous-batching)
- [Verification & Debugging Workflow](#verification--debugging-workflow)

---

## Architecture & Extension Points

The firmware separates orchestration (`InferenceEngine`, `Transformer`) from pluggable execution components:

```text
+-------------------------------------------------------------------+
| InferenceEngine (Platform/sw/engine/InferenceEngine.hpp)          |
|   Prompt validation, KV-cache lifetime, prefill + decode loop     |
+-------------------------------+-----------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
| Transformer (Platform/sw/engine/Transformer.hpp)                  |
|   prefill() / forwardBatch()  -->  tiled GEMM (PREFILL_TILE=16)   |
|   decode()                    -->  single-token GEMV              |
+---------+--------------------+------------------+-----------------+
          |                    |                  |
          v                    v                  v
+-------------------+ +------------------+ +------------------------+
| ComputeBackend    | | Attention        | | KVCache                |
| Interface         | | Interface        | | Interface              |
|                   | |                  | |                        |
| Default:          | | Default:         | | Default:               |
|  CPUBackend       | |  StandardAttn    | |  ContiguousKVCache     |
+---------+---------+ +--------+---------+ +-----------+------------+
          |                    |                       |
          |          +---------+---------+             |
          |          | SamplerInterface  |             |
          |          | Default:          |             |
          |          |  GreedySampler    |             |
          |          +-------------------+             |
          v                                            v
+-------------------------------------------------------------------+
| HAL & Common Utilities (Platform/sw/hal/, Platform/sw/common/)    |
|   CustomInsn (CUSTOM-0 opcode 0x0B)                               |
|   CacheOps   (Zicbom clean / invalidate, 32-byte cache line)      |
|   AlignedBuffer<T> (32-byte aligned, zero-padded RAII heap buffer)|
+-------------------------------+-----------------------------------+
                                | CUSTOM-0 (NPU_start/done, funct3/7, rs1/2, NPU_out)
                                v
+-------------------------------------------------------------------+
| Platform/hw/srcs/NPU.v  (81.25 MHz single clock, active-low rst_n)|
|   128-bit AXI4 Master (M_AXI_*)  <-->  AXI Interconnect  <--> DDR3|
+-------------------------------------------------------------------+
```

> **Note:** On `starter`, only the CPU implementations (`CPUBackend`, `StandardAttention`, `ContiguousKVCache`, `GreedySampler`) are active. On hardware builds with an accelerator present, `LLMConsole.cpp` selects the active backend and attention implementation after running a startup self-test.

### Extension Map

| Goal | Interface / Module to Implement | Wiring Location | Verification Target |
|---|---|---|---|
| Paged / quantized / prefix KV cache | `KVCacheInterface` (`Platform/sw/kvcache/KVCacheInterface.hpp`) | `getRuntime()` in `Platform/sw/console/LLMConsole.cpp` | `make -C Platform host_check` |
| FlashAttention / tiled or NPU attention | `AttentionInterface` (`Platform/sw/engine/AttentionInterface.hpp`) | `getRuntime()` in `Platform/sw/console/LLMConsole.cpp` | `make -C Platform host_check` |
| Custom linear / vector accelerator | `NPU.v` + subclass of `CPUBackend` (`ComputeBackendInterface`) | `getRuntime()` in `Platform/sw/console/LLMConsole.cpp` & `Platform/hw/srcs/npu/<subpkg>/` | `host_check`, `npu_sim`, `npu_ooc.tcl` |
| Temperature / Top-K / Top-P sampling | `SamplerInterface` (`Platform/sw/engine/SamplerInterface.hpp`) | `getRuntime()` in `Platform/sw/console/LLMConsole.cpp` | `sw_build` + `run` / host test |
| Speculative decoding / continuous batching | `Transformer::forwardBatch()` + `KVCacheInterface::rollback()` + `SequenceState` | New engine class wired in `LLMConsole.cpp` | `sw_build` + `run PROFILE=1` |

---

## Step 0 — Profile Before You Optimize (`PROFILE=1`)

Before changing any software or RTL, measure where cycles are actually spent. Run the firmware on the board with `PROFILE=1`:

```bash
make -C Platform run LLAMA2=260K PROFILE=1
make -C Platform run LLAMA2=15M PROFILE=1
```

This passes `--profile` to `Platform/sw/upload.py` and prints two detailed tables after generation completes:

- **`Prefill Profile (GEMM)`**: Per-operator cycles for processing the prompt in tiles of `Transformer::PREFILL_TILE_TOKENS` (16).
- **`Decode Profile (GEMV)`**: Per-operator cycles for autoregressive single-token generation.

You will see breakdowns for `Embedding`, `RmsNorm`, `QkvProj`, `Rope`, `KvStore`, `AttnScores`, `AttnSoftmax`, `AttnValues`, `AttnRequant`, `OutProj`, `FfnGateUp`, `FfnSwiGlu`, `FfnDown`, `Classifier`, and `Argmax` (plus nested `Gemm` and `Gemv` counters, which are excluded from the phase total to avoid double counting). When an NPU backend is active, hardware counters (`npu_busy`, `npu_rd_beats`, `npu_rd_stalls`, `npu_wr_beats`) are also reported.

To understand which bottleneck to attack first:
- On **prefill**, arithmetic intensity is higher because weights are reused across up to 16 prompt tokens.
- On **decode**, single-token `GEMV` is dominated by reading weights from DDR3—making weight bandwidth, quantization (e.g., `WBITS=4`), or multi-token batching critical.

### Instrumenting Custom Code with `ScopedProfile`

Use the RAII helper `ScopedProfile` from `Platform/sw/profiling/ScopedProfile.hpp` to time any operator in the active phase (`ProfilePhase::Prefill` or `ProfilePhase::Decode`):

```cpp
#include "profiling/ScopedProfile.hpp"

void myCustomKernel(/* ... */)
{
    ScopedProfile profile(ProfileOp::AttnScores);
    // Work executed inside this scope is added to the active phase's cycle count.
}
```

`ScopedProfile` reads the 64-bit `mcycle`/`mcycleh` counter on construction and accumulates the delta into `Profiler::instance()` on destruction. If you want to track a brand-new category, add an enumerator before `Count` in `enum class ProfileOp` and update `Profiler::opName()` in `Platform/sw/profiling/Profiler.cpp`.

---

## Tutorial 1 — Customizing the KV Cache (`KVCacheInterface`)

The baseline `ContiguousKVCache` allocates flat `[numLayers][maxSeqLen][kvDim]` arrays upfront via `AlignedBuffer<int8_t>`. That is simple and fast for a single sequence, but it wastes memory on short prompts and cannot share prefixes across requests.

### The Interface Contract

Every KV cache implements `KVCacheInterface` (`Platform/sw/kvcache/KVCacheInterface.hpp`):

| Method | Purpose |
|---|---|
| `bool allocate(int seqId, int maxLen)` | Reserve storage/metadata for sequence `seqId` up to `maxLen` tokens. Return `false` on OOM. |
| `void free(int seqId)` | Release sequence `seqId` and return its backing blocks/slots to the pool. |
| `void append(int seqId, int layer, int pos, Span<const int8_t> k, Span<const int8_t> v)` | Store one token's key and value vectors (`kvDim` bytes each) at `pos`. |
| `void appendBatch(int seqId, int layer, int startPos, MatrixView<const int8_t> kBatch, MatrixView<const int8_t> vBatch)` | Store a tile of `rows` consecutive tokens starting at `startPos`. |
| `void visitBlocks(int seqId, int layer, int posCount, KVBlockVisitor visitor, void* userData) const` | Iterate over cached slices covering positions `[0, posCount)` by invoking `visitor(block, userData)`. |
| `void rollback(int seqId, int newLen)` | Truncate sequence `seqId` back to `newLen` tokens (used by speculative decoding). |
| `int getLength(int seqId) const` | Return the current number of stored tokens for `seqId`. |
| `int getKvDim() const` | Return `numKvHeads * headSize`. |
| `int getNumLayers() const` | Return the number of Transformer layers. |
| `int getMaxSeqLen() const` | Return the maximum supported sequence length. |

Each slice passed to `KVBlockVisitor` is a `KVBlock`:

```cpp
struct KVBlock
{
    MatrixView<const int8_t> keys;   // [blockLen, kvDim]
    MatrixView<const int8_t> values; // [blockLen, kvDim]
    int startPos;                    // Logical sequence position of row 0
};

using KVBlockVisitor = void (*)(const KVBlock& block, void* userData);
```

Because `AttentionInterface` consumes the cache exclusively through `visitBlocks()`, your attention code works identically with both contiguous and paged layouts.

### Skeleton: `PagedKVCache`

Create `Platform/sw/kvcache/PagedKVCache.hpp` and `.cpp`. Any `.cpp` file inside `Platform/sw/kvcache/` is automatically compiled by `Platform/sw/Makefile` (both `sw_build` and `host_check`).

```cpp
// Platform/sw/kvcache/PagedKVCache.hpp
#pragma once

#include <stdint.h>

#include "common/AlignedBuffer.hpp"
#include "kvcache/KVCacheInterface.hpp"

class PagedKVCache : public KVCacheInterface
{
public:
    static constexpr int BLOCK_TOKENS = 16;
    static constexpr int MAX_SEQS = 4;

    bool configure(int numLayers, int maxSeqLen, int kvDim, int totalBlocks)
    {
        this->numLayers = numLayers;
        this->maxSeqLen = maxSeqLen;
        this->kvDim = kvDim;
        this->totalBlocks = totalBlocks;
        this->maxBlocksPerSeq = (maxSeqLen + BLOCK_TOKENS - 1) / BLOCK_TOKENS;

        const size_t blockElems = static_cast<size_t>(BLOCK_TOKENS) * static_cast<size_t>(kvDim);
        const size_t poolElems = static_cast<size_t>(numLayers) * static_cast<size_t>(totalBlocks) * blockElems;

        if (!this->kPool.resize(poolElems) || !this->vPool.resize(poolElems)) return false;
        if (!this->freeStack.resize(static_cast<size_t>(totalBlocks))) return false;
        if (!this->blockTables.resize(static_cast<size_t>(MAX_SEQS) * static_cast<size_t>(this->maxBlocksPerSeq)))
            return false;

        this->freeTop = totalBlocks;
        for (int i = 0; i < totalBlocks; ++i)
        {
            this->freeStack[static_cast<size_t>(i)] = totalBlocks - 1 - i;
        }
        for (int s = 0; s < MAX_SEQS; ++s)
        {
            this->active[s] = false;
            this->seqLens[s] = 0;
        }
        return true;
    }

    bool allocate(int seqId, int maxLen) override
    {
        if (seqId < 0 || seqId >= MAX_SEQS || maxLen > this->maxSeqLen) return false;
        if (this->active[seqId]) this->free(seqId);
        this->active[seqId] = true;
        this->seqLens[seqId] = 0;
        for (int b = 0; b < this->maxBlocksPerSeq; ++b)
        {
            this->tableEntry(seqId, b) = -1;
        }
        return true;
    }

    void free(int seqId) override
    {
        if (seqId < 0 || seqId >= MAX_SEQS || !this->active[seqId]) return;
        for (int b = 0; b < this->maxBlocksPerSeq; ++b)
        {
            const int phys = this->tableEntry(seqId, b);
            if (phys >= 0)
            {
                this->freeStack[static_cast<size_t>(this->freeTop++)] = phys;
                this->tableEntry(seqId, b) = -1;
            }
        }
        this->active[seqId] = false;
        this->seqLens[seqId] = 0;
    }

    void append(int seqId, int layer, int pos, Span<const int8_t> k, Span<const int8_t> v) override
    {
        const int logicalBlock = pos / BLOCK_TOKENS;
        const int offset = pos % BLOCK_TOKENS;
        int phys = this->tableEntry(seqId, logicalBlock);
        if (phys < 0)
        {
            if (this->freeTop <= 0) return; // Handle OOM in production code
            phys = this->freeStack[static_cast<size_t>(--this->freeTop)];
            this->tableEntry(seqId, logicalBlock) = phys;
        }

        int8_t* kDst = this->blockPtr(this->kPool, layer, phys) + static_cast<size_t>(offset) * this->kvDim;
        int8_t* vDst = this->blockPtr(this->vPool, layer, phys) + static_cast<size_t>(offset) * this->kvDim;
        for (int i = 0; i < this->kvDim; ++i)
        {
            kDst[i] = k[static_cast<size_t>(i)];
            vDst[i] = v[static_cast<size_t>(i)];
        }
        if (pos + 1 > this->seqLens[seqId]) this->seqLens[seqId] = pos + 1;
    }

    void appendBatch(int seqId, int layer, int startPos, MatrixView<const int8_t> kBatch,
                     MatrixView<const int8_t> vBatch) override
    {
        const int rows = static_cast<int>(kBatch.rows());
        for (int r = 0; r < rows; ++r)
        {
            this->append(seqId, layer, startPos + r, kBatch.row(static_cast<size_t>(r)),
                         vBatch.row(static_cast<size_t>(r)));
        }
    }

    void visitBlocks(int seqId, int layer, int posCount, KVBlockVisitor visitor, void* userData) const override
    {
        int pos = 0;
        while (pos < posCount)
        {
            const int logicalBlock = pos / BLOCK_TOKENS;
            const int phys = this->tableEntry(seqId, logicalBlock);
            const int remain = posCount - pos;
            const int len = remain < BLOCK_TOKENS ? remain : BLOCK_TOKENS;

            KVBlock block;
            block.keys = MatrixView<const int8_t>(this->blockPtr(this->kPool, layer, phys),
                                                  static_cast<size_t>(len), static_cast<size_t>(this->kvDim));
            block.values = MatrixView<const int8_t>(this->blockPtr(this->vPool, layer, phys),
                                                    static_cast<size_t>(len), static_cast<size_t>(this->kvDim));
            block.startPos = pos;
            visitor(block, userData);
            pos += len;
        }
    }

    void rollback(int seqId, int newLen) override
    {
        if (seqId < 0 || seqId >= MAX_SEQS || !this->active[seqId]) return;
        if (newLen < 0) newLen = 0;
        if (newLen >= this->seqLens[seqId]) return;

        const int keepBlocks = (newLen + BLOCK_TOKENS - 1) / BLOCK_TOKENS;
        for (int b = keepBlocks; b < this->maxBlocksPerSeq; ++b)
        {
            const int phys = this->tableEntry(seqId, b);
            if (phys >= 0)
            {
                this->freeStack[static_cast<size_t>(this->freeTop++)] = phys;
                this->tableEntry(seqId, b) = -1;
            }
        }
        this->seqLens[seqId] = newLen;
    }

    int getLength(int seqId) const override { return (seqId >= 0 && seqId < MAX_SEQS) ? this->seqLens[seqId] : 0; }
    int getKvDim() const override { return this->kvDim; }
    int getNumLayers() const override { return this->numLayers; }
    int getMaxSeqLen() const override { return this->maxSeqLen; }

private:
    int& tableEntry(int seqId, int logicalBlock)
    {
        return this->blockTables[static_cast<size_t>(seqId) * this->maxBlocksPerSeq + logicalBlock];
    }
    int tableEntry(int seqId, int logicalBlock) const
    {
        return this->blockTables[static_cast<size_t>(seqId) * this->maxBlocksPerSeq + logicalBlock];
    }
    int8_t* blockPtr(AlignedBuffer<int8_t>& pool, int layer, int phys)
    {
        const size_t stride = static_cast<size_t>(BLOCK_TOKENS) * this->kvDim;
        return pool.data() + (static_cast<size_t>(layer) * this->totalBlocks + phys) * stride;
    }
    const int8_t* blockPtr(const AlignedBuffer<int8_t>& pool, int layer, int phys) const
    {
        const size_t stride = static_cast<size_t>(BLOCK_TOKENS) * this->kvDim;
        return pool.data() + (static_cast<size_t>(layer) * this->totalBlocks + phys) * stride;
    }

    AlignedBuffer<int8_t> kPool;
    AlignedBuffer<int8_t> vPool;
    AlignedBuffer<int> freeStack;
    AlignedBuffer<int> blockTables;
    int numLayers = 0;
    int maxSeqLen = 0;
    int kvDim = 0;
    int totalBlocks = 0;
    int maxBlocksPerSeq = 0;
    int freeTop = 0;
    int seqLens[MAX_SEQS] = {};
    bool active[MAX_SEQS] = {};
};
```

> **Tip:** `AlignedBuffer<int8_t>` guarantees 32-byte alignment and zero-padding, so if `BLOCK_TOKENS * kvDim` is a multiple of 32 bytes, every physical page starts on a cache-line boundary—ideal for DMA transfers later.

### Ideas for Extending `PagedKVCache`

- **Prefix Caching**: Add a reference count array `refCount[totalBlocks]` and a hash map from `(parentBlockId, tokenIds[0..BLOCK_TOKENS-1])` to physical block index. On a full block match, increment `refCount` and reuse the physical page without recomputing prefill for shared system prompts.
- **INT4 KV Cache Quantization**: Halve DDR3 footprint and memory bandwidth by packing two 4-bit elements per byte inside `kPool` / `vPool` with a per-token (or per-block) `int16_t` scale array. Pack inside `append()` / `appendBatch()` and unpack on the fly inside a custom `AttentionInterface` (or inside your NPU attention unit).

### Wiring & Verification

In `Platform/sw/console/LLMConsole.cpp`, replace `ContiguousKVCache kvCache;` inside `RuntimeContext` with `PagedKVCache kvCache;`, configure it in `getRuntime()` with your pool size, and pass `&ctx.kvCache` to both `ctx.transformer.load(...)` and `static InferenceEngine engine(...)`.

Verify bit-exactness against the FP32 reference on your host:

```bash
make -C Platform host_check LLAMA2=260K
```

---

## Tutorial 2 — Customizing Attention & Implementing FlashAttention (`AttentionInterface`)

The baseline `StandardAttention` allocates `scoreBuf` sized `[maxHeads * maxSeqLen]` in DDR3, performs a first `visitBlocks()` pass to compute all `Q · K^T` scores, runs softmax over the entire sequence, and performs a second `visitBlocks()` pass to accumulate `P · V`.

### The Interface Contract

Every attention kernel implements `AttentionInterface` (`Platform/sw/engine/AttentionInterface.hpp`):

```cpp
struct AttentionParams
{
    int numHeads;
    int numKvHeads;
    int headSize;
    Requant scoreRq;
    Requant attendRq;
    SoftmaxTable softmaxTable;
};

class AttentionInterface
{
public:
    virtual ~AttentionInterface() = default;

    virtual void prefill(MatrixView<const int8_t> qBatch, const KVCacheInterface& kvCache, int seqId, int layer,
                         int startPos, const AttentionParams& params, MatrixView<int8_t> outBatch) = 0;

    virtual void decode(Span<const int8_t> q, const KVCacheInterface& kvCache, int seqId, int layer, int pos,
                        const AttentionParams& params, Span<int8_t> out) = 0;
};
```

Note that `numHeads / numKvHeads` gives the **Grouped-Query Attention (GQA)** group size: head `h` reads KV head `h / (numHeads / numKvHeads)`. In `prefill()`, apply a causal mask so query row `t` (at position `startPos + t`) only attends to keys at positions `0 .. startPos + t`.

### Implementing Tiled Online Softmax (`FlashAttention`)

With FlashAttention-style **online softmax**, you only iterate over `kvCache.visitBlocks(...)` **once**. For each head, maintain three small on-chip / stack-local values instead of a full-sequence score buffer:

1. Running maximum score $m_i$ (initialized to `INT32_MIN`).
2. Running denominator $\ell_i$ (sum of rescaled `exp` weights, initialized to `0`).
3. Running output accumulator $O_i[0 \dots \text{headSize}-1]$ (initialized to `0`).

When a new KV block arrives at `visitor(block, userData)`:

1. Compute tile scores $s_j = Q \cdot K_j^T$ for all valid positions in the block (respecting the causal limit `block.startPos + j <= queryPos`).
2. Find the tile maximum $m_{\text{blk}} = \max_j s_j$ and update $m_{\text{new}} = \max(m_i, m_{\text{blk}})$.
3. Compute the rescaling factor $\alpha = \exp(m_i - m_{\text{new}})$ using the model's integer `SoftmaxTable` lookup.
4. Rescale the existing state: $\ell_i \leftarrow \alpha \cdot \ell_i$ and $O_i[d] \leftarrow \alpha \cdot O_i[d]$.
5. For each key/value in the tile, compute $p_j = \exp(s_j - m_{\text{new}})$ via the same integer LUT, then update:
   $$\ell_i \leftarrow \ell_i + p_j, \qquad O_i[d] \leftarrow O_i[d] + p_j \cdot V_j[d]$$
6. Set $m_i \leftarrow m_{\text{new}}$.

After all blocks are visited, normalize each element by dividing $O_i[d]$ by $\ell_i$ and requantize back to `int8_t` using `params.attendRq`.

```cpp
// Sketch inside a KVBlockVisitor callback for FlashAttention::decode()
struct FlashState
{
    Span<const int8_t> qHead;
    int kvHead;
    int headSize;
    int maxPos;
    int32_t m;
    int32_t l;
    int32_t* acc; // [headSize]
    const AttentionParams* params;
};
```

> **Numerical note:** Because integer lookup tables truncate differently when rescaled block-by-block versus over the whole row, compare your `FlashAttention` outputs against `StandardAttention` on `host_check` first. Keep `StandardAttention` in the tree as your golden reference!

### Offloading Attention to Hardware

Because `AttentionInterface` is decoupled from `ComputeBackendInterface`, you can offload tiled attention directly inside a new class (e.g., `MyNPUAttention : public AttentionInterface`) while keeping `StandardAttention` as the CPU fallback. Wire the new class inside `getRuntime()` in `Platform/sw/console/LLMConsole.cpp`.

---

## Tutorial 3 — Adding a Hardware Accelerator (`NPU.v` + `ComputeBackendInterface`)

### 1. Hardware Port Contract (`Platform/hw/srcs/NPU.v`)

The CPU and SoC RTL under `Platform/hw/srcs/sources_1/imports/` are **complete**—you do **not** need to modify the CPU pipeline, caches, or AXI interconnect to build or extend an accelerator.

Your accelerator lives in `Platform/hw/srcs/NPU.v` (preserving the exact top-level port list) and any helper modules you place under `Platform/hw/srcs/npu/<subpkg>/`. Both `Platform/hw/build_SoC.tcl` and `Platform/hw/npu_ooc.tcl` automatically pick up all Verilog files matching:

```tcl
Platform/hw/srcs/NPU.v
Platform/hw/srcs/npu/*/*.v
Platform/hw/srcs/npu/*/*/*.v
```

Key port groups of `NPU`:

| Signal Group | Width / Direction | Description |
|---|---|---|
| `clk` | `1` in | Single SoC clock domain: **81.25 MHz** (12.308 ns period, directly from MIG `ui_clk`). |
| `rst_n` | `1` in | Active-low synchronous reset. |
| `NPU_start` | `1` in | Pulsed high by the CPU when executing a `CUSTOM-0` instruction. |
| `NPU_done` | `1` out | Assert high when `NPU_out` is valid to resume the CPU. |
| `funct3_i` | `4` in | `CUSTOM-0` `funct3` field (bits `[2:0]` select unit/opcode). |
| `funct7_i` | `32` in | `CUSTOM-0` `funct7` field (lower 7 bits encode sub-op / immediate). |
| `rs1_i`, `rs2_i` | `32` in | Two 32-bit source register operands from the CPU. |
| `NPU_out` | `32` out | 32-bit result written back to destination register `rd`. |
| `M_AXI_*` | 128-bit AXI4 master | Direct read/write access to shared DDR3 (`AW*`, `W*`, `B*`, `AR*`, `R*`). |

Because the CPU stalls cleanly waiting for `NPU_done`, simple scalar instructions can complete in 1–2 cycles while DMA-backed matrix commands hold the bus until the job finishes (or return immediately and expose a polling status command).

### 2. Software Incremental Integration (Subclassing `CPUBackend`)

Do not rewrite all 16 methods of `ComputeBackendInterface` at once. Instead, subclass `CPUBackend` and override **one operator at a time**—every unimplemented method automatically falls back to the known-good CPU integer reference:

```cpp
// Platform/sw/backend/my_npu/MyBackend.hpp
#pragma once

#include "backend/cpu/CPUBackend.hpp"

class MyBackend : public CPUBackend
{
public:
    const char* name() const override { return "my-npu"; }

    // Override just one operator to start:
    void gemvOut8(const QuantMatrix& w, Span<const int8_t> x, Span<int8_t> out) override;
};
```

Once `gemvOut8` passes `host_check` and runs correctly on the board, move on to `gemvOut16`, `gemvResidual`, `gemvOut32`, `gemmOut8`, `rmsNorm`, etc.

### 3. Issuing `CUSTOM-0` Instructions

Use `CustomInsn::exec<Funct3, Funct7>(rs1, rs2)` from `Platform/sw/hal/CustomInsn.hpp`. It emits the RV32 `CUSTOM-0` (opcode `0x0B`) instruction on RISC-V builds and calls `softwareCustomInsn()` on x86 hosts or when built with `USE_SOFTWARE_CFU=1`:

```cpp
#include "hal/CustomInsn.hpp"

constexpr uint32_t FUNCT3_MY_UNIT = 4u;
constexpr uint32_t FUNCT7_SET_ADDR = 0u;
constexpr uint32_t FUNCT7_RUN_DOT  = 1u;

uint32_t runCustomDot(uint32_t wAddr, uint32_t xAddr, uint32_t len)
{
    CustomInsn::exec<FUNCT3_MY_UNIT, FUNCT7_SET_ADDR>(wAddr, xAddr);
    return CustomInsn::exec<FUNCT3_MY_UNIT, FUNCT7_RUN_DOT>(len, 0u);
}
```

### 4. DMA Cache Coherency (`AlignedBuffer` + `CacheOps`)

The CPU has a **write-back D-cache** with 32-byte cache lines (`CACHE_LINE_BYTES = 32u`). The NPU's 128-bit `M_AXI` master accesses **DDR3 directly** and does not snoop the CPU D-cache. Always follow this discipline around every DMA transfer:

1. **Allocate DMA buffers with `AlignedBuffer<T>`** (`Platform/sw/common/AlignedBuffer.hpp`). It guarantees 32-byte start alignment and zero-pads the allocation to a multiple of 32 bytes so cache maintenance never corrupts neighboring heap objects.
2. **Clean before NPU reads**: If the CPU recently wrote to a buffer (e.g., activations `x`), flush dirty cache lines to DDR3 before triggering the NPU.
3. **Invalidate before CPU reads**: After the NPU writes output data to DDR3 (e.g., `out`), invalidate the CPU's cached copy before reading it.

```cpp
#include "common/AlignedBuffer.hpp"
#include "hal/CacheOps.hpp"

void dispatchDmaJob(const AlignedBuffer<int8_t>& x, AlignedBuffer<int8_t>& out, size_t outBytes)
{
    // 1. Ensure CPU writes to `x` are visible in DDR3 before NPU reads them.
    CacheOps::cleanRange(x.data(), x.byteSize());

    // 2. Launch NPU DMA job and wait for completion.
    CustomInsn::exec<4u, 1u>(reinterpret_cast<uint32_t>(x.data()),
                             reinterpret_cast<uint32_t>(out.data()));

    // 3. Discard stale CPU cache lines before reading NPU results from DDR3.
    CacheOps::invalidateRange(out.data(), outBytes);
}
```

`CacheOps` emits `Zicbom` cache-block maintenance instructions on RV32 and compiles to safe no-ops on x86 hosts.

### 5. Host Behavioral Modeling (`softwareCustomInsn`)

On host builds (`make -C Platform host_check`), `CustomInsn::exec()` calls:

```cpp
uint32_t softwareCustomInsn(uint32_t funct3, uint32_t funct7, uint32_t rs1, uint32_t rs2);
```

A default no-op stub exists in `Platform/sw/tests/PlatformTest.cpp` (for firmware built with `USE_SOFTWARE_CFU=1`). For host verification, the `host_check` build links `Platform/sw/host/HostCustomInsn.cpp` (on `starter`) or `Platform/sw/host/FakeNPU.cpp` (on `main`) instead. Implement your custom instruction's behavioral model there so you can validate your C++ backend and driver logic on x86 before running Vivado synthesis.

---

## Tutorial 4 — Customizing Sampling (`SamplerInterface`)

The default `GreedySampler` (`Platform/sw/engine/GreedySampler.hpp`) simply selects `argmax(logits)`. To add stochastic sampling (Temperature, Top-K, or Top-P), implement `SamplerInterface` (`Platform/sw/engine/SamplerInterface.hpp`):

```cpp
class SamplerInterface
{
public:
    virtual ~SamplerInterface() = default;
    virtual int sample(Span<const int32_t> logits) = 0;
    virtual bool isGreedy() const { return false; }
};
```

Because the bare-metal RV32IM target avoids floating-point math for performance, use a lightweight **32-bit LFSR PRNG** and integer arithmetic:

```cpp
// Platform/sw/engine/TopKSampler.hpp
#pragma once

#include <stdint.h>

#include "engine/SamplerInterface.hpp"

class TopKSampler : public SamplerInterface
{
public:
    explicit TopKSampler(int k = 8, uint32_t seed = 0x12345678u) : topK(k), rng(seed ? seed : 1u) {}

    int sample(Span<const int32_t> logits) override
    {
        constexpr int MAX_K = 32;
        const int k = (this->topK > 0 && this->topK <= MAX_K) ? this->topK : 1;
        int bestIdx[MAX_K];
        int32_t bestVal[MAX_K];
        int count = 0;

        // 1. Collect top-k (tokenId, logit) pairs in descending order.
        for (size_t i = 0; i < logits.size(); ++i)
        {
            const int32_t v = logits[i];
            if (count == k && v <= bestVal[k - 1]) continue;
            int pos = count < k ? count++ : k - 1;
            while (pos > 0 && v > bestVal[pos - 1])
            {
                bestVal[pos] = bestVal[pos - 1];
                bestIdx[pos] = bestIdx[pos - 1];
                --pos;
            }
            bestVal[pos] = v;
            bestIdx[pos] = static_cast<int>(i);
        }

        // 2. Shift logits relative to max and weight via a simple integer exp/shift.
        //    (For full Top-P / Temperature, pass the model's SoftmaxTable into the constructor.)
        const int32_t maxV = bestVal[0];
        uint32_t cumWeight[MAX_K];
        uint32_t total = 0;
        for (int i = 0; i < count; ++i)
        {
            const int32_t diff = maxV - bestVal[i];
            const uint32_t w = (diff >= 16) ? 1u : (1u << (16 - diff));
            total += w;
            cumWeight[i] = total;
        }

        // 3. Draw from a 32-bit xorshift LFSR and pick the bucket.
        const uint32_t r = this->nextRand() % total;
        for (int i = 0; i < count; ++i)
        {
            if (r < cumWeight[i]) return bestIdx[i];
        }
        return bestIdx[0];
    }

private:
    uint32_t nextRand()
    {
        uint32_t x = this->rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        this->rng = x;
        return x;
    }

    int topK;
    uint32_t rng;
};
```

Wire `TopKSampler` in `RuntimeContext` inside `Platform/sw/console/LLMConsole.cpp` in place of `GreedySampler`.

---

## Tutorial 5 — Implementing Speculative Decoding & Continuous Batching

`Transformer` and `KVCacheInterface` already provide the two primitives required for **speculative decoding**:

1. `Transformer::forwardBatch(Span<const int> tokens, SequenceState& seq, MatrixView<int32_t> logitsOut)` runs tiled GEMM over a batch of tokens (e.g., $K$ draft tokens plus the last accepted token = $K + 1$ tokens) and writes logits for **every** row into `logitsOut`.
2. `KVCacheInterface::rollback(int seqId, int newLen)` discards rejected KV entries in $O(1)$ time for contiguous caches (or frees trailing blocks for paged caches).

### Speculative Decoding Loop Sketch

```cpp
// Given draftModel, targetModel, draftSeq, targetSeq, and draftKV/targetKV:
// 1. Draft K candidate tokens autoregressively with the small model.
int draftTokens[K + 1];
draftTokens[0] = lastAcceptedToken;
for (int i = 0; i < K; ++i)
{
    draftTokens[i + 1] = draftModel.decodeNextToken(draftTokens[i], draftSeq, sampler);
}

// 2. Verify all K+1 tokens in one batch forward pass on the target model.
const int savedPos = targetSeq.currentPos;
targetModel.forwardBatch(Span<const int>(draftTokens, K + 1), targetSeq,
                         verifyLogits.asMatrix(K + 1, vocabSize));

// 3. Accept the longest matching prefix (greedy check shown here).
int accepted = 0;
for (int i = 0; i < K; ++i)
{
    const int targetChoice = backend->argmax(verifyLogits.row(i));
    if (targetChoice == draftTokens[i + 1])
    {
        emitToken(draftTokens[i + 1]);
        ++accepted;
    }
    else
    {
        emitToken(targetChoice); // Bonus correction token
        lastAcceptedToken = targetChoice;
        break;
    }
}

// 4. Roll back KV caches and SequenceState cursors on rejection.
const int targetNewLen = savedPos + accepted + 1;
targetKV.rollback(targetSeq.seqId, targetNewLen);
targetSeq.currentPos = targetNewLen;
```

### Dual-Model DDR3 Layout & Tokenizer Requirement

Models live in the **188 MiB** region `0x6400_0000`–`0x6FBF_FFFF` (`MODEL_REGION_BASE` to `MODEL_REGION_END`). To host both a draft model and a target model simultaneously:
- Pack or load them back-to-back (aligned to 32 bytes) inside the 188 MiB window. For example, `stories15M` (~25 MiB at `int8`, ~18 MiB at `int4`) + `stories42M` (~57 MiB at `int8`, ~39 MiB at `int4`) or `stories110M` (~131 MiB at `int8`, ~94 MiB at `int4`) both fit comfortably (`15M + 110M` = 156 MiB at `int8` or 112 MiB at `int4`, well under 188 MiB).
- **Shared tokenizer requirement**: Draft and target models **must** share the exact same vocabulary and tokenizer. `stories15M`, `stories42M`, and `stories110M` all share the 32,000-token `tokenizer.model`, whereas `stories260K` uses `tok512.model` and **cannot** be paired with the 32K models.

> **Why hardware weight reuse matters:** On a CPU-only backend or a pure single-vector GEMV accelerator, `forwardBatch()` over $M = K+1$ tokens reads the target weights multiple times and will not beat standard decoding. Real wall-clock speedup requires hardware **weight reuse** across the batch dimension (e.g., multi-vector broadcast or a systolic array reading each weight tile once from DDR3 and multiplying against all $K+1$ activation vectors).

### Continuous Batching

Using `SequenceState` (`Platform/sw/engine/SequenceState.hpp`) together with a multi-sequence `PagedKVCache`, you can also implement **continuous batching**: track a pool of active `SequenceState` structs, pack one active decode token from each sequence into a single call to `Transformer::forwardBatch()` (with per-sequence attention lookup by `seqId`), and immediately evict finished sequences via `kvCache.free(seq.seqId)` to admit new prompts.

---

## Verification & Debugging Workflow

Use this progression from fastest (seconds) to full FPGA bitstream so bugs are caught early:

```bash
# 1. Cross-compile RV32IM bare-metal firmware (fast sanity check)
make -C Platform sw_build

# 2. Host bit-exactness check: CPU vs NPU/software model & FP32 reference
make -C Platform host_check LLAMA2=260K

# 3. Host UART protocol unit tests (no FPGA required)
(cd Platform/sw && python3 -m unittest test_llama2_host)

# 4. NPU RTL simulation (iverilog + vvp)
make -C Platform/sw npu_stub_sim               # Starter branch (NPU.v stub testbench)
make -C Platform/sw npu_sim                    # Main branch (full NPU vector testbench)
make -C Platform/sw npu_sim STALL=35 SEED=42   # Test with AXI backpressure (main branch)

# 5. Standalone CPU + D-cache reset + NPU smoke testbench (iverilog)
iverilog -g2012 -I Platform/hw/srcs/sources_1 -s cpu_smoke_tb -o /tmp/cpu_smoke.vvp \
    $(ls Platform/hw/srcs/sources_1/imports/*.v Platform/hw/srcs/sources_1/imports/*.sv | grep -v '/SoC\.v$') \
    Platform/hw/srcs/NPU.v $(find Platform/hw/srcs/npu -name '*.v' 2>/dev/null) \
    Platform/hw/sim/cpu_smoke_tb.v && vvp /tmp/cpu_smoke.vvp

# 6. Fast Vivado out-of-context NPU timing check at 81.25 MHz (12.308 ns period)
vivado -mode batch -source Platform/hw/npu_ooc.tcl

# 7. Full SoC synthesis, bitstream generation & board programming
make -C Platform prog

# 8. Upload & run on Arty A7-100T with detailed profiling
make -C Platform run LLAMA2=15M PROFILE=1
```

If `make -C Platform run` reports `No bootloader yet`, run `make -C Platform prog` once or press the **CPU Reset** button on the Arty A7-100T board before retrying.
