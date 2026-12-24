#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <vector>

#include "backend/cpu/CPUBackend.hpp"
#include "backend/npu/NPUBackend.hpp"
#include "backend/npu/NPUSelfTest.hpp"
#include "common/AlignedBuffer.hpp"
#include "common/MatrixView.hpp"
#include "common/Span.hpp"
#include "common/Types.hpp"
#include "engine/GreedySampler.hpp"
#include "engine/InferenceEngine.hpp"
#include "engine/NPUAttention.hpp"
#include "engine/SequenceState.hpp"
#include "engine/StandardAttention.hpp"
#include "engine/Transformer.hpp"
#include "hal/NPUDriver.hpp"
#include "kvcache/ContiguousKVCache.hpp"
#include "model/ModelLoader.hpp"
#include "profiling/Profiler.hpp"

extern bool gFakeNpuEnabled;

namespace
{

    std::vector<uint32_t> readBinaryFile(const char* path, size_t& fileSize)
    {
        FILE* file = fopen(path, "rb");
        if (file == nullptr)
        {
            fprintf(stderr, "cannot open %s\n", path);
            exit(1);
        }

        fseek(file, 0, SEEK_END);
        fileSize = static_cast<size_t>(ftell(file));
        fseek(file, 0, SEEK_SET);

        std::vector<uint32_t> data((fileSize + 3u) / 4u);
        if (fread(data.data(), 1u, fileSize, file) != fileSize)
        {
            fprintf(stderr, "failed reading %s\n", path);
            fclose(file);
            exit(1);
        }
        fclose(file);
        return data;
    }

    void emitToken(int token, void*)
    {
        printf(" %d", token);
    }

    uint32_t hashLogitsRow(uint32_t hash, Span<const int32_t> logits)
    {
        for (size_t i = 0; i < logits.size(); ++i)
        {
            hash = (hash ^ static_cast<uint32_t>(logits[i])) * 16777619u;
        }
        return hash;
    }

    int argmaxRow(Span<const int32_t> logits)
    {
        int best = 0;
        for (size_t i = 1; i < logits.size(); ++i)
        {
            if (logits[i] > logits[static_cast<size_t>(best)])
            {
                best = static_cast<int>(i);
            }
        }
        return best;
    }

} // namespace

int main(int argc, char** argv)
{
    const bool useNpu = (argc == 4 && strcmp(argv[1], "npu") == 0);
    const bool useCpu = (argc == 4 && strcmp(argv[1], "cpu") == 0);
    if (!useNpu && !useCpu)
    {
        fprintf(stderr, "usage: %s cpu|npu MODEL REF\n", argv[0]);
        return 2;
    }

    gFakeNpuEnabled = useNpu;
    if (useNpu && (!NPUDriver::isPresent() || !NPUSelfTest::run()))
    {
        fprintf(stderr, "FAIL: NPU self-test failed on FakeNPU\n");
        return 1;
    }

    size_t fileSize = 0;
    std::vector<uint32_t> blob = readBinaryFile(argv[2], fileSize);
    ModelImage image;
    if (!ModelLoader::openImage(Span<const uint8_t>(reinterpret_cast<const uint8_t*>(blob.data()), fileSize), image))
    {
        return 1;
    }

    CPUBackend cpuBackend;
    NPUBackend npuBackend;
    ContiguousKVCache kvCache;
    StandardAttention stdAttention;
    NPUAttention npuAttention;
    GreedySampler sampler;
    Transformer transformer;

    ComputeBackendInterface* backend =
        useNpu ? static_cast<ComputeBackendInterface*>(&npuBackend) : static_cast<ComputeBackendInterface*>(&cpuBackend);
    AttentionInterface* attention =
        useNpu ? static_cast<AttentionInterface*>(&npuAttention) : static_cast<AttentionInterface*>(&stdAttention);

    transformer.load(image.payload, backend, attention, &kvCache);
    const ModelConfig& cfg = transformer.getConfig();
    const bool attnOk = useNpu ? npuAttention.configure(cfg.numHeads, cfg.seqLen, cfg.dim)
                               : stdAttention.configure(cfg.numHeads, cfg.seqLen, cfg.dim);
    if (!kvCache.configure(cfg.numLayers, cfg.seqLen, cfg.kvDim()) || !attnOk)
    {
        fprintf(stderr, "failed to configure KV cache or attention\n");
        return 1;
    }

    InferenceEngine engine(&transformer, &kvCache, &sampler);
    printf("backend %s\n", backend->name());

    FILE* ref = fopen(argv[3], "r");
    if (ref == nullptr)
    {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }

    const size_t vocab = static_cast<size_t>(cfg.vocabSize);
    AlignedBuffer<int32_t> decodeLogits(vocab);
    int promptLen = 0;

    while (fscanf(ref, "%d", &promptLen) == 1)
    {
        std::vector<int> tokens;
        int token = 0;
        while (fscanf(ref, "%d", &token) == 1)
        {
            tokens.push_back(token);
            const int ch = fgetc(ref);
            if (ch == '\n' || ch == EOF) break;
        }

        if (tokens.size() < 2u)
        {
            fprintf(stderr, "reference line too short\n");
            fclose(ref);
            return 1;
        }

        const size_t evalCount = tokens.size() - 1u;

        // 1. Step-by-step decode() (GEMV) teacher forcing.
        uint32_t decodeHash = 2166136261u;
        int matched = 0;
        int total = 0;

        if (!kvCache.allocate(0, cfg.seqLen)) return 1;
        SequenceState decodeSeq;
        decodeSeq.reset(0, cfg.seqLen);
        Span<int32_t> logitsSpan = decodeLogits.asSpan();

        for (size_t pos = 0; pos < evalCount; ++pos)
        {
            transformer.decode(tokens[pos], decodeSeq, logitsSpan);
            decodeHash = hashLogitsRow(decodeHash, logitsSpan);
            const int best = argmaxRow(logitsSpan);
            if (static_cast<int>(pos + 1u) >= promptLen)
            {
                ++total;
                matched += (best == tokens[pos + 1u]) ? 1 : 0;
            }
        }
        kvCache.free(0);

        // 2. Batch forwardBatch() (GEMM) teacher forcing — must be bit-identical.
        AlignedBuffer<int32_t> batchLogits(evalCount * vocab);
        MatrixView<int32_t> batchView = batchLogits.asMatrix(evalCount, vocab);
        uint32_t batchHash = 2166136261u;

        if (!kvCache.allocate(0, cfg.seqLen)) return 1;
        SequenceState batchSeq;
        batchSeq.reset(0, cfg.seqLen);
        transformer.forwardBatch(Span<const int>(tokens.data(), evalCount), batchSeq, batchView);
        kvCache.free(0);

        for (size_t pos = 0; pos < evalCount; ++pos)
        {
            batchHash = hashLogitsRow(batchHash, batchView[pos]);
        }

        if (batchHash != decodeHash)
        {
            fprintf(stderr, "FAIL: forwardBatch (GEMM) hash %08x != decode (GEMV) hash %08x\n", batchHash, decodeHash);
            fclose(ref);
            return 1;
        }

        printf("teacher %d %d %08x\n", matched, total, decodeHash);
        printf("generate");
        Profiler::instance().reset();
        const int generated = engine.generate(Span<const int>(tokens.data(), static_cast<size_t>(promptLen)),
                                              MAX_NEW_TOKENS, &emitToken, nullptr);
        printf("\n");

        fprintf(stderr, "prompt %d generated %d prefill_tok %u decode_tok %u hash %08x (GEMM==GEMV)\n", promptLen,
                generated, static_cast<unsigned>(Profiler::instance().tokens(ProfilePhase::Prefill)),
                static_cast<unsigned>(Profiler::instance().tokens(ProfilePhase::Decode)), decodeHash);
    }

    fclose(ref);
    return 0;
}
