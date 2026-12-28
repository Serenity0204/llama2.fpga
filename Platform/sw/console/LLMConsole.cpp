#include "console/LLMConsole.hpp"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backend/cpu/CPUBackend.hpp"
#include "backend/npu/NPUBackend.hpp"
#include "backend/npu/NPUSelfTest.hpp"
#include "common/PlatformConfig.hpp"
#include "common/Span.hpp"
#include "common/Types.hpp"
#include "engine/GreedySampler.hpp"
#include "engine/InferenceEngine.hpp"
#include "engine/NPUAttention.hpp"
#include "engine/StandardAttention.hpp"
#include "engine/Transformer.hpp"
#include "hal/CycleCounter.hpp"
#include "hal/NPUDriver.hpp"
#include "hal/UART.hpp"
#include "kvcache/ContiguousKVCache.hpp"
#include "model/ModelLoader.hpp"
#include "profiling/Profiler.hpp"

extern "C" const uint8_t _model_region_start[];
extern "C" const uint8_t _model_region_end[];

namespace
{

constexpr char FRAME_PREFIX[] = "@LLM1 ";
constexpr int MAX_PROMPT_TOKENS = 512;
constexpr int MAX_REQUEST_BYTES = 32 + 11 * MAX_PROMPT_TOKENS;

struct RuntimeContext
{
    CPUBackend cpuBackend;
    NPUBackend npuBackend;
    ContiguousKVCache kvCache;
    StandardAttention stdAttention;
    NPUAttention npuAttention;
    GreedySampler sampler;
    Transformer transformer;
    InferenceEngine* engine = nullptr;
    bool usingNpu = false;
    bool initialized = false;
};

struct GenerationRecord
{
    uint64_t startCycles = 0;
    uint64_t firstTokenCycles = 0;
    uint64_t lastTokenCycles = 0;
    int count = 0;
    int tokens[MAX_NEW_TOKENS] = {};
};

RuntimeContext& getRuntime()
{
    static RuntimeContext ctx;
    if (!ctx.initialized)
    {
        const uintptr_t regionStart = reinterpret_cast<uintptr_t>(_model_region_start);
        const uintptr_t regionEnd = reinterpret_cast<uintptr_t>(_model_region_end);
        const size_t capacity = regionEnd - regionStart;

        ModelImage image;
        if (!ModelLoader::openImage(Span<const uint8_t>(_model_region_start, capacity), image))
        {
            return ctx;
        }

        ctx.usingNpu = NPUDriver::isPresent() && NPUSelfTest::run();
        ComputeBackendInterface* activeBackend = ctx.usingNpu ? static_cast<ComputeBackendInterface*>(&ctx.npuBackend)
                                                              : static_cast<ComputeBackendInterface*>(&ctx.cpuBackend);
        AttentionInterface* activeAttention = ctx.usingNpu ? static_cast<AttentionInterface*>(&ctx.npuAttention)
                                                           : static_cast<AttentionInterface*>(&ctx.stdAttention);

        ctx.transformer.load(image.payload, activeBackend, activeAttention, &ctx.kvCache);
        const ModelConfig& cfg = ctx.transformer.getConfig();
        const bool attnOk = ctx.usingNpu ? ctx.npuAttention.configure(cfg.numHeads, cfg.seqLen, cfg.dim)
                                         : ctx.stdAttention.configure(cfg.numHeads, cfg.seqLen, cfg.dim);
        if (!ctx.kvCache.configure(cfg.numLayers, cfg.seqLen, cfg.kvDim()) || !attnOk)
        {
            printf("@LLM1 ERR failed to allocate KV cache or attention workspace\n");
            fflush(stdout);
            return ctx;
        }

        static InferenceEngine engine(&ctx.transformer, &ctx.kvCache, &ctx.sampler);
        ctx.engine = &engine;
        ctx.initialized = true;
    }
    return ctx;
}

bool readRequestLine(char* line, size_t capacity)
{
    size_t used = 0;
    bool valid = true;
    for (;;)
    {
        const unsigned char c = static_cast<unsigned char>(UART::getChar());
        if (c == '\n') break;
        if (used == capacity - 1u || (c < ' ' && c != '\r') || c > '~')
        {
            valid = false;
        }
        else
        {
            line[used++] = static_cast<char>(c);
        }
    }
    if (used > 0 && line[used - 1u] == '\r') --used;
    line[used] = '\0';
    return valid;
}

bool readNumber(const char** cursor, int limit, int& number)
{
    const char* start = *cursor;
    if (*start++ != ' ' || *start < '0' || *start > '9') return false;
    char* end = nullptr;
    const long value = strtol(start, &end, 10);
    if (value > limit) return false;
    number = static_cast<int>(value);
    *cursor = end;
    return true;
}

int parsePrompt(const char* line, int vocabSize, int context, int bosTokenId, Span<int> tokensOut)
{
    constexpr char COMMAND[] = "@LLM1 G";
    constexpr size_t COMMAND_LEN = sizeof(COMMAND) - 1u;
    if (strncmp(line, COMMAND, COMMAND_LEN) != 0) return 0;

    const char* cursor = line + COMMAND_LEN;
    int count = 0;
    if (!readNumber(&cursor, context, count) || count <= 0) return 0;
    if (static_cast<size_t>(count) > tokensOut.size()) return 0;

    for (int i = 0; i < count; ++i)
    {
        if (!readNumber(&cursor, vocabSize - 1, tokensOut[static_cast<size_t>(i)])) return 0;
    }

    if (*cursor != '\0' || (bosTokenId >= 0 && tokensOut[0] != bosTokenId)) return 0;
    return count;
}

void recordToken(int token, void* userData)
{
    GenerationRecord* rec = static_cast<GenerationRecord*>(userData);
    rec->lastTokenCycles = CycleCounter::read64();
    if (rec->count == 0) rec->firstTokenCycles = rec->lastTokenCycles;
    if (rec->count < MAX_NEW_TOKENS)
    {
        rec->tokens[rec->count++] = token;
    }
}

void reportPhaseProfile(ProfilePhase phase)
{
    const Profiler& profiler = Profiler::instance();
    const char* pName = Profiler::phaseName(phase);
    printf("%sP %s_tokens %u\n", FRAME_PREFIX, pName, static_cast<unsigned>(profiler.tokens(phase)));

    const size_t opCount = static_cast<size_t>(ProfileOp::Count);
    for (size_t i = 0; i < opCount; ++i)
    {
        const ProfileOp op = static_cast<ProfileOp>(i);
        const uint64_t cycles = profiler.opCycles(phase, op);
        printf("%sP %s.%s %llu\n", FRAME_PREFIX, pName, Profiler::opName(op), static_cast<unsigned long long>(cycles));
    }
}

void reportProfile(const ComputeBackendInterface* backend, bool usingNpu)
{
    printf("%sP backend %s\n", FRAME_PREFIX, backend != nullptr ? backend->name() : "unknown");
    reportPhaseProfile(ProfilePhase::Prefill);
    reportPhaseProfile(ProfilePhase::Decode);
    if (usingNpu)
    {
        printf("%sP npu_busy %u\n", FRAME_PREFIX,
               static_cast<unsigned>(NPUDriver::readCounter(NPUCounter::BusyCycles)));
        printf("%sP npu_rd_beats %u\n", FRAME_PREFIX,
               static_cast<unsigned>(NPUDriver::readCounter(NPUCounter::ReadBeats)));
        printf("%sP npu_rd_stalls %u\n", FRAME_PREFIX,
               static_cast<unsigned>(NPUDriver::readCounter(NPUCounter::ReadStalls)));
        printf("%sP npu_wr_beats %u\n", FRAME_PREFIX,
               static_cast<unsigned>(NPUDriver::readCounter(NPUCounter::WriteBeats)));
    }
}

void reportError(const char* reason)
{
    printf("%sERR %s\n", FRAME_PREFIX, reason);
    fflush(stdout);
}

void serve(char mode)
{
    RuntimeContext& runtime = getRuntime();
    if (!runtime.initialized || runtime.engine == nullptr) return;

    const ModelConfig& cfg = runtime.transformer.getConfig();
    const int vocabSize = cfg.vocabSize;
    int context = cfg.seqLen;
    if (context > MAX_PROMPT_TOKENS) context = MAX_PROMPT_TOKENS;

    printf("%sREADY %c %d %d %u %d %d\n", FRAME_PREFIX, mode, vocabSize, context,
           static_cast<unsigned>(PLATFORM_CLOCK_HZ), cfg.bosTokenId, cfg.eosTokenId);
    fflush(stdout);

    for (;;)
    {
        static char line[MAX_REQUEST_BYTES];
        if (!readRequestLine(line, sizeof(line)))
        {
            reportError("invalid request line");
            continue;
        }
        if (line[0] == '\0') continue;
        if (strcmp(line, "@LLM1 X") == 0) return;

        static int tokens[MAX_PROMPT_TOKENS];
        const int count = parsePrompt(line, vocabSize, context, cfg.bosTokenId, Span<int>(tokens));
        if (count <= 0)
        {
            reportError("invalid token request");
            continue;
        }

        static GenerationRecord record;
        record.count = 0;
        Profiler::instance().reset();
        if (runtime.usingNpu)
        {
            NPUDriver::clearCounters();
        }
        record.startCycles = record.firstTokenCycles = record.lastTokenCycles = CycleCounter::read64();

        const int generated = runtime.engine->generate(Span<const int>(tokens, static_cast<size_t>(count)),
                                                       MAX_NEW_TOKENS, &recordToken, &record);
        if (generated < 0)
        {
            reportError("invalid prompt");
            continue;
        }

        for (int i = 0; i < record.count; ++i)
        {
            printf("%sT %d\n", FRAME_PREFIX, record.tokens[i]);
        }

        reportProfile(runtime.transformer.getBackend(), runtime.usingNpu);

        const uint64_t ttft = generated > 0 ? (record.firstTokenCycles - record.startCycles) : 0u;
        const uint64_t decode = record.lastTokenCycles - record.firstTokenCycles;
        printf("%sDONE %d %llu %llu\n", FRAME_PREFIX, generated, static_cast<unsigned long long>(ttft),
               static_cast<unsigned long long>(decode));
        fflush(stdout);

        if (mode == 't') return;
    }
}

} // namespace

void LLMConsole::runFixed()
{
    serve('t');
}

void LLMConsole::runInteractive()
{
    serve('i');
}
