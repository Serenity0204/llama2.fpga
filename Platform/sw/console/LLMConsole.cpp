#include "console/LLMConsole.hpp"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "backend/npu/NPUSelfTest.hpp"
#include "common/PlatformConfig.hpp"
#include "common/Span.hpp"
#include "common/Types.hpp"
#include "engine/InferenceEngine.hpp"
#include "hal/CycleCounter.hpp"
#include "hal/NPUDriver.hpp"
#include "hal/UART.hpp"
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
    ModelConfig config;
    ModelWeights weights;
    InferenceEngine engine;
    bool initialized = false;
};

struct GenerationRecord
{
    static constexpr size_t TX_BUF_SIZE = 2048u;
    static constexpr size_t TX_BUF_MASK = TX_BUF_SIZE - 1u;

    uint64_t startCycles = 0;
    uint64_t firstTokenCycles = 0;
    uint64_t lastTokenCycles = 0;
    int count = 0;
    char txBuf[TX_BUF_SIZE] = {};
    size_t txHead = 0;
    size_t txTail = 0;
};

void enqueueTx(GenerationRecord& rec, const char* data, size_t len)
{
    for (size_t i = 0; i < len; ++i)
    {
        const size_t next = (rec.txHead + 1u) & GenerationRecord::TX_BUF_MASK;
        if (next == rec.txTail) break;
        rec.txBuf[rec.txHead] = data[i];
        rec.txHead = next;
    }
}

void drainTxNonBlocking(GenerationRecord& rec)
{
    while (rec.txTail != rec.txHead)
    {
        if (!UART::tryPutChar(rec.txBuf[rec.txTail])) break;
        rec.txTail = (rec.txTail + 1u) & GenerationRecord::TX_BUF_MASK;
    }
}

void flushTx(GenerationRecord& rec)
{
    while (rec.txTail != rec.txHead)
    {
        UART::putChar(rec.txBuf[rec.txTail]);
        rec.txTail = (rec.txTail + 1u) & GenerationRecord::TX_BUF_MASK;
    }
}

void recordToken(int token, void* userData)
{
    GenerationRecord* rec = static_cast<GenerationRecord*>(userData);
    rec->lastTokenCycles = CycleCounter::read64();
    if (rec->count == 0) rec->firstTokenCycles = rec->lastTokenCycles;
    ++rec->count;

    char tmp[24];
    size_t len = 0;
    memcpy(tmp, "@LLM1 T ", 8u);
    len = 8u;
    if (token == 0)
    {
        tmp[len++] = '0';
    }
    else
    {
        char digits[12];
        size_t dLen = 0;
        unsigned int v = static_cast<unsigned int>(token);
        while (v > 0u)
        {
            digits[dLen++] = static_cast<char>('0' + (v % 10u));
            v /= 10u;
        }
        while (dLen > 0u)
        {
            tmp[len++] = digits[--dLen];
        }
    }
    tmp[len++] = '\n';
    enqueueTx(*rec, tmp, len);
    drainTxNonBlocking(*rec);
}

RuntimeContext& getRuntime()
{
    static RuntimeContext ctx;
    if (!ctx.initialized)
    {
        const size_t capacity = static_cast<size_t>(_model_region_end - _model_region_start);
        ModelImage image;
        if (!ModelLoader::openImage(Span<const uint8_t>(_model_region_start, capacity), image))
        {
            return ctx;
        }

        ModelLoader::load(image.payload, ctx.config, ctx.weights);

#if defined(USE_NPU) && (USE_NPU == 0)
        const bool useNpu = false;
#else
        const bool useNpu = NPUDriver::isPresent() && NPUSelfTest::run();
#endif
        if (!ctx.engine.init(ctx.config, ctx.weights, useNpu))
        {
            printf("@LLM1 ERR failed to initialize inference engine\n");
            fflush(stdout);
            return ctx;
        }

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

void reportPhaseProfile(ProfilePhase phase)
{
    const Profiler& profiler = Profiler::instance();
    const char* pName = Profiler::phaseName(phase);
    printf("%sP %s_tokens %u\n", FRAME_PREFIX, pName, static_cast<unsigned>(profiler.tokens(phase)));

    const size_t opCount = static_cast<size_t>(ProfileOp::Count);
    for (size_t i = 0; i < opCount; ++i)
    {
        const ProfileOp op = static_cast<ProfileOp>(i);
        printf("%sP %s.%s %llu\n", FRAME_PREFIX, pName, Profiler::opName(op),
               static_cast<unsigned long long>(profiler.opCycles(phase, op)));
    }
}

void reportProfile(const InferenceEngine& engine)
{
    printf("%sP backend %s\n", FRAME_PREFIX, engine.backendName());
    reportPhaseProfile(ProfilePhase::Prefill);
    reportPhaseProfile(ProfilePhase::Decode);
    if (engine.usingNpu())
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
    if (!runtime.initialized) return;

    const ModelConfig& cfg = runtime.config;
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
        record.txHead = 0;
        record.txTail = 0;
        Profiler::instance().reset();
        if (runtime.engine.usingNpu())
        {
            NPUDriver::clearCounters();
        }
        runtime.engine.setTokenCallback(&recordToken, &record);
        record.startCycles = record.firstTokenCycles = record.lastTokenCycles = CycleCounter::read64();

        const int generated = runtime.engine.run(Span<const int>(tokens, static_cast<size_t>(count)), MAX_NEW_TOKENS);
        flushTx(record);
        if (generated < 0)
        {
            reportError("invalid prompt");
            continue;
        }

        reportProfile(runtime.engine);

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
