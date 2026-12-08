#include "llama2/console.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llama2/transformer.h"
#include "perf.h"
#include "platform_config.h"
#include "runtime.h"

extern "C" const uint8_t llama2_model_start[], llama2_model_end[];

#define FRAME "@LLM1 "
constexpr int kMaxPromptTokens = 512;
constexpr int kMaxRequestBytes = 32 + 11 * kMaxPromptTokens;

static Transformer& model()
{
    static Transformer* transformer = nullptr;
    if (!transformer)
    {
        transformer = new Transformer;
        transformer->load(llama2_model_start,
                          (uintptr_t)llama2_model_end - (uintptr_t)llama2_model_start);
    }
    return *transformer;
}

static bool read_request(char* line, size_t capacity)
{
    size_t used = 0;
    bool valid = true;
    for (;;)
    {
        unsigned char c = (unsigned char)uart_getc();
        if (c == '\n') break;
        if (used == capacity - 1 || (c < ' ' && c != '\r') || c > '~')
        {
            valid = false;
        }
        else
        {
            line[used++] = (char)c;
        }
    }
    if (used && line[used - 1] == '\r') --used;
    line[used] = '\0';
    return valid;
}

static bool read_number(const char** cursor, int limit, int* number)
{
    const char* start = *cursor;
    if (*start++ != ' ' || *start < '0' || *start > '9') return false;
    char* end;
    long value = strtol(start, &end, 10);
    if (value > limit) return false;
    *number = (int)value;
    *cursor = end;
    return true;
}

static int parse_prompt(const char* line, int vocab_size, int context, int* tokens)
{
    static const char kCommand[] = FRAME "G";
    if (strncmp(line, kCommand, sizeof(kCommand) - 1)) return 0;
    const char* cursor = line + sizeof(kCommand) - 1;
    int count;
    if (!read_number(&cursor, context, &count) || !count) return 0;
    for (int i = 0; i < count; i++)
    {
        if (!read_number(&cursor, vocab_size - 1, &tokens[i])) return 0;
    }
    if (*cursor || tokens[0] != kBos) return 0;
    return count;
}

struct Generation
{
    uint64_t start;
    uint64_t first;
    uint64_t last;
    int count;
    int tokens[kMaxNewTokens];
};

static void record_token(int token, void* user)
{
    Generation* g = static_cast<Generation*>(user);
    g->last = perf_get_mcycle64();
    if (!g->count) g->first = g->last;
    g->tokens[g->count++] = token;
}

static void report_error(const char* reason)
{
    printf(FRAME "ERR %s\n", reason);
    fflush(stdout);
}

static void serve(char mode)
{
    Transformer& m = model();
    int vocab_size = m.config().vocab_size;
    int context = m.config().seq_len;
    if (context > kMaxPromptTokens) context = kMaxPromptTokens;
    printf(FRAME "READY %c %d %d %u\n", mode, vocab_size, context,
           (unsigned)PLATFORM_CLOCK_HZ);
    fflush(stdout);

    for (;;)
    {
        static char line[kMaxRequestBytes];
        if (!read_request(line, sizeof(line)))
        {
            report_error("invalid request line");
            continue;
        }
        if (!line[0]) continue;
        if (!strcmp(line, FRAME "X")) return;

        static int tokens[kMaxPromptTokens];
        int count = parse_prompt(line, vocab_size, context, tokens);
        if (!count)
        {
            report_error("invalid token request");
            continue;
        }

        static Generation g;
        g.count = 0;
        g.start = g.first = g.last = perf_get_mcycle64();
        int generated = generate(m, tokens, count, record_token, &g);
        if (generated < 0)
        {
            report_error("invalid prompt");
            continue;
        }
        for (int i = 0; i < g.count; i++) printf(FRAME "T %d\n", g.tokens[i]);
        uint64_t ttft = generated ? g.first - g.start : 0;
        uint64_t decode = g.last - g.first;
        printf(FRAME "DONE %d %llu %llu\n", generated, (unsigned long long)ttft,
               (unsigned long long)decode);
        fflush(stdout);
        if (mode == 't') return;
    }
}

void llama2_run_fixed(void) { serve('t'); }

void llama2_run_interactive(void) { serve('i'); }
