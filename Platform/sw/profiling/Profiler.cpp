#include "profiling/Profiler.hpp"

// ============================================================================
// Static Storage
// ============================================================================
Profiler Profiler::inst = {};

// ============================================================================
// Lookup Tables
// ============================================================================
namespace
{

    const char* const OP_NAMES[static_cast<size_t>(ProfileOp::Count)] = {
        "embedding",
        "rmsnorm",
        "qkv_proj",
        "rope",
        "kv_store",
        "attn_scores",
        "attn_softmax",
        "attn_values",
        "attn_requant",
        "out_proj",
        "ffn_gate_up",
        "ffn_swiglu",
        "ffn_down",
        "classifier",
        "argmax",
        "gemm",
        "gemv",
    };

    const char* const PHASE_NAMES[static_cast<size_t>(ProfilePhase::Count)] = {
        "prefill",
        "decode",
    };

} // namespace

// ============================================================================
// Profiler Methods
// ============================================================================
Profiler& Profiler::instance()
{
    return Profiler::inst;
}

void Profiler::reset()
{
    for (size_t p = 0; p < PHASE_COUNT; ++p)
    {
        for (size_t o = 0; o < OP_COUNT; ++o)
        {
            this->phases[p].cycles[o] = 0;
            this->phases[p].calls[o] = 0;
        }
        this->phases[p].tokensProcessed = 0;
    }
    this->activePhase = ProfilePhase::Prefill;
}

bool Profiler::isEnabled() const
{
#ifdef PROFILE_SYNC_NPU
    return true;
#else
    return false;
#endif
}

void Profiler::setPhase(ProfilePhase phase)
{
    if (static_cast<size_t>(phase) < PHASE_COUNT)
    {
        this->activePhase = phase;
    }
}

ProfilePhase Profiler::getPhase() const
{
    return this->activePhase;
}

void Profiler::addSample(ProfileOp op, uint64_t cycles)
{
    const size_t p = static_cast<size_t>(this->activePhase);
    const size_t o = static_cast<size_t>(op);
    if (p < PHASE_COUNT && o < OP_COUNT)
    {
        this->phases[p].cycles[o] += cycles;
        ++this->phases[p].calls[o];
    }
}

void Profiler::recordTokens(ProfilePhase phase, uint32_t count)
{
    const size_t p = static_cast<size_t>(phase);
    if (p < PHASE_COUNT)
    {
        this->phases[p].tokensProcessed += count;
    }
}

uint64_t Profiler::opCycles(ProfilePhase phase, ProfileOp op) const
{
    const size_t p = static_cast<size_t>(phase);
    const size_t o = static_cast<size_t>(op);
    if (p >= PHASE_COUNT || o >= OP_COUNT) return 0;
    return this->phases[p].cycles[o];
}

uint32_t Profiler::opCalls(ProfilePhase phase, ProfileOp op) const
{
    const size_t p = static_cast<size_t>(phase);
    const size_t o = static_cast<size_t>(op);
    if (p >= PHASE_COUNT || o >= OP_COUNT) return 0;
    return this->phases[p].calls[o];
}

uint32_t Profiler::tokens(ProfilePhase phase) const
{
    const size_t p = static_cast<size_t>(phase);
    if (p >= PHASE_COUNT) return 0;
    return this->phases[p].tokensProcessed;
}

uint64_t Profiler::totalCycles(ProfilePhase phase) const
{
    const size_t p = static_cast<size_t>(phase);
    if (p >= PHASE_COUNT) return 0;

    uint64_t sum = 0;
    for (size_t o = 0; o < OP_COUNT; ++o)
    {
        if (!Profiler::isNestedOp(static_cast<ProfileOp>(o)))
        {
            sum += this->phases[p].cycles[o];
        }
    }
    return sum;
}

const char* Profiler::opName(ProfileOp op)
{
    const size_t o = static_cast<size_t>(op);
    if (o >= OP_COUNT) return "unknown";
    return OP_NAMES[o];
}

const char* Profiler::phaseName(ProfilePhase phase)
{
    const size_t p = static_cast<size_t>(phase);
    if (p >= PHASE_COUNT) return "unknown";
    return PHASE_NAMES[p];
}

bool Profiler::isNestedOp(ProfileOp op)
{
    return op == ProfileOp::Gemm || op == ProfileOp::Gemv;
}
