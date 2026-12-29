#pragma once

#include <stddef.h>
#include <stdint.h>

// ============================================================================
// Profiler Enums
// ============================================================================
enum class ProfilePhase : uint8_t
{
    Prefill,
    Decode,
    Count,
};

enum class ProfileOp : uint8_t
{
    Embedding,
    RmsNorm,
    QkvProj,
    Rope,
    KvStore,
    AttnScores,
    AttnSoftmax,
    AttnValues,
    AttnRequant,
    OutProj,
    FfnGateUp,
    FfnSwiGlu,
    FfnDown,
    Classifier,
    Argmax,
    Gemm, // Nested inside projection/FFN/classifier ops (excluded from total).
    Gemv, // Nested inside projection/FFN/classifier ops (excluded from total).
    Count,
};

// ============================================================================
// Profiler
// ============================================================================
// Tracks per-phase cycle counts, call counts, and processed tokens.
// Uses a static class member singleton to avoid function-local static
// destructor registration in freestanding builds.
class Profiler
{
public:
    static Profiler& instance();

    void reset();

    bool isEnabled() const;

    void setPhase(ProfilePhase phase);
    ProfilePhase getPhase() const;

    void addSample(ProfileOp op, uint64_t cycles);
    void recordTokens(ProfilePhase phase, uint32_t count);

    uint64_t opCycles(ProfilePhase phase, ProfileOp op) const;
    uint32_t opCalls(ProfilePhase phase, ProfileOp op) const;
    uint32_t tokens(ProfilePhase phase) const;
    uint64_t totalCycles(ProfilePhase phase) const;

    static const char* opName(ProfileOp op);
    static const char* phaseName(ProfilePhase phase);
    static bool isNestedOp(ProfileOp op);

private:
    static constexpr size_t PHASE_COUNT = static_cast<size_t>(ProfilePhase::Count);
    static constexpr size_t OP_COUNT = static_cast<size_t>(ProfileOp::Count);

    struct PhaseData
    {
        uint64_t cycles[OP_COUNT];
        uint32_t calls[OP_COUNT];
        uint32_t tokensProcessed;
    };

    PhaseData phases[PHASE_COUNT];
    ProfilePhase activePhase;

    static Profiler inst;
};
