#pragma once

#include <stdint.h>

#include "hal/CycleCounter.hpp"
#include "profiling/Profiler.hpp"

// ============================================================================
// ScopedProfile
// ============================================================================
// RAII helper that records elapsed cycles for a ProfileOp into the active
// phase of Profiler::instance().
class ScopedProfile
{
public:
    explicit ScopedProfile(ProfileOp profileOp) : op(profileOp), startCycles(CycleCounter::read64()) {}

    ~ScopedProfile()
    {
        const uint64_t elapsed = CycleCounter::read64() - this->startCycles;
        Profiler::instance().addSample(this->op, elapsed);
    }

    ScopedProfile(const ScopedProfile&) = delete;
    ScopedProfile& operator=(const ScopedProfile&) = delete;

private:
    ProfileOp op;
    uint64_t startCycles;
};
