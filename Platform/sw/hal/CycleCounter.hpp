#pragma once

#include <stdint.h>

#include "common/PlatformConfig.hpp"

// ============================================================================
// CycleCounter
// ============================================================================
// Hardware cycle counter (RV32 mcycle/mcycleh). Returns 0 on host builds.
namespace CycleCounter
{

    inline uint32_t read32()
    {
#if defined(__riscv)
        uint32_t cycles = 0;
        __asm__ volatile("csrr %0, mcycle" : "=r"(cycles));
        return cycles;
#else
        return 0;
#endif
    }

    inline uint64_t read64()
    {
#if defined(__riscv)
        uint32_t lo = 0;
        uint32_t hi = 0;
        uint32_t hiCheck = 0;

        // Re-read if mcycle rolled over between reading mcycleh and mcycle.
        do
        {
            __asm__ volatile("csrr %0, mcycleh" : "=r"(hi));
            __asm__ volatile("csrr %0, mcycle" : "=r"(lo));
            __asm__ volatile("csrr %0, mcycleh" : "=r"(hiCheck));
        } while (hi != hiCheck);

        return (static_cast<uint64_t>(hi) << 32) | lo;
#else
        return 0;
#endif
    }

    constexpr uint32_t cyclesToMs(uint64_t cycles, uint32_t clockHz = PLATFORM_CLOCK_HZ)
    {
        return static_cast<uint32_t>((cycles * 1000ULL) / clockHz);
    }

} // namespace CycleCounter
