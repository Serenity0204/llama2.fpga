#pragma once

#include <stdint.h>

// Hardware cycle counter (RV32 mcycle/mcycleh). Returns 0 on host builds.
namespace CycleCounter
{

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

} // namespace CycleCounter
