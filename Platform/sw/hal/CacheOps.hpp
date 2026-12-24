#pragma once

#include <stddef.h>
#include <stdint.h>

#include "common/PlatformConfig.hpp"

// ============================================================================
// CacheOps (Zicbom)
// ============================================================================
// Explicit D-cache maintenance for DMA coherency. No-op on non-RV32 hosts.
namespace CacheOps
{

    inline void cleanLine(const void* addr)
    {
#if defined(__riscv)
        register uintptr_t a0 asm("a0") = reinterpret_cast<uintptr_t>(addr);
        __asm__ volatile(".balign 4\n\t.word 0x0015200F" : "+r"(a0) : : "memory");
#else
        (void)addr;
#endif
    }

    inline void invalidateLine(const void* addr)
    {
#if defined(__riscv)
        register uintptr_t a0 asm("a0") = reinterpret_cast<uintptr_t>(addr);
        __asm__ volatile(".balign 4\n\t.word 0x0005200F" : "+r"(a0) : : "memory");
#else
        (void)addr;
#endif
    }

    inline void cleanRange(const void* addr, size_t bytes)
    {
#if defined(__riscv)
        if (bytes == 0) return;
        const uintptr_t start = reinterpret_cast<uintptr_t>(addr) & ~(CACHE_LINE_BYTES - 1u);
        const uintptr_t end = reinterpret_cast<uintptr_t>(addr) + bytes;
        for (uintptr_t line = start; line < end; line += CACHE_LINE_BYTES)
        {
            cleanLine(reinterpret_cast<const void*>(line));
        }
#else
        (void)addr;
        (void)bytes;
#endif
    }

    inline void invalidateRange(const void* addr, size_t bytes)
    {
#if defined(__riscv)
        if (bytes == 0) return;
        const uintptr_t start = reinterpret_cast<uintptr_t>(addr) & ~(CACHE_LINE_BYTES - 1u);
        const uintptr_t end = reinterpret_cast<uintptr_t>(addr) + bytes;
        for (uintptr_t line = start; line < end; line += CACHE_LINE_BYTES)
        {
            invalidateLine(reinterpret_cast<const void*>(line));
        }
#else
        (void)addr;
        (void)bytes;
#endif
    }

} // namespace CacheOps
