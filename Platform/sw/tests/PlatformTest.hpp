#pragma once

#include <stdint.h>

// ============================================================================
// PlatformTest
// ============================================================================
// Basic hardware smoke tests (memory load/store integrity and cycle counter).
class PlatformTest
{
public:
    static void run();
    static void printCycles(uint64_t cycles);
    static void printNow();
    static void runCycleCounterTest();
};
