#include "tests/PlatformTest.hpp"

#include <stdint.h>
#include <stdio.h>

#include "common/PlatformConfig.hpp"
#include "hal/CustomInsn.hpp"
#include "hal/CycleCounter.hpp"

// Default software fallback hook for CustomInsn.hpp.
uint32_t softwareCustomInsn(uint32_t funct3, uint32_t funct7, uint32_t rs1, uint32_t rs2)
{
    (void)funct3;
    (void)funct7;
    (void)rs1;
    (void)rs2;
    return 0;
}

namespace
{

    const uint32_t GOLDEN_WORDS[] = {
        0x00000000u,
        0xffffffffu,
        0x55555555u,
        0xaaaaaaaau,
        0x00000001u,
        0x80000000u,
        0x01234567u,
        0x89abcdefu,
        0x13579bdfu,
        0x2468ace0u,
        0x00ff00ffu,
        0xff00ff00u,
        0x0000ffffu,
        0xffff0000u,
        0x55aa1234u,
        0xcafe9999u,
    };
    constexpr size_t WORD_COUNT = sizeof(GOLDEN_WORDS) / sizeof(GOLDEN_WORDS[0]);

    alignas(32) volatile uint32_t testWords[WORD_COUNT];

    unsigned checkWord(size_t index, uint32_t actual, uint32_t golden)
    {
        const bool pass = (actual == golden);
        printf("[%s] CPU Load/Store Test load[%u]: actual=0x%08x golden=0x%08x\n", pass ? "PASS" : "FAIL",
               static_cast<unsigned>(index), static_cast<unsigned>(actual), static_cast<unsigned>(golden));
        return pass ? 0u : 1u;
    }

} // namespace

void PlatformTest::printCycles(uint64_t cycles)
{
    if (cycles > 4294967295ULL)
    {
        printf("%u%09u", static_cast<unsigned>(cycles / 1000000000ULL), static_cast<unsigned>(cycles % 1000000000ULL));
    }
    else
    {
        printf("%u", static_cast<unsigned>(cycles));
    }
}

void PlatformTest::printNow()
{
    printf("mcycle: ");
    PlatformTest::printCycles(CycleCounter::read64());
    putchar('\n');
}

void PlatformTest::runCycleCounterTest()
{
    printf("\n=== Cycle Counter Test ===\n");
    PlatformTest::printNow();

    constexpr uint32_t ITERATIONS = 1000000u;
    const uint64_t start = CycleCounter::read64();
    for (uint32_t i = 0; i < ITERATIONS; ++i)
    {
#if defined(__riscv)
        __asm__ volatile("nop");
#endif
    }
    const uint64_t elapsed = CycleCounter::read64() - start;

    printf("%u nop loop cycles: ", static_cast<unsigned>(ITERATIONS));
    PlatformTest::printCycles(elapsed);
    printf(" (%u ms at %u Hz)\n", static_cast<unsigned>(CycleCounter::cyclesToMs(elapsed)),
           static_cast<unsigned>(PLATFORM_CLOCK_HZ));
}

void PlatformTest::run()
{
    printf("\n=== Platform Memory & Cycle Counter Test ===\n");
    printf("[CPU] Testing basic load/store on %u words.\n", static_cast<unsigned>(WORD_COUNT));
    unsigned failures = 0;

    for (size_t i = 0; i < WORD_COUNT; ++i)
    {
        testWords[i] = GOLDEN_WORDS[i];
    }

    for (size_t i = 0; i < WORD_COUNT; ++i)
    {
        failures += checkWord(i, testWords[i], GOLDEN_WORDS[i]);
    }

    PlatformTest::runCycleCounterTest();

    if (failures == 0u)
    {
        printf("[CPU] ALL PASS (%u memory checks).\n", static_cast<unsigned>(WORD_COUNT));
    }
    else
    {
        printf("[CPU] FAIL (%u/%u memory checks).\n", failures, static_cast<unsigned>(WORD_COUNT));
    }
}
