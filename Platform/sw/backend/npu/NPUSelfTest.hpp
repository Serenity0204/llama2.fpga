#pragma once

// Fast startup self-test for NPU v8 (DMA, linear W8/W6/W4, VEC, FlashAttention, MQ).
class NPUSelfTest
{
public:
    static bool run();
};
