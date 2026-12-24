#pragma once

// ============================================================================
// NPUSelfTest
// ============================================================================
// Fast startup self-test verifying NPU v5 presence, scalar op, DMA round-trip,
// int8/int4 linear epilogues (nvec=1 and nvec=2), and GQA attention ops.
class NPUSelfTest
{
public:
    static bool run();
};
