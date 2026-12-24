#pragma once

// ============================================================================
// LLMConsole
// ============================================================================
// Implements the @LLM1 UART frame protocol for fixed-prompt and interactive
// Llama-2 inference with split Prefill/Decode profiling output.
class LLMConsole
{
public:
    static void runFixed();
    static void runInteractive();
};
