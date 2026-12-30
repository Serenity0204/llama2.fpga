#pragma once

// @LLM1 UART frame protocol for fixed-prompt and interactive Llama-2 inference.
class LLMConsole
{
public:
    static void runFixed();
    static void runInteractive();
};
