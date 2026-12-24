#pragma once

#include <stddef.h>

// ============================================================================
// UART Hardware Abstraction Layer
// ============================================================================
// Wraps the platform UART primitives (runtime/syscalls.c on RV32, stdio on
// host builds).
namespace UART
{

    void putChar(char c);
    char getChar();
    void write(const char* data, size_t length);
    void puts(const char* str);

} // namespace UART
