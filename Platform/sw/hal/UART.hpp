#pragma once

#include <stddef.h>

// Platform UART wrapper (runtime/syscalls.c on RV32, stdio on host).
namespace UART
{

    void putChar(char c);
    bool tryPutChar(char c);
    char getChar();
    void write(const char* data, size_t length);
    void puts(const char* str);

} // namespace UART
