#include "hal/UART.hpp"

#if defined(__riscv)
extern "C"
{
    void uart_putc(char c);
    int uart_try_putc(char c);
    char uart_getc(void);
}
#else
#include <stdio.h>
#endif

namespace UART
{

    void putChar(char c)
    {
#if defined(__riscv)
        uart_putc(c);
#else
        putchar(static_cast<unsigned char>(c));
#endif
    }

    bool tryPutChar(char c)
    {
#if defined(__riscv)
        return uart_try_putc(c) != 0;
#else
        putchar(static_cast<unsigned char>(c));
        return true;
#endif
    }

    char getChar()
    {
#if defined(__riscv)
        return uart_getc();
#else
        const int ch = getchar();
        return (ch == EOF) ? '\0' : static_cast<char>(ch);
#endif
    }

    void write(const char* data, size_t length)
    {
        for (size_t i = 0; i < length; ++i)
        {
            if (data[i] == '\n') putChar('\r');
            putChar(data[i]);
        }
    }

    void puts(const char* str)
    {
        while (*str != '\0')
        {
            if (*str == '\n') putChar('\r');
            putChar(*str);
            ++str;
        }
    }

} // namespace UART
