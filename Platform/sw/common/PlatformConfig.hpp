#pragma once

#include <stddef.h>
#include <stdint.h>

// Keep this exact #define form so build_SoC.tcl's regex can parse it.
#ifndef PLATFORM_CLOCK_HZ
#define PLATFORM_CLOCK_HZ 150000000u
#endif

// AXI UART Lite registers (macros for C sources such as runtime/syscalls.c).
#ifdef __cplusplus
constexpr uint32_t PLATFORM_UART_BASE = 0x40005000u;
constexpr uint32_t PLATFORM_UART_RX_OFFSET = 0x00u;
constexpr uint32_t PLATFORM_UART_TX_OFFSET = 0x04u;
constexpr uint32_t PLATFORM_UART_STATUS_OFFSET = 0x08u;
constexpr uint32_t PLATFORM_UART_RX_READY_MASK = 0x01u;
constexpr uint32_t PLATFORM_UART_TX_FULL_MASK = 0x08u;
#else
#define PLATFORM_UART_BASE 0x40005000u
#define PLATFORM_UART_RX_OFFSET 0x00u
#define PLATFORM_UART_TX_OFFSET 0x04u
#define PLATFORM_UART_STATUS_OFFSET 0x08u
#define PLATFORM_UART_RX_READY_MASK 0x01u
#define PLATFORM_UART_TX_FULL_MASK 0x08u
#endif

#ifdef __cplusplus
// DDR3 memory map (matches runtime/linker.ld).
constexpr uintptr_t DDR_BASE = 0x60000000u;
constexpr size_t DDR_SIZE = 256u * 1024u * 1024u;
constexpr uintptr_t MODEL_REGION_BASE = 0x64000000u;
constexpr size_t STACK_SIZE = 4u * 1024u * 1024u;
constexpr uintptr_t STACK_TOP = DDR_BASE + DDR_SIZE;
constexpr uintptr_t STACK_BOTTOM = STACK_TOP - STACK_SIZE;
constexpr uintptr_t MODEL_REGION_END = STACK_BOTTOM;

constexpr size_t CACHE_LINE_BYTES = 32u;
#endif
