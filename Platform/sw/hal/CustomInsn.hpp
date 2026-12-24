#pragma once

#include <stdint.h>

// ============================================================================
// CustomInsn (CUSTOM-0 opcode 0x0B)
// ============================================================================
// Clean C++17 wrapper around the RV32 CUSTOM-0 instruction encoding.
// Falls back to the linkable softwareCustomInsn() hook on host builds or when
// CFU_SOFTWARE_DEFINED is enabled.
uint32_t softwareCustomInsn(uint32_t funct3, uint32_t funct7, uint32_t rs1, uint32_t rs2);

namespace CustomInsn
{

    template <uint32_t Funct3, uint32_t Funct7>
    inline uint32_t execHw(uint32_t rs1, uint32_t rs2)
    {
        static_assert(Funct3 < 8u, "CUSTOM-0 funct3 must fit in 3 bits");
        static_assert(Funct7 < 128u, "CUSTOM-0 funct7 must fit in 7 bits");

#if defined(__riscv)
        uint32_t result = 0;
        __asm__ volatile(".insn r 0x0B, %3, %4, %0, %1, %2"
                         : "=r"(result)
                         : "r"(rs1), "r"(rs2), "i"(Funct3), "i"(Funct7)
                         : "memory");
        return result;
#else
        return softwareCustomInsn(Funct3, Funct7, rs1, rs2);
#endif
    }

    template <uint32_t Funct3, uint32_t Funct7>
    inline uint32_t execSw(uint32_t rs1, uint32_t rs2)
    {
        static_assert(Funct3 < 8u, "CUSTOM-0 funct3 must fit in 3 bits");
        static_assert(Funct7 < 128u, "CUSTOM-0 funct7 must fit in 7 bits");
        return softwareCustomInsn(Funct3, Funct7, rs1, rs2);
    }

    template <uint32_t Funct3, uint32_t Funct7>
    inline uint32_t exec(uint32_t rs1, uint32_t rs2)
    {
#ifdef CFU_SOFTWARE_DEFINED
        return execSw<Funct3, Funct7>(rs1, rs2);
#else
        return execHw<Funct3, Funct7>(rs1, rs2);
#endif
    }

} // namespace CustomInsn
