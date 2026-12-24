#include <stdint.h>

#include "hal/CustomInsn.hpp"

// ============================================================================
// Host Behavioral Model for CUSTOM-0 Instructions
// ============================================================================
// Mirrors the starter stub in Platform/hw/srcs/NPU.v so you can model and test
// custom instructions on your x86 host via `make -C Platform host_check`
// before synthesizing RTL in Vivado. See TUTORIAL.md for details.
uint32_t softwareCustomInsn(uint32_t funct3, uint32_t funct7, uint32_t rs1, uint32_t rs2)
{
    if (funct3 == 0u)
    {
        return rs1 + rs2 + funct7;
    }
    return 0u;
}
