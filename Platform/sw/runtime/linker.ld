/* sw/runtime/linker.ld */
OUTPUT_ARCH(riscv)
ENTRY(_start)

MEMORY
{
    DDR3_RAM (rwx) : ORIGIN = 0x60000000, LENGTH = 256M
}

/* 0x6000_0000 firmware + heap | 0x6400_0000 model region | top 4 MB stack.
 * The model region is written by the uploader over JTAG and never touched by
 * crt0, so a model survives CPU resets until the FPGA is reprogrammed. */
_STACK_SIZE   = 4M;
_MODEL_REGION = 0x64000000;

SECTIONS
{
    .text : {
        . = ALIGN(4);
        _stext = .;
        KEEP(*crt0.o(.text.startup))
        *(.text.startup)
        *(.text .text.*)
        *(.gnu.linkonce.t.*)
        _etext = .;
    } > DDR3_RAM

    .rodata : {
        . = ALIGN(4);
        _srodata = .;
        *(.rodata .rodata.*)
        _erodata = .;
    } > DDR3_RAM

    .data : {
        . = ALIGN(4);
        _sdata = .;
        *(.data .data.*)
        _edata = .;
    } > DDR3_RAM

    .bss : {
        . = ALIGN(4);
        _bss_start = .;
        __bss_start = .;
        *(.sbss .sbss.*)
        *(.bss .bss.*)
        *(COMMON)
        . = ALIGN(4);
        _bss_end = .;
        __bss_end = .;
    } > DDR3_RAM

    . = ALIGN(16);
    _heap_start = .;
    _heap_end = _MODEL_REGION;
    _end = _heap_start;

    _stack_top = ORIGIN(DDR3_RAM) + LENGTH(DDR3_RAM);
    __stack_top = _stack_top;
    _stack_bottom = _stack_top - _STACK_SIZE;

    _model_region_start = _MODEL_REGION;
    _model_region_end = _stack_bottom;
    ASSERT(_heap_start + 16M <= _MODEL_REGION, "DDR3 RAM overflow: firmware leaves < 16 MB heap")
    ASSERT(_stack_top <= ORIGIN(DDR3_RAM) + LENGTH(DDR3_RAM),
           "DDR3 RAM overflow: stack")
}
