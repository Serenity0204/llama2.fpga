    .section .rodata.llama2_assets,"a",@progbits
    .balign 16
    .global llama2_model_start, llama2_model_end
llama2_model_start:
    .incbin LLAMA2_MODEL
llama2_model_end:

    .section .note.GNU-stack,"",@progbits
