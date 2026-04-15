    .text
    .globl __extendhfsf2
    .type __extendhfsf2,@function
__extendhfsf2:
    addi sp, sp, -16
    sd ra, 8(sp)
    fmv.x.w a0, fa0
    slli a0, a0, 48
    srli a0, a0, 48
    call __triton_riscv_extendhfsf2_bits
    fmv.w.x fa0, a0
    ld ra, 8(sp)
    addi sp, sp, 16
    ret
    .size __extendhfsf2, .-__extendhfsf2

    .globl __truncsfhf2
    .type __truncsfhf2,@function
__truncsfhf2:
    addi sp, sp, -16
    sd ra, 8(sp)
    fmv.x.w a0, fa0
    call __triton_riscv_truncsfhf2_bits
    fmv.w.x fa0, a0
    ld ra, 8(sp)
    addi sp, sp, 16
    ret
    .size __truncsfhf2, .-__truncsfhf2
