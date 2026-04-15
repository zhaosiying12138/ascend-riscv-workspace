    .text
    .globl __extendhfsf2
    .type __extendhfsf2,@function
__extendhfsf2:
    addi sp, sp, -16
    sd ra, 8(sp)
    fsw fa0, 0(sp)
    lhu a0, 0(sp)
    call __triton_riscv_extendhfsf2_bits
    sw a0, 0(sp)
    flw fa0, 0(sp)
    ld ra, 8(sp)
    addi sp, sp, 16
    ret
    .size __extendhfsf2, .-__extendhfsf2

    .globl __truncsfhf2
    .type __truncsfhf2,@function
__truncsfhf2:
    addi sp, sp, -16
    sd ra, 8(sp)
    fsw fa0, 0(sp)
    lw a0, 0(sp)
    call __triton_riscv_truncsfhf2_bits
    sw a0, 0(sp)
    flw fa0, 0(sp)
    ld ra, 8(sp)
    addi sp, sp, 16
    ret
    .size __truncsfhf2, .-__truncsfhf2
