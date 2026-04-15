    .text
    .extern traceExpectNextHeadExtend
    .extern traceExpectNextHeadPostBypassExtend
    .extern traceEnableNextHeadStoreBypass
    .extern traceNextHeadStoreBypassIndex
    .extern traceNextHeadPostBypassResumeRa
    .extern __triton_trace_next_head_extendhfsf2
    .extern __triton_trace_next_head_post_bypass_extendhfsf2
    .globl __extendhfsf2
    .type __extendhfsf2,@function
__extendhfsf2:
    addi sp, sp, -16
    sd ra, 8(sp)
    mv t3, t0
    fmv.x.w t0, fa0
    sd t0, 0(sp)
    lla t1, traceExpectNextHeadExtend
    lw t2, 0(t1)
    bnez t2, .Lextendhfsf2_trace_first
    lla t1, traceExpectNextHeadPostBypassExtend
    lw t2, 0(t1)
    beqz t2, .Lextendhfsf2_convert
    mv a0, ra
    mv a1, s0
    mv a2, s11
    mv a3, s2
    mv a4, s6
    mv a5, s7
    mv a6, t3
    mv a7, s4
    call __triton_trace_next_head_post_bypass_extendhfsf2
    j .Lextendhfsf2_convert
.Lextendhfsf2_trace_first:
    mv a0, ra
    mv a1, s0
    mv a2, s11
    mv a3, s2
    mv a4, s6
    mv a5, s7
    mv a6, t3
    mv a7, s4
    call __triton_trace_next_head_extendhfsf2
.Lextendhfsf2_convert:
    ld a0, 0(sp)
    slli a0, a0, 48
    srli a0, a0, 48
    call __triton_riscv_extendhfsf2_bits
    sd a0, 0(sp)
    lla t1, traceEnableNextHeadStoreBypass
    lw t2, 0(t1)
    beqz t2, .Lextendhfsf2_no_rewrite
    beqz s0, .Lextendhfsf2_no_rewrite
    lla t1, traceNextHeadStoreBypassIndex
    lw t2, 0(t1)
    li t4, 8
    bge t2, t4, .Lextendhfsf2_disable_bypass
    addiw t5, t2, 1
    sw t5, 0(t1)
    li t6, -0xc0
    beqz t2, .Lextendhfsf2_store_bits
    li t4, 1
    beq t2, t4, .Lextendhfsf2_slot_m8
    li t4, 2
    beq t2, t4, .Lextendhfsf2_slot_m10
    li t4, 3
    beq t2, t4, .Lextendhfsf2_slot_m18
    li t4, 4
    beq t2, t4, .Lextendhfsf2_slot_m4
    li t4, 5
    beq t2, t4, .Lextendhfsf2_slot_m12
    li t4, 6
    beq t2, t4, .Lextendhfsf2_slot_m20
    li t6, -0xa4
    j .Lextendhfsf2_store_bits
.Lextendhfsf2_slot_m8:
    li t6, -0xb8
    j .Lextendhfsf2_store_bits
.Lextendhfsf2_slot_m10:
    li t6, -0xb0
    j .Lextendhfsf2_store_bits
.Lextendhfsf2_slot_m18:
    li t6, -0xa8
    j .Lextendhfsf2_store_bits
.Lextendhfsf2_slot_m4:
    li t6, -0xbc
    j .Lextendhfsf2_store_bits
.Lextendhfsf2_slot_m12:
    li t6, -0xb4
    j .Lextendhfsf2_store_bits
.Lextendhfsf2_slot_m20:
    li t6, -0xac
.Lextendhfsf2_store_bits:
    ld t0, 0(sp)
    add t3, s0, t6
    sw t0, 0(t3)
    ld t3, 8(sp)
    addi t3, t3, 4
    li t4, 3
    bne t2, t4, .Lextendhfsf2_check_skip
    lla t1, traceExpectNextHeadPostBypassExtend
    li t4, 1
    sw t4, 0(t1)
    lla t1, traceNextHeadPostBypassResumeRa
    sd t3, 0(t1)
.Lextendhfsf2_check_skip:
    li t4, 7
    bne t2, t4, .Lextendhfsf2_commit_resume
    ld t3, 8(sp)
    addi t3, t3, 0xcc
    lla t1, traceEnableNextHeadStoreBypass
    sw zero, 0(t1)
.Lextendhfsf2_commit_resume:
    sd t3, 8(sp)
    j .Lextendhfsf2_no_rewrite
.Lextendhfsf2_disable_bypass:
    lla t1, traceEnableNextHeadStoreBypass
    sw zero, 0(t1)
.Lextendhfsf2_no_rewrite:
    ld a0, 0(sp)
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
