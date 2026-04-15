    .text
    .extern traceExpectNextHeadExtend
    .extern traceExpectNextHeadPostBypassExtend
    .extern __triton_trace_next_head_extendhfsf2
    .extern __triton_trace_next_head_post_bypass_extendhfsf2
    .extern __triton_maybe_bypass_next_head_extend_store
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
    ld a0, 8(sp)
    mv a1, s0
    ld a2, 0(sp)
    call __triton_maybe_bypass_next_head_extend_store
    beqz a0, .Lextendhfsf2_no_rewrite
    sd a0, 8(sp)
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
