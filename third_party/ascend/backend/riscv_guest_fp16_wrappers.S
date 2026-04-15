    .text
    .extern traceExpectNextHeadExtend
    .extern traceExpectNextHeadPostBypassExtend
    .extern traceEnableNextHeadStoreBypass
    .extern traceNextHeadStoreBypassIndex
    .extern traceNextHeadPostBypassResumeRa
    .extern __triton_trace_next_head_extendhfsf2
    .extern __triton_trace_next_head_post_bypass_extendhfsf2
    .extern __triton_trace_next_head_store_rewrite_pre
    .extern __triton_trace_next_head_store_rewrite_post
    .globl __triton_riscv_extendhfsf2_bits
    .type __triton_riscv_extendhfsf2_bits,@function
__triton_riscv_extendhfsf2_bits:
    srli t0, a0, 15
    slli t0, t0, 31
    srli t1, a0, 10
    andi t1, t1, 0x1f
    andi t2, a0, 0x3ff
    beqz t1, .Lextend_bits_exp_zero
    li t3, 31
    beq t1, t3, .Lextend_bits_exp_ff
    addi t1, t1, 112
    slli t1, t1, 23
    slli t2, t2, 13
    or a0, t0, t1
    or a0, a0, t2
    ret
.Lextend_bits_exp_zero:
    beqz t2, .Lextend_bits_return_sign
    li t1, 1
.Lextend_bits_norm_loop:
    li t3, 0x400
    and t4, t2, t3
    bnez t4, .Lextend_bits_norm_done
    slli t2, t2, 1
    addiw t1, t1, -1
    j .Lextend_bits_norm_loop
.Lextend_bits_norm_done:
    andi t2, t2, 0x3ff
    addi t1, t1, 112
    slli t1, t1, 23
    slli t2, t2, 13
    or a0, t0, t1
    or a0, a0, t2
    ret
.Lextend_bits_exp_ff:
    slli t2, t2, 13
    li t1, 0x7f800000
    or a0, t0, t1
    or a0, a0, t2
    ret
.Lextend_bits_return_sign:
    mv a0, t0
    ret
    .size __triton_riscv_extendhfsf2_bits, .-__triton_riscv_extendhfsf2_bits

    .globl __extendhfsf2
    .type __extendhfsf2,@function
__extendhfsf2:
    fmv.x.w t0, fa0
    slli a0, t0, 48
    srli a0, a0, 48
    srli t1, a0, 15
    slli t1, t1, 31
    srli t2, a0, 10
    andi t2, t2, 0x1f
    andi t3, a0, 0x3ff
    beqz t2, .Lextendhfsf2_exp_zero
    li t4, 31
    beq t2, t4, .Lextendhfsf2_exp_ff
    addi t2, t2, 112
    slli t2, t2, 23
    slli t3, t3, 13
    or a0, t1, t2
    or a0, a0, t3
    j .Lextendhfsf2_maybe_rewrite
.Lextendhfsf2_exp_zero:
    beqz t3, .Lextendhfsf2_return_sign
    li t2, 1
.Lextendhfsf2_norm_loop:
    li t4, 0x400
    and t5, t3, t4
    bnez t5, .Lextendhfsf2_norm_done
    slli t3, t3, 1
    addiw t2, t2, -1
    j .Lextendhfsf2_norm_loop
.Lextendhfsf2_norm_done:
    andi t3, t3, 0x3ff
    addi t2, t2, 112
    slli t2, t2, 23
    slli t3, t3, 13
    or a0, t1, t2
    or a0, a0, t3
    j .Lextendhfsf2_maybe_rewrite
.Lextendhfsf2_exp_ff:
    slli t3, t3, 13
    li t2, 0x7f800000
    or a0, t1, t2
    or a0, a0, t3
    j .Lextendhfsf2_maybe_rewrite
.Lextendhfsf2_return_sign:
    mv a0, t1
.Lextendhfsf2_maybe_rewrite:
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
    add t3, s0, t6
    sw a0, 0(t3)
    addi t3, ra, 4
.Lextendhfsf2_check_post_bypass_trace:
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
    addi t6, s0, -0x500
    addi sp, sp, -32
    sd ra, 24(sp)
    sd a0, 16(sp)
    sd t3, 8(sp)
    mv a0, ra
    mv a1, t3
    mv a2, s0
    addi a3, sp, 32
    mv a4, s4
    mv a5, s9
    mv a6, t6
    call __triton_trace_next_head_store_rewrite_pre
    ld t3, 8(sp)
    ld a0, 16(sp)
    ld ra, 24(sp)
    addi sp, sp, 32
    addi t6, s0, -0x500
    beq s4, sp, .Lextendhfsf2_trace_post_s4
    beq s9, sp, .Lextendhfsf2_trace_post_s9
.Lextendhfsf2_trace_post_no_rebase:
    addi sp, sp, -32
    sd ra, 24(sp)
    sd a0, 16(sp)
    sd t3, 8(sp)
    mv a0, ra
    mv a1, t3
    mv a2, s0
    addi a3, sp, 32
    addi a4, sp, 32
    mv a5, s4
    mv a6, s9
    mv a7, t6
    call __triton_trace_next_head_store_rewrite_post
    ld t3, 8(sp)
    ld a0, 16(sp)
    ld ra, 24(sp)
    addi sp, sp, 32
    j .Lextendhfsf2_disable_final_bypass
.Lextendhfsf2_trace_post_s4:
    addi sp, sp, -32
    sd ra, 24(sp)
    sd a0, 16(sp)
    sd t3, 8(sp)
    mv a0, ra
    mv a1, t3
    mv a2, s0
    addi a3, sp, 32
    mv a4, t6
    mv a5, t6
    mv a6, s9
    mv a7, t6
    call __triton_trace_next_head_store_rewrite_post
    ld t3, 8(sp)
    ld a0, 16(sp)
    ld ra, 24(sp)
    addi sp, sp, 32
    j .Lextendhfsf2_rebase_s4
.Lextendhfsf2_trace_post_s9:
    addi sp, sp, -32
    sd ra, 24(sp)
    sd a0, 16(sp)
    sd t3, 8(sp)
    mv a0, ra
    mv a1, t3
    mv a2, s0
    addi a3, sp, 32
    mv a4, t6
    mv a5, s4
    mv a6, t6
    mv a7, t6
    call __triton_trace_next_head_store_rewrite_post
    ld t3, 8(sp)
    ld a0, 16(sp)
    ld ra, 24(sp)
    addi sp, sp, 32
    j .Lextendhfsf2_rebase_s9
.Lextendhfsf2_rebase_s4:
    addi t6, s0, -0x500
    mv s4, t6
    mv sp, t6
.Lextendhfsf2_disable_final_bypass:
    lla t1, traceEnableNextHeadStoreBypass
    sw zero, 0(t1)
    j .Lextendhfsf2_commit_resume
.Lextendhfsf2_rebase_s9:
    addi t6, s0, -0x500
    mv s9, t6
    mv sp, t6
    lla t1, traceEnableNextHeadStoreBypass
    sw zero, 0(t1)
.Lextendhfsf2_commit_resume:
    mv ra, t3
    j .Lextendhfsf2_no_rewrite
.Lextendhfsf2_disable_bypass:
    lla t1, traceEnableNextHeadStoreBypass
    sw zero, 0(t1)
.Lextendhfsf2_no_rewrite:
    fmv.w.x fa0, a0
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
