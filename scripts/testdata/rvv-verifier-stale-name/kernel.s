_fwd_kernel:
  vsetivli zero, 4, e32, mf2, ta, ma
  vle32.v v8, (a0)
  vslidedown.vi v9, v8, 1
  vslideup.vi v10, v8, 2
  vslideup.vi v11, v8, 3
  vle32.v v9, (a1)
  vfadd.vv v12, v9, v8
  vse32.v v12, (a2)
  ret
.size _fwd_kernel, .-_fwd_kernel
