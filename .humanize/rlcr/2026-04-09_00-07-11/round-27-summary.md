# Round 27 Summary

## Work Completed
- Added explicit-guest caller-state tracing in `triton-ascend/third_party/ascend/backend/cpu_driver.py` so traced `malloc` now records `caller-ra`, `caller-fp`, `caller-sp`, and selected caller-stack windows on the sanctioned public path.
- Extended explicit-guest `memrefCopy` tracing to dump raw descriptor payload words and corrected the trace to read live `ra` / `sp` / `s0` inline instead of calling helper functions that overwrite `ra`.
- Updated the guest-side `memrefCopy` repair path so proven-corrupt destination strides are canonicalized back into the live descriptor, not only into a shadow local stride array for the current copy.
- Added focused runtime coverage in `triton-ascend/python/test/unit/runtime/test_driver.py` to pin the new trace/source shape (`test_explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides`) while keeping the previously touched memref-repair and helper-path tests green.
- Ran fresh sanctioned width-4 public reruns under `artifacts/flashattn-forward-round27-rvv-rerun1/` and `artifacts/flashattn-forward-round27-rvv-rerun2/` and verified that the noncausal leaves still preserve honest RVV reduction evidence.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-27-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-27-summary.md`

## Validation
- `python -m py_compile triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/triton/backends/ascend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or riscv_guest_helper_sources_gate_on_zfh or riscv_guest_fp16_wrappers_use_register_moves or no_zfh_guest_runner_uses_external_fp16_helpers or explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides'`
  - Passed: `8 passed, 10 deselected in 1.14s`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round27-rvv-rerun1 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Emitted fresh noncausal leaf `artifacts/flashattn-forward-round27-rvv-rerun1/noncausal/782309e664f3c84c4fe599622d05505352ab20eb0e97f1e1c10f4e479db330e9`, but still stopped in `noncausal` with `SIGSEGV`; there is still no `causal/` directory or root `summary.json`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round27-rvv-rerun2 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Emitted fresh noncausal leaf `artifacts/flashattn-forward-round27-rvv-rerun2/noncausal/b1e3910bfa05dc557b79c66fbc08998b7f18ec7525ed8e8869ce5b211b982c80`, but still stopped in `noncausal` with `SIGSEGV`; there is still no `causal/` directory or root `summary.json`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round27-rvv-rerun1/noncausal/782309e664f3c84c4fe599622d05505352ab20eb0e97f1e1c10f4e479db330e9`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round27-rvv-rerun2/noncausal/b1e3910bfa05dc557b79c66fbc08998b7f18ec7525ed8e8869ce5b211b982c80`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs`.

## Findings
- The corrected `memrefCopy` trace now reports true caller RAs. On the sanctioned rerun2 leaf, the dirty public-path memref copies come from `0x13f60`, `0x14120`, and `0x152b0`, and their raw dst descriptor stride slots are still stack-derived garbage (`slot5 = caller-fp`, `slot6 = caller-sp - 0x18`) before repair.
- The later second-head `memrefCopy` at `0x15f24` is already clean on rerun2: its traced dst shape is `128/128` and `64/1`, and its raw dst stride slots are `0x80` / `0x1`, so the live stop is no longer the previously suspected dirty memrefCopy itself.
- After that clean `0x15f24` copy, the rerun continues into the second-head `32/4/0/4/0` allocation cluster at `0x15f6a`, `0x15f72`, `0x15f7a`, `0x15fbc`, and `0x15fc0`, then into the stack-built `dealloc_helper` setup. The sanctioned rerun still dies before completing `noncausal`, so the next round should stay on this post-`0x15f24` path rather than returning to helper-instruction probes or the already-repaired memrefCopy boundary.
- In-place canonicalization of repaired destination strides did not regress legal-stride behavior or RVV proof, but it was not sufficient to carry the sanctioned rerun through `causal/`.

## Remaining Items
- The sanctioned width-4 public vector rerun still stops in `noncausal`; `artifacts/flashattn-forward-round27-rvv-rerun2/` has no `causal/` directory and no root `summary.json`.
- The next mainline step should instrument or repair the post-`0x15f24` second-head small-allocation / `dealloc_helper` path directly, because Round 27 proved the later second-head `memrefCopy` itself is already clean.
- AC-5 hardening and the official AC-6 / AC-7 partition / rejection artifacts remain queued and untouched this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again failed to produce any concrete lesson IDs beyond the placeholder template, so no reusable BitLesson entry was added this round.
