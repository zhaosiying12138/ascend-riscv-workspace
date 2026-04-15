# Round 35 Summary

## Work Completed
- Wrote `round-35-contract.md` after re-reading `docs/plan.md`, the mutable
  `goal-tracker.md`, the latest round summaries, and the Round 34 Codex review.
- Re-ran the required `bitlesson-selector` checks for the Round 35 mainline
  work. Both invocations again returned only the literal placeholder output, so
  this round continued with `NONE`.
- Replayed the fresh Round 35 causal baseline under host `gdb` using the exact
  cached ELF from `partition0_qemu_command.json` and the leaf-local argument
  files. That replay proved the real next crash after fixing `0x15b06` was
  `env->pc = 0x1618c`, `vse32.v v8, (s9)`, with `s9 == sp`.
- Updated
  `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S` so
  the final per-store bypass now rebases `s4` or `s9` to `s0 - 0x500` only
  when that scratch register still aliases `sp`, instead of restoring any old
  broad helper skip.
- Updated
  `triton-ascend/third_party/ascend/backend/cpu_driver.py` so the later causal
  cluster is armed directly at the real observed `malloc caller-ra=0x15daa`
  boundary instead of the stale `0x15cb4` hypothesis.
- Bumped
  `triton-ascend/third_party/ascend/backend/compiler.py` to
  `explicit-hivm-abi-v17` and refreshed the focused runtime assertions in
  `triton-ascend/python/test/unit/runtime/test_driver.py`.
- Recovered a fresh sanctioned width-4 public rerun root with `noncausal/`,
  `causal/`, and root `summary.json` under
  `artifacts/flashattn-forward-round35-rvv-rerun4/`, proving the Round 34
  crash-only frontier is gone.
- Hardened `scripts/run_flashattn_forward_acceptance.py` into a deterministic
  AC-5 gate: added default `abs_tol = 1e-2` / `rel_tol = 20.0`, persisted
  thresholds plus `pass` / `completed` into each `validation.json` and the
  root `summary.json`, cleared `TRITON_QEMU_GUEST_TRACE` when `--guest-trace`
  is absent, and made the script exit non-zero on threshold breach or
  incomplete roots.
- Added focused tests for the new acceptance gate in
  `tests/test_run_flashattn_forward_acceptance.py`.
- Re-ran the sanctioned width-4 public path under a fresh Round 35 artifact
  root with the new gate, capturing a whole accepted-matrix root that now
  fails deterministically on numerics instead of crashing.

## Files Changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S`
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `triton-ascend/python/test/unit/runtime/test_driver.py`
- `scripts/run_flashattn_forward_acceptance.py`
- `tests/test_run_flashattn_forward_acceptance.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-35-contract.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-35-summary.md`

## Validation
- `timeout 20s bitlesson-selector --task "round35 exact 0x15b06 vector-store repair on sanctioned public rerun" --paths "triton-ascend/third_party/ascend/backend/cpu_driver.py,triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S,triton-ascend/third_party/ascend/backend/compiler.py,triton-ascend/python/test/unit/runtime/test_driver.py" --bitlesson-file .humanize/bitlesson.md`
  - Exited `0`, but still printed only the literal placeholder template:
    `LESSON_IDS: <comma-separated lesson IDs or NONE>` /
    `RATIONALE: <one concise sentence>`.
- `timeout 20s bitlesson-selector --task "round35 direct-arm later causal cluster and acceptance gate hardening" --paths "triton-ascend/third_party/ascend/backend/cpu_driver.py,triton-ascend/third_party/ascend/backend/riscv_guest_fp16_wrappers.S,triton-ascend/third_party/ascend/backend/compiler.py,triton-ascend/python/test/unit/runtime/test_driver.py,scripts/run_flashattn_forward_acceptance.py,tests/test_run_flashattn_forward_acceptance.py" --bitlesson-file .humanize/bitlesson.md`
  - Exited `0`, but again printed only the placeholder template output, so the
    subtask also continued with `NONE`.
- `python -m py_compile triton-ascend/third_party/ascend/backend/compiler.py triton-ascend/third_party/ascend/backend/cpu_driver.py triton-ascend/python/test/unit/runtime/test_driver.py`
  - Passed after the direct-arm fix.
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'guest_malloc_return_site_rewrite or guest_memref_copy_repair or llvm_path_falls_back_to_standalone_install or hivm_handoff_forwards_riscv_target_options or riscv_guest_helper_sources_gate_on_zfh or riscv_guest_fp16_wrappers_use_register_moves or no_zfh_guest_runner_uses_external_fp16_helpers or explicit_guest_memref_copy_trace_reads_live_regs_and_rewrites_repaired_strides'`
  - Passed after the final wrapper/arm update: `10 passed, 8 deselected`.
- Exact cached-ELF host `gdb` replay on `artifacts/flashattn-forward-round35-rvv-rerun3/causal/d15b863beb0b9d02db00ee6e740ef99b0d54c1473996f429006079092461915e`
  - Reproduced the host-side TCG crash and printed `env->pc = 0x1618c`,
    `store_atom_4(...)`, `s9 == sp == 0x7ffff69feff0`, proving the real next
    failing edge after the Round 34 `0x15b06` fix was the later
    `vse32.v v8, (s9)` store in the causal second cluster.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round35-rvv-rerun4 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Completed and emitted `noncausal/`, `causal/`, and root `summary.json`,
    proving the sanctioned width-4 public path now reaches a whole
    accepted-matrix root again.
- `python -m py_compile scripts/run_flashattn_forward_acceptance.py tests/test_run_flashattn_forward_acceptance.py`
  - Passed after the AC-5 gate implementation.
- `pytest -q tests/test_run_flashattn_forward_acceptance.py`
  - Passed: `5 passed in 1.53s`.
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round35-rvv-rerun5 --guest-trace --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4`
  - Wrote a whole root under `artifacts/flashattn-forward-round35-rvv-rerun5/`
    with threshold fields and `pass` flags, then exited `1` because both cases
    exceeded the new gate.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round35-rvv-rerun5/noncausal/006b6dae3fae4131f12fd328ceeb9ff6eaa6f384693298e4b3c808b6ac2aa0e3`
  - Passed with explicit `vfredmax.vs` / `vfredosum.vs`.

## Findings
- Round 35 closes the old crash frontier honestly. The sanctioned public path
  no longer stops at the Round 34 `0x15b06` vector store or the later
  `0x16096` / `0x1618c` causal cluster once the live scratch register is
  narrowly rebased on the final per-store bypass and the later causal cluster
  is armed at the real `0x15daa` malloc boundary.
- The public width-4 rerun now emits a whole accepted-matrix root again.
  `artifacts/flashattn-forward-round35-rvv-rerun5/summary.json` records both
  accepted cases and therefore restores the sanctioned workflow shape that was
  missing in Round 34.
- Honest RVV proof still did not regress. The fresh Round 35 noncausal leaf
  still passes `scripts/verify_flashattn_rvv_kernel.py` with explicit
  `vfredmax.vs` / `vfredosum.vs`.
- AC-5 is now enforced in checked-in code. The acceptance driver records
  `abs_threshold`, `rel_threshold`, `pass`, and `completed`, clears stale
  guest-trace state, and exits non-zero on bad numerics or incomplete roots.
- The fresh whole root is still semantically wrong. Round 35 rerun5 now fails
  deterministically with:
  - noncausal: `max_abs_err = 18.625`, `max_rel_err = Infinity`
  - causal: `max_abs_err = 21.65625`, `max_rel_err = Infinity`
  This is no longer a crash-only blocker; it is now a semantic mismatch on the
  recovered public vector path.

## Remaining Items
- AC-2 / AC-3 are still not closed semantically. The next round should work
  from the fresh whole root `artifacts/flashattn-forward-round35-rvv-rerun5/`
  and localize which remaining address-specific helper/store rewrite or
  frame-slot bypass corrupts the recovered outputs.
- AC-5 is now implemented as a deterministic gate, but it is currently
  failing on the fresh whole root. The next round should use that failure as
  the official acceptance signal rather than treating the recovered root as a
  semantic success.
- AC-6 / AC-7 partition metadata and deterministic rejection artifacts remain
  required plan work and were not implemented this round.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: Both required `bitlesson-selector` invocations exited successfully but
  returned only the literal placeholder template output, so there were still no
  usable lesson IDs for this round.
