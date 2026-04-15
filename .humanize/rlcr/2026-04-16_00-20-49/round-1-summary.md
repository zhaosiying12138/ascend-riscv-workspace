# Round 1 Summary

## What was done
- Re-anchored the round on the actual unfinished frontier from the Round 0 review: semantic correctness on the sanctioned public explicit-HIVM/RVV path, not baseline artifact plumbing.
- Wrote `round-1-contract.md` with one mainline objective focused on AC-2 / AC-3 semantic repair and current-path re-anchoring.
- Reproduced a fresh official ordered-partition public rerun under `artifacts/flashattn-forward-round1-trace1/` using the current public acceptance entrypoint, guest tracing enabled, the sanctioned width-4 RVV target features, and the checked ordered partition metadata.
- Confirmed the fresh public root still completes both accepted cases but fails tolerance worse than the Round 39 ordered baseline: noncausal `22.625 / Infinity`, causal `23.375 / 48320.0`.
- Re-anchored the stale exact-address blocker on the fresh ELF instead of trusting inherited return-address assumptions. The fresh Round 1 disassembly shows the old direct-arm landmark `0x15daa` maps to materially different instruction neighborhoods across the two accepted shapes, so it is not a safe semantic anchor.
- Narrowed the live runtime repair surface in `triton-ascend/third_party/ascend/backend/cpu_driver.py` by disabling the earliest direct next-head arm that still keyed only to `callerRa == 0x15daaul`. The later sequence-based arm remains in place as the current narrower repair point.
- Revalidated the runtime change with the required acceptance-driver test, focused partition/runtime subset, a second fresh official rerun under `artifacts/flashattn-forward-round1-trace2/`, and a fresh noncausal RVV verifier pass.
- Updated the mutable section of `goal-tracker.md` with the Round 1 plan evolution note and the fresh pre/post-edit evidence.

## Files changed
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `.humanize/rlcr/2026-04-16_00-20-49/goal-tracker.md`
- `.humanize/rlcr/2026-04-16_00-20-49/round-1-contract.md`
- `.humanize/rlcr/2026-04-16_00-20-49/round-1-summary.md`

## Validation
- `pytest -q tests/test_run_flashattn_forward_acceptance.py`
  - passed (`7 passed`)
- `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py -k 'partition_plan_uses_per_argument_axes_and_local_grid_y or partition_rejection_artifact_is_emitted_before_raise or partition_dependency_cycle_emits_rejection_artifact or partition_ordered_linkage_copies_into_consumer_wave or partition_same_wave_linkage_emits_rejection_artifact or partition_reverse_wave_linkage_emits_rejection_artifact or partition_negative_linkage_arg_emits_rejection_artifact or partition_malformed_dependency_emits_rejection_artifact or partition_malformed_linkage_emits_rejection_artifact or partition_non_integer_worker_emits_rejection_artifact or partition_zero_worker_emits_rejection_artifact_without_launch or partition_negative_worker_emits_rejection_artifact_without_launch or partition_malformed_arg_indices_emit_rejection_artifact or partition_malformed_axis_emits_rejection_artifact or partition_non_integral_dependency_emits_rejection_artifact or partition_non_integral_linkage_emits_rejection_artifact or no_zfh_guest_runner_uses_external_fp16_helpers'`
  - passed (`17 passed, 17 deselected`)
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round1-trace1 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --partition-dependencies '[[0,1]]' --partition-linkages '[{"producer_partition":0,"consumer_partition":1,"producer_arg_index":5,"consumer_arg_index":5}]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4 --guest-trace`
  - completed both accepted cases and wrote a root `summary.json`
  - root still failed tolerance: noncausal `22.625 / Infinity`, causal `23.375 / 48320.0`
- Fresh disassembly check on the Round 1 leafs
  - `0x15daa` no longer represents one stable semantic site across accepted shapes; it resolves to materially different instruction neighborhoods between the fresh noncausal and causal leafs
- `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round1-trace2 --partition-workers 2 --partition-arg-names '["Q","K","V","Out","Lse","TMP"]' --partition-dependencies '[[0,1]]' --partition-linkages '[{"producer_partition":0,"consumer_partition":1,"producer_arg_index":5,"consumer_arg_index":5}]' --target-features '+m,+a,+f,+d,+c,+v,+zvl512b' --riscv-vectorize-width 4 --guest-trace`
  - completed both accepted cases and wrote a root `summary.json`
  - post-edit numerics stayed far outside tolerance but improved slightly in absolute error: noncausal `21.421875 / Infinity`, causal `22.921875 / Infinity`
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir artifacts/flashattn-forward-round1-trace2/noncausal/a98d7378db7473b126cb1887302fe364b2988d12a800ca207625424cfd48f0dc`
  - passed
  - still reports symbol-scoped RVV setup, vector loads/stores, arithmetic, and explicit reductions in `_fwd_kernel`

## Remaining items
- Mainline AC-2 / AC-3 is still open. The stale direct `0x15daa` arm was removed, but the public width-4 RVV root still fails both accepted cases badly.
- The remaining repair surface still includes later address-coupled sequence/bypass logic, especially the later next-head arm and post-bypass store rewrite path. That work must stay anchored on the current ELF instead of inherited landmarks.
- Fresh guest trace files were not persisted under the old `partition0_qemu_stderr.txt` pattern on the Round 1 public reruns, so the next round should either recover the sanctioned trace sink on the public path or continue re-anchoring directly from the current disassembly/artifacts.
- Full runtime-module validation remains queued and should stay queued unless the next round touches driver-selection or thread-runtime behavior.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` again returned the template placeholder output instead of concrete lesson identifiers, so there was no usable lesson to apply or record this round.

## Outcome
- Correctness materially improved only slightly in absolute error and remains far outside tolerance.
- The meaningful progress this round was methodological: the earliest stale direct-arm rewrite is now removed, and the next repair step is constrained to the still-live later sequence-based rewrite surface on the current ELF.
