# Round 25 Contract

## Mainline Objective

Isolate and fix the later second-head `malloc size=65600` descriptor / `memrefCopy` crash on the sanctioned width-4 public vector path so the official rerun advances past the current `noncausal` stop without regressing the repaired RVV reduction evidence.

## Target Acceptance Criteria

- AC-2: Keep the official FlashAttention width-4 public path vector-friendly through the sanctioned rerun while clearing the remaining runtime stop.
- AC-3: Preserve honest symbol-scoped RVV reduction evidence (`vfredmax.vs` / `vfredosum.vs`) on the fresh public artifact while the rerun is pushed forward.

## Blocking Issues

- The sanctioned width-4 public vector rerun still dies in `noncausal` after a later `malloc size=65600` in the second-head descriptor / `memrefCopy` setup path, so the artifact root still lacks `causal/` and root `summary.json`.
- The Round 24 raw-address return-site rewrite is only safe to keep if this round either narrows its scope or adds stronger evidence that it does not silently affect unrelated guest code while the real later crash is being fixed.
- The touched runtime test surface is not fully green because `test_llvm_path_falls_back_to_standalone_install` still contains stray assertions from another test, so broader validation of runtime edits is currently untrustworthy.

## Queued And Out Of Scope

- AC-5 hardening in `scripts/run_flashattn_forward_acceptance.py` (`--guest-trace` clearing and explicit tolerance-based pass/fail) remains queued unless the runtime fix lands and there is clear remaining capacity.
- AC-6 / AC-7 official partition metadata, partition-local launch parameters, and deterministic `partition_rejection.json` emission remain queued until the sanctioned public vector rerun completes both accepted cases.
- Replay generalization beyond `partition0` and immutable tracker regeneration remain queued documentation / tooling work, not this round's success condition.

## Success Criteria

- Fresh tracing identifies the concrete post-`malloc size=65600` descriptor or first write / `memrefCopy` consumer that causes the live `noncausal` stop.
- A checked-in backend/runtime fix clears that later crash on the sanctioned public vector path without regressing the preserved legal-stride behavior or the existing RVV reduction proof.
- `test_llvm_path_falls_back_to_standalone_install` is repaired and the touched runtime test surface is rerun beyond the narrow Round 24 subset.
- A fresh sanctioned rerun under a new `artifacts/flashattn-forward-round25-*` root advances beyond the Round 24 `noncausal` stop and still makes `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir <fresh noncausal leaf>` report explicit `vfredmax.vs` / `vfredosum.vs`.
