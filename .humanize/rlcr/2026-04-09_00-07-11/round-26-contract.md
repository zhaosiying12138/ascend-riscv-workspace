# Round 26 Contract

## Mainline Objective

Isolate and fix the concrete caller-state or descriptor corruption that survives the later second-head `malloc size=65600` path and reaches the sanctioned `0x13d94 -> 0x15f54` `__extendhfsf2` call edge, so the width-4 official public vector rerun advances past the current `noncausal` stop without regressing the repaired RVV reduction evidence.

## Target Acceptance Criteria

- AC-2: Keep the official FlashAttention width-4 public path vector-friendly while clearing the remaining sanctioned rerun stop in the later second-head path.
- AC-3: Preserve honest symbol-scoped RVV reduction evidence (`vfredmax.vs` / `vfredosum.vs`) on the fresh public artifact while pushing the sanctioned rerun through the accepted matrix.

## Blocking Issues

- The sanctioned width-4 public vector rerun still dies in `noncausal`, so the fresh artifact root still lacks `causal/` and root `summary.json`.
- The live sanctioned repro at `artifacts/flashattn-forward-round25-rvv-rerun7/noncausal/7167069c78126cc5e95c0d510057cb478a02505608f9428f54f931840c81b620` still reaches corrupt second-head descriptor state immediately before the later `malloc size=65600` recurrence and the `0x13d94 -> 0x15f54` helper-call edge, so the concrete corruption source is still unknown.
- The current helper-path narrowing proves the fresh v3 no-`zfh` helpers are being used, but it does not yet distinguish whether the remaining crash comes from the helper-call translation boundary itself or from corrupted caller state prepared by the preceding second-head descriptor path.

## Queued And Out Of Scope

- AC-5 hardening in `scripts/run_flashattn_forward_acceptance.py` remains queued until the sanctioned public vector rerun completes both accepted cases.
- AC-6 / AC-7 official partition metadata, partition-local launch parameters, and deterministic `partition_rejection.json` emission remain queued until the sanctioned public vector rerun is whole.
- Replay generalization beyond `partition0`, compiler-cache invalidation hardening, and proving or narrowing the raw return-site rewrite remain queued unless they directly block the concrete caller-state fix on the sanctioned rerun.

## Success Criteria

- Fresh instrumentation on the sanctioned Round 25 repro captures the concrete descriptor contents or caller register state that carries corruption from the later `malloc size=65600` path into the `0x13d94 -> 0x15f54` helper-call edge.
- One checked-in runtime/compiler fix removes that concrete corruption on the sanctioned public vector path without regressing the existing legal-stride `memrefCopy` behavior or the Round 21 RVV reduction repair.
- A fresh sanctioned rerun under a new `artifacts/flashattn-forward-round26-*` root emits `noncausal/`, `causal/`, and root `summary.json`.
- `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir <fresh noncausal leaf>` still reports explicit `vfredmax.vs` / `vfredosum.vs` on the regenerated noncausal artifact.
