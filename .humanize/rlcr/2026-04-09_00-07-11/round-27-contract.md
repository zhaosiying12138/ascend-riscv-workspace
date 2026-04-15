# Round 27 Contract

## Mainline Objective

Instrument and fix the concrete caller-state or descriptor corruption that survives the later second-head `malloc size=65600` path and reaches the sanctioned `0x13d94 -> 0x15f54` helper-call edge, so the width-4 official public vector rerun advances past the current `noncausal` stop without regressing the repaired RVV reduction evidence.

## Target Acceptance Criteria

- AC-2: Keep the official FlashAttention width-4 public path vector-friendly while clearing the remaining sanctioned rerun stop in the later second-head path.
- AC-3: Preserve honest symbol-scoped RVV reduction evidence (`vfredmax.vs` / `vfredosum.vs`) on the fresh public artifact while the sanctioned rerun is pushed beyond the current noncausal failure.

## Blocking Issues

- The sanctioned width-4 public vector rerun still dies in `noncausal`, so the fresh artifact root still lacks `causal/` and root `summary.json`.
- The live sanctioned repro at `artifacts/flashattn-forward-round26-rvv-rerun1/noncausal/4c2eab734cbd05439f0e2768c7238b7161a839ba9c6214b5d66009f36f88b2dc` still shows absurd repaired second-head destination strides immediately before the later `malloc size=65600` recurrence, but current guest trace does not dump the caller frame, raw descriptor payload, or register payload that reaches `0x13d94 -> 0x15f54`.
- Round 26 already proved that changing helper wrapper instructions does not move the host-side stop away from `env->pc = 0x15f54`, so another helper-boundary probe would not be a safe mainline step.

## Queued And Out Of Scope

- AC-5 hardening in `scripts/run_flashattn_forward_acceptance.py` remains queued until the sanctioned public vector rerun completes both accepted cases.
- AC-6 / AC-7 official partition metadata, partition-local launch parameters, and deterministic `partition_rejection.json` emission remain queued until the sanctioned public vector rerun is whole.
- Replay generalization beyond `partition0`, compiler-cache invalidation hardening, and broader module-level runtime test cleanup remain queued unless they directly block the concrete caller-state fix on the sanctioned rerun.

## Success Criteria

- Fresh instrumentation on the sanctioned Round 26 repro captures the second-head caller frame, the live memref descriptor contents, and the register payload that carries corruption into the `0x13d94 -> 0x15f54` helper-call edge.
- One checked-in backend/runtime fix removes that concrete corruption on the sanctioned public vector path without regressing the existing legal-stride `memrefCopy` behavior or the Round 21 RVV reduction repair.
- A fresh sanctioned rerun under a new `artifacts/flashattn-forward-round27-*` root advances strictly beyond the Round 26 `noncausal` stop and still keeps `python scripts/verify_flashattn_rvv_kernel.py --artifact-dir <fresh noncausal leaf>` green.
- If the rerun still cannot reach `causal/` and root `summary.json`, the round summary records the new concrete stop with direct trace evidence instead of another helper-instruction-side hypothesis.
