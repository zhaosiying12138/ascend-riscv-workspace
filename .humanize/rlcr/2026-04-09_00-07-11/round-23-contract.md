# Round 23 Contract

## Mainline Objective
Replace the unsafe guest-side stride rewrite with an allocation-span-checked repair on the sanctioned width-4 public vector path, then carry the official public rerun past the current Round 22 `noncausal` stop without regressing the repaired RVV reduction evidence.

## Target Acceptance Criteria
- AC-2: The sanctioned public vector path keeps the repaired vector-friendly softmax reduction shape while handling real strided destinations correctly instead of densifying legal layouts or crashing on corrupt descriptors.
- AC-3: A fresh official public noncausal vector artifact still carries genuine reduction-style RVV evidence after the runtime fix and progresses strictly beyond the current Round 22 crash point.

## True Blocking Issues
- The sanctioned width-4 public vector rerun still dies during `noncausal`, so there is still no fresh `causal/` directory or root `summary.json` for the vector workflow.
- The current checked-in guest `memrefCopy` repair rewrites any offset-zero destination with suspicious strides to dense row-major, which can silently corrupt legitimate strided destinations and hides the real descriptor/allocation bug.

## Queued And Out Of Scope
- AC-6 / AC-7 partition metadata expansion, official `partition_plan.json`, and official `partition_rejection.json`.
- Acceptance-driver hardening for tolerance-based pass/fail and sticky `--guest-trace`.
- Replay generalization beyond `partition0` and focused coverage for no-`zfh` / replay override surfaces outside the new memrefCopy repair coverage needed for this round.
- Immutable goal-tracker regeneration for AC-6 / AC-7.

## Success Criteria
- The guest runtime records allocation spans for explicit public-path buffers and only repairs a destination memref layout when the declared destination span is invalid for the registered allocation or has non-positive strides.
- A focused checked-in validation covers both the traced corrupt public-path destination descriptor and a legal strided `128x64` destination that must not be densified.
- A fresh sanctioned public vector rerun under a new artifact root progresses strictly beyond the Round 22 `trace6` stop while `scripts/verify_flashattn_rvv_kernel.py` still reports explicit reduction evidence on the regenerated noncausal artifact.
