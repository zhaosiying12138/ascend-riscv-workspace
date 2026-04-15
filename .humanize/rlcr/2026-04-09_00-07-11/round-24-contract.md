# Round 24 Contract

## Mainline Objective
Instrument and fix the second-head post-`malloc size=65600` scratch-buffer misuse on the sanctioned width-4 public vector path so the official public rerun advances past the current Round 23 `noncausal` stop without regressing the repaired RVV reduction evidence.

## Target Acceptance Criteria
- AC-2: The sanctioned public vector path keeps the repaired vector-friendly softmax reduction shape while tracing and fixing the real later scratch-buffer consumer instead of falling back to new layout heuristics or synthetic TLS workarounds.
- AC-3: A fresh official public noncausal vector artifact still carries genuine reduction-style RVV evidence and progresses strictly beyond the Round 23 `trace4` second-head crash point.

## True Blocking Issues
- The sanctioned width-4 public vector rerun still dies during `noncausal`, so there is still no fresh `causal/` directory or root `summary.json` for the vector workflow.
- The current checked-in tracing narrows the live crash to a later second-head path immediately after `malloc size=65600`, but it still does not identify which descriptor or first write consumes that scratch allocation incorrectly.

## Queued And Out Of Scope
- AC-6 / AC-7 partition metadata expansion, official `partition_plan.json`, and official `partition_rejection.json`.
- Acceptance-driver hardening for tolerance-based pass/fail and sticky `--guest-trace`.
- Replay generalization beyond `partition0` and broader coverage outside the new second-head scratch fix.
- Immutable goal-tracker regeneration for AC-6 / AC-7.

## Success Criteria
- The explicit guest trace records enough post-`malloc size=65600` allocation-consumer context to identify the first descriptor or write site that misuses the fresh scratch region on the sanctioned replay path.
- A checked-in runtime fix clears that traced second-head misuse without regressing the preserved legal strided Out copy or the Round 21 RVV reduction evidence.
- A fresh sanctioned public vector rerun under a new artifact root progresses strictly beyond the Round 23 `trace4` stop while `scripts/verify_flashattn_rvv_kernel.py` still reports explicit reduction evidence on the regenerated noncausal artifact.
