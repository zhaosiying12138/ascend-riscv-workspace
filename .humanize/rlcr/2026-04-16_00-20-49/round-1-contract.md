# Round 1 Contract

## Mainline Objective
Re-anchor the sanctioned public explicit-HIVM/RVV execution path on a fresh official artifact set, localize the current semantic corruption on the live ELF, and land one checked-in runtime narrowing that reduces or removes brittle exact-address rewrite dependence without regressing the existing RVV hotspot proof.

## Target Acceptance Criteria
- AC-2
- AC-3

## Blocking Issues
- The live public RVV path still depends on brittle exact-address guest rewrite and bypass logic, so current correctness can hinge on one historical ELF layout instead of present runtime state.
- The latest checked ordered-partition public rerun completes both accepted cases but still fails tolerance, so the semantic corruption must be localized on a fresh artifact set before any correctness claim is credible.

## Queued And Out Of Scope
- Full runtime-module validation beyond the focused partition/runtime subset.
- Generalizing the replay tool beyond its current single-partition debug assumptions.
- Repairing the immutable tracker section drift from Round 0.
- Reopening already-verified artifact emission, public entrypoint plumbing, partition metadata, malformed-metadata rejection, or forward-only scope except as required revalidation after a runtime change.

## Success Criteria
- A fresh traced official public rerun exists for both accepted shapes and records root summary data plus case-local validation and guest trace evidence.
- The current failing semantic site is re-anchored on the fresh ELF/artifacts rather than historical address guesses.
- At least one checked-in runtime change narrows, guards, or removes a brittle exact-address rewrite path based on current evidence.
- Post-change validation includes the public acceptance entrypoint test file, a fresh RVV verifier pass on the noncausal leaf, and the focused partition/runtime subset if runtime code changed.
- The round summary states clearly whether correctness materially improved, stayed flat, or regressed.
