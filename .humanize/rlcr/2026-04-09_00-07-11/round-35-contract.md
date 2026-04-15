# Round 35 Contract

## Mainline Objective

Capture and repair the exact dynamically failing `0x15b06: vse32.v v8, (s4)`
edge on the sanctioned width-4 public vector path so the rerun can recover the
lost `causal/` reachability without restoring the removed broad helper skips
and without regressing honest RVV reduction proof.

## Target ACs

- AC-2: Preserve the repaired vector-friendly official lowering/runtime path
  while replacing the current real vector-store crash with an evidence-backed
  exact-edge repair on the fresh Round 34 noncausal baseline.
- AC-3: Keep the regenerated hotspot on the honest RVV proof path while
  carrying the sanctioned public rerun back toward a complete accepted-matrix
  root instead of a frontier-only noncausal crash.

## Blocking Issues

- The fresh sanctioned baseline
  `artifacts/flashattn-forward-round34-rvv-rerun3/noncausal/03422ce104de44a55d2d8ac64f0c545e0a2c974ba0bab939df509e61fad6aa25`
  still dies before `causal/` or root `summary.json`, and host replay now pins
  the live guest crash at `env->pc = 0x15b06`, the first
  `vse32.v v8, (s4)` in the post-`0x1585e` next-head vector store block.
- The host-side stack for the same replay now lands in QEMU
  `vector_helper.c` / `store_atom_4(...)`, so the next repair must instrument
  or constrain the real `s4`-backed vector store edge instead of returning to
  wrapper-entry or helper-entry theories.
- Round 34 intentionally removed the old `callerRa + 0xccul` whole-block skip
  and the later `callerRa + 0x28ul` collapse from the sanctioned path; those
  broad resume jumps must stay removed while the new exact-edge repair is
  developed.
- Round 34 also regressed accepted-matrix reachability from Round 33’s fresh
  `causal/` leaf back to `noncausal/` only, so the next repair must recover
  forward progress on the public rerun rather than merely re-localizing the
  same noncausal stop.

## Queued Out Of Scope

- AC-5 hardening in `scripts/run_flashattn_forward_acceptance.py` remains
  required plan work, but it will not replace the Round 35 mainline objective
  unless the sanctioned rerun root becomes whole this round.
- AC-6 / AC-7 partition metadata and deterministic rejection artifacts remain
  required plan work, but they stay queued for this round because the live
  `0x15b06` crash still blocks the sanctioned width-4 baseline they depend on.
- Full module-level
  `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` cleanup and
  extra behavior-level coverage for the no-`zfh` launcher path remain queued
  unless one of those failures directly blocks the `0x15b06` investigation.

## Success Criteria

- The explicit guest trace or host replay surface captures the exact failing
  state at the `0x15b06: vse32.v v8, (s4)` edge, including the live `s4`
  target, tracked allocation/span metadata, and enough stored-lane context to
  explain why QEMU faults there.
- One checked-in repair lands on that exact edge and keeps the removed broad
  helper skips removed from both the sanctioned wrapper path and the generated
  C fallback.
- A fresh rerun under `artifacts/flashattn-forward-round35-*` preserves honest
  RVV reduction evidence on the regenerated noncausal leaf and at least
  recovers Round 33’s `causal/` reachability; the ideal outcome is a complete
  accepted-matrix root with `noncausal/`, `causal/`, and root `summary.json`.
- If the full accepted-matrix root still cannot complete this round, the new
  stop must be later and concretely evidenced than the current
  `env->pc = 0x15b06` vector-store frontier, and it must do so without
  restoring the removed broad helper skips.
