# Round 14 Contract

## Mainline Objective
Change the generated no-`zfh` explicit-`HIVM` public-path codegen/runtime interaction around the fresh noncausal `_fwd_kernel` spill/call block so `scripts/run_flashattn_forward_acceptance.py` can complete the accepted matrix and emit fresh official validation artifacts on the sanctioned public path.

## Target Acceptance Criteria
- AC-4
- AC-5

## Blocking Issues
- The checked-in no-`zfh` explicit-`HIVM` public path still crashes in user-mode QEMU on the fresh noncausal bundle, and host `gdb` now narrows the active crashing TB to guest `pc = 0x14296` in `_fwd_kernel`, around the `vle32.v` / `csrr vlenb` / `vs8r.v` spill region that precedes `__extendhfsf2` calls.
- The official acceptance driver only writes per-case `validation.json` files and the root `summary.json` after both accepted cases succeed, so the remaining noncausal crash is the true blocker on fresh public-path validation rather than artifact emission or replay tooling.

## Queued And Out Of Scope
- Symbol-scoped RVV arithmetic/reduction proof for AC-3.
- Official partitioned public-path validation, `partition_plan.json`, and unsupported-graph rejection evidence for AC-6 / AC-7.
- Replay-route generalization beyond `partition0` and focused regression hardening unless needed to land the crash fix safely in this round.

## Success Criteria
- The fresh no-`zfh` explicit-`HIVM` noncausal public case survives the current `pc = 0x14296` spill/call region and exits QEMU successfully.
- A fresh `python scripts/run_flashattn_forward_acceptance.py --artifact-dir <round14-dir>` run completes both accepted cases on the real public path and writes `noncausal/validation.json`, `causal/validation.json`, and the root `summary.json`.
- The fresh successful bundles still prove the sanctioned public path is in use by carrying explicit-`HIVM` artifacts and no-`zfh` RISCV target metadata.
