# Round 21 Contract

## Mainline Objective
Repair the official RVV softmax reduction path on the sanctioned public vector workflow by adding an official-shaped execution-engine regression and landing a RISC-V lowering change that preserves the `vreduce <max>` / `<sum>` hotspot as real vector reductions before `ConvertLinalgToAffineLoopsPass` can scalarize it.

## Target Acceptance Criteria
- AC-2: Preserve a vector-friendly lowering shape for the official softmax reduction on the sanctioned public vector path instead of collapsing into scalar affine / LLVM loop-select code.
- AC-3: Recover a truthful official RVV proof path by making the fresh public vector artifact show genuine reduction-style RVV code in the softmax hotspot.

## True Blocking Issues
- The live RISC-V vector branch still runs `createConvertLinalgToAffineLoopsPass()` before any official-shaped reduction-preserving rewrite, so the public `hivm.hir.vreduce <max>` / `<sum>` path scalarizes before RVV codegen can see it.
- There is no focused checked-in official-shaped regression for the `vreduce -> scalar affine.for` failure, so the real reduction-loss boundary is only guarded by a heavyweight public artifact replay.
- Even after the reduction path is repaired, the sanctioned width-4 public rerun still has to survive long enough to emit a fresh vector artifact rather than stopping after noncausal.

## Queued And Out Of Scope
- AC-6 / AC-7 partition-surface expansion, official `partition_plan.json`, and official `partition_rejection.json`.
- Acceptance-driver tolerance enforcement, sticky `--guest-trace`, replay generalization beyond `partition0`, and focused coverage for no-`zfh` / replay override surfaces.
- Immutable goal-tracker regeneration for AC-6 / AC-7.

## Success Criteria
- A new official-shaped execution-engine regression fails if `vreduce <max>` / `<sum>` becomes scalar `affine.for` + scalar `arith.maxnumf` / `arith.addf`, and it fails if full lowering regresses back to scalar load/select/store style code.
- The RISC-V vector lowering path is changed so the official-shaped reduction survives into vector-preserving upstream IR and the final LLVM / RVV path shows real vector reduction operators instead of the old scalarized hotspot.
- A fresh sanctioned public vector artifact is regenerated and `rvv-proof.json` reports honest reduction evidence on the repaired hotspot; if the rerun still halts after noncausal, the remaining blocker is narrowed to that runtime stop rather than the old scalarization boundary.
