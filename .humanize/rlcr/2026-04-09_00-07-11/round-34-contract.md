# Round 34 Contract

## Mainline Objective

Capture and repair the exact dynamically failing
`__triton_riscv_extendhfsf2_bits` edge on the sanctioned width-4 public vector
path so the rerun no longer depends on the preserved `callerRa + 0xccul`
whole-block skip and can advance toward a semantically acceptable accepted
matrix without regressing honest RVV reduction proof.

## Target ACs

- AC-2: Preserve the repaired vector-friendly official lowering/runtime path
  while replacing the current non-semantic post-`0x15906` skip with an
  evidence-backed exact-edge repair on the fresh Round 33 causal baseline.
- AC-3: Keep the regenerated hotspot on the honest RVV proof path while
  carrying the sanctioned public rerun toward a complete accepted-matrix root
  instead of a frontier-only causal crash.

## Blocking Issues

- The fresh sanctioned baseline
  `artifacts/flashattn-forward-round33-rvv-rerun2/causal/3dedddf6bb817011dc8ed10ec8406eecd70babc3633195d27df7574a299a006b`
  still dies before root `summary.json`, and host replay now pins the live
  guest crash at `env->pc = 0x17e62 <__triton_riscv_extendhfsf2_bits>`.
- The preserved `callerRa + 0xccul` whole-block skip is still present in both
  the inlined wrapper path and the generated C fallback, so the sanctioned
  path still depends on a non-semantic bypass to reach the current frontier.
- The same preserved skip is already proven numerically unsafe: the completed
  noncausal case in
  `artifacts/flashattn-forward-round33-rvv-rerun2/noncausal/validation.json`
  records `max_abs_err = 22.390625` and `max_rel_err = Infinity`.
- The saved causal stderr still shows live memref-copy repair immediately
  before the later `malloc size=65600` frontier, so the next fix must capture
  concrete failing instruction/state inside or immediately after
  `__triton_riscv_extendhfsf2_bits` instead of assuming upstream corruption is
  solved.

## Queued Out Of Scope

- Full module-level
  `pytest -q triton-ascend/python/test/unit/runtime/test_driver.py` cleanup,
  unless one of the known queued failures becomes necessary to keep the live
  `__triton_riscv_extendhfsf2_bits` repair path stable this round.
- Additional hardening of source-shape-only wrapper/runtime tests beyond the
  focused coverage needed to freeze the exact Round 34 repair.

## Success Criteria

- The explicit guest trace or host replay surface captures the first failing
  instruction/state inside or immediately after
  `__triton_riscv_extendhfsf2_bits` on the fresh Round 33 causal leaf instead
  of stopping at the helper entry relocation alone.
- One checked-in repair lands on that exact edge and removes the need for the
  current `callerRa + 0xccul` whole-block skip from both the inlined wrapper
  path and the generated C fallback.
- A fresh rerun under `artifacts/flashattn-forward-round34-*` preserves honest
  RVV reduction evidence on the regenerated noncausal leaf and no longer shows
  the current Round 33 `22.390625 / Infinity` noncausal numeric blow-up.
- If the full accepted-matrix root still cannot complete this round, the new
  stop must be later and concretely evidenced than the current
  `env->pc = 0x17e62 <__triton_riscv_extendhfsf2_bits>` frontier, and it must
  do so without reintroducing the removed whole-block skip.
