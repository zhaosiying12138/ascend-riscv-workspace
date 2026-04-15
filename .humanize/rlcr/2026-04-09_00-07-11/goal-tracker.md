# Goal Tracker

<!--
This file tracks the ultimate goal, acceptance criteria, and plan evolution.
It prevents goal drift by maintaining a persistent anchor across all rounds.

RULES:
- IMMUTABLE SECTION: Do not modify after initialization
- MUTABLE SECTION: Update each round, but document all changes
- Every task must be in one of: Active, Completed, or Deferred
- Deferred items require explicit justification
-->

## IMMUTABLE SECTION
<!-- Do not modify after initialization -->

### Ultimate Goal

Build a first working path that takes the official Triton FlashAttention
forward kernel from `flash_attn/flash_attn_triton.py`, lowers it through
`triton-ascend` and `AscendNPU-IR`, explicitly passes through `HIVM`, and
produces a `RISCV64` backend with the `V` extension that can:

- run transparently through `qemu-riscv64` from Python
- show meaningful RVV code generation in FlashAttention hotspots
- preserve a vector-friendly lowering path through upstream dialects
- support future vectorized transcendental math lowering with scalar/libm
  fallback only where hardware support is currently absent
- provide a partitioned execution mechanism that can launch multiple
  `qemu-riscv64` instances, synchronize them, and move dependency data between
  them

The first delivery remains forward only and uses the official FlashAttention
Triton source unchanged as the kernel source of truth.

### Acceptance Criteria

Following TDD philosophy, each criterion includes positive and negative tests for deterministic verification.

- AC-1: The official FlashAttention forward lowering path reaches `HIVM`, then reaches RISCV64 LLVM IR and ELF through the `triton-ascend -> AscendNPU-IR` path.
  - Positive Tests (expected to PASS):
    - The official FlashAttention forward kernel emits `TTIR`.
    - The same path emits `HIVM` as an explicit artifact.
    - The emitted `HIVM` is lowered by `AscendNPU-IR` to LLVM dialect MLIR and LLVM IR carrying `riscv64-unknown-linux-gnu`, `target-cpu`, `target-features`, and `target-abi`.
    - The backend can generate `kernel.s`, `kernel.o`, and `kernel.elf` for a minimal accepted kernel path.
  - Negative Tests (expected to FAIL):
    - The path bypasses `HIVM`.
    - The path requires the Ascend NPU binary generation flow to continue.
    - The generated LLVM IR or ELF path lacks RISCV64 triple and RVV target metadata.

- AC-2: The RISCV64 path preserves a vector-friendly upstream lowering shape instead of scalarizing too early.
  - Positive Tests (expected to PASS):
    - `HIVM` / `HFusion` patterns lower into a pipeline built from upstream `LLVM`, `arith`, `math`, `scf`, `affine`, and `vector` dialects.
    - Intermediate IR inspection can show vector-friendly structure for accepted hotspot paths.
    - Unsupported transcendental math such as `exp2f` can be isolated behind scalar/libm fallback without forcing surrounding loops to become permanently scalar.
  - Negative Tests (expected to FAIL):
    - The RISCV path scalarizes `HIVM` / `HFusion` patterns immediately into plain scalar loops with no vector-friendly structure left.
    - Unsupported math ops force the entire hotspot path to remain scalar.
    - The implementation treats scalar libm fallback as the final design rather than a temporary substitution point for future vectorized math lowering.

- AC-3: The generated FlashAttention hotspot code uses RVV in a meaningful and reproducible way.
  - Positive Tests (expected to PASS):
    - FlashAttention hotspot symbols include `vsetvli`.
    - The hotspot includes vector loads and stores.
    - The hotspot includes vector arithmetic in `QK` / `PV` paths and vectorized reduction-style code in softmax-related paths.
    - RVV checks are symbol-scoped and fail if only scalar loops remain.
  - Negative Tests (expected to FAIL):
    - RVV instructions appear only in helper code or unrelated symbols.
    - Only scalar `flw` / `fadd.s` / `fsw` style loops appear in the FlashAttention hotspot.
    - RVV generation depends on accidental non-reproducible backend behavior.

- AC-4: Python execution of the official FlashAttention forward path automatically routes through `qemu-riscv64`.
  - Positive Tests (expected to PASS):
    - The public Python path keeps using the official FlashAttention Triton kernel.
    - The backend/runtime transparently compiles and runs through `qemu-riscv64`.
    - Cached artifacts can be reused for repeated accepted shapes.
  - Negative Tests (expected to FAIL):
    - The user must manually invoke QEMU.
    - The path depends on guest-side Python.
    - The path only emits artifacts and never actually executes them from Python.

- AC-5: The fixed forward acceptance matrix is numerically validated end to end.
  - Positive Tests (expected to PASS):
    - `bias=None`, `causal=False`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within tolerance.
    - `bias=None`, `causal=True`, `fp16`, `B=1`, `H=2`, `S=128`, `D=64` matches a host reference within tolerance.
    - Validation records `max_abs_err` and `max_rel_err` under `artifacts/`.
  - Negative Tests (expected to FAIL):
    - Validation is performed only on toy kernels.
    - The official kernel file is modified instead of used as-is.
    - Numerical success is claimed without host reference comparison.

## MUTABLE SECTION
<!-- Update each round with justification for changes -->

### Plan Version: 1 (Updated: Round 11)

#### Plan Evolution Log
<!-- Document any changes to the plan with justification -->
| Round | Change | Reason | Impact on AC |
|-------|--------|--------|--------------|
| 0 | Initial plan | - | - |
| 0 | Restarted RLCR with the latest `humanize` dev `codex-only` install and permanent `jq` availability | The previous local install relied on an ad hoc `jq` path, which caused `rlcr-stop-gate.sh` and validator tests to fail with infrastructure errors; the new install plus permanent `jq` removes the false auto-stop behavior | Improves loop reliability without changing AC scope |
| 0 | Codex review corrected the mutable tracker after `0057` normalization advanced the live frontier to `0059`, removed resolved infrastructure from current blockers and AC completion, and restored explicit AC-6 / AC-7 task mapping in the remaining work | The prior mutable state still pointed at `0057`, treated the resolved `jq` fix as AC-4 progress, and left partition/runtime scope under-tracked relative to `docs/plan.md` | Keeps the remaining work aligned with AC-1 through AC-7 despite the immutable setup omission |
| 1 | Codex review verified that regenerated `0059` now replays on the authoritative baseline and moved the live LLVM blocker to `0066-[Huawei][LLVM]-Fix-double-free-dead-alloc-and-store.patch` | Round 1 advanced the repository-order replay beyond `0059`, but the mutable tracker still named `0059` as the current blocker even though `apply_patches.sh` now fails later in `mlir/lib/Dialect/MemRef/Utils/MemRefUtils.cpp` | Keeps AC-1 / AC-3 mainline work anchored to the real next blocker |
| 2 | Codex review verified that adapted `0066` now replays on the authoritative baseline and moved the live LLVM blocker to `0067-[Backport][MLIR]-Fix-multiple-func-return-problem---114017.patch` while rejecting the narrowed Round 2 stop condition | Round 2 no longer fails in `MemRefUtils.cpp`, but `apply_patches.sh` still exits non-zero with live Bufferization merge conflicts and the mutable tracker was left anchored to `0066` even after the summary acknowledged `0067` | Keeps AC-1 / AC-3 mainline work aligned to the real frontier and preserves the directive to continue repository-order repair until replay is clean |
| 3 | Regenerated `0067` for the authoritative `b5cc...` baseline, restored clean repository-order replay, and moved the active mainline from patch repair to the first pinned `AscendNPU-IR` rebuild | `build-tools/apply_patches.sh` now exits `0`, so the remaining AC-1 / AC-3 work is no longer blocked on LLVM patch replay; the next real integration front is the authoritative CPU-runner toolchain build and its source-level API drift | Keeps the loop anchored to the first real pinned toolchain build instead of continuing to treat `0067` as the live blocker |
| 3 | Codex review kept Round 3 open after clean replay because the authoritative toolchain, official artifact bundle, and official acceptance path remained unfinished, and the then-current acceptance script could not emit the required compiler/runtime artifacts | Round 3 summary explicitly left the pinned build, default Python fix, official FlashAttention acceptance, RVV evidence, and partitioned official-path rerun for later; at that point, `scripts/run_flashattn_forward_acceptance.py` wrote only validation summaries and did not yet plumb `emit_artifacts_dir` to Triton | Keeps AC-1 through AC-7 anchored to executable acceptance work instead of treating toolchain preparation as completion |
| 3 | Cleared the stale CUDA blocker after rechecking the live default shell and confirmed the remaining round blockers are toolchain/configuration issues, not host CUDA availability | A direct `python` check on 2026-04-14 showed `torch.cuda.is_available() == True`; the earlier `False` result came from sandboxed review execution rather than the real shell used for repo work | Prevents host-tooling noise from displacing the real AC-1 / AC-4 blockers |
| 3 | Codex review verified that the official acceptance driver now injects `emit_artifacts_dir` per case, so the remaining gap is rerunning the official path and extending it to carry partition dependency/linkage metadata | `scripts/run_flashattn_forward_acceptance.py` now wraps `_fwd_kernel.run` inside `emit_case_artifacts`, but `artifacts/flashattn-forward/` is still empty and the script still exposes only worker/axis/arg-name partition controls | Keeps AC-1 through AC-7 focused on the still-missing official artifact, RVV, validation, and partition evidence instead of redoing already-landed plumbing |
| 4 | Extended the public FlashAttention acceptance driver to expose partition dependency/linkage metadata, so the remaining AC-6 work is the official-path rerun rather than missing driver surface area | `scripts/run_flashattn_forward_acceptance.py` now forwards `--partition-dependencies` and `--partition-linkages` into `TRITON_QEMU_PARTITION_DEPENDENCIES` / `TRITON_QEMU_PARTITION_LINKAGES`, and `python -m py_compile scripts/run_flashattn_forward_acceptance.py` passed | Removes a solved public-driver blocker and keeps the round anchored to real execution on the official path |
| 4 | Verified that `triton-ascend` editable install now configures against `LLVM_SYSPATH=/.../build/ascendnpu-ir-pinned`, but the build still fails because the pinned toolchain is missing `libMLIRDLTITransformOps.a` | `python -m pip install -e triton-ascend/python --no-build-isolation --no-deps` now gets past MLIR package discovery and writes fresh build files, but `ninja` stops with `missing and no known rule to make it` for `build/ascendnpu-ir-pinned/lib/libMLIRDLTITransformOps.a` | Collapses the default-Python blocker back onto the authoritative pinned build instead of treating it as an independent packaging mystery |
| 5 | Cleared the startup blockers on the official public path by rebuilding the pinned toolchain, restoring workspace-local `triton-ascend` imports in plain `python`, and reworking the RISCV guest launcher around TTAdapter ABI metadata | The official FlashAttention path now emits non-causal public artifacts through `kernel.elf` instead of stalling before execution, so the live frontier moved from setup to guest runtime validation | Advances AC-1, AC-4, and AC-5 from environment repair to executable artifact validation |
| 5 | Corrected the Round 5 runtime diagnosis and closed the real public-path blockers: TTAdapter visible-pointer ordering, cached guest-ELF execute bits, and host tensor readback flattening | Fresh traced guest runs showed the non-causal failure came first from a null V-side memref descriptor, then from `qemu-riscv64` silently exiting on cached `0644` guest ELFs, and finally from host byte readback using an unflattened `uint8` tensor view; fixing those three issues made the official public path complete for both accepted cases | Advances AC-1, AC-4, and AC-5 to authoritative artifact emission plus end-to-end accepted-case validation |
| 5 | Codex review re-opened the Round 5 mainline around the live RISCV path regression and moved verified import/runtime wins into Completed | The current `triton-ascend/third_party/ascend/backend/compiler.py` no longer keeps `stages["hivm"]` on the normal RISCV CPU path, the accepted artifact bundle lacks `kernel.hivm.mlir`, and `_fwd_kernel` disassembly still contains only limited RVV spill/reload/load/store activity; meanwhile plain `python` import and accepted `validation.json` runs are now verified facts | Re-aligns the tracker to the remaining AC-1/AC-3/AC-6 work instead of treating already-verified AC-4/AC-5 progress as still pending |
| 6 | Codex review kept Round 6 open after confirming that the round produced no implementation, rerun artifacts, or completed summary, and rejected the narrowed re-anchor as sufficient progress | `round-6-summary.md` is still the template, `git status` is clean, there is no post-`10969de` implementation commit, the live compiler still bypasses `HIVM` on the normal RISCV path, and the official artifact bundles remain unchanged from `artifacts/flashattn-forward-round5-orderfix-rerun3/` | Keeps AC-1, AC-2, AC-3, AC-6, and AC-7 anchored to the unresolved implementation work instead of treating the Round 6 contract write-up as delivery |
| 7 | Re-anchored the explicit-`HIVM` work around the real AscendNPU-IR blocker and restored the live public path to the last accepted TTAdapter route after validating the failure | A fresh explicit-`HIVM` rerun showed `ttir_to_hivm` is not a legal `AscendNPU-IR` handoff by itself, but a `named_ops=True` TTAdapter sidecar can be converted into legal `HIVM`; the remaining stop point is downstream, where `hivm_to_llvm.py` fails on `hivm.hir.get_block_idx` and published `bishengir-compile --enable-cpu-runner-after ...` aborts on the same CPU-runner boundary, so the live path was restored and revalidated under `artifacts/flashattn-forward-round7-recovery-rerun1/` | Keeps AC-1 anchored to the true `AscendNPU-IR` CPU-runner gap instead of continuing to treat Triton launcher/runtime wiring as the unresolved problem |
| 8 | Landed the missing Triton-kernel `HIVM` legalization slice in `AscendNPU-IR` and added a focused execution-engine regression, moving the blocker from illegal `HIVM` ops to downstream LLVM-IR cleanup | Round 8 extended `ConvertHIVMToUpstream` to cover `GetBlockIdxOp`, `MmadL1Op`, `VCmpOp`, `VCastOp`, and mixed `reinterpret_cast` load/store paths; the new `bishengir/test/ExecutionEngine/triton-hivm-slice.mlir` proves convert-to-upstream plus CPU-runner lowering with `wrapper-name=` reaches LLVM-dialect MLIR carrying RISCV target metadata, but the lowered output still retains residual `vector.transfer_*` / `builtin.unrealized_conversion_cast` and current post-lowering `mlir-translate` attempts still do not yield usable non-empty LLVM IR | Advances AC-1 and AC-2 by turning the named-op `HIVM` failure into a narrower CPU-runner tail cleanup issue without yet closing the official explicit-`HIVM` rerun |
| 9 | Fixed the RISCV CPU-runner tail on the focused explicit-`HIVM` slice and moved the remaining explicit-`HIVM` blocker forward to the official TTAdapter-to-HIVM handoff | Round 9 inserted `convert-vector-to-scf{target-rank=0}` into the real `lower-for-cpu-runner-pipeline`, added an LLVM-IR translation check to `bishengir/test/ExecutionEngine/triton-hivm-slice.mlir`, and verified `CHECK-CONVERT`, `CHECK-LOWER`, and `CHECK-LLVM` plus non-empty LLVM IR. The remaining official explicit-`HIVM` blocker is no longer the CPU-runner tail on the focused slice: `kernel.ttadapter.mlir` from `artifacts/flashattn-forward-round7-recovery-rerun1/noncausal/...` still fails earlier under `lower-hfusion-pipeline` / `convert-to-hivm-pipeline` on an illegal elementwise `linalg.generic` around `m_ij = tl.maximum(tl.max(qk, 1) * softmax_scale, lse_i)` | Advances AC-1 and AC-2 by closing the proven tail-cleanup gap while re-anchoring the remaining official explicit-`HIVM` work to the real front-half legalization failure |
| 9 | Codex review moved official RVV proof back to queued work and recorded the `convert-to-hivm-pipeline` crash on the front-half legalization blocker | Round 9 summary explicitly kept RVV hotspot proof queued until the explicit-`HIVM` public bundle exists again, but the mutable tracker still marked it as blocking. Fresh verification also showed that `--convert-to-hivm-pipeline='enable-triton-kernel-compile=true'` reports the same illegal `linalg.generic` and then segfaults, so the live blocker is the TTAdapter-to-HFusion/HIVM front half plus its crash path rather than RVV follow-up | Keeps the mainline focused on AC-1 / AC-2 front-half legalization and records the current robustness failure without changing overall AC scope |
| 10 | Legalized the official FlashAttention TTAdapter front half through the sanctioned `lower-hfusion -> convert-to-hivm` path, promoted the official-shaped replay into a repo-owned script, and hardened raw `convert-to-hivm` failure to exit cleanly | Round 10 added early `linalg.generic` conversion before Linalg-to-HFusion legality, extended named-op conversion to cover `arith.maxnumf` / `arith.minnumf` plus the `f32 -> f16` truncation generic on the `p = p.to(v.dtype)` path, and verified the official noncausal `kernel.ttadapter.mlir` now lowers to legal HFusion, converts to legal `kernel.hivm.mlir`, then continues through `lower-for-cpu-runner` and `mlir-translate` via `scripts/verify_flashattn_hivm_sidecar.py`, producing `artifacts/flashattn-hivm-sidecar-replay-round10/kernel.ll` at `273854` bytes with no residual `vector.transfer_*`, `builtin.unrealized_conversion_cast`, or `cf.br`. `ConvertHFusionToHIVM` now returns immediately after failed partial conversion, so raw TTAdapter input still diagnoses the illegal `linalg.generic` but exits `1` instead of segfaulting | Advances AC-1 and AC-2 on the accepted noncausal sidecar and clears the old crash path, but does not yet close front-half legalization across the full accepted matrix |
| 10-review | Codex review narrowed Round 10 front-half progress to the accepted noncausal artifact and restored the accepted causal mask legalization as the live blocker | Replaying `artifacts/flashattn-forward-round7-recovery-rerun1/causal/.../kernel.ttadapter.mlir` still fails under `--lower-hfusion-pipeline='enable-triton-kernel-compile=true'` on the causal-mask `linalg.generic` at `flash_attn_triton.py:188:46` (`arith.cmpi sge` into `tensor<128x128xi1>`), with a follow-on `arith.select` generic immediately after it on the same path | Keeps AC-1 / AC-2 aligned to the full accepted matrix before the explicit-`HIVM` public-path rerun resumes |
| 11 | Closed the accepted causal front-half legalization gap, rewired the live RISCV CPU path through the sanctioned explicit-`HIVM` route, and moved the live blocker from launcher ABI to user-mode QEMU execution of the non-empty explicit-`HIVM` kernel body | Round 11 added HFusion named-op legalization for the causal mask compare/select path, verified both accepted TTAdapter sidecars lower through `lower-hfusion -> convert-to-hivm -> lower-for-cpu-runner -> mlir-translate`, and reworked the explicit launcher metadata/runtime path. Fresh traced replays on the accepted noncausal artifact now reach `TRACE before-kernel`; `grid=0` returns cleanly with `TRACE after-kernel`, but `grid=1,1,1` and `grid=1,2,1` still crash `qemu-riscv64` after multiple `malloc` / `memrefCopy` helper calls. Follow-up replay experiments narrowed that crash further: the original `+zfh` executable path dies on scalar half-to-float conversion inside the explicit kernel body, while a no-`zfh` plus soft-fp prototype (`__extendhfsf2` / `__truncsfhf2`) advances execution past that point and into a later RVV-heavy region before user-mode QEMU still segfaults | Advances AC-1, AC-2, and AC-4 by clearing the sanctioned handoff and public-path wiring gaps while re-anchoring the remaining work to explicit-`HIVM` kernel-body/QEMU stability |
| 11-review | Codex review verified that both accepted TTAdapter sidecars are now green, but the official explicit-`HIVM` public reruns already exist and expose the live AC-4 / AC-5 blocker: large validation drift on the accepted matrix followed by a traced noncausal crash on the newer launcher path | Direct replay of `scripts/verify_flashattn_hivm_sidecar.py` on the accepted noncausal and causal `kernel.ttadapter.mlir` artifacts now emits legal `kernel.hivm.mlir`, lowered MLIR without forbidden patterns, and non-empty LLVM IR (`273854` and `341394` bytes). However `artifacts/flashattn-forward-round11-explicit-hivm-rerun2/{noncausal,causal}/validation.json` and `...rerun3/.../validation.json` already show large accepted-matrix errors (`max_abs_err` `0.638671875` / `3.396484375` and `0.75146484375` / `3.455078125`, `max_rel_err` `1.0` throughout), and the newer traced repro under `artifacts/flashattn-forward-round11-current-repro/noncausal/.../partition0_qemu_stderr.txt` now crashes after `TRACE before-kernel` instead of completing validation | Reopens AC-5 on the explicit-`HIVM` mainline, keeps AC-1 / AC-4 anchored to public-path correctness rather than sidecar-only progress, and records the sanctioned next step as productizing the no-`zfh` + soft-fp execution path |
| 12 | Productized the sanctioned no-`zfh` explicit-`HIVM` public path in the checked-in backend/runtime and reran the fresh accepted noncausal public bundle on that path | Both live compiler copies now derive guest `clang_march` from `target_features`, both live runtime copies inject checked-in `__extendhfsf2` / `__truncsfhf2` helpers when `zfh` is absent, and `python scripts/run_flashattn_forward_acceptance.py --artifact-dir artifacts/flashattn-forward-round12-nozfh-rerun1` now emits a fresh noncausal explicit-`HIVM` bundle with `target_features = +m,+a,+f,+d,+c,+v,+zvl128b` all the way through `kernel.elf` / `kernel.disasm` before failing in user-mode QEMU. A traced rerun under `artifacts/flashattn-forward-round12-nozfh-trace1/noncausal/.../partition0_qemu_stderr.txt` confirms the remaining crash is on the fresh checked-in path after `TRACE before-kernel`, two successful `memrefCopy` calls, and a later `TRACE malloc size=65600`; the fresh disassembly also contains linked `__extendhfsf2` / `__truncsfhf2` helper symbols and callsites | Satisfies the Round 12 productization goal and narrows the remaining blocker to a later explicit-`HIVM` kernel-body/QEMU failure on fresh public bundles instead of hardcoded `+zfh`, missing soft-fp builtins, or `/tmp`-only relinking |

#### Active Tasks
<!-- Mainline tasks only: each task must directly advance the current round objective and carry routing metadata -->
| Task | Target AC | Status | Tag | Owner | Notes |
|------|-----------|--------|-----|-------|-------|
| Stabilize the live explicit-`HIVM` public RISCV path on user-mode QEMU and recover passing accepted-matrix validation on both accepted cases | AC-1, AC-2, AC-4, AC-5 | in_progress | coding | claude | The checked-in no-`zfh` public path now emits fresh accepted noncausal bundles under `artifacts/flashattn-forward-round12-nozfh-rerun1/` and traced bundles under `artifacts/flashattn-forward-round12-nozfh-trace1/`, but the noncausal case still crashes in user-mode `qemu-riscv64` after two successful `memrefCopy` calls and a later `malloc`. The mainline is now later kernel-body/QEMU stability on the real accepted matrix, not compiler/link setup |
| Recover the remaining no-`zfh` public-path runtime failure, then resume the accepted causal rerun and restore passing validation on both accepted official cases | AC-1, AC-4, AC-5 | pending | coding | claude | Hardcoded `+zfh` and missing soft-fp builtins are no longer the blocker. The next step is to debug the later noncausal crash on the fresh checked-in path, then rerun the accepted causal case and recover `validation.json` on both cases |
| Preserve vector-friendly official-path lowering and upgrade RVV evidence from minimal spill/reload activity to symbol-scoped FlashAttention hotspot arithmetic/reduction proof | AC-2, AC-3 | pending | coding | claude | The accepted `_fwd_kernel` disassembly contains `vsetivli`, `vle64.v`, `vse64.v`, `vl2r.v`, and `vs2r.v`, but this follow-up stays queued until the explicit-`HIVM` public bundle exists again |
| Integrate the partitioned QEMU runtime into the official FlashAttention path and persist partition plans with accepted artifacts | AC-4, AC-6, AC-7 | pending | coding | claude | The public driver now exposes dependency/linkage metadata inputs; the remaining work is an official-path supported rerun plus negative-path rejection evidence |

### Blocking Side Issues
<!-- Only issues that directly block current mainline progress belong here -->
| Issue | Discovered Round | Blocking AC | Resolution Path |
|-------|-----------------|-------------|-----------------|
| The checked-in no-`zfh` explicit-`HIVM` public path now emits fresh accepted noncausal bundles, but user-mode `qemu-riscv64` still segfaults later in kernel execution after the second `memrefCopy` / trailing `malloc` on the traced fresh bundle | 12 | AC-1, AC-2, AC-4, AC-5 | Keep the checked-in no-`zfh` + soft-fp route as the sanctioned public path, debug the later kernel-body/QEMU failure on `artifacts/flashattn-forward-round12-nozfh-trace1/noncausal/...`, then resume the causal rerun and accepted-matrix validation loop |

### Queued Side Issues
<!-- Non-blocking issues stay queued and must NOT replace the round objective -->
| Issue | Discovered Round | Why Not Blocking | Revisit Trigger |
|-------|-----------------|------------------|-----------------|
| Official partitioned public-path validation and unsupported-mode rejection evidence are still absent | 4 | Partition artifacts are downstream of recovering a numerically correct single-instance explicit-`HIVM` public path; the accepted explicit bundles now exist, but they either fail validation or crash before a supported partition rerun can be trusted | Revisit after both accepted explicit-`HIVM` public bundles validate cleanly and the next round can focus on AC-6 and AC-7 |
| Official RVV hotspot proof is still insufficient: the accepted `_fwd_kernel` disassembly shows only `vsetivli`, `vle64.v`, `vse64.v`, `vl2r.v`, and `vs2r.v`, not symbol-scoped vector arithmetic/reduction in the FlashAttention hotspot | 5 | Explicit-`HIVM` public bundles now exist for both accepted cases, but they are not yet numerically correct or execution-stable, so RVV hotspot proof remains follow-up work rather than the current blocker | Revisit after the accepted explicit-`HIVM` public rerun is stable and `validation.json` passes again, then focus the next round on AC-3 |
| The immutable Goal Tracker section still omits AC-6 and AC-7, so full-alignment reviews must continue cross-checking `docs/plan.md` manually | 6 | The mutable section still tracks the remaining partition/runtime work, so this is documentation debt rather than an execution blocker | Revisit if the loop is restarted or the tracker is regenerated from the plan |

### Completed and Verified
<!-- Only move tasks here after Codex verification -->
| AC | Task | Completed Round | Verified Round | Evidence |
|----|------|-----------------|----------------|----------|
| AC-1, AC-3 | Shared LLVM preparation resolves `.deps/llvm-project-pinned` from `triton-ascend/cmake/llvm-hash.txt` to `b5cc222d7429fe6f18c787f633d5262fac2e676f` | 0 | 0 | `build-tools/prepare_llvm20_source.sh` now reads the `triton-ascend` hash, and direct verification showed `.deps/llvm-project-pinned` at `b5cc...` |
| AC-1, AC-3 | `0002`, `0015`, `0022`, `0050`, regenerated `0051`, empty `0056`, and normalized-empty `0057` now replay on the authoritative baseline; `0058` is reverse-applicable | 0 | 0 | `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` now skips `0057`, skips `0058`, and first fails in `0059` |
| AC-1, AC-3 | Regenerated `0059` now replays on the authoritative baseline and the first live blocker moves to `0066` in `mlir/lib/Dialect/MemRef/Utils/MemRefUtils.cpp` | 1 | 1 | Direct replay of `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` on Round 1 reset the pinned tree, skipped `0056` and `0057` as empty, skipped `0058` as reverse-applicable, and failed later with `Hunk #2 NOT MERGED at 188-192` while applying `0066` |
| AC-1, AC-3 | Adapted `0066` now replays on the authoritative baseline and the first live blocker moves to `0067` in the Bufferization multiple-return path | 2 | 2 | Direct replay of `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` on Round 2 reset the pinned tree, applied adapted `0066`, and then failed in `0067` with `NOT MERGED` hunks in `mlir/lib/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.cpp` and `mlir/lib/Dialect/Bufferization/Transforms/OneShotModuleBufferize.cpp` |
| AC-1, AC-3 | Regenerated `0067` now replays on the authoritative baseline and `build-tools/apply_patches.sh` exits `0` cleanly in repository order | 3 | 3 | Direct replay of `env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 build-tools/apply_patches.sh` on Round 3 reset `.deps/llvm-project-pinned`, applied `0067` plus later patches, and finished with `Finished applying patches` and exit code `0` |
| AC-1, AC-4, AC-5 | The official FlashAttention acceptance driver now injects per-case `emit_artifacts_dir` through `_fwd_kernel.run` without modifying `flash_attn/flash_attn_triton.py` | 3 | 3 | `scripts/run_flashattn_forward_acceptance.py` adds `emit_case_artifacts`, and direct wrapper smoke verified that it forwards `emit_artifacts_dir` and restores the original `run` entrypoint afterward |
| AC-4, AC-6, AC-7 | The public FlashAttention acceptance driver now exposes partition dependency/linkage metadata alongside per-case artifact emission | 4 | 4 | `scripts/run_flashattn_forward_acceptance.py` adds `--partition-dependencies` / `--partition-linkages`, forwards them into `TRITON_QEMU_PARTITION_DEPENDENCIES` / `TRITON_QEMU_PARTITION_LINKAGES`, and `python -m py_compile scripts/run_flashattn_forward_acceptance.py` passed |
| AC-4, AC-5 | Plain `python` now imports the workspace-local `triton-ascend` backend by default | 5 | 5 | A direct `python` check on 2026-04-15 imported `triton` from `/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/python/triton/__init__.py` and `triton.backends.ascend` from `/home/zhaosiying/codebase/compiler/ascend-riscv/triton-ascend/python/triton/backends/ascend/__init__.py` |
| AC-4, AC-5 | The official FlashAttention forward acceptance matrix now runs end to end from the public Python path for both accepted cases and records validation artifacts | 5 | 5 | `artifacts/flashattn-forward-round5-orderfix-rerun3/{noncausal,causal}/validation.json` record accepted-case results with `max_abs_err` `0.00048828125` and `0.0009765625`, both below the `docs/draft.md` suggested `1e-2` absolute-error threshold |
| AC-1, AC-2 | The official noncausal named-op TTAdapter artifact now replays through sanctioned HFusion/HIVM conversion and the proven CPU-runner tail into non-empty LLVM IR | 10 | 10 | `scripts/verify_flashattn_hivm_sidecar.py --input-ttadapter artifacts/flashattn-forward-round7-recovery-rerun1/noncausal/bebf87320b104e540c4cf9780709b57050f0d7a99b41c7c6ad1d350c4495c457/kernel.ttadapter.mlir --output-dir artifacts/flashattn-hivm-sidecar-replay-round10` emitted `kernel.lower_hfusion.mlir`, `kernel.hivm.mlir`, `kernel.lowered.mlir`, and `kernel.ll`; `summary.json` recorded `llvm_ir_bytes = 273854`, and direct checks found no `vector.transfer_*`, `builtin.unrealized_conversion_cast`, or `cf.br` in the lowered MLIR |
| AC-1, AC-2 | Both accepted official TTAdapter artifacts now replay through sanctioned HFusion/HIVM conversion and the proven CPU-runner tail into non-empty LLVM IR | 11 | 11 | Direct Codex review reran `scripts/verify_flashattn_hivm_sidecar.py` on `artifacts/flashattn-forward-round7-recovery-rerun1/noncausal/.../kernel.ttadapter.mlir` and `.../causal/.../kernel.ttadapter.mlir`, producing `/tmp/review-round11-sidecar-{noncausal,causal}/kernel.hivm.mlir`, lowered MLIR without `vector.transfer_*`, `builtin.unrealized_conversion_cast`, or `cf.br`, and LLVM IR sizes of `273854` and `341394` bytes |

### Explicitly Deferred
<!-- Items here require strong justification -->
| Task | Original AC | Deferred Since | Justification | When to Reconsider |
|------|-------------|----------------|---------------|-------------------|
