# Round 3 Summary

## Work Completed
- Kept the clean authoritative replay from the earlier Round 3 work and continued the post-replay integration work instead of treating replay recovery as round completion.
- Patched the official acceptance driver in `scripts/run_flashattn_forward_acceptance.py` so each accepted case now wraps the official Triton `_fwd_kernel.run` entrypoint with a per-case `emit_artifacts_dir`, without modifying `flash_attn/flash_attn_triton.py`.
- Cleared the stale CUDA blocker after rechecking the live default shell: `torch.cuda.is_available()` is `True`; the earlier `False` report was a sandbox artifact from review tooling, not the real repo shell.
- Updated the mutable tracker so the live blockers are now the default-shell Triton selection problem and the still-incomplete authoritative pinned toolchain, not the already-fixed acceptance-script plumbing or the false CUDA report.
- Patched `AscendNPU-IR/build-tools/build.sh` so `--enable-cpu-runner` also enables the `clang` LLVM project. That change was committed inside the nested `AscendNPU-IR` repository as `2a44786` (`build-tools: enable clang for cpu-runner builds`).

## Files Changed
- `scripts/run_flashattn_forward_acceptance.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-3-summary.md`
- `AscendNPU-IR/build-tools/build.sh` (nested repo commit `2a44786`)

## Validation
- `bash -n AscendNPU-IR/build-tools/build.sh`
  - Result: passed after the `clang`-enablement patch.
- `python -m py_compile scripts/run_flashattn_forward_acceptance.py`
  - Result: passed.
- Python wrapper smoke for `emit_case_artifacts`
  - Result: confirmed the wrapper injects `emit_artifacts_dir` and restores the original `_fwd_kernel.run` function afterward.
- `python - <<'PY' ... import torch, triton ... PY`
  - Result: `/home/zhaosiying/anaconda3/envs/py312/bin/python`, `torch.cuda.is_available True`, `triton` still resolves `/home/zhaosiying/codebase/compiler/new_triton/...`, and `import triton.backends.ascend` still fails with `ModuleNotFoundError`.
- `cd AscendNPU-IR && env BISHENGIR_SKIP_TORCH_MLIR_PATCHES=1 ./build-tools/build.sh -o /home/zhaosiying/codebase/compiler/ascend-riscv/build/ascendnpu-ir-pinned --install-prefix /home/zhaosiying/codebase/compiler/ascend-riscv/install/ascendnpu-ir-pinned --enable-cpu-runner --apply-patches -r -j 12`
  - Result: re-applied patches cleanly, reconfigured the authoritative pinned build, and confirmed `clang project is enabled`.
- `ninja -C /home/zhaosiying/codebase/compiler/ascend-riscv/build/ascendnpu-ir-pinned -j4 mlir-opt clang`
  - Result: low-parallel targeted rebuild progresses through the Clang libraries without reproducing the immediate configure-time blocker, but `build/ascendnpu-ir-pinned/bin/mlir-opt` and `build/ascendnpu-ir-pinned/bin/clang` are still not present yet.
- Tool presence check
  - Result: `bishengir-opt`, `mlir-translate`, and `llc` resolve from `build/ascendnpu-ir-pinned/bin`; `mlir-opt` and `clang` do not yet.

## Remaining Items
- Finish the authoritative clang-enabled pinned rebuild until `build/ascendnpu-ir-pinned/bin/mlir-opt` and `build/ascendnpu-ir-pinned/bin/clang` exist, then verify all required tool paths from the pinned build/install roots.
- Replace the default-shell `triton` resolution so plain `python` imports the workspace-local `triton-ascend` backend and `import triton.backends.ascend` succeeds without per-command path overrides.
- Rerun the official FlashAttention acceptance path on the rebuilt authoritative tools so the newly-plumbed `emit_artifacts_dir` can actually emit `metadata.json`, `kernel.ttir.mlir`, `kernel.hivm.mlir`, `kernel.llvm.mlir`, `kernel.ll`, `kernel.s`, `kernel.o`, `kernel.elf`, and `validation.json`.
- After the official artifact path is live again, return to the queued RVV hotspot evidence and partitioned official-path validation work.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: `bitlesson-selector` still returns the template placeholder text instead of real lesson IDs, so no project lesson entry was added in this continuation.
