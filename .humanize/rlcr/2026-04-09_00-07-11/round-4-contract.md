# Round 4 Contract

Mainline Objective:
Restore the public official FlashAttention forward baseline end-to-end by finishing the pinned CPU toolchain, making plain `python` resolve the workspace-local `triton-ascend` package, and rerunning the accepted official forward cases with artifact emission enabled.

Target ACs:
- AC-4
- AC-5

Blocking Side Issues In Scope:
- The authoritative pinned toolchain is still incomplete: `build/ascendnpu-ir-pinned/bin` does not yet provide `mlir-opt` and `clang`.
- Plain `python` still imports `triton` from `/home/zhaosiying/codebase/compiler/new_triton/...` and cannot resolve `triton.backends.ascend`.
- The official forward acceptance path cannot be considered restored until the rerun proves that the already-landed artifact plumbing actually emits the required non-smoke bundle from the public path.

Queued Side Issues Out Of Scope:
- Official RVV hotspot proof remains queued until the non-smoke official artifact bundle exists for the accepted forward cases.
- Official dependency-aware partition validation and unsupported partition rejection remain queued until the basic public-path acceptance rerun succeeds from plain `python`.
- Any host-environment-only discrepancies discovered inside sandboxed review tooling are informational unless reproduced from the live implementation shell.

Round Success Criteria:
- The pinned build/install roots contain executable `bishengir-opt`, `mlir-opt`, `mlir-translate`, `llc`, and `clang`, and their resolved paths are verified from the authoritative toolchain.
- Plain `python` imports the workspace-local `triton-ascend` package and `import triton.backends.ascend` succeeds without per-command path overrides.
- `scripts/run_flashattn_forward_acceptance.py` reruns the official non-causal and causal forward cases from the public path and emits a non-smoke bundle containing `metadata.json`, `kernel.ttir.mlir`, `kernel.hivm.mlir`, `kernel.llvm.mlir`, `kernel.ll`, `kernel.s`, `kernel.o`, `kernel.elf`, and per-case `validation.json`.
