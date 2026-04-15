# Round 13 Summary

## Work Completed
- Added sanctioned public-path QEMU override surfaces in the live `triton-ascend` CPU backend so Round 13 debugging no longer depends on one-off shell commands: `TRITON_QEMU_EXECUTABLE`, `TRITON_QEMU_CPU`, and `TRITON_QEMU_SYSROOT` now flow into CPUOptions and packed metadata.
- Added repo-native replay tooling in `scripts/replay_qemu_artifact.py` so a failed public explicit-`HIVM` artifact bundle can be re-run directly from `kernel.elf`, `partition0_qemu_meta.bin`, and staged tensor buffers with optional QEMU executable / CPU overrides.
- Extended the official acceptance driver surface in `scripts/run_flashattn_forward_acceptance.py` with `--qemu-executable`, `--qemu-cpu`, `--qemu-sysroot`, and `--guest-trace` so the real public entrypoint can drive the same sanctioned replay/debug controls.
- Narrowed the fresh noncausal no-`zfh` crash from a generic later kernel-body failure to a specific guest TB start: host `gdb` on the local `qemu-riscv64` build now reports the crashing translation block starts at guest `pc = 0x14296` in `_fwd_kernel`, in the region around `vle32.v`, `csrr vlenb`, and whole-register spill code (`vs8r.v`).
- Verified that the crash is not confined to one ad hoc QEMU launch recipe: repo-native replay reproduces the same fresh noncausal failure on the default local QEMU path, and replay with `/usr/bin/qemu-riscv64-static -cpu rv64,v=true,vlen=128,elen=64` reaches the same crash region.

## Files Changed
- `triton-ascend/third_party/ascend/backend/compiler.py`
- `triton-ascend/third_party/ascend/backend/cpu_driver.py`
- `scripts/run_flashattn_forward_acceptance.py`
- `scripts/replay_qemu_artifact.py`
- `.humanize/rlcr/2026-04-09_00-07-11/goal-tracker.md`
- `.humanize/rlcr/2026-04-09_00-07-11/round-13-summary.md`

## Validation
- `python -m py_compile scripts/run_flashattn_forward_acceptance.py scripts/replay_qemu_artifact.py triton-ascend/third_party/ascend/backend/compiler.py triton-ascend/third_party/ascend/backend/cpu_driver.py`
  - Passed.
- `python scripts/replay_qemu_artifact.py --artifact-dir artifacts/flashattn-forward-round12-nozfh-trace1/noncausal/1c6a7aa877b3b44c76a1152b591177f9ade0a29baa5fbd8a9f60282edc2c6752 --timeout 10`
  - Reproduced the fresh public noncausal failure with the same `TRACE before-kernel` -> two `memrefCopy` calls -> trailing `malloc size=65600` pattern.
- `python scripts/replay_qemu_artifact.py --artifact-dir artifacts/flashattn-forward-round12-nozfh-trace1/noncausal/1c6a7aa877b3b44c76a1152b591177f9ade0a29baa5fbd8a9f60282edc2c6752 --qemu-executable /usr/bin/qemu-riscv64-static --qemu-cpu 'rv64,v=true,vlen=128,elen=64' --timeout 10`
  - Reproduced the same traced crash region on the static QEMU path.
- `gdb -q -batch ... --args qemu-riscv64 -L /usr/riscv64-linux-gnu <fresh-kernel.elf> <meta/args...>`
  - Confirmed the local QEMU crash is in host `code_gen_buffer()` and that the active guest TB starts at `pc = 0x14296`.
- Manual QEMU CPU/model probes on the fresh noncausal bundle
  - `max`, `tt-ascalon`, explicit `vlen=128/elen=64`, and `-one-insn-per-tb` variants did not eliminate the crash.
- Manual `zvl64b` recompile probe
  - Rebuilding the fresh bundle with `target_features = +m,+a,+f,+d,+c,+v,+zvl64b` changed the ELF hash but could not be run under current user-mode QEMU because both local and static QEMU reject `VLEN=64` for vector emulation.

## Remaining Items
- Change the generated kernel/QEMU interaction around the `pc = 0x14296` `_fwd_kernel` region so the fresh noncausal public explicit-`HIVM` case completes without `SIGSEGV`.
- Re-run `scripts/run_flashattn_forward_acceptance.py` to completion on a fresh Round 13 artifact root and recover `noncausal/validation.json`, `causal/validation.json`, and the root `summary.json`.
- Only after accepted-matrix execution is stable again, resume queued RVV hotspot proof and partition/rejection evidence for AC-3 / AC-6 / AC-7.

## BitLesson Delta
- Action: none
- Lesson ID(s): NONE
- Notes: The selector still did not yield a concrete lesson beyond `NONE`, so this round focused on productizing QEMU replay/debug tooling and tightening the live crash boundary instead of adding or revising a BitLesson entry.
