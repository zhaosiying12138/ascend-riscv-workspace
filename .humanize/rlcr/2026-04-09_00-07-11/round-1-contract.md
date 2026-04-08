# Round 1 Contract

Mainline Objective:
Adapt the authoritative LLVM patch stack at `0059` on `b5cc222d7429fe6f18c787f633d5262fac2e676f` and advance the repository-order replay beyond `0059`.

Target ACs:
- AC-1
- AC-3

Blocking Side Issues In Scope:
- The authoritative repository-order replay now first fails in `0059-[Huawei]-Fix-testcases-readd-addArgumentMaterialization.patch`.
- The default Python import problem is still real but remains out of scope until the authoritative toolchain is rebuilt.

Queued Side Issues Out Of Scope:
- Default Python still imports external `new_triton`.
- Official FlashAttention accepted-run artifacts are still absent.
- Partition runtime is still only a standalone smoke path.

Round Success Criteria:
- `0059` is reduced to the real non-upstream hunks on the authoritative prefix.
- `build-tools/apply_patches.sh` advances beyond `0059`, or the exact next blocker after `0059` is identified with file-level evidence.
