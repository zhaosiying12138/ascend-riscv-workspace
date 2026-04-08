# Round 0 Contract

Mainline Objective:
Normalize the authoritative LLVM patch stack past `0057` on `b5cc222d7429fe6f18c787f633d5262fac2e676f` so the shared toolchain frontier moves forward again on the restarted RLCR loop.

Target ACs:
- AC-1
- AC-3

Blocking Side Issues In Scope:
- `humanize` codex-only stop/gate stability had to be repaired first because missing `jq` caused infrastructure failures that looked like auto-stops.
- The current authoritative repository-order replay first fails in `0057`, so this patch is in scope.

Queued Side Issues Out Of Scope:
- Default Python still imports external `new_triton`.
- Official FlashAttention accepted-run artifacts are still absent.
- Partition runtime is still only a standalone smoke path.

Round Success Criteria:
- The new RLCR loop metadata is initialized correctly.
- `0057` is reduced to the real non-upstream hunks on top of the authoritative prefix.
- The authoritative repository-order replay moves beyond `0057`, or the exact next blocker after `0057` is identified with file-level evidence.
