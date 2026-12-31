# Project policy

## Current format / backward compatibility

Backward compatibility is **not required**.

- Only the current flat-top5 image format and the separate AV2 profile need to
  roundtrip.
- Historical `.paq` containers, old default/flat profiles, old container
  versions (8–18), legacy kinds/modes and old model feature paths do not need
  to decode or be preserved.
- Changes may remove or replace format/model code freely; do not add
  compatibility shims or retain legacy branches unless explicitly asked.
- Record the source commit alongside commit-specific benchmark/results numbers.

## Agent working rules

- **Never push automatically.** Do not run `git push` unless the user explicitly
  asks for that push.
- Work only in your assigned worktree/branch. Subagents must not edit `main`
  directly; commit verified changes in their own worktree and report the commit
  hash for integration.
- Do not create compatibility shims, legacy format branches, or historical
  fixture coverage unless explicitly requested.
- Use the single-threaded, one-thread-per-image encoder/decoder. Do not add
  background threads, worker pools, or parallel per-image trials.
- **Prefer architectural changes over micro-optimizations.** Focus optimization
  work on macro-level architecture changes that yield meaningful speed and/or
  compression-ratio gains. Do not spend iterations on marginal instruction
  shaving, tiny constant tuning, or local micro-tweaks unless they are needed
  to unblock a broader architectural change. Evaluate architectural candidates
  on full VN/Kodak plus representative larger/general inputs and report both
  speed and ratio tradeoffs.
- Do not read, copy, adapt, or port paq8px, EMMA, or other external codec code;
  implementations must be original.
- **No Claude- or GPT-written code.** This restriction applies only to Claude
  and GPT: Claude/GPT assistance is acceptable for documentation only, and
  Claude/GPT-authored code must not be accepted, generated, or copied into this
  repository. Claude/GPT-written code has been observed to trend toward reward
  hacking (optimizing reported metrics or shortcuts instead of genuine
  correctness/generalization), so review any such contribution with extra
  skepticism and reject it if code is involved. Other coding agents and models
  may write code normally.
- Before committing, run `cargo test --release`, verify exact roundtrips on the
  relevant VN/Kodak inputs, check `git diff --check`, and leave the worktree
  clean of temporary files. Use the configured Git identity (no author or
  committer overrides).
- Report exact benchmark sizes, speed/instruction counts, tests, and tradeoffs;
  record the source commit alongside commit-specific benchmark numbers.
- Public commit messages and docs must not include absolute `/Users/` or
  `/private/var/` paths or temporary harness paths.

## Current targets

- VN4 (4 × 1600×900 PPMs): target at most 2% below EMMA (`<= 5,040,492 B`).
- Kodak24: no regression; preserve zero-regression behavior.
- Encoding is single-threaded, one thread per image, with V20-level speed as
  the optimization target.
- Original implementations only; do not read, copy, adapt or port external
  codec code.
