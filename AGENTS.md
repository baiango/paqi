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
- **Higher compression ratio with minimal speed loss; some work should optimize
  speed.** Focus on macro-level architecture changes that yield meaningful ratio
  gains at low speed cost, while maintaining separate regression-free
  speed-optimization tracks when useful. Do not spend iterations on marginal
  instruction shaving, tiny constant tuning, or local micro-tweaks unless they
  unblock a broader architectural change or are part of a clearly measured
  speed-optimization increment. Evaluate candidates on full VN/Kodak plus
  representative larger/general inputs and report both speed and ratio
  tradeoffs.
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
- **Cross-target test compilation is required.** Before committing or
  reporting an increment, do not stop at building libraries/binaries for other
  targets—compile the test targets too. Alongside host `cargo test --release`,
  run cross-target test-target checks such as
  `cargo check --release --tests --target x86_64-pc-windows-gnu` and
  `cargo check --release --tests --target x86_64-unknown-linux-gnu` (or the
  equivalent `cargo test --no-run --target ...`), plus strict
  encoder-only/decoder-only feature checks on the host and cross targets. This
  catches `cfg`-gated test mismatches and API drift that library/bin checks
  miss.
- Before committing, run `cargo test --release`, verify exact roundtrips on the
  relevant VN/Kodak inputs, check `git diff --check`, and leave the worktree
  clean of temporary files. Use the configured Git identity (no author or
  committer overrides).
- Report exact benchmark sizes, speed/instruction counts, host tests,
  cross-target test compilation status, strict feature checks, and tradeoffs;
  record the source commit alongside commit-specific benchmark numbers.
- Public commit messages and docs must not include absolute `/Users/` or
  `/private/var/` paths or temporary harness paths.

## Subagent exploration tracks

When running parallel architecture exploration, use ten distinct,
non-overlapping tracks in separate worktrees:

1. **Predictor/solver architecture** — tile feature selection,
   normal-equation weighting/decay, pooling, and solver cadence.
2. **AVX2/performance architecture** — ratio-neutral x86-64 kernel, fused
   RM/update, and memory-layout speedups with cross-platform stream parity.
3. **Adaptive configuration** — self-describing header/menu selection of
   existing predictor/solver/table options with minimal decode cost.
4. **Adaptive predictors** — lightweight causal online predictors and
   error-feedback structures with low overhead.
5. **Context/mixer architecture** — mixer topology, intermediate/output
   partitioning and gating, and probability-model architecture.
6. **Color/channel architecture** — reversible color decorrelation and
   channel order/traversal policies.
7. **Structural/region modes** — coarse region/tile/row fallback modes with
   safe fallback for natural images.
8. **Counter/context state architecture** — adaptive counter update/state
   machines and causal local-error context estimators.
9. **Decode-speed architecture** — decode-only state hoisting, cache/prefetch,
   arithmetic-coder and mixer/RM dependency reductions with exact stream
   parity.
10. **AArch64 NEON/performance architecture** — ratio-neutral NEON kernel,
    fused RM/update, and memory-layout speedups with cross-platform stream
    parity.

Each track must be timeboxed, screen candidates quickly, preserve deterministic
cross-platform lossless behavior and strict feature builds, and commit only
verified increments (or report a clear negative result with measurements).

## Main-agent follow-up cadence

- Treat subagents as event-driven, one-shot workers: once an agent returns its
  report, review it, integrate or reject the result, and send its next bounded
  prompt from the updated main commit immediately—do not wait for a user
  prompt or a fixed timer.
- In addition to event-driven follow-ups, keep a harness automation or automated
  timer running while exploring (for example, every 30 minutes for the active
  exploration window). Each timer firing should review subagent/worktree
  status, integrate verified results, and dispatch next bounded prompts for
  any idle tracks from the updated main commit. Only remain quiet when every
  track is actively working and nothing is queued for integration.
- Keep a pre-written backlog of distinct hypotheses per track so idle slots can
  be restarted without a gap. Always keep every track working: if the current
  hypothesis is exhausted or negative, dispatch the next concrete bounded
  investigation (new architecture hypothesis, deeper profiling, broader
  validation/benchmarking, or a measured negative-result follow-up) rather
  than leaving the slot idle.
- Do not interrupt a running agent inside its timebox unless it is clearly
  stuck or has produced a clear negative result. When a progress check is
  needed, check roughly every 30–45 minutes; enforce a 60–120 minute timebox
  per bounded spike.
- Every follow-up prompt must state the current main commit, latest VN/Kodak
  sizes and margins, one concrete architecture hypothesis, all constraints,
  the fast-screen protocol, verification requirements, and the report format.
- Serialize integration reviews and heavy remote benchmarks. Never dispatch
  overlapping hypotheses to two agents.
- If a subagent ends without a usable report, re-prompt the same session for
  the missing report before starting a replacement agent.
- Performance-focused agents/tracks (AVX2, AArch64 NEON, decode-speed, and any
  speed-only increment) must record deterministic instruction counts (e.g.,
  retired-instruction/PMU counts or callgrind refs) and paired timing/cycle
  measurements against the stated base commit for each affected representative
  stream and unchanged control, together with the measurement method and tool.
  Instruction-count reductions and wall-time improvements must be reported
  separately; do not claim a speedup from instructions alone when paired wall
  time regresses or is neutral.

## Current targets

- VN4 (4 × 1600×900 PPMs): target at most 2% below EMMA (`<= 5,040,492 B`).
- Kodak24: no regression; preserve zero-regression behavior.
- Encoding is single-threaded, one thread per image, with V20-level speed as
  the optimization target.
- Original implementations only; do not read, copy, adapt or port external
  codec code.
