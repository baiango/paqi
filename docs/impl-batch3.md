# paqi implementation batch 3 — report

Worktree `../paqi-impl-3`, branch `impl/batch3`, base `b559ffa`.
All numbers below are measured on this machine with the level-3 release
binary and `--verify` (every file decoded bit-exact). Byte counts are
deterministic; wall-clock times are load-limited (five agents shared the
machine during most of the batch) and are only quoted where a decision
depended on them.

## Outcome

**Accepted: 1 of 10 (R21, a byte-identical performance change).**
The nine model changes did not reproduce their estimates on this base.
Verdicts use the batch's own per-item gates: adversarial total on the metric
the item names (`T15_NONE` for every raw-mode item), Kodak total must not
increase, and the gain must reach half the item estimate.

## Results

`adv Δ` / `Kodak Δ` are against 758,015 / 1,526,676.

| ID | title | status | T15 after | T15_NONE after | Kodak after | adv Δ | Kodak Δ | notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| R21 | Skip zero mixer inputs | ACCEPTED | 1,672,815 | 758,015 | 1,526,676 | 0 | 0 | outputs byte-identical; only loop bounds change |
| R22 | Full match×indirect gate | REVERTED | 1,675,635 | 760,269 | 1,528,861 | +2,254 | +2,185 | 16 gates fragment mixer training on 65 kpixel images |
| R23 | Slower low-bit mixer learning | REVERTED | 1,679,915 | 765,047 | 1,527,742 | +7,032 | +1,066 | low bits are not noise-dominated here |
| R24 | Channel-specific mixer rate | REVERTED | 1,684,966 | 766,463 | 1,530,278 | +8,448 | +3,602 | halved chroma rate hurts sharp chroma |
| R25 | Clamp context logits | REVERTED | 1,672,926 | 758,096 | 1,525,694 | +81 | −982 | Kodak improves, raw does not (gate −3,000) |
| R26 | Interpolated mixer APM | REVERTED | 1,678,396 | 755,510 | 1,546,450 | −2,505 | +19,774 | real raw gain, but uniform-in-p bins destroy photo extremes |
| R27 | Level-3 second mixer | REVERTED | 1,667,477 | 750,805 | 1,533,923 | −7,210 | +7,247 | largest gain; Kodak +0.47 % and time gate also missed |
| R28 | Nonuniform initial weights | REVERTED | 1,673,004 | 758,153 | 1,526,736 | +138 | +60 | neutral-to-worse; priors do not transfer |
| R29 | Deduplicate predictor bytes | REVERTED | 1,693,010 | 772,853 | 1,547,350 | +14,838 | +20,674 | duplicate experts carry independent confidence signal |
| R30 | Channel-specific predictor confidence | REVERTED | 1,670,827 | 761,696 | 1,526,115 | +3,681 | −561 | helps YCoCg/photo, fragments raw RGB |

### Final totals (accepted state, = base)

| set | bytes | vs base |
|---|---:|---:|
| T15 (default) | 1,672,815 | 0 (0.00 %) |
| T15_NONE (`--color none`) | 758,015 | 0 (0.00 %) |
| Kodak four | 1,526,676 | 0 (0.00 %) |

None of the item-sum targets (T15_NONE ≤ 727,015, full 696,015) is met: the
accepted item is performance-only by construction.

## What was measured, item by item

* **R21** – `Mixer` keeps a per-bit list of nonzero inputs; `predict`/`update`
  iterate only those. Zero inputs contribute nothing to the dot product and
  their weight delta is exactly zero, so bytes are unchanged (verified on all
  19 files and by a dense-vs-sparse unit test). Speed: the machine was too
  loaded for a reliable wall-clock A/B (the same baseline binary ranged
  9.7–21.5 s on kodim05), so no timing claim is made; the change removes about
  17 of 40 iterations per bit on this model (more at levels 1–2, where 13/6
  context models are disabled).
* **R22** – 2,254 B worse in raw mode, 2,185 B worse on Kodak. The 16-state
  gate splits each existing weight set's training budget by 4 on images with
  only 65,536 pixels.
* **R23** – +7,032 raw. The adversarial content is dominated by low-bit
  structure (subpixel stripes, FM screens) that does repeat, so halving the
  rate there costs more than the noise it avoids.
* **R24** – +8,448 raw, +3,602 Kodak. Chroma in these graphics is *sharper*
  than luma, the opposite of the photo prior the item assumes.
* **R25** – +81 raw, −982 Kodak. The clamp is nearly free but binds rarely
  on raw content; it fails the −3,000 raw gate.
* **R26** – Implemented with an identity-initialised map (a uniform 0.5 start
  discarded the mixer output entirely: that variant measured +8,262 raw and
  +22,699 Kodak). With identity init it gains 2,505 B raw but loses 19,774 B
  on Kodak. Cause: `j = pr >> 6` bins are uniform in probability, so
  everything above p≈0.992 collapses into the last slot; photos routinely
  code bits at 0.999+, the synthetic set does not.
* **R27** – The only item that beat its adversarial estimate (7,210 B raw,
  5,338 B default) and it was gated exactly as specified (level 3 only, header
  byte `data[23]` bit 0, levels 1–2 byte-identical). It was rejected because
  Kodak rose 7,247 B (+0.47 %) and the speed gate failed: user time on
  `lcd_subpixel_moire` went 1.40→2.06 s and 1.71→1.94 s (+13 % to +47 %);
  kodim05 wall time was unmeasurable under load (base 10.2/17.0/16.1 s vs
  12.8/12.8/27.2 s). Structural cost: a second 41-input dot product plus
  update per bit. If a future batch wants it, it needs a Kodak-safe gate
  (for example only when the first mixer is not saturated), not more tuning.
* **R28** – +138 raw, +60 Kodak: the halved priors and zero bias are within
  noise of uniform, so the item cannot pay for itself.
* **R29** – +14,838 raw, +20,674 Kodak. Removing a duplicate also removes its
  separately trained confidence table and mixer weight; those turn out to be
  the useful part, not redundancy.
* **R30** – The only model change that improved the shipped default
  (−1,988 B) and Kodak (−561 B), but raw mode rose 3,681 B, failing the
  item's own `T15_NONE` gate and the aggregate raw target.

## Files and symbols changed (accepted commits)

`166a85d R21` — `src/mixer.rs`: `Mixer.active`, `Mixer::set_inputs`,
`Mixer::predict`, `Mixer::update`, plus `sparse_inputs_match_dense`.

`0a3a5f4` (container v9) — `src/model.rs`: `Tuning.format_version`,
`Tuning::is_v9`; `src/codec.rs`: `VERSION = 9`, `MIN_VERSION = 8`,
`parse_header` version acceptance and `tuning.format_version = version`;
`tests/roundtrip.rs`: `version8_container_still_decodes`,
`unknown_container_version_is_rejected`.

No v9-only model semantic survived, so the gating hook is present but unused;
new streams are self-describing version 9 and version-8 containers still
decode (covered by a test that re-labels a legacy payload).

## Verification

* `cargo build --release`, `cargo test --release` (48 tests), `cargo fmt
  --check`, `cargo clippy --release --all-targets -- -D warnings`: all pass.
* T15 and K4 run with `--verify`: every file bit exact.
* T15_NONE run for every raw-mode item.
* Levels 1/2 were checked to be byte-identical to their own baselines for R27
  (the only level-gated item); no other accepted item touches them.

## Merge notes

* R21 is a pure loop-bound change; it composes with any other mixer work
  (the `active` list invalidates itself on every `set_inputs`).
* The v9 container bump is shared infrastructure. Other worktrees are likely
  to introduce the same `Tuning.format_version` field and version check;
  merge one copy, keep `MIN_VERSION = 8` and the `parse_header` overwrite,
  and keep the `data[23]` reserved byte allocation if R27 is ever revived.
* All rejected items were reverted with `git checkout -- .`; no dead code,
  header bits or tuning fields from them remain. The only residual is the
  unused `is_v9()` hook, kept deliberately for the next batch.
