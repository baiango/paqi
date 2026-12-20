# paqi implementation batch 3 — report (round 4, R21–R30)

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`,
branch `r3/batch2`, base `3eaaaf0` (accepted batch 2 on `7f71f9b`).
All 24 acceptance encodes print `verify  ok, bit exact`; `cargo test --release`
passes (51 lib + 41 integration tests). One unconditional v13 encode path;
legacy v8–v12 decode/encode unchanged.

## Outcome

**Accepted: 1 of 10 — R21.** Seven items were implemented, measured and
reverted per the half-estimate gate; two were skipped on a reverted dependency.

| set | batch-2 baseline | final (R21) | delta |
| --- | ---: | ---: | ---: |
| Round-4 adversarial 15 | 639,950 B | **499,734 B** | **−140,216 B (−21.91%)** |
| Round-2 controls 5 | 385,861 B | **385,861 B** | 0 |
| Kodak K4 | 1,515,904 B | **1,515,904 B** | 0 |
| `kodim05` encode instr | ~33.925 G | **33.699–33.701 G** (two runs) | −~0.225 G |
| peak RSS | ~115.9 MB | 115.87 MB | 0 |

Against the original round-4 baseline (adv 1,286,529 B, controls 386,774 B,
Kodak 1,523,338 B): adversarial **−786,795 B (−61.16%)**, controls −913 B,
Kodak −7,434 B. Ceiling 33,930,094,955 instructions: final ~33.70 G leaves
~230 M instructions headroom.

## Per-item table

Status `ACCEPTED`, `REVERTED` or `SKIPPED`. `adv/ctl/kodak/instr` are the
accepted state after the item (unchanged for reverted/skipped items); measured
trial values are in notes.

| ID | title | status | adv | ctl | kodak | instr | notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R21 | within-row multi-period candidate revalidation | ACCEPTED | 499,734 | 385,861 | 1,515,904 | 33.70G | −140,216 adv: multi_period 130,982→21,344 (−83.7%), period_switch 46,311→16,862, block_shear −316, cluster_jitter −448, block_permute −365; controls/Kodak exact; exact-prefix + R19-margin re-rank at x=16..240; prefix sums replace per-byte row fast/slow updates (net −225 M instr) |
| R22 | independent lag scores in four 64-column banks | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial col_outlier 51,793→30,904 (−20,889, 40.3%, passes item 40% test) but below half-estimate gate −32,150; trial adv ~478.8k; Kodak +482 (1,516,386); cross-bank boundary residual and bank overfit |
| R23 | causal 2D reference vectors `(q,s)` per bank, slots 25/26 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial adv ~494,214 (−5.5k; gate −32,150); indep_hf_channels 18,021→10,669, rowbase_shift3 −496, but two_phase +2,438, diagonal_tile +189 (item test missed), period_switch +455; controls −219, Kodak −86 |
| R24 | adaptive raw diagonal-neighbour expert slot 28 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial adv ~486,539 (−13,195; gate −19,300), diagonal_ramp 26,225→24,321 (−1,904), indep_hf_lut/per_channel/fast_drift gains; controls −140, Kodak −696; 35.03G > 33.930G ceiling (always-live slot-28 predictor cost) |
| R25 | diagonal linear continuation in slot 28 | SKIPPED | 499,734 | 385,861 | 1,515,904 | 33.70G | depends on reverted R24 slot-28 expert; standalone would repeat over-ceiling always-live predictor cost |
| R26 | eight-way dihedral tile candidate in indirect input | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | implemented tile proxy in IndirectModel, but fixed CLI preset `Tuning::level(2)` has `use_indirect=false` so ordinary/tile indirect input is disabled; bytes unchanged 499,734, trial instr 33.835G (+~0.135G layout/state), no ratio effect |
| R27 | per-tile candidate modular DC state | SKIPPED | 499,734 | 385,861 | 1,515,904 | 33.70G | depends on R26 (inactive because indirect input disabled in fixed preset) |
| R28 | tile phase context 25 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial without R26 mapping selection: adv 499,625 (−109; gate −3,200), controls 385,795 (−66), Kodak exact, 33.725G |
| R29 | sparse long lags replacing slot 22 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial adv 499,533 (−201; gate −12,850), controls/Kodak exact, diagonal_ramp −141, 33.946G > 33.930G ceiling |
| R30 | reference mismatch and exact-run context 23 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial adv 499,583 (−151; gate −3,200), cluster_jitter 5,128→5,137, controls 385,899 (+38), Kodak 1,515,043 (−861), 33.75G |

## Final per-file adversarial state

| file | batch-2 B | final B | delta |
| --- | ---: | ---: | ---: |
| block_shear.png | 6,277 | 5,961 | −316 |
| diagonal_tile.png | 7,484 | 7,484 | 0 |
| rowbase_shift3.png | 3,976 | 3,976 | 0 |
| rowbase_shift_col.png | 114,881 | 114,881 | 0 |
| two_phase_rows.png | 87,391 | 87,391 | 0 |
| cluster_jitter_rows.png | 5,576 | 5,128 | −448 |
| col_outlier_jitter.png | 51,793 | 51,793 | 0 |
| fast_drift_rows.png | 4,318 | 4,318 | 0 |
| multi_period_interleave.png | 130,982 | 21,344 | −109,638 |
| period_switch.png | 46,311 | 16,862 | −29,449 |
| block_permute_2d.png | 43,765 | 43,400 | −365 |
| diagonal_ramp_pattern.png | 26,225 | 26,225 | 0 |
| indep_hf_channels.png | 18,021 | 18,021 | 0 |
| per_channel_lut.png | 61,742 | 61,742 | 0 |
| subpixel_stripe_dc.png | 31,208 | 31,208 | 0 |
| **total** | **639,950** | **499,734** | **−140,216 (−21.91%)** |

## Files / symbols changed

* `src/model.rs` (R21 only; all other source changes reverted):
  * `Model` fields `row_prefix`, `row_prefix_n`, `row_slow_fp`.
  * `Model::observe_pending` (v13 branch): accumulates current-row R07
    mismatch sums into `row_prefix` instead of updating both decaying row
    fast/slow arrays per byte; `row_prefix_n` counts samples.
  * `Model::fold_row_scores`: folds completed-row prefix sums into
    `row_err`/`row_fast` with the original decay rounding at row start.
  * `Model::update_best`: computes fixed-point normalized `row_slow_fp` once
    per row for every lag.
  * `Model::revalidate_row`: at `x=16..240` step 16 re-ranks top four row lags
    from `3*prefix_fast + global_slow`; requires an exact-prefix challenger and
    strong incumbent prefix mismatch (≥14/16 samples), applies the R19 1/16
    margin, updates slots 17/19/20/21/22, and rebuilds the new primary lag's
    causal latest/mode modular DC ring from decoded prefix pixels.
  * `Model::start_byte`: calls `revalidate_row` before the R17 slot-25 block.
* `docs/progress-batch3.md`: per-item progress/measurement log (round 4).

## Next-batch notes

* Speed headroom is back to ~230 M instructions (33.70 G vs 33.930 G ceiling)
  thanks to R21's prefix-folded row scoring; use it deliberately. Adding an
  always-live predictor slot (R24 slot 28) cost ~1.3 G on kodim05 (predict/
  update loop per bit), so new slots need causal gating or offsetting savings.
* R21's prefix revalidation only updates the 1..64 row-lag table; slots 24/25
  remain dummy/zero and slot 28 remains free.
* Remaining large adversarial files: rowbase_shift_col 114,881;
  two_phase_rows 87,391; per_channel_lut 61,742; col_outlier_jitter 51,793;
  block_permute_2d 43,400; subpixel_stripe_dc 31,208; diagonal_ramp_pattern
  26,225; multi_period_interleave 21,344; indep_hf_channels 18,021;
  period_switch 16,862.
* `col_outlier_jitter` bank lag work (R22) got within the 40% item test
  (51,793→30,904) but missed half-estimate; remaining cost is dominated by
  column-block DC boundaries and outlier-affected residuals. `diagonal_ramp`
  is dominated by 64-column block DC crossings; a dedicated per-block DC state
  (R27-style) rather than more shift vectors is likely needed.
* Indirect-based R26/R27 cannot affect the fixed CLI path while
  `Tuning::level(2).use_indirect` is false; resolve whether indirect is part of
  the single path before re-proposing them.
