# paqi implementation batch 4 — report (round 4, R31–R40)

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`,
branch `r3/batch2`, base `6c9048b` (accepted batch 3 on `7f71f9b`).
One unconditional v13 encode path; legacy v8–v12 decode/encode semantics
untouched. All 24 acceptance encodes print `verify  ok, bit exact`;
`cargo test --release` passes (53 lib + 7 file_io + 1 fuzz + 6 jpeg + 27 roundtrip tests).

## Outcome

**Accepted: 3 of 10 — R37, R39, R40.** Seven were implemented, measured and
reverted per the half-estimate/regression/speed gates.

| set | batch-3 baseline | final (R40) | delta | saving |
| --- | ---: | ---: | ---: | ---: |
| Round-4 adversarial 15 | 499,734 B | **494,675 B** | **−5,059 B** | **−1.01 %** |
| Round-2 controls 5 | 385,861 B | **385,399 B** | **−462 B** | **−0.12 %** |
| Kodak K4 | 1,515,904 B | **1,515,599 B** | **−305 B** | **−0.02 %** |
| `kodim05` encode instr | ~33.71–33.74 G | **33.695–33.699 G** | −~85 M vs pre-cache R39 | under 33.930 G ceiling |
| peak RSS | 115.87 MB | **115.88 MB** | ~0 | about 115 MB |

Against the original round-4 baseline (adv 1,286,529 B, controls 386,774 B,
Kodak 1,523,338 B): adversarial **−791,854 B (−61.55 %)**; controls
**−1,375 B (−0.36 %)**; Kodak **−7,739 B (−0.51 %)**.

## Per-item table

Status `ACCEPTED` or `REVERTED`. For reverted items, `adv/ctl/kodak/instr`
are the accepted state after the item (unchanged); measured trial values are
in `notes`. For accepted items they are the measured state after the item.

| ID | title | status | adv | ctl | kodak | instr | notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R31 | source-RGB spatial prediction mapped through the fixed lift | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | trial slot 29 raw MED: adv 499,794 (+60), ctl 385,904 (+43), Kodak 1,516,562 (+658); 34.624G > ceiling. Always-live predictor and duplicate/weak raw MED signal hurt mixer and speed |
| R32 | raw source terms in two-channel pair context 6 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | best trial (c≥2 raw previous channels + raw left target): adv 499,625 (−109, gate ≥−5.15k missed), ctl 385,923 (+62), Kodak 1,518,630 (+2,726); 33.783G. All-c variant: adv 499,636 (−98), ctl +64, Kodak +2,567, 33.905G |
| R33 | raw terms in cross-channel contexts 12/13 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | spec formula (all c>0, full raw): adv 499,658 (−76), ctl 388,287 (+2,426), Kodak 1,582,852 (+66,948); 33.825G. q8 c≥2 best: adv 499,780 (+46), ctl 387,296 (+1,435), Kodak 1,533,981 (+18,077); 33.779G. Extra full-byte raw terms fragmented photo contexts |
| R34 | modular LUT candidate in existing indirect model | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | Implemented paired LUT/ordinary lookup in `IndirectModel` (same table, count priority, selected-key update), but fixed CLI preset `Tuning::level(2)` has `use_indirect=false`, so outputs were byte-identical (no ratio gate); code layout raised speed to 33.830G. Temporary ordinary indirect: adv 504,184 (+4,450), ctl 386,872 (+1,011), Kodak 1,516,897 (+993), 34.164G, RSS +17 MB |
| R35 | modular fold and wrap-signature context 15 | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | three interpretations: (a) raw-MED target dx/dy + L/U/UL equality: adv 500,048 (+314), ctl +19, Kodak +681, 33.976G over; (b) available previous raw R/G gradients: adv 499,907 (+173), ctl +18, Kodak +128, 33.774G; (c) modular MED errors + raw L/U equality: adv 499,707 (−27), ctl +16, Kodak +198, 33.851G. All far below half-estimate (~−4.5k); traps unchanged ±2 B |
| R36 | split predictor-confidence tables by channel | REVERTED | 499,734 | 385,861 | 1,515,904 | 33.70G | spec 13-bit per-channel conf + channel in rescue hash: adv 519,186 (+19,452), ctl 385,199 (−662), Kodak 1,520,115 (+4,211), 34.915G > ceiling, RSS +0.7 MB. Without rescue-channel change: adv 513,890 (+14,156), ctl 384,338 (−1,523), Kodak 1,515,361 (−543), 34.345G. Shared confidence warm-start is essential on structured images |
| **R37** | **two-axis raw/transformed activity mixer gate** | **ACCEPTED** | **494,675** | **385,399** | **1,515,599** | **33.82–33.86G** | −5,059 adv: raw activity = any reconstructed raw R/G/B neighbour gradient ≥12 (NEON short-circuit), combined with transformed high bit into four gate states; indep_hf 18,021→17,705, per_channel_lut 61,742→61,350, subpixel 31,208→30,862, diagonal_tile −447, fast_drift −346, rowbase_shift3 −490; controls −462; Kodak −305; all 24 exact; under ceiling |
| R38 | always-on period-three subpixel phase in context 24 | REVERTED | 494,675 | 385,399 | 1,515,599 | 33.78G | trial phase (x%3)+3*(y%3), channel, raw left/up/UL equality bits, shift-quality bucket and ref/shift flags in hash24: adv 494,621 (−54, gate ≈−3.2k missed), subpixel 30,862→30,843 (−19), ctl 385,248 (−151), Kodak 1,514,467 (−1,132), 33.899G |
| **R39** | **use reconstructed RGB, not B−G, for fourth-channel contexts** | **ACCEPTED** | **494,675** | **385,399** | **1,515,599** | **~33.77G** | RGB/controls/Kodak byte-identical; c=3 RGBA alpha uses raw B = (B−G)+G from decoded c1/c2 for hash12/13 source terms and predictors 14/15 (raw B current/left); `inline(never)` helpers keep RGB hot path unchanged; channel-order and RGBA roundtrip tests added |
| **R40** | **cache source neighbourhood once per pixel** | **ACCEPTED** | **494,675** | **385,399** | **1,515,599** | **33.695–33.699G** | Byte-identical all 24 files to pre-cache v13; causal `SourceCache` keyed `(x,y)` with packed raw L/U/UL/UR RGBA, NEON MEDs, raw activity-high, phase, filled at c=0 from decoded raw row buffers and reused c=1..3; also reuses decoded previous-channel reads per byte (`pc_cur`, `pc_left`, `pc2_cur`, `pc2_left`), saving ~85 M instructions vs pre-cache R39 (~33.78–33.79G); legacy ≤12 untouched; RSS 115.88 MB |

## Final per-file adversarial state

| file | batch-3 B | final B | delta |
| --- | ---: | ---: | ---: |
| block_shear.png | 5,961 | 5,730 | −231 |
| diagonal_tile.png | 7,484 | 7,037 | −447 |
| rowbase_shift3.png | 3,976 | 3,486 | −490 |
| rowbase_shift_col.png | 114,881 | 114,653 | −228 |
| two_phase_rows.png | 87,391 | 87,084 | −307 |
| cluster_jitter_rows.png | 5,128 | 5,068 | −60 |
| col_outlier_jitter.png | 51,793 | 51,099 | −694 |
| fast_drift_rows.png | 4,318 | 3,972 | −346 |
| multi_period_interleave.png | 21,344 | 21,155 | −189 |
| period_switch.png | 16,862 | 16,661 | −201 |
| block_permute_2d.png | 43,400 | 42,814 | −586 |
| diagonal_ramp_pattern.png | 26,225 | 25,999 | −226 |
| indep_hf_channels.png | 18,021 | 17,705 | −316 |
| per_channel_lut.png | 61,742 | 61,350 | −392 |
| subpixel_stripe_dc.png | 31,208 | 30,862 | −346 |
| **total** | **499,734** | **494,675** | **−5,059** |

## Files / symbols changed (final accepted state)

* `src/model.rs`
  * `Frame::get_window` (interior window reader) and `Frame::raw_pixel_at`
    (raw RGB(A) reconstruction from decoded fixed-lift samples).
  * `SourceCache` struct: keyed `(x,y)`, packed raw left/up/UL/UR RGBA,
    packed MEDs, raw activity high bit, phase; `raw_activity_high` and
    `med_packed` helpers (aarch64 NEON paths with scalar fallbacks).
  * `Model` fields `src_cache`, `raw_prev`/`raw_cur` packed raw row buffers,
    `phase_xm`/`phase_ym`, cached `indirect_on` bool.
  * `Model::fill_source_cache`: fills at c=0 from already-decoded neighbours
    (raw row buffers), never reads current unknown bytes; R37 gate consumes
    `src_cache.raw_high`.
  * `Model::r39_hash` / `Model::r39_preds`: RGBA c=3 raw-B hash12/13 terms
    and predictors 14/15 (raw B current/left), inlined off for RGB.
  * `Model::start_byte`: cache fill at c=0 (`format_version >= 13`,
    non-planar); reuses decoded previous-channel reads (`pc_cur`, `pc_left`,
    `pc2_cur`, `pc2_left`) in hash6/hash12/hash13 and predictors 14/15 for
    c≤2; R37 two-axis gate state; R39 alpha hooks; legacy v8–v12 paths
    unchanged.
  * Unit test `raw_lift_reconstruction_and_channel_order`.
* `src/codec.rs`: RGBA roundtrip test `rgba_alpha_raw_b_context_roundtrips`.
* `docs/progress-batch4.md`: per-item progress/measurement log.

## Next-batch notes

* Speed headroom is ~235 M instructions (final ~33.695–33.699 G vs 33.930 G
  ceiling). R40's `SourceCache` now provides packed raw neighbours/MEDs/
  activity/phase per pixel; future source-domain work should reuse it instead
  of reloading raw channels. R37's raw activity gate reads only
  `src_cache.raw_high`.
* Slot 29, hash6 raw pair terms, hash12/13 raw cross-channel terms, hash15
  wrap context, per-channel predictor confidence and context-24 phase were
  all reverted this batch (see `docs/progress-batch4.md` for measured trial
  numbers and reasons); they remain open design space but should avoid naive
  full-byte context fragmentation on photographs and always-live predictor
  slots without an instruction budget.
* Indirect modelling is still disabled in the fixed CLI preset
  (`Tuning::level(2).use_indirect=false`), so R34-style indirect/LUT changes
  have no effect on the acceptance path unless that preset decision is
  revisited; ordinary indirect also regressed adv/controls/Kodak and speed
  (~34.16 G) in a temporary test.
* Remaining large adversarial files after batch 4: rowbase_shift_col 114,653;
  two_phase_rows 87,084; per_channel_lut 61,350; col_outlier_jitter 51,099;
  block_permute_2d 42,814; subpixel_stripe_dc 30,862;
  diagonal_ramp_pattern 25,999; multi_period_interleave 21,155.
* `Tuning::level(2)` still fixed single path; default `EncodeOptions::default()`
  CLI output is byte-stable across R39/R40; legacy v8–v12 fixtures pass.
