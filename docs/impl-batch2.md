# Batch 2 implementation report (round 3, impl #2)

Branch `r3/batch2`, base `be5605b`. All 24 acceptance runs print
`verify ok, bit exact`; controls and Kodak are byte-identical to their frozen
baselines.

## Result table

| ID | title | status | adv | ctl | kodak | instr | notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R11 | Causal row-Q reference + v11 container | accepted | 1,789,902 → 934,918 (-854,984) | 0 | 0 | +0.1 % | periods 0..64; slot 17; feature bits 0/1/8/10, `dc_mode` 1/2 |
| R12 | Causal column-Q reference | accepted | 934,918 → 832,405 (-2,102) | 0 | 0 | +0.1 % | slot 18, Up streams arm the column-lag match; exact gate 40 % |
| R13 | Eight-sample modular DC + sparse-near selection | accepted | 832,405 → 385,024 (-447,381) | 0 | 0 | +0.4 % | `ReferenceDc`, slot 19, `mismatch_mode=1`, `dc_mode=2`, feature bit 8 |
| R14 | Parity second-period reference | skipped | — | — | — | — | near path already reaches 9,311 B on `rowbase_two_periods`; feature bit 9 rejected until a batch owns it |
| R15 | Phase-shifted row/column references | accepted | 385,024 → 297,885 (-87,139) | 0 | 0 | +1.0 % | slot 22, `shift_y`, feature bit 10; `rowbase_shift` 91,624 → 4,485 |
| R16 | Drift-tolerant Q/2Q median | partial | 0 | 0 | 0 | 0 | `ReferenceDc` + `dc_mode=2` in R13; slots 21/27 unnecessary (`rowbase_drift` 8,820 B) |
| R17 | Dual-direction additive reference | skipped | 0 | 0 | 0 | 0 | `dual_dir_offset` 30,380 B vs PNG 30,302; floor is the 36 random base rows (~27.6 kB) |
| R18 | References on transformed planes | skipped | 0 | 0 | 0 | 0 | `correlated_rowbase_ycocg` 13,104 B vs PNG 18,807; no separate source-tuple mode needed |
| R19 | Reversible causal residual stream | skipped | 0 | 0 | 0 | 0 | riskiest item; residuals are already predicted to near zero, no headroom measured |
| R20 | Warm-up / adjacent reference | skipped | 0 | 0 | 0 | 0 | warm-up carries the incompressible base period; `rowbase_q41` 14,715 B vs ~11 kB floor |

Final: adversarial **297,885 B** (-1,492,017 B, **-83.36 %**),
controls **319,240 B** (exact), Kodak **1,488,788 B** (exact),
kodim05 encode **30,327,702,164** instructions (+1.31 % vs the 29.94 G baseline,
7.9 % under the 32.93 G ceiling), peak RSS ~127.6 MB.

Per-file adversarial totals (frozen → final):

```
rowbase_q37             85,744 ->  13,464
rowbase_q41             85,336 ->  14,715
colbase_q37             89,300 ->  13,188
rowbase_q36_two_channel 85,675 ->  25,771
rowbase_q35_diag        86,400 ->  15,103
near_rowbase_jitter    105,488 ->   8,134
rowbase_shift           91,624 ->   4,485
rowbase_drift           98,839 ->   8,820
rowbase_two_periods    105,275 ->   9,311
col_near_period        100,373 ->   7,626
dual_dir_offset        197,686 ->  30,380
correlated_rowbase_ycocg 65,546 -> 13,104
mdl_guard_borderline   197,698 ->  97,287
phase_rotated_rowbase  197,536 ->  10,837
palette_lut_rows       197,382 ->  25,660
```

## What changed

### `src/model.rs`
- `N_MODELS_V11 = 26`, `N_PRED_EXPERTS_V11 = 30`, `N_INPUTS_V11 = 59`,
  `TABLE_BITS_V11`; `CURRENT_FORMAT_VERSION = 11`.
- `ModelConfig` carries the v11 fields (`period_y2`, `period_x2`, `shift_y`,
  `shift_x`, `mismatch_mode`, `dc_mode`, `ref_mode`).
- `ReferenceDc`: per row/channel last-eight modular deltas plus a 256-bin
  histogram; latest and most frequent (ties newest) deltas; lazy rebuild.
  **Stored boxed** — inlining the 2 kB array cost 3.4 % on the legacy encode path.
- `Model::start_byte`: resets the DC state per row, samples the row-Q reference
  at `(x - Q*shift_y, y-Q)` (slot 17, or 22 when shifted), arms v11 contexts
  20..23 (phase, reference confidence, wrapped delta, mismatch/run).
- `Model::end_byte`: records `(byte - reference) & 255` after each decoded byte.
- `set_reference`: slot 17/18/22 with the latest delta; slot 19 with the mode
  delta when `dc_mode=2`.
- `predict`: v11 streams enable contexts 20..25 via the expanded mask.

### `src/codec.rs`
- `VERSION = 11`; `V10Header` keeps the fixed 16-byte extension, parses and
  validates v11 fields (periods 0..64, shift -8..8, mismatch 0..2, DC 0..2,
  ref-mode bits, second period, feature/field consistency, reserved byte).
  Unimplemented feature bits (9, 11..17) are rejected so foreign streams fail
  cleanly rather than mis-decode. v8/v9/v10 parsing unchanged.
- `header_version`: emits 9 for no features, 10 for v10-only semantics, 11 for
  any v11 field or period > 32.
- Period scans `find_row_period` / `find_col_period` scan `q <= 64`.
- `find_row_period_near` / `find_col_period_near`: coarse (1/5 rows × 1/7 bytes)
  to fine near-repeat scan, tolerance ±2 modular, ≥90 % coverage and ≥8 rows.
- `find_shifted_row_period`: lags 1..8, shifts -8..8, strided rank then full
  verify, ≥90 % near.
- `select_spatial`: exact gate lowered to 40 %, near and shifted fallbacks,
  header fields (`mismatch_mode`, `dc_mode`, `ref_mode`, shift, feature bit 8/10).
- `model_config` helper and v11 model selection (`26/30/59`).

### `src/match_model.rs`
- `periodic_lag_x` for column-period matches inside a row.

### Tests
- `v11_row_reference_roundtrips_at_borders`, `v11_column_reference_roundtrips_at_borders`,
  `v11_near_reference_roundtrips`, `shifted_row_reference_roundtrips_and_is_detected`,
  `near_period_scan_tolerates_jitter_and_wraps`, `v11_header_rejects_invalid_reference_fields`,
  `reference_dc_tracks_latest_and_newest_mode`, `periodic_lag_x` layout test.
- `tests/roundtrip.rs`: unknown-version probe moved from 11 to 12.

## Merge notes

- **Naming:** the 16-byte extension type is still `V10Header` (now holding v11
  fields) to avoid churn in this branch. Batch 1's `FeatureHeader` should be
  reconciled at integration; field offsets follow the batch contract exactly.
- **v11 slot contract:** contexts 0..21 keep v10 meaning; 20..25 are enabled for
  v11 (v10 left 20/21 disabled). Predictors 0..16 keep v10 meaning; 17 row-Q,
  18 column-Q, 19 modular DC mode, 22 shifted row are implemented. 20, 21, 23,
  24, 25, 26..29 are present and zero.
- **Feature-bit ownership:** this branch implements 0,1,2,6,8,10 and rejects
  9,11,12,13,14..17. The decoder must drop those rejects only together with the
  owning semantics, otherwise streams would silently mis-decode.
- **Boxed DC state:** keep `dc: Box<[ReferenceDc; 4]>`; the inline array costs
  ~1.0 G legacy instructions (cache/stack layout).
- **Speed:** the near scan is coarse-to-fine on purpose; the full-resolution
  version cost +8 % on kodim05.
- **Batch gate:** 297,885 B is inside the 260..430 kB target after batches 1–2
  with headroom for batch 1.
