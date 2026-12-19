# paqi implementation batch 1 — report (round 4, R01–R10)

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`,
branch `r3/batch2`, base `7f71f9b`. All 24 acceptance encodes print
`verify  ok, bit exact`. One unconditional v13 path; no detectors, feature
flags or per-image dispatch.

## Result table

Baselines: adversarial 15 **1,286,529 B**; controls 5 **386,774 B**;
Kodak K4 **1,523,338 B**; `kodim05` **30,845,540,869** instructions
(ceiling **33,930,094,955**).

| ID | title | status | adv after | ctl after | kodak after | instr | notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R01 | fixed v13 semantic fence | ACCEPTED | 1,286,529 | 386,774 | 1,523,338 | 30.77G | Emit v13 with zero feature header; accept/decode 8..13; pre-change v8–v12 fixtures (decode + re-encode byte-identical). 0 B delta. |
| R02 | dual-timescale decayed lag scores | ACCEPTED | 1,228,534 | 386,965 | 1,523,422 | 32.00G | −57,995 adv. Fast ×15/16, slow ×255/256 per completed row, add 16 per mismatch, rank by (3·fast+slow)/n with u128 cross-products. period_switch 107,767→52,591; col_outlier_jitter 135,370→135,357. Small transient +191/+84 ctl/kodak offset by later items. |
| R03 | best four row lags | ACCEPTED | 1,188,791 | 386,469 | 1,518,391 | 33.42G | −39,743 adv. `row_best` = 4 sorted `(lag,score)`; best in 17/19, candidates 2–4 in 20–22 with own latest-DC (horizontal delta). 1.25× margin; split v13/v12 scoring loops. multi_period_interleave 182,391→154,044; period_switch 52,591→50,157. |
| R04 | three column-lag candidates | ACCEPTED | 1,097,671 | 385,879 | 1,515,905 | 33.91G | −91,120 adv. `col_best` = 3 sorted lags; best slot 18, second/third slots 23/24 with Up difference formula; 25% margin / min 16 samples. col_outlier_jitter 135,432→51,787. `CounterTable::update_premasked` unchecked SHIFT_FOR saved ~0.93G. |
| R05 | robust 32-sample DC + median | REVERTED | 1,097,671 | 385,879 | 1,515,905 | 33.91G | Ring32+mode measured adv 1,094,968 (−2,703, gate ≤−6,450), ctl 385,929 (+50), kodak unchanged. Ring32+median measured adv 1,096,183 (−1,488), ctl 385,935 (+56), 34.69G. Median shifts away from exact-match mode. |
| R06 | independent per-slot DC | REVERTED | 1,097,671 | 385,879 | 1,515,905 | 33.91G | Row candidates already carry equivalent own latest delta from R03 (byte-identical). Column residual latest/mode regressed adv (+13,746 / +2,837); 8-slot pushes measured 38.13G. |
| R07 | capped modular error cost | REVERTED | 1,097,671 | 385,879 | 1,515,905 | 33.90G | Capped-primary measured adv 1,108,880 (+11,209), ctl 386,020, kodak 1,517,159. Decayed exact-mismatch primary measured adv 1,103,800 (+6,129), ctl 385,869, kodak 1,516,963. Smooth-inexact lags displaced exact sparse matches. |
| R08 | reference-confidence contexts 24/25 | REVERTED | 1,097,671 | 385,879 | 1,515,905 | 33.90G | Hash24/25 with lag, ratio bucket, mode/latest delta, ref_valid, mismatch-run: adv 1,097,270 (−401, gate ≤−5,150), ctl 385,818, kodak 1,516,280 (+375), 34.21G over ceiling. |
| R09 | reference-agreement mixer states | REVERTED | 1,097,671 | 385,879 | 1,515,905 | 33.90G | Remapped idle match/indirect bucket 0 to agreement states 0–3: adv 1,097,794 (+123), ctl 387,602 (+1,723), kodak 1,521,590 (+5,685), 34.03G. |
| R10 | generation resets + four-way unroll | ACCEPTED | 1,097,671 | 385,879 | 1,515,905 | 33.87G | All 24 `.paq` byte-identical to R04; instructions 33,899,473,837 → 33,871,627,949 (−27.8M, −0.08%). `ReferenceDc` v13 per-bin u16 generations (wrap clears; legacy ≤12 old reset); 4-way lag unroll; wrap unit test. |

Accepted: **5 of 10** (R01, R02, R03, R04, R10).

## Final totals

| set | baseline | final | delta | |
| --- | ---: | ---: | ---: | --- |
| Round-4 adversarial 15 | 1,286,529 | **1,097,671** | −188,858 | **−14.68%** |
| Round-2 controls 5 | 386,774 | **385,879** | −895 | −0.23% |
| Kodak K4 | 1,523,338 | **1,515,905** | −7,433 | −0.49% |
| `kodim05` instr | 30,845,540,869 | **33,879,442,362** | +3,033,901,493 | +9.84%, under 33.93G ceiling |

Peak RSS unchanged within budget (~115 MB).

## Files / symbols changed

- `src/model.rs`: `CURRENT_FORMAT_VERSION = 13`; `LagScore`,
  `Model::pick_lags<K>`, `Model::ratio_bucket` (removed in reverted R08);
  `row_fast`/`col_fast` score arrays, dual-timescale decay in `update_best`;
  `observe_pending` v13/v12 split and 4-way unrolled row/column lag loops;
  `row_best: [[LagScore;4];4]`, `col_best: [[LagScore;3];4]`;
  `start_byte` v13 slots 17–24 (row best 17/19, row candidates 20–22, column
  best 18, column candidates 23/24); `ReferenceDc` `gen_hist`/`gen`/`gen_mode`
  generation reset; generation-wrap unit test.
- `src/counter.rs`: `update_premasked` `inline(always)` and unchecked
  `SHIFT_FOR` lookup (bounds-check removal, output-identical).
- `src/codec.rs`: `VERSION = 13`; `header_version` emits 13 for default /
  12 for explicit v12; `V10Header::from_bytes` requires zero fields for >=12;
  `parse_header` accepts 8..=13; v13 fixed header test; legacy v8–v12
  fixture decode + re-encode regression test.
- `tests/data/fixtures/v8.paq` … `v12.paq`: pre-change encode fixtures
  (R01 fence).
- `tests/roundtrip.rs`: expected current version 13, unknown version 14.
- `docs/progress-batch1.md`: per-item measurements.

## Merge / next-batch notes

- R01–R04 + R10 are committed sequentially on `r3/batch2`; rejected items
  R05–R09 are recorded with measured reasons and left for batch 2 redesign.
  R05's ring32+mode was close but failed the −6.45k half-estimate gate and
  cost +50 controls; R06 row-slot per-slot DC is already covered by R03's
  horizontal-delta latest prediction (column residual DC regressed);
  R07/R08/R09 all regressed controls/Kodak or adversarial on this evolved
  state and should not be re-tried unchanged.
- Predictor slots now in use: 17/19 = best row lag latest/mode; 20–22 =
  row candidates 2–4; 18 = best column lag; 23–24 = column candidates 2–3.
  Slots 25–29 remain free; contexts 24/25 remain zero.
- Speed headroom is tight: 33.88G vs 33.93G ceiling (~50M instructions).
  Batch 2 additions need corresponding instruction savings or must reuse
  candidate slots/existing work; R10's generation reset and 4-way unroll
  are already in the hot path.
- Legacy v8–v12 decode/encode fixtures are frozen and tested; all new
  semantics are gated on `format_version >= 13`.
