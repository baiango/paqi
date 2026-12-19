# paqi implementation batch 2 — report (round 4, R11–R20)

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`,
branch `r3/batch2`, base `d2cbefd` (batch 1 on `7f71f9b`). All 24 acceptance
encodes print `verify  ok, bit exact`. One unconditional v13 encode path; no
detectors, feature flags or per-image dispatch. Legacy v8–v12 decode fixtures
and the full release test suite pass.

## Result table

Baselines (batch 1): adversarial 15 **1,097,671 B**; controls 5 **385,879 B**;
Kodak K4 **1,515,905 B**; `kodim05` **33,879,442,362** instructions (ceiling
**33,930,094,955**). Original round-4 baseline: adv 1,286,529 B, controls
386,774 B, Kodak 1,523,338 B.

| ID | title | status | adv after | ctl after | kodak after | instr | notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R11 | always-on causal shifted-row reference search | ACCEPTED | 738,670 | 385,861 | 1,515,904 | 33.916G | −359,001 adv. Slot 25 best `(q,s)` over top-4 row lags on completed row y−1, shifts −16..16, circular modular horizontal first differences with NEON unrolled mismatch counter; causal quality gate `cost*4 ≤ w`; latest-only candidate DC (no histogram rebuild). rowbase_shift3 110,229→3,976; fast_drift_rows 176,063→4,318; diagonal_tile 113,527→38,706. Controls −18, Kodak −1. |
| R12 | temporal shift tracking and velocity extrapolation | REVERTED | 738,670 | 385,861 | 1,515,904 | 33.916G | Attempt measured adv 735,515 (−3,155; gate ≥19,300), ctl 385,864 (+3), 34.02G over ceiling. ±16 search cannot observe the alternating-parity 22-pixel shift needed to seed velocity from two_phase_rows before full-width search. |
| R13 | full-width coarse-to-fine shift search | REVERTED | 738,670 | 385,861 | 1,515,904 | 33.916G | Attempt measured adv 733,797 (−4,873; gate ≥51,500), 34.04G over ceiling. Step-8 coarse grid cannot locate narrow random-walk exact shifts not on the grid; most shortlisted lags land off-grid except multiples of 8/64. |
| R14 | independent per-lag, per-channel shift memory | SKIPPED | 738,670 | 385,861 | 1,515,904 | 33.916G | Depends on R12 slot-26 velocity and R13 full-width search, both reverted; R11 already ranks `(q,s)` per channel, so per-q memory has no observable consumer without them. |
| R15 | precomputed wrap-safe shift maps | REVERTED | 738,670 | 385,861 | 1,515,904 | 33.916G | Bytes unchanged (R11 already used exact `rem_euclid` wrap), but map build/load raised kodim05 to 34.04G (+0.38%), failing the perf no-growth gate. |
| R16 | shifted-Up column reference (slot 27) | REVERTED | 738,670 | 385,861 | 1,515,904 | 33.916G | Attempt measured adv 735,730 (−2,940; gate ≥12,800), col_outlier_jitter 51,793→50,311, rowbase_shift_col unchanged, 34.01G over ceiling. At s=0 duplicates existing column experts; nonzero s hurts per-column DC. |
| R17 | retarget shifts after causal prefix | ACCEPTED | 672,906 | 385,858 | 1,515,904 | 33.916G | −65,764 adv. Causal prefix-delta re-ranking on decoded row prefix (length 15 at x=16), all top-4 q × shifts −16..16 via 128-bit byte-lane mismatch counter, ≥12.5% improvement margin `best*8 ≤ inc*7`, ≤6.25% prefix mismatch gate `best*16 ≤ n`; switch updates slot-25 shift and latest DC from decoded last pixel. block_shear 22,065→6,277; two_phase 117,000→89,490; multi_period 152,252→130,886. period_switch unchanged (new lag 13 not in top-4 table). |
| R18 | fold shift quality into contexts 24/25 | REVERTED | 672,906 | 385,858 | 1,515,904 | 33.916G | Attempt measured adv 672,677 (−229; gate ≥3,200), controls 385,669 (−189), Kodak 1,517,380 (+1,476), 34.00G over ceiling. Hash conditioning overfit photographs. |
| R19 | causal candidate-switch hysteresis | ACCEPTED | 639,950 | 385,861 | 1,515,904 | 33.925G | −32,956 adv. Retain incumbent unless challenger cost <15/16 incumbent after ≥32 samples; deterministic `(cost, |s|, q, s)` tie with zero-shift preference; incumbent cost uses previous row's stored accepted cost when not in current top-4 (no extra diff rebuild, keeps speed under ceiling); prefix override on >25% mismatch. diagonal_tile 37,757→7,484; two_phase 89,490→87,391. Controls +3 (still below baseline/ceiling), Kodak unchanged. |
| R20 | deterministic two-phase score subsampling | REVERTED | 639,950 | 385,861 | 1,515,904 | 33.925G | Attempt v1 measured adv 640,358 (+408 total regression; two_phase −2,517 but multi_period +2,602, period_switch +837), ctl 385,805, kodak 1,515,903, 33.955G; v2 with incumbent validation matched R19 bytes but 34.05G. Even/odd split + shortlist overhead exceeded SIMD mismatch savings; no speed saving. |

Accepted: **3 of 10** (R11, R17, R19). Reverted: 6 (R12, R13, R15, R16,
R18, R20). Skipped: 1 (R14).

## Final totals

| set | baseline (batch 1) | final | delta | |
| --- | ---: | ---: | ---: | --- |
| Round-4 adversarial 15 | 1,097,671 | **639,950** | −457,721 | **−41.70%** |
| Round-2 controls 5 | 385,879 | **385,861** | −18 | −0.005% |
| Kodak K4 | 1,515,905 | **1,515,904** | −1 | 0.00% |
| `kodim05` instr | 33,879,442,362 | **33,925,012,268** | +45,569,906 | +0.13%, under 33.930G ceiling |

Against the original round-4 baseline: adversarial 1,286,529 → 639,950
(**−646,579 B, −50.26%**); controls 386,774 → 385,861 (−913 B, −0.24%);
Kodak 1,523,338 → 1,515,904 (−7,434 B, −0.49%). Peak RSS ~115.9 MB.

Per-file adversarial state at final: block_shear 6,277; diagonal_tile 7,484;
rowbase_shift3 3,976; rowbase_shift_col 114,881; two_phase_rows 87,391;
cluster_jitter_rows 5,576; col_outlier_jitter 51,793; fast_drift_rows 4,318;
multi_period_interleave 130,982; period_switch 46,311; block_permute_2d 43,765;
diagonal_ramp_pattern 26,225; indep_hf_channels 18,021; per_channel_lut 61,742;
subpixel_stripe_dc 31,208.

## Files / symbols changed

- `src/model.rs`:
  - helpers `mismatch_count_ptr` (aarch64 NEON, 128-byte unrolled, byte-lane
    high-bit comparison), `build_diff_row`, `cand_better`, `shift_x`,
    `wrap_s` / `fill_shift_map` retained from experiments/tests? Only symbols
    present in final tree are those used by accepted R11/R17/R19 plus
    existing hot paths: `mismatch_count_ptr` (later 128-byte unroll R11),
    `mismatch_count_u128` (R17), `cand_better`, `build_diff_row`.
  - `Model` fields: `shift_q`, `shift_s`, `shift_off`, `dc25_latest`,
    `ref25_byte`, `ref25_valid`, `shift_prev`, `shift_ref`,
    `shift_inc_q`, `shift_inc_s`, `shift_inc_cost`, plus `Model::shift_x`-free
    prediction helpers; no new predictor slots beyond slot 25.
  - `Model::update_best` now passes `img` to `search_shift_reference`.
  - `Model::search_shift_reference`: R11 top-four q × ±16 diff correlation
    and R19 hysteresis/incumbent retention.
  - `Model::start_byte`: slot-25 reference arm/prediction, per-byte `ref25`
    reset, row-start `dc25_latest` reset; R17 x=16 causal prefix re-ranking
    with 128-bit mismatch counter and DC seed.
  - `Model::end_byte`: latest-only delta update for slot 25.
  - `ReferenceDc::push`: skip histogram rebuild when departing value equals
    the incoming delta (output-identical hot-loop avoidance; needed for speed
    on constant-delta shifted rows).
- `docs/progress-batch2.md`: per-item measurements.
- `docs/impl-batch2.md`: this report.

No changes to `src/codec.rs`, container format v13, legacy v8–v12 paths,
lift, interleaved raster, preset or header layout.

## Next-batch notes

- Slot 25 is the only new predictor slot populated; slots 26–29 remain free.
  Contexts 24/25 remain zero.
- Accepted R11/R17/R19 are sequential commits: `dba7159` (R11), `2d86fd4`
  (R17), `1c5b569` (R19); revert/skip records follow each item.
- Speed headroom is only ~5M instructions under the 33.930G ceiling
  (33,925,012,268). R11’s SIMD shift search is cheap (~35M); R17 prefix
  scoring and R19 incumbent retention dominate the increment. Future
  additions must avoid extra per-row diff rebuilds (use stored accepted cost
  as R19 does) or fund savings elsewhere.
- The batch-2 recommendation estimates assumed batch-1 R07–R09 (capped cost,
  contexts, mixer gate) which this tree rejected; consequently R12/R13’s
  ±16/step-8 search misses narrow non-grid shifts and phase-switch lag 13,
  and R16 slot 27 duplicates existing column experts. R20 subsampling cost
  more than its SIMD savings here. A future multi-lag shift vector search
  should add an on-grid full-width matcher (e.g. 256-lag bitset/hash or
  velocity-aware center) before per-q shift memory, and either rework column
  phase predictors around the actual per-column DC or leave R16 reverted.
