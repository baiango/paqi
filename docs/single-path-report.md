# Single unconditional encoding path report

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch
`r3/batch2`. All measurements below use the default encoder path
(`EncodeOptions::default()`), 8-bit RGB, with `--verify`, and every output
reported `verify  ok, bit exact`.

## Totals

| set | baseline | new | delta |
| --- | ---: | ---: | ---: |
| Round-3 adversarial 15 | 1,789,902 B | **913,587 B** | −876,315 B (−48.96%) |
| Round-2 controls 5 | 319,240 B | **717,527 B** | +398,287 B (+124.76%) |
| Kodak K4 | 1,488,788 B | **1,484,864 B** | −3,924 B (−0.26%) |

All 15 adversarial files, all 5 control files and all 4 Kodak files verified
bit exact.

## Round-3 adversarial 15 (per file)

| file | frozen baseline B | new B |
| --- | ---: | ---: |
| g1/rowbase_q37 | 85,744 | 45,565 |
| g1/rowbase_q41 | 85,336 | 46,268 |
| g1/colbase_q37 | 89,300 | 45,184 |
| g1/rowbase_q36_two_channel | 85,675 | 77,602 |
| g1/rowbase_q35_diag | 86,400 | 45,978 |
| g2/near_rowbase_jitter | 105,488 | 33,551 |
| g2/rowbase_shift | 91,624 | 91,600 |
| g2/rowbase_drift | 98,839 | 31,814 |
| g2/rowbase_two_periods | 105,275 | 42,609 |
| g2/col_near_period | 100,373 | 43,167 |
| g3/dual_dir_offset | 197,686 | 82,965 |
| g3/correlated_rowbase_ycocg | 65,546 | 13,609 |
| g3/mdl_guard_borderline | 197,698 | 142,825 |
| g3/phase_rotated_rowbase | 197,536 | 85,950 |
| g3/palette_lut_rows | 197,382 | 84,900 |
| **total** | **1,789,902** | **913,587** |

## Round-2 controls 5 (per file)

| file | new B |
| --- | ---: |
| voro_grain | 137,557 |
| grad_grain | 177,069 |
| word_barcode | 148,955 |
| grain_cells | 96,051 |
| word_bands | 157,895 |
| **total** | **717,527** |

## Kodak K4 (per file)

| file | baseline B | new B |
| --- | ---: | ---: |
| kodim05 | — | 449,067 |
| kodim15 | — | 336,515 |
| kodim19 | — | 359,322 |
| kodim23 | — | 339,960 |
| **total** | **1,488,788** | **1,484,864** |

## Instructions and memory (`kodim05`)

Command:

```
/usr/bin/time -l ./target/release/paqi compress bench/ref/kodim05.png -o /tmp/s.paq
```

- Instructions retired: **30,773,032,679** (30.77 G).
- Baseline stated budget: 29.94 G, ceiling ≤ 32.93 G (+10%).
  New total is **+2.78%** over the stated baseline and **6.6% below the
  ceiling**.
- Peak RSS: ~117.3 MB (`maximum resident set size`, ~111.9 MiB; other runs
  ~115–117 MB). This is below the pre-change ~122–128 MB measured on the
  branched build.

## Changes

### `src/codec.rs`

- Removed the pre-encode classifier and detector-selected modes:
  `encode_auto`, `select_spatial`, conditional-entropy scoring, period/near
  period/shifted-period scans, and the spatial candidate selection are gone.
- Default `EncodeOptions::default()` (`ColorMode::Auto`, current tuning) now
  runs one unconditional path:
  - 8-bit with at least 3 channels always applies `ColorMode::YCoCg` via
    `color_forward`;
  - all other images use `ColorMode::None`;
  - no aligned transform, no Diff/Zigzag selection, no channel-planar layout,
    no spatial pre-filtering and no analysis prepass.
- `VERSION = 12`. Every default encode emits version 12 with an all-zero
  `V10Header`, fixed interleaved layout, and the v11-size model geometry
  (`N_MODELS_V11 = 26`, `N_PRED_EXPERTS_V11 = 30`, `N_INPUTS_V11 = 59`).
- Version-12 parsing rejects nonzero feature-header bytes, channel-planar
  layout, alignment shifts, and any colour transform other than the fixed
  `YCoCg`/`None` rule. Legacy v8/v9/v10/v11 parsing and decoding remain
  intact, including the legacy feature-driven model paths for old files.
- Explicit non-`Auto` colour modes and explicit legacy `format_version` test
  values keep the legacy compatibility encoder path for existing library
  tests; they are not reachable from the default path.

### `src/model.rs`

- `CURRENT_FORMAT_VERSION = 12`; v12 always uses the 26-context / 30-predictor
  / 59-input model and enables contexts 20..25.
- Added always-on universal causal reference adaptation for
  `format_version >= 12`:
  - Row lags `q = 1..=64`: score modular prediction
    `ref = img[y-q,x,c]`, `delta = img[y,x-1,c] - img[y-q,x-1,c]`,
    `pred = ref + delta` per channel; valid for `x >= 1, y >= q`. Pending
    observations are recorded in `end_byte` and folded into scores at the
    next `start_byte`, after the decoder has written the decoded byte into
    `img`. Best lag is chosen once per row after at least 16 deterministic
    samples. Feeds `preds[17] = ref + latest delta` and
    `preds[19] = ref + mode of last up to 8 deltas`; resets unused slots.
  - Column lags `p = 1..=64`: score
    `pred = img[y,x-p,c] + (img[y-1,x,c] - img[y-1,x-p,c])`; global per-channel
    mismatch counts with the same 16-sample threshold; feeds `preds[18]`,
    reset otherwise.
  - All reads are causal (already decoded bytes only), so encoder and
    decoder see identical model state even though the encoder's `img`
    contains future samples.
  - Sets `ref_byte`/`ref_valid` for contexts 20..25 and pushes
    `(byte - ref_byte) & 255` into `dc[c]` in `end_byte` for v12.
- Performance-preserving mechanics: active-context list built from the
  effective mask, live predictor-expert list rebuilt per byte, fast
  `predict_rescue` path for live v9+ experts, cached stretch/squash table
  references, premasked counter-table access, shift lookup table, and
  pointer-based lag scoring. All optimizations are bit-exact with the prior
  model outputs for the same v12 state.

### `src/counter.rs`, `src/mixer.rs`

- Premasked probability/update helpers with invariant-checked unchecked slot
  access; compile-time `SHIFT_FOR` table.
- Mixer caches the static squash table reference and uses it in the hot
  prediction path; arithmetic and weights are unchanged.

### Tests

- Added `v12_fixed_header_and_roundtrip` covering 8-bit/16-bit, 1–4 channels,
  fixed v12 header/transform/layout, decoding, and rejection of nonzero v12
  feature bytes, channel-planar flags and wrong colours.
- Updated tests that asserted the removed auto-selection behaviour and old
  default container version; preserved legacy v8/v10/v11 encode/decode
  fixture tests, including spatial/reference feature streams.
- `cargo test --release`: 49 lib + 7 file_io + 1 fuzz_roundtrip + 6 jpeg +
  27 roundtrip tests pass; `cargo clippy --release --all-targets -- -D warnings`
  passes.

## Accepted tradeoffs and known gaps

- **Fixed YCoCg on every 8-bit colour image** is required by the task and is
  the main controls regression: controls contain independent grain/channel
  planes, so mixing R/G/B into Y/Co/Cg costs +124.76% versus the old
  detector-selected path. This is accepted as a direct consequence of removing
  colour selection.
- **No detector-selected spatial/phase modes.** The old branch could pick
  all-uniform row/column phase and shift paths via header features. The
  universal row/column lags recover substantial structure from the frozen
  baseline, but patterns whose rows rotate/shift phase each row
  (`rowbase_shift`, `phase_rotated_rowbase`) and dual-direction/periodic
  compositions remain near their pre-v11 baselines. The optional total-shift
  candidate was left out of this first pass as allowed.
- **Column references have only `preds[18]`**: no column-specific DC
  context state was added; contexts 20..25 are driven by the active row
  reference.
- **Legacy code remains for compatibility**: explicit non-`Auto` colour modes
  and legacy `format_version` values still enter the old encoder path solely
  for existing library tests; v8–v11 decoding remains fully supported.
- On Kodak the unified v12 path slightly improves total size despite the
  additional model geometry and reference work, while staying under the
  instruction ceiling.
