# paqi implementation batch 2 — report (impl #2)

Branch `impl/batch2`, base `b559ffa`, worktree `../paqi-impl-2`.
Items R11–R20 were implemented in order, measured, and either committed or
reverted. **3 of 10 accepted** (R14, R16, R18); 7 rejected on measured bytes.

All numbers are measured with the release binary at `-l 3`, `--compare-png
--verify`, every file bit-exact. `T15` / `T15_NONE` / `K4` are the exact
commands from the batch file. Because five agents shared `/tmp`, the
`/tmp/paqi-r-*` / `/tmp/paqi-k-*` names collided mid-run; measurements here
use a private directory (`/tmp/paqi-impl2`) and read-only copies of the four
Kodak refs (`/tmp/paqi-kodak`, SHA-256 verified identical). Byte counts are
deterministic, so the renamed paths do not affect them.

Baselines re-measured at `b559ffa`:
**T15 = 1,672,815 B**, **T15_NONE = 758,015 B**, **K4 = 1,526,676 B**.

Per-item acceptance uses the batch's own criterion (raw `T15_NONE` gain for
R11–R16 and R19–R20, byte identity for R18, memory/Kodak for R17), with the
stricter of that and "at least half the estimate". Individual Kodak regressions
were never accepted.

## Item results

`adv` is the default-colour 15-image total (`T15`); `Kodak` is `K4`.

| ID | title | status | adv total after | Kodak after | adv Δ | Kodak Δ | notes |
|---|---|---|---:|---:|---:|---:|---|
| R11 | Raw rational raster context | rejected | 1,672,815 | 1,526,676 | 0 | 0 | Raw total 757,532 (Δ −483); required ≥2,000. Targeted lcd+crt+scanline −381 (required −2,000). Reverted. |
| R12 | Raw previous-row mean context | rejected | 1,672,815 | 1,526,676 | 0 | 0 | Raw 757,307 (Δ −708); crt+scanline −25 (required −1,500). Row-mean pass costs one scan per row. Reverted. |
| R13 | Coarser low-resolution context | rejected | 1,672,815 | 1,526,676 | 0 | 0 | Measured before revert: adv 1,671,187 (Δ −1,628), Kodak 1,526,107 (Δ −569), raw 757,069 (Δ −946). Best metric still < 2,000. Reverted. |
| R14 | Linear quantisation for 2×2/3×2 | **accepted** | 1,670,981 | 1,520,491 | −1,834 | −6,185 | Raw 749,722 (Δ −8,293; required ≥2,500). v9-only; v8 keeps `q8`. |
| R15 | Lag-4/run hybrid context | rejected | 1,670,981 | 1,520,491 | 0 | 0 | Measured before revert: adv 1,691,649 (+20,668), Kodak 1,523,141 (+2,650), raw 752,810 (+3,088). Reverted. |
| R16 | Direct order-0/order-1 indices | **accepted** | 1,648,657 | 1,517,469 | −22,324 | −3,022 | Raw 745,519 (Δ −4,203; required ≥4,000). Order-1 table 2^13→2^18; exhaustively unique index test. |
| R17 | Exact-size phase table | rejected | 1,648,657 | 1,517,469 | 0 | 0 | Measured before revert: adv 1,648,619 (Δ −38), Kodak 1,517,458 (Δ −11), raw 745,489 (Δ −30); required ≥250. Peak RSS lcd 41.17→39.32 MB (−1.85 MB). Reverted on bytes. |
| R18 | Lookup signed gradients | **accepted** | 1,648,657 | 1,517,469 | 0 | 0 | Bit-identical output on T15/K4; `grad8` replaces the branch chain in four hot calls. |
| R19 | Count-damped context inputs | rejected | 1,648,657 | 1,517,469 | 0 | 0 | Measured before revert: adv 1,661,168 (+12,511), Kodak 1,525,784 (+8,315), raw 761,376 (+15,857). Reverted. |
| R20 | Per-context count limits | rejected | 1,648,657 | 1,517,469 | 0 | 0 | Measured before revert: adv 1,652,107 (+3,450), Kodak 1,517,427 (−42), raw 746,096 (+577); required raw −3,000. Reverted. |

Raw-mode (`T15_NONE`) deltas, which are the stated criterion for most items:

| ID | raw total after | raw Δ | requirement | result |
|---|---:|---:|---:|---|
| R11 | 757,532 | −483 | ≥2,000 saving | fail |
| R12 | 757,307 | −708 | ≥1,500 on crt+scanline | fail (−25) |
| R13 | 757,069 | −946 | ≥2,000 | fail |
| R14 | 749,722 | −8,293 | ≥2,500 | pass |
| R15 | 752,810 | +3,088 | ≥2,000 saving | fail |
| R16 | 745,519 | −4,203 | ≥4,000 | pass |
| R17 | 745,489 | −30 | no byte gate; ≥1 MiB raw RSS | bytes fail (RSS −1.85 MB) |
| R18 | 745,519 | 0 | bit-identical | pass |
| R19 | 761,376 | +15,857 | ≥6,000 saving | fail |
| R20 | 746,096 | +577 | ≥3,000 saving | fail |

## Final totals vs baseline

| metric | baseline | final | Δ bytes | Δ % |
|---|---:|---:|---:|---:|
| T15 (default) | 1,672,815 | **1,648,657** | −24,158 | **−1.44 %** |
| T15_NONE (raw) | 758,015 | **745,519** | −12,496 | −1.65 % |
| K4 (Kodak) | 1,526,676 | **1,517,469** | −9,207 | −0.60 % |

Per-Kodak-image after R16: kodim05 457,207; kodim15 342,743; kodim19 368,285;
kodim23 349,234 (sum 1,517,469).

Memory (peak RSS, `/usr/bin/time -l`, isolated base build vs final):
* `lcd_subpixel_moire`: base 40.22–40.39 MB, final 41.37–41.47 MB (+~1.0 MiB,
  matching the order-1 table growth exactly).
* `kodim05`: base 177.2–179.2 MB, final 178.8–181.0 MB (measurement noise;
  the only intentional allocation change is +0.97 MiB).

Encode time on kodim05 was too noisy to attribute (repeated runs ranged
10.1–20.9 s for final and 12.3–19.4 s for base on a loaded machine). R18 is
byte-neutral and removes a branch chain; R16 removes hashing from two hot
models. No item was accepted or rejected on timing.

## Format version 9

* `Tuning` gained a derived, non-serialised `format_version: u8`
  (`CURRENT_FORMAT_VERSION = 9` in `src/model.rs`). `Tuning::from_bytes`
  returns 9; `parse_header` overwrites it from `data[5]` after parsing.
* `src/codec.rs` writes version 9, accepts 8 or 9, and rejects others. No
  header layout change; version 8 files parse through the legacy paths.
* v9 gates every model-semantic change: R14's `v>>4` buckets, R16 direct
  order-0/1 indices and the 2^18 order-1 table, R18's lookup (bit-identical,
  applies to both). A v9 file still self-describes everything it needs.
* Legacy check: fixtures encoded by the pre-change binary (v8, raw and YCoCg)
  decode to pixel-identical images; `legacy_version_8_roundtrip` also builds
  v8 containers through `Tuning { format_version: 8, .. }` and round-trips
  `None` / `Diff` / `YCoCg`.

## Files and symbols changed (for merge planning)

* `src/model.rs`
  * `Tuning`: new `format_version` field + `CURRENT_FORMAT_VERSION`.
  * `Model`: new `left_byte: u8` and `direct_index: bool` fields.
  * `Model::predict`: direct `(channel, prefix[, left])` indices for models
    0/1 on 8-bit streams (v9); other models unchanged.
  * `Model::start_byte`: stores `left_byte` / `direct_index`; models 8/9 use
    `v>>4` in v9.
  * `TABLE_BITS[1]` 13 → 18.
  * tests module: exhaustive direct-index uniqueness.
* `src/codec.rs`: `VERSION = 9`; `write_header` writes
  `tuning.format_version`; `parse_header` accepts 8/9 and injects the version.
* `src/tables.rs`: `grad_code` factored out; `GRAD_SIGNED: LazyLock<[u8;511]>`;
  `grad8()` fast path with `grad()` fallback; equivalence test over
  −1024..=1024.
* `tests/roundtrip.rs`: `legacy_version_8_roundtrip`,
  `fuzz_small_sizes_channels_and_modes` (all 1–9 × 1–9 sizes, 1–4 channels,
  all six colour modes, structured + pseudo-random; plus 16-bit cases).
* `docs/progress-batch2.md` (this batch's live log).

## Merge notes

1. **Version-9 scaffolding is shared.** Another batch that also adds
   `Tuning::format_version` or bumps the header version will conflict
   textually here; the value must stay 9 and all new semantics must be gated
   on `format_version >= 9`.
2. **`Model::new_with(total_bytes, tuning)` kept its two-argument signature.**
   This batch briefly used a `raw_stream` flag for R11/R12 but removed it when
   both were rejected, so codec call sites are unchanged.
3. **R16's table growth vs R17's memory recovery.** R17 was reverted only on
   its byte estimate (−38 vs ≥250 needed); it delivered −1.85 MB RSS on the
   256×256 set and would more than pay for R16's +0.97 MiB. If the merged
   batch values the memory ceiling more than the 500 B estimate, R17 can be
   re-landed as-is (64 phases, direct bits=16). With batch-1's R10 (192 raw
   phases) it should instead use the specified 192-phase stride/bits=18; the
   current code has no `phase_count` field, so that merge needs a small
   refactor (`phase` is local to `start_byte`, not stored).
4. **Rejected items are not dead ends.** R13 gave −1,628 adv / −569 Kodak and
   R20 gave −42 Kodak; both failed only the adversarial half-estimate. R13+
   R20 or R17+R16 combinations were not measured together and may interact
   differently; retuning should re-measure both totals.
5. **No recorded encoder-only decisions.** Every v9 semantic is derived from
   the header (version byte + existing colour/channel/bits fields), so decode
   never needs pixels unavailable to it.
6. `cargo fmt --check`, `cargo test --release` and
   `cargo clippy --release --all-targets -- -D warnings` pass at HEAD.
