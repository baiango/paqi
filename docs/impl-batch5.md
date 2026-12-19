# Implementation batch 5 report

Worktree `../paqi-impl-5`, branch `impl/batch5`, base `b559ffa`.

All numbers are `-l 3` byte totals from `paqi compress ... --compare-png --verify`
(bit-exact on every run). Baselines at the base commit:

| metric | base |
| --- | ---: |
| T15 (frozen adversarial set, default YCoCg) | 1,672,815 |
| T15_NONE (same set, `--color none`) | 758,015 |
| K4 (kodim05/15/19/23) | 1,526,676 |

Deltas for rejected items are against the totals current at the time of the
trial, so the chain is R41 -> R44 -> R49 -> R50.

## Items

| ID | title | status | adv after | Kodak after | adv Δ | Kodak Δ | notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| R41 | Six-byte match contexts on small images | accepted | 1,670,266 | 1,526,676 | −2,549 | 0 | Adds the v9 gate. Default total beats the 2,000 B gate; the raw sub-gate is missed (T15_NONE −68 B, needs −2,000) because the short repeats surface mostly in YCoCg chroma. Kodak byte-exact. |
| R42 | Two-way match candidates on small images | reverted | 1,670,123 | 1,526,676 | −143 | 0 | Raw gain 9 B vs the 3,000 B gate. The 2^18-slot table already makes collisions rare at 196,608 bytes, so the second way almost never changes the choice. |
| R43 | Channel-specific match confidence | reverted | 1,669,661 | 1,526,382 | −605 | −294 | Kodak improved but the adversarial total gained only 605 B (gate 1,500) and raw grew 21 B. Split confidence leaves too few samples per channel/len/bit slot. |
| R44 | Word-at-a-time match hash | accepted | 1,670,318 | 1,526,853 | +52 | +177 | Byte-identity is impossible for a hash replacement; the item allows it. Deltas are +0.003 % / +0.012 %, inside the item's 0.05 % (836 B) bound. Median encode time is not attributable under load. |
| R45 | Match position zero sentinel fix | reverted | 1,670,318 | 1,526,853 | 0 | 0 | Premise does not hold: this model stores the *next* position and only inside `pos >= hash_len`, so a stored candidate is always >= 6 and `cand > 0` never rejects a real match. `pos+1` encoding is a provable no-op; there is no position-zero match to find. |
| R46 | Quantised indirect history | reverted | 1,665,708 | 1,527,264 | −4,610 | +411 | Best adversarial gain of the batch but the MED term costs 411 B on Kodak; both the item test and the batch rule forbid any Kodak increase. |
| R47 | Indirect mismatch hysteresis | reverted | 1,670,638 | 1,527,107 | +320 | +254 | Worse on both totals; keeping a stale value through a real context change costs more than the stability gains. |
| R48 | Channel-specific indirect confidence | reverted | 1,670,309 | 1,526,774 | −9 | −79 | Only 9 B adversarial gain (gate 1,000); indirect contexts are too sparse to split four ways. |
| R49 | Disable indirect at levels 1/2 | accepted | 1,670,318 | 1,526,853 | 0 | 0 | Level 3 byte-identical. L1: T15 1,817,005 -> 1,811,854, K4 1,616,808 -> 1,616,202, RSS 95.3 -> 78.5 MB. L2: T15 1,690,974 -> 1,684,984, K4 1,536,269 -> 1,535,404, RSS 136.7 -> 120.4 MB. Levels 1/2 shrank instead of growing at most 0.10 %. |
| R50 | Interior neighbourhood fast path | accepted | 1,670,318 | 1,526,853 | 0 | 0 | T15, T15_NONE and K4 all byte-exact. |

Accepted: **4 of 10** (R41, R44, R49, R50). Reverted: R42, R43, R45, R46, R47, R48.

## Final totals

| metric | base | final | Δ | % |
| --- | ---: | ---: | ---: | ---: |
| T15 | 1,672,815 | 1,670,318 | −2,497 | −0.149 % |
| T15_NONE | 758,015 | 757,954 | −61 | −0.008 % |
| K4 | 1,526,676 | 1,526,853 | +177 | +0.012 % |

The K4 increase is entirely R44's collision re-bucketing (+177 B); every
ratio item that was accepted (R41, R49, R50) left Kodak exactly unchanged.

The batch's aggregate gate (T15_NONE <= 746,258) is **not** met: it depended on
R46 (−3,088 raw) and R42/R43/R48, which all failed their own Kodak or gain
tests. T15_NONE ends at 757,954, 61 B below the base commit.

## Files and symbols changed

* `src/codec.rs`: `VERSION` 9, new `MIN_VERSION` 8, `parse_header` accepts 8..9
  and derives `tuning.format_version` from the version byte.
* `src/model.rs`: `Tuning::format_version` (derived, not serialized);
  `Tuning::level(1|2)` sets `use_indirect=false`; `indirect_hash` helper
  (v9 quantised path, v8 legacy); `Frame::neighbours_interior` /
  `neighbours_generic` + `Neighbours`; `Model::new_with` allocates
  `IndirectModel::disabled()` when the model is off and skips
  begin/predict/update/end for it; `start_byte` reads the neighbourhood once
  through the new loader.
* `src/match_model.rs`: `min_match`/`hash_len` fields (6/6 below 262,144 B,
  8/6 above and for v8), word-at-a-time `hash`, tests for lengths 5–8, the
  size boundary, little-endian words and six-byte zero padding.
* `src/indirect.rs`: `disabled()` stand-in.
* `tests/roundtrip.rs`: `indirect_toggle_roundtrip`,
  `fast_levels_skip_the_indirect_model`,
  `version_eight_streams_decode_on_the_legacy_path`.
* `docs/progress-batch5.md`: per-item progress log.

## Merge notes

* The v9 gate is the shared piece: `Tuning::format_version` is derived from the
  header and never serialized, so header layout is unchanged and all v8 files
  still decode (covered by the new roundtrip test). Any batch that changes
  model semantics must gate on `format_version >= 9` the same way.
* R41 and R44 both touch `match_model.rs`; R44's `hash` assumes the caller
  passes either 6 or 8 bytes. R42 (two-way candidates) conflicts with the
  hash-length fields if merged later; it was not accepted.
* R46/R47/R48 all touch `IndirectModel`; none were accepted, so indirect is
  untouched at level 3 except the level gating from R49.
* R49 changes only tuning presets plus the call gates, so a branch that keeps
  indirect enabled at levels 1/2 merges cleanly by dropping the two preset
  fields.
* R50 renames the neighbour reads but not their values; a branch that adds a
  new same-channel neighbour read should extend `Neighbours` and both loaders
  so the interior path stays bit-identical.
* `cargo fmt --check`, `cargo test --release` (25 lib + 7 + 1 + 6 + 16 tests)
  and `cargo clippy --release --all-targets -- -D warnings` pass at HEAD.
