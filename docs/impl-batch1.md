# paqi implementation batch 1 — report

Base: `b559ffac940532da7b646d0e6d3e7d18b790c18f`, branch `impl/batch1`.
All numbers are `-l 3` byte counts, deterministic. Wall-clock timings were
unreliable because five agents shared the machine, so they are marked
indicative and never used to accept or reject an item.

Baselines re-measured at the base commit: T15 (default) **1,672,815 B**,
K4 **1,526,676 B**.

## Items

Adv and Kodak totals are the totals *after* the item (or after its revert for
reverted items). Deltas are relative to the previous accepted state.

| ID | title | status | adv total after | Kodak total after | measured adv Δ | Kodak Δ | notes |
|---|---|---|---:|---:|---:|---:|---|
| R01 | Conditional-entropy auto raw/YCoCg | ACCEPTED | 758,015 | 1,526,676 | −914,800 (−54.69%) | 0 | Exact match to the estimate. All 15 synthetic images select raw; all four Kodak images keep YCoCg. Integer Q16 log2 by repeated squaring; 0.9 guard. |
| R02 | Guarded Diff candidate | ACCEPTED | 758,015 | 1,522,416 | 0 | −4,260 (−0.28%) | Only `kodim15` switches (345,035 → 340,775 B), exactly as predicted. `--color best` untouched. |
| R03 | Raw channel-planar layout | ACCEPTED | 743,995 | 1,522,416 | −14,020 (−1.85%) | 0 | Format version 9 begins here. Bit 6 selects one continuous stream in channel-plane order; contexts 6/12/13/18/19 use spatial fallbacks and predictor experts 14/15 stay reset. `T15 --color none` is identical. |
| R04 | Dense raw palette ranks | REVERTED | 743,995 | 1,522,416 | 0 (candidate was −2,223) | 0 | Implemented fully (code 5, per-channel tables, v9 header, rank inverse before CRC) and measured **741,772 B**: only −2,223 vs R03, versus the required ≥11,000 B (half of −22,000). g1 fell 338,484 → 336,261 B. A palette is a bijection per channel and R03's planar layout had already removed the cross-channel contexts it could help, so the estimate was not reachable. Reverted with `git checkout`. |
| R05 | Reversible aligned YCoCg candidate | ACCEPTED | 732,176 | 1,522,416 | −11,819 (−1.59%) | 0 | Only `tiled_hall` switches: 40,707 → 28,888 B; `sphere_anaglyph` stays raw because it misses the 0.9 gate. −11,819 is 66% of the −18,000 estimate and clears the ≥9,000 gate on the two named images. |
| R06 | Do not clone raw input | ACCEPTED | 732,176 | 1,522,416 | 0 | 0 | All 19 T15+K4 `.paq` files byte-identical. `--color none` peak RSS on kodim05 177,078,272 B vs 180,158,464 B on the YCoCg path (single run, shared machine, indicative). |
| R07 | Table-driven CRC32 | ACCEPTED | 732,176 | 1,522,416 | 0 | 0 | Byte-identical outputs. `LazyLock` 256-entry table; CRCs cross-checked against the old loop for every byte and buffers up to 1 MiB. Timing too noisy to quote (10.6–14.2 s kodim05 on the loaded machine). |
| R08 | Two-byte arithmetic flush | REVERTED | 732,176 | 1,522,416 | 0 | 0 | The premise is wrong for this coder: after the final normalisation the interval can be narrower than 2^16 and `x1`'s low bits are non-zero, so the decoder's zero-filled 2-byte value can fall below `x1`. The existing 100k-bit roundtrip fails at its last bits; the new 1,000,000-bit adversarial test also fails. The 4-byte flush stays. Reverted. |
| R09 | Enum-coded output extension | ACCEPTED | 732,131 | 1,522,404 | −45 | −12 | Exactly the predicted 3 B × 15 and 3 B × 4. One code byte in v9 (0 none, 1 png … 7 tga; 8–255 rejected); v8 keeps the length+string field and has a fixture test. |
| R10 | Raw 24×8 raster phase | REVERTED | 732,131 | 1,522,404 | 0 (candidate was +650) | 0 | Implemented in `hashes[17]` for channel-planar raw streams. Measured **732,781 B**: every raw file grew slightly (lcd +60, fm +93); the ≥3,000 B saving gate failed. The 192 phases fragment counters more than the extra period helps. Reverted. |

Accepted: **7 of 10** (R01, R02, R03, R05, R06, R07, R09).

## Final totals

| set | baseline | final | Δ | |
|---|---:|---:|---:|---|
| T15 default | 1,672,815 | **732,131** | −940,684 | **56.23% smaller** (43.77% of baseline) |
| K4 default | 1,526,676 | **1,522,404** | −4,272 | −0.28% |

`T15 --color none` after R03 was 743,995 B (R10 reverted, so it remains that).
Every file in both sets verifies bit-exact (`--compare-png --verify`).

Item-sum target was 686,940 B and the checklist bound 735,000 B: the checklist
bound is met; the optimistic item-sum target is not, because R04 and R10 were
reverted and R03/R05 landed below their estimates.

## Top wins

1. **R01 −914,800 B** (54.69% of the baseline) — per-image raw/YCoCg choice.
2. **R03 −14,020 B** — channel-planar raw layout, a single arithmetic stream.
3. **R05 −11,819 B** — aligned YCoCg; `tiled_hall` alone fell 29%.

## Files and symbols changed (merge planning)

`src/codec.rs`
- `VERSION = 9`, `VERSION_MIN = 8`; `parse_header` accepts 8..=9.
- `Header`: new `channel_planar: bool`, `align: Option<(i8, i8)>`; palette did
  not land, so there is **no** palette field in the committed tree.
- Colour/layout decisions: `encode_with` (forces `tuning.format_version = 9`),
  new `encode_auto`, new `encode_workspace` (takes colour + optional align),
  `encode_one` (borrows when colour is `None`), `encode_payload` /
  `decode_payload` (extra `channel_planar` argument and plane-order loops).
- Entropy statistics: `log2_q16`, `hist_conditional_entropy`,
  `conditional_entropy_total` (plus golden/monotonic tests).
- Header/extension: `ext_code`, `ext_name`, `write_header`, `parse_header`
  (v9 colour is `flags & 0x3f`, bit 6 channel-planar; align shifts at offset
  30 for colour 6; ext code byte after tuning/align/split).
- CRC: `CRC32_TABLE` (`LazyLock`), `crc32_step` (table form).

`src/image.rs`
- `ColorMode::AlignedYCoCg` (stored code 6), `to_u8`/`from_u8` arms.
- `ALIGN_SHIFTS`, `shift_candidates`, `find_horizontal_shift`,
  `rotate_plane_horizontal`, `color_forward_aligned`, `color_inverse_aligned`.
- `color_forward`/`color_inverse` ignore code 6 (handled explicitly).

`src/model.rs`
- `Tuning::format_version: u8` (derived; `from_bytes` yields 8 and
  `parse_header` overwrites it).
- `Model.channel_planar` and `Model::new_with(total, tuning, channel_planar)`
  (signature change: all call sites are in `codec.rs`).
- `start_byte`: contexts 6/12/13/18/19 spatial fallbacks and preds 14/15
  reset under `channel_planar`. (R10's phase change is **not** present.)

`src/main.rs`
- `color_name` arms for `AlignedYCoCg` (and, while R04 existed,
  `RawPalette`; that arm was removed with the revert).

`tests/roundtrip.rs`, `tests/fuzz_roundtrip.rs`
- Auto may now store `None`, `Diff` or `AlignedYCoCg`; fuzz assertion updated.
- New tests: planarity/prefixes/1–4 channels, v8 header fixture, extension
  codes and malformed header codes, rotation and aligned-transform identity
  for widths 1–25, deterministic shift ties, aligned selection.

`src/arith.rs` — unchanged (R08 reverted).

## What a merge engineer must know

1. **Version 9 is the current container.** v8 files still parse (old colour
   mask `&0x7f`, length+string extension, no align field). Any batch adding a
   version-9 header field must place it after tuning and coordinate with the
   colour-6 align bytes and the extension code byte; offsets are no longer
   fixed at 30/31.
2. **Colour codes taken now:** 1 none, 2 Diff, 3 Zigzag, 4 YCoCg, 6 aligned
   YCoCg. Code 5 (palette) is free because R04 was reverted; if another batch
   adds it, extend the `channel_planar` semantic check in `parse_header`
   (currently `None` only) and decide field order relative to code 6.
3. **`Model::new_with` has three arguments** and `Model` carries
   `channel_planar`. Any branch also editing `start_byte` contexts 6/12/13/18/19
   or the phase context 17 will conflict textually; resolve by keeping the
   `channel_planar` fallbacks.
4. **R08 must not be retried naively.** Two flush bytes are not a valid
   terminal code for this carryless coder; a future attempt needs a proof or a
   different flush strategy, not just deleting two loop iterations.
5. **R10's 24×8 phase is not in the tree.** If another batch wants it, note it
   regressed every raw file here (+650 B total); it is likely incompatible with
   the channel-planar layout rather than with the base raster stream.
6. **Benchmark temp paths collide.** All five agents share `/tmp`; the batch's
   `T15`/`K4` commands write `/tmp/paqi-r-*.paq`, which races. This run used
   `/tmp/paqi-impl1-{r,k,n}-*.paq`; same commands otherwise.
7. `README.md` still documents format version 8 and the old static colour
   default. It was deliberately left untouched to reduce merge conflicts; the
   file-format and “How it works” sections need one post-merge update.
