# Single unconditional encoding path report

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2` (branch `r3/batch2`).
Default encoder path (`EncodeOptions::default()`), 8-bit RGB, every file `--verify`
bit exact.

## One path (no image-type dispatch)

- No `encode_auto` / entropy selector / spatial or period detector / header feature
  flags. Every image is encoded by the same code path.
- Fixed colour transform: 8-bit with >=3 channels always `G, R-G, B-G` (linear
  modular lift, so row/column constants cancel exactly); otherwise `None`.
- Fixed layout: interleaved raster (no channel-planar), no spatial pre-filtering,
  no alignment moves.
- Single container version 12, fixed model geometry (26/30/59 slots), fixed
  balanced preset (20 active context slots, 30 predictor slots).
- Reference prediction lives inside the model: causal row-lag (`q=1..64`) and
  column-lag (`p=1..64`) scoring over already-decoded pixels, always active for
  every image; encoder and decoder derive identical state with no header fields
  or pre-scan.
- CLI: removed `--color`, `--rct`, `--no-rct`; no level switch. One command path.

## Totals (round-3 frozen baselines)

| set | baseline | single path | delta |
| --- | ---: | ---: | ---: |
| Round-3 adversarial 15 | 1,789,902 B | **544,886 B** | −1,245,016 B (−69.56%) |
| Round-2 controls 5 | 319,240 B | **386,774 B** | +67,534 B (+21.15%) |
| Kodak K4 | 1,488,788 B | **1,523,338 B** | +34,550 B (+2.32%) |

Against the original single-path baseline `b559ffa` (before the gated rounds):

| set | `b559ffa` | single path | delta |
| --- | ---: | ---: | ---: |
| Round-3 adversarial 15 | 1,969,599 B | **544,886 B** | **−72.34%** |
| Round-2 controls 5 | 764,827 B | **386,774 B** | **−49.43%** |
| Kodak K4 | 1,526,676 B | **1,523,338 B** | **−0.22%** |

All 24 files (15 adversarial, 5 controls, 4 Kodak) verify `ok, bit exact`.
Existing v8/v9/v10/v11 containers remain decode-compatible; legacy explicit
colour modes remain only on the library test path, not the default encoder.

## Speed and memory (`kodim05`)

- Instructions retired: **30,845,540,869** (30.85 G) — +3.0% vs 29.94 G baseline,
  under the 32.93 G ceiling.
- Peak memory footprint: ~114.7 MB (~109.4 MiB).

## Why Kodak/controls differ from the gated round-2 numbers

The round-2/round-3 detector modes could pick raw for independent-channel
controls and YCoCg for photos; that per-image dispatch is exactly what was
removed. With one fixed linear lift the model still improves all three sets
relative to the original single-path `b559ffa` build, while staying one code
path. Known remaining gaps in this pass: no shifted-phase row reference
(`rowbase_shift`), and column reference lacks a dedicated DC context slot.
