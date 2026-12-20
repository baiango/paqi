# Round-5 integrated result

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch `r3/batch2`.
All 24 benchmark files verify bit exact.

## Totals

| set | round-5 start (`fd385dc`) | final | delta |
| --- | ---: | ---: | ---: |
| round-5 adversarial 15 | 1,231,943 B | **204,559 B** | **−1,027,384 B (−83.40%)** |
| controls 5 | 385,395 B | **385,194 B** | −201 B |
| Kodak K4 | 1,515,581 B | **1,515,065 B** | −516 B |

Adversarial ratio: **7.02× PNG → 1.16× PNG** (PNG 175,612 B).

## Speed / memory (`kodim05`)

- Instructions retired: **33.52 G** (under 33.93 G ceiling; faster than round-5 start 33.83 G).
- Peak memory footprint: **~92.9 MB**.

## Accepted items integrated

- **Batch 1:** R01 certified local 2D vector reference (slot 30), R03 full-width shifted-Up
  expert (slot 31), compact mixer/prefix/arm-gate follow-up.
- **Batch 2:** R11 vertical-Up normalized match domain, R12 second-vertical-difference
  match domain, R20 materialized normalized-delta buffer (perf).
- **Batch 3:** R21 certified wrapping vertical extrapolation, R28 vertical first-difference
  context 24.
- **Batches 4/5:** accepted items were output-identical performance work (premask/precomputed
  indirect indices, branch-free arithmetic, loop unrolling, additive counter update) on
  independent shims; not folded into this tree because the merged base already carries the
  batch-2 perf layout and instructions are under ceiling. Their branches remain in
  `paqi-r5-4` / `paqi-r5-5`.

Single unconditional encode path preserved: no detectors, feature flags, image-type
dispatch, or per-image mode selection. Legacy v8–v13 decode fixtures pass.
