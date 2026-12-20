# Round-6 integrated result

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch `r3/batch2`.
All 24 benchmark files verify bit exact.

## Totals

| set | round-6 start (`3eed60a`) | final | delta |
| --- | ---: | ---: | ---: |
| round-6 adversarial 15 | 995,659 B | **434,291 B** | **−561,368 B (−56.38%)** |
| controls 5 | 385,194 B | **384,725 B** | −469 B |
| Kodak K4 | 1,515,065 B | **1,514,643 B** | −422 B |

Adversarial ratio: **1.46× PNG → 0.635× PNG** (PNG 683,823 B).
Persistent benchmark: `bench/image_benchmark` in `/Users/arin/work/paq-image` (script-only,
95 images across rounds 1–6 plus 5 controls), runner `scripts/image_benchmark.py`.

## Speed / memory (`kodim05`)

- Instructions retired: **33.29 G** (under 33.93 G ceiling).
- Peak memory footprint: ~94.2 MB.

## Accepted items integrated

- Batch 1: R00 v15 shim, R01 vertical raw reconstruction, R02 horizontal raw slopes, R10 pooled confidence.
- Batch 2: R11, R12, R13, R14, R16, R18, R19, R20 (vertical recurrence/tables/match calibration).
- Batch 3: R21 diagonal sign per column, R24 local cyclic tile search, R29 column-local shifted Up.
- Batch 4: R35 learn a local column lag.
- Batch 5: R41, R45, R46, R47, R49, R50 output-identical performance items.

Single unconditional encode path preserved; legacy v8–v14 decode fixtures pass,
`cargo test --release` green.
