# Round-4 integrated result (single unconditional encode path)

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch `r3/batch2`.
All five round-4 batches were integrated; every benchmark file verifies `ok, bit exact`.

## Totals (round-4 set, controls, Kodak)

| set | round-4 start | final | vs start | original `b559ffa` |
| --- | ---: | ---: | ---: | ---: |
| round-4 adversarial 15 | 1,286,529 B | **319,339 B** | −967,190 B (−75.18%) | 1,969,599 B (−83.79%) |
| round-2 controls 5 | 386,774 B | **385,395 B** | −1,379 B | 764,827 B (−49.61%) |
| Kodak K4 | 1,523,338 B | **1,515,581 B** | −7,757 B | 1,526,676 B (−0.73%) |

The adversarial set drops from 4.97× PNG to **1.23× PNG** (PNG 258,753 B).
Single unconditional encode path retained: no detectors, no feature flags, no
per-image mode dispatch.

## Speed / memory (`kodim05`)

- Instructions retired: **33.83 G** (two runs 33,832,575,765 / 33,831,926,324),
  under the 33.93 G ceiling; +9.7% vs the 30.845 G round-start single-path build.
- Peak memory footprint: **86.1 MB** (down from ~114.7 MB, R41 active-slot allocation).

## Accepted items across batches

- Batch 1 (R01-R10): R01, R02, R03, R04, R10 — robust multi-lag reference scores,
  dual-timescale decay, top-4 row lags, 3 column-lag candidates, v13 base.
- Batch 2 (R11-R20): R11, R17, R19 — causal shifted-row reference search,
  causal prefix retargeting, candidate-switch hysteresis.
- Batch 3 (R21-R30): R21 — within-row multi-period candidate revalidation.
- Batch 4 (R31-R40): R37, R39, R40 — two-axis raw/transformed activity mixer gate,
  RGBA raw-B source terms, causal source-neighbourhood cache.
- Batch 5 (R41-R50): R41, R42, R50 — active-slot table allocation, DC-normalized
  second match domain, output reservation / arithmetic hot path.

Batches 4 and 5 were applied concurrently on separate snapshots and reconciled by
cherry-picking R41/R42/R50 cleanly on top of the batch-4 final tree; all 24 outputs
verified bit-exact. Legacy v8-v12 decode fixtures still pass.

## Notes

- `cargo build` emits two harmless dead-code/unused-attribute warnings left by the
  accepted items; `cargo test --release` passes (53 lib + integration suites).
- CLI remains fixed to one path/setting; no colour or level switches.
