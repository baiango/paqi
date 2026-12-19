# Round-2 integration report

Branch: `r2/integration` (worktree `../paqi-r2-integration`), base `cec4daa` (`integration`).

## What was integrated and why

All five round-2 branches independently implemented the same core mechanism (v10
header + spatial filtered streams / row-period references) because the largest items
in the spec were prerequisites for the same measured failure. They cannot be merged
as-is: each carries a different v10 header layout and different slot assignment.

The integration therefore takes the **best standalone branch as the base** and adds
only the changes that are orthogonal and conflict-free:

- **`r2/batch3`** (base): R04 interleaved filtered raw streams, R07 direct periodic
  match candidate, R29 two-value indirect entries, R46 rolling match window.
- **R44 from `r2/batch1`**: borrowed mixer inputs (`Mixer::predict_with`/`update_with`),
  rejected on `r2/batch3`'s generic `Model<NM, NP, NI>` with no behavioral change.

Nothing else composed cleanly without rewriting the v10 layout; the other branches'
dimensions are recorded below.

## Result (verified on the integration worktree)

| metric | baseline `cec4daa` | round-2 integrated | delta |
|---|---:|---:|---:|
| adversarial 15 | 1,222,191 B | **76,138 B** | **−1,146,053 B (−93.77%)** |
| controls 5 | 319,240 B | **319,240 B** | 0 (byte-identical v9) |
| Kodak K4 | 1,488,788 B | **1,488,788 B** | 0 (byte-identical v9) |
| kodim05 encode instr | 32.35 G | **29.91 G** | **−7.5%** |
| kodim05 peak RSS | 123.6 MiB | 121.7 MiB | −1.6% |

All 15 adversarial files verify bit exact, controls and Kodak are unchanged v9
containers, `cargo test --release` is green, and v9 containers produced by the old
`integration` binary decode pixel-identically.

Against PNG the adversarial set is now **0.45× PNG** (76,138 vs 165,398 B), versus
7.39× at the start of round 2.

## Per-batch standings (each verified from its own worktree)

| batch | accepted | adversarial | instr | notes |
|---|---:|---:|---:|---|
| 1 | 10/10 | 254,875 B | 29.86 G | R02 hook: 13/15 solved by wrapping-Sub; horizontal only |
| 2 | 5/10 | 87,507 B | 32.16 G | R13 row-Q reference predictor; different v10 layout |
| 3 | 4/10 | 76,138 B | 32.26 G | filtered raw streams + periodic match (chosen base) |
| 4 | 5/10 | 207,540 B | 32.40 G | R37 joint residual LUT, R36 cross-channel LUT |
| 5 | 10/10 | 93,652 B | 31.38 G | R03 Up streams, R39 row-seed; RSS −34% |

The batches are alternative solutions to the same row/column-DC trap, not additive
pieces; their totals should not be multiplied or summed.

## Reproduce

```sh
cd ../paqi-r2-integration
cargo build --release
cargo test --release
./target/release/paqi compress bench/synth2/g3/strata_lut3.png -o /tmp/x.paq --compare-png --verify
```
