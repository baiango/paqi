# Round-8 integrated result

Worktree `/Users/arin/.local/share/opencode/worktree/a2412e/paqi-r3-2`, branch `r3/batch2`.
All 24 benchmark files verify bit exact.

## Totals

| set | round-8 start (`3268f2c`) | final | delta |
| --- | ---: | ---: | ---: |
| round-8 adversarial 15 | 918,087 B | **478,318 B** | **−439,769 B (−47.90%)** |
| controls 5 | 383,886 B | **384,799 B** | +913 B (+0.24%) |
| Kodak K4 | 1,514,567 B | **1,514,188 B** | −379 B |

Adversarial ratio vs PNG (731,835 B): **1.25× PNG → 0.654× PNG**.

## Speed / memory (`kodim05`)

- Instructions retired: **32.76 G** (32,760,969,597–32,762,548,734), under 33.93 G ceiling.
- Peak memory footprint: ~98.5 MB.

## Accepted items integrated

- Batch 1: R01 delayed joint row directory, R03 independent raw lane directories,
  R05 two DC hypotheses, R08 prefix boost for copies.
- Batch 2: R11 joint vertical residue recurrence, R16 centered wrapped slopes,
  R17 median across cycles, R18 raw vertical cancellation, R19 low-nibble suffix,
  R20 full-copy confidence by column.
- Batch 3: R21 raw horizontal gradients, R24 two-row raw gradient, R25 small residual
  distribution, R26 infer G residue, R27 transfer nonzero low-step residues,
  R28 vertical raw slope modes, R29 raw vertical alphabet mass, R30 binary horizontal
  raw steps.
- Batch 4: R31 tile gradient stencil, R32 quantized tile error mass.
- Batch 5: R41 transpose row differences, R43 dense active counter indices,
  R47 clear only retired experts, R48 cache recurrence coordinates, R49 short raw
  suffix certificate, R50 binary vertical pair evidence.

Single unconditional encode path preserved; legacy v8–v16 decode fixtures pass,
`cargo test --release` green.

## Cumulative persistent image benchmark (script-only, 125 images)

Runner: `python3 /Users/arin/work/paq-image/scripts/image_benchmark.py` with the final
accepted binary copied to `/Users/arin/work/paq-image/target/release/paqi`.

```
Per round:
  round1: n=15 paqi=  1057641 png=  1345769 ratio=0.79
  round2: n=20 paqi=   451557 png=   675601 ratio=0.67
  round3: n=15 paqi=   315230 png=   366838 ratio=0.86
  round4: n=15 paqi=   169760 png=   258753 ratio=0.66
  round5: n=15 paqi=   151340 png=   175612 ratio=0.86
  round6: n=15 paqi=   411701 png=   683823 ratio=0.60
  round7: n=15 paqi=   905849 png=  1065062 ratio=0.85
  round8: n=15 paqi=   478318 png=   731835 ratio=0.65

Per role:
  adversarial: n=120 paqi=  3556597 png=  4793090 ratio=0.74
  control: n= 5 paqi=   384799 png=   510203 ratio=0.75

TOTAL: n=125 paqi=3941396 png=5303293 ratio=0.74
```
