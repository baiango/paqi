# Speed budget

Measured on `kodim05` (768×512 RGB, 0.39 Mpx) with `/usr/bin/time -l`, using **retired
instructions** rather than wall time: the machine was under an unrelated load of 13–22,
and wall-clock A/B spread was 2.4–5.3 s for the same binary. Instruction counts are
stable across runs and independent of scheduler contention.

| build / level | instr | vs base L3 | peak RSS | T15 adv | K4 Kodak |
|---|---:|---:|---:|---:|---:|
| base `b559ffa`, L3 | 29.7 G | — | 170 MiB | 1,672,815 | 1,526,676 |
| merged, L1 | **28.6 G** | **−4%** | **79 MiB** | 748,600 (−55.3%) | 1,555,826 (+1.9%) |
| merged, L2 | 32.4 G | +9% | 117 MiB | 720,731 (−56.9%) | 1,488,788 (−2.5%) |
| merged, L3 | 36.1 G | +21% | 175 MiB | 704,789 (−57.9%) | 1,484,777 (−2.7%) |

The CLI no longer exposes a level switch: it always uses the level 2 preset, so
every run has identical cost and output. Levels 1 and 3 remain available to
library callers through `Tuning::level()` for experiments.

## What this means

- **Level 1 is cheaper than the old default in every dimension**: 4% fewer instructions,
  54% less memory, and 55% smaller files on the adversarial set. On Kodak it is 1.9%
  larger, which is the expected price of the reduced model.
- **Level 2 is the balanced point**: +9% instructions and −31% memory against the old
  default, while beating it by 57% on the adversarial set and 2.5% on Kodak.
- **Level 3 costs +21% instructions for the last 1%**: it saves 15,942 B (2.2%) more than
  L2 on the adversarial set and 4,011 B (0.27%) more on Kodak, with 50% more memory than
  L2. Only worth it when bytes matter more than CPU.

## Cost attribution (L3, kodim05)

| stage | instructions | delta |
|---|---:|---:|
| base | 29.7 G | — |
| + batch 1 (colour/layout, incl. transform prepass) | 30.3 G | +0.6 G |
| + batch 2 (contexts) | 31.9 G | +1.6 G |
| + batch 4 (R37 predictor rescue) | 36.3 G | +4.4 G |
| + batch 5 (match/indirect) | 36.0 G | −0.3 G |
| + batch 3 R21 (sparse mixer) | — | **reverted** |

The transform prepass (R01's three entropy scans plus R05's shift search) costs only
~0.6 G, about 2% — it is not the problem. R37's predictor rescue is the single largest
cost at ~4.4 G (15%) for 17,517 B on the adversarial set and 29,075 B on Kodak, which is
a defensible trade at L3.

## Reverted for speed

**R21 "skip zero mixer inputs" was a pessimisation.** It rebuilt an active-index vector
on every `set_inputs` call (once per bit) and then iterated it; with most mixer inputs
nonzero the bookkeeping outweighed the skipped multiplies. It was byte-identical, but
cost ~10.9 G instructions at L3 (36.0 G → 46.9 G). Reverted in the integration branch;
the per-batch report remains in `docs/impl-batch3.md`.

## Micro-optimisation kept

`find_horizontal_shift` evaluated `(x + dx).rem_euclid(w)` per pixel per candidate.
It now precomputes one index row per candidate: one division per column instead of one
per pixel. Output is byte-identical (verified on all 19 benchmark files).
