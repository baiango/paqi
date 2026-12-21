# Offline AVM quantised-residual study

Goal: measure how predictable AVM's quantised transform residual
(`dqcoeff`, i.e. the decoded transform residual coefficients before inverse
transform) is with PAQI context models, before changing the codec.

The study covers `deblk_q210.obu` from the q210 still. The AVM decoder was
instrumented with `scripts/avm_fast_residual_dump.patch` to write the decoded
`dqcoeff_block` values for every transform block to an `AVMRES1` dump:

```sh
AVM_RESIDUAL_DUMP=residual.bin avmdec -o /dev/null deblk_q210.obu
cargo run --release --example avm_residual_study -- residual.bin
```

The dump records, per transform block: plane, coefficient width/height,
transform type, EOB length, plane sample position, nonzero count, and the
raster coefficient grid. The Rust study uses PAQI's `CounterTable`,
`stretch`/`squash` and a logistic mixer over four context models.

## Dataset (q210 still)

- 11,734 transform blocks, 14,315 nonzero `dqcoeff` values in
  11,326,592 coefficient slots.
- 10,528 blocks are 32x32 DCT_DCT; 3,290 are active (EOB > 0) with EOB sum
  16,760 and 12,450 nonzero coefficients (87% of all nonzero coefficients).
  The study reports this 32x32 subset with the AV2 diagonal scan order.
- Residual is very low-frequency: 12,035 of 14,315 nonzero values are DC
  (top-left coefficient), 689 are at frequency (0,1), 287 at (1,0); only a
  handful of blocks have higher-frequency coefficients.
- Plane dequant steps observed as GCDs: luma 264, chroma 528. Results code
  levels `|dqcoeff| / step`, preserving signs and exact magnitudes.
- Neighbour-support predictor (co-located support from already-decoded left
  or top 32x32 block at the same coefficient position): on 4,515 slots with a
  neighbour, precision 0.807, recall 0.405 (1,338 hits / 1,659 predicted /
  3,305 actual nonzero).

## Model comparison

Three causal models code, in decode order and EOB-given scan order:
significance (zero/nonzero), sign for nonzeros, and magnitude level bits.
`zero/static` uses only plane/bit-position priors; `freq-context` adds
frequency/EOB/scan-position contexts; `PAQI mixed` mixes frequency, within-block
causal neighbour coefficients, co-located neighbouring-block coefficients and
block-state contexts through a logistic mixer.

| component | zero/static | freq-context | PAQI mixed |
| --- | ---: | ---: | ---: |
| significance | 12,784.1 b (1,598.0 B) | 11,474.0 b (1,434.3 B) | **11,167.6 b (1,395.9 B)** |
| sign | 12,516.3 b (1,564.5 B) | 12,553.7 b (1,569.2 B) | 12,538.0 b (1,567.3 B) |
| magnitude | 25,878.5 b (3,234.8 B) | 26,327.8 b (3,291.0 B) | **24,130.0 b (3,016.3 B)** |
| **total** | **6,397.4 B** | **6,294.4 B** | **5,979.4 B** |

PAQI mixed saves **417.9 B (6.5%)** over the zero/static model and **315.0 B
(5.0%)** over the frequency-only context model on this residual subset.
Signs are essentially random (about one bit each), while support and level
magnitudes carry the predictable structure. The full AVM q210 OBU is about
10.8 KB including headers, syntax, EOB/block metadata and the remaining
transform-block geometries outside this 32x32 subset.
