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
raster coefficient grid. The Rust study models the 32x32 DCT_DCT subset in
AVM's causal reverse-scan order (EOB known, coefficients decoded from EOB-1
down to 0; EOB-1 is implied nonzero). Context features only use already
decoded higher-scan coefficients, earlier blocks, and the current block's
partial statistics.

## Dataset (q210 still)

- 11,734 transform blocks, 14,315 nonzero `dqcoeff` values in
  11,326,592 coefficient slots.
- 10,528 blocks are 32x32 DCT_DCT; 3,290 are active (EOB > 0) with EOB sum
  16,760 and 12,450 nonzero coefficients (87% of all nonzero coefficients).
- Residual is very low-frequency: 12,035 of 14,315 nonzero values are DC
  (top-left coefficient), 689 are at frequency (0,1), 287 at (1,0).
- Plane dequant steps observed as GCDs: luma 264, chroma 528. Results code
  levels `|dqcoeff| / step`, preserving signs and exact magnitudes.
- Neighbour-support predictor (co-located support from already-decoded left
  or top 32x32 block at the same coefficient position): on 4,515 slots with a
  neighbour, precision 0.807, recall 0.405 (1,338 hits / 1,659 predicted /
  3,305 actual nonzero).

## Model comparison

Three causal models code, in reverse scan order: significance (zero/nonzero,
except the implied EOB-1 coefficient), sign for nonzeros, and magnitude level
bits. `zero/static` uses only plane/bit-position priors; `freq-context` adds
frequency/EOB/scan-position contexts; `PAQI mixed` uses hierarchical backoff
context chains and a logistic mixer combining:

- frequency/position and EOB contexts,
- causal in-block higher-scan coefficients (predecessors, right/down raster
  neighbours) and partial block energy/nonzero/max-level state,
- co-located left/top neighbour-block coefficient support and levels,
- EOB/pattern/bit-history contexts (previous significance mask, zero run).

Signs are coded as raw 1-bit bypass (the data shows no compressible sign
bias).

| component | zero/static | freq-context | PAQI mixed |
| --- | ---: | ---: | ---: |
| significance | 1,421.7 B | 1,326.0 B | **1,255.0 B** |
| sign | 1,556.2 B | 1,556.2 B | 1,556.2 B |
| magnitude | 3,245.0 B | 3,300.3 B | **2,450.6 B** |
| **total** | **6,223.0 B** | **6,182.5 B** | **5,261.9 B** |

PAQI mixed saves **961.1 B (15.4%)** over the zero/static model and **920.6 B
(14.9%)** over the frequency-only context model on this residual subset. This
is 717.5 B (12.0%) smaller than the earlier forward-order four-context mixer
(5,979.4 B).

The full AVM q210 OBU is about 10.8 KB including headers, syntax, EOB/block
metadata and the remaining transform-block geometries outside this 32x32
subset.

## Reusable PAQI residual model API

`src/residual_model.rs` packages the hierarchical backoff + logistic-mixer
residual model as a PAQI library component, compiled into
`target/release/libpaqi.dylib` with a C ABI for the patched dav2d coefficient
reader:

- `paqi_residual_enc_new`, `paqi_residual_dec_new`
- `paqi_residual_enc_sig` / `paqi_residual_dec_sig`
- `paqi_residual_enc_mag` / `paqi_residual_dec_mag`
  (6-bit magnitude-level tree, MSB-first, `bitpos` and `prefix`)
- `paqi_residual_enc_sign` / `paqi_residual_dec_sign` (raw bypass bit)
- `paqi_residual_enc_finish`, `paqi_residual_enc_data`,
  `paqi_residual_enc_clear`, `paqi_residual_dec_free`

Context is passed per event as a `ResidualContext` struct matching the causal
reverse-scan features used in the offline study: plane, coefficient position,
scan index, EOB, partial block state, significance mask/zero run, darker
neighbour support/levels and block energy buckets. The model uses the same
four significance chains and five magnitude chains as the best offline model
(5,261.9 B on the studied 32x32 subset) and has an arithmetic-coder roundtrip
test. It is ready to be called from dav2d's coefficient parsing hooks; dav2d
still needs call-site wiring that supplies the feature struct per residual
event.
