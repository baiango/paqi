# PAQI AVM syntax entropy coder

`src/avm_entropy.rs` adds a PAQI binary context-mixing entropy backend for AVM
syntax decisions. It does not compress the range-coded OBU bytes. Instead it
replaces AVM's range coder over the tile decision stream:

- AVM's CDF probability is the base predictor.
- PAQI's carryless binary arithmetic coder writes the decisions.
- New PAQI context models mix the base probability with call-site/CDF-context
  bit histories, calibrated probability buckets, CDF-shape histories, and
  per-CDF-node histories through a logistic mixer.

The backend is exported as a C ABI from `libpaqi.dylib` and used by a PAQI
decoder hook in `avm-fast`'s `avm_dsp/bitreader.{c,h}`. The hook supports:

- `PAQI_ENCODE=<stream>`: decode an existing AVM OBU normally and write the
  same syntax decisions through the PAQI entropy encoder.
- `PAQI_DECODE=inline`: read the tile payload as a PAQI entropy stream instead
  of invoking the range decoder, while still using the AVM decoder for all
  syntax/pixel reconstruction. `PAQI_DECODE=<file>` also accepts an external
  stream.

The helper `scripts/avm_paqi_recompress.py` converts an OBU into a `.paqi` file
by replacing the trailing single-tile range-coded payload with the PAQI stream
and updating the OBU length field. See `scripts/avm_fast_paqi_entropy.patch`
for the decoder hook patch.

## Measured `q210` results

| OBU | original OBU | PAQI stream | `.paqi` file | saved |
| --- | ---: | ---: | ---: | ---: |
| `deblk_q210.obu` | 10,855 B | 10,772 B | 10,805 B | +50 B |
| `no_lf_q210.obu` | 10,839 B | 10,749 B | 10,781 B | +58 B |
| `q210.obu` | 10,911 B | 10,795 B | 10,878 B | +33 B |
| `cu2_q210.obu` | 11,062 B | 10,929 B | 11,021 B | +41 B |

All four `.paqi` files decoded directly with the PAQI-enabled `avmdec`
(`PAQI_DECODE=inline`) to y4m output whose MD5 is identical to decoding the
original OBU with the same `avmdec` binary.

## Usage

```sh
# Build PAQI (also builds target/release/libpaqi.dylib)
cargo build --release

# Recompress an AVM OBU into a PAQI-entropy OBU
AVMDEC=/path/to/avm-fast/build-cpu/avmdec \
  python3 scripts/avm_paqi_recompress.py stream.obu

# Decode the .paqi directly with the PAQI-enabled avmdec
PAQI_ENTROPY_LIB=$PWD/target/release/libpaqi.dylib PAQI_DECODE=inline \
  /path/to/avm-fast/build-cpu/avmdec -o stream.y4m stream.obu.paqi
```
