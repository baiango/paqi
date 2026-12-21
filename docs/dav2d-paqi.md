# dav2d as decoder for PAQI entropy streams

The encoder remains `avmenc` from `avm-fast` (unchanged, normal range-coded
OBU output). The decoder is patched `dav2d` reading PAQI-coded tile decision
streams.

## Integration
- `integrations/dav2d/dav2d_paqi.patch` patches `src/msac.h`, `src/msac.c`,
  and `src/decode.c` at dav2d commit `6fbce20`.
- `integrations/dav2d/COPYING` carries dav2d's BSD-2-Clause notice.
- `scripts/dav2d_paqi_recompress.py` transcodes an existing AVM OBU into a
  `.paqi` file using patched dav2d's `PAQI_ENCODE` mode and updates the OBU
  length framing.
- Build dav2d with `-Denable_asm=false -Dbitdepths=8 -Dbuildtype=release`:
  tested library is ~1.0 MB, CLI ~53 KB.

## Results on q210 OBUs

| OBU | original OBU | PAQI stream | `.paqi` file | saved |
| --- | ---: | ---: | ---: | ---: |
| `deblk_q210.obu` | 10,855 B | 10,771 B | 10,804 B | +51 B |
| `no_lf_q210.obu` | 10,839 B | 10,754 B | 10,786 B | +53 B |
| `q210.obu` | 10,911 B | 10,789 B | 10,872 B | +39 B |
| `cu2_q210.obu` | 11,062 B | 10,929 B | 11,021 B | +41 B |

Each `.paqi` file decoded with `PAQI_DECODE=inline` patches dav2d to y4m output
whose MD5 exactly matches decoding the original OBU with the same dav2d build.
For `deblk_q210.obu`, the raw YUV also matches `avmdec` byte-for-byte.

## Usage

```sh
# encoder stays unmodified avmenc -> stream.obu
# PAQI --config av2 transcodes OBU -> .paqi and verifies via dav2d:
PAQI_DAV2D=/path/to/dav2d/build/tools/dav2d \
PAQI_DAV2D_LIBDIR=/path/to/dav2d/build/src \
PAQI_ENTROPY_LIB=$PWD/target/release/libpaqi.dylib \
  ./target/release/paqi compress stream.obu --config av2 -o stream.paqi --verify

# decode .paqi via patched dav2d:
PAQI_DAV2D=/path/to/dav2d/build/tools/dav2d \
PAQI_DAV2D_LIBDIR=/path/to/dav2d/build/src \
PAQI_ENTROPY_LIB=$PWD/target/release/libpaqi.dylib \
  ./target/release/paqi decompress stream.paqi -o stream.y4m
```

The equivalent standalone Python helper remains
`scripts/dav2d_paqi_recompress.py`; `PAQI_ENTROPY_LIB` defaults to the
`libpaqi.dylib` beside the `paqi` executable when available.
