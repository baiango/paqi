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
- The hook uses POSIX `dlopen`/`dlsym`; the C default library name is
  `libpaqi.dylib` (set `PAQI_ENTROPY_LIB` on Linux/other platforms). It is
  currently single-frame, single-trailing-tile, and not thread-safe.

## Results on still OBUs

| OBU | original OBU | PAQI stream | `.paqi` file | saved |
| --- | ---: | ---: | ---: | ---: |
| `deblk_q210.obu` | 10,855 B | 10,709 B | 10,742 B | +113 B |
| `no_lf_q210.obu` | 10,839 B | 10,683 B | 10,715 B | +124 B |
| `q210.obu` | 10,911 B | 10,721 B | 10,804 B | +107 B |
| `cu2_q210.obu` | 11,062 B | 10,866 B | 10,958 B | +104 B |
| `q100.obu` | 1,430,473 B | 1,396,854 B | 1,396,965 B | +33,508 B |

Current integrated AV2 entropy model results across the fixed 145-OBU corpus:

| corpus | n | original OBU | PAQI stream | `.paqi` | saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| q210 stills | 4 | 43,667 B | 42,979 B | 43,219 B | +448 B |
| q100 still | 1 | 1,430,473 B | 1,396,854 B | 1,396,965 B | +33,508 B |
| adversarial clips | 5 | 13,094 B | 5,532 B | 5,745 B | +7,349 B |
| `image_benchmark` adversarial images | 135 | 36,328 B | 29,259 B | 33,015 B | +3,313 B |
| **total** | **145** | **1,523,562 B** | **1,474,624 B** | **1,478,944 B** | **+44,618 B** |

Each `.paqi` file decoded with `PAQI_DECODE=inline` patches dav2d to y4m output
whose MD5 exactly matches decoding the original OBU with the same dav2d build.
For `deblk_q210.obu`, the raw YUV also matches `avmdec` byte-for-byte.

## Usage

```sh
# encoder stays unmodified avmenc -> stream.obu
# PAQI --config av2 transcodes OBU -> .paqi and verifies via dav2d:
./target/release/paqi compress stream.obu --config av2 \
  --dav2d /path/to/dav2d/build/tools/dav2d \
  --dav2d-libdir /path/to/dav2d/build/src \
  --paqi-lib $PWD/target/release/libpaqi.dylib \
  -o stream.paqi --verify

# decode .paqi via patched dav2d:
./target/release/paqi decompress stream.paqi \
  --dav2d /path/to/dav2d/build/tools/dav2d \
  --dav2d-libdir /path/to/dav2d/build/src \
  --paqi-lib $PWD/target/release/libpaqi.dylib \
  -o stream.y4m
```

`--paqi-lib` defaults to the platform `libpaqi` shared library (`libpaqi.dylib`
on macOS, `libpaqi.so` on Linux) beside the `paqi` executable when available.
The equivalent standalone Python helper remains
`scripts/dav2d_paqi_recompress.py`.
