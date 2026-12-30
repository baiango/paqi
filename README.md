# paqi

`paqi` is a 2D context-mixing (PAQ-style) **lossless image compressor** written
from scratch in Rust. It predicts each pixel byte bit-by-bit from its 2D
neighbourhood, mixes the predictions with a logistic network, and codes the
result with a binary arithmetic coder.

* Strong ratios: typically **35–50 % smaller than PNG** on photographs, and
  several times smaller on screenshots / UI graphics.
* **Flat-top5 default profile:** 21 context models and five byte predictors
  feed width-specialized logistic mixers, with compact 16-bit counters,
  adaptive residual/CDF banks, and a causal per-tile linear predictor. Two
  automatic size profiles are supported: small (<2 MB raw, width-16 mixers)
  and large (width-24 mixers). Pixels stay raw (no residual coding) and no
  side map is stored.
* Lossless and verifiable: pixel containers carry a CRC32 of the image data;
  JPEG transcodes reconstruct the original file byte-for-byte.
* Encodes 8-bit RGB/RGBA images through the current flat-top5 format;
  verified structural shortcuts also cover flat/ramp 8-bit gray/RGB images.
  The current decoder accepts only this format, not legacy containers.
* **Baseline JPEG inputs are transcoded in the DCT-coefficient domain**:
  the quantised coefficients and 4:2:0/4:2:2/4:4:4 chroma are entropy-coded
  and the exact original `.jpg` is rebuilt on decompression.
* **AV2/AVM OBU profile:** `paqi compress input.obu --config av2` converts an
  unmodified `avmenc` OBU into a PAQI entropy-coded `.paqi` stream using
  patched `dav2d`, and `paqi decompress` decodes `.paqi` with the same build.
  It is aimed at high-ratio, encode-time-insensitive use cases where compact
  size matters more than encoder throughput, while decode remains practical.
* Self-describing pixel/JPEG containers: decompression needs no options.
* Probabilities, counters and arithmetic coding use integer arithmetic; the
  per-tile Cholesky solve uses deterministic integer fixed-point arithmetic
  before rounding to integer weights, and probability tables are generated
  with pure-Rust `libm`.

## Build and use

```sh
cargo build --release

# images: compress (the .paq file is self-describing)
./target/release/paqi compress photo.png -o photo.paq --compare-png --verify
./target/release/paqi decompress photo.paq -o photo.out.png

# JPEG: lossless DCT-coefficient transcode by default
./target/release/paqi compress photo.jpg -o photo.paq
./target/release/paqi decompress photo.paq -o photo.out.jpg   # byte-identical

# force the 2D pixel model for a JPEG instead
./target/release/paqi compress photo.jpg -o photo.paq --pixels

# flat-top5 is the default image profile
./target/release/paqi compress flat_render.png -o flat_render.paq --verify

# inspect a file
./target/release/paqi info photo.paq

# AV2/AVM OBU profile: transcode an unmodified avmenc OBU and verify via patched dav2d
./target/release/paqi compress stream.obu --config av2 \
  --dav2d /path/to/dav2d/build/tools/dav2d \
  --dav2d-libdir /path/to/dav2d/build/src \
  --paqi-lib $PWD/target/release/libpaqi.dylib \
  -o stream.paqi --verify

# decode .paqi back to y4m via patched dav2d
./target/release/paqi decompress stream.paqi \
  --dav2d /path/to/dav2d/build/tools/dav2d \
  --dav2d-libdir /path/to/dav2d/build/src \
  --paqi-lib $PWD/target/release/libpaqi.dylib \
  -o stream.y4m
```

The AV2 profile requires a patched `dav2d` built from
`integrations/dav2d/dav2d_paqi.patch`; see `integrations/dav2d/README.md` for
the source-patch build and compatibility notes. The encoder remains unmodified
`avmenc` from `avm-fast`, and the current pipeline supports single-frame
single-trailing-tile OBUs.

Example output:

```
input   bench/kodak/kodim05.png  (768x512, 3 channels, 8 bit, 1.12 MiB)
model   flat-top5 profile, 21 contexts + 5 predictors, lr 2^-12, count limit 15, colour G / R-G / B-G
output  kodim05.paq  388177 bytes  (7.90 bpp, 32.9% of raw)
png     785610 bytes  (15.98 bpp, 49.4% of PNG, input file)
time    load 0.00s, encode 0.50s (0.79 Mpx/s)
verify  ok, bit exact (0.80s)
```

Options:

| option | meaning |
| --- | --- |
| `-o`, `--output <path>` | output file |
| `--pixels` | force pixel-model coding for JPEG input |
| `--verify` | decode in memory and compare bit-for-bit |
| `--compare-png` | also report a PNG baseline and the ratio |
| `--config <name>` | input profile: `flat-top5` (default image profile) or `av2` (AVM OBU → PAQI) |
| `--dav2d <path>` | patched `dav2d` CLI (AV2 profile) |
| `--dav2d-libdir <path>` | directory containing `libdav2d` (AV2 profile) |
| `--paqi-lib <path>` | shared `libpaqi` path (AV2 profile; defaults next to `paqi`) |

The image path uses 8-bit `G / R-G / B-G` and the **flat-top5** profile by
default: 21 context models, five byte predictors, width-specialized logistic
mixers, adaptive residual/CDF banks, and a causal per-tile linear predictor,
with exact verified structural shortcuts and layout-gated RGBA alpha routes.
Small and large images are dispatched automatically to separate mixer/counter
profiles. The codec uses fused per-byte encode/decode paths, cached
pointer/state/mixer/RM state, vectorized counter updates/gathers, and deferred
byte-probability arithmetic coding on encode. `.paq` headers are
self-describing, so decompression needs no profile option. The `default` and
`flat` image profiles and all legacy container/version compatibility have
been removed; old `.paq` files are rejected.

The compressor is also a library:

```rust
use paqi::{decode, encode, EncodeOptions, ImageData};

let coded: Vec<u8> = encode(&img, EncodeOptions::default(), "png")?;
let (pixels, header): (ImageData, paqi::Header) = decode(&coded)?;
```

## Results

Measured at commit `539065777cff8684f6aae47eff2d8cd9d3340988` (`5390657`).
Current flat-top5 totals (all streams exact):

| benchmark | current | reference |
| --- | ---: | ---: |
| VN low-contrast (4 × 1600×900) | **5,039,967 B** | EMMA 5,143,359 B |
| Kodak (24 × 768×512) | **7,476,998 B** | EMMA 9,214,201 B |

VN4 per-image sizes: BG1 1,532,239 B; BG10 1,401,244 B; BG265 1,187,513 B;
BG88 918,971 B. The VN4 target budget is 5,040,492 B (525 B margin); Kodak24
remains at its zero-regression budget of 7,476,998 B.

PAQI, JXL, EMMA, WebP and PNG timings below were measured on a quiet Apple M4
host, single-threaded, one core per image (EMMA via Wine); paq8px is a recorded
reference run. PNG uses Pillow `compress_level=6`; WebP uses
`cwebp -lossless -z 9` and `dwebp`; JXL uses `cjxl -d 0 -e 9 --num_threads=0`
and `djxl --num_threads=0`; timings vary with host load.

### Kodak24 — 24 × 768×512

| codec | total bytes | encode / image | decode / image |
| --- | ---: | ---: | ---: |
| paq8px v218 `-8L` | 6,593,713 | ~247.58 s | same |
| paq8px v218 `-8` | 6,646,252 | ~84.47 s | same |
| **PAQI** | **7,476,998** | **0.382 s** (9.18 s total) | **0.570 s** (13.68 s total) |
| EMMA | 9,214,201 | 6.627 s (159.05 s total) | 6.594 s (158.27 s total) |
| JXL lossless `-e 9` (1 thread) | 10,209,880 | 2.245 s (53.89 s total) | 0.052 s (1.25 s total) |
| WebP lossless `-z 9` | 11,204,040 | 4.949 s (118.78 s total) | 0.074 s (1.77 s total) |
| PNG | 15,876,041 | 0.0165 s (0.396 s total) | 0.0054 s (0.129 s total) |

### VN4 — 4 × 1600×900

| codec | total bytes | encode / image | decode / image |
| --- | ---: | ---: | ---: |
| paq8px v218 `-8S` | 4,911,075 | ~4.6–5.7 min | same |
| **PAQI** | **5,039,967** | **2.057 s** (8.23 s total) | **3.059 s** (12.24 s total) |
| EMMA | 5,143,359 | 12.817 s (51.27 s total) | 12.704 s (50.81 s total) |
| JXL lossless `-e 9` (1 thread) | 5,852,343 | 10.154 s (40.62 s total) | 0.163 s (0.65 s total) |
| WebP lossless `-z 9` | 6,082,618 | 7.911 s (31.64 s total) | 0.286 s (1.15 s total) |
| PNG | 8,088,147 | 0.0645 s (0.258 s total) | 0.0175 s (0.070 s total) |

Encoding and decoding are single-threaded, one core per image. The image
format is fixed to the flat-top5 profile: there is no level or profile switch.

## How it works

### Coding

Every sample is coded **MSB-first, bit by bit**. For 8-bit RGB/RGBA the encoder
applies the reversible **G / R−G / B−G** transform first. Probabilities are
12-bit and fed to a carryless binary arithmetic coder. Verified structural
images (constant, row-run, ramp or integer-plane payloads) use compact kinds
1–5; everything else uses the flat-top5 entropy stream (kind 8).

### Flat-top5 model

* **Contexts and predictors:** 21 context models plus five byte predictors.
  Context families include 2D neighbour/gradient states, directional
  cross-channel deltas, quantized 2×2 raw/previous-channel contexts, and
  saturation/departure/plateau/route states. Compact counter banks are
  size-specialized: five active dense slots plus extra/fifth-context tables
  for small images, six dense slots plus extended and extra tables for large
  images.
* **Per-tile linear predictor:** causal 32-column tiles fitted from
  already-decoded rows with a sliding weighted Gram window (14 rows for the
  small profile, 9 for large). Feature widths are 18/21/26 for
  red/green/blue, with chroma neighbour-tile pooling and wrapping integer
  feature arithmetic. Small-profile solves run on amortized 4-row
  red/green and 8-row blue cadences; large-profile solves stagger red/green
  columns by row parity and blue every fourth row. The Gram matrix and RHS
  use exact wrapping integer accumulation (ridge 40 small / 8 large), then a
  deterministic fixed-point Cholesky solve:
  - Cholesky factors `L` are stored in Q49 `i64`; products use the high 64
    bits of signed 128-bit multiplication (Q34) accumulated in `i64`.
  - Pivots use a rounded integer square root (`u128::isqrt` plus one Newton
    refinement) with an explicit Q49 minimum-pivot fallback; each diagonal
    reciprocal is computed once with exact integer Newton refinement and
    reused for fixed-point multiply/shift division.
  - Forward/back substitution uses Q40 in `i128` with a cold wide fallback
    for rare `i64` overflow; weights are scaled, rounded half-away-from-zero,
    and clamped to ±8192 as `i32`. Default weights use exact integer shifts.
    No f64/f32 arithmetic remains in the tile predictor, so its output is
    platform-independent.
* **Residual/CDF banks:** 8 residual maps in the small profile and 11 on large
  RGB streams, grouped around the predictors and tile/nearest references.
  Each map uses adaptive CDF rows with mass/upper summaries, wrapped-prefix
  tail rows, logical row-zero/row-base state, and routed update schedules
  (half-rate and phase-shifted 3/8-rate subsets).
* **Mixers:** three logistic mixers plus an output mixer. The small profile
  uses width-8 mixers and a width-5 output mixer; the large profile uses
  width-24 mixers and a width-4 output mixer. Gates depend on channel, bit
  position, local activity, tile prediction, residual state and route state,
  with per-gate adaptive learning-rate schedules.
* **Counters and implementation:** compact 16-bit counters with adaptive
  schedules and NEON-vectorized updates/gathers, branchless mixer and
  arithmetic-coder paths, deferred byte-probability encoding, fused per-byte
  encode/decode paths, cached per-byte table/mixer/RM state, and low-clobber
  prefetch hints. All coding and predictor arithmetic is integer, including
  the fixed-point tile Cholesky solve described above.

### JPEG coefficient transcoder

Those pixel-domain heuristics are separate from the coefficient-domain JPEG
transcoder below, which is the right path for archiving JPEG sources.

## JPEG coefficient transcoder

For `.jpg`/`.jpeg` inputs paqi parses the JPEG instead of decoding it to
pixels:

* baseline sequential Huffman JPEG (SOF0/SOF1), 8 bit, 1–4 components,
  arbitrary sampling factors (4:4:4, 4:2:2, 4:2:0, …), custom/optimised
  Huffman tables and restart intervals are supported;
* DQT/DHT/SOF/SOS/DRI markers are parsed, the MCUs are Huffman-decoded to the
  quantised DCT coefficients, and those coefficients are entropy-coded with a
  dedicated adaptive context model (DC predicted from the 2D left/above/up-left
  MED neighbours, per-zigzag-position zero/nonzero + EOB flags conditioned on
  the left/above blocks, AC signs conditioned on the neighbourhood coefficients,
  and exponent/mantissa bits conditioned on the quantisation step);
* decompression rebuilds the scan with the original Huffman tables,
  concatenates the stored header/suffix bytes, and verifies a CRC32 — the
  original JPEG file is reproduced **bit-for-bit**.

Progressive JPEG (SOF2), arithmetic-coded JPEG and 12-bit JPEG are stored
as-is (byte-exact passthrough, no size change). If coefficient coding does not
make a file smaller, the original JPEG bytes are stored unchanged rather than
expanding them.

Results on baseline 4:2:0 JPEGs (bytes; generated with `cjpeg -quality 85
-sample 2x2` from the corresponding `bench/*.png` sources; “JXL” is
`cjxl --lossless_jpeg=1 -e 9`):

| image | original | paqi | JXL | paqi/original | paqi/JXL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kodak 15 | 72,273 | 62,970 | 61,209 | 87.1 % | 102.9 % |
| 1024×576 photo | 94,847 | 79,045 | 77,086 | 83.3 % | 102.5 % |
| 1024×768 screenshot crop | 106,634 | 79,445 | 77,728 | 74.5 % | 102.2 % |
| 800×600 synthetic UI graphics | 181,512 | 148,283 | 146,265 | 81.7 % | 101.4 % |
| **total** | **455,266** | **369,743** | **362,288** | **81.2 %** | **102.1 %** |

JXL’s dedicated lossless-JPEG mode is still about 1.3–2.9 % smaller (2.1 %
total), but the paqi transcoder is fast (tens of milliseconds per image here)
and restores the file byte-for-byte. JPEG headers (EXIF/ICC etc.) are stored
verbatim rather than compressed; that is a small overhead for typical files.

## AV2 / AVM OBU profile

`paqi` can also act as the entropy layer for AV2/AVM still bitstreams. The
encoder remains unmodified `avmenc` from `avm-fast`, which emits a normal
range-coded OBU. A patched `dav2d` (source patch under `integrations/dav2d/`)
records the decoder's `msac` syntax decisions and PAQI re-encodes them with its
AV2 context-mixing model; the tile payload is replaced in place and the OBU
length is updated. Decoding uses the same patched `dav2d` to consume the PAQI
stream instead of range-coded symbols.

The AV2 backend models CDF symbol trees, adaptively coded bools, bypass bits,
literals and unary decisions with per-event-family contexts, CDF-shape and
node history, a symbol posterior projection, literal-run/prefix contexts,
exact suffix-match prediction, a shared logistic mixer, an online prior hedge
and a compact one-byte arithmetic termination. The current implementation is
tested on 8-bit single-frame, single-trailing-tile OBUs and requires
`-Denable_asm=false` when building patched dav2d.

PAQI AV2 is positioned for **ratio-first offline still coding**: encoding and
transcoding spend more time on context mixing than a plain AVM range coder, so
it is not intended for real-time or high-throughput encoding. Decoding remains
practical, however — in the tested build each 6000×4000 q210 still decodes in
roughly 0.15 s and each 256×256 `image_benchmark` image in roughly 8 ms,
including patched-dav2d output writes on this machine. Choose PAQI when smaller
`.paqi` files matter more than encoder speed; use stock AVM where encoder
throughput is the priority.

Example results on the fixed 145-OBU corpus (4 q210 stills, 1 q115 still, 5 adversarial
clips, 135 `image_benchmark` adversarial images):

| corpus | OBU | PAQI stream | `.paqi` | `.paqi` saving vs OBU |
| --- | ---: | ---: | ---: | ---: |
| q210 stills (4) | 43,667 B | 42,990 B | 43,230 B | +437 B |
| q115 still (1) | 610,383 B | 603,149 B | 603,271 B | +7,112 B |
| adversarial clips (5) | 13,094 B | 5,444 B | 5,657 B | +7,437 B |
| image_benchmark (135) | 36,328 B | 29,244 B | 33,000 B | +3,328 B |
| **total** | **703,472 B** | **680,827 B** | **685,158 B** | **+18,314 B** |

All 145 files decode-exact through patched dav2d. See `docs/dav2d-paqi.md`
and `integrations/dav2d/README.md` for build and usage details.

## File format

The pixel container has a fixed 47-byte header followed by the payload:

```
offset  size  field
0       5     magic "PAQ2D"
5       1     format version (19; only this version is accepted)
6       1     colour transform (0 none for structural kinds, 2 G/R-G/B-G)
7       1     channels (3 or 4 for flat-top5; 1 or 3 for structural kinds)
8       1     bits per sample (8)
9       4     width, little endian u32
13      4     height
17      4     CRC32 of the pixel samples
21      9     fixed flat-top5 model parameters
30      1     kind (1..5 structural payloads, 8 flat-top5 entropy stream)
31      4     flat-top5 feature mask, little endian u32 (zero for structural)
35      1     flat-top5 model mode (29; zero for structural)
36      10    reserved zero bytes
46      1     suggested extension code
47      ...   arithmetic-coded payload
```

Historical versions 8–18, old kinds 6/7, old flat modes and alternate feature
masks are rejected. JPEG coefficient containers use the separate `PAQJ`
container described above.

## Development

```sh
cargo test --release        # unit + round-trip + file I/O tests
cargo clippy --release --all-targets

./scripts/bench.sh          # download/keep sample images and benchmark
cargo run --release --example gen_samples   # generate synthetic samples
cargo run --release --example jpeg_test -- tests/data/photo_420.jpg
```

## Limitations

* The image format supports 8-bit RGB/RGBA flat-top5 streams (plus verified
  structural shortcuts for 8-bit gray/RGB). 16-bit, 1/2-channel non-structural
  images and legacy `.paq` streams are not supported.
* Single-threaded. Context mixing is inherently serial bit-by-bit work.
* In pixel mode colour profiles are not interpreted; decoded pixel values are
  preserved exactly. The JPEG transcoder preserves the original metadata bytes.
* JPEG transcoding covers baseline sequential Huffman JPEG. Progressive,
  arithmetic-coded and 12-bit JPEGs are stored as-is; JPEG headers (EXIF/ICC)
  are stored verbatim rather than compressed; in multi-scan sequential JPEGs
  only the first scan is coefficient-coded (the rest are stored raw, still
  exact).
* The JPEG coefficient coder is currently about 3–5 % behind JXL’s dedicated
  lossless-JPEG mode, though it is much faster and reconstructs byte-exact.
* The AV2/OBU profile requires patched `dav2d`, is currently tested for 8-bit
  single-frame single-trailing-tile OBUs, and uses a POSIX `dlopen` hook rather
  than a Windows loader. It targets ratio-first, encode-time-insensitive
  still-image use, not real-time encoding.
* Very small images are dominated by the fixed 47-byte header and table
  initialisation.
* Like every compressor it cannot beat PNG on absolutely every input, but it
  is consistently far ahead on photographs and graphics.

## Licence

MIT-0 (MIT No Attribution).
