# paqi

`paqi` is a 2D context-mixing (PAQ-style) **lossless image compressor** written
from scratch in Rust. It predicts each pixel byte bit-by-bit from its 2D
neighbourhood, mixes the predictions with a logistic network, and codes the
result with a binary arithmetic coder.

**Discussion:** [PAQI Lossless 32-bit RGBA compressor on encode.su](https://encode.su/threads/4648-PAQI-Lossless-32-bit-RGBA-compressor)

* Focused on **screenshots, UI graphics, and other synthetic content**, where
  it is typically several times smaller than PNG.
* **Flat-top5 default profile:** 21 context models and five byte predictors
  feed width-specialized logistic mixers, with compact 16-bit counters,
  adaptive residual/CDF banks, and a causal per-tile linear predictor. Two
  automatic size profiles are supported: small (<2 MB raw, width-8 mixers)
  and large (width-20 mixers). Pixels stay raw (no residual coding) and no
  side map is stored.
* Lossless and verifiable: pixel containers carry a CRC32 of the image data;
  JPEG transcodes reconstruct the original file byte-for-byte.
* Encodes 8-bit RGB/RGBA images through the current flat-top5 format and an
  automatically selected reversible colour transform; verified structural
  shortcuts also cover flat/ramp 8-bit gray/RGB images. The current decoder
  accepts only this format, not legacy containers.
* **Baseline JPEG inputs are transcoded in the DCT-coefficient domain**:
  the quantised coefficients and 4:2:0/4:2:2/4:4:4 chroma are entropy-coded
  and the exact original `.jpg` is rebuilt on decompression.
* **AV2/AVM OBU profile:** `paqi compress input.obu --config av2` converts an
  unmodified `avmenc` OBU into a PAQI entropy-coded `.paqi` stream using
  patched `dav2d`, and `paqi decompress` decodes `.paqi` with the same build.
  It is aimed at high-ratio, encode-time-insensitive use cases where compact
  size matters more than encoder throughput, while decode remains practical.
* Self-describing pixel/JPEG containers: decompression needs no options.
* Probabilities, counters and arithmetic coding are integer-based (the
  residual/CDF prior uses a bounded-range `f32` quotient); the per-tile
  Cholesky solve uses deterministic integer fixed-point arithmetic before
  rounding to integer weights, and probability tables are generated with
  pure-Rust `libm`.

## Build and use

Rust stable and Cargo are required. `cargo build --release` enables both the
`encoder` and `decoder` features and builds all three executables: the combined
`paqi` CLI and the standalone `paqi-encode` and `paqi-decode` binaries.

```sh
# combined CLI (default: encoder + decoder features)
cargo build --release

# strict standalone builds: the opposite codec side is not compiled
cargo build --release --no-default-features --features encoder --bin paqi-encode
cargo build --release --no-default-features --features decoder --bin paqi-decode

# combined CLI: compress (the .paq file is self-describing)
./target/release/paqi compress screenshot.png -o screenshot.paq --compare-png --verify
./target/release/paqi decompress screenshot.paq -o screenshot.out.png

# standalone separate encoder and decoder
./target/release/paqi-encode screenshot.png -o screenshot.paq
./target/release/paqi-decode screenshot.paq -o screenshot.out.png

# JPEG: lossless DCT-coefficient transcode by default
./target/release/paqi compress input.jpg -o input.paq
./target/release/paqi decompress input.paq -o input.out.jpg   # byte-identical

# force the 2D pixel model for a JPEG instead
./target/release/paqi compress input.jpg -o input.paq --pixels

# flat-top5 is the default image profile
./target/release/paqi compress flat_render.png -o flat_render.paq --verify

# inspect a file
./target/release/paqi info screenshot.paq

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

`paqi-encode` cannot decode or verify its own output; `paqi-decode` cannot
encode. The standalone builds use Cargo features `encoder` and `decoder` to
exclude the opposite codec source at compile time (`--no-default-features
--features encoder` or `--no-default-features --features decoder`). The
combined `paqi` binary remains available for `info`, `--verify`, and
single-command workflows.

Cross-compiling from macOS or Linux (with Rust targets installed via
`rustup target add x86_64-pc-windows-gnu x86_64-unknown-linux-gnu`):

```sh
# Windows x86-64 (requires x86_64-w64-mingw32-gcc, e.g. Homebrew mingw-w64)
cargo build --release --target x86_64-pc-windows-gnu --bins

# strict single-side variants use --no-default-features --features encoder
# --bin paqi-encode (or decoder / paqi-decode) with the same target.

# Linux x86-64 compatible with glibc 2.17+ (requires Zig)
cat > zigcc-linux217 <<'EOF'
#!/bin/sh
exec zig cc -target x86_64-linux-gnu.2.17 "$@"
EOF
chmod +x zigcc-linux217
CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER="$PWD/zigcc-linux217" \
  cargo build --release --target x86_64-unknown-linux-gnu --bins
```

The AV2 profile requires a patched `dav2d` built from
`integrations/dav2d/dav2d_paqi.patch`; see `integrations/dav2d/README.md` for
the source-patch build and compatibility notes. The encoder remains unmodified
`avmenc` from `avm-fast`, and the current pipeline supports single-frame
single-trailing-tile OBUs.

Example output:

```
input   bench/kodak/kodim05.png  (768x512, 3 channels, 8 bit, 1.12 MiB)
model   flat-top5 profile, 21 contexts + 5 predictors, lr 2^-12, count limit 15, colour B / R-B / G-B
output  kodim05.paq  377954 bytes  (7.69 bpp, 32.0% of raw)
png     785610 bytes  (15.98 bpp, 48.1% of PNG, input file)
time    load 0.01s, encode 0.22s (1.75 Mpx/s)
verify  ok, bit exact (0.28s)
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

The image path uses an automatically selected reversible colour transform on
8-bit RGB/RGBA and the **flat-top5** profile by default: 21 context models,
five byte predictors, width-specialized logistic mixers, adaptive residual/CDF
banks, and a causal per-tile linear predictor, with exact verified structural
shortcuts and layout-gated RGBA alpha routes. Small and large images are
dispatched automatically to separate mixer/counter profiles. The codec uses
fused per-byte encode/decode paths, cached pointer/state/mixer/RM state,
vectorized counter updates/gathers, paired AArch64 loads/stores and fused
lookup tables, and deferred byte-probability arithmetic coding on encode.
`.paq` headers are self-describing, so decompression needs no profile option.
The `default` and `flat` image profiles and all legacy container/version
compatibility have been removed; old `.paq` files are rejected.

The compressor is also a library:

```rust
use paqi::{decode, encode, EncodeOptions, ImageData};

let coded: Vec<u8> = encode(&img, EncodeOptions::default(), "png")?;
let (pixels, header): (ImageData, paqi::Header) = decode(&coded)?;
```

## Results

Measured at commit `858c72fcff0affa49a3227c13a1c1b5b21f5e7fb` (`858c72f`).
Current flat-top5 totals (all streams exact):

| benchmark | current | source commit | reference |
| --- | ---: | :---: | ---: |
| VN low-contrast (4 × 1600×900) | **5,002,072 B** | `858c72f` | EMMA GDCC'20 5,143,359 B |
| Kodak (24 × 768×512) | **7,097,312 B** | `858c72f` | EMMA GDCC'20 9,214,201 B |

VN4 per-image sizes: BG1 1,523,235 B; BG10 1,386,972 B; BG265 1,180,275 B;
BG88 911,590 B. The VN4 target budget is 5,040,492 B (38,420 B margin); Kodak24
remains under its zero-regression budget of 7,476,998 B (379,686 B margin).

All timings below were measured single-threaded, one core per image on an
Apple M4 host (EMMA via Wine; timings vary with host load). PAQI timings in the
Kodak24/VN4 and screenshot tables were measured at commit `858c72f` on an idle
Apple M4 host (median of three CLI runs, including file I/O and output
encoding); the CLIC2021/DIV2K HR table was measured at commit `b22bb99`.
paq8px timings are representative single-image measurements (`BG (1)` for
`-8S`, `kodim01` for `-8` and `-8L`,
and the screenshot for its `-8S` row); its full-suite archive sizes for
Kodak24/VN4 are from the recorded reference run. EMMA is the GDCC'20
`emma_c.exe`/`emma_d.exe` build dated 2020-11-07 (the binaries carry no
version string; this is distinct from the older v0.1.25 GUI EMMA); EMMA, JXL,
WebP and PNG timings in the Kodak24/VN4 tables are recorded reference runs; the
screenshot rows were measured fresh on the same host. PNG uses Pillow
`compress_level=6`; WebP uses `cwebp -lossless -z 9` and `dwebp`; JXL uses
`cjxl -d 0 -e 9 --num_threads=0` and `djxl --num_threads=0`. HALIC 1.3.6
64-bit `-8` sizes and timings were measured with `halic_sse2.exe` under Wine
(Rosetta lacks AVX2; all 64-bit HALIC binaries produce identical `.halic`
files). Its timings are single-threaded (`-t 1`) CLI measurements on an idle
Apple M4 host, including Wine startup and file I/O.

Corpus and comparison references:
- The VN4 corpus consists of four 1600×900 RGBA visual-novel backgrounds
  (`BG (1)`, `BG (10)`, `BG (265)`, `BG (88)`) from Quark_Yifu's
  [Visual Novel Backgrounds 431 Image BG Set](https://quarkyifu.itch.io/visual-novel-backgrounds-431-mage-bg-set)
  (public domain / CC0 per the asset page). The images are not redistributed
  in Git; the expected local reference location is `bench/vn/` (ignored by
  the repository), and their SHA-256 hashes are recorded in
  `docs/lowcontrast_manifest.json`.
- Kodak24 is the standard 24-image Kodak lossless suite.
- CLIC2021 is the 585-image professional training set from the
  [CLIC2021 competition](https://clic.compression.cc/2021/tasks/index.html)
  (`professional_train_2020.zip`), supplied as 8-bit RGB PNGs. Decoded RGB
  pixels total 4,091,832,138 B; the corresponding PNM total including headers
  is 4,091,841,959 B, matching the
  [WangXuan95/Image-Compression-Benchmark](https://github.com/WangXuan95/Image-Compression-Benchmark)
  reference.
- DIV2K HR is the 900-image 2K high-resolution set from the
  [ETH DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/) (800 train
  images from `DIV2K_train_HR.zip` plus 100 validation images from
  `DIV2K_valid_HR.zip`), supplied as 8-bit RGB PNGs; decoded RGB pixels total
  7,541,773,920 B. Other image-codec benchmark comparisons follow the
  WangXuan95 README.

### Kodak24 — 24 × 768×512 (PAQI at `858c72f`)

| codec | total bytes | encode / image | decode / image |
| --- | ---: | ---: | ---: |
| HALIC 1.3.6 `-8` | 6,048,224 | 5.586 s (134.08 s total) | 5.519 s (132.46 s total) |
| paq8px v218 `-8L` | 6,593,713 | ~286 s | ~286 s |
| paq8px v218 `-8` | 6,646,252 | ~65.6 s | ~64.4 s |
| **PAQI** | **7,097,312** | **0.199 s** (4.78 s total) | **0.263 s** (6.31 s total) |
| EMMA GDCC'20 | 9,214,201 | 6.627 s (159.05 s total) | 6.594 s (158.27 s total) |
| JXL lossless `-e 9` (1 thread) | 10,209,880 | 2.245 s (53.89 s total) | 0.052 s (1.25 s total) |
| WebP lossless `-z 9` | 11,204,040 | 4.949 s (118.78 s total) | 0.074 s (1.77 s total) |
| PNG | 15,876,041 | 0.0165 s (0.396 s total) | 0.0054 s (0.129 s total) |

### VN4 — 4 × 1600×900 (PAQI at `858c72f`)

| codec | total bytes | encode / image | decode / image |
| --- | ---: | ---: | ---: |
| paq8px v218 `-8S` | 4,911,075 | ~241 s | ~253 s |
| **PAQI** | **5,002,072** | **1.326 s** (5.30 s total) | **1.519 s** (6.07 s total) |
| HALIC 1.3.6 `-8` | 5,097,896 | 21.290 s (85.16 s total) | 20.089 s (80.36 s total) |
| EMMA GDCC'20 | 5,143,359 | 12.817 s (51.27 s total) | 12.704 s (50.81 s total) |
| JXL lossless `-e 9` (1 thread) | 5,852,343 | 10.154 s (40.62 s total) | 0.163 s (0.65 s total) |
| WebP lossless `-z 9` | 6,082,618 | 7.911 s (31.64 s total) | 0.286 s (1.15 s total) |
| PNG | 8,088,147 | 0.0645 s (0.258 s total) | 0.0175 s (0.070 s total) |

### Screenshot — 2560×1440 (Minecraft, PAQI at `858c72f`)

Measured at commit `858c72f` on `Screenshot 2026-12-23 at 23.20.50.png`
(2560×1440 opaque RGBA; original file 2,117,839 B). Because its alpha channel
is constant 255, all codecs were compared on the same decoded RGB pixels
(alpha removed), consistent with the other tables; the PNG row is Pillow
`compress_level=6` of those RGB pixels. PAQI encodes those RGB pixels to
**432,664 B** and the original RGBA input to **465,924 B** (3.73 s encode /
4.00 s decode), both pixel-exact.

| codec | total bytes | encode / image | decode / image |
| --- | ---: | ---: | ---: |
| paq8px v218 `-8S` | 331,885 | ~445 s | ~443 s |
| **PAQI** | **432,664** | **2.97 s** | **3.27 s** |
| EMMA GDCC'20 | 530,075 | 29.2 s | 25.6 s |
| HALIC 1.3.6 `-8` | 615,569 | 44.83 s | 2.28 s |
| JXL lossless `-e 9` (1 thread) | 902,417 | 12.5 s | 0.393 s |
| WebP lossless `-z 9` | 920,958 | 6.42 s | 0.242 s |
| PNG | 1,465,224 | 0.093 s | 0.023 s |

### CLIC2021 and DIV2K HR (PAQI at `b22bb99`)

Measured at commit `b22bb99e29162db5d2d85b791a7ccb56e61c68c0` (`b22bb99`) on
the original 8-bit RGB PNG inputs. All 1,485 images encoded, decoded, and
passed pixel-exact verification. Timings are single-threaded, one image at a
time; encode/decode figures are codec-only CLI timings, excluding image
load/save. DIV2K HR consists of 800 train and 100 validation images.

| benchmark | images | total bytes | % of PNG | % of raw pixels | bpp | encode / image | decode / image |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CLIC2021** | 585 | **1,206,749,760** | **60.20%** | **29.49%** | 7.08 | 2.085 s (1,219.47 s total) | 2.653 s (1,551.83 s total) |
| **DIV2K HR** | 900 | **2,441,247,908** | **61.29%** | **32.37%** | 7.77 | 2.604 s (2,343.86 s total) | 3.412 s (3,070.69 s total) |
| DIV2K train | 800 | 2,169,186,819 | 61.38% | 32.42% | 7.78 | 2.602 s | 3.409 s |
| DIV2K valid | 100 | 272,061,089 | 60.52% | 31.99% | 7.68 | 2.623 s | 3.439 s |

PNG input totals are 2,004,549,809 B for CLIC2021 and 3,983,267,330 B for
DIV2K HR. Combined, the 1,485 images compress to 3,647,997,668 B from
11,633,606,058 raw pixel bytes and 5,987,817,139 PNG bytes (60.92% of PNG,
31.36% of raw pixels), averaging 1.088 Mpx/s encode and 0.839 Mpx/s decode.

Encoding and decoding are single-threaded, one core per image. The image
format is fixed to the flat-top5 profile: there is no level or profile switch.

## How it works

### Coding

Every sample is coded **MSB-first, bit by bit**. For 8-bit RGB/RGBA the encoder
first applies a reversible colour transform chosen from sampled
spatial-residual entropy: G / R−G / B−G, B / R−B / G−B (default for 8-bit RGB
under 2M samples), or alternatives centred on red, green, blue, or raw channel
orders; RGBA uses G / R−G / B−G. Probabilities are 12-bit and fed to a
carryless binary arithmetic coder. Verified structural images (constant,
row-run, ramp or integer-plane payloads) use compact kinds 1–5; everything
else uses the flat-top5 entropy stream (kind 8, flat mode 29), with optional
RGBA alpha routes in the feature mask.

### Flat-top5 model

* **Contexts and predictors:** 21 context models plus five byte predictors.
  Context families include 2D neighbour/gradient states, directional
  cross-channel deltas, quantized 2×2 raw/previous-channel contexts, and
  saturation/departure/plateau/route states. Compact counter banks are
  size-specialized: five dense slots plus three extended and one extra table
  for small images; six dense slots plus one extra table for large images.
* **Per-tile linear predictor:** causal 32-column tiles fitted from
  already-decoded rows with a sliding weighted Gram window (14 rows for the
  small profile, 12 for large). Feature widths are 18/21/26 for
  red/green/blue, with chroma neighbour-tile pooling and wrapping integer
  feature arithmetic. Small-profile solves run on amortized 4-row
  red/green and 8-row blue cadences; large-profile solves stagger red/green
  columns by row parity and solve blue on a 15-row cadence, with row-startup
  full-column seeds. The Gram matrix and RHS
  use exact wrapping integer accumulation (ridge 40 small / 12·21·20 large),
  then a deterministic fixed-point Cholesky solve:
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
* **Residual/CDF banks:** six residual maps in the small profile and eight or
  eleven on large streams (extended mode), grouped around the predictors and
  tile/nearest references. Each map uses adaptive CDF rows (normalized every
  min(98,304 small / 105,900 large, 32,768 × channels) bytes, bounding the
  16-bit row mass) with mass/upper summaries, wrapped-prefix tail rows, and
  logical row-zero/row-base state; the small profile updates its five active
  CDF maps every fourth byte while large profiles update each map every byte.
* **Mixers:** the small profile uses two width-8 logistic gates plus a width-5
  output mixer; the large profile uses three width-20 gates plus a width-4
  output mixer. Gates depend on channel, bit position, local activity, tile
  prediction, residual state and route state, with per-gate adaptive
  learning-rate schedules.
* **Counters and implementation:** compact 16-bit counters with adaptive
  schedules and NEON-vectorized updates/gathers, branchless mixer and
  arithmetic-coder paths, paired AArch64 loads/stores for mixer/RM state and
  fused probability-logit / 16-bit compact-slot stretch tables, deferred
  byte-probability encoding, fused per-byte encode/decode paths, cached
  per-byte table/mixer/RM state, and low-clobber prefetch hints. Counter,
  mixer-weight and tile-predictor
  arithmetic is integer, including the fixed-point tile Cholesky solve
  described above; the residual/CDF prior quotient is computed in `f32` from
  exactly representable 16-bit quantities.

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
6       1     colour transform code (1 none for structural; 2–9 reversible flat-top5 transforms)
7       1     channels (3 or 4 for flat-top5; 1 or 3 for structural kinds)
8       1     bits per sample (8)
9       4     width, little endian u32
13      4     height
17      4     CRC32 of the pixel samples
21      9     fixed flat-top5 model parameters
30      1     kind (1..5 structural payloads, 8 flat-top5 entropy stream)
31      4     flat-top5 feature mask, little endian u32 (base mask | alpha route bits; zero for structural)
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
  is consistently far ahead on screenshots, UI graphics, and other synthetic
  content.

## Licence

MIT-0 (MIT No Attribution).
