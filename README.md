# paqi

`paqi` is a 2D context-mixing (PAQ-style) **lossless image compressor** written
from scratch in Rust. It predicts each pixel byte bit-by-bit from its 2D
neighbourhood, mixes the predictions with a logistic network, and codes the
result with a binary arithmetic coder.

* Strong ratios: typically **35–42 % smaller than PNG** on photographs, and
  several times smaller on screenshots / UI graphics.
* **Predictor experts:** 30 predictor slots feed the same single mixer.
  Pixels stay raw (no residual coding) and no side map is stored.
* Lossless and verifiable: pixel containers carry a CRC32 of the image data;
  JPEG transcodes reconstruct the original file byte-for-byte.
* Reads PNG, BMP, TIFF, PNM and TGA, 8 or 16 bit, grey / LA / RGB / RGBA.
  16-bit samples are stored as separate high/low 8-bit planes.
* **Baseline JPEG inputs are transcoded in the DCT-coefficient domain**:
  the quantised coefficients and 4:2:0/4:2:2/4:4:4 chroma are entropy-coded
  and the exact original `.jpg` is rebuilt on decompression.
* **AV2/AVM OBU profile:** `paqi compress input.obu --config av2` converts an
  unmodified `avmenc` OBU into a PAQI entropy-coded `.paqi` stream using
  patched `dav2d`, and `paqi decompress` decodes `.paqi` with the same build.
  It is aimed at high-ratio, encode-time-insensitive use cases where compact
  size matters more than encoder throughput, while decode remains practical.
* Self-describing pixel/JPEG containers: decompression needs no options.
* Integer-only model arithmetic, so pixel/JPEG encoding and decoding are
  deterministic on every platform.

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

# flat-content profile: dedicated flat predictor set + RGB plateau route
./target/release/paqi compress flat_render.png --config flat -o flat_render.paq --verify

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
input   photo.png  (1024x576, 3 channels, 8 bit, 1.69 MiB)
model   fixed path, 20 contexts + 30 predictors, lr 2^-12, count limit 15, colour G / R-G / B-G
output  photo.paq  553415 bytes  (7.51 bpp, 31.3% of raw)
png     855236 bytes  (11.60 bpp, 64.7% of PNG, input file)
time    load 0.01s, encode 3.9s (0.15 Mpx/s)
verify  ok, bit exact (3.9s)
```

Options:

| option | meaning |
| --- | --- |
| `-o`, `--output <path>` | output file |
| `--pixels` | force pixel-model coding for JPEG input |
| `--verify` | decode in memory and compare bit-for-bit |
| `--compare-png` | also report a PNG baseline and the ratio |
| `--config <name>` | input profile: `default` (image), `flat` (flat-content image profile), or `av2` (AVM OBU → PAQI) |
| `--dav2d <path>` | patched `dav2d` CLI (AV2 profile) |
| `--dav2d-libdir <path>` | directory containing `libdav2d` (AV2 profile) |
| `--paqi-lib <path>` | shared `libpaqi` path (AV2 profile; defaults next to `paqi`) |

The default image CLI path uses 8-bit `G / R-G / B-G`, the balanced model,
exact verified structural shortcuts, and layout-gated RGBA alpha shortcuts
without a content heuristic. `--config flat` opts into the separate kind-7 flat
profile with its own flat predictor experts and RGB flat-region plateau route
for flat/3D-rendered content; `.paq` headers are self-describing, so
decompression needs no profile option. Explicit colour modes and legacy models
remain available only through the library API for tests.

The compressor is also a library:

```rust
use paqi::{decode, encode, EncodeOptions, ImageData};

let coded: Vec<u8> = encode(&img, EncodeOptions::default(), "png")?;
let (pixels, header): (ImageData, paqi::Header) = decode(&coded)?;
```

## Results
Kodak lossless image set, 768×512 RGB, 8 bit (all sizes in bytes; smaller is
better):

| image | paqi | PNG | JXL | xz -9 on raw | paqi / PNG | paqi / JXL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| kodim05 | 462,993 | 785,610 | 502,560 | 767,032 | 58.9 % | 92.1 % |
| kodim15 | 334,600 | 612,582 | 383,243 | 566,384 | 54.6 % | 87.3 % |
| kodim19 | 370,363 | 671,476 | 443,864 | 612,192 | 55.2 % | 83.4 % |
| kodim23 | 346,230 | 557,596 | 384,810 | 629,048 | 62.1 % | 90.0 % |
| **total** | **1,514,186** | **2,627,264** | **1,714,477** | **2,574,656** | **57.6 %** | **88.3 %** |

Other content:

| image | paqi | PNG | JXL | paqi / PNG | paqi / JXL |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1024×576 photo (macOS wallpaper) | 552,070 | 855,236 | 554,249 | 64.6 % | 99.6 % |
| 2560×1440 desktop screenshot, RGBA | 112,985 | 382,973 | 179,139 | 29.5 % | 63.1 % |
| 1024×768 screenshot crop, RGBA | 22,752 | 128,756 | 23,339 | 17.7 % | 97.5 % |
| 800×600 synthetic UI graphics | 18,945 | 219,788 | 37,812 | 8.6 % | 50.1 % |
| 512×512 16-bit grey gradient | 29,071 | 380,595 | 71,939 | 7.6 % | 40.4 % |
| 512×512 8-bit RGB synthetic plasma | 22,626 | 200,890 | 30,498 | 11.3 % | 74.2 % |

Full 24-image Kodak set: **8,741,532 bytes** (56.8% of PNG, 85.6% of
JXL, 7.41 bpp).

The 16-bit grey image is 29,071 bytes vs 71,939 for JXL `-d 0 -e 9`; the
1024×576 wallpaper is 552,070 bytes vs 554,249 for the same JXL settings.
JXL numbers were measured with `cjxl` 0.11.2 (`-d 0 -e 9`).

The PNG baseline is the smaller of the source file and a re-encode with the
Rust `image` crate's PNG encoder. `xz -9` was run on the raw 3-byte pixels.
Ratios are content dependent, but the fixed model beats PNG and xz on the
photos and graphics used here and is competitive with JXL on the photo set.

Speed is the usual context-mixing trade-off: roughly **0.06–0.15 megapixels per
second** on an Apple M4, single-threaded (a 768×512 RGB image takes a few
seconds). Effort is fixed at one balanced preset — there is no level switch to
tune, so every run has the same cost and the same output. The fixed path uses
20 active context slots and 30 predictor slots; peak memory is roughly
100–120 MB for a 768×512 photo, and the context tables scale with the image
size.

Low-contrast benchmark (fixed eight-file corpus: four 1600×900 RGBA
visual-novel backgrounds plus synthetic low-contrast gradients and a uniform
image; manifest in `docs/lowcontrast_manifest.json`):

| file | baseline bytes | v19 bytes | delta |
| --- | ---: | ---: | ---: |
| BG (1).png | 1,722,071 | 1,712,351 | −9,720 |
| BG (10).png | 1,600,266 | 1,589,392 | −10,874 |
| BG (265).png | 1,356,423 | 1,349,710 | −6,713 |
| BG (88).png | 1,058,115 | 1,049,539 | −8,576 |
| grad_gray_8.png | 610 | 49 | −561 |
| grad_gray_16.png | 641 | 49 | −592 |
| grad_rgb_low.png | 2,660 | 105 | −2,555 |
| solid_gray.png | 567 | 48 | −519 |
| **total** | **5,741,353** | **5,701,243** | **−40,110** |

Encoding the corpus with the preloaded-sample harness executed
**243,846,035,482** retired instructions on the baseline and
**164,599,546,694** on v19 (Δ −79,246,488,788, −32.5%). The encode loop took
**61.4 s** baseline vs **41.4 s** v19 (Δ −32.6%, about **1.48× faster**). All
eight files decode bit-exactly, and the ten general-benchmark images total
2,270,552 bytes (Δ −2,083). Version 19 adds a self-describing kind/mask header
for verified structural payloads (R01–R05) and layout-gated RGBA alpha shortcut
routes (R06–R10); declined inputs fall back to the unchanged v18 path.

## Benchmark

Default profile, P6 PPM inputs and outputs, measured on an Apple M4 with
`hw.ncpu = 10`. Each image is encoded and decoded by a single-threaded `paqi`
process; the dataset runs use 10 worker processes in parallel. Wall time is
from launching all image processes until all finish, including CLI startup and
file I/O; CPU time is the aggregate user+system time of the worker processes.

| dataset | images | PPM bytes | compressed bytes | encode wall (s) | encode CPU (s) | decode wall (s) | decode CPU (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Kodak | 24 | 28,311,912 | 8,793,459 | 12.720 | 107.385 | 12.852 | 109.187 |
| LPCB | 107 | 3,462,571,880 | 1,104,280,779 | 1568.790 | 15187.398 | 1691.873 | 15410.359 |
| UCID | 1,338 | 789,204,582 | 383,683,947 | 359.450 | 3469.322 | 363.147 | 3501.397 |

The earlier 24-image Kodak total in Results predates the current default
profile; this table measures the current default profile.

## How it works

### Coding

Every sample is coded **MSB-first, bit by bit**. For 8-bit RGB(A) the fixed
encoder path applies the reversible **G / R−G / B−G** transform first; 16-bit
and one/two-channel inputs are coded without a colour transform. Probabilities
are 12 bit and fed to a carryless binary arithmetic coder (the lpaq/paq8 style
coder). Explicit YCoCg-R/zig-zag colour modes remain available through the
library API for compatibility tests, but are not part of the fixed CLI path.

16-bit images are coded as two independent 8-bit planes (all high bytes, then
all low bytes). This is a fixed layout chosen to match the model's 8-bit 2D
contexts; it avoids an adaptive cross-plane model and is much smaller than
interleaving `hi, lo` in the raster stream.

### Context models (20 active slots)

For each sample byte the model hashes contexts built from already decoded
neighbours and looks each one up in an adaptive counter table. The fixed v18
path uses 20 active context slots and adds causal reference, phase and
raw-source evidence around the core contexts listed here:

* order-0…3 of the left-neighbour bytes,
* 2D pairs and triples: `(L,U)`, `(U,UL)`, `(L,UL)`,
* quantised 2×2 and 3×2 neighbourhoods `(L,U,UL,UR)` / `(L,LL,U,UU)`,
* the MED/JPEG-LS predictor plus quantised gradients,
* gradient signs combined with quantised `L`/`U`,
* a vertical order-3 context `(U,UU,UUU)`,
* a low-resolution 2×2 context,
* the MED prediction errors of the left and upper pixels (CALIC-style),
* the current run length of equal samples on the row,
* the pixel's **phase in the 8×8 JPEG/DCT-II block**, which captures
  blocking and ringing statistics,
* **4:2:0 chroma contexts**: the co-sited 2×2 luma block, and chroma samples
  on the half-resolution grid (`x−2`, `y−2`) with the 2×2 sub-pixel phase,
* inter-channel contexts: channel 1 conditions on `G`, channel 2 on `R` and
  `G`, plus left-neighbour counterparts,
* a **match model** (LZP-like) that finds the longest recent byte-stream
  match, and an **indirect model** that remembers the last value seen for the
  same `(L,U,UL)` neighbourhood.

Ablation on four images (two Kodak photos, one wallpaper photo, one synthetic
UI graphic): the two cross-channel contexts contribute the most (removing them
costs 2.58 % and 2.01 %); the predictor experts are worth 3.24 %. The other
contexts are a 0–0.32 % long tail, and the smallest three are within noise of
zero. Collectively they still matter: a 14-context preset costs +0.58 % and is
~1.2× faster, while the 7-context preset costs +4.47 % and is ~1.5× faster.
The match model is worth 0.19 %; the indirect model is near-neutral (−0.02 %)
and is a candidate for removal if memory/speed matters.

### Predictor experts (30 slots)

The byte stream stays raw: there is no residual coding and no stored
per-block mode map. Instead every byte gets thirty candidate slots computed
from already decoded neighbours. The core predictors include:

* MED/JPEG-LS, average, planar and gradient-adjusted (GAP) predictors;
* the raw left, upper, left-left, upper-upper, upper-left, upper-right,
  left-left-left and upper-upper-upper samples;
* horizontal and vertical linear continuation (`2L-LL`, `2U-UU`);
* the mean of the two diagonal continuations;
* for chroma, the co-located and left sample of the previous channel.

The fixed v18 path extends these with causal row/column reference candidates,
shifted-reference predictors, raw low-bit evidence and tile/phase specialists.

For each candidate a small adaptive table learns how often its proposed bit is
correct, conditioned on the bit position and the candidate byte itself (the
mixer already gates by channel and activity). A candidate contributes a mixer
input only while its high bits still agree with the coded prefix; otherwise
its input is zero. This is static and decoder-reproducible: no side
information, no second mixer and no SSE/APM. The mixer learns how much to
trust each predictor in each context, so smooth areas can favour MED/average
while edges can favour GAP or a diagonal neighbour.

Measured against the previous context-only model: **−3.2%** on the full Kodak
set, **−1.4%** on the wallpaper and **−31%** on the 16-bit grey gradient.
Exact-byte conditioning of the confidence tables is about a quarter of the
gain; the number and variety of the candidate values make up the rest.

### JPEG / DCT-II structure

Most photographs have been through JPEG at some point, so the model has
specialised knowledge for that structure:

* the 8×8 DCT-II grid phase context above,
* 4:2:0 chroma contexts using the co-sited 2×2 luma block and the
  half-resolution chroma grid,
* the reversible **YCoCg-R** transform, which gives true luma and chroma
  planes (`Y, Co, Cg`) when selected explicitly through the library API
  (the fixed CLI path uses the G / R−G / B−G lift).

Measured effect over the previous model: the two contexts add about
**0.2–1.1%** (largest on JPEG-artifacted graphics). YCoCg remains available
for library configurations where it is beneficial on chroma-heavy sources.

Those are pixel-domain heuristics. For actual JPEG files paqi also has a
coefficient-domain transcoder (see “JPEG coefficient transcoder” below),
which is the right tool for archiving JPEG sources.

Each context slot stores a 16-bit probability and an 8-bit observation count;
the learning rate starts fast and slows with the count (capped so local
statistics can still move).

The probabilities are updated online; the model **structure** and the default
colour/layout choices are static. A fully fixed-probability variant measured
**+34.6%** on unseen Kodak images for only ~20% faster coding, so the tables
stay adaptive.

### Mixing

The stretched (logit-domain) predictions of the 20 active context models, the
match/indirect models and the 30 predictor slots are combined by a single
**logistic mixer** with gated weight sets selected by channel, bit position,
local activity and match/indirect state. The mixer output goes
straight to the arithmetic coder; there is no second mixer and no SSE/APM
stage. Mixer weights are trained online, so the model adapts within a single
image.

Table sizes are derived from the image size (capped), so small images stay
fast and large images get more context capacity. Everything is integer
arithmetic; there are no platform-dependent floating-point operations in the
codec.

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

The pixel container starts with a fixed 30-byte header, followed for versions
10+ by a 16-byte feature header (all zero on the fixed default path), optional
alignment/planar fields, a one-byte suggested extension code and the
arithmetic-coded payload.

```
offset  size  field
0       5     magic "PAQ2D"
5       1     format version (18; decoder accepts 8..18)
6       1     flags: bit 7 = 16-bit planar layout, bit 6 = channel-planar,
              low bits = colour transform
              (1 none, 2 G/R-G/B-G, 3 zig-zag, 4 YCoCg-R, 5 aligned YCoCg-R)
7       1     channels (1..4)
8       1     bits per sample (8 or 16)
9       4     width, little endian u32
13      4     height
17      4     CRC32 of the pixel samples
21      9     model parameters (count limit, mixer rate, table delta,
              flags, 32-bit model mask; one byte reserved)
30      16    v10+ feature header (zero on fixed path; absent before v10)
46      ...   optional alignment bytes (aligned YCoCg), 4-byte high-plane
              length (planar), 1-byte extension code (v9+) or legacy
              length-prefixed extension (v8)
...           arithmetic-coded payload, or high-plane then low-plane payload
```

16-bit pixel images use the planar layout: the high and low bytes of every
sample are coded as two independent 8-bit images with the same fixed model.
This is a static model choice (no adaptive cross-plane model) and is much
smaller than coding `hi, lo` interleaved: on the 512×512 16-bit test image it
reduces 138,632 bytes to 47,216 bytes.

The model parameters are stored so that future tuning does not break old
files: the decoder reproduces exactly the model that encoded the data.

JPEG coefficient containers use a separate 36-byte header:

```
offset  size  field
0       4     magic "PAQJ"
4       1     container version (1)
5       1     mode: 0 coefficients, 1 raw passthrough
6       1     components (1..4)
7       1     sample precision (8)
8       4     width, little endian u32
12      4     height
16      2     restart interval
18      1     coefficient-model version (3)
19      1     reserved
20      4     original JPEG size
24      4     CRC32 of the original JPEG bytes
28      4     prefix length (JPEG bytes before the entropy-coded scan)
32      4     suffix length (bytes from the scan terminator to EOF)
36      n     prefix bytes
36+n    m     suffix bytes
36+n+m  ...   arithmetic-coded DCT-coefficient payload
```

If the JPEG cannot be coefficient-coded (progressive, arithmetic-coded, or no
size gain) the file is simply the original `.jpg` bytes, which decompression
recognises by the `FF D8` SOI marker and copies out unchanged.

## Development

```sh
cargo test --release        # unit + round-trip + file I/O tests
cargo clippy --release --all-targets

./scripts/bench.sh          # download/keep sample images and benchmark
cargo run --release --example gen_samples   # generate synthetic samples
cargo run --release --example tune          # explore model tunings
cargo run --release --example pred_ab -- bench/photo.png  # predictor A/B
cargo run --release --example jpeg_test -- tests/data/photo_420.jpg
```

## Limitations

* 8/16-bit integer images only. 16-bit samples are split into high/low 8-bit
  planes and coded independently with the same fixed model.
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
* Very small images are dominated by the ~35-byte header and table
  initialisation.
* Like every compressor it cannot beat PNG on absolutely every input, but it
  is consistently far ahead on photographs and graphics.

## Licence

MIT-0 (MIT No Attribution).
