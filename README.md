# paqi

`paqi` is a 2D context-mixing (PAQ-style) **lossless image compressor** written
from scratch in Rust. It predicts each pixel byte bit-by-bit from its 2D
neighbourhood, mixes the predictions with a logistic network, and codes the
result with a binary arithmetic coder.

* Strong ratios: typically **35–42 % smaller than PNG** on photographs, and
  several times smaller on screenshots / UI graphics.
* **Predictor experts:** 17 spatial/channel predictors feed the same single
  mixer. Pixels stay raw (no residual coding) and no side map is stored.
* Lossless and verifiable: pixel containers carry a CRC32 of the image data;
  JPEG transcodes reconstruct the original file byte-for-byte.
* Reads PNG, BMP, TIFF, PNM and TGA, 8 or 16 bit, grey / LA / RGB / RGBA.
  16-bit samples are stored as separate high/low 8-bit planes.
* **Baseline JPEG inputs are transcoded in the DCT-coefficient domain**:
  the quantised coefficients and 4:2:0/4:2:2/4:4:4 chroma are entropy-coded
  and the exact original `.jpg` is rebuilt on decompression.
* Self-describing containers: decompression needs no options.
* Integer-only model, so encoding/decoding is deterministic on every platform.
* No `unsafe` code.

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

# inspect a file
./target/release/paqi info photo.paq
```

Example output:

```
input   photo.png  (1024x576, 3 channels, 8 bit, 1.69 MiB)
model   level 3, 20 contexts + 17 predictors, lr 2^-12, count limit 15, colour YCoCg-R (Y / Co / Cg)
output  photo.paq  553415 bytes  (7.51 bpp, 31.3% of raw)
png     855236 bytes  (11.60 bpp, 64.7% of PNG, input file)
time    load 0.01s, encode 3.9s (0.15 Mpx/s)
verify  ok, bit exact (3.9s)
```

Options:

| option | meaning |
| --- | --- |
| `-o`, `--output <path>` | output file |
| `-l`, `--level <1..3>` | effort: 1 fast, 2 balanced (default), 3 full model |
| `--pixels` | force pixel-model coding for JPEG input |
| `--color <mode>` | `auto` (default), `none`, `diff`, `zigzag`, `ycocg`, `best` |
| `--rct` / `--no-rct` | shortcuts for `--color diff` / `--color none` |
| `--verify` | decode in memory and compare bit-for-bit |
| `--compare-png` | also report a PNG baseline and the ratio |

`--color best` encodes with both `diff` and `ycocg` and keeps the smaller file
(it doubles encode time; the chosen transform is stored in the header). On the
full Kodak set it saves only about 0.2 % over the static `auto` choice, so the
default is one-pass and static: YCoCg-R for 8-bit colour, `diff` for 16-bit
colour.

The compressor is also a library:

```rust
use paqi::{decode, encode, EncodeOptions, ImageData};

let coded: Vec<u8> = encode(&img, EncodeOptions::default(), "png")?;
let (pixels, header): (ImageData, paqi::Header) = decode(&coded)?;
```

## Results
Kodak lossless image set, 768×512 RGB, 8 bit (smaller is better; bytes):

| image | paqi | PNG | xz -9 on raw | vs PNG |
| --- | ---: | ---: | ---: | ---: |
| kodim05 | 459,647 | 785,610 | 769,772 | 58.5 % |
| kodim15 | 345,035 | 612,582 | 569,012 | 56.3 % |
| kodim19 | 370,147 | 671,476 | 614,820 | 55.1 % |
| kodim23 | 351,847 | 557,596 | 631,680 | 63.1 % |
| **total** | **1,526,676** | **2,627,264** | **2,585,284** | **58.1 %** |

Other content:

| image | paqi | PNG | ratio |
| --- | ---: | ---: | ---: |
| 1024×576 photo (macOS wallpaper) | 553,415 | 855,236 | 64.7 % |
| 2560×1440 desktop screenshot, RGBA | 109,737 | 382,973 | 28.7 % |
| 1024×768 screenshot crop, RGBA | 19,299 | 128,756 | 15.0 % |
| 800×600 synthetic UI graphics | 19,522 | 219,788 | 8.9 % |
| 512×512 16-bit grey gradient | 47,216 | 380,595 | 12.4 % |
| 1024×576 16-bit RGB photo | 1,106,488 | — | — |

Full 24-image Kodak set: **8,799,804 bytes** (57.2% of PNG, 7.46 bpp).

The 16-bit grey image is 47,216 bytes vs 71,939 for JXL `-e9`; the 16-bit
RGB photo is 1,106,488 vs 1,332,722 for JXL `-e9`.

The 1024×576 wallpaper is 553,415 bytes vs 553,475 for JXL `-e9` (−0.01%);
before the predictor experts it was 561,126 (+1.4%).

The PNG baseline is the smaller of the source file and a re-encode with the
Rust `image` crate's PNG encoder. `xz -9` was run on the raw 3-byte pixels.
Ratios are content dependent, but the full model has consistently beaten PNG
and xz on the photos and graphics used here.

Speed is the usual context-mixing trade-off: roughly **0.08–0.18 megapixels per
second** for the full model on an Apple M4, single-threaded (a 768×512 RGB
image takes a few seconds). The 17 predictor experts add about 35–40% CPU over
the previous context-only model, in exchange for a 3.2% smaller Kodak total.
The CLI defaults to level 2 (balanced). Level 3 is the full model for the best
ratio; level 1 is the fast path. Measured on the merged model (retired
instructions, kodim05): level 1 is 21 % cheaper than level 3 with +6.2 % size and
55 % less peak RAM, while level 2 is 10 % cheaper than level 3 with +2.3 % size
on synthetic content and +0.27 % on Kodak photos. Memory use is roughly 60–150 MB for
typical images, since the context tables scale with the image size.

## How it works

### Coding

Every sample is coded **MSB-first, bit by bit**. For 8-bit RGB(A) the reversible
**YCoCg-R** transform is applied first by default (16-bit colour uses
`G, R−G, B−G`); it gives true luma/chroma planes, which model substantially
better than raw RGB (about 25 % on photographs). Probabilities are 12 bit and
fed to a carryless binary arithmetic coder (the lpaq/paq8 style coder).

16-bit images are coded as two independent 8-bit planes (all high bytes, then
all low bytes). This is a fixed layout chosen to match the model's 8-bit 2D
contexts; it avoids an adaptive cross-plane model and is much smaller than
interleaving `hi, lo` in the raster stream.

### Context models (20)

For each sample byte the model hashes contexts built from already decoded
neighbours and looks each one up in an adaptive counter table:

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

### Predictor experts (17)

The byte stream stays raw: there is no residual coding and no stored
per-block mode map. Instead every byte gets seventeen candidate values computed
from already decoded neighbours:

* MED/JPEG-LS, average, planar and gradient-adjusted (GAP) predictors;
* the raw left, upper, left-left, upper-upper, upper-left, upper-right,
  left-left-left and upper-upper-upper samples;
* horizontal and vertical linear continuation (`2L-LL`, `2U-UU`);
* the mean of the two diagonal continuations;
* for chroma, the co-located and left sample of the previous channel.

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
  planes (`Y, Co, Cg`) instead of luma-contaminated `R−G` / `B−G` differences.

Measured effect over the previous model: the two contexts add about
**0.2–1.1%** (largest on JPEG-artifacted graphics). YCoCg is more
content-dependent: it gains about **0.7%** on a normal photo and up to
**2.8%** on 4:2:0 JPEG-sourced photos, but loses on some sharp-edged
graphics — hence `--color best`, which runs both transforms and keeps the
smaller result.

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

The stretched (logit-domain) predictions of the 20 context models, the
match/indirect models and the 17 predictor experts are combined by a single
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

Results on baseline 4:2:0 JPEGs (bytes; “JXL” is `cjxl --lossless_jpeg=1 -e 9`):

| image | original | paqi | JXL | paqi/original | paqi/JXL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kodak 15 | 62,648 | 55,628 | 54,444 | 88.8 % | 102.2 % |
| 1024×576 photo | 88,299 | 74,972 | 72,356 | 84.9 % | 103.6 % |
| 1024×768 screenshot crop | 99,430 | 81,194 | 79,752 | 81.7 % | 101.8 % |
| synthetic UI graphics | 188,850 | 165,972 | 162,790 | 87.9 % | 102.0 % |
| **total** | **439,227** | **377,766** | **369,342** | **86.0 %** | **102.3 %** |

JXL’s dedicated lossless-JPEG mode is still about 1.8–3.6 % smaller (2.3 %
total), but the paqi
transcoder is fast (about 40 ms for a 768×512 JPEG on an M4) and restores the
file byte-for-byte. JPEG headers (EXIF/ICC etc.) are stored verbatim rather
than compressed; that is a small overhead for typical files.

## File format

```
offset  size  field
0       5     magic "PAQ2D"
5       1     format version (8)
6       1     flags: bit 7 = 16-bit planar layout, low bits = colour transform
              (1 none, 2 G/R-G/B-G, 3 zig-zag, 4 YCoCg-R)
7       1     channels (1..4)
8       1     bits per sample (8 or 16)
9       4     width, little endian u32
13      4     height
17      4     CRC32 of the pixel samples
21      9     model parameters (count limit, mixer rate, table delta,
              flags, 32-bit model mask; one byte reserved)
30      1     extension length (non-planar)
30      4     high-plane payload length (planar only)
34      1     extension length (planar only)
31/35   n     suggested output extension (e.g. "png")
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
* Very small images are dominated by the ~35-byte header and table
  initialisation.
* Like every compressor it cannot beat PNG on absolutely every input, but it
  is consistently far ahead on photographs and graphics.

## Licence

MIT-0 (MIT No Attribution).
