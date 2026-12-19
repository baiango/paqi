//! Image container types and the reversible colour transform.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use image::{DynamicImage, ImageBuffer, ImageFormat};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageData {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub bits: u8,
    pub samples: Vec<u16>,
}

impl ImageData {
    pub fn expected_samples(&self) -> usize {
        self.width as usize * self.height as usize * self.channels as usize
    }
}

/// Reversible colour transforms for multi-channel images.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorMode {
    /// Pick automatically: YCoCg-R for 8-bit colour, Diff for 16-bit colour.
    Auto,
    /// No transform.
    None,
    /// Store G, R-G, B-G as wrapping differences.
    Diff,
    /// Store G and the zig-zag encoded signed R-G / B-G differences.
    Zigzag,
    /// Reversible YCoCg-R: true luma plus two chroma planes.
    YCoCg,
    /// YCoCg-R after circularly aligning the R and B planes to G.
    AlignedYCoCg,
    /// Encoder-only: try Diff and YCoCg and keep the smaller (not stored).
    Best,
}

impl ColorMode {
    pub fn to_u8(self) -> u8 {
        match self {
            ColorMode::Auto => 0,
            ColorMode::None => 1,
            ColorMode::Diff => 2,
            ColorMode::Zigzag => 3,
            ColorMode::YCoCg => 4,
            ColorMode::AlignedYCoCg => 6,
            ColorMode::Best => 2,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        Ok(match v {
            1 => ColorMode::None,
            2 => ColorMode::Diff,
            3 => ColorMode::Zigzag,
            4 => ColorMode::YCoCg,
            6 => ColorMode::AlignedYCoCg,
            _ => return Err(format!("invalid colour transform {v}")),
        })
    }

    /// Resolve `Auto`/`Best` for the given pixel format.
    pub fn resolved(self, channels: u8, _bits: u8) -> ColorMode {
        match self {
            ColorMode::Auto => {
                if channels >= 3 {
                    // Fixed universal transform: G stays in channel 1, R-G
                    // and B-G are linear mod 2^bits, so row/column DC
                    // cancellation survives exactly and photos decorrelate.
                    ColorMode::Diff
                } else {
                    ColorMode::None
                }
            }
            ColorMode::Best => {
                if channels >= 3 {
                    ColorMode::Diff
                } else {
                    ColorMode::None
                }
            }
            other => other,
        }
    }
}

#[inline]
fn zigzag(s: i32, mask: u32) -> u32 {
    (((s << 1) ^ (s >> 31)) as u32) & mask
}

#[inline]
fn unzigzag(z: u32) -> i32 {
    ((z >> 1) as i32) ^ -((z & 1) as i32)
}

#[inline]
fn sign_extend(v: i32, bits: u32) -> i32 {
    if v >= (1 << (bits - 1)) {
        v - (1 << bits)
    } else {
        v
    }
}

/// Horizontal circular-shift candidates for the aligned colour candidate.
const ALIGN_SHIFTS: [i32; 21] = [
    -20, -18, -16, -14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20,
];

/// One representative per shift residue modulo the image width. Ties between
/// equivalent shifts prefer the smaller `|dx|`, then the smaller signed value.
fn shift_candidates(width: usize) -> Vec<i32> {
    let w = width.max(1) as isize;
    let mut reps: Vec<(isize, i32)> = Vec::new();
    for dx in ALIGN_SHIFTS {
        let residue = (dx as isize).rem_euclid(w);
        match reps.iter_mut().find(|(r, _)| *r == residue) {
            Some((_, cur)) => {
                if (dx.abs(), dx) < (cur.abs(), *cur) {
                    *cur = dx;
                }
            }
            None => reps.push((residue, dx)),
        }
    }
    reps.into_iter().map(|(_, dx)| dx).collect()
}

/// Best horizontal circular shift of channel `c` against green, by the
/// minimum of `sum |G(x,y) - C((x+dx) mod width, y)|`.
pub fn find_horizontal_shift(img: &ImageData, c: usize) -> i32 {
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    if w == 0 || h == 0 || ch < 3 || c == 1 {
        return 0;
    }
    let wi = w as isize;
    let mut best = 0i32;
    let mut best_cost = u64::MAX;
    for dx in shift_candidates(w) {
        // Precompute the circular shift: one division per column instead of
        // one per pixel per candidate. Output is unchanged.
        let map: Vec<usize> = (0..w)
            .map(|x| (x as isize + dx as isize).rem_euclid(wi) as usize)
            .collect();
        let mut cost = 0u64;
        for y in 0..h {
            let row = y * w * ch;
            for (x, &sx) in map.iter().enumerate() {
                let g = img.samples[row + x * ch + 1] as i64;
                let v = img.samples[row + sx * ch + c] as i64;
                cost += (g - v).unsigned_abs();
            }
        }
        if cost < best_cost || (cost == best_cost && (dx.abs(), dx) < (best.abs(), best)) {
            best_cost = cost;
            best = dx;
        }
    }
    best
}

/// Rotate channel `c` so that `new(x,y) = old((x + dx) mod width, y)`.
pub fn rotate_plane_horizontal(img: &mut ImageData, c: usize, dx: i32) {
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    if w == 0 || c >= ch {
        return;
    }
    let wi = w as isize;
    let mut row = vec![0u16; w];
    for y in 0..h {
        let base = y * w * ch;
        for (x, r) in row.iter_mut().enumerate() {
            let sx = (x as isize + dx as isize).rem_euclid(wi) as usize;
            *r = img.samples[base + sx * ch + c];
        }
        for (x, &v) in row.iter().enumerate() {
            img.samples[base + x * ch + c] = v;
        }
    }
}

/// Rotate R and B to G, then apply YCoCg-R.
pub fn color_forward_aligned(img: &mut ImageData, dx_r: i8, dx_b: i8) {
    if img.channels < 3 {
        return;
    }
    rotate_plane_horizontal(img, 0, dx_r as i32);
    rotate_plane_horizontal(img, 2, dx_b as i32);
    color_forward(img, ColorMode::YCoCg);
}

/// Undo [`color_forward_aligned`] exactly.
pub fn color_inverse_aligned(img: &mut ImageData, dx_r: i8, dx_b: i8) {
    if img.channels < 3 {
        return;
    }
    color_inverse(img, ColorMode::YCoCg);
    rotate_plane_horizontal(img, 0, -(dx_r as i32));
    rotate_plane_horizontal(img, 2, -(dx_b as i32));
}

/// Apply a reversible colour transform in place.
pub fn color_forward(img: &mut ImageData, mode: ColorMode) {
    if img.channels < 3 || mode == ColorMode::None || mode == ColorMode::AlignedYCoCg {
        return;
    }
    let bits = img.bits as u32;
    let mask = if bits == 16 { 0xffffu32 } else { 0xffu32 };
    let mask_i = mask as i32;
    let half = 1i32 << (bits - 1);
    let ch = img.channels as usize;

    if mode == ColorMode::YCoCg {
        for px in img.samples.chunks_exact_mut(ch) {
            let (r, g, b) = (px[0] as i32, px[1] as i32, px[2] as i32);
            let co = (r - b) & mask_i;
            let t = (b + (sign_extend(co, bits) >> 1)) & mask_i;
            let cg = (g - t) & mask_i;
            let y = (t + (sign_extend(cg, bits) >> 1)) & mask_i;
            px[0] = y as u16;
            px[1] = co as u16;
            px[2] = cg as u16;
        }
        return;
    }

    for px in img.samples.chunks_exact_mut(ch) {
        let g = px[1] as i32;
        for i in [0usize, 2] {
            let d = px[i] as i32 - g;
            let s = ((d + half) & mask_i) - half; // wrap into signed range
            px[i] = match mode {
                ColorMode::Zigzag => zigzag(s, mask) as u16,
                _ => (d & mask_i) as u16,
            };
        }
    }
}

pub fn color_inverse(img: &mut ImageData, mode: ColorMode) {
    if img.channels < 3 || mode == ColorMode::None || mode == ColorMode::AlignedYCoCg {
        return;
    }
    let bits = img.bits as u32;
    let mask = if bits == 16 { 0xffffu32 } else { 0xffu32 };
    let mask_i = mask as i32;
    let ch = img.channels as usize;

    if mode == ColorMode::YCoCg {
        for px in img.samples.chunks_exact_mut(ch) {
            let (y, co, cg) = (px[0] as i32, px[1] as i32, px[2] as i32);
            let t = (y - (sign_extend(cg, bits) >> 1)) & mask_i;
            let g = (cg + t) & mask_i;
            let b = (t - (sign_extend(co, bits) >> 1)) & mask_i;
            let r = (co + b) & mask_i;
            px[0] = r as u16;
            px[1] = g as u16;
            px[2] = b as u16;
        }
        return;
    }

    for px in img.samples.chunks_exact_mut(ch) {
        let g = px[1] as i32;
        for i in [0usize, 2] {
            let s = match mode {
                ColorMode::Zigzag => unzigzag(px[i] as u32),
                _ => {
                    let m = px[i] as i32 & mask_i;
                    m - (if m >= (1 << (bits - 1)) { 1 << bits } else { 0 })
                }
            };
            px[i] = ((g + s) & mask_i) as u16;
        }
    }
}

/// Wrapping horizontal difference `d[x] = p[x] - p[x-1]` per channel, keeping
/// column 0. Applying it cancels a uniform per-row offset so periodic rows
/// become literal repeats.
pub fn spatial_forward_sub(img: &mut ImageData) {
    if img.bits != 8 || img.channels == 0 {
        return;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    if w < 2 {
        return;
    }
    for y in 0..h {
        let base = y * w * ch;
        for x in (1..w).rev() {
            let i = base + x * ch;
            let prev = i - ch;
            for c in 0..ch {
                img.samples[i + c] =
                    (img.samples[i + c].wrapping_sub(img.samples[prev + c])) & 0xff;
            }
        }
    }
}

/// Inverse of [`spatial_forward_sub`]: accumulate left to right per channel.
pub fn spatial_inverse_sub(img: &mut ImageData) {
    if img.bits != 8 || img.channels == 0 {
        return;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    for y in 0..h {
        let base = y * w * ch;
        for x in 1..w {
            let i = base + x * ch;
            let prev = i - ch;
            for c in 0..ch {
                img.samples[i + c] = (img.samples[i + c] + img.samples[prev + c]) & 0xff;
            }
        }
    }
}

/// Wrapping vertical difference `d[y] = p[y] - p[y-1]` per channel, keeping
/// row 0. Cancels a uniform per-column offset.
pub fn spatial_forward_up(img: &mut ImageData) {
    if img.bits != 8 || img.channels == 0 {
        return;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    if h < 2 {
        return;
    }
    let stride = w * ch;
    for y in (1..h).rev() {
        let base = y * stride;
        let prev = base - stride;
        for i in 0..stride {
            img.samples[base + i] =
                (img.samples[base + i].wrapping_sub(img.samples[prev + i])) & 0xff;
        }
    }
}

/// Inverse of [`spatial_forward_up`]: accumulate top to bottom per channel.
pub fn spatial_inverse_up(img: &mut ImageData) {
    if img.bits != 8 || img.channels == 0 {
        return;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    let stride = w * ch;
    for y in 1..h {
        let base = y * stride;
        let prev = base - stride;
        for i in 0..stride {
            img.samples[base + i] = (img.samples[base + i] + img.samples[prev + i]) & 0xff;
        }
    }
}

/// Apply the reversible JPEG2000-style colour transform (G, R-G, B-G).
pub fn forward_rct(img: &mut ImageData) {
    color_forward(img, ColorMode::Diff);
}

pub fn inverse_rct(img: &mut ImageData) {
    color_inverse(img, ColorMode::Diff);
}

/// Read pixels (8/16 bit, 1..4 channels) from any format the `image` crate supports.
pub fn load(path: &Path) -> Result<ImageData, String> {
    // PNM is read by hand so that P5/P6 files keep their exact sample layout.
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        let e = ext.to_ascii_lowercase();
        if matches!(e.as_str(), "ppm" | "pgm" | "pnm") {
            return load_pnm(path);
        }
    }
    let img = image::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    from_dynamic(img)
}

pub fn from_dynamic(img: DynamicImage) -> Result<ImageData, String> {
    use DynamicImage::*;
    let (samples, channels, bits, width, height) = match img {
        ImageLuma8(b) => {
            let (w, h) = (b.width(), b.height());
            (
                b.into_raw()
                    .into_iter()
                    .map(u16::from)
                    .collect::<Vec<u16>>(),
                1,
                8,
                w,
                h,
            )
        }
        ImageLumaA8(b) => {
            let (w, h) = (b.width(), b.height());
            (
                b.into_raw()
                    .into_iter()
                    .map(u16::from)
                    .collect::<Vec<u16>>(),
                2,
                8,
                w,
                h,
            )
        }
        ImageRgb8(b) => {
            let (w, h) = (b.width(), b.height());
            (
                b.into_raw()
                    .into_iter()
                    .map(u16::from)
                    .collect::<Vec<u16>>(),
                3,
                8,
                w,
                h,
            )
        }
        ImageRgba8(b) => {
            let (w, h) = (b.width(), b.height());
            (
                b.into_raw()
                    .into_iter()
                    .map(u16::from)
                    .collect::<Vec<u16>>(),
                4,
                8,
                w,
                h,
            )
        }
        ImageLuma16(b) => {
            let (w, h) = (b.width(), b.height());
            (b.into_raw(), 1, 16, w, h)
        }
        ImageLumaA16(b) => {
            let (w, h) = (b.width(), b.height());
            (b.into_raw(), 2, 16, w, h)
        }
        ImageRgb16(b) => {
            let (w, h) = (b.width(), b.height());
            (b.into_raw(), 3, 16, w, h)
        }
        ImageRgba16(b) => {
            let (w, h) = (b.width(), b.height());
            (b.into_raw(), 4, 16, w, h)
        }
        other => {
            return Err(format!(
                "unsupported pixel format {:?} (only 8/16 bit integer images are supported)",
                other.color()
            ))
        }
    };
    if width == 0 || height == 0 {
        return Err("image has zero width or height".into());
    }
    if samples.len() != width as usize * height as usize * channels as usize {
        return Err("pixel buffer has an unexpected size".into());
    }
    Ok(ImageData {
        width,
        height,
        channels,
        bits,
        samples,
    })
}

pub fn to_dynamic(img: &ImageData) -> Result<DynamicImage, String> {
    let (w, h) = (img.width, img.height);
    let expect = img.expected_samples();
    if img.samples.len() != expect {
        return Err(format!(
            "sample count {} != expected {expect}",
            img.samples.len()
        ));
    }
    macro_rules! buf8 {
        ($ty:ty) => {
            ImageBuffer::<$ty, Vec<u8>>::from_raw(
                w,
                h,
                img.samples.iter().map(|&s| s as u8).collect(),
            )
            .ok_or_else(|| "bad buffer size".to_string())?
        };
    }
    macro_rules! buf16 {
        ($ty:ty) => {
            ImageBuffer::<$ty, Vec<u16>>::from_raw(w, h, img.samples.clone())
                .ok_or_else(|| "bad buffer size".to_string())?
        };
    }
    let d = match (img.bits, img.channels) {
        (8, 1) => DynamicImage::ImageLuma8(buf8!(image::Luma<u8>)),
        (8, 2) => DynamicImage::ImageLumaA8(buf8!(image::LumaA<u8>)),
        (8, 3) => DynamicImage::ImageRgb8(buf8!(image::Rgb<u8>)),
        (8, 4) => DynamicImage::ImageRgba8(buf8!(image::Rgba<u8>)),
        (16, 1) => DynamicImage::ImageLuma16(buf16!(image::Luma<u16>)),
        (16, 2) => DynamicImage::ImageLumaA16(buf16!(image::LumaA<u16>)),
        (16, 3) => DynamicImage::ImageRgb16(buf16!(image::Rgb<u16>)),
        (16, 4) => DynamicImage::ImageRgba16(buf16!(image::Rgba<u16>)),
        _ => {
            return Err(format!(
                "unsupported shape: {} channels, {} bits",
                img.channels, img.bits
            ))
        }
    };
    Ok(d)
}

/// Encode the image as PNG into memory (used for "vs PNG" statistics).
pub fn png_bytes(img: &ImageData) -> Result<Vec<u8>, String> {
    let d = to_dynamic(img)?;
    let mut out = Vec::new();
    d.write_to(&mut std::io::Cursor::new(&mut out), ImageFormat::Png)
        .map_err(|e| format!("png encode: {e}"))?;
    Ok(out)
}

/// Save an image, choosing the format from the extension. Formats that cannot
/// represent the pixel format fall back to PNG.
pub fn save(img: &ImageData, path: &Path) -> Result<(), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "png".to_string());
    if matches!(
        ext.as_str(),
        "jpg" | "jpeg" | "webp" | "avif" | "exr" | "hdr" | "gif"
    ) {
        return Err(format!(
            "refusing to write .{ext}: this tool only writes lossless integer formats \
             (.png, .bmp, .tif, .ppm, .pgm, .tga)"
        ));
    }
    if matches!(ext.as_str(), "ppm" | "pgm" | "pnm") {
        return save_pnm(img, path, &ext);
    }
    let d = to_dynamic(img)?;
    match d.save(path) {
        Ok(()) => Ok(()),
        Err(e) => {
            // Retry as PNG next to the requested file.
            let png = path.with_extension("png");
            d.save(&png).map_err(|e2| {
                format!(
                    "could not save {} ({e}); PNG fallback {} also failed: {e2}",
                    path.display(),
                    png.display()
                )
            })?;
            println!(
                "note: {} cannot store {} channels at {} bits; wrote {} instead",
                ext,
                img.channels,
                img.bits,
                png.display()
            );
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Minimal binary PNM (P5/P6) reader/writer.
// ---------------------------------------------------------------------------

fn pnm_token(data: &[u8], pos: &mut usize) -> Option<Vec<u8>> {
    while *pos < data.len() {
        if data[*pos] == b'#' {
            while *pos < data.len() && data[*pos] != b'\n' {
                *pos += 1;
            }
        } else if data[*pos].is_ascii_whitespace() {
            *pos += 1;
        } else {
            break;
        }
    }
    let start = *pos;
    while *pos < data.len() && !data[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
    if *pos == start {
        None
    } else {
        Some(data[start..*pos].to_vec())
    }
}

fn load_pnm(path: &Path) -> Result<ImageData, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if data.len() < 2 || data[0] != b'P' {
        return Err("not a PNM file".into());
    }
    let mut pos = 2usize;
    let kind = data[1].to_ascii_uppercase();
    let channels: u8 = match kind {
        b'5' => 1,
        b'6' => 3,
        _ => {
            return Err(format!(
                "only binary P5/P6 PNM is supported (got P{})",
                data[1] as char
            ))
        }
    };
    let num = |pos: &mut usize| -> Result<u32, String> {
        let t = pnm_token(&data, pos).ok_or("truncated PNM header")?;
        std::str::from_utf8(&t)
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .ok_or_else(|| "invalid PNM header number".to_string())
    };
    let w = num(&mut pos)?;
    let h = num(&mut pos)?;
    let maxval = num(&mut pos)?;
    if maxval == 0 || maxval > 65535 {
        return Err(format!("unsupported PNM maxval {maxval}"));
    }
    // Exactly one whitespace byte follows the header.
    if pos >= data.len() {
        return Err("truncated PNM".into());
    }
    pos += 1;
    let bits: u8 = if maxval < 256 { 8 } else { 16 };
    let nb = (bits / 8) as usize;
    let n = w as usize * h as usize * channels as usize;
    if data.len() < pos + n * nb {
        return Err("truncated PNM pixel data".into());
    }
    let mut samples = Vec::with_capacity(n);
    if nb == 1 {
        samples.extend(data[pos..pos + n].iter().map(|&b| b as u16));
    } else {
        for i in 0..n {
            let hi = data[pos + 2 * i] as u16;
            let lo = data[pos + 2 * i + 1] as u16;
            samples.push((hi << 8) | lo);
        }
    }
    Ok(ImageData {
        width: w,
        height: h,
        channels,
        bits,
        samples,
    })
}

fn save_pnm(img: &ImageData, path: &Path, ext: &str) -> Result<(), String> {
    if img.channels != 1 && img.channels != 3 {
        return Err("PNM only supports 1 or 3 channels".into());
    }
    if (ext == "pgm" && img.channels != 1) || (ext == "ppm" && img.channels != 3) {
        return Err(format!(".{ext} does not match {} channels", img.channels));
    }
    let kind = if img.channels == 1 { "P5" } else { "P6" };
    let mut out =
        BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let maxval = if img.bits == 16 { 65535 } else { 255 };
    writeln!(out, "{kind}\n{} {}\n{maxval}", img.width, img.height).map_err(|e| e.to_string())?;
    if img.bits == 8 {
        let bytes: Vec<u8> = img.samples.iter().map(|&s| s as u8).collect();
        out.write_all(&bytes).map_err(|e| e.to_string())?;
    } else {
        for &s in &img.samples {
            out.write_all(&[(s >> 8) as u8, s as u8])
                .map_err(|e| e.to_string())?;
        }
    }
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}
