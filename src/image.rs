//! Image container types and the reversible colour transform.

#[cfg(feature = "decoder")]
use std::fs::File;
#[cfg(feature = "encoder")]
use std::io::Cursor as EncoderCursor;
#[cfg(feature = "decoder")]
use std::io::{BufWriter, Cursor, Write};
use std::path::Path;

#[cfg(any(feature = "encoder", feature = "decoder"))]
use image::ImageFormat;
use image::{DynamicImage, ImageBuffer};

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
    /// Pick a reversible difference transform for colour images and None for
    /// one/two-channel images.
    Auto,
    /// No transform.
    None,
    /// Store R-G, G, B-G as wrapping differences.
    Diff,
    /// Store B-R, G-R, R as wrapping differences.
    DiffAlt,
    /// Store B, G, R without channel differencing.
    RawBGR,
    /// Store R-B, G-B, B as wrapping differences around blue.
    DiffRB,
    /// Store B, R, G without channel differencing.
    RawBRG,
    /// Store B-G, G, R.
    MixBGR,
    /// Store B-R, R, G-R.
    DiffBR,
    /// Store G-B, B, R-B.
    DiffRBAlt,
    /// Store G, R-G, B-G with the raw green lane first.
    DiffGFirst,
    /// Store R-B, G-R, R.
    DiffRHybrid,
    /// Store R-B, B-G, B.
    DiffRBFlipG,
    /// Store B-R, G-B, B.
    DiffRBFlipR,
    /// Store G, R, B-G.
    MixGR,
    /// Store G-R, R, B-R.
    DiffRCenter,
    /// Store G, R-G, G-B.
    DiffGFlipB,
    /// Store B-R, R-G, R.
    DiffAltFlipG,
}

impl ColorMode {
    pub fn to_u8(self) -> u8 {
        match self {
            ColorMode::Auto => 0,
            ColorMode::None => 1,
            ColorMode::Diff => 2,
            ColorMode::DiffAlt => 3,
            ColorMode::RawBGR => 4,
            ColorMode::DiffRB => 5,
            ColorMode::RawBRG => 6,
            ColorMode::MixBGR => 7,
            ColorMode::DiffBR => 8,
            ColorMode::DiffRBAlt => 9,
            ColorMode::DiffGFirst => 10,
            ColorMode::DiffRHybrid => 11,
            ColorMode::DiffRBFlipG => 12,
            ColorMode::DiffRBFlipR => 13,
            ColorMode::MixGR => 14,
            ColorMode::DiffRCenter => 15,
            ColorMode::DiffGFlipB => 16,
            ColorMode::DiffAltFlipG => 17,
        }
    }

    pub fn from_u8(v: u8) -> Result<Self, String> {
        Ok(match v {
            1 => ColorMode::None,
            2 => ColorMode::Diff,
            3 => ColorMode::DiffAlt,
            4 => ColorMode::RawBGR,
            5 => ColorMode::DiffRB,
            6 => ColorMode::RawBRG,
            7 => ColorMode::MixBGR,
            8 => ColorMode::DiffBR,
            9 => ColorMode::DiffRBAlt,
            10 => ColorMode::DiffGFirst,
            11 => ColorMode::DiffRHybrid,
            12 => ColorMode::DiffRBFlipG,
            13 => ColorMode::DiffRBFlipR,
            14 => ColorMode::MixGR,
            15 => ColorMode::DiffRCenter,
            16 => ColorMode::DiffGFlipB,
            17 => ColorMode::DiffAltFlipG,
            _ => return Err(format!("invalid colour transform {v}")),
        })
    }

    /// Resolve `Auto` for the given pixel format.
    pub fn resolved(self, channels: u8, _bits: u8) -> ColorMode {
        match self {
            ColorMode::Auto => {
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

/// Apply the reversible G / R-G / B-G transform in place.
#[cfg(feature = "encoder")]
pub fn color_forward(img: &mut ImageData, mode: ColorMode) {
    if img.channels < 3 {
        return;
    }
    let mask = if img.bits == 16 { 0xffffi32 } else { 0xffi32 };
    let ch = img.channels as usize;
    match mode {
        ColorMode::Diff => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[1] as i32;
                for i in [0usize, 2] {
                    let d = (px[i] as i32 - g) & mask;
                    px[i] = d as u16;
                }
            }
        }
        ColorMode::DiffAlt => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((b - r) & mask) as u16;
                px[1] = ((g - r) & mask) as u16;
                px[2] = r as u16;
            }
        }
        ColorMode::RawBGR => {
            for px in img.samples.chunks_exact_mut(ch) {
                px.swap(0, 2);
            }
        }
        ColorMode::DiffRB => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((r - b) & mask) as u16;
                px[1] = ((g - b) & mask) as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::RawBRG => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0];
                let g = px[1];
                let b = px[2];
                px[0] = b;
                px[1] = r;
                px[2] = g;
            }
        }
        ColorMode::MixBGR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[1] as i32;
                let b = px[2] as i32;
                let r = px[0];
                px[0] = ((b - g) & mask) as u16;
                px[2] = r;
            }
        }
        ColorMode::DiffBR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((b - r) & mask) as u16;
                px[1] = r as u16;
                px[2] = ((g - r) & mask) as u16;
            }
        }
        ColorMode::DiffRBAlt => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((g - b) & mask) as u16;
                px[1] = b as u16;
                px[2] = ((r - b) & mask) as u16;
            }
        }
        ColorMode::DiffGFirst => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[1] as i32;
                let r = px[0] as i32;
                let b = px[2] as i32;
                px[0] = g as u16;
                px[1] = ((r - g) & mask) as u16;
                px[2] = ((b - g) & mask) as u16;
            }
        }
        ColorMode::DiffRHybrid => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((r - b) & mask) as u16;
                px[1] = ((g - r) & mask) as u16;
                px[2] = r as u16;
            }
        }
        ColorMode::DiffRBFlipG => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((r - b) & mask) as u16;
                px[1] = ((b - g) & mask) as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::DiffRBFlipR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((b - r) & mask) as u16;
                px[1] = ((g - b) & mask) as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::MixGR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[1] as i32;
                let r = px[0];
                let b = px[2] as i32;
                px[0] = g as u16;
                px[1] = r;
                px[2] = ((b - g) & mask) as u16;
            }
        }
        ColorMode::DiffRCenter => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((g - r) & mask) as u16;
                px[1] = r as u16;
                px[2] = ((b - r) & mask) as u16;
            }
        }
        ColorMode::DiffGFlipB => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[1] as i32;
                let r = px[0] as i32;
                let b = px[2] as i32;
                px[0] = g as u16;
                px[1] = ((r - g) & mask) as u16;
                px[2] = ((g - b) & mask) as u16;
            }
        }
        ColorMode::DiffAltFlipG => {
            for px in img.samples.chunks_exact_mut(ch) {
                let r = px[0] as i32;
                let g = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((b - r) & mask) as u16;
                px[1] = ((r - g) & mask) as u16;
                px[2] = r as u16;
            }
        }
        _ => {}
    }
}

/// Undo [`color_forward`].
#[cfg(feature = "decoder")]
pub fn color_inverse(img: &mut ImageData, mode: ColorMode) {
    if img.channels < 3 {
        return;
    }
    let mask = if img.bits == 16 { 0xffffi32 } else { 0xffi32 };
    let ch = img.channels as usize;
    match mode {
        ColorMode::Diff => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[1] as i32;
                for i in [0usize, 2] {
                    px[i] = ((g + px[i] as i32) & mask) as u16;
                }
            }
        }
        ColorMode::DiffAlt => {
            for px in img.samples.chunks_exact_mut(ch) {
                let br = px[0] as i32;
                let gr = px[1] as i32;
                let r = px[2] as i32;
                px[0] = r as u16;
                px[1] = ((gr + r) & mask) as u16;
                px[2] = ((br + r) & mask) as u16;
            }
        }
        ColorMode::RawBGR => {
            for px in img.samples.chunks_exact_mut(ch) {
                px.swap(0, 2);
            }
        }
        ColorMode::DiffRB => {
            for px in img.samples.chunks_exact_mut(ch) {
                let rb = px[0] as i32;
                let gb = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((rb + b) & mask) as u16;
                px[1] = ((gb + b) & mask) as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::RawBRG => {
            for px in img.samples.chunks_exact_mut(ch) {
                let b = px[0];
                let r = px[1];
                let g = px[2];
                px[0] = r;
                px[1] = g;
                px[2] = b;
            }
        }
        ColorMode::MixBGR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let bg = px[0] as i32;
                let g = px[1] as i32;
                let r = px[2];
                px[0] = r;
                px[1] = g as u16;
                px[2] = ((bg + g) & mask) as u16;
            }
        }
        ColorMode::DiffBR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let br = px[0] as i32;
                let r = px[1] as i32;
                let gr = px[2] as i32;
                px[0] = r as u16;
                px[1] = ((gr + r) & mask) as u16;
                px[2] = ((br + r) & mask) as u16;
            }
        }
        ColorMode::DiffRBAlt => {
            for px in img.samples.chunks_exact_mut(ch) {
                let gb = px[0] as i32;
                let b = px[1] as i32;
                let rb = px[2] as i32;
                px[0] = ((rb + b) & mask) as u16;
                px[1] = ((gb + b) & mask) as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::DiffGFirst => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[0] as i32;
                let r = px[1] as i32;
                let b = px[2] as i32;
                px[0] = ((r + g) & mask) as u16;
                px[1] = g as u16;
                px[2] = ((b + g) & mask) as u16;
            }
        }
        ColorMode::DiffRHybrid => {
            for px in img.samples.chunks_exact_mut(ch) {
                let rb = px[0] as i32;
                let gr = px[1] as i32;
                let r = px[2] as i32;
                let g = (r + gr) & mask;
                let b = (r - rb) & mask;
                px[0] = r as u16;
                px[1] = g as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::DiffRBFlipG => {
            for px in img.samples.chunks_exact_mut(ch) {
                let rb = px[0] as i32;
                let bg = px[1] as i32;
                let b = px[2] as i32;
                let r = (rb + b) & mask;
                let g = (b - bg) & mask;
                px[0] = r as u16;
                px[1] = g as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::DiffRBFlipR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let br = px[0] as i32;
                let gb = px[1] as i32;
                let b = px[2] as i32;
                let r = (b - br) & mask;
                let g = (gb + b) & mask;
                px[0] = r as u16;
                px[1] = g as u16;
                px[2] = b as u16;
            }
        }
        ColorMode::MixGR => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[0] as i32;
                let r = px[1];
                let bg = px[2] as i32;
                px[0] = r;
                px[1] = g as u16;
                px[2] = ((bg + g) & mask) as u16;
            }
        }
        ColorMode::DiffRCenter => {
            for px in img.samples.chunks_exact_mut(ch) {
                let gr = px[0] as i32;
                let r = px[1] as i32;
                let br = px[2] as i32;
                px[0] = r as u16;
                px[1] = ((gr + r) & mask) as u16;
                px[2] = ((br + r) & mask) as u16;
            }
        }
        ColorMode::DiffGFlipB => {
            for px in img.samples.chunks_exact_mut(ch) {
                let g = px[0] as i32;
                let rg = px[1] as i32;
                let gb = px[2] as i32;
                px[0] = ((rg + g) & mask) as u16;
                px[1] = g as u16;
                px[2] = ((g - gb) & mask) as u16;
            }
        }
        ColorMode::DiffAltFlipG => {
            for px in img.samples.chunks_exact_mut(ch) {
                let br = px[0] as i32;
                let rg = px[1] as i32;
                let r = px[2] as i32;
                px[0] = r as u16;
                px[1] = ((r - rg) & mask) as u16;
                px[2] = ((br + r) & mask) as u16;
            }
        }
        _ => {}
    }
}

/// Read pixels (8/16 bit, 1..4 channels) from any format the `image` crate supports.
#[cfg(feature = "encoder")]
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

/// Decode an in-memory image, using `name` for the format hint exactly like
/// [`load`] uses the file path. Batch mode reads ZIP entries without touching
/// the filesystem.
#[cfg(feature = "encoder")]
pub fn load_bytes(data: &[u8], name: &Path) -> Result<ImageData, String> {
    if let Some(ext) = name.extension().and_then(|e| e.to_str()) {
        let e = ext.to_ascii_lowercase();
        if matches!(e.as_str(), "ppm" | "pgm" | "pnm") {
            return load_pnm_bytes(data);
        }
    }
    let format = name.extension().and_then(ImageFormat::from_extension);
    let reader = match format {
        Some(fmt) => image::ImageReader::with_format(EncoderCursor::new(data), fmt),
        None => image::ImageReader::new(EncoderCursor::new(data))
            .with_guessed_format()
            .map_err(|e| format!("{}: {e}", name.display()))?,
    };
    let img = reader
        .decode()
        .map_err(|e| format!("{}: {e}", name.display()))?;
    from_dynamic(img)
}

#[cfg(feature = "encoder")]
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
#[cfg(feature = "encoder")]
pub fn png_bytes(img: &ImageData) -> Result<Vec<u8>, String> {
    let d = to_dynamic(img)?;
    let mut out = Vec::new();
    d.write_to(&mut std::io::Cursor::new(&mut out), ImageFormat::Png)
        .map_err(|e| format!("png encode: {e}"))?;
    Ok(out)
}

/// Encode an image to the bytes [`save`] would write for `path`'s extension.
/// `save` keeps the direct file path; batch mode uses this to write identical
/// bytes either to a directory or to a stored ZIP member.
#[cfg(feature = "decoder")]
pub fn encode_bytes(img: &ImageData, path: &Path) -> Result<Vec<u8>, String> {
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
        return pnm_bytes(img, &ext);
    }
    let d = to_dynamic(img)?;
    let mut out = Vec::new();
    let format = ImageFormat::from_extension(&ext);
    let result = match format {
        Some(fmt) => d
            .write_to(&mut Cursor::new(&mut out), fmt)
            .map_err(|e| e.to_string()),
        None => Err(format!("unsupported image format .{ext}")),
    };
    match result {
        Ok(()) => Ok(out),
        Err(e) => {
            out.clear();
            d.write_to(&mut Cursor::new(&mut out), ImageFormat::Png)
                .map_err(|e2| {
                    format!(
                        "could not encode {} ({} channels at {} bits) as .{ext} ({e}); \
                         PNG fallback also failed: {e2}",
                        "image", img.channels, img.bits
                    )
                })?;
            println!(
                "note: .{ext} cannot store {} channels at {} bits; wrote PNG data instead",
                img.channels, img.bits
            );
            Ok(out)
        }
    }
}

/// Save an image, choosing the format from the extension. Formats that cannot
/// represent the pixel format fall back to PNG.
#[cfg(feature = "decoder")]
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

#[cfg(feature = "encoder")]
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

#[cfg(feature = "encoder")]
fn load_pnm(path: &Path) -> Result<ImageData, String> {
    let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    load_pnm_bytes(&data)
}

#[cfg(feature = "encoder")]
fn load_pnm_bytes(data: &[u8]) -> Result<ImageData, String> {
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

#[cfg(feature = "decoder")]
fn pnm_bytes(img: &ImageData, ext: &str) -> Result<Vec<u8>, String> {
    if img.channels != 1 && img.channels != 3 {
        return Err("PNM only supports 1 or 3 channels".into());
    }
    if (ext == "pgm" && img.channels != 1) || (ext == "ppm" && img.channels != 3) {
        return Err(format!(".{ext} does not match {} channels", img.channels));
    }
    let kind = if img.channels == 1 { "P5" } else { "P6" };
    let maxval = if img.bits == 16 { 65535 } else { 255 };
    let mut out = Vec::new();
    out.extend_from_slice(format!("{kind}\n{} {}\n{maxval}\n", img.width, img.height).as_bytes());
    if img.bits == 8 {
        out.extend(img.samples.iter().map(|&s| s as u8));
    } else {
        for &s in &img.samples {
            out.extend_from_slice(&[(s >> 8) as u8, s as u8]);
        }
    }
    Ok(out)
}

#[cfg(feature = "decoder")]
fn save_pnm(img: &ImageData, path: &Path, ext: &str) -> Result<(), String> {
    let bytes = pnm_bytes(img, ext)?;
    let mut out =
        BufWriter::new(File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    out.write_all(&bytes).map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;
    Ok(())
}
