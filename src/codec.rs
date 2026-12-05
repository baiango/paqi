//! Container format and the encode/decode drivers.

use crate::arith::{Decoder, Encoder};
use crate::image::{color_forward, color_inverse, ColorMode, ImageData};
use crate::model::{Model, Tuning};

const MAGIC: &[u8; 5] = b"PAQ2D";
const VERSION: u8 = 4;
const HEADER_FIXED: usize = 31;
/// Safety limit so a corrupt or hostile header cannot request an enormous
/// allocation. 512 M samples is a 1 GiB 16-bit buffer.
const MAX_SAMPLES: usize = 1 << 29;

#[derive(Clone, Debug)]
pub struct Header {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub bits: u8,
    pub color: ColorMode,
    pub crc: u32,
    pub suggest_ext: String,
    pub tuning: Tuning,
}

impl Header {
    pub fn bits_per_pixel(&self) -> f64 {
        self.channels as f64 * self.bits as f64
    }
}

fn crc32_image(img: &ImageData) -> u32 {
    let two = img.bits == 16;
    let mut crc = 0xffff_ffffu32;
    for &s in &img.samples {
        if two {
            crc = crc32_step(crc, (s >> 8) as u8);
        }
        crc = crc32_step(crc, s as u8);
    }
    !crc
}

#[inline]
pub(crate) fn crc32_step(mut crc: u32, b: u8) -> u32 {
    crc ^= b as u32;
    for _ in 0..8 {
        let m = (crc & 1).wrapping_neg();
        crc = (crc >> 1) ^ (0xEDB8_8320 & m);
    }
    crc
}

pub(crate) fn crc32_bytes(data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in data {
        crc = crc32_step(crc, b);
    }
    !crc
}

fn validate(img: &ImageData) -> Result<(), String> {
    if img.width == 0 || img.height == 0 {
        return Err("image has zero width or height".into());
    }
    if !(1..=4).contains(&img.channels) {
        return Err(format!("unsupported channel count {}", img.channels));
    }
    if img.bits != 8 && img.bits != 16 {
        return Err(format!("unsupported bit depth {}", img.bits));
    }
    if img.bits == 8 && img.samples.iter().any(|&s| s > 255) {
        return Err("8 bit image contains samples above 255".into());
    }
    if img.samples.len() != img.expected_samples() {
        return Err("image pixel buffer has the wrong size".into());
    }
    if img.samples.len() > MAX_SAMPLES {
        return Err("image is too large (over 512 million samples)".into());
    }
    Ok(())
}

fn write_header(h: &Header) -> Vec<u8> {
    let ext = h.suggest_ext.as_bytes();
    let ext = &ext[..ext.len().min(15)];
    let mut out = Vec::with_capacity(HEADER_FIXED + ext.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(h.color.to_u8());
    out.push(h.channels);
    out.push(h.bits);
    out.extend_from_slice(&h.width.to_le_bytes());
    out.extend_from_slice(&h.height.to_le_bytes());
    out.extend_from_slice(&h.crc.to_le_bytes());
    out.extend_from_slice(&h.tuning.to_bytes());
    out.push(ext.len() as u8);
    out.extend_from_slice(ext);
    out
}

fn parse_header(data: &[u8]) -> Result<(Header, usize), String> {
    if data.len() < HEADER_FIXED {
        return Err("file too short to be a PAQ2D image".into());
    }
    if &data[0..5] != MAGIC {
        return Err("not a PAQ2D file (bad magic)".into());
    }
    if data[5] != VERSION {
        return Err(format!("unsupported format version {}", data[5]));
    }
    let color = ColorMode::from_u8(data[6])?;
    let channels = data[7];
    let bits = data[8];
    let width = u32::from_le_bytes(data[9..13].try_into().unwrap());
    let height = u32::from_le_bytes(data[13..17].try_into().unwrap());
    let crc = u32::from_le_bytes(data[17..21].try_into().unwrap());
    let tuning: [u8; 9] = data[21..30].try_into().unwrap();
    let tuning = Tuning::from_bytes(&tuning)?;
    let ext_len = data[30] as usize;
    let end = HEADER_FIXED + ext_len;
    if data.len() < end {
        return Err("truncated PAQ2D header".into());
    }
    let suggest_ext = String::from_utf8_lossy(&data[HEADER_FIXED..end]).to_string();
    Ok((
        Header {
            width,
            height,
            channels,
            bits,
            color,
            crc,
            suggest_ext,
            tuning,
        },
        end,
    ))
}

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Reversible colour transform. `Auto` uses G / R-G / B-G for images with
    /// 3 or more channels.
    pub color: ColorMode,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            color: ColorMode::Auto,
        }
    }
}

/// Encode a raw image into a `.paq` container.
pub fn encode(img: &ImageData, opts: EncodeOptions, suggest_ext: &str) -> Result<Vec<u8>, String> {
    encode_with(img, opts, suggest_ext, Tuning::default())
}

/// Encode with explicit model tuning (the tuning is stored in the header).
pub fn encode_with(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    validate(img)?;
    let color = opts.color.resolved(img.channels);
    if opts.color == ColorMode::Best && img.channels >= 3 {
        let a = encode_one(img, ColorMode::Diff, suggest_ext, tuning)?;
        let b = encode_one(img, ColorMode::YCoCg, suggest_ext, tuning)?;
        return Ok(if b.len() < a.len() { b } else { a });
    }
    encode_one(img, color, suggest_ext, tuning)
}

fn encode_one(
    img: &ImageData,
    color: ColorMode,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    let mut work = img.clone();
    let crc = crc32_image(img);
    color_forward(&mut work, color);

    let nb = (work.bits / 8) as usize;
    let total_bytes = work.samples.len() * nb;
    let mut model = Model::new_with(total_bytes, tuning);
    let mut enc = Encoder::new();

    let (w, h, ch) = (
        work.width as usize,
        work.height as usize,
        work.channels as usize,
    );
    let mut idx = 0usize;
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                let sample = work.samples[idx];
                idx += 1;
                let mut hi = 0u32;
                for bi in 0..nb {
                    let aux = if nb == 2 {
                        if bi == 0 {
                            0
                        } else {
                            hi * 2 + 1
                        }
                    } else {
                        0
                    };
                    model.start_byte(&work, x, y, c, aux);
                    let byte = ((sample >> (8 * (nb - 1 - bi))) & 0xff) as u8;
                    for k in 0..8 {
                        let bit = ((byte >> (7 - k)) & 1) as u32;
                        let p = model.predict() as u32;
                        enc.encode(bit, p);
                        model.update(bit);
                    }
                    model.end_byte(byte);
                    if bi == 0 && nb == 2 {
                        hi = byte as u32;
                    }
                }
            }
        }
    }

    let header = Header {
        width: img.width,
        height: img.height,
        channels: img.channels,
        bits: img.bits,
        color,
        crc,
        suggest_ext: suggest_ext.to_string(),
        tuning,
    };
    let mut out = write_header(&header);
    out.extend_from_slice(&enc.finish());
    Ok(out)
}

/// Decode a `.paq` container back to raw pixels. The model configuration is
/// read from the file header, so decoding only needs the file itself.
pub fn decode(data: &[u8]) -> Result<(ImageData, Header), String> {
    let (header, off) = parse_header(data)?;
    if header.width == 0 || header.height == 0 {
        return Err("invalid image dimensions in header".into());
    }
    if !(1..=4).contains(&header.channels) {
        return Err(format!("invalid channel count {}", header.channels));
    }
    if header.bits != 8 && header.bits != 16 {
        return Err(format!("invalid bit depth {}", header.bits));
    }
    let payload = &data[off..];
    let nb = (header.bits / 8) as usize;
    let (w, h, ch) = (
        header.width as usize,
        header.height as usize,
        header.channels as usize,
    );
    let total_samples = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(ch))
        .ok_or("image dimensions overflow")?;
    if total_samples > MAX_SAMPLES {
        return Err("image is too large to decode".into());
    }
    let mut img = ImageData {
        width: header.width,
        height: header.height,
        channels: header.channels,
        bits: header.bits,
        samples: vec![0u16; total_samples],
    };
    let total_bytes = total_samples.checked_mul(nb).ok_or("image is too large")?;
    let mut model = Model::new_with(total_bytes, header.tuning);
    let mut dec = Decoder::new(payload);

    let mut idx = 0usize;
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                let mut sample = 0u16;
                for bi in 0..nb {
                    let aux = if nb == 2 {
                        if bi == 0 {
                            0
                        } else {
                            ((sample >> 8) as u32) * 2 + 1
                        }
                    } else {
                        0
                    };
                    model.start_byte(&img, x, y, c, aux);
                    let mut byte = 0u8;
                    for _ in 0..8 {
                        let p = model.predict() as u32;
                        let bit = dec.decode(p);
                        model.update(bit);
                        byte = (byte << 1) | bit as u8;
                    }
                    model.end_byte(byte);
                    sample |= (byte as u16) << (8 * (nb - 1 - bi));
                }
                img.samples[idx] = sample;
                idx += 1;
            }
        }
    }

    if header.color != ColorMode::None {
        color_inverse(&mut img, header.color);
    }
    let got = crc32_image(&img);
    if got != header.crc {
        return Err(format!(
            "checksum mismatch: expected {:08x}, got {:08x} (corrupt file?)",
            header.crc, got
        ));
    }
    Ok((img, header))
}

/// Read just the container header (for `paqi info`).
pub fn read_header(data: &[u8]) -> Result<Header, String> {
    parse_header(data).map(|(h, _)| h)
}
