//! Container format and the encode/decode drivers.

use crate::arith::{Decoder, Encoder};
use crate::image::{color_forward, color_inverse, ColorMode, ImageData};
use crate::model::{Model, Tuning};

const MAGIC: &[u8; 5] = b"PAQ2D";
/// Current container version. Version 9 changes model semantics in a way that
/// is fixed and needs no per-image flag, so the version byte alone selects it.
const VERSION: u8 = 9;
/// Oldest container this build still decodes.
const MIN_VERSION: u8 = 8;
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
    /// 16-bit images are stored as separate high/low 8-bit planes.
    pub planar: bool,
    /// Length of the high-byte plane payload (planar containers only).
    pub split_len: u32,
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
    let mut out = Vec::with_capacity(HEADER_FIXED + 4 + ext.len());
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    out.push(h.color.to_u8() | if h.planar { 0x80 } else { 0 });
    out.push(h.channels);
    out.push(h.bits);
    out.extend_from_slice(&h.width.to_le_bytes());
    out.extend_from_slice(&h.height.to_le_bytes());
    out.extend_from_slice(&h.crc.to_le_bytes());
    out.extend_from_slice(&h.tuning.to_bytes());
    if h.planar {
        out.extend_from_slice(&h.split_len.to_le_bytes());
    }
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
    if data[5] < MIN_VERSION || data[5] > VERSION {
        return Err(format!("unsupported format version {}", data[5]));
    }
    let version = data[5];
    let flags = data[6];
    let planar = flags & 0x80 != 0;
    let color = ColorMode::from_u8(flags & 0x7f)?;
    let channels = data[7];
    let bits = data[8];
    let width = u32::from_le_bytes(data[9..13].try_into().unwrap());
    let height = u32::from_le_bytes(data[13..17].try_into().unwrap());
    let crc = u32::from_le_bytes(data[17..21].try_into().unwrap());
    let tuning: [u8; 9] = data[21..30].try_into().unwrap();
    let mut tuning = Tuning::from_bytes(&tuning)?;
    // The container version selects legacy (8) or current (9) model
    // semantics. It is derived from the header, never serialized in `Tuning`.
    tuning.format_version = version;
    let mut pos = 30usize; // length of the extension string
    let split_len = if planar {
        if data.len() < pos + 4 {
            return Err("truncated planar header".into());
        }
        let v = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        v
    } else {
        0
    };
    if data.len() <= pos {
        return Err("truncated PAQ2D header".into());
    }
    let ext_len = data[pos] as usize;
    pos += 1;
    let end = pos + ext_len;
    if data.len() < end {
        return Err("truncated PAQ2D header".into());
    }
    let suggest_ext = String::from_utf8_lossy(&data[pos..end]).to_string();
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
            planar,
            split_len,
        },
        end,
    ))
}

#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Reversible colour transform. `Auto` uses YCoCg-R for 8-bit colour and
    /// G / R-G / B-G for 16-bit colour.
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
    let color = opts.color.resolved(img.channels, img.bits);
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

    let (planar, split_len, payload) = if work.bits == 8 {
        (false, 0u32, encode_payload(&work, tuning)?)
    } else {
        // Static 16-bit layout: code the high-byte and low-byte planes as two
        // ordinary 8-bit images. No adaptive cross-plane modelling.
        let hi = byte_plane(&work, 8);
        let lo = byte_plane(&work, 0);
        let hi_payload = encode_payload(&hi, tuning)?;
        let lo_payload = encode_payload(&lo, tuning)?;
        let split = hi_payload.len() as u32;
        let mut payload = hi_payload;
        payload.extend_from_slice(&lo_payload);
        (true, split, payload)
    };

    let header = Header {
        width: img.width,
        height: img.height,
        channels: img.channels,
        bits: img.bits,
        color,
        crc,
        suggest_ext: suggest_ext.to_string(),
        tuning,
        planar,
        split_len,
    };
    let mut out = write_header(&header);
    out.extend_from_slice(&payload);
    Ok(out)
}

fn byte_plane(img: &ImageData, shift: u32) -> ImageData {
    ImageData {
        width: img.width,
        height: img.height,
        channels: img.channels,
        bits: 8,
        samples: img.samples.iter().map(|&s| (s >> shift) & 0xff).collect(),
    }
}

fn encode_payload(img: &ImageData, tuning: Tuning) -> Result<Vec<u8>, String> {
    if img.bits != 8 || img.samples.len() != img.expected_samples() {
        return Err("internal error: expected an 8-bit plane".into());
    }
    let mut model = Model::new_with(img.samples.len(), tuning);
    let mut enc = Encoder::new();
    let (w, h, ch) = (
        img.width as usize,
        img.height as usize,
        img.channels as usize,
    );
    let mut idx = 0usize;
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                let byte = img.samples[idx] as u8;
                idx += 1;
                model.start_byte(img, x, y, c, 0);
                for k in 0..8 {
                    let bit = ((byte >> (7 - k)) & 1) as u32;
                    let p = model.predict() as u32;
                    enc.encode(bit, p);
                    model.update(bit);
                }
                model.end_byte(byte);
            }
        }
    }
    Ok(enc.finish())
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
    let samples: Vec<u16> = if header.planar {
        if header.bits != 16 {
            return Err("planar container must be 16-bit".into());
        }
        let split = header.split_len as usize;
        if split == 0 || split > payload.len() {
            return Err("invalid planar split in header".into());
        }
        let hi = decode_payload(
            header.width,
            header.height,
            header.channels,
            header.tuning,
            &payload[..split],
        )?;
        let lo = decode_payload(
            header.width,
            header.height,
            header.channels,
            header.tuning,
            &payload[split..],
        )?;
        hi.into_iter().zip(lo).map(|(a, b)| (a << 8) | b).collect()
    } else {
        if header.bits != 8 {
            return Err("16-bit container must use the planar layout".into());
        }
        decode_payload(
            header.width,
            header.height,
            header.channels,
            header.tuning,
            payload,
        )?
    };
    let mut img = ImageData {
        width: header.width,
        height: header.height,
        channels: header.channels,
        bits: header.bits,
        samples,
    };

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

fn decode_payload(
    width: u32,
    height: u32,
    channels: u8,
    tuning: Tuning,
    payload: &[u8],
) -> Result<Vec<u16>, String> {
    let w = width as usize;
    let h = height as usize;
    let ch = channels as usize;
    let total = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(ch))
        .ok_or("image dimensions overflow")?;
    let mut img = ImageData {
        width,
        height,
        channels,
        bits: 8,
        samples: vec![0u16; total],
    };
    let mut model = Model::new_with(total, tuning);
    let mut dec = Decoder::new(payload);
    let mut idx = 0usize;
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                model.start_byte(&img, x, y, c, 0);
                let mut byte = 0u8;
                for _ in 0..8 {
                    let p = model.predict() as u32;
                    let bit = dec.decode(p);
                    model.update(bit);
                    byte = (byte << 1) | bit as u8;
                }
                model.end_byte(byte);
                img.samples[idx] = byte as u16;
                idx += 1;
            }
        }
    }
    Ok(img.samples)
}

/// Read just the container header (for `paqi info`).
pub fn read_header(data: &[u8]) -> Result<Header, String> {
    parse_header(data).map(|(h, _)| h)
}
