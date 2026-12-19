//! Container format and the encode/decode drivers.

use std::sync::LazyLock;

use crate::arith::{Decoder, Encoder};
use crate::image::{
    color_forward, color_forward_aligned, color_inverse, color_inverse_aligned,
    find_horizontal_shift, ColorMode, ImageData,
};
use crate::model::{Model, Tuning};

const MAGIC: &[u8; 5] = b"PAQ2D";
/// Current container version. Version 9 changes model semantics in a way that
/// is fixed and needs no per-image flag, so the version byte alone selects it.
pub(crate) const VERSION: u8 = 9;
/// Oldest container this build still decodes.
const VERSION_MIN: u8 = 8;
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
    /// Version-9 raw streams code one channel plane at a time.
    pub channel_planar: bool,
    /// Version-9 `AlignedYCoCg` R/B horizontal circular shifts.
    pub align: Option<(i8, i8)>,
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

/// Fixed-point `log2(n)` in Q16, for `n >= 1`.
///
/// The result is `k<<16` plus 16 fractional bits extracted by repeated
/// squaring of the Q32 mantissa, so the value is deterministic and integer
/// only. For the counts used here the error against an exact logarithm is at
/// most one Q16 unit.
fn log2_q16(n: u32) -> u64 {
    debug_assert!(n > 0);
    let k = 31 - n.leading_zeros();
    // Q32 mantissa in [1, 2).
    let mut x = ((n as u64) << 32) >> k;
    let mut res = (k as u64) << 16;
    for bit in (0..16).rev() {
        x = ((x as u128 * x as u128) >> 32) as u64;
        if x >= 2u64 << 32 {
            x >>= 1;
            res |= 1 << bit;
        }
    }
    res
}

/// Conditional entropy `H(cur|left) + H(cur|up)` of one joint histogram,
/// summed over all 65,536 `(cur, neighbour)` cells. The neighbour marginal is
/// derived by summing the joint counts, so only one 256 KiB table is needed.
fn hist_conditional_entropy(hist: &[u32; 1 << 16]) -> u128 {
    let mut joint = 0u128;
    for &c in hist.iter() {
        if c != 0 {
            joint += c as u128 * log2_q16(c) as u128;
        }
    }
    let mut marginal = 0u128;
    for nb in 0..256usize {
        let mut n = 0u32;
        for cur in 0..256usize {
            n += hist[(cur << 8) | nb];
        }
        if n != 0 {
            marginal += n as u128 * log2_q16(n) as u128;
        }
    }
    marginal - joint
}

/// The R01 colour-selection statistic: left/up conditional entropy of the
/// coded bytes, summed over channels and both spatial directions.
fn conditional_entropy_total(img: &ImageData) -> u128 {
    debug_assert_eq!(img.bits, 8);
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    let mut hist = Box::new([0u32; 1 << 16]);
    let mut total = 0u128;
    for c in 0..ch {
        hist.fill(0);
        for y in 0..h {
            for x in 1..w {
                let i = (y * w + x) * ch + c;
                let cur = img.samples[i] as usize;
                let nb = img.samples[i - ch] as usize;
                hist[(cur << 8) | nb] += 1;
            }
        }
        total += hist_conditional_entropy(&hist);
        hist.fill(0);
        for y in 1..h {
            for x in 0..w {
                let i = (y * w + x) * ch + c;
                let cur = img.samples[i] as usize;
                let nb = img.samples[i - w * ch] as usize;
                hist[(cur << 8) | nb] += 1;
            }
        }
        total += hist_conditional_entropy(&hist);
    }
    total
}

/// Reflected CRC-32 (polynomial `0xEDB8_8320`) byte table, built once.
static CRC32_TABLE: LazyLock<[u32; 256]> = LazyLock::new(|| {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut crc = i as u32;
        for _ in 0..8 {
            let m = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & m);
        }
        *slot = crc;
    }
    table
});

#[inline]
pub(crate) fn crc32_step(crc: u32, b: u8) -> u32 {
    (crc >> 8) ^ CRC32_TABLE[((crc ^ b as u32) & 255) as usize]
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

/// Version-9 output-extension codes. `0` means no suggested extension.
fn ext_code(ext: &str) -> u8 {
    match ext.to_ascii_lowercase().as_str() {
        "png" => 1,
        "bmp" => 2,
        "tif" => 3,
        "ppm" => 4,
        "pgm" => 5,
        "pnm" => 6,
        "tga" => 7,
        _ => 0,
    }
}

fn ext_name(code: u8) -> Result<&'static str, String> {
    Ok(match code {
        0 => "",
        1 => "png",
        2 => "bmp",
        3 => "tif",
        4 => "ppm",
        5 => "pgm",
        6 => "pnm",
        7 => "tga",
        other => return Err(format!("invalid output-extension code {other}")),
    })
}

fn write_header(h: &Header) -> Vec<u8> {
    let mut out = Vec::with_capacity(HEADER_FIXED + 4 + h.suggest_ext.len());
    out.extend_from_slice(MAGIC);
    out.push(h.tuning.format_version);
    let mut flags = h.color.to_u8();
    if h.planar {
        flags |= 0x80;
    }
    if h.channel_planar {
        flags |= 0x40;
    }
    out.push(flags);
    out.push(h.channels);
    out.push(h.bits);
    out.extend_from_slice(&h.width.to_le_bytes());
    out.extend_from_slice(&h.height.to_le_bytes());
    out.extend_from_slice(&h.crc.to_le_bytes());
    out.extend_from_slice(&h.tuning.to_bytes());
    if let Some((dx_r, dx_b)) = h.align {
        out.push(dx_r as u8);
        out.push(dx_b as u8);
    }
    if h.planar {
        out.extend_from_slice(&h.split_len.to_le_bytes());
    }
    if h.tuning.format_version >= 9 {
        out.push(ext_code(&h.suggest_ext));
    } else {
        // Version 8 stored the extension as a length-prefixed ASCII string.
        out.push(h.suggest_ext.len() as u8);
        out.extend_from_slice(h.suggest_ext.as_bytes());
    }
    out
}

fn parse_header(data: &[u8]) -> Result<(Header, usize), String> {
    if data.len() < HEADER_FIXED {
        return Err("file too short to be a PAQ2D image".into());
    }
    if &data[0..5] != MAGIC {
        return Err("not a PAQ2D file (bad magic)".into());
    }
    let version = data[5];
    if !(VERSION_MIN..=VERSION).contains(&version) {
        return Err(format!("unsupported format version {version}"));
    }
    let version = data[5];
    let flags = data[6];
    let planar = flags & 0x80 != 0;
    let (color_bits, channel_planar) = if version >= 9 {
        (flags & 0x3f, flags & 0x40 != 0)
    } else {
        (flags & 0x7f, false)
    };
    if planar && channel_planar {
        return Err("planar 16-bit and channel-planar flags are exclusive".into());
    }
    let color = ColorMode::from_u8(color_bits)?;
    if version < 9 && color == ColorMode::AlignedYCoCg {
        return Err("aligned YCoCg is a version 9 feature".into());
    }
    let channels = data[7];
    let bits = data[8];
    if channel_planar && (bits != 8 || color != ColorMode::None) {
        return Err("channel-planar layout requires an 8-bit raw stream".into());
    }
    let width = u32::from_le_bytes(data[9..13].try_into().unwrap());
    let height = u32::from_le_bytes(data[13..17].try_into().unwrap());
    let crc = u32::from_le_bytes(data[17..21].try_into().unwrap());
    let tuning: [u8; 9] = data[21..30].try_into().unwrap();
    let mut tuning = Tuning::from_bytes(&tuning)?;
    // The container version selects legacy (8) or current (9) model
    // semantics. It is derived from the header, never serialized in `Tuning`.
    tuning.format_version = version;
    let mut pos = 30usize; // length of the extension string
    let align = if color == ColorMode::AlignedYCoCg {
        if data.len() < pos + 2 {
            return Err("truncated aligned-colour header".into());
        }
        let dx_r = data[pos] as i8;
        let dx_b = data[pos + 1] as i8;
        pos += 2;
        Some((dx_r, dx_b))
    } else {
        None
    };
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
    let (suggest_ext, end) = if version >= 9 {
        let code = data[pos];
        (ext_name(code)?.to_string(), pos + 1)
    } else {
        let ext_len = data[pos] as usize;
        pos += 1;
        let end = pos + ext_len;
        if data.len() < end {
            return Err("truncated PAQ2D header".into());
        }
        (String::from_utf8_lossy(&data[pos..end]).to_string(), end)
    };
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
            channel_planar,
            align,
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
    // `tuning.format_version` selects the container version: the level
    // presets default to VERSION, while tests may request a legacy version.
    if opts.color == ColorMode::Auto {
        if img.bits == 8 && img.channels >= 3 {
            return encode_auto(img, suggest_ext, tuning);
        }
        let color = opts.color.resolved(img.channels, img.bits);
        return encode_one(img, color, suggest_ext, tuning);
    }
    if opts.color == ColorMode::Best && img.channels >= 3 {
        let a = encode_one(img, ColorMode::Diff, suggest_ext, tuning)?;
        let b = encode_one(img, ColorMode::YCoCg, suggest_ext, tuning)?;
        return Ok(if b.len() < a.len() { b } else { a });
    }
    let color = opts.color.resolved(img.channels, img.bits);
    encode_one(img, color, suggest_ext, tuning)
}

/// `Auto` for 8-bit colour: keep raw RGB(A) when its left/up conditional
/// entropy is clearly lower than the YCoCg-R one, otherwise keep YCoCg-R
/// unless `G / R-G / B-G` is clearly better still. Both candidates need one
/// pass over the samples; only the chosen workspace is kept, and it goes
/// straight to the payload coder.
fn encode_auto(img: &ImageData, suggest_ext: &str, tuning: Tuning) -> Result<Vec<u8>, String> {
    let h_raw = conditional_entropy_total(img);
    let mut ycocg = img.clone();
    color_forward(&mut ycocg, ColorMode::YCoCg);
    let h_ycocg = conditional_entropy_total(&ycocg);
    // R02's Diff candidate. R05 also needs its statistic even when R01 kept
    // raw, so it is always available here; the workspace itself is rebuilt
    // only if Diff wins.
    let h_diff = {
        let mut diff = img.clone();
        color_forward(&mut diff, ColorMode::Diff);
        conditional_entropy_total(&diff)
    };
    // R05: align the R/B planes to G before YCoCg. The candidate is only taken
    // when it beats the best of the unaligned candidates by the same 0.9
    // guard used by R01.
    let dx_r = find_horizontal_shift(img, 0);
    let dx_b = find_horizontal_shift(img, 2);
    let mut aligned = img.clone();
    color_forward_aligned(&mut aligned, dx_r as i8, dx_b as i8);
    let h_aligned = conditional_entropy_total(&aligned);

    let h_best = h_raw.min(h_ycocg).min(h_diff);
    if 10 * h_aligned < 9 * h_best {
        return encode_workspace(
            img,
            &aligned,
            ColorMode::AlignedYCoCg,
            Some((dx_r as i8, dx_b as i8)),
            suggest_ext,
            tuning,
        );
    }
    if 10 * h_raw < 9 * h_ycocg {
        return encode_workspace(img, img, ColorMode::None, None, suggest_ext, tuning);
    }
    // A deliberately narrow 4% guard: Diff wins on some 4:2:0-sourced photos
    // but loses badly as a blanket default.
    if 25 * h_diff < 24 * h_ycocg {
        let mut diff = img.clone();
        color_forward(&mut diff, ColorMode::Diff);
        encode_workspace(img, &diff, ColorMode::Diff, None, suggest_ext, tuning)
    } else {
        encode_workspace(img, &ycocg, ColorMode::YCoCg, None, suggest_ext, tuning)
    }
}

fn encode_one(
    img: &ImageData,
    color: ColorMode,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    if color == ColorMode::None {
        // No transform: borrow the caller's samples instead of cloning them.
        return encode_workspace(img, img, color, None, suggest_ext, tuning);
    }
    let mut work = img.clone();
    color_forward(&mut work, color);
    encode_workspace(img, &work, color, None, suggest_ext, tuning)
}

/// Encode an already transformed workspace; the CRC always covers the
/// original samples.
fn encode_workspace(
    img: &ImageData,
    work: &ImageData,
    color: ColorMode,
    align: Option<(i8, i8)>,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    let crc = crc32_image(img);
    // Channel-planar raw layout and the aligned transform are version 9
    // features; a legacy container must stay on the version 8 layout.
    let channel_planar =
        work.bits == 8 && color == ColorMode::None && tuning.format_version >= 9;

    let (planar, split_len, payload) = if work.bits == 8 {
        (false, 0u32, encode_payload(work, tuning, channel_planar)?)
    } else {
        // Static 16-bit layout: code the high-byte and low-byte planes as two
        // ordinary 8-bit images. No adaptive cross-plane modelling.
        let hi = byte_plane(work, 8);
        let lo = byte_plane(work, 0);
        let hi_payload = encode_payload(&hi, tuning, false)?;
        let lo_payload = encode_payload(&lo, tuning, false)?;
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
        channel_planar,
        align,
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

fn encode_payload(
    img: &ImageData,
    tuning: Tuning,
    channel_planar: bool,
) -> Result<Vec<u8>, String> {
    if img.bits != 8 || img.samples.len() != img.expected_samples() {
        return Err("internal error: expected an 8-bit plane".into());
    }
    let mut model = Model::new_with(img.samples.len(), tuning, channel_planar);
    let mut enc = Encoder::new();
    let (w, h, ch) = (
        img.width as usize,
        img.height as usize,
        img.channels as usize,
    );
    let mut idx = 0usize;
    if channel_planar {
        // One continuous stream, one channel plane after another.
        for c in 0..ch {
            idx = c;
            for y in 0..h {
                for x in 0..w {
                    let byte = img.samples[idx] as u8;
                    idx += ch;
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
    } else {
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
            false,
        )?;
        let lo = decode_payload(
            header.width,
            header.height,
            header.channels,
            header.tuning,
            &payload[split..],
            false,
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
            header.channel_planar,
        )?
    };
    let mut img = ImageData {
        width: header.width,
        height: header.height,
        channels: header.channels,
        bits: header.bits,
        samples,
    };

    match header.color {
        ColorMode::None => {}
        ColorMode::AlignedYCoCg => {
            let (dx_r, dx_b) = header
                .align
                .ok_or("aligned-colour stream is missing its shifts")?;
            color_inverse_aligned(&mut img, dx_r, dx_b);
        }
        color => color_inverse(&mut img, color),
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
    channel_planar: bool,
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
    let mut model = Model::new_with(total, tuning, channel_planar);
    let mut dec = Decoder::new(payload);
    let mut idx;
    if channel_planar {
        for c in 0..ch {
            idx = c;
            for y in 0..h {
                for x in 0..w {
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
                    idx += ch;
                }
            }
        }
    } else {
        idx = 0;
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
    }
    Ok(img.samples)
}

/// Read just the container header (for `paqi info`).
pub fn read_header(data: &[u8]) -> Result<Header, String> {
    parse_header(data).map(|(h, _)| h)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn crc32_reference(data: &[u8]) -> u32 {
        let mut crc = 0xffff_ffffu32;
        for &b in data {
            crc ^= b as u32;
            for _ in 0..8 {
                let m = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & m);
            }
        }
        !crc
    }

    #[test]
    fn crc32_table_matches_bitwise_reference() {
        for b in 0..=255u8 {
            assert_eq!(crc32_bytes(&[b]), crc32_reference(&[b]), "byte {b}");
        }
        let mut seed = 0x1234_5678u64;
        for len in [
            0usize,
            1,
            2,
            3,
            7,
            8,
            9,
            255,
            256,
            257,
            4096,
            65_536,
            1 << 20,
        ] {
            let mut buf = vec![0u8; len];
            for v in buf.iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = (seed >> 33) as u8;
            }
            assert_eq!(crc32_bytes(&buf), crc32_reference(&buf), "len {len}");
        }
    }

    #[test]
    fn log2_q16_exact_at_powers_of_two() {
        for k in 0..=29u32 {
            assert_eq!(log2_q16(1 << k), (k as u64) << 16, "2^{k}");
        }
    }

    #[test]
    fn log2_q16_matches_golden_values() {
        // Exact `round(log2(n) * 65536)` for 1..16 and every power of two
        // up to 2^16, plus and minus one. Generated once outside the codec.
        const GOLDEN: [(u32, u64); 46] = [
            (1, 0),
            (2, 65536),
            (3, 103872),
            (4, 131072),
            (5, 152170),
            (6, 169408),
            (7, 183983),
            (8, 196608),
            (9, 207744),
            (10, 217706),
            (11, 226717),
            (12, 234944),
            (13, 242512),
            (14, 249519),
            (15, 256042),
            (16, 262144),
            (3, 103872),
            (7, 183983),
            (15, 256042),
            (31, 324678),
            (63, 391727),
            (127, 458010),
            (255, 523918),
            (511, 589639),
            (1023, 655268),
            (2047, 720850),
            (4095, 786409),
            (8191, 851956),
            (16383, 917498),
            (32767, 983037),
            (65535, 1048575),
            (5, 152170),
            (9, 207744),
            (17, 267876),
            (33, 330589),
            (65, 394682),
            (129, 459488),
            (257, 524657),
            (513, 590008),
            (1025, 655452),
            (2049, 720942),
            (4097, 786455),
            (8193, 851980),
            (16385, 917510),
            (32769, 983043),
            (65537, 1048577),
        ];
        for (n, want) in GOLDEN {
            let got = log2_q16(n);
            let diff = got.abs_diff(want);
            assert!(diff <= 1, "log2_q16({n}) = {got}, want {want} ±1");
        }
    }

    #[test]
    fn log2_q16_is_monotonic() {
        let mut prev = log2_q16(1);
        for n in 2..=1_000_000u32 {
            let cur = log2_q16(n);
            assert!(cur >= prev, "log2_q16({n}) < previous");
            prev = cur;
        }
    }

    #[test]
    fn auto_selects_raw_for_independent_channels() {
        // Three unrelated horizontal ramps: YCoCg mixes them and is worse.
        let w = 64u32;
        let h = 32u32;
        let mut samples = Vec::new();
        for y in 0..h {
            for x in 0..w {
                samples.push(((x * 3 + y) & 0xff) as u16);
                samples.push(((x * 7 + y * 2) & 0xff) as u16);
                samples.push(((x * 11 + y * 5) & 0xff) as u16);
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        };
        let mut ycocg = img.clone();
        color_forward(&mut ycocg, ColorMode::YCoCg);
        let h_raw = conditional_entropy_total(&img);
        let h_yc = conditional_entropy_total(&ycocg);
        assert!(10 * h_raw < 9 * h_yc, "raw {h_raw} vs ycocg {h_yc}");
        let coded = encode_with(&img, EncodeOptions::default(), "png", Tuning::default()).unwrap();
        assert_eq!(read_header(&coded).unwrap().color, ColorMode::None);
        let (back, _) = decode(&coded).unwrap();
        assert_eq!(back, img);
    }
}
