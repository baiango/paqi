//! Container format and the encode/decode drivers.

use std::sync::LazyLock;

use crate::arith::{Decoder, Encoder};
use crate::image::{
    color_forward, color_inverse, color_inverse_aligned, spatial_inverse_sub, spatial_inverse_up,
    ColorMode, ImageData,
};
use crate::model::{
    Model, ModelConfig, Tuning, N_INPUTS, N_INPUTS_V10, N_INPUTS_V11, N_INPUTS_V14, N_MODELS,
    N_MODELS_V10, N_MODELS_V11, N_PRED_EXPERTS, N_PRED_EXPERTS_V10, N_PRED_EXPERTS_V11,
    N_PRED_EXPERTS_V14,
};

const MAGIC: &[u8; 5] = b"PAQ2D";
/// Current container version. Version 10 adds the self-describing feature
/// header; version 11 widens periods to 0..64 and adds reference/DC modes;
/// version 12 is the fixed default path using the 26/30/59 model geometry and
/// universal causal reference predictors with an all-zero feature header;
/// version 13 fences new model semantics behind the same fixed header;
/// version 14 extends the fixed model geometry with four certified expert slots
/// and the round-5 match domains behind the same all-zero feature header.
/// version 15 keeps the fixed v14 geometry with causal local-shift predictors.
/// version 16 adds fixed-lift raw low-bit colour evidence behind the same
/// all-zero feature header. Version 17 adds round-8 causal raw evidence.
/// Version 18 adds round-9 aligned-tile gradient and seam evidence.
pub(crate) const VERSION: u8 = 18;
/// Oldest container this build still decodes.
const VERSION_MIN: u8 = 8;
const HEADER_FIXED: usize = 31;
/// Bytes inserted after the tuning block by version 10 and later.
const V10_HEADER_LEN: usize = 16;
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
    /// Version-10 feature fields (zero for v8/v9 containers).
    pub v10: V10Header,
}

/// Self-describing feature header shared by version 10 and version 11. The
/// 16-byte layout is fixed; version 10 must leave bytes 8..15 zero and version
/// 11 fills the reference/DC fields at 38..44.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct V10Header {
    pub features: u32,
    pub spatial: u8,
    pub period_y: u8,
    pub period_x: u8,
    pub variant: u8,
    // v11 fields.
    pub period_y2: u8,
    pub period_x2: u8,
    pub shift_y: i8,
    pub shift_x: i8,
    pub mismatch_mode: u8,
    pub dc_mode: u8,
    pub ref_mode: u8,
}

impl V10Header {
    pub fn is_zero(&self) -> bool {
        self.features == 0
            && self.spatial == 0
            && self.period_y == 0
            && self.period_x == 0
            && self.variant == 0
    }

    /// True when any field needs version-11 semantics.
    pub fn needs_v11(&self) -> bool {
        self.period_y2 != 0
            || self.period_x2 != 0
            || self.shift_y != 0
            || self.shift_x != 0
            || self.mismatch_mode != 0
            || self.dc_mode != 0
            || self.ref_mode != 0
            || self.period_y > 32
            || self.period_x > 32
            || self.features & !0xff != 0
    }

    fn to_bytes(self) -> [u8; V10_HEADER_LEN] {
        let mut out = [0u8; V10_HEADER_LEN];
        out[0..4].copy_from_slice(&self.features.to_le_bytes());
        out[4] = self.spatial;
        out[5] = self.period_y;
        out[6] = self.period_x;
        out[7] = self.variant;
        out[8] = self.period_y2;
        out[9] = self.period_x2;
        out[10] = self.shift_y as u8;
        out[11] = self.shift_x as u8;
        out[12] = self.mismatch_mode;
        out[13] = self.dc_mode;
        out[14] = self.ref_mode;
        out
    }

    fn from_bytes(b: &[u8; V10_HEADER_LEN], version: u8) -> Result<Self, String> {
        if version >= 12 {
            if b.iter().any(|&v| v != 0) {
                return Err(format!("nonzero feature fields in fixed version-{version} header"));
            }
            return Ok(Self::default());
        }
        let features = u32::from_le_bytes(b[0..4].try_into().unwrap());
        let allowed = if version >= 11 { 0x0003_ffff } else { 0xff };
        if features & !allowed != 0 {
            return Err(format!(
                "unknown v{version} feature bits 0x{:08x}",
                features
            ));
        }
        if version < 11 && b[8..16].iter().any(|&v| v != 0) {
            return Err("nonzero reserved bytes in v10 header".into());
        }
        if version >= 11 && b[15] != 0 {
            return Err("nonzero reserved byte in v11 header".into());
        }
        let h = Self {
            features,
            spatial: b[4],
            period_y: b[5],
            period_x: b[6],
            variant: b[7],
            period_y2: b[8],
            period_x2: b[9],
            shift_y: b[10] as i8,
            shift_x: b[11] as i8,
            mismatch_mode: b[12],
            dc_mode: b[13],
            ref_mode: b[14],
        };
        h.validate_fields(version)?;
        Ok(h)
    }

    fn validate_fields(&self, version: u8) -> Result<(), String> {
        let spatial_max = if version >= 11 { 4 } else { 2 };
        if self.spatial > spatial_max {
            return Err(format!("invalid spatial mode {}", self.spatial));
        }
        let pmax = if version >= 11 { 64 } else { 32 };
        if self.period_y > pmax || self.period_x > pmax {
            return Err(format!("v{version} period out of range (0..{pmax})"));
        }
        if self.variant & !0x03 != 0 {
            return Err(format!(
                "unknown v{version} variant bits 0x{:02x}",
                self.variant
            ));
        }
        if version < 11 {
            return Ok(());
        }
        if self.period_y2 > 64 || self.period_x2 > 64 {
            return Err("v11 second period out of range (0..64)".into());
        }
        if !(-8..=8).contains(&self.shift_y) || !(-8..=8).contains(&self.shift_x) {
            return Err("v11 shift out of range (-8..8)".into());
        }
        if self.mismatch_mode > 2 {
            return Err(format!("invalid v11 mismatch mode {}", self.mismatch_mode));
        }
        if self.dc_mode > 2 {
            return Err(format!("invalid v11 dc mode {}", self.dc_mode));
        }
        if self.ref_mode & !0x3f != 0 {
            return Err(format!("unknown v11 ref-mode bits 0x{:02x}", self.ref_mode));
        }
        if self.mismatch_mode != 0 && self.features & (1 << 8) == 0 {
            return Err("v11 mismatch mode needs the approximate-repeat feature".into());
        }
        if self.ref_mode != 0 {
            if self.period_y == 0 && self.period_x == 0 {
                return Err("v11 reference needs a stored period".into());
            }
            if self.ref_mode & 1 != 0 && self.period_y == 0 {
                return Err("row reference needs period_y".into());
            }
            if self.ref_mode & 2 != 0 && self.period_x == 0 {
                return Err("column reference needs period_x".into());
            }
            if self.ref_mode & 4 != 0 && self.period_y2 == 0 && self.period_x2 == 0 {
                return Err("second-period reference needs a second period".into());
            }
            if self.ref_mode & 8 != 0 && (self.period_y == 0 || self.period_x == 0) {
                return Err("dual-direction reference needs both periods".into());
            }
            if self.ref_mode & 32 != 0 && self.features & (1 << 13) == 0 {
                return Err("transformed reference needs the transformed-spatial feature".into());
            }
        }
        if self.dc_mode != 0 && self.ref_mode == 0 {
            return Err("v11 DC mode needs a reference mode".into());
        }
        if self.features & (1 << 9) != 0 && self.period_y2 == 0 && self.period_x2 == 0 {
            return Err("second-period feature needs a second period".into());
        }
        if self.features & (1 << 9) == 0 && (self.period_y2 != 0 || self.period_x2 != 0) {
            return Err("second period needs the second-period feature".into());
        }
        if self.features & (1 << 10) != 0 && self.shift_y == 0 && self.shift_x == 0 {
            return Err("shifted-reference feature needs a nonzero shift".into());
        }
        if self.features & (1 << 10) == 0 && (self.shift_y != 0 || self.shift_x != 0) {
            return Err("stored shift needs the shifted-reference feature".into());
        }
        if self.features & (1 << 12) != 0 && (self.period_y == 0 || self.period_x == 0) {
            return Err("dual-direction feature needs both periods".into());
        }
        if self.features & (1 << 11) != 0 && self.dc_mode != 3 {
            return Err("reference-residual feature needs dc_mode=3".into());
        }
        Ok(())
    }

    fn validate_layout(
        &self,
        version: u8,
        color: ColorMode,
        bits: u8,
        planar: bool,
        channel_planar: bool,
    ) -> Result<(), String> {
        self.validate_fields(version)?;
        if self.features & 1 != 0 {
            let spatial_max = if version >= 11 { 4 } else { 2 };
            if !(1..=spatial_max).contains(&self.spatial) {
                return Err("spatial feature needs a stored spatial mode".into());
            }
            if color != ColorMode::None || bits != 8 || planar {
                return Err("spatial feature requires 8-bit non-planar raw colour".into());
            }
            if self.spatial == 1 && self.period_y == 0 {
                return Err("spatial Sub needs period_y>0".into());
            }
            if self.spatial == 2 && self.period_x == 0 {
                return Err("spatial Up needs period_x>0".into());
            }
        } else if self.spatial != 0 {
            return Err("spatial mode requires feature bit 0".into());
        }
        if self.features & 2 != 0 && self.period_y == 0 && self.period_x == 0 {
            return Err("periodic feature needs a stored period".into());
        }
        if self.features & 4 != 0 {
            if self.features & 1 != 0 {
                return Err("normalized match is mutually exclusive with spatial".into());
            }
            if self.variant & 1 == 0 || channel_planar {
                return Err("normalized match needs interleaved variant bit 0".into());
            }
        }
        if self.features & 8 != 0 {
            let periodic = self.features & 2 != 0 && (self.period_y > 0 || self.period_x > 0);
            if self.features & 1 == 0 && !periodic {
                return Err("delta contexts require spatial or periodic feature".into());
            }
        }
        if self.features & 16 != 0 && bits != 8 {
            return Err("source-colour experts require 8-bit samples".into());
        }
        if self.features & 32 != 0 && (self.features & (2 | 16) != (2 | 16)) {
            return Err("LUT experts require periodic and source-colour features".into());
        }
        if self.features & 64 != 0 && (self.features & (1 | 2)) == 0 {
            return Err("indirect-v2 requires spatial or periodic feature".into());
        }
        if self.features & 128 != 0 && self.features & 2 == 0 {
            return Err("reference mixer requires periodic feature".into());
        }
        if self.variant & 1 != 0 && channel_planar {
            return Err("interleaved variant requires channel-planar flag unset".into());
        }
        // Bits 0..8 and 10 are implemented here; 9, 11..17 belong to items
        // that another batch owns, so fail cleanly instead of mis-decoding.
        const V11_IMPLEMENTED: u32 = 0x1ff | (1 << 10);
        if self.features & !V11_IMPLEMENTED != 0 {
            return Err(format!(
                "v11 feature bits not implemented by this build (0x{:08x})",
                self.features
            ));
        }
        if self.features & (1 << 13) != 0 && color == ColorMode::None {
            return Err("transformed spatial references need a colour transform".into());
        }
        Ok(())
    }

    /// Feature bits armed by parsed-header consumers.
    #[inline]
    pub fn has(&self, bit: u32) -> bool {
        self.features & (1 << bit) != 0
    }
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

fn header_version(tuning: Tuning, v10: &V10Header) -> u8 {
    if tuning.format_version >= 18 && v10.is_zero() && !v10.needs_v11() {
        18
    } else if tuning.format_version >= 17 && v10.is_zero() && !v10.needs_v11() {
        17
    } else if tuning.format_version >= 16 && v10.is_zero() && !v10.needs_v11() {
        16
    } else if tuning.format_version >= 15 && v10.is_zero() && !v10.needs_v11() {
        15
    } else if tuning.format_version >= 14 && v10.is_zero() && !v10.needs_v11() {
        14
    } else if tuning.format_version >= 11 {
        if v10.needs_v11() {
            11
        } else if v10.is_zero() {
            if tuning.format_version >= 13 {
                13
            } else if tuning.format_version >= 12 {
                12
            } else {
                9
            }
        } else {
            10
        }
    } else if tuning.format_version >= 10 && v10.is_zero() {
        9
    } else {
        tuning.format_version
    }
}

fn write_header(h: &Header) -> Vec<u8> {
    let version = header_version(h.tuning, &h.v10);
    let mut out = Vec::with_capacity(HEADER_FIXED + V10_HEADER_LEN + 4 + h.suggest_ext.len());
    out.extend_from_slice(MAGIC);
    out.push(version);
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
    if version >= 10 {
        out.extend_from_slice(&h.v10.to_bytes());
    }
    if let Some((dx_r, dx_b)) = h.align {
        out.push(dx_r as u8);
        out.push(dx_b as u8);
    }
    if h.planar {
        out.extend_from_slice(&h.split_len.to_le_bytes());
    }
    if version >= 9 {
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
    // The container version selects legacy (8/9) or v10 model semantics. It
    // is derived from the header, never serialized in `Tuning`.
    tuning.format_version = version;
    let mut pos = 30usize;
    let v10 = if version >= 10 {
        if data.len() < pos + V10_HEADER_LEN {
            return Err("truncated v10 header".into());
        }
        let bytes: [u8; V10_HEADER_LEN] = data[pos..pos + V10_HEADER_LEN].try_into().unwrap();
        pos += V10_HEADER_LEN;
        V10Header::from_bytes(&bytes, version)?
    } else {
        V10Header::default()
    };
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
    if version >= 12 {
        if channel_planar {
            return Err("version 12 stream cannot use channel-planar layout".into());
        }
        let expected = if bits == 8 && channels >= 3 {
            ColorMode::Diff
        } else {
            ColorMode::None
        };
        if color != expected {
            return Err(format!(
                "version 12 requires fixed colour transform {expected:?}, got {color:?}"
            ));
        }
        if align.is_some() {
            return Err("version 12 stream cannot carry alignment shifts".into());
        }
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
    v10.validate_layout(version, color, bits, planar, channel_planar)?;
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
            v10,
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
///
/// Default `Auto` encodes always use the single universal version-12 path:
/// fixed colour transform, fixed 26/30/59 model geometry, all-zero feature
/// header, and adaptive causal reference predictors. Explicit non-`Auto`
/// colour modes and legacy `format_version` values remain available for
/// library compatibility tests.
pub fn encode_with(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    mut tuning: Tuning,
) -> Result<Vec<u8>, String> {
    validate(img)?;
    if opts.color == ColorMode::Auto && tuning.format_version >= 12 {
        let color = if img.bits == 8 && img.channels >= 3 {
            ColorMode::Diff
        } else {
            ColorMode::None
        };
        return encode_one(img, color, suggest_ext, tuning);
    }
    if opts.color == ColorMode::Auto {
        let color = opts.color.resolved(img.channels, img.bits);
        return encode_one(img, color, suggest_ext, tuning);
    }
    // Explicit colour overrides and legacy-version tests keep the legacy
    // encoder path; clamp the current default version to its v11 semantics.
    if tuning.format_version >= 12 {
        tuning.format_version = 11;
    }
    if opts.color == ColorMode::Best && img.channels >= 3 {
        let a = encode_one(img, ColorMode::Diff, suggest_ext, tuning)?;
        let b = encode_one(img, ColorMode::YCoCg, suggest_ext, tuning)?;
        return Ok(if b.len() < a.len() { b } else { a });
    }
    let color = opts.color.resolved(img.channels, img.bits);
    encode_one(img, color, suggest_ext, tuning)
}

fn encode_one(
    img: &ImageData,
    color: ColorMode,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    if color == ColorMode::None {
        // No transform: borrow the caller's samples instead of cloning them.
        return encode_workspace(
            img,
            img,
            color,
            None,
            suggest_ext,
            tuning,
            V10Header::default(),
        );
    }
    let mut work = img.clone();
    color_forward(&mut work, color);
    encode_workspace(
        img,
        &work,
        color,
        None,
        suggest_ext,
        tuning,
        V10Header::default(),
    )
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
    v10: V10Header,
) -> Result<Vec<u8>, String> {
    let crc = crc32_image(img);
    let emitted_version = header_version(tuning, &v10);
    if !v10.is_zero() && emitted_version < 10 {
        return Err("v10 features require a version-10 container".into());
    }
    if v10.needs_v11() && emitted_version < 11 {
        return Err("v11 features require a version-11 container".into());
    }
    let mut eff_tuning = tuning;
    eff_tuning.format_version = emitted_version;
    // Channel-planar raw layout and the aligned transform are version 9
    // features; a legacy container must stay on the version 8 layout. The v10
    // interleaved variant bit selects raster order even for raw streams.
    let channel_planar = work.bits == 8
        && color == ColorMode::None
        && (9..12).contains(&emitted_version)
        && v10.variant & 1 == 0;

    let lifted_rgb = work.bits == 8 && color == ColorMode::Diff && work.channels >= 3;
    let (planar, split_len, payload) = if work.bits == 8 {
        (
            false,
            0u32,
            encode_payload(work, eff_tuning, channel_planar, lifted_rgb, &v10)?,
        )
    } else {
        // Static 16-bit layout: code the high-byte and low-byte planes as two
        // ordinary 8-bit images. No adaptive cross-plane modelling.
        let hi = byte_plane(work, 8);
        let lo = byte_plane(work, 0);
        let hi_payload = encode_payload(&hi, eff_tuning, false, false, &V10Header::default())?;
        let lo_payload = encode_payload(&lo, eff_tuning, false, false, &V10Header::default())?;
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
        tuning: eff_tuning,
        planar,
        channel_planar,
        align,
        split_len,
        v10,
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

fn model_config(v10: &V10Header, channel_planar: bool, lifted_rgb: bool) -> ModelConfig {
    ModelConfig {
        features: v10.features,
        spatial: v10.spatial,
        period_y: v10.period_y,
        period_x: v10.period_x,
        variant: v10.variant,
        channel_planar,
        period_y2: v10.period_y2,
        period_x2: v10.period_x2,
        shift_y: v10.shift_y,
        shift_x: v10.shift_x,
        mismatch_mode: v10.mismatch_mode,
        dc_mode: v10.dc_mode,
        ref_mode: v10.ref_mode,
        lifted_rgb,
    }
}

fn encode_payload(
    img: &ImageData,
    tuning: Tuning,
    channel_planar: bool,
    lifted_rgb: bool,
    v10: &V10Header,
) -> Result<Vec<u8>, String> {
    if img.bits != 8 || img.samples.len() != img.expected_samples() {
        return Err("internal error: expected an 8-bit plane".into());
    }
    let config = model_config(v10, channel_planar, lifted_rgb);
    if tuning.format_version >= 14 {
        encode_stream::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>(img, tuning, config)
    } else if tuning.format_version >= 11 {
        encode_stream::<N_MODELS_V11, N_PRED_EXPERTS_V11, N_INPUTS_V11>(img, tuning, config)
    } else if tuning.format_version >= 10 {
        encode_stream::<N_MODELS_V10, N_PRED_EXPERTS_V10, N_INPUTS_V10>(img, tuning, config)
    } else {
        encode_stream::<N_MODELS, N_PRED_EXPERTS, N_INPUTS>(img, tuning, config)
    }
}

fn encode_stream<const NM: usize, const NP: usize, const NI: usize>(
    img: &ImageData,
    tuning: Tuning,
    config: ModelConfig,
) -> Result<Vec<u8>, String> {
    let mut model = Model::<NM, NP, NI>::new_with(img.samples.len(), tuning, config);
    model.configure_layout(
        img.width as usize,
        img.channels as usize,
        config.channel_planar,
    );
    let (w, h, ch) = (
        img.width as usize,
        img.height as usize,
        img.channels as usize,
    );
    let coded_sample_count = w.saturating_mul(h).saturating_mul(ch);
    let capacity = (coded_sample_count / 2 + 16).max(64);
    let mut enc = Encoder::with_capacity(capacity);
    let mut idx = 0usize;
    if config.channel_planar {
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
            false,
            &V10Header::default(),
        )?;
        let lo = decode_payload(
            header.width,
            header.height,
            header.channels,
            header.tuning,
            &payload[split..],
            false,
            false,
            &V10Header::default(),
        )?;
        hi.into_iter().zip(lo).map(|(a, b)| (a << 8) | b).collect()
    } else {
        if header.bits != 8 {
            return Err("16-bit container must use the planar layout".into());
        }
        let lifted_rgb = header.bits == 8
            && header.color == ColorMode::Diff
            && header.channels >= 3
            && !header.channel_planar;
        decode_payload(
            header.width,
            header.height,
            header.channels,
            header.tuning,
            payload,
            header.channel_planar,
            lifted_rgb,
            &header.v10,
        )?
    };
    let mut img = ImageData {
        width: header.width,
        height: header.height,
        channels: header.channels,
        bits: header.bits,
        samples,
    };
    if header.v10.has(0) {
        if header.bits != 8 || header.planar {
            return Err("spatial feature requires an 8-bit non-planar stream".into());
        }
        match header.v10.spatial {
            1 => spatial_inverse_sub(&mut img),
            2 => spatial_inverse_up(&mut img),
            v => return Err(format!("invalid spatial mode {v}")),
        }
    }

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
    lifted_rgb: bool,
    v10: &V10Header,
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
    let config = model_config(v10, channel_planar, lifted_rgb);
    if tuning.format_version >= 14 {
        decode_stream::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>(
            &mut img, payload, tuning, config,
        )?;
    } else if tuning.format_version >= 11 {
        decode_stream::<N_MODELS_V11, N_PRED_EXPERTS_V11, N_INPUTS_V11>(
            &mut img, payload, tuning, config,
        )?;
    } else if tuning.format_version >= 10 {
        decode_stream::<N_MODELS_V10, N_PRED_EXPERTS_V10, N_INPUTS_V10>(
            &mut img, payload, tuning, config,
        )?;
    } else {
        decode_stream::<N_MODELS, N_PRED_EXPERTS, N_INPUTS>(&mut img, payload, tuning, config)?;
    }
    Ok(img.samples)
}

fn decode_stream<const NM: usize, const NP: usize, const NI: usize>(
    img: &mut ImageData,
    payload: &[u8],
    tuning: Tuning,
    config: ModelConfig,
) -> Result<(), String> {
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    let mut model = Model::<NM, NP, NI>::new_with(img.samples.len(), tuning, config);
    model.configure_layout(
        img.width as usize,
        img.channels as usize,
        config.channel_planar,
    );
    let mut dec = Decoder::new(payload);
    let mut idx;
    if config.channel_planar {
        for c in 0..ch {
            idx = c;
            for y in 0..h {
                for x in 0..w {
                    model.start_byte(img, x, y, c, 0);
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
                    model.start_byte(img, x, y, c, 0);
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
    Ok(())
}

/// Read just the container header (for `paqi info`).
pub fn read_header(data: &[u8]) -> Result<Header, String> {
    parse_header(data).map(|(h, _)| h)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{spatial_forward_sub, spatial_forward_up};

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
    fn v12_fixed_header_and_roundtrip() {
        for &(channels, bits) in &[(1u8, 8u8), (2, 8), (3, 8), (4, 8), (3, 16)] {
            let modulus = if bits == 8 { 256u32 } else { 65536 };
            let mut samples = Vec::new();
            for y in 0..24u32 {
                for x in 0..31u32 {
                    for c in 0..channels as u32 {
                        let v = (x * 7 + y * 13 + c * 53) % modulus;
                        samples.push(v as u16);
                    }
                }
            }
            let img = ImageData {
                width: 31,
                height: 24,
                channels,
                bits,
                samples,
            };
            let coded =
                encode_with(&img, EncodeOptions::default(), "png", Tuning::default()).unwrap();
            assert_eq!(coded[5], 18, "ch={channels} bits={bits}");
            let hdr = read_header(&coded).unwrap();
            assert!(hdr.v10.is_zero());
            assert!(!hdr.channel_planar);
            let expected = if bits == 8 && channels >= 3 {
                ColorMode::Diff
            } else {
                ColorMode::None
            };
            assert_eq!(hdr.color, expected);
            assert_eq!(hdr.tuning.format_version, 18);
            let (back, _) = decode(&coded).unwrap();
            assert_eq!(back, img);
        }
        // Version 13 carries no feature flags and no layout choices.
        let img = periodic_row_image(24, 20, 3, false);
        let coded = encode(&img, EncodeOptions::default(), "png").unwrap();
        let mut flagged = coded.clone();
        flagged[30] = 1;
        assert!(parse_header(&flagged).is_err());
        let mut planar = coded.clone();
        planar[6] |= 0x40;
        assert!(parse_header(&planar).is_err());
        let mut wrong_colour = coded.clone();
        wrong_colour[6] = (wrong_colour[6] & !0x3f) | ColorMode::YCoCg.to_u8();
        assert!(parse_header(&wrong_colour).is_err());
    }

    fn periodic_row_image(w: u32, h: u32, q: u32, interleave_friendly: bool) -> ImageData {
        let ch = 3usize;
        let mut samples = vec![0u16; w as usize * h as usize * ch];
        let mut base = vec![0u32; w as usize * ch];
        let mut seed = 0x1234_5678u32;
        for b in base.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = (seed >> 24) & 0xff;
        }
        for y in 0..h as usize {
            let dc = (y * 37 + 11) as u32;
            for x in 0..w as usize {
                for c in 0..ch {
                    let phase = (y as u32 + (q / 2) * c as u32) % q;
                    let v = if interleave_friendly {
                        // Shared residual per pixel across channels.
                        base[x * ch] + phase * 3 + dc
                    } else {
                        base[x * ch + c] + phase * 17 + dc
                    };
                    samples[(y * w as usize + x) * ch + c] = (v & 0xff) as u16;
                }
            }
        }
        ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        }
    }

    #[test]
    fn spatial_sub_and_up_roundtrip() {
        for w in 1..=13u32 {
            for h in 1..=13u32 {
                let mut samples = Vec::new();
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..3u32 {
                            samples.push(((x * 31 + y * 17 + c * 97) & 0xff) as u16);
                        }
                    }
                }
                let img = ImageData {
                    width: w,
                    height: h,
                    channels: 3,
                    bits: 8,
                    samples,
                };
                let mut sub = img.clone();
                spatial_forward_sub(&mut sub);
                spatial_inverse_sub(&mut sub);
                assert_eq!(sub, img, "sub {w}x{h}");
                let mut up = img.clone();
                spatial_forward_up(&mut up);
                spatial_inverse_up(&mut up);
                assert_eq!(up, img, "up {w}x{h}");
            }
        }
    }

    #[test]
    fn v10_header_rejects_truncation_and_unknown_fields() {
        let img = periodic_row_image(64, 64, 4, false);
        let mut work = img.clone();
        spatial_forward_sub(&mut work);
        let v11 = V10Header {
            features: 1 | 2,
            spatial: 1,
            period_y: 4,
            ref_mode: 1,
            dc_mode: 1,
            ..V10Header::default()
        };
        let coded = encode_workspace(
            &img,
            &work,
            ColorMode::None,
            None,
            "png",
            Tuning::default(),
            v11,
        )
        .unwrap();
        assert_eq!(coded[5], 11, "the periodic fixture should arm v11");
        for cut in [30usize, 35, 45] {
            let err = parse_header(&coded[..cut]).unwrap_err();
            assert!(!err.is_empty());
        }
        // Unknown feature bit 8.
        let mut high = coded.clone();
        high[33] |= 0x01;
        assert!(parse_header(&high).is_err());
        // Feature bit 4 without the required 8-bit source constraints is still
        // accepted structurally; a feature bit outside the mask is not.
        let mut unknown = coded.clone();
        unknown[34] = 0x80; // reference mixer without periodic bit
        assert!(parse_header(&unknown).is_err());
        // Nonzero reserved byte.
        let mut reserved = coded.clone();
        reserved[38] = 1;
        assert!(parse_header(&reserved).is_err());
        // Variant reserved bits.
        let mut variant = coded.clone();
        variant[37] |= 0x04;
        assert!(parse_header(&variant).is_err());
        // Invalid spatial mode.
        let mut spatial = coded.clone();
        spatial[34] = 5;
        assert!(parse_header(&spatial).is_err());
        // Spatial feature with zero period.
        let mut period = coded.clone();
        period[35] = 0;
        period[36] = 0;
        assert!(parse_header(&period).is_err());
    }

    #[test]
    fn spatial_v10_interleaved_and_planar_headers_match_coded_order() {
        let img = periodic_row_image(64, 64, 4, true);
        let mut work = img.clone();
        spatial_forward_sub(&mut work);
        for (variant, interleaved) in [(2u8, false), (3u8, true)] {
            let v10 = V10Header {
                features: 1,
                spatial: 1,
                period_y: 4,
                period_x: 0,
                variant,
                ..V10Header::default()
            };
            let coded = encode_workspace(
                &img,
                &work,
                ColorMode::None,
                None,
                "png",
                Tuning::default(),
                v10,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.v10.variant & 1 != 0, interleaved);
            assert_eq!(hdr.channel_planar, !interleaved);
            let (back, _) = decode(&coded).unwrap();
            assert_eq!(back, img);
        }
    }

    #[test]
    fn v11_row_reference_roundtrips_at_borders() {
        // Rows repeat every 3 with a per-row DC offset; the Sub residual rows
        // are exact, so the row-Q reference is testable at y=2/3 and x=0/1.
        for (w, h) in [(5u32, 7u32), (9, 10), (12, 8)] {
            let img = periodic_row_image(w, h, 3, false);
            let mut work = img.clone();
            spatial_forward_sub(&mut work);
            for interleaved in [false, true] {
                let v11 = V10Header {
                    features: 1 | 2,
                    spatial: 1,
                    period_y: 3,
                    variant: interleaved as u8,
                    ref_mode: 1,
                    dc_mode: 1,
                    ..V10Header::default()
                };
                let coded = encode_workspace(
                    &img,
                    &work,
                    ColorMode::None,
                    None,
                    "png",
                    Tuning::default(),
                    v11,
                )
                .unwrap();
                let hdr = read_header(&coded).unwrap();
                assert_eq!(coded[5], 11, "{w}x{h}");
                assert_eq!(hdr.v10.ref_mode, 1);
                assert_eq!(hdr.v10.dc_mode, 1);
                let (back, _) = decode(&coded).unwrap();
                assert_eq!(back, img, "{w}x{h} interleaved={interleaved}");
            }
        }
    }

    #[test]
    fn v11_column_reference_roundtrips_at_borders() {
        // Transpose of the row fixture: columns repeat every 3 after Up.
        for (w, h) in [(7u32, 5u32), (10, 9), (8, 12)] {
            let img = periodic_row_image(h, w, 3, false);
            let mut work = img.clone();
            spatial_forward_up(&mut work);
            for interleaved in [false, true] {
                let v11 = V10Header {
                    features: 1 | 2,
                    spatial: 2,
                    period_x: 3,
                    variant: interleaved as u8,
                    ref_mode: 2,
                    dc_mode: 1,
                    ..V10Header::default()
                };
                let coded = encode_workspace(
                    &img,
                    &work,
                    ColorMode::None,
                    None,
                    "png",
                    Tuning::default(),
                    v11,
                )
                .unwrap();
                assert_eq!(coded[5], 11);
                let (back, _) = decode(&coded).unwrap();
                assert_eq!(back, img, "{w}x{h} interleaved={interleaved}");
            }
        }
    }

    #[test]
    fn v11_near_reference_roundtrips() {
        // Near rows (jitter cells) arm feature bit 8 with dc_mode=2 and the
        // eight-sample modular mode. Every byte must still roundtrip.
        let (w, h, q) = (24u32, 20u32, 4u32);
        let mut samples = Vec::new();
        for y in 0..h {
            for x in 0..w {
                for c in 0..3u32 {
                    let base = ((y % q) * 29 + x * 7 + c * 53 + (y / q) * 5) & 0xff;
                    let jitter = if x == 3 + (y % 3) { 1 } else { 0 };
                    samples.push(((base + jitter) & 0xff) as u16);
                }
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        };
        let mut work = img.clone();
        spatial_forward_sub(&mut work);
        let v11 = V10Header {
            features: 1 | 2 | 64 | (1 << 8),
            spatial: 1,
            period_y: q as u8,
            ref_mode: 1,
            dc_mode: 2,
            mismatch_mode: 1,
            ..V10Header::default()
        };
        let coded = encode_workspace(
            &img,
            &work,
            ColorMode::None,
            None,
            "png",
            Tuning::default(),
            v11,
        )
        .unwrap();
        let hdr = read_header(&coded).unwrap();
        assert_eq!(coded[5], 11);
        assert!(hdr.v10.has(8));
        assert_eq!(hdr.v10.dc_mode, 2);
        let (back, _) = decode(&coded).unwrap();
        assert_eq!(back, img);
    }

    #[test]
    fn shifted_row_reference_roundtrips() {
        // Row y keeps the base row rotated by 3*y pixels: Sub residual rows
        // rotate by three pixels per row.
        let (w, h) = (17u32, 14u32);
        let mut seed = 0x0bad_f00du32;
        let mut base = vec![0u16; w as usize];
        for v in base.iter_mut() {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((seed >> 24) & 0xff) as u16;
        }
        let mut samples = Vec::new();
        for y in 0..h as usize {
            for x in 0..w as usize {
                for c in 0..3usize {
                    let v = base[(x + 3 * y + c) % w as usize] as u16;
                    samples.push((v + (y * 7 + c * 11) as u16) & 0xff);
                }
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        };
        let mut work = img.clone();
        spatial_forward_sub(&mut work);
        let shift = -3i8;
        let v11 = V10Header {
            features: 1 | 64 | (1 << 8) | (1 << 10),
            spatial: 1,
            period_y: 1,
            shift_y: shift,
            ref_mode: 1,
            dc_mode: 2,
            mismatch_mode: 1,
            ..V10Header::default()
        };
        let coded = encode_workspace(
            &img,
            &work,
            ColorMode::None,
            None,
            "png",
            Tuning::default(),
            v11,
        )
        .unwrap();
        let hdr = read_header(&coded).unwrap();
        assert_eq!(coded[5], 11);
        assert_eq!(hdr.v10.shift_y, -3);
        let (back, _) = decode(&coded).unwrap();
        assert_eq!(back, img);
    }

    #[test]
    fn v11_header_rejects_invalid_reference_fields() {
        let img = periodic_row_image(32, 32, 3, false);
        let mut work = img.clone();
        spatial_forward_sub(&mut work);
        let good = V10Header {
            features: 1 | 2,
            spatial: 1,
            period_y: 3,
            ref_mode: 1,
            dc_mode: 1,
            ..V10Header::default()
        };
        let coded = encode_workspace(
            &img,
            &work,
            ColorMode::None,
            None,
            "png",
            Tuning::default(),
            good,
        )
        .unwrap();
        assert_eq!(coded[5], 11);
        let cases: [(usize, u8); 7] = [
            (40, 9),    // shift_y out of range
            (35, 65),   // period_y out of range
            (43, 4),    // dc_mode out of range
            (42, 3),    // mismatch_mode out of range
            (44, 0x40), // ref_mode reserved bit
            (38, 7),    // second period without the feature bit
            (45, 1),    // reserved byte
        ];
        for (off, val) in cases {
            let mut bad = coded.clone();
            bad[off] = val;
            let err = parse_header(&bad).unwrap_err();
            assert!(!err.is_empty(), "offset {off} value {val}");
        }
        // A reference mode without a period is rejected.
        let mut noq = coded.clone();
        noq[35] = 0;
        assert!(parse_header(&noq).is_err());
        // DC mode without any reference is rejected.
        let mut nodc = coded.clone();
        nodc[44] = 0;
        assert!(parse_header(&nodc).is_err());
    }
    fn fixture_rgb(w: u32, h: u32) -> ImageData {
        let mut samples = Vec::with_capacity((w * h * 3) as usize);
        let mut seed = 0x51f1_2026u32;
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = ((seed >> 24) & 7) as u32;
                let r = (x * 9 + y * 3 + n) & 0xff;
                let g = (x * 4 + y * 7 + (n >> 1)) & 0xff;
                let b = ((x ^ y) * 5 + n) & 0xff;
                samples.push(r as u16);
                samples.push(g as u16);
                samples.push(b as u16);
            }
        }
        ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        }
    }

    #[test]
    fn rgba_alpha_raw_b_context_roundtrips() {
        let (w, h) = (29usize, 21usize);
        let mut samples = Vec::with_capacity(w * h * 4);
        let mut seed = 0x51A7_9E31u32;
        for y in 0..h {
            for x in 0..w {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let (xu, yu) = (x as u32, y as u32);
                let r = ((xu * 11 + yu * 5 + (seed >> 24)) & 0xff) as u16;
                let g = ((xu * 3 + yu * 9 + 40) & 0xff) as u16;
                let b = ((xu * 7 + yu * 13 + (seed >> 16)) & 0xff) as u16;
                let a = ((xu * 5 + yu * 3 + 128) & 0xff) as u16;
                samples.extend_from_slice(&[r, g, b, a]);
            }
        }
        let img = ImageData {
            width: w as u32,
            height: h as u32,
            channels: 4,
            bits: 8,
            samples,
        };
        let coded = encode(&img, EncodeOptions::default(), "png").unwrap();
        let hdr = read_header(&coded).unwrap();
        assert_eq!(hdr.color, ColorMode::Diff);
        assert_eq!(hdr.channels, 4);
        let (back, _) = decode(&coded).unwrap();
        assert_eq!(back, img);
    }

    #[test]
    fn legacy_v8_to_v17_fixtures_decode_and_reencode_unchanged() {
        let rgb = fixture_rgb(24, 20);
        for (v, bytes) in [
            (8u8, &include_bytes!("../tests/data/fixtures/v8.paq")[..]),
            (9, &include_bytes!("../tests/data/fixtures/v9.paq")[..]),
            (12, &include_bytes!("../tests/data/fixtures/v12.paq")[..]),
            (13, &include_bytes!("../tests/data/fixtures/v13.paq")[..]),
            (15, &include_bytes!("../tests/data/fixtures/v15.paq")[..]),
            (16, &include_bytes!("../tests/data/fixtures/v16.paq")[..]),
            (17, &include_bytes!("../tests/data/fixtures/v17.paq")[..]),
        ] {
            let (back, _) = decode(bytes).unwrap();
            assert_eq!(back, rgb, "v{v} decode");
            let mut tuning = if v >= 15 {
                Tuning::level(2)
            } else {
                Tuning::default()
            };
            tuning.format_version = v;
            let coded = encode_with(&rgb, EncodeOptions::default(), "png", tuning).unwrap();
            assert_eq!(coded, bytes, "v{v} re-encode");
        }
        let p = periodic_row_image(24, 20, 4, false);
        let mut work = p.clone();
        spatial_forward_sub(&mut work);
        let v10 = V10Header {
            features: 1,
            spatial: 1,
            period_y: 4,
            variant: 1,
            ..V10Header::default()
        };
        let f10 = &include_bytes!("../tests/data/fixtures/v10.paq")[..];
        assert_eq!(decode(f10).unwrap().0, p);
        let coded10 = encode_workspace(
            &p,
            &work,
            ColorMode::None,
            None,
            "png",
            Tuning {
                format_version: 10,
                ..Tuning::default()
            },
            v10,
        )
        .unwrap();
        assert_eq!(coded10, f10, "v10 re-encode");
        let v11 = V10Header {
            features: 1 | 2,
            spatial: 1,
            period_y: 4,
            ref_mode: 1,
            dc_mode: 1,
            ..V10Header::default()
        };
        let f11 = &include_bytes!("../tests/data/fixtures/v11.paq")[..];
        assert_eq!(decode(f11).unwrap().0, p);
        let coded11 = encode_workspace(
            &p,
            &work,
            ColorMode::None,
            None,
            "png",
            Tuning {
                format_version: 11,
                ..Tuning::default()
            },
            v11,
        )
        .unwrap();
        assert_eq!(coded11, f11, "v11 re-encode");
        // Frozen v16 stream must keep decoding on the legacy semantics.
        let f16 = &include_bytes!("../tests/data/fixtures/v16.paq")[..];
        let (back16, h16) = decode(f16).unwrap();
        assert_eq!(back16, rgb, "v16 decode");
        assert_eq!(h16.tuning.format_version, 16);
        let coded16 = encode_with(&rgb, EncodeOptions::default(), "png", {
            let mut t = Tuning::level(2);
            t.format_version = 16;
            t
        })
        .unwrap();
        assert_eq!(coded16, f16, "v16 re-encode");
        // Frozen v17 stream must keep decoding on the v17 semantics.
        let f17 = &include_bytes!("../tests/data/fixtures/v17.paq")[..];
        let (back17, h17) = decode(f17).unwrap();
        assert_eq!(back17, rgb, "v17 decode");
        assert_eq!(h17.tuning.format_version, 17);
        let mut t17 = Tuning::level(2);
        t17.format_version = 17;
        let coded17 = encode_with(&rgb, EncodeOptions::default(), "png", t17).unwrap();
        assert_eq!(coded17, f17, "v17 re-encode");
        // Frozen v15 stream must keep decoding on the legacy semantics.
        let f15 = &include_bytes!("../tests/data/fixtures/v15.paq")[..];
        let (back15, h15) = decode(f15).unwrap();
        assert_eq!(back15, rgb, "v15 decode");
        assert_eq!(h15.tuning.format_version, 15);
        let mut t15 = Tuning::level(2);
        t15.format_version = 15;
        let coded15 = encode_with(&rgb, EncodeOptions::default(), "png", t15).unwrap();
        assert_eq!(coded15, f15, "v15 re-encode");
        // Frozen v17 stream must keep decoding on the v17 semantics.
        let f17 = &include_bytes!("../tests/data/fixtures/v17.paq")[..];
        let (back17, h17) = decode(f17).unwrap();
        assert_eq!(back17, rgb, "v17 decode");
        assert_eq!(h17.tuning.format_version, 17);
        let mut t17 = Tuning::level(2);
        t17.format_version = 17;
        let coded17 = encode_with(&rgb, EncodeOptions::default(), "png", t17).unwrap();
        assert_eq!(coded17, f17, "v17 re-encode");
        // Frozen v16 stream must keep decoding on the v16 semantics.
        let f16 = &include_bytes!("../tests/data/fixtures/v16.paq")[..];
        let (back16, h16) = decode(f16).unwrap();
        assert_eq!(back16, rgb, "v16 decode");
        assert_eq!(h16.tuning.format_version, 16);
        let mut t16 = Tuning::level(2);
        t16.format_version = 16;
        let coded16 = encode_with(&rgb, EncodeOptions::default(), "png", t16).unwrap();
        assert_eq!(coded16, f16, "v16 re-encode");
    }

    #[test]
    fn frozen_v15_fixture_decodes_and_reencodes_unchanged() {
        let rgb = fixture_rgb(24, 20);
        let f15 = &include_bytes!("../tests/data/fixtures/v15.paq")[..];
        assert_eq!(decode(f15).unwrap().0, rgb, "v15 decode");
        let mut t15 = Tuning::level(2);
        t15.format_version = 15;
        let coded = encode_with(&rgb, EncodeOptions::default(), "png", t15).unwrap();
        assert_eq!(coded, f15, "v15 re-encode");
    }

}
