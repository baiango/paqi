//! The 2D context mixing model.
//!
//! Per sample byte the model builds a set of context hashes from the 2D
//! neighbourhood of the pixel (left, up, diagonals, gradients), from the
//! already decoded channels at the same pixel, and from the flat-top5
//! predictor/residual state. Each context feeds an adaptive probability
//! counter; the stretched probabilities are combined by a logistic mixer
//! whose weights are selected by channel, bit position, local activity and
//! tile state, then refined by eight-lane output mixers.

use crate::compact::Compact16;
use crate::counter::CounterTable;
use crate::image::ImageData;
use crate::mixer::Mixer;
use crate::tables::grad8;

pub const N_MODELS_V11: usize = 26;

/// Per-gate adaptive learning-rate schedule for the revision-6 flat-top5
/// mixer. Newly allocated fine gates learn quickly, then settle to the base
/// 2^-12 rate.
#[inline]
fn flat_top5_lr_m1_v24(uses: u16) -> u32 {
    if uses <= 2048 { 10 } else { 11 }
}

#[inline]
fn flat_top5_lr_m3_v24(uses: u16) -> u32 {
    if uses <= 1024 { 10 } else if uses <= 4096 { 11 } else { 12 }
}

#[inline]
fn flat_top5_lr_shift(uses: u16) -> u32 {
    if uses <= 2048 {
        10
    } else if uses <= 8192 {
        11
    } else {
        12
    }
}

#[inline]
fn lr_profile(uses: u16, t1: u16, t2: u16) -> u32 {
    if uses <= t1 {
        10
    } else if uses <= t2 {
        11
    } else {
        12
    }
}

/// Predictor-byte experts fed to the mixer alongside the context models.
///
/// Each expert proposes the byte that a simple spatial predictor expects. Its
/// own adaptive table learns how reliable the proposed bit is, conditioned on
/// the bit position and the proposed byte itself. Unlike a residual coder, the
/// pixel stream remains raw; the experts only steer the mixer.
pub const N_PRED_EXPERTS_V14: usize = 34;
const PRED_CONF_LIMIT: u32 = 63;
/// R47: packed expert update descriptor flags.
const DESC_CONF: u16 = 1 << 12;
const DESC_INVERT: u16 = 1 << 13;
const DESC_SKIP: u16 = 1 << 14;
pub const N_INPUTS_V14: usize = N_MODELS_V11 + 2 + N_PRED_EXPERTS_V14 + 1;

#[inline]
const fn mix2(a: u32, b: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_F491);
    h ^ (h >> 13)
}

/// Precomputed flat-top5 byte salts for aux == 0 and channels 0..2
/// (`mix2((c + 1) * 0x9E37_79B1, 0x5EED_1234)`). Exact fallback remains for
/// other aux/channel combinations.
const FLAT_BYTE_SALTS: [u32; 3] = [0x9B07_4E84, 0xA8A9_C259, 0x1001_4C61];

/// Exact precomputed `mix2(hi4, lo4)` for the two inner 4-bit pairs of the
/// slot-8 2x2 quantised context hash (`(hi4 << 4) | lo4`, each nibble 0..15).
const fn q4_pair_mix_lut() -> [u32; 256] {
    let mut out = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        out[i] = mix2((i >> 4) as u32, (i & 15) as u32);
        i += 1;
    }
    out
}

const Q4_PAIR_MIX: [u32; 256] = q4_pair_mix_lut();

struct Frame<'a> {
    img: &'a ImageData,
    w: isize,
    h: isize,
    ch: usize,
    shift: u32,
}

/// The 8-bit neighbourhood of one sample, read once per coded byte.
#[derive(Debug, PartialEq, Eq)]
struct Neighbours {
    l: u32,
    ll: u32,
    lll: u32,
    llll: u32,
    u: u32,
    uu: u32,
    uuu: u32,
    ul: u32,
    ur: u32,
    lul: u32,
    uul: u32,
    nne: u32,
    uur: u32,
}

impl<'a> Frame<'a> {
    #[inline]
    fn new(img: &'a ImageData) -> Self {
        Self {
            img,
            w: img.width as isize,
            h: img.height as isize,
            ch: img.channels as usize,
            shift: if img.bits >= 8 {
                (img.bits - 8) as u32
            } else {
                0
            },
        }
    }

    /// Scaled (8 bit) sample value, 0 outside the image.
    #[inline]
    fn get(&self, x: isize, y: isize, c: usize) -> u32 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return 0;
        }
        let i = ((y as usize * self.w as usize) + x as usize) * self.ch + c;
        (self.img.samples[i] >> self.shift) as u32
    }

    /// Scaled sample read for a caller that has already checked the pixel is
    /// inside the interior fast window.
    #[inline(always)]
    fn get_window(&self, x: isize, y: isize, c: usize, interior: bool) -> u32 {
        if interior {
            let idx = (y as usize * self.w as usize + x as usize) * self.ch + c;
            // SAFETY: interior callers satisfy x >= 4, y >= 4, x + 2 < w.
            unsafe { (*self.img.samples.get_unchecked(idx) & 0xff) as u32 }
        } else {
            self.get(x, y, c)
        }
    }

    /// Reconstructed source-domain sample of a decoded pixel, using direct
    /// interior reads when the fast window is active.
    #[inline(always)]
    fn raw_pixel_at(&self, x: isize, y: isize, interior: bool) -> [u32; 4] {
        let ch = self.ch;
        if ch >= 3 {
            if interior {
                let base = (y as usize * self.w as usize + x as usize) * ch;
                let ptr = self.img.samples.as_ptr();
                // SAFETY: interior callers keep all four neighbour pixels in
                // bounds (x >= 4, y >= 4, x + 2 < w) and 8-bit samples.
                let s0 = (unsafe { *ptr.add(base) } & 0xff) as u32;
                let s1 = (unsafe { *ptr.add(base + 1) } & 0xff) as u32;
                let s2 = (unsafe { *ptr.add(base + 2) } & 0xff) as u32;
                let a = if ch >= 4 {
                    (unsafe { *ptr.add(base + 3) } & 0xff) as u32
                } else {
                    0
                };
                [
                    s0.wrapping_add(s1) & 0xff,
                    s1,
                    s2.wrapping_add(s1) & 0xff,
                    a,
                ]
            } else {
                let s0 = self.get(x, y, 0);
                let s1 = self.get(x, y, 1);
                let s2 = self.get(x, y, 2);
                let a = if ch >= 4 { self.get(x, y, 3) } else { 0 };
                [
                    s0.wrapping_add(s1) & 0xff,
                    s1 & 0xff,
                    s2.wrapping_add(s1) & 0xff,
                    a & 0xff,
                ]
            }
        } else if ch == 2 {
            [
                self.get(x, y, 0) & 0xff,
                self.get(x, y, 1) & 0xff,
                0,
                0,
            ]
        } else if ch == 1 {
            [self.get(x, y, 0) & 0xff, 0, 0, 0]
        } else {
            [0; 4]
        }
    }

    /// Neighbourhood of an interior sample: every read is inside the image, so
    /// the four rows are sliced once and indexed directly. The compiler can
    /// then drop the per-read bounds branches of [`Frame::get`].
    #[inline(always)]
    fn neighbours_interior(&self, x: usize, y: usize, c: usize) -> Neighbours {
        let stride = self.w as usize * self.ch;
        let ch = self.ch;
        let i = y * stride + x * ch + c;
        let p = self.img.samples.as_ptr();
        // SAFETY: interior callers guarantee x >= 4, y >= 4, x + 2 < width,
        // and 8-bit samples, so every offset below stays inside the image.
        unsafe {
            Neighbours {
                l: *p.add(i - ch) as u32,
                ll: *p.add(i - 2 * ch) as u32,
                lll: *p.add(i - 3 * ch) as u32,
                llll: *p.add(i - 4 * ch) as u32,
                u: *p.add(i - stride) as u32,
                uu: *p.add(i - 2 * stride) as u32,
                uuu: *p.add(i - 3 * stride) as u32,
                ul: *p.add(i - stride - ch) as u32,
                ur: *p.add(i - stride + ch) as u32,
                lul: *p.add(i - stride - 2 * ch) as u32,
                uul: *p.add(i - 2 * stride - ch) as u32,
                nne: *p.add(i - 2 * stride + ch) as u32,
                uur: *p.add(i - 2 * stride + 2 * ch) as u32,
            }
        }
    }

    /// Generic reader with zero outside the image (borders, 16-bit aux).
    #[inline]
    fn neighbours_generic(&self, x: isize, y: isize, c: usize) -> Neighbours {
        Neighbours {
            l: self.get(x - 1, y, c),
            ll: self.get(x - 2, y, c),
            lll: self.get(x - 3, y, c),
            llll: self.get(x - 4, y, c),
            u: self.get(x, y - 1, c),
            uu: self.get(x, y - 2, c),
            uuu: self.get(x, y - 3, c),
            ul: self.get(x - 1, y - 1, c),
            ur: self.get(x + 1, y - 1, c),
            lul: self.get(x - 2, y - 1, c),
            uul: self.get(x - 1, y - 2, c),
            nne: self.get(x + 1, y - 2, c),
            uur: self.get(x + 2, y - 2, c),
        }
    }
}

#[inline]
pub(crate) fn med_predict(l: u32, u: u32, ul: u32) -> u32 {
    if ul >= l.max(u) {
        l.min(u)
    } else if ul <= l.min(u) {
        l.max(u)
    } else {
        (l + u).saturating_sub(ul)
    }
}

#[inline]
fn flat_b(v: i32) -> i32 {
    v & 255
}

#[inline(always)]
const fn flat_s(v: i32) -> i32 {
    (v.wrapping_add(128) & 255) - 128
}

const fn flat_res_mag_lut() -> [u8; 256] {
    let mut out = [0u8; 256];
    let mut a = 0usize;
    while a < 256 {
        out[a] = match a {
            0..=7 => a as u8,
            8..=15 => (8 + ((a - 8) >> 1)) as u8,
            16..=31 => 12,
            32..=63 => 13,
            64..=127 => 14,
            _ => 15,
        };
        a += 1;
    }
    out
}

const FLAT_RES_MAG: [u8; 256] = flat_res_mag_lut();

const fn flat_res_bin_lut(chroma: bool) -> [u8; 512] {
    let mut out = [0u8; 512];
    let mut i = 0usize;
    while i < 512 {
        let delta = if i <= 510 { i as i32 - 255 } else { 255 };
        let d = if chroma {
            -flat_s(-delta)
        } else {
            delta
        };
        out[i] = FLAT_RES_MAG[d.unsigned_abs() as usize] | (((d < 0) as u8) << 4);
        i += 1;
    }
    out
}

static FLAT_RES_BIN_CHROMA: [u8; 512] = flat_res_bin_lut(true);
static FLAT_RES_BIN_GREEN: [u8; 512] = flat_res_bin_lut(false);

const TILE14_MAXF: usize = 36;
const TILE14_STRIDE: usize = 32;
const TILE14_CLAMP: i32 = 8192;
const TILE14_F0_V15: [u8; 18] = [
    0, 1, 2, 3, 4, 8, 9, 13, 14, 15, 16, 18, 19, 20, 17, 21, 22, 23,
];
const TILE14_F1_V15: [u8; 21] = [
    0, 1, 2, 3, 4, 8, 9, 13, 14, 15, 5, 6, 7, 26, 27, 28, 29, 17, 21, 22, 23,
];
const TILE14_F2: [u8; 26] = [
    0, 1, 2, 3, 4, 8, 9, 13, 14, 15, 5, 6, 7, 10, 11, 12,
    16, 18, 19, 20, 26, 27, 28, 29, 30, 31,
];
const TILE14_DEFAULT: [i32; 8] = [88, -48, 44, -4, 0, -40, 0, -18];
const TILE14_GA_LEN: usize = 684;
const TILE14_B_LEN: usize = 36;
const TILE14_CHOL_LEN: usize = 630;
const TILE14_GA_OFF: [usize; 35] = [
    0, 36, 72, 108, 140, 172, 204, 236, 264, 292, 320, 348, 372, 396, 420, 444,
    464, 484, 504, 524, 540, 556, 572, 588, 600, 612, 624, 636, 644, 652, 660,
    668, 672, 676, 680,
];
const TILE14_CHOL_OFF: [usize; 35] = [
    0, 1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 66, 78, 91, 105, 120, 136, 153,
    171, 190, 210, 231, 253, 276, 300, 325, 351, 378, 406, 435, 465, 496, 528,
    561, 595,
];

/// Vector integer dot product for a padded 14/17/26-feature tile row.
#[inline(always)]
fn tile14_dot<const NF: usize>(w: *const i32, f: &[i32; TILE14_B_LEN]) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let fp = f.as_ptr();
        let mut acc = vdupq_n_s32(0);
        for c in 0..((NF + 3) / 4) {
            let off = c * 4;
            acc = vaddq_s32(acc, vmulq_s32(vld1q_s32(w.add(off)), vld1q_s32(fp.add(off))));
        }
        vgetq_lane_s32::<0>(acc)
            + vgetq_lane_s32::<1>(acc)
            + vgetq_lane_s32::<2>(acc)
            + vgetq_lane_s32::<3>(acc)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        unsafe {
            let mut d = 0i32;
            for k in 0..NF {
                d += *w.add(k) * f[k];
            }
            d
        }
    }
}

#[inline(always)]
fn flat_tile14_add_24(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let tv = vdupq_n_s32(t);
        let bp = row_b.as_mut_ptr();
        let gp = row_a.as_mut_ptr();
        macro_rules! badd {
            ($idx:expr) => {{
                let p = bp.add($idx);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($idx)), tv));
            }};
        }
        macro_rules! aadd {
            ($dst:expr, $j:expr, $fi:expr) => {{
                let p = gp.add($dst);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($j)), $fi));
            }};
        }
        badd!(0);
        badd!(4);
        badd!(8);
        badd!(12);
        badd!(16);
        badd!(20);
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
            aadd!(16, 16, fi);
            aadd!(20, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
            aadd!(52, 17, fi);
            aadd!(56, 21, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
            aadd!(88, 18, fi);
            aadd!(92, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
            aadd!(124, 19, fi);
            aadd!(128, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
            aadd!(152, 16, fi);
            aadd!(156, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
            aadd!(184, 17, fi);
            aadd!(188, 21, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
            aadd!(216, 18, fi);
            aadd!(220, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
            aadd!(252, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
            aadd!(276, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
            aadd!(304, 21, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
            aadd!(328, 18, fi);
            aadd!(332, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
            aadd!(360, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
            aadd!(380, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
            aadd!(404, 21, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
            aadd!(424, 18, fi);
            aadd!(428, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
            aadd!(452, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
            aadd!(468, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
            aadd!(488, 21, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(18));
            aadd!(504, 18, fi);
            aadd!(508, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
            aadd!(528, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(22));
            aadd!(572, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(23));
            aadd!(588, 23, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..24 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..24 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_26(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let tv = vdupq_n_s32(t);
        let bp = row_b.as_mut_ptr();
        let gp = row_a.as_mut_ptr();
        macro_rules! badd {
            ($idx:expr) => {{
                let p = bp.add($idx);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($idx)), tv));
            }};
        }
        macro_rules! aadd {
            ($dst:expr, $j:expr, $fi:expr) => {{
                let p = gp.add($dst);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($j)), $fi));
            }};
        }
        badd!(0);
        badd!(4);
        badd!(8);
        badd!(12);
        badd!(16);
        badd!(20);
        badd!(24);
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
            aadd!(16, 16, fi);
            aadd!(20, 20, fi);
            aadd!(24, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
            aadd!(52, 17, fi);
            aadd!(56, 21, fi);
            aadd!(60, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
            aadd!(88, 18, fi);
            aadd!(92, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
            aadd!(124, 19, fi);
            aadd!(128, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
            aadd!(152, 16, fi);
            aadd!(156, 20, fi);
            aadd!(160, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
            aadd!(184, 17, fi);
            aadd!(188, 21, fi);
            aadd!(192, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
            aadd!(216, 18, fi);
            aadd!(220, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
            aadd!(252, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
            aadd!(276, 20, fi);
            aadd!(280, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
            aadd!(304, 21, fi);
            aadd!(308, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
            aadd!(328, 18, fi);
            aadd!(332, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
            aadd!(360, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
            aadd!(380, 20, fi);
            aadd!(384, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
            aadd!(404, 21, fi);
            aadd!(408, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
            aadd!(424, 18, fi);
            aadd!(428, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
            aadd!(452, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
            aadd!(468, 20, fi);
            aadd!(472, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
            aadd!(488, 21, fi);
            aadd!(492, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(18));
            aadd!(504, 18, fi);
            aadd!(508, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
            aadd!(528, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
            aadd!(544, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
            aadd!(560, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(22));
            aadd!(572, 22, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(23));
            aadd!(588, 23, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(24));
            aadd!(600, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(25));
            aadd!(612, 25, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..26 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..26 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_34(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let tv = vdupq_n_s32(t);
        let bp = row_b.as_mut_ptr();
        let gp = row_a.as_mut_ptr();
        macro_rules! badd {
            ($idx:expr) => {{
                let p = bp.add($idx);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($idx)), tv));
            }};
        }
        macro_rules! aadd {
            ($dst:expr, $j:expr, $fi:expr) => {{
                let p = gp.add($dst);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($j)), $fi));
            }};
        }
        badd!(0);
        badd!(4);
        badd!(8);
        badd!(12);
        badd!(16);
        badd!(20);
        badd!(24);
        badd!(28);
        badd!(32);
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
            aadd!(16, 16, fi);
            aadd!(20, 20, fi);
            aadd!(24, 24, fi);
            aadd!(28, 28, fi);
            aadd!(32, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
            aadd!(52, 17, fi);
            aadd!(56, 21, fi);
            aadd!(60, 25, fi);
            aadd!(64, 29, fi);
            aadd!(68, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
            aadd!(88, 18, fi);
            aadd!(92, 22, fi);
            aadd!(96, 26, fi);
            aadd!(100, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
            aadd!(124, 19, fi);
            aadd!(128, 23, fi);
            aadd!(132, 27, fi);
            aadd!(136, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
            aadd!(152, 16, fi);
            aadd!(156, 20, fi);
            aadd!(160, 24, fi);
            aadd!(164, 28, fi);
            aadd!(168, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
            aadd!(184, 17, fi);
            aadd!(188, 21, fi);
            aadd!(192, 25, fi);
            aadd!(196, 29, fi);
            aadd!(200, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
            aadd!(216, 18, fi);
            aadd!(220, 22, fi);
            aadd!(224, 26, fi);
            aadd!(228, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
            aadd!(252, 23, fi);
            aadd!(256, 27, fi);
            aadd!(260, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
            aadd!(276, 20, fi);
            aadd!(280, 24, fi);
            aadd!(284, 28, fi);
            aadd!(288, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
            aadd!(304, 21, fi);
            aadd!(308, 25, fi);
            aadd!(312, 29, fi);
            aadd!(316, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
            aadd!(328, 18, fi);
            aadd!(332, 22, fi);
            aadd!(336, 26, fi);
            aadd!(340, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
            aadd!(360, 23, fi);
            aadd!(364, 27, fi);
            aadd!(368, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
            aadd!(380, 20, fi);
            aadd!(384, 24, fi);
            aadd!(388, 28, fi);
            aadd!(392, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
            aadd!(404, 21, fi);
            aadd!(408, 25, fi);
            aadd!(412, 29, fi);
            aadd!(416, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
            aadd!(424, 18, fi);
            aadd!(428, 22, fi);
            aadd!(432, 26, fi);
            aadd!(436, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
            aadd!(452, 23, fi);
            aadd!(456, 27, fi);
            aadd!(460, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
            aadd!(468, 20, fi);
            aadd!(472, 24, fi);
            aadd!(476, 28, fi);
            aadd!(480, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
            aadd!(488, 21, fi);
            aadd!(492, 25, fi);
            aadd!(496, 29, fi);
            aadd!(500, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(18));
            aadd!(504, 18, fi);
            aadd!(508, 22, fi);
            aadd!(512, 26, fi);
            aadd!(516, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
            aadd!(528, 23, fi);
            aadd!(532, 27, fi);
            aadd!(536, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
            aadd!(544, 24, fi);
            aadd!(548, 28, fi);
            aadd!(552, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
            aadd!(560, 25, fi);
            aadd!(564, 29, fi);
            aadd!(568, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(22));
            aadd!(572, 22, fi);
            aadd!(576, 26, fi);
            aadd!(580, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(23));
            aadd!(588, 23, fi);
            aadd!(592, 27, fi);
            aadd!(596, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(24));
            aadd!(600, 24, fi);
            aadd!(604, 28, fi);
            aadd!(608, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(25));
            aadd!(612, 25, fi);
            aadd!(616, 29, fi);
            aadd!(620, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(26));
            aadd!(624, 26, fi);
            aadd!(628, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(27));
            aadd!(636, 27, fi);
            aadd!(640, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(28));
            aadd!(644, 28, fi);
            aadd!(648, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(29));
            aadd!(652, 29, fi);
            aadd!(656, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(30));
            aadd!(660, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(31));
            aadd!(668, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(32));
            aadd!(672, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(33));
            aadd!(676, 33, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..34 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..34 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_35(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let tv = vdupq_n_s32(t);
        let bp = row_b.as_mut_ptr();
        let gp = row_a.as_mut_ptr();
        macro_rules! badd {
            ($idx:expr) => {{
                let p = bp.add($idx);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($idx)), tv));
            }};
        }
        macro_rules! aadd {
            ($dst:expr, $j:expr, $fi:expr) => {{
                let p = gp.add($dst);
                vst1q_s32(p, vmlaq_s32(vld1q_s32(p), vld1q_s32(f.add($j)), $fi));
            }};
        }
        badd!(0);
        badd!(4);
        badd!(8);
        badd!(12);
        badd!(16);
        badd!(20);
        badd!(24);
        badd!(28);
        badd!(32);
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
            aadd!(16, 16, fi);
            aadd!(20, 20, fi);
            aadd!(24, 24, fi);
            aadd!(28, 28, fi);
            aadd!(32, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
            aadd!(52, 17, fi);
            aadd!(56, 21, fi);
            aadd!(60, 25, fi);
            aadd!(64, 29, fi);
            aadd!(68, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
            aadd!(88, 18, fi);
            aadd!(92, 22, fi);
            aadd!(96, 26, fi);
            aadd!(100, 30, fi);
            aadd!(104, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
            aadd!(124, 19, fi);
            aadd!(128, 23, fi);
            aadd!(132, 27, fi);
            aadd!(136, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
            aadd!(152, 16, fi);
            aadd!(156, 20, fi);
            aadd!(160, 24, fi);
            aadd!(164, 28, fi);
            aadd!(168, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
            aadd!(184, 17, fi);
            aadd!(188, 21, fi);
            aadd!(192, 25, fi);
            aadd!(196, 29, fi);
            aadd!(200, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
            aadd!(216, 18, fi);
            aadd!(220, 22, fi);
            aadd!(224, 26, fi);
            aadd!(228, 30, fi);
            aadd!(232, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
            aadd!(252, 23, fi);
            aadd!(256, 27, fi);
            aadd!(260, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
            aadd!(276, 20, fi);
            aadd!(280, 24, fi);
            aadd!(284, 28, fi);
            aadd!(288, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
            aadd!(304, 21, fi);
            aadd!(308, 25, fi);
            aadd!(312, 29, fi);
            aadd!(316, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
            aadd!(328, 18, fi);
            aadd!(332, 22, fi);
            aadd!(336, 26, fi);
            aadd!(340, 30, fi);
            aadd!(344, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
            aadd!(360, 23, fi);
            aadd!(364, 27, fi);
            aadd!(368, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
            aadd!(380, 20, fi);
            aadd!(384, 24, fi);
            aadd!(388, 28, fi);
            aadd!(392, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
            aadd!(404, 21, fi);
            aadd!(408, 25, fi);
            aadd!(412, 29, fi);
            aadd!(416, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
            aadd!(424, 18, fi);
            aadd!(428, 22, fi);
            aadd!(432, 26, fi);
            aadd!(436, 30, fi);
            aadd!(440, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
            aadd!(452, 23, fi);
            aadd!(456, 27, fi);
            aadd!(460, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
            aadd!(468, 20, fi);
            aadd!(472, 24, fi);
            aadd!(476, 28, fi);
            aadd!(480, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
            aadd!(488, 21, fi);
            aadd!(492, 25, fi);
            aadd!(496, 29, fi);
            aadd!(500, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(18));
            aadd!(504, 18, fi);
            aadd!(508, 22, fi);
            aadd!(512, 26, fi);
            aadd!(516, 30, fi);
            aadd!(520, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
            aadd!(528, 23, fi);
            aadd!(532, 27, fi);
            aadd!(536, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
            aadd!(544, 24, fi);
            aadd!(548, 28, fi);
            aadd!(552, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
            aadd!(560, 25, fi);
            aadd!(564, 29, fi);
            aadd!(568, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(22));
            aadd!(572, 22, fi);
            aadd!(576, 26, fi);
            aadd!(580, 30, fi);
            aadd!(584, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(23));
            aadd!(588, 23, fi);
            aadd!(592, 27, fi);
            aadd!(596, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(24));
            aadd!(600, 24, fi);
            aadd!(604, 28, fi);
            aadd!(608, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(25));
            aadd!(612, 25, fi);
            aadd!(616, 29, fi);
            aadd!(620, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(26));
            aadd!(624, 26, fi);
            aadd!(628, 30, fi);
            aadd!(632, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(27));
            aadd!(636, 27, fi);
            aadd!(640, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(28));
            aadd!(644, 28, fi);
            aadd!(648, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(29));
            aadd!(652, 29, fi);
            aadd!(656, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(30));
            aadd!(660, 30, fi);
            aadd!(664, 34, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(31));
            aadd!(668, 31, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(32));
            aadd!(672, 32, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(33));
            aadd!(676, 33, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(34));
            aadd!(680, 34, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..35 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..35 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
fn tile14_roll_only<const NF: usize>(
    row_a: &mut [i32; TILE14_GA_LEN],
    row_b: &mut [i32; TILE14_B_LEN],
    tot_a: &mut [i32; TILE14_GA_LEN],
    tot_b: &mut [i32; TILE14_B_LEN],
    ring_a: &mut [i32],
    ring_b: &mut [i32],
    have_old: bool,
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let zero = vdupq_n_s32(0);
        let rap = row_a.as_mut_ptr();
        let tap = tot_a.as_mut_ptr();
        let rga = ring_a.as_mut_ptr();
        for i in 0..NF {
            let off = *TILE14_GA_OFF.get_unchecked(i);
            for c in 0..((NF - i + 3) / 4) {
                let idx = off + c * 4;
                let v = vld1q_s32(rap.add(idx));
                let tot = vld1q_s32(tap.add(idx));
                let nt = if have_old {
                    let old = vld1q_s32(rga.add(idx));
                    vsubq_s32(vaddq_s32(tot, v), old)
                } else {
                    vaddq_s32(tot, v)
                };
                vst1q_s32(tap.add(idx), nt);
                vst1q_s32(rga.add(idx), v);
                vst1q_s32(rap.add(idx), zero);
            }
        }
        let rbp = row_b.as_mut_ptr();
        let tbp = tot_b.as_mut_ptr();
        let rgb = ring_b.as_mut_ptr();
        for c in 0..((NF + 3) / 4) {
            let idx = c * 4;
            let v = vld1q_s32(rbp.add(idx));
            let tot = vld1q_s32(tbp.add(idx));
            let nt = if have_old {
                let old = vld1q_s32(rgb.add(idx));
                vsubq_s32(vaddq_s32(tot, v), old)
            } else {
                vaddq_s32(tot, v)
            };
            vst1q_s32(tbp.add(idx), nt);
            vst1q_s32(rgb.add(idx), v);
            vst1q_s32(rbp.add(idx), zero);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..NF {
            let off = TILE14_GA_OFF[i];
            for j in i..NF {
                let k = off + j - i;
                let v = row_a[k];
                let old = if have_old { ring_a[k] } else { 0 };
                tot_a[k] = tot_a[k].wrapping_add(v).wrapping_sub(old);
                ring_a[k] = v;
                row_a[k] = 0;
            }
            let v = row_b[i];
            let old = if have_old { ring_b[i] } else { 0 };
            tot_b[i] = tot_b[i].wrapping_add(v).wrapping_sub(old);
            ring_b[i] = v;
            row_b[i] = 0;
        }
    }
}

#[inline(always)]
fn tile14_chol_solve<const NF: usize>(
    aug: &[f64; TILE14_GA_LEN],
    rhs: &[f64; TILE14_MAXF],
    w_out: &mut [i32],
    shift: i32,
) {
    let mut chol = [0f64; TILE14_CHOL_LEN];
    let mut y = [0f64; TILE14_MAXF];
    let mut wv = [0f64; TILE14_MAXF];
    unsafe {
        let augp = aug.as_ptr();
        let rhsp = rhs.as_ptr();
        let cp = chol.as_mut_ptr();
        for i in 0..NF {
            let lioff = *TILE14_CHOL_OFF.get_unchecked(i);
            let mut j = 0;
            while j <= i {
                let ljoff = *TILE14_CHOL_OFF.get_unchecked(j);
                let mut sum = *augp.add(*TILE14_GA_OFF.get_unchecked(j) + (i - j));
                let mut k = 0;
                while k + 4 <= j {
                    sum -= *cp.add(lioff + k) * *cp.add(ljoff + k);
                    sum -= *cp.add(lioff + k + 1) * *cp.add(ljoff + k + 1);
                    sum -= *cp.add(lioff + k + 2) * *cp.add(ljoff + k + 2);
                    sum -= *cp.add(lioff + k + 3) * *cp.add(ljoff + k + 3);
                    k += 4;
                }
                while k < j {
                    sum -= *cp.add(lioff + k) * *cp.add(ljoff + k);
                    k += 1;
                }
                if i == j {
                    *cp.add(lioff + i) = if sum > 1e-12 { sum.sqrt() } else { 1e-6 };
                } else {
                    *cp.add(lioff + j) = sum / *cp.add(ljoff + j);
                }
                j += 1;
            }
        }
        let yp = y.as_mut_ptr();
        for i in 0..NF {
            let mut sum = *rhsp.add(i);
            let lioff = *TILE14_CHOL_OFF.get_unchecked(i);
            let mut k = 0;
            while k + 4 <= i {
                sum -= *cp.add(lioff + k) * *yp.add(k);
                sum -= *cp.add(lioff + k + 1) * *yp.add(k + 1);
                sum -= *cp.add(lioff + k + 2) * *yp.add(k + 2);
                sum -= *cp.add(lioff + k + 3) * *yp.add(k + 3);
                k += 4;
            }
            while k < i {
                sum -= *cp.add(lioff + k) * *yp.add(k);
                k += 1;
            }
            *yp.add(i) = sum / *cp.add(lioff + i);
        }
        let wvp = wv.as_mut_ptr();
        let mut i = NF;
        while i > 0 {
            i -= 1;
            let mut sum = *yp.add(i);
            let mut k = i + 1;
            while k + 4 <= NF {
                sum -= *cp.add(*TILE14_CHOL_OFF.get_unchecked(k) + i) * *wvp.add(k);
                sum -= *cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 1) + i) * *wvp.add(k + 1);
                sum -= *cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 2) + i) * *wvp.add(k + 2);
                sum -= *cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 3) + i) * *wvp.add(k + 3);
                k += 4;
            }
            while k < NF {
                sum -= *cp.add(*TILE14_CHOL_OFF.get_unchecked(k) + i) * *wvp.add(k);
                k += 1;
            }
            *wvp.add(i) = sum / *cp.add(*TILE14_CHOL_OFF.get_unchecked(i) + i);
        }
        let scale = (1i64 << shift) as f64;
        let lo = -(TILE14_CLAMP as f64);
        let hi = TILE14_CLAMP as f64;
        let wp = w_out.as_mut_ptr();
        for k in 0..NF {
            *wp.add(k) = (*wvp.add(k) * scale).round().clamp(lo, hi) as i32;
        }
    }
}

const FLAT_RM_ROW: usize = 257;
/// Companded local-error quantisation for the V21 residual map context.
const FLAT_RM_Q: [u8; 256] = [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15];

/// Add one observation to the suffix cumulative counts `row[start..=256]`.
#[inline(always)]
fn flat_rm_cdf_add(row: &mut [u16], start: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = start;
        let one = vdupq_n_u16(1);
        let ptr = row.as_mut_ptr();
        while i + 32 <= 257 {
            let p0 = ptr.add(i);
            let p1 = ptr.add(i + 8);
            let p2 = ptr.add(i + 16);
            let p3 = ptr.add(i + 24);
            let v0 = vld1q_u16(p0);
            let v1 = vld1q_u16(p1);
            let v2 = vld1q_u16(p2);
            let v3 = vld1q_u16(p3);
            vst1q_u16(p0, vaddq_u16(v0, one));
            vst1q_u16(p1, vaddq_u16(v1, one));
            vst1q_u16(p2, vaddq_u16(v2, one));
            vst1q_u16(p3, vaddq_u16(v3, one));
            i += 32;
        }
        while i + 16 <= 257 {
            let p0 = ptr.add(i);
            let p1 = ptr.add(i + 8);
            let v0 = vld1q_u16(p0);
            let v1 = vld1q_u16(p1);
            vst1q_u16(p0, vaddq_u16(v0, one));
            vst1q_u16(p1, vaddq_u16(v1, one));
            i += 16;
        }
        while i + 8 <= 257 {
            let p = ptr.add(i);
            let v = vld1q_u16(p);
            vst1q_u16(p, vaddq_u16(v, one));
            i += 8;
        }
        while i < 257 {
            *ptr.add(i) = (*ptr.add(i)).wrapping_add(1);
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in row[start..257].iter_mut() {
            *v = v.wrapping_add(1);
        }
    }
}


#[inline]
fn flat_c(v: i32) -> i32 {
    v.clamp(0, 255)
}

#[inline]
fn flat_m(a: i32, b: i32, k: i32) -> i32 {
    (a + b - k).clamp(a.min(b), a.max(b))
}

fn build_prefix_salts() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut x = 0x1234_5678u32;
    for v in t.iter_mut() {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let y = x ^ (x >> 16);
        *v = y | 1;
    }
    t
}

const fn build_pred_update_row_cap(limit: u32, cap: u32) -> [u32; 256] {
    let lim = if limit < 4 {
        4
    } else if limit > 255 {
        255
    } else {
        limit
    };
    let mut row = [0u32; 256];
    let mut n = 0usize;
    while n < 256 {
        let carry = ((n as u32) < lim) as u32;
        let mut v = n as u32 + 1;
        let mut bits = 0u32;
        while v > 1 {
            v >>= 1;
            bits += 1;
        }
        let mut shift = 1 + bits;
        if shift > cap {
            shift = cap;
        }
        row[n] = shift | (carry << 16);
        n += 1;
    }
    row
}

static PRED_CONF_UPDATE_ROW_V7: [u32; 256] = build_pred_update_row_cap(255, 8);
static PRED_RESCUE_UPDATE_ROW_V7: [u32; 256] = build_pred_update_row_cap(255, 9);

/// Fixed-size expert counter table. Keeping the boxed fixed array as a thin
/// pointer (and the update row in static storage) shrinks each expert to one
/// 64-byte cache line, so prediction and update touch one line per expert.
struct ExpertTable<const N: usize, const LIMIT: u32> {
    slots: Box<[u32; N]>,
    /// Non-power-of-two heap spacer that decorrelates the large table
    /// allocations in the CPU cache.
    _stagger: Box<[u8; 16448]>,
}

impl<const N: usize, const LIMIT: u32> ExpertTable<N, LIMIT> {
    #[inline]
    fn new() -> Self {
        let _stagger = Box::new([0u8; 16448]);
        Self {
            slots: Box::new([0x8000u32; N]),
            _stagger,
        }
    }

    #[inline(always)]
    fn raw_premasked(&self, idx: usize) -> usize {
        debug_assert!(idx < N);
        // SAFETY: callers mask or bound `idx`.
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p16 = (s & 0xffff) as i32;
        ((p16 + 8) >> 4) as usize
    }
}

#[repr(align(64))]
struct PredExpert {
    pred: u8,
    conf_lo: u16,
    /// 0 = skip, 1 = confidence/rescue table descriptor index.
    desc: u16,
    conf: ExpertTable<4096, PRED_CONF_LIMIT>,
    rescue: ExpertTable<4096, 31>,
}

impl PredExpert {
    fn new() -> Self {
        Self {
            pred: 0,
            conf_lo: 0,
            desc: DESC_SKIP,
            conf: ExpertTable::new(),
            rescue: ExpertTable::new(),
        }
    }

    #[inline]
    fn set(&mut self, pred: u32) {
        debug_assert!(pred <= 255);
        self.pred = pred as u8;
        self.conf_lo = pred as u16;
        self.desc = DESC_SKIP;
    }

    #[inline]
    fn set_rel(&mut self, pred: u32) {
        debug_assert!(pred <= 255);
        self.pred = pred as u8;
        self.conf_lo = pred as u16;
        self.desc = DESC_SKIP;
    }

    #[inline(always)]
    fn prefetch_conf(&self, idx: usize) {
        debug_assert!(idx < 4096);
        let ptr = unsafe { self.conf.slots.as_ptr().add(idx) } as *const u32;
        crate::tables::prefetch_l1_ptr(ptr);
    }

    #[inline(always)]
    fn predict_rescue_rel_base_stretch(
        &mut self,
        bitpos: u32,
        prefix_low: u32,
        shift: u32,
        base: usize,
        bin_table: &[u8; 512],
        mid: i32,
        _half: i32,
        stretch: &[i16; 4097],
    ) -> i32 {
        let above = (self.pred as u32) >> (shift - 1);
        if above >> 1 != prefix_low {
            let delta_idx = (mid + 255 - self.pred as i32) as usize;
            let bin = unsafe { *bin_table.get_unchecked(delta_idx) as usize };
            let idx = base | ((bitpos as usize) << 7) | bin;
            self.desc = idx as u16;
            let raw = self.rescue.raw_premasked(idx);
            return unsafe { *stretch.get_unchecked(raw) as i32 };
        }
        let pbit = above & 1;
        let idx = (bitpos as usize * 256) + self.conf_lo as usize;
        let raw = self.conf.raw_premasked(idx);
        self.desc = DESC_CONF | idx as u16 | (((pbit == 0) as u16) << 13);
        let pos = if pbit == 1 { raw } else { 4096 - raw };
        unsafe { *stretch.get_unchecked(pos) as i32 }
    }

    #[inline(always)]
    fn update_live_desc_rows(
        &mut self,
        target: i32,
        conf_row: &[u32; 256],
        rescue_row: &[u32; 256],
    ) {
        debug_assert!(self.desc & DESC_SKIP == 0);
        let d = self.desc;
        let idx = (d & 0x0fff) as usize;
        let is_conf = d & DESC_CONF != 0;
        let slots = if is_conf {
            self.conf.slots.as_mut_ptr()
        } else {
            self.rescue.slots.as_mut_ptr()
        };
        let row = if is_conf { conf_row.as_ptr() } else { rescue_row.as_ptr() };
        let t = if d & DESC_INVERT != 0 {
            65535 - target
        } else {
            target
        };
        unsafe {
            let s = *slots.add(idx);
            let p = (s & 0xffff) as i32;
            let n = s >> 16;
            let word = *row.add(n as usize);
            let shift = (word & 0xff) as i32;
            let delta = (t - p) >> shift;
            let carry = word & 0x0001_0000;
            *slots.add(idx) = s.wrapping_add(delta as u32).wrapping_add(carry);
        }
    }
}

#[inline(always)]
fn raw_activity_high(l: u32, u: u32, ul: u32) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let vl = vreinterpret_u8_u32(vdup_n_u32(l));
            let vu = vreinterpret_u8_u32(vdup_n_u32(u));
            let vul = vreinterpret_u8_u32(vdup_n_u32(ul));
            let d1 = vabd_u8(vl, vu);
            let d2 = vabd_u8(vu, vul);
            return vmaxv_u8(vqadd_u8(d1, d2)) >= 12;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let act = |a: u8, b: u8, d: u8| -> i32 {
            (a as i32 - b as i32).unsigned_abs() as i32
                + (b as i32 - d as i32).unsigned_abs() as i32
        };
        let lv = [l as u8, (l >> 8) as u8, (l >> 16) as u8, (l >> 24) as u8];
        let uv = [u as u8, (u >> 8) as u8, (u >> 16) as u8, (u >> 24) as u8];
        let ulv = [ul as u8, (ul >> 8) as u8, (ul >> 16) as u8, (ul >> 24) as u8];
        act(lv[0], uv[0], ulv[0]) >= 12
            || act(lv[1], uv[1], ulv[1]) >= 12
            || act(lv[2], uv[2], ulv[2]) >= 12
    }
}

#[inline(always)]
fn med_packed(l: u32, u: u32, ul: u32, ch: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is mandatory on aarch64.
        unsafe {
            let vl = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(l)));
            let vu = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(u)));
            let vul = vmovl_u8(vreinterpret_u8_u32(vdup_n_u32(ul)));
            let lo = vminq_u16(vl, vu);
            let hi = vmaxq_u16(vl, vu);
            let p = vqsubq_u16(vaddq_u16(vl, vu), vul);
            let r = vmaxq_u16(lo, vminq_u16(hi, p));
            let out = vget_lane_u32(vreinterpret_u32_u8(vmovn_u16(r)), 0);
            return if ch >= 4 { out } else { out & 0x00ff_ffff };
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let med = |a: u32, b: u32, c: u32| -> u32 { med_predict(a, b, c) & 0xff };
        let lv = [l & 0xff, (l >> 8) & 0xff, (l >> 16) & 0xff, (l >> 24) & 0xff];
        let uv = [u & 0xff, (u >> 8) & 0xff, (u >> 16) & 0xff, (u >> 24) & 0xff];
        let ulv = [ul & 0xff, (ul >> 8) & 0xff, (ul >> 16) & 0xff, (ul >> 24) & 0xff];
        let mut out = med(lv[0], uv[0], ulv[0])
            | (med(lv[1], uv[1], ulv[1]) << 8)
            | (med(lv[2], uv[2], ulv[2]) << 16);
        if ch >= 4 {
            out |= med(lv[3], uv[3], ulv[3]) << 24;
        }
        out
    }
}

#[derive(Clone, Copy)]
struct SourceCache {
    /// Packed raw RGBA bytes: R | G<<8 | B<<16 | A<<24.
    l: u32,
    u: u32,
    ul: u32,
    ur: u32,
    med: u32,
    raw_high: bool,
}

impl Default for SourceCache {
    fn default() -> Self {
        Self {
            l: 0,
            u: 0,
            ul: 0,
            ur: 0,
            med: 0,
            raw_high: false,
        }
    }
}

pub struct Model<
    const NM: usize = N_MODELS_V11,
    const NP: usize = N_PRED_EXPERTS_V14,
    const NI: usize = N_INPUTS_V14,
> {
    flat_act: u8,
    flat_med_ref: u8,
    flat_orient: u8,
    flat_plateau: u8,
    flat_dep: u8,
    flat_tile_pred: i32,
    small28: bool,
    fit_rows: usize,
    newest_w: i32,
    flat_res_pbyte: u8,
    t17_shift: [i32; 3],
    tile14_w: Vec<i32>,
    tile14_tot_a: Vec<[i32; TILE14_GA_LEN]>,
    tile14_tot_b: Vec<[i32; TILE14_B_LEN]>,
    tile14_row_a: Vec<[i32; TILE14_GA_LEN]>,
    tile14_row_b: Vec<[i32; TILE14_B_LEN]>,
    tile14_ring_a: Vec<i32>,
    tile14_ring_b: Vec<i32>,
    tile14_cur_feat: [i32; TILE14_B_LEN],
    tile14_cur_t: i32,
    tile14_cur_slot: usize,
    tile14_cur_nf: usize,
    flat_ct: Option<Vec<Compact16>>,
    flat_ext16: Option<Vec<Compact16>>,
    flat_c5_16: Option<Compact16>,
    flat_masks: [usize; N_MODELS_V11],
    flat_ext_masks: [usize; 3],
    flat_bin_table: &'static [u8; 512],
    flat_ctx1_byte: u8,
    flat_transfer_act: u8,
    flat_blue_route: u8,
    flat_lane3_off: usize,
    flat_lane3_mask: i32,
    flat_sel2_code: u8,
    sel2_base: usize,
    sel3_base: usize,
    out_fine_base: usize,
    out_coarse_base: usize,
    flat_logits: [i32; 8],
    flat_res_idx: usize,
    flat_res_base: usize,
    flat_rescue_base: usize,
    flat_rescue_base_transfer: usize,
    flat_res: Option<CounterTable>,
    flat_ctx5_hash: u32,
    flat_ctx5_idx: usize,
    flat_rm_half: u32,
    flat_rm_cdf: Vec<u16>,
    flat_rm_base: [usize; 8],
    flat_rm_mass: [u32; 8],
    flat_rm_upper: [u32; 8],
    flat_rm_preds: [i32; 8],
    flat_rm_err_cur: Vec<u8>,
    flat_rm_err_prev: Vec<u8>,
    flat_rm_err_prev2: Vec<u8>,
    flat_rm_err_y: usize,
    flat_rm_bytes: u32,
    flat_rm_bypass: bool,
    flat_ext_hashes: [u32; 3],
    flat_ext_idx: [usize; 3],
    flat_ext_logits: [i32; 3],
    active_ctx: [u8; NM],
    n_active_ctx: usize,
    dense_hashes: [u32; NM],
    mixer: Mixer,
    mixer_pred: Option<Mixer>,
    mixer3: Option<Mixer>,
    mixer_out: Option<Mixer>,
    salts: [u32; 256],
    idx: [usize; NM],
    inputs: [i32; NI],
    hashes: [u32; NM],
    left_byte: u8,
    direct_index: bool,
    prefix: u32,
    bitpos: u32,
    sel_base: usize,
    ch: usize,
    med_q: u32,
    mix_gate: usize,
    pred_state: usize,
    src_cache: SourceCache,
    raw_prev: Vec<u32>,
    raw_cur: Vec<u32>,
    preds: [PredExpert; NP],
    stretch_tbl: &'static [i16; 4096],
    stretch_padded: &'static [i16; 4097],
    layout_channels: u8,
    layout_width: usize,
    cur_x: u32,
    cur_y: u32,
    cur_c: u8,
    match_pos: usize,
    pred_base: usize,
}

impl<const NM: usize, const NP: usize, const NI: usize> Model<NM, NP, NI> {
    pub fn new(total_bytes: usize) -> Self {
        let original_total = total_bytes;
        let cap = ((usize::BITS - total_bytes.max(1).leading_zeros()) as i32).clamp(10, 24) as u32;
        let small28 = original_total < 2_000_000;
        let fit_rows = if small28 { 14 } else { 11 };
        let newest_w = if small28 { 2 } else { 3 };
        let active_slots = [1u8, 4, 5, 7, 8, 13];
        let table_bits = [17u32, 23, 23, 23, 23, 23];
        let compact_tables: Vec<Compact16> = table_bits
            .iter()
            .map(|&b| Compact16::new((b.min(cap) + 1).min(24)))
            .collect();
        let mut flat_masks = [0usize; N_MODELS_V11];
        for (i, c) in compact_tables.iter().enumerate() {
            flat_masks[i] = c.mask();
        }
        let flat_ext16: Vec<Compact16> = (0..3)
            .map(|_| Compact16::new((cap.min(23) + 1).min(24)))
            .collect();
        let mut flat_ext_masks = [0usize; 3];
        for (e, c) in flat_ext16.iter().enumerate() {
            flat_ext_masks[e] = c.mask();
        }
        let flat_c5_16 = Compact16::new((cap.min(23) + 1).min(24));
        let flat_res = CounterTable::with_limit(12, 63);
        let mixer_n = 22usize;
        let lr1 = 12u32;
        let mix1_sets = if small28 { 640 } else { 1 };
        let mixer = Mixer::with_lr_scaled(mixer_n, 10, mix1_sets, lr1);
        let mixer_pred = Some(Mixer::with_lr_scaled(mixer_n, 10, 20480, lr1));
        let mixer3 = Some(Mixer::with_lr_scaled(mixer_n, 10, 640, lr1));
        let mut mixer_out = Mixer::with_lr_scaled(8, 3, 10240, 13);
        mixer_out.zero_lane(3);
        for lane in 4..8 {
            mixer_out.zero_lane(lane);
        }
        let mut active_ctx = [0u8; NM];
        for (i, &slot) in active_slots.iter().enumerate() {
            active_ctx[i] = slot;
        }
        let match_pos = 6usize;
        let pred_base = 7usize;
        let mut inputs = [0i32; NI];
        inputs[pred_base + 5] = 256;
        Self {
            flat_act: 0,
            flat_med_ref: 0,
            flat_orient: 0,
            flat_plateau: 0,
            flat_dep: 0,
            flat_tile_pred: 0,
            small28,
            fit_rows,
            newest_w,
            flat_res_pbyte: 0,
            t17_shift: if small28 { [10, 10, 12] } else { [10, 11, 11] },
            tile14_w: Vec::new(),
            tile14_tot_a: Vec::new(),
            tile14_tot_b: Vec::new(),
            tile14_row_a: Vec::new(),
            tile14_row_b: Vec::new(),
            tile14_ring_a: Vec::new(),
            tile14_ring_b: Vec::new(),
            tile14_cur_feat: [0; TILE14_B_LEN],
            tile14_cur_t: 0,
            tile14_cur_slot: 0,
            tile14_cur_nf: 0,
            flat_ct: Some(compact_tables),
            flat_ext16: Some(flat_ext16),
            flat_c5_16: Some(flat_c5_16),
            flat_masks,
            flat_ext_masks,
            flat_bin_table: &FLAT_RES_BIN_GREEN,
            flat_ctx1_byte: 0,
            flat_transfer_act: 0,
            flat_blue_route: 0,
            flat_lane3_off: 0,
            flat_lane3_mask: 0,
            flat_sel2_code: 0,
            sel2_base: 0,
            sel3_base: 0,
            out_fine_base: 0,
            out_coarse_base: 0,
            flat_logits: [0; 8],
            flat_res_idx: 0,
            flat_res_base: 0,
            flat_rescue_base: 0,
            flat_rescue_base_transfer: 0,
            flat_res: Some(flat_res),
            flat_ctx5_hash: 0,
            flat_ctx5_idx: 0,
            flat_rm_half: 65536,
            flat_rm_cdf: Vec::new(),
            flat_rm_base: [0; 8],
            flat_rm_mass: [0; 8],
            flat_rm_upper: [0; 8],
            flat_rm_preds: [0; 8],
            flat_rm_err_cur: Vec::new(),
            flat_rm_err_prev: Vec::new(),
            flat_rm_err_prev2: Vec::new(),
            flat_rm_err_y: usize::MAX,
            flat_rm_bytes: 0,
            flat_rm_bypass: false,
            flat_ext_hashes: [0; 3],
            flat_ext_idx: [0; 3],
            flat_ext_logits: [0; 3],
            active_ctx,
            n_active_ctx: 6,
            dense_hashes: [0; NM],
            mixer,
            mixer_pred,
            mixer3,
            mixer_out: Some(mixer_out),
            salts: build_prefix_salts(),
            idx: [0; NM],
            inputs,
            hashes: [0; NM],
            left_byte: 0,
            direct_index: false,
            prefix: 1,
            bitpos: 0,
            sel_base: 0,
            ch: 0,
            med_q: 0,
            mix_gate: 0,
            pred_state: 0,
            src_cache: SourceCache::default(),
            raw_prev: Vec::new(),
            raw_cur: Vec::new(),
            preds: std::array::from_fn(|_| PredExpert::new()),
            stretch_tbl: std::sync::LazyLock::force(&crate::tables::STRETCH),
            stretch_padded: std::sync::LazyLock::force(&crate::tables::STRETCH_PADDED),
            layout_channels: 0,
            layout_width: 0,
            cur_x: 0,
            cur_y: 0,
            cur_c: 0,
            match_pos,
            pred_base,
        }
    }

    /// R40: fill the source-domain neighbourhood cache once for pixel (x,y).
    /// Neighbours are fully decoded; the current pixel's unknown bytes are
    /// never read. Raw rows are accumulated as pixels finish.
    #[inline(always)]
    fn fill_source_cache(
        &mut self,
        f: &Frame,
        x: usize,
        y: usize,
        interior: bool,
        l_stored: u32,
    ) {
        let w = f.w as usize;
        if self.raw_prev.len() != w {
            self.raw_prev.resize(w, 0);
            self.raw_cur.resize(w, 0);
        }
        let ch = f.ch;
        if interior && x >= 5 && ch >= 3 {
            let idx = (y * w + x - 1) * ch;
            let ptr = f.img.samples.as_ptr();
            let l = unsafe {
                let s0 = l_stored & 0xff;
                let s1 = *ptr.add(idx + 1) as u32;
                let s2 = *ptr.add(idx + 2) as u32;
                let a = if ch >= 4 { *ptr.add(idx + 3) as u32 } else { 0 };
                ((s0.wrapping_add(s1)) & 0xff)
                    | ((s1 & 0xff) << 8)
                    | (((s2.wrapping_add(s1)) & 0xff) << 16)
                    | ((a & 0xff) << 24)
            };
            self.raw_cur[x - 1] = l;
            let u = self.raw_prev[x];
            let ul = self.raw_prev[x - 1];
            let ur = self.raw_prev[x + 1];
            let raw_high = raw_activity_high(l, u, ul);
            let med = med_packed(l, u, ul, ch);
            self.src_cache = SourceCache {
                l,
                u,
                ul,
                ur,
                med,
                raw_high,
            };
            return;
        }
        let pack = |raw: [u32; 4]| -> u32 {
            (raw[0] & 0xff)
                | ((raw[1] & 0xff) << 8)
                | ((raw[2] & 0xff) << 16)
                | ((raw[3] & 0xff) << 24)
        };
        if x == 0 && y > 0 && w > 0 {
            let last = pack(f.raw_pixel_at(w as isize - 1, y as isize - 1, false));
            self.raw_cur[w - 1] = last;
            std::mem::swap(&mut self.raw_prev, &mut self.raw_cur);
        }
        let l = if x > 0 {
            let lv = if interior && x >= 5 && ch >= 3 {
                let idx = (y * w + x - 1) * ch;
                let ptr = f.img.samples.as_ptr();
                unsafe {
                    let s0 = l_stored & 0xff;
                    let s1 = *ptr.add(idx + 1) as u32;
                    let s2 = *ptr.add(idx + 2) as u32;
                    let a = if ch >= 4 { *ptr.add(idx + 3) as u32 } else { 0 };
                    ((s0.wrapping_add(s1)) & 0xff)
                        | ((s1 & 0xff) << 8)
                        | (((s2.wrapping_add(s1)) & 0xff) << 16)
                        | ((a & 0xff) << 24)
                }
            } else {
                pack(f.raw_pixel_at(x as isize - 1, y as isize, interior && x >= 5))
            };
            self.raw_cur[x - 1] = lv;
            lv
        } else {
            0
        };
        let u = if y > 0 { self.raw_prev[x] } else { 0 };
        let ul = if y > 0 && x > 0 { self.raw_prev[x - 1] } else { 0 };
        let ur = if y > 0 && x + 1 < w {
            self.raw_prev[x + 1]
        } else {
            0
        };
        let raw_high = ch >= 3 && raw_activity_high(l, u, ul);
        let med = med_packed(l, u, ul, ch);
        self.src_cache = SourceCache {
            l,
            u,
            ul,
            ur,
            med,
            raw_high,
        };
    }

    /// Configure raster/tile/context layout state for the current model.
    pub fn configure_layout(&mut self, width: usize, channels: usize, _channel_planar: bool) {
        self.layout_channels = channels as u8;
        self.layout_width = width;
        let cols = (width + TILE14_STRIDE - 1) / TILE14_STRIDE;
        let slots = cols * 3;
        self.tile14_w = vec![0i32; slots * TILE14_B_LEN];
        self.tile14_tot_a = vec![[0i32; TILE14_GA_LEN]; slots];
        self.tile14_tot_b = vec![[0i32; TILE14_B_LEN]; slots];
        self.tile14_row_a = vec![[0i32; TILE14_GA_LEN]; slots];
        self.tile14_row_b = vec![[0i32; TILE14_B_LEN]; slots];
        self.tile14_ring_a = vec![0i32; self.fit_rows * slots * TILE14_GA_LEN];
        self.tile14_ring_b = vec![0i32; self.fit_rows * slots * TILE14_B_LEN];
        let maps = 8usize;
        let hist = 512usize;
        self.flat_rm_cdf.clear();
        self.flat_rm_cdf.resize(maps * hist * FLAT_RM_ROW, 0);
        let cap = width.saturating_mul(channels).saturating_mul(maps);
        self.flat_rm_err_cur.clear();
        self.flat_rm_err_cur.resize(cap, 0);
        self.flat_rm_err_prev.clear();
        self.flat_rm_err_prev.resize(cap, 0);
        self.flat_rm_err_prev2.clear();
        self.flat_rm_err_prev2.resize(cap, 0);
        self.flat_rm_err_y = usize::MAX;
        self.flat_rm_bytes = 0;
    }

    #[inline]
    fn tile14_nf(ci: usize) -> (usize, &'static [u8]) {
        match ci {
            0 => (TILE14_F0_V15.len(), &TILE14_F0_V15),
            1 => (TILE14_F1_V15.len(), &TILE14_F1_V15),
            _ => (TILE14_F2.len(), &TILE14_F2),
        }
    }

    #[inline(always)]
    fn tile14_solve_pool<const NF: usize>(
        &mut self,
        slot: usize,
        ring_base_a: usize,
        ring_base_b: usize,
    ) {
        let slots = self.tile14_w.len() / TILE14_B_LEN;
        let ncols = slots / 3;
        let ci = slot % 3;
        let tx = slot / 3;
        let pc: i32 = if !self.small28 {
            if ci == 0 { 4 } else if ci == 2 { 6 } else { 1 }
        } else if ci == 0 { 5 } else if ci == 2 { 9 } else { 1 };
        let left = if ci != 1 && tx > 0 { Some(slot - 3) } else { None };
        let right = if ci != 1 && tx + 1 < ncols { Some(slot + 3) } else { None };
        let mut aug = [0f64; TILE14_GA_LEN];
        let mut rhs = [0f64; TILE14_MAXF];
        let nw = self.newest_w - 1;
        unsafe {
            let tot_a = self.tile14_tot_a.as_ptr();
            let tot_b = self.tile14_tot_b.as_ptr();
            let ring_a = self.tile14_ring_a.as_ptr();
            let ring_b = self.tile14_ring_b.as_ptr();
            let tslot_a = (*tot_a.add(slot)).as_ptr();
            let tslot_b = (*tot_b.add(slot)).as_ptr();
            let rslot_a = ring_a.add(ring_base_a + slot * TILE14_GA_LEN);
            let rslot_b = ring_b.add(ring_base_b + slot * TILE14_B_LEN);
            let la = left.map(|ns| ((*tot_a.add(ns)).as_ptr(), ring_a.add(ring_base_a + ns * TILE14_GA_LEN)));
            let ra = right.map(|ns| ((*tot_a.add(ns)).as_ptr(), ring_a.add(ring_base_a + ns * TILE14_GA_LEN)));
            let lb = left.map(|ns| ((*tot_b.add(ns)).as_ptr(), ring_b.add(ring_base_b + ns * TILE14_B_LEN)));
            let rb = right.map(|ns| ((*tot_b.add(ns)).as_ptr(), ring_b.add(ring_base_b + ns * TILE14_B_LEN)));
            let augp = aug.as_mut_ptr();
            let rhsp = rhs.as_mut_ptr();
            for i in 0..NF {
                let off = *TILE14_GA_OFF.get_unchecked(i);
                let mut j = i;
                while j < NF {
                    let idx = off + (j - i);
                    let own = (*tslot_a.add(idx))
                        .wrapping_add((*rslot_a.add(idx)).wrapping_mul(nw));
                    let acc = if ci == 1 {
                        own
                    } else {
                        let mut a = pc.wrapping_mul(own);
                        if let Some((tp, rp)) = la {
                            a = a.wrapping_add(
                                (*tp.add(idx))
                                    .wrapping_add((*rp.add(idx)).wrapping_mul(nw)),
                            );
                        }
                        if let Some((tp, rp)) = ra {
                            a = a.wrapping_add(
                                (*tp.add(idx))
                                    .wrapping_add((*rp.add(idx)).wrapping_mul(nw)),
                            );
                        }
                        a
                    };
                    *augp.add(idx) = acc as f64;
                    j += 1;
                }
                *augp.add(off) += 0.5;
                let ownb = (*tslot_b.add(i))
                    .wrapping_add((*rslot_b.add(i)).wrapping_mul(nw));
                let accb = if ci == 1 {
                    ownb
                } else {
                    let mut a = pc.wrapping_mul(ownb);
                    if let Some((tp, rp)) = lb {
                        a = a.wrapping_add(
                            (*tp.add(i)).wrapping_add((*rp.add(i)).wrapping_mul(nw)),
                        );
                    }
                    if let Some((tp, rp)) = rb {
                        a = a.wrapping_add(
                            (*tp.add(i)).wrapping_add((*rp.add(i)).wrapping_mul(nw)),
                        );
                    }
                    a
                };
                *rhsp.add(i) = accb as f64;
            }
        }
        let base = slot * TILE14_B_LEN;
        let sh = self.t17_shift[ci];
        tile14_chol_solve::<NF>(&aug, &rhs, &mut self.tile14_w[base..base + TILE14_B_LEN], sh);
    }

    fn tile14_begin_row(&mut self, y: usize) {
        let slots = self.tile14_w.len() / TILE14_B_LEN;
        if slots == 0 {
            return;
        }
        if y == 0 {
            self.tile14_w.fill(0);
            for a in self.tile14_tot_a.iter_mut() {
                a.fill(0);
            }
            for b in self.tile14_tot_b.iter_mut() {
                b.fill(0);
            }
            for a in self.tile14_row_a.iter_mut() {
                a.fill(0);
            }
            for b in self.tile14_row_b.iter_mut() {
                b.fill(0);
            }
            self.tile14_ring_a.fill(0);
            self.tile14_ring_b.fill(0);
            for slot in 0..slots {
                let ci = slot % 3;
                let (nf, list) = Self::tile14_nf(ci);
                let base = slot * TILE14_B_LEN;
                let scale = (1i64 << self.t17_shift[ci]) as f64;
                for k in 0..nf {
                    let id = list[k] as usize;
                    let dv = if id < 8 { TILE14_DEFAULT[id] } else { 0 };
                    self.tile14_w[base + k] = ((dv as f64) * scale / 256.0)
                        .round()
                        .clamp(-(TILE14_CLAMP as f64), TILE14_CLAMP as f64)
                        as i32;
                }
            }
            return;
        }
        let prev = y - 1;
        let ring_idx = prev % self.fit_rows;
        let have_old = prev >= self.fit_rows;
        let ring_base_a = ring_idx * slots * TILE14_GA_LEN;
        let ring_base_b = ring_idx * slots * TILE14_B_LEN;
        let large = !self.small28;
        for slot in 0..slots {
            let off_a = ring_base_a + slot * TILE14_GA_LEN;
            let off_b = ring_base_b + slot * TILE14_B_LEN;
            let row_a = &mut self.tile14_row_a[slot];
            let row_b = &mut self.tile14_row_b[slot];
            let tot_a = &mut self.tile14_tot_a[slot];
            let tot_b = &mut self.tile14_tot_b[slot];
            let ring_a = &mut self.tile14_ring_a[off_a..off_a + TILE14_GA_LEN];
            let ring_b = &mut self.tile14_ring_b[off_b..off_b + TILE14_B_LEN];
            match slot % 3 {
                0 => tile14_roll_only::<24>(
                    row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                ),
                1 => tile14_roll_only::<26>(
                    row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                ),
                _ => if large {
                    tile14_roll_only::<35>(
                        row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                    )
                } else {
                    tile14_roll_only::<34>(
                        row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                    )
                },
            }
        }
        for slot in 0..slots {
            match slot % 3 {
                0 => self.tile14_solve_pool::<24>(slot, ring_base_a, ring_base_b),
                1 => self.tile14_solve_pool::<26>(slot, ring_base_a, ring_base_b),
                _ => if large {
                    self.tile14_solve_pool::<35>(slot, ring_base_a, ring_base_b)
                } else {
                    self.tile14_solve_pool::<34>(slot, ring_base_a, ring_base_b)
                },
            }
        }
    }

    #[inline]
    fn flat_rm_begin_byte(&mut self, x: usize, y: usize, c: usize) {
        if self.flat_rm_err_cur.is_empty() {
            return;
        }
        while self.flat_rm_err_y != y {
            if self.flat_rm_err_y != usize::MAX {
                std::mem::swap(&mut self.flat_rm_err_prev2, &mut self.flat_rm_err_prev);
                std::mem::swap(&mut self.flat_rm_err_prev, &mut self.flat_rm_err_cur);
                self.flat_rm_err_y += 1;
            } else {
                self.flat_rm_err_y = y;
            }
            self.flat_rm_err_cur.fill(0);
        }
        let lanes = self.layout_channels.max(1) as usize;
        let width = self.layout_width;
        const K: usize = 8;
        let step = lanes * K;
        let idx = (x * lanes + c) * K;
        const ZERO: [u8; 8] = [0; 8];
        let cur = self.flat_rm_err_cur.as_ptr();
        let prev = self.flat_rm_err_prev.as_ptr();
        let prev2 = self.flat_rm_err_prev2.as_ptr();
        let zero = ZERO.as_ptr();
        unsafe {
            let left = if x > 0 { cur.add(idx - step) } else { zero };
            let left2 = if x > 1 { cur.add(idx - 2 * step) } else { zero };
            let up = if y > 0 { prev.add(idx) } else { zero };
            let up_left = if y > 0 && x > 0 { prev.add(idx - step) } else { zero };
            let up_right = if y > 0 && x + 1 < width {
                prev.add(idx + step)
            } else {
                zero
            };
            let up2 = if y > 1 { prev2.add(idx) } else { zero };
            let prev_ch = if c > 0 && idx >= K { cur.add(idx - K) } else { zero };
            let mut bases = [0usize; 8];
            let mut masses = [0u32; 8];
            let mut preds = [0i32; 8];
            let cq = c & 3;
            const HIST_STRIDE: usize = 512;
            let cdf_ptr = self.flat_rm_cdf.as_ptr();
            macro_rules! rm_setup {
                ($a:expr) => {{
                    let a = $a;
                    let eavg = ((2 * *left.add(a) as u32
                        + 2 * *up.add(a) as u32
                        + *up_left.add(a) as u32
                        + *up_right.add(a) as u32
                        + *left2.add(a) as u32
                        + *up2.add(a) as u32)
                        >> 3) as usize;
                    let q = *FLAT_RM_Q.get_unchecked(eavg.min(255)) as usize;
                    let p = *prev_ch.add(a) as usize;
                    let mut bin = if p > eavg + 8 {
                        3
                    } else if p > eavg {
                        2
                    } else if p * 2 > eavg {
                        1
                    } else {
                        0
                    };
                    if a == 6 {
                        bin = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
                    }
                    let h = if a == 7 {
                        let bin3 = ((self.flat_tile_pred as u32 >> 4) & 7) as usize;
                        (q << 5) | (bin3 << 2) | (cq & 3)
                    } else {
                        (q << 4) | (bin << 2) | (cq & 3)
                    };
                    let base = (a * HIST_STRIDE + h) * FLAT_RM_ROW;
                    *bases.get_unchecked_mut(a) = base;
                    *masses.get_unchecked_mut(a) = *cdf_ptr.add(base + 256) as u32;
                    let pbyte = if a == 6 || a == 7 {
                        self.flat_tile_pred
                    } else if a == 5 {
                        self.flat_med_ref as i32
                    } else {
                        self.preds.get_unchecked(a).pred as i32
                    };
                    *preds.get_unchecked_mut(a) = pbyte;
                }};
            }
            rm_setup!(0);
            rm_setup!(1);
            rm_setup!(2);
            rm_setup!(3);
            rm_setup!(4);
            rm_setup!(5);
            rm_setup!(6);
            rm_setup!(7);
            self.flat_rm_base = bases;
            self.flat_rm_mass = masses;
            self.flat_rm_upper = [0; 8];
            self.flat_rm_preds = preds;
        }
    }

    /// Dedicated start-of-byte path for the flat-top5 profile.
    #[inline]
    fn start_byte_flat_top5(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        match c {
            0 => self.start_byte_flat_top5_impl::<0>(img, x, y, 0, aux),
            1 => self.start_byte_flat_top5_impl::<1>(img, x, y, 1, aux),
            2 => self.start_byte_flat_top5_impl::<2>(img, x, y, 2, aux),
            _ => self.start_byte_flat_top5_impl::<255>(img, x, y, c, aux),
        }
    }

    /// Channel-specialized dispatch for the fused/fast flat-top5 encode loop.
    #[inline(always)]
    pub fn start_byte_flat_full_c(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        self.start_byte_flat_top5(img, x, y, c, aux);
    }

    #[inline(never)]
    fn start_byte_flat_top5_impl<const C: usize>(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        let c = if C < 3 { C } else { c };
        self.flat_bin_table = if c & 1 == 0 {
            &FLAT_RES_BIN_CHROMA
        } else {
            &FLAT_RES_BIN_GREEN
        };
        self.cur_x = x as u32;
        self.cur_y = y as u32;
        self.cur_c = c as u8;
        self.flat_rm_bypass = false;
        if x == 0 && c == 0 {
            self.tile14_begin_row(y);
        }
        let f = Frame::new(img);
        let (xi, yi) = (x as isize, y as isize);
        let interior = f.shift == 0 && x >= 4 && y >= 4 && x + 2 < img.width as usize;
        let nb = if interior {
            f.neighbours_interior(x, y, c)
        } else {
            f.neighbours_generic(xi, yi, c)
        };
        let Neighbours {
            l,
            ll,
            lll,
            llll,
            u,
            uu,
            uuu,
            ul,
            ur,
            lul,
            uul,
            nne,
            uur,
        } = nb;
        if c == 0 {
            self.fill_source_cache(&f, x, y, interior, l);
        }
        let (pc_cur, pc_left) = if c > 0 {
            if interior {
                (
                    f.get_window(xi, yi, c - 1, true),
                    f.get_window(xi - 1, yi, c - 1, true),
                )
            } else {
                (f.get(xi, yi, c - 1), f.get(xi - 1, yi, c - 1))
            }
        } else {
            (l, ul)
        };
        let green_dd = if c == 1 {
            flat_s(pc_cur as i32 - pc_left as i32)
        } else {
            0
        };
        let (pc2_cur, pc2_left) = if c > 1 {
            if interior {
                (
                    f.get_window(xi, yi, c - 2, true),
                    f.get_window(xi - 1, yi, c - 2, true),
                )
            } else {
                (f.get(xi, yi, c - 2), f.get(xi - 1, yi, c - 2))
            }
        } else {
            (l, ul)
        };
        let sat_r = c == 1
            && x > 0
            && {
                let rr = self.src_cache.l & 255;
                rr == 0 || rr == 255
            };
        let chroma = c == 0 || c == 2;
        let all_eq = l == u && l == ul && l == ur;
        let med = if all_eq {
            l
        } else if chroma {
            let lw = l as i32;
            let uw = lw + flat_s(u as i32 - lw);
            let ulw = lw + flat_s(ul as i32 - lw);
            flat_b(flat_m(lw, uw, ulw)) as u32
        } else {
            med_predict(l, u, ul)
        };
        let dabs = |a: u32, b: u32| -> i32 {
            let d = if chroma {
                flat_s(a as i32 - b as i32)
            } else {
                a as i32 - b as i32
            };
            d.abs()
        };
        let (dh, dv) = if all_eq {
            (dabs(l, ll), dabs(l, uu) + dabs(l, nne))
        } else {
            (
                dabs(l, ll) + dabs(u, ul) + dabs(ur, u),
                dabs(l, ul) + dabs(u, uu) + dabs(ur, nne),
            )
        };
        let gap = if all_eq {
            l
        } else if dv - dh > 32 {
            l
        } else if dv - dh < -32 {
            u
        } else if chroma {
            let lw = l as i32;
            let uw = lw + flat_s(u as i32 - lw);
            let urw = lw + flat_s(ur as i32 - lw);
            let ulw = lw + flat_s(ul as i32 - lw);
            flat_b((lw + uw) / 2 + (urw - ulw) / 4) as u32
        } else {
            ((l as i32 + u as i32) / 2 + (ur as i32 - ul as i32) / 4).clamp(0, 255) as u32
        };
        let activity = if all_eq {
            0
        } else if chroma {
            flat_s(l as i32 - u as i32).unsigned_abs()
                + flat_s(u as i32 - ul as i32).unsigned_abs()
        } else {
            (l as i32 - u as i32).unsigned_abs() + (u as i32 - ul as i32).unsigned_abs()
        };
        let act = match activity {
            0..=3 => 0,
            4..=11 => 1,
            12..=31 => 2,
            _ => 3,
        };
        let transfer_act = if activity == 0 {
            0
        } else {
            (act + 1).min(3)
        };
        let dgrad = dv - dh;
        let orient = if dgrad > 32 {
            0u8
        } else if dgrad > 0 {
            1
        } else if dgrad > -32 {
            2
        } else {
            3
        };
        let plateau = if l != ll {
            0u8
        } else if ll != lll {
            1
        } else if lll != llll {
            2
        } else {
            3
        };
        self.flat_act = act as u8;
        self.flat_transfer_act = transfer_act as u8;
        self.flat_med_ref = med as u8;
        self.flat_orient = orient;
        self.flat_plateau = plateau;
        self.flat_dep = (activity == 0) as u8;
        self.flat_res_base = (c * 32 + transfer_act as usize) << 5;

        let v7_blue_interior = c == 2 && x > 0 && y > 0;
        let (b7_er, b7_eg, b7_med) = if v7_blue_interior {
            let med_raw = self.src_cache.med;
            (
                flat_b(pc2_cur as i32 + pc_cur as i32) - (med_raw & 0xff) as i32,
                pc_cur as i32 - ((med_raw >> 8) & 0xff) as i32,
                ((med_raw >> 16) & 0xff) as i32,
            )
        } else {
            (0, 0, 0)
        };
        let v13_blue_flat3 = v7_blue_interior
            && (((self.src_cache.l ^ self.src_cache.u)
                | (self.src_cache.l ^ self.src_cache.ul))
                & 0x00ff_0000)
                == 0;
        let v13_blue_flat4 = v13_blue_flat3
            && x + 1 < img.width as usize
            && (self.src_cache.l ^ self.src_cache.ur) & 0x00ff_0000 == 0;

        // Four active context models: slot 12 (cross-channel), slot 1
        // (left), slot 8 (2x2 quantised), slot 13 (two previous channels).
        let ch = c as u32 + 1;
        let salt = if aux == 0 && c < 3 {
            FLAT_BYTE_SALTS[c]
        } else {
            mix2(
                ch.wrapping_mul(0x9E37_79B1) ^ aux.wrapping_mul(0x85EB_CA77),
                0x5EED_1234,
            )
        };
        self.hashes[1] = if aux == 0 {
            0
        } else {
            mix2(mix2(salt, l), 0x02)
        };
        if c > 0 {
            let rsh = c.min(3) as u32 * 8;
            let raw_l = (self.src_cache.l >> rsh) & 0xff;
            let q = if c == 2 {
                (flat_s(pc_cur as i32 - pc2_cur as i32).clamp(-3, 3) + 4) as u32
            } else {
                (flat_s(pc_cur as i32 - pc_left as i32).clamp(-7, 7) + 8) as u32
            };
            self.hashes[8] = mix2(salt ^ 0xDDDD_EEEE, (q << 8) | raw_l);
        } else {
            let sh = c.min(3) as u32 * 8 + 4;
            let rl = (self.src_cache.l >> sh) & 15;
            let ru = (self.src_cache.u >> sh) & 15;
            let rul = (self.src_cache.ul >> sh) & 15;
            let rur = (self.src_cache.ur >> sh) & 15;
            let pair_a = Q4_PAIR_MIX[((rl << 4) | ru) as usize];
            let pair_b = Q4_PAIR_MIX[((rul << 4) | rur) as usize];
            let base_spatial = mix2(mix2(pair_a, pair_b), salt);
            self.hashes[8] = mix2(salt ^ 0xDDDD_EEEE, base_spatial);
        }
        // V21 unified directional cross-channel delta contexts (slots 4/5/7).
        let has_prev = c > 0;
        let (pdh, pdv, pdur) = if has_prev {
            let pch = c - 1;
            let pc_up = f.get(xi, yi - 1, pch) & 0xff;
            let pc_ur = f.get(xi + 1, yi - 1, pch) & 0xff;
            (
                flat_s(pc_cur as i32 - pc_left as i32) as u32,
                flat_s(pc_cur as i32 - pc_up as i32) as u32,
                flat_s(pc_cur as i32 - pc_ur as i32) as u32,
            )
        } else {
            (0, 0, 0)
        };
        let cur_dh = flat_s(l as i32 - ll as i32) as u32;
        let cur_dv = flat_s(u as i32 - uu as i32) as u32;
        if c >= 2 {
            self.hashes[4] = mix2(
                mix2(salt ^ 0x1111_0003, l),
                mix2(pdh, 0x1234 | 0x10000),
            );
        }
        if c > 0 {
            self.hashes[5] = mix2(
                mix2(salt ^ 0x1111_0004, u),
                mix2(pdv, 0x2345 | 0x10000),
            );
            self.hashes[7] = mix2(
                mix2(salt ^ 0x1111_0006, ur),
                mix2(pdur, 0x4567 | 0x10000),
            );
        }
        if c == 0 {
            let raw_r_up_hi = ((self.src_cache.u & 255) >> 4) as u32;
            self.hashes[5] = mix2(
                salt ^ 0x2222_0004,
                ((l as u32) << 12) | ((u as u32) << 4) | raw_r_up_hi,
            );
            let raw_g_l = (self.src_cache.l >> 8) & 255;
            self.hashes[4] = mix2(
                salt ^ 0x2222_0003,
                ((l as u32) << 16) | ((u as u32) << 8) | raw_g_l,
            );
            let key7 = (((l >> 4) as u32) << 12)
                | (((u >> 4) as u32) << 8)
                | (((ul >> 4) as u32) << 4)
                | ((ur >> 4) as u32);
            self.hashes[7] = mix2(salt ^ 0x2222_0006, key7);
        } else if c == 1 {
            self.hashes[4] = mix2(salt, (pc_cur << 8) | l);
        }
        let has_prev2 = c > 1;
        let (p2dh, p2dv, pdul) = if has_prev {
            let pch = c - 1;
            let pc_ul = f.get(xi - 1, yi - 1, pch) & 0xff;
            let (a, b) = if has_prev2 {
                let pch2 = c - 2;
                let p2c = pc2_cur & 0xff;
                let p2l = pc2_left & 0xff;
                let p2u = f.get(xi, yi - 1, pch2) & 0xff;
                (
                    flat_s(p2c as i32 - p2l as i32) as u32,
                    flat_s(p2c as i32 - p2u as i32) as u32,
                )
            } else {
                (0, 0)
            };
            (
                a,
                b,
                flat_s(pc_cur as i32 - pc_ul as i32) as u32,
            )
        } else {
            (0, 0, 0)
        };
        self.flat_ext_hashes[0] = if has_prev {
            mix2(
                mix2(salt ^ 0x1111_0001, l),
                mix2(
                    pdh | 0x10000,
                    if has_prev2 {
                        p2dh | 0x20000
                    } else {
                        0x30000
                    },
                ),
            )
        } else {
            mix2(salt ^ 0x2222_0001, (cur_dh << 8) | l)
        };
        self.flat_ext_hashes[1] = if has_prev {
            mix2(
                mix2(salt ^ 0x1111_0002, u),
                mix2(
                    pdv | 0x10000,
                    if has_prev2 {
                        p2dv | 0x20000
                    } else {
                        0x30000
                    },
                ),
            )
        } else {
            mix2(salt ^ 0x2222_0002, (cur_dv << 8) | u)
        };
        self.flat_ext_hashes[2] = if has_prev {
            mix2(mix2(salt ^ 0x1111_0005, ul), mix2(pdul, 0x3456 | 0x10000))
        } else {
            mix2(
                salt ^ 0x2222_0005,
                (cur_dh << 12) | (cur_dv << 4) | (l >> 4),
            )
        };
        self.flat_ctx1_byte = if c > 0 { pc_cur as u8 } else { l as u8 };
        if c == 0 {
            let key13 = ((l as u32) << 24)
                | ((u as u32) << 16)
                | ((ul as u32) << 8)
                | ur as u32;
            self.hashes[13] = mix2(salt, key13);
        } else if c == 2 {
            self.hashes[13] = mix2(salt, (pc2_cur << 8) | pc_cur);
        } else if c == 1 {
            if x > 0
                && y > 0
                && x + 1 < img.width as usize
                && activity == 0
                && !sat_r
            {
                let du = ur as i32 - l as i32;
                let q = (green_dd.clamp(-2, 2) + 2) as u32;
                let rel = if du == 0 {
                    0
                } else if (du ^ green_dd) < 0 {
                    1
                } else {
                    2
                };
                let key = (l << 5) | (q << 2) | rel;
                self.hashes[13] = mix2(salt ^ 0x6D2B_79F5, key);
            } else {
                let qd = grad8(green_dd);
                self.hashes[13] = mix2(mix2(salt, l), mix2(u, qd));
            }
        } else {
            let r0 = f.get(xi, yi, 0);
            let g = f.get(xi, yi, 1);
            self.hashes[13] = mix2(mix2(mix2(salt, r0), mix2(g, l)), 0x0e);
        }
        // V21 fifth context in the match input lane: previous channel's
        // raw-source 5-bit 2x2 neighbourhood (green is the previous raw
        // channel for red and blue, red for green).
        let c_eff = if c == 0 { 1 } else { c - 1 };
        let r5 = |p: u32, chn: usize| -> u32 {
            let sh = chn.min(3) as u32 * 8 + 3;
            (p >> sh) & 31
        };
        let rl5 = r5(self.src_cache.l, c_eff);
        let ru5 = r5(self.src_cache.u, c_eff);
        let rul5 = r5(self.src_cache.ul, c_eff);
        let rur5 = r5(self.src_cache.ur, c_eff);
        let key5 = rl5 | (ru5 << 5) | (rul5 << 10) | (rur5 << 15);
        self.flat_ctx5_hash = mix2(salt ^ 0x51A7_000B, key5);
        let pb = 1u32;
        let ps = unsafe { *self.salts.get_unchecked(pb as usize) };
        let left_b = if c > 0 { pc_cur as u32 } else { l as u32 };
        let raw = ((c.min(3) as u32) << 16) | (pb << 8) | left_b;
        let masks = self.flat_masks.as_ptr();
        unsafe {
            let ct = self.flat_ct.as_ref().unwrap_unchecked();
            ct[0].prefetch_premasked((raw as usize) & *masks);
            for a in 1..self.n_active_ctx {
                let slot = *self.active_ctx.get_unchecked(a) as usize;
                let idx = (*self.hashes.get_unchecked(slot) ^ ps) as usize
                    & *masks.add(a);
                ct.get_unchecked(a).prefetch_premasked(idx);
            }
            if let Some(c5) = self.flat_c5_16.as_ref() {
                let idx5 = (self.flat_ctx5_hash ^ ps) as usize & c5.mask();
                c5.prefetch_premasked(idx5);
            }
        }
        // Five byte predictors into contiguous slots 0..4.
        let c8 = |v: i32| v.clamp(0, 255) as u32;
        let l32 = l as i32;
        let u32 = u as i32;
        let ul32 = ul as i32;
        let ur32 = ur as i32;
        let ll32 = ll as i32;
        let out = |v: i32| -> u32 {
            if chroma {
                flat_b(v) as u32
            } else {
                flat_c(v) as u32
            }
        };
        let unwrap = |raw: u32| -> i32 {
            if chroma {
                l32 + flat_s(raw as i32 - l32)
            } else {
                raw as i32
            }
        };
        let lw = l32;
        let uw = unwrap(u);
        let ulw = unwrap(ul);
        let urw = unwrap(ur);
        let llw = unwrap(ll);
        let uuw = unwrap(uu);
        let (sp_h, sp_v, sp_d) = (2 * lw - llw, 2 * uw - uuw, urw - ulw);
        let p0 = out((31 * sp_h + sp_v) / 32 + 11 * sp_d / 32);
        let qmin = lw.min(uw).min(ulw).min(urw);
        let qmax = lw.max(uw).max(ulw).max(urw);
        let qmid = lw + uw + ulw + urw - qmin - qmax;
        let p1 = out(qmid / 2 + sp_d / 2);
        self.preds[0].set(p0);
        self.preds[1].set_rel(p1);
        let mut p16 = if c < 3 && x >= 2 && y >= 2 {
            if all_eq {
                l
            } else {
                let lu = lw;
                let uu_w = uw;
                let ul_w = ulw;
                let ur_w = urw;
                let ll_w = llw;
                let uuu_w2 = uuw;
                let lul_w = unwrap(lul);
                let uul_w = unwrap(uul);
                let nne_w = unwrap(nne);
                let uur_w = unwrap(uur);
                let nw2 = if interior {
                    let chn = img.channels as usize;
                    let idx = ((y - 2) * img.width as usize + (x - 2)) * chn + c;
                    unsafe { *img.samples.get_unchecked(idx) as u32 }
                } else {
                    f.get(xi - 2, yi - 2, c)
                };
                let nw2_w = unwrap(nw2);
                let cl = 3 * ((lu - ll_w).abs() + (uu_w - ul_w).abs());
                let cu = 3 * ((uu_w - uuu_w2).abs() + (lu - ul_w).abs());
                let cul = 2
                    * ((ul_w - nw2_w).abs() + (uu_w - uul_w).abs() + (lu - lul_w).abs());
                let cur = 2 * ((ur_w - uur_w).abs() + (uu_w - nne_w).abs() + (lu - uu_w).abs());
                let mut best = lu;
                let mut best_cost = cl;
                if cu < best_cost {
                    best_cost = cu;
                    best = uu_w;
                }
                if cul < best_cost {
                    best_cost = cul;
                    best = ul_w;
                }
                if cur < best_cost {
                    best = ur_w;
                }
                out(best)
            }
        } else if all_eq {
            l
        } else if dv - dh > 12 {
            l
        } else if dh - dv > 12 {
            u
        } else if chroma {
            flat_b(l32 + flat_s(u32 - l32) / 2 + flat_s(ur32 - ul32) / 4) as u32
        } else {
            c8((l32 + u32) / 2 + (ur32 - ul32) / 4)
        };
        let cc_horiz = if c > 0 {
            l.wrapping_add(pc_cur).wrapping_sub(pc_left) & 255
        } else {
            flat_b(l32 + flat_s(l32 - ll32) / 2) as u32
        };
        let mut blue_eg = 0i32;
        let mut blue_red_only = false;
        let mut p9a_bank_hit = false;
        let p21 = if c == 2 && x > 0 && y > 0 {
            let g0 = pc_cur as i32;
            let d0 = pc2_cur as i32;
            let (er, blue_med, eg) = if v7_blue_interior {
                (b7_er, b7_med, b7_eg)
            } else {
                (
                    flat_b(d0 + g0) - (self.src_cache.med & 0xff) as i32,
                    ((self.src_cache.med >> 16) & 0xff) as i32,
                    g0 - ((self.src_cache.med >> 8) & 0xff) as i32,
                )
            };
            let mut e = er;
            blue_eg = eg;
            blue_red_only = eg == 0 && er != 0 && activity != 0;
            if v13_blue_flat3 && activity != 0 {
                e = 0;
            }
            let blue = flat_c(blue_med + e.clamp(-16, 16));
            flat_b(blue - g0) as u32
        } else if c == 1 {
            let mut p = l.wrapping_add(pc_left).wrapping_sub(pc_cur) & 255;
            if x > 0 && y > 0 && !sat_r {
                let ru = self.src_cache.u & 255;
                if ru == 0 || ru == 255 {
                    let cand = ru.wrapping_sub(pc_cur) & 255;
                    if (cand as i32 - u as i32).abs() <= 3 {
                        p = cand;
                        p9a_bank_hit = true;
                    }
                }
            }
            p
        } else if c == 2 {
            l.wrapping_add(pc_left).wrapping_sub(pc_cur) & 255
        } else {
            cc_horiz
        };
        if c == 2
            && x > 0
            && y > 0
            && activity == 0
            && p16 == l
        {
            if blue_eg != 0 {
                p16 = flat_b(l32 - blue_eg.signum()) as u32;
            } else if ur != l && x + 1 < img.width as usize {
                p16 = flat_b(l32 + flat_s(ur32 - l32).signum()) as u32;
            }
        }
        if c == 2
            && x > 0
            && y > 0
            && activity != 0
            && b7_eg.abs() == 1
            && b7_er != 0
            && (b7_er - b7_eg).abs() <= 3
            && (p16 == p0 || p16 == gap)
        {
            p16 = flat_b(b7_med - pc_cur as i32) as u32;
        }
        if c == 1
            && x > 0
            && y > 0
            && !sat_r
            && activity == 0
            && p16 == l
        {
            if green_dd.abs() >= 2 {
                p16 = c8(l32 + green_dd.signum()) as u32;
            }
        }
        let up_prev = |pch: usize| -> i32 {
            if interior {
                let chn = img.channels as usize;
                let idx = ((y - 1) * img.width as usize + x) * chn + pch;
                unsafe { *img.samples.get_unchecked(idx) as i32 }
            } else {
                f.get(xi, yi - 1, pch) as i32
            }
        };
        let p2_value = if c == 2 {
            let pch = c - 1;
            let pc_up = up_prev(pch);
            let pdv = pc_cur as i32 - pc_up;
            let pdh = pc_cur as i32 - pc_left as i32;
            let vpred = l32 + flat_s(u32 - l32) - pdv;
            let hpred = l32 - pdh;
            out((vpred + 7 * hpred + 4 * l32) / 12)
        } else {
            p16
        };
        self.preds[2].set_rel(p2_value);
        self.preds[3].set_rel(p21);
        let old23 = if chroma {
            flat_b(u32 + 3 * flat_s(l32 - ul32) / 4) as u32
        } else {
            c8(u32 + 3 * (l32 - ul32) / 4)
        };
        let p10a_apply = x > 0
            && y > 0
            && x + 1 < img.width as usize
            && c < 2
            && activity == 0
            && ur != l;
        let p10a_p = if p10a_apply {
            let delta = if c == 0 {
                flat_s(ur32 - l32)
            } else {
                ur32 - l32
            };
            out(l32 + delta.signum()) as u32
        } else {
            old23
        };
        let p11a_apply = c == 0
            && x >= 2
            && y >= 2
            && x + 1 < img.width as usize
            && activity == 0
            && ur == l
            && ll != l;
        let p11a_p = if p11a_apply {
            flat_b(l32 + flat_s(ll32 - l32).signum()) as u32
        } else {
            0
        };
        let mut left_exact = false;
        let mut best_cost_out = 255i32;
        let p23 = if c == 2 && x > 0 && y > 0 && x + 1 < img.width as usize {
            let g0 = pc_cur as i32;
            let d0 = pc2_cur as i32;
            let (g_l, d_l) = (pc_left as i32, pc2_left as i32);
            if g0 == g_l && d0 == d_l {
                left_exact = true;
                best_cost_out = 0;
                l
            } else {
                let (g_u, g_ur, g_ul, d_u, d_ur, d_ul) = if interior {
                    let chn = img.channels as usize;
                    let row = ((y - 1) * img.width as usize + x) * chn;
                    unsafe {
                        let p = img.samples.as_ptr().add(row);
                        (
                            *p.add(1) as i32,
                            *p.add(chn + 1) as i32,
                            *p.sub(chn).add(1) as i32,
                            *p as i32,
                            *p.add(chn) as i32,
                            *p.sub(chn) as i32,
                        )
                    }
                } else {
                    (
                        f.get(xi, yi - 1, 1) as i32,
                        f.get(xi + 1, yi - 1, 1) as i32,
                        f.get(xi - 1, yi - 1, 1) as i32,
                        f.get(xi, yi - 1, 0) as i32,
                        f.get(xi + 1, yi - 1, 0) as i32,
                        f.get(xi - 1, yi - 1, 0) as i32,
                    )
                };
                let (wg, wd) = (1, 1);
                let mut best = l;
                let mut best_cost =
                    wg * (g0 - g_l).abs() + wd * flat_s(d0 - d_l).abs();
                let cost = wg * (g0 - g_u).abs() + wd * flat_s(d0 - d_u).abs();
                if cost < best_cost {
                    best_cost = cost;
                    best = u;
                }
                let cost = wg * (g0 - g_ur).abs() + wd * flat_s(d0 - d_ur).abs();
                if cost < best_cost {
                    best_cost = cost;
                    best = ur;
                }
                let cost = wg * (g0 - g_ul).abs() + wd * flat_s(d0 - d_ul).abs();
                if cost < best_cost {
                    best_cost = cost;
                    best = ul;
                }
                best_cost_out = best_cost;
                best
            }
        } else if p10a_apply {
            p10a_p
        } else if p11a_apply {
            p11a_p
        } else {
            old23
        };
        let blue_exact = left_exact || best_cost_out <= 2;
        let p4_value = if c == 1 {
            let pch = c - 1;
            let pc_up = up_prev(pch);
            let pdv = flat_s(pc_cur as i32 - pc_up);
            out(l32 + flat_s(u32 - l32) - pdv)
        } else if c == 0 {
            let ph = 3 * lw - 3 * llw + unwrap(lll);
            let pv = 3 * uw - 3 * uuw + unwrap(uuu);
            let hv = (sp_h + sp_v) / 2;
            let so = (ph + pv) / 2;
            out(((32 - 8) * hv + 8 * so) / 32 + 4 * sp_d / 32)
        } else {
            p23
        };
        self.preds[4].set_rel(p4_value);
        let mut lane3_off = 0usize;
        let mut lane3_mask = 0i32;
        const BANK: u16 = 1 << 11;
        if sat_r {
            self.preds[3].conf_lo = p21 as u16 | BANK;
            lane3_off = 3;
            lane3_mask = -1;
        }
        if p9a_bank_hit && !sat_r {
            self.preds[3].conf_lo = p21 as u16 | BANK;
            lane3_off = 3;
            lane3_mask = -1;
        }
        if blue_exact && c == 2 {
            self.preds[4].conf_lo = p23 as u16 | BANK;
            if lane3_mask == 0 {
                lane3_off = 4;
            }
            lane3_mask = -1;
        }
        if p10a_apply {
            self.preds[4].conf_lo = p23 as u16 | BANK;
        }
        if x > 0 && y > 0 && c < 3 && activity == 0 {
            if p0 == l {
                self.preds[0].conf_lo = p0 as u16 | BANK;
            }
            if gap == l {
                self.preds[1].conf_lo = gap as u16 | BANK;
            }
            if p16 == l {
                self.preds[2].conf_lo = p16 as u16 | BANK;
            }
        }
        self.flat_lane3_off = lane3_off;
        self.flat_lane3_mask = lane3_mask;
        unsafe {
            for e in 0..5usize {
                let pe = self.preds.get_unchecked(e);
                pe.prefetch_conf(pe.conf_lo as usize);
            }
        }

        self.ch = c.min(3);
        let res_act = self.flat_act as usize;
        self.flat_rescue_base = (self.ch * 32 + res_act) << 5;
        let res_act_transfer = self.flat_transfer_act as usize;
        self.flat_rescue_base_transfer = (self.ch * 32 + res_act_transfer) << 5;
        let gate_state = if aux == 0 {
            let raw_high = if img.channels >= 3 {
                self.src_cache.raw_high
            } else {
                activity >= 12
            };
            let t_high = act >= 2;
            match (t_high, raw_high) {
                (false, false) => 0,
                (true, false) => 1,
                (false, true) => 2,
                (true, true) => 3,
            }
        } else {
            act
        };
        {
            let ch_t = c.min(2);
            let tx = x / TILE14_STRIDE;
            let slot = tx * 3 + ch_t;
            let nf = match ch_t {
                0 => 18,
                1 => 21,
                _ => 26,
            };
            let mut allf = [0i32; 32];
            allf[0] = flat_s(u as i32 - l32);
            allf[1] = flat_s(ul as i32 - l32);
            allf[2] = flat_s(ur as i32 - l32);
            allf[3] = flat_s(ll as i32 - l32);
            allf[4] = flat_s(uu as i32 - l32);
            allf[8] = flat_s(uuu as i32 - l32);
            allf[9] = flat_s(lll as i32 - l32);
            allf[13] = flat_s(nne as i32 - l32);
            allf[14] = flat_s(uur as i32 - l32);
            allf[15] = flat_s(lul as i32 - l32);
            let raw_gu = ((self.src_cache.u >> 8) & 255) as i32;
            let raw_gl = ((self.src_cache.l >> 8) & 255) as i32;
            let raw_gul = ((self.src_cache.ul >> 8) & 255) as i32;
            let raw_gur = ((self.src_cache.ur >> 8) & 255) as i32;
            let raw_guu = if y >= 2 { f.get(xi, yi - 2, 1) as i32 } else { 0 };
            allf[16] = flat_s(raw_gu - raw_gl);
            allf[18] = flat_s(raw_gul - raw_gl);
            allf[19] = flat_s(raw_gur - raw_gl);
            allf[20] = flat_s(raw_guu - raw_gl);
            if c > 0 {
                let pc_up = up_prev(c - 1);
                allf[5] = flat_s(pc_cur as i32 - pc_left as i32);
                allf[6] = flat_s(pc_left as i32 - l32);
                allf[7] = flat_s(pc_cur as i32 - pc_up);
                let pch = c - 1;
                let pc_ul = if y > 0 && x > 0 { f.get(xi - 1, yi - 1, pch) as i32 } else { 0 };
                let pc_ll = if x >= 2 { f.get(xi - 2, yi, pch) as i32 } else { 0 };
                let pc_uu = if y >= 2 { f.get(xi, yi - 2, pch) as i32 } else { 0 };
                allf[26] = flat_s(pc_left as i32 - pc_ul);
                allf[27] = flat_s(pc_up - pc_ul);
                allf[28] = flat_s(pc_left as i32 - pc_ll);
                allf[29] = flat_s(pc_up - pc_uu);
            }
            if c > 1 {
                let pc2_up = up_prev(c - 2);
                allf[10] = flat_s(pc2_cur as i32 - pc2_left as i32);
                allf[11] = flat_s(pc2_left as i32 - l32);
                allf[12] = flat_s(pc2_cur as i32 - pc2_up);
                let p2 = c - 2;
                let p2_ul = if y > 0 && x > 0 { f.get(xi - 1, yi - 1, p2) as i32 } else { 0 };
                let p2_up = if y > 0 { f.get(xi, yi - 1, p2) as i32 } else { 0 };
                allf[30] = flat_s(pc2_left as i32 - p2_ul);
                allf[31] = flat_s(p2_up - p2_ul);
            }
            if c < 2 {
                let c2l = ((((self.src_cache.l >> 16) & 255)
                    - ((self.src_cache.l >> 8) & 255)) as i32) & 255;
                let c2u = ((((self.src_cache.u >> 16) & 255)
                    - ((self.src_cache.u >> 8) & 255)) as i32) & 255;
                let c2ul = ((((self.src_cache.ul >> 16) & 255)
                    - ((self.src_cache.ul >> 8) & 255)) as i32) & 255;
                let c2ur = ((((self.src_cache.ur >> 16) & 255)
                    - ((self.src_cache.ur >> 8) & 255)) as i32) & 255;
                let c2ll = if x >= 2 { f.get(xi - 2, yi, 2) as i32 } else { 0 };
                allf[17] = flat_s(c2l - c2u);
                allf[21] = flat_s(c2ul - c2l);
                allf[22] = flat_s(c2ur - c2l);
                allf[23] = flat_s(c2ll - c2l);
            }
            if c < 3 {
                unsafe {
                    let fp = self.tile14_cur_feat.as_mut_ptr();
                    match ch_t {
                            0 => {
                                *fp.add(0) = allf[0];
                                *fp.add(1) = allf[1];
                                *fp.add(2) = allf[2];
                                *fp.add(3) = allf[3];
                                *fp.add(4) = allf[4];
                                *fp.add(5) = allf[8];
                                *fp.add(6) = allf[9];
                                *fp.add(7) = allf[13];
                                *fp.add(8) = allf[14];
                                *fp.add(9) = allf[15];
                                *fp.add(10) = allf[16];
                                *fp.add(11) = allf[18];
                                *fp.add(12) = allf[19];
                                *fp.add(13) = allf[20];
                                *fp.add(14) = allf[17];
                                *fp.add(15) = allf[21];
                                *fp.add(16) = allf[22];
                                *fp.add(17) = allf[23];
                                *fp.add(18) = 0;
                                *fp.add(19) = 0;
                                *fp.add(20) = 0;
                                *fp.add(21) = 0;
                                *fp.add(22) = 0;
                                *fp.add(23) = 0;
                                *fp.add(24) = 0;
                                *fp.add(25) = 0;
                                *fp.add(26) = 0;
                                *fp.add(27) = 0;
                                *fp.add(28) = 0;
                                *fp.add(29) = 0;
                                *fp.add(30) = 0;
                                *fp.add(31) = 0;
                                *fp.add(32) = 0;
                                *fp.add(33) = 0;
                                *fp.add(34) = 0;
                                *fp.add(35) = 0;
                            }
                            1 => {
                                *fp.add(0) = allf[0];
                                *fp.add(1) = allf[1];
                                *fp.add(2) = allf[2];
                                *fp.add(3) = allf[3];
                                *fp.add(4) = allf[4];
                                *fp.add(5) = allf[8];
                                *fp.add(6) = allf[9];
                                *fp.add(7) = allf[13];
                                *fp.add(8) = allf[14];
                                *fp.add(9) = allf[15];
                                *fp.add(10) = allf[5];
                                *fp.add(11) = allf[6];
                                *fp.add(12) = allf[7];
                                *fp.add(13) = allf[26];
                                *fp.add(14) = allf[27];
                                *fp.add(15) = allf[28];
                                *fp.add(16) = allf[29];
                                *fp.add(17) = allf[17];
                                *fp.add(18) = allf[21];
                                *fp.add(19) = allf[22];
                                *fp.add(20) = allf[23];
                                *fp.add(21) = 0;
                                *fp.add(22) = 0;
                                *fp.add(23) = 0;
                                *fp.add(24) = 0;
                                *fp.add(25) = 0;
                                *fp.add(26) = 0;
                                *fp.add(27) = 0;
                                *fp.add(28) = 0;
                                *fp.add(29) = 0;
                                *fp.add(30) = 0;
                                *fp.add(31) = 0;
                                *fp.add(32) = 0;
                                *fp.add(33) = 0;
                                *fp.add(34) = 0;
                                *fp.add(35) = 0;
                            }
                            _ => {
                                *fp.add(0) = allf[0];
                                *fp.add(1) = allf[1];
                                *fp.add(2) = allf[2];
                                *fp.add(3) = allf[3];
                                *fp.add(4) = allf[4];
                                *fp.add(5) = allf[8];
                                *fp.add(6) = allf[9];
                                *fp.add(7) = allf[13];
                                *fp.add(8) = allf[14];
                                *fp.add(9) = allf[15];
                                *fp.add(10) = allf[5];
                                *fp.add(11) = allf[6];
                                *fp.add(12) = allf[7];
                                *fp.add(13) = allf[10];
                                *fp.add(14) = allf[11];
                                *fp.add(15) = allf[12];
                                *fp.add(16) = allf[16];
                                *fp.add(17) = allf[18];
                                *fp.add(18) = allf[19];
                                *fp.add(19) = allf[20];
                                *fp.add(20) = allf[26];
                                *fp.add(21) = allf[27];
                                *fp.add(22) = allf[28];
                                *fp.add(23) = allf[29];
                                *fp.add(24) = allf[30];
                                *fp.add(25) = allf[31];
                                *fp.add(26) = 0;
                                *fp.add(27) = 0;
                                *fp.add(28) = 0;
                                *fp.add(29) = 0;
                                *fp.add(30) = 0;
                                *fp.add(31) = 0;
                                *fp.add(32) = 0;
                                *fp.add(33) = 0;
                                *fp.add(34) = 0;
                                *fp.add(35) = 0;
                            }
                        }

                }
                let mut nfe = nf;
                {
                    if ch_t == 0 {
                        let raw_gll = if x >= 2 { f.get(xi - 2, yi, 1) as i32 } else { 0 };
                        let raw_glul = if x >= 2 && y > 0 { f.get(xi - 2, yi - 1, 1) as i32 } else { 0 };
                        let raw_guul = if x > 0 && y >= 2 { f.get(xi - 1, yi - 2, 1) as i32 } else { 0 };
                        self.tile14_cur_feat[nf] = flat_s(raw_gll - raw_gl);
                        self.tile14_cur_feat[nf + 1] = flat_s(raw_glul - raw_gl);
                        self.tile14_cur_feat[nf + 2] = flat_s(raw_guul - raw_gl);
                        nfe = nf + 3;
                    } else if ch_t == 1 {
                        self.tile14_cur_feat[nf] = flat_s(uul as i32 - l32);
                        nfe = nf + 1;
                    } else {
                        let p2 = c - 2;
                        let p2_up = up_prev(p2);
                        let p2_ll = if x >= 2 { f.get(xi - 2, yi, p2) as i32 } else { 0 };
                        let p2_uu = if y >= 2 { f.get(xi, yi - 2, p2) as i32 } else { 0 };
                        self.tile14_cur_feat[nf] = flat_s(pc2_left as i32 - p2_ll);
                        self.tile14_cur_feat[nf + 1] = flat_s(p2_up - p2_uu);
                        nfe = nf + 2;
                    }
                }
                {
                    if ch_t == 0 {
                        let raw_g_l = if x > 0 { f.get(xi - 1, yi, 1) as i32 } else { 0 };
                        let c2_lx = if x > 0 { f.get(xi - 1, yi, 2) as i32 } else { 0 };
                        let c2_lul = if x >= 2 && y > 0 { f.get(xi - 2, yi - 1, 2) as i32 } else { 0 };
                        self.tile14_cur_feat[nfe] = flat_s(raw_g_l - l32);
                        self.tile14_cur_feat[nfe + 1] = flat_s(uul as i32 - l32);
                        self.tile14_cur_feat[nfe + 2] = flat_s(c2_lul - c2_lx);
                        nfe += 3;
                    } else if ch_t == 1 {
                        let pc_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                        let pc_ur = if y > 0 && x + 1 < img.width as usize {
                            f.get(xi + 1, yi - 1, 0) as i32
                        } else { 0 };
                        let pc_lul = if x >= 2 && y > 0 {
                            f.get(xi - 2, yi - 1, 0) as i32
                        } else { 0 };
                        let c2_lx = if x > 0 { f.get(xi - 1, yi, 2) as i32 } else { 0 };
                        let c2_lul = if x >= 2 && y > 0 { f.get(xi - 2, yi - 1, 2) as i32 } else { 0 };
                        self.tile14_cur_feat[nfe] = flat_s(pc_ur - pc_l);
                        self.tile14_cur_feat[nfe + 1] = flat_s(pc_lul - pc_l);
                        self.tile14_cur_feat[nfe + 2] = flat_s(c2_lul - c2_lx);
                        nfe += 3;
                    }
                }
                {
                    if ch_t == 1 {
                        let pc_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                        let pc_lll = if x >= 3 { f.get(xi - 3, yi, 0) as i32 } else { 0 };
                        self.tile14_cur_feat[nfe] = flat_s(pc_lll - pc_l);
                        nfe += 1;
                    } else if ch_t == 2 {
                        let g_l = if x > 0 { f.get(xi - 1, yi, 1) as i32 } else { 0 };
                        let g_lll = if x >= 3 { f.get(xi - 3, yi, 1) as i32 } else { 0 };
                        self.tile14_cur_feat[nfe] = flat_s(g_lll - g_l);
                        nfe += 1;
                        let rmin_g_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                        let rmin_g_lul = if x >= 2 && y > 0 {
                            f.get(xi - 2, yi - 1, 0) as i32
                        } else { 0 };
                        let rmin_g_ur = if y > 0 && x + 1 < img.width as usize {
                            f.get(xi + 1, yi - 1, 0) as i32
                        } else { 0 };
                        self.tile14_cur_feat[nfe] = flat_s(rmin_g_lul - rmin_g_l);
                        self.tile14_cur_feat[nfe + 1] = flat_s(rmin_g_ur - rmin_g_l);
                        nfe += 2;
                    }
                }
                if ch_t == 2 {
                    self.tile14_cur_feat[nfe] = flat_s(uul as i32 - l32);
                    nfe += 1;
                }
                if ch_t == 2 {
                    let p2_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                    let p2_ur = if y > 0 && x + 1 < img.width as usize {
                        f.get(xi + 1, yi - 1, 0) as i32
                    } else { 0 };
                    let p2_uu = if y >= 2 { f.get(xi, yi - 2, 0) as i32 } else { 0 };
                    self.tile14_cur_feat[nfe] = flat_s(p2_ur - p2_l);
                    self.tile14_cur_feat[nfe + 1] = flat_s(p2_uu - p2_l);
                    nfe += 2;
                }
                if !self.small28 && ch_t == 2 {
                    let p2_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                    let p2_lll = if x >= 3 { f.get(xi - 3, yi, 0) as i32 } else { 0 };
                    self.tile14_cur_feat[nfe] = flat_s(p2_lll - p2_l);
                    nfe += 1;
                }
                let wp = unsafe { self.tile14_w.as_ptr().add(slot * TILE14_B_LEN) };
                let dot = if !self.small28 {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<35>(wp, &self.tile14_cur_feat),
                    }
                } else {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<34>(wp, &self.tile14_cur_feat),
                    }
                };
                let sh = self.t17_shift[ch_t];
                self.flat_tile_pred =
                    out(l32 + ((dot + (1 << (sh - 1))) >> sh)) as i32;
                self.tile14_cur_t = l32;
                self.tile14_cur_slot = slot;
                self.tile14_cur_nf = nfe;
            } else {
                self.flat_tile_pred = l32;
                self.tile14_cur_nf = 0;
            }
        }
        self.left_byte = l as u8;
        self.direct_index = aux == 0;
        self.med_q = med >> 4;
        let gate_ps = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
        self.pred_state = gate_ps;
        self.sel_base = (self.ch * 4 + gate_state) * 4 + self.pred_state;
        self.mix_gate = self.sel_base * 8;
        {
            let act_u = self.flat_act as usize;
            let dep0 = self.flat_dep as usize;
            let mut code = act_u * 2 + dep0;
            if c == 2 && code == 0 && blue_red_only {
                code = 3;
            }
            if c == 2 && code == 1 && blue_eg != 0 {
                code = 7;
            }
            if c == 1 && sat_r {
                // V5 green saturation mixer2 routing: 0->5, 2/3->7.
                if code == 0 {
                    code = 5;
                } else if code == 2 || code == 3 {
                    code = 7;
                }
            }
            self.flat_sel2_code = code as u8;
            let act_sel = code >> 1;
            let dep_sel = code & 1;
            let gs = (self.sel_base >> 2) & 3;
            let pst = self.sel_base & 3;
            let mut orient_sel = self.flat_orient as usize;
            if c == 1 && code == 0 && self.flat_blue_route != 0 {
                orient_sel = if self.flat_blue_route == 1 { 0 } else { 3 };
            }
            if c == 1
                && x > 0
                && y > 0
                && ((code == 0 && self.flat_blue_route == 0) || code == 3)
            {
                let sc = &self.src_cache;
                let flat3 = ((sc.l ^ sc.u) | (sc.l ^ sc.ul)) & 255 == 0;
                let flat4 = flat3 && x + 1 < img.width as usize && (sc.l ^ sc.ur) & 255 == 0;
                orient_sel = if flat4 { 0 } else if flat3 { 3 } else { 1 + (dgrad <= 0) as usize };
            }
            if c == 1
                && x > 0
                && y > 0
                && x + 1 < img.width as usize
                && code == 1
                && !sat_r
            {
                let du = ur as i32 - l as i32;
                orient_sel = if green_dd == 0 {
                    0
                } else if du == 0 {
                    1
                } else if (du ^ green_dd) < 0 {
                    2
                } else {
                    3
                };
            }
            if v7_blue_interior && code == 0 && best_cost_out == 0 {
                orient_sel = if left_exact { 0 } else { 3 };
            }
            if v7_blue_interior && code == 1 && b7_eg == 0 && b7_er != 0 {
                orient_sel = 3;
            }
            if v7_blue_interior && code == 7 {
                if b7_er == 0 {
                    orient_sel = 0;
                } else if b7_er == b7_eg {
                    orient_sel = 3;
                }
            }
            if v7_blue_interior && code == 2 {
                orient_sel = if best_cost_out == 0 {
                    0
                } else if best_cost_out == 1 {
                    3
                } else {
                    1 + (dgrad <= 0) as usize
                };
            }
            if v7_blue_interior && code == 3 {
                orient_sel = if v13_blue_flat4 {
                    0
                } else if v13_blue_flat3 {
                    3
                } else {
                    1 + (dgrad <= 0) as usize
                };
            }
            self.sel2_base =
                ((((self.ch * 16 + (self.med_q as usize & 15)) * 4 + act_sel) * 4
                    + orient_sel)
                    * 2
                    + dep_sel)
                    * 8;
            self.sel3_base = (self.ch * 16 + ((self.left_byte as usize) >> 4)) * 8;
            self.out_fine_base = ((((self.ch * 4 + gs) * 4 + act_u) * 4
                + self.flat_plateau as usize)
                * 4
                + pst)
                * 8;
            self.out_coarse_base = (self.ch * 4 + 1) * 512;
        }
        if self.layout_channels == 3 {
            let raw_r_l = self.src_cache.l & 255;
            let gidx: usize = if raw_r_l == 0 {
                0
            } else if raw_r_l >= 128 {
                1
            } else {
                2
            };
            let (om, o2, o3, oo, oc) = if c == 0 {
                (gidx * 128, gidx * 4096, gidx * 128, gidx * 2048, 0)
            } else {
                (256, 8192, 256, 4096, 4096)
            };
            self.mix_gate += om;
            self.sel2_base += o2;
            self.sel3_base += o3;
            self.out_fine_base += oo;
            self.out_coarse_base += oc;
        }
        self.flat_rm_begin_byte(x, y, c);
        for a in 0..self.n_active_ctx {
            let slot = self.active_ctx[a] as usize;
            self.dense_hashes[a] = self.hashes[slot];
        }
        self.flat_res_pbyte = self.flat_tile_pred as u8;
        self.prefix = 1;
        self.bitpos = 0;
    }

    /// Lightweight start for a byte whose eight bits are fully recovered by
    /// the joint-plateau shortcut. Only the match-model byte boundary is
    /// advanced; the next ordinary start_byte recomputes all prediction state.
    #[inline]
    pub fn start_bypass_byte(&mut self, x: usize, y: usize, c: usize) {
        self.cur_x = x as u32;
        self.cur_y = y as u32;
        self.cur_c = c as u8;
    }

    /// Lightweight start for a bypassed red byte: preserve the match-model
    /// byte boundary and the source-domain cache required by the following
    /// green/blue bytes of the same pixel.
    #[inline]
    pub fn start_bypass_red_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        self.cur_x = x as u32;
        self.cur_y = y as u32;
        self.cur_c = c as u8;
        let f = Frame::new(img);
        let xi = x as isize;
        let yi = y as isize;
        let interior =
            f.shift == 0 && x >= 4 && y >= 4 && x + 2 < img.width as usize;
        let l = if x > 0 {
            if interior {
                f.get_window(xi - 1, yi, c, true)
            } else {
                f.get(xi - 1, yi, c)
            }
        } else {
            0
        };
        self.fill_source_cache(&f, x, y, interior, l);
    }

    /// Prepare to code one byte of the sample at (x, y, channel `c`).
    /// `aux` is 0 for 8 bit images / the high byte of 16 bit images, and
    /// `2*high_byte + 1` for the low byte of a 16 bit sample.
    #[inline]
    pub fn start_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize, aux: u32) {
        self.start_byte_flat_top5(img, x, y, c, aux);
    }
    #[inline(always)]
    fn stretch_p(&self, p: i32) -> i32 {
        debug_assert!((0..4096).contains(&p));
        // SAFETY: callers pass a 12-bit probability from a probability table.
        unsafe { *self.stretch_tbl.get_unchecked(p as usize) as i32 }
    }

    #[inline]
    fn predict_flat_top5(&mut self) -> i32 {
        let bitpos = self.bitpos;
        let prefix = self.prefix;
        let prefix_byte = prefix & 255;
        let ps = unsafe { *self.salts.get_unchecked(prefix_byte as usize) };
        let masks = self.flat_masks.as_ptr();
        let tblp = self.stretch_padded;
        let ch = self.ch as u32;
        let left_byte = self.flat_ctx1_byte as u32;
        {
            let ct = unsafe { self.flat_ct.as_ref().unwrap_unchecked() };
            let raw = (ch << 16) | (prefix_byte << 8) | left_byte;
            unsafe {
                let idx0 = (raw as usize) & *masks;
                *self.idx.get_unchecked_mut(0) = idx0;
                *self.inputs.get_unchecked_mut(0) =
                    *tblp.get_unchecked(ct.get_unchecked(0).raw_premasked(idx0)) as i32;
                macro_rules! ct_lane6 {
                    ($a:expr) => {{
                        let idx = (*self.dense_hashes.get_unchecked($a) ^ ps) as usize
                            & *masks.add($a);
                        *self.idx.get_unchecked_mut($a) = idx;
                        *self.inputs.get_unchecked_mut($a) =
                            *tblp.get_unchecked(ct.get_unchecked($a).raw_premasked(idx)) as i32;
                    }};
                }
                ct_lane6!(1);
                ct_lane6!(2);
                ct_lane6!(3);
                ct_lane6!(4);
                ct_lane6!(5);
            }
        }
        if self.ch == 0 {
            self.inputs[self.pred_base + 3] = 0;
            self.inputs[self.pred_base + 4] = 0;
        }
        if bitpos >= 4 {
            let ext = unsafe { self.flat_ext16.as_ref().unwrap_unchecked() };
            let ext_masks = self.flat_ext_masks.as_ptr();
            for e in 0..3 {
                let idx = (self.flat_ext_hashes[e] ^ ps) as usize
                    & unsafe { *ext_masks.add(e) };
                let raw = ext[e].raw_premasked(idx);
                self.flat_ext_idx[e] = idx;
                self.flat_ext_logits[e] = unsafe { *tblp.get_unchecked(raw) as i32 };
            }
        }
        {
            let c5 = unsafe { self.flat_c5_16.as_ref().unwrap_unchecked() };
            let idx5 = (self.flat_ctx5_hash ^ ps) as usize & c5.mask();
            let raw5 = c5.raw_premasked(idx5);
            self.flat_ctx5_idx = idx5;
            unsafe {
                *self.inputs.get_unchecked_mut(self.match_pos) =
                    *tblp.get_unchecked(raw5) as i32;
            }
        }
        let prefix_low = prefix ^ (1u32 << bitpos);
        let shift = 8 - bitpos;
        let res_half = 1i32 << (shift - 1);
        let res_mid = ((prefix_low << shift) as i32) + res_half;
        let pred_base = self.pred_base;
        {
            let rel_bin_table = self.flat_bin_table;
            let rel_base = self.flat_rescue_base;
            let rel_base_transfer = self.flat_rescue_base_transfer;
            macro_rules! pred_input {
                ($e:expr, $base:expr) => {{
                    let s = unsafe {
                        self.preds.get_unchecked_mut($e).predict_rescue_rel_base_stretch(
                            bitpos,
                            prefix_low,
                            shift,
                            $base,
                            rel_bin_table,
                            res_mid,
                            res_half,
                            tblp,
                        )
                    };
                    unsafe {
                        *self.inputs.get_unchecked_mut(pred_base + $e) = s;
                    }
                }};
            }
            pred_input!(0, rel_base);
            pred_input!(1, rel_base);
            pred_input!(2, rel_base_transfer);
            if self.ch != 0 {
                pred_input!(3, rel_base);
                pred_input!(4, rel_base);
            }
        }
        {
            let pbyte = self.flat_res_pbyte as i32;
            let delta_idx = (res_mid + 255 - pbyte) as usize;
            let bin = unsafe { *self.flat_bin_table.get_unchecked(delta_idx) as usize };
            let idx = (self.flat_res_base | ((bitpos as usize) << 7) | bin) & 4095;
            let raw = unsafe { self.flat_res.as_ref().unwrap_unchecked() }.raw_premasked(idx);
            self.flat_res_idx = idx;
            unsafe {
                *self.inputs.get_unchecked_mut(self.pred_base + 6) =
                    *tblp.get_unchecked(raw) as i32;
            }
        }
        {
            let half = res_half as usize;
            let rm_base = self.pred_base + 7;
            let cdf_ptr = self.flat_rm_cdf.as_ptr();
            macro_rules! rm_lane_start {
                ($a:expr, $start:expr) => {{
                    let start = $start;
                    let base = unsafe { *self.flat_rm_base.get_unchecked($a) };
                    let row = unsafe { cdf_ptr.add(base) };
                    let end = start + half;
                    let upper = if end <= 256 {
                        unsafe { *row.add(end) as u32 - *row.add(start) as u32 }
                    } else {
                        unsafe {
                            *row.add(256) as u32 - *row.add(start) as u32
                                + *row.add(end - 256) as u32
                        }
                    };
                    let mass = unsafe { *self.flat_rm_mass.get_unchecked($a) };
                    let p1 = (((upper + 1) * 4096) / (mass + 2)).clamp(1, 4095) as i32;
                    unsafe {
                        *self.flat_rm_upper.get_unchecked_mut($a) = upper;
                        *self.inputs.get_unchecked_mut(rm_base + $a) = self.stretch_p(p1);
                    }
                }};
            }
            macro_rules! rm_lane {
                ($a:expr) => {{
                    let pbyte = unsafe { *self.flat_rm_preds.get_unchecked($a) };
                    let start =
                        ((((prefix_low << shift) as i32) + res_half - pbyte) as usize) & 255;
                    rm_lane_start!($a, start);
                }};
            }
            rm_lane!(0);
            rm_lane!(1);
            rm_lane!(2);
            rm_lane!(3);
            rm_lane!(4);
            rm_lane!(5);
            let tile_pbyte = unsafe { *self.flat_rm_preds.get_unchecked(6) };
            let tile_start =
                ((((prefix_low << shift) as i32) + res_half - tile_pbyte) as usize) & 255;
            rm_lane_start!(6, tile_start);
            rm_lane_start!(7, tile_start);
        }
        self.inputs[self.pred_base + 5] = -288;
        let bit = bitpos as usize;
        let sel;
        let sel2;
        let sel3;
        let out_sel;
        {
            let n1 = self.mixer.n_sets - 1;
            sel = (self.mix_gate + bit).min(n1);
            sel2 = self.sel2_base + bit;
            sel3 = self.sel3_base + bit;
            let fine = self.out_fine_base + bit;
            let coarse = self.out_coarse_base + bit;
            // SAFETY: flat-top5 models always allocate the output mixer.
            let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
            out_sel = mout.backoff_sel(fine, coarse, if self.small28 { 1024 } else { 1 });
        }
        self.mixer.sel = sel;
        // SAFETY: flat-top5 models always allocate all three extra mixers.
        let mixer_pred = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() };
        let mixer3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
        mixer_pred.sel = sel2;
        mixer3.sel = sel3;
        unsafe { self.mixer_out.as_mut().unwrap_unchecked() }.sel = out_sel;
        let n = self.mixer.n;
        let view = unsafe { self.inputs.get_unchecked(..n) };
        let (pr_a, pr_b, pr_c) = Mixer::predict_three_n22(&mut self.mixer, mixer_pred, mixer3, view);
        let l3 = self.stretch_p(pr_c);
        let off = self.pred_base + self.flat_lane3_off;
        let lane3 = unsafe { (self.inputs.get_unchecked(off) >> 1) & self.flat_lane3_mask };
        let base_logits = [self.stretch_p(pr_a), self.stretch_p(pr_b), l3, lane3];
        if bitpos >= 4 {
            let mut logits = [0i32; 8];
            logits[..4].copy_from_slice(&base_logits);
            logits[4..7].copy_from_slice(&self.flat_ext_logits);
            self.flat_logits = logits;
            let pr = unsafe { self.mixer_out.as_mut().unwrap_unchecked() }.predict_n8(&logits);
            pr.clamp(1, 4095)
        } else {
            self.flat_logits[..4].copy_from_slice(&base_logits);
            let pr = unsafe { self.mixer_out.as_mut().unwrap_unchecked() }
                .predict_n8_lo4(&base_logits);
            pr.clamp(1, 4095)
        }
    }

    #[inline]
    fn update_flat_top5(&mut self, bit: u32) {
        let target = bit as i32 * 65535;
        if self.bitpos < 7 {
            let pb = ((self.prefix << 1) | bit) & 255;
            let ps = unsafe { *self.salts.get_unchecked(pb as usize) };
            let left_byte = self.flat_ctx1_byte as u32;
            let raw = ((self.ch as u32) << 16) | (pb << 8) | left_byte;
            let masks = self.flat_masks.as_ptr();
            let next_bit = self.bitpos + 1;
            let n_ctx = self.n_active_ctx.min(self.flat_masks.len());
            unsafe {
                let ct = self.flat_ct.as_ref().unwrap_unchecked();
                macro_rules! pf_ctx {
                    ($a:expr) => {{
                        let idx = (*self.dense_hashes.get_unchecked($a) ^ ps) as usize
                            & *masks.add($a);
                        ct.get_unchecked($a).prefetch_premasked(idx);
                    }};
                }
                ct[0].prefetch_premasked((raw as usize) & *masks);
                pf_ctx!(1);
                pf_ctx!(2);
                pf_ctx!(3);
                pf_ctx!(4);
                if n_ctx == 6 {
                    pf_ctx!(5);
                }
                if let Some(c5) = self.flat_c5_16.as_ref() {
                    let idx5 = (self.flat_ctx5_hash ^ ps) as usize & c5.mask();
                    c5.prefetch_premasked(idx5);
                }
                if next_bit >= 4 {
                    let ext = self.flat_ext16.as_ref().unwrap_unchecked();
                    macro_rules! pf_ext16 {
                        ($e:expr) => {{
                            let idx = (*self.flat_ext_hashes.get_unchecked($e) ^ ps)
                                as usize
                                & *self.flat_ext_masks.get_unchecked($e);
                            ext.get_unchecked($e).prefetch_premasked(idx);
                        }};
                    }
                    pf_ext16!(0);
                    pf_ext16!(1);
                    pf_ext16!(2);
                }
                let sel2_next = self.sel2_base + next_bit as usize;
                self.mixer_pred
                    .as_ref()
                    .unwrap_unchecked()
                    .prefetch_row(sel2_next);
            }
        }
        {
            let idx = self.idx.as_ptr();
            let idx5 = self.flat_ctx5_idx;
            let target12 = (bit * 4095) as u16;
            let ct = self.flat_ct.as_mut().unwrap();
            let c5 = self.flat_c5_16.as_mut().unwrap();
            unsafe {
                Compact16::update_alt2_seven(ct, c5, idx, idx5, target12);
            }
        }
        {
            let (pconf, presc) = (&PRED_CONF_UPDATE_ROW_V7, &PRED_RESCUE_UPDATE_ROW_V7);
            let preds = self.preds.as_mut_ptr();
            unsafe {
                (*preds.add(0)).update_live_desc_rows(target, pconf, presc);
                (*preds.add(1)).update_live_desc_rows(target, pconf, presc);
                (*preds.add(2)).update_live_desc_rows(target, pconf, presc);
                if self.ch != 0 {
                    (*preds.add(3)).update_live_desc_rows(target, pconf, presc);
                    (*preds.add(4)).update_live_desc_rows(target, pconf, presc);
                }
            }
        }
        {
            let res = unsafe { self.flat_res.as_mut().unwrap_unchecked() };
            res.update_premasked_target(self.flat_res_idx, target);
        }
        unsafe {
            macro_rules! rm_mass_upd {
                ($a:expr) => {{
                    let a = $a;
                    let upper = *self.flat_rm_upper.get_unchecked(a);
                    let old = *self.flat_rm_mass.get_unchecked(a);
                    *self.flat_rm_mass.get_unchecked_mut(a) = if bit != 0 {
                        upper
                    } else {
                        old.saturating_sub(upper)
                    };
                }};
            }
            rm_mass_upd!(0);
            rm_mass_upd!(1);
            rm_mass_upd!(2);
            rm_mass_upd!(3);
            rm_mass_upd!(4);
            rm_mass_upd!(5);
            rm_mass_upd!(6);
            rm_mass_upd!(7);
        }
        if self.bitpos >= 4 {
            let ext16 = unsafe { self.flat_ext16.as_mut().unwrap_unchecked() };
            unsafe {
                Compact16::update_alt2_three(
                    ext16,
                    self.flat_ext_idx.as_ptr(),
                    (bit * 4095) as u16,
                );
            }
        }
        let n_mix = self.mixer.n;
        let view = unsafe { self.inputs.get_unchecked(..n_mix) };
        let u1 = self.mixer.bump_use_count_sel();
        let s1 = if self.small28 {
            flat_top5_lr_shift(u1)
        } else {
            flat_top5_lr_m1_v24(u1)
        };
        let m2_uses = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() }.bump_use_count_sel();
        let s2 = lr_profile(m2_uses, 1280, 8192) + 1;
        let u3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() }.bump_use_count_sel();
        let s3 = if self.small28 {
            flat_top5_lr_shift(u3)
        } else {
            flat_top5_lr_m3_v24(u3)
        };
        let m1 = &mut self.mixer;
        let m2 = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() };
        let m3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
        if n_mix == 22 {
            Mixer::update_three_n22_shift(m1, m2, m3, bit, view, s1, s2, s3);
        } else {
            Mixer::update_three_arbitrary_shift(m1, m2, m3, bit, view, s1, s2, s3);
        }
        let logits = self.flat_logits.as_ptr();
        let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
        let nlog = if self.bitpos >= 4 { 8 } else { 4 };
        let uses = mout.bump_use_count_sel();
        let threshold = if self.small28 { 2048 } else { 512 };
        let sh = if uses <= threshold { 12 } else { 13 };
        if nlog == 8 {
            let slice = unsafe { std::slice::from_raw_parts(logits, 8) };
            mout.update_n8_shift(bit, slice, sh);
        } else {
            let slice = unsafe { std::slice::from_raw_parts(logits, 4) };
            mout.update_n8_lo4_shift(bit, slice, sh);
        }
        self.prefix = (self.prefix << 1) | bit;
        self.bitpos += 1;
    }

    /// True when the full flat-top5 model can take the fused encode path.
    #[inline(always)]
    pub fn flat_full_fast(&self) -> bool {
        true
    }

    /// Fused eight-bit encode for the flat-top5 path. Mirrors the codec bit
    /// loop exactly, including the optional forced terminal bit.
    #[inline]
    pub fn encode_flat_full_byte(
        &mut self,
        enc: &mut crate::arith::Encoder,
        byte: u8,
        dep: bool,
        left_byte: u32,
    ) -> bool {
        let dep_last = dep && (byte >> 1) as u32 == (left_byte >> 1);
        let implied = 1 - (left_byte & 1);
        let mut rem = byte;
        for k in 0..8u32 {
            let bit = (rem >> 7) as u32;
            rem <<= 1;
            if k == 7 && dep_last {
                if bit != implied {
                    return false;
                }
                let _ = self.predict_flat_top5();
                self.update_flat_top5(bit);
            } else {
                let p = self.predict_flat_top5() as u32;
                enc.encode(bit, p);
                self.update_flat_top5(bit);
            }
        }
        true
    }

    #[inline(always)]
    fn end_byte_flat_top5(&mut self, byte: u8) {
        if !self.flat_rm_bypass && !self.flat_rm_cdf.is_empty() {
            let maps = 8usize;
            let lanes = self.layout_channels.max(1) as usize;
            let x = self.cur_x as usize;
            let c = self.cur_c as usize;
            let mut errs = [0u8; 8];
            let preds = self.flat_rm_preds.as_ptr();
            let bases = self.flat_rm_base.as_ptr();
            let cdf_ptr = self.flat_rm_cdf.as_mut_ptr();
            let byte_i = byte as i32;
            for a in 0..maps {
                unsafe {
                    let pred = (*preds.add(a) & 255) as usize;
                    let r = (byte as usize + 256 - pred) & 255;
                    let base = *bases.add(a);
                    let row = std::slice::from_raw_parts_mut(cdf_ptr.add(base), FLAT_RM_ROW);
                    flat_rm_cdf_add(row, r + 1);
                    *errs.get_unchecked_mut(a) =
                        flat_s(byte_i - pred as i32).unsigned_abs().min(255) as u8;
                }
            }
            let idx0 = (x * lanes + c) * maps;
            if idx0 + maps <= self.flat_rm_err_cur.len() {
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        errs.as_ptr(),
                        self.flat_rm_err_cur.as_mut_ptr().add(idx0),
                        maps,
                    );
                }
            }
            self.flat_rm_bytes = self.flat_rm_bytes.wrapping_add(1);
            if self.flat_rm_bytes >= self.flat_rm_half {
                self.flat_rm_bytes = 0;
                for v in self.flat_rm_cdf.iter_mut() {
                    *v >>= 1;
                }
            }
        }
        if self.tile14_cur_nf > 0 {
            let slot = self.tile14_cur_slot;
            if slot < self.tile14_row_a.len() {
                let nf = self.tile14_cur_nf;
                let t = flat_s(byte as i32 - self.tile14_cur_t);
                let fp = self.tile14_cur_feat.as_ptr();
                let row_a = &mut self.tile14_row_a[slot];
                let row_b = &mut self.tile14_row_b[slot];
                match nf {
                    24 => flat_tile14_add_24(row_a, row_b, fp, t),
                    26 => flat_tile14_add_26(row_a, row_b, fp, t),
                    34 => flat_tile14_add_34(row_a, row_b, fp, t),
                    _ => flat_tile14_add_35(row_a, row_b, fp, t),
                }
            }
        }
    }

    /// Probability (12 bit) that the next bit is 1.
    #[inline]
    pub fn predict(&mut self) -> i32 {
        self.predict_flat_top5()
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        self.update_flat_top5(bit);
    }

    /// Record the joint plateau route for the current pixel's blue lane
    /// (channel 2) from the RGB shortcut state. Called for every red byte,
    /// including the fast copied-red bypass path.
    #[inline]
    pub fn set_flat_blue_route(&mut self, m: u8, copies: u8) {
        self.flat_blue_route = if m & 4 == 0 {
            0
        } else if copies & 4 != 0 {
            1
        } else {
            2
        };
    }

    /// Record the joint plateau route computed by the RGB shortcut state for
    /// the current pixel's red (channel 0) byte.
    #[inline]
    pub fn set_flat_route(&mut self, m: u8, copies: u8) {
        if self.cur_c == 0 {
            self.flat_blue_route = if m & 4 == 0 {
                0
            } else if copies & 4 != 0 {
                1
            } else {
                2
            };
        }
    }

    /// Bypass all eight bits of a recovered byte.
    #[inline]
    pub fn bypass_byte(&mut self, byte: u8) {
        self.flat_rm_bypass = true;
        self.prefix = 0x100 | byte as u32;
        self.bitpos = 8;
    }

    #[inline(always)]
    pub fn end_byte(&mut self, byte: u8) {
        self.end_byte_flat_top5(byte);
    }

    /// Fast end-of-byte path for the fused flat-top5 encode loop.
    #[inline(always)]
    pub fn end_byte_fast(&mut self, byte: u8) {
        self.end_byte_flat_top5(byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::ImageData;

    #[test]
    fn interior_neighbours_match_generic() {
        let mut seed = 0x1234_5678u32;
        for w in 1..=12u32 {
            for h in 1..=12u32 {
                for ch in 1..=4u8 {
                    let mut samples = Vec::new();
                    for _ in 0..w as usize * h as usize * ch as usize {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        samples.push((seed >> 24) as u16);
                    }
                    let img = ImageData { width: w, height: h, channels: ch, bits: 8, samples };
                    let f = Frame::new(&img);
                    for y in 0..h as usize {
                        for x in 0..w as usize {
                            for c in 0..ch as usize {
                                let slow = f.neighbours_generic(x as isize, y as isize, c);
                                if x >= 4 && y >= 4 && x + 2 < w as usize {
                                    let fast = f.neighbours_interior(x, y, c);
                                    assert_eq!(fast, slow);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn interior_neighbours_read_the_right_samples() {
        let img = ImageData {
            width: 7,
            height: 5,
            channels: 1,
            bits: 8,
            samples: (0..35u16).collect(),
        };
        let f = Frame::new(&img);
        let nb = f.neighbours_interior(4, 4, 0);
        assert_eq!(nb.l, 31);
        assert_eq!(nb.lll, 29);
        assert_eq!(nb.llll, 28);
        assert_eq!(nb.u, 25);
        assert_eq!(nb.uu, 18);
        assert_eq!(nb.uuu, 11);
        assert_eq!(nb.ul, 24);
        assert_eq!(nb.ur, 26);
        assert_eq!(nb.nne, 19);
        assert_eq!(nb.uur, 20);
    }

    #[test]
    fn direct_order_indices_are_unique() {
        let mut seen0 = vec![false; 1 << 10];
        for c in 0..4u32 {
            for prefix in 0..256u32 {
                let idx = (((c << 8) | prefix) as usize) & ((1 << 10) - 1);
                assert!(!seen0[idx]);
                seen0[idx] = true;
            }
        }
        let mut seen1 = vec![false; 1 << 18];
        for c in 0..4u32 {
            for prefix in 0..256u32 {
                for l in 0..256u32 {
                    let idx = ((c << 16) | (prefix << 8) | l) as usize;
                    assert!(!seen1[idx]);
                    seen1[idx] = true;
                }
            }
        }
    }

    #[test]
    fn current_mode29_schedules_and_smoke() {
        let mut small =
            Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new(1000);
        assert!(small.small28);
        assert_eq!(small.fit_rows, 14);
        assert_eq!(small.newest_w, 2);
        assert_eq!(small.t17_shift, [10, 10, 12]);
        let mut large =
            Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new(2_000_000);
        assert!(!large.small28);
        assert_eq!(large.fit_rows, 11);
        assert_eq!(large.newest_w, 3);
        assert_eq!(large.t17_shift, [10, 11, 11]);

        let (w, h) = (8usize, 4usize);
        let samples: Vec<u16> = (0..w * h * 3)
            .map(|i| ((i * 73 + (i / 3) * 19 + 31) & 0xff) as u16)
            .collect();
        let img = ImageData { width: w as u32, height: h as u32, channels: 3, bits: 8, samples };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new(
            img.samples.len(),
        );
        m.configure_layout(w, 3, false);
        assert!(m.flat_full_fast());
        let mut idx = 0usize;
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    let byte = img.samples[idx] as u8;
                    idx += 1;
                    m.start_byte(&img, x, y, c, 0);
                    for k in 0..8 {
                        let p = m.predict();
                        assert!((1..=4095).contains(&p));
                        let bit = ((byte >> (7 - k)) & 1) as u32;
                        m.update(bit);
                    }
                    m.end_byte(byte);
                }
            }
        }
    }
}
