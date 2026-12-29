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

/// Predictor-byte experts fed to the mixer alongside the context models.
///
/// Each expert proposes the byte that a simple spatial predictor expects. Its
/// own adaptive table learns how reliable the proposed bit is, conditioned on
/// the bit position and the proposed byte itself. Unlike a residual coder, the
/// pixel stream remains raw; the experts only steer the mixer.
pub const N_PRED_EXPERTS_V14: usize = 34;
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
    v as i8 as i32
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
static TILE14_ZERO: [i32; TILE14_GA_LEN] = [0; TILE14_GA_LEN];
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
fn tile14_dot<const NF: usize>(w: *const i32, f: *const i32) -> i32 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let fp = f;
        let mut acc = vdupq_n_s32(0);
        for c in 0..((NF + 3) / 4) {
            let off = c * 4;
            acc = vaddq_s32(acc, vmulq_s32(vld1q_s32(w.add(off)), vld1q_s32(fp.add(off))));
        }
        vaddvq_s32(acc)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        unsafe {
            let mut d = 0i32;
            for k in 0..NF {
                d += *w.add(k) * *f.add(k);
            }
            d
        }
    }
}

/// Vector dot product against four neighboring tile weight rows
/// (left2, own, right, right2), sharing each feature load.
#[inline(always)]
fn tile14_dot4<const NF: usize>(
    w0: *const i32,
    f: *const i32,
) -> [i32; 4] {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let fp = f;
        let step = 3 * TILE14_B_LEN;
        let w1 = w0.add(2 * step);
        let w2 = w1.add(step);
        let w3 = w2.add(step);
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        for c in 0..((NF + 3) / 4) {
            let off = c * 4;
            let x = vld1q_s32(fp.add(off));
            acc0 = vaddq_s32(acc0, vmulq_s32(vld1q_s32(w0.add(off)), x));
            acc1 = vaddq_s32(acc1, vmulq_s32(vld1q_s32(w1.add(off)), x));
            acc2 = vaddq_s32(acc2, vmulq_s32(vld1q_s32(w2.add(off)), x));
            acc3 = vaddq_s32(acc3, vmulq_s32(vld1q_s32(w3.add(off)), x));
        }
        [
            vaddvq_s32(acc0),
            vaddvq_s32(acc1),
            vaddvq_s32(acc2),
            vaddvq_s32(acc3),
        ]
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        unsafe {
            let step = 3 * TILE14_B_LEN;
            let rows = [0usize, 2, 3, 4];
            let mut out = [0i32; 4];
            for (j, &mul) in rows.iter().enumerate() {
                let w = w0.add(mul * step);
                let mut d = 0i32;
                for k in 0..NF {
                    d += *w.add(k) * *f.add(k);
                }
                out[j] = d;
            }
            out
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
#[inline(always)]
unsafe fn tile14_sdot(
    acc: std::arch::aarch64::int32x4_t,
    a: std::arch::aarch64::int8x16_t,
    b: std::arch::aarch64::int8x16_t,
) -> std::arch::aarch64::int32x4_t {
    let mut r = acc;
    std::arch::asm!(
        "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
        inout(vreg) r,
        in(vreg) a,
        in(vreg) b,
        options(pure, nomem, nostack, preserves_flags)
    );
    r
}

#[inline(never)]
unsafe fn flat_tile14_flush<const NF: usize>(
    row_a: &mut [i32; TILE14_GA_LEN],
    row_b: &mut [i32; TILE14_B_LEN],
    feats: *const i8,
    ts: *const i8,
    n: usize,
) {
    use std::arch::aarch64::*;
    let ng = (n + 3) >> 2;
    let bp = row_b.as_mut_ptr();
    let bvecs = (NF + 3) / 4;
    let mut b0 = vld1q_s32(bp);
    let mut b1 = if bvecs > 1 { vld1q_s32(bp.add(4)) } else { vdupq_n_s32(0) };
    let mut b2 = if bvecs > 2 { vld1q_s32(bp.add(8)) } else { vdupq_n_s32(0) };
    let mut b3 = if bvecs > 3 { vld1q_s32(bp.add(12)) } else { vdupq_n_s32(0) };
    let mut b4 = if bvecs > 4 { vld1q_s32(bp.add(16)) } else { vdupq_n_s32(0) };
    let mut b5 = if bvecs > 5 { vld1q_s32(bp.add(20)) } else { vdupq_n_s32(0) };
    let mut b6 = if bvecs > 6 { vld1q_s32(bp.add(24)) } else { vdupq_n_s32(0) };
    let mut b7 = if bvecs > 7 { vld1q_s32(bp.add(28)) } else { vdupq_n_s32(0) };
    let mut b8 = if bvecs > 8 { vld1q_s32(bp.add(32)) } else { vdupq_n_s32(0) };
    for g in 0..ng {
        let block = feats.add(g * (TILE14_B_LEN * 4));
        let tw = vld1q_dup_u32(ts.add(g * 4) as *const u32);
        let tv = vreinterpretq_s8_u32(tw);
        b0 = tile14_sdot(b0, tv, vreinterpretq_s8_s32(vld1q_s32(block as *const i32)));
        if bvecs > 1 { b1 = tile14_sdot(b1, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(16) as *const i32))); }
        if bvecs > 2 { b2 = tile14_sdot(b2, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(32) as *const i32))); }
        if bvecs > 3 { b3 = tile14_sdot(b3, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(48) as *const i32))); }
        if bvecs > 4 { b4 = tile14_sdot(b4, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(64) as *const i32))); }
        if bvecs > 5 { b5 = tile14_sdot(b5, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(80) as *const i32))); }
        if bvecs > 6 { b6 = tile14_sdot(b6, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(96) as *const i32))); }
        if bvecs > 7 { b7 = tile14_sdot(b7, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(112) as *const i32))); }
        if bvecs > 8 { b8 = tile14_sdot(b8, tv, vreinterpretq_s8_s32(vld1q_s32(block.add(128) as *const i32))); }
    }
    vst1q_s32(bp, b0);
    if bvecs > 1 { vst1q_s32(bp.add(4), b1); }
    if bvecs > 2 { vst1q_s32(bp.add(8), b2); }
    if bvecs > 3 { vst1q_s32(bp.add(12), b3); }
    if bvecs > 4 { vst1q_s32(bp.add(16), b4); }
    if bvecs > 5 { vst1q_s32(bp.add(20), b5); }
    if bvecs > 6 { vst1q_s32(bp.add(24), b6); }
    if bvecs > 7 { vst1q_s32(bp.add(28), b7); }
    if bvecs > 8 { vst1q_s32(bp.add(32), b8); }
    let gp = row_a.as_mut_ptr();
    macro_rules! flush_row {
        ($i:literal, $off:literal) => {{
            if NF > $i {
                let vecs = (NF - $i + 3) / 4;
                let rp = gp.add($off);
                let mut a0 = vld1q_s32(rp);
                let mut a1 = if vecs > 1 { vld1q_s32(rp.add(4)) } else { vdupq_n_s32(0) };
                let mut a2 = if vecs > 2 { vld1q_s32(rp.add(8)) } else { vdupq_n_s32(0) };
                let mut a3 = if vecs > 3 { vld1q_s32(rp.add(12)) } else { vdupq_n_s32(0) };
                let mut a4 = if vecs > 4 { vld1q_s32(rp.add(16)) } else { vdupq_n_s32(0) };
                let mut a5 = if vecs > 5 { vld1q_s32(rp.add(20)) } else { vdupq_n_s32(0) };
                let mut a6 = if vecs > 6 { vld1q_s32(rp.add(24)) } else { vdupq_n_s32(0) };
                let mut a7 = if vecs > 7 { vld1q_s32(rp.add(28)) } else { vdupq_n_s32(0) };
                let mut a8 = if vecs > 8 { vld1q_s32(rp.add(32)) } else { vdupq_n_s32(0) };
                for g in 0..ng {
                    let fi = feats
                        .add(g * (TILE14_B_LEN * 4))
                        .add($i * 4);
                    let w = vld1q_dup_u32(fi as *const u32);
                    let va = vreinterpretq_s8_u32(w);
                    a0 = tile14_sdot(a0, va, vreinterpretq_s8_s32(vld1q_s32(fi as *const i32)));
                    if vecs > 1 { a1 = tile14_sdot(a1, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(16) as *const i32))); }
                    if vecs > 2 { a2 = tile14_sdot(a2, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(32) as *const i32))); }
                    if vecs > 3 { a3 = tile14_sdot(a3, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(48) as *const i32))); }
                    if vecs > 4 { a4 = tile14_sdot(a4, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(64) as *const i32))); }
                    if vecs > 5 { a5 = tile14_sdot(a5, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(80) as *const i32))); }
                    if vecs > 6 { a6 = tile14_sdot(a6, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(96) as *const i32))); }
                    if vecs > 7 { a7 = tile14_sdot(a7, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(112) as *const i32))); }
                    if vecs > 8 { a8 = tile14_sdot(a8, va, vreinterpretq_s8_s32(vld1q_s32(fi.add(128) as *const i32))); }
                }
                vst1q_s32(rp, a0);
                if vecs > 1 { vst1q_s32(rp.add(4), a1); }
                if vecs > 2 { vst1q_s32(rp.add(8), a2); }
                if vecs > 3 { vst1q_s32(rp.add(12), a3); }
                if vecs > 4 { vst1q_s32(rp.add(16), a4); }
                if vecs > 5 { vst1q_s32(rp.add(20), a5); }
                if vecs > 6 { vst1q_s32(rp.add(24), a6); }
                if vecs > 7 { vst1q_s32(rp.add(28), a7); }
                if vecs > 8 { vst1q_s32(rp.add(32), a8); }
            }
        }};
    }
    flush_row!(0, 0);
    flush_row!(1, 36);
    flush_row!(2, 72);
    flush_row!(3, 108);
    flush_row!(4, 140);
    flush_row!(5, 172);
    flush_row!(6, 204);
    flush_row!(7, 236);
    flush_row!(8, 264);
    flush_row!(9, 292);
    flush_row!(10, 320);
    flush_row!(11, 348);
    flush_row!(12, 372);
    flush_row!(13, 396);
    flush_row!(14, 420);
    flush_row!(15, 444);
    flush_row!(16, 464);
    flush_row!(17, 484);
    flush_row!(18, 504);
    flush_row!(19, 524);
    flush_row!(20, 540);
    flush_row!(21, 556);
    flush_row!(22, 572);
    flush_row!(23, 588);
    flush_row!(24, 600);
    flush_row!(25, 612);
    flush_row!(26, 624);
    flush_row!(27, 636);
    flush_row!(28, 644);
    flush_row!(29, 652);
    flush_row!(30, 660);
    flush_row!(31, 668);
    flush_row!(32, 672);
    flush_row!(33, 676);
    flush_row!(34, 680);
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
    aug: *const f64,
    rhs: *const f64,
    w_out: &mut [i32],
    shift: i32,
) {
    let mut chol = std::mem::MaybeUninit::<[f64; TILE14_CHOL_LEN]>::uninit();
    let mut y = std::mem::MaybeUninit::<[f64; TILE14_MAXF]>::uninit();
    let mut wv = std::mem::MaybeUninit::<[f64; TILE14_MAXF]>::uninit();
    unsafe {
        let augp = aug;
        let rhsp = rhs;
        let cp = chol.as_mut_ptr() as *mut f64;
        for i in 0..NF {
            let lioff = *TILE14_CHOL_OFF.get_unchecked(i);
            let mut j = 0;
            while j < i {
                let ljoff = *TILE14_CHOL_OFF.get_unchecked(j);
                let mut sum = *augp.add(*TILE14_GA_OFF.get_unchecked(j) + (i - j));
                let mut k = 0;
                while k + 4 <= j {
                    sum = (-(*cp.add(lioff + k))).mul_add(*cp.add(ljoff + k), sum);
                    sum = (-(*cp.add(lioff + k + 1))).mul_add(*cp.add(ljoff + k + 1), sum);
                    sum = (-(*cp.add(lioff + k + 2))).mul_add(*cp.add(ljoff + k + 2), sum);
                    sum = (-(*cp.add(lioff + k + 3))).mul_add(*cp.add(ljoff + k + 3), sum);
                    k += 4;
                }
                while k < j {
                    sum = (-(*cp.add(lioff + k))).mul_add(*cp.add(ljoff + k), sum);
                    k += 1;
                }
                *cp.add(lioff + j) = sum / *cp.add(ljoff + j);
                j += 1;
            }
            let mut sum = *augp.add(*TILE14_GA_OFF.get_unchecked(i));
            let mut k = 0;
            while k + 4 <= i {
                sum = (-(*cp.add(lioff + k))).mul_add(*cp.add(lioff + k), sum);
                sum = (-(*cp.add(lioff + k + 1))).mul_add(*cp.add(lioff + k + 1), sum);
                sum = (-(*cp.add(lioff + k + 2))).mul_add(*cp.add(lioff + k + 2), sum);
                sum = (-(*cp.add(lioff + k + 3))).mul_add(*cp.add(lioff + k + 3), sum);
                k += 4;
            }
            while k < i {
                sum = (-(*cp.add(lioff + k))).mul_add(*cp.add(lioff + k), sum);
                k += 1;
            }
            *cp.add(lioff + i) = if sum > 1e-12 { sum.sqrt() } else { 1e-6 };
        }
        let yp = y.as_mut_ptr() as *mut f64;
        for i in 0..NF {
            let mut sum = *rhsp.add(i);
            let lioff = *TILE14_CHOL_OFF.get_unchecked(i);
            let mut k = 0;
            while k + 4 <= i {
                sum = (-(*cp.add(lioff + k))).mul_add(*yp.add(k), sum);
                sum = (-(*cp.add(lioff + k + 1))).mul_add(*yp.add(k + 1), sum);
                sum = (-(*cp.add(lioff + k + 2))).mul_add(*yp.add(k + 2), sum);
                sum = (-(*cp.add(lioff + k + 3))).mul_add(*yp.add(k + 3), sum);
                k += 4;
            }
            while k < i {
                sum = (-(*cp.add(lioff + k))).mul_add(*yp.add(k), sum);
                k += 1;
            }
            *yp.add(i) = sum / *cp.add(lioff + i);
        }
        let wvp = wv.as_mut_ptr() as *mut f64;
        let mut i = NF;
        while i > 0 {
            i -= 1;
            let mut sum = *yp.add(i);
            let mut k = i + 1;
            while k + 4 <= NF {
                sum = (-(*cp.add(*TILE14_CHOL_OFF.get_unchecked(k) + i))).mul_add(*wvp.add(k), sum);
                sum = (-(*cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 1) + i))).mul_add(*wvp.add(k + 1), sum);
                sum = (-(*cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 2) + i))).mul_add(*wvp.add(k + 2), sum);
                sum = (-(*cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 3) + i))).mul_add(*wvp.add(k + 3), sum);
                k += 4;
            }
            while k < NF {
                sum = (-(*cp.add(*TILE14_CHOL_OFF.get_unchecked(k) + i))).mul_add(*wvp.add(k), sum);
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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn tile14_chol_solve_pair<const NF: usize>(
    aug_a: *const f64,
    rhs_a: *const f64,
    aug_b: *const f64,
    rhs_b: *const f64,
    w_a: *mut i32,
    w_b: *mut i32,
    shift: i32,
) {
    use std::arch::aarch64::*;
    let mut chol = std::mem::MaybeUninit::<[float64x2_t; TILE14_CHOL_LEN]>::uninit();
    let mut y = std::mem::MaybeUninit::<[float64x2_t; TILE14_MAXF]>::uninit();
    let mut wv = std::mem::MaybeUninit::<[float64x2_t; TILE14_MAXF]>::uninit();
    unsafe {
        let cp = chol.as_mut_ptr() as *mut float64x2_t;
        let yp = y.as_mut_ptr() as *mut float64x2_t;
        let wvp = wv.as_mut_ptr() as *mut float64x2_t;
        for i in 0..NF {
            let lioff = *TILE14_CHOL_OFF.get_unchecked(i);
            let mut j = 0;
            while j < i {
                let ljoff = *TILE14_CHOL_OFF.get_unchecked(j);
                let off = *TILE14_GA_OFF.get_unchecked(j) + (i - j);
                let mut sum = vld1q_f64_pair(*aug_a.add(off), *aug_b.add(off));
                let mut k = 0;
                while k + 4 <= j {
                    let v0 = *cp.add(lioff + k);
                    let r0 = *cp.add(ljoff + k);
                    sum = vfmaq_f64(sum, vnegq_f64(v0), r0);
                    let v1 = *cp.add(lioff + k + 1);
                    let r1 = *cp.add(ljoff + k + 1);
                    sum = vfmaq_f64(sum, vnegq_f64(v1), r1);
                    let v2 = *cp.add(lioff + k + 2);
                    let r2 = *cp.add(ljoff + k + 2);
                    sum = vfmaq_f64(sum, vnegq_f64(v2), r2);
                    let v3 = *cp.add(lioff + k + 3);
                    let r3 = *cp.add(ljoff + k + 3);
                    sum = vfmaq_f64(sum, vnegq_f64(v3), r3);
                    k += 4;
                }
                while k < j {
                    let v = *cp.add(lioff + k);
                    let r = *cp.add(ljoff + k);
                    sum = vfmaq_f64(sum, vnegq_f64(v), r);
                    k += 1;
                }
                *cp.add(lioff + j) = vdivq_f64(sum, *cp.add(ljoff + j));
                j += 1;
            }
            let off = *TILE14_GA_OFF.get_unchecked(i);
            let mut sum = vld1q_f64_pair(*aug_a.add(off), *aug_b.add(off));
            let mut k = 0;
            while k + 4 <= i {
                let v0 = *cp.add(lioff + k);
                sum = vfmaq_f64(sum, vnegq_f64(v0), v0);
                let v1 = *cp.add(lioff + k + 1);
                sum = vfmaq_f64(sum, vnegq_f64(v1), v1);
                let v2 = *cp.add(lioff + k + 2);
                sum = vfmaq_f64(sum, vnegq_f64(v2), v2);
                let v3 = *cp.add(lioff + k + 3);
                sum = vfmaq_f64(sum, vnegq_f64(v3), v3);
                k += 4;
            }
            while k < i {
                let v = *cp.add(lioff + k);
                sum = vfmaq_f64(sum, vnegq_f64(v), v);
                k += 1;
            }
            let eps = vdupq_n_f64(1e-12);
            let small = vdupq_n_f64(1e-6);
            let root = vsqrtq_f64(sum);
            let mask = vcgtq_f64(sum, eps);
            *cp.add(lioff + i) = vbslq_f64(mask, root, small);
        }
        for i in 0..NF {
            let off = *TILE14_GA_OFF.get_unchecked(i);
            let mut sum = vld1q_f64_pair(*rhs_a.add(i), *rhs_b.add(i));
            let lioff = *TILE14_CHOL_OFF.get_unchecked(i);
            let mut k = 0;
            while k + 4 <= i {
                sum = vfmaq_f64(sum, vnegq_f64(*cp.add(lioff + k)), *yp.add(k));
                sum = vfmaq_f64(sum, vnegq_f64(*cp.add(lioff + k + 1)), *yp.add(k + 1));
                sum = vfmaq_f64(sum, vnegq_f64(*cp.add(lioff + k + 2)), *yp.add(k + 2));
                sum = vfmaq_f64(sum, vnegq_f64(*cp.add(lioff + k + 3)), *yp.add(k + 3));
                k += 4;
            }
            while k < i {
                sum = vfmaq_f64(sum, vnegq_f64(*cp.add(lioff + k)), *yp.add(k));
                k += 1;
            }
            *yp.add(i) = vdivq_f64(sum, *cp.add(lioff + i));
        }
        let mut i = NF;
        while i > 0 {
            i -= 1;
            let mut sum = *yp.add(i);
            let mut k = i + 1;
            while k + 4 <= NF {
                let c0 = *cp.add(*TILE14_CHOL_OFF.get_unchecked(k) + i);
                let c1 = *cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 1) + i);
                let c2 = *cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 2) + i);
                let c3 = *cp.add(*TILE14_CHOL_OFF.get_unchecked(k + 3) + i);
                sum = vfmaq_f64(sum, vnegq_f64(c0), *wvp.add(k));
                sum = vfmaq_f64(sum, vnegq_f64(c1), *wvp.add(k + 1));
                sum = vfmaq_f64(sum, vnegq_f64(c2), *wvp.add(k + 2));
                sum = vfmaq_f64(sum, vnegq_f64(c3), *wvp.add(k + 3));
                k += 4;
            }
            while k < NF {
                let c = *cp.add(*TILE14_CHOL_OFF.get_unchecked(k) + i);
                sum = vfmaq_f64(sum, vnegq_f64(c), *wvp.add(k));
                k += 1;
            }
            *wvp.add(i) = vdivq_f64(sum, *cp.add(*TILE14_CHOL_OFF.get_unchecked(i) + i));
        }
        let scale = (1i64 << shift) as f64;
        let losc = -(TILE14_CLAMP as f64);
        let hisc = TILE14_CLAMP as f64;
        for k in 0..NF {
            let v = *wvp.add(k);
            let a = vgetq_lane_f64::<0>(v);
            let b = vgetq_lane_f64::<1>(v);
            *w_a.add(k) =
                (a * scale).round().clamp(losc, hisc) as i32;
            *w_b.add(k) =
                (b * scale).round().clamp(losc, hisc) as i32;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn vld1q_f64_pair(a: f64, b: f64) -> std::arch::aarch64::float64x2_t {
    use std::arch::aarch64::*;
    let mut v = vdupq_n_f64(a);
    v = vsetq_lane_f64::<1>(b, v);
    v
}

const FLAT_RM_ROW: usize = 304;
const FLAT_RM_BASE_OFF: usize = 288;
const FLAT_RM_R0_OFF: usize = 289;
const FLAT_RM_TAIL_MASK: [u16; 72] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    1, 0, 0, 0, 0, 0, 0, 0,
    1, 1, 0, 0, 0, 0, 0, 0,
    1, 1, 1, 0, 0, 0, 0, 0,
    1, 1, 1, 1, 0, 0, 0, 0,
    1, 1, 1, 1, 1, 0, 0, 0,
    1, 1, 1, 1, 1, 1, 0, 0,
    1, 1, 1, 1, 1, 1, 1, 0,
    1, 1, 1, 1, 1, 1, 1, 1,
];
const FLAT_RM_SUFFIX_MASK: [u16; 72] = [
    0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 1,
    0, 0, 0, 0, 0, 0, 1, 1,
    0, 0, 0, 0, 0, 1, 1, 1,
    0, 0, 0, 0, 1, 1, 1, 1,
    0, 0, 0, 1, 1, 1, 1, 1,
    0, 0, 1, 1, 1, 1, 1, 1,
    0, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1,
];
/// Companded local-error quantisation for the V21 residual map context.
const FLAT_RM_Q: [u8; 256] = [0, 1, 2, 3, 4, 4, 5, 5, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15];

const fn build_rm_tail_masks() -> [[u16; 8]; 9] {
    let mut out = [[0u16; 8]; 9];
    let mut rem = 0usize;
    while rem < 9 {
        let mut k = 0usize;
        while k < rem {
            out[rem][8 - rem + k] = 1;
            k += 1;
        }
        rem += 1;
    }
    out
}
static RM_TAIL_MASKS: [[u16; 8]; 9] = build_rm_tail_masks();

#[inline(always)]
fn flat_rm_cdf_add(row: &mut [u16], len: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let one = vdupq_n_u16(1);
        let ptr = row.as_mut_ptr();
        let r0p = ptr.add(FLAT_RM_R0_OFF);
        *r0p = (*r0p).wrapping_add(1);
        if len <= 128 {
            if len <= 8 {
                let mask = vld1q_u16(FLAT_RM_TAIL_MASK.as_ptr().add(len * 8));
                let v = vld1q_u16(ptr);
                vst1q_u16(ptr, vaddq_u16(v, mask));
            } else {
                let mut i = 0usize;
                while i + 64 <= len {
                    let p0 = ptr.add(i);
                    let p1 = ptr.add(i + 8);
                    let p2 = ptr.add(i + 16);
                    let p3 = ptr.add(i + 24);
                    let p4 = ptr.add(i + 32);
                    let p5 = ptr.add(i + 40);
                    let p6 = ptr.add(i + 48);
                    let p7 = ptr.add(i + 56);
                    let v0 = vld1q_u16(p0);
                    let v1 = vld1q_u16(p1);
                    let v2 = vld1q_u16(p2);
                    let v3 = vld1q_u16(p3);
                    let v4 = vld1q_u16(p4);
                    let v5 = vld1q_u16(p5);
                    let v6 = vld1q_u16(p6);
                    let v7 = vld1q_u16(p7);
                    vst1q_u16(p0, vaddq_u16(v0, one));
                    vst1q_u16(p1, vaddq_u16(v1, one));
                    vst1q_u16(p2, vaddq_u16(v2, one));
                    vst1q_u16(p3, vaddq_u16(v3, one));
                    vst1q_u16(p4, vaddq_u16(v4, one));
                    vst1q_u16(p5, vaddq_u16(v5, one));
                    vst1q_u16(p6, vaddq_u16(v6, one));
                    vst1q_u16(p7, vaddq_u16(v7, one));
                    i += 64;
                }
                while i + 32 <= len {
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
                while i + 16 <= len {
                    let p0 = ptr.add(i);
                    let p1 = ptr.add(i + 8);
                    let v0 = vld1q_u16(p0);
                    let v1 = vld1q_u16(p1);
                    vst1q_u16(p0, vaddq_u16(v0, one));
                    vst1q_u16(p1, vaddq_u16(v1, one));
                    i += 16;
                }
                while i + 8 <= len {
                    let p = ptr.add(i);
                    let v = vld1q_u16(p);
                    vst1q_u16(p, vaddq_u16(v, one));
                    i += 8;
                }
                let rem = len - i;
                if rem > 0 {
                    let mask = vld1q_u16(FLAT_RM_TAIL_MASK.as_ptr().add(rem * 8));
                    let p = ptr.add(i);
                    let v = vld1q_u16(p);
                    vst1q_u16(p, vaddq_u16(v, mask));
                }
            }
            // Maintain the wrapped-prefix extension used by cyclic RM queries.
            // Add the symbol to row[0..len): extension entries j >= len
            // decrement by one and j < len stay unchanged.
            if len < 32 {
                let q = ptr.add(256);
                if len < 8 {
                    let count = 8 - len;
                    let mask = vld1q_u16(FLAT_RM_SUFFIX_MASK.as_ptr().add(count * 8));
                    let v0 = vld1q_u16(q);
                    let v1 = vld1q_u16(q.add(8));
                    let v2 = vld1q_u16(q.add(16));
                    let v3 = vld1q_u16(q.add(24));
                    vst1q_u16(q, vsubq_u16(v0, mask));
                    vst1q_u16(q.add(8), vsubq_u16(v1, one));
                    vst1q_u16(q.add(16), vsubq_u16(v2, one));
                    vst1q_u16(q.add(24), vsubq_u16(v3, one));
                } else if len < 16 {
                    let count = 16 - len;
                    let mask = vld1q_u16(FLAT_RM_SUFFIX_MASK.as_ptr().add(count * 8));
                    let v1 = vld1q_u16(q.add(8));
                    let v2 = vld1q_u16(q.add(16));
                    let v3 = vld1q_u16(q.add(24));
                    vst1q_u16(q.add(8), vsubq_u16(v1, mask));
                    vst1q_u16(q.add(16), vsubq_u16(v2, one));
                    vst1q_u16(q.add(24), vsubq_u16(v3, one));
                } else if len < 24 {
                    let count = 24 - len;
                    let mask = vld1q_u16(FLAT_RM_SUFFIX_MASK.as_ptr().add(count * 8));
                    let v2 = vld1q_u16(q.add(16));
                    let v3 = vld1q_u16(q.add(24));
                    vst1q_u16(q.add(16), vsubq_u16(v2, mask));
                    vst1q_u16(q.add(24), vsubq_u16(v3, one));
                } else {
                    let count = 32 - len;
                    let mask = vld1q_u16(FLAT_RM_SUFFIX_MASK.as_ptr().add(count * 8));
                    let v3 = vld1q_u16(q.add(24));
                    vst1q_u16(q.add(24), vsubq_u16(v3, mask));
                }
            }
        } else {
            // Update the long prefix through a per-row logical offset and
            // decrement only the short suffix row[len..256).
            let base = ptr.add(FLAT_RM_BASE_OFF);
            *base = (*base).wrapping_add(1);
            let tailq = ptr.add(256);
            let t0 = vld1q_u16(tailq);
            let t1 = vld1q_u16(tailq.add(8));
            let t2 = vld1q_u16(tailq.add(16));
            let t3 = vld1q_u16(tailq.add(24));
            vst1q_u16(tailq, vsubq_u16(t0, one));
            vst1q_u16(tailq.add(8), vsubq_u16(t1, one));
            vst1q_u16(tailq.add(16), vsubq_u16(t2, one));
            vst1q_u16(tailq.add(24), vsubq_u16(t3, one));
            let mut p = ptr.add(256);
            let mut left = 256 - len;
            while left >= 8 {
                p = p.sub(8);
                let v = vld1q_u16(p);
                vst1q_u16(p, vsubq_u16(v, one));
                left -= 8;
            }
            if left > 0 {
                p = p.sub(8);
                let mask = vld1q_u16(FLAT_RM_SUFFIX_MASK.as_ptr().add(left * 8));
                let v = vld1q_u16(p);
                vst1q_u16(p, vsubq_u16(v, mask));
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        row[FLAT_RM_R0_OFF] = row[FLAT_RM_R0_OFF].wrapping_add(1);
        if len <= 128 {
            for v in row[..len].iter_mut() {
                *v = v.wrapping_add(1);
            }
            if len < 32 {
                for j in len..32 {
                    let v = row[256 + j].wrapping_sub(1);
                    row[256 + j] = v;
                }
            }
        } else {
            row[FLAT_RM_BASE_OFF] = row[FLAT_RM_BASE_OFF].wrapping_add(1);
            for v in row[len..256].iter_mut() {
                *v = v.wrapping_sub(1);
            }
            for j in 0..32 {
                let v = row[256 + j].wrapping_sub(1);
                row[256 + j] = v;
            }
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

/// Cached compact-table pointers for the fused flat-top5 byte loop. The
/// underlying tables are fixed for the whole image, so the pointer arrays do
/// not need to be reloaded from `Model` on every bit step.
struct FlatTablePtrs {
    ct: [*mut u16; 6],
    ext: [*mut u16; 3],
    extra: [*mut u16; 3],
    c5: *mut u16,
    ctxa: *mut u16,
    direct_base: u32,
    mask0: u32,
    ctx5_hash: u32,
    extra_hash1: u32,
    #[cfg(target_arch = "aarch64")]
    dense_small: std::arch::aarch64::uint32x4_t,
    #[cfg(target_arch = "aarch64")]
    flat_ext_hashes_v: std::arch::aarch64::uint32x4_t,
    #[cfg(target_arch = "aarch64")]
    dense_large_v: std::arch::aarch64::uint32x4_t,
    #[cfg(target_arch = "aarch64")]
    dense_h13: u32,
    #[cfg(target_arch = "aarch64")]
    preds8_v: std::arch::aarch64::uint8x16_t,
}

/// Cached large-path first mixer weight row across the eight fused bits.
#[cfg(target_arch = "aarch64")]
type FlatMixerRow24 = [std::arch::aarch64::int32x4_t; 6];
#[cfg(not(target_arch = "aarch64"))]
type FlatMixerRow24 = [i32; 1];

#[cfg(target_arch = "aarch64")]
struct FlatMixerCache {
    pa: FlatMixerRow24,
    m1_base: *mut i32,
    m2_row: *mut i32,
    m3_base: *mut i32,
    mout_base: *mut i32,
    uses2: *mut u16,
}

#[cfg(not(target_arch = "aarch64"))]
struct FlatMixerCache {
    pa: FlatMixerRow24,
    m1_base: *mut i32,
    m2_row: *mut i32,
    m3_base: *mut i32,
    mout_base: *mut i32,
    uses2: *mut u16,
}

impl FlatMixerCache {
    #[inline(always)]
    fn zero() -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            FlatMixerCache {
                pa: [vdupq_n_s32(0); 6],
                m1_base: std::ptr::null_mut(),
                m2_row: std::ptr::null_mut(),
                m3_base: std::ptr::null_mut(),
                mout_base: std::ptr::null_mut(),
                uses2: std::ptr::null_mut(),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            FlatMixerCache {
                pa: [0; 1],
                m1_base: std::ptr::null_mut(),
                m2_row: std::ptr::null_mut(),
                m3_base: std::ptr::null_mut(),
                mout_base: std::ptr::null_mut(),
                uses2: std::ptr::null_mut(),
            }
        }
    }
}

/// Cached RM quantizer vectors across the fused bits.
#[cfg(target_arch = "aarch64")]
struct FlatRmCache {
    mass: [std::arch::aarch64::uint32x4_t; 3],
    preds: [std::arch::aarch64::uint32x4_t; 3],
    upper_lo: std::arch::aarch64::uint16x8_t,
    upper_hi: std::arch::aarch64::uint16x8_t,
    s: std::arch::aarch64::int16x8_t,
    l: std::arch::aarch64::uint16x8_t,
    r: std::arch::aarch64::uint16x8_t,
    r0: std::arch::aarch64::uint16x8_t,
    s_hi: std::arch::aarch64::int16x8_t,
    l_hi: std::arch::aarch64::uint16x8_t,
    r_hi: std::arch::aarch64::uint16x8_t,
    r0_hi: std::arch::aarch64::uint16x8_t,
}

#[cfg(not(target_arch = "aarch64"))]
struct FlatRmCache {
    mass: [u32; 16],
    preds: [u32; 16],
    upper: [u16; 16],
}

impl FlatRmCache {
    #[inline(always)]
    fn zero() -> Self {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            FlatRmCache {
                mass: [vdupq_n_u32(0); 3],
                preds: [vdupq_n_u32(0); 3],
                upper_lo: vdupq_n_u16(0),
                upper_hi: vdupq_n_u16(0),
                s: vdupq_n_s16(0),
                l: vdupq_n_u16(0),
                r: vdupq_n_u16(0),
                r0: vdupq_n_u16(0),
                s_hi: vdupq_n_s16(0),
                l_hi: vdupq_n_u16(0),
                r_hi: vdupq_n_u16(0),
                r0_hi: vdupq_n_u16(0),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            FlatRmCache {
                mass: [0; 16],
                preds: [0; 16],
                upper: [0; 16],
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn flat_rm_small_advance(
    cache: &mut FlatRmCache,
    rows: *const usize,
    bit: u32,
    h_next: u16,
) {
    use std::arch::aarch64::*;
    let d = ((bit as i32 * 2 - 1) * (h_next as i32)) as i16;
    let s_new = vaddq_s16(cache.s, vdupq_n_s16(d));
    let idxv = vandq_u16(
        vreinterpretq_u16_s16(s_new),
        vdupq_n_u16(255),
    );
    let negmask = vcltzq_s16(s_new);
    let mut x = vdupq_n_u16(0);
    macro_rules! load_x {
        ($lane:literal, $a:expr) => {{
            let idx = vgetq_lane_u16::<$lane>(idxv) as usize;
            let row = *rows.add($a) as *const u16;
            x = vld1q_lane_u16::<$lane>(row.add(idx), x);
        }};
    }
    load_x!(0, 0);
    load_x!(1, 1);
    load_x!(2, 2);
    load_x!(4, 4);
    load_x!(5, 5);
    let x = vaddq_u16(x, vandq_u16(negmask, cache.r0));
    let mask = vdupq_n_u16(0u16.wrapping_sub(bit as u16));
    let r_new = vbslq_u16(mask, cache.r, cache.l);
    cache.s = s_new;
    cache.l = x;
    cache.r = r_new;
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn flat_rm_large_advance(
    cache: &mut FlatRmCache,
    rows: *const usize,
    bit: u32,
    h_next: u16,
) {
    use std::arch::aarch64::*;
    let d = ((bit as i32 * 2 - 1) * (h_next as i32)) as i16;
    let vd = vdupq_n_s16(d);
    let mask = vdupq_n_u16(0u16.wrapping_sub(bit as u16));
    let s_new = vaddq_s16(cache.s, vd);
    let idxv = vandq_u16(vreinterpretq_u16_s16(s_new), vdupq_n_u16(255));
    let negmask = vcltzq_s16(s_new);
    let mut x = vdupq_n_u16(0);
    macro_rules! load_lo {
        ($lane:literal, $a:expr) => {{
            let idx = vgetq_lane_u16::<$lane>(idxv) as usize;
            let row = *rows.add($a) as *const u16;
            x = vld1q_lane_u16::<$lane>(row.add(idx), x);
        }};
    }
    load_lo!(0, 0);
    load_lo!(1, 1);
    load_lo!(2, 2);
    load_lo!(3, 3);
    load_lo!(4, 4);
    load_lo!(5, 5);
    load_lo!(7, 7);
    let x = vaddq_u16(x, vandq_u16(negmask, cache.r0));
    let r_new = vbslq_u16(mask, cache.r, cache.l);
    cache.s = s_new;
    cache.l = x;
    cache.r = r_new;

    let s_new = vaddq_s16(cache.s_hi, vd);
    let idxv = vandq_u16(vreinterpretq_u16_s16(s_new), vdupq_n_u16(255));
    let negmask = vcltzq_s16(s_new);
    let mut x = vdupq_n_u16(0);
    macro_rules! load_hi {
        ($lane:literal, $a:expr) => {{
            let idx = vgetq_lane_u16::<$lane>(idxv) as usize;
            let row = *rows.add($a) as *const u16;
            x = vld1q_lane_u16::<$lane>(row.add(idx), x);
        }};
    }
    load_hi!(0, 8);
    load_hi!(1, 9);
    load_hi!(2, 10);
    let x = vaddq_u16(x, vandq_u16(negmask, cache.r0_hi));
    let r_new = vbslq_u16(mask, cache.r_hi, cache.l_hi);
    cache.s_hi = s_new;
    cache.l_hi = x;
    cache.r_hi = r_new;
}

/// Per-byte context indices carried in locals across the fused bit steps.
struct FlatBitState {
    idx: [u32; 8],
    ext_idx: [u32; 4],
    extra_idx: [u32; 4],
    ctx5_idx: usize,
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
    flat_right_pred: i32,
    flat_right2_pred: i32,
    flat_left2_pred: i32,
    flat_raw_up: i32,
    pd_ctx_a: u32,
    ctx_pred_a: Compact16,
    pd_idx_a: usize,
    use_ext: bool,
    small28: bool,
    fit_rows: usize,
    flat_res_pbyte: u8,
    t17_shift: [i32; 3],
    tile14_w: Vec<i32>,
    tile14_tot_a: Vec<[i32; TILE14_GA_LEN]>,
    tile14_tot_b: Vec<[i32; TILE14_B_LEN]>,
    tile14_row_a: Vec<[i32; TILE14_GA_LEN]>,
    tile14_row_b: Vec<[i32; TILE14_B_LEN]>,
    tile14_ring_a: Vec<i32>,
    tile14_ring_b: Vec<i32>,
    tile14_cur_t: i32,
    tile14_cur_slot: usize,
    tile14_cur_nf: usize,
    tile14_feat_buf: Vec<i8>,
    tile14_t_buf: Vec<i8>,
    tile14_row_cnt: Vec<u8>,
    flat_ct: Option<Vec<Compact16>>,
    flat_ext16: Option<Vec<Compact16>>,
    flat_c5_16: Option<Compact16>,
    flat_masks: [u32; N_MODELS_V11],
    flat_ext_masks: [u32; 4],
    flat_bin_table: &'static [u8; 512],
    flat_ctx1_byte: u8,
    direct_base: u32,
    flat_transfer_act: u8,
    flat_blue_route: u8,
    sel2_base: usize,
    sel3_base: usize,
    out_fine_base: usize,
    out_coarse_base: usize,
    flat_logits: [i32; 8],
    ext_ptrs: [*const u16; 3],
    extra_ptrs: [*const u16; 3],
    ct_mut_ptrs: [*mut u16; 6],
    ext_mut_ptrs: [*mut u16; 3],
    extra_mut_ptrs: [*mut u16; 3],
    m1_row: *mut i32,
    m2_row: *mut i32,
    m3_row: *mut i32,
    mout_row: *mut i32,
    c5_slots_ptr: *const u16,
    c5_slots_mut: *mut u16,
    ctx_a_slots_ptr: *const u16,
    ctx_a_slots_mut: *mut u16,
    res_slots_ptr: *mut u32,
    res_update_row: *const u32,
    big_mask: usize,
    flat_res_idx: usize,
    flat_res_base: usize,
    flat_res: Option<CounterTable>,
    flat_ctx5_hash: u32,
    flat_ctx5_idx: usize,
    flat_rm_half: u32,
    flat_rm_cdf: Vec<u16>,
    flat_rm_base: [usize; 16],
    flat_rm_mass: [u32; 16],
    flat_rm_upper: [u16; 16],
    flat_rm_preds: [i32; 16],
    flat_rm_preds8: [u8; 16],
    flat_rm_err_cur: Vec<u8>,
    flat_rm_err_prev: Vec<u8>,
    flat_rm_err_prev2: Vec<u8>,
    flat_rm_err_y: usize,
    flat_rm_bytes: u32,
    flat_rm_bypass: bool,
    flat_ext_hashes: [u32; 4],
    flat_ext_idx: [u32; 4],
    extra_ct: Vec<Compact16>,
    extra_masks: [u32; 4],
    extra_hashes: [u32; 4],
    extra_idx: [u32; 4],
    active_ctx: [u8; NM],
    n_active_ctx: usize,
    dense_hashes: [u32; NM],
    mixer: Mixer,
    mixer_pred: Option<Mixer>,
    mixer3: Option<Mixer>,
    mixer_out: Option<Mixer>,
    salts: [u32; 256],
    idx: [u32; 8],
    inputs: [i32; NI],
    left_byte: u8,
    prefix: u32,
    bitpos: u32,
    sel_base: usize,
    ch: usize,
    extra_on: bool,
    med_q: u32,
    mix_gate: usize,
    pred_state: usize,
    src_cache: SourceCache,
    raw_prev: Vec<u32>,
    raw_cur: Vec<u32>,
    pred_bytes: [u8; 5],
    stretch_tbl: &'static [i16; 4096],
    stretch_padded: &'static [i16; 4097],
    layout_channels: u8,
    layout_width: usize,
    cur_x: u32,
    cur_c: u8,
    match_pos: usize,
    pred_base: usize,
    solve_mask: [u32; 3],
}

impl<const NM: usize, const NP: usize, const NI: usize> Model<NM, NP, NI> {
    pub fn new(total_bytes: usize) -> Self {
        let original_total = total_bytes;
        let cap = ((usize::BITS - total_bytes.max(1).leading_zeros()) as i32).clamp(10, 24) as u32;
        let small28 = original_total < 2_000_000;
        let solve_mask = if small28 { [1u32; 3] } else { [1, 1, 3] };
        let fit_rows = if small28 { 14 } else { 9 };
        let sched: &'static [u8; 16] = if small28 {
            &crate::compact::SCHED_SMALL
        } else {
            &crate::compact::SCHED_LARGE
        };
        let active_slots: [u8; 6] = if small28 {
            [0, 4, 7, 8, 13, 0]
        } else {
            [1, 4, 5, 7, 8, 13]
        };
        let n_active_ctx = if small28 { 5usize } else { 6usize };
        let table_bits = [17u32, 23, 23, 23, 23, 23];
        let compact_tables: Vec<Compact16> = table_bits
            .iter()
            .take(if small28 { 5 } else { 6 })
            .map(|&b| Compact16::new_sched((b.min(cap) + 1).min(24), sched))
            .collect();
        let mut flat_masks = [0u32; N_MODELS_V11];
        for (i, c) in compact_tables.iter().enumerate() {
            flat_masks[i] = c.mask() as u32;
        }
        let flat_ext16: Vec<Compact16> = if small28 {
            (0..3)
                .map(|_| Compact16::new_sched((cap.min(23) + 1).min(24), sched))
                .collect()
        } else {
            Vec::new()
        };
        let mut flat_ext_masks = [0u32; 4];
        for (e, c) in flat_ext16.iter().enumerate() {
            flat_ext_masks[e] = c.mask() as u32;
        }
        let mut flat_c5_16 = if small28 {
            None
        } else {
            Some(Compact16::new_sched((cap.min(23) + 1).min(24), sched))
        };
        let (c5_slots_ptr, c5_slots_mut) = if let Some(c5) = flat_c5_16.as_mut() {
            (c5.slots_ptr(), c5.slots_ptr_mut())
        } else {
            (std::ptr::null(), std::ptr::null_mut())
        };
        let extra_ct: Vec<Compact16> = (0..if small28 { 1 } else { 3 })
            .map(|_| Compact16::new_sched((cap.min(23) + 1).min(24), sched))
            .collect();
        let mut extra_masks = [0u32; 4];
        for (e, c) in extra_ct.iter().enumerate() {
            extra_masks[e] = c.mask() as u32;
        }
        let mut compact_tables = compact_tables;
        let mut flat_ext16 = flat_ext16;
        let mut extra_ct = extra_ct;
        let mut ct_mut_ptrs = [std::ptr::null_mut::<u16>(); 6];
        for (i, c) in compact_tables.iter_mut().enumerate() {
            ct_mut_ptrs[i] = c.slots_ptr_mut();
        }
        let mut ext_ptrs = [std::ptr::null::<u16>(); 3];
        let mut ext_mut_ptrs = [std::ptr::null_mut::<u16>(); 3];
        for (e, c) in flat_ext16.iter_mut().enumerate() {
            ext_ptrs[e] = c.slots_ptr();
            ext_mut_ptrs[e] = c.slots_ptr_mut();
        }
        let mut extra_ptrs = [std::ptr::null::<u16>(); 3];
        let mut extra_mut_ptrs = [std::ptr::null_mut::<u16>(); 3];
        for (e, c) in extra_ct.iter_mut().enumerate() {
            extra_ptrs[e] = c.slots_ptr();
            extra_mut_ptrs[e] = c.slots_ptr_mut();
        }
        let big_mask = compact_tables[1].mask();
        let mut salts = build_prefix_salts();
        for s in salts.iter_mut() {
            *s &= big_mask as u32;
        }
        let mut ctx_pred_a = Compact16::new(18);
        let ctx_a_slots_ptr = ctx_pred_a.slots_ptr();
        let ctx_a_slots_mut = ctx_pred_a.slots_ptr_mut();
        let mut flat_res = CounterTable::with_limit(12, 63);
        let res_slots_ptr = flat_res.slots_ptr_mut();
        let res_update_row = flat_res.update_row_ptr();
        let mixer_n = if small28 { 16usize } else { 24usize };
        let lr1 = 12u32;
        let mix1_sets = if small28 { 640 } else { 1 };
        let mixer = Mixer::with_lr_scaled(mixer_n, 10, mix1_sets, lr1);
        let mixer_pred = Some(Mixer::with_lr_scaled(mixer_n, 10, 20480, lr1));
        let m3_sets = if small28 { 640 } else { 16384 };
        let mixer3 = Some(Mixer::with_lr_scaled(mixer_n, 10, m3_sets, lr1));
        let mut mixer_out = if small28 {
            let mut m = Mixer::with_lr_scaled(5, 3, 10240, 13);
            for lane in 2..5 {
                m.zero_lane(lane);
            }
            m
        } else {
            let mut m = Mixer::with_lr_scaled(4, 3, 16384, 13);
            m.set_lane_val(3, 0);
            m
        };
        let mut active_ctx = [0u8; NM];
        for (i, &slot) in active_slots.iter().enumerate() {
            active_ctx[i] = slot;
        }
        let match_pos = 6usize;
        let pred_base = 7usize;
        let mut inputs = [0i32; NI];
        inputs[pred_base] = 256;
        inputs[if small28 { 5 } else { 7 }] = -288;
        Self {
            flat_act: 0,
            flat_med_ref: 0,
            flat_orient: 0,
            flat_plateau: 0,
            flat_dep: 0,
            flat_tile_pred: 0,
            flat_right_pred: 0,
            flat_right2_pred: 0,
            flat_left2_pred: 0,
            flat_raw_up: 0,
            pd_ctx_a: 0,
            ctx_pred_a,
            pd_idx_a: 0,
            use_ext: false,
            small28,
            fit_rows,
            flat_res_pbyte: 0,
            t17_shift: if small28 { [10, 10, 12] } else { [10, 11, 11] },
            tile14_w: Vec::new(),
            tile14_tot_a: Vec::new(),
            tile14_tot_b: Vec::new(),
            tile14_row_a: Vec::new(),
            tile14_row_b: Vec::new(),
            tile14_ring_a: Vec::new(),
            tile14_ring_b: Vec::new(),
            tile14_cur_t: 0,
            tile14_cur_slot: 0,
            tile14_cur_nf: 0,
            tile14_feat_buf: Vec::new(),
            tile14_t_buf: Vec::new(),
            tile14_row_cnt: Vec::new(),
            flat_ct: Some(compact_tables),
            flat_ext16: Some(flat_ext16),
            flat_c5_16,
            flat_masks,
            flat_ext_masks,
            flat_bin_table: &FLAT_RES_BIN_GREEN,
            flat_ctx1_byte: 0,
            direct_base: 0,
            flat_transfer_act: 0,
            flat_blue_route: 0,
            sel2_base: 0,
            sel3_base: 0,
            out_fine_base: 0,
            out_coarse_base: 0,
            flat_logits: [0; 8],
            ext_ptrs,
            extra_ptrs,
            ct_mut_ptrs,
            ext_mut_ptrs,
            extra_mut_ptrs,
            m1_row: std::ptr::null_mut(),
            m2_row: std::ptr::null_mut(),
            m3_row: std::ptr::null_mut(),
            mout_row: std::ptr::null_mut(),
            c5_slots_ptr,
            c5_slots_mut,
            ctx_a_slots_ptr,
            ctx_a_slots_mut,
            res_slots_ptr,
            res_update_row,
            big_mask,
            flat_res_idx: 0,
            flat_res_base: 0,
            flat_res: Some(flat_res),
            flat_ctx5_hash: 0,
            flat_ctx5_idx: 0,
            flat_rm_half: if small28 { 98304 } else { 126976 },
            flat_rm_cdf: Vec::new(),
            flat_rm_base: [0; 16],
            flat_rm_mass: [0; 16],
            flat_rm_upper: [0; 16],
            flat_rm_preds: [0; 16],
            flat_rm_preds8: [0; 16],
            flat_rm_err_cur: Vec::new(),
            flat_rm_err_prev: Vec::new(),
            flat_rm_err_prev2: Vec::new(),
            flat_rm_err_y: usize::MAX,
            flat_rm_bytes: 0,
            flat_rm_bypass: false,
            flat_ext_hashes: [0; 4],
            flat_ext_idx: [0; 4],
            extra_ct,
            extra_masks,
            extra_hashes: [0; 4],
            extra_idx: [0; 4],
            active_ctx,
            n_active_ctx,
            dense_hashes: [0; NM],
            mixer,
            mixer_pred,
            mixer3,
            mixer_out: Some(mixer_out),
            salts,
            idx: [0; 8],
            inputs,
            left_byte: 0,
            prefix: 1,
            bitpos: 0,
            sel_base: 0,
            ch: 0,
            extra_on: false,
            med_q: 0,
            mix_gate: 0,
            pred_state: 0,
            src_cache: SourceCache::default(),
            raw_prev: Vec::new(),
            raw_cur: Vec::new(),
            pred_bytes: [0; 5],
            stretch_tbl: std::sync::LazyLock::force(&crate::tables::STRETCH),
            stretch_padded: std::sync::LazyLock::force(&crate::tables::STRETCH_PADDED),
            layout_channels: 0,
            layout_width: 0,
            cur_x: 0,
            cur_c: 0,
            match_pos,
            pred_base,
            solve_mask,
        }
    }

    /// R40: fill the source-domain neighbourhood cache once for pixel (x,y).
    /// Neighbours are fully decoded; the current pixel's unknown bytes are
    /// never read. Raw rows are accumulated as pixels finish.
    #[inline(always)]
    fn fill_source_cache<const INT: bool, const RGB3: bool>(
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
        let ch = if RGB3 { 3usize } else { f.ch };
        let fast = (INT || interior) && (INT || x >= 5) && (RGB3 || ch >= 3);
        if fast {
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
            let lv = if fast {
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
        self.use_ext = !self.small28 && channels == 3;
        let cols = (width + TILE14_STRIDE - 1) / TILE14_STRIDE;
        let slots = cols * 3;
        self.tile14_w = vec![0i32; slots * TILE14_B_LEN];
        self.tile14_tot_a = vec![[0i32; TILE14_GA_LEN]; slots];
        self.tile14_tot_b = vec![[0i32; TILE14_B_LEN]; slots];
        self.tile14_row_a = vec![[0i32; TILE14_GA_LEN]; slots];
        self.tile14_row_b = vec![[0i32; TILE14_B_LEN]; slots];
        self.tile14_ring_a = vec![0i32; self.fit_rows * slots * TILE14_GA_LEN];
        self.tile14_ring_b = vec![0i32; self.fit_rows * slots * TILE14_B_LEN];
        self.tile14_feat_buf = vec![0i8; slots * TILE14_STRIDE * TILE14_B_LEN];
        self.tile14_t_buf = vec![0i8; slots * TILE14_STRIDE];
        self.tile14_row_cnt = vec![0u8; slots];
        let maps = if self.use_ext { 11usize } else { 8usize };
        let rm_total_rows: usize = if self.use_ext {
            21504
        } else if self.small28 {
            6 * 256
        } else {
            7 * 256 + 512
        };
        self.flat_rm_cdf.clear();
        self.flat_rm_cdf.resize(rm_total_rows * FLAT_RM_ROW, 0);
        let cap = width.saturating_mul(channels).saturating_mul(maps) + 16;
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
    fn tile14_build_pool<const NF: usize, const SMALL: bool>(
        &self,
        slot: usize,
        ring_base_a: usize,
        ring_base_b: usize,
        augp: *mut f64,
        rhsp: *mut f64,
    ) {
let slots = self.tile14_w.len() / TILE14_B_LEN;
        let ncols = slots / 3;
        let ci = slot % 3;
        let tx = slot / 3;
        let pc: i32 = if !SMALL {
            match ci { 0 => 8, 1 => 17, _ => 10 }
        } else if ci == 0 { 5 } else if ci == 2 { 9 } else { 1 };
        let pool_nb = !SMALL || ci != 1;
        let left = if pool_nb && tx > 0 { Some(slot - 3) } else { None };
        let right = if pool_nb && tx + 1 < ncols { Some(slot + 3) } else { None };
        let ridge = if SMALL { 40.0 } else { 4.0 };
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
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                if !pool_nb {
                    // Small-image middle-channel solve: own/ring pool only,
                    // preserving the factor-2 newest ring weight.
                    let vnw = vdupq_n_s32(2);
                    for i in 0..NF {
                        let off = *TILE14_GA_OFF.get_unchecked(i);
                        let row_len = NF - i;
                        let end_idx = off + row_len;
                        let mut j = i;
                        while j + 4 <= NF {
                            let idx = off + (j - i);
                            let own = vaddq_s32(
                                vld1q_s32(tslot_a.add(idx)),
                                vmulq_s32(vld1q_s32(rslot_a.add(idx)), vnw),
                            );
                            let lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(own)));
                            let hi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(own)));
                            vst1q_f64(augp.add(idx), lo);
                            vst1q_f64(augp.add(idx + 2), hi);
                            j += 4;
                        }
                        if j < NF && row_len >= 4 {
                            let idx = end_idx - 4;
                            let own = vaddq_s32(
                                vld1q_s32(tslot_a.add(idx)),
                                vmulq_s32(vld1q_s32(rslot_a.add(idx)), vnw),
                            );
                            let lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(own)));
                            let hi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(own)));
                            vst1q_f64(augp.add(idx), lo);
                            vst1q_f64(augp.add(idx + 2), hi);
                        } else {
                            while j < NF {
                                let idx = off + (j - i);
                                let own = (*tslot_a.add(idx))
                                    .wrapping_add((*rslot_a.add(idx)).wrapping_mul(2));
                                *augp.add(idx) = own as f64;
                                j += 1;
                            }
                        }
                        *augp.add(off) += ridge;
                    }
                    let mut i = 0usize;
                    while i + 4 <= NF {
                        let own = vaddq_s32(
                            vld1q_s32(tslot_b.add(i)),
                            vmulq_s32(vld1q_s32(rslot_b.add(i)), vnw),
                        );
                        let lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(own)));
                        let hi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(own)));
                        vst1q_f64(rhsp.add(i), lo);
                        vst1q_f64(rhsp.add(i + 2), hi);
                        i += 4;
                    }
                    if i < NF && NF >= 4 {
                        let idx = NF - 4;
                        let own = vaddq_s32(
                            vld1q_s32(tslot_b.add(idx)),
                            vmulq_s32(vld1q_s32(rslot_b.add(idx)), vnw),
                        );
                        let lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(own)));
                        let hi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(own)));
                        vst1q_f64(rhsp.add(idx), lo);
                        vst1q_f64(rhsp.add(idx + 2), hi);
                    } else {
                        while i < NF {
                            let own = (*tslot_b.add(i))
                                .wrapping_add((*rslot_b.add(i)).wrapping_mul(2));
                            *rhsp.add(i) = own as f64;
                            i += 1;
                        }
                    }
                } else {
                    let vpc = vdupq_n_s32(pc);
                    let z = vdupq_n_s32(0);
                    let zp = TILE14_ZERO.as_ptr();
                    let (lta, lra) = la.unwrap_or((zp, zp));
                    let (rta, rra) = ra.unwrap_or((zp, zp));
                    let (ltb, lrb) = lb.unwrap_or((zp, zp));
                    let (rtb, rrb) = rb.unwrap_or((zp, zp));
                    macro_rules! solve_build_vec {
                        ($idx:expr) => {{
                            let idx = $idx;
                            let ta = vld1q_s32(tslot_a.add(idx));
                            let ra_ = vld1q_s32(rslot_a.add(idx));
                            let own = if SMALL {
                                vaddq_s32(ta, vaddq_s32(ra_, ra_))
                            } else {
                                vaddq_s32(ta, ra_)
                            };
                            let a = vld1q_s32(lta.add(idx));
                            let b = vld1q_s32(lra.add(idx));
                            let lpart = if SMALL {
                                vaddq_s32(a, vaddq_s32(b, b))
                            } else {
                                vaddq_s32(a, b)
                            };
                            let c = vld1q_s32(rta.add(idx));
                            let d = vld1q_s32(rra.add(idx));
                            let rpart = if SMALL {
                                vaddq_s32(c, vaddq_s32(d, d))
                            } else {
                                vaddq_s32(c, d)
                            };
                            let acc = vaddq_s32(vmlaq_s32(z, own, vpc), vaddq_s32(lpart, rpart));
                            let lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(acc)));
                            let hi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(acc)));
                            vst1q_f64(augp.add(idx), lo);
                            vst1q_f64(augp.add(idx + 2), hi);
                        }};
                    }
                    for i in 0..NF {
                        let off = *TILE14_GA_OFF.get_unchecked(i);
                        let len = NF - i;
                        let mut j = 0usize;
                        while j + 4 <= len {
                            solve_build_vec!(off + j);
                            j += 4;
                        }
                        if j < len {
                            if len >= 4 {
                                solve_build_vec!(off + len - 4);
                            } else {
                                while j < len {
                                    let idx = off + j;
                                    let t = *tslot_a.add(idx);
                                    let r = *rslot_a.add(idx);
                                    let own = if SMALL {
                                        t.wrapping_add(r.wrapping_mul(2))
                                    } else {
                                        t.wrapping_add(r)
                                    };
                                    let mut a = pc.wrapping_mul(own);
                                    let t2 = *lta.add(idx);
                                    let r2 = *lra.add(idx);
                                    a = a.wrapping_add(if SMALL {
                                        t2.wrapping_add(r2.wrapping_mul(2))
                                    } else {
                                        t2.wrapping_add(r2)
                                    });
                                    let t3 = *rta.add(idx);
                                    let r3 = *rra.add(idx);
                                    a = a.wrapping_add(if SMALL {
                                        t3.wrapping_add(r3.wrapping_mul(2))
                                    } else {
                                        t3.wrapping_add(r3)
                                    });
                                    *augp.add(idx) = a as f64;
                                    j += 1;
                                }
                            }
                        }
                        *augp.add(off) += ridge;
                    }
                    macro_rules! solve_rhs_vec {
                        ($idx:expr) => {{
                            let idx = $idx;
                            let t = vld1q_s32(tslot_b.add(idx));
                            let r = vld1q_s32(rslot_b.add(idx));
                            let ownb = if SMALL {
                                vaddq_s32(t, vaddq_s32(r, r))
                            } else {
                                vaddq_s32(t, r)
                            };
                            let a = vld1q_s32(ltb.add(idx));
                            let b = vld1q_s32(lrb.add(idx));
                            let lpart = if SMALL {
                                vaddq_s32(a, vaddq_s32(b, b))
                            } else {
                                vaddq_s32(a, b)
                            };
                            let c = vld1q_s32(rtb.add(idx));
                            let d = vld1q_s32(rrb.add(idx));
                            let rpart = if SMALL {
                                vaddq_s32(c, vaddq_s32(d, d))
                            } else {
                                vaddq_s32(c, d)
                            };
                            let acc = vaddq_s32(vmlaq_s32(z, ownb, vpc), vaddq_s32(lpart, rpart));
                            let lo = vcvtq_f64_s64(vmovl_s32(vget_low_s32(acc)));
                            let hi = vcvtq_f64_s64(vmovl_s32(vget_high_s32(acc)));
                            vst1q_f64(rhsp.add(idx), lo);
                            vst1q_f64(rhsp.add(idx + 2), hi);
                        }};
                    }
                    let mut ri = 0usize;
                    while ri + 4 <= NF {
                        solve_rhs_vec!(ri);
                        ri += 4;
                    }
                    if ri < NF {
                        if NF >= 4 {
                            solve_rhs_vec!(NF - 4);
                        } else {
                            while ri < NF {
                                let i = ri;
                                let t = *tslot_b.add(i);
                                let r = *rslot_b.add(i);
                                let ownb = if SMALL {
                                    t.wrapping_add(r.wrapping_mul(2))
                                } else {
                                    t.wrapping_add(r)
                                };
                                let mut ab = pc.wrapping_mul(ownb);
                                let t2 = *ltb.add(i);
                                let r2 = *lrb.add(i);
                                ab = ab.wrapping_add(if SMALL {
                                    t2.wrapping_add(r2.wrapping_mul(2))
                                } else {
                                    t2.wrapping_add(r2)
                                });
                                let t3 = *rtb.add(i);
                                let r3 = *rrb.add(i);
                                ab = ab.wrapping_add(if SMALL {
                                    t3.wrapping_add(r3.wrapping_mul(2))
                                } else {
                                    t3.wrapping_add(r3)
                                });
                                *rhsp.add(i) = ab as f64;
                                ri += 1;
                            }
                        }
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                for i in 0..NF {
                    let off = *TILE14_GA_OFF.get_unchecked(i);
                    let mut j = i;
                    while j < NF {
                        let idx = off + (j - i);
                        let own = (*tslot_a.add(idx))
                            .wrapping_add(if SMALL {
                                (*rslot_a.add(idx)).wrapping_mul(2)
                            } else {
                                *rslot_a.add(idx)
                            });
                        let acc = if !pool_nb {
                            own
                        } else {
                            let mut a = pc.wrapping_mul(own);
                            if let Some((tp, rp)) = la {
                                a = a.wrapping_add(
                                    (*tp.add(idx)).wrapping_add(if SMALL {
                                        (*rp.add(idx)).wrapping_mul(2)
                                    } else {
                                        *rp.add(idx)
                                    }),
                                );
                            }
                            if let Some((tp, rp)) = ra {
                                a = a.wrapping_add(
                                    (*tp.add(idx)).wrapping_add(if SMALL {
                                        (*rp.add(idx)).wrapping_mul(2)
                                    } else {
                                        *rp.add(idx)
                                    }),
                                );
                            }
                            a
                        };
                        *augp.add(idx) = acc as f64;
                        j += 1;
                    }
                    *augp.add(off) += ridge;
                    let ownb = (*tslot_b.add(i))
                        .wrapping_add(if SMALL {
                            (*rslot_b.add(i)).wrapping_mul(2)
                        } else {
                            *rslot_b.add(i)
                        });
                    let accb = if !pool_nb {
                        ownb
                    } else {
                        let mut a = pc.wrapping_mul(ownb);
                        if let Some((tp, rp)) = lb {
                            a = a.wrapping_add(
                                (*tp.add(i)).wrapping_add(if SMALL {
                                    (*rp.add(i)).wrapping_mul(2)
                                } else {
                                    *rp.add(i)
                                }),
                            );
                        }
                        if let Some((tp, rp)) = rb {
                            a = a.wrapping_add(
                                (*tp.add(i)).wrapping_add(if SMALL {
                                    (*rp.add(i)).wrapping_mul(2)
                                } else {
                                    *rp.add(i)
                                }),
                            );
                        }
                        a
                    };
                    *rhsp.add(i) = accb as f64;
                }
            }
        }
    }

    #[inline(always)]
    fn tile14_solve_pool<const NF: usize, const SMALL: bool>(
        &mut self,
        slot: usize,
        ring_base_a: usize,
        ring_base_b: usize,
    ) {
        let mut aug = std::mem::MaybeUninit::<[f64; TILE14_GA_LEN]>::uninit();
        let mut rhs = std::mem::MaybeUninit::<[f64; TILE14_MAXF]>::uninit();
        let augp = aug.as_mut_ptr() as *mut f64;
        let rhsp = rhs.as_mut_ptr() as *mut f64;
        self.tile14_build_pool::<NF, SMALL>(
            slot, ring_base_a, ring_base_b, augp, rhsp,
        );
        let ci = slot % 3;
        let base = slot * TILE14_B_LEN;
        let sh = self.t17_shift[ci];
        tile14_chol_solve::<NF>(
            augp as *const f64,
            rhsp as *const f64,
            &mut self.tile14_w[base..base + TILE14_B_LEN],
            sh,
        );
    }

    #[inline(always)]
    fn tile14_solve_pool_pair<const NF: usize, const SMALL: bool>(
        &mut self,
        slot_a: usize,
        slot_b: usize,
        ring_base_a: usize,
        ring_base_b: usize,
    ) {
        debug_assert_eq!(slot_a % 3, slot_b % 3);
        let mut aug_a = std::mem::MaybeUninit::<[f64; TILE14_GA_LEN]>::uninit();
        let mut rhs_a = std::mem::MaybeUninit::<[f64; TILE14_MAXF]>::uninit();
        let mut aug_b = std::mem::MaybeUninit::<[f64; TILE14_GA_LEN]>::uninit();
        let mut rhs_b = std::mem::MaybeUninit::<[f64; TILE14_MAXF]>::uninit();
        let aug_ap = aug_a.as_mut_ptr() as *mut f64;
        let rhs_ap = rhs_a.as_mut_ptr() as *mut f64;
        let aug_bp = aug_b.as_mut_ptr() as *mut f64;
        let rhs_bp = rhs_b.as_mut_ptr() as *mut f64;
        self.tile14_build_pool::<NF, SMALL>(slot_a, ring_base_a, ring_base_b, aug_ap, rhs_ap);
        self.tile14_build_pool::<NF, SMALL>(slot_b, ring_base_a, ring_base_b, aug_bp, rhs_bp);
        let ci = slot_a % 3;
        let base_a = slot_a * TILE14_B_LEN;
        let base_b = slot_b * TILE14_B_LEN;
        let sh = self.t17_shift[ci];
        #[cfg(target_arch = "aarch64")]
        {
            let wp = self.tile14_w.as_mut_ptr();
            unsafe {
                tile14_chol_solve_pair::<NF>(
                    aug_ap as *const f64,
                    rhs_ap as *const f64,
                    aug_bp as *const f64,
                    rhs_bp as *const f64,
                    wp.add(base_a),
                    wp.add(base_b),
                    sh,
                );
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            tile14_chol_solve::<NF>(
                aug_ap as *const f64,
                rhs_ap as *const f64,
                &mut self.tile14_w[base_a..base_a + TILE14_B_LEN],
                sh,
            );
            tile14_chol_solve::<NF>(
                aug_bp as *const f64,
                rhs_bp as *const f64,
                &mut self.tile14_w[base_b..base_b + TILE14_B_LEN],
                sh,
            );
        }
    }


    fn tile14_begin_row<const SMALL: bool>(&mut self, y: usize) {
        let slots = self.tile14_w.len() / TILE14_B_LEN;
        if slots == 0 {
            return;
        }
        if y == 0 {
            self.tile14_w.fill(0);
            self.tile14_row_cnt.fill(0);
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
        let large_flush = !SMALL;
        for slot in 0..slots {
            let cnt = self.tile14_row_cnt[slot] as usize;
            if cnt > 0 {
                let feats = unsafe {
                    self.tile14_feat_buf
                        .as_ptr()
                        .add(slot * TILE14_STRIDE * TILE14_B_LEN)
                };
                let ts = unsafe {
                    self.tile14_t_buf.as_ptr().add(slot * TILE14_STRIDE)
                };
                let row_a = &mut self.tile14_row_a[slot];
                let row_b = &mut self.tile14_row_b[slot];
                match slot % 3 {
                    0 => unsafe { flat_tile14_flush::<24>(row_a, row_b, feats, ts, cnt) },
                    1 => if large_flush {
                        unsafe { flat_tile14_flush::<26>(row_a, row_b, feats, ts, cnt) }
                    } else {
                        unsafe { flat_tile14_flush::<24>(row_a, row_b, feats, ts, cnt) }
                    },
                    _ => if large_flush {
                        unsafe { flat_tile14_flush::<35>(row_a, row_b, feats, ts, cnt) }
                    } else {
                        unsafe { flat_tile14_flush::<32>(row_a, row_b, feats, ts, cnt) }
                    },
                }
                self.tile14_row_cnt[slot] = 0;
            }
        }
        let prev = y - 1;
        let ring_idx = prev % self.fit_rows;
        let have_old = prev >= self.fit_rows;
        let ring_base_a = ring_idx * slots * TILE14_GA_LEN;
        let ring_base_b = ring_idx * slots * TILE14_B_LEN;
        let large = !SMALL;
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
                1 => if large {
                    tile14_roll_only::<26>(
                        row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                    )
                } else {
                    tile14_roll_only::<24>(
                        row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                    )
                },
                _ => if large {
                    tile14_roll_only::<35>(
                        row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                    )
                } else {
                    tile14_roll_only::<32>(
                        row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old,
                    )
                },
            }
        }
        if SMALL {
            if (y as u32 & self.solve_mask[0]) == 0 {
                let cols = slots / 3;
                for tx in 0..cols {
                    let slot = tx * 3;
                    self.tile14_solve_pool_pair::<24, true>(
                        slot, slot + 1, ring_base_a, ring_base_b,
                    );
                }
                let mut tx = 0usize;
                while tx + 1 < cols {
                    let slot = tx * 3 + 2;
                    self.tile14_solve_pool_pair::<32, true>(
                        slot, slot + 3, ring_base_a, ring_base_b,
                    );
                    tx += 2;
                }
                if tx < cols {
                    let slot = tx * 3 + 2;
                    self.tile14_solve_pool::<32, true>(slot, ring_base_a, ring_base_b);
                }
            }
        } else {
            let cols = slots / 3;
            let mut tx = (y & 1) ^ 1;
            while tx + 2 < cols {
                let a = tx * 3;
                let b = (tx + 2) * 3;
                self.tile14_solve_pool_pair::<24, false>(a, b, ring_base_a, ring_base_b);
                self.tile14_solve_pool_pair::<26, false>(a + 1, b + 1, ring_base_a, ring_base_b);
                tx += 4;
            }
            while tx < cols {
                let slot = tx * 3;
                self.tile14_solve_pool::<24, false>(slot, ring_base_a, ring_base_b);
                self.tile14_solve_pool::<26, false>(slot + 1, ring_base_a, ring_base_b);
                tx += 2;
            }
            let mut tx = (3usize.wrapping_add(y)) & 3;
            while tx + 4 < cols {
                let a = tx * 3 + 2;
                let b = (tx + 4) * 3 + 2;
                self.tile14_solve_pool_pair::<35, false>(a, b, ring_base_a, ring_base_b);
                tx += 8;
            }
            while tx < cols {
                let slot = tx * 3;
                self.tile14_solve_pool::<35, false>(slot + 2, ring_base_a, ring_base_b);
                tx += 4;
            }
        }
    }

    #[inline]
    fn flat_rm_begin_byte_small<
        const C: usize,
        const SMALL: bool,
        const RGB3: bool,
        const INT: bool,
    >(
        &mut self,
        x: usize,
        y: usize,
        c: usize,
    ) {
        let c = if C < 3 { C } else { c };
        if !RGB3 && self.flat_rm_err_cur.is_empty() {
            return;
        }
        if !INT {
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
        }
        let lanes = if RGB3 { 3usize } else { self.layout_channels.max(1) as usize };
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
            let left = if INT || x > 0 { cur.add(idx - step) } else { zero };
            let left2 = if INT || x > 1 { cur.add(idx - 2 * step) } else { zero };
            let up = if INT || y > 0 { prev.add(idx) } else { zero };
            let up_left = if INT || (y > 0 && x > 0) { prev.add(idx - step) } else { zero };
            let up_right = if INT || (y > 0 && x + 1 < width) {
                prev.add(idx + step)
            } else {
                zero
            };
            let up2 = if INT || y > 1 { prev2.add(idx) } else { zero };
            let prev_ch = if c > 0 { cur.add(idx - K) } else { zero };
            let bases_p = self.flat_rm_base.as_mut_ptr();
            let masses_p = self.flat_rm_mass.as_mut_ptr();
            let preds_p = self.flat_rm_preds.as_mut_ptr();
            let mut eavgs = [0u8; 8];
            let mut bins = [0u16; 8];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let l = vmovl_u8(vld1_u8(left));
                let u = vmovl_u8(vld1_u8(up));
                let ul = vmovl_u8(vld1_u8(up_left));
                let ur = vmovl_u8(vld1_u8(up_right));
                let l2 = vmovl_u8(vld1_u8(left2));
                let u2 = vmovl_u8(vld1_u8(up2));
                let mut acc = vaddq_u16(vshlq_n_u16::<1>(l), vshlq_n_u16::<1>(u));
                acc = vaddq_u16(acc, ul);
                acc = vaddq_u16(acc, ur);
                acc = vaddq_u16(acc, l2);
                acc = vaddq_u16(acc, u2);
                let eavgv = vshrq_n_u16::<3>(acc);
                vst1_u8(eavgs.as_mut_ptr(), vmovn_u16(eavgv));
                if c != 0 {
                    let pv = vmovl_u8(vld1_u8(prev_ch));
                    let p2 = vshlq_n_u16::<1>(pv);
                    let e8 = vaddq_u16(eavgv, vdupq_n_u16(8));
                    let one = vdupq_n_u16(1);
                    let mut b = vandq_u16(vcgtq_u16(p2, eavgv), one);
                    b = vaddq_u16(b, vandq_u16(vcgtq_u16(pv, eavgv), one));
                    b = vaddq_u16(b, vandq_u16(vcgtq_u16(pv, e8), one));
                    vst1q_u16(bins.as_mut_ptr(), b);
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for a in 0..8usize {
                eavgs[a] = ((2 * *left.add(a) as u32
                    + 2 * *up.add(a) as u32
                    + *up_left.add(a) as u32
                    + *up_right.add(a) as u32
                    + *left2.add(a) as u32
                    + *up2.add(a) as u32)
                    >> 3) as u8;
            }
            let cq = c & 3;
            const RM_ROW_OFF: [usize; 8] = [0, 256, 512, 768, 1024, 1280, 1536, 1792];
            let cdf_ptr = self.flat_rm_cdf.as_ptr();
            macro_rules! rm_setup {
                ($new:expr, $a:expr) => {{
                    let a = $a;
                    let eavg = *eavgs.get_unchecked(a) as usize;
                    let q = *FLAT_RM_Q.get_unchecked(eavg) as usize;
                    let bin = {
                        #[cfg(target_arch = "aarch64")]
                        {
                            let mut b = *bins.get_unchecked(a) as usize;
                            if a == 6 {
                                b = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
                            }
                            b
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            let p = *prev_ch.add(a) as usize;
                            let mut b = (p * 2 > eavg) as usize
                                + (p > eavg) as usize
                                + (p > eavg + 8) as usize;
                            if a == 6 {
                                b = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
                            }
                            b
                        }
                    };
                    let h = if a == 7 {
                        let bin3 = ((self.flat_tile_pred as u32 >> 4) & 7) as usize;
                        (q << 5) | (bin3 << 2) | (cq & 3)
                    } else {
                        (q << 4) | (bin << 2) | (cq & 3)
                    };
                    let base = (RM_ROW_OFF[$new] + h) * FLAT_RM_ROW;
                    let row = cdf_ptr.add(base);
                    *bases_p.add($new) = row as usize;
                    *masses_p.add($new) = *row.add(FLAT_RM_R0_OFF) as u32;
                    let pbyte = if a == 6 || a == 7 {
                        self.flat_tile_pred
                    } else if a == 5 {
                        self.flat_med_ref as i32
                    } else {
                        *self.pred_bytes.get_unchecked(a) as i32
                    };
                    *preds_p.add($new) = pbyte;
                }};
            }
            if SMALL {
                rm_setup!(0, 0);
                rm_setup!(1, 1);
                rm_setup!(2, 2);
                rm_setup!(3, 3);
                rm_setup!(4, 4);
                rm_setup!(5, 6);
                *bases_p.add(6) = 0;
                *bases_p.add(7) = 0;
                *masses_p.add(6) = 0;
                *masses_p.add(7) = 0;
                *preds_p.add(6) = 0;
                *preds_p.add(7) = 0;
            } else {
                rm_setup!(0, 0);
                rm_setup!(1, 1);
                rm_setup!(2, 2);
                rm_setup!(3, 3);
                rm_setup!(4, 4);
                rm_setup!(5, 5);
                rm_setup!(6, 6);
                rm_setup!(7, 7);
            }
        }
    }

    #[inline]
    fn flat_rm_begin_byte<
        const C: usize,
        const SMALL: bool,
        const EXT: bool,
        const RGB3: bool,
        const INT: bool,
    >(
        &mut self,
        x: usize,
        y: usize,
        c: usize,
    ) {
        let c = if C < 3 { C } else { c };
        if SMALL || !EXT {
            self.flat_rm_begin_byte_small::<C, SMALL, RGB3, INT>(x, y, c);
            return;
        }
        if !RGB3 && self.flat_rm_err_cur.is_empty() {
            return;
        }
        if !INT {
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
        }
        const MAPS: usize = 11;
        let lanes = if RGB3 { 3usize } else { self.layout_channels.max(1) as usize };
        let width = self.layout_width;
        let step = lanes * MAPS;
        let idx = (x * lanes + c) * MAPS;
        const ZERO: [u8; 16] = [0; 16];
        let cur = self.flat_rm_err_cur.as_ptr();
        let prev = self.flat_rm_err_prev.as_ptr();
        let prev2 = self.flat_rm_err_prev2.as_ptr();
        let zero = ZERO.as_ptr();
        unsafe {
            let left = if INT || x > 0 { cur.add(idx - step) } else { zero };
            let left2 = if INT || x > 1 { cur.add(idx - 2 * step) } else { zero };
            let up = if INT || y > 0 { prev.add(idx) } else { zero };
            let up_left = if INT || (y > 0 && x > 0) { prev.add(idx - step) } else { zero };
            let up_right = if INT || (y > 0 && x + 1 < width) {
                prev.add(idx + step)
            } else {
                zero
            };
            let up2 = if INT || y > 1 { prev2.add(idx) } else { zero };
            let prev_ch = if c > 0 { cur.add(idx - MAPS) } else { zero };
            let bases_p = self.flat_rm_base.as_mut_ptr();
            let masses_p = self.flat_rm_mass.as_mut_ptr();
            let preds_p = self.flat_rm_preds8.as_mut_ptr();
            let mut eavgs = [0u8; 16];
            let mut sbs = [0u16; 16];
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let vzero = vdupq_n_s16(0);
                let vone = vdupq_n_u16(1);
                macro_rules! abs_avg {
                    ($off:expr, $dst:expr) => {{
                        let ls = vmovl_s8(vld1_s8(left.add($off) as *const i8));
                        let us = vmovl_s8(vld1_s8(up.add($off) as *const i8));
                        let uls = vmovl_s8(vld1_s8(up_left.add($off) as *const i8));
                        let urs = vmovl_s8(vld1_s8(up_right.add($off) as *const i8));
                        let l2 = vreinterpretq_u16_s16(vabsq_s16(vmovl_s8(
                            vld1_s8(left2.add($off) as *const i8),
                        )));
                        let u2 = vreinterpretq_u16_s16(vabsq_s16(vmovl_s8(
                            vld1_s8(up2.add($off) as *const i8),
                        )));
                        let l = vreinterpretq_u16_s16(vabsq_s16(ls));
                        let u = vreinterpretq_u16_s16(vabsq_s16(us));
                        let ul = vreinterpretq_u16_s16(vabsq_s16(uls));
                        let ur = vreinterpretq_u16_s16(vabsq_s16(urs));
                        let mut acc = vaddq_u16(vshlq_n_u16::<1>(l), vshlq_n_u16::<1>(u));
                        acc = vaddq_u16(acc, ul);
                        acc = vaddq_u16(acc, ur);
                        acc = vaddq_u16(acc, l2);
                        acc = vaddq_u16(acc, u2);
                        let eavgv = vshrq_n_u16::<3>(acc);
                        vst1_u8(eavgs.as_mut_ptr().add($dst), vmovn_u16(eavgv));
                        let sum = vaddq_s16(
                            vshlq_n_s16::<1>(vaddq_s16(ls, us)),
                            vaddq_s16(uls, urs),
                        );
                        let sg = vandq_u16(vcgeq_s16(sum, vzero), vone);
                        let mut sb = vshlq_n_u16::<10>(sg);
                        if c != 0 {
                            let pv = vreinterpretq_u16_s16(vabsq_s16(vmovl_s8(
                                vld1_s8(prev_ch.add($off) as *const i8),
                            )));
                            let p2 = vshlq_n_u16::<1>(pv);
                            let e8 = vaddq_u16(eavgv, vdupq_n_u16(8));
                            let mut b = vandq_u16(vcgtq_u16(p2, eavgv), vone);
                            b = vaddq_u16(b, vandq_u16(vcgtq_u16(pv, eavgv), vone));
                            b = vaddq_u16(b, vandq_u16(vcgtq_u16(pv, e8), vone));
                            sb = vorrq_u16(sb, vshlq_n_u16::<2>(b));
                        }
                        vst1q_u16(sbs.as_mut_ptr().add($off), sb);
                    }};
                }
                abs_avg!(0, 0);
                abs_avg!(8, 8);
            }
            #[cfg(not(target_arch = "aarch64"))]
            for a in 0..11usize {
                let lv = *left.add(a) as i8 as i32;
                let uv = *up.add(a) as i8 as i32;
                let ulv = *up_left.add(a) as i8 as i32;
                let urv = *up_right.add(a) as i8 as i32;
                let l2v = *left2.add(a) as i8 as i32;
                let u2v = *up2.add(a) as i8 as i32;
                eavgs[a] = ((2 * lv.unsigned_abs()
                    + 2 * uv.unsigned_abs()
                    + ulv.unsigned_abs()
                    + urv.unsigned_abs()
                    + l2v.unsigned_abs()
                    + u2v.unsigned_abs())
                    >> 3)
                    .min(255) as u8;
            }
            let cq = c & 3;
            let cdf_ptr = self.flat_rm_cdf.as_ptr();
            macro_rules! rm_setup {
                ($new:expr, $a:expr, $rowoff:expr) => {{
                    let a = $a;
                    let eavg = *eavgs.get_unchecked(a) as usize;
                    let q = *FLAT_RM_Q.get_unchecked(eavg) as usize;
                    let h = if a == 7 {
                        let bin3 = ((self.flat_tile_pred as u32 >> 4) & 7) as usize;
                        (q << 6) | (bin3 << 2) | (cq & 3)
                    } else {
                        #[cfg(target_arch = "aarch64")]
                        let sb = *sbs.get_unchecked(a) as usize;
                        #[cfg(not(target_arch = "aarch64"))]
                        let sb = {
                            let p = (*prev_ch.add(a) as i8).unsigned_abs() as usize;
                            let mut bin = (p * 2 > eavg) as usize
                                + (p > eavg) as usize
                                + (p > eavg + 8) as usize;
                            if a == 6 {
                                bin = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
                            }
                            let lv = *left.add(a) as i8 as i32;
                            let uv = *up.add(a) as i8 as i32;
                            let ulv = *up_left.add(a) as i8 as i32;
                            let urv = *up_right.add(a) as i8 as i32;
                            let sgn = ((2 * (lv + uv) + ulv + urv) >= 0) as usize;
                            (sgn << 10) | (bin << 2)
                        };
                        (q << 5) | sb | (cq & 3)
                    };
                    let base = ($rowoff + h) * FLAT_RM_ROW;
                    let row = cdf_ptr.add(base);
                    *bases_p.add($new) = row as usize;
                    *masses_p.add($new) = *row.add(FLAT_RM_R0_OFF) as u32;
                    let pbyte = if a >= 8 {
                        match a {
                            8 => self.flat_right2_pred,
                            9 => self.flat_left2_pred,
                            _ => self.flat_raw_up,
                        }
                    } else if a == 6 || a == 7 {
                        self.flat_tile_pred
                    } else if a == 5 {
                        self.flat_med_ref as i32
                    } else {
                        *self.pred_bytes.get_unchecked(a) as i32
                    };
                    *preds_p.add($new) = pbyte as u8;
                }};
            }
            rm_setup!(0, 0, 0);
            rm_setup!(1, 1, 2048);
            rm_setup!(2, 2, 4096);
            rm_setup!(3, 3, 6144);
            rm_setup!(4, 4, 8192);
            rm_setup!(5, 5, 10240);
            rm_setup!(7, 7, 14336);
            rm_setup!(8, 8, 15360);
            rm_setup!(9, 9, 17408);
            rm_setup!(10, 10, 19456);
        }
    }

    /// Dedicated start-of-byte path for the flat-top5 profile.
    #[inline]
    fn start_byte_flat_top5<const SMALL: bool, const EXT: bool>(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        macro_rules! call_c {
            ($k:expr, $cv:expr) => {{
                if img.bits <= 8 && x >= 5 && y >= 4 && x + 2 < img.width as usize {
                    if SMALL || x + 9 < img.width as usize {
                        self.start_byte_flat_top5_impl::<$k, SMALL, EXT, true, true, false, false>(
                            img, x, y, $cv, aux,
                        )
                    } else {
                        self.start_byte_flat_top5_impl::<$k, SMALL, EXT, true, false, false, false>(
                            img, x, y, $cv, aux,
                        )
                    }
                } else {
                    self.start_byte_flat_top5_impl::<$k, SMALL, EXT, false, false, false, false>(
                        img, x, y, $cv, aux,
                    )
                }
            }};
        }
        match c {
            0 => call_c!(0, 0),
            1 => call_c!(1, 1),
            2 => call_c!(2, 2),
            _ => call_c!(255, c),
        }
    }

    /// Channel-specialized dispatch for the fused/fast flat-top5 encode loop.
    #[inline(always)]
    pub fn start_byte_flat_full_c<const C: usize, const SMALL: bool, const EXT: bool>(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
    ) {
        if img.bits <= 8 && x >= 5 && y >= 4 && x + 2 < img.width as usize {
            if SMALL || x + 9 < img.width as usize {
                self.start_byte_flat_top5_impl::<C, SMALL, EXT, true, true, true, true>(
                    img, x, y, C, 0,
                )
            } else {
                self.start_byte_flat_top5_impl::<C, SMALL, EXT, true, false, true, true>(
                    img, x, y, C, 0,
                )
            }
        } else {
            self.start_byte_flat_top5_impl::<C, SMALL, EXT, false, false, true, true>(
                img, x, y, C, 0,
            )
        }
    }

    #[inline(always)]
    pub fn start_byte_flat_full_c_flags<const C: usize, const SMALL: bool, const EXT: bool>(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        interior: bool,
        feat: bool,
    ) {
        if interior {
            if feat {
                self.start_byte_flat_top5_impl::<C, SMALL, EXT, true, true, true, true>(
                    img, x, y, C, 0,
                )
            } else {
                self.start_byte_flat_top5_impl::<C, SMALL, EXT, true, false, true, true>(
                    img, x, y, C, 0,
                )
            }
        } else {
            self.start_byte_flat_top5_impl::<C, SMALL, EXT, false, false, true, true>(
                img, x, y, C, 0,
            )
        }
    }


    #[inline(always)]
    pub fn start_byte_flat_full_c_dispatch(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        if self.small28 {
            self.start_byte_flat_top5::<true, false>(img, x, y, c, aux);
        } else if self.use_ext {
            self.start_byte_flat_top5::<false, true>(img, x, y, c, aux);
        } else {
            self.start_byte_flat_top5::<false, false>(img, x, y, c, aux);
        }
    }

    #[inline(never)]
    fn start_byte_flat_top5_impl<
        const C: usize,
        const SMALL: bool,
        const EXT: bool,
        const INT: bool,
        const FEAT: bool,
        const RGB3: bool,
        const AUX0: bool,
    >(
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
        if !RGB3 {
            self.cur_x = x as u32;
            self.cur_c = c as u8;
            self.flat_rm_bypass = false;
        }
        if !INT && x == 0 && c == 0 {
            self.tile14_begin_row::<SMALL>(y);
        }
        let channels = if RGB3 { 3usize } else { img.channels as usize };
        let mut f = Frame::new(img);
        if RGB3 {
            f.ch = 3;
        }
        let (xi, yi) = (x as isize, y as isize);
        let interior = INT;
        let feat_interior = FEAT;
        let stride = img.width as usize * channels;
        let chn = channels as isize;
        let base_row = unsafe {
            img.samples.as_ptr().add((y * img.width as usize + x) * channels)
        };
        let getw = |dx: isize, dy: isize, cc: usize| -> u32 {
            if SMALL {
                f.get_window(xi + dx, yi + dy, cc, feat_interior)
            } else if feat_interior {
                let off = dy * stride as isize + dx * chn + cc as isize;
                unsafe { (*base_row.offset(off) & 0xff) as u32 }
            } else {
                f.get(xi + dx, yi + dy, cc)
            }
        };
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
            self.fill_source_cache::<INT, RGB3>(&f, x, y, interior, l);
        }
        let (pc_cur, pc_left) = if c > 0 {
            if interior {
                (
                    getw(0, 0, c - 1),
                    getw(-1, 0, c - 1),
                )
            } else {
                (getw(0, 0, c - 1), getw(-1, 0, c - 1))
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
                    getw(0, 0, c - 2),
                    getw(-1, 0, c - 2),
                )
            } else {
                (getw(0, 0, c - 2), getw(-1, 0, c - 2))
            }
        } else {
            (l, ul)
        };
        let sat_r = c == 1
            && (INT || x > 0)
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
        if !SMALL {
            self.flat_med_ref = med as u8;
        }
        self.flat_res_base = (c * 32 + transfer_act as usize) << 5;

        let v7_blue_interior = c == 2 && (INT || x > 0) && (INT || y > 0);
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
            && (INT || x + 1 < img.width as usize)
            && (self.src_cache.l ^ self.src_cache.ur) & 0x00ff_0000 == 0;

        let mut h4 = 0u32;
        let mut h5 = 0u32;
        let mut h7 = 0u32;
        let mut h8 = 0u32;
        let mut h13 = 0u32;
        // Four active context models: slot 12 (cross-channel), slot 1
        // (left), slot 8 (2x2 quantised), slot 13 (two previous channels).
        let ch = c as u32 + 1;
        let salt = if (AUX0 || aux == 0) && c < 3 {
            FLAT_BYTE_SALTS[c]
        } else {
            mix2(
                ch.wrapping_mul(0x9E37_79B1) ^ aux.wrapping_mul(0x85EB_CA77),
                0x5EED_1234,
            )
        };
        if c > 0 {
            let rsh = c.min(3) as u32 * 8;
            let raw_l = (self.src_cache.l >> rsh) & 0xff;
            let q = if c == 2 {
                (flat_s(pc_cur as i32 - pc2_cur as i32).clamp(-3, 3) + 4) as u32
            } else {
                (flat_s(pc_cur as i32 - pc_left as i32).clamp(-7, 7) + 8) as u32
            };
            h8 = mix2(salt ^ 0xDDDD_EEEE, (q << 8) | raw_l);
        } else {
            let sh = c.min(3) as u32 * 8 + 4;
            let rl = (self.src_cache.l >> sh) & 15;
            let ru = (self.src_cache.u >> sh) & 15;
            let rul = (self.src_cache.ul >> sh) & 15;
            let rur = (self.src_cache.ur >> sh) & 15;
            let pair_a = Q4_PAIR_MIX[((rl << 4) | ru) as usize];
            let pair_b = Q4_PAIR_MIX[((rul << 4) | rur) as usize];
            let base_spatial = mix2(mix2(pair_a, pair_b), salt);
            h8 = mix2(salt ^ 0xDDDD_EEEE, base_spatial);
        }
        // V21 unified directional cross-channel delta contexts (slots 4/5/7).
        let raw_l = self.src_cache.l;
        let raw_u = self.src_cache.u;
        let gl = (raw_l >> 8) & 255;
        let bl = (raw_l >> 16) & 255;
        let bgl = bl.wrapping_sub(gl) & 255;
        let gu = (raw_u >> 8) & 255;
        let bu = (raw_u >> 16) & 255;
        let bgu = bu.wrapping_sub(gu) & 255;
        let has_prev = c > 0;
        let (pdh, pdv, pdur) = if has_prev {
            let pch = c - 1;
            let pc_up = getw(0, -1, pch) & 0xff;
            let pc_ur = getw(1, -1, pch) & 0xff;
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
            h4 = mix2(
                mix2(salt ^ 0x1111_0003, l),
                mix2(pdh, 0x1234 | 0x10000),
            );
        }
        if c > 0 {
            h7 = mix2(
                mix2(salt ^ 0x1111_0006, ur),
                mix2(pdur, 0x4567 | 0x10000),
            );
        }
        if !SMALL {
            h5 = mix2(
                salt ^ 0x1000_005F,
                ((gl as u32) << 8) | bgl as u32,
            );
        }
        if c == 0 {
            let raw_g_l = (self.src_cache.l >> 8) & 255;
            h4 = mix2(
                salt ^ 0x2222_0003,
                ((l as u32) << 16) | ((u as u32) << 8) | raw_g_l,
            );
            let key7 = (((l >> 4) as u32) << 12)
                | (((u >> 4) as u32) << 8)
                | (((ul >> 4) as u32) << 4)
                | ((ur >> 4) as u32);
            h7 = mix2(salt ^ 0x2222_0006, key7);
        } else if c == 1 {
            h4 = mix2(salt, (pc_cur << 8) | l);
        }
        let has_prev2 = c > 1;
        let (p2dh, p2dv, pdul) = if has_prev {
            let pch = c - 1;
            let pc_ul = getw(-1, -1, pch) & 0xff;
            let (a, b) = if has_prev2 {
                let pch2 = c - 2;
                let p2c = pc2_cur & 0xff;
                let p2l = pc2_left & 0xff;
                let p2u = getw(0, -1, pch2) & 0xff;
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
        let bm = self.big_mask as u32;
        if SMALL {
        self.flat_ext_hashes[0] = (if has_prev {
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
        }) & bm;
        self.flat_ext_hashes[1] = (if has_prev {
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
        }) & bm;
        self.flat_ext_hashes[2] = (if SMALL {
            if has_prev {
                mix2(mix2(salt ^ 0x1111_0005, ul), mix2(pdul, 0x3456 | 0x10000))
            } else {
                mix2(
                    salt ^ 0x2222_0005,
                    (cur_dh << 12) | (cur_dv << 4) | (l >> 4),
                )
            }
        } else {
            let gur = (self.src_cache.ur >> 8) & 255;
            let key = if c == 0 {
                ((gur as u32) << 8) | bgl as u32
            } else if c == 1 {
                ((gl as u32) << 8) | gur as u32
            } else {
                ((bgl as u32) << 8) | bgu as u32
            };
            mix2(salt ^ 0x1000_0067, key)
        }) & bm;
        } else {
            self.flat_ext_hashes = [0; 4];
        }
        let ctx1 = if c > 0 { pc_cur as u8 } else { l as u8 };
        self.direct_base = ((c.min(3) as u32) << 16) | ctx1 as u32;
        if c == 0 {
            let key13 = ((l as u32) << 24)
                | ((u as u32) << 16)
                | ((ul as u32) << 8)
                | ur as u32;
            h13 = mix2(salt, key13);
        } else if c == 2 {
            h13 = mix2(salt, (pc2_cur << 8) | pc_cur);
        } else if c == 1 {
            if (INT || x > 0)
                && (INT || y > 0)
                && (INT || x + 1 < img.width as usize)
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
                h13 = mix2(salt ^ 0x6D2B_79F5, key);
            } else {
                let qd = grad8(green_dd);
                h13 = mix2(mix2(salt, l), mix2(u, qd));
            }
        } else {
            let r0 = getw(0, 0, 0);
            let g = getw(0, 0, 1);
            h13 = mix2(mix2(mix2(salt, r0), mix2(g, l)), 0x0e);
        }
        // V21 fifth context in the match input lane: previous channel's
        // raw-source 5-bit 2x2 neighbourhood (green is the previous raw
        // channel for red and blue, red for green).
        if SMALL {
            self.flat_ctx5_hash = 0;
        } else {
            self.flat_ctx5_hash = mix2(
                salt ^ 0x1000_0062,
                ((gu as u32) << 8) | bgu as u32,
            ) & self.big_mask as u32;
        }
        if c == 1 || c == 2 {
            let pch = c - 1;
            let pc_up = if interior {
                let chn = channels;
                let idx = ((y - 1) * img.width as usize + x) * chn + pch;
                unsafe { *img.samples.get_unchecked(idx) as u32 }
            } else {
                getw(0, -1, pch) as u32
            };
            let pc_u = pc_cur & 255;
            let pc_l = pc_left & 255;
            if c == 1 {
                let pc_ur = if (INT || y > 0) && (INT || x + 1 < img.width as usize) {
                    getw(1, -1, 0) as u32
                } else {
                    ur & 255
                };
                if !SMALL {
                    self.extra_hashes[0] = mix2(
                        salt ^ 0x5555_0018,
                        mix2(
                            ((pc_u >> 3) << 8) | (pc_l >> 3),
                            (l & 255) >> 3,
                        ),
                    ) & bm;
                }
                self.extra_hashes[1] = mix2(
                    salt ^ 0x8888_0002,
                    ((pc_u >> 2) << 16) | ((pc_ur >> 2) << 8) | ((ur & 255) >> 2),
                ) & bm;
                if !SMALL {
                    self.extra_hashes[2] = mix2(
                        salt ^ 0x5555_000A,
                        ((pc_u >> 2) << 16) | ((pc_up >> 2) << 8) | ((u & 255) >> 2),
                    ) & bm;
                }
            } else {
                let pc2_u = pc2_cur & 255;
                let pc2_l = pc2_left & 255;
                if !SMALL {
                    self.extra_hashes[0] = mix2(
                        salt ^ 0x3333_000B,
                        (pc_u << 16) | (pc_l << 8) | (l & 255),
                    ) & bm;
                }
                self.extra_hashes[1] = mix2(
                    salt ^ 0x3333_000C,
                    (pc2_u << 16) | (pc2_l << 8) | (l & 255),
                ) & bm;
                if !SMALL {
                    self.extra_hashes[2] = mix2(
                        salt ^ 0x3333_001E,
                        (pc_u << 16) | (pc_up << 8) | (u & 255),
                    ) & bm;
                }
            }
        }
        h4 &= bm;
        h5 &= bm;
        h7 &= bm;
        h8 &= bm;
        h13 &= bm;
        let pb = 1u32;
        let ps = unsafe { *self.salts.get_unchecked(pb as usize) };
        let raw = self.direct_base | (pb << 8);
        let masks = self.flat_masks.as_ptr();
        unsafe {
            let ct = self.flat_ct.as_ref().unwrap_unchecked();
            let idx0 = ((raw as u32) & *masks) as usize;
            *self.idx.get_unchecked_mut(0) = idx0 as u32;
            ct[0].prefetch_premasked::<SMALL>(idx0);
            macro_rules! pf_ctx_dense {
                ($a:expr, $slot:expr) => {{
                    let idx = ($slot ^ ps) as usize;
                    *self.idx.get_unchecked_mut($a) = idx as u32;
                    ct.get_unchecked($a).prefetch_premasked::<SMALL>(idx);
                }};
            }
            if SMALL {
                pf_ctx_dense!(1, h4);
                pf_ctx_dense!(2, h7);
                pf_ctx_dense!(3, h8);
                pf_ctx_dense!(4, h13);
            } else {
                pf_ctx_dense!(1, h4);
                pf_ctx_dense!(2, h5);
                pf_ctx_dense!(3, h7);
                pf_ctx_dense!(4, h8);
                pf_ctx_dense!(5, h13);
            }
            if !SMALL {
                let c5 = self.flat_c5_16.as_ref().unwrap_unchecked();
                let idx5 = (self.flat_ctx5_hash ^ ps) as usize;
                self.flat_ctx5_idx = idx5;
                c5.prefetch_premasked::<SMALL>(idx5);
            }
            if c == 1 || c == 2 {
                if SMALL {
                    let idx = (self.extra_hashes[1] ^ ps) as usize;
                    self.extra_idx[0] = idx as u32;
                    self.extra_ct[0].prefetch_premasked::<SMALL>(idx);
                } else {
                    macro_rules! pf_extra {
                        ($e:expr) => {{
                            let idx = (*self.extra_hashes.get_unchecked($e) ^ ps) as usize;
                            *self.extra_idx.get_unchecked_mut($e) = idx as u32;
                            self.extra_ct.get_unchecked($e).prefetch_premasked::<SMALL>(idx);
                        }};
                    }
                    pf_extra!(0);
                    pf_extra!(1);
                    pf_extra!(2);
                }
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
        self.pred_bytes[0] = p0 as u8;
        self.pred_bytes[1] = p1 as u8;
        let mut p16 = if c < 3 && (INT || x >= 2) && (INT || y >= 2) {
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
                    let chn = channels;
                    let idx = ((y - 2) * img.width as usize + (x - 2)) * chn + c;
                    unsafe { *img.samples.get_unchecked(idx) as u32 }
                } else {
                    getw(-2, -2, c)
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
        let p21 = if c == 2 && (INT || x > 0) && (INT || y > 0) {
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

            p
        } else if c == 2 {
            l.wrapping_add(pc_left).wrapping_sub(pc_cur) & 255
        } else {
            cc_horiz
        };
        if c == 2
            && (INT || x > 0)
            && (INT || y > 0)
            && activity == 0
            && p16 == l
        {
            if blue_eg != 0 {
                p16 = flat_b(l32 - blue_eg.signum()) as u32;
            } else if ur != l && (INT || x + 1 < img.width as usize) {
                p16 = flat_b(l32 + flat_s(ur32 - l32).signum()) as u32;
            }
        }
        if c == 2
            && (INT || x > 0)
            && (INT || y > 0)
            && activity != 0
            && b7_eg.abs() == 1
            && b7_er != 0
            && (b7_er - b7_eg).abs() <= 3
            && (p16 == p0 || p16 == gap)
        {
            p16 = flat_b(b7_med - pc_cur as i32) as u32;
        }
        if c == 1
            && (INT || x > 0)
            && (INT || y > 0)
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
                let chn = channels;
                let idx = ((y - 1) * img.width as usize + x) * chn + pch;
                unsafe { *img.samples.get_unchecked(idx) as i32 }
            } else {
                getw(0, -1, pch) as i32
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
        self.pred_bytes[2] = p2_value as u8;
        self.pred_bytes[3] = p21 as u8;
        let old23 = if chroma {
            flat_b(u32 + 3 * flat_s(l32 - ul32) / 4) as u32
        } else {
            c8(u32 + 3 * (l32 - ul32) / 4)
        };
        let p10a_apply = (INT || x > 0)
            && (INT || y > 0)
            && (INT || x + 1 < img.width as usize)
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
            && (INT || x >= 2)
            && (INT || y >= 2)
            && (INT || x + 1 < img.width as usize)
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
        let p23 = if c == 2 && (INT || x > 0) && (INT || y > 0) && (INT || x + 1 < img.width as usize) {
            let g0 = pc_cur as i32;
            let d0 = pc2_cur as i32;
            let (g_l, d_l) = (pc_left as i32, pc2_left as i32);
            if g0 == g_l && d0 == d_l {
                left_exact = true;
                best_cost_out = 0;
                l
            } else {
                let (g_u, g_ur, g_ul, d_u, d_ur, d_ul) = if interior {
                    let chn = channels;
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
                        getw(0, -1, 1) as i32,
                        getw(1, -1, 1) as i32,
                        getw(-1, -1, 1) as i32,
                        getw(0, -1, 0) as i32,
                        getw(1, -1, 0) as i32,
                        getw(-1, -1, 0) as i32,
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
        self.pred_bytes[4] = p4_value as u8;


        self.ch = c.min(3);
        if !RGB3 {
            self.extra_on = self.ch == 1 || self.ch == 2;
        }
        let gate_state = if SMALL {
            if AUX0 || aux == 0 {
                let raw_high = if RGB3 || channels >= 3 {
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
            }
        } else {
            0
        };
        let mut right_pred_val = l32;
        {
            let ch_t = c.min(2);
            let tx = x / TILE14_STRIDE;
            let slot = tx * 3 + ch_t;
            let nf = match ch_t {
                0 => 18,
                1 => 21,
                _ => 26,
            };
            let mut nfe = nf;
            let fp = unsafe {
                let cnt = *self.tile14_row_cnt.get_unchecked(slot) as usize;
                let g = cnt >> 2;
                let smp = cnt & 3;
                self.tile14_feat_buf
                    .as_mut_ptr()
                    .add(slot * TILE14_STRIDE * TILE14_B_LEN)
                    .add(g * (TILE14_B_LEN * 4))
                    .add(smp)
            };
            let mut cur_feats = [0i32; TILE14_B_LEN];
            let cur_fp = cur_feats.as_mut_ptr();
            if c < 3 {
            if SMALL {
                unsafe {
                    { let v = (flat_s(u as i32 - l32)); *cur_fp.add(0) = v; *fp.add(0 * 4) = v as i8; }
                    { let v = (flat_s(ul as i32 - l32)); *cur_fp.add(1) = v; *fp.add(1 * 4) = v as i8; }
                    { let v = (flat_s(ur as i32 - l32)); *cur_fp.add(2) = v; *fp.add(2 * 4) = v as i8; }
                    { let v = (flat_s(ll as i32 - l32)); *cur_fp.add(3) = v; *fp.add(3 * 4) = v as i8; }
                    { let v = (flat_s(uu as i32 - l32)); *cur_fp.add(4) = v; *fp.add(4 * 4) = v as i8; }
                    { let v = (flat_s(uuu as i32 - l32)); *cur_fp.add(5) = v; *fp.add(5 * 4) = v as i8; }
                    { let v = (flat_s(lll as i32 - l32)); *cur_fp.add(6) = v; *fp.add(6 * 4) = v as i8; }
                    { let v = (flat_s(nne as i32 - l32)); *cur_fp.add(7) = v; *fp.add(7 * 4) = v as i8; }
                    { let v = (flat_s(uur as i32 - l32)); *cur_fp.add(8) = v; *fp.add(8 * 4) = v as i8; }
                    { let v = (flat_s(lul as i32 - l32)); *cur_fp.add(9) = v; *fp.add(9 * 4) = v as i8; }
                    match ch_t {
                        0 => {
                            let sc = self.src_cache;
                            let raw_gu = ((sc.u >> 8) & 255) as i32;
                            let raw_gl = ((sc.l >> 8) & 255) as i32;
                            let raw_gul = ((sc.ul >> 8) & 255) as i32;
                            let raw_gur = ((sc.ur >> 8) & 255) as i32;
                            let raw_guu = if (INT || y >= 2) { getw(0, -2, 1) as i32 } else { 0 };
                            { let v = (flat_s(raw_gu - raw_gl)); *cur_fp.add(10) = v; *fp.add(10 * 4) = v as i8; }
                            { let v = (flat_s(raw_gul - raw_gl)); *cur_fp.add(11) = v; *fp.add(11 * 4) = v as i8; }
                            { let v = (flat_s(raw_gur - raw_gl)); *cur_fp.add(12) = v; *fp.add(12 * 4) = v as i8; }
                            { let v = (flat_s(raw_guu - raw_gl)); *cur_fp.add(13) = v; *fp.add(13 * 4) = v as i8; }
                            let c2l = ((((sc.l >> 16) & 255) - ((sc.l >> 8) & 255)) as i32) & 255;
                            let c2u = ((((sc.u >> 16) & 255) - ((sc.u >> 8) & 255)) as i32) & 255;
                            let c2ul = ((((sc.ul >> 16) & 255) - ((sc.ul >> 8) & 255)) as i32) & 255;
                            let c2ur = ((((sc.ur >> 16) & 255) - ((sc.ur >> 8) & 255)) as i32) & 255;
                            let c2ll = if (INT || x >= 2) { getw(-2, 0, 2) as i32 } else { 0 };
                            { let v = (flat_s(c2l - c2u)); *cur_fp.add(14) = v; *fp.add(14 * 4) = v as i8; }
                            { let v = (flat_s(c2ul - c2l)); *cur_fp.add(15) = v; *fp.add(15 * 4) = v as i8; }
                            { let v = (flat_s(c2ur - c2l)); *cur_fp.add(16) = v; *fp.add(16 * 4) = v as i8; }
                            { let v = (flat_s(c2ll - c2l)); *cur_fp.add(17) = v; *fp.add(17 * 4) = v as i8; }
                            let raw_gll = if (INT || x >= 2) { getw(-2, 0, 1) as i32 } else { 0 };
                            let raw_glul = if (INT || x >= 2) && (INT || y > 0) { getw(-2, -1, 1) as i32 } else { 0 };
                            let raw_guul = if (INT || x > 0) && (INT || y >= 2) { getw(-1, -2, 1) as i32 } else { 0 };
                            { let v = (flat_s(raw_gll - raw_gl)); *cur_fp.add(18) = v; *fp.add(18 * 4) = v as i8; }
                            { let v = (flat_s(raw_glul - raw_gl)); *cur_fp.add(19) = v; *fp.add(19 * 4) = v as i8; }
                            { let v = (flat_s(raw_guul - raw_gl)); *cur_fp.add(20) = v; *fp.add(20 * 4) = v as i8; }
                            let c2_lx = if (INT || x > 0) { getw(-1, 0, 2) as i32 } else { 0 };
                            let c2_lul = if (INT || x >= 2) && (INT || y > 0) { getw(-2, -1, 2) as i32 } else { 0 };
                            { let v = (flat_s(raw_gl - l32)); *cur_fp.add(21) = v; *fp.add(21 * 4) = v as i8; }
                            { let v = (flat_s(uul as i32 - l32)); *cur_fp.add(22) = v; *fp.add(22 * 4) = v as i8; }
                            { let v = (flat_s(c2_lul - c2_lx)); *cur_fp.add(23) = v; *fp.add(23 * 4) = v as i8; }
                            nfe = 24;
                        }
                        1 => {
                            let sc = self.src_cache;
                            let pc_up = up_prev(0);
                            { let v = (flat_s(pc_cur as i32 - pc_left as i32)); *cur_fp.add(10) = v; *fp.add(10 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - l32)); *cur_fp.add(11) = v; *fp.add(11 * 4) = v as i8; }
                            { let v = (flat_s(pc_cur as i32 - pc_up)); *cur_fp.add(12) = v; *fp.add(12 * 4) = v as i8; }
                            let pc_ul = if (INT || y > 0) && (INT || x > 0) { getw(-1, -1, 0) as i32 } else { 0 };
                            let pc_ll = if (INT || x >= 2) { getw(-2, 0, 0) as i32 } else { 0 };
                            let pc_uu = if (INT || y >= 2) { getw(0, -2, 0) as i32 } else { 0 };
                            { let v = (flat_s(pc_left as i32 - pc_ul)); *cur_fp.add(13) = v; *fp.add(13 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - pc_ul)); *cur_fp.add(14) = v; *fp.add(14 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - pc_ll)); *cur_fp.add(15) = v; *fp.add(15 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - pc_uu)); *cur_fp.add(16) = v; *fp.add(16 * 4) = v as i8; }
                            let c2l = ((((sc.l >> 16) & 255) - ((sc.l >> 8) & 255)) as i32) & 255;
                            let c2u = ((((sc.u >> 16) & 255) - ((sc.u >> 8) & 255)) as i32) & 255;
                            let c2ul = ((((sc.ul >> 16) & 255) - ((sc.ul >> 8) & 255)) as i32) & 255;
                            let c2ur = ((((sc.ur >> 16) & 255) - ((sc.ur >> 8) & 255)) as i32) & 255;
                            let c2ll = if (INT || x >= 2) { getw(-2, 0, 2) as i32 } else { 0 };
                            { let v = (flat_s(c2l - c2u)); *cur_fp.add(17) = v; *fp.add(17 * 4) = v as i8; }
                            { let v = (flat_s(c2ul - c2l)); *cur_fp.add(18) = v; *fp.add(18 * 4) = v as i8; }
                            { let v = (flat_s(c2ur - c2l)); *cur_fp.add(19) = v; *fp.add(19 * 4) = v as i8; }
                            { let v = (flat_s(c2ll - c2l)); *cur_fp.add(20) = v; *fp.add(20 * 4) = v as i8; }
                            { let v = (flat_s(uul as i32 - l32)); *cur_fp.add(21) = v; *fp.add(21 * 4) = v as i8; }
                            let pc_ur = if (INT || y > 0) && (INT || x + 1 < img.width as usize) {
                                getw(1, -1, 0) as i32
                            } else { 0 };
                            let pc_lul = if (INT || x >= 2) && (INT || y > 0) {
                                getw(-2, -1, 0) as i32
                            } else { 0 };
                            { let v = (flat_s(pc_ur - pc_left as i32)); *cur_fp.add(22) = v; *fp.add(22 * 4) = v as i8; }
                            { let v = (flat_s(pc_lul - pc_left as i32)); *cur_fp.add(23) = v; *fp.add(23 * 4) = v as i8; }
                            nfe = 24;
                        }
                        _ => {
                            let pc_up = up_prev(1);
                            { let v = (flat_s(pc_cur as i32 - pc_left as i32)); *cur_fp.add(10) = v; *fp.add(10 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - l32)); *cur_fp.add(11) = v; *fp.add(11 * 4) = v as i8; }
                            { let v = (flat_s(pc_cur as i32 - pc_up)); *cur_fp.add(12) = v; *fp.add(12 * 4) = v as i8; }
                            let pc_ul = if (INT || y > 0) && (INT || x > 0) { getw(-1, -1, 1) as i32 } else { 0 };
                            let pc_ll = if (INT || x >= 2) { getw(-2, 0, 1) as i32 } else { 0 };
                            let pc_uu = if (INT || y >= 2) { getw(0, -2, 1) as i32 } else { 0 };
                            { let v = (flat_s(pc_left as i32 - pc_ul)); *cur_fp.add(20) = v; *fp.add(20 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - pc_ul)); *cur_fp.add(21) = v; *fp.add(21 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - pc_ll)); *cur_fp.add(22) = v; *fp.add(22 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - pc_uu)); *cur_fp.add(23) = v; *fp.add(23 * 4) = v as i8; }
                            let pc2_up = up_prev(0);
                            { let v = (flat_s(pc2_cur as i32 - pc2_left as i32)); *cur_fp.add(13) = v; *fp.add(13 * 4) = v as i8; }
                            { let v = (flat_s(pc2_left as i32 - l32)); *cur_fp.add(14) = v; *fp.add(14 * 4) = v as i8; }
                            { let v = (flat_s(pc2_cur as i32 - pc2_up)); *cur_fp.add(15) = v; *fp.add(15 * 4) = v as i8; }
                            let p2_ul = if (INT || y > 0) && (INT || x > 0) { getw(-1, -1, 0) as i32 } else { 0 };
                            let p2_up = if (INT || y > 0) { getw(0, -1, 0) as i32 } else { 0 };
                            { let v = (flat_s(pc2_left as i32 - p2_ul)); *cur_fp.add(24) = v; *fp.add(24 * 4) = v as i8; }
                            { let v = (flat_s(p2_up - p2_ul)); *cur_fp.add(25) = v; *fp.add(25 * 4) = v as i8; }
                            let sc = self.src_cache;
                            let raw_gu = ((sc.u >> 8) & 255) as i32;
                            let raw_gl = ((sc.l >> 8) & 255) as i32;
                            let raw_gul = ((sc.ul >> 8) & 255) as i32;
                            let raw_gur = ((sc.ur >> 8) & 255) as i32;
                            let raw_guu = if (INT || y >= 2) { getw(0, -2, 1) as i32 } else { 0 };
                            { let v = (flat_s(raw_gu - raw_gl)); *cur_fp.add(16) = v; *fp.add(16 * 4) = v as i8; }
                            { let v = (flat_s(raw_gul - raw_gl)); *cur_fp.add(17) = v; *fp.add(17 * 4) = v as i8; }
                            { let v = (flat_s(raw_gur - raw_gl)); *cur_fp.add(18) = v; *fp.add(18 * 4) = v as i8; }
                            { let v = (flat_s(raw_guu - raw_gl)); *cur_fp.add(19) = v; *fp.add(19 * 4) = v as i8; }
                            let p2_ll = if (INT || x >= 2) { getw(-2, 0, 0) as i32 } else { 0 };
                            let p2_uu = if (INT || y >= 2) { getw(0, -2, 0) as i32 } else { 0 };
                            { let v = (flat_s(pc2_left as i32 - p2_ll)); *cur_fp.add(26) = v; *fp.add(26 * 4) = v as i8; }
                            { let v = (flat_s(pc2_up - p2_uu)); *cur_fp.add(27) = v; *fp.add(27 * 4) = v as i8; }
                            let g_lll = if (INT || x >= 3) { getw(-3, 0, 1) as i32 } else { 0 };
                            { let v = (flat_s(g_lll - raw_gl)); *cur_fp.add(28) = v; *fp.add(28 * 4) = v as i8; }
                            let rmin_g_lul = if (INT || x >= 2) && (INT || y > 0) {
                                getw(-2, -1, 0) as i32
                            } else { 0 };
                            let rmin_g_ur = if (INT || y > 0) && (INT || x + 1 < img.width as usize) {
                                getw(1, -1, 0) as i32
                            } else { 0 };
                            { let v = (flat_s(rmin_g_lul - pc2_left as i32)); *cur_fp.add(29) = v; *fp.add(29 * 4) = v as i8; }
                            { let v = (flat_s(rmin_g_ur - pc2_left as i32)); *cur_fp.add(30) = v; *fp.add(30 * 4) = v as i8; }
                            { let v = (flat_s(uul as i32 - l32)); *cur_fp.add(31) = v; *fp.add(31 * 4) = v as i8; }
                            nfe = 32;
                        }
                    }
                }
            } else {
                unsafe {
                    { let v = (flat_s(u as i32 - l32)); *cur_fp.add(0) = v; *fp.add(0 * 4) = v as i8; }
                    { let v = (flat_s(ul as i32 - l32)); *cur_fp.add(1) = v; *fp.add(1 * 4) = v as i8; }
                    { let v = (flat_s(ur as i32 - l32)); *cur_fp.add(2) = v; *fp.add(2 * 4) = v as i8; }
                    { let v = (flat_s(ll as i32 - l32)); *cur_fp.add(3) = v; *fp.add(3 * 4) = v as i8; }
                    { let v = (flat_s(uu as i32 - l32)); *cur_fp.add(4) = v; *fp.add(4 * 4) = v as i8; }
                    { let v = (flat_s(uuu as i32 - l32)); *cur_fp.add(5) = v; *fp.add(5 * 4) = v as i8; }
                    { let v = (flat_s(lll as i32 - l32)); *cur_fp.add(6) = v; *fp.add(6 * 4) = v as i8; }
                    { let v = (flat_s(nne as i32 - l32)); *cur_fp.add(7) = v; *fp.add(7 * 4) = v as i8; }
                    { let v = (flat_s(lul as i32 - l32)); *cur_fp.add(9) = v; *fp.add(9 * 4) = v as i8; }
                    match ch_t {
                        0 => {
                            let raw_gu = ((self.src_cache.u >> 8) & 255) as i32;
                            let raw_gl = ((self.src_cache.l >> 8) & 255) as i32;
                            let raw_gul = ((self.src_cache.ul >> 8) & 255) as i32;
                            let c2l = ((((self.src_cache.l >> 16) & 255)
                                - ((self.src_cache.l >> 8) & 255)) as i32) & 255;
                            let c2u = ((((self.src_cache.u >> 16) & 255)
                                - ((self.src_cache.u >> 8) & 255)) as i32) & 255;
                            let c2ul = ((((self.src_cache.ul >> 16) & 255)
                                - ((self.src_cache.ul >> 8) & 255)) as i32) & 255;
                            let c2ur = ((((self.src_cache.ur >> 16) & 255)
                                - ((self.src_cache.ur >> 8) & 255)) as i32) & 255;
                            let c2ll = if (INT || x >= 2) { getw(-2, 0, 2) as i32 } else { 0 };
                            let raw_gll = if (INT || x >= 2) { getw(-2, 0, 1) as i32 } else { 0 };
                            let raw_glul = if (INT || x >= 2) && (INT || y > 0) { getw(-2, -1, 1) as i32 } else { 0 };
                            let raw_guul = if (INT || x > 0) && (INT || y >= 2) { getw(-1, -2, 1) as i32 } else { 0 };
                            let raw_g_l = if (INT || x > 0) { getw(-1, 0, 1) as i32 } else { 0 };
                            { let v = (flat_s(getw(-3, -1, 0) as i32 - l32)); *cur_fp.add(8) = v; *fp.add(8 * 4) = v as i8; }
                            { let v = (flat_s(raw_gu - raw_gl)); *cur_fp.add(10) = v; *fp.add(10 * 4) = v as i8; }
                            { let v = (flat_s(raw_gul - raw_gl)); *cur_fp.add(11) = v; *fp.add(11 * 4) = v as i8; }
                            { let v = (flat_s(getw(4, -1, 0) as i32 - l32)); *cur_fp.add(12) = v; *fp.add(12 * 4) = v as i8; }
                            { let v = (flat_s(getw(7, -1, 0) as i32 - l32)); *cur_fp.add(13) = v; *fp.add(13 * 4) = v as i8; }
                            { let v = (flat_s(c2l - c2u)); *cur_fp.add(14) = v; *fp.add(14 * 4) = v as i8; }
                            { let v = (flat_s(c2ul - c2l)); *cur_fp.add(15) = v; *fp.add(15 * 4) = v as i8; }
                            { let v = (flat_s(c2ur - c2l)); *cur_fp.add(16) = v; *fp.add(16 * 4) = v as i8; }
                            { let v = (flat_s(c2ll - c2l)); *cur_fp.add(17) = v; *fp.add(17 * 4) = v as i8; }
                            { let v = (flat_s(raw_gll - raw_gl)); *cur_fp.add(18) = v; *fp.add(18 * 4) = v as i8; }
                            { let v = (flat_s(raw_glul - raw_gl)); *cur_fp.add(19) = v; *fp.add(19 * 4) = v as i8; }
                            { let v = (flat_s(raw_guul - raw_gl)); *cur_fp.add(20) = v; *fp.add(20 * 4) = v as i8; }
                            { let v = (flat_s(raw_g_l - l32)); *cur_fp.add(21) = v; *fp.add(21 * 4) = v as i8; }
                            { let v = (flat_s(uul as i32 - l32)); *cur_fp.add(22) = v; *fp.add(22 * 4) = v as i8; }
                            { let v = (flat_s(getw(2, -1, 0) as i32 - l32)); *cur_fp.add(23) = v; *fp.add(23 * 4) = v as i8; }
                            nfe = 24;
                        }
                        1 => {
                            let pc_up = up_prev(0);
                            let pc_ul = if (INT || y > 0) && (INT || x > 0) { getw(-1, -1, 0) as i32 } else { 0 };
                            let pc_uu = if (INT || y >= 2) { getw(0, -2, 0) as i32 } else { 0 };
                            let c2l = ((((self.src_cache.l >> 16) & 255)
                                - ((self.src_cache.l >> 8) & 255)) as i32) & 255;
                            let c2u = ((((self.src_cache.u >> 16) & 255)
                                - ((self.src_cache.u >> 8) & 255)) as i32) & 255;
                            let c2ul = ((((self.src_cache.ul >> 16) & 255)
                                - ((self.src_cache.ul >> 8) & 255)) as i32) & 255;
                            let c2ur = ((((self.src_cache.ur >> 16) & 255)
                                - ((self.src_cache.ur >> 8) & 255)) as i32) & 255;
                            let pc_l = if (INT || x > 0) { getw(-1, 0, 0) as i32 } else { 0 };
                            let pc_ur = if (INT || y > 0) && (INT || x + 1 < img.width as usize) {
                                getw(1, -1, 0) as i32
                            } else { 0 };
                            let pc_lul = if (INT || x >= 2) && (INT || y > 0) { getw(-2, -1, 0) as i32 } else { 0 };
                            let pc_lll = if (INT || x >= 3) { getw(-3, 0, 0) as i32 } else { 0 };
                            { let v = (flat_s(uur as i32 - l32)); *cur_fp.add(8) = v; *fp.add(8 * 4) = v as i8; }
                            { let v = (flat_s(pc_cur as i32 - pc_left as i32)); *cur_fp.add(10) = v; *fp.add(10 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - l32)); *cur_fp.add(11) = v; *fp.add(11 * 4) = v as i8; }
                            { let v = (flat_s(pc_cur as i32 - pc_up)); *cur_fp.add(12) = v; *fp.add(12 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - pc_ul)); *cur_fp.add(13) = v; *fp.add(13 * 4) = v as i8; }
                            { let v = (flat_s(getw(4, -1, 1) as i32 - l32)); *cur_fp.add(14) = v; *fp.add(14 * 4) = v as i8; }
                            { let v = (flat_s(getw(9, -1, 1) as i32 - l32)); *cur_fp.add(15) = v; *fp.add(15 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - pc_uu)); *cur_fp.add(16) = v; *fp.add(16 * 4) = v as i8; }
                            { let v = (flat_s(c2l - c2u)); *cur_fp.add(17) = v; *fp.add(17 * 4) = v as i8; }
                            { let v = (flat_s(c2ul - c2l)); *cur_fp.add(18) = v; *fp.add(18 * 4) = v as i8; }
                            { let v = (flat_s(c2ur - c2l)); *cur_fp.add(19) = v; *fp.add(19 * 4) = v as i8; }
                            { let v = (flat_s(getw(2, -1, 1) as i32 - l32)); *cur_fp.add(20) = v; *fp.add(20 * 4) = v as i8; }
                            { let v = (flat_s(uul as i32 - l32)); *cur_fp.add(21) = v; *fp.add(21 * 4) = v as i8; }
                            { let v = (flat_s(pc_ur - pc_l)); *cur_fp.add(22) = v; *fp.add(22 * 4) = v as i8; }
                            { let v = (flat_s(pc_lul - pc_l)); *cur_fp.add(23) = v; *fp.add(23 * 4) = v as i8; }
                            { let v = (flat_s(getw(-3, -1, 1) as i32 - l32)); *cur_fp.add(24) = v; *fp.add(24 * 4) = v as i8; }
                            { let v = (flat_s(pc_lll - pc_l)); *cur_fp.add(25) = v; *fp.add(25 * 4) = v as i8; }
                            nfe = 26;
                        }
                        _ => {
                            let pc_up = up_prev(1);
                            let pc_ul = if (INT || y > 0) && (INT || x > 0) { getw(-1, -1, 1) as i32 } else { 0 };
                            let pc_ll = if (INT || x >= 2) { getw(-2, 0, 1) as i32 } else { 0 };
                            let raw_guu = if (INT || y >= 2) { getw(0, -2, 1) as i32 } else { 0 };
                            let pc2_up = up_prev(0);
                            let p2_ul = if (INT || y > 0) && (INT || x > 0) { getw(-1, -1, 0) as i32 } else { 0 };
                            let p2_up = if (INT || y > 0) { getw(0, -1, 0) as i32 } else { 0 };
                            let raw_gu = ((self.src_cache.u >> 8) & 255) as i32;
                            let raw_gl = ((self.src_cache.l >> 8) & 255) as i32;
                            let raw_gul = ((self.src_cache.ul >> 8) & 255) as i32;
                            let raw_gur = ((self.src_cache.ur >> 8) & 255) as i32;
                            let p2_ll = if (INT || x >= 2) { getw(-2, 0, 0) as i32 } else { 0 };
                            let p2_uu = if (INT || y >= 2) { getw(0, -2, 0) as i32 } else { 0 };
                            let g_l = if (INT || x > 0) { getw(-1, 0, 1) as i32 } else { 0 };
                            let g_lll = if (INT || x >= 3) { getw(-3, 0, 1) as i32 } else { 0 };
                            let rmin_g_l = if (INT || x > 0) { getw(-1, 0, 0) as i32 } else { 0 };
                            let rmin_g_lul = if (INT || x >= 2) && (INT || y > 0) { getw(-2, -1, 0) as i32 } else { 0 };
                            let rmin_g_ur = if (INT || y > 0) && (INT || x + 1 < img.width as usize) {
                                getw(1, -1, 0) as i32
                            } else { 0 };
                            let g_lul = if (INT || x >= 2) && (INT || y > 0) { getw(-2, -1, 1) as i32 } else { 0 };
                            let p2_lll = if (INT || x >= 3) { getw(-3, 0, 0) as i32 } else { 0 };
                            { let v = (flat_s(uur as i32 - l32)); *cur_fp.add(8) = v; *fp.add(8 * 4) = v as i8; }
                            { let v = (flat_s(pc_cur as i32 - pc_left as i32)); *cur_fp.add(10) = v; *fp.add(10 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - l32)); *cur_fp.add(11) = v; *fp.add(11 * 4) = v as i8; }
                            { let v = (flat_s(pc_cur as i32 - pc_up)); *cur_fp.add(12) = v; *fp.add(12 * 4) = v as i8; }
                            { let v = (flat_s(pc2_cur as i32 - pc2_left as i32)); *cur_fp.add(13) = v; *fp.add(13 * 4) = v as i8; }
                            { let v = (flat_s(pc2_left as i32 - l32)); *cur_fp.add(14) = v; *fp.add(14 * 4) = v as i8; }
                            { let v = (flat_s(pc2_cur as i32 - pc2_up)); *cur_fp.add(15) = v; *fp.add(15 * 4) = v as i8; }
                            { let v = (flat_s(raw_gu - raw_gl)); *cur_fp.add(16) = v; *fp.add(16 * 4) = v as i8; }
                            { let v = (flat_s(raw_gul - raw_gl)); *cur_fp.add(17) = v; *fp.add(17 * 4) = v as i8; }
                            { let v = (flat_s(raw_gur - raw_gl)); *cur_fp.add(18) = v; *fp.add(18 * 4) = v as i8; }
                            { let v = (flat_s(raw_guu - raw_gl)); *cur_fp.add(19) = v; *fp.add(19 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - pc_ul)); *cur_fp.add(20) = v; *fp.add(20 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - pc_ul)); *cur_fp.add(21) = v; *fp.add(21 * 4) = v as i8; }
                            { let v = (flat_s(pc_left as i32 - pc_ll)); *cur_fp.add(22) = v; *fp.add(22 * 4) = v as i8; }
                            { let v = (flat_s(pc_up - raw_guu)); *cur_fp.add(23) = v; *fp.add(23 * 4) = v as i8; }
                            { let v = (flat_s(pc2_left as i32 - p2_ul)); *cur_fp.add(24) = v; *fp.add(24 * 4) = v as i8; }
                            { let v = (flat_s(p2_up - p2_ul)); *cur_fp.add(25) = v; *fp.add(25 * 4) = v as i8; }
                            { let v = (flat_s(pc2_left as i32 - p2_ll)); *cur_fp.add(26) = v; *fp.add(26 * 4) = v as i8; }
                            { let v = (flat_s(pc2_up - p2_uu)); *cur_fp.add(27) = v; *fp.add(27 * 4) = v as i8; }
                            { let v = (flat_s(g_lll - g_l)); *cur_fp.add(28) = v; *fp.add(28 * 4) = v as i8; }
                            { let v = (flat_s(rmin_g_lul - rmin_g_l)); *cur_fp.add(29) = v; *fp.add(29 * 4) = v as i8; }
                            { let v = (flat_s(rmin_g_ur - rmin_g_l)); *cur_fp.add(30) = v; *fp.add(30 * 4) = v as i8; }
                            { let v = (flat_s(uul as i32 - l32)); *cur_fp.add(31) = v; *fp.add(31 * 4) = v as i8; }
                            { let v = (flat_s(p2_uu - rmin_g_l)); *cur_fp.add(32) = v; *fp.add(32 * 4) = v as i8; }
                            { let v = (flat_s(g_lul - g_l)); *cur_fp.add(33) = v; *fp.add(33 * 4) = v as i8; }
                            { let v = (flat_s(p2_lll - rmin_g_l)); *cur_fp.add(34) = v; *fp.add(34 * 4) = v as i8; }
                            nfe = 35;
                        }
                    }
                }
            }
                let sh = self.t17_shift[ch_t];
                let ncols = (img.width as usize + TILE14_STRIDE - 1) / TILE14_STRIDE;
                if EXT && !SMALL && tx >= 2 && tx + 2 < ncols {
                    let base = unsafe {
                        self.tile14_w.as_ptr().add((slot - 6) * TILE14_B_LEN)
                    };
                    let d = match ch_t {
                        0 => tile14_dot4::<24>(base, cur_fp as *const i32),
                        1 => tile14_dot4::<26>(base, cur_fp as *const i32),
                        _ => tile14_dot4::<35>(base, cur_fp as *const i32),
                    };
                    let bias = 1 << (sh - 1);
                    let pred = |v: i32| out(l32 + ((v + bias) >> sh)) as i32;
                    let left2 = pred(d[0]);
                    let own = pred(d[1]);
                    let right = pred(d[2]);
                    let right2 = pred(d[3]);
                    self.flat_tile_pred = own;
                    right_pred_val = right;
                    self.flat_right2_pred = right2;
                    self.flat_left2_pred = left2;
                } else {
                let wp = unsafe { self.tile14_w.as_ptr().add(slot * TILE14_B_LEN) };
                let dot = if !SMALL {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, cur_fp as *const i32),
                        1 => tile14_dot::<26>(wp, cur_fp as *const i32),
                        _ => tile14_dot::<35>(wp, cur_fp as *const i32),
                    }
                } else {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, cur_fp as *const i32),
                        1 => tile14_dot::<24>(wp, cur_fp as *const i32),
                        _ => tile14_dot::<32>(wp, cur_fp as *const i32),
                    }
                };
                self.flat_tile_pred =
                    out(l32 + ((dot + (1 << (sh - 1))) >> sh)) as i32;
                if EXT {
                    let own = self.flat_tile_pred as u32;
                    let pred_slot = |ns: usize| -> u32 {
                        let wp = unsafe {
                            self.tile14_w.as_ptr().add(ns * TILE14_B_LEN)
                        };
                        let d = match ch_t {
                            0 => tile14_dot::<24>(wp, cur_fp as *const i32),
                            1 => tile14_dot::<26>(wp, cur_fp as *const i32),
                            _ => tile14_dot::<35>(wp, cur_fp as *const i32),
                        };
                        out(l32 + ((d + (1 << (sh - 1))) >> sh)) as i32 as u32
                    };
                    let left = if tx > 0 { pred_slot(slot - 3) } else { own };
                    let right = if tx + 1 < ncols {
                        pred_slot(slot + 3)
                    } else {
                        own
                    };
                    let right2 = if tx + 2 < ncols {
                        pred_slot(slot + 6)
                    } else {
                        right
                    };
                    let left2 = if tx >= 2 {
                        pred_slot(slot - 6)
                    } else {
                        left
                    };
                    right_pred_val = right as i32;
                    self.flat_right2_pred = right2 as i32;
                    self.flat_left2_pred = left2 as i32;
                }
                }
                self.tile14_cur_t = l32;
                self.tile14_cur_slot = slot;
                self.tile14_cur_nf = nfe;
            } else {
                self.flat_tile_pred = l32;
                right_pred_val = l32;
                self.flat_right2_pred = l32;
                self.flat_left2_pred = l32;
                self.tile14_cur_nf = 0;
            }
        }
        if EXT {
            let sc = self.src_cache;
            let fast_raw = (INT || f.shift == 0)
                && (RGB3 || channels == 3)
                && (INT || y >= 2)
                && (FEAT || x + 3 < img.width as usize);
            let rd = |dx: isize, dy: isize, pair: u8| -> i32 {
                if fast_raw {
                    let base = ((y as isize + dy) as usize * img.width as usize
                        + (x as isize + dx) as usize)
                        * 3;
                    unsafe {
                        let ptr = img.samples.as_ptr().add(base);
                        let a = *ptr as i32;
                        let b = *ptr.add(1) as i32;
                        let cc = *ptr.add(2) as i32;
                        match pair {
                            0 => a,
                            1 => (a + b) & 255,
                            _ => (b + cc) & 255,
                        }
                    }
                } else {
                    match pair {
                        0 => getw(dx, dy, 0) as i32,
                        1 => {
                            ((getw(dx, dy, 0)
                                + getw(dx, dy, 1))
                                & 255) as i32
                        }
                        _ => {
                            ((getw(dx, dy, 1)
                                + getw(dx, dy, 2))
                                & 255) as i32
                        }
                    }
                }
            };
            if c == 0 {
                self.flat_raw_up = u as i32;
                self.pd_ctx_a = rd(3, -1, 0) as u32 & 255;
            } else if c == 1 {
                let c0 = pc_cur as i32;
                let ru = (sc.u & 255) as i32;
                self.flat_raw_up = flat_b(ru - c0);
                self.pd_ctx_a = flat_b(rd(3, -1, 1) - c0) as u32 & 255;
            } else {
                let c0 = pc_cur as i32;
                let bu = ((sc.u >> 16) & 255) as i32;
                self.flat_raw_up = flat_b(bu - c0);
                self.pd_ctx_a = flat_b(rd(3, -1, 2) - c0) as u32 & 255;
            }
        } else {
            self.flat_raw_up = 0;
            self.pd_ctx_a = 0;
        }
        self.left_byte = l as u8;
        let (gs, pst) = if SMALL {
            let gate_ps = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
            let sel_base = (self.ch * 4 + gate_state) * 4 + gate_ps;
            self.mix_gate = sel_base * 8;
            ((sel_base >> 2) & 3, sel_base & 3)
        } else {
            (0, 0)
        };
        {
            let act_u = act as usize;
            let dep0 = (activity == 0) as usize;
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
            let act_sel = code >> 1;
            let dep_sel = code & 1;
            let mut orient_sel = orient as usize;
            if c == 1 && code == 0 && self.flat_blue_route != 0 {
                orient_sel = if self.flat_blue_route == 1 { 0 } else { 3 };
            }
            if c == 1
                && (INT || x > 0)
                && (INT || y > 0)
                && ((code == 0 && self.flat_blue_route == 0) || code == 3)
            {
                let sc = &self.src_cache;
                let flat3 = ((sc.l ^ sc.u) | (sc.l ^ sc.ul)) & 255 == 0;
                let flat4 = flat3 && (INT || x + 1 < img.width as usize) && (sc.l ^ sc.ur) & 255 == 0;
                orient_sel = if flat4 { 0 } else if flat3 { 3 } else { 1 + (dgrad <= 0) as usize };
            }
            if c == 1
                && (INT || x > 0)
                && (INT || y > 0)
                && (INT || x + 1 < img.width as usize)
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
            let tp = self.flat_tile_pred as usize;
            let sel2_q = if SMALL { (med >> 4) as usize & 15 } else { (tp >> 5) & 15 };
            self.sel2_base =
                ((((self.ch * 16 + sel2_q) * 4 + act_sel) * 4
                    + orient_sel)
                    * 2
                    + dep_sel)
                    * 8;
            if SMALL {
                self.sel3_base =
                    (self.ch * 16 + ((self.left_byte as usize) >> 4)) * 8;
                let plat_sel = plateau as usize;
                let out_act = act_u;
                self.out_fine_base = ((((self.ch * 4 + gs) * 4 + out_act) * 4
                    + plat_sel)
                    * 4
                    + pst)
                    * 8;
                self.out_coarse_base = (self.ch * 4 + 1) * 512;
            }
        }
        if RGB3 || self.layout_channels == 3 {
            let raw_r_l = self.src_cache.l & 255;
            let gidx: usize = if raw_r_l == 0 {
                0
            } else if raw_r_l >= 128 {
                1
            } else {
                2
            };
            if SMALL {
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
            } else if c == 0 {
                self.sel2_base += gidx * 4096;
            } else {
                self.sel2_base += 8192;
            }
        }
        self.flat_rm_begin_byte::<C, SMALL, EXT, RGB3, INT>(x, y, c);
        if SMALL {
            self.dense_hashes[1] = h4;
            self.dense_hashes[2] = h7;
            self.dense_hashes[3] = h8;
            self.dense_hashes[4] = h13;
        } else {
            self.dense_hashes[1] = h4;
            self.dense_hashes[2] = h5;
            self.dense_hashes[3] = h7;
            self.dense_hashes[4] = h8;
            self.dense_hashes[5] = h13;
        }
        self.flat_res_pbyte = if EXT {
            right_pred_val as u8
        } else {
            self.flat_tile_pred as u8
        };
        if !RGB3 {
            self.prefix = 1;
            self.bitpos = 0;
        }
    }

    /// Lightweight start for a byte whose eight bits are fully recovered by
    /// the joint-plateau shortcut. Only the match-model byte boundary is
    /// advanced; the next ordinary start_byte recomputes all prediction state.
    #[inline]
    pub fn start_bypass_byte(&mut self, x: usize, y: usize, c: usize) {
        self.cur_x = x as u32;
        self.cur_c = c as u8;
    }

    /// Lightweight start for a bypassed red byte: preserve the match-model
    /// byte boundary and the source-domain cache required by the following
    /// green/blue bytes of the same pixel.
    #[inline]
    pub fn start_bypass_red_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        self.cur_x = x as u32;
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
        self.fill_source_cache::<false, false>(&f, x, y, interior, l);
    }

    /// Prepare to code one byte of the sample at (x, y, channel `c`).
    /// `aux` is 0 for 8 bit images / the high byte of 16 bit images, and
    /// `2*high_byte + 1` for the low byte of a 16 bit sample.
    #[inline]
    pub fn start_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize, aux: u32) {
        self.start_byte_flat_full_c_dispatch(img, x, y, c, aux);
    }
    #[inline(always)]
    fn stretch_p(&self, p: i32) -> i32 {
        debug_assert!((0..4096).contains(&p));
        // SAFETY: callers pass a 12-bit probability from a probability table.
        unsafe { *self.stretch_tbl.get_unchecked(p as usize) as i32 }
    }

    #[inline(always)]
    fn prefetch_decode_next_both<
        const SMALL: bool,
        const EXTRA: bool,
        const EXT: bool,
    >(
        &self,
        prefix: u32,
        target_bit: u32,
        ptrs: &FlatTablePtrs,
    ) {
        if target_bit > 7 {
            return;
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            macro_rules! pf_pb {
                ($np:expr) => {{
                    let pb = ($np & 255) as usize;
                    let ps = *self.salts.get_unchecked(pb);
                    let vps = vdupq_n_u32(ps);
                    let raw = ptrs.direct_base | ((pb as u32) << 8);
                    let idx0 = (raw & ptrs.mask0) as usize;
                    if SMALL {
                        crate::tables::prefetch_l1_ptr(
                            (*ptrs.ct.get_unchecked(0)).add(idx0) as *const u32,
                        );
                    } else {
                        crate::tables::prefetch_l1_ptr_nomem(
                            (*ptrs.ct.get_unchecked(0)).add(idx0) as *const u32,
                        );
                    }
                    if SMALL {
                        let ix = veorq_u32(ptrs.dense_small, vps);
                        crate::tables::prefetch_l1_ptr(
                            (*ptrs.ct.get_unchecked(1))
                                .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                        );
                        crate::tables::prefetch_l1_ptr(
                            (*ptrs.ct.get_unchecked(2))
                                .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                        );
                        crate::tables::prefetch_l1_ptr(
                            (*ptrs.ct.get_unchecked(3))
                                .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                        );
                        crate::tables::prefetch_l1_ptr(
                            (*ptrs.ct.get_unchecked(4))
                                .add(vgetq_lane_u32::<3>(ix) as usize) as *const u32,
                        );
                        if target_bit >= 4 {
                            let ix = veorq_u32(ptrs.flat_ext_hashes_v, vps);
                            crate::tables::prefetch_l1_ptr(
                                (*ptrs.ext.get_unchecked(0))
                                    .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                            );
                            crate::tables::prefetch_l1_ptr(
                                (*ptrs.ext.get_unchecked(1))
                                    .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                            );
                            crate::tables::prefetch_l1_ptr(
                                (*ptrs.ext.get_unchecked(2))
                                    .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                            );
                        }
                        if EXTRA {
                            let idx = (ptrs.extra_hash1 ^ ps) as usize;
                            crate::tables::prefetch_l1_ptr(
                                (*ptrs.extra.get_unchecked(0)).add(idx) as *const u32,
                            );
                        }
                    } else {
                        let ix = veorq_u32(ptrs.dense_large_v, vps);
                        crate::tables::prefetch_l1_ptr_nomem(
                            (*ptrs.ct.get_unchecked(1))
                                .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                        );
                        crate::tables::prefetch_l1_ptr_nomem(
                            (*ptrs.ct.get_unchecked(2))
                                .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                        );
                        crate::tables::prefetch_l1_ptr_nomem(
                            (*ptrs.ct.get_unchecked(3))
                                .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                        );
                        crate::tables::prefetch_l1_ptr_nomem(
                            (*ptrs.ct.get_unchecked(4))
                                .add(vgetq_lane_u32::<3>(ix) as usize) as *const u32,
                        );
                        let i5 = ptrs.dense_h13 ^ ps;
                        crate::tables::prefetch_l1_ptr_nomem(
                            (*ptrs.ct.get_unchecked(5)).add(i5 as usize) as *const u32,
                        );
                        let idx5 = ptrs.ctx5_hash ^ ps;
                        crate::tables::prefetch_l1_ptr_nomem(
                            ptrs.c5.add(idx5 as usize) as *const u32,
                        );
                        if EXTRA {
                            let h = vld1q_u32(self.extra_hashes.as_ptr());
                            let ix = veorq_u32(h, vps);
                            crate::tables::prefetch_l1_ptr_nomem(
                                (*ptrs.extra.get_unchecked(0))
                                    .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                            );
                            crate::tables::prefetch_l1_ptr_nomem(
                                (*ptrs.extra.get_unchecked(1))
                                    .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                            );
                            crate::tables::prefetch_l1_ptr_nomem(
                                (*ptrs.extra.get_unchecked(2))
                                    .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                            );
                        }
                    }
                }};
            }
            pf_pb!(prefix << 1);
            pf_pb!((prefix << 1) | 1);
        }
    }


    #[inline(always)]
    fn prefetch_encode_prefix<
        const SMALL: bool,
        const EXTRA: bool,
        const EXT: bool,
    >(
        &self,
        prefix: u32,
        target_bit: u32,
        pd_base: usize,
        ptrs: &FlatTablePtrs,
    ) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let pb = (prefix & 255) as usize;
            let ps = *self.salts.get_unchecked(pb);
            let vps = vdupq_n_u32(ps);
            let raw = ptrs.direct_base | ((pb as u32) << 8);
            let idx0 = (raw & ptrs.mask0) as usize;
            if SMALL {
                crate::tables::prefetch_l1_ptr(
                    (*ptrs.ct.get_unchecked(0)).add(idx0) as *const u32,
                );
                let ix = veorq_u32(ptrs.dense_small, vps);
                crate::tables::prefetch_l1_ptr(
                    (*ptrs.ct.get_unchecked(1))
                        .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                );
                crate::tables::prefetch_l1_ptr(
                    (*ptrs.ct.get_unchecked(2))
                        .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                );
                crate::tables::prefetch_l1_ptr(
                    (*ptrs.ct.get_unchecked(3))
                        .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                );
                crate::tables::prefetch_l1_ptr(
                    (*ptrs.ct.get_unchecked(4))
                        .add(vgetq_lane_u32::<3>(ix) as usize) as *const u32,
                );
                if target_bit >= 4 {
                    let ix = veorq_u32(ptrs.flat_ext_hashes_v, vps);
                    crate::tables::prefetch_l1_ptr(
                        (*ptrs.ext.get_unchecked(0))
                            .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                    );
                    crate::tables::prefetch_l1_ptr(
                        (*ptrs.ext.get_unchecked(1))
                            .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                    );
                    crate::tables::prefetch_l1_ptr(
                        (*ptrs.ext.get_unchecked(2))
                            .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                    );
                }
                if EXTRA {
                    let idx = (ptrs.extra_hash1 ^ ps) as usize;
                    crate::tables::prefetch_l1_ptr(
                        (*ptrs.extra.get_unchecked(0)).add(idx) as *const u32,
                    );
                }
            } else {
                crate::tables::prefetch_l1_ptr_nomem(
                    (*ptrs.ct.get_unchecked(0)).add(idx0) as *const u32,
                );
                let ix = veorq_u32(ptrs.dense_large_v, vps);
                crate::tables::prefetch_l1_ptr_nomem(
                    (*ptrs.ct.get_unchecked(1))
                        .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                );
                crate::tables::prefetch_l1_ptr_nomem(
                    (*ptrs.ct.get_unchecked(2))
                        .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                );
                crate::tables::prefetch_l1_ptr_nomem(
                    (*ptrs.ct.get_unchecked(3))
                        .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                );
                crate::tables::prefetch_l1_ptr_nomem(
                    (*ptrs.ct.get_unchecked(4))
                        .add(vgetq_lane_u32::<3>(ix) as usize) as *const u32,
                );
                let i5 = ptrs.dense_h13 ^ ps;
                crate::tables::prefetch_l1_ptr_nomem(
                    (*ptrs.ct.get_unchecked(5)).add(i5 as usize) as *const u32,
                );
                let idx5 = ptrs.ctx5_hash ^ ps;
                crate::tables::prefetch_l1_ptr_nomem(
                    ptrs.c5.add(idx5 as usize) as *const u32,
                );
                if EXTRA {
                    let h = vld1q_u32(self.extra_hashes.as_ptr());
                    let ix = veorq_u32(h, vps);
                    crate::tables::prefetch_l1_ptr_nomem(
                        (*ptrs.extra.get_unchecked(0))
                            .add(vgetq_lane_u32::<0>(ix) as usize) as *const u32,
                    );
                    crate::tables::prefetch_l1_ptr_nomem(
                        (*ptrs.extra.get_unchecked(1))
                            .add(vgetq_lane_u32::<1>(ix) as usize) as *const u32,
                    );
                    crate::tables::prefetch_l1_ptr_nomem(
                        (*ptrs.extra.get_unchecked(2))
                            .add(vgetq_lane_u32::<2>(ix) as usize) as *const u32,
                    );
                }
            }
        }
    }

    #[inline(always)]
    fn predict_flat_top5<'a,
        const SMALL: bool,
        const EXTRA: bool,
        const BP: usize,
        const EXT: bool,
        const FUSED: bool,
        const CACHED: bool,
    >(
        &mut self,
        enc_bit: u32,
        prefix: u32,
        next_prefix: u32,
        tblp: &'static [i16; 4097],
        tbl: &'static [i16; 4096],
        squash_in: &'static [i16; 4096],
        res_pbyte: u8,
        res_bin: &'static [u8; 512],
        res_base: usize,
        res_slots: *mut u32,
        res_upd: *const u32,
        pd_base: usize,
        ch_shift: usize,
        left_hi: usize,
        tile_q: usize,
        sel2_base: usize,
        state: &mut FlatBitState,
        ptrs: &FlatTablePtrs,
        c5_mask: usize,
        mix_cache: &mut FlatMixerCache,
        rm_cache: &mut FlatRmCache,
        dec: Option<&'a mut crate::arith::Decoder<'_>>,
    ) -> i32 {
        let bitpos = if BP < 8 { BP as u32 } else { self.bitpos };
        let ext = EXT;
        let tblp = tblp;
        let tbl = tbl;
        if CACHED && BP == 0 {
            self.prefetch_decode_next_both::<SMALL, EXTRA, EXT>(prefix, 1, ptrs);
        }
        let prefix_byte = prefix & 255;
        let mut res_idx_cur = 0usize;
        let mut res_raw_cur = 0u32;
        let mut pd_idx_cur = 0usize;
        let mut ext_logits = [0i32; 3];
        macro_rules! st {
            ($p:expr) => {
                unsafe { *tbl.get_unchecked($p as usize) as i32 }
            };
        }
        {
            unsafe {
                let p0 = *ptrs.ct.get_unchecked(0);
                let idx0 = *state.idx.get_unchecked(0) as usize;
                let slot0 = (*p0.add(idx0) & 0x0fff) as usize;
                *self.inputs.get_unchecked_mut(0) = *tblp.get_unchecked(slot0) as i32;
                macro_rules! ct_lane_get {
                    ($a:expr) => {{
                        let idx = *state.idx.get_unchecked($a) as usize;
                        let p = *ptrs.ct.get_unchecked($a);
                        let slot = (*p.add(idx) & 0x0fff) as usize;
                        *self.inputs.get_unchecked_mut($a) = *tblp.get_unchecked(slot) as i32;
                    }};
                }
                ct_lane_get!(1);
                ct_lane_get!(2);
                ct_lane_get!(3);
                ct_lane_get!(4);
                if !SMALL {
                    ct_lane_get!(5);
                }
            }
        }
        if SMALL && bitpos >= 4 {
            unsafe {
                macro_rules! ext_lane_get {
                    ($e:expr) => {{
                        let idx = *state.ext_idx.get_unchecked($e) as usize;
                        let p = *ptrs.ext.get_unchecked($e);
                        let slot = (*p.add(idx) & 0x0fff) as usize;
                        ext_logits[$e] = *tblp.get_unchecked(slot) as i32;
                    }};
                }
                ext_lane_get!(0);
                ext_lane_get!(1);
                ext_lane_get!(2);
            }
        }
        if !SMALL {
            let idx5 = state.ctx5_idx;
            let raw5 = unsafe { (*ptrs.c5.add(idx5) & 0x0fff) as usize };
            unsafe {
                *self.inputs.get_unchecked_mut(6) =
                    *tblp.get_unchecked(raw5) as i32;
            }
        }
        let prefix_low = prefix ^ (1u32 << bitpos);
        let shift = 8 - bitpos;
        let res_half = 1i32 << (shift - 1);
        let res_mid = ((prefix_low << shift) as i32) + res_half;
        let bias_pos = if SMALL { 5usize } else { 7usize };
        let res_pos = bias_pos + 1;
        let rm_base = bias_pos + 2;
        let extra_base = if SMALL { 14usize } else { 17usize };
        {
            let pbyte = res_pbyte as i32;
            let delta_idx = (res_mid + 255 - pbyte) as usize;
            let bin = unsafe { *res_bin.get_unchecked(delta_idx) as usize };
            let idx = (res_base | ((bitpos as usize) << 7) | bin) & 4095;
            let raw = unsafe {
                let s = *res_slots.add(idx);
                res_raw_cur = s;
                let p16 = s & 0xffff;
                ((p16 + 8) >> 4) as usize
            };
            res_idx_cur = idx;
            if !FUSED && !CACHED {
                self.flat_res_idx = idx;
            }
            unsafe {
                *self.inputs.get_unchecked_mut(res_pos) =
                    *tblp.get_unchecked(raw) as i32;
            }
        }
        #[cfg(target_arch = "aarch64")]
        let (mut upper_lo, mut upper_hi) = unsafe {
            use std::arch::aarch64::*;
            (vdupq_n_u16(0), vdupq_n_u16(0))
        };
        {
            let half = res_half as usize;
            let mid = res_mid;
            let rm_maps = if SMALL {
                6usize
            } else if ext {
                11usize
            } else {
                8usize
            };
            unsafe {
                let rm_base_l = self.flat_rm_base.as_ptr();
                let preds_p = self.flat_rm_preds.as_ptr();
                let preds8_p = self.flat_rm_preds8.as_ptr();
                #[cfg(not(target_arch = "aarch64"))]
                let upper_p = if CACHED {
                    rm_cache.upper.as_mut_ptr()
                } else {
                    self.flat_rm_upper.as_mut_ptr()
                };
                macro_rules! rm_upper_put_small {
                    ($a:expr, $v:expr) => {{
                        let v = $v;
                        use std::arch::aarch64::*;
                        match $a {
                            0 => upper_lo = vsetq_lane_u16::<0>(v, upper_lo),
                            1 => upper_lo = vsetq_lane_u16::<1>(v, upper_lo),
                            2 => upper_lo = vsetq_lane_u16::<2>(v, upper_lo),
                            3 => upper_lo = vsetq_lane_u16::<3>(v, upper_lo),
                            4 => upper_lo = vsetq_lane_u16::<4>(v, upper_lo),
                            5 => upper_lo = vsetq_lane_u16::<5>(v, upper_lo),
                            6 => upper_lo = vsetq_lane_u16::<6>(v, upper_lo),
                            7 => upper_lo = vsetq_lane_u16::<7>(v, upper_lo),
                            8 => upper_hi = vsetq_lane_u16::<0>(v, upper_hi),
                            9 => upper_hi = vsetq_lane_u16::<1>(v, upper_hi),
                            10 => upper_hi = vsetq_lane_u16::<2>(v, upper_hi),
                            _ => upper_hi = vsetq_lane_u16::<3>(v, upper_hi),
                        }
                    }};
                }
                macro_rules! rm_upper_lane {
                    ($a:expr) => {{
                        let pbyte = if SMALL {
                            *preds_p.add($a)
                        } else {
                            *preds8_p.add($a) as i32
                        };
                        let start = ((mid - pbyte) as usize) & 255;
                        let row = *rm_base_l.add($a) as *const u16;
                        let end = start + half;
                        let s = *row.add(start) as u32;
                        let upper = if end <= 256 {
                            s.wrapping_sub(*row.add(end) as u32) & 0xffff
                        } else {
                            s.wrapping_add(*row.add(FLAT_RM_R0_OFF) as u32)
                                .wrapping_sub(*row.add(end - 256) as u32)
                                & 0xffff
                        };
                        *upper_p.add($a) = upper as u16;
                    }};
                }
                // Derive all RM quantiser start indices with NEON subtract/mask
                // and feed the scalar per-map row loads.
                macro_rules! rm_upper_from_start {
                    ($a:expr, $start:expr) => {{
                        let start = $start;
                        let row = *rm_base_l.add($a) as *const u16;
                        let upper = if BP < 2 {
                            let s = *row.add(start);
                            let h = 128usize >> BP;
                            if start < 288 - h {
                                s.wrapping_sub(
                                    (row.add(start + h) as *const u16).read_unaligned(),
                                )
                            } else {
                                s.wrapping_add(*row.add(FLAT_RM_R0_OFF))
                                    .wrapping_sub(*row.add(start + h - 256))
                            }
                        } else if !SMALL && BP == 7 {
                            let v = (row.add(start) as *const u32).read_unaligned();
                            (v as u16).wrapping_sub((v >> 16) as u16)
                        } else if !SMALL && BP == 6 {
                            let v = (row.add(start) as *const u64).read_unaligned();
                            (v as u16).wrapping_sub((v >> 32) as u16)
                        } else if BP >= 8 && bitpos < 2 {
                            let s = *row.add(start);
                            let end = start + half;
                            if end <= 256 {
                                s.wrapping_sub(*row.add(end))
                            } else {
                                s.wrapping_add(*row.add(FLAT_RM_R0_OFF))
                                    .wrapping_sub(*row.add(end - 256))
                            }
                        } else {
                            let s = *row.add(start);
                            s.wrapping_sub(*row.add(start + half))
                        };
                        rm_upper_put_small!($a, upper);
                    }};
                }
                if SMALL && BP < 8 && FUSED {
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        let lv;
                        let rv;
                        if BP == 0 {
                            let mut sa = [0i16; 8];
                            let mut la = [0u16; 8];
                            let mut ra = [0u16; 8];
                            let mut r0a = [0u16; 8];
                            macro_rules! init_map {
                                ($a:expr) => {{
                                    let pbyte = *preds_p.add($a);
                                    let row = *rm_base_l.add($a) as *const u16;
                                    let r0 = *row.add(FLAT_RM_R0_OFF);
                                    let s0 = 128 - pbyte;
                                    let idx = (s0 & 255) as usize;
                                    let l0 = if s0 < 0 {
                                        (*row.add(idx)).wrapping_add(r0)
                                    } else {
                                        *row.add(idx)
                                    };
                                    let r0v = *row.add((256 - pbyte) as usize);
                                    sa[$a] = s0 as i16;
                                    la[$a] = l0;
                                    ra[$a] = r0v;
                                    r0a[$a] = r0;
                                }};
                            }
                            init_map!(0);
                            init_map!(1);
                            init_map!(2);
                            init_map!(4);
                            init_map!(5);
                            rm_cache.s = vld1q_s16(sa.as_ptr());
                            lv = vld1q_u16(la.as_ptr());
                            rv = vld1q_u16(ra.as_ptr());
                            rm_cache.l = lv;
                            rm_cache.r = rv;
                            rm_cache.r0 = vld1q_u16(r0a.as_ptr());
                        } else {
                            lv = rm_cache.l;
                            rv = rm_cache.r;
                        }
                        upper_lo = vsubq_u16(lv, rv);
                        if FUSED && BP < 7 {
                            flat_rm_small_advance(
                                rm_cache,
                                rm_base_l,
                                enc_bit,
                                64u16 >> BP,
                            );
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        rm_upper_lane!(0);
                        rm_upper_lane!(1);
                        rm_upper_lane!(2);
                        rm_upper_lane!(3);
                        rm_upper_lane!(4);
                        rm_upper_lane!(5);
                    }
                } else if SMALL {
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        let midv = vdupq_n_u32(mid as u32);
                        let maskv = vdupq_n_u32(255);
                        let pp = preds_p as *const u32;
                        let p0 = vandq_u32(vsubq_u32(midv, if FUSED || CACHED { rm_cache.preds[0] } else { vld1q_u32(pp) }), maskv);
                        let p1 = vandq_u32(vsubq_u32(midv, if FUSED || CACHED { rm_cache.preds[1] } else { vld1q_u32(pp.add(4)) }), maskv);
                        rm_upper_from_start!(0, vgetq_lane_u32::<0>(p0) as usize);
                        rm_upper_from_start!(1, vgetq_lane_u32::<1>(p0) as usize);
                        rm_upper_from_start!(2, vgetq_lane_u32::<2>(p0) as usize);
                        rm_upper_from_start!(4, vgetq_lane_u32::<0>(p1) as usize);
                        rm_upper_from_start!(5, vgetq_lane_u32::<1>(p1) as usize);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        rm_upper_lane!(0);
                        rm_upper_lane!(1);
                        rm_upper_lane!(2);
                        rm_upper_lane!(3);
                        rm_upper_lane!(4);
                        rm_upper_lane!(5);
                    }
                } else if ext && BP < 8 && FUSED {
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        if BP == 0 {
                            let mut sa = [0i16; 8];
                            let mut la = [0u16; 8];
                            let mut ra = [0u16; 8];
                            let mut r0a = [0u16; 8];
                            let mut sa2 = [0i16; 8];
                            let mut la2 = [0u16; 8];
                            let mut ra2 = [0u16; 8];
                            let mut r0a2 = [0u16; 8];
                            macro_rules! init_map {
                                ($dst:ident, $lane:literal, $a:expr) => {{
                                    let pbyte = *preds8_p.add($a) as i32;
                                    let row = *rm_base_l.add($a) as *const u16;
                                    let r0 = *row.add(FLAT_RM_R0_OFF);
                                    let s0 = 128 - pbyte;
                                    let idx = (s0 & 255) as usize;
                                    let l0 = if s0 < 0 {
                                        (*row.add(idx)).wrapping_add(r0)
                                    } else {
                                        *row.add(idx)
                                    };
                                    let r0v = *row.add((256 - pbyte) as usize);
                                    $dst.0[$lane] = s0 as i16;
                                    $dst.1[$lane] = l0;
                                    $dst.2[$lane] = r0v;
                                    $dst.3[$lane] = r0;
                                }};
                            }
                            // Reuse macro with tuple refs via local mutable bindings
                            let mut lo = (&mut sa, &mut la, &mut ra, &mut r0a);
                            let mut hi = (&mut sa2, &mut la2, &mut ra2, &mut r0a2);
                            init_map!(lo, 0, 0);
                            init_map!(lo, 1, 1);
                            init_map!(lo, 2, 2);
                            init_map!(lo, 3, 3);
                            init_map!(lo, 4, 4);
                            init_map!(lo, 5, 5);
                            init_map!(lo, 7, 7);
                            init_map!(hi, 0, 8);
                            init_map!(hi, 1, 9);
                            init_map!(hi, 2, 10);
                            rm_cache.s = vld1q_s16(sa.as_ptr());
                            rm_cache.l = vld1q_u16(la.as_ptr());
                            rm_cache.r = vld1q_u16(ra.as_ptr());
                            rm_cache.r0 = vld1q_u16(r0a.as_ptr());
                            rm_cache.s_hi = vld1q_s16(sa2.as_ptr());
                            rm_cache.l_hi = vld1q_u16(la2.as_ptr());
                            rm_cache.r_hi = vld1q_u16(ra2.as_ptr());
                            rm_cache.r0_hi = vld1q_u16(r0a2.as_ptr());
                            upper_lo = vsubq_u16(rm_cache.l, rm_cache.r);
                            upper_hi = vsubq_u16(rm_cache.l_hi, rm_cache.r_hi);
                        } else {
                            upper_lo = vsubq_u16(rm_cache.l, rm_cache.r);
                            upper_hi = vsubq_u16(rm_cache.l_hi, rm_cache.r_hi);
                        }
                        if BP < 7 {
                            flat_rm_large_advance(
                                rm_cache,
                                rm_base_l,
                                enc_bit,
                                64u16 >> BP,
                            );
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        rm_upper_lane!(0);
                        rm_upper_lane!(1);
                        rm_upper_lane!(2);
                        rm_upper_lane!(3);
                        rm_upper_lane!(4);
                        rm_upper_lane!(5);
                        rm_upper_lane!(7);
                        rm_upper_lane!(8);
                        rm_upper_lane!(9);
                        rm_upper_lane!(10);
                    }
                } else if ext {
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        let starts = vsubq_u8(
                            vdupq_n_u8(mid as u8),
                            ptrs.preds8_v,
                        );
                        rm_upper_from_start!(0, vgetq_lane_u8::<0>(starts) as usize);
                        rm_upper_from_start!(1, vgetq_lane_u8::<1>(starts) as usize);
                        rm_upper_from_start!(2, vgetq_lane_u8::<2>(starts) as usize);
                        rm_upper_from_start!(3, vgetq_lane_u8::<3>(starts) as usize);
                        rm_upper_from_start!(4, vgetq_lane_u8::<4>(starts) as usize);
                        rm_upper_from_start!(5, vgetq_lane_u8::<5>(starts) as usize);
                        rm_upper_from_start!(7, vgetq_lane_u8::<7>(starts) as usize);
                        rm_upper_from_start!(8, vgetq_lane_u8::<8>(starts) as usize);
                        rm_upper_from_start!(9, vgetq_lane_u8::<9>(starts) as usize);
                        rm_upper_from_start!(10, vgetq_lane_u8::<10>(starts) as usize);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        rm_upper_lane!(0);
                        rm_upper_lane!(1);
                        rm_upper_lane!(2);
                        rm_upper_lane!(3);
                        rm_upper_lane!(4);
                        rm_upper_lane!(5);
                        rm_upper_lane!(7);
                        rm_upper_lane!(8);
                        rm_upper_lane!(9);
                        rm_upper_lane!(10);
                    }
                } else {
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        let starts = vsubq_u8(
                            vdupq_n_u8(mid as u8),
                            ptrs.preds8_v,
                        );
                        rm_upper_from_start!(0, vgetq_lane_u8::<0>(starts) as usize);
                        rm_upper_from_start!(1, vgetq_lane_u8::<1>(starts) as usize);
                        rm_upper_from_start!(2, vgetq_lane_u8::<2>(starts) as usize);
                        rm_upper_from_start!(3, vgetq_lane_u8::<3>(starts) as usize);
                        rm_upper_from_start!(4, vgetq_lane_u8::<4>(starts) as usize);
                        rm_upper_from_start!(5, vgetq_lane_u8::<5>(starts) as usize);
                        rm_upper_from_start!(6, vgetq_lane_u8::<6>(starts) as usize);
                        rm_upper_from_start!(7, vgetq_lane_u8::<7>(starts) as usize);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        rm_upper_lane!(0);
                        rm_upper_lane!(1);
                        rm_upper_lane!(2);
                        rm_upper_lane!(3);
                        rm_upper_lane!(4);
                        rm_upper_lane!(5);
                        rm_upper_lane!(6);
                        rm_upper_lane!(7);
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            if !FUSED && !CACHED {
                unsafe {
                    use std::arch::aarch64::*;
                    let up = self.flat_rm_upper.as_mut_ptr();
                    vst1q_u16(up, upper_lo);
                    vst1q_u16(up.add(8), upper_hi);
                }
            }
            #[cfg(target_arch = "aarch64")]
            unsafe {
                use std::arch::aarch64::*;
                let one_u = vdupq_n_u32(1);
                let two_u = vdupq_n_u32(2);
                let scale = vdupq_n_f32(4096.0);
                let lo = vdupq_n_s32(1);
                let hi = vdupq_n_s32(4095);
                let mask = vdupq_n_u32(0u32.wrapping_sub(enc_bit));
                let (u0, u1) = (
                    vmovl_u16(vget_low_u16(upper_lo)),
                    vmovl_u16(vget_high_u16(upper_lo)),
                );
                if CACHED && !SMALL {
                    rm_cache.upper_lo = upper_lo;
                    rm_cache.upper_hi = upper_hi;
                }
                #[cfg(target_arch = "aarch64")]
                let (m0, m1) = if CACHED || (FUSED && SMALL) {
                    (rm_cache.mass[0], rm_cache.mass[1])
                } else {
                    (
                        vld1q_u32(self.flat_rm_mass.as_ptr()),
                        vld1q_u32(self.flat_rm_mass.as_ptr().add(4)),
                    )
                };
                #[cfg(not(target_arch = "aarch64"))]
                let (m0, m1) = (
                    vld1q_u32(self.flat_rm_mass.as_ptr()),
                    vld1q_u32(self.flat_rm_mass.as_ptr().add(4)),
                );
                let n0 = vcvtq_f32_u32(vaddq_u32(u0, one_u));
                let n1 = vcvtq_f32_u32(vaddq_u32(u1, one_u));
                let d0 = vcvtq_f32_u32(vaddq_u32(m0, two_u));
                let d1 = vcvtq_f32_u32(vaddq_u32(m1, two_u));
                let q0 = vmulq_f32(n0, scale);
                let q1 = vmulq_f32(n1, scale);
                let p0f = vdivq_f32(q0, d0);
                let p1f = vdivq_f32(q1, d1);
                let p0i = vminq_s32(vmaxq_s32(vcvtq_s32_f32(p0f), lo), hi);
                let p1i = vminq_s32(vmaxq_s32(vcvtq_s32_f32(p1f), lo), hi);
                let inp = self.inputs.as_mut_ptr();
                if SMALL {
                    *inp.add(rm_base) = st!(vgetq_lane_s32::<0>(p0i));
                    *inp.add(rm_base + 1) = st!(vgetq_lane_s32::<1>(p0i));
                    *inp.add(rm_base + 2) = st!(vgetq_lane_s32::<2>(p0i));
                    *inp.add(rm_base + 4) = st!(vgetq_lane_s32::<0>(p1i));
                    *inp.add(rm_base + 6) = st!(vgetq_lane_s32::<1>(p1i));
                } else {
                    *inp.add(rm_base) = st!(vgetq_lane_s32::<0>(p0i));
                    *inp.add(rm_base + 1) = st!(vgetq_lane_s32::<1>(p0i));
                    *inp.add(rm_base + 2) = st!(vgetq_lane_s32::<2>(p0i));
                    *inp.add(rm_base + 3) = st!(vgetq_lane_s32::<3>(p0i));
                    *inp.add(rm_base + 4) = st!(vgetq_lane_s32::<0>(p1i));
                    *inp.add(rm_base + 5) = st!(vgetq_lane_s32::<1>(p1i));
                    *inp.add(rm_base + 7) = st!(vgetq_lane_s32::<3>(p1i));
                    if ext {
                        let off = 8usize;
                        let u2 = vmovl_u16(vget_low_u16(upper_hi));

                        #[cfg(target_arch = "aarch64")]
                        let m2 = if CACHED || (FUSED && SMALL) {
                            rm_cache.mass[2]
                        } else {
                            vld1q_u32(self.flat_rm_mass.as_ptr().add(off))
                        };
                        #[cfg(not(target_arch = "aarch64"))]
                        let m2 = vld1q_u32(self.flat_rm_mass.as_ptr().add(off));
                        let n2 = vcvtq_f32_u32(vaddq_u32(u2, one_u));
                        let d2 = vcvtq_f32_u32(vaddq_u32(m2, two_u));
                        let p2i = vminq_s32(
                            vmaxq_s32(
                                vcvtq_s32_f32(vdivq_f32(vmulq_f32(n2, scale), d2)),
                                lo,
                            ),
                            hi,
                        );
                        *inp.add(21) = st!(vgetq_lane_s32::<0>(p2i));
                        *inp.add(20) = st!(vgetq_lane_s32::<1>(p2i));
                        *inp.add(22) = st!(vgetq_lane_s32::<2>(p2i));
                        if FUSED && BP < 7 {
                            let n2b = vbslq_u32(mask, u2, vsubq_u32(m2, u2));
                            #[cfg(target_arch = "aarch64")]
                            if SMALL {
                                rm_cache.mass[2] = n2b;
                            } else {
                                vst1q_u32(self.flat_rm_mass.as_mut_ptr().add(off), n2b);
                            }
                            #[cfg(not(target_arch = "aarch64"))]
                            {
                                vst1q_u32(self.flat_rm_mass.as_mut_ptr().add(off), n2b);
                            }
                        }
                    } else {
                        for i in 20..25usize {
                            *inp.add(i) = 0;
                        }
                    }
                }
                if FUSED && BP < 7 {
                    let n0b = vbslq_u32(mask, u0, vsubq_u32(m0, u0));
                    let n1b = vbslq_u32(mask, u1, vsubq_u32(m1, u1));
                    #[cfg(target_arch = "aarch64")]
                    if SMALL {
                        rm_cache.mass[0] = n0b;
                        rm_cache.mass[1] = n1b;
                    } else {
                        vst1q_u32(self.flat_rm_mass.as_mut_ptr(), n0b);
                        vst1q_u32(self.flat_rm_mass.as_mut_ptr().add(4), n1b);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        vst1q_u32(self.flat_rm_mass.as_mut_ptr(), n0b);
                        vst1q_u32(self.flat_rm_mass.as_mut_ptr().add(4), n1b);
                    }
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            {
                let rm_maps = if SMALL {
                    6usize
                } else if ext {
                    11usize
                } else {
                    8usize
                };
                let mut pvals = [0i32; 16];
                for a in 0..rm_maps {
                    let (mass, upper) = if CACHED {
                        (
                            unsafe { *rm_cache.mass.get_unchecked(a) },
                            unsafe { *rm_cache.upper.get_unchecked(a) } as u32,
                        )
                    } else {
                        (
                            unsafe { *self.flat_rm_mass.get_unchecked(a) },
                            unsafe { *self.flat_rm_upper.get_unchecked(a) } as u32,
                        )
                    };
                    pvals[a] = (((upper + 1) * 4096) / (mass + 2)).clamp(1, 4095) as i32;
                }
                unsafe {
                    if SMALL {
                        for a in [0usize, 1, 2, 4] {
                            *self.inputs.get_unchecked_mut(rm_base + a) = st!(pvals[a]);
                        }
                        *self.inputs.get_unchecked_mut(rm_base + 6) = st!(pvals[5]);
                    } else {
                        for a in 0..8usize {
                            *self.inputs.get_unchecked_mut(rm_base + a) = st!(pvals[a]);
                        }
                        if ext {
                            *self.inputs.get_unchecked_mut(rm_base + 6) = 0;
                            *self.inputs.get_unchecked_mut(21) = st!(pvals[8]);
                            *self.inputs.get_unchecked_mut(20) = st!(pvals[9]);
                            *self.inputs.get_unchecked_mut(22) = st!(pvals[10]);
                        } else {
                            for i in 20..24usize {
                                self.inputs[i] = 0;
                            }
                        }
                    }
                }
            }
        }
        if EXTRA {
            unsafe {
                if SMALL {
                    let idx = *state.extra_idx.get_unchecked(0) as usize;
                    let p = *ptrs.extra.get_unchecked(0);
                    let slot = (*p.add(idx) & 0x0fff) as usize;
                    *self.inputs.get_unchecked_mut(extra_base + 1) =
                        *tblp.get_unchecked(slot) as i32;
                } else {
                    for e in 0..3usize {
                        let idx = *state.extra_idx.get_unchecked(e) as usize;
                        let p = *ptrs.extra.get_unchecked(e);
                        let slot = (*p.add(idx) & 0x0fff) as usize;
                        *self.inputs.get_unchecked_mut(extra_base + e) =
                            *tblp.get_unchecked(slot) as i32;
                    }
                }
            }
        } else if bitpos == 0 {
            self.inputs[extra_base] = 0;
            self.inputs[extra_base + 1] = 0;
            if !SMALL {
                self.inputs[extra_base + 2] = 0;
            }
        }
        if ext {
            unsafe {
                let idx_a = pd_base | (((prefix_byte as usize) & 255) << 8);
                pd_idx_cur = idx_a;
                if !FUSED && !CACHED {
                    self.pd_idx_a = idx_a;
                }
                let raw_a = (*ptrs.ctxa.add(idx_a) & 0x0fff) as usize;
                *self.inputs.get_unchecked_mut(23) = *tblp.get_unchecked(raw_a) as i32;
            }
        } else if !SMALL {
            self.inputs[23] = 0;
        }
        if SMALL {
            let a = unsafe { *self.inputs.get_unchecked(4) };
            unsafe {
                *self.inputs.get_unchecked_mut(12) = a.clamp(-320, 320);
                *self.inputs.get_unchecked_mut(14) =
                    (a.abs().wrapping_mul(a) >> 11).clamp(-512, 512);
            }
        } else {
            let a = unsafe { *self.inputs.get_unchecked(0) };
            unsafe {
                *self.inputs.get_unchecked_mut(15) = a.clamp(-512, 512);
            }
        }
        let bit = bitpos as usize;
        let sel;
        let sel2;
        let sel3;
        let out_sel;
        {
            sel = if SMALL { self.mix_gate + bit } else { 0 };
            sel2 = sel2_base + bit;
            if SMALL {
                let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
                sel3 = self.sel3_base + bit;
                let fine = self.out_fine_base + bit;
                let coarse = self.out_coarse_base + bit;
                out_sel = mout.backoff_sel_small(fine, coarse);
            } else {
                let shifted = ch_shift | ((prefix as usize) << 4);
                sel3 = shifted | left_hi;
                out_sel = shifted | tile_q;
            }
        }
        #[cfg(target_arch = "aarch64")]
        macro_rules! update_cached_rm_mass {
            ($bit:expr) => {{
                if BP < 7 {
                    unsafe {
                        use std::arch::aarch64::*;
                        let mask = vdupq_n_u32(0u32.wrapping_sub($bit));
                        let u0 = vmovl_u16(vget_low_u16(upper_lo));
                        let u1 = vmovl_u16(vget_high_u16(upper_lo));
                        let m0 = rm_cache.mass[0];
                        let m1 = rm_cache.mass[1];
                        rm_cache.mass[0] = vbslq_u32(mask, u0, vsubq_u32(m0, u0));
                        rm_cache.mass[1] = vbslq_u32(mask, u1, vsubq_u32(m1, u1));
                        if ext {
                            let u2 = vmovl_u16(vget_low_u16(upper_hi));
                            let m2 = rm_cache.mass[2];
                            rm_cache.mass[2] = vbslq_u32(mask, u2, vsubq_u32(m2, u2));
                        }
                    }
                }
            }};
        }
        // SAFETY: flat-top5 models always allocate all three extra mixers.
        if !SMALL {
            if !FUSED && !CACHED {
                unsafe { self.mixer_pred.as_mut().unwrap_unchecked() }.sel = sel2;
            }
        }
        if SMALL {
            if !FUSED && !CACHED {
                self.mixer.sel = sel;
                unsafe { self.mixer3.as_mut().unwrap_unchecked() }.sel = sel3;
                unsafe { self.mixer_out.as_mut().unwrap_unchecked() }.sel = out_sel;
            }
            let squash = squash_in;
            let p1 = if CACHED {
                unsafe { mix_cache.m1_base.add(BP * 16) }
            } else {
                self.mixer.row_ptr_mut(sel, 16)
            };
            let p3 = if CACHED {
                unsafe { mix_cache.m3_base.add(BP * 16) }
            } else {
                unsafe {
                    self.mixer3.as_mut().unwrap_unchecked().row_ptr_mut(sel3, 16)
                }
            };
            if !FUSED && !CACHED {
                self.m1_row = p1;
                self.m3_row = p3;
            }
            if bitpos < 7 {
                unsafe {
                    crate::tables::prefetch_l1_ptr(p3.add(16) as *const u32);
                    crate::tables::prefetch_l1_ptr(p3.add(31) as *const u32);
                }
            }
            let mout_row = if CACHED {
                unsafe { mix_cache.mout_base.add(out_sel * 5) }
            } else {
                unsafe {
                    self.mixer_out.as_mut().unwrap_unchecked().row_ptr_mut(out_sel, 5)
                }
            };
            if !FUSED && !CACHED {
                self.mout_row = mout_row;
            }
            if FUSED {
                self.update_flat_contexts::<SMALL, EXTRA, BP, EXT, FUSED, false>(
                    enc_bit,
                    bitpos,
                    next_prefix,
                    res_idx_cur,
                    res_raw_cur,
                    pd_idx_cur,
                    res_slots,
                    res_upd,
                    state,
                    ptrs,
                    c5_mask,
                    rm_cache,
                );
            }
            let view = unsafe { self.inputs.get_unchecked(..16usize) };
            if CACHED {
                let s1 = self.mixer.bump_use_count_lr_exp_small_at(sel);
                let s3 = unsafe {
                    self.mixer3
                        .as_mut()
                        .unwrap_unchecked()
                        .bump_use_count_lr_exp_small_at(sel3)
                };
                let sh = unsafe {
                    self.mixer_out
                        .as_mut()
                        .unwrap_unchecked()
                        .bump_use_count_lr_out_small_at(out_sel)
                };
                let bit = Mixer::decode_update_two_n16_n5::<BP>(
                    p1,
                    p3,
                    mout_row,
                    view,
                    &ext_logits,
                    tbl,
                    squash,
                    s1,
                    s3,
                    sh,
                    unsafe { dec.unwrap_unchecked() },
                );
                #[cfg(target_arch = "aarch64")]
                update_cached_rm_mass!(bit);
                let nx = (prefix << 1) | bit;
                self.update_flat_contexts::<SMALL, EXTRA, BP, EXT, false, true>(
                    bit,
                    bitpos,
                    nx,
                    res_idx_cur,
                    res_raw_cur,
                    pd_idx_cur,
                    res_slots,
                    res_upd,
                    state,
                    ptrs,
                    c5_mask,
                    rm_cache,
                );
                bit as i32
            } else {
                let mixer3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
                let (pr_a, pr_b) = if FUSED {
                    let s1 = self.mixer.bump_use_count_lr_exp_small_at(sel);
                    let s3 = mixer3.bump_use_count_lr_exp_small_at(sel3);
                    Mixer::predict_update_two_n16_raw(
                        p1, p3, view, enc_bit, s1, s3, squash,
                    )
                } else {
                    Mixer::predict_two_n16_raw(
                        &mut self.mixer,
                        mixer3,
                        p1,
                        p3,
                        view,
                        squash,
                    )
                };
                if FUSED {
                    let sh = unsafe {
                        self.mixer_out
                            .as_mut()
                            .unwrap_unchecked()
                            .bump_use_count_lr_out_small_at(out_sel)
                    };
                    let l0 = st!(pr_a);
                    let l1 = st!(pr_b);
                    if bitpos >= 4 {
                        Mixer::predict_update_n5_raw(
                            mout_row, l0, l1, ext_logits[0], ext_logits[1],
                            ext_logits[2], enc_bit, sh, squash,
                        )
                    } else {
                        Mixer::predict_update_n5_lo2_raw(
                            mout_row, l0, l1, enc_bit, sh, squash,
                        )
                    }
                } else if bitpos >= 4 {
                    unsafe {
                        let lp = self.flat_logits.as_mut_ptr();
                        *lp = st!(pr_a);
                        *lp.add(1) = st!(pr_b);
                        *lp.add(2) = ext_logits[0];
                        *lp.add(3) = ext_logits[1];
                        *lp.add(4) = ext_logits[2];
                        let logits = std::slice::from_raw_parts(lp, 5);
                        self.mixer_out.as_mut().unwrap_unchecked()
                            .predict_n5_at(mout_row, logits, squash)
                    }
                } else {
                    unsafe {
                        let lp = self.flat_logits.as_mut_ptr();
                        *lp = st!(pr_a);
                        *lp.add(1) = st!(pr_b);
                        let logits = std::slice::from_raw_parts(lp, 2);
                        self.mixer_out.as_mut().unwrap_unchecked()
                            .predict_n5_lo2_at(mout_row, logits, squash)
                    }
                }
            }
        } else {
            let squash = squash_in;
            let p1 = if CACHED {
                unsafe { mix_cache.m1_base }
            } else if BP == 0 {
                self.mixer.row_ptr_mut(sel, 24)
            } else if BP < 8 {
                self.m1_row
            } else {
                self.mixer.row_ptr_mut(sel, 24)
            };
            let p2 = if CACHED {
                unsafe { mix_cache.m2_row.add(BP * 24) }
            } else if BP == 0 {
                let p = unsafe {
                    self.mixer_pred.as_mut().unwrap_unchecked().row_ptr_mut(sel2, 24)
                };
                if FUSED { mix_cache.m2_row = p; } else { self.m2_row = p; }
                p
            } else if BP < 8 {
                let p = unsafe {
                    if FUSED {
                        mix_cache.m2_row.add(24)
                    } else {
                        self.m2_row.add(24)
                    }
                };
                if FUSED {
                    if BP < 7 { mix_cache.m2_row = p; }
                } else {
                    self.m2_row = p;
                }
                p
            } else {
                let p = unsafe {
                    self.mixer_pred.as_mut().unwrap_unchecked().row_ptr_mut(sel2, 24)
                };
                if !FUSED { self.m2_row = p; }
                p
            };
            let p3 = if FUSED || CACHED {
                unsafe { mix_cache.m3_base.add((prefix as usize) * 384) }
            } else {
                unsafe {
                    self.mixer3.as_mut().unwrap_unchecked().row_ptr_mut(sel3, 24)
                }
            };
            #[cfg(target_arch = "aarch64")]
            let store_m1 = !FUSED;
            #[cfg(not(target_arch = "aarch64"))]
            let store_m1 = true;
            if !CACHED && store_m1 && (BP == 0 || BP >= 8) {
                self.m1_row = p1;
            }
            if !FUSED && !CACHED {
                self.m3_row = p3;
            }
            let mout_row = if FUSED || CACHED {
                unsafe { mix_cache.mout_base.add((prefix as usize) * 64) }
            } else {
                unsafe {
                    self.mixer_out.as_mut().unwrap_unchecked().row_ptr_mut(out_sel, 4)
                }
            };
            if !FUSED && !CACHED {
                self.mout_row = mout_row;
            }
            if FUSED {
                self.update_flat_contexts::<SMALL, EXTRA, BP, EXT, FUSED, false>(
                    enc_bit,
                    bitpos,
                    next_prefix,
                    res_idx_cur,
                    res_raw_cur,
                    pd_idx_cur,
                    res_slots,
                    res_upd,
                    state,
                    ptrs,
                    c5_mask,
                    rm_cache,
                );
            }
            let view = unsafe { self.inputs.get_unchecked(..24usize) };
            if CACHED {
                let s2 = Mixer::bump_use_count_lr_large_ptr(mix_cache.uses2, sel2);
                let bit = Mixer::decode_update_three_n24_n8::<BP>(
                    p1,
                    p2,
                    p3,
                    mout_row,
                    view,
                    tbl,
                    squash,
                    s2,
                    &mut mix_cache.pa,
                    unsafe { dec.unwrap_unchecked() },
                );
                let nx = (prefix << 1) | bit;
                self.update_flat_contexts::<SMALL, EXTRA, BP, EXT, false, true>(
                    bit,
                    bitpos,
                    nx,
                    res_idx_cur,
                    res_raw_cur,
                    pd_idx_cur,
                    res_slots,
                    res_upd,
                    state,
                    ptrs,
                    c5_mask,
                    rm_cache,
                );
                bit as i32
            } else {
                let mixer_pred = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() };
                let mixer3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
                let (pr_a, pr_b, pr_c) = if FUSED {
                    let s2 = mixer_pred.bump_use_count_lr_large_at(sel2);
                    #[cfg(target_arch = "aarch64")]
                    {
                        Mixer::predict_update_three_n24_cached_a(
                            &mut mix_cache.pa, p2, p3, view, enc_bit, s2, squash,
                        )
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        Mixer::predict_update_three_n24_raw(
                            p1, p2, p3, view, enc_bit, s2, squash,
                        )
                    }
                } else {
                    #[cfg(target_arch = "aarch64")]
                    {
                        Mixer::predict_three_n24_cached_a(
                            &mut self.mixer,
                            mixer_pred,
                            mixer3,
                            &mix_cache.pa,
                            p2,
                            p3,
                            view,
                            squash,
                        )
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        let _ = &mix_cache;
                        Mixer::predict_three_n24_raw(
                            &mut self.mixer,
                            mixer_pred,
                            mixer3,
                            p1,
                            p2,
                            p3,
                            view,
                            squash,
                        )
                    }
                };
                let l3 = st!(pr_c);
                let l0 = st!(pr_a);
                let l1 = st!(pr_b);
                if bitpos >= 4 {
                    if FUSED {
                        Mixer::predict_update_n8_raw(
                            mout_row, l0, l1, l3, enc_bit, squash,
                        )
                    } else {
                        unsafe {
                            let lp = self.flat_logits.as_mut_ptr();
                            *lp = l0;
                            *lp.add(1) = l1;
                            *lp.add(2) = l3;
                            *lp.add(3) = l1.clamp(-256, 256);
                            let logits = std::slice::from_raw_parts(lp, 4);
                            self.mixer_out.as_mut().unwrap_unchecked()
                                .predict_n4_squash_at(mout_row, logits, squash)
                        }
                    }
                } else if FUSED {
                    Mixer::predict_update_n8_lo4_raw(
                        mout_row, l0, l1, l3, enc_bit, squash,
                    )
                } else {
                    unsafe {
                        let lp = self.flat_logits.as_mut_ptr();
                        *lp = l0;
                        *lp.add(1) = l1;
                        *lp.add(2) = l3;
                        *lp.add(3) = l1.clamp(-448, 448);
                        let logits = std::slice::from_raw_parts(lp, 4);
                        self.mixer_out.as_mut().unwrap_unchecked()
                            .predict_n4_squash_at(mout_row, logits, squash)
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn update_flat_contexts<
        const SMALL: bool,
        const EXTRA: bool,
        const BP: usize,
        const EXT: bool,
        const FUSED: bool,
        const CACHED: bool,
    >(
        &mut self,
        bit: u32,
        bitpos: u32,
        next_prefix: u32,
        res_idx: usize,
        res_raw: u32,
        pd_idx_a: usize,
        res_slots: *mut u32,
        res_upd: *const u32,
        state: &mut FlatBitState,
        ptrs: &FlatTablePtrs,
        c5_mask: usize,
        rm_cache: &mut FlatRmCache,
    ) {
        let target = bit as i32 * 65535;
        let ext = EXT;
        let extra_on = EXTRA;
        if CACHED && BP < 6 {
            self.prefetch_decode_next_both::<SMALL, EXTRA, EXT>(
                next_prefix, BP as u32 + 2, ptrs,
            );
        }
        {
            let idx = state.idx.as_ptr();
            let idx5 = state.ctx5_idx;
            let target12 = (bit * 4095) as u16;
            if SMALL {
                let sched = &crate::compact::SCHED_SMALL;
                let ct = ptrs.ct.as_ptr();
                let ext = ptrs.ext.as_ptr();
                let extra = ptrs.extra.as_ptr();
                let ext_idx = state.ext_idx.as_ptr();
                let extra_idx = state.extra_idx.as_ptr();
                unsafe {
                    if bitpos >= 4 {
                        if extra_on {
                            Compact16::update_alt2_five_ptrs(ct, idx, target12, sched);
                            Compact16::update_alt2_three_one_ptrs(
                                ext,
                                *extra,
                                ext_idx,
                                *extra_idx as usize,
                                target12,
                                sched,
                            );
                        } else {
                            Compact16::update_alt2_five_three_ptrs(
                                ct, ext, idx, ext_idx, target12, sched,
                            );
                        }
                    } else if extra_on {
                        Compact16::update_alt2_five_one_ptrs(
                            ct, *extra, idx, *extra_idx as usize, target12, sched,
                        );
                    } else {
                        Compact16::update_alt2_five_ptrs(ct, idx, target12, sched);
                    }
                }
            } else if ext {
                let ct = ptrs.ct.as_ptr();
                let c5 = ptrs.c5;
                let ctxa = ptrs.ctxa;
                unsafe {
                    Compact16::update_alt2_eight_ptrs(
                        ct,
                        c5,
                        ctxa,
                        idx,
                        idx5,
                        pd_idx_a,
                        target12,
                        &crate::compact::SCHED_LARGE,
                    );
                }
            } else {
                let ct = unsafe { self.flat_ct.as_mut().unwrap_unchecked() };
                let c5 = unsafe { self.flat_c5_16.as_mut().unwrap_unchecked() };
                unsafe {
                    Compact16::update_alt2_seven(ct, c5, idx, idx5, target12);
                }
            }
        }
        let _ = target;
        unsafe {
            let idx = res_idx;
            let s = if FUSED || CACHED { res_raw } else { *res_slots.add(idx) };
            let p = (s & 0xffff) as i32;
            let n = s >> 16;
            let word = *res_upd.add(n as usize);
            let shift = (word & 0xff) as i32;
            let d = (target - p) >> shift;
            let carry = word & 0x0001_0000;
            *res_slots.add(idx) = s.wrapping_add(d as u32).wrapping_add(carry);
        }
        #[cfg(target_arch = "aarch64")]
        if !FUSED {
            unsafe {
                use std::arch::aarch64::*;
                if CACHED {
                    if !SMALL && BP < 7 {
                        let cache = rm_cache;
                        let u0 = vmovl_u16(vget_low_u16(cache.upper_lo));
                        let u1 = vmovl_u16(vget_high_u16(cache.upper_lo));
                        let m0 = cache.mass[0];
                        let m1 = cache.mass[1];
                        let mask = vdupq_n_u32(0u32.wrapping_sub(bit));
                        cache.mass[0] = vbslq_u32(mask, u0, vsubq_u32(m0, u0));
                        cache.mass[1] = vbslq_u32(mask, u1, vsubq_u32(m1, u1));
                        if ext {
                            let u2 = vmovl_u16(vget_low_u16(cache.upper_hi));
                            let m2 = cache.mass[2];
                            cache.mass[2] = vbslq_u32(mask, u2, vsubq_u32(m2, u2));
                        }
                    }
                } else {
                    let up = self.flat_rm_upper.as_ptr();
                    let ulo = vld1q_u16(up);
                    let u0 = vmovl_u16(vget_low_u16(ulo));
                    let u1 = vmovl_u16(vget_high_u16(ulo));
                    let m0 = vld1q_u32(self.flat_rm_mass.as_ptr());
                    let m1 = vld1q_u32(self.flat_rm_mass.as_ptr().add(4));
                    let d0 = vsubq_u32(m0, u0);
                    let d1 = vsubq_u32(m1, u1);
                    let mask = vdupq_n_u32(0u32.wrapping_sub(bit));
                    let n0 = vbslq_u32(mask, u0, d0);
                    let n1 = vbslq_u32(mask, u1, d1);
                    vst1q_u32(self.flat_rm_mass.as_mut_ptr(), n0);
                    vst1q_u32(self.flat_rm_mass.as_mut_ptr().add(4), n1);
                    if ext {
                        let off = 8usize;
                        let u2 = vmovl_u16(vget_low_u16(vld1q_u16(up.add(off))));
                        let m2 = vld1q_u32(self.flat_rm_mass.as_ptr().add(off));
                        let d2 = vsubq_u32(m2, u2);
                        let n2 = vbslq_u32(mask, u2, d2);
                        vst1q_u32(self.flat_rm_mass.as_mut_ptr().add(off), n2);
                    }
                }
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        if CACHED {
            if BP < 7 {
                unsafe {
                    let rm_maps = if SMALL { 6usize } else if ext { 11usize } else { 8usize };
                    let cache = rm_cache;
                    for a in 0..rm_maps {
                        let upper = *cache.upper.get_unchecked(a) as u32;
                        let old = *cache.mass.get_unchecked(a);
                        *cache.mass.get_unchecked_mut(a) = if bit != 0 {
                            upper
                        } else {
                            old - upper
                        };
                    }
                }
            }
        } else {
            unsafe {
                let rm_maps = if SMALL { 6usize } else if ext { 11usize } else { 8usize };
                for a in 0..rm_maps {
                    let upper = *self.flat_rm_upper.get_unchecked(a) as u32;
                    let old = *self.flat_rm_mass.get_unchecked(a);
                    *self.flat_rm_mass.get_unchecked_mut(a) = if bit != 0 {
                        upper
                    } else {
                        old - upper
                    };
                }
            }
        }
        if !SMALL && extra_on {
            unsafe {
                Compact16::update_alt2_three_ptrs(
                    ptrs.extra.as_ptr(),
                    state.extra_idx.as_ptr(),
                    (bit * 4095) as u16,
                    &crate::compact::SCHED_LARGE,
                );
            }
        }
        if bitpos < 7 {
            let pb = next_prefix & 255;
            let ps = unsafe { *self.salts.get_unchecked(pb as usize) };
            let raw = ptrs.direct_base | (pb << 8);
            let next_bit = bitpos + 1;
            if SMALL {
                let mask0 = ptrs.mask0;
                unsafe {
                    macro_rules! pf_ptr {
                        ($p:expr, $idx:expr) => {{
                            if !CACHED && !FUSED {
                                let ptr = ($p as *const u16).add($idx) as *const u32;
                                crate::tables::prefetch_l1_ptr(ptr);
                            }
                        }};
                    }
                    let idx0 = ((raw as u32) & mask0) as usize;
                    state.idx[0] = idx0 as u32;
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        let vps = vdupq_n_u32(ps);
                        let h = ptrs.dense_small;
                        let ix = veorq_u32(h, vps);
                        vst1q_u32(state.idx.as_mut_ptr().add(1), ix);
                        pf_ptr!(
                            *ptrs.ct.get_unchecked(1),
                            vgetq_lane_u32::<0>(ix) as usize
                        );
                        pf_ptr!(
                            *ptrs.ct.get_unchecked(2),
                            vgetq_lane_u32::<1>(ix) as usize
                        );
                        pf_ptr!(
                            *ptrs.ct.get_unchecked(3),
                            vgetq_lane_u32::<2>(ix) as usize
                        );
                        pf_ptr!(
                            *ptrs.ct.get_unchecked(4),
                            vgetq_lane_u32::<3>(ix) as usize
                        );
                        if next_bit >= 4 {
                            let h = ptrs.flat_ext_hashes_v;
                            let ix = veorq_u32(h, vps);
                            vst1q_u32(state.ext_idx.as_mut_ptr(), ix);
                            pf_ptr!(
                                *ptrs.ext.get_unchecked(0),
                                vgetq_lane_u32::<0>(ix) as usize
                            );
                            pf_ptr!(
                                *ptrs.ext.get_unchecked(1),
                                vgetq_lane_u32::<1>(ix) as usize
                            );
                            pf_ptr!(
                                *ptrs.ext.get_unchecked(2),
                                vgetq_lane_u32::<2>(ix) as usize
                            );
                        }
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        macro_rules! pf_ctx {
                            ($a:expr) => {{
                                let idx = (*self.dense_hashes.get_unchecked($a) ^ ps) as usize;
                                state.idx[$a] = idx as u32;
                                pf_ptr!(*ptrs.ct.get_unchecked($a), idx);
                            }};
                        }
                        pf_ctx!(1);
                        pf_ctx!(2);
                        pf_ctx!(3);
                        pf_ctx!(4);
                        if next_bit >= 4 {
                            macro_rules! pf_ext16 {
                                ($e:expr) => {{
                                    let idx =
                                        (*self.flat_ext_hashes.get_unchecked($e) ^ ps) as usize;
                                    state.ext_idx[$e] = idx as u32;
                                    pf_ptr!(*ptrs.ext.get_unchecked($e), idx);
                                }};
                            }
                            pf_ext16!(0);
                            pf_ext16!(1);
                            pf_ext16!(2);
                        }
                    }
                    if EXTRA {
                        let idx = (ptrs.extra_hash1 ^ ps) as usize;
                        state.extra_idx[0] = idx as u32;
                        pf_ptr!(*ptrs.extra.get_unchecked(0), idx);
                    }
                }
            } else {
                unsafe {
                    macro_rules! pf_slot {
                        ($p:expr, $idx:expr) => {{
                            if !CACHED && !FUSED {
                                let ptr = ($p as *const u16).add($idx) as *const u32;
                                crate::tables::prefetch_l1_ptr_nomem(ptr);
                            }
                        }};
                    }
                    #[cfg(target_arch = "aarch64")]
                    let vps = {
                        use std::arch::aarch64::*;
                        vdupq_n_u32(ps)
                    };
                    #[cfg(target_arch = "aarch64")]
                    {
                        use std::arch::aarch64::*;
                        macro_rules! pf_ptr {
                            ($p:expr, $idx:expr) => {{
                                let ptr = ($p as *const u16).add($idx) as *const u32;
                                crate::tables::prefetch_l1_ptr_nomem(ptr);
                            }};
                        }
                        state.idx[0] = raw;
                        let i0 = veorq_u32(ptrs.dense_large_v, vps);
                        vst1q_u32(state.idx.as_mut_ptr().add(1), i0);
                        let i5 = ptrs.dense_h13 ^ ps;
                        state.idx[5] = i5 as u32;
                        pf_slot!(*ptrs.ct.get_unchecked(1), vgetq_lane_u32::<0>(i0) as usize);
                        pf_slot!(*ptrs.ct.get_unchecked(2), vgetq_lane_u32::<1>(i0) as usize);
                        pf_slot!(*ptrs.ct.get_unchecked(3), vgetq_lane_u32::<2>(i0) as usize);
                        pf_slot!(*ptrs.ct.get_unchecked(4), vgetq_lane_u32::<3>(i0) as usize);
                        pf_slot!(*ptrs.ct.get_unchecked(5), i5 as usize);
                    }
                    #[cfg(not(target_arch = "aarch64"))]
                    {
                        self.dense_hashes[0] = raw ^ ps;
                        for a in 0..6usize {
                            let idx = ((self.dense_hashes[a] ^ ps) & self.flat_masks[a]) as usize;
                            state.idx[a] = idx as u32;
                            pf_slot!(*ptrs.ct.get_unchecked(a), idx);
                        }
                    }
                    let idx5 = (ptrs.ctx5_hash ^ ps) as usize;
                    state.ctx5_idx = idx5;
                    if !CACHED && !FUSED {
                        crate::tables::prefetch_l1_ptr_nomem(ptrs.c5.add(idx5) as *const u32);
                    }
                    if EXTRA {
                        #[cfg(target_arch = "aarch64")]
                        {
                            use std::arch::aarch64::*;
                            macro_rules! pf_ptr {
                                ($p:expr, $idx:expr) => {{
                                    if !FUSED && !CACHED {
                                        let ptr = ($p as *const u16).add($idx) as *const u32;
                                        crate::tables::prefetch_l1_ptr_nomem(ptr);
                                    }
                                }};
                            }
                            let h = vld1q_u32(self.extra_hashes.as_ptr());
                            let ix = veorq_u32(h, vps);
                            vst1q_u32(state.extra_idx.as_mut_ptr(), ix);
                            pf_slot!(*ptrs.extra.get_unchecked(0), vgetq_lane_u32::<0>(ix) as usize);
                            pf_slot!(*ptrs.extra.get_unchecked(1), vgetq_lane_u32::<1>(ix) as usize);
                            pf_slot!(*ptrs.extra.get_unchecked(2), vgetq_lane_u32::<2>(ix) as usize);
                        }
                        #[cfg(not(target_arch = "aarch64"))]
                        {
                            for e in 0..3usize {
                                let idx = ((self.extra_hashes[e] ^ ps) & self.extra_masks[e]) as usize;
                                state.extra_idx[e] = idx as u32;
                                pf_slot!(*ptrs.extra.get_unchecked(e), idx);
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn update_flat_top5<
        const SMALL: bool,
        const EXTRA: bool,
        const BP: usize,
        const EXT: bool,
        const FUSED: bool,
    >(
        &mut self,
        bit: u32,
    ) {
        let bitpos = if BP < 8 { BP as u32 } else { self.bitpos };
        if !FUSED {
            let next_prefix = (self.prefix << 1) | bit;
            let ptrs = self.flat_table_ptrs();
            let mut state = self.flat_bit_state();
            let mut rm_cache = FlatRmCache::zero();
            let c5_mask = match self.flat_c5_16.as_ref() {
                Some(c5) => c5.mask(),
                None => 0,
            };
            self.update_flat_contexts::<SMALL, EXTRA, BP, EXT, false, false>(
                bit,
                bitpos,
                next_prefix,
                self.flat_res_idx,
                0,
                self.pd_idx_a,
                self.res_slots_ptr,
                self.res_update_row,
                &mut state,
                &ptrs,
                c5_mask,
                &mut rm_cache,
            );
            self.store_flat_bit_state(&state);
            self.prefix = next_prefix;
            self.bitpos = bitpos + 1;
        }
        let n_mix = if SMALL { 16usize } else { 24usize };
        let view = unsafe { self.inputs.get_unchecked(..n_mix) };
        let m1 = &mut self.mixer;
        let _ = n_mix;
        if SMALL {
            if !FUSED {
                let p1 = self.m1_row;
                let p3 = self.m3_row;
                let pr_a = m1.pr;
                let pr_b = unsafe { self.mixer3.as_ref().unwrap_unchecked().pr };
                let s1 = m1.bump_use_count_lr_exp_small();
                let m3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
                let s3 = m3.bump_use_count_lr_exp_small();
                Mixer::update_two_n16_shift_raw(p1, p3, pr_a, pr_b, bit, view, s1, s3);
            }
        } else if FUSED {
            // Mixer weights were updated in the fused prediction step.
        } else {
            let _s1 = 11;
            let m2 = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() };
            let s2 = m2.bump_use_count_lr_large();
            let pr_a = m1.pr;
            let pr_b = m2.pr;
            let pr_c = unsafe { self.mixer3.as_ref().unwrap_unchecked().pr };
            let p1 = self.m1_row;
            let p2 = self.m2_row;
            let p3 = self.m3_row;
            Mixer::update_three_n24_large_shift_raw(
                p1, p2, p3, pr_a, pr_b, pr_c, bit, view, s2,
            );
        }
        if !FUSED {
            let logits = self.flat_logits.as_ptr();
            let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
            let sh = if SMALL {
                let uses = mout.bump_use_count_sel();
                if uses <= 2048 { 12 } else { 13 }
            } else {
                13
            };
            if SMALL {
                let wp = self.mout_row;
                if bitpos >= 4 {
                    let slice = unsafe { std::slice::from_raw_parts(logits, 5) };
                    mout.update_n5_shift_at(wp, bit, slice, sh);
                } else {
                    let slice = unsafe { std::slice::from_raw_parts(logits, 2) };
                    mout.update_n5_lo2_shift_at(wp, bit, slice, sh);
                }
            } else {
                let slice = unsafe { std::slice::from_raw_parts(logits, 4) };
                let wp = self.mout_row;
                mout.update_n4_shift_at(wp, bit, slice, sh);
            }
        }
    }

    /// True when the full flat-top5 model can take the fused encode path.
    #[inline(always)]
    pub fn flat_full_fast(&self) -> bool {
        true
    }

    #[inline(always)]
    fn flat_table_ptrs(&self) -> FlatTablePtrs {
        FlatTablePtrs {
            ct: self.ct_mut_ptrs,
            ext: self.ext_mut_ptrs,
            extra: self.extra_mut_ptrs,
            c5: self.c5_slots_mut,
            ctxa: self.ctx_a_slots_mut,
            direct_base: self.direct_base,
            mask0: self.flat_masks[0],
            ctx5_hash: self.flat_ctx5_hash,
            extra_hash1: self.extra_hashes[1],
            #[cfg(target_arch = "aarch64")]
            dense_small: unsafe {
                std::arch::aarch64::vld1q_u32(self.dense_hashes.as_ptr().add(1))
            },
            #[cfg(target_arch = "aarch64")]
            flat_ext_hashes_v: unsafe {
                std::arch::aarch64::vld1q_u32(self.flat_ext_hashes.as_ptr())
            },
            #[cfg(target_arch = "aarch64")]
            dense_large_v: unsafe {
                std::arch::aarch64::vld1q_u32(self.dense_hashes.as_ptr().add(1))
            },
            #[cfg(target_arch = "aarch64")]
            dense_h13: self.dense_hashes[5],
            #[cfg(target_arch = "aarch64")]
            preds8_v: unsafe {
                std::arch::aarch64::vld1q_u8(self.flat_rm_preds8.as_ptr())
            },
        }
    }

    #[inline(always)]
    fn load_flat_mixer_cache(&self) -> FlatMixerCache {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let p = self.mixer.row_ptr(0, 24);
            let ch_shift = self.ch << 12;
            let left_hi = (self.left_byte as usize) >> 4;
            let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
            FlatMixerCache {
                pa: [
                    vld1q_s32(p),
                    vld1q_s32(p.add(4)),
                    vld1q_s32(p.add(8)),
                    vld1q_s32(p.add(12)),
                    vld1q_s32(p.add(16)),
                    vld1q_s32(p.add(20)),
                ],
                m1_base: std::ptr::null_mut(),
                m2_row: std::ptr::null_mut(),
                m3_base: self
                    .mixer3
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add((ch_shift | left_hi) * 24),
                mout_base: self
                    .mixer_out
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add((ch_shift | tile_q) * 4),
                uses2: std::ptr::null_mut(),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        unsafe {
            let ch_shift = self.ch << 12;
            let left_hi = (self.left_byte as usize) >> 4;
            let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
            FlatMixerCache {
                pa: [0; 1],
                m1_base: std::ptr::null_mut(),
                m2_row: std::ptr::null_mut(),
                m3_base: self
                    .mixer3
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add((ch_shift | left_hi) * 24),
                mout_base: self
                    .mixer_out
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add((ch_shift | tile_q) * 4),
                uses2: std::ptr::null_mut(),
            }
        }
    }

    #[inline(always)]
    fn load_flat_decode_mixer_cache<const SMALL: bool>(&self) -> FlatMixerCache {
        let mut cache = FlatMixerCache::zero();
        unsafe {
            if SMALL {
                cache.m1_base = self
                    .mixer
                    .row_base_ptr()
                    .add(self.mix_gate * 16);
                cache.m3_base = self
                    .mixer3
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add(self.sel3_base * 16);
                cache.mout_base = self
                    .mixer_out
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr();
            } else {
                cache.m1_base = self.mixer.row_base_ptr();
                let mp = self.mixer_pred.as_ref().unwrap_unchecked();
                cache.uses2 = mp.uses_raw_ptr();
                cache.m2_row = mp
                    .row_base_ptr()
                    .add(self.sel2_base * 24);
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    let p = self.mixer.row_ptr(0, 24);
                    cache.pa = [
                        vld1q_s32(p),
                        vld1q_s32(p.add(4)),
                        vld1q_s32(p.add(8)),
                        vld1q_s32(p.add(12)),
                        vld1q_s32(p.add(16)),
                        vld1q_s32(p.add(20)),
                    ];
                }
                let ch_shift = self.ch << 12;
                let left_hi = (self.left_byte as usize) >> 4;
                let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
                cache.m3_base = self
                    .mixer3
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add((ch_shift | left_hi) * 24);
                cache.mout_base = self
                    .mixer_out
                    .as_ref()
                    .unwrap_unchecked()
                    .row_base_ptr()
                    .add((ch_shift | tile_q) * 4);
            }
        }
        cache
    }

    #[inline(always)]
    fn load_flat_rm_cache_small(&self) -> FlatRmCache {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            FlatRmCache {
                mass: [
                    vld1q_u32(self.flat_rm_mass.as_ptr()),
                    vld1q_u32(self.flat_rm_mass.as_ptr().add(4)),
                    vld1q_u32(self.flat_rm_mass.as_ptr().add(8)),
                ],
                preds: [
                    vld1q_u32(self.flat_rm_preds.as_ptr() as *const u32),
                    vld1q_u32(self.flat_rm_preds.as_ptr().add(4) as *const u32),
                    vld1q_u32(self.flat_rm_preds.as_ptr().add(8) as *const u32),
                ],
                upper_lo: vdupq_n_u16(0),
                upper_hi: vdupq_n_u16(0),
                s: vdupq_n_s16(0),
                l: vdupq_n_u16(0),
                r: vdupq_n_u16(0),
                r0: vdupq_n_u16(0),
                s_hi: vdupq_n_s16(0),
                l_hi: vdupq_n_u16(0),
                r_hi: vdupq_n_u16(0),
                r0_hi: vdupq_n_u16(0),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut preds = [0u32; 16];
            for i in 0..16usize {
                preds[i] = self.flat_rm_preds[i] as u32;
            }
            FlatRmCache {
                mass: self.flat_rm_mass,
                preds,
                upper: [0; 16],
            }
        }
    }

    #[inline(always)]
    fn load_flat_rm_cache_decode<const SMALL: bool>(&self) -> FlatRmCache {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let z = vdupq_n_u32(0);
            FlatRmCache {
                mass: [
                    vld1q_u32(self.flat_rm_mass.as_ptr()),
                    vld1q_u32(self.flat_rm_mass.as_ptr().add(4)),
                    if SMALL {
                        z
                    } else {
                        vld1q_u32(self.flat_rm_mass.as_ptr().add(8))
                    },
                ],
                preds: if SMALL {
                    [
                        vld1q_u32(self.flat_rm_preds.as_ptr() as *const u32),
                        vld1q_u32(self.flat_rm_preds.as_ptr().add(4) as *const u32),
                        vld1q_u32(self.flat_rm_preds.as_ptr().add(8) as *const u32),
                    ]
                } else {
                    [z; 3]
                },
                upper_lo: vdupq_n_u16(0),
                upper_hi: vdupq_n_u16(0),
                s: vdupq_n_s16(0),
                l: vdupq_n_u16(0),
                r: vdupq_n_u16(0),
                r0: vdupq_n_u16(0),
                s_hi: vdupq_n_s16(0),
                l_hi: vdupq_n_u16(0),
                r_hi: vdupq_n_u16(0),
                r0_hi: vdupq_n_u16(0),
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let mut preds = [0u32; 16];
            if SMALL {
                for i in 0..16usize {
                    preds[i] = self.flat_rm_preds[i] as u32;
                }
            }
            FlatRmCache {
                mass: self.flat_rm_mass,
                preds,
                upper: [0; 16],
            }
        }
    }

    #[inline(always)]
    fn store_flat_mixer_cache(&mut self, cache: &FlatMixerCache) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            use std::arch::aarch64::*;
            let p = self.mixer.row_ptr_mut(0, 24);
            vst1q_s32(p, cache.pa[0]);
            vst1q_s32(p.add(4), cache.pa[1]);
            vst1q_s32(p.add(8), cache.pa[2]);
            vst1q_s32(p.add(12), cache.pa[3]);
            vst1q_s32(p.add(16), cache.pa[4]);
            vst1q_s32(p.add(20), cache.pa[5]);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = cache;
        }
    }

    #[inline(always)]
    fn flat_bit_state(&self) -> FlatBitState {
        FlatBitState {
            idx: self.idx,
            ext_idx: self.flat_ext_idx,
            extra_idx: self.extra_idx,
            ctx5_idx: self.flat_ctx5_idx,
        }
    }

    #[inline(always)]
    fn store_flat_bit_state(&mut self, state: &FlatBitState) {
        self.idx = state.idx;
        self.flat_ext_idx = state.ext_idx;
        self.extra_idx = state.extra_idx;
        self.flat_ctx5_idx = state.ctx5_idx;
    }

    #[inline(always)]
    pub fn decode_flat_full_byte<const SMALL: bool, const EXT: bool, const EXTRA: bool>(
        &mut self,
        dec: &mut crate::arith::Decoder<'_>,
    ) -> u8 {
        let mut prefix = 1u32;
        let mut byte = 0u8;
        let tblp = self.stretch_padded;
        let tbl = self.stretch_tbl;
        let squash_tbl = self.mixer.squash_table();
        let res_pbyte = self.flat_res_pbyte;
        let res_bin = self.flat_bin_table;
        let res_base = self.flat_res_base;
        let res_slots = self.res_slots_ptr;
        let res_upd = self.res_update_row;
        let pd_base = (self.ch << 16) | self.pd_ctx_a as usize;
        let ch_shift = self.ch << 12;
        let left_hi = (self.left_byte as usize) >> 4;
        let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
        let sel2_base = self.sel2_base;
        let ptrs = self.flat_table_ptrs();
        let mut state = self.flat_bit_state();
        let mut mix_cache = self.load_flat_decode_mixer_cache::<SMALL>();
        let mut rm_cache = self.load_flat_rm_cache_decode::<SMALL>();
        let c5_mask = if SMALL {
            0
        } else {
            unsafe { self.flat_c5_16.as_ref().unwrap_unchecked().mask() }
        };
        macro_rules! bit_step {
            ($k:expr) => {{
                let bit = self.predict_flat_top5::<SMALL, EXTRA, $k, EXT, false, true>(
                    0, prefix, 0, tblp, tbl, squash_tbl,
                    res_pbyte, res_bin, res_base, res_slots, res_upd,
                    pd_base, ch_shift, left_hi, tile_q, sel2_base,
                    &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache,
                    Some(&mut *dec),
                ) as u32;
                prefix = (prefix << 1) | bit;
                byte = (byte << 1) | bit as u8;
            }};
        }
        bit_step!(0);
        bit_step!(1);
        bit_step!(2);
        bit_step!(3);
        bit_step!(4);
        bit_step!(5);
        bit_step!(6);
        bit_step!(7);
        if !SMALL {
            self.store_flat_mixer_cache(&mix_cache);
        }
        byte
    }

    #[inline]
    pub fn encode_flat_full_byte_fast<const SMALL: bool, const EXT: bool, const EXTRA: bool>(
        &mut self,
        enc: &mut crate::arith::Encoder,
        byte: u8,
    ) {
        let mut probs = [0u16; 8];
        let mut prefix = 1;
        let tblp = self.stretch_padded;
        let tbl = self.stretch_tbl;
        let squash_tbl = self.mixer.squash_table();
        let res_pbyte = self.flat_res_pbyte;
        let res_bin = self.flat_bin_table;
        let res_base = self.flat_res_base;
        let res_slots = self.res_slots_ptr;
        let res_upd = self.res_update_row;
        let pd_base = (self.ch << 16) | self.pd_ctx_a as usize;
        let ch_shift = self.ch << 12;
        let left_hi = (self.left_byte as usize) >> 4;
        let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
        let sel2_base = self.sel2_base;
        let ptrs = self.flat_table_ptrs();
        let mut state = self.flat_bit_state();
        let mut mix_cache = if SMALL {
            FlatMixerCache::zero()
        } else {
            self.load_flat_mixer_cache()
        };
        let mut rm_cache = if SMALL {
            self.load_flat_rm_cache_small()
        } else {
            FlatRmCache::zero()
        };
        let c5_mask = if SMALL {
            0
        } else {
            unsafe { self.flat_c5_16.as_ref().unwrap_unchecked().mask() }
        };
        let mut pf_p = 2u32 | (((byte >> 7) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 1, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 6) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 2, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 5) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 3, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 4) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 4, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 3) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 5, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 2) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 6, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 1) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 7, pd_base, &ptrs);
        macro_rules! bit_step {
            ($k:expr) => {{
                let bit = ((byte >> (7 - $k)) & 1) as u32;
                let next_prefix = (prefix << 1) | bit;
                probs[$k] = self
                    .predict_flat_top5::<SMALL, EXTRA, $k, EXT, true, false>(
                        bit, prefix, next_prefix, tblp, tbl, squash_tbl,
                        res_pbyte, res_bin, res_base, res_slots, res_upd,
                        pd_base, ch_shift, left_hi, tile_q, sel2_base,
                        &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
                    ) as u16;
                self.update_flat_top5::<SMALL, EXTRA, $k, EXT, true>(bit);
                prefix = next_prefix;
            }};
        }
        bit_step!(0);
        bit_step!(1);
        bit_step!(2);
        bit_step!(3);
        bit_step!(4);
        bit_step!(5);
        bit_step!(6);
        bit_step!(7);
        if !SMALL {
            self.store_flat_mixer_cache(&mix_cache);
        }
        enc.encode_byte_probs(byte, &probs);
    }

    /// Fused eight-bit encode for the flat-top5 path. Mirrors the codec bit
    /// loop exactly, including the optional forced terminal bit.
    #[inline]
    pub fn encode_flat_full_byte<const SMALL: bool, const EXT: bool, const EXTRA: bool>(
        &mut self,
        enc: &mut crate::arith::Encoder,
        byte: u8,
    ) {
        let mut prefix = self.prefix;
        let tblp = self.stretch_padded;
        let tbl = self.stretch_tbl;
        let squash_tbl = self.mixer.squash_table();
        let res_pbyte = self.flat_res_pbyte;
        let res_bin = self.flat_bin_table;
        let res_base = self.flat_res_base;
        let res_slots = self.res_slots_ptr;
        let res_upd = self.res_update_row;
        let pd_base = (self.ch << 16) | self.pd_ctx_a as usize;
        let ch_shift = self.ch << 12;
        let left_hi = (self.left_byte as usize) >> 4;
        let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
        let sel2_base = self.sel2_base;
        let ptrs = self.flat_table_ptrs();
        let mut state = self.flat_bit_state();
        let mut mix_cache = if SMALL {
            FlatMixerCache::zero()
        } else {
            self.load_flat_mixer_cache()
        };
        let mut rm_cache = if SMALL {
            self.load_flat_rm_cache_small()
        } else {
            FlatRmCache::zero()
        };
        let c5_mask = if SMALL {
            0
        } else {
            unsafe { self.flat_c5_16.as_ref().unwrap_unchecked().mask() }
        };
        let mut pf_p = 2u32 | (((byte >> 7) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 1, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 6) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 2, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 5) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 3, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 4) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 4, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 3) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 5, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 2) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 6, pd_base, &ptrs);
        pf_p = (pf_p << 1) | (((byte >> 1) & 1) as u32);
        self.prefetch_encode_prefix::<SMALL, EXTRA, EXT>(pf_p, 7, pd_base, &ptrs);
        macro_rules! bit_step {
            ($k:expr) => {{
                let bit = ((byte >> (7 - $k)) & 1) as u32;
                let next_prefix = (prefix << 1) | bit;
                let p = self.predict_flat_top5::<SMALL, EXTRA, $k, EXT, true, false>(
                    bit, prefix, next_prefix, tblp, tbl, squash_tbl,
                    res_pbyte, res_bin, res_base, res_slots, res_upd,
                    pd_base, ch_shift, left_hi, tile_q, sel2_base,
                    &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
                ) as u32;
                self.update_flat_top5::<SMALL, EXTRA, $k, EXT, true>(bit);
                prefix = next_prefix;
                enc.encode(bit, p);
            }};
        }
        bit_step!(0);
        bit_step!(1);
        bit_step!(2);
        bit_step!(3);
        bit_step!(4);
        bit_step!(5);
        bit_step!(6);
        bit_step!(7);
        if !SMALL {
            self.store_flat_mixer_cache(&mix_cache);
        }
    }

    #[inline(always)]
    fn end_byte_flat_top5<
        const SMALL: bool,
        const EXT: bool,
        const FULL: bool,
        const C: usize,
        const RGB3: bool,
    >(
        &mut self,
        byte: u8,
        x_cur: usize,
    ) {
        if FULL || (!self.flat_rm_bypass && !self.flat_rm_cdf.is_empty()) {
            let ext = EXT;
            let maps = if ext { 11usize } else { 8usize };
            let upd_maps = if SMALL { 6usize } else { maps };
            let lanes = if RGB3 { 3usize } else { self.layout_channels.max(1) as usize };
            let x = x_cur;
            let c = if C < 3 { C } else { self.cur_c as usize };
            let preds = self.flat_rm_preds.as_ptr();
            let preds8 = self.flat_rm_preds8.as_ptr();
            let bases = self.flat_rm_base.as_ptr();
            let byte_i = byte as i32;
            let do_update = if SMALL {
                (self.flat_rm_bytes & 4) == 0
            } else {
                true
            };
            let odd_byte = (self.flat_rm_bytes & 1) != 0;
            let half_upd = if SMALL { false } else { !odd_byte };
            let half_odd_upd = if SMALL { false } else { odd_byte };
            let idx0 = (x * lanes + c) * maps;
            let dst = unsafe { self.flat_rm_err_cur.as_mut_ptr().add(idx0) };
            if SMALL {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let bv = vdupq_n_u32(byte as u32);
                    let mask = vdupq_n_u32(255);
                    let pp = preds as *const u32;
                    let p0 = vandq_u32(vld1q_u32(pp), mask);
                    let p1 = vandq_u32(vld1q_u32(pp.add(4)), mask);
                    let r0 = vandq_u32(vsubq_u32(bv, p0), mask);
                    let r1 = vandq_u32(vsubq_u32(bv, p1), mask);
                    let z = vdupq_n_u32(0);
                    let hi = vsetq_lane_u32::<0>(vgetq_lane_u32::<0>(r1), z);
                    let hi = vsetq_lane_u32::<2>(vgetq_lane_u32::<1>(r1), hi);
                    let d0 = vmovn_s32(vreinterpretq_s32_u32(r0));
                    let d1 = vmovn_s32(vreinterpretq_s32_u32(hi));
                    let ds = vmovn_s16(vcombine_s16(d0, d1));
                    let abs16 = vabsq_s16(vmovl_s8(ds));
                    vst1_u8(dst, vmovn_u16(vreinterpretq_u16_s16(abs16)));
                    if do_update {
                        macro_rules! rm_upd_small {
                            ($a:expr, $r:expr) => {{
                                let row_ptr = *bases.add($a) as *mut u16;
                                let row =
                                    std::slice::from_raw_parts_mut(row_ptr, FLAT_RM_ROW);
                                flat_rm_cdf_add(row, $r as usize + 1);
                            }};
                        }
                        rm_upd_small!(0, vgetq_lane_u32::<0>(r0));
                        rm_upd_small!(1, vgetq_lane_u32::<1>(r0));
                        rm_upd_small!(2, vgetq_lane_u32::<2>(r0));
                        rm_upd_small!(4, vgetq_lane_u32::<0>(r1));
                        rm_upd_small!(5, vgetq_lane_u32::<1>(r1));
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    macro_rules! rm_end_small {
                        ($a:expr, $dstidx:expr, $update:literal) => {{
                            unsafe {
                                let pred = (*preds.add($a) & 255) as usize;
                                if $update {
                                    let r = (byte as usize + 256 - pred) & 255;
                                    let row_ptr = *bases.add($a) as *mut u16;
                                    let row = std::slice::from_raw_parts_mut(row_ptr, FLAT_RM_ROW);
                                    flat_rm_cdf_add(row, r + 1);
                                }
                                *dst.add($dstidx) =
                                    flat_s(byte_i - pred as i32).unsigned_abs().min(255) as u8;
                            }
                        }};
                    }
                    if do_update {
                        rm_end_small!(0, 0, true);
                        rm_end_small!(1, 1, true);
                        rm_end_small!(2, 2, true);
                        rm_end_small!(3, 3, false);
                        rm_end_small!(4, 4, true);
                        rm_end_small!(5, 6, true);
                    } else {
                        rm_end_small!(0, 0, false);
                        rm_end_small!(1, 1, false);
                        rm_end_small!(2, 2, false);
                        rm_end_small!(3, 3, false);
                        rm_end_small!(4, 4, false);
                        rm_end_small!(5, 6, false);
                    }
                    unsafe {
                        *dst.add(5) = 0;
                        *dst.add(7) = 0;
                    }
                }
            } else if ext {
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let bv = vdupq_n_u8(byte);
                    let err = vsubq_u8(bv, vld1q_u8(preds8));
                    let err = vsetq_lane_u8::<6>(0, err);
                    vst1q_u8(dst, err);
                }
                #[cfg(not(target_arch = "aarch64"))]
                unsafe {
                    for a in 0..11usize {
                        if a == 6 {
                            *dst.add(a) = 0;
                        } else {
                            let pred = *preds8.add(a) as usize;
                            *dst.add(a) =
                                ((byte as usize + 256 - pred) & 255) as u8;
                        }
                    }
                }
                macro_rules! rm_upd_ext {
                    ($a:expr) => {{
                        unsafe {
                            let r = *dst.add($a) as usize;
                            let row_ptr = *bases.add($a) as *mut u16;
                            let row = std::slice::from_raw_parts_mut(row_ptr, FLAT_RM_ROW);
                            flat_rm_cdf_add(row, r + 1);
                        }
                    }};
                }
                if odd_byte {
                    rm_upd_ext!(0);
                    rm_upd_ext!(1);
                    rm_upd_ext!(3);
                    rm_upd_ext!(4);
                    rm_upd_ext!(5);
                    rm_upd_ext!(7);
                    rm_upd_ext!(8);
                } else {
                    rm_upd_ext!(2);
                    rm_upd_ext!(7);
                    rm_upd_ext!(9);
                    rm_upd_ext!(10);
                }
            } else {
                for a in 0..upd_maps {
                    unsafe {
                        let pred = *preds8.add(a) as usize;
                        let r = (byte as usize + 256 - pred) & 255;
                        if do_update {
                            let row_ptr = *bases.add(a) as *mut u16;
                            let row = std::slice::from_raw_parts_mut(row_ptr, FLAT_RM_ROW);
                            flat_rm_cdf_add(row, r + 1);
                        }
                        *dst.add(a) =
                            flat_s(byte_i - pred as i32).unsigned_abs().min(255) as u8;
                    }
                }
            }
            self.flat_rm_bytes = self.flat_rm_bytes.wrapping_add(1);
            if self.flat_rm_bytes >= self.flat_rm_half {
                self.flat_rm_bytes = 0;
                #[cfg(target_arch = "aarch64")]
                unsafe {
                    use std::arch::aarch64::*;
                    let rows = self.flat_rm_cdf.len() / FLAT_RM_ROW;
                    let mut row = self.flat_rm_cdf.as_mut_ptr();
                    for _ in 0..rows {
                        let base = *row.add(FLAT_RM_BASE_OFF);
                        let vb = vdupq_n_u16(base);
                        let mut p = row;
                        let end = row.add(256);
                        while p.add(32) <= end {
                            let v0 = vaddq_u16(vld1q_u16(p), vb);
                            let v1 = vaddq_u16(vld1q_u16(p.add(8)), vb);
                            let v2 = vaddq_u16(vld1q_u16(p.add(16)), vb);
                            let v3 = vaddq_u16(vld1q_u16(p.add(24)), vb);
                            vst1q_u16(p, vshrq_n_u16::<1>(v0));
                            vst1q_u16(p.add(8), vshrq_n_u16::<1>(v1));
                            vst1q_u16(p.add(16), vshrq_n_u16::<1>(v2));
                            vst1q_u16(p.add(24), vshrq_n_u16::<1>(v3));
                            p = p.add(32);
                        }
                        while p < end {
                            *p = (*p).wrapping_add(base) >> 1;
                            p = p.add(1);
                        }
                        let r0v = *row;
                        let r0 = vdupq_n_u16(r0v);
                        let v0 = vld1q_u16(row);
                        let v1 = vld1q_u16(row.add(8));
                        let v2 = vld1q_u16(row.add(16));
                        let v3 = vld1q_u16(row.add(24));
                        vst1q_u16(row.add(256), vsubq_u16(v0, r0));
                        vst1q_u16(row.add(264), vsubq_u16(v1, r0));
                        vst1q_u16(row.add(272), vsubq_u16(v2, r0));
                        vst1q_u16(row.add(280), vsubq_u16(v3, r0));
                        *row.add(FLAT_RM_BASE_OFF) = 0;
                        *row.add(FLAT_RM_R0_OFF) = r0v;
                        row = row.add(FLAT_RM_ROW);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for row in self.flat_rm_cdf.chunks_mut(FLAT_RM_ROW) {
                    let base = row[FLAT_RM_BASE_OFF];
                    for v in row[..256].iter_mut() {
                        *v = v.wrapping_add(base) >> 1;
                    }
                    let r0 = row[0];
                    for j in 0..32 {
                        row[256 + j] = row[j].wrapping_sub(r0);
                    }
                    row[FLAT_RM_BASE_OFF] = 0;
                    row[FLAT_RM_R0_OFF] = r0;
                }
            }
        }
        if RGB3 || self.tile14_cur_nf > 0 {
            let slot = self.tile14_cur_slot;
            unsafe {
                let cnt = *self.tile14_row_cnt.get_unchecked(slot) as usize;
                let idx = slot * TILE14_STRIDE + cnt;
                *self.tile14_t_buf.as_mut_ptr().add(idx) =
                    flat_s(byte as i32 - self.tile14_cur_t) as i8;
                *self.tile14_row_cnt.as_mut_ptr().add(slot) = (cnt + 1) as u8;
            }
        }
    }

    /// Probability (12 bit) that the next bit is 1.
    #[inline]
    pub fn predict(&mut self) -> i32 {
        let prefix = self.prefix;
        let tblp = self.stretch_padded;
        let tbl = self.stretch_tbl;
        let squash_tbl = self.mixer.squash_table();
        let res_pbyte = self.flat_res_pbyte;
        let res_bin = self.flat_bin_table;
        let res_base = self.flat_res_base;
        let res_slots = self.res_slots_ptr;
        let res_upd = self.res_update_row;
        let pd_base = (self.ch << 16) | self.pd_ctx_a as usize;
        let ch_shift = self.ch << 12;
        let left_hi = (self.left_byte as usize) >> 4;
        let tile_q = ((self.flat_tile_pred as usize) >> 4) & 15;
        let sel2_base = self.sel2_base;
        let ptrs = self.flat_table_ptrs();
        let mut state = self.flat_bit_state();
        let mut mix_cache = if self.small28 {
            FlatMixerCache::zero()
        } else {
            self.load_flat_mixer_cache()
        };
        let mut rm_cache = FlatRmCache::zero();
        let c5_mask = match self.flat_c5_16.as_ref() {
            Some(c5) => c5.mask(),
            None => 0,
        };
        if self.small28 {
            if self.extra_on {
                self.predict_flat_top5::<true, true, 8, false, false, false>(
                    0, prefix, 0, tblp, tbl, squash_tbl,
                    res_pbyte, res_bin, res_base, res_slots, res_upd,
                    pd_base, ch_shift, left_hi, tile_q, sel2_base,
                    &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
                )
            } else {
                self.predict_flat_top5::<true, false, 8, false, false, false>(
                    0, prefix, 0, tblp, tbl, squash_tbl,
                    res_pbyte, res_bin, res_base, res_slots, res_upd,
                    pd_base, ch_shift, left_hi, tile_q, sel2_base,
                    &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
                )
            }
        } else if self.use_ext {
            if self.extra_on {
                self.predict_flat_top5::<false, true, 8, true, false, false>(
                    0, prefix, 0, tblp, tbl, squash_tbl,
                    res_pbyte, res_bin, res_base, res_slots, res_upd,
                    pd_base, ch_shift, left_hi, tile_q, sel2_base,
                    &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
                )
            } else {
                self.predict_flat_top5::<false, false, 8, true, false, false>(
                    0, prefix, 0, tblp, tbl, squash_tbl,
                    res_pbyte, res_bin, res_base, res_slots, res_upd,
                    pd_base, ch_shift, left_hi, tile_q, sel2_base,
                    &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
                )
            }
        } else if self.extra_on {
            self.predict_flat_top5::<false, true, 8, false, false, false>(
                0, prefix, 0, tblp, tbl, squash_tbl,
                res_pbyte, res_bin, res_base, res_slots, res_upd,
                pd_base, ch_shift, left_hi, tile_q, sel2_base,
                &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
            )
        } else {
            self.predict_flat_top5::<false, false, 8, false, false, false>(
                0, prefix, 0, tblp, tbl, squash_tbl,
                res_pbyte, res_bin, res_base, res_slots, res_upd,
                pd_base, ch_shift, left_hi, tile_q, sel2_base,
                &mut state, &ptrs, c5_mask, &mut mix_cache, &mut rm_cache, None,
            )
        }
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        if self.small28 {
            if self.extra_on {
                self.update_flat_top5::<true, true, 8, false, false>(bit)
            } else {
                self.update_flat_top5::<true, false, 8, false, false>(bit)
            }
        } else if self.use_ext {
            if self.extra_on {
                self.update_flat_top5::<false, true, 8, true, false>(bit)
            } else {
                self.update_flat_top5::<false, false, 8, true, false>(bit)
            }
        } else if self.extra_on {
            self.update_flat_top5::<false, true, 8, false, false>(bit)
        } else {
            self.update_flat_top5::<false, false, 8, false, false>(bit)
        }
    }

    #[inline(always)]
    pub fn is_small28(&self) -> bool {
        self.small28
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
        let x = self.cur_x as usize;
        if self.small28 {
            self.end_byte_flat_top5::<true, false, false, 3, false>(byte, x);
        } else if self.use_ext {
            self.end_byte_flat_top5::<false, true, false, 3, false>(byte, x);
        } else {
            self.end_byte_flat_top5::<false, false, false, 3, false>(byte, x);
        }
    }

    /// Fast end-of-byte path for the fused flat-top5 encode loop.
    #[inline(always)]
    pub fn end_byte_fast<const SMALL: bool, const EXT: bool, const C: usize>(
        &mut self,
        byte: u8,
        x: usize,
    ) {
        self.end_byte_flat_top5::<SMALL, EXT, true, C, true>(byte, x);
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
        assert_eq!(small.t17_shift, [10, 10, 12]);
        let mut large =
            Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new(2_000_000);
        assert!(!large.small28);
        assert_eq!(large.fit_rows, 9);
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
