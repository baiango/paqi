//! The 2D context mixing model.
//!
//! Per sample byte the model builds a set of context hashes from the 2D
//! neighbourhood of the pixel (left, up, diagonals, gradients), from the
//! already decoded channels at the same pixel, and from a byte level match
//! model. Each context feeds an adaptive probability counter; the stretched
//! probabilities are combined by a logistic mixer whose weights are selected
//! by channel, bit position, local activity and match state, then refined by
//! two SSE/APM stages.

use crate::compact::Compact16;
use crate::counter::CounterTable;
use crate::image::ImageData;
use crate::indirect::IndirectModel;
use crate::match_model::MatchModel;
use crate::mixer::Mixer;
use crate::tables::{grad8, q8};

pub const N_MODELS: usize = 20;
pub const N_MODELS_V10: usize = 22;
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

/// V21 flat-top5 per-gate learning-rate schedules for the coarse and
/// left-byte first-level mixers.
#[inline]
fn flat_v21_lr1(uses: u16) -> u32 {
    if uses <= 1024 {
        9
    } else if uses <= 4096 {
        10
    } else {
        11
    }
}

#[inline]
fn flat_v21_lr3(uses: u16) -> u32 {
    if uses <= 1024 {
        8
    } else if uses <= 4096 {
        9
    } else {
        10
    }
}

/// Predictor-byte experts fed to the mixer alongside the context models.
///
/// Each expert proposes the byte that a simple spatial predictor expects. Its
/// own adaptive table learns how reliable the proposed bit is, conditioned on
/// the bit position and the proposed byte itself. Unlike a residual coder, the
/// pixel stream remains raw; the experts only steer the mixer.
pub const N_PRED_EXPERTS: usize = 17;
pub const N_PRED_EXPERTS_V10: usize = 24;
pub const N_PRED_EXPERTS_V11: usize = 30;
pub const N_PRED_EXPERTS_V14: usize = 34;
const PRED_CONF_BITS: u32 = 11;
const PRED_CONF_LIMIT: u32 = 63;
/// R47: packed expert update descriptor flags.
const DESC_CONF: u16 = 1 << 12;
const DESC_INVERT: u16 = 1 << 13;
const DESC_SKIP: u16 = 1 << 14;
const REF_LAGS: usize = 64;
const REF_MIN_SAMPLES: u32 = 16;

pub const N_INPUTS: usize = N_MODELS + 2 + N_PRED_EXPERTS + 1; // contexts + match + indirect + predictors + bias
pub const N_INPUTS_V10: usize = N_MODELS_V10 + 2 + N_PRED_EXPERTS_V10 + 1;
pub const N_INPUTS_V11: usize = N_MODELS_V11 + 2 + N_PRED_EXPERTS_V11 + 1;
pub const N_INPUTS_V14: usize = N_MODELS_V11 + 2 + N_PRED_EXPERTS_V14 + 1;

/// Container format version written by new encoders. Version 10 adds the
/// self-describing feature header; version 11 widens periods, adds reference
/// modes and the 26-context/30-predictor model; version 12 fixes the default
/// path to that geometry with universal causal reference predictors. Version
/// 13 fences DC-normalized match semantics behind the same fixed header;
/// version 14 keeps that header and adds four certified predictor slots plus
/// the round-5 match domains. Version 15 keeps the same header and geometry
/// with causal local-shift predictors. Version 16 adds fixed-lift raw low-bit
/// colour evidence. Version 17 adds round-8 causal raw evidence. Version 18
/// adds round-9 aligned-tile gradient and seam evidence. Version 19 is the
/// shortcut header: kinds 1..5 carry verified structural payloads and kind 6
/// carries the RGBA alpha shortcut mask with v18 model semantics. v8..v18
/// decode behaviour stays frozen.
pub const CURRENT_FORMAT_VERSION: u8 = 19;

/// Tunable constants (exposed so benchmark binaries can explore them).
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    pub limit: u32,
    pub lr_shift: u32,
    /// Added to the log2 table size derived from the image size.
    pub table_delta: i32,
    pub use_match: bool,
    pub use_indirect: bool,
    /// Include the MED prediction in the mixer gate selection.
    pub mix_med: bool,
    /// Bitmask of enabled context models.
    pub model_mask: u32,
    /// Feed the spatial/channel predictor experts to the mixer.
    pub pred_experts: bool,
    /// Container version of the stream being coded. Encoders set the current
    /// version; `parse_header` overwrites it from the version byte on decode.
    /// It is derived, not serialized, and selects legacy (8) or current (9)
    /// model semantics.
    pub format_version: u8,
    /// Serialized model tier in the formerly reserved tuning byte. Tier 0
    /// keeps historical v18/kind-8 model behavior; tier 1 selects the compact
    /// default predictor profile.
    pub model_tier: u8,
}

pub const ALL_MODELS: u32 = (1u32 << N_MODELS) - 1;

/// Parsed self-describing v10/v11 feature state handed to the model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelConfig {
    /// 8-bit >=3-channel stream after the fixed G / R-G / B-G lift.
    pub lifted_rgb: bool,
    pub features: u32,
    pub spatial: u8,
    pub period_y: u8,
    pub period_x: u8,
    pub variant: u8,
    pub channel_planar: bool,
    /// v11 fields (zero for v8/v9/v10 streams).
    pub period_y2: u8,
    pub period_x2: u8,
    pub shift_y: i8,
    pub shift_x: i8,
    pub mismatch_mode: u8,
    pub dc_mode: u8,
    pub ref_mode: u8,
    /// Version-19 container kind (zero for v8..v18 streams).
    pub kind: u8,
    /// Version-19 recommendation feature mask; kept separate from `features`
    /// so legacy feature-bit meanings never change.
    pub feature_mask: u32,
    /// Version-19 flat-top5 V21 optimization mode from the header reserved
    /// byte (0 = original V21 semantics, 1 = speed-trimmed V21 semantics,
    /// 2 = unified tuned V21 semantics, 3 = unified tuned V24 predictors,
    /// 4 = model-style V24 context/RM profile with tuned rows/tables,
    /// 5 = mode 4 with compact 16-bit context and ext counters,
    /// 6 = mode 5 with sixth context (slot 13),
    /// 7 = mode 6 with tuned compact schedule, ctx5 compact counter, LR and rows,
    /// 8 = mode 7 with slower initial/flat shift-3 compact schedule,
    /// 9 = mode 8 with channel-0/1 raw-source context refinements and
    ///     reduced channel-0 predictor-expert work,
    /// 10 = mode 9 with a sixth residual map, 4-bin cross-channel RM history,
    ///      tuned blue predictor rows, a three-group channel-0 mixer gate and
    ///      an exact four-neighbour channel-0 slot-13 context,
    /// 11 = mode 10 with the RGB plateau/route shortcut disabled and a causal
    ///      per-tile linear predictor residual map,
    /// 12 = mode 11 with per-row causal tile weight refits from decoded rows,
    /// 13 = mode 12 with row-weighted local tile Gram forgetting,
    /// 14 = mode 13 with a 26-feature sliding-window tile predictor, wider
    ///      tile stride, per-row weight-2 recency and tuned precision,
    /// 15 = mode 14 with specialized tile Gram update/solve and added
    ///      cross-channel tile features for channels 0 and 1,
    /// 16 = mode 15 with extra source-domain and second-channel tile features,
    /// 17 = mode 16 with vectorized full-row Gram accumulation,
    /// 18 = mode 17 with tile-centered residual map and channel weight scales,
    /// 19 = mode 18 with vectorized tile Gram ring updates,
    /// 20 = mode 19 with tile-prediction high bits in mixer gate state,
    /// 21 = mode 20 with neighbouring-tile Gram pooling for chroma channels
    ///      and tile-prediction high bits in the tile residual-map context,
    /// 22 = mode 21 with extra causal chroma/previous-channel tile features,
    /// 23 = mode 22 with further long-reach chroma tile features,
    /// 24 = mode 23 with tuned table/RM budgets, global red-channel mixer gate
    ///      sharing and adjusted mixer learning-rate schedules,
    /// 25 = mode 24 with maximum compact-context and extended-table budgets,
    /// 26 = mode 25 with channel-2 `uul` feature and constant mixer bias,
    /// 27 = mode 26 with retuned chroma tile pooling, a fourth tile RM
    ///      context, extra second-channel blue tile features and width-22
    ///      mixer fast paths,
    /// 28 = mode 27 with image-scale adaptive mixer/tile-window schedules,
    /// 29 = mode 28 with retuned large-image chroma pooling and an extra
    ///      channel-2 previous-previous `lll` tile feature).
    pub flat_mode: u8,
    /// Optional table-capacity hint in samples (zero uses image size).
    pub capacity_bytes: usize,
}

impl ModelConfig {
    #[inline]
    pub fn has(&self, bit: u32) -> bool {
        self.features & (1 << bit) != 0
    }
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            format_version: crate::codec::VERSION,
            limit: 15,
            lr_shift: 12,
            table_delta: 0,
            use_match: true,
            use_indirect: true,
            mix_med: false,
            model_mask: ALL_MODELS,
            pred_experts: true,
            model_tier: 0,
        }
    }
}

impl Tuning {
    /// Effort presets. 1 is about 1.5x faster than the default, 2 sits in
    /// between, 3 is the full model.
    pub fn level(level: u8) -> Self {
        // order1, order2, left/up, MED, 2x2, cross channel, MED errors
        const FAST: u32 =
            (1 << 1) | (1 << 2) | (1 << 4) | (1 << 7) | (1 << 8) | (1 << 12) | (1 << 15);
        // fast + order0, order3, l/ul, u/ul, 3x2, cross2, run
        const MEDIUM: u32 =
            FAST | (1 << 0) | (1 << 3) | (1 << 5) | (1 << 6) | (1 << 9) | (1 << 13) | (1 << 16);
        let base = Self::default();
        match level {
            0 | 1 => Self {
                model_mask: FAST,
                table_delta: -2,
                // Near neutral in ratio and a table lookup per byte; the fast
                // levels skip it and its table entirely.
                use_indirect: false,
                ..base
            },
            2 => Self {
                model_mask: MEDIUM,
                table_delta: -1,
                use_indirect: false,
                ..base
            },
            _ => base,
        }
    }

    pub fn is_enabled(&self, i: usize) -> bool {
        self.model_mask & (1 << i) != 0
    }

    /// True when the stream uses the version-9 model semantics.
    #[inline]
    pub fn is_v9(&self) -> bool {
        self.format_version >= 9
    }

    pub fn to_bytes(&self) -> [u8; 9] {
        let mut flags = 0u8;
        if self.use_match {
            flags |= 1;
        }
        if self.use_indirect {
            flags |= 2;
        }
        if self.mix_med {
            flags |= 4;
        }
        if self.pred_experts {
            flags |= 8;
        }
        let mask = (self.model_mask & ALL_MODELS).max(1).to_le_bytes();
        [
            self.limit.clamp(4, 255) as u8,
            self.lr_shift.clamp(8, 24) as u8,
            self.model_tier,
            self.table_delta.clamp(-8, 8) as i8 as u8,
            flags,
            mask[0],
            mask[1],
            mask[2],
            mask[3],
        ]
    }

    pub fn from_bytes(b: &[u8; 9]) -> Result<Self, String> {
        let limit = b[0] as u32;
        let lr_shift = b[1] as u32;
        let table_delta = b[3] as i8 as i32;
        let flags = b[4];
        let mask = u32::from_le_bytes([b[5], b[6], b[7], b[8]]);
        let model_tier = b[2];
        if !(4..=255).contains(&limit)
            || !(8..=24).contains(&lr_shift)
            || !(-8..=8).contains(&table_delta)
            || mask == 0
            || mask & !ALL_MODELS != 0
            || model_tier > 1
        {
            return Err("invalid model parameters in header".into());
        }
        Ok(Self {
            // The caller replaces this with the container version byte.
            format_version: 8,
            limit,
            lr_shift,
            table_delta,
            use_match: flags & 1 != 0,
            use_indirect: flags & 2 != 0,
            mix_med: flags & 4 != 0,
            model_mask: mask,
            pred_experts: flags & 8 != 0,
            model_tier,
        })
    }
}

/// Base table size (log2 slots) per model. Small, dense contexts get small
/// tables; high-order spatial contexts get more.
const TABLE_BITS: [u32; N_MODELS] = [
    10, // order 0
    18, // order 1 (left), direct-indexed for 8-bit streams
    17, // order 2 (left 2)
    20, // order 3 (left 3)
    18, // left, up
    18, // up, up-left
    18, // cross-channel pair: two previous channels + left neighbours
    22, // MED prediction + gradients
    22, // 2x2 quantised neighbourhood
    22, // 3x2 quantised neighbourhood
    20, // vertical u, uu, uuu
    22, // gradient signs + quantised l/u
    21, // cross channel
    21, // cross channel 2
    20, // low resolution neighbours
    22, // neighbouring MED prediction errors
    18, // run length + left value
    21, // JPEG 8x8 block phase (DCT-II grid)
    21, // 4:2:0 chroma: half-resolution chroma neighbours
    21, // 4:2:0 chroma: co-sited luma 2x2
];

/// Version-10 slot table sizes (R01 contract); slots 20/21 are fixed at 16.
const TABLE_BITS_V10: [u32; N_MODELS_V10] = [
    10, 18, 17, 20, 18, 18, 18, 22, 22, 22, 20, 18, 21, 21, 20, 22, 18, 20, 21, 21, 16, 16,
];

/// Version-11 slot table sizes. Slots 0..21 keep their v10 meanings; 22..25
/// are the wrapped-delta, mismatch/run, dual-direction phase and reserved
/// contexts.
const TABLE_BITS_V11: [u32; N_MODELS_V11] = [
    10, 18, 17, 20, 18, 18, 18, 22, 22, 22, 20, 18, 21, 21, 20, 22, 18, 20, 21, 21, 16, 18, 18, 18,
    18, 16,
];

#[inline]
const fn mix2(a: u32, b: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_F491);
    h ^ (h >> 13)
}

#[inline(always)]
fn mix2_prehashed(a: u32, b_mul: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b_mul;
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

/// Number of differing bytes between two equal-length slices. Every lane
/// accumulates a mismatch bit; the sum is independent of the evaluation
/// order, so vector and scalar paths agree exactly.
#[inline]
fn mismatch_count(a: &[u8], b: &[u8]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    unsafe { mismatch_count_ptr(a.as_ptr(), b.as_ptr(), a.len()) }
}

#[inline]
unsafe fn mismatch_count_ptr(ap: *const u8, bp: *const u8, n: usize) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut acc0 = vdupq_n_u16(0);
        let mut acc1 = vdupq_n_u16(0);
        let mut acc2 = vdupq_n_u16(0);
        let mut acc3 = vdupq_n_u16(0);
        let one = vdupq_n_u8(1);
        let mut pa = ap;
        let mut pb = bp;
        let mut rem = n;
        while rem >= 128 {
            let a0 = vld1q_u8(pa);
            let b0 = vld1q_u8(pb);
            let a1 = vld1q_u8(pa.add(16));
            let b1 = vld1q_u8(pb.add(16));
            let a2 = vld1q_u8(pa.add(32));
            let b2 = vld1q_u8(pb.add(32));
            let a3 = vld1q_u8(pa.add(48));
            let b3 = vld1q_u8(pb.add(48));
            acc0 = vpadalq_u8(acc0, vbicq_u8(one, vceqq_u8(a0, b0)));
            acc1 = vpadalq_u8(acc1, vbicq_u8(one, vceqq_u8(a1, b1)));
            acc2 = vpadalq_u8(acc2, vbicq_u8(one, vceqq_u8(a2, b2)));
            acc3 = vpadalq_u8(acc3, vbicq_u8(one, vceqq_u8(a3, b3)));
            let a4 = vld1q_u8(pa.add(64));
            let b4 = vld1q_u8(pb.add(64));
            let a5 = vld1q_u8(pa.add(80));
            let b5 = vld1q_u8(pb.add(80));
            let a6 = vld1q_u8(pa.add(96));
            let b6 = vld1q_u8(pb.add(96));
            let a7 = vld1q_u8(pa.add(112));
            let b7 = vld1q_u8(pb.add(112));
            acc0 = vpadalq_u8(acc0, vbicq_u8(one, vceqq_u8(a4, b4)));
            acc1 = vpadalq_u8(acc1, vbicq_u8(one, vceqq_u8(a5, b5)));
            acc2 = vpadalq_u8(acc2, vbicq_u8(one, vceqq_u8(a6, b6)));
            acc3 = vpadalq_u8(acc3, vbicq_u8(one, vceqq_u8(a7, b7)));
            pa = pa.add(128);
            pb = pb.add(128);
            rem -= 128;
        }
        while rem >= 16 {
            let va = vld1q_u8(pa);
            let vb = vld1q_u8(pb);
            acc0 = vpadalq_u8(acc0, vbicq_u8(one, vceqq_u8(va, vb)));
            pa = pa.add(16);
            pb = pb.add(16);
            rem -= 16;
        }
        let acc = vaddq_u16(vaddq_u16(acc0, acc1), vaddq_u16(acc2, acc3));
        let mut sum = vaddlvq_u16(acc) as u32;
        while rem > 0 {
            sum += (*pa != *pb) as u32;
            pa = pa.add(1);
            pb = pb.add(1);
            rem -= 1;
        }
        sum
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0u32;
        let mut i = 0usize;
        while i < n {
            sum += (*ap.add(i) != *bp.add(i)) as u32;
            i += 1;
        }
        sum
    }
}

/// Same as [`mismatch_count_ptr`] but may stop early and return
/// `limit + 1` as soon as the running count exceeds `limit`. Used only for
/// candidate rejection where any value above the limit is equivalent.
#[inline]
unsafe fn mismatch_count_ptr_limit(
    ap: *const u8,
    bp: *const u8,
    n: usize,
    limit: u32,
) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let one = vdupq_n_u8(1);
        let mut pa = ap;
        let mut pb = bp;
        let mut rem = n;
        let mut total = 0u32;
        while rem >= 256 {
            let mut acc0 = vdupq_n_u16(0);
            let mut acc1 = vdupq_n_u16(0);
            let mut acc2 = vdupq_n_u16(0);
            let mut acc3 = vdupq_n_u16(0);
            let mut k = 0usize;
            while k < 256 {
                let a0 = vld1q_u8(pa.add(k));
                let b0 = vld1q_u8(pb.add(k));
                let a1 = vld1q_u8(pa.add(k + 16));
                let b1 = vld1q_u8(pb.add(k + 16));
                let a2 = vld1q_u8(pa.add(k + 32));
                let b2 = vld1q_u8(pb.add(k + 32));
                let a3 = vld1q_u8(pa.add(k + 48));
                let b3 = vld1q_u8(pb.add(k + 48));
                acc0 = vpadalq_u8(acc0, vbicq_u8(one, vceqq_u8(a0, b0)));
                acc1 = vpadalq_u8(acc1, vbicq_u8(one, vceqq_u8(a1, b1)));
                acc2 = vpadalq_u8(acc2, vbicq_u8(one, vceqq_u8(a2, b2)));
                acc3 = vpadalq_u8(acc3, vbicq_u8(one, vceqq_u8(a3, b3)));
                k += 64;
            }
            let acc = vaddq_u16(vaddq_u16(acc0, acc1), vaddq_u16(acc2, acc3));
            total += vaddlvq_u16(acc) as u32;
            if total > limit {
                return limit.saturating_add(1);
            }
            pa = pa.add(256);
            pb = pb.add(256);
            rem -= 256;
        }
        let mut acc0 = vdupq_n_u16(0);
        while rem >= 16 {
            let va = vld1q_u8(pa);
            let vb = vld1q_u8(pb);
            acc0 = vpadalq_u8(acc0, vbicq_u8(one, vceqq_u8(va, vb)));
            pa = pa.add(16);
            pb = pb.add(16);
            rem -= 16;
        }
        total += vaddlvq_u16(acc0) as u32;
        while rem > 0 {
            total += (*pa != *pb) as u32;
            pa = pa.add(1);
            pb = pb.add(1);
            rem -= 1;
        }
        total
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0u32;
        let mut i = 0usize;
        while i < n {
            sum += (*ap.add(i) != *bp.add(i)) as u32;
            if sum > limit {
                return limit.saturating_add(1);
            }
            i += 1;
        }
        sum
    }
}

/// Build circular horizontal modular first differences of one completed row.
#[inline(always)]
unsafe fn build_diff_row(
    ptr: *const u16,
    base: usize,
    channels: usize,
    w: usize,
    out: *mut u8,
) {
    let row = ptr.add(base);
    let mut last = (*row.add((w - 1) * channels) & 0xff) as u8;
    let mut x = 0usize;
    while x < w {
        let cur = (*row.add(x * channels) & 0xff) as u8;
        *out.add(x) = cur.wrapping_sub(last);
        last = cur;
        x += 1;
    }
}

/// Count differing bytes in up to 16 bytes using a byte-lane high-bit mask.
/// Only the low `n` bytes are compared; the caller provides 16 readable bytes.
#[inline]
fn mismatch_count_u128(ap: *const u8, bp: *const u8, n: usize) -> u32 {
    let a = unsafe { ap.cast::<u128>().read_unaligned() };
    let b = unsafe { bp.cast::<u128>().read_unaligned() };
    let x = a ^ b;
    let lo = x & 0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f;
    let nz = lo.wrapping_add(0x7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f_7f7f) | x;
    let hi = nz & 0x8080_8080_8080_8080_8080_8080_8080_8080;
    let mask = if n >= 16 {
        u128::MAX
    } else {
        (1u128 << (n * 8)) - 1
    };
    (hi & mask).count_ones()
}

/// Count matching bytes in a 16-byte prefix. Caller guarantees 16 readable
/// bytes at both pointers.
#[inline(always)]
fn prefix_matches16(ap: *const u8, bp: *const u8) -> u32 {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: caller guarantees 16 readable bytes; NEON is mandatory.
        unsafe {
            let a = vld1q_u8(ap);
            let b = vld1q_u8(bp);
            let eq = vceqq_u8(a, b);
            let ones = vshrq_n_u8::<7>(eq);
            vaddlvq_u8(ones) as u32
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        16 - mismatch_count_u128(ap, bp, 16)
    }
}

/// Exact four-gram hash-vote candidate shifts for wide rows (>4096): returns
/// residues r in 0..w with at least one matching four-byte gram between `a`
/// and circular `b` shifted by `r + b_offset`. No stride grid or approximation
/// is used; callers re-evaluate candidates with the exact mismatch count.
fn four_gram_shift_votes(a: &[u8], b: &[u8], w: usize, b_offset: usize) -> Vec<usize> {
    use std::collections::HashMap;
    if w < 4 || a.len() < 4 || b.len() < w {
        return Vec::new();
    }
    let mut pos_map: HashMap<[u8; 4], Vec<u32>> = HashMap::new();
    for p in 0..w {
        let key = [
            b[p],
            b[(p + 1) % w],
            b[(p + 2) % w],
            b[(p + 3) % w],
        ];
        pos_map.entry(key).or_default().push(p as u32);
    }
    let mut votes = vec![0u32; w];
    let m = a.len();
    let grams = if m >= w && b.len() >= w && b_offset == 0 && a.len() == w {
        w
    } else {
        m.saturating_sub(3)
    };
    for i in 0..grams {
        let ai = i % m;
        let key = [
            a[ai],
            a[(ai + 1) % m],
            a[(ai + 2) % m],
            a[(ai + 3) % m],
        ];
        if let Some(ps) = pos_map.get(&key) {
            let base = (i + b_offset) % w;
            for &p in ps {
                let p = p as usize;
                let r = if p >= base { p - base } else { p + w - base };
                votes[r] += 1;
            }
        }
    }
    let mut out = Vec::new();
    for (r, &v) in votes.iter().enumerate() {
        if v > 0 {
            out.push(r);
        }
    }
    out
}

/// Deterministic shift-candidate ordering: lower cost, then zero/smaller
/// |s|, then smaller q, then signed s.
#[inline]
fn cand_better(
    cost: u32,
    abs_s: i32,
    q: u8,
    s: i32,
    best_cost: u32,
    best_abs: i32,
    best_q: u8,
    best_s: i32,
) -> bool {
    cost < best_cost
        || (cost == best_cost
            && (abs_s < best_abs
                || (abs_s == best_abs
                    && (q < best_q || (q == best_q && s < best_s)))))
}

/// Signed modulo map for a shifted row reference: `(x + s) mod w`.
#[inline]
fn shift_x(x: usize, s: i32, w: usize) -> usize {
    if w == 0 {
        return 0;
    }
    let start = s.rem_euclid(w as i32) as usize;
    let v = x + start;
    if v >= w {
        v - w
    } else {
        v
    }
}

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

    /// Fast interior read of a lifted RGB triplet (`G+R`, `G`, `G+B`) for
    /// 8-bit, three-or-more-channel images with all bounds already checked.
    #[inline(always)]
    fn rgb_raw_fast(&self, x: isize, y: isize) -> [i32; 3] {
        let ch = self.ch;
        let idx = (y as usize * self.w as usize + x as usize) * ch;
        let ptr = self.img.samples.as_ptr();
        // SAFETY: callers guarantee the pixel is in bounds, `ch >= 3`, and
        // 8-bit samples (`shift == 0`).
        let r = unsafe { *ptr.add(idx) } as i32;
        let g = unsafe { *ptr.add(idx + 1) } as i32;
        let b = unsafe { *ptr.add(idx + 2) } as i32;
        [flat_b(g + r), g, flat_b(g + b)]
    }

    /// Fast interior read of the J03 raw sample: lane 1 is stored G, lane 2
    /// is reconstructed raw B (`B-G + G`). Bounds and 8-bit data are assumed.
    #[inline(always)]
    fn j03_raw_fast(&self, x: isize, y: isize, c: usize) -> i32 {
        let ch = self.ch;
        let idx = (y as usize * self.w as usize + x as usize) * ch;
        let ptr = self.img.samples.as_ptr();
        // SAFETY: callers guarantee the pixel is in bounds, `ch >= 3`, and
        // 8-bit samples (`shift == 0`).
        let g = unsafe { *ptr.add(idx + 1) } as i32;
        if c == 1 {
            g
        } else {
            let b = unsafe { *ptr.add(idx + 2) } as i32;
            flat_b(b + g)
        }
    }

    /// Fast interior read of one lifted raw channel pair (`R+G` for c==1,
    /// `B+G` for c==2) with all bounds already checked.
    #[inline(always)]
    fn pair_raw_fast(&self, x: isize, y: isize, c: usize) -> i32 {
        let ch = self.ch;
        let idx = (y as usize * self.w as usize + x as usize) * ch;
        let ptr = self.img.samples.as_ptr();
        // SAFETY: callers guarantee the pixel is in bounds, `ch >= 3`, and
        // 8-bit samples (`shift == 0`).
        let a = unsafe { *ptr.add(idx + if c == 1 { 0 } else { 2 }) } as i32;
        let g = unsafe { *ptr.add(idx + 1) } as i32;
        flat_b(g + a)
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

    /// Full precision sample value, 0 outside the image.
    #[inline]
    fn get_full(&self, x: isize, y: isize, c: usize) -> u32 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return 0;
        }
        let i = ((y as usize * self.w as usize) + x as usize) * self.ch + c;
        self.img.samples[i] as u32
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

/// J03 clamped-absolute loss over `t` in `-32..=32` for 17 offsets. The
/// AArch64 path evaluates four candidate values per NEON vector.
#[inline]
fn j03_loss_table(aa: &[i32; 17]) -> [i32; 65] {
    let mut losses = [0i32; 65];
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let zero = vdupq_n_s32(0);
        let eight = vdupq_n_s32(8);
        let sixteen = vdupq_n_s32(16);
        let mut out = 0usize;
        let mut t0 = -32i32;
        while t0 <= 28 {
            let ts = [t0, t0 + 1, t0 + 2, t0 + 3];
            let tv = vld1q_s32(ts.as_ptr());
            let mut acc = zero;
            for k in 0..17usize {
                let av = vdupq_n_s32(*aa.get_unchecked(k));
                let d = vabdq_s32(tv, av);
                let e = vminq_s32(vmaxq_s32(vsubq_s32(d, eight), zero), sixteen);
                acc = vaddq_s32(acc, e);
            }
            vst1q_s32(losses.as_mut_ptr().add(out), acc);
            out += 4;
            t0 += 4;
        }
        let mut loss = 0i32;
        for &a in aa {
            let d = (32 - a).abs();
            loss += (d - 8).max(0).min(16);
        }
        losses[64] = loss;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for t in -32..=32i32 {
            let mut loss = 0i32;
            for &a in aa {
                let d = (t - a).abs();
                loss += (d - 8).max(0).min(16);
            }
            losses[(t + 32) as usize] = loss;
        }
    }
    losses
}

/// Branchless weighted bit-mass for a flat-profile value table: returns
/// `(mass0, mass1)` of entries whose upper prefix matches `pf` at shift `s`.
#[inline(always)]
fn flat_mass(vals: &[u8], vw: &[u32], n: usize, s: u32, pf: u32) -> (u32, u32) {
    let vp = vals.as_ptr();
    let wp = vw.as_ptr();
    let mut a0 = 0u32;
    let mut a1 = 0u32;
    let mut i = 0usize;
    while i < n {
        // SAFETY: callers pass n <= both fixed array lengths.
        let v = unsafe { *vp.add(i) } as u32;
        let wt = unsafe { *wp.add(i) };
        let hit = (((v >> (s + 1)) == pf) as u32).wrapping_neg();
        let w = wt & hit;
        let m = (v >> s) & 1;
        a0 = a0.wrapping_add(w & m.wrapping_sub(1));
        a1 = a1.wrapping_add(w & m.wrapping_neg());
        i += 1;
    }
    (a0, a1)
}

const FLAT_VARIANT_MASK: u32 = 0x501f;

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

/// V21 per-predictor causal residual CDF map geometry.
const FLAT_RM_PREDS: usize = 5;
const FLAT_TILE_SIZE: usize = 16;
const TILE14_MAXF: usize = 36;
const TILE14_FIT_ROWS: usize = 9;
const TILE14_STRIDE: usize = 32;
const TILE14_SHIFT: i32 = 10;
const TILE14_CLAMP: i32 = 8192;
const TILE14_F0: [u8; 14] = [0, 1, 2, 3, 4, 8, 9, 13, 14, 15, 16, 18, 19, 20];
const TILE14_F1: [u8; 17] = [
    0, 1, 2, 3, 4, 8, 9, 13, 14, 15, 5, 6, 7, 26, 27, 28, 29,
];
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
fn flat_tile14_add_14(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..14 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..14 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_17(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
            aadd!(16, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
            aadd!(152, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..17 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..17 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_18(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        {
            let fi = vdupq_n_s32(*f.add(0));
            aadd!(0, 0, fi);
            aadd!(4, 4, fi);
            aadd!(8, 8, fi);
            aadd!(12, 12, fi);
            aadd!(16, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(1));
            aadd!(36, 1, fi);
            aadd!(40, 5, fi);
            aadd!(44, 9, fi);
            aadd!(48, 13, fi);
            aadd!(52, 17, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(4));
            aadd!(140, 4, fi);
            aadd!(144, 8, fi);
            aadd!(148, 12, fi);
            aadd!(152, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(5));
            aadd!(172, 5, fi);
            aadd!(176, 9, fi);
            aadd!(180, 13, fi);
            aadd!(184, 17, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..18 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..18 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_21(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        }
        {
            let fi = vdupq_n_s32(*f.add(2));
            aadd!(72, 2, fi);
            aadd!(76, 6, fi);
            aadd!(80, 10, fi);
            aadd!(84, 14, fi);
            aadd!(88, 18, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
            aadd!(124, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(6));
            aadd!(204, 6, fi);
            aadd!(208, 10, fi);
            aadd!(212, 14, fi);
            aadd!(216, 18, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(10));
            aadd!(320, 10, fi);
            aadd!(324, 14, fi);
            aadd!(328, 18, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(14));
            aadd!(420, 14, fi);
            aadd!(424, 18, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
            aadd!(468, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(18));
            aadd!(504, 18, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..21 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..21 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_22(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        }
        {
            let fi = vdupq_n_s32(*f.add(3));
            aadd!(108, 3, fi);
            aadd!(112, 7, fi);
            aadd!(116, 11, fi);
            aadd!(120, 15, fi);
            aadd!(124, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..22 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..22 {
                row_a[off + j - i] += fi * *f.add(j);
            }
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
fn flat_tile14_add_25(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..25 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..25 {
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
fn flat_tile14_add_28(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
            aadd!(96, 26, fi);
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
            aadd!(224, 26, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(7));
            aadd!(236, 7, fi);
            aadd!(240, 11, fi);
            aadd!(244, 15, fi);
            aadd!(248, 19, fi);
            aadd!(252, 23, fi);
            aadd!(256, 27, fi);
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
            aadd!(336, 26, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(11));
            aadd!(348, 11, fi);
            aadd!(352, 15, fi);
            aadd!(356, 19, fi);
            aadd!(360, 23, fi);
            aadd!(364, 27, fi);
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
            aadd!(432, 26, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(15));
            aadd!(444, 15, fi);
            aadd!(448, 19, fi);
            aadd!(452, 23, fi);
            aadd!(456, 27, fi);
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
            aadd!(512, 26, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(19));
            aadd!(524, 19, fi);
            aadd!(528, 23, fi);
            aadd!(532, 27, fi);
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
            aadd!(576, 26, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(23));
            aadd!(588, 23, fi);
            aadd!(592, 27, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(24));
            aadd!(600, 24, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(25));
            aadd!(612, 25, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(26));
            aadd!(624, 26, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(27));
            aadd!(636, 27, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..28 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..28 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_31(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        }
        {
            let fi = vdupq_n_s32(*f.add(8));
            aadd!(264, 8, fi);
            aadd!(268, 12, fi);
            aadd!(272, 16, fi);
            aadd!(276, 20, fi);
            aadd!(280, 24, fi);
            aadd!(284, 28, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
            aadd!(304, 21, fi);
            aadd!(308, 25, fi);
            aadd!(312, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(12));
            aadd!(372, 12, fi);
            aadd!(376, 16, fi);
            aadd!(380, 20, fi);
            aadd!(384, 24, fi);
            aadd!(388, 28, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
            aadd!(404, 21, fi);
            aadd!(408, 25, fi);
            aadd!(412, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(16));
            aadd!(464, 16, fi);
            aadd!(468, 20, fi);
            aadd!(472, 24, fi);
            aadd!(476, 28, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
            aadd!(488, 21, fi);
            aadd!(492, 25, fi);
            aadd!(496, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(20));
            aadd!(540, 20, fi);
            aadd!(544, 24, fi);
            aadd!(548, 28, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
            aadd!(560, 25, fi);
            aadd!(564, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(24));
            aadd!(600, 24, fi);
            aadd!(604, 28, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(25));
            aadd!(612, 25, fi);
            aadd!(616, 29, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(26));
            aadd!(624, 26, fi);
            aadd!(628, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(27));
            aadd!(636, 27, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(28));
            aadd!(644, 28, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(29));
            aadd!(652, 29, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(30));
            aadd!(660, 30, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..31 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..31 {
                row_a[off + j - i] += fi * *f.add(j);
            }
        }
    }
}
#[inline(always)]
fn flat_tile14_add_32(row_a: &mut [i32; TILE14_GA_LEN], row_b: &mut [i32; TILE14_B_LEN], f: *const i32, t: i32) {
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
        }
        {
            let fi = vdupq_n_s32(*f.add(9));
            aadd!(292, 9, fi);
            aadd!(296, 13, fi);
            aadd!(300, 17, fi);
            aadd!(304, 21, fi);
            aadd!(308, 25, fi);
            aadd!(312, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(13));
            aadd!(396, 13, fi);
            aadd!(400, 17, fi);
            aadd!(404, 21, fi);
            aadd!(408, 25, fi);
            aadd!(412, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(17));
            aadd!(484, 17, fi);
            aadd!(488, 21, fi);
            aadd!(492, 25, fi);
            aadd!(496, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(21));
            aadd!(556, 21, fi);
            aadd!(560, 25, fi);
            aadd!(564, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(25));
            aadd!(612, 25, fi);
            aadd!(616, 29, fi);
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
        }
        {
            let fi = vdupq_n_s32(*f.add(29));
            aadd!(652, 29, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(30));
            aadd!(660, 30, fi);
        }
        {
            let fi = vdupq_n_s32(*f.add(31));
            aadd!(668, 31, fi);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    unsafe {
        for i in 0..32 {
            let fi = *f.add(i);
            row_b[i] += fi * t;
            let off = TILE14_GA_OFF[i];
            for j in i..32 {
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
/// Roll one slot's completed row into the 9-row ring/sliding totals, then
/// solve its packed Cholesky system with the newest row weighted twice.
#[inline(always)]
fn tile14_roll_solve<const NF: usize>(
    row_a: &mut [i32; TILE14_GA_LEN],
    row_b: &mut [i32; TILE14_B_LEN],
    tot_a: &mut [i32; TILE14_GA_LEN],
    tot_b: &mut [i32; TILE14_B_LEN],
    ring_a: &mut [i32],
    ring_b: &mut [i32],
    w_out: &mut [i32],
    have_old: bool,
    shift: i32,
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
    let mut aug = [0f64; TILE14_GA_LEN];
    let mut chol = [0f64; TILE14_CHOL_LEN];
    let mut rhs = [0f64; TILE14_MAXF];
    let mut y = [0f64; TILE14_MAXF];
    let mut wv = [0f64; TILE14_MAXF];
    unsafe {
        let augp = aug.as_mut_ptr();
        let rhsp = rhs.as_mut_ptr();
        for i in 0..NF {
            let off = *TILE14_GA_OFF.get_unchecked(i);
            let mut j = i;
            while j < NF {
                let idx = off + (j - i);
                *augp.add(idx) = (*tot_a.get_unchecked(idx))
                    .wrapping_add(*ring_a.get_unchecked(idx)) as f64;
                j += 1;
            }
            *augp.add(off) += 0.5;
            *rhsp.add(i) = (*tot_b.get_unchecked(i))
                .wrapping_add(*ring_b.get_unchecked(i)) as f64;
        }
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

const FLAT_TILE_GA_LEN: usize = 40;
const FLAT_TILE_GA_OFF: [usize; 8] = [0, 8, 15, 21, 26, 30, 33, 35];
const FLAT_TILE_GA_MAP: [[u8; 8]; 8] = [
    [0, 1, 2, 3, 4, 5, 6, 7],
    [1, 8, 9, 10, 11, 12, 13, 14],
    [2, 9, 15, 16, 17, 18, 19, 20],
    [3, 10, 16, 21, 22, 23, 24, 25],
    [4, 11, 17, 22, 26, 27, 28, 29],
    [5, 12, 18, 23, 27, 30, 31, 32],
    [6, 13, 19, 24, 28, 31, 33, 34],
    [7, 14, 20, 25, 29, 32, 34, 35],
];

/// Accumulate one decoded byte's outer product into a packed upper-triangular
/// 8x8 Gram matrix and RHS vector. Features 5..8 are identically zero for
/// planar streams and channel 0, so only the 5x5 leading block is updated.
#[inline(always)]
fn flat_tile_gram_add<const CW: i32>(
    ga: &mut [i32; FLAT_TILE_GA_LEN],
    gb: &mut [i32; 8],
    f: &[i32; 12],
    t: i32,
    nfeat: usize,
) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let fp = f.as_ptr();
        let tv = vdupq_n_s32(t);
        let vcw = vdupq_n_s32(CW);
        let gbp = gb.as_mut_ptr();
        let fv0 = vld1q_s32(fp);
        let p0 = vmulq_s32(fv0, tv);
        let p0 = if CW == 1 { p0 } else { vmulq_s32(p0, vcw) };
        vst1q_s32(gbp, vaddq_s32(vld1q_s32(gbp), p0));
        if nfeat == 8 {
            let fv1 = vld1q_s32(fp.add(4));
            let p1 = vmulq_s32(fv1, tv);
            let p1 = if CW == 1 { p1 } else { vmulq_s32(p1, vcw) };
            vst1q_s32(gbp.add(4), vaddq_s32(vld1q_s32(gbp.add(4)), p1));
        } else {
            *gbp.add(4) += *fp.add(4) * t * CW;
        }
        let gp = ga.as_mut_ptr();
        macro_rules! add_chunk {
            ($dst:expr, $jstart:expr, $fi:expr) => {{
                let fav = vld1q_s32(fp.add($jstart));
                let fi = vdupq_n_s32(*fp.add($fi));
                let prod = vmulq_s32(fav, fi);
                let prod = if CW == 1 { prod } else { vmulq_s32(prod, vcw) };
                let cur = vld1q_s32(gp.add($dst));
                vst1q_s32(gp.add($dst), vaddq_s32(cur, prod));
            }};
        }
        if nfeat == 8 {
            add_chunk!(0, 0, 0);
            add_chunk!(4, 4, 0);
            add_chunk!(8, 1, 1);
            add_chunk!(12, 5, 1);
            add_chunk!(15, 2, 2);
            add_chunk!(19, 6, 2);
            add_chunk!(21, 3, 3);
            add_chunk!(25, 7, 3);
            add_chunk!(26, 4, 4);
            add_chunk!(30, 5, 5);
            add_chunk!(33, 6, 6);
            add_chunk!(35, 7, 7);
        } else {
            add_chunk!(0, 0, 0);
            *gp.add(4) += *fp.add(0) * *fp.add(4) * CW;
            add_chunk!(8, 1, 1);
            add_chunk!(15, 2, 2);
            add_chunk!(21, 3, 3);
            add_chunk!(26, 4, 4);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for i in 0..nfeat {
            let fi = f[i];
            gb[i] += fi * t * CW;
            for j in i..nfeat {
                ga[FLAT_TILE_GA_OFF[i] + j - i] += fi * f[j] * CW;
            }
        }
    }
}

/// Apply the exact rounded 3/4 forgetting decay used by mode 13.
#[inline(always)]
fn flat_tile_decay_i32<const N: usize>(data: &mut [i32; N], count: usize) {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let ptr = data.as_mut_ptr();
        let vhalf = vdupq_n_s32(2);
        let mut i = 0usize;
        while i + 4 <= count {
            let x = vld1q_s32(ptr.add(i));
            let sign = vshrq_n_s32::<31>(x);
            let ax = vsubq_s32(veorq_s32(x, sign), sign);
            let d = vshrq_n_s32::<2>(vaddq_s32(ax, vhalf));
            let ds = vsubq_s32(veorq_s32(d, sign), sign);
            vst1q_s32(ptr.add(i), vsubq_s32(x, ds));
            i += 4;
        }
        while i < count {
            let x = *ptr.add(i) as i64;
            let d = if x >= 0 { (x + 2) >> 2 } else { -((-x + 2) >> 2) };
            *ptr.add(i) = (x - d) as i32;
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for v in data[..count].iter_mut() {
            let x = *v as i64;
            let d = if x >= 0 { (x + 2) >> 2 } else { -((-x + 2) >> 2) };
            *v = (x - d) as i32;
        }
    }
}
const FLAT_RM_HIST: usize = 64;
const FLAT_RM_HIST_V10: usize = 256;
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

#[inline(always)]
fn flat_r(v: i32, d: i32) -> i32 {
    if v < 0 {
        -(((-v) + d / 2) / d)
    } else {
        (v + d / 2) / d
    }
}

#[inline]
fn flat_m(a: i32, b: i32, k: i32) -> i32 {
    (a + b - k).clamp(a.min(b), a.max(b))
}

#[inline]
fn flat_mid3(a: i32, b: i32, c: i32) -> i32 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    if c < lo {
        lo
    } else if c > hi {
        hi
    } else {
        c
    }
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

#[derive(Clone, Copy, Default)]
struct FlatCtxEntry {
    tag: u64,
    byte: u8,
    conf: u8,
    valid: bool,
}

#[derive(Clone, Copy, Default)]
struct FlatK08Entry {
    tag: u64,
    counts: [u16; 6],
}

const fn build_pred_update_row(limit: u32) -> [u32; 256] {
    build_pred_update_row_cap(limit, 7)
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

static PRED_CONF_UPDATE_ROW: [u32; 256] = build_pred_update_row(PRED_CONF_LIMIT);
static PRED_RESCUE_UPDATE_ROW: [u32; 256] = build_pred_update_row(31);
static PRED_CONF_UPDATE_ROW_V21: [u32; 256] = build_pred_update_row_cap(255, 9);
static PRED_RESCUE_UPDATE_ROW_V21: [u32; 256] = build_pred_update_row_cap(127, 8);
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

    #[inline]
    fn mask(&self) -> usize {
        N - 1
    }

    #[inline]
    fn p(&self, idx: usize) -> i32 {
        self.p_premasked(idx & (N - 1))
    }

    #[inline(always)]
    fn p_premasked(&self, idx: usize) -> i32 {
        debug_assert!(idx < N);
        // SAFETY: callers mask or bound `idx`.
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p16 = (s & 0xffff) as i32;
        let p = (p16 + 8) >> 4;
        if (p.wrapping_sub(1) as u32) < 4095 {
            p
        } else if p == 0 {
            1
        } else {
            4095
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

    #[inline(always)]
    fn update_premasked_target(&mut self, idx: usize, target: i32) {
        let row: &'static [u32; 256] = if LIMIT == PRED_CONF_LIMIT {
            &PRED_CONF_UPDATE_ROW
        } else {
            &PRED_RESCUE_UPDATE_ROW
        };
        self.update_premasked_target_row(idx, target, row);
    }

    #[inline(always)]
    fn update_premasked_target_row(
        &mut self,
        idx: usize,
        target: i32,
        update_row: &[u32; 256],
    ) {
        debug_assert!(idx < N);
        // SAFETY: callers mask or bound `idx`.
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p = (s & 0xffff) as i32;
        let n = s >> 16;
        debug_assert!(n < 256);
        let word = unsafe { *update_row.get_unchecked(n as usize) };
        let shift = (word & 0xff) as i32;
        let d = (target - p) >> shift;
        let carry = word & 0x0001_0000;
        unsafe {
            *self.slots.get_unchecked_mut(idx) =
                s.wrapping_add(d as u32).wrapping_add(carry);
        }
    }

    #[inline(always)]
    fn update_premasked(&mut self, idx: usize, bit: u32) {
        let target = (bit as i32) * 65535;
        self.update_premasked_target(idx, target);
    }
}

#[repr(align(64))]
struct PredExpert {
    pred: u8,
    /// Confidence-table low index. Normally equals `pred`; slot 26 pools
    /// by channel and high nibble via `set_pooled` (R10). V5 adds a second
    /// 2048-slot bank in bit 11 for context-conditioned confidence keys.
    conf_lo: u16,
    /// R44: cached `pred * 9 * 0x9E37_79B1` term of the rescue hash.
    pred_mul9: u32,
    valid: bool,
    conf: ExpertTable<4096, PRED_CONF_LIMIT>,
    idx: usize,
    pbit: u8,
    /// 0 = no active update, 1 = confidence table, 2 = rescue table.
    mode: u8,
    /// Sparse table used after the known prefix stops matching the proposal.
    rescue: ExpertTable<4096, 31>,
    rescue_idx: usize,
    /// R47: live-path update descriptor (index in bits 0..11, confidence bit
    /// 12, inverted bit 13, skip bit 14).
    desc: u16,
}

impl PredExpert {
    fn new() -> Self {
        Self {
            pred: 0,
            conf_lo: 0,
            pred_mul9: 0,
            valid: false,
            conf: ExpertTable::new(),
            idx: 0,
            pbit: 0,
            mode: 0,
            rescue: ExpertTable::new(),
            rescue_idx: 0,
            desc: DESC_SKIP,
        }
    }

    #[inline]
    fn reset(&mut self) {
        self.valid = false;
        self.mode = 0;
        self.desc = DESC_SKIP;
    }

    #[inline]
    fn set(&mut self, pred: u32) {
        debug_assert!(pred <= 255);
        self.pred = pred as u8;
        self.conf_lo = pred as u16;
        self.pred_mul9 = pred.wrapping_mul(9).wrapping_mul(0x9E37_79B1);
        self.valid = true;
        self.mode = 0;
        self.desc = DESC_SKIP;
    }

    /// Proposal for a relative-rescue expert: the hashed rescue path (and its
    /// pred_mul9 key) is never used for these slots, so avoid the multiply.
    #[inline]
    fn set_rel(&mut self, pred: u32) {
        debug_assert!(pred <= 255);
        self.pred = pred as u8;
        self.conf_lo = pred as u16;
        self.valid = true;
        self.mode = 0;
        self.desc = DESC_SKIP;
    }

    /// R10: install a slot-26 proposal whose confidence table pools by
    /// channel and the high nibble of the predicted byte.
    #[inline]
    fn set_pooled(&mut self, pred: u32, c: u32) {
        debug_assert!(pred <= 255);
        self.pred = pred as u8;
        self.conf_lo = (16 * c + (pred >> 4)) as u16;
        self.pred_mul9 = pred.wrapping_mul(9).wrapping_mul(0x9E37_79B1);
        self.valid = true;
        self.mode = 0;
        self.desc = DESC_SKIP;
    }

    #[inline(always)]
    fn prefetch_conf(&self, idx: usize) {
        debug_assert!(idx < 4096);
        let ptr = unsafe { self.conf.slots.as_ptr().add(idx) } as *const u32;
        crate::tables::prefetch_l1_ptr(ptr);
    }


    #[inline(always)]
    fn predict(&mut self, bitpos: u32, prefix: u32, rescue: bool) -> Option<i32> {
        self.mode = 0;
        self.desc = DESC_SKIP;
        if !self.valid {
            return None;
        }
        let expected = (1u32 << bitpos) | ((self.pred as u32) >> (8 - bitpos));
        if prefix != expected {
            if !rescue {
                return None;
            }
            // The prefix no longer follows the proposal. Recover the bit from
            // a sparse table keyed by the proposal and the actual prefix.
            let idx = mix2((self.pred as u32) * 9 + bitpos, prefix.wrapping_mul(257)) as usize
                & self.rescue.mask();
            self.rescue_idx = idx;
            self.mode = 2;
            self.desc = idx as u16;
            return Some(self.rescue.p_premasked(idx));
        }
        let pbit = ((self.pred as u32) >> (7 - bitpos)) & 1;
        let idx = (bitpos as usize * 256) + self.pred as usize;
        let pc = self.conf.p_premasked(idx);
        self.idx = idx;
        self.pbit = pbit as u8;
        self.mode = 1;
        self.desc = DESC_CONF | idx as u16 | (((pbit == 0) as u16) << 13);
        Some(if pbit == 1 { pc } else { 4096 - pc })
    }

    /// Fast path for a live expert in a version with rescue enabled: the
    /// expert is known valid, so no `Option` or validity check is needed.
    #[inline(always)]
    fn predict_rescue(&mut self, bitpos: u32, prefix: u32) -> i32 {
        let rescue_b = prefix.wrapping_mul(257).wrapping_mul(0x85EB_CA77);
        let prefix_low = prefix ^ (1u32 << bitpos);
        self.predict_rescue_hashed(
            bitpos,
            prefix_low,
            8 - bitpos,
            rescue_b,
            bitpos.wrapping_mul(0x9E37_79B1),
        )
    }

    #[inline(always)]
    fn predict_rescue_hashed(
        &mut self,
        bitpos: u32,
        prefix_low: u32,
        shift: u32,
        rescue_b: u32,
        bit_mul: u32,
    ) -> i32 {
        if (self.pred as u32) >> shift != prefix_low {
            let mut h = self.pred_mul9.wrapping_add(bit_mul) ^ rescue_b;
            h ^= h >> 15;
            h = h.wrapping_mul(0x2545_F491);
            let idx = (h ^ (h >> 13)) as usize & self.rescue.mask();
            self.desc = idx as u16;
            return self.rescue.p_premasked(idx);
        }
        let pbit = ((self.pred as u32) >> (shift - 1)) & 1;
        let idx = (bitpos as usize * 256) + self.conf_lo as usize;
        let pc = self.conf.p_premasked(idx);
        self.desc = DESC_CONF | idx as u16 | (((pbit == 0) as u16) << 13);
        if pbit == 1 {
            pc
        } else {
            4096 - pc
        }
    }

    /// Flat-top5 padded-stretch variant of `predict_rescue_hashed`: returns
    /// the stretched probability directly from raw 0..=4096 counter values so
    /// the caller avoids a clamp branch and a dependent stretch lookup.
    #[inline(always)]
    fn predict_rescue_hashed_stretch(
        &mut self,
        bitpos: u32,
        prefix_low: u32,
        shift: u32,
        rescue_b: u32,
        bit_mul: u32,
        stretch: &[i16; 4097],
    ) -> i32 {
        let above = (self.pred as u32) >> (shift - 1);
        if above >> 1 != prefix_low {
            let mut h = self.pred_mul9.wrapping_add(bit_mul) ^ rescue_b;
            h ^= h >> 15;
            h = h.wrapping_mul(0x2545_F491);
            let idx = (h ^ (h >> 13)) as usize & self.rescue.mask();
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

    /// Flat-top5 padded-stretch variant of `predict_rescue_rel_base`.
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

    /// Relative split-distance rescue keyed by (channel, bitpos, activity,
    /// distance bucket) instead of the absolute prefix+prediction.
    #[inline(always)]
    #[allow(dead_code)]
    fn predict_rescue_rel(
        &mut self,
        bitpos: u32,
        prefix_low: u32,
        shift: u32,
        ch: usize,
        act: usize,
        chroma: bool,
        mid: i32,
        half: i32,
    ) -> i32 {
        let base = (ch * 32 + act) << 5;
        self.predict_rescue_rel_base(
            bitpos, prefix_low, shift, base, chroma, mid, half,
        )
    }

    #[inline(always)]
    fn predict_rescue_rel_base(
        &mut self,
        bitpos: u32,
        prefix_low: u32,
        shift: u32,
        base: usize,
        chroma: bool,
        mid: i32,
        _half: i32,
    ) -> i32 {
        if (self.pred as u32) >> shift != prefix_low {
            let d = if chroma {
                -flat_s(self.pred as i32 - mid)
            } else {
                mid - self.pred as i32
            };
            let mag = FLAT_RES_MAG[d.unsigned_abs() as usize] as usize;
            let bin = mag | (((d < 0) as usize) << 4);
            let idx = base | ((bitpos as usize) << 7) | bin;
            self.desc = idx as u16;
            return self.rescue.p_premasked(idx);
        }
        let pbit = ((self.pred as u32) >> (shift - 1)) & 1;
        let idx = (bitpos as usize * 256) + self.conf_lo as usize;
        let pc = self.conf.p_premasked(idx);
        self.desc = DESC_CONF | idx as u16 | (((pbit == 0) as u16) << 13);
        if pbit == 1 {
            pc
        } else {
            4096 - pc
        }
    }

    #[inline(always)]
    fn update(&mut self, bit: u32) {
        match self.mode {
            1 => self
                .conf
                .update_premasked(self.idx, (bit == self.pbit as u32) as u32),
            2 => self.rescue.update_premasked(self.rescue_idx, bit),
            _ => {}
        }
    }

    /// R47: update using the packed live-path descriptor.
    #[inline(always)]
    fn update_desc(&mut self, bit: u32, target: i32) {
        let d = self.desc;
        if d & DESC_SKIP != 0 {
            return;
        }
        let idx = (d & 0x0fff) as usize;
        if d & DESC_CONF != 0 {
            let t = if d & DESC_INVERT != 0 {
                65535 - target
            } else {
                target
            };
            self.conf.update_premasked_target(idx, t);
        } else {
            self.rescue.update_premasked_target(idx, target);
        }
    }

    /// Update a guaranteed-live descriptor (no DESC_SKIP encoding).
    #[inline(always)]
    fn update_live_desc(&mut self, _bit: u32, target: i32) {
        debug_assert!(self.desc & DESC_SKIP == 0);
        let d = self.desc;
        let idx = (d & 0x0fff) as usize;
        if d & DESC_CONF != 0 {
            let t = if d & DESC_INVERT != 0 {
                65535 - target
            } else {
                target
            };
            self.conf.update_premasked_target(idx, t);
        } else {
            self.rescue.update_premasked_target(idx, target);
        }
    }

    #[inline(always)]
    fn update_desc_rows(
        &mut self,
        target: i32,
        conf_row: &[u32; 256],
        rescue_row: &[u32; 256],
    ) {
        let d = self.desc;
        if d & DESC_SKIP != 0 {
            return;
        }
        let idx = (d & 0x0fff) as usize;
        if d & DESC_CONF != 0 {
            let t = if d & DESC_INVERT != 0 {
                65535 - target
            } else {
                target
            };
            self.conf.update_premasked_target_row(idx, t, conf_row);
        } else {
            self.rescue.update_premasked_target_row(idx, target, rescue_row);
        }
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

/// Causal 16-byte expert certification window (v14). Scores whether an expert
/// proposal matched the last 16 decoded samples of a channel against the MED
/// predictor on the same samples. Arms only with a strong margin and disarms
/// below six matches; only decoded pixels enter the window.
#[derive(Clone, Copy, Default)]
struct Cert16 {
    cand: u16,
    med: u16,
    armed: bool,
}

impl Cert16 {
    #[inline]
    fn observe(&mut self, cand_match: bool, med_match: bool) {
        self.cand = (self.cand << 1) | cand_match as u16;
        self.med = (self.med << 1) | med_match as u16;
        let cm = self.cand.count_ones();
        let mm = self.med.count_ones();
        if cm < 6 {
            self.armed = false;
        } else if !self.armed {
            self.armed = cm >= 12 && mm + 2 <= cm;
        }
    }
}

/// Thresholded 16-byte certificate for the v15 source proposals: arms after
/// 16 eligible trials with at least 14 candidate hits and 4 more hits than
/// MED, and disarms as soon as either condition fails.
#[derive(Clone, Copy, Default)]
struct SourceCert {
    cand: u16,
    med: u16,
    n: u8,
    armed: bool,
}

impl SourceCert {
    #[inline]
    fn observe(&mut self, cand_ok: bool, med_ok: bool) {
        self.cand = (self.cand << 1) | cand_ok as u16;
        self.med = (self.med << 1) | med_ok as u16;
        if self.n < 16 {
            self.n += 1;
        }
        if self.n == 16 {
            let cm = self.cand.count_ones();
            let mm = self.med.count_ones();
            if self.armed {
                if cm < 14 || cm < mm + 4 {
                    self.armed = false;
                }
            } else if cm >= 14 && cm >= mm + 4 {
                self.armed = true;
            }
        }
    }
}

/// R13 16-offer window for raw partner reconstruction in slot 26.
#[derive(Clone, Copy, Default)]
struct SourceCert13 {
    cand: u16,
    med: u16,
    n: u8,
    armed: bool,
}

impl SourceCert13 {
    #[inline]
    fn observe(&mut self, cand_ok: bool, med_ok: bool) {
        self.cand = (self.cand << 1) | cand_ok as u16;
        self.med = (self.med << 1) | med_ok as u16;
        if self.n < 16 {
            self.n += 1;
        }
        if self.n == 16 {
            let cm = self.cand.count_ones();
            let mm = self.med.count_ones();
            if self.armed {
                if cm < 13 || cm < mm + 4 {
                    self.armed = false;
                }
            } else if cm >= 13 && cm >= mm + 4 {
                self.armed = true;
            }
        }
    }
}

/// Causal modular reference state for one channel of the current row.
///
/// The last eight decoded deltas `(byte - reference) & 255` are kept with a
/// 256-bin histogram, so the latest delta and the most frequent delta (ties
/// newest) are both available without storing any map. Reset at the start of
/// every row/channel: row bases differ by a uniform offset, not by history.
#[derive(Clone)]
pub struct ReferenceDc {
    hist: [u16; 256],
    /// Per-bin generation tags for the v13 generation reset. Legacy v8..v12
    /// keeps clearing `hist` directly on reset.
    gen_hist: [u16; 256],
    gen: u16,
    gen_mode: bool,
    ring: [u8; 8],
    pos: usize,
    filled: usize,
    dirty: bool,
    latest: u8,
    mode: u8,
    mode_count: u16,
}

impl ReferenceDc {
    fn new() -> Self {
        Self {
            hist: [0; 256],
            gen_hist: [0; 256],
            gen: 1,
            gen_mode: false,
            ring: [0; 8],
            pos: 0,
            filled: 0,
            dirty: false,
            latest: 0,
            mode: 0,
            mode_count: 0,
        }
    }

    #[inline]
    fn reset(&mut self) {
        if self.gen_mode {
            self.gen = self.gen.wrapping_add(1);
            if self.gen == 0 {
                self.gen_hist = [0; 256];
                self.gen = 1;
            }
            self.pos = 0;
            self.filled = 0;
            self.dirty = false;
        } else if self.filled != 0 {
            self.hist = [0; 256];
            self.ring = [0; 8];
            self.pos = 0;
            self.filled = 0;
            self.dirty = false;
        }
        self.latest = 0;
        self.mode = 0;
        self.mode_count = 0;
    }

    #[inline]
    fn bin(&self, v: u8) -> u16 {
        let i = v as usize;
        if self.gen_mode && self.gen_hist[i] != self.gen {
            0
        } else {
            self.hist[i]
        }
    }

    /// Record one observed modular delta.
    #[inline]
    fn push(&mut self, delta: u8) {
        if self.filled == 8 {
            let old = self.ring[self.pos];
            let i = old as usize;
            if self.gen_mode {
                if self.gen_hist[i] == self.gen {
                    self.hist[i] -= 1;
                }
            } else {
                self.hist[i] -= 1;
            }
            if old == self.mode && old != delta {
                self.dirty = true;
            }
        } else {
            self.filled += 1;
        }
        self.ring[self.pos] = delta;
        self.pos = (self.pos + 1) & 7;
        let i = delta as usize;
        if self.gen_mode {
            if self.gen_hist[i] != self.gen {
                self.gen_hist[i] = self.gen;
                self.hist[i] = 1;
            } else if self.hist[i] < u16::MAX {
                self.hist[i] += 1;
            }
        } else if self.hist[i] < u16::MAX {
            self.hist[i] += 1;
        }
        self.latest = delta;
        if self.dirty {
            self.rebuild();
        } else {
            let n = self.bin(delta);
            if n >= self.mode_count {
                self.mode = delta;
                self.mode_count = n;
            }
        }
    }

    #[cold]
    fn rebuild(&mut self) {
        // Only values present in the current ring can have a nonzero count.
        // Visiting those (at most eight) entries is equivalent to scanning all
        // 256 bins: maximum count, smallest value on ties, then latest wins.
        let mut best = 0u8;
        let mut best_n = 0u16;
        for a in 0..self.filled {
            let v = self.ring[a];
            let n = self.bin(v);
            if n > best_n || (n == best_n && v < best) {
                best_n = n;
                best = v;
            }
        }
        // Ties go to the newest delta.
        if self.bin(self.latest) == best_n {
            best = self.latest;
        }
        self.mode = best;
        self.mode_count = best_n;
        self.dirty = false;
    }
}

#[derive(Clone, Copy, Default)]
struct RowDirEntry {
    tag: u32,
    row: u32,
}

/// One ranked lag candidate with its normalized score numerator `3*fast+slow`
/// and deterministic sample count `n`. A zero `lag` marks an empty slot.
#[derive(Clone, Copy, Debug, Default)]
struct LagScore {
    lag: u8,
    num: u64,
    n: u64,
}

impl LagScore {
    #[inline]
    fn better(a: &LagScore, b: &LagScore) -> bool {
        let l = a.num as u128 * b.n as u128;
        let r = b.num as u128 * a.n as u128;
        l < r || (l == r && a.lag < b.lag)
    }
}

/// Sliding 16-byte causal certificate shared by the v14 certified experts.
/// `cand_mask`/`med_mask` hold the latest decoded byte outcomes per channel;
/// once 16 samples exist an expert arms at >=12 matches with at least two
/// fewer mismatches than MED and disarms below 6 matches.
#[derive(Clone, Copy, Default)]
struct Cert16V {
    cand_mask: u16,
    med_mask: u16,
    n: u8,
    armed: bool,
}

impl Cert16V {
    #[inline]
    fn push(&mut self, cand_ok: bool, med_ok: bool) {
        self.cand_mask = (self.cand_mask << 1) | cand_ok as u16;
        self.med_mask = (self.med_mask << 1) | med_ok as u16;
        if self.n < 16 {
            self.n += 1;
        }
        if self.n == 16 {
            let cm = self.cand_mask.count_ones();
            let mm = self.med_mask.count_ones();
            if self.armed {
                if cm < 6 {
                    self.armed = false;
                }
            } else if cm >= 12 && cm >= mm + 2 {
                self.armed = true;
            }
        }
    }
}

/// Sliding 16-offer certificate with explicit batch-4 thresholds: arm or stay
/// armed only with >=10 candidate hits and at least four more hits than MED.
#[derive(Clone, Copy, Default)]
struct Cert16Offers {
    cand_mask: u16,
    med_mask: u16,
    n: u8,
    armed: bool,
}

impl Cert16Offers {
    #[inline]
    fn observe(&mut self, cand_ok: bool, med_ok: bool) {
        self.cand_mask = (self.cand_mask << 1) | cand_ok as u16;
        self.med_mask = (self.med_mask << 1) | med_ok as u16;
        if self.n < 16 {
            self.n += 1;
        }
        if self.n == 16 {
            let cm = self.cand_mask.count_ones();
            let mm = self.med_mask.count_ones();
            self.armed = cm >= 10 && cm >= mm + 4;
        }
    }
}

/// R32 quantized tile-error histogram per raw lane and strip-position class.
#[derive(Clone, Copy, Default)]
struct R32Counts {
    c: [u16; 6],
    n: u16,
    med_mask: u32,
}

impl R32Counts {
    #[inline]
    fn observe(&mut self, cat: usize, med_ok: bool) {
        self.c[cat] = self.c[cat].saturating_add(1);
        self.n = self.n.saturating_add(1);
        self.med_mask = (self.med_mask << 1) | med_ok as u32;
        if self.n >= 128 {
            let mut total = 0u16;
            for v in self.c.iter_mut() {
                *v >>= 1;
                total = total.saturating_add(*v);
            }
            self.n = total;
        }
    }
}

/// Direct-mapped triple history used by the R35 local column-lag probe.
#[derive(Clone, Copy, Default)]
struct V33Entry {
    tag: u32,
    epoch: u32,
    x: u32,
    ch: u8,
}

/// R11 persistent column partner distance and 4-bit support per (x,c).
#[derive(Clone, Copy, Default)]
struct PartnerState {
    dist: u8,
    support: u8,
    residue_mask: u16,
}

/// v17 R11 two-way vertical-residue recurrence entry: 72-bit packed key,
/// column tag and the row that last carried this key.
#[derive(Clone, Copy, Default)]
struct R11Entry {
    key: u128,
    x: u32,
    row: u32,
}

#[inline]
fn r11_bucket(key: u128, x: u32) -> usize {
    let lo = key as u32 ^ ((key >> 32) as u32);
    let hi = (key >> 64) as u32 ^ x.wrapping_mul(0x9e37_79b1);
    (mix2(lo, hi) & 32767) as usize
}

/// v18 R11 two-way tagged bucket for the row-zero circular eight-step phase
/// index. Offsets are u16::MAX when empty; `ambig` preserves duplicate keys
/// and overwritten collisions so they are never silently accepted.
#[derive(Clone, Copy)]
struct R11V18Bucket {
    tag0: u32,
    off0: u16,
    tag1: u32,
    off1: u16,
    ambig: bool,
}

impl Default for R11V18Bucket {
    fn default() -> Self {
        Self {
            tag0: 0,
            off0: u16::MAX,
            tag1: 0,
            off1: u16::MAX,
            ambig: false,
        }
    }
}

/// v18 R20 per-half four-step phase key bucket holding up to four offsets.
#[derive(Clone, Copy)]
struct R20VHalf {
    offs: [u16; 4],
    n: u8,
}

impl Default for R20VHalf {
    fn default() -> Self {
        Self {
            offs: [0; 4],
            n: 0,
        }
    }
}

/// v18 R18 four-nonzero-step cursor table entry.
#[derive(Clone, Copy, Default)]
struct R18VEntry {
    tag: u64,
    cursor: u16,
    valid: bool,
}

#[inline]
fn r18v_hash4(steps: &[[u8; 3]; 4]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64;
    for st in steps {
        for &b in st {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01B3);
        }
    }
    h ^ (h >> 29)
}

/// v18 R19 per-raw-lane three-H successor entry (support 0..7).
#[derive(Clone, Copy, Default)]
struct R19VEntry {
    tag: u32,
    next: u8,
    support: u8,
}

/// R31 direct-mapped completed 16-wide segment dictionary entry: full tag
/// (three internal H plus channel) and absolute start pixel index.
#[derive(Clone, Copy, Default)]
struct SegEntry {
    tag: u32,
    src: u32,
}

/// R35 tagged prior-row-tag -> successor-tag transition with saturating count.
#[derive(Clone, Copy, Default)]
struct TransEntry {
    key: u32,
    succ_tag: u32,
    succ_ptr: u32,
    support: u8,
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

/// R28 per-column last-64 raw vertical-step history, top-four leaders and
/// coverage for one lane.
#[derive(Clone, Copy)]
struct R28Col {
    ring: [u8; 64],
    pos: u8,
    samples: u32,
    leaders: [u8; 4],
    counts: [u8; 4],
    cover: u8,
}

impl Default for R28Col {
    fn default() -> Self {
        Self {
            ring: [0; 64],
            pos: 0,
            samples: 0,
            leaders: [0; 4],
            counts: [0; 4],
            cover: 0,
        }
    }
}

/// R21 two-way tagged slot for the completed row-zero circular G H&7
/// keys of length 8.
#[derive(Clone, Copy, Default)]
struct R21AlignEntry {
    tag: u32,
    pos: u32,
}

#[derive(Clone, Copy)]
struct SourceCache {
    valid: bool,
    x: usize,
    y: usize,
    /// Packed raw RGBA bytes: R | G<<8 | B<<16 | A<<24.
    l: u32,
    u: u32,
    ul: u32,
    ur: u32,
    med: u32,
    raw_high: bool,
    phase: u32,
}

impl Default for SourceCache {
    fn default() -> Self {
        Self {
            valid: false,
            x: usize::MAX,
            y: usize::MAX,
            l: 0,
            u: 0,
            ul: 0,
            ur: 0,
            med: 0,
            raw_high: false,
            phase: 0,
        }
    }
}

/// Round-9 local bounded-step ring: last N pixels (or samples) whose
/// wrapped raw steps are all in 0..15, with a pooled 16-bit value mask
/// recomputed once every N pushes.
#[derive(Clone, Copy)]
struct R9Ring<const N: usize> {
    entries: [[u8; 3]; N],
    pos: u8,
    filled: u8,
    valid: u8,
    recomp: u8,
    seen: u16,
    active: bool,
    min_seen: u16,
}

impl<const N: usize> R9Ring<N> {
    fn new() -> Self {
        Self {
            entries: [[0xff; 3]; N],
            pos: 0,
            filled: 0,
            valid: 0,
            recomp: 0,
            seen: 0,
            active: false,
            min_seen: 14,
        }
    }

    #[inline]
    fn recompute_seen(&mut self) {
        let mut seen = 0u16;
        for e in self.entries.iter() {
            if e[0] < 16 && e[1] < 16 && e[2] < 16 {
                seen |= 1u16 << e[0];
                seen |= 1u16 << e[1];
                seen |= 1u16 << e[2];
            }
        }
        self.seen = seen;
    }

    #[inline]
    fn push(&mut self, steps: [u8; 3]) {
        let ok = steps[0] < 16 && steps[1] < 16 && steps[2] < 16;
        let p = self.pos as usize;
        let old = self.entries[p];
        let old_ok = old[0] < 16 && old[1] < 16 && old[2] < 16;
        let full = self.filled as usize == N;
        if full && old_ok {
            self.valid -= 1;
        }
        if ok {
            self.valid += 1;
            self.entries[p] = steps;
        } else {
            self.entries[p] = [0xff; 3];
        }
        self.pos = if p + 1 == N { 0 } else { (p + 1) as u8 };
        if !full {
            self.filled += 1;
        }
        let rc = if self.recomp as usize + 1 == N {
            0
        } else {
            self.recomp + 1
        };
        if rc == 0 {
            self.recompute_seen();
        }
        self.recomp = rc;
        self.active = self.filled as usize == N
            && self.valid as usize == N
            && self.seen.count_ones() >= self.min_seen as u32;
    }
}

const fn r9_tri_cum() -> [u32; 32] {
    let mut a = [0u32; 32];
    let mut sum = 0u32;
    let mut i = 0usize;
    while i < 31 {
        let w = if i < 16 { i + 1 } else { 31 - i };
        sum += w as u32 * 256;
        a[i + 1] = sum;
        i += 1;
    }
    a
}

/// Triangular weights 16-|d| for d=-15..15, scaled by 256.
const R9_TRI_CUM: [u32; 32] = r9_tri_cum();

/// Prefix weight of the first `i` support entries. Uniform entries weigh
/// 256 each; triangular entries use the precomputed cumulative table.
#[inline]
fn r9_prefix_mass(kind: u8, i: u32) -> u32 {
    if kind == 1 {
        i * 256
    } else {
        R9_TRI_CUM[i as usize]
    }
}

/// Total mass in the half-open byte interval [a, b) for a wrapped support
/// beginning at `base` with `len` entries.
#[inline]
fn r9_seg_mass(kind: u8, base: u8, len: u8, a: u32, b: u32) -> u32 {
    if a >= b || len == 0 {
        return 0;
    }
    let start = base as u32;
    let end = start + len as u32;
    let mut total = 0u32;
    // First (possibly only) segment [start, min(end, 256)).
    if start < 256 {
        let e = end.min(256);
        let lo = a.max(start);
        let hi = b.min(e);
        if lo < hi {
            total += r9_prefix_mass(kind, hi - start) - r9_prefix_mass(kind, lo - start);
        }
    }
    // Wrapped tail [0, end - 256).
    if end > 256 {
        let e = end - 256;
        let lo = a;
        let hi = b.min(e);
        if lo < hi {
            let off = 256 - start;
            total += r9_prefix_mass(kind, off + hi) - r9_prefix_mass(kind, off + lo);
        }
    }
    total
}

pub struct Model<
    const NM: usize = N_MODELS,
    const NP: usize = N_PRED_EXPERTS,
    const NI: usize = N_INPUTS,
> {
    counters: Vec<CounterTable>,
    counter_row: &'static [u32; 256],
    flat_fmask: u32,
    pred_mask: u64,
    /// Pack the live flat predictor inputs contiguously in the mixer input
    /// array instead of leaving them at their predictor-slot indices.
    pred_compact: bool,
    /// Mixer input offset for each predictor slot (or 255 when disabled).
    pred_pos: [u8; NP],
    flat_v2: bool,
    flat_act: u8,
    flat_med_ref: u8,
    flat_orient: u8,
    flat_plateau: u8,
    flat_dep: u8,
    flat_v3: bool,
    flat_v4: bool,
    flat_v5: bool,
    flat_v6: bool,
    flat_v7: bool,
    flat_v8: bool,
    flat_v9: bool,
    flat_v10: bool,
    flat_v11: bool,
    flat_v12: bool,
    flat_v13: bool,
    flat_v14: bool,
    flat_v15: bool,
    flat_v16: bool,
    flat_v17: bool,
    flat_v18: bool,
    flat_v19: bool,
    flat_v20: bool,
    flat_v21: bool,
    flat_v22: bool,
    flat_uni: bool,
    flat_v23: bool,
    flat_v24: bool,
    flat_compact_on: bool,
    flat_model_v7: bool,
    flat_model_v8: bool,
    flat_model_v9: bool,
    flat_model_v10: bool,
    flat_tile_on: bool,
    flat_tile_w: Vec<i32>,
    flat_tile_cols: usize,
    flat_tile_pred: i32,
    tile_row_ols: bool,
    tile_ga: Vec<[i32; FLAT_TILE_GA_LEN]>,
    tile_gb: Vec<[i32; 8]>,
    tile_cur_feat: [i32; 12],
    tile_cur_t: i32,
    tile_cur_idx: usize,
    tile_cw: i32,
    tile_aw: i32,
    tile_ridge: f64,
    tile_dec: u32,
    tile14_on: bool,
    tile15_on: bool,
    tile16_on: bool,
    tile18_on: bool,
    tile20_on: bool,
    tile21_on: bool,
    tile22_on: bool,
    tile23_on: bool,
    tile24_on: bool,
    tile25_on: bool,
    tile26_on: bool,
    tile27_on: bool,
    tile28_on: bool,
    tile29_on: bool,
    small28: bool,
    fit_rows: usize,
    newest_w: i32,
    rescenter: bool,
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
    flat_all: bool,
    flat_fast: bool,
    /// Full historical V20 flat-top5 profile (no V21 mode bit). Enables the
    /// exact-output V20 fast paths and fused byte coding.
    flat_full: bool,
    /// Cached masks of all active context counter tables.
    flat_masks: [usize; N_MODELS_V11],
    /// Cached mask for the V21 fifth context table.
    flat_ctx5_mask: usize,
    /// Cached masks for the three V21 extended context tables.
    flat_ext_masks: [usize; 3],
    /// Residual-bin table for the current byte's chroma class.
    flat_bin_table: &'static [u8; 512],
    flat_ctx1_byte: u8,
    flat_transfer_act: u8,
    flat_blue_route: u8,
    flat_green_sat: bool,
    flat_blue_exact: bool,
    flat_lane3_off: usize,
    flat_lane3_mask: i32,
    flat_sel2_code: u8,
    flat_rows: [&'static [u32; 256]; 4],
    flat_ext_row: &'static [u32; 256],
    flat_c5_row: &'static [u32; 256],
    /// Cached per-byte mixer gate bases for flat-v3 streams.
    sel2_base: usize,
    sel3_base: usize,
    out_fine_base: usize,
    out_coarse_base: usize,
    /// Revision-6 flat-top5 mixer (richer gates, adaptive learning rates).
    flat_mix_v3: bool,
    flat_logits: [i32; 8],
    flat_res_idx: usize,
    flat_res_base: usize,
    flat_rescue_base: usize,
    flat_rescue_base_transfer: usize,
    flat_res: Option<CounterTable>,
    flat_ctx5: Option<CounterTable>,
    flat_ctx5_hash: u32,
    flat_ctx5_idx: usize,
    flat_rm_maps: usize,
    flat_rm_sel: [u8; 8],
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
    flat_ext: Option<Vec<CounterTable>>,
    flat_ext_hashes: [u32; 3],
    flat_ext_idx: [usize; 3],
    flat_ext_logits: [i32; 3],
    active_ctx: [u8; NM],
    n_active_ctx: usize,
    n_direct_ctx: usize,
    /// R43: active context hashes packed by dense active ordinal.
    dense_hashes: [u32; NM],
    mixer: Mixer,
    /// Dedicated flat-top5 extra first-level mixers and output mixer.
    mixer_pred: Option<Mixer>,
    mixer3: Option<Mixer>,
    mixer_out: Option<Mixer>,
    matchm: MatchModel,
    indirect: IndirectModel,
    tuning: Tuning,
    indirect_on: bool,
    salts: [u32; 256],
    idx: [usize; NM],
    inputs: [i32; NI],
    hashes: [u32; NM],
    /// Left sample of the current byte, for the direct order-1 index.
    left_byte: u8,
    /// Current byte uses the direct order-0/1 indices (8-bit, not the low
    /// plane of a 16-bit sample).
    direct_index: bool,
    prefix: u32,
    bitpos: u32,
    sel_base: usize,
    ch: usize,
    med_q: u32,
    /// R50: cached mixer gate base from final sel_base / med_q.
    mix_gate: usize,
    pred_state: usize,
    /// R40: causal source-domain neighbourhood cache for the current pixel,
    /// backed by rolling rows of already-decoded raw pixels.
    src_cache: SourceCache,
    cert: [Cert16V; 4],
    cert_pred: u8,
    cert_med: u8,
    raw_prev: Vec<u32>,
    raw_cur: Vec<u32>,
    phase_xm: u32,
    phase_ym: u32,
    preds: [PredExpert; NP],
    /// Per-channel causal reference deltas of the current row (v11).
    dc: Box<[ReferenceDc; 4]>,
    /// Reference byte sampled for the byte currently being coded.
    ref_byte: u8,
    ref_valid: bool,
    /// Raw streams code one channel plane at a time and must not use
    /// co-located samples from another (not yet coded) plane.
    channel_planar: bool,
    stretch_tbl: &'static [i16; 4096],
    stretch_padded: &'static [i16; 4097],
    /// Version-12+ universal causal reference adaptation. For every channel,
    /// row lags 1..=64 and column lags 1..=64 accumulate prediction costs from
    /// already decoded bytes. `row_fast`/`col_fast` decay quickly (recent
    /// period); `row_err`/`col_err` are the slow component. Both are only
    /// advanced from a pending observation at the next `start_byte`, once the
    /// decoder has written the previous byte into `img`, and decayed at each
    /// completed row boundary.
    row_err: Box<[[u32; REF_LAGS + 1]; 4]>,
    col_err: Box<[[u32; REF_LAGS + 1]; 4]>,
    row_fast: Box<[[u32; REF_LAGS + 1]; 4]>,
    col_fast: Box<[[u32; REF_LAGS + 1]; 4]>,
    /// R41: per-row batched column-score increments, flushed into `col_err`
    /// and `col_fast` at the row boundary before their decay.
    col_pending: Box<[[u32; REF_LAGS + 1]; 4]>,
    /// R42: circular vertical-delta history per channel, mirrored to 128
    /// bytes so descending lag reads stay contiguous.
    col_v: Box<[[u8; 128]; 4]>,
    row_best: [[LagScore; 4]; 4],
    col_best: [[LagScore; 3]; 4],
    /// v16 early row-lag nomination: active nominee, consecutive joint
    /// misses, and the ranking snapshot to restore on cancellation.
    nom_active: bool,
    nom_q: u8,
    nom_miss: u8,
    nom_prev: [[LagScore; 4]; 4],
    /// v16 R03 normalized row-fingerprint directory and current-row pointer.
    row_dir: Box<[RowDirEntry; 128]>,
    dir_q: u8,
    dir_valid: bool,
    dir_enabled: [bool; 4],
    dir_mask: [u8; 4],
    dir_cur: u8,
    dir_cur_ok: bool,
    /// v17 R01 delayed joint row directory: 1024 buckets x 2 ways keyed by
    /// stored H at x=5..12 across lanes, with row-local offer/miss state.
    row_dir2: Box<[RowDirEntry; 2048]>,
    dir2_q: u8,
    dir2_active: bool,
    dir2_miss: u8,
    dir2_cur: u8,
    dir2_cur_ok: bool,
    dir2_col_miss: bool,
    layout_channels: u8,
    layout_width: usize,
    /// v17 R08 per-lane exact R01-offer windows and prefix-boost state.
    r08_mask24: [u32; 4],
    r08_mask32: [u32; 4],
    r08_streak: [u8; 4],
    r08_bias: [u16; 4],
    /// v17 R03 independent raw lane directories (R,G,B) and per-lane offers.
    rlane_dir: Box<[RowDirEntry; 3 * 4096]>,
    rlane_q: [u8; 3],
    rlane_active: [bool; 3],
    rlane_pred: [u8; 3],
    rlane_ok: [bool; 3],
    rlane_miss: [u8; 3],
    rlane_stored: [u8; 4],
    /// v17 R05 per-lane stable/recent source offsets and alternate window.
    r05_stable: [u8; 4],
    r05_recent: [u8; 4],
    r05_recent_n: [u16; 4],
    r05_stable_seen: [u16; 4],
    r05_diff_prev: [bool; 4],
    r05_until: [u32; 4],
    r05_cur_src: u8,
    /// v16 R08 lag promoted second from the completed strong row, if any.
    strong_q: u8,
    /// R21: current-row prefix mismatch sums (16 per mismatch) per channel and
    /// lag, plus the deterministic per-lag slow score used at revalidation.
    row_prefix: Box<[[u32; REF_LAGS + 1]; 4]>,
    row_prefix_n: [u32; 4],
    /// R41: 64-row circular horizontal-difference history per column-lane,
    /// capped at 32768 blocks (2 MiB). Empty for legacy v8..v12 streams.
    row_diff_hist: Vec<u8>,
    row_diff_lanes: usize,
    row_slow_fp: Box<[[u64; REF_LAGS + 1]; 4]>,
    /// Version-13 causal shifted-row expert (slot 25): chosen lag/shift per
    /// channel, its independent delta state, and row-difference scratch.
    shift_q: [u8; 4],
    shift_s: [i32; 4],
    shift_off: [usize; 4],
    shift_inc_q: [u8; 4],
    shift_inc_s: [i32; 4],
    shift_inc_cost: [u32; 4],
    dc25_latest: [u8; 4],
    ref25_byte: u8,
    ref25_valid: bool,
    shift_prev: Vec<u8>,
    shift_ref: Vec<u8>,
    /// Version-14 local 2D/vertical vector reference (slot 30): chosen lag and
    /// circular x shift per channel, incumbent hysteresis state, vertical
    /// residual scratch rows, and the 16-byte certification window.
    v30_q: [u8; 4],
    v30_dx: [i32; 4],
    v30_off: [usize; 4],
    v30_inc_q: [u8; 4],
    v30_inc_dx: [i32; 4],
    v30_inc_cost: [u32; 4],
    v30_cert: [Cert16; 4],
    v30_cur: u8,
    v30_cur_ok: bool,
    /// Version-14 full-width shifted-Up expert (slot 31).
    v31_q: [u8; 4],
    v31_s: [i32; 4],
    v31_off: [usize; 4],
    v31_inc_q: [u8; 4],
    v31_inc_s: [i32; 4],
    v31_inc_cost: [u32; 4],
    v31_cert: [Cert16; 4],
    v31_cur: u8,
    v31_cur_ok: bool,
    /// v15 source-proposal (slots 26/27) independent per-channel
    /// certificates and the current proposal used by `end_byte`.
    src_cert: [SourceCert; 4],
    src_cur: u8,
    src_cur_ok: bool,
    r13_cur: u8,
    r13_cur_ok: bool,
    r13_cert: [SourceCert13; 4],
    r14_cur: u8,
    r14_cur_ok: bool,
    r14_cert: [SourceCert; 4],
    r14_old_cert: [SourceCert; 4],
    /// R02: previous raw horizontal slope per channel and its certificate.
    src_slope: [u8; 4],
    slope_cert: [SourceCert; 4],
    slope_cur: u8,
    slope_cur_ok: bool,
    /// R28: wrapped smooth-channel slope candidate and per-lane certificate.
    smooth_cur: u8,
    smooth_cur_ok: bool,
    smooth_cert: [SourceCert; 4],
    /// R21/R29: per-(x mod 2048, channel) rolling 8-sample hit masks for
    /// H-,H+,V-,V+ candidates (four lanes), separate H/V MED hit masks, and
    /// the current-sample candidates.
    r21_mask: Box<[u8; 2048 * 4 * 4]>,
    r21_med: Box<[u8; 2048 * 4]>,
    r21_cand: [u8; 2],
    r21_idx: u32,
    r21_valid: bool,
    /// R21: per-lane (raw R, raw B) rolling 8-sample horizontal-difference
    /// masks (low six bits zero / nonzero) and last decoded raw sample.
    raw_low_mask: [u8; 2],
    raw_low_nz: [u8; 2],
    raw_low_prev: [u8; 2],
    raw_low_pred: u8,
    raw_low_armed: bool,
    raw_low_lane: u8,
    raw_low_pc: u8,
    /// R24: adaptive correctness counters for lane x low bit (2 x 6).
    raw_low_cnt: CounterTable,
    /// R21 v17: per-lane rolling 16-trial masks for raw horizontal-gradient
    /// extrapolation from the row above and stored-byte MED, plus the pending
    /// raw hypothesis scored in `end_byte`.
    raw_h_mask: [u16; 2],
    raw_h_med: [u16; 2],
    raw_h_raw: [u8; 2],
    raw_h_pc: [u8; 2],
    raw_h_lane: u8,
    /// R41: per-byte cache of raw-horizontal mass eligibility and center.
    raw_mass_ok: bool,
    raw_mass_center: u8,
    /// R24 v17: per-lane 24-trial exact / near / MED masks for the two-row
    /// raw gradient hypothesis, plus the pending stored-byte proposal.
    raw_2r_mask: [u32; 2],
    raw_2r_near: [u32; 2],
    raw_2r_med: [u32; 2],
    raw_2r_trials: [u8; 2],
    raw_2r_pred: u8,
    raw_2r_lane: u8,
    /// R25 v17: per-lane T-error histograms (-1, 0, +1, other) for the
    /// small-residual distribution bias.
    raw_sr_hist: [[u16; 4]; 2],
    /// R26 v17: confirmed raw-G horizontal step residue mod 4, rolling
    /// 32-trial suffix-hit record, and pending c0 suffix prediction.
    g_res_step: u8,
    g_res_run: u16,
    g_last_step: u8,
    g_suf_mask: u32,
    g_suf_trials: u8,
    r26_pred: u8,
    r26_ok: bool,
    /// R27 v17: last raw horizontal step residue mod 4 and run length per
    /// lane (R/B) and column parity, plus the pending c1/c2 suffix prediction.
    lowstep_res: [[u8; 2]; 2],
    lowstep_run: [[u8; 2]; 2],
    r27_pred: u8,
    r27_ok: bool,
    /// R28 v17: last 64 raw vertical steps per lane, top-four leaders by
    /// count, coverage, and 32-trial hit/MED records for the slot-26 offer.
    r28_cols: Vec<R28Col>,
    r28_mask: [u32; 2],
    r28_med: [u32; 2],
    r28_trials: [u8; 2],
    r28_valid: bool,
    r28_pred_ok: bool,
    r28_pred: u8,
    r28_lane: u8,
    r28_pc: u8,
    r28_col: usize,
    /// R29 v17: pending four-mode vertical alphabet distribution at c1/c2.
    r29_ok: bool,
    r29_base: u8,
    r29_leaders: [u8; 4],
    r29_counts: [u8; 4],
    /// R30 v17: consecutive raw horizontal steps in {0,1} per lane, rolling
    /// MED 16-trial mask, and pending two-candidate byte state at c1/c2.
    r30_run: [u8; 2],
    r30_armed: [bool; 2],
    r30_med: [u16; 2],
    r30_trials: [u8; 2],
    r30_valid: bool,
    r30_ok: bool,
    r30_lane: u8,
    r30_pc: u8,
    r30_b0: u8,
    r30_b1: u8,
    /// R25: previous-row 32-difference success counts and new-row fresh
    /// confirmation state per lane.
    raw_row_mask: [u32; 2],
    raw_row_nz: [u32; 2],
    raw_row_cnt: [u8; 2],
    raw_carry: [bool; 2],
    raw_fresh_n: [u8; 2],
    raw_fresh_s: [u8; 2],
    /// R49: per-lane two-block raw H OR/change history and current suffix
    /// certificate.
    r49_last_or: [u8; 2],
    r49_cur_or: [u8; 2],
    r49_cur_cnt: [u8; 2],
    r49_last_first: [u8; 2],
    r49_cur_first: [u8; 2],
    r49_last_change: [bool; 2],
    r49_cur_change: [bool; 2],
    r49_have: [bool; 2],
    r49_k: u8,
    r49_pred: u8,
    r49_armed: bool,
    r49_cand: [u16; 2],
    r49_med: [u16; 2],
    r49_n: [u8; 2],
    /// R50: per-lane last-32 raw vertical step masks (in {0,1}, ones, MED
    /// hits) and the current two-candidate raw U pair.
    r50_v_mask: [u32; 2],
    r50_one_mask: [u32; 2],
    r50_med_mask: [u32; 2],
    r50_active: bool,
    r50_c0: u8,
    r50_c1: u8,
    r29_med: Box<[u8; 2048 * 4]>,
    r29_cand: [u8; 2],
    r29_valid: u8,
    /// R24: per-row cyclic tile rotation per (channel, 64-column span),
    /// signed i8 offset or i8::MIN when abstaining, plus circular H of the
    /// previous row per channel for prediction.
    tile_rot: Vec<i8>,
    tile_hprev: Vec<u8>,
    /// Version-15 local column-lag probe (slot 33): per-bin latest column
    /// tagged by triple, row epoch and channel, plus rolling certification.
    v33_entry: Box<[V33Entry; 4096]>,
    v33_cur: u8,
    v33_cur_ok: bool,
    v33_cert: [Cert16Offers; 4],
    v33_partner: u8,
    v33_partner_ok: bool,
    v33_suffix_ready: bool,
    v33_suffix_pred: u8,
    col_partner: Vec<PartnerState>,
    /// v17 R11 joint vertical residue recurrence state.
    r11_table: Vec<[R11Entry; 2]>,
    r11_prev_q: Vec<u8>,
    r11_lock_q: Vec<u8>,
    r11_hit_mask: Vec<u8>,
    r11_res_mask: Vec<u8>,
    r11_cur_ok: bool,
    r11_cur_pred: u8,
    r11_row_active: bool,
    r11_row_res_bits: u8,
    /// v17 R18 raw vertical cancellation evidence and current candidates.
    r18_raw_mask: Vec<u16>,
    r18_win_mask: Vec<u16>,
    r18_cur_ok: bool,
    r18_cur_raw: u8,
    r18_cur_pc: u8,
    r18_cur_stored: u8,
    /// v17 R20 per-column-lane consecutive full-copy hit mask.
    r20_mask: Vec<u16>,
    /// v17 R17 majority-vs-R11 shared trial masks per column and lane.
    r17_maj_mask: Vec<u16>,
    r17_copy_mask: Vec<u16>,
    r17_cur_ok: bool,
    r17_cur_maj: u8,
    /// v17 R19 low-nibble suffix confidence after 16 joint residue hits.
    r19_res_mask: Vec<u16>,
    r19_cur_armed: bool,
    r19_cnt: CounterTable,
    /// R49: cached predict-bit update eligibility for r19 and raw-low counters
    /// (low nibble index, bit 4 predicted bit, 0x20 sentinel for skip).
    r19_upd: u8,
    raw_low_upd: u8,
    /// v17 R16 per-lane 256-bin ring histogram of last 32 signed V.
    /// Each bin packs `(count << 32) | last_tick`, so count/last comparisons
    /// are one unsigned 64-bit compare and zero-count bins never win a max.
    r16_ring: Vec<u8>,
    r16_stat: Box<[[u64; 256]; 4]>,
    r16_pos: [u8; 4],
    r16_n: [u8; 4],
    r16_tick: u32,
    r16_mode: [u8; 4],
    r16_cur_u: u8,
    r16_cur_ok: bool,
    r16_cur_lift: u8,
    r16_offer: bool,
    r16_lift_mask: [u32; 4],
    r16_copy_mask: [u32; 4],
    r16_trials: [u8; 4],
    /// v18 R11 rotated horizontal-gradient template T and per-column offset C
    /// per stored lane, the row-zero eight-step phase index, and the rolling
    /// exact-vote masks split by boundary/interior.
    r11v_t: Vec<u8>,
    r11v_c: Vec<u8>,
    r11v_buckets: Vec<R11V18Bucket>,
    r11v_w: usize,
    r11v_lanes: usize,
    r11v_inited: bool,
    r11v_row_valid: bool,
    r11v_row_s: i32,
    r11v_commit_valid: bool,
    r11v_commit_s: i32,
    r11v_cur_ok: bool,
    r11v_cur_pred: u8,
    r11v_cur_med: u8,
    r11v_lane: u8,
    r11v_bucket: u8,
    r11v_trial: bool,
    r11v_hit: [[u32; 2]; 4],
    r11v_med: [[u32; 2]; 4],
    /// v18 R13 five-step phase probe table (32768 entries; 0xFFFF empty,
    /// 0xFFFE ambiguous) and the short-row offer state.
    r11v_short_table: Vec<u16>,
    r11v_short_valid: bool,
    r11v_short_s: i32,
    r11v_short_ok: bool,
    r11v_short_pred: u8,
    r11v_short_med: u8,
    r11v_short_lane: u8,
    r11v_short_bucket: u8,
    r11v_short_trial: bool,
    r11v_short_hit: [[u32; 2]; 4],
    r11v_short_med_mask: [[u32; 2]; 4],
    /// v18 R16 rolling confirmed-shift queue/occurrences, last-32 distinct
    /// check, and current-row four-step candidate predictions.
    r16v_shift_q: Vec<u16>,
    r16v_shift_pos: usize,
    r16v_shift_len: usize,
    r16v_occ: Vec<u16>,
    r16v_last32: [u16; 32],
    r16v_last32_pos: usize,
    r16v_last32_len: usize,
    r16v_distinct32: u8,
    r16v_perm_ok: bool,
    r16v_cand_s: [i32; 4],
    r16v_cand_w: [u16; 4],
    r16v_ncand: u8,
    r16v_cur_n: u8,
    r16v_cur_b: [u8; 4],
    r16v_cur_w: [u16; 4],
    /// v18 R17 per-lane mod-8 low-match and full-byte hit masks.
    r17v_low: [u64; 4],
    r17v_full: [u64; 4],
    r17v_n: [u8; 4],
    r17v_cur_armed: bool,
    /// v18 R18 pause-tolerant raw RGB gradient cursor predictor.
    r18v_ref: Vec<[u8; 3]>,
    r18v_table: Vec<R18VEntry>,
    r18v_inited: bool,
    r18v_cursor: u16,
    r18v_cursor_valid: bool,
    r18v_hist: [[u8; 3]; 4],
    r18v_hist_n: u8,
    r18v_pair_mask: u32,
    r18v_pause_mask: u32,
    r18v_n: u8,
    r18v_prop_active: bool,
    r18v_prop_next: [u8; 3],
    r18v_prop_mass: bool,
    r18v_cur_n: u8,
    r18v_cur_b: [u8; 2],
    r18v_cur_w: [u16; 2],
    /// v18 R19 per-raw-lane nonzero-step successor tables and pause history.
    r19v_table: Vec<R19VEntry>,
    r19v_h: [[u8; 3]; 3],
    r19v_hn: [u8; 3],
    r19v_run: [u8; 3],
    r19v_zc: [[u16; 4]; 3],
    r19v_nc: [[u16; 4]; 3],
    r19v_pair: [u32; 3],
    r19v_n: [u8; 3],
    r19v_prop_active: [bool; 3],
    r19v_prop_step: [u8; 3],
    r19v_prop_run: [u8; 3],
    r19v_cur_n: u8,
    r19v_cur_b: [u8; 4],
    r19v_cur_w: [u16; 4],
    /// v18 R20 split four-step half indexes and partial-anchor certificate.
    r20v_half_a: Vec<R20VHalf>,
    r20v_half_b: Vec<R20VHalf>,
    r20v_cand_valid: bool,
    r20v_cand_s: i32,
    r20v_row_recovered: bool,
    r20v_commit_recovered: bool,
    r20v_mask: u32,
    r20v_n: u8,
    /// R31 repeated segment-gradient dictionary and per-channel continuation
    /// hit masks (8 bits, newest last) for slot 29.
    seg_entry: Box<[SegEntry; 4096]>,
    seg_src: [u32; 4],
    seg_active: [bool; 4],
    seg_pred: u8,
    seg_pred_ok: bool,
    seg_hits: [u8; 4],
    seg_ins_ok: bool,
    seg_ins_tag: u32,
    seg_abs: u32,
    /// R33 two-H short-probe dictionary, shadow hit mask/trial count and
    /// separate pending offer for the local-3 byte.
    short_entry: Box<[SegEntry; 2048]>,
    short_pred: u8,
    short_pred_ok: bool,
    short_hits: [u32; 4],
    short_trials: [u8; 4],
    short_ins_ok: bool,
    short_ins_tag: u32,
    short_abs: u32,
    /// R34 last validated G continuation pointer and A low-six-bit logit.
    g_ptr_valid: bool,
    g_ptr_src: u32,
    r34_ok: bool,
    r34_low6: u8,
    /// R31 tile-gradient stencil history per lane (three gradient candidates).
    r31_sum: [[u16; 3]; 4],
    r31_cand_mask: [u16; 4],
    r31_med_mask: [u16; 4],
    r31_n: [u8; 4],
    r31_obs: bool,
    r31_lane: u8,
    r31_pc: u8,
    r31_pred: u8,
    r31_raw_l: u8,
    r31_h: [u8; 3],
    /// R32 quantized tile-error masses per raw lane and x mod 8 class.
    r32_cnt: [[R32Counts; 2]; 4],
    r32_obs: bool,
    r32_lane: u8,
    r32_bucket: u8,
    r32_pc: u8,
    r32_t: u8,
    r32_valid: bool,
    r32_base: u8,
    r32_w: [u16; 5],
    /// R35 previous-row three-H tags per (16-span, channel), transition map
    /// and early local 1..3 continuation state.
    trans_entry: Box<[TransEntry; 2048]>,
    prev_tag: Vec<u32>,
    trans_active: [bool; 4],
    trans_src: [u32; 4],
    trans_pred: u8,
    trans_pred_ok: bool,
    trans_ins_ok: bool,
    trans_old_tag: u32,
    trans_new_tag: u32,
    trans_abs: u32,
    trans_prev_idx: usize,
    med_cur: u8,
    vert_prev: Vec<u8>,
    vert_ref: Vec<u8>,
    cur_x: u32,
    cur_y: u32,
    cur_c: u8,
    flat_block_hist: [[u16; 256]; 4],
    flat_block_total: [u16; 4],
    flat_block_mode: [u8; 4],
    flat_block_mode_cnt: [u16; 4],
    flat_g08: Vec<FlatCtxEntry>,
    flat_g08_active: bool,
    flat_g08_idx: usize,
    flat_g08_key: u64,
    flat_g21_loss: [[u32; 6]; 32],
    flat_g21_count: [u8; 32],
    flat_g21_active: bool,
    flat_g21_bucket: u8,
    flat_g21_cands: [u8; 6],
    flat_g22: [i32; 81],
    flat_g22_active: bool,
    flat_g22_key: u8,
    flat_g22_m: i32,
    flat_h01: Vec<[u16; 8]>,
    flat_h01_key: usize,
    flat_h01_center: i32,
    flat_h01_exit: bool,
    flat_h02_hist: Vec<[u16; 6]>,
    flat_h02_key: [usize; 3],
    flat_h02_m: [i32; 3],
    flat_h02_base: i32,
    flat_h02_w: [u32; 9],
    flat_h02_dg: [u8; 2],
    flat_h02_active: bool,
    flat_h03: Vec<[u16; 2]>,
    flat_h03_active: bool,
    flat_h03_m: i32,
    flat_h03_a: u8,
    flat_h03_n: u8,
    flat_h03_key: usize,
    flat_h03_j: u8,
    flat_g15_ok: bool,
    flat_j01: Vec<[u16; 2]>,
    flat_j01_active: bool,
    flat_j01_v: u8,
    flat_j01_lane: u8,
    flat_j01_h: u8,
    flat_j01_ndiff: u8,
    flat_j01_slope: u8,
    flat_j01_upd_key: usize,
    flat_j01_upd_vbit: u8,
    flat_j02_occ_n: u8,
    flat_j02_raw: [[u8; 3]; 49],
    flat_j02_occ_w: [u32; 49],
    flat_j02_active: bool,
    flat_j02_vals: [u8; 49],
    flat_j02_vw: [u32; 49],
    flat_j02_n: u8,
    flat_j03_active: bool,
    flat_j03_vals: [u8; 8],
    flat_j03_vw: [u32; 8],
    flat_j03_n: u8,
    flat_j04: Vec<[i32; 2]>,
    flat_j04_active: bool,
    flat_j04_lane: u8,
    flat_j04_a: u8,
    flat_j04_sgn: u8,
    flat_j04_exit: bool,
    flat_j04_m: u8,
    flat_j04_key: usize,
    flat_j04_p: i32,
    flat_j05: Vec<[u16; 13]>,
    flat_j05_active: bool,
    flat_j05_key: usize,
    flat_j05_levels: [i32; 6],
    flat_j05_m: u8,
    flat_j05_l32: i32,
    flat_j05_lraw: u8,
    flat_j05_exit: bool,
    flat_j05_vals: [u8; 80],
    flat_j05_vw: [u32; 80],
    flat_j05_n: u8,
    flat_l02_exit: bool,
    flat_l02_l: u8,
    flat_g08_ok: bool,
    flat_k08: Vec<FlatK08Entry>,
    flat_k08_valid: bool,
    flat_k08_lane: u8,
    flat_k08_index: usize,
    flat_k08_tag: u64,
    flat_k08_distinct: u8,
    flat_k08_reps: [u8; 5],
    flat_k08_active: bool,
    flat_k08_vals: [u8; 5],
    flat_k08_vw: [u32; 5],
    flat_k08_n: u8,
    flat_k10_taps: [i32; 13],
    flat_k10_valid: bool,
    flat_k10_m: u8,
    flat_k10_exit: bool,
    flat_k10_l: u8,
    flat_k10_bucket: u8,
    flat_k10_w: Vec<i32>,
    flat_k10_n: [u16; 6],
    flat_k10_upd_active: bool,
    flat_k10_upd_bucket: u8,
    flat_k10_upd_f: [i32; 28],
    flat_k10_upd_q: i32,
    flat_k10_upd_sq: i32,
    pending_byte: u8,
    pending_x: u32,
    pending_y: u32,
    pending_c: u8,
    has_pending: bool,
    /// v18 R21 own local alignment and aligned-row gradient buffers.
    r21_tbl: Vec<R21AlignEntry>,
    r21_row: Vec<u8>,
    r21_p_cur: Vec<u8>,
    r21_p_next: Vec<u8>,
    r21_c_cur: Vec<u8>,
    r21_c_next: Vec<u8>,
    r21_p_valid_cur: Vec<u8>,
    r21_p_valid_next: Vec<u8>,
    r21_hit: [u32; 16],
    r21_med_mask: [u32; 16],
    r21_w: usize,
    r21_ch: usize,
    r21_tbl_ready: bool,
    r21_aligned: bool,
    r21_shift: usize,
    r21_prev_shift: usize,
    r21_cand_valid: bool,
    r21_cand_byte: u8,
    r21_cand_tmod: u8,
    r21_cand_t: u32,
    r21_cand_lane: u8,
    r21_vote: bool,
    /// v18 R22 multiscale seam miss masks and squared-error scale selection.
    r22_pt_mask: Vec<u32>,
    r22_pt_cnt: Vec<u8>,
    r22_fold_mask: Vec<u32>,
    r22_fold_cnt: Vec<u8>,
    r22_sq_ring: Vec<u32>,
    r22_sq_sum: [[u64; 5]; 4],
    r22_trial_n: [u32; 4],
    r22_p8: [u16; 5],
    r22_mag: i32,
    /// v18 R23 two-row aligned corrected-H extrapolation and certificates.
    r23_p2: Vec<u8>,
    r23_valid2: Vec<u8>,
    r23_ext_mask: [u16; 64],
    r23_p1_mask: [u16; 64],
    r23_trials: [u8; 64],
    r23_last1: i32,
    r23_last2: i32,
    r23_active: bool,
    r23_class: u8,
    r23_lane: u8,
    r23_pred: u8,
    r23_base: u8,
    r23_vote: bool,
    /// v18 R24 aligned-seam 16-bin modular tint error histogram.
    r24_ring: Vec<u8>,
    r24_pos: [u8; 4],
    r24_n: [u8; 4],
    r24_mult: [u8; 4],
    r24_hist: [[u16; 16]; 4],
    r24_on: bool,
    /// v18 R25 delayed alignment probe state and row-zero G H&7 base.
    r25_base_h: Vec<u8>,
    r25_pending: bool,
    r25_pending_shift: usize,
    r25_pending_x0: usize,
    r25_pending_x: usize,
    /// v18 R26 per-lane last-32 accuracy by earlier-lane R21 misses.
    r26_mask: [u32; 12],
    r26_trials: [u8; 12],
    r26_pix_miss: [bool; 3],
    r26_cur_idx: u8,
    r26_cur_trial: bool,
    r26_mag: i32,
    r26_boost: bool,
    /// v18 R29 two-entry column correction candidate votes per lane,x.
    r29_val: Vec<u8>,
    r29_cnt: Vec<u16>,
    live_preds: [u8; NP],
    n_live_preds: usize,
    n_preds: usize,
    n_inputs: usize,
    /// Compact mixer input layout: structurally zero inputs are omitted from
    /// the dense mixer while preserving every remaining input's weight.
    mix_n: usize,
    match_pos: usize,
    indirect_pos: usize,
    pred_base: usize,
    bias_pos: usize,
    /// R44: exclusive end of the contiguous live mixer inputs before bias.
    mix_end: usize,
    config: ModelConfig,
    /// Round-9 v18 bounded raw step state.
    r9_h: R9Ring<24>,
    r9_v: R9Ring<128>,
    r9_s: [R9Ring<24>; 4],
    r9_sv: [R9Ring<128>; 4],
    r9_kind: [u8; 2],
    r9_base: [u8; 2],
    r9_len: [u8; 2],
    r9_n: u8,
    r9_lraw: [u8; 3],
    r9_uraw: [u8; 3],
    r9_cur_a: u8,
    r9_cur_g: u8,
    r9_scalar_lane: u8,
    r9_scalar_left: u8,
    r9_scalar_up: u8,
    r9_ep_run: u8,
    r9_ep_active: bool,
    r9_ep_n: u8,
    r9_ep_cand: [u8; 8],
    r9_ep_extra: u32,
    r9_lane: u8,
    r9_test_n: [u16; 4],
    r9_test_miss: [u16; 4],
    r9_test_pos: [u16; 4],
    r9_test_ring: [[u64; 16]; 4],
    r9_h_clean: u16,
    r9_h_slow_mask: [u64; 2],
    r9_h_slow_pos: u8,
    r9_h_slow_n: u16,
    r9_h_slow_hits: u16,
    r9_h_had_full: bool,
    r9_weight: u8,
}

impl Model<20, 17, N_INPUTS> {
    pub fn new(total_bytes: usize) -> Self {
        Self::new_with(total_bytes, Tuning::default(), ModelConfig::default())
    }
}

impl<const NM: usize, const NP: usize, const NI: usize> Model<NM, NP, NI> {
    pub fn new_with(total_bytes: usize, tuning: Tuning, config: ModelConfig) -> Self {
        let original_total = total_bytes;
        let total_bytes = if config.capacity_bytes != 0 {
            config.capacity_bytes
        } else {
            total_bytes
        };
        let cap =
            (((usize::BITS - total_bytes.max(1).leading_zeros()) as i32) + 1 + tuning.table_delta)
                .clamp(10, 24) as u32;
        // Version-11+ streams always run contexts 20..25; the serialized mask
        // only carries the legacy 20 bits.
        let mut tuning = tuning;
        if tuning.format_version >= 11 {
            tuning.model_mask |= 0x3f0_0000;
        }
        let flat_v2 = config.kind == crate::codec::KIND_FLAT_V2
            && config.feature_mask & crate::codec::FLAT_TOP5_V2_FEATURE != 0;
        let flat_v21 = config.kind == crate::codec::KIND_FLAT_V2
            && config.feature_mask & crate::codec::FLAT_TOP5_V20_FEATURE != 0
            && config.feature_mask & crate::codec::FLAT_TOP5_V21_FEATURE != 0;
        let flat_v22 = flat_v21 && config.flat_mode >= 1;
        let flat_uni = flat_v21 && config.flat_mode >= 2;
        let flat_model_v24 = flat_uni && config.flat_mode >= 4;
        let flat_compact_on = flat_uni && config.flat_mode >= 5;
        let flat_extra_ctx = flat_model_v24 && config.flat_mode >= 6;
        let flat_model_v7 = flat_compact_on && config.flat_mode >= 7;
        let flat_model_v8 = flat_compact_on && config.flat_mode >= 8;
        let flat_model_v9 = flat_compact_on && config.flat_mode >= 9;
        let flat_model_v10 = flat_compact_on && config.flat_mode >= 10;
        let flat_tile_on = flat_compact_on && config.flat_mode >= 11;
        let tile_row_ols = flat_compact_on && config.flat_mode >= 12;
        let tile_row_local = flat_compact_on && config.flat_mode >= 13;
        let tile14_on = flat_compact_on && config.flat_mode >= 14;
        let tile15_on = flat_compact_on && config.flat_mode >= 15;
        let tile16_on = flat_compact_on && config.flat_mode >= 16;
        let tile18_on = flat_compact_on && config.flat_mode >= 18;
        let tile20_on = flat_compact_on && config.flat_mode >= 20;
        let tile21_on = flat_compact_on && config.flat_mode >= 21;
        let tile22_on = flat_compact_on && config.flat_mode >= 22;
        let tile23_on = flat_compact_on && config.flat_mode >= 23;
        let tile24_on = flat_compact_on && config.flat_mode >= 24;
        let tile25_on = flat_compact_on && config.flat_mode >= 25;
        let tile26_on = flat_compact_on && config.flat_mode >= 26;
        let tile27_on = flat_compact_on && config.flat_mode >= 27;
        let tile28_on = flat_compact_on && config.flat_mode >= 28;
        let tile29_on = flat_compact_on && config.flat_mode >= 29;
        let small28 = tile28_on && original_total < 2_000_000;
        let fit_rows = if tile28_on {
            if small28 { 14 } else { 11 }
        } else {
            TILE14_FIT_ROWS
        };
        let newest_w = if tile28_on && !small28 { 3 } else { 2 };
        let tile_cw = if tile_row_local { 4 } else { 1 };
        let tile_aw = 1;
        let tile_ridge = 0.5;
        let tile_dec = if tile_row_local { 2 } else { 0 };
        let flat_v23 = flat_uni && config.flat_mode >= 3;
        let flat_v24 = flat_v23;
        let flat_rm_maps = if flat_uni && !flat_model_v24 {
            3
        } else if flat_tile_on {
            if tile27_on { 8 } else { 7 }
        } else if flat_model_v10 {
            6
        } else {
            5
        };
        let flat_rm_sel: [u8; 8] = if flat_rm_maps == 3 {
            [1, 3, 4, 0, 0, 0, 0, 0]
        } else if flat_rm_maps == 8 {
            [0, 1, 2, 3, 4, 5, 6, 7]
        } else if flat_rm_maps == 7 {
            [0, 1, 2, 3, 4, 5, 6, 0]
        } else if flat_rm_maps == 6 {
            [0, 1, 2, 3, 4, 5, 0, 0]
        } else {
            [0, 1, 2, 3, 4, 0, 0, 0]
        };
        let flat_row_limit: u32 = 31;
        let flat_rm_half: u32 = 65536;
        let exp_ctxbits: u32 = 19;
        let exp_c5bits: u32 = 18;
        let exp_extbits: u32 = if tile25_on { 23 } else if tile24_on { 22 } else { 18 };
        let exp_c13bits: u32 = 21;

        if config.kind == crate::codec::KIND_FLAT_V2
            && config.feature_mask
                & (crate::codec::FLAT_TOP5_DEDICATED_FEATURE | crate::codec::FLAT_TOP5_V2_FEATURE)
                != 0
        {
            tuning.model_mask = if flat_extra_ctx {
                crate::codec::FLAT_TOP5_V24_MODE6_CONTEXT_MASK
            } else if flat_model_v24 {
                crate::codec::FLAT_TOP5_V24_CONTEXT_MASK
            } else if flat_uni {
                crate::codec::FLAT_TOP5_UNIFIED_CONTEXT_MASK
            } else {
                crate::codec::FLAT_TOP5_CONTEXT_MASK
            };
        }
        let mut table_bits: Vec<u32> = match NM {
            N_MODELS => TABLE_BITS.to_vec(),
            N_MODELS_V10 => TABLE_BITS_V10.to_vec(),
            _ => TABLE_BITS_V11.to_vec(),
        };
        if tuning.format_version < 9 {
            // Version 8 used a much smaller order-1 table; keep it so legacy
            // streams reproduce their original collisions.
            table_bits[1] = 13;
        }
        if flat_model_v24 {
            table_bits[4] = 20;
            table_bits[5] = 20;
            table_bits[7] = 19;
            table_bits[8] = 19;
            if flat_extra_ctx {
                table_bits[13] = 19;
            }
            if flat_model_v7 {
                table_bits[1] = 17;
                table_bits[13] = 20;
            }
        } else if flat_uni {
            table_bits[4] = exp_ctxbits;
            table_bits[5] = exp_ctxbits;
            table_bits[7] = exp_ctxbits;
            table_bits[8] = exp_ctxbits;
            table_bits[12] = exp_ctxbits;
            table_bits[13] = exp_c13bits;
        } else if flat_v21 {
            // Use the full per-image table budget for all three hashed flat
            // contexts (slots 8, 12, 13).
            table_bits[8] = cap;
            table_bits[12] = cap;
            table_bits[13] = cap;
        }
        if tile24_on {
            let cb = if tile25_on { 23 } else { 22 };
            table_bits[4] = cb;
            table_bits[5] = cb;
            table_bits[7] = cb;
            table_bits[8] = cb;
            table_bits[13] = cb;
        }
        let n_preds = NP;
        let n_inputs = NI;
        let mixer_base_n = if NP > N_PRED_EXPERTS_V11 {
            NM + 2 + N_PRED_EXPERTS_V11 + 1
        } else {
            n_inputs
        };
        let mut active_ctx = [0u8; NM];
        let mut n_active_ctx = 0usize;
        let mut n_direct_ctx = 0usize;
        let mut counters = Vec::with_capacity(NM);
        let mut compact_tables: Vec<Compact16> = Vec::new();
        for (i, &b) in table_bits.iter().enumerate().take(NM) {
            if tuning.is_enabled(i) {
                if flat_compact_on {
                    compact_tables.push(Compact16::new((b.min(cap) + 1).min(24)));
                } else {
                    counters.push(CounterTable::with_limit(b.min(cap), tuning.limit));
                }
                active_ctx[n_active_ctx] = i as u8;
                n_active_ctx += 1;
                if i < 2 && tuning.format_version >= 9 {
                    n_direct_ctx += 1;
                }
            }
        }
        counters.shrink_to_fit();
        let flat_ct = if flat_compact_on {
            Some(compact_tables)
        } else {
            None
        };
        let mut flat_masks = [0usize; N_MODELS_V11];
        if let Some(ct) = flat_ct.as_ref() {
            for (i, c) in ct.iter().take(N_MODELS_V11).enumerate() {
                flat_masks[i] = c.mask();
            }
        } else {
            for (i, c) in counters.iter().take(N_MODELS_V11).enumerate() {
                flat_masks[i] = c.mask();
            }
        }
        let indirect_on = config.has(6) || tuning.use_indirect;
        let match_pos = n_active_ctx;
        let indirect_pos = match_pos + tuning.use_match as usize;
        let pred_base = indirect_pos + indirect_on as usize;
        let bias_pos = pred_base + n_preds;
        let mix_n = bias_pos + 1;
        let counter_row = CounterTable::row_for_limit(tuning.limit);
        let new_flat = config.kind == crate::codec::KIND_FLAT_V2
            && crate::codec::flat_revision(config.feature_mask) >= 5;
        let flat_fmask = if new_flat { 0 } else { FLAT_VARIANT_MASK };
        let new_default = tuning.model_tier >= 1
            && tuning.format_version >= 18
            && (config.kind == 0 || config.kind == crate::codec::KIND_ALPHA);
        let flat_top5_legacy = config.kind == crate::codec::KIND_FLAT_V2
            && config.feature_mask & crate::codec::FLAT_TOP5_FEATURE != 0;
        let pred_compact = config.kind == crate::codec::KIND_FLAT_V2
            && config.feature_mask
                & (crate::codec::FLAT_TOP5_DEDICATED_FEATURE | crate::codec::FLAT_TOP5_V2_FEATURE)
                != 0;
        let flat_mix_v3 = pred_compact
            && config.feature_mask & crate::codec::FLAT_TOP5_V2_FEATURE != 0
            && crate::codec::flat_revision(config.feature_mask) >= 6;
        let flat_v3 = pred_compact
            && config.feature_mask & crate::codec::FLAT_TOP5_V3_FEATURE != 0;
        let flat_v4 = pred_compact
            && config.feature_mask & crate::codec::FLAT_TOP5_V4_FEATURE != 0;
        let flat_v5 = pred_compact
            && config.feature_mask & crate::codec::FLAT_TOP5_V5_FEATURE != 0;
        let flat_v6 = pred_compact
            && config.feature_mask & crate::codec::FLAT_TOP5_V6_FEATURE != 0;
        let flat_v7 = flat_v6
            && config.feature_mask & crate::codec::FLAT_TOP5_V7_FEATURE != 0;
        let flat_v8 = flat_v7
            && config.feature_mask & crate::codec::FLAT_TOP5_V8_FEATURE != 0;
        let flat_v9 = flat_v8
            && config.feature_mask & crate::codec::FLAT_TOP5_V9_FEATURE != 0;
        let flat_v10 = flat_v9
            && config.feature_mask & crate::codec::FLAT_TOP5_V10_FEATURE != 0;
        let flat_v11 = flat_v10
            && config.feature_mask & crate::codec::FLAT_TOP5_V11_FEATURE != 0;
        let flat_v12 = flat_v11
            && config.feature_mask & crate::codec::FLAT_TOP5_V12_FEATURE != 0;
        let flat_v13 = flat_v12
            && config.feature_mask & crate::codec::FLAT_TOP5_V13_FEATURE != 0;
        let flat_v14 = flat_v13
            && config.feature_mask & crate::codec::FLAT_TOP5_V14_FEATURE != 0;
        let flat_v15 = flat_v14
            && config.feature_mask & crate::codec::FLAT_TOP5_V15_FEATURE != 0;
        let flat_v16 = flat_v15
            && config.feature_mask & crate::codec::FLAT_TOP5_V16_FEATURE != 0;
        let flat_v17 = flat_v16
            && config.feature_mask & crate::codec::FLAT_TOP5_V17_FEATURE != 0;
        let flat_v18 = flat_v17
            && config.feature_mask & crate::codec::FLAT_TOP5_V18_FEATURE != 0;
        let flat_v19 = flat_v18
            && config.feature_mask & crate::codec::FLAT_TOP5_V19_FEATURE != 0;
        let flat_v20 = flat_v19
            && config.feature_mask & crate::codec::FLAT_TOP5_V20_FEATURE != 0;
        let flat_all = flat_v21
            && flat_v2
            && flat_v3
            && flat_v4
            && flat_v5
            && flat_v6
            && flat_v7
            && flat_v8
            && flat_v9
            && flat_v10
            && flat_v11
            && flat_v12
            && flat_v13
            && flat_v14
            && flat_v15
            && flat_v16
            && flat_v17
            && flat_v18
            && flat_v19
            && flat_v20;
        let flat_v20_all = !flat_v21
            && flat_v2
            && flat_v3
            && flat_v4
            && flat_v5
            && flat_v6
            && flat_v7
            && flat_v8
            && flat_v9
            && flat_v10
            && flat_v11
            && flat_v12
            && flat_v13
            && flat_v14
            && flat_v15
            && flat_v16
            && flat_v17
            && flat_v18
            && flat_v19
            && flat_v20;
        let flat_full = pred_compact
            && flat_mix_v3
            && crate::codec::flat_revision(config.feature_mask) >= 7
            && config.feature_mask & crate::codec::FLAT_JOINT_FEATURE != 0
            && tuning.format_version == 18
            && tuning.use_match
            && !tuning.use_indirect
            && tuning.limit == 15
            && tuning.lr_shift == 12
            && tuning.table_delta == -1
            && tuning.model_tier == 0
            && !tuning.mix_med
            && tuning.pred_experts
            && flat_v20_all;
        let pred_mask = if pred_compact {
            (1u64 << 5) - 1
        } else if flat_top5_legacy {
            crate::codec::FLAT_TOP5_PREDICTOR_MASK
        } else if new_flat {
            (1u64 << 25) - 1
        } else if new_default {
            (1u64 << 17) - 1
        } else {
            u64::MAX
        };
        let mixer_n = if pred_compact {
            if flat_uni {
                n_active_ctx + 8 + flat_rm_maps
            } else {
                12
            }
        } else {
            mix_n
        };
        let mixer_init_div = if pred_compact {
            10
        } else if tuning.format_version >= 14 {
            mix_n
        } else {
            n_inputs
        };
        let lr1 = tuning.lr_shift;
        let mix1_sets = if flat_v21 && !flat_v22 {
            8192
        } else if flat_mix_v3 {
            if tile28_on {
                if small28 { 640 } else { 1 }
            } else if tile24_on { 10 } else if flat_model_v10 { 640 } else { 512 }
        } else {
            4 * 4 * 4 * 16 * 8
        };
        let mix2_sets = if flat_mix_v3 {
            if flat_v3 {
                if flat_model_v10 { 20480 } else { 16384 }
            } else {
                32768
            }
        } else {
            512
        };
        let mixer = Mixer::with_lr_scaled(mixer_n, mixer_init_div, mix1_sets, lr1);
        let mixer_pred = if pred_compact {
            Some(Mixer::with_lr_scaled(mixer_n, 10, mix2_sets, lr1))
        } else {
            None
        };
        let mixer3 = if pred_compact {
            Some(Mixer::with_lr_scaled(
                mixer_n,
                10,
                if flat_model_v10 { 640 } else { 512 },
                lr1,
            ))
        } else {
            None
        };
        let out_sets = if flat_model_v10 {
            10240
        } else {
            4 * 4 * 4 * 16 * 8
        };
        let lr_out = if flat_mix_v3 { 13 } else { tuning.lr_shift };
        let out_n = if flat_uni { 8 } else { 4 };
        let mixer_out = if pred_compact {
            let mut m = Mixer::with_lr_scaled(out_n, 3, out_sets, lr_out);
            if flat_v5 {
                m.zero_lane(3);
            }
            if flat_uni {
                for lane in 4..8 {
                    m.zero_lane(lane);
                }
            }
            Some(m)
        } else {
            None
        };
        let flat_ext = if flat_uni && !flat_compact_on {
            let bits = cap.min(exp_extbits);
            Some(
                (0..3)
                    .map(|_| CounterTable::with_limit(bits, 63))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let flat_ext16 = if flat_compact_on {
            let bits = (cap.min(exp_extbits) + 1).min(24);
            Some(
                (0..3)
                    .map(|_| Compact16::new(bits))
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        let mut flat_ext_masks = [0usize; 3];
        if let Some(ext) = flat_ext.as_ref() {
            for e in 0..3 {
                flat_ext_masks[e] = ext[e].mask();
            }
        } else if let Some(ext16) = flat_ext16.as_ref() {
            for e in 0..3 {
                flat_ext_masks[e] = ext16[e].mask();
            }
        }
        let flat_ctx5 = if flat_v21 && !flat_model_v7 {
            let bits = if flat_uni { cap.min(exp_c5bits) } else { cap.min(23) };
            Some(CounterTable::with_limit(bits, 63))
        } else {
            None
        };
        let flat_c5_16 = if flat_v21 && flat_model_v7 {
            let c5bits = if tile25_on { 23 } else if tile24_on { 22 } else { 19 };
            Some(Compact16::new((cap.min(c5bits) + 1).min(24)))
        } else {
            None
        };
        let flat_ctx5_mask = flat_ctx5.as_ref().map_or(0, |c| c.mask());
        let flat_res = if flat_v2 {
            Some(CounterTable::with_limit(
                12,
                if flat_v5 {
                    if flat_v21 { 63 } else { 31 }
                } else {
                    15
                },
            ))
        } else {
            None
        };
        let mut pred_pos = [0u8; NP];
        if pred_compact {
            let mut n = 0u8;
            for e in 0..NP {
                if (pred_mask >> e) & 1 != 0 {
                    pred_pos[e] = n;
                    n += 1;
                } else {
                    pred_pos[e] = 255;
                }
            }
        } else {
            for (e, p) in pred_pos.iter_mut().enumerate() {
                *p = e as u8;
            }
        }
        Self {
            counters,
            counter_row,
            flat_fmask,
            pred_mask,
            pred_compact,
            pred_pos,
            flat_v2,
            flat_act: 0,
            flat_med_ref: 0,
            flat_orient: 0,
            flat_plateau: 0,
            flat_dep: 0,
            flat_v3,
            flat_v4,
            flat_v5,
            flat_v6,
            flat_v7,
            flat_v8,
            flat_v9,
            flat_v10,
            flat_v11,
            flat_v12,
            flat_v13,
            flat_v14,
            flat_v15,
            flat_v16,
            flat_v17,
            flat_v18,
            flat_v19,
            flat_v20,
            flat_v21,
            flat_v22,
            flat_uni,
            flat_v23,
            flat_v24,
            flat_compact_on,
            flat_model_v7,
            flat_model_v8,
            flat_model_v9,
            flat_model_v10,
            flat_tile_on,
            flat_tile_w: Vec::new(),
            flat_tile_cols: 0,
            flat_tile_pred: 0,
            tile_row_ols,
            tile_ga: Vec::new(),
            tile_gb: Vec::new(),
            tile_cur_feat: [0; 12],
            tile_cur_t: 0,
            tile_cur_idx: 0,
            tile_cw,
            tile_aw,
            tile_ridge,
            tile_dec,
            tile14_on,
            tile15_on,
            tile16_on,
            tile18_on,
            tile20_on,
            tile21_on,
            tile22_on,
            tile23_on,
            tile24_on,
            tile25_on,
            tile26_on,
            tile27_on,
            tile28_on,
            tile29_on,
            small28,
            fit_rows,
            newest_w,
            rescenter: tile18_on,
            flat_res_pbyte: 0,
            t17_shift: if tile28_on {
                if small28 { [10, 10, 12] } else { [10, 11, 11] }
            } else if tile24_on {
                [10, 10, 12]
            } else if tile18_on {
                [10, 9, 12]
            } else {
                [TILE14_SHIFT; 3]
            },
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
            flat_ct,
            flat_ext16,
            flat_c5_16,
            flat_all,
            flat_fast: flat_all && flat_v21 && flat_uni,
            flat_full,
            flat_masks,
            flat_bin_table: &FLAT_RES_BIN_GREEN,
            flat_ctx1_byte: 0,
            flat_transfer_act: 0,
            flat_blue_route: 0,
            flat_green_sat: false,
            flat_blue_exact: false,
            flat_lane3_off: 0,
            flat_lane3_mask: 0,
            flat_sel2_code: 0,
            flat_rows: {
                if flat_uni {
                    let r = CounterTable::row_for_limit(flat_row_limit);
                    [r; 4]
                } else {
                    let base = CounterTable::row_for_limit(tuning.limit);
                    let mut rows = [base; 4];
                    if flat_v4 {
                        // Slots [1, 8, 12, 13]: direct left 31, 2x2 15, cross 7,
                        // two-channel 7.
                        rows[0] = CounterTable::row_for_limit(31);
                        if flat_v21 {
                            rows[1] = CounterTable::row_for_limit(63);
                            rows[2] = CounterTable::row_for_limit(63);
                            rows[3] = CounterTable::row_for_limit(7);
                        } else {
                            rows[2] = CounterTable::row_for_limit(7);
                            rows[3] = CounterTable::row_for_limit(7);
                        }
                    }
                    rows
                }
            },
            flat_ext_row: CounterTable::row_for_limit(if flat_model_v24 { 27 } else { 63 }),
            flat_c5_row: CounterTable::row_for_limit(if flat_model_v24 { 27 } else { 63 }),
            sel2_base: 0,
            sel3_base: 0,
            out_fine_base: 0,
            out_coarse_base: 0,
            flat_mix_v3,
            flat_logits: [0; 8],
            flat_res_idx: 0,
            flat_res_base: 0,
            flat_rescue_base: 0,
            flat_rescue_base_transfer: 0,
            flat_res,
            flat_ctx5,
            flat_ctx5_mask,
            flat_ext_masks,
            flat_ctx5_hash: 0,
            flat_ctx5_idx: 0,
            flat_rm_maps,
            flat_rm_sel,
            flat_rm_half,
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
            flat_ext,
            flat_ext_hashes: [0; 3],
            flat_ext_idx: [0; 3],
            flat_ext_logits: [0; 3],
            active_ctx,
            n_active_ctx,
            n_direct_ctx,
            dense_hashes: [0; NM],
            mixer,
            mixer_pred,
            mixer3,
            mixer_out,
            matchm: MatchModel::new_with_level(
                if flat_uni && pred_compact { 16 } else { total_bytes },
                tuning.format_version,
                if flat_uni {
                    4
                } else if config.kind == crate::codec::KIND_FLAT_V2
                    && crate::codec::flat_revision(config.feature_mask) >= 7
                {
                    3
                } else {
                    0
                },
            ),
            indirect: if config.has(6) {
                IndirectModel::new_v2(total_bytes)
            } else if tuning.use_indirect {
                IndirectModel::new(total_bytes)
            } else {
                IndirectModel::disabled()
            },
            tuning,
            indirect_on,
            salts: build_prefix_salts(),
            idx: [0; NM],
            inputs: {
                let mut inputs = [0; NI];
                if pred_compact {
                    inputs[pred_base + 5] = 256;
                }
                inputs
            },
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
            cert: [Cert16V::default(); 4],
            cert_pred: 0,
            cert_med: 0,
            raw_prev: Vec::new(),
            raw_cur: Vec::new(),
            phase_xm: 0,
            phase_ym: 0,
            preds: std::array::from_fn(|_| PredExpert::new()),
            dc: {
                let mut arr: [ReferenceDc; 4] = std::array::from_fn(|_| ReferenceDc::new());
                if tuning.format_version >= 13 {
                    for d in arr.iter_mut() {
                        d.gen_mode = true;
                    }
                }
                Box::new(arr)
            },
            ref_byte: 0,
            ref_valid: false,
            channel_planar: config.channel_planar,
            stretch_tbl: std::sync::LazyLock::force(&crate::tables::STRETCH),
            stretch_padded: std::sync::LazyLock::force(&crate::tables::STRETCH_PADDED),
            row_err: Box::new([[0; REF_LAGS + 1]; 4]),
            col_err: Box::new([[0; REF_LAGS + 1]; 4]),
            row_fast: Box::new([[0; REF_LAGS + 1]; 4]),
            col_fast: Box::new([[0; REF_LAGS + 1]; 4]),
            col_pending: Box::new([[0; REF_LAGS + 1]; 4]),
            col_v: Box::new([[0u8; 128]; 4]),
            row_best: [[LagScore::default(); 4]; 4],
            col_best: [[LagScore::default(); 3]; 4],
            nom_active: false,
            nom_q: 0,
            nom_miss: 0,
            nom_prev: [[LagScore::default(); 4]; 4],
            row_dir: Box::new([RowDirEntry::default(); 128]),
            dir_q: 0,
            dir_valid: false,
            dir_enabled: [false; 4],
            dir_mask: [0; 4],
            dir_cur: 0,
            dir_cur_ok: false,
            row_dir2: Box::new([RowDirEntry::default(); 2048]),
            dir2_q: 0,
            dir2_active: false,
            dir2_miss: 0,
            dir2_cur: 0,
            dir2_cur_ok: false,
            dir2_col_miss: false,
            layout_channels: 0,
            layout_width: 0,
            r08_mask24: [0; 4],
            r08_mask32: [0; 4],
            r08_streak: [0; 4],
            r08_bias: [0; 4],
            rlane_dir: Box::new([RowDirEntry::default(); 3 * 4096]),
            rlane_q: [0; 3],
            rlane_active: [false; 3],
            rlane_pred: [0; 3],
            rlane_ok: [false; 3],
            rlane_miss: [0; 3],
            rlane_stored: [0; 4],
            r05_stable: [0; 4],
            r05_recent: [0; 4],
            r05_recent_n: [0; 4],
            r05_stable_seen: [0; 4],
            r05_diff_prev: [false; 4],
            r05_until: [0; 4],
            r05_cur_src: 0,
            strong_q: 0,
            row_prefix: Box::new([[0; REF_LAGS + 1]; 4]),
            row_prefix_n: [0; 4],
            row_diff_hist: Vec::new(),
            row_diff_lanes: 0,
            row_slow_fp: Box::new([[0; REF_LAGS + 1]; 4]),
            shift_q: [0; 4],
            shift_s: [0; 4],
            shift_off: [0; 4],
            shift_inc_q: [0; 4],
            shift_inc_s: [0; 4],
            shift_inc_cost: [0; 4],
            dc25_latest: [0; 4],
            ref25_byte: 0,
            ref25_valid: false,
            shift_prev: Vec::new(),
            shift_ref: Vec::new(),
            v30_q: [0; 4],
            v30_dx: [0; 4],
            v30_off: [0; 4],
            v30_inc_q: [0; 4],
            v30_inc_dx: [0; 4],
            v30_inc_cost: [0; 4],
            v30_cert: [Cert16::default(); 4],
            v30_cur: 0,
            v30_cur_ok: false,
            v31_q: [0; 4],
            v31_s: [0; 4],
            v31_off: [0; 4],
            v31_inc_q: [0; 4],
            v31_inc_s: [0; 4],
            v31_inc_cost: [0; 4],
            v31_cert: [Cert16::default(); 4],
            v31_cur: 0,
            v31_cur_ok: false,
            src_cert: [SourceCert::default(); 4],
            src_cur: 0,
            src_cur_ok: false,
            r13_cur: 0,
            r13_cur_ok: false,
            r13_cert: [SourceCert13::default(); 4],
            r14_cur: 0,
            r14_cur_ok: false,
            r14_cert: [SourceCert::default(); 4],
            r14_old_cert: [SourceCert::default(); 4],
            src_slope: [0; 4],
            slope_cert: [SourceCert::default(); 4],
            slope_cur: 0,
            slope_cur_ok: false,
            smooth_cur: 0,
            smooth_cur_ok: false,
            smooth_cert: [SourceCert::default(); 4],
            r21_mask: Box::new([0; 2048 * 4 * 4]),
            r21_med: Box::new([0; 2048 * 4]),
            r21_cand: [0; 2],
            r21_idx: 0,
            r21_valid: false,
            raw_low_mask: [0; 2],
            raw_low_nz: [0; 2],
            raw_low_prev: [0; 2],
            raw_low_pred: 0,
            raw_low_armed: false,
            raw_low_lane: 2,
            raw_low_pc: 0,
            raw_low_cnt: CounterTable::with_limit(4, 31),
            raw_h_mask: [0; 2],
            raw_h_med: [0; 2],
            raw_h_raw: [0; 2],
            raw_h_pc: [0; 2],
            raw_h_lane: 2,
            raw_mass_ok: false,
            raw_mass_center: 0,
            raw_2r_mask: [0; 2],
            raw_2r_near: [0; 2],
            raw_2r_med: [0; 2],
            raw_2r_trials: [0; 2],
            raw_2r_pred: 0,
            raw_2r_lane: 2,
            raw_sr_hist: [[0; 4]; 2],
            g_res_step: 0,
            g_res_run: 0,
            g_last_step: 0,
            g_suf_mask: 0,
            g_suf_trials: 0,
            r26_pred: 0,
            r26_ok: false,
            lowstep_res: [[0; 2]; 2],
            lowstep_run: [[0; 2]; 2],
            r27_pred: 0,
            r27_ok: false,
            r28_cols: Vec::new(),
            r28_mask: [0; 2],
            r28_med: [0; 2],
            r28_trials: [0; 2],
            r28_valid: false,
            r28_pred_ok: false,
            r28_pred: 0,
            r28_lane: 2,
            r28_pc: 0,
            r28_col: 0,
            r29_ok: false,
            r29_base: 0,
            r29_leaders: [0; 4],
            r29_counts: [0; 4],
            r30_run: [0; 2],
            r30_armed: [false; 2],
            r30_med: [0; 2],
            r30_trials: [0; 2],
            r30_valid: false,
            r30_ok: false,
            r30_lane: 2,
            r30_pc: 0,
            r30_b0: 0,
            r30_b1: 0,
            raw_row_mask: [0; 2],
            raw_row_nz: [0; 2],
            raw_row_cnt: [0; 2],
            raw_carry: [false; 2],
            raw_fresh_n: [0; 2],
            raw_fresh_s: [0; 2],
            r49_last_or: [0; 2],
            r49_cur_or: [0; 2],
            r49_cur_cnt: [0; 2],
            r49_last_first: [0; 2],
            r49_cur_first: [0; 2],
            r49_last_change: [false; 2],
            r49_cur_change: [false; 2],
            r49_have: [false; 2],
            r49_k: 0,
            r49_pred: 0,
            r49_armed: false,
            r49_cand: [0; 2],
            r49_med: [0; 2],
            r49_n: [0; 2],
            r50_v_mask: [0; 2],
            r50_one_mask: [0; 2],
            r50_med_mask: [0; 2],
            r50_active: false,
            r50_c0: 0,
            r50_c1: 0,
            r29_med: Box::new([0; 2048 * 4]),
            r29_cand: [0; 2],
            r29_valid: 0,
            tile_rot: Vec::new(),
            tile_hprev: Vec::new(),
            v33_entry: Box::new([V33Entry::default(); 4096]),
            v33_cur: 0,
            v33_cur_ok: false,
            v33_cert: [Cert16Offers::default(); 4],
            v33_partner: 0,
            v33_partner_ok: false,
            v33_suffix_ready: false,
            v33_suffix_pred: 0,
            col_partner: Vec::new(),
            r11_table: if tuning.format_version >= 17 {
                vec![[R11Entry::default(); 2]; 32768]
            } else {
                Vec::new()
            },
            r11_prev_q: Vec::new(),
            r11_lock_q: Vec::new(),
            r11_hit_mask: Vec::new(),
            r11_res_mask: Vec::new(),
            r11_cur_ok: false,
            r11_cur_pred: 0,
            r11_row_active: false,
            r11_row_res_bits: 0,
            r18_raw_mask: Vec::new(),
            r18_win_mask: Vec::new(),
            r18_cur_ok: false,
            r18_cur_raw: 0,
            r18_cur_pc: 0,
            r18_cur_stored: 0,
            r20_mask: Vec::new(),
            r17_maj_mask: Vec::new(),
            r17_copy_mask: Vec::new(),
            r17_cur_ok: false,
            r17_cur_maj: 0,
            r19_res_mask: Vec::new(),
            r19_cur_armed: false,
            r19_cnt: CounterTable::with_limit(4, 31),
            r19_upd: 0x20,
            raw_low_upd: 0x20,
            r16_ring: Vec::new(),
            r16_stat: Box::new([[0u64; 256]; 4]),
            r16_pos: [0; 4],
            r16_n: [0; 4],
            r16_tick: 0,
            r16_mode: [0; 4],
            r16_cur_u: 0,
            r16_cur_ok: false,
            r16_cur_lift: 0,
            r16_offer: false,
            r16_lift_mask: [0; 4],
            r16_copy_mask: [0; 4],
            r16_trials: [0; 4],
            r11v_t: Vec::new(),
            r11v_c: Vec::new(),
            r11v_buckets: Vec::new(),
            r11v_w: 0,
            r11v_lanes: 0,
            r11v_inited: false,
            r11v_row_valid: false,
            r11v_row_s: 0,
            r11v_commit_valid: false,
            r11v_commit_s: 0,
            r11v_cur_ok: false,
            r11v_cur_pred: 0,
            r11v_cur_med: 0,
            r11v_lane: 0,
            r11v_bucket: 0,
            r11v_trial: false,
            r11v_hit: [[0; 2]; 4],
            r11v_med: [[0; 2]; 4],
            r11v_short_table: Vec::new(),
            r11v_short_valid: false,
            r11v_short_s: 0,
            r11v_short_ok: false,
            r11v_short_pred: 0,
            r11v_short_med: 0,
            r11v_short_lane: 0,
            r11v_short_bucket: 0,
            r11v_short_trial: false,
            r11v_short_hit: [[0; 2]; 4],
            r11v_short_med_mask: [[0; 2]; 4],
            r16v_shift_q: Vec::new(),
            r16v_shift_pos: 0,
            r16v_shift_len: 0,
            r16v_occ: Vec::new(),
            r16v_last32: [u16::MAX; 32],
            r16v_last32_pos: 0,
            r16v_last32_len: 0,
            r16v_distinct32: 0,
            r16v_perm_ok: false,
            r16v_cand_s: [0; 4],
            r16v_cand_w: [0; 4],
            r16v_ncand: 0,
            r16v_cur_n: 0,
            r16v_cur_b: [0; 4],
            r16v_cur_w: [0; 4],
            r17v_low: [0; 4],
            r17v_full: [0; 4],
            r17v_n: [0; 4],
            r17v_cur_armed: false,
            r18v_ref: Vec::new(),
            r18v_table: Vec::new(),
            r18v_inited: false,
            r18v_cursor: 0,
            r18v_cursor_valid: false,
            r18v_hist: [[0; 3]; 4],
            r18v_hist_n: 0,
            r18v_pair_mask: 0,
            r18v_pause_mask: 0,
            r18v_n: 0,
            r18v_prop_active: false,
            r18v_prop_next: [0; 3],
            r18v_prop_mass: false,
            r18v_cur_n: 0,
            r18v_cur_b: [0; 2],
            r18v_cur_w: [0; 2],
            r19v_table: Vec::new(),
            r19v_h: [[0; 3]; 3],
            r19v_hn: [0; 3],
            r19v_run: [0; 3],
            r19v_zc: [[0; 4]; 3],
            r19v_nc: [[0; 4]; 3],
            r19v_pair: [0; 3],
            r19v_n: [0; 3],
            r19v_prop_active: [false; 3],
            r19v_prop_step: [0; 3],
            r19v_prop_run: [0; 3],
            r19v_cur_n: 0,
            r19v_cur_b: [0; 4],
            r19v_cur_w: [0; 4],
            r20v_half_a: Vec::new(),
            r20v_half_b: Vec::new(),
            r20v_cand_valid: false,
            r20v_cand_s: 0,
            r20v_row_recovered: false,
            r20v_commit_recovered: false,
            r20v_mask: 0,
            r20v_n: 0,
            seg_entry: Box::new([SegEntry::default(); 4096]),
            seg_src: [0; 4],
            seg_active: [false; 4],
            seg_pred: 0,
            seg_pred_ok: false,
            seg_hits: [0; 4],
            seg_ins_ok: false,
            seg_ins_tag: 0,
            seg_abs: 0,
            short_entry: Box::new([SegEntry::default(); 2048]),
            short_pred: 0,
            short_pred_ok: false,
            short_hits: [0; 4],
            short_trials: [0; 4],
            short_ins_ok: false,
            short_ins_tag: 0,
            short_abs: 0,
            g_ptr_valid: false,
            g_ptr_src: 0,
            r34_ok: false,
            r34_low6: 0,
            r31_sum: [[0; 3]; 4],
            r31_cand_mask: [0; 4],
            r31_med_mask: [0; 4],
            r31_n: [0; 4],
            r31_obs: false,
            r31_lane: 0,
            r31_pc: 0,
            r31_pred: 0,
            r31_raw_l: 0,
            r31_h: [0; 3],
            r32_cnt: [[R32Counts::default(); 2]; 4],
            r32_obs: false,
            r32_lane: 0,
            r32_bucket: 0,
            r32_pc: 0,
            r32_t: 0,
            r32_valid: false,
            r32_base: 0,
            r32_w: [0; 5],
            trans_entry: Box::new([TransEntry::default(); 2048]),
            prev_tag: Vec::new(),
            trans_active: [false; 4],
            trans_src: [0; 4],
            trans_pred: 0,
            trans_pred_ok: false,
            trans_ins_ok: false,
            trans_old_tag: 0,
            trans_new_tag: 0,
            trans_abs: 0,
            trans_prev_idx: 0,
            med_cur: 0,
            vert_prev: Vec::new(),
            vert_ref: Vec::new(),
            cur_x: 0,
            cur_y: 0,
            cur_c: 0,
            flat_block_hist: [[0; 256]; 4],
            flat_block_total: [0; 4],
            flat_block_mode: [0; 4],
            flat_block_mode_cnt: [0; 4],
            flat_g08: if crate::codec::is_flat_kind(config.kind) {
                vec![FlatCtxEntry::default(); 4 * 16384]
            } else {
                Vec::new()
            },
            flat_g08_active: false,
            flat_g08_idx: 0,
            flat_g08_key: 0,
            flat_g21_loss: [[0; 6]; 32],
            flat_g21_count: [0; 32],
            flat_g21_active: false,
            flat_g21_bucket: 0,
            flat_g21_cands: [0; 6],
            flat_g22: [0; 81],
            flat_g22_active: false,
            flat_g22_key: 0,
            flat_g22_m: 0,
            flat_h01: if crate::codec::is_flat_kind(config.kind) {
                vec![[0u16; 8]; 3 * 49 * 3 * 3 * 5]
            } else {
                Vec::new()
            },
            flat_h01_key: usize::MAX,
            flat_h01_center: 0,
            flat_h01_exit: false,
            flat_h02_hist: if crate::codec::is_flat_kind(config.kind) {
                vec![[0u16; 6]; 3 * 49 * 9]
            } else {
                Vec::new()
            },
            flat_h02_key: [usize::MAX; 3],
            flat_h02_m: [0; 3],
            flat_h02_base: 0,
            flat_h02_w: [0; 9],
            flat_h02_dg: [0; 2],
            flat_h02_active: false,
            flat_h03: if crate::codec::is_flat_kind(config.kind) {
                vec![[0u16; 2]; 3 * 8 * 6 * 8 * 9 * 5]
            } else {
                Vec::new()
            },
            flat_h03_active: false,
            flat_h03_m: 0,
            flat_h03_a: 0,
            flat_h03_n: 0,
            flat_h03_key: 0,
            flat_h03_j: 0,
            flat_g15_ok: false,
            flat_j01: if crate::codec::is_flat_kind(config.kind) {
                vec![[0u16; 2]; 2 * 2 * 8 * 4 * 4]
            } else {
                Vec::new()
            },
            flat_j01_active: false,
            flat_j01_v: 0,
            flat_j01_lane: 0,
            flat_j01_h: 0,
            flat_j01_ndiff: 0,
            flat_j01_slope: 0,
            flat_j01_upd_key: usize::MAX,
            flat_j01_upd_vbit: 0,
            flat_j02_occ_n: 0,
            flat_j02_raw: [[0; 3]; 49],
            flat_j02_occ_w: [0; 49],
            flat_j02_active: false,
            flat_j02_vals: [0; 49],
            flat_j02_vw: [0; 49],
            flat_j02_n: 0,
            flat_j03_active: false,
            flat_j03_vals: [0; 8],
            flat_j03_vw: [0; 8],
            flat_j03_n: 0,
            flat_j04: if crate::codec::is_flat_kind(config.kind) {
                vec![[0i32; 2]; 3 * 5 * 2 * 5 * 3 * 2 * 2]
            } else {
                Vec::new()
            },
            flat_j04_active: false,
            flat_j04_lane: 0,
            flat_j04_a: 0,
            flat_j04_sgn: 0,
            flat_j04_exit: false,
            flat_j04_m: 0,
            flat_j04_key: usize::MAX,
            flat_j04_p: 2048,
            flat_j05: if crate::codec::is_flat_kind(config.kind) {
                vec![[0u16; 13]; 3 * 4 * 6 * 6 * 6 * 4]
            } else {
                Vec::new()
            },
            flat_j05_active: false,
            flat_j05_key: 0,
            flat_j05_levels: [0; 6],
            flat_j05_m: 0,
            flat_j05_l32: 0,
            flat_j05_lraw: 0,
            flat_j05_exit: false,
            flat_j05_vals: [0; 80],
            flat_j05_vw: [0; 80],
            flat_j05_n: 0,
            flat_l02_exit: false,
            flat_l02_l: 0,
            flat_g08_ok: false,
            flat_k08: if crate::codec::is_flat_kind(config.kind) {
                vec![FlatK08Entry::default(); 3 * 16384]
            } else {
                Vec::new()
            },
            flat_k08_valid: false,
            flat_k08_lane: 0,
            flat_k08_index: 0,
            flat_k08_tag: 0,
            flat_k08_distinct: 0,
            flat_k08_reps: [0; 5],
            flat_k08_active: false,
            flat_k08_vals: [0; 5],
            flat_k08_vw: [0; 5],
            flat_k08_n: 0,
            flat_k10_taps: [0; 13],
            flat_k10_valid: false,
            flat_k10_m: 0,
            flat_k10_exit: false,
            flat_k10_l: 0,
            flat_k10_bucket: 0,
            flat_k10_w: if crate::codec::is_flat_kind(config.kind) {
                vec![0i32; 6 * 28]
            } else {
                Vec::new()
            },
            flat_k10_n: [0; 6],
            flat_k10_upd_active: false,
            flat_k10_upd_bucket: 0,
            flat_k10_upd_f: [0; 28],
            flat_k10_upd_q: 2048,
            flat_k10_upd_sq: 0,
            pending_byte: 0,
            pending_x: 0,
            pending_y: 0,
            pending_c: 0,
            has_pending: false,
            r21_tbl: Vec::new(),
            r21_row: Vec::new(),
            r21_p_cur: Vec::new(),
            r21_p_next: Vec::new(),
            r21_c_cur: Vec::new(),
            r21_c_next: Vec::new(),
            r21_p_valid_cur: Vec::new(),
            r21_p_valid_next: Vec::new(),
            r21_hit: [0; 16],
            r21_med_mask: [0; 16],
            r21_w: 0,
            r21_ch: 0,
            r21_tbl_ready: false,
            r21_aligned: false,
            r21_shift: 0,
            r21_prev_shift: 0,
            r21_cand_valid: false,
            r21_cand_byte: 0,
            r21_cand_tmod: 0,
            r21_cand_t: 0,
            r21_cand_lane: 0,
            r21_vote: false,
            r22_pt_mask: Vec::new(),
            r22_pt_cnt: Vec::new(),
            r22_fold_mask: Vec::new(),
            r22_fold_cnt: Vec::new(),
            r22_sq_ring: Vec::new(),
            r22_sq_sum: [[0; 5]; 4],
            r22_trial_n: [0; 4],
            r22_p8: [0; 5],
            r22_mag: 0,
            r23_p2: Vec::new(),
            r23_valid2: Vec::new(),
            r23_ext_mask: [0; 64],
            r23_p1_mask: [0; 64],
            r23_trials: [0; 64],
            r23_last1: -1,
            r23_last2: -1,
            r23_active: false,
            r23_class: 0,
            r23_lane: 0,
            r23_pred: 0,
            r23_base: 0,
            r23_vote: false,
            r24_ring: Vec::new(),
            r24_pos: [0; 4],
            r24_n: [0; 4],
            r24_mult: [0; 4],
            r24_hist: [[0; 16]; 4],
            r24_on: false,
            r25_base_h: Vec::new(),
            r25_pending: false,
            r25_pending_shift: 0,
            r25_pending_x0: 0,
            r25_pending_x: 0,
            r26_mask: [0; 12],
            r26_trials: [0; 12],
            r26_pix_miss: [false; 3],
            r26_cur_idx: 0,
            r26_cur_trial: false,
            r26_mag: 1280,
            r26_boost: false,
            r29_val: Vec::new(),
            r29_cnt: Vec::new(),
            live_preds: [0; NP],
            n_live_preds: 0,
            n_preds,
            n_inputs,
            mix_n,
            match_pos,
            indirect_pos,
            pred_base,
            bias_pos,
            mix_end: bias_pos,
            config,
            r9_h: {
                let mut r = R9Ring::<24>::new();
                r.min_seen = 13;
                r
            },
            r9_v: R9Ring::<128>::new(),
            r9_s: {
                let mut a = [R9Ring::<24>::new(); 4];
                for r in a.iter_mut() {
                    r.min_seen = 13;
                }
                a
            },
            r9_sv: [R9Ring::<128>::new(); 4],
            r9_kind: [0; 2],
            r9_base: [0; 2],
            r9_len: [0; 2],
            r9_n: 0,
            r9_lraw: [0; 3],
            r9_uraw: [0; 3],
            r9_cur_a: 0,
            r9_cur_g: 0,
            r9_scalar_lane: 0,
            r9_scalar_left: 0,
            r9_scalar_up: 0,
            r9_ep_run: 0,
            r9_ep_active: false,
            r9_ep_n: 0,
            r9_ep_cand: [0; 8],
            r9_ep_extra: 0,
            r9_lane: 0,
            r9_test_n: [0; 4],
            r9_test_miss: [0; 4],
            r9_test_pos: [0; 4],
            r9_test_ring: [[0; 16]; 4],
            r9_h_clean: 0,
            r9_h_slow_mask: [0; 2],
            r9_h_slow_pos: 0,
            r9_h_slow_n: 0,
            r9_h_slow_hits: 0,
            r9_h_had_full: false,
            r9_weight: 4,
        }
    }

    /// Rank the best `K` distinct lags for a channel by normalized
    /// `(3*fast+slow)/n`, preserving shorter-lag ties. Lower candidates are
    /// dropped unless their score is under `1.25*best_score + 1`.
    #[inline]
    fn pick_lags<const K: usize>(
        errors: &[u32; REF_LAGS + 1],
        fast: &[u32; REF_LAGS + 1],
        fixed: u64,
        extent: u64,
    ) -> [LagScore; K] {
        let mut out = [LagScore::default(); K];
        let mut count = 0usize;
        for lag in 1..=REF_LAGS {
            if extent <= lag as u64 {
                continue;
            }
            let n = fixed * (extent - lag as u64);
            if n < REF_MIN_SAMPLES as u64 {
                continue;
            }
            let cand = LagScore {
                lag: lag as u8,
                num: 3 * fast[lag] as u64 + errors[lag] as u64,
                n,
            };
            if count < K {
                let mut pos = count;
                while pos > 0 && LagScore::better(&cand, &out[pos - 1]) {
                    out[pos] = out[pos - 1];
                    pos -= 1;
                }
                out[pos] = cand;
                count += 1;
            } else if LagScore::better(&cand, &out[K - 1]) {
                let mut pos = K - 1;
                while pos > 0 && LagScore::better(&cand, &out[pos - 1]) {
                    out[pos] = out[pos - 1];
                    pos -= 1;
                }
                out[pos] = cand;
            }
        }
        if out[0].lag == 0 {
            return out;
        }
        let best = out[0];
        for k in 1..K {
            if out[k].lag == 0 {
                break;
            }
            let ok = (out[k].num as u128) * 4 * (best.n as u128)
                < (out[k].n as u128) * (5 * best.num as u128 + 4 * best.n as u128);
            if !ok {
                for slot in out.iter_mut().skip(k) {
                    *slot = LagScore::default();
                }
                break;
            }
        }
        out
    }

    /// Fold the previous byte's pending observation into the universal lag
    /// scores. Only already-decoded pixels are read; the decoder has written
    /// the pending byte before the next `start_byte`. The number of valid
    /// samples for lag q is deterministic from the image size, so only error
    /// counts need storage.
    #[inline]
    fn observe_pending(&mut self, img: &ImageData) {
        if !self.has_pending {
            return;
        }
        self.has_pending = false;
        let x = self.pending_x as usize;
        let y = self.pending_y as usize;
        let c = self.pending_c as usize;
        let ch = img.channels as usize;
        let w = img.width as usize;
        let stride = w * ch;
        if ch == 0 {
            return;
        }
        let samples = &img.samples;
        debug_assert!(samples.len() >= img.expected_samples());
        let ptr = samples.as_ptr();
        let actual = self.pending_byte as u32;
        let pix = y * stride + x * ch + c;
        let v13 = self.tuning.format_version >= 13;
        if y == 0 {
            if v13 && x > 0 {
                let left = unsafe { (*ptr.add(pix - ch) & 0xff) as u32 };
                let hdiff = actual.wrapping_sub(left) as u8;
                let lane = x * ch + c;
                if lane < self.row_diff_lanes {
                    self.row_diff_hist[lane * 64] = hdiff;
                }
            }
            return;
        }
        let up_idx = pix - stride;
        // SAFETY: every index below is inside the decoded image: y >= 1 and
        // the lag loops stay within the rows/columns above and to the left
        // of (x, y); up_idx is inside row y - 1.
        let up = unsafe { (*ptr.add(up_idx) & 0xff) as u32 };
        let v_cur = actual.wrapping_sub(up) as u8;
        if x == 0 {
            // Seed column 0's vertical delta even though scoring is skipped.
            self.col_v[c][0] = v_cur;
            self.col_v[c][64] = v_cur;
            return;
        }
        let left = unsafe { (*ptr.add(pix - ch) & 0xff) as u32 };
        let qmax = y.min(REF_LAGS);
        let pmax = x.min(REF_LAGS);
        if v13 {
            let left_diff = actual.wrapping_sub(left) & 0xff;
            let row_prefix = &mut self.row_prefix[c][1..=qmax];
            self.row_prefix_n[c] = self.row_prefix_n[c].wrapping_add(1);
            let lane = x * ch + c;
            if lane < self.row_diff_lanes {
                let base = lane * 64;
                let ys = y & 63;
                let lh = left_diff as u8;
                let (p_lo, p_hi) = row_prefix.split_at_mut(ys);
                let (h_lo, h_hi) = self.row_diff_hist[base..base + 64].split_at_mut(ys);
                for (e, &h) in p_lo.iter_mut().zip(h_lo.iter().rev()) {
                    *e += (left_diff != h as u32) as u32 * 16;
                }
                for (e, &h) in p_hi.iter_mut().zip(h_hi.iter().rev()) {
                    *e += (left_diff != h as u32) as u32 * 16;
                }
                h_hi[0] = lh;
            } else {
                let mut rp = row_prefix.as_mut_ptr();
                let mut ri = pix;
                let mut done = 0usize;
                macro_rules! row_at {
                    ($ri:expr, $ep:expr) => {{
                        let ri = $ri;
                        let (r, rl) = unsafe {
                            (
                                (*ptr.add(ri) & 0xff) as u32,
                                (*ptr.add(ri - ch) & 0xff) as u32,
                            )
                        };
                        let pred = r.wrapping_sub(rl) & 0xff;
                        let inc = (left_diff != pred) as u32 * 16;
                        unsafe {
                            *$ep += inc;
                        }
                    }};
                }
                while done + 4 <= qmax {
                    let r0 = ri - stride;
                    let r1 = r0 - stride;
                    let r2 = r1 - stride;
                    let r3 = r2 - stride;
                    row_at!(r0, rp);
                    row_at!(r1, rp.add(1));
                    row_at!(r2, rp.add(2));
                    row_at!(r3, rp.add(3));
                    rp = unsafe { rp.add(4) };
                    ri = r3;
                    done += 4;
                }
                while done < qmax {
                    ri -= stride;
                    row_at!(ri, rp);
                    rp = unsafe { rp.add(1) };
                    done += 1;
                }
            }
            let up_diff = actual.wrapping_sub(up) & 0xff;
            let col_pending = &mut self.col_pending[c][1..=pmax];
            let mut cp = col_pending.as_mut_ptr();
            let mut hp = unsafe { self.col_v[c].as_ptr().add((x & 63) + 63) };
            let mut done = 0usize;
            macro_rules! col_at {
                ($vp:expr, $ep:expr) => {{
                    let pred = unsafe { *$vp as u32 };
                    let inc = (up_diff != pred) as u32 * 16;
                    unsafe {
                        *$ep = (*$ep).wrapping_add(inc);
                    }
                }};
            }
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                unsafe {
                    let actual_v = vdupq_n_u8(up_diff as u8);
                    let inc_mask = vdupq_n_u8(16);
                    while done + 16 <= pmax {
                        // Ascending lag order p..p+15 lives at descending
                        // mirrored addresses hp..hp-15; reverse the loaded
                        // block to line the lanes up with col_pending.
                        let v = vld1q_u8(hp.sub(15));
                        let reversed = vrev64q_u8(v);
                        let ordered = vextq_u8(reversed, reversed, 8);
                        let eq = vceqq_u8(ordered, actual_v);
                        let inc = vandq_u8(vmvnq_u8(eq), inc_mask);
                        let lo16 = vmovl_u8(vget_low_u8(inc));
                        let hi16 = vmovl_u8(vget_high_u8(inc));
                        let a0 = vaddw_u16(vld1q_u32(cp.add(done)), vget_low_u16(lo16));
                        let a1 = vaddw_u16(vld1q_u32(cp.add(done + 4)), vget_high_u16(lo16));
                        let a2 = vaddw_u16(vld1q_u32(cp.add(done + 8)), vget_low_u16(hi16));
                        let a3 = vaddw_u16(vld1q_u32(cp.add(done + 12)), vget_high_u16(hi16));
                        vst1q_u32(cp.add(done), a0);
                        vst1q_u32(cp.add(done + 4), a1);
                        vst1q_u32(cp.add(done + 8), a2);
                        vst1q_u32(cp.add(done + 12), a3);
                        hp = hp.sub(16);
                        done += 16;
                    }
                }
            }
            while done + 4 <= pmax {
                col_at!(hp, cp.add(done));
                col_at!(hp.sub(1), cp.add(done + 1));
                col_at!(hp.sub(2), cp.add(done + 2));
                col_at!(hp.sub(3), cp.add(done + 3));
                hp = unsafe { hp.sub(4) };
                done += 4;
            }
            while done < pmax {
                col_at!(hp, cp.add(done));
                hp = unsafe { hp.sub(1) };
                done += 1;
            }
        } else {
            let row_err = &mut self.row_err[c][1..=qmax];
            let mut ri = pix;
            for e in row_err.iter_mut() {
                ri -= stride;
                let (r, rl) = unsafe {
                    (
                        (*ptr.add(ri) & 0xff) as u32,
                        (*ptr.add(ri - ch) & 0xff) as u32,
                    )
                };
                let pred = (r.wrapping_add(left).wrapping_sub(rl)) & 0xff;
                *e += (actual != pred) as u32;
            }
            let up_diff = actual.wrapping_sub(up) & 0xff;
            let col_err = &mut self.col_err[c][1..=pmax];
            let mut hp = unsafe { self.col_v[c].as_ptr().add((x & 63) + 63) };
            for e in col_err.iter_mut() {
                let pred = unsafe { *hp as u32 };
                *e += (up_diff != pred) as u32;
                hp = unsafe { hp.sub(1) };
            }
        }
        let idx = x & 63;
        let lane = &mut self.col_v[c];
        lane[idx] = v_cur;
        lane[idx + 64] = v_cur;
    }

    /// v16 R08: insert a promoted strong-row lag second into every channel's
    /// next-row ranking, keeping old order after it and evicting the fourth.
    fn promote_strong_lag(&mut self, channels: usize) {
        let q = self.strong_q;
        if q == 0 {
            return;
        }
        let nch = channels.min(4);
        for cc in 0..nch {
            let top = self.row_best[cc][0].lag;
            if top == q {
                continue;
            }
            let mut new = [LagScore::default(); 4];
            let mut count = 0usize;
            if top != 0 {
                new[0] = LagScore {
                    lag: top,
                    num: 1,
                    n: 1,
                };
                count = 1;
            }
            new[count] = LagScore {
                lag: q,
                num: 1,
                n: 1,
            };
            count += 1;
            for k in 0..4 {
                let lag = self.row_best[cc][k].lag;
                if lag == 0 || lag == q || lag == top {
                    continue;
                }
                if new[..count].iter().any(|e| e.lag == lag) {
                    continue;
                }
                if count < 4 {
                    new[count] = LagScore {
                        lag,
                        num: 1,
                        n: 1,
                    };
                    count += 1;
                }
            }
            self.row_best[cc] = new;
        }
    }

    /// R21: fold the completed row's prefix mismatch sums into the decaying
    /// global row scores at row start, matching the legacy recurrence.
    fn fold_row_scores(&mut self, rows_done: usize) {
        if self.tuning.format_version >= 16 {
            self.strong_q = 0;
            let qmax = rows_done.saturating_sub(1).min(REF_LAGS);
            if qmax > 0 {
                let mut best_q = [0u8; 4];
                let mut counts = [0u8; REF_LAGS + 1];
                for cc in 0..4 {
                    let n = self.row_prefix_n[cc];
                    if n < 32 {
                        continue;
                    }
                    let mut bq = 0usize;
                    let mut bc = u32::MAX;
                    for q in 1..=qmax {
                        let cost = self.row_prefix[cc][q];
                        if cost < bc {
                            bc = cost;
                            bq = q;
                        }
                    }
                    if bq != 0 && bc as u64 <= n as u64 {
                        best_q[cc] = bq as u8;
                        counts[bq] += 1;
                    }
                }
                let mut strong = 0u8;
                let mut best_count = 0u8;
                for q in 1..=qmax {
                    if counts[q] > best_count {
                        best_count = counts[q];
                        strong = q as u8;
                    }
                }
                if best_count >= 2 {
                    self.strong_q = strong;
                }
            }
        }
        for cc in 0..4 {
            for lag in 1..=REF_LAGS {
                let t = self.row_prefix[cc][lag] as u64;
                self.row_err[cc][lag] =
                    (((self.row_err[cc][lag] as u64 + t) * 255) >> 8) as u32;
                self.row_fast[cc][lag] =
                    (((self.row_fast[cc][lag] as u64 + t) * 15) >> 4) as u32;
                self.row_prefix[cc][lag] = 0;
            }
            self.row_prefix_n[cc] = 0;
        }
    }

    /// R21: re-rank the top four row lags from the current-row decoded prefix
    /// score `3*prefix_fast + global_slow` at 16-pixel checkpoints. Applies
    /// the R19 1/16 incumbent margin and rebuilds the primary lag's causal
    /// modular DC history from the decoded row before switching.
    /// v16 R01: replay up to the last eight decoded modular deltas of the
    /// current row/channel against row `y - q`.
    fn replay_dc(&mut self, img: &ImageData, c: usize, y: usize, q: usize, x_end: usize) {
        self.dc[c].reset();
        if q == 0 || q > y || x_end == 0 {
            return;
        }
        let ch = img.channels as usize;
        let w = img.width as usize;
        let stride = w * ch;
        let n = x_end.min(8);
        let samples = &img.samples;
        for k in (1..=n).rev() {
            let xi = x_end - k;
            let actual = (samples[y * stride + xi * ch + c] & 0xff) as u8;
            let refv = (samples[(y - q) * stride + xi * ch + c] & 0xff) as u8;
            self.dc[c].push(actual.wrapping_sub(refv));
        }
    }

    /// v16 R03: probe and insert the normalized row fingerprint at x=4,c=0.
    /// v17 R01 adds a separate delayed 1024-bucket two-way directory keyed by
    /// the joint stored H at x=5..12 and queried at x=13,c=0.
    fn row_dir_probe(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        if self.tuning.format_version < 16 || c != 0 {
            return;
        }
        if x == 0 {
            self.dir_valid = false;
            self.dir_enabled = [false; 4];
            self.dir_mask = [0; 4];
            self.dir_cur_ok = false;
            if self.tuning.format_version >= 17 {
                self.dir2_q = 0;
                self.dir2_active = false;
                self.dir2_miss = 0;
                self.dir2_cur_ok = false;
                self.dir2_col_miss = false;
                self.r05_stable = [0; 4];
                self.r05_recent = [0; 4];
                self.r05_recent_n = [0; 4];
                self.r05_stable_seen = [0; 4];
                self.r05_diff_prev = [false; 4];
                self.r05_until = [0; 4];
            }
            return;
        }
        if (x != 4 && x != 13) || self.channel_planar {
            return;
        }
        let ch = img.channels as usize;
        if ch == 0 || ch > 4 {
            return;
        }
        let nch = ch.min(4);
        let stride = img.width as usize * ch;
        let samples = &img.samples;
        if samples.len() < (y + 1) * stride {
            return;
        }
        if x == 13 && self.tuning.format_version >= 17 && img.width >= 14 {
            let mut tag = 0x811c_9dc5u32;
            for xi in 5..=12usize {
                for cc in 0..nch {
                    let cur = (samples[y * stride + xi * ch + cc] & 0xff) as u8;
                    let left = (samples[y * stride + (xi - 1) * ch + cc] & 0xff) as u8;
                    tag = (tag ^ cur.wrapping_sub(left) as u32).wrapping_mul(0x0100_0193);
                }
            }
            let h = tag.wrapping_mul(0x9E37_79B1);
            let bin = (((h ^ (h >> 16)) as usize) & 1023) * 2;
            let mut best_row = 0usize;
            let mut best_age = u32::MAX;
            for way in 0..2usize {
                let e = self.row_dir2[bin + way];
                if e.row == 0 || e.tag != tag {
                    continue;
                }
                let row = (e.row - 1) as usize;
                if row >= y {
                    continue;
                }
                let age = y - row;
                if age < 1 || age > 128 || age as u32 >= best_age {
                    continue;
                }
                let mut ok = true;
                'verify: for xi in 5..=12usize {
                    for cc in 0..nch {
                        let cur = (samples[y * stride + xi * ch + cc] & 0xff) as u8;
                        let left =
                            (samples[y * stride + (xi - 1) * ch + cc] & 0xff) as u8;
                        let r = (samples[row * stride + xi * ch + cc] & 0xff) as u8;
                        let rl = (samples[row * stride + (xi - 1) * ch + cc] & 0xff)
                            as u8;
                        if cur.wrapping_sub(left) != r.wrapping_sub(rl) {
                            ok = false;
                            break 'verify;
                        }
                    }
                }
                if ok {
                    best_row = row;
                    best_age = age as u32;
                }
            }
            if best_row != 0 || (best_row == 0 && best_age != u32::MAX) {
                self.dir2_q = best_age as u8;
                self.dir2_active = true;
                self.dir2_miss = 0;
                self.dir2_col_miss = false;
            } else {
                self.dir2_q = 0;
                self.dir2_active = false;
                self.dir2_miss = 0;
                self.dir2_col_miss = false;
            }
            let entry = RowDirEntry {
                tag,
                row: (y as u32).wrapping_add(1),
            };
            let w0 = self.row_dir2[bin];
            let w1 = self.row_dir2[bin + 1];
            if w0.row != 0 && w0.tag == tag {
                self.row_dir2[bin] = entry;
            } else if w1.row != 0 && w1.tag == tag {
                self.row_dir2[bin + 1] = entry;
            } else if w1.row == 0 {
                self.row_dir2[bin + 1] = entry;
            } else if w0.row == 0 || w0.row <= w1.row {
                self.row_dir2[bin] = entry;
            } else {
                self.row_dir2[bin + 1] = entry;
            }
            return;
        }
        if x != 4 {
            return;
        }
        let mut hcur = [[0u8; 3]; 4];
        for cc in 0..nch {
            for xi in 1..=3 {
                let cur = (samples[y * stride + xi * ch + cc] & 0xff) as u8;
                let left = (samples[y * stride + (xi - 1) * ch + cc] & 0xff) as u8;
                hcur[cc][xi - 1] = cur.wrapping_sub(left);
            }
        }
        let last = nch - 1;
        let tag = (hcur[0][0] as u32)
            | ((hcur[0][1] as u32) << 8)
            | ((hcur[0][2] as u32) << 16)
            | ((hcur[last][0] as u32) << 24);
        let h = tag.wrapping_mul(0x9E37_79B1);
        let bin = ((h ^ (h >> 16)) as usize) & 127;
        let entry = self.row_dir[bin];
        if entry.row != 0 && y >= 1 && entry.tag == tag {
            let row = (entry.row - 1) as usize;
            let age = y.saturating_sub(row);
            if age >= 1 && age <= 128 && row < y {
                let mut ok = true;
                'confirm: for cc in 0..nch {
                    for xi in 1..=3 {
                        let cur = (samples[y * stride + xi * ch + cc] & 0xff) as u8;
                        let left = (samples[y * stride + (xi - 1) * ch + cc] & 0xff) as u8;
                        let r = (samples[row * stride + xi * ch + cc] & 0xff) as u8;
                        let rl = (samples[row * stride + (xi - 1) * ch + cc] & 0xff) as u8;
                        if cur.wrapping_sub(left) != r.wrapping_sub(rl) {
                            ok = false;
                            break 'confirm;
                        }
                    }
                }
                if ok {
                    self.dir_q = age as u8;
                    self.dir_valid = true;
                    self.dir_enabled = [false; 4];
                    self.dir_mask = [0; 4];
                    for cc in 0..nch {
                        self.dir_enabled[cc] = true;
                    }
                }
            }
        }
        self.row_dir[bin] = RowDirEntry {
            tag,
            row: (y as u32).wrapping_add(1),
        };
    }

    /// v16 R01: nominate a unique clean row period from the first three
    /// internal H of every channel at x=4, and cancel after three consecutive
    /// joint misses.
    #[inline]
    fn early_row_nomination(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        if c != 0 || y == 0 || x < 4 || c >= img.channels as usize {
            return;
        }
        let nch = (img.channels as usize).min(4);
        let ch = img.channels as usize;
        let stride = img.width as usize * ch;
        if x == 4 {
            let qmax = y.min(REF_LAGS);
            if qmax == 0 || img.width < 4 {
                return;
            }
            let samples = &img.samples;
            let mut hs = [0u8; 3];
            for xi in 1..4 {
                let cur = (samples[y * stride + xi * ch] & 0xff) as u8;
                let left = (samples[y * stride + (xi - 1) * ch] & 0xff) as u8;
                hs[xi - 1] = cur.wrapping_sub(left);
            }
            if hs[0] == hs[1] && hs[1] == hs[2] {
                return;
            }
            for cc in 0..nch {
                if self.row_prefix_n[cc] == 0 {
                    return;
                }
            }
            let mut found = 0u8;
            for q in 1..=qmax {
                let mut ok = true;
                for cc in 0..nch {
                    if self.row_prefix[cc][q] != 0 {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    if found != 0 {
                        return;
                    }
                    found = q as u8;
                }
            }
            if found == 0 {
                return;
            }
            let q = found;
            for cc in 0..nch {
                self.nom_prev[cc] = self.row_best[cc];
                let mut new = [LagScore::default(); 4];
                new[0] = LagScore {
                    lag: q,
                    num: 1,
                    n: 1,
                };
                let mut count = 1usize;
                for k in 0..4 {
                    let lag = self.row_best[cc][k].lag;
                    if lag == 0 || lag == q {
                        continue;
                    }
                    if new[..count].iter().any(|e| e.lag == lag) {
                        continue;
                    }
                    if count < 4 {
                        new[count] = LagScore {
                            lag,
                            num: 1,
                            n: 1,
                        };
                        count += 1;
                    }
                }
                self.row_best[cc] = new;
                self.replay_dc(img, cc, y, q as usize, 4);
            }
            self.nom_active = true;
            self.nom_q = q;
            self.nom_miss = 0;
            return;
        }
        if x >= 5 && self.nom_active {
            let px = x - 1;
            let q = self.nom_q as usize;
            if q == 0 || q > y {
                self.nom_active = false;
                self.nom_miss = 0;
                return;
            }
            let samples = &img.samples;
            let mut miss = false;
            for cc in 0..nch {
                let cur = (samples[y * stride + px * ch + cc] & 0xff) as u8;
                let left = (samples[y * stride + (px - 1) * ch + cc] & 0xff) as u8;
                let r = (samples[(y - q) * stride + px * ch + cc] & 0xff) as u8;
                let rl = (samples[(y - q) * stride + (px - 1) * ch + cc] & 0xff) as u8;
                if cur.wrapping_sub(left) != r.wrapping_sub(rl) {
                    miss = true;
                    break;
                }
            }
            if miss {
                self.nom_miss = self.nom_miss.saturating_add(1);
                if self.nom_miss >= 3 {
                    for cc in 0..nch {
                        self.row_best[cc] = self.nom_prev[cc];
                        let oq = self.row_best[cc][0].lag as usize;
                        self.replay_dc(img, cc, y, oq, x);
                    }
                    self.nom_active = false;
                    self.nom_miss = 0;
                }
            } else {
                self.nom_miss = 0;
            }
        }
    }

    fn revalidate_row(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        if self.tuning.format_version >= 16 {
            self.early_row_nomination(img, x, y, c);
        }
        if self.tuning.format_version < 13
            || x < 16
            || x > 240
            || x & 15 != 0
            || y == 0
            || c >= 4
            || c >= img.channels as usize
        {
            return;
        }
        let n_prefix = self.row_prefix_n[c] as u64;
        if n_prefix == 0 {
            return;
        }
        let qmax = y.min(REF_LAGS);
        let prefix = &self.row_prefix[c];
        let slow = &self.row_slow_fp[c];
        // Rank entries are proportional to `3*prefix_fast + global_slow`;
        // 2^20 fixed-point scaling is common to all candidate lags.
        let mut top_q = [0u8; 4];
        let mut top_rank = [u64::MAX; 4];
        let mut count = 0usize;
        for q in 1..=qmax {
            let rank = 3u64
                .saturating_mul(prefix[q] as u64)
                .saturating_mul(1 << 20)
                .saturating_add(slow[q].saturating_mul(n_prefix));
            let cq = q as u8;
            let better = |r: u64, qq: u8, br: u64, bq: u8| {
                r < br || (r == br && qq < bq)
            };
            if count < 4 {
                let mut pos = count;
                while pos > 0 && better(rank, cq, top_rank[pos - 1], top_q[pos - 1]) {
                    top_q[pos] = top_q[pos - 1];
                    top_rank[pos] = top_rank[pos - 1];
                    pos -= 1;
                }
                top_q[pos] = cq;
                top_rank[pos] = rank;
                count += 1;
            } else if better(rank, cq, top_rank[3], top_q[3]) {
                let mut pos = 3;
                while pos > 0 && better(rank, cq, top_rank[pos - 1], top_q[pos - 1]) {
                    top_q[pos] = top_q[pos - 1];
                    top_rank[pos] = top_rank[pos - 1];
                    pos -= 1;
                }
                top_q[pos] = cq;
                top_rank[pos] = rank;
            }
        }
        if count == 0 || top_q[0] == 0 {
            return;
        }
        let inc_q = self.row_best[c][0].lag;
        if inc_q == top_q[0] {
            return;
        }
        // Only trust a prefix revalidation when the challenger predicts the
        // decoded current row exactly and the incumbent is clearly failing the
        // prefix; photos keep their slow global ranking untouched.
        if prefix[top_q[0] as usize] != 0 {
            return;
        }
        if inc_q != 0 && (inc_q as usize) <= qmax {
            if (prefix[inc_q as usize] as u64) < n_prefix.saturating_mul(14) {
                return;
            }
        }
        // Keep the 1.25x candidate envelope used by pick_lags.
        let best_rank = top_rank[0];
        let mut keep = 1usize;
        for k in 1..count {
            let ok = (top_rank[k] as u128) * 4 < 5u128 * best_rank as u128;
            if !ok {
                break;
            }
            keep += 1;
        }
        if keep < 4 {
            for k in keep..4 {
                top_q[k] = 0;
            }
        }
        let mut adopt = true;
        if inc_q != 0 && inc_q != top_q[0] && (inc_q as usize) <= qmax {
            let inc_rank = 3u64
                .saturating_mul(prefix[inc_q as usize] as u64)
                .saturating_mul(1 << 20)
                .saturating_add(slow[inc_q as usize].saturating_mul(n_prefix));
            // R19 hysteresis: retain the incumbent unless the challenger is at
            // least 1/16 better.
            if (top_rank[0] as u128) * 16 >= (inc_rank as u128) * 15 {
                adopt = false;
            }
        }
        if !adopt {
            return;
        }
        let changed_primary = inc_q != top_q[0];
        if changed_primary && self.tuning.format_version >= 16 {
            self.nom_active = false;
            self.nom_miss = 0;
        }
        for k in 0..4 {
            self.row_best[c][k] = if top_q[k] == 0 {
                LagScore::default()
            } else {
                LagScore {
                    lag: top_q[k],
                    num: 1,
                    n: 1,
                }
            };
        }
        if changed_primary && top_q[0] != 0 {
            // Preserve the new lag's modular DC history causally by rebuilding
            // its latest/mode ring from the decoded prefix pixels.
            let q = top_q[0] as usize;
            let ch = img.channels as usize;
            let w = img.width as usize;
            let stride = w * ch;
            let n = x.min(8);
            let samples = &img.samples;
            self.dc[c].reset();
            for k in (1..=n).rev() {
                let xi = x - k;
                let actual = (samples[y * stride + xi * ch + c] & 0xff) as u8;
                let refv = (samples[(y - q) * stride + xi * ch + c] & 0xff) as u8;
                self.dc[c].push(actual.wrapping_sub(refv));
            }
        }
    }

    /// Recompute the best lag for each channel from the observations folded in
    /// so far. At the start of row `rows_done` the row scores cover rows
    /// 0..rows_done and the column scores cover rows 0..rows_done.
    fn update_best(&mut self, img: &ImageData, w: usize, rows_done: usize) {
        // Flush the previous byte's pending observation before consuming the
        // batched column increments at this row boundary.
        self.observe_pending(img);
        let row_fixed = w.saturating_sub(1) as u64;
        let col_fixed = rows_done.saturating_sub(1) as u64;
        let nch = (img.channels as usize).min(4);
        for c in 0..nch {
            if self.tuning.format_version >= 13 {
                for lag in 1..=REF_LAGS {
                    let pend = self.col_pending[c][lag];
                    self.col_pending[c][lag] = 0;
                    self.col_err[c][lag] =
                        self.col_err[c][lag].wrapping_add(pend);
                    self.col_fast[c][lag] =
                        self.col_fast[c][lag].wrapping_add(pend);
                    let q = lag as u64;
                    if rows_done as u64 > q {
                        let n = row_fixed * (rows_done as u64 - q);
                        self.row_slow_fp[c][lag] = if n >= REF_MIN_SAMPLES as u64 {
                            ((self.row_err[c][lag] as u64) << 20) / n
                        } else {
                            0
                        };
                    } else {
                        self.row_slow_fp[c][lag] = 0;
                    }
                    self.col_fast[c][lag] = (self.col_fast[c][lag] * 15) >> 4;
                    self.col_err[c][lag] = (self.col_err[c][lag] * 255) >> 8;
                }
            }
            self.row_best[c] = Self::pick_lags::<4>(
                &self.row_err[c],
                &self.row_fast[c],
                row_fixed,
                rows_done as u64,
            );
            self.col_best[c] = Self::pick_lags::<3>(
                &self.col_err[c],
                &self.col_fast[c],
                col_fixed,
                w as u64,
            );
        }
        if self.tuning.format_version >= 13 {
            self.search_shift_reference(img, w, rows_done);
        }
    }

    /// R11: at row start score each of the top-four row lags on the completed
    /// previous row over shifts `-16..=16`, comparing circular horizontal
    /// modular first differences. The best `(q, s)` is purely causal.
    fn search_shift_reference(&mut self, img: &ImageData, w: usize, rows_done: usize) {
        for c in 0..4 {
            self.shift_q[c] = 0;
            self.shift_s[c] = 0;
            self.shift_off[c] = 0;
            if self.tuning.format_version >= 14 {
                self.v30_q[c] = 0;
                self.v30_dx[c] = 0;
                self.v30_off[c] = 0;
                self.v31_q[c] = 0;
                self.v31_s[c] = 0;
                self.v31_off[c] = 0;
            }
        }
        let n_spans = (w + 63) / 64;
        if self.tuning.format_version >= 15 && n_spans > 0 {
            if self.tile_rot.len() < 4 * n_spans {
                self.tile_rot.resize(4 * n_spans, i8::MIN);
            }
            self.tile_rot[..4 * n_spans].fill(i8::MIN);
        }
        if w == 0 || rows_done < 2 {
            return;
        }
        let channels = img.channels as usize;
        let y = rows_done; // current row; previous row is y - 1
        let stride = w * channels;
        if self.shift_prev.len() < w {
            self.shift_prev.resize(w, 0);
            self.shift_ref.resize(2 * w, 0);
        }
        let samples = &img.samples;
        let ptr = samples.as_ptr();
        if self.tuning.format_version >= 15 {
            let nch = channels.min(4);
            if self.tile_hprev.len() < nch * w {
                self.tile_hprev.resize(nch * w, 0);
            }
            for c in 0..nch {
                for span in 0..n_spans {
                    let s0 = span * 64;
                    let t = (w - s0).min(64);
                    let idx_sp = c * n_spans + span;
                    if t < 8 {
                        continue;
                    }
                    let mut h2 = [0u8; 128];
                    let mut any_diff = false;
                    unsafe {
                        let row1 = ptr.add((y - 1) * stride + c);
                        let row2 = ptr.add((y - 2) * stride + c);
                        let mut last1 = (*row1.add((s0 + t - 1) * channels) & 0xff) as u8;
                        let mut last2 = (*row2.add((s0 + t - 1) * channels) & 0xff) as u8;
                        let hp = self.tile_hprev.as_mut_ptr().add(c * w + s0);
                        for i in 0..t {
                            let p1 = (*row1.add((s0 + i) * channels) & 0xff) as u8;
                            let p2 = (*row2.add((s0 + i) * channels) & 0xff) as u8;
                            let d1 = p1.wrapping_sub(last1);
                            let d2 = p2.wrapping_sub(last2);
                            *hp.add(i) = d1;
                            h2[i] = d2;
                            any_diff |= d1 != 0 || d2 != 0;
                            last1 = p1;
                            last2 = p2;
                        }
                        for i in 0..t {
                            h2[t + i] = h2[i];
                        }
                    }
                    if !any_diff {
                        continue;
                    }
                    let hp = &self.tile_hprev[c * w + s0..c * w + s0 + t];
                    let hp8 = unsafe {
                        (hp.as_ptr() as *const u64).read_unaligned()
                    };
                    let mut found = false;
                    let mut best_err = u32::MAX;
                    let mut best_abs = i32::MAX;
                    let mut best_s = 0i32;
                    for r in 0..t {
                        // Fast 7/8 exact check on the first eight first
                        // differences using packed little-endian bytes.
                        let b = unsafe {
                            (h2.as_ptr().add(r) as *const u64).read_unaligned()
                        };
                        let x = hp8 ^ b;
                        let nz = (((x & 0x7f7f_7f7f_7f7f_7f7f)
                            .wrapping_add(0x7f7f_7f7f_7f7f_7f7f))
                            | x)
                            & 0x8080_8080_8080_8080;
                        if nz.count_ones() > 1 {
                            continue;
                        }
                        let err = unsafe {
                            mismatch_count_ptr(hp.as_ptr(), h2.as_ptr().add(r), t)
                        };
                        if err * 8 > t as u32 {
                            continue;
                        }
                        let s = if r <= t / 2 {
                            r as i32
                        } else {
                            r as i32 - t as i32
                        };
                        let abs_s = s.abs();
                        if !found
                            || err < best_err
                            || (err == best_err
                                && (abs_s < best_abs || (abs_s == best_abs && s < best_s)))
                        {
                            found = true;
                            best_err = err;
                            best_abs = abs_s;
                            best_s = s;
                        }
                    }
                    if found {
                        self.tile_rot[idx_sp] = best_s as i8;
                    }
                }
            }
        }
        let mut starts = [0usize; 33];
        for (idx, start) in starts.iter_mut().enumerate() {
            let s = idx as i32 - 16;
            *start = s.rem_euclid(w as i32) as usize;
        }
        for c in 0..channels.min(4) {
            // Horizontal modular first differences of row y-1.
            let prev_base = (y - 1) * stride + c;
            unsafe {
                let row = ptr.add(prev_base);
                let out = self.shift_prev.as_mut_ptr();
                let mut last = (*row.add((w - 1) * channels) & 0xff) as u8;
                let mut p = row;
                for x in 0..w {
                    let cur = (*p & 0xff) as u8;
                    *out.add(x) = cur.wrapping_sub(last);
                    last = cur;
                    p = p.add(channels);
                }
            }
            let mut best_cost = u32::MAX;
            let mut best_abs = i32::MAX;
            let mut best_s = 0i32;
            let mut best_q = 0u8;
            let inc_q = self.shift_inc_q[c];
            let inc_s = self.shift_inc_s[c];
            let mut inc_cost = u32::MAX;
            for k in 0..4 {
                let q = self.row_best[c][k].lag;
                if q == 0 || q as usize >= y {
                    continue;
                }
                // Circular first differences of the reference row y-1-q,
                // duplicated so a shift becomes one contiguous slice.
                let ref_base = (y - 1 - q as usize) * stride + c;
                unsafe {
                    let row = ptr.add(ref_base);
                    let out = self.shift_ref.as_mut_ptr();
                    let mut last = (*row.add((w - 1) * channels) & 0xff) as u8;
                    let mut p = row;
                    for x in 0..w {
                        let cur = (*p & 0xff) as u8;
                        let d = cur.wrapping_sub(last);
                        *out.add(x) = d;
                        *out.add(x + w) = d;
                        last = cur;
                        p = p.add(channels);
                    }
                }
                let aptr = self.shift_prev.as_ptr();
                let bptr = self.shift_ref.as_ptr();
                for (idx, &start) in starts.iter().enumerate() {
                    let s = idx as i32 - 16;
                    let is_inc = q == inc_q && s == inc_s;
                    let limit = if is_inc {
                        if best_cost == u32::MAX {
                            u32::MAX
                        } else {
                            ((best_cost as u64 * 16) / 15) as u32
                        }
                    } else {
                        best_cost
                    };
                    let cost = if limit != u32::MAX && limit * 2 < w as u32 {
                        unsafe { mismatch_count_ptr_limit(aptr, bptr.add(start), w, limit) }
                    } else {
                        unsafe { mismatch_count_ptr(aptr, bptr.add(start), w) }
                    };
                    if is_inc {
                        inc_cost = cost;
                    }
                    let abs_s = s.abs();
                    if cand_better(cost, abs_s, q, s, best_cost, best_abs, best_q, best_s) {
                        best_cost = cost;
                        best_abs = abs_s;
                        best_s = s;
                        best_q = q;
                    }
                }
            }
            // R19 hysteresis: after >=32 samples retain the incumbent unless
            // the challenger is at least 1/16 better.
            let mut chosen_q = best_q;
            let mut chosen_s = best_s;
            let mut chosen_cost = best_cost;
            if inc_q != 0 && w.saturating_sub(1) >= 32 {
                if inc_cost == u32::MAX && (inc_q as usize) < y {
                    inc_cost = self.shift_inc_cost[c];
                }
                let zero_tie = best_cost == inc_cost && best_s == 0 && inc_s != 0;
                if best_q != 0
                    && inc_cost != u32::MAX
                    && !zero_tie
                    && (best_cost as u64) * 16 >= (inc_cost as u64) * 15
                {
                    chosen_q = inc_q;
                    chosen_s = inc_s;
                    chosen_cost = inc_cost;
                }
            }
            if chosen_q != 0 && chosen_cost * 4 <= w as u32 {
                self.shift_q[c] = chosen_q;
                self.shift_s[c] = chosen_s;
                self.shift_off[c] = chosen_s.rem_euclid(w as i32) as usize;
                self.shift_inc_q[c] = chosen_q;
                self.shift_inc_s[c] = chosen_s;
                self.shift_inc_cost[c] = chosen_cost;
            } else {
                self.shift_q[c] = 0;
                self.shift_s[c] = 0;
                self.shift_off[c] = 0;
                self.shift_inc_q[c] = 0;
                self.shift_inc_s[c] = 0;
            }
        }
        if self.tuning.format_version >= 14 && rows_done >= 3 {
            if self.vert_prev.len() < w {
                self.vert_prev.resize(w, 0);
            }
            if self.vert_ref.len() < 2 * w + 16 {
                self.vert_ref.resize(2 * w + 16, 0);
            }
            let y = rows_done;
            for c in 0..channels.min(4) {
                // Vertical residual row y-1: P(y-1,x) - P(y-2,x).
                let row_a = unsafe { ptr.add((y - 1) * stride + c) };
                let row_b = unsafe { ptr.add((y - 2) * stride + c) };
                let out = self.vert_prev.as_mut_ptr();
                unsafe {
                    let mut pa = row_a;
                    let mut pb = row_b;
                    for x in 0..w {
                        let cur = (*pa & 0xff) as u8;
                        let up = (*pb & 0xff) as u8;
                        *out.add(x) = cur.wrapping_sub(up);
                        pa = pa.add(channels);
                        pb = pb.add(channels);
                    }
                }
                let inc_q = self.v30_inc_q[c];
                let inc_dx = self.v30_inc_dx[c];
                let mut inc_cost = u32::MAX;
                let mut best_cost = u32::MAX;
                let mut best_abs = i32::MAX;
                let mut best_dx = 0i32;
                let mut best_q = 0u8;
                for q in 1..=12u8 {
                    if y < q as usize + 2 {
                        continue;
                    }
                    let rr = y - 1 - q as usize;
                    let ra = unsafe { ptr.add(rr * stride + c) };
                    let rb = unsafe { ptr.add((rr - 1) * stride + c) };
                    unsafe {
                        let out = self.vert_ref.as_mut_ptr();
                        let mut pa = ra;
                        let mut pb = rb;
                        for x in 0..w {
                            let cur = (*pa & 0xff) as u8;
                            let up = (*pb & 0xff) as u8;
                            let d = cur.wrapping_sub(up);
                            *out.add(x) = d;
                            *out.add(x + w) = d;
                            pa = pa.add(channels);
                            pb = pb.add(channels);
                        }
                        if w >= 16 {
                            for x in 0..16 {
                                let src = if x < w { x } else { x % w };
                                *out.add(2 * w + x) = *out.add(src);
                            }
                        }
                    }
                    let aptr = self.vert_prev.as_ptr();
                    let bptr = self.vert_ref.as_ptr();
                    for (idx, &start) in starts.iter().enumerate() {
                        let dx = idx as i32 - 16;
                        let is_inc = q == inc_q && dx == inc_dx;
                        if w >= 16 && !is_inc {
                            let m = prefix_matches16(aptr, unsafe { bptr.add(start) });
                            if m < 8 {
                                continue;
                            }
                        }
                        let limit = if is_inc {
                            if best_cost == u32::MAX {
                                u32::MAX
                            } else {
                                ((best_cost as u64 * 16) / 15) as u32
                            }
                        } else {
                            best_cost
                        };
                        let cost = if limit != u32::MAX && limit * 2 < w as u32 {
                            unsafe {
                                mismatch_count_ptr_limit(aptr, bptr.add(start), w, limit)
                            }
                        } else {
                            unsafe { mismatch_count_ptr(aptr, bptr.add(start), w) }
                        };
                        if is_inc {
                            inc_cost = cost;
                        }
                        let abs_s = dx.abs();
                        if cand_better(
                            cost, abs_s, q, dx, best_cost, best_abs, best_q, best_dx,
                        ) {
                            best_cost = cost;
                            best_abs = abs_s;
                            best_dx = dx;
                            best_q = q;
                        }
                    }
                }
                let mut chosen_q = best_q;
                let mut chosen_dx = best_dx;
                let mut chosen_cost = best_cost;
                if inc_q != 0 && w.saturating_sub(1) >= 32 {
                    if inc_cost == u32::MAX && inc_q as usize + 2 <= y {
                        inc_cost = self.v30_inc_cost[c];
                    }
                    let zero_tie = best_cost == inc_cost && best_dx == 0 && inc_dx != 0;
                    if best_q != 0
                        && inc_cost != u32::MAX
                        && !zero_tie
                        && (best_cost as u64) * 16 >= (inc_cost as u64) * 15
                    {
                        chosen_q = inc_q;
                        chosen_dx = inc_dx;
                        chosen_cost = inc_cost;
                    }
                }
                if chosen_q != 0 && (chosen_cost as u64) * 4 <= w as u64 {
                    self.v30_q[c] = chosen_q;
                    self.v30_dx[c] = chosen_dx;
                    self.v30_off[c] = chosen_dx.rem_euclid(w as i32) as usize;
                    self.v30_inc_q[c] = chosen_q;
                    self.v30_inc_dx[c] = chosen_dx;
                    self.v30_inc_cost[c] = chosen_cost;
                } else {
                    self.v30_q[c] = 0;
                    self.v30_dx[c] = 0;
                    self.v30_off[c] = 0;
                    self.v30_inc_q[c] = 0;
                    self.v30_inc_dx[c] = 0;
                    self.v30_inc_cost[c] = 0;
                }
                // R03: full-width shifted-Up residual reference for slot 31,
                // ranked on the top-four row lags with exact row mismatch cost.
                let inc_q = self.v31_inc_q[c];
                let inc_s = self.v31_inc_s[c];
                let mut inc_cost = u32::MAX;
                let mut best_cost = u32::MAX;
                let mut best_abs = i32::MAX;
                let mut best_s = 0i32;
                let mut best_q = 0u8;
                for k in 0..4 {
                    let q = self.row_best[c][k].lag;
                    if q == 0 || q as usize + 2 > y {
                        continue;
                    }
                    let rr = y - 1 - q as usize;
                    let ra = unsafe { ptr.add(rr * stride + c) };
                    let rb = unsafe { ptr.add((rr - 1) * stride + c) };
                    unsafe {
                        let out = self.vert_ref.as_mut_ptr();
                        let mut pa = ra;
                        let mut pb = rb;
                        for x in 0..w {
                            let cur = (*pa & 0xff) as u8;
                            let up = (*pb & 0xff) as u8;
                            let d = cur.wrapping_sub(up);
                            *out.add(x) = d;
                            *out.add(x + w) = d;
                            pa = pa.add(channels);
                            pb = pb.add(channels);
                        }
                        if w >= 16 {
                            for x in 0..16 {
                                let src = if x < w { x } else { x % w };
                                *out.add(2 * w + x) = *out.add(src);
                            }
                        }
                    }
                    let aptr = self.vert_prev.as_ptr();
                    let bptr = self.vert_ref.as_ptr();
                    if w > 4096 {
                        let cands = four_gram_shift_votes(
                            &self.vert_prev[..w],
                            &self.vert_ref[..w],
                            w,
                            0,
                        );
                        for r in cands {
                            let s = if r <= w / 2 {
                                r as i32
                            } else {
                                r as i32 - w as i32
                            };
                            let cost =
                                unsafe { mismatch_count_ptr(aptr, bptr.add(r), w) };
                            if q == inc_q && s == inc_s {
                                inc_cost = cost;
                            }
                            let abs_s = s.abs();
                            if cand_better(
                                cost, abs_s, q, s, best_cost, best_abs, best_q, best_s,
                            ) {
                                best_cost = cost;
                                best_abs = abs_s;
                                best_s = s;
                                best_q = q;
                            }
                        }
                    } else {
                        let half = w / 2;
                        for r in 0..w {
                            let s = if r <= half {
                                r as i32
                            } else {
                                r as i32 - w as i32
                            };
                            let is_inc = q == inc_q && s == inc_s;
                            if w >= 16 && !is_inc {
                                let m =
                                    prefix_matches16(aptr, unsafe { bptr.add(r) });
                                if m < 8 {
                                    continue;
                                }
                            }
                            let cost =
                                unsafe { mismatch_count_ptr(aptr, bptr.add(r), w) };
                            if is_inc {
                                inc_cost = cost;
                            }
                            let abs_s = s.abs();
                            if cand_better(
                                cost, abs_s, q, s, best_cost, best_abs, best_q, best_s,
                            ) {
                                best_cost = cost;
                                best_abs = abs_s;
                                best_s = s;
                                best_q = q;
                            }
                        }
                    }
                }
                let mut chosen_q = best_q;
                let mut chosen_s = best_s;
                let mut chosen_cost = best_cost;
                if inc_q != 0 && w.saturating_sub(1) >= 32 {
                    if inc_cost == u32::MAX && (inc_q as usize) + 2 <= y {
                        inc_cost = self.v31_inc_cost[c];
                    }
                    let zero_tie = best_cost == inc_cost && best_s == 0 && inc_s != 0;
                    if best_q != 0
                        && inc_cost != u32::MAX
                        && !zero_tie
                        && (best_cost as u64) * 16 >= (inc_cost as u64) * 15
                    {
                        chosen_q = inc_q;
                        chosen_s = inc_s;
                        chosen_cost = inc_cost;
                    }
                }
                if chosen_q != 0 && (chosen_cost as u64) * 4 <= w as u64 {
                    self.v31_q[c] = chosen_q;
                    self.v31_s[c] = chosen_s;
                    self.v31_off[c] = chosen_s.rem_euclid(w as i32) as usize;
                    self.v31_inc_q[c] = chosen_q;
                    self.v31_inc_s[c] = chosen_s;
                    self.v31_inc_cost[c] = chosen_cost;
                } else {
                    self.v31_q[c] = 0;
                    self.v31_s[c] = 0;
                    self.v31_off[c] = 0;
                    self.v31_inc_q[c] = 0;
                    self.v31_inc_s[c] = 0;
                    self.v31_inc_cost[c] = 0;
                }
            }
        }
    }

    #[inline(always)]
    fn stretch_p(&self, p: i32) -> i32 {
        debug_assert!((0..4096).contains(&p));
        // SAFETY: callers pass a 12-bit probability from a probability table.
        unsafe { *self.stretch_tbl.get_unchecked(p as usize) as i32 }
    }

    #[inline]
    #[inline(always)]
    fn indirect_on(&self) -> bool {
        self.indirect_on
    }

    #[inline]
    fn r19v_tag(h: [u8; 3]) -> u32 {
        (h[0] as u32) | ((h[1] as u32) << 8) | ((h[2] as u32) << 16)
    }

    /// v18 R19: fold the previous pixel's raw horizontal steps into the
    /// three-lane successor tables and conditional pause frequencies.
    fn r19v_update(&mut self, img: &ImageData, x: usize, y: usize) {
        if self.r19v_table.is_empty() {
            return;
        }
        let px = x - 1;
        let w = img.width as usize;
        let ch = img.channels as usize;
        let row = y * w * ch;
        let ptr = img.samples.as_ptr();
        let raw_at = |xi: usize| -> [u8; 3] {
            let idx = row + xi * ch;
            let s0 = unsafe { (*ptr.add(idx) & 0xff) as u8 };
            let s1 = unsafe { (*ptr.add(idx + 1) & 0xff) as u8 };
            let s2 = unsafe { (*ptr.add(idx + 2) & 0xff) as u8 };
            [s0.wrapping_add(s1), s1, s2.wrapping_add(s1)]
        };
        let cur = raw_at(px);
        let left = raw_at(px - 1);
        for lane in 0..3usize {
            let step = cur[lane].wrapping_sub(left[lane]);
            if self.r19v_prop_active[lane] {
                let run = (self.r19v_prop_run[lane] as usize).min(3);
                let pair_ok = if step == 0 {
                    let c = &mut self.r19v_zc[lane][run];
                    *c = c.saturating_add(1);
                    true
                } else if step == self.r19v_prop_step[lane] {
                    let c = &mut self.r19v_nc[lane][run];
                    *c = c.saturating_add(1);
                    true
                } else {
                    false
                };
                self.r19v_pair[lane] =
                    (self.r19v_pair[lane] << 1) | pair_ok as u32;
                if self.r19v_n[lane] < 32 {
                    self.r19v_n[lane] += 1;
                }
            }
            if step == 0 {
                self.r19v_run[lane] =
                    (self.r19v_run[lane] + 1).min(3);
            } else {
                self.r19v_run[lane] = 0;
                if self.r19v_hn[lane] >= 3 {
                    let tag = Self::r19v_tag(self.r19v_h[lane]);
                    let hb = (tag.wrapping_mul(0x9E37_79B1) >> 20) as usize & 4095;
                    let e = &mut self.r19v_table[lane * 4096 + hb];
                    if e.tag == tag {
                        if e.next == step {
                            e.support = (e.support + 1).min(7);
                        } else if e.support > 1 {
                            e.support -= 1;
                        } else {
                            e.next = step;
                            e.support = 1;
                        }
                    } else {
                        *e = R19VEntry {
                            tag,
                            next: step,
                            support: 1,
                        };
                    }
                }
                if self.r19v_hn[lane] < 3 {
                    self.r19v_h[lane][self.r19v_hn[lane] as usize] = step;
                    self.r19v_hn[lane] += 1;
                } else {
                    self.r19v_h[lane][0] = self.r19v_h[lane][1];
                    self.r19v_h[lane][1] = self.r19v_h[lane][2];
                    self.r19v_h[lane][2] = step;
                }
            }
        }
    }

    /// v18 R19: look up each raw lane's three-nonzero-step key and set the
    /// current proposal state (active at support >=4).
    fn r19v_propose(&mut self) {
        if self.r19v_table.is_empty() {
            return;
        }
        for lane in 0..3usize {
            self.r19v_prop_active[lane] = false;
            if self.r19v_hn[lane] < 3 {
                continue;
            }
            let tag = Self::r19v_tag(self.r19v_h[lane]);
            let hb = (tag.wrapping_mul(0x9E37_79B1) >> 20) as usize & 4095;
            let e = self.r19v_table[lane * 4096 + hb];
            if e.tag == tag && e.support >= 4 {
                self.r19v_prop_active[lane] = true;
                self.r19v_prop_step[lane] = e.next;
                self.r19v_prop_run[lane] = self.r19v_run[lane];
            }
        }
    }

    /// v18 R18: build the circular nonzero raw-RGB row-zero reference and
    /// its hashed four-step cursor table.
    fn r18v_prepare(&mut self, img: &ImageData, w: usize, ch: usize) {
        self.r18v_inited = false;
        self.r18v_ref.clear();
        for e in self.r18v_table.iter_mut() {
            *e = R18VEntry::default();
        }
        if !self.config.lifted_rgb
            || self.channel_planar
            || ch < 3
            || w < 10
            || img.height == 0
        {
            return;
        }
        let stride = w * ch;
        let ptr = img.samples.as_ptr();
        let raw_at = |x: usize| -> [u8; 3] {
            let idx = x * ch;
            let s0 = unsafe { (*ptr.add(idx) & 0xff) as u8 };
            let s1 = unsafe { (*ptr.add(idx + 1) & 0xff) as u8 };
            let s2 = unsafe { (*ptr.add(idx + 2) & 0xff) as u8 };
            [s0.wrapping_add(s1), s1, s2.wrapping_add(s1)]
        };
        let _ = stride;
        let mut prev = raw_at(w - 1);
        for x in 0..w {
            let cur = raw_at(x);
            let step = [
                cur[0].wrapping_sub(prev[0]),
                cur[1].wrapping_sub(prev[1]),
                cur[2].wrapping_sub(prev[2]),
            ];
            if step[0] != 0 || step[1] != 0 || step[2] != 0 {
                self.r18v_ref.push(step);
            }
            prev = cur;
        }
        let n = self.r18v_ref.len();
        if n < 4 {
            self.r18v_ref.clear();
            return;
        }
        for t in 0..n {
            let key = [
                self.r18v_ref[t],
                self.r18v_ref[(t + 1) % n],
                self.r18v_ref[(t + 2) % n],
                self.r18v_ref[(t + 3) % n],
            ];
            let tag = r18v_hash4(&key);
            let cursor = ((t + 4) % n) as u16;
            let bin = (tag & 4095) as usize;
            let e = &mut self.r18v_table[bin];
            if !e.valid || e.tag == tag {
                *e = R18VEntry {
                    tag,
                    cursor,
                    valid: true,
                };
            } else {
                let e2 = &mut self.r18v_table[(bin + 2048) & 4095];
                if !e2.valid || e2.tag == tag {
                    *e2 = R18VEntry {
                        tag,
                        cursor,
                        valid: true,
                    };
                }
            }
        }
        self.r18v_inited = true;
    }

    /// v18 R18: hash the last four nonzero steps, verify the last three in the
    /// circular reference, and seed the cursor at the proposed next step.
    fn r18v_seed(&mut self) -> bool {
        self.r18v_cursor_valid = false;
        if !self.r18v_inited || self.r18v_hist_n < 4 {
            return false;
        }
        let n = self.r18v_ref.len();
        if n < 4 || self.r18v_table.is_empty() {
            return false;
        }
        let key = self.r18v_hist;
        let tag = r18v_hash4(&key);
        let bin = (tag & 4095) as usize;
        for way in 0..2usize {
            let idx = if way == 0 { bin } else { (bin + 2048) & 4095 };
            let e = self.r18v_table[idx];
            if !e.valid || e.tag != tag {
                continue;
            }
            let c = e.cursor as usize % n;
            let mut ok = true;
            for k in 1..=3usize {
                let r = self.r18v_ref[(c + n - k) % n];
                if r != self.r18v_hist[4 - k] {
                    ok = false;
                    break;
                }
            }
            if ok {
                let r4 = self.r18v_ref[(c + n - 4) % n];
                if r4 != self.r18v_hist[0] {
                    ok = false;
                }
            }
            if ok {
                self.r18v_cursor = c as u16;
                self.r18v_cursor_valid = true;
                return true;
            }
        }
        false
    }

    /// v18 R16: push one confirmed R11 shift into the rolling width-row queue
    /// and maintain the last-32 distinct count.
    fn r16v_push_shift(&mut self, s: u16) {
        let cap = self.r16v_shift_q.len();
        if cap == 0 {
            return;
        }
        if self.r16v_shift_len == cap {
            let old = self.r16v_shift_q[self.r16v_shift_pos] as usize;
            if old < self.r16v_occ.len() && self.r16v_occ[old] > 0 {
                self.r16v_occ[old] -= 1;
            }
            let pos = self.r16v_shift_pos;
            self.r16v_shift_q[pos] = s;
            self.r16v_shift_pos = (pos + 1) % cap;
        } else {
            let pos = (self.r16v_shift_pos + self.r16v_shift_len) % cap;
            self.r16v_shift_q[pos] = s;
            self.r16v_shift_len += 1;
        }
        if (s as usize) < self.r16v_occ.len() {
            self.r16v_occ[s as usize] += 1;
        }
        // Maintain last-32 ring and distinct count.
        let p = self.r16v_last32_pos;
        self.r16v_last32[p] = s;
        self.r16v_last32_pos = (p + 1) & 31;
        if self.r16v_last32_len < 32 {
            self.r16v_last32_len += 1;
        }
        let mut distinct = 0u32;
        for i in 0..self.r16v_last32_len {
            let v = self.r16v_last32[i];
            if v == u16::MAX {
                continue;
            }
            let mut seen = false;
            for j in 0..i {
                if self.r16v_last32[j] == v {
                    seen = true;
                    break;
                }
            }
            if !seen {
                distinct += 1;
            }
        }
        self.r16v_distinct32 = distinct.min(32) as u8;
        self.r16v_perm_ok = self.r16v_last32_len == 32 && self.r16v_distinct32 >= 31;
    }

    /// v18 R16: at x=5 compare the current row's four-step low-three-bit
    /// signature with every template offset, keep up to four candidates, and
    /// weight unseen offsets 8 against seen 1 once the permutation test holds.
    fn r16v_collect(&mut self, img: &ImageData, w: usize, ch: usize, y: usize) {
        self.r16v_ncand = 0;
        if !self.r16v_perm_ok
            || self.r11v_t.is_empty()
            || w != self.r11v_w
            || ch == 0
            || y == 0
            || y >= img.height as usize
        {
            return;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let row = y * stride;
        let ptr = img.samples.as_ptr();
        let mut sig = 0u32;
        for k in 0..4usize {
            let x = 1 + k;
            let cur =
                unsafe { (*ptr.add(row + x * ch + phase_lane) & 0xff) as u8 };
            let left = unsafe {
                (*ptr.add(row + (x - 1) * ch + phase_lane) & 0xff) as u8
            };
            sig |= ((cur.wrapping_sub(left) & 7) as u32) << (3 * k);
        }
        let base = phase_lane * w;
        let mut n = 0usize;
        for s in 0..w {
            let mut key = 0u32;
            for k in 0..4usize {
                let t = (1 + k + s) % w;
                key |= ((self.r11v_t[base + t] & 7) as u32) << (3 * k);
            }
            if key == sig {
                let seen = self.r16v_occ.get(s).copied().unwrap_or(0);
                self.r16v_cand_s[n] = s as i32;
                self.r16v_cand_w[n] = if seen == 0 { 8 } else { 1 };
                n += 1;
                if n == 4 {
                    break;
                }
            }
        }
        self.r16v_ncand = n as u8;
    }

    /// v18 R11: commit the completed row (or initialise from row zero) and
    /// prepare frozen T/C tables for the new row. Only decoded rows enter.
    fn r11v_prepare_row(&mut self, img: &ImageData, w: usize, ch: usize, y: usize) {
        if self.r11v_t.is_empty() || w != self.r11v_w || ch == 0 || y == 0 {
            return;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let ptr = img.samples.as_ptr();
        if y == 1 {
            for lane in 0..lanes {
                let base = lane * w;
                for x in 0..w {
                    let cur = unsafe { (*ptr.add(x * ch + lane) & 0xff) as u8 };
                    let px = if x == 0 { w - 1 } else { x - 1 };
                    let prev =
                        unsafe { (*ptr.add(px * ch + lane) & 0xff) as u8 };
                    self.r11v_t[base + x] = cur.wrapping_sub(prev);
                }
            }
            for v in self.r11v_c.iter_mut() {
                *v = 0;
            }
            for b in self.r11v_buckets.iter_mut() {
                *b = R11V18Bucket::default();
            }
            for s in 0..w {
                let mut key = 0u32;
                for k in 0..8usize {
                    let t = (s + 1 + k) % w;
                    let h = (self.r11v_t[phase_lane * w + t] & 7) as u32;
                    key |= h << (3 * k);
                }
                let bin = ((key.wrapping_mul(0x9E37_79B1) >> 20) as usize) & 4095;
                let b = &mut self.r11v_buckets[bin];
                if b.off0 == u16::MAX {
                    b.tag0 = key;
                    b.off0 = s as u16;
                } else if b.tag0 == key {
                    b.ambig = true;
                } else if b.off1 == u16::MAX {
                    b.tag1 = key;
                    b.off1 = s as u16;
                } else if b.tag1 == key {
                    b.ambig = true;
                } else {
                    b.ambig = true;
                }
            }
            for v in self.r11v_short_table.iter_mut() {
                *v = u16::MAX;
            }
            for s in 0..w {
                let mut key = 0u32;
                for k in 0..5usize {
                    let t = (s + 1 + k) % w;
                    let h = (self.r11v_t[phase_lane * w + t] & 7) as u32;
                    key |= h << (3 * k);
                }
                let idx = (key & 0x7fff) as usize;
                let e = self.r11v_short_table[idx];
                if e == u16::MAX {
                    self.r11v_short_table[idx] = s as u16;
                } else if e != 0xFFFE && e != s as u16 {
                    self.r11v_short_table[idx] = 0xFFFE;
                }
            }
            for e in self.r20v_half_a.iter_mut() {
                *e = R20VHalf::default();
            }
            for e in self.r20v_half_b.iter_mut() {
                *e = R20VHalf::default();
            }
            for s in 0..w {
                let mut ka = 0u32;
                let mut kb = 0u32;
                for k in 0..4usize {
                    let ta = (s + 1 + k) % w;
                    let tb = (s + 5 + k) % w;
                    ka |= ((self.r11v_t[phase_lane * w + ta] & 7) as u32) << (3 * k);
                    kb |= ((self.r11v_t[phase_lane * w + tb] & 7) as u32) << (3 * k);
                }
                let ba = &mut self.r20v_half_a[(ka & 4095) as usize];
                if ba.n < 4 {
                    ba.offs[ba.n as usize] = s as u16;
                    ba.n += 1;
                } else {
                    ba.n = 5;
                }
                let bb = &mut self.r20v_half_b[(kb & 4095) as usize];
                if bb.n < 4 {
                    bb.offs[bb.n as usize] = s as u16;
                    bb.n += 1;
                } else {
                    bb.n = 5;
                }
            }
            self.r11v_inited = true;
            return;
        }
        if !self.r11v_inited || !self.r11v_commit_valid {
            return;
        }
        let r = y - 1;
        let s = self.r11v_commit_s.rem_euclid(w as i32) as usize;
        let row_base = r * stride;
        for lane in 0..lanes {
            let base = lane * w;
            for x in 1..w {
                if x & 3 == 0 {
                    continue;
                }
                let cur =
                    unsafe { (*ptr.add(row_base + x * ch + lane) & 0xff) as u8 };
                let left = unsafe {
                    (*ptr.add(row_base + (x - 1) * ch + lane) & 0xff) as u8
                };
                let h = cur.wrapping_sub(left);
                let t = (x + s) % w;
                self.r11v_t[base + t] = h;
            }
            let mut x = 4usize;
            while x < w {
                let t = (x + s) % w;
                if t & 3 != 0 {
                    let cur = unsafe {
                        (*ptr.add(row_base + x * ch + lane) & 0xff) as u8
                    };
                    let left = unsafe {
                        (*ptr.add(row_base + (x - 1) * ch + lane) & 0xff) as u8
                    };
                    let h = cur.wrapping_sub(left);
                    self.r11v_c[base + x] =
                        h.wrapping_sub(self.r11v_t[base + t]);
                }
                x += 4;
            }
        }
    }

    /// v18 R11: query the row-zero phase index with the current row's eight
    /// decoded first steps of the phase lane and return a unique offset.
    fn r11v_query_phase(&self, img: &ImageData, w: usize, ch: usize, y: usize) -> Option<i32> {
        if self.r11v_t.is_empty()
            || self.r11v_buckets.is_empty()
            || w != self.r11v_w
            || ch == 0
            || y == 0
            || y >= img.height as usize
        {
            return None;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return None;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let row = y * stride;
        let ptr = img.samples.as_ptr();
        let mut key = 0u32;
        for k in 0..8usize {
            let x = 1 + k;
            let cur = unsafe { (*ptr.add(row + x * ch + phase_lane) & 0xff) as u8 };
            let left = unsafe {
                (*ptr.add(row + (x - 1) * ch + phase_lane) & 0xff) as u8
            };
            key |= ((cur.wrapping_sub(left) & 7) as u32) << (3 * k);
        }
        let bin = ((key.wrapping_mul(0x9E37_79B1) >> 20) as usize) & 4095;
        let b = &self.r11v_buckets[bin];
        if b.ambig {
            return None;
        }
        let mut found = None;
        let mut count = 0u8;
        if b.off0 != u16::MAX && b.tag0 == key {
            found = Some(b.off0 as i32);
            count += 1;
        }
        if b.off1 != u16::MAX && b.tag1 == key {
            found = Some(b.off1 as i32);
            count += 1;
        }
        if count == 1 {
            found
        } else {
            None
        }
    }

    /// v18 R20: split-key candidate query at x=9, rescoring up to eight
    /// deduplicated offsets over the first eight residues and accepting a
    /// unique >=7/8 match.
    fn r20v_query_partial(
        &self,
        img: &ImageData,
        w: usize,
        ch: usize,
        y: usize,
    ) -> Option<i32> {
        if self.r11v_t.is_empty()
            || self.r20v_half_a.len() != 4096
            || self.r20v_half_b.len() != 4096
            || w != self.r11v_w
            || ch == 0
            || y == 0
            || y >= img.height as usize
        {
            return None;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return None;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let row = y * stride;
        let ptr = img.samples.as_ptr();
        let mut actual = [0u8; 8];
        for k in 0..8usize {
            let x = 1 + k;
            let cur = unsafe { (*ptr.add(row + x * ch + phase_lane) & 0xff) as u8 };
            let left = unsafe {
                (*ptr.add(row + (x - 1) * ch + phase_lane) & 0xff) as u8
            };
            actual[k] = cur.wrapping_sub(left) & 7;
        }
        let mut ka = 0u32;
        let mut kb = 0u32;
        for k in 0..4usize {
            ka |= (actual[k] as u32) << (3 * k);
            kb |= (actual[4 + k] as u32) << (3 * k);
        }
        let ba = self.r20v_half_a[(ka & 4095) as usize];
        let bb = self.r20v_half_b[(kb & 4095) as usize];
        if ba.n > 4 || bb.n > 4 {
            return None;
        }
        let mut cands = [0u16; 8];
        let mut nc = 0usize;
        for half in [ba, bb] {
            for i in 0..half.n as usize {
                let s = half.offs[i];
                if !cands[..nc].contains(&s) {
                    cands[nc] = s;
                    nc += 1;
                }
            }
        }
        let mut found = None;
        let mut count = 0usize;
        let base = phase_lane * w;
        for i in 0..nc {
            let s = cands[i] as i32;
            if s >= w as i32 {
                continue;
            }
            let mut matches = 0u32;
            for k in 0..8usize {
                let x = 1 + k;
                let t = ((x as i32 + s).rem_euclid(w as i32)) as usize;
                if actual[k] == (self.r11v_t[base + t] & 7) {
                    matches += 1;
                }
            }
            if matches >= 7 {
                found = Some(s);
                count += 1;
            }
        }
        if count == 1 {
            found
        } else {
            None
        }
    }

    /// v18 R20: validate a pending 7/8 anchor on the next four decoded steps
    /// (x=9..12), requiring at least three low-three-bit agreements.
    fn r20v_validate_four(
        &self,
        img: &ImageData,
        w: usize,
        ch: usize,
        y: usize,
        s: i32,
    ) -> bool {
        if self.r11v_t.is_empty()
            || w != self.r11v_w
            || ch == 0
            || y == 0
            || y >= img.height as usize
        {
            return false;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return false;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let row = y * stride;
        let ptr = img.samples.as_ptr();
        let base = phase_lane * w;
        let mut hits = 0u32;
        for k in 0..4usize {
            let x = 9 + k;
            if x >= w {
                return false;
            }
            let cur = unsafe { (*ptr.add(row + x * ch + phase_lane) & 0xff) as u8 };
            let left = unsafe {
                (*ptr.add(row + (x - 1) * ch + phase_lane) & 0xff) as u8
            };
            let actual = cur.wrapping_sub(left) & 7;
            let t = ((x as i32 + s).rem_euclid(w as i32)) as usize;
            if actual == (self.r11v_t[base + t] & 7) {
                hits += 1;
            }
        }
        hits >= 3
    }

    /// v18 R13: look up the five-step low-three-bit key in the 32768-entry
    /// short-probe table. Sentinels and ambiguity return None.
    fn r11v_query_short(
        &self,
        img: &ImageData,
        w: usize,
        ch: usize,
        y: usize,
    ) -> Option<i32> {
        if self.r11v_t.is_empty()
            || self.r11v_short_table.len() != 32768
            || w != self.r11v_w
            || ch == 0
            || y == 0
            || y >= img.height as usize
        {
            return None;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return None;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let row = y * stride;
        let ptr = img.samples.as_ptr();
        let mut key = 0u32;
        for k in 0..5usize {
            let x = 1 + k;
            let cur = unsafe { (*ptr.add(row + x * ch + phase_lane) & 0xff) as u8 };
            let left =
                unsafe { (*ptr.add(row + (x - 1) * ch + phase_lane) & 0xff) as u8 };
            key |= ((cur.wrapping_sub(left) & 7) as u32) << (3 * k);
        }
        let e = self.r11v_short_table[(key & 0x7fff) as usize];
        if e == u16::MAX || e == 0xFFFE {
            None
        } else if (e as usize) < w {
            Some(e as i32)
        } else {
            None
        }
    }

    /// v18 R13: validate the short-probe offset on one already decoded step.
    fn r11v_validate_short(
        &self,
        img: &ImageData,
        w: usize,
        ch: usize,
        y: usize,
        x: usize,
        s: i32,
    ) -> bool {
        if self.r11v_t.is_empty()
            || w != self.r11v_w
            || ch == 0
            || x == 0
            || x >= w
            || y == 0
            || y >= img.height as usize
        {
            return false;
        }
        let lanes = self.r11v_lanes.min(ch);
        if lanes == 0 {
            return false;
        }
        let phase_lane = if lanes >= 2 { 1 } else { 0 };
        let stride = w * ch;
        let row = y * stride;
        let ptr = img.samples.as_ptr();
        let cur = unsafe { (*ptr.add(row + x * ch + phase_lane) & 0xff) as u8 };
        let left =
            unsafe { (*ptr.add(row + (x - 1) * ch + phase_lane) & 0xff) as u8 };
        let actual = cur.wrapping_sub(left) & 7;
        let t = ((x as i32 + s).rem_euclid(w as i32)) as usize;
        let expected = self.r11v_t[phase_lane * w + t] & 7;
        actual == expected
    }

    /// v17 R03: maintain independent raw-lane (R,G,B) row directories keyed
    /// by the 16 raw horizontal differences at x=5..20, queried at x=21.
    fn raw_lane_step(&mut self, f: &Frame, x: usize, y: usize) {
        if self.tuning.format_version < 17
            || !self.config.lifted_rgb
            || f.ch < 3
            || self.channel_planar
        {
            self.rlane_ok = [false; 3];
            return;
        }
        if x == 0 {
            self.rlane_q = [0; 3];
            self.rlane_active = [false; 3];
            self.rlane_miss = [0; 3];
            self.rlane_pred = [0; 3];
            self.rlane_ok = [false; 3];
        }
        self.rlane_ok = [false; 3];
        let fw = f.w as usize;
        if x == 21 && fw > 21 && self.raw_cur.len() >= fw {
            let multi = [true; 3];
            let mut hs = [[0u8; 16]; 3];
            for lane in 0..3usize {
                let shift = lane * 8;
                let mut prev = ((self.raw_cur[4] >> shift) & 0xff) as u8;
                let mut tag = 0x811c_9dc5u32 ^ (lane as u32).wrapping_mul(0x9e37_79b1);
                let mut distinct = false;
                for k in 0..16usize {
                    let xi = 5 + k;
                    let cur = ((self.raw_cur[xi] >> shift) & 0xff) as u8;
                    let hv = cur.wrapping_sub(prev);
                    hs[lane][k] = hv;
                    if k > 0 && hv != hs[lane][0] {
                        distinct = true;
                    }
                    tag = (tag ^ hv as u32).wrapping_mul(0x0100_0193);
                    prev = cur;
                }
                if !distinct || !multi[lane] {
                    self.rlane_active[lane] = false;
                    self.rlane_q[lane] = 0;
                    continue;
                }
                let htag = tag.wrapping_mul(0x9E37_79B1);
                let bin = (((htag ^ (htag >> 16)) as usize) & 2047) * 2;
                let base = lane * 4096 + bin;
                let mut best_age = u32::MAX;
                for way in 0..2usize {
                    let e = self.rlane_dir[base + way];
                    if e.row == 0 || e.tag != tag {
                        continue;
                    }
                    let row = (e.row - 1) as usize;
                    if row >= y {
                        continue;
                    }
                    let age = y - row;
                    if age < 1 || age > 128 || age as u32 >= best_age {
                        continue;
                    }
                    let mut ok = true;
                    let mut prev_src =
                        (f.raw_pixel_at(4, row as isize, false)[lane] & 0xff) as u8;
                    for k in 0..16usize {
                        let xi = 5 + k;
                        let cur_src =
                            (f.raw_pixel_at(xi as isize, row as isize, false)[lane]
                                & 0xff) as u8;
                        if cur_src.wrapping_sub(prev_src) != hs[lane][k] {
                            ok = false;
                            break;
                        }
                        prev_src = cur_src;
                    }
                    if ok {
                        best_age = age as u32;
                    }
                }
                if best_age != u32::MAX {
                    self.rlane_q[lane] = best_age as u8;
                    self.rlane_active[lane] = true;
                    self.rlane_miss[lane] = 0;
                } else {
                    self.rlane_q[lane] = 0;
                    self.rlane_active[lane] = false;
                }
                let entry = RowDirEntry {
                    tag,
                    row: (y as u32).wrapping_add(1),
                };
                let w0 = self.rlane_dir[base];
                let w1 = self.rlane_dir[base + 1];
                if w0.row != 0 && w0.tag == tag {
                    self.rlane_dir[base] = entry;
                } else if w1.row != 0 && w1.tag == tag {
                    self.rlane_dir[base + 1] = entry;
                } else if w1.row == 0 {
                    self.rlane_dir[base + 1] = entry;
                } else if w0.row == 0 || w0.row <= w1.row {
                    self.rlane_dir[base] = entry;
                } else {
                    self.rlane_dir[base + 1] = entry;
                }
            }
        }
        if x >= 21 && y >= 1 {
            let left = self.src_cache.l;
            for lane in 0..3usize {
                let q = self.rlane_q[lane] as usize;
                if !self.rlane_active[lane] || q == 0 || y < q {
                    continue;
                }
                let row = y - q;
                let src_cur =
                    (f.raw_pixel_at(x as isize, row as isize, false)[lane] & 0xff) as u8;
                let src_left =
                    (f.raw_pixel_at(x as isize - 1, row as isize, false)[lane] & 0xff)
                        as u8;
                let raw_left = ((left >> (lane * 8)) & 0xff) as u8;
                let pred = raw_left.wrapping_add(src_cur.wrapping_sub(src_left));
                self.rlane_pred[lane] = pred;
                self.rlane_ok[lane] = true;
            }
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
        if self.pred_compact && interior && x >= 5 && ch >= 3 {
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
            self.phase_xm = if self.phase_xm == 2 { 0 } else { self.phase_xm + 1 };
            let phase = self.phase_xm + 3 * self.phase_ym;
            self.src_cache = SourceCache {
                valid: true,
                x,
                y,
                l,
                u,
                ul,
                ur,
                med,
                raw_high,
                phase,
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
        if x == 0 {
            self.phase_xm = 0;
            if y > 0 {
                self.phase_ym = if self.phase_ym == 2 { 0 } else { self.phase_ym + 1 };
            }
        } else {
            self.phase_xm = if self.phase_xm == 2 { 0 } else { self.phase_xm + 1 };
        }
        let phase = self.phase_xm + 3 * self.phase_ym;
        self.src_cache = SourceCache {
            valid: true,
            x,
            y,
            l,
            u,
            ul,
            ur,
            med,
            raw_high,
            phase,
        };
        if self.tuning.format_version >= 17 && !self.pred_compact {
            self.raw_lane_step(f, x, y);
        }
    }

    /// R39: source-domain B terms for RGBA alpha contexts when both G and
    /// B-G are already decoded at the current pixel.
    #[inline(never)]
    fn r39_hash(&mut self, f: &Frame, xi: isize, yi: isize) {
        let g_cur = f.get(xi, yi, 1);
        let b_cur = f.get(xi, yi, 2).wrapping_add(g_cur) & 0xff;
        let lraw = (self.src_cache.l >> 24) & 0xff;
        self.hashes[12] = mix2(self.hashes[12], mix2(b_cur, lraw));
        self.hashes[13] = mix2(self.hashes[13], mix2(b_cur, mix2(g_cur, lraw)));
    }

    #[inline(never)]
    fn r39_preds(&mut self, f: &Frame, xi: isize, yi: isize) {
        let g_cur = f.get(xi, yi, 1);
        let b_cur = f.get(xi, yi, 2).wrapping_add(g_cur) & 0xff;
        let b_left = (self.src_cache.l >> 16) & 0xff;
        self.preds[14].set(b_cur);
        self.preds[15].set(b_left);
    }

    /// Round-9 v18: prepare the bounded raw-step distribution for the
    /// current byte. `left`/`up` raw pixels come from the source cache (zero
    /// at borders); prior lanes are decoded values, never lookahead.
    fn r9_prepare(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        self.r9_n = 0;
        self.r9_ep_active = false;
        self.r9_ep_n = 0;
        self.r9_weight = 4;
        if self.tuning.format_version < 18 {
            return;
        }
        self.r9_lane = c.min(3) as u8;
        let ch = img.channels as usize;
        let w = img.width as usize;
        let joint = self.config.lifted_rgb && !self.channel_planar && ch >= 3 && c < 3;
        if joint {
            let l = self.src_cache.l;
            let u = self.src_cache.u;
            let lr = (l & 0xff) as u8;
            let lg = ((l >> 8) & 0xff) as u8;
            let lb = ((l >> 16) & 0xff) as u8;
            self.r9_lraw = [lr, lg, lb];
            self.r9_uraw = [
                (u & 0xff) as u8,
                ((u >> 8) & 0xff) as u8,
                ((u >> 16) & 0xff) as u8,
            ];
            if c == 0 && x == 0 {
                self.r9_ep_run = 0;
            }
            let uraw = self.r9_uraw;
            let mut add = |kind: u8, base: u8, len: u8| {
                let k = self.r9_n as usize;
                if k < 2 {
                    self.r9_kind[k] = kind;
                    self.r9_base[k] = base;
                    self.r9_len[k] = len;
                    self.r9_n += 1;
                }
            };
            let h_full = self.r9_h_clean >= 24
                && self.r9_h.filled == 24
                && self.r9_h.valid == 24
                && self.r9_h.seen.count_ones() >= 13
                && (self.r9_h_slow_n < 128 || self.r9_h_slow_hits >= 126);
            let h_partial = !h_full
                && self.r9_h_had_full
                && self.r9_h_clean >= 8
                && self.r9_h_slow_n == 128
                && self.r9_h_slow_hits >= 126;
            let h_on = h_full || h_partial;
            if h_partial {
                self.r9_weight = 3;
            }
            let v_on = self.r9_v.active;
            if h_on && self.r9_ep_run >= 2 {
                let la = lr.wrapping_sub(lg);
                let mut cand = [0u8; 8];
                let mut cn = 0usize;
                let extra = if c == 0 {
                    57344u32
                } else if c == 1 {
                    57344u32
                } else {
                    917504u32
                };
                let a_cur = if c == 0 {
                    0u8
                } else if c == 1 {
                    img.samples[(y * w + x) * ch] as u8
                } else {
                    self.r9_cur_a
                };
                let g_cur = self.r9_cur_g;
                for mask in 0..8usize {
                    let r = if mask & 1 != 0 { 15u8 } else { 0u8 };
                    let g = if mask & 2 != 0 { 15u8 } else { 0u8 };
                    let b = if mask & 4 != 0 { 15u8 } else { 0u8 };
                    if c == 0 {
                        cand[cn] = la.wrapping_add(r).wrapping_sub(g);
                        cn += 1;
                    } else if c == 1 {
                        if la.wrapping_add(r).wrapping_sub(g) == a_cur {
                            cand[cn] = lg.wrapping_add(g);
                            cn += 1;
                        }
                    } else if la.wrapping_add(r).wrapping_sub(g) == a_cur
                        && lg.wrapping_add(g) == g_cur
                    {
                        cand[cn] = lb.wrapping_sub(g_cur).wrapping_add(b);
                        cn += 1;
                    }
                }
                if cn != 0 {
                    self.r9_ep_active = true;
                    self.r9_ep_n = cn as u8;
                    self.r9_ep_cand = cand;
                    self.r9_ep_extra = extra;
                }
            }
            if c == 0 {
                let la = lr.wrapping_sub(lg);
                let ua = uraw[0].wrapping_sub(uraw[1]);
                if h_on {
                    add(2, la.wrapping_sub(15), 31);
                }
                if v_on {
                    add(2, ua.wrapping_sub(15), 31);
                }
            } else if c == 1 {
                let a_cur = img.samples[(y * w + x) * ch] as u8;
                let la = lr.wrapping_sub(lg);
                let ua = uraw[0].wrapping_sub(uraw[1]);
                for (on, anchor_a, anchor_g) in [(h_on, la, lg), (v_on, ua, uraw[1])] {
                    if !on {
                        continue;
                    }
                    let di = a_cur.wrapping_sub(anchor_a) as i8 as i32;
                    if (-15..=15).contains(&di) {
                        let lo = if di < 0 { -di } else { 0 } as u32;
                        let hi = if di > 0 { 15 - di } else { 15 } as u32;
                        add(
                            1,
                            anchor_g.wrapping_add(lo as u8),
                            (hi - lo + 1) as u8,
                        );
                    }
                }
            } else {
                if h_on {
                    add(1, lb.wrapping_sub(self.r9_cur_g), 16);
                }
                if v_on {
                    add(1, uraw[2].wrapping_sub(self.r9_cur_g), 16);
                }
            }
        } else if c < 4 {
            let left = if x > 0 {
                img.samples[(y * w + x - 1) * ch + c] as u8
            } else {
                0
            };
            let up = if y > 0 {
                img.samples[((y - 1) * w + x) * ch + c] as u8
            } else {
                0
            };
            self.r9_scalar_lane = c as u8;
            self.r9_scalar_left = left;
            self.r9_scalar_up = up;
            if self.r9_s[c].active {
                self.r9_kind[0] = 1;
                self.r9_base[0] = left;
                self.r9_len[0] = 16;
                self.r9_n = 1;
            }
            if self.r9_sv[c].active {
                let k = self.r9_n as usize;
                if k < 2 {
                    self.r9_kind[k] = 1;
                    self.r9_base[k] = up;
                    self.r9_len[k] = 16;
                    self.r9_n += 1;
                }
            }
        }
    }

    /// Round-9 v18: update ring certificates after the last required lane.
    #[inline]
    fn r9_finish_byte(&mut self, byte: u8) {
        if self.r9_n != 0 {
            let lane = self.r9_lane as usize;
            let mut hit = false;
            for k in 0..self.r9_n as usize {
                let off = byte.wrapping_sub(self.r9_base[k]);
                if (off as u16) < self.r9_len[k] as u16 {
                    hit = true;
                }
            }
            if self.r9_ep_active {
                for i in 0..self.r9_ep_n as usize {
                    if self.r9_ep_cand[i] == byte {
                        hit = true;
                    }
                }
            }
            let miss = !hit;
            let pos = self.r9_test_pos[lane] as usize & 1023;
            let old_n = self.r9_test_n[lane];
            if old_n == 1024 {
                let old = (self.r9_test_ring[lane][pos >> 6] >> (pos & 63)) & 1;
                if old != 0 {
                    self.r9_test_miss[lane] -= 1;
                }
            }
            if miss {
                self.r9_test_ring[lane][pos >> 6] |= 1u64 << (pos & 63);
                self.r9_test_miss[lane] += 1;
            } else {
                self.r9_test_ring[lane][pos >> 6] &= !(1u64 << (pos & 63));
            }
            self.r9_test_pos[lane] = ((pos + 1) & 1023) as u16;
            if old_n < 1024 {
                self.r9_test_n[lane] = old_n + 1;
            }
        }
        let ch = self.layout_channels as usize;
        let c = self.cur_c as usize;
        let joint = self.config.lifted_rgb && !self.channel_planar && ch >= 3 && c < 3;
        if joint {
            if c == 0 {
                self.r9_cur_a = byte;
            } else if c == 1 {
                self.r9_cur_g = byte;
            } else if c == 2 {
                let ra = self.r9_cur_a.wrapping_add(self.r9_cur_g);
                let rg = self.r9_cur_g;
                let rb = byte.wrapping_add(self.r9_cur_g);
                let l = self.r9_lraw;
                if self.cur_x > 0 {
                    let steps = [
                        ra.wrapping_sub(l[0]),
                        rg.wrapping_sub(l[1]),
                        rb.wrapping_sub(l[2]),
                    ];
                    let valid = steps[0] < 16 && steps[1] < 16 && steps[2] < 16;
                    self.r9_h.push(steps);
                    let pos = self.r9_h_slow_pos as usize;
                    if self.r9_h_slow_n == 128 {
                        let old = (self.r9_h_slow_mask[pos >> 6] >> (pos & 63)) & 1;
                        if old != 0 {
                            self.r9_h_slow_hits -= 1;
                        }
                    }
                    if valid {
                        self.r9_h_slow_mask[pos >> 6] |= 1u64 << (pos & 63);
                        self.r9_h_slow_hits += 1;
                    } else {
                        self.r9_h_slow_mask[pos >> 6] &= !(1u64 << (pos & 63));
                    }
                    self.r9_h_slow_pos = ((pos + 1) & 127) as u8;
                    if self.r9_h_slow_n < 128 {
                        self.r9_h_slow_n += 1;
                    }
                    self.r9_h_clean = if valid {
                        self.r9_h_clean.saturating_add(1).min(1024)
                    } else {
                        0
                    };
                    if self.r9_h_clean == 24 {
                        self.r9_h.recompute_seen();
                    }
                    if self.r9_h_clean >= 24
                        && self.r9_h.filled == 24
                        && self.r9_h.valid == 24
                        && self.r9_h.seen.count_ones() >= 13
                        && (self.r9_h_slow_n < 128 || self.r9_h_slow_hits >= 126)
                    {
                        self.r9_h_had_full = true;
                    }
                }
                if self.cur_y > 0 {
                    let u = self.r9_uraw;
                    self.r9_v.push([
                        ra.wrapping_sub(u[0]),
                        rg.wrapping_sub(u[1]),
                        rb.wrapping_sub(u[2]),
                    ]);
                }
                let sr = ra.wrapping_sub(l[0]);
                let sg = rg.wrapping_sub(l[1]);
                let sb = rb.wrapping_sub(l[2]);
                let ep = (sr == 0 || sr == 15)
                    && (sg == 0 || sg == 15)
                    && (sb == 0 || sb == 15);
                self.r9_ep_run = if ep {
                    self.r9_ep_run.saturating_add(1).min(2)
                } else {
                    0
                };
            }
        } else if c < 4 && c == self.r9_scalar_lane as usize {
            let step = byte.wrapping_sub(self.r9_scalar_left);
            if self.cur_x > 0 {
                self.r9_s[c].push([step, step, step]);
            }
            if self.cur_y > 0 {
                let vstep = byte.wrapping_sub(self.r9_scalar_up);
                self.r9_sv[c].push([vstep, vstep, vstep]);
            }
        }
    }

    /// Configure raster layout state for the version-13 match domains.
    pub fn configure_layout(&mut self, width: usize, channels: usize, channel_planar: bool) {
        self.layout_channels = channels as u8;
        self.layout_width = width;
        if self.flat_tile_on && !self.tile14_on {
            self.flat_tile_cols = (width + FLAT_TILE_SIZE - 1) / FLAT_TILE_SIZE;
            self.flat_tile_w = vec![0i32; self.flat_tile_cols * 24];
            if self.tile_row_ols {
                self.tile_ga = vec![[0i32; FLAT_TILE_GA_LEN]; self.flat_tile_cols * 3];
                self.tile_gb = vec![[0i32; 8]; self.flat_tile_cols * 3];
            }
        }
        if self.tile14_on {
            let cols = (width + TILE14_STRIDE - 1) / TILE14_STRIDE;
            self.flat_tile_cols = cols;
            let slots = cols * 3;
            self.tile14_w = vec![0i32; slots * TILE14_B_LEN];
            self.tile14_tot_a = vec![[0i32; TILE14_GA_LEN]; slots];
            self.tile14_tot_b = vec![[0i32; TILE14_B_LEN]; slots];
            self.tile14_row_a = vec![[0i32; TILE14_GA_LEN]; slots];
            self.tile14_row_b = vec![[0i32; TILE14_B_LEN]; slots];
            self.tile14_ring_a = vec![0i32; self.fit_rows * slots * TILE14_GA_LEN];
            self.tile14_ring_b = vec![0i32; self.fit_rows * slots * TILE14_B_LEN];
        }
        if self.flat_uni {
            let maps = self.flat_rm_maps;
            let hist = if self.tile27_on {
                512
            } else if self.flat_model_v10 {
                FLAT_RM_HIST_V10
            } else {
                FLAT_RM_HIST
            };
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
        self.matchm.configure(width, channels, channel_planar);
        if self.tuning.format_version >= 13 {
            let lanes = width.saturating_mul(channels).min(32768);
            self.row_diff_hist.clear();
            self.row_diff_hist.resize(lanes * 64, 0);
            self.row_diff_lanes = lanes;
        }
        if self.tuning.format_version >= 16 {
            let cap = width.checked_mul(4).unwrap_or(0);
            self.col_partner.clear();
            self.col_partner.resize(cap, PartnerState::default());
        }
        if self.tuning.format_version >= 17 {
            let cap = width.checked_mul(2).unwrap_or(0);
            self.r28_cols.clear();
            self.r28_cols.resize(cap, R28Col::default());
            self.r11_prev_q.clear();
            self.r11_prev_q.resize(width, 0);
            self.r11_lock_q.clear();
            self.r11_lock_q.resize(width, 0);
            self.r11_hit_mask.clear();
            self.r11_hit_mask.resize(width.saturating_mul(4), 0);
            self.r11_res_mask.clear();
            self.r11_res_mask.resize(width, 0);
            self.r18_raw_mask.clear();
            self.r18_raw_mask.resize(width.saturating_mul(2), 0);
            self.r18_win_mask.clear();
            self.r18_win_mask.resize(width.saturating_mul(2), 0);
            self.r20_mask.clear();
            self.r20_mask.resize(width.saturating_mul(4), 0);
            self.r17_maj_mask.clear();
            self.r17_maj_mask.resize(width.saturating_mul(4), 0);
            self.r17_copy_mask.clear();
            self.r17_copy_mask.resize(width.saturating_mul(4), 0);
            self.r19_res_mask.clear();
            self.r19_res_mask.resize(width, 0);
            self.r16_ring.clear();
            self.r16_ring.resize(4 * 32, 0);
        }
        if self.tuning.format_version >= 18 {
            let lanes = channels.min(4);
            let total = width.saturating_mul(lanes);
            self.r21_w = width;
            self.r21_ch = lanes;
            self.r21_tbl.clear();
            self.r21_tbl.resize(4096, R21AlignEntry::default());
            self.r21_row.clear();
            self.r21_row.resize(total, 0);
            self.r21_p_cur.clear();
            self.r21_p_cur.resize(total, 0);
            self.r21_p_next.clear();
            self.r21_p_next.resize(total, 0);
            self.r21_c_cur.clear();
            self.r21_c_cur.resize(total, 0);
            self.r21_c_next.clear();
            self.r21_c_next.resize(total, 0);
            self.r21_p_valid_cur.clear();
            self.r21_p_valid_cur.resize(width, 0);
            self.r21_p_valid_next.clear();
            self.r21_p_valid_next.resize(width, 0);
            self.r21_tbl_ready = false;
            self.r21_aligned = false;
            self.r21_shift = 0;
            self.r21_prev_shift = 0;
            self.r21_cand_valid = false;
            self.r21_vote = false;
            self.r21_hit = [0; 16];
            self.r21_med_mask = [0; 16];
            self.r22_pt_mask.clear();
            self.r22_pt_mask.resize(total, 0);
            self.r22_pt_cnt.clear();
            self.r22_pt_cnt.resize(total, 0);
            self.r22_fold_mask.clear();
            self.r22_fold_mask.resize(lanes * 60, 0);
            self.r22_fold_cnt.clear();
            self.r22_fold_cnt.resize(lanes * 60, 0);
            self.r22_sq_ring.clear();
            self.r22_sq_ring.resize(lanes * 5 * 64, 0);
            self.r22_sq_sum = [[0; 5]; 4];
            self.r22_trial_n = [0; 4];
            self.r22_p8 = [0; 5];
            self.r22_mag = 0;
            self.r23_p2.clear();
            self.r23_p2.resize(total, 0);
            self.r23_valid2.clear();
            self.r23_valid2.resize(width, 0);
            self.r23_ext_mask = [0; 64];
            self.r23_p1_mask = [0; 64];
            self.r23_trials = [0; 64];
            self.r23_last1 = -1;
            self.r23_last2 = -1;
            self.r23_active = false;
            self.r23_vote = false;
            self.r24_ring.clear();
            self.r24_ring.resize(lanes * 64, 0);
            self.r24_pos = [0; 4];
            self.r24_n = [0; 4];
            self.r24_mult = [0; 4];
            self.r24_hist = [[0; 16]; 4];
            self.r24_on = false;
            self.r25_base_h.clear();
            self.r25_base_h.resize(width, 0);
            self.r25_pending = false;
            self.r25_pending_shift = 0;
            self.r25_pending_x0 = 0;
            self.r25_pending_x = 0;
            self.r26_mask = [0; 12];
            self.r26_trials = [0; 12];
            self.r26_pix_miss = [false; 3];
            self.r26_cur_idx = 0;
            self.r26_cur_trial = false;
            self.r26_mag = 1280;
            self.r26_boost = false;
            self.r29_val.clear();
            self.r29_val.resize(total * 2, 0);
            self.r29_cnt.clear();
            self.r29_cnt.resize(total * 2, 0);
            self.r11v_w = width;
            self.r11v_lanes = channels.min(4);
            if width >= 10 && width <= 4096 {
                self.r11v_t.clear();
                self.r11v_t.resize(4 * width, 0);
                self.r11v_c.clear();
                self.r11v_c.resize(4 * width, 0);
                self.r11v_buckets.clear();
                self.r11v_buckets.resize(4096, R11V18Bucket::default());
                self.r11v_short_table.clear();
                self.r11v_short_table.resize(32768, u16::MAX);
                self.r16v_shift_q.clear();
                self.r16v_shift_q.resize(width, 0);
                self.r16v_occ.clear();
                self.r16v_occ.resize(width, 0);
                self.r18v_ref.clear();
                self.r18v_table.clear();
                self.r18v_table.resize(4096, R18VEntry::default());
                self.r20v_half_a.clear();
                self.r20v_half_a.resize(4096, R20VHalf::default());
                self.r20v_half_b.clear();
                self.r20v_half_b.resize(4096, R20VHalf::default());
            } else {
                self.r11v_t.clear();
                self.r11v_c.clear();
                self.r11v_buckets.clear();
                self.r11v_short_table.clear();
                self.r16v_shift_q.clear();
                self.r16v_occ.clear();
                self.r18v_ref.clear();
                self.r18v_table.clear();
                self.r20v_half_a.clear();
                self.r20v_half_b.clear();
            }
            self.r11v_inited = false;
            self.r11v_short_valid = false;
            self.r11v_short_ok = false;
            self.r16v_shift_pos = 0;
            self.r16v_shift_len = 0;
            self.r16v_last32 = [u16::MAX; 32];
            self.r16v_last32_pos = 0;
            self.r16v_last32_len = 0;
            self.r16v_distinct32 = 0;
            self.r16v_perm_ok = false;
            self.r16v_ncand = 0;
            self.r16v_cur_n = 0;
            self.r11v_short_hit = [[0; 2]; 4];
            self.r11v_short_med_mask = [[0; 2]; 4];
            self.r11v_row_valid = false;
            self.r11v_commit_valid = false;
            self.r11v_hit = [[0; 2]; 4];
            self.r11v_med = [[0; 2]; 4];
            self.r17v_low = [0; 4];
            self.r17v_full = [0; 4];
            self.r17v_n = [0; 4];
            self.r17v_cur_armed = false;
            self.r18v_inited = false;
            self.r18v_cursor_valid = false;
            self.r18v_hist_n = 0;
            self.r18v_pair_mask = 0;
            self.r18v_pause_mask = 0;
            self.r18v_n = 0;
            self.r18v_prop_active = false;
            self.r18v_prop_mass = false;
            self.r18v_cur_n = 0;
            self.r19v_table.clear();
            self.r19v_table.resize(3 * 4096, R19VEntry::default());
            self.r19v_h = [[0; 3]; 3];
            self.r19v_hn = [0; 3];
            self.r19v_run = [0; 3];
            self.r19v_zc = [[0; 4]; 3];
            self.r19v_nc = [[0; 4]; 3];
            self.r19v_pair = [0; 3];
            self.r19v_n = [0; 3];
            self.r19v_prop_active = [false; 3];
            self.r19v_prop_step = [0; 3];
            self.r19v_prop_run = [0; 3];
            self.r19v_cur_n = 0;
            self.r20v_cand_valid = false;
            self.r20v_cand_s = 0;
            self.r20v_row_recovered = false;
            self.r20v_commit_recovered = false;
            self.r20v_mask = 0;
            self.r20v_n = 0;
        }
    }

    #[inline]
    fn r21_insert(&mut self, key: u32, pos: u32) {
        let tag = key.wrapping_add(1);
        let b = (((key.wrapping_mul(0x9E37_79B1) >> 21) as usize) & 2047) * 2;
        let e = &mut self.r21_tbl[b..b + 2];
        if e[0].tag == tag {
            if e[0].pos != pos {
                e[1] = R21AlignEntry { tag, pos };
            }
            return;
        }
        if e[1].tag == tag {
            if e[1].pos != pos {
                e[0] = R21AlignEntry { tag, pos };
            }
            return;
        }
        if e[0].tag == 0 {
            e[0] = R21AlignEntry { tag, pos };
        } else if e[1].tag == 0 {
            e[1] = R21AlignEntry { tag, pos };
        } else {
            e[0] = e[1];
            e[1] = R21AlignEntry { tag, pos };
        }
    }

    #[inline]
    fn r21_probe(&self, key: u32) -> Option<u32> {
        let tag = key.wrapping_add(1);
        let b = (((key.wrapping_mul(0x9E37_79B1) >> 21) as usize) & 2047) * 2;
        let e0 = self.r21_tbl[b];
        let e1 = self.r21_tbl[b + 1];
        let m0 = e0.tag == tag;
        let m1 = e1.tag == tag;
        if m0 && m1 {
            if e0.pos == e1.pos {
                Some(e0.pos)
            } else {
                None
            }
        } else if m0 {
            Some(e0.pos)
        } else if m1 {
            Some(e1.pos)
        } else {
            None
        }
    }

    #[inline]
    fn r25_key_probe(&self, x: usize) -> Option<usize> {
        let w = self.r21_w;
        if w < 10 || x < 9 || x >= w || self.r21_ch == 0 {
            return None;
        }
        let key_lane = if self.config.lifted_rgb && self.r21_ch >= 2 {
            1usize
        } else {
            0usize
        };
        let base = key_lane * w;
        let x0 = x - 8;
        let mut key = 0u32;
        for k in 0..8usize {
            let xi = x0 + k;
            let h = self.r21_row[base + xi]
                .wrapping_sub(self.r21_row[base + xi - 1])
                & 7;
            key |= (h as u32) << (3 * k);
        }
        if let Some(t0) = self.r21_probe(key) {
            Some(((t0 as usize) + w - (x0 % w)) % w)
        } else {
            None
        }
    }

    #[inline]
    fn r25_confirm(&self, shift: usize, x0: usize) -> bool {
        let w = self.r21_w;
        if w < 10 || self.r21_ch == 0 || self.r25_base_h.len() != w {
            return false;
        }
        let key_lane = if self.config.lifted_rgb && self.r21_ch >= 2 {
            1usize
        } else {
            0usize
        };
        let base = key_lane * w;
        let mut hits = 0u32;
        for k in 8..16usize {
            let xi = x0 + k;
            if xi == 0 || xi >= w {
                return false;
            }
            let h = self.r21_row[base + xi]
                .wrapping_sub(self.r21_row[base + xi - 1])
                & 7;
            if h == self.r25_base_h[(xi + shift) % w] {
                hits += 1;
            }
        }
        hits >= 7
    }

    fn r21_build_row0(&mut self) {
        let w = self.r21_w;
        if w < 10 || self.r21_ch == 0 {
            self.r21_tbl_ready = false;
            return;
        }
        let key_lane = if self.config.lifted_rgb && self.r21_ch >= 2 {
            1usize
        } else {
            0usize
        };
        let base = key_lane * w;
        let mut h = vec![0u8; w];
        for x in 0..w {
            let prev = if x == 0 {
                self.r21_row[base + w - 1]
            } else {
                self.r21_row[base + x - 1]
            };
            h[x] = self.r21_row[base + x].wrapping_sub(prev) & 7;
        }
        if self.r25_base_h.len() != w {
            self.r25_base_h.resize(w, 0);
        }
        self.r25_base_h.copy_from_slice(&h);
        self.r21_tbl.fill(R21AlignEntry::default());
        for t in 0..w {
            let mut key = 0u32;
            for k in 0..8usize {
                key |= (h[(t + k) % w] as u32) << (3 * k);
            }
            self.r21_insert(key, t as u32);
        }
        self.r21_tbl_ready = true;
    }

    fn r21_finish_row(&mut self, y: usize) {
        let w = self.r21_w;
        let ch = self.r21_ch;
        if w == 0 || ch == 0 {
            return;
        }
        if y == 0 {
            self.r21_build_row0();
            for lane in 0..ch {
                let base = lane * w;
                for x in 0..w {
                    let p = if x > 0 {
                        self.r21_row[base + x].wrapping_sub(self.r21_row[base + x - 1])
                    } else {
                        0
                    };
                    self.r21_p_cur[base + x] = p;
                    self.r21_c_cur[base + x] = 0;
                }
            }
            self.r21_p_valid_cur.fill(0);
            for t in 1..w {
                self.r21_p_valid_cur[t] = 1;
            }
            self.r21_prev_shift = 0;
            self.r23_p2.fill(0);
            self.r23_valid2.fill(0);
            self.r23_last1 = 0;
            self.r23_last2 = -1;
            return;
        }
        if !self.r21_aligned {
            return;
        }
        let s = self.r21_shift;
        let prev_s = self.r21_prev_shift;
        let old_last1 = self.r23_last1;
        self.r23_p2.copy_from_slice(&self.r21_p_cur);
        self.r23_valid2.copy_from_slice(&self.r21_p_valid_cur);
        for lane in 0..ch {
            let base = lane * w;
            for x in 0..w {
                let t = (x + s) % w;
                if x == 0 {
                    self.r21_p_next[base + s] = 0;
                    self.r21_c_next[base + x] = 0;
                } else {
                    let h = self.r21_row[base + x].wrapping_sub(self.r21_row[base + x - 1]);
                    self.r21_p_next[base + t] = h.wrapping_sub(self.r21_c_cur[base + x]);
                    let xprev = (t + w - prev_s) % w;
                    if x % 4 != 0 {
                        self.r21_c_next[base + x] = 0;
                    } else {
                        let src_li = (base + xprev) * 2;
                        let src_votes = self.r29_cnt[src_li]
                            .wrapping_add(self.r29_cnt[src_li + 1]);
                        let admit = xprev % 4 != 0 || src_votes >= 8;
                        if admit {
                            let obs = h.wrapping_sub(self.r21_p_cur[base + t]);
                            let ci = (base + x) * 2;
                            let v0 = self.r29_val[ci];
                            let v1 = self.r29_val[ci + 1];
                            let mut c0 = self.r29_cnt[ci];
                            let mut c1 = self.r29_cnt[ci + 1];
                            if c0 > 0 && v0 == obs {
                                c0 += 1;
                            } else if c1 > 0 && v1 == obs {
                                c1 += 1;
                            } else if c0 == 0 {
                                self.r29_val[ci] = obs;
                                c0 = 1;
                            } else if c1 == 0 {
                                self.r29_val[ci + 1] = obs;
                                c1 = 1;
                            } else if c0 <= c1 {
                                self.r29_val[ci] = obs;
                                c0 = 1;
                            } else {
                                self.r29_val[ci + 1] = obs;
                                c1 = 1;
                            }
                            if c0 + c1 >= 32 {
                                c0 >>= 1;
                                c1 >>= 1;
                            }
                            self.r29_cnt[ci] = c0;
                            self.r29_cnt[ci + 1] = c1;
                            let w0 = self.r29_val[ci];
                            let w1 = self.r29_val[ci + 1];
                            let c = if c0 > 0 && c1 == 0 {
                                w0
                            } else if c1 > 0 && c0 == 0 {
                                w1
                            } else if c0 >= 3 && c0 >= c1 + 2 {
                                w0
                            } else if c1 >= 3 && c1 >= c0 + 2 {
                                w1
                            } else {
                                self.r21_c_cur[base + x]
                            };
                            self.r21_c_next[base + x] = c;
                        } else {
                            self.r21_c_next[base + x] = self.r21_c_cur[base + x];
                        }
                    }
                }
            }
        }
        self.r21_p_valid_next.fill(1);
        if s < w {
            self.r21_p_valid_next[s] = 0;
        }
        std::mem::swap(&mut self.r21_p_cur, &mut self.r21_p_next);
        std::mem::swap(&mut self.r21_c_cur, &mut self.r21_c_next);
        std::mem::swap(&mut self.r21_p_valid_cur, &mut self.r21_p_valid_next);
        self.r21_prev_shift = s;
        self.r23_last2 = old_last1;
        self.r23_last1 = y as i32;
    }

    /// Fit per-tile linear predictor weights from the already decoded tile
    /// row above. Deterministic and identical on encoder and decoder.
    fn fit_flat_tile_row(&mut self, img: &ImageData, y: usize) {
        debug_assert_eq!(self.tile_aw, 1);
        let w = img.width as usize;
        let ch = img.channels as usize;
        let ntx = self.flat_tile_cols;
        let default = [88i32, -48, 44, -4, 0, -40, 0, -18];
        if y == 0 || ch < 3 || w == 0 {
            for tx in 0..ntx {
                for ci in 0..3 {
                    let slot = tx * 3 + ci;
                    let base = slot * 8;
                    for i in 0..8 {
                        self.flat_tile_w[base + i] = default[i];
                    }
                    if self.tile_row_ols {
                        self.tile_ga[slot] = [0; FLAT_TILE_GA_LEN];
                        self.tile_gb[slot] = [0; 8];
                    }
                }
            }
            return;
        }
        let y0 = y.saturating_sub(FLAT_TILE_SIZE);
        let samples = img.samples.as_slice();
        let sp = samples.as_ptr();
        let row_stride = w * ch;
        for tx in 0..ntx {
            let x0 = tx * FLAT_TILE_SIZE;
            let x1 = (x0 + FLAT_TILE_SIZE).min(w);
            let tile_w = x1 - x0;
            let interior = y0 >= 2 && x0 >= 2 && x1 < w;
            for ci in 0..3usize {
                let mut packed = [0i32; FLAT_TILE_GA_LEN];
                let mut b = [0i32; 8];
                let nfeat = if ci == 0 { 5 } else { 8 };
                if interior {
                    unsafe {
                        for yy in y0..y {
                            let base = yy * row_stride + x0 * ch + ci;
                            for off in 0..tile_w {
                                let idx = base + off * ch;
                                let xv = *sp.add(idx) as i32;
                                let lv = *sp.add(idx - ch) as i32;
                                let uv = *sp.add(idx - row_stride) as i32;
                                let ulv = *sp.add(idx - row_stride - ch) as i32;
                                let urv = *sp.add(idx - row_stride + ch) as i32;
                                let llv = *sp.add(idx - 2 * ch) as i32;
                                let uuv = *sp.add(idx - 2 * row_stride) as i32;
                                let mut f = [0i32; 12];
                                f[0] = flat_s(uv - lv);
                                f[1] = flat_s(ulv - lv);
                                f[2] = flat_s(urv - lv);
                                f[3] = flat_s(llv - lv);
                                f[4] = flat_s(uuv - lv);
                                if ci > 0 {
                                    let pc = *sp.add(idx - 1) as i32;
                                    let pcl = *sp.add(idx - 1 - ch) as i32;
                                    let pcu = *sp.add(idx - 1 - row_stride) as i32;
                                    f[5] = flat_s(pc - pcl);
                                    f[6] = flat_s(pcl - lv);
                                    f[7] = flat_s(pc - pcu);
                                }
                                flat_tile_gram_add::<1>(&mut packed, &mut b, &f, flat_s(xv - lv), nfeat);
                            }
                        }
                    }
                } else {
                    let get = |xx: usize, yy: usize, cc: usize| -> i32 {
                        samples[(yy * w + xx) * ch + cc] as i32
                    };
                    for yy in y0..y {
                        for xx in x0..x1 {
                            let xv = get(xx, yy, ci);
                            let lv = if xx > 0 { get(xx - 1, yy, ci) } else { 0 };
                            let uv = if yy > 0 { get(xx, yy - 1, ci) } else { 0 };
                            let ulv = if xx > 0 && yy > 0 { get(xx - 1, yy - 1, ci) } else { 0 };
                            let urv = if yy > 0 && xx + 1 < w { get(xx + 1, yy - 1, ci) } else { 0 };
                            let llv = if xx >= 2 { get(xx - 2, yy, ci) } else { 0 };
                            let uuv = if yy >= 2 { get(xx, yy - 2, ci) } else { 0 };
                            let mut f = [0i32; 12];
                            f[0] = flat_s(uv - lv);
                            f[1] = flat_s(ulv - lv);
                            f[2] = flat_s(urv - lv);
                            f[3] = flat_s(llv - lv);
                            f[4] = flat_s(uuv - lv);
                            if ci > 0 {
                                let pc = get(xx, yy, ci - 1);
                                let pcl = if xx > 0 { get(xx - 1, yy, ci - 1) } else { 0 };
                                let pcu = if yy > 0 { get(xx, yy - 1, ci - 1) } else { 0 };
                                f[5] = flat_s(pc - pcl);
                                f[6] = flat_s(pcl - lv);
                                f[7] = flat_s(pc - pcu);
                            }
                            flat_tile_gram_add::<1>(&mut packed, &mut b, &f, flat_s(xv - lv), nfeat);
                        }
                    }
                }
                let slot = tx * 3 + ci;
                if self.tile_row_ols {
                    self.tile_ga[slot] = packed;
                    self.tile_gb[slot] = b;
                }
                let mut aug = [[0f64; 9]; 8];
                for i in 0..8 {
                    for j in 0..8 {
                        aug[i][j] = packed[FLAT_TILE_GA_MAP[i][j] as usize] as f64;
                    }
                    aug[i][i] += self.tile_ridge;
                    aug[i][8] = b[i] as f64;
                }
                for col in 0..8 {
                    let mut piv = col;
                    for r in (col + 1)..8 {
                        if aug[r][col].abs() > aug[piv][col].abs() {
                            piv = r;
                        }
                    }
                    if piv != col {
                        aug.swap(piv, col);
                    }
                    let diag = aug[col][col];
                    if diag.abs() < 1e-12 {
                        continue;
                    }
                    for r in (col + 1)..8 {
                        let fac = aug[r][col] / diag;
                        if fac != 0.0 {
                            for c in col..9 {
                                aug[r][c] -= fac * aug[col][c];
                            }
                        }
                    }
                }
                let mut wv = [0f64; 8];
                for i in (0..8).rev() {
                    let diag = aug[i][i];
                    if diag.abs() < 1e-12 {
                        wv[i] = 0.0;
                        continue;
                    }
                    let mut sum = aug[i][8];
                    for j in (i + 1)..8 {
                        sum -= aug[i][j] * wv[j];
                    }
                    wv[i] = sum / diag;
                }
                let base = (tx * 3 + ci) * 8;
                for i in 0..8 {
                    self.flat_tile_w[base + i] =
                        (wv[i] * 256.0).round().clamp(-2048.0, 2047.0) as i32;
                }
            }
        }
    }

    fn solve_flat_tile_weights(&mut self) {
        let ntx = self.flat_tile_cols;
        let decay = self.tile_dec > 0;
        for slot in 0..(ntx * 3) {
            if decay {
                flat_tile_decay_i32(&mut self.tile_ga[slot], FLAT_TILE_GA_LEN - 4);
                flat_tile_decay_i32(&mut self.tile_gb[slot], 8);
            }
            let mut aug = [[0f64; 9]; 8];
            {
                let ga = &self.tile_ga[slot];
                let gb = &self.tile_gb[slot];
                for i in 0..8 {
                    for j in 0..8 {
                        aug[i][j] = ga[FLAT_TILE_GA_MAP[i][j] as usize] as f64;
                    }
                    aug[i][i] += self.tile_ridge;
                    aug[i][8] = gb[i] as f64;
                }
            }
            for col in 0..8 {
                let mut piv = col;
                for r in (col + 1)..8 {
                    if aug[r][col].abs() > aug[piv][col].abs() {
                        piv = r;
                    }
                }
                if piv != col {
                    aug.swap(piv, col);
                }
                let diag = aug[col][col];
                if diag.abs() < 1e-12 {
                    continue;
                }
                for r in (col + 1)..8 {
                    let fac = aug[r][col] / diag;
                    if fac != 0.0 {
                        for c in col..9 {
                            aug[r][c] -= fac * aug[col][c];
                        }
                    }
                }
            }
            let mut wv = [0f64; 8];
            for i in (0..8).rev() {
                let diag = aug[i][i];
                if diag.abs() < 1e-12 {
                    wv[i] = 0.0;
                    continue;
                }
                let mut sum = aug[i][8];
                for j in (i + 1)..8 {
                    sum -= aug[i][j] * wv[j];
                }
                wv[i] = sum / diag;
            }
            let base = slot * 8;
            for i in 0..8 {
                self.flat_tile_w[base + i] =
                    (wv[i] * 256.0).round().clamp(-2048.0, 2047.0) as i32;
            }
        }
    }

    #[inline]
    fn tile14_nf(tile15_on: bool, ci: usize) -> (usize, &'static [u8]) {
        if tile15_on {
            match ci {
                0 => (TILE14_F0_V15.len(), &TILE14_F0_V15),
                1 => (TILE14_F1_V15.len(), &TILE14_F1_V15),
                _ => (TILE14_F2.len(), &TILE14_F2),
            }
        } else {
            match ci {
                0 => (TILE14_F0.len(), &TILE14_F0),
                1 => (TILE14_F1.len(), &TILE14_F1),
                _ => (TILE14_F2.len(), &TILE14_F2),
            }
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
        let pc: i32 = if self.tile27_on {
            if self.tile29_on && !self.small28 {
                if ci == 0 { 4 } else if ci == 2 { 6 } else { 1 }
            } else if ci == 0 { 5 } else if ci == 2 { 9 } else { 1 }
        } else if ci == 0 { 8 } else if ci == 2 { 16 } else { 1 };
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
                let (nf, list) = Self::tile14_nf(self.tile15_on, ci);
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
        if self.tile21_on {
            let t22 = self.tile22_on;
            let t23 = self.tile23_on;
            let t26 = self.tile26_on;
            let t27 = self.tile27_on;
            let t29 = self.tile29_on && !self.small28;
            for slot in 0..slots {
                let off_a = ring_base_a + slot * TILE14_GA_LEN;
                let off_b = ring_base_b + slot * TILE14_B_LEN;
                let row_a = &mut self.tile14_row_a[slot];
                let row_b = &mut self.tile14_row_b[slot];
                let tot_a = &mut self.tile14_tot_a[slot];
                let tot_b = &mut self.tile14_tot_b[slot];
                let ring_a = &mut self.tile14_ring_a[off_a..off_a + TILE14_GA_LEN];
                let ring_b = &mut self.tile14_ring_b[off_b..off_b + TILE14_B_LEN];
                if t27 {
                    match slot % 3 {
                        0 => tile14_roll_only::<24>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        1 => tile14_roll_only::<26>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        _ => if t29 {
                            tile14_roll_only::<35>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old)
                        } else {
                            tile14_roll_only::<34>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old)
                        },
                    }
                } else if t26 {
                    match slot % 3 {
                        0 => tile14_roll_only::<24>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        1 => tile14_roll_only::<26>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        _ => tile14_roll_only::<32>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                    }
                } else if t23 {
                    match slot % 3 {
                        0 => tile14_roll_only::<24>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        1 => tile14_roll_only::<26>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        _ => tile14_roll_only::<31>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                    }
                } else if t22 {
                    match slot % 3 {
                        0 => tile14_roll_only::<24>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        1 => tile14_roll_only::<25>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        _ => tile14_roll_only::<28>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                    }
                } else {
                    match slot % 3 {
                        0 => tile14_roll_only::<21>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        1 => tile14_roll_only::<22>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                        _ => tile14_roll_only::<28>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, have_old),
                    }
                }
            }
            for slot in 0..slots {
                if t27 {
                    match slot % 3 {
                        0 => self.tile14_solve_pool::<24>(slot, ring_base_a, ring_base_b),
                        1 => self.tile14_solve_pool::<26>(slot, ring_base_a, ring_base_b),
                        _ => if t29 {
                            self.tile14_solve_pool::<35>(slot, ring_base_a, ring_base_b)
                        } else {
                            self.tile14_solve_pool::<34>(slot, ring_base_a, ring_base_b)
                        },
                    }
                } else if t26 {
                    match slot % 3 {
                        0 => self.tile14_solve_pool::<24>(slot, ring_base_a, ring_base_b),
                        1 => self.tile14_solve_pool::<26>(slot, ring_base_a, ring_base_b),
                        _ => self.tile14_solve_pool::<32>(slot, ring_base_a, ring_base_b),
                    }
                } else if t23 {
                    match slot % 3 {
                        0 => self.tile14_solve_pool::<24>(slot, ring_base_a, ring_base_b),
                        1 => self.tile14_solve_pool::<26>(slot, ring_base_a, ring_base_b),
                        _ => self.tile14_solve_pool::<31>(slot, ring_base_a, ring_base_b),
                    }
                } else if t22 {
                    match slot % 3 {
                        0 => self.tile14_solve_pool::<24>(slot, ring_base_a, ring_base_b),
                        1 => self.tile14_solve_pool::<25>(slot, ring_base_a, ring_base_b),
                        _ => self.tile14_solve_pool::<28>(slot, ring_base_a, ring_base_b),
                    }
                } else {
                    match slot % 3 {
                        0 => self.tile14_solve_pool::<21>(slot, ring_base_a, ring_base_b),
                        1 => self.tile14_solve_pool::<22>(slot, ring_base_a, ring_base_b),
                        _ => self.tile14_solve_pool::<28>(slot, ring_base_a, ring_base_b),
                    }
                }
            }
            return;
        }
        let t15 = self.tile15_on;
        let t16 = self.tile16_on;
        for slot in 0..slots {
            let base = slot * TILE14_B_LEN;
            let sh = self.t17_shift[slot % 3];
            let off_a = ring_base_a + slot * TILE14_GA_LEN;
            let off_b = ring_base_b + slot * TILE14_B_LEN;
            let row_a = &mut self.tile14_row_a[slot];
            let row_b = &mut self.tile14_row_b[slot];
            let tot_a = &mut self.tile14_tot_a[slot];
            let tot_b = &mut self.tile14_tot_b[slot];
            let ring_a = &mut self.tile14_ring_a[off_a..off_a + TILE14_GA_LEN];
            let ring_b = &mut self.tile14_ring_b[off_b..off_b + TILE14_B_LEN];
            let w_out = &mut self.tile14_w[base..base + TILE14_B_LEN];
            if t16 {
                match slot % 3 {
                    0 => tile14_roll_solve::<21>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                    1 => tile14_roll_solve::<22>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                    _ => tile14_roll_solve::<28>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                }
            } else if t15 {
                match slot % 3 {
                    0 => tile14_roll_solve::<18>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                    1 => tile14_roll_solve::<21>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                    _ => tile14_roll_solve::<26>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                }
            } else {
                match slot % 3 {
                    0 => tile14_roll_solve::<14>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                    1 => tile14_roll_solve::<17>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                    _ => tile14_roll_solve::<26>(row_a, row_b, tot_a, tot_b, ring_a, ring_b, w_out, have_old, sh),
                }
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
        let k = self.flat_rm_maps;
        let step = lanes * k;
        let idx = (x * lanes + c) * k;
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
            let prev_ch = if c > 0 && idx >= k { cur.add(idx - k) } else { zero };
            let mut bases = [0usize; 8];
            let mut masses = [0u32; 8];
            let mut preds = [0i32; 8];
            let cq = c & 3;
            let v10 = self.flat_model_v10;
            let hist_stride = if self.tile27_on {
                512
            } else if v10 {
                FLAT_RM_HIST_V10
            } else {
                FLAT_RM_HIST
            };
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
                    let h = if v10 {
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
                        if self.tile21_on && *self.flat_rm_sel.get_unchecked(a) as usize == 6 {
                            bin = ((self.flat_tile_pred as u32 >> 6) & 3) as usize;
                        }
                        if self.tile27_on && a == 7 {
                            let bin3 = ((self.flat_tile_pred as u32 >> 4) & 7) as usize;
                            (q << 5) | (bin3 << 2) | (cq & 3)
                        } else {
                            (q << 4) | (bin << 2) | (cq & 3)
                        }
                    } else {
                        (q << 2) | (cq & 3)
                    };
                    let base = (a * hist_stride + h) * FLAT_RM_ROW;
                    *bases.get_unchecked_mut(a) = base;
                    *masses.get_unchecked_mut(a) = *cdf_ptr.add(base + 256) as u32;
                    let e = *self.flat_rm_sel.get_unchecked(a) as usize;
                    let pbyte = if self.flat_tile_on && (e == 6 || (self.tile27_on && e == 7)) {
                        self.flat_tile_pred
                    } else if v10 && e == 5 {
                        self.flat_med_ref as i32
                    } else {
                        self.preds.get_unchecked(e).pred as i32
                    };
                    *preds.get_unchecked_mut(a) = pbyte;
                }};
            }
            if k == 5 {
                rm_setup!(0);
                rm_setup!(1);
                rm_setup!(2);
                rm_setup!(3);
                rm_setup!(4);
            } else if k == 6 {
                rm_setup!(0);
                rm_setup!(1);
                rm_setup!(2);
                rm_setup!(3);
                rm_setup!(4);
                rm_setup!(5);
            } else if k == 8 {
                rm_setup!(0);
                rm_setup!(1);
                rm_setup!(2);
                rm_setup!(3);
                rm_setup!(4);
                rm_setup!(5);
                rm_setup!(6);
                rm_setup!(7);
            } else if k == 7 {
                rm_setup!(0);
                rm_setup!(1);
                rm_setup!(2);
                rm_setup!(3);
                rm_setup!(4);
                rm_setup!(5);
                rm_setup!(6);
            } else {
                for a in 0..k {
                    rm_setup!(a);
                }
            }
            self.flat_rm_base = bases;
            self.flat_rm_mass = masses;
            self.flat_rm_upper = [0; 8];
            self.flat_rm_preds = preds;
        }
    }

    /// Dedicated start-of-byte path for the four-context, five-predictor
    /// flat-top5 profile. It avoids the general v18 reference/hash prelude.
    #[inline]
    fn start_byte_flat_top5(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        if self.flat_full {
            match c {
                0 => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 0>(img, x, y, 0, aux),
                1 => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 1>(img, x, y, 1, aux),
                2 => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 2>(img, x, y, 2, aux),
                _ => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 255>(img, x, y, c, aux),
            }
        } else if self.flat_fast {
            if self.flat_compact_on {
                match c {
                    0 => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 0>(img, x, y, 0, aux),
                    1 => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 1>(img, x, y, 1, aux),
                    2 => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 2>(img, x, y, 2, aux),
                    _ => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 255>(img, x, y, c, aux),
                }
            } else {
                match c {
                    0 => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 0>(img, x, y, 0, aux),
                    1 => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 1>(img, x, y, 1, aux),
                    2 => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 2>(img, x, y, 2, aux),
                    _ => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 255>(img, x, y, c, aux),
                }
            }
        } else if self.flat_all && !self.flat_uni {
            self.start_byte_flat_top5_impl::<true, true, false, false, false, false, 255>(img, x, y, c, aux);
        } else {
            self.start_byte_flat_top5_impl::<false, false, false, false, false, false, 255>(img, x, y, c, aux);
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
        if self.flat_full {
            match c {
                0 => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 0>(img, x, y, 0, aux),
                1 => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 1>(img, x, y, 1, aux),
                2 => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 2>(img, x, y, 2, aux),
                _ => self.start_byte_flat_top5_impl::<true, false, false, false, false, false, 255>(img, x, y, c, aux),
            }
        } else if self.flat_fast {
            if self.flat_compact_on {
                match c {
                    0 => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 0>(img, x, y, 0, aux),
                    1 => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 1>(img, x, y, 1, aux),
                    2 => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 2>(img, x, y, 2, aux),
                    _ => self.start_byte_flat_top5_impl::<true, true, true, true, true, true, 255>(img, x, y, c, aux),
                }
            } else {
                match c {
                    0 => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 0>(img, x, y, 0, aux),
                    1 => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 1>(img, x, y, 1, aux),
                    2 => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 2>(img, x, y, 2, aux),
                    _ => self.start_byte_flat_top5_impl::<true, true, true, true, true, false, 255>(img, x, y, c, aux),
                }
            }
        } else {
            self.start_byte_flat_top5(img, x, y, c, aux);
        }
    }

    #[inline(never)]
    fn start_byte_flat_top5_impl<
        const ALL: bool,
        const V21: bool,
        const UNI: bool,
        const NOMATCH: bool,
        const EXT: bool,
        const COMPACT: bool,
        const C: usize,
    >(
        &mut self,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        aux: u32,
    ) {
        let c = if C < 3 { C } else { c };
        let v21_flag: bool = if ALL { V21 } else { self.flat_v21 };
        let uni_flag: bool = if ALL { UNI } else { self.flat_uni };
        let nomatch_flag: bool = if ALL { NOMATCH } else { self.flat_uni };
        let ext_flag: bool = if ALL { EXT } else { self.flat_uni };
        let opt_flag: bool = if ALL && UNI { true } else { self.flat_v22 };
        let compact_flag: bool = if ALL { COMPACT } else { self.flat_compact_on };
        self.flat_bin_table = if c & 1 == 0 {
            &FLAT_RES_BIN_CHROMA
        } else {
            &FLAT_RES_BIN_GREEN
        };
        self.cur_x = x as u32;
        self.cur_y = y as u32;
        self.cur_c = c as u8;
        self.flat_rm_bypass = false;
        if self.tile14_on {
            if x == 0 && c == 0 {
                self.tile14_begin_row(y);
            }
        } else if self.flat_tile_on && x == 0 && c == 0 {
            if y % FLAT_TILE_SIZE == 0 {
                self.fit_flat_tile_row(img, y);
            } else if self.tile_row_ols {
                self.solve_flat_tile_weights();
            }
        }
        if !opt_flag || (uni_flag && !nomatch_flag) {
            if ALL && !V21 {
                self.matchm.begin_byte_lite();
            } else {
                self.matchm.begin_byte();
            }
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
        if c == 0 && !self.channel_planar {
            self.fill_source_cache(&f, x, y, interior, l);
        }
        let (pc_cur, pc_left) = if !self.channel_planar && c > 0 {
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
        let green_dd = if c == 1 && !self.channel_planar {
            flat_s(pc_cur as i32 - pc_left as i32)
        } else {
            0
        };
        let (pc2_cur, pc2_left) = if !self.channel_planar && c > 1 {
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
        let v2 = ALL || (ALL || self.flat_v2);
        let v3 = ALL || (ALL || self.flat_v3);
        let v4 = (ALL || self.flat_v4) && self.config.flat_mode < 14;
        let v6 = ALL || (ALL || self.flat_v6);
        let v7 = ALL || (ALL || self.flat_v7);
        let v8 = ALL || (ALL || self.flat_v8);
        let v10 = ALL || (ALL || self.flat_v10);
        let v11 = ALL || (ALL || self.flat_v11);
        let v12 = ALL || (ALL || self.flat_v12);
        let v13 = ALL || (ALL || self.flat_v13);
        let v14 = (ALL || self.flat_v14);
        let sat_r = (ALL || self.flat_v5)
            && c == 1
            && !self.channel_planar
            && x > 0
            && {
                let rr = self.src_cache.l & 255;
                rr == 0 || rr == 255
            };
        self.flat_green_sat = sat_r;
        let chroma = c == 0 || c == 2;
        let all_eq = v3 && l == u && l == ul && l == ur;
        let med = if all_eq {
            l
        } else if v2 && chroma {
            let lw = l as i32;
            let uw = lw + flat_s(u as i32 - lw);
            let ulw = lw + flat_s(ul as i32 - lw);
            flat_b(flat_m(lw, uw, ulw)) as u32
        } else {
            med_predict(l, u, ul)
        };
        let dabs = |a: u32, b: u32| -> i32 {
            let d = if v2 && chroma {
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
        } else if v2 && chroma {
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
        } else if v2 && chroma {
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
        let res_act_eff = if v3 { transfer_act } else { act };
        self.flat_res_base = ((c * 32 + res_act_eff as usize) << 5);

        let v7_blue_interior =
            v7 && c == 2 && x > 0 && y > 0 && !self.channel_planar;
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
        let v13_blue_flat3 = v13
            && v7_blue_interior
            && (((self.src_cache.l ^ self.src_cache.u)
                | (self.src_cache.l ^ self.src_cache.ul))
                & 0x00ff_0000)
                == 0;
        let v13_blue_flat4 = v13_blue_flat3
            && x + 1 < img.width as usize
            && (self.src_cache.l ^ self.src_cache.ur) & 0x00ff_0000 == 0;
        let v11_blue_eg0 = v11
            && v7_blue_interior
            && activity != 0
            && b7_eg == 0;
        let v11_blue_disagree = v11_blue_eg0 && b7_er == 0;
        let v11_blue_off = if v11_blue_eg0 {
            flat_s(b7_med - pc_cur as i32 - med as i32)
        } else {
            0
        };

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
        if (ALL || self.flat_v19) {
            if c > 0 {
                let rsh = c.min(3) as u32 * 8;
                let raw_l = (self.src_cache.l >> rsh) & 0xff;
                let q = if (ALL || self.flat_v20) && c == 2 {
                    (flat_s(pc_cur as i32 - pc2_cur as i32).clamp(-3, 3) + 4)
                        as u32
                } else {
                    (flat_s(pc_cur as i32 - pc_left as i32).clamp(-7, 7) + 8)
                        as u32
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
        } else if (ALL || self.flat_v15) {
            let sh = c.min(3) as u32 * 8 + 4;
            let rl = (self.src_cache.l >> sh) & 15;
            let ru = (self.src_cache.u >> sh) & 15;
            let rul = (self.src_cache.ul >> sh) & 15;
            let rur = (self.src_cache.ur >> sh) & 15;
            let pair_a = Q4_PAIR_MIX[((rl << 4) | ru) as usize];
            let pair_b = Q4_PAIR_MIX[((rul << 4) | rur) as usize];
            self.hashes[8] = mix2(mix2(pair_a, pair_b), salt);
        } else {
            let pair_a = Q4_PAIR_MIX[(((l >> 4) << 4) | (u >> 4)) as usize];
            let pair_b = Q4_PAIR_MIX[(((ul >> 4) << 4) | (ur >> 4)) as usize];
            self.hashes[8] = mix2(mix2(pair_a, pair_b), salt);
        }
        if uni_flag {
            // V21 unified directional cross-channel delta contexts (slots 4/5/7).
            let has_prev = !self.channel_planar && c > 0;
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
            if (COMPACT || self.tuning.model_mask & (1 << 4) != 0)
                && !(self.flat_model_v9 && c <= 1)
            {
            self.hashes[4] = if has_prev {
                mix2(
                    mix2(salt ^ 0x1111_0003, l),
                    mix2(pdh, 0x1234 | 0x10000),
                )
            } else {
                mix2(salt ^ 0x2222_0003, (cur_dh << 8) | u)
            };
            }
            if (COMPACT || self.tuning.model_mask & (1 << 5) != 0)
                && !(self.flat_model_v9 && c == 0)
            {
            self.hashes[5] = if has_prev {
                mix2(
                    mix2(salt ^ 0x1111_0004, u),
                    mix2(pdv, 0x2345 | 0x10000),
                )
            } else {
                mix2(salt ^ 0x2222_0004, (cur_dv << 8) | l)
            };
            }
            if (COMPACT || self.tuning.model_mask & (1 << 7) != 0)
                && !(self.flat_model_v9 && c == 0)
            {
            self.hashes[7] = if has_prev {
                mix2(
                    mix2(salt ^ 0x1111_0006, ur),
                    mix2(pdur, 0x4567 | 0x10000),
                )
            } else {
                mix2(
                    salt ^ 0x2222_0006,
                    (cur_dh << 12) | (cur_dv << 4) | (u >> 4),
                )
            };
            }
            if self.flat_model_v9 {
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
            }
            if ext_flag {
                let has_prev2 = !self.channel_planar && c > 1;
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
            }
        }
        self.flat_ctx1_byte = if (ALL || self.flat_v18) && c > 0 {
            pc_cur as u8
        } else {
            l as u8
        };
        if self.tuning.model_mask & (1 << 12) != 0 {
        self.hashes[12] = if !self.channel_planar && c > 0 {
            if v7_blue_interior && activity != 0 {
                let qg = (b7_eg.clamp(-3, 3) + 3) as u32;
                let key = if v12 && b7_eg != 0 && b7_er != 0 {
                    let de = b7_er - b7_eg;
                    if de != 0 {
                        0x2000 | (med << 4) | (qg << 1) | (de > 0) as u32
                    } else {
                        (med << 4) | (qg << 1) | 1
                    }
                } else {
                    let provenance = if b7_er == 0 { 0u32 } else { 1 };
                    let mut suffix = (qg << 1) | provenance;
                    if v11_blue_disagree && v11_blue_off != 0 {
                        suffix = 14 | (v11_blue_off > 0) as u32;
                    }
                    let mut key = (med << 4) | suffix;
                    if v11_blue_eg0 && b7_er != 0 && v11_blue_off == 0 {
                        key = 0x1000 | (med << 1) | (b7_er > 0) as u32;
                    }
                    key
                };
                mix2(salt ^ 0xA24B_AED5, key)
            } else if v6 && c == 2 && x > 0 && y > 0 && activity == 0 {
                if v8 && v7_blue_interior && b7_eg == 0 && b7_er != 0 {
                    let key = 0x800 | (l << 1) | (b7_er > 0) as u32;
                    mix2(salt ^ 0xD1B5_4A35, key)
                } else {
                    let eg = pc_cur as i32 - ((self.src_cache.med >> 8) & 255) as i32;
                    let q = (eg.clamp(-3, 3) + 3) as u32;
                    let base_key = (l << 3) | q;
                    let mut key = base_key;
                    if v10 && eg != 0 && ur != l {
                        let du = flat_s(ur as i32 - l as i32);
                        let agrees = du != 0 && ((du ^ eg) < 0);
                        if !agrees {
                            key = 0x1000 | (l << 4) | (q << 1);
                        }
                    }
                    mix2(salt ^ 0xD1B5_4A35, key)
                }
            } else {
                mix2(mix2(salt, pc_cur), mix2(pc_left, 0x0d))
            }
        } else if v10
            && !self.channel_planar
            && c == 0
            && x > 0
            && y > 0
            && x + 1 < img.width as usize
            && activity == 0
        {
            let d = flat_s(ur as i32 - l as i32);
            let q = (d.clamp(-2, 2) + 2) as u32;
            let key = (l << 4) | (q << 1) | (ll == l) as u32;
            mix2(salt ^ 0x6D2B_79F5, key)
        } else {
            mix2(mix2(salt, l), mix2(ll, u))
        };
        }
        if self.tuning.model_mask & (1 << 13) != 0
            && !(self.flat_model_v10 && c == 0)
        {
        self.hashes[13] = if !self.channel_planar && c >= 2 {
            if c == 2 {
                if v3 {
                    // Direct packed pair of the previous two channels at the
                    // current pixel. v3 replaces the noisy left-neighbour term.
                    mix2(salt, (pc2_cur << 8) | pc_cur)
                } else {
                    mix2(mix2(mix2(salt, pc2_cur), mix2(pc_cur, l)), 0x0e)
                }
            } else {
                let r0 = f.get(xi, yi, 0);
                let g = f.get(xi, yi, 1);
                mix2(mix2(mix2(salt, r0), mix2(g, l)), 0x0e)
            }
        } else if !self.channel_planar && c == 1 {
            if v3 {
                if v14
                    && x > 0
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
                    mix2(salt ^ 0x6D2B_79F5, key)
                } else {
                    let qd = grad8(green_dd);
                    mix2(mix2(salt, l), mix2(u, qd))
                }
            } else {
                mix2(mix2(salt, pc_cur), mix2(l, u))
            }
        } else if v3 {
            // Red-chroma v3 context: spatial neighbours plus plateau state.
            let flags = ((ul == l) as u32)
                | (((ul == u) as u32) << 1)
                | ((plateau as u32) << 2);
            mix2(mix2(mix2(salt, l), mix2(u, flags)), 0x0f)
        } else {
            mix2(mix2(mix2(salt, l), mix2(u, uul)), 0x0f)
        };
        }
        if self.flat_model_v10 && c == 0 {
            let key13 = ((l as u32) << 24)
                | ((u as u32) << 16)
                | ((ul as u32) << 8)
                | ur as u32;
            self.hashes[13] = mix2(salt, key13);
        }
        if v21_flag && (!uni_flag || nomatch_flag) {
            // V21 fifth context in the match input lane: previous channel's
            // raw-source 5-bit 2x2 neighbourhood (green is the previous raw
            // channel for red and blue, red for green).
            let c_eff = if c == 0 { 1 } else { c - 1 };
            let r5 = |p: u32, chn: usize| -> u32 {
                let sh = chn.min(3) as u32 * 8 + 3;
                (p >> sh) & 31
            };
            let rl = r5(self.src_cache.l, c_eff);
            let ru = r5(self.src_cache.u, c_eff);
            let rul = r5(self.src_cache.ul, c_eff);
            let rur = r5(self.src_cache.ur, c_eff);
            let key = rl | (ru << 5) | (rul << 10) | (rur << 15);
            self.flat_ctx5_hash = mix2(salt ^ 0x51A7_000B, key);
        }
        if ALL {
            let pb = 1u32;
            let ps = unsafe { *self.salts.get_unchecked(pb as usize) };
            let left_b = if (ALL || self.flat_v18) && c > 0 { pc_cur as u32 } else { l as u32 };
            let raw = ((c.min(3) as u32) << 16) | (pb << 8) | left_b;
            let masks = self.flat_masks.as_ptr();
            unsafe {
                if compact_flag {
                    let ct = self.flat_ct.as_ref().unwrap_unchecked();
                    ct[0].prefetch_premasked((raw as usize) & *masks);
                    if V21 && UNI && self.n_active_ctx >= 5 {
                        for a in 1..self.n_active_ctx {
                            let slot = *self.active_ctx.get_unchecked(a) as usize;
                            let idx = (*self.hashes.get_unchecked(slot) ^ ps) as usize
                                & *masks.add(a);
                            ct.get_unchecked(a).prefetch_premasked(idx);
                        }
                        if let Some(c5) = self.flat_ctx5.as_ref() {
                            let idx5 = (self.flat_ctx5_hash ^ ps) as usize
                                & self.flat_ctx5_mask;
                            c5.prefetch_premasked(idx5);
                        } else if let Some(c5) = self.flat_c5_16.as_ref() {
                            let idx5 = (self.flat_ctx5_hash ^ ps) as usize
                                & c5.mask();
                            c5.prefetch_premasked(idx5);
                        }
                    }
                } else {
                    self.counters
                        .get_unchecked(0)
                        .prefetch_premasked((raw as usize) & *masks);
                    if V21 && UNI && self.n_active_ctx >= 5 {
                        for a in 1..self.n_active_ctx {
                            let slot = *self.active_ctx.get_unchecked(a) as usize;
                            let idx = (*self.hashes.get_unchecked(slot) ^ ps) as usize
                                & *masks.add(a);
                            self.counters.get_unchecked(a).prefetch_premasked(idx);
                        }
                        if let Some(c5) = self.flat_ctx5.as_ref() {
                            let idx5 = (self.flat_ctx5_hash ^ ps) as usize
                                & self.flat_ctx5_mask;
                            c5.prefetch_premasked(idx5);
                        } else if let Some(c5) = self.flat_c5_16.as_ref() {
                            let idx5 = (self.flat_ctx5_hash ^ ps) as usize
                                & c5.mask();
                            c5.prefetch_premasked(idx5);
                        }
                    } else if !V21
                        && self.n_active_ctx == 4
                        && *self.active_ctx.get_unchecked(0) == 1
                        && *self.active_ctx.get_unchecked(1) == 8
                        && *self.active_ctx.get_unchecked(2) == 12
                        && *self.active_ctx.get_unchecked(3) == 13
                    {
                        let idx1 = (self.hashes[8] ^ ps) as usize & *masks.add(1);
                        self.counters.get_unchecked(1).prefetch_premasked(idx1);
                        let idx2 = (self.hashes[12] ^ ps) as usize & *masks.add(2);
                        self.counters.get_unchecked(2).prefetch_premasked(idx2);
                        let idx3 = (self.hashes[13] ^ ps) as usize & *masks.add(3);
                        self.counters.get_unchecked(3).prefetch_premasked(idx3);
                    }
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
        let uu32 = uu as i32;
        let uuu32 = uuu as i32;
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
        let (sp_h, sp_v, sp_d) = if ALL || self.flat_v16 {
            (2 * lw - llw, 2 * uw - uuw, urw - ulw)
        } else {
            (0, 0, 0)
        };
        let (p0, p1) = if ALL || self.flat_v16 {
            let p0 = out((31 * sp_h + sp_v) / 32 + 11 * sp_d / 32);
            let qmin = lw.min(uw).min(ulw).min(urw);
            let qmax = lw.max(uw).max(ulw).max(urw);
            let qmid = lw + uw + ulw + urw - qmin - qmax;
            let p1 = out(qmid / 2 + sp_d / 2);
            (p0, p1)
        } else {
            (if u == uu { u } else { med }, gap)
        };
        self.preds[0].set(p0);
        if v3 {
            self.preds[1].set_rel(p1);
        } else {
            self.preds[1].set(p1);
        }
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
        } else if v3 && chroma {
            flat_b(l32 + flat_s(u32 - l32) / 2 + flat_s(ur32 - ul32) / 4) as u32
        } else {
            c8((l32 + u32) / 2 + (ur32 - ul32) / 4)
        };
        let cc_horiz = if !self.channel_planar && c > 0 {
            l.wrapping_add(pc_cur).wrapping_sub(pc_left) & 255
        } else if self.flat_model_v9 && c == 0 {
            flat_b(l32 + flat_s(l32 - ll32) / 2) as u32
        } else {
            c8(l32 + (l32 - ll32) / 2)
        };
        let mut blue_ev_m1b = false;
        let mut blue_eg = 0i32;
        let mut blue_red_only = false;
        let mut p9a_bank_hit = false;
        let p21 = if c == 2 && x > 0 && y > 0 {
            let g0 = pc_cur as i32;
            let d0 = pc2_cur as i32;
            if (ALL || self.flat_v3) {
                let med_raw = self.src_cache.med;
                let (er, blue_med, eg) = if v7_blue_interior {
                    (b7_er, b7_med, b7_eg)
                } else {
                    (
                        flat_b(d0 + g0) - (med_raw & 0xff) as i32,
                        ((med_raw >> 16) & 0xff) as i32,
                        g0 - ((med_raw >> 8) & 0xff) as i32,
                    )
                };
                let mut e = er;
                let mut eg_v6 = 0i32;
                if v4 {
                    blue_ev_m1b = (er - eg).abs() > 3;
                    e = eg + (er - eg).clamp(-3, 3);
                    if v6 {
                        eg_v6 = eg;
                    }
                } else if v6 {
                    eg_v6 = eg;
                }
                if v6 {
                    blue_eg = eg_v6;
                    blue_red_only = !self.channel_planar
                        && eg_v6 == 0
                        && er != 0
                        && activity != 0;
                }
                if v13_blue_flat3 && activity != 0 {
                    e = 0;
                }
                let blue = flat_c(blue_med + e.clamp(-16, 16));
                flat_b(blue - g0) as u32
            } else {
                let g_l = f.get(xi - 1, yi, 1) as i32;
                let g_u = f.get(xi, yi - 1, 1) as i32;
                let g_ul = f.get(xi - 1, yi - 1, 1) as i32;
                let rl = flat_b(f.get(xi - 1, yi, 0) as i32 + g_l);
                let ru = flat_b(f.get(xi, yi - 1, 0) as i32 + g_u);
                let rul = flat_b(f.get(xi - 1, yi - 1, 0) as i32 + g_ul);
                let bl = flat_b(l32 + g_l);
                let bu = flat_b(u32 + g_u);
                let bul = flat_b(ul32 + g_ul);
                let er = flat_b(d0 + g0) - flat_m(rl, ru, rul);
                let blue = flat_c(flat_m(bl, bu, bul) + er.clamp(-16, 16));
                flat_b(blue - g0) as u32
            }
        } else if (ALL || self.flat_v3) && c == 1 && !self.channel_planar {
            let mut p = l.wrapping_add(pc_left).wrapping_sub(pc_cur) & 255;
            if (ALL || self.flat_v9) && x > 0 && y > 0 && !sat_r {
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
        } else if (ALL || self.flat_v3) && c == 2 && !self.channel_planar {
            l.wrapping_add(pc_left).wrapping_sub(pc_cur) & 255
        } else {
            cc_horiz
        };
        if v6
            && c == 2
            && x > 0
            && y > 0
            && !self.channel_planar
            && activity == 0
            && p16 == l
        {
            if blue_eg != 0 {
                p16 = flat_b(l32 - blue_eg.signum()) as u32;
            } else if v12 && ur != l && x + 1 < img.width as usize {
                p16 = flat_b(l32 + flat_s(ur32 - l32).signum()) as u32;
            }
        }
        if v7
            && c == 2
            && x > 0
            && y > 0
            && !self.channel_planar
            && activity != 0
            && b7_eg.abs() == 1
            && b7_er != 0
            && (b7_er - b7_eg).abs() <= 3
            && (p16 == p0 || p16 == gap)
        {
            p16 = flat_b(b7_med - pc_cur as i32) as u32;
        }
        if v7
            && c == 1
            && x > 0
            && y > 0
            && !self.channel_planar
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
        let p2_value = if self.flat_v24 && c == 2 && !self.channel_planar {
            let pch = c - 1;
            let pc_up = up_prev(pch);
            let pdv = pc_cur as i32 - pc_up;
            let pdh = pc_cur as i32 - pc_left as i32;
            let vpred = l32 + flat_s(u32 - l32) - pdv;
            let hpred = l32 - pdh;
            if self.flat_model_v10 {
                out((vpred + 7 * hpred + 4 * l32) / 12)
            } else {
                out((vpred + 4 * hpred + 3 * l32) / 8)
            }
        } else if self.flat_v23 && c == 2 && !self.channel_planar {
            let pch = c - 1;
            let pc_up = up_prev(pch);
            let pdv = pc_cur as i32 - pc_up;
            let pdh = pc_cur as i32 - pc_left as i32;
            let vpred = l32 + flat_s(u32 - l32) - pdv;
            let hpred = l32 - pdh;
            out((vpred + hpred + l32) / 3)
        } else if (ALL || self.flat_v17) && c == 2 {
            let qmin = lw.min(uw).min(ulw).min(urw);
            let qmax = lw.max(uw).max(ulw).max(urw);
            let med4 = (lw + uw + ulw + urw - qmin - qmax) / 2;
            out((unwrap(p16) + (sp_v + med4) / 2) / 2)
        } else {
            p16
        };
        if v3 {
            self.preds[2].set_rel(p2_value);
        } else {
            self.preds[2].set(p2_value);
        }
        if v3 {
            self.preds[3].set_rel(p21);
        } else {
            self.preds[3].set(p21);
        }
        let old23 = if (ALL || self.flat_v3) && chroma {
            flat_b(u32 + 3 * flat_s(l32 - ul32) / 4) as u32
        } else {
            c8(u32 + 3 * (l32 - ul32) / 4)
        };
        let p10a_apply = v10
            && !self.channel_planar
            && x > 0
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
        let p11a_apply = v11
            && c == 0
            && !self.channel_planar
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
            let (g_l, d_l) = if !self.channel_planar {
                (pc_left as i32, pc2_left as i32)
            } else {
                (
                    f.get(xi - 1, yi, 1) as i32,
                    f.get(xi - 1, yi, 0) as i32,
                )
            };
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
                let (wg, wd) = if self.flat_model_v10 { (1, 1) } else { (2, 1) };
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
        let blue_exact =
            left_exact || best_cost_out <= if self.flat_model_v10 { 2 } else { 1 };
        self.flat_blue_exact = blue_exact;
        let p4_value = if self.flat_v24 && c == 1 && !self.channel_planar {
            let pch = c - 1;
            let pc_up = up_prev(pch);
            let pdv = flat_s(pc_cur as i32 - pc_up);
            out(l32 + flat_s(u32 - l32) - pdv)
        } else if self.flat_v23 && c == 1 && !self.channel_planar {
            let pch = c - 1;
            let pc_up = up_prev(pch);
            let pdv = flat_s(pc_cur as i32 - pc_up);
            let pdh = flat_s(pc_cur as i32 - pc_left as i32);
            let vpred = l32 + flat_s(u32 - l32) - pdv;
            let hpred = l32 - pdh;
            out((vpred + hpred) / 2)
        } else if (ALL || self.flat_v17) && c < 2 {
            let ph = 3 * lw - 3 * llw + unwrap(lll);
            let pv = 3 * uw - 3 * uuw + unwrap(uuu);
            let hv = (sp_h + sp_v) / 2;
            let so = (ph + pv) / 2;
            let (w, wd) = if c == 0 { (8, 4) } else { (14, 2) };
            out(((32 - w) * hv + w * so) / 32 + wd * sp_d / 32)
        } else {
            p23
        };
        if v3 {
            self.preds[4].set_rel(p4_value);
        } else {
            self.preds[4].set(p4_value);
        }
        let mut lane3_off = 0usize;
        let mut lane3_mask = 0i32;
        if (ALL || self.flat_v5) {
            const BANK: u16 = 1 << 11;
            if sat_r {
                self.preds[3].conf_lo = p21 as u16 | BANK;
                lane3_off = 3;
                lane3_mask = -1;
            }
            if (ALL || self.flat_v9) && p9a_bank_hit && !sat_r {
                self.preds[3].conf_lo = p21 as u16 | BANK;
                lane3_off = 3;
                lane3_mask = -1;
            }
            if blue_exact && c == 2 && !self.channel_planar {
                self.preds[4].conf_lo = p23 as u16 | BANK;
                if lane3_mask == 0 {
                    lane3_off = 4;
                }
                lane3_mask = -1;
            }
            if v10 && p10a_apply {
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
        }
        self.flat_lane3_off = lane3_off;
        self.flat_lane3_mask = lane3_mask;
        if ALL {
            unsafe {
                for e in 0..5usize {
                    let pe = self.preds.get_unchecked(e);
                    pe.prefetch_conf(pe.conf_lo as usize);
                }
            }
        }

        self.ch = c.min(3);
        let res_act = self.flat_act as usize;
        self.flat_rescue_base = (self.ch * 32 + res_act) << 5;
        let res_act_transfer = if v7 {
            self.flat_transfer_act as usize
        } else {
            res_act
        };
        self.flat_rescue_base_transfer = (self.ch * 32 + res_act_transfer) << 5;
        let gate_state = if self.tuning.format_version >= 13 && aux == 0 {
            let raw_high = if img.channels >= 3 && !self.channel_planar {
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
        if self.tile14_on {
            let ch_t = c.min(2);
            let tx = x / TILE14_STRIDE;
            let slot = tx * 3 + ch_t;
            let nf = if self.tile15_on {
                match ch_t {
                    0 => 18,
                    1 => 21,
                    _ => 26,
                }
            } else {
                match ch_t {
                    0 => 14,
                    1 => 17,
                    _ => 26,
                }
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
            if !self.channel_planar && c > 0 {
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
            if !self.channel_planar && c > 1 {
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
            if !self.channel_planar && c < 2 && self.tile15_on {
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
                    if self.tile15_on {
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
                    } else {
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
                                *fp.add(14) = 0;
                                *fp.add(15) = 0;
                                *fp.add(16) = 0;
                                *fp.add(17) = 0;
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
                                *fp.add(17) = 0;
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
                }
                let mut nfe = nf;
                if self.tile16_on {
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
                if self.tile22_on {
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
                if self.tile23_on {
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
                if self.tile26_on && ch_t == 2 {
                    self.tile14_cur_feat[nfe] = flat_s(uul as i32 - l32);
                    nfe += 1;
                }
                if self.tile27_on && ch_t == 2 {
                    let p2_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                    let p2_ur = if y > 0 && x + 1 < img.width as usize {
                        f.get(xi + 1, yi - 1, 0) as i32
                    } else { 0 };
                    let p2_uu = if y >= 2 { f.get(xi, yi - 2, 0) as i32 } else { 0 };
                    self.tile14_cur_feat[nfe] = flat_s(p2_ur - p2_l);
                    self.tile14_cur_feat[nfe + 1] = flat_s(p2_uu - p2_l);
                    nfe += 2;
                }
                if self.tile29_on && !self.small28 && ch_t == 2 {
                    let p2_l = if x > 0 { f.get(xi - 1, yi, 0) as i32 } else { 0 };
                    let p2_lll = if x >= 3 { f.get(xi - 3, yi, 0) as i32 } else { 0 };
                    self.tile14_cur_feat[nfe] = flat_s(p2_lll - p2_l);
                    nfe += 1;
                }
                let wp = unsafe { self.tile14_w.as_ptr().add(slot * TILE14_B_LEN) };
                let dot = if self.tile29_on && !self.small28 {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<35>(wp, &self.tile14_cur_feat),
                    }
                } else if self.tile27_on {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<34>(wp, &self.tile14_cur_feat),
                    }
                } else if self.tile26_on {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<32>(wp, &self.tile14_cur_feat),
                    }
                } else if self.tile23_on {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<31>(wp, &self.tile14_cur_feat),
                    }
                } else if self.tile22_on {
                    match ch_t {
                        0 => tile14_dot::<24>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<25>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<28>(wp, &self.tile14_cur_feat),
                    }
                } else if self.tile16_on {
                    match ch_t {
                        0 => tile14_dot::<21>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<22>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<28>(wp, &self.tile14_cur_feat),
                    }
                } else if self.tile15_on {
                    match ch_t {
                        0 => tile14_dot::<18>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<21>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<26>(wp, &self.tile14_cur_feat),
                    }
                } else {
                    match ch_t {
                        0 => tile14_dot::<14>(wp, &self.tile14_cur_feat),
                        1 => tile14_dot::<17>(wp, &self.tile14_cur_feat),
                        _ => tile14_dot::<26>(wp, &self.tile14_cur_feat),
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
        let gate_ps = if self.tile20_on {
            ((self.flat_tile_pred as u32 >> 6) & 3) as usize
        } else {
            ((med >> 6) & 3) as usize
        };
        self.pred_state = if (opt_flag && !uni_flag) || nomatch_flag {
            gate_ps
        } else {
            self.matchm.len_bucket().max(self.indirect.len_bucket())
        };
        self.sel_base = (self.ch * 4 + gate_state) * 4 + self.pred_state;
        self.mix_gate = if self.tuning.mix_med || (v21_flag && !opt_flag) {
            (self.sel_base * 16 + self.med_q as usize) * 8
        } else {
            self.sel_base * 8
        };
        if (ALL || self.flat_v3) {
            let act_u = self.flat_act as usize;
            let dep0 = self.flat_dep as usize;
            let mut code = act_u * 2 + dep0;
            if v4 && code == 0 && x > 0 && y > 0 {
                if c == 1 {
                    let d0 = pc_cur as i32;
                    let dl = pc_left as i32;
                    if flat_s(d0 - dl).abs() >= 2 {
                        code = 3;
                    }
                } else if c == 2 && blue_ev_m1b {
                    code = 5;
                }
            }
            if v6 && c == 2 && code == 0 && blue_red_only {
                code = 3;
            }
            if v6 && c == 2 && !self.channel_planar && code == 1 && blue_eg != 0 {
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
            if v7
                && c == 1
                && !self.channel_planar
                && code == 0
                && self.flat_blue_route != 0
            {
                orient_sel = if self.flat_blue_route == 1 { 0 } else { 3 };
            }
            if v14
                && c == 1
                && !self.channel_planar
                && x > 0
                && y > 0
                && ((code == 0 && self.flat_blue_route == 0) || code == 3)
            {
                let sc = &self.src_cache;
                let flat3 = ((sc.l ^ sc.u) | (sc.l ^ sc.ul)) & 255 == 0;
                let flat4 = flat3 && x + 1 < img.width as usize && (sc.l ^ sc.ur) & 255 == 0;
                orient_sel = if flat4 { 0 } else if flat3 { 3 } else { 1 + (dgrad <= 0) as usize };
            }
            if v14
                && c == 1
                && !self.channel_planar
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
            if v8 && v7_blue_interior && code == 0 && best_cost_out == 0 {
                orient_sel = if left_exact { 0 } else { 3 };
            }
            if (ALL || self.flat_v9)
                && v7_blue_interior
                && code == 1
                && b7_eg == 0
                && b7_er != 0
            {
                orient_sel = 3;
            }
            if v10 && v7_blue_interior && code == 7 {
                if b7_er == 0 {
                    orient_sel = 0;
                } else if b7_er == b7_eg {
                    orient_sel = 3;
                }
            }
            if v12 && v7_blue_interior && code == 2 {
                orient_sel = if best_cost_out == 0 {
                    0
                } else if best_cost_out == 1 {
                    3
                } else {
                    1 + (dgrad <= 0) as usize
                };
            }
            if v13 && v7_blue_interior && code == 3 {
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
            self.out_coarse_base = if v6 {
                (self.ch * 4 + 1) * 512
            } else {
                self.ch * 8
            };
        }
        if self.flat_model_v9
            && !self.channel_planar
            && self.layout_channels == 3
        {
            if self.flat_model_v10 {
                let raw_r_l = self.src_cache.l & 255;
                let gidx: usize = if raw_r_l == 0 {
                    0
                } else if raw_r_l >= 128 {
                    1
                } else {
                    2
                };
                let (om, o2, o3, oo, oc) = if c == 0 {
                    (
                        gidx * 128,
                        gidx * 4096,
                        gidx * 128,
                        gidx * 2048,
                        0,
                    )
                } else {
                    (256, 8192, 256, 4096, 4096)
                };
                self.mix_gate += om;
                self.sel2_base += o2;
                self.sel3_base += o3;
                self.out_fine_base += oo;
                self.out_coarse_base += oc;
            } else if c == 0 {
                let raw_r_l = self.src_cache.l & 255;
                if raw_r_l >= 128 {
                    self.mix_gate += 384;
                    self.sel2_base += 12288;
                    self.sel3_base += 384;
                    self.out_fine_base += 6144;
                }
            }
        }
        if !self.tile14_on && self.flat_tile_on {
            let ch_t = c.min(3);
            let tx = x / FLAT_TILE_SIZE;
            let base = (tx * 3 + ch_t) * 8;
            let f0 = flat_s(u as i32 - l32);
            let f1 = flat_s(ul as i32 - l32);
            let f2 = flat_s(ur as i32 - l32);
            let f3 = flat_s(ll as i32 - l32);
            let f4 = flat_s(uu as i32 - l32);
            let (f5, f6, f7) = if !self.channel_planar && c > 0 {
                let pc_up = up_prev(c - 1);
                (
                    flat_s(pc_cur as i32 - pc_left as i32),
                    flat_s(pc_left as i32 - l32),
                    flat_s(pc_cur as i32 - pc_up),
                )
            } else {
                (0, 0, 0)
            };
            let feat = [f0, f1, f2, f3, f4, f5, f6, f7];
            let dot = if self.layout_channels == 3 {
                unsafe {
                    let wp = self.flat_tile_w.as_ptr().add(base);
                    *wp * f0
                        + *wp.add(1) * f1
                        + *wp.add(2) * f2
                        + *wp.add(3) * f3
                        + *wp.add(4) * f4
                        + *wp.add(5) * f5
                        + *wp.add(6) * f6
                        + *wp.add(7) * f7
                }
            } else {
                let mut dot = 0i32;
                for i in 0..8 {
                    let wv = if base + i < self.flat_tile_w.len() {
                        self.flat_tile_w[base + i]
                    } else {
                        0
                    };
                    dot += wv * feat[i];
                }
                dot
            };
            self.flat_tile_pred = out(l32 + ((dot + 128) >> 8)) as i32;
            if self.tile_row_ols {
                self.tile_cur_feat = [f0, f1, f2, f3, f4, f5, f6, f7, 0, 0, 0, 0];
                self.tile_cur_t = l32;
                self.tile_cur_idx = tx * 3 + ch_t;
            }
        }
        if uni_flag {
            self.flat_rm_begin_byte(x, y, c);
        }
        if self.n_active_ctx == 4
            && self.active_ctx[0] == 1
            && self.active_ctx[1] == 8
            && self.active_ctx[2] == 12
            && self.active_ctx[3] == 13
        {
            self.dense_hashes[0] = self.hashes[1];
            self.dense_hashes[1] = self.hashes[8];
            self.dense_hashes[2] = self.hashes[12];
            self.dense_hashes[3] = self.hashes[13];
        } else if self.n_active_ctx == 6 {
            self.dense_hashes[0] = self.hashes[self.active_ctx[0] as usize];
            self.dense_hashes[1] = self.hashes[self.active_ctx[1] as usize];
            self.dense_hashes[2] = self.hashes[self.active_ctx[2] as usize];
            self.dense_hashes[3] = self.hashes[self.active_ctx[3] as usize];
            self.dense_hashes[4] = self.hashes[self.active_ctx[4] as usize];
            self.dense_hashes[5] = self.hashes[self.active_ctx[5] as usize];
        } else {
            for a in 0..self.n_active_ctx {
                let slot = self.active_ctx[a] as usize;
                self.dense_hashes[a] = self.hashes[slot];
            }
        }
        self.n_live_preds = 5;
        self.live_preds[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
        self.mix_end = self.pred_base + 5;
        self.flat_res_pbyte = if self.rescenter && self.tile14_on {
            self.flat_tile_pred as u8
        } else {
            self.flat_med_ref
        };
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
        if !self.flat_v22 {
            self.matchm.begin_byte();
        }
    }

    /// Lightweight start for a bypassed red byte: preserve the match-model
    /// byte boundary and the source-domain cache required by the following
    /// green/blue bytes of the same pixel.
    #[inline]
    pub fn start_bypass_red_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize) {
        self.cur_x = x as u32;
        self.cur_y = y as u32;
        self.cur_c = c as u8;
        if !self.flat_v22 {
            self.matchm.begin_byte();
        }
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
        if !self.channel_planar {
            self.fill_source_cache(&f, x, y, interior, l);
        }
    }

    /// Prepare to code one byte of the sample at (x, y, channel `c`).
    /// `aux` is 0 for 8 bit images / the high byte of 16 bit images, and
    /// `2*high_byte + 1` for the low byte of a 16 bit sample.
    #[inline]
    pub fn start_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize, aux: u32) {
        if self.pred_compact {
            self.start_byte_flat_top5(img, x, y, c, aux);
        } else {
            self.start_byte_general(img, x, y, c, aux);
        }
    }
    #[inline(never)]
    fn start_byte_general(&mut self, img: &ImageData, x: usize, y: usize, c: usize, aux: u32) {
        let flat_kind = crate::codec::is_flat_kind(self.config.kind);
        if self.tuning.format_version >= 12 {
            self.observe_pending(img);
            self.cur_x = x as u32;
            self.cur_y = y as u32;
            self.cur_c = c as u8;
        }
        if crate::codec::is_flat_kind(self.config.kind) {
            self.flat_g08_active = false;
            self.flat_g21_active = false;
            self.flat_g22_active = false;
            self.flat_h01_key = usize::MAX;
            self.flat_h02_active = false;
            self.flat_h03_active = false;
            self.flat_g15_ok = false;
            self.flat_j01_active = false;
            self.flat_j01_upd_key = usize::MAX;
            self.flat_j02_active = false;
            self.flat_j03_active = false;
            self.flat_j03_n = 0;
            self.flat_j04_active = false;
            self.flat_j04_key = usize::MAX;
            self.flat_j05_active = false;
            self.flat_j05_n = 0;
            self.flat_g08_ok = false;
            self.flat_k08_valid = false;
            self.flat_k08_active = false;
            self.flat_k08_n = 0;
            self.flat_k10_valid = false;
            self.flat_k10_upd_active = false;
            if c < 3
                && !self.channel_planar
                && self.layout_channels >= 3
                && x >= 3
                && y >= 3
                && x + 2 < img.width as usize
                && self.flat_fmask & 0x1000 != 0
            {
                let f = Frame::new(img);
                let xi = x as isize;
                let yi = y as isize;
                let offs: [(isize, isize); 12] = [
                    (-1, 0),
                    (0, -1),
                    (-1, -1),
                    (1, -1),
                    (-2, 0),
                    (0, -2),
                    (-2, -1),
                    (-1, -2),
                    (1, -2),
                    (2, -1),
                    (-3, 0),
                    (0, -3),
                ];
                let mut uniq = [u32::MAX; 5];
                let mut nu = 0usize;
                let mut lab = [0u8; 12];
                let mut freq = [0u8; 5];
                let mut ok = true;
                let k08_fast = f.shift == 0 && f.ch >= 3;
                let k08_ptr = img.samples.as_ptr();
                let k08_w = img.width as usize;
                let k08_ch = f.ch;
                for k in 0..12 {
                    let v = if k08_fast {
                        let px = (x as isize + offs[k].0) as usize;
                        let py = (y as isize + offs[k].1) as usize;
                        // SAFETY: x>=3, y>=3 and x+2<w keep all 12 taps in
                        // bounds; 8-bit samples and >=3 channels are checked.
                        unsafe { *k08_ptr.add((py * k08_w + px) * k08_ch + c) as u32 }
                    } else {
                        f.get(xi + offs[k].0, yi + offs[k].1, c)
                    };
                    let eq = ((uniq[0] == v) as u8)
                        | (((uniq[1] == v) as u8) << 1)
                        | (((uniq[2] == v) as u8) << 2)
                        | (((uniq[3] == v) as u8) << 3)
                        | (((uniq[4] == v) as u8) << 4);
                    let l = if eq != 0 {
                        eq.trailing_zeros() as usize
                    } else if nu < 5 {
                        uniq[nu] = v;
                        let idx = nu;
                        nu += 1;
                        idx
                    } else {
                        ok = false;
                        break;
                    };
                    lab[k] = l as u8;
                    freq[l] += 1;
                }
                let pairs = freq[..nu].iter().filter(|&&v| v >= 2).count();
                if ok && (3..=5).contains(&nu) && pairs >= 3 {
                    let mut tag = 0u64;
                    for k in 0..12 {
                        tag |= (lab[k] as u64) << (3 * k);
                    }
                    let lane = c.min(2);
                    let idx = lane * 16384
                        + ((tag.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 50) as usize);
                    self.flat_k08_valid = true;
                    self.flat_k08_lane = lane as u8;
                    self.flat_k08_index = idx;
                    self.flat_k08_tag = tag;
                    self.flat_k08_distinct = nu as u8;
                    for k in 0..nu {
                        self.flat_k08_reps[k] = uniq[k] as u8;
                    }
                }
            }
            if c == 0 && !self.channel_planar && self.layout_channels >= 3 {
                self.flat_h02_key = [usize::MAX; 3];
                self.flat_j02_occ_n = 0;
                if self.flat_fmask & 2 != 0 && x >= 5 && y >= 4 {
                    let f = Frame::new(img);
                    let xi = x as isize;
                    let yi = y as isize;
                    let fast_rgb = f.shift == 0
                        && f.ch >= 3
                        && x + 5 < img.width as usize;
                    let rgb_slow = |dx: isize, dy: isize| -> [i32; 3] {
                        let g = f.get(xi + dx, yi + dy, 1) as i32;
                        [
                            flat_b(g + f.get(xi + dx, yi + dy, 0) as i32),
                            g,
                            flat_b(g + f.get(xi + dx, yi + dy, 2) as i32),
                        ]
                    };
                    let la = if fast_rgb { f.rgb_raw_fast(xi - 1, yi) } else { rgb_slow(-1, 0) };
                    let ua = if fast_rgb { f.rgb_raw_fast(xi, yi - 1) } else { rgb_slow(0, -1) };
                    let ula = if fast_rgb { f.rgb_raw_fast(xi - 1, yi - 1) } else { rgb_slow(-1, -1) };
                    let mut q = [0i32; 3];
                    let mut near_ok = true;
                    for j in 0..3 {
                        let mn = la[j].min(ua[j]).min(ula[j]);
                        let mx = la[j].max(ua[j]).max(ula[j]);
                        let med = la[j] + ua[j] + ula[j] - mn - mx;
                        q[j] = med;
                        for &v in &[la[j], ua[j], ula[j]] {
                            if (v - med).abs() > 4 {
                                near_ok = false;
                            }
                        }
                    }
                    if near_ok {
                        let mut cube = [0u16; 343];
                        let mut occupied = [0u64; 6];
                        let mut accepted = 0i32;
                        let mut distinct = 0i32;
                        macro_rules! add_sample {
                            ($t:expr, $inc:expr) => {{
                                let t = $t;
                                let d0 = t[0] - q[0];
                                let d1 = t[1] - q[1];
                                let d2 = t[2] - q[2];
                                let ok = ((d0 as u32).wrapping_add(3) <= 6)
                                    & ((d1 as u32).wrapping_add(3) <= 6)
                                    & ((d2 as u32).wrapping_add(3) <= 6);
                                if ok {
                                    accepted += 1;
                                    let idx = (((d0 + 3) * 7 + (d1 + 3)) * 7 + (d2 + 3)) as usize;
                                    // SAFETY: each delta lies in 0..=6, so idx < 343.
                                    let cval = unsafe { cube.get_unchecked_mut(idx) };
                                    if *cval == 0 {
                                        distinct += 1;
                                        occupied[idx >> 6] |= 1u64 << (idx & 63);
                                    }
                                    *cval = cval.saturating_add($inc);
                                }
                            }};
                        }
                        if fast_rgb {
                            let ch = f.ch;
                            let w = img.width as usize;
                            let stride = w * ch;
                            let ptr = img.samples.as_ptr();
                            for jj in 0..4usize {
                                let j = jj as isize - 4;
                                let row_inc = jj as isize - 1;
                                let row = unsafe {
                                    ptr.add((y as usize + j as usize) * stride + (x - 5) * ch)
                                };
                                for ii in 0..11usize {
                                    let o = ii * ch;
                                    let r = unsafe { *row.add(o) } as i32;
                                    let g = unsafe { *row.add(o + 1) } as i32;
                                    let b = unsafe { *row.add(o + 2) } as i32;
                                    let di = (ii as isize - 5).abs();
                                    let inc: u16 = if di <= row_inc { 2 } else { 1 };
                                    add_sample!([flat_b(g + r), g, flat_b(g + b)], inc);
                                }
                            }
                            let row = unsafe {
                                ptr.add(y as usize * stride + (x - 5) * ch)
                            };
                            for ii in 0..5usize {
                                let o = ii * ch;
                                let r = unsafe { *row.add(o) } as i32;
                                let g = unsafe { *row.add(o + 1) } as i32;
                                let b = unsafe { *row.add(o + 2) } as i32;
                                let di = (ii as isize - 5).abs();
                                let inc: u16 = if di <= 3 { 2 } else { 1 };
                                add_sample!([flat_b(g + r), g, flat_b(g + b)], inc);
                            }
                        } else {
                            for j in -4isize..=-1 {
                                for i in -5isize..=5 {
                                    let inc: u16 = if i.abs() + j.abs() <= 3 { 2 } else { 1 };
                                    add_sample!(rgb_slow(i, j), inc);
                                }
                            }
                            for i in -5isize..=-1 {
                                let inc: u16 = if i.abs() <= 3 { 2 } else { 1 };
                                add_sample!(rgb_slow(i, 0), inc);
                            }
                        }
                        if accepted >= 16 && distinct >= 3 {
                            let mut nb = 0usize;
                            for w in 0..6usize {
                                let mut bits = occupied[w];
                                while bits != 0 {
                                    let bit = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    let idx = w * 64 + bit;
                                    if idx >= 343 {
                                        break;
                                    }
                                    let r = idx / 49;
                                    let rem = idx % 49;
                                    let g = rem / 7;
                                    let b = rem % 7;
                                    let n = cube[idx] as u32;
                                    let mut wr = 4 * n;
                                    if r > 0 {
                                        wr += cube[idx - 49] as u32;
                                    }
                                    if r < 6 {
                                        wr += cube[idx + 49] as u32;
                                    }
                                    if g > 0 {
                                        wr += cube[idx - 7] as u32;
                                    }
                                    if g < 6 {
                                        wr += cube[idx + 7] as u32;
                                    }
                                    if b > 0 {
                                        wr += cube[idx - 1] as u32;
                                    }
                                    if b < 6 {
                                        wr += cube[idx + 1] as u32;
                                    }
                                    self.flat_j02_raw[nb] = [
                                        (q[0] + r as i32 - 3) as u8,
                                        (q[1] + g as i32 - 3) as u8,
                                        (q[2] + b as i32 - 3) as u8,
                                    ];
                                    self.flat_j02_occ_w[nb] = wr;
                                    nb += 1;
                                }
                            }
                            self.flat_j02_occ_n = nb as u8;
                        }
                    }
                }
                if (self.pred_mask >> 30) & 1 != 0
                    && x >= 2
                    && y > 0
                    && x + 1 < img.width as usize
                {
                    let f = Frame::new(img);
                    let xi = x as isize;
                    let yi = y as isize;
                    let fast_rgb = f.shift == 0 && f.ch >= 3;
                    let rgb = |dx: isize, dy: isize| -> [i32; 3] {
                        let g = f.get(xi + dx, yi + dy, 1) as i32;
                        [
                            flat_b(g + f.get(xi + dx, yi + dy, 0) as i32),
                            g,
                            flat_b(g + f.get(xi + dx, yi + dy, 2) as i32),
                        ]
                    };
                    let (a, b, k, p, t) = if fast_rgb {
                        (
                            f.rgb_raw_fast(xi - 1, yi),
                            f.rgb_raw_fast(xi, yi - 1),
                            f.rgb_raw_fast(xi - 1, yi - 1),
                            f.rgb_raw_fast(xi - 2, yi),
                            f.rgb_raw_fast(xi + 1, yi - 1),
                        )
                    } else {
                        (rgb(-1, 0), rgb(0, -1), rgb(-1, -1), rgb(-2, 0), rgb(1, -1))
                    };
                    for j in 0..3 {
                        let d = b[j] - a[j];
                        let e = k[j] - a[j];
                        if d.abs() <= 3 && e.abs() <= 3 {
                            self.flat_h02_m[j] = flat_m(a[j], b[j], k[j]);
                            let i = (j * 7 + (d + 3) as usize) * 7 + (e + 3) as usize;
                            self.flat_h02_key[j] = (i * 3
                                + ((p[j] - a[j]).signum() + 1) as usize)
                                * 3
                                + ((t[j] - b[j]).signum() + 1) as usize;
                        }
                    }
                }
            }
            if x & 7 == 0 && y & 7 == 0 {
                let lane = c.min(3);
                self.flat_block_hist[lane] = [0; 256];
                self.flat_block_total[lane] = 0;
                self.flat_block_mode[lane] = 0;
                self.flat_block_mode_cnt[lane] = 0;
            }
        }
        if self.tuning.format_version >= 18 {
            self.r21_cand_valid = false;
            self.r21_vote = false;
            self.r22_mag = 0;
            self.r23_active = false;
            self.r23_vote = false;
            self.r24_on = false;
            self.r26_mag = 1280;
            self.r26_cur_trial = false;
            self.r26_boost = false;
            if c == 0 {
                self.r26_pix_miss = [false; 3];
            }
            if x == 0 && c == 0 {
                self.r21_aligned = false;
                self.r21_shift = 0;
            }
            if y > 0
                && c == 0
                && self.r21_tbl_ready
                && self.r21_w >= 10
                && self.r21_ch > 0
            {
                if x == 9 {
                    self.r25_pending = false;
                    if let Some(sh) = self.r25_key_probe(9) {
                        self.r21_aligned = true;
                        self.r21_shift = sh;
                    }
                } else if !self.r21_aligned && (x == 17 || x == 25 || x == 33) {
                    if x == 17 {
                        self.r25_pending = false;
                        if let Some(sh) = self.r25_key_probe(17) {
                            self.r25_pending = true;
                            self.r25_pending_shift = sh;
                            self.r25_pending_x0 = 9;
                            self.r25_pending_x = 17;
                        }
                    } else if x == 25 {
                        let had = self.r25_pending && self.r25_pending_x == 17;
                        let old_shift = self.r25_pending_shift;
                        if had && self.r25_confirm(old_shift, self.r25_pending_x0) {
                            self.r21_aligned = true;
                            self.r21_shift = old_shift;
                            self.r25_pending = false;
                        } else {
                            let cur = self.r25_key_probe(25);
                            if had && cur == Some(old_shift) {
                                self.r21_aligned = true;
                                self.r21_shift = old_shift;
                                self.r25_pending = false;
                            } else if let Some(sh) = cur {
                                self.r25_pending = true;
                                self.r25_pending_shift = sh;
                                self.r25_pending_x0 = 17;
                                self.r25_pending_x = 25;
                            } else {
                                self.r25_pending = false;
                            }
                        }
                    } else if x == 33
                        && self.r25_pending
                        && self.r25_pending_x == 25
                    {
                        if self.r25_confirm(self.r25_pending_shift, self.r25_pending_x0) {
                            self.r21_aligned = true;
                            self.r21_shift = self.r25_pending_shift;
                        }
                        self.r25_pending = false;
                    }
                }
            }
            if self.r21_aligned
                && x >= 9
                && x < self.r21_w
                && c < self.r21_ch
            {
                let w = self.r21_w;
                let t = (x + self.r21_shift) % w;
                if self.r21_p_valid_cur[t] != 0 {
                    let lane = c;
                    let base = lane * w;
                    let l = self.r21_row[base + x - 1];
                    let pred = l
                        .wrapping_add(self.r21_p_cur[base + t])
                        .wrapping_add(self.r21_c_cur[base + x]);
                    self.r21_cand_byte = pred;
                    self.r21_cand_valid = true;
                    self.r21_cand_tmod = (t & 3) as u8;
                    self.r21_cand_t = t as u32;
                    self.r21_cand_lane = lane as u8;
                    let idx = (t & 3) * 4 + lane;
                    let chits = self.r21_hit[idx].count_ones();
                    let mhits = self.r21_med_mask[idx].count_ones();
                    self.r21_vote = chits >= 30 && chits >= mhits + 4;
                    if self.r23_last1 == y as i32 - 1
                        && self.r23_last2 == y as i32 - 2
                        && self.r23_last2 >= 0
                        && self.r23_valid2[t] != 0
                    {
                        let p1 = self.r21_p_cur[base + t];
                        let p2 = self.r23_p2[base + t];
                        let slope = p1.wrapping_sub(p2);
                        let ext = p1.wrapping_add(slope);
                        let pred_ext = l
                            .wrapping_add(ext)
                            .wrapping_add(self.r21_c_cur[base + x]);
                        let class = (slope != 0) as usize;
                        let ridx = (((t & 7) * 4 + lane) * 2) + class;
                        self.r23_active = true;
                        self.r23_class = class as u8;
                        self.r23_lane = lane as u8;
                        self.r23_pred = pred_ext;
                        self.r23_base = pred;
                        let eh = self.r23_ext_mask[ridx].count_ones();
                        let ph = self.r23_p1_mask[ridx].count_ones();
                        let _ = self.r23_trials[ridx];
                        self.r23_vote = class == 1 && eh >= 14 && eh >= ph + 3;
                    }
                    self.r24_on =
                        self.r24_n[lane] >= 64 && self.r24_mult[lane] >= 62;
                    if c == 1 || c == 2 {
                        let mut mc = 0usize;
                        for k in 0..c {
                            if self.r26_pix_miss[k] {
                                mc += 1;
                            }
                        }
                        let ridx = c * 3 + mc;
                        self.r26_cur_idx = ridx as u8;
                        self.r26_cur_trial = true;
                        if self.r26_trials[ridx] >= 32 {
                            let hits = self.r26_mask[ridx].count_ones();
                            if hits >= 31 {
                                self.r26_mag = 1536;
                                self.r26_boost = true;
                            } else if 32 - hits >= 8 {
                                self.r26_mag = 320;
                            }
                        }
                    }
                    const OFF: [usize; 5] = [0, 0, 4, 12, 28];
                    const MODS: [usize; 5] = [0, 4, 8, 16, 32];
                    let fbase = lane * 60;
                    let mut masks = [0u32; 5];
                    let mut cnts = [0u8; 5];
                    masks[0] = self.r22_pt_mask[base + t];
                    cnts[0] = self.r22_pt_cnt[base + t];
                    for k in 1..5usize {
                        let idx2 = fbase + OFF[k] + (t % MODS[k]);
                        masks[k] = self.r22_fold_mask[idx2];
                        cnts[k] = self.r22_fold_cnt[idx2];
                    }
                    let mut best_scale = 0usize;
                    let mut best_score = u64::MAX;
                    for k in 0..5usize {
                        let errs = masks[k].count_ones() as u64;
                        let trials = cnts[k] as u64;
                        let p8 = ((errs + 1) * 256) / (trials + 2);
                        self.r22_p8[k] = p8 as u16;
                        let score = self.r22_sq_sum[lane][k];
                        if score < best_score {
                            best_score = score;
                            best_scale = k;
                        }
                    }
                    let sel_errs = masks[best_scale].count_ones() as u64;
                    let sel_trials = cnts[best_scale] as u64;
                    let denom = sel_trials + 2;
                    self.r22_mag = if sel_trials >= 32 && (sel_errs + 1) * 32 < denom {
                        1536
                    } else if sel_trials >= 32 && (sel_errs + 1) * 4 < denom {
                        640
                    } else {
                        0
                    };
                }
            }
        }
        if self.tuning.format_version >= 16 {
            self.raw_low_armed = false;
            self.raw_low_lane = 2;
        }
        if self.tuning.format_version >= 17 {
            self.raw_h_lane = 2;
            self.raw_2r_lane = 2;
            self.r26_ok = false;
            self.r27_ok = false;
            self.r28_valid = false;
            self.r28_pred_ok = false;
            self.r29_ok = false;
            self.r30_valid = false;
            self.r30_ok = false;
            self.r11_cur_ok = false;
            self.r18_cur_ok = false;
            self.r17_cur_ok = false;
            self.r19_cur_armed = false;
            self.r16_cur_ok = false;
            self.r16_offer = false;
            if c == 0 {
                self.r11_row_res_bits = 0;
                self.r11_row_active = false;
            }
            if x == 0 && y == 0 && c == 0 && !self.r11_table.is_empty() {
                for e in self.r11_table.iter_mut() {
                    *e = [R11Entry::default(); 2];
                }
                for v in self.r11_prev_q.iter_mut() {
                    *v = 0;
                }
                for v in self.r11_lock_q.iter_mut() {
                    *v = 0;
                }
                for v in self.r11_hit_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r11_res_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r18_raw_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r18_win_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r20_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r17_maj_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r17_copy_mask.iter_mut() {
                    *v = 0;
                }
                for v in self.r19_res_mask.iter_mut() {
                    *v = 0;
                }
                self.r19_cnt = CounterTable::with_limit(4, 31);
                for v in self.r16_ring.iter_mut() {
                    *v = 0;
                }
                *self.r16_stat = [[0u64; 256]; 4];
                self.r16_pos = [0; 4];
                self.r16_n = [0; 4];
                self.r16_tick = 0;
                self.r16_mode = [0; 4];
                self.r16_lift_mask = [0; 4];
                self.r16_copy_mask = [0; 4];
                self.r16_trials = [0; 4];
            }
        }
        if self.tuning.format_version >= 18 {
            self.r11v_cur_ok = false;
            self.r11v_trial = false;
            self.r11v_short_ok = false;
            self.r11v_short_trial = false;
            self.r17v_cur_armed = false;
            self.r16v_cur_n = 0;
            self.r18v_cur_n = 0;
            self.r19v_cur_n = 0;
            if x == 0 && c == 0 {
                self.r16v_ncand = 0;
            }
            if x == 9 && c == 0 {
                self.r16v_ncand = 0;
            }
            if x == 0 && y == 0 && c == 0 {
                self.r11v_inited = false;
                self.r11v_row_valid = false;
                self.r11v_commit_valid = false;
                self.r11v_short_valid = false;
                self.r20v_cand_valid = false;
                self.r20v_row_recovered = false;
                self.r20v_commit_recovered = false;
                self.r20v_mask = 0;
                self.r20v_n = 0;
                self.r11v_hit = [[0; 2]; 4];
                self.r11v_med = [[0; 2]; 4];
                self.r11v_short_hit = [[0; 2]; 4];
                self.r11v_short_med_mask = [[0; 2]; 4];
                self.r17v_low = [0; 4];
                self.r17v_full = [0; 4];
                self.r17v_n = [0; 4];
                self.r18v_inited = false;
                self.r18v_cursor_valid = false;
                self.r18v_hist_n = 0;
                self.r18v_pair_mask = 0;
                self.r18v_pause_mask = 0;
                self.r18v_n = 0;
                self.r18v_prop_active = false;
                self.r18v_prop_mass = false;
                for e in self.r19v_table.iter_mut() {
                    *e = R19VEntry::default();
                }
                self.r19v_h = [[0; 3]; 3];
                self.r19v_hn = [0; 3];
                self.r19v_run = [0; 3];
                self.r19v_zc = [[0; 4]; 3];
                self.r19v_nc = [[0; 4]; 3];
                self.r19v_pair = [0; 3];
                self.r19v_n = [0; 3];
                self.r19v_prop_active = [false; 3];
                self.r19v_prop_step = [0; 3];
                self.r19v_prop_run = [0; 3];
            }
            if x == 0 && c == 0 && y >= 1 && !self.r11v_t.is_empty() {
                let w = img.width as usize;
                let chn = img.channels as usize;
                if self.r20v_commit_recovered
                    && !(self.r20v_n >= 32 && self.r20v_mask.count_ones() >= 30)
                {
                    self.r11v_commit_valid = false;
                }
                self.r20v_commit_recovered = false;
                self.r20v_row_recovered = false;
                self.r20v_cand_valid = false;
                self.r20v_mask = 0;
                self.r20v_n = 0;
                let prev_s = if self.r11v_commit_valid {
                    Some(self.r11v_commit_s.rem_euclid(w as i32) as u16)
                } else {
                    None
                };
                self.r11v_prepare_row(img, w, chn, y);
                if y == 1 && !self.r18v_inited {
                    self.r18v_prepare(img, w, chn);
                }
                self.r18v_cursor_valid = false;
                self.r18v_hist_n = 0;
                self.r18v_prop_active = false;
                self.r18v_prop_mass = false;
                self.r19v_hn = [0; 3];
                self.r19v_run = [0; 3];
                self.r19v_prop_active = [false; 3];
                if let Some(s) = prev_s {
                    self.r16v_push_shift(s);
                }
                self.r11v_row_valid = false;
                self.r11v_commit_valid = false;
                self.r11v_short_valid = false;
            }
            if x == 5
                && c == 0
                && y >= 1
                && self.r11v_inited
                && !self.r11v_t.is_empty()
            {
                let w = img.width as usize;
                let chn = img.channels as usize;
                self.r16v_collect(img, w, chn, y);
            }
            if x >= 2
                && c == 0
                && y >= 1
                && self.config.lifted_rgb
                && !self.channel_planar
                && self.layout_channels >= 3
            {
                self.r19v_update(img, x, y);
            }
            if x >= 2 && c == 0 && self.r18v_inited {
                let px = x - 1;
                let w = img.width as usize;
                let ch = img.channels as usize;
                let row = y * w * ch;
                let ptr = img.samples.as_ptr();
                let raw_at = |xi: usize| -> [u8; 3] {
                    let idx = row + xi * ch;
                    let s0 = unsafe { (*ptr.add(idx) & 0xff) as u8 };
                    let s1 = unsafe { (*ptr.add(idx + 1) & 0xff) as u8 };
                    let s2 = unsafe { (*ptr.add(idx + 2) & 0xff) as u8 };
                    [s0.wrapping_add(s1), s1, s2.wrapping_add(s1)]
                };
                let cur = raw_at(px);
                let left = raw_at(px - 1);
                let step = [
                    cur[0].wrapping_sub(left[0]),
                    cur[1].wrapping_sub(left[1]),
                    cur[2].wrapping_sub(left[2]),
                ];
                let zero = step[0] == 0 && step[1] == 0 && step[2] == 0;
                if self.r18v_prop_active {
                    let pair_ok = zero || step == self.r18v_prop_next;
                    self.r18v_pair_mask =
                        (self.r18v_pair_mask << 1) | pair_ok as u32;
                    self.r18v_pause_mask =
                        (self.r18v_pause_mask << 1) | zero as u32;
                    if self.r18v_n < 32 {
                        self.r18v_n += 1;
                    }
                }
                if !zero {
                    if self.r18v_hist_n < 4 {
                        self.r18v_hist[self.r18v_hist_n as usize] = step;
                        self.r18v_hist_n += 1;
                    } else {
                        self.r18v_hist[0] = self.r18v_hist[1];
                        self.r18v_hist[1] = self.r18v_hist[2];
                        self.r18v_hist[2] = self.r18v_hist[3];
                        self.r18v_hist[3] = step;
                    }
                    if self.r18v_cursor_valid && !self.r18v_ref.is_empty() {
                        let n = self.r18v_ref.len();
                        let cidx = (self.r18v_cursor as usize) % n;
                        if self.r18v_ref[cidx] == step {
                            self.r18v_cursor = ((cidx + 1) % n) as u16;
                        } else {
                            self.r18v_cursor_valid = false;
                        }
                    }
                    if !self.r18v_cursor_valid && self.r18v_hist_n >= 4 {
                        self.r18v_seed();
                    }
                }
            }
            if x >= 1
                && c == 0
                && y >= 1
                && self.config.lifted_rgb
                && !self.channel_planar
                && self.layout_channels >= 3
            {
                self.r19v_propose();
            }
            if x >= 1 && c == 0 && self.r18v_inited {
                if !self.r18v_cursor_valid && self.r18v_hist_n >= 4 {
                    self.r18v_seed();
                }
                if self.r18v_cursor_valid && !self.r18v_ref.is_empty() {
                    let n = self.r18v_ref.len();
                    let cidx = (self.r18v_cursor as usize) % n;
                    self.r18v_prop_next = self.r18v_ref[cidx];
                    self.r18v_prop_active = true;
                    self.r18v_prop_mass = self.r18v_n >= 32
                        && self.r18v_pair_mask.count_ones() >= 30;
                } else {
                    self.r18v_prop_active = false;
                    self.r18v_prop_mass = false;
                }
            }
            if x == 6
                && c == 0
                && y >= 1
                && self.r11v_inited
                && !self.r11v_t.is_empty()
            {
                let w = img.width as usize;
                let chn = img.channels as usize;
                if let Some(s) = self.r11v_query_short(img, w, chn, y) {
                    self.r11v_short_s = s;
                    self.r11v_short_valid = true;
                }
            }
            if x >= 7
                && x <= 9
                && c == 0
                && y >= 1
                && self.r11v_short_valid
                && self.r11v_inited
                && !self.r11v_t.is_empty()
            {
                let w = img.width as usize;
                let chn = img.channels as usize;
                let px = x - 1;
                let ok = self.r11v_validate_short(img, w, chn, y, px, self.r11v_short_s);
                if !ok || x == 9 {
                    self.r11v_short_valid = false;
                }
            }
            if x == 9
                && c == 0
                && y >= 1
                && self.r11v_inited
                && !self.r11v_t.is_empty()
            {
                let w = img.width as usize;
                let chn = img.channels as usize;
                if let Some(s) = self.r11v_query_phase(img, w, chn, y) {
                    self.r11v_row_s = s;
                    self.r11v_row_valid = true;
                    self.r11v_commit_s = s;
                    self.r11v_commit_valid = true;
                    self.r20v_cand_valid = false;
                } else if let Some(s) = self.r20v_query_partial(img, w, chn, y) {
                    self.r20v_cand_s = s;
                    self.r20v_cand_valid = true;
                }
            }
            if x == 13
                && c == 0
                && y >= 1
                && self.r11v_inited
                && !self.r11v_t.is_empty()
                && self.r20v_cand_valid
                && !self.r11v_row_valid
            {
                let w = img.width as usize;
                let chn = img.channels as usize;
                let s = self.r20v_cand_s;
                if self.r20v_validate_four(img, w, chn, y, s) {
                    self.r11v_row_s = s;
                    self.r11v_row_valid = true;
                    self.r11v_commit_s = s;
                    self.r11v_commit_valid = true;
                    self.r20v_row_recovered = true;
                    self.r20v_commit_recovered = true;
                    self.r20v_mask = 0;
                    self.r20v_n = 0;
                }
                self.r20v_cand_valid = false;
            }
        }
        if self.tuning.format_version >= 17
            && c == 0
            && !self.channel_planar
            && img.channels >= 3
            && y >= 7
            && x < self.r11_lock_q.len()
            && x < self.r11_prev_q.len()
            && x < self.r11_res_mask.len()
            && !self.r11_table.is_empty()
        {
            let w = img.width as usize;
            let chn = img.channels as usize;
            let mut key = 0u128;
            for i in 0..6usize {
                let r = y - 1 - i;
                let mut triple = 0u32;
                for lane in 0..3usize {
                    let cur = (img.samples[(r * w + x) * chn + lane] & 0xff) as u32;
                    let up =
                        (img.samples[((r - 1) * w + x) * chn + lane] & 0xff) as u32;
                    let v = cur.wrapping_sub(up) & 0xf;
                    triple |= v << (lane * 4);
                }
                key |= (triple as u128) << (i * 12);
            }
            let bin = r11_bucket(key, x as u32);
            let x32 = x as u32;
            let y32 = y as u32;
            let entries = &mut self.r11_table[bin];
            let mut hit_q = 0u8;
            let mut match_i: Option<usize> = None;
            let mut best_row = 0u32;
            for (j, e) in entries.iter().enumerate() {
                if e.row != 0 && e.key == key && e.x == x32 {
                    if match_i.is_none() || e.row > best_row {
                        match_i = Some(j);
                        best_row = e.row;
                    }
                    let age = y32.saturating_sub(e.row);
                    if (1..=128).contains(&age)
                        && (hit_q == 0 || age < hit_q as u32)
                    {
                        hit_q = age as u8;
                    }
                }
            }
            if let Some(j) = match_i {
                entries[j].row = y32;
            } else {
                let j = if entries[0].row <= entries[1].row {
                    0
                } else {
                    1
                };
                entries[j] = R11Entry {
                    key,
                    x: x32,
                    row: y32,
                };
            }
            if hit_q != 0 {
                if self.r11_prev_q[x] == hit_q {
                    if self.r11_lock_q[x] != hit_q {
                        self.r11_lock_q[x] = hit_q;
                        self.r11_res_mask[x] = 0xff;
                        let hb = x * 4;
                        for k in 0..4 {
                            if let Some(m) = self.r11_hit_mask.get_mut(hb + k) {
                                *m = 0;
                            }
                        }
                        for k in 0..2 {
                            if let Some(m) = self.r18_raw_mask.get_mut(x * 2 + k) {
                                *m = 0;
                            }
                            if let Some(m) = self.r18_win_mask.get_mut(x * 2 + k) {
                                *m = 0;
                            }
                        }
                        for k in 0..4 {
                            if let Some(m) = self.r20_mask.get_mut(x * 4 + k) {
                                *m = 0;
                            }
                            if let Some(m) = self.r17_maj_mask.get_mut(x * 4 + k) {
                                *m = 0;
                            }
                            if let Some(m) = self.r17_copy_mask.get_mut(x * 4 + k) {
                                *m = 0;
                            }
                        }
                        if let Some(m) = self.r19_res_mask.get_mut(x) {
                            *m = 0;
                        }
                    }
                } else {
                    self.r11_prev_q[x] = hit_q;
                }
            } else {
                self.r11_prev_q[x] = 0;
            }
            let lq = self.r11_lock_q[x] as usize;
            if chn >= 3 && lq > 0 && y > lq {
                self.r11_row_active = true;
            }
            self.r49_k = 0;
            self.r49_armed = false;
            self.r50_active = false;
        }
        self.revalidate_row(img, x, y, c);
        if self.tuning.format_version >= 16 {
            self.dir_cur_ok = false;
            if self.tuning.format_version >= 17 {
                self.dir2_cur_ok = false;
            }
            self.row_dir_probe(img, x, y, c);
        }
        if self.tuning.format_version >= 13
            && ((x == 8 && self.tuning.format_version < 14) || x == 16)
            && y >= 1
        {
            let w = img.width as usize;
            let channels = img.channels as usize;
            let stride = w * channels;
            let samples = &img.samples;
            let ptr = samples.as_ptr();
            let n = x - 1;
            let mut actual_delta = [0u8; 16];
            unsafe {
                let row = ptr.add(y * stride + c);
                let mut prev = (*row.add(0) & 0xff) as u8;
                for i in 0..n {
                    let cur = (*row.add((i + 1) * channels) & 0xff) as u8;
                    actual_delta[i] = cur.wrapping_sub(prev);
                    prev = cur;
                }
            }
            let mut best_cost = u32::MAX;
            let mut best_abs = i32::MAX;
            let mut best_s = 0i32;
            let mut best_q = 0u8;
            let inc_q = self.shift_q[c];
            let inc_s = self.shift_s[c];
            let mut inc_cost = u32::MAX;
            let mut refd = [0u8; 48];
            let _ = unsafe { ptr.add(0) };
            for k in 0..4 {
                let q = self.row_best[c][k].lag as usize;
                if q == 0 || q > y {
                    continue;
                }
                let ref_row = unsafe { ptr.add((y - q) * stride + c) };
                let mut vals = [0u8; 49];
                let mut idx0 = (-16i32).rem_euclid(w as i32) as usize;
                for v in vals.iter_mut() {
                    *v = unsafe { (*ref_row.add(idx0 * channels) & 0xff) as u8 };
                    idx0 += 1;
                    if idx0 == w {
                        idx0 = 0;
                    }
                }
                for j in 0..48 {
                    refd[j] = vals[j + 1].wrapping_sub(vals[j]);
                }
                for s in -16i32..=16 {
                    let cost = mismatch_count_u128(
                        actual_delta.as_ptr(),
                        unsafe { refd.as_ptr().add((s + 16) as usize) },
                        n,
                    );
                    if q as u8 == inc_q && s == inc_s {
                        inc_cost = cost;
                    }
                    let abs_s = s.abs();
                    if cand_better(
                        cost, abs_s, q as u8, s, best_cost, best_abs, best_q, best_s,
                    ) {
                        best_cost = cost;
                        best_abs = abs_s;
                        best_s = s;
                        best_q = q as u8;
                    }
                }
            }
            let strong = best_cost != u32::MAX && best_cost.saturating_mul(16) <= n as u32;
            let improve = if x != 16 {
                false
            } else if inc_q == 0 {
                best_q != 0 && strong
            } else if (inc_cost as u64) * 4 > n as u64 {
                best_q != 0 && strong && best_cost < inc_cost
            } else {
                best_q != 0
                    && strong
                    && best_cost < inc_cost
                    && best_cost * 8 <= inc_cost * 7
            };
            if improve {
                self.shift_q[c] = best_q;
                self.shift_s[c] = best_s;
                self.shift_off[c] = best_s.rem_euclid(w as i32) as usize;
                self.shift_inc_q[c] = best_q;
                self.shift_inc_s[c] = best_s;
                let mut last_x = ((x - 1) as i32 + best_s).rem_euclid(w as i32) as usize;
                let ref_last = unsafe {
                    (*ptr.add(
                        (y - best_q as usize) * stride + last_x * channels + c,
                    ) & 0xff) as u8
                };
                let actual_last = unsafe {
                    (*ptr.add(y * stride + (x - 1) * channels + c) & 0xff) as u8
                };
                let _ = &mut last_x;
                self.dc25_latest[c] = actual_last.wrapping_sub(ref_last);
                let _ = &mut last_x;
            }
        }
        if self.tuning.format_version >= 14 && x == 16 && y >= 2 {
            let w = img.width as usize;
            let channels = img.channels as usize;
            let stride = w * channels;
            let samples = &img.samples;
            let ptr = samples.as_ptr();
            let n = x;
            let mut actual_v = [0u8; 16];
            unsafe {
                let row = ptr.add(y * stride + c);
                let row_up = ptr.add((y - 1) * stride + c);
                for i in 0..n {
                    let cur = (*row.add(i * channels) & 0xff) as u8;
                    let up = (*row_up.add(i * channels) & 0xff) as u8;
                    actual_v[i] = cur.wrapping_sub(up);
                }
            }
            if self.shift_ref.len() < 2 * w + 16 {
                self.shift_ref.resize(2 * w + 16, 0);
            }
            let mut best_cost = u32::MAX;
            let mut best_abs = i32::MAX;
            let mut best_s = 0i32;
            let mut best_q = 0u8;
            let inc_q = self.v31_q[c];
            let inc_s = self.v31_s[c];
            let mut inc_cost = u32::MAX;
            let half = w / 2;
            let actual_lo = u64::from_ne_bytes(actual_v[0..8].try_into().unwrap());
            let actual_hi = u64::from_ne_bytes(actual_v[8..16].try_into().unwrap());
            for k in 0..4 {
                let q = self.row_best[c][k].lag as usize;
                if q == 0 || q >= y {
                    continue;
                }
                let ref_row = unsafe { ptr.add((y - q) * stride + c) };
                let ref_up = unsafe { ptr.add((y - q - 1) * stride + c) };
                for x0 in 0..w {
                    let r = unsafe { (*ref_row.add(x0 * channels) & 0xff) as u8 };
                    let ru = unsafe { (*ref_up.add(x0 * channels) & 0xff) as u8 };
                    let d = r.wrapping_sub(ru);
                    self.shift_ref[x0] = d;
                    self.shift_ref[x0 + w] = d;
                }
                for x0 in 0..16 {
                    self.shift_ref[2 * w + x0] = self.shift_ref[x0 % w];
                }
                let rptr = self.shift_ref.as_ptr();
                for r in 0..w {
                    let s = if r <= half {
                        r as i32
                    } else {
                        r as i32 - w as i32
                    };
                    let is_inc = q as u8 == inc_q && s == inc_s;
                    let bptr = unsafe { rptr.add(r) };
                    let cost = if is_inc {
                        n as u32 - prefix_matches16(actual_v.as_ptr(), bptr)
                    } else {
                        let b_lo = u64::from_ne_bytes(unsafe { *bptr.cast::<[u8; 8]>() });
                        let b_hi = u64::from_ne_bytes(unsafe {
                            *bptr.add(8).cast::<[u8; 8]>()
                        });
                        if b_lo != actual_lo && b_hi != actual_hi {
                            continue;
                        }
                        let cost = n as u32 - prefix_matches16(actual_v.as_ptr(), bptr);
                        if cost > 1 {
                            continue;
                        }
                        cost
                    };
                    if is_inc {
                        inc_cost = cost;
                    }
                    let abs_s = s.abs();
                    if cand_better(
                        cost, abs_s, q as u8, s, best_cost, best_abs, best_q, best_s,
                    ) {
                        best_cost = cost;
                        best_abs = abs_s;
                        best_s = s;
                        best_q = q as u8;
                    }
                }
            }
            let strong = best_cost != u32::MAX && best_cost.saturating_mul(16) <= n as u32;
            let improve = if inc_q == 0 {
                best_q != 0 && strong
            } else if (inc_cost as u64) * 4 > n as u64 {
                best_q != 0 && strong && best_cost < inc_cost
            } else {
                best_q != 0
                    && strong
                    && best_cost < inc_cost
                    && best_cost * 8 <= inc_cost * 7
            };
            if improve {
                self.v31_q[c] = best_q;
                self.v31_s[c] = best_s;
                self.v31_off[c] = best_s.rem_euclid(w as i32) as usize;
                self.v31_inc_q[c] = best_q;
                self.v31_inc_s[c] = best_s;
            }
        }
        if self.tuning.format_version >= 15 && NP >= N_PRED_EXPERTS_V14 {
            self.preds[33].reset();
            self.v33_cur_ok = false;
            self.v33_cur = 0;
            self.v33_partner_ok = false;
            self.v33_partner = 0;
            self.v33_suffix_ready = false;
            self.v33_suffix_pred = 0;
            if x == 0 && y == 0 {
                self.v33_cert[c.min(3)] = Cert16Offers::default();
            } else if self.tuning.format_version >= 16 {
                if y >= 4 {
                    let channels = img.channels as usize;
                    let stride = img.width as usize * channels;
                    let row = y * stride + c;
                    let pix = row + x * channels;
                    let ptr = img.samples.as_ptr();
                    let p0 = unsafe { (*ptr.add(pix - stride) & 0xff) as u32 };
                    let p1 = unsafe { (*ptr.add(pix - 2 * stride) & 0xff) as u32 };
                    let p2 = unsafe { (*ptr.add(pix - 3 * stride) & 0xff) as u32 };
                    let p3 = unsafe { (*ptr.add(pix - 4 * stride) & 0xff) as u32 };
                    let v1 = p0.wrapping_sub(p1) & 0xff;
                    let v2 = p1.wrapping_sub(p2) & 0xff;
                    let v3 = p2.wrapping_sub(p3) & 0xff;
                    let triple = v1 | (v2 << 8) | (v3 << 16);
                    let h = (triple ^ ((c as u32) << 24)).wrapping_mul(0x9e37_79b1);
                    let bin = (h >> 20) as usize;
                    let epoch = y as u32;
                    let tbl = self.v33_entry.as_mut_ptr();
                    let e = unsafe { *tbl.add(bin) };
                    let mut tag_dist = 0usize;
                    if e.tag == triple
                        && e.epoch == epoch
                        && epoch != 0
                        && e.ch as usize == c
                        && e.x != 0
                    {
                        let xp = e.x as usize - 1;
                        if xp < x {
                            let d = x - xp;
                            if d <= 64 {
                                tag_dist = d;
                            }
                        }
                    }
                    unsafe {
                        *tbl.add(bin) = V33Entry {
                            tag: triple,
                            epoch,
                            x: (x + 1) as u32,
                            ch: c as u8,
                        };
                    }
                    let idx = x * 4 + c.min(3);
                    if idx >= self.col_partner.len() {
                        let need = (x + 1).checked_mul(4).unwrap_or(0);
                        if need > self.col_partner.len() {
                            self.col_partner.resize(need, PartnerState::default());
                        }
                    }
                    let distinct_v = 1u8
                        + (v2 != v1) as u8
                        + ((v3 != v1 && v3 != v2) as u8);
                    let mut dist = 0usize;
                    let mut support = 0u8;
                    let mut active = false;
                    let mut residue_mask = 0u16;
                    if let Some(st) = self.col_partner.get_mut(idx) {
                        if st.support == 0 && tag_dist != 0 {
                            st.dist = tag_dist as u8;
                            active = true;
                        } else if st.support > 0 {
                            active = true;
                        }
                        dist = st.dist as usize;
                        support = st.support;
                        residue_mask = st.residue_mask;
                    }
                    let cached_pred = if active && dist > 0 && dist <= x {
                        let xp = x - dist;
                        let cur =
                            unsafe { (*ptr.add(row + xp * channels) & 0xff) as u32 };
                        let cur_up = unsafe {
                            (*ptr.add((y - 1) * stride + xp * channels + c) & 0xff)
                                as u32
                        };
                        Some(p0.wrapping_add(cur.wrapping_sub(cur_up)) & 0xff)
                    } else {
                        None
                    };
                    if let Some(pred) = cached_pred {
                        self.v33_partner = pred as u8;
                        self.v33_partner_ok = true;
                    }
                    let tag_pred = if tag_dist != 0 {
                        let xp = x - tag_dist;
                        let cur =
                            unsafe { (*ptr.add(row + xp * channels) & 0xff) as u32 };
                        let cur_up = unsafe {
                            (*ptr.add((y - 1) * stride + xp * channels + c) & 0xff)
                                as u32
                        };
                        let pred = p0.wrapping_add(cur.wrapping_sub(cur_up)) & 0xff;
                        self.v33_cur = pred as u8;
                        self.v33_cur_ok = true;
                        if self.v33_cert[c.min(3)].armed {
                            self.preds[33].set(pred);
                        }
                        Some(pred)
                    } else {
                        if let Some(pred) = cached_pred {
                            if support >= 5 {
                                self.preds[33].set(pred);
                            }
                        }
                        None
                    };
                    if distinct_v >= 3 && residue_mask == u16::MAX {
                        if let Some(pred) = tag_pred.or(cached_pred) {
                            self.v33_suffix_pred = pred as u8;
                            self.v33_suffix_ready = true;
                        }
                    }
                }
            } else if x >= 1 && y >= 4 {
                let channels = img.channels as usize;
                let stride = img.width as usize * channels;
                let row = y * stride + c;
                let pix = row + x * channels;
                let ptr = img.samples.as_ptr();
                let p0 = unsafe { (*ptr.add(pix - stride) & 0xff) as u32 };
                let p1 = unsafe { (*ptr.add(pix - 2 * stride) & 0xff) as u32 };
                let p2 = unsafe { (*ptr.add(pix - 3 * stride) & 0xff) as u32 };
                let p3 = unsafe { (*ptr.add(pix - 4 * stride) & 0xff) as u32 };
                let v1 = p0.wrapping_sub(p1) & 0xff;
                let v2 = p1.wrapping_sub(p2) & 0xff;
                let v3 = p2.wrapping_sub(p3) & 0xff;
                let triple = v1 | (v2 << 8) | (v3 << 16);
                let h = (triple ^ ((c as u32) << 24)).wrapping_mul(0x9e37_79b1);
                let bin = (h >> 20) as usize;
                let epoch = y as u32;
                let tbl = self.v33_entry.as_mut_ptr();
                let e = unsafe { *tbl.add(bin) };
                let mut hit_xp = 0usize;
                if e.tag == triple
                    && e.epoch == epoch
                    && e.ch as usize == c
                    && e.x < x as u32
                {
                    let d = x - e.x as usize;
                    if d <= 64 {
                        hit_xp = e.x as usize;
                    }
                }
                unsafe {
                    *tbl.add(bin) = V33Entry {
                        tag: triple,
                        epoch,
                        x: x as u32,
                        ch: c as u8,
                    };
                }
                if hit_xp > 0 {
                    let xp = hit_xp;
                    let cur = unsafe { (*ptr.add(row + xp * channels) & 0xff) as u32 };
                    let cur_up = unsafe {
                        (*ptr.add((y - 1) * stride + xp * channels + c) & 0xff) as u32
                    };
                    let pred = p0.wrapping_add(cur.wrapping_sub(cur_up)) & 0xff;
                    self.v33_cur = pred as u8;
                    self.v33_cur_ok = true;
                    if self.v33_cert[c.min(3)].armed {
                        self.preds[33].set(pred);
                    }
                }
            }
        }
        if self.config.has(0)
            && self.config.spatial == 1
            && self.config.period_y > 0
            && self.config.shift_y == 0
        {
            let lag = MatchModel::periodic_lag(
                self.config.period_y,
                img.width as usize,
                img.channels as usize,
                self.channel_planar,
            );
            self.matchm.begin_periodic(lag);
        } else if self.config.has(0) && self.config.spatial == 2 && self.config.period_x > 0 {
            let lag = MatchModel::periodic_lag_x(
                self.config.period_x,
                img.channels as usize,
                self.channel_planar,
            );
            self.matchm.begin_periodic(lag);
        }
        self.matchm.begin_byte();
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
        if c == 0 && self.tuning.format_version >= 13 && !self.channel_planar {
            self.fill_source_cache(&f, x, y, interior, l);
        }
        if self.tuning.format_version >= 18 {
            self.r9_prepare(img, x, y, c);
        }

        let ch = c as u32 + 1;
        let mut salt = mix2(
            ch.wrapping_mul(0x9E37_79B1) ^ aux.wrapping_mul(0x85EB_CA77),
            0x5EED_1234,
        );
        // For the low byte of a 16 bit sample the high byte alone is a coarse
        // context; fold in the low bytes of the neighbours.
        if aux & 1 == 1 {
            let lo = f.get_full(xi - 1, yi, c) & 0xff;
            let uo = f.get_full(xi, yi - 1, c) & 0xff;
            let ulo = f.get_full(xi - 1, yi - 1, c) & 0xff;
            salt = mix2(salt ^ 0xABCD, mix2(lo, mix2(uo, ulo)));
        }

        let ql = q8(l);
        let qu = q8(u);
        let qul = q8(ul);
        let qur = q8(ur);
        let qll = q8(ll);
        let quu = q8(uu);

        let med = med_predict(l, u, ul);
        if self.tuning.format_version >= 17 {
            self.r16_cur_u = u as u8;
        }
        if self.tuning.format_version >= 18
            && !self.r11v_t.is_empty()
            && x >= 9
            && y >= 1
            && c < self.r11v_lanes
        {
            self.r11v_lane = c as u8;
            self.r11v_bucket = ((x & 3) == 0) as u8;
            self.r11v_cur_med = med as u8;
            self.r11v_trial = true;
            if self.r11v_row_valid {
                let w = self.r11v_w;
                let t = ((x as i32 + self.r11v_row_s).rem_euclid(w as i32)) as usize;
                let base = c * w;
                let pred = ((l & 0xff) as u32)
                    .wrapping_add(self.r11v_t[base + t] as u32)
                    .wrapping_add(self.r11v_c[base + x] as u32)
                    & 0xff;
                self.r11v_cur_pred = pred as u8;
                self.r11v_cur_ok = true;
                let lane = c;
                self.r17v_cur_armed = lane < 4
                    && self.r17v_n[lane] >= 64
                    && self.r17v_low[lane].count_ones() >= 63
                    && self.r17v_full[lane].count_ones() <= 60;
            }
        }
        if self.tuning.format_version >= 18
            && !self.r11v_t.is_empty()
            && (6..=8).contains(&x)
            && y >= 1
            && c < self.r11v_lanes
        {
            self.r11v_short_lane = c as u8;
            self.r11v_short_bucket = ((x & 3) == 0) as u8;
            self.r11v_short_med = med as u8;
            self.r11v_short_trial = true;
            if self.r11v_short_valid {
                let w = self.r11v_w;
                let t = ((x as i32 + self.r11v_short_s).rem_euclid(w as i32)) as usize;
                let base = c * w;
                let pred = ((l & 0xff) as u32)
                    .wrapping_add(self.r11v_t[base + t] as u32)
                    .wrapping_add(self.r11v_c[base + x] as u32)
                    & 0xff;
                self.r11v_short_pred = pred as u8;
                self.r11v_short_ok = true;
            }
        }
        if self.tuning.format_version >= 18
            && !self.r11v_t.is_empty()
            && (5..=8).contains(&x)
            && y >= 1
            && c < self.r11v_lanes
            && self.r16v_ncand > 0
        {
            let w = self.r11v_w;
            let base = c * w;
            let l8 = (l & 0xff) as u32;
            let mut n = 0usize;
            let mut bs = [0u8; 4];
            let mut ws = [0u16; 4];
            for k in 0..self.r16v_ncand as usize {
                let s = self.r16v_cand_s[k];
                let t = ((x as i32 + s).rem_euclid(w as i32)) as usize;
                let pred = (l8
                    .wrapping_add(self.r11v_t[base + t] as u32)
                    .wrapping_add(self.r11v_c[base + x] as u32)
                    & 0xff) as u8;
                let wt = self.r16v_cand_w[k];
                let mut merged = false;
                for j in 0..n {
                    if bs[j] == pred {
                        ws[j] = ws[j].saturating_add(wt);
                        merged = true;
                        break;
                    }
                }
                if !merged && n < 4 {
                    bs[n] = pred;
                    ws[n] = wt;
                    n += 1;
                }
            }
            self.r16v_cur_n = n as u8;
            for j in 0..n {
                self.r16v_cur_b[j] = bs[j];
                self.r16v_cur_w[j] = ws[j];
            }
        }
        if self.tuning.format_version >= 18
            && self.r18v_inited
            && self.r18v_prop_mass
            && self.r18v_prop_active
            && x >= 1
            && y >= 1
            && c < 3
            && self.config.lifted_rgb
            && !self.channel_planar
        {
            let l8 = (l & 0xff) as u8;
            let [dr, dg, db] = self.r18v_prop_next;
            let delta = match c {
                0 => dr.wrapping_sub(dg),
                1 => dg,
                _ => db.wrapping_sub(dg),
            };
            let p0 = l8;
            let p1 = l8.wrapping_add(delta);
            let zeros = self.r18v_pause_mask.count_ones().min(32);
            let nexts = 32 - zeros;
            let mut n = 0usize;
            let mut bs = [0u8; 2];
            let mut ws = [0u16; 2];
            if zeros > 0 {
                bs[n] = p0;
                ws[n] = zeros as u16;
                n += 1;
            }
            if nexts > 0 {
                if n > 0 && bs[0] == p1 {
                    ws[0] = ws[0].saturating_add(nexts as u16);
                } else if n < 2 {
                    bs[n] = p1;
                    ws[n] = nexts as u16;
                    n += 1;
                }
            }
            self.r18v_cur_n = n as u8;
            for j in 0..n {
                self.r18v_cur_b[j] = bs[j];
                self.r18v_cur_w[j] = ws[j];
            }
        }
        let (pc_cur, pc_left) = if !self.channel_planar && c > 0 {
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
        let (pc2_cur, pc2_left) = if !self.channel_planar && c > 1 {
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
        if self.tuning.format_version >= 18
            && !self.r19v_table.is_empty()
            && self.config.lifted_rgb
            && !self.channel_planar
            && self.layout_channels >= 3
            && self.src_cache.valid
            && x >= 1
            && y >= 1
            && c < 3
        {
            let mut opts = [[(0u8, 0u16); 2]; 3];
            let mut opt_n = [0usize; 3];
            for lane in 0..3usize {
                if self.r19v_prop_active[lane]
                    && self.r19v_n[lane] >= 32
                    && self.r19v_pair[lane].count_ones() >= 30
                {
                    let run = (self.r19v_prop_run[lane] as usize).min(3);
                    let wz = self.r19v_zc[lane][run];
                    let wn = self.r19v_nc[lane][run];
                    if wz > 0 {
                        opts[lane][opt_n[lane]] = (0, wz);
                        opt_n[lane] += 1;
                    }
                    if wn > 0 && opt_n[lane] < 2 {
                        opts[lane][opt_n[lane]] = (self.r19v_prop_step[lane], wn);
                        opt_n[lane] += 1;
                    }
                }
            }
            let l8 = (l & 0xff) as u8;
            let mut bs = [0u8; 4];
            let mut ws = [0u16; 4];
            let mut n = 0usize;
            let add = |bs: &mut [u8; 4], ws: &mut [u16; 4], n: &mut usize, b: u8, w: u16| {
                for j in 0..*n {
                    if bs[j] == b {
                        ws[j] = ws[j].saturating_add(w);
                        return;
                    }
                }
                if *n < 4 {
                    bs[*n] = b;
                    ws[*n] = w;
                    *n += 1;
                }
            };
            if c == 1 || c == 2 {
                let lane = if c == 1 { 0usize } else { 2usize };
                if opt_n[lane] > 0 {
                    let raw_left = if c == 1 {
                        self.src_cache.l & 0xff
                    } else {
                        (self.src_cache.l >> 16) & 0xff
                    };
                    let pc = pc_cur & 0xff;
                    for k in 0..opt_n[lane] {
                        let (step, wt) = opts[lane][k];
                        let pred = raw_left
                            .wrapping_add(step as u32)
                            .wrapping_sub(pc)
                            & 0xff;
                        add(&mut bs, &mut ws, &mut n, pred as u8, wt);
                    }
                }
            }
            if n > 0 {
                self.r19v_cur_n = n as u8;
                for j in 0..n {
                    self.r19v_cur_b[j] = bs[j];
                    self.r19v_cur_w[j] = ws[j];
                }
            }
        }
        if self.tuning.format_version >= 14 {
            self.med_cur = med as u8;
        }
        let g1 = grad8(l as i32 - ul as i32);
        let g2 = grad8(u as i32 - ul as i32);

        if self.tuning.format_version >= 16
            && self.config.lifted_rgb
            && !self.channel_planar
            && (c == 1 || c == 2)
        {
            let lane = c - 1;
            self.raw_low_lane = lane as u8;
            self.raw_low_pc = pc_cur as u8;
            if x == 0 {
                let prev_ok = self.raw_row_cnt[lane] == 32
                    && self.raw_row_mask[lane].count_ones() >= 31
                    && self.raw_row_nz[lane] != 0;
                self.raw_carry[lane] = prev_ok;
                self.raw_fresh_n[lane] = 0;
                self.raw_fresh_s[lane] = 0;
                self.raw_row_mask[lane] = 0;
                self.raw_row_nz[lane] = 0;
                self.raw_row_cnt[lane] = 0;
                self.raw_low_mask[lane] = 0;
                self.raw_low_nz[lane] = 0;
                if self.tuning.format_version >= 17 {
                    self.r49_last_or[lane] = 0;
                    self.r49_cur_or[lane] = 0;
                    self.r49_cur_cnt[lane] = 0;
                    self.r49_last_first[lane] = 0;
                    self.r49_cur_first[lane] = 0;
                    self.r49_last_change[lane] = false;
                    self.r49_cur_change[lane] = false;
                    self.r49_have[lane] = false;
                }
            } else {
                if (self.raw_low_mask[lane] == 0xff
                    && (self.raw_low_nz[lane] & 0x7f) != 0)
                    || (self.raw_carry[lane] && self.raw_fresh_n[lane] >= 2)
                {
                    self.raw_low_pred =
                        (self.raw_low_prev[lane] as u32).wrapping_sub(pc_cur) as u8;
                    self.raw_low_armed = true;
                }
                if self.tuning.format_version >= 17 && self.r49_have[lane] {
                    let distinct = self.r49_last_change[lane]
                        || self.r49_cur_change[lane]
                        || (self.r49_cur_cnt[lane] > 0
                            && self.r49_cur_first[lane] != self.r49_last_first[lane]);
                    if distinct {
                        let or = self.r49_last_or[lane] | self.r49_cur_or[lane];
                        let k = or.trailing_zeros() as u8;
                        if (3..=5).contains(&k) {
                            self.r49_k = k;
                            self.r49_pred =
                                (self.raw_low_prev[lane] as u32).wrapping_sub(pc_cur) as u8;
                            if self.r49_n[lane] >= 16 {
                                let c = self.r49_cand[lane].count_ones();
                                let m = self.r49_med[lane].count_ones();
                                if c >= 14 && c >= m + 4 {
                                    self.r49_armed = true;
                                }
                            }
                        }
                    }
                }
                if self.tuning.format_version >= 17
                    && y > 0
                    && self.src_cache.valid
                    && self.r50_v_mask[lane] == u32::MAX
                {
                    let ones = self.r50_one_mask[lane].count_ones();
                    let zeros = 32 - ones;
                    if ones >= 4
                        && zeros >= 4
                        && self.r50_med_mask[lane].count_ones() <= 16
                    {
                        let raw_u = if c == 1 {
                            (self.src_cache.u & 0xff) as u32
                        } else {
                            ((self.src_cache.u >> 16) & 0xff) as u32
                        };
                        let b0 = raw_u.wrapping_sub(pc_cur) & 0xff;
                        self.r50_c0 = b0 as u8;
                        self.r50_c1 = b0.wrapping_add(1) as u8;
                        self.r50_active = true;
                    }
                }
            }
        }
        // R32: quantized tile-error masses for raw R/B lanes.
        self.r32_obs = false;
        self.r32_valid = false;
        if self.tuning.format_version >= 17 && !self.channel_planar && x >= 1 && y >= 1 {
            let lane_opt = if self.config.lifted_rgb {
                match c {
                    1 => Some((0usize, 0u32)),
                    2 => Some((1usize, 16u32)),
                    _ => None,
                }
            } else if c < 4 {
                Some((c, 0u32))
            } else {
                None
            };
            if let Some((lane, shift)) = lane_opt {
                let (sl, su, sul) = if self.config.lifted_rgb {
                    (
                        (self.src_cache.l >> shift) & 0xff,
                        (self.src_cache.u >> shift) & 0xff,
                        (self.src_cache.ul >> shift) & 0xff,
                    )
                } else {
                    (l, u, ul)
                };
                let t = sl.wrapping_add(su).wrapping_sub(sul) & 0xff;
                let pc = if self.config.lifted_rgb { pc_cur & 0xff } else { 0 };
                let bucket = ((x & 7) == 0) as usize;
                self.r32_obs = true;
                self.r32_lane = lane as u8;
                self.r32_bucket = bucket as u8;
                self.r32_pc = pc as u8;
                self.r32_t = t as u8;
                let cnt = &self.r32_cnt[lane][bucket];
                let inset: u32 = cnt.c[..5].iter().map(|&v| v as u32).sum();
                if cnt.n >= 32
                    && inset * 32 >= 30 * cnt.n as u32
                    && cnt.med_mask.count_ones() <= 6
                {
                    self.r32_valid = true;
                    self.r32_base = (t.wrapping_sub(pc)) as u8;
                    for k in 0..5 {
                        self.r32_w[k] = cnt.c[k].saturating_add(1);
                    }
                }
            }
        }
        self.hashes[0] = mix2(salt, 0x01);
        self.hashes[1] = mix2(mix2(salt, l), 0x02);
        self.hashes[2] = mix2(mix2(mix2(salt, ll), l), 0x03);
        self.hashes[3] = mix2(mix2(mix2(salt, lll), mix2(ll, l)), 0x04);
        self.hashes[4] = mix2(mix2(salt, l), mix2(u, 0x05));
        self.hashes[5] = mix2(mix2(salt, u), mix2(ul, 0x06));
        // Two previous channels at once (their current and left values).
        self.hashes[6] = if self.channel_planar {
            mix2(mix2(salt, mix2(q8(l), q8(u))), mix2(q8(ul), q8(uu)))
        } else if c > 1 {
            mix2(
                mix2(salt, mix2(q8(pc_cur), q8(pc2_cur))),
                mix2(q8(pc_left), q8(pc2_left)),
            )
        } else if c == 1 {
            mix2(
                mix2(salt, mix2(q8(pc_cur), q8(pc_left))),
                mix2(q8(l), q8(u)),
            )
        } else {
            mix2(mix2(salt, mix2(q8(l), q8(u))), mix2(q8(ul), q8(uu)))
        };
        self.hashes[7] = mix2(mix2(mix2(salt, med >> 3), g1), mix2(g2, 0x08));
        if self.tuning.format_version >= 9 {
            // Linear 4-bit buckets match the roughly uniform ink excursions
            // better than the logarithmic quantiser.
            let ql4 = l >> 4;
            let qu4 = u >> 4;
            let qul4 = ul >> 4;
            let qur4 = ur >> 4;
            let qll4 = ll >> 4;
            let quu4 = uu >> 4;
            let pair_a = Q4_PAIR_MIX[((ql4 << 4) | qu4) as usize];
            let pair_b = Q4_PAIR_MIX[((qul4 << 4) | qur4) as usize];
            self.hashes[8] = mix2(mix2(pair_a, pair_b), salt);
            self.hashes[9] = mix2(mix2(mix2(ql4, qll4), mix2(qu4, quu4)), salt);
        } else {
            self.hashes[8] = mix2(mix2(mix2(ql, qu), mix2(qul, qur)), salt);
            self.hashes[9] = mix2(mix2(mix2(ql, qll), mix2(qu, quu)), salt);
        }
        self.hashes[10] = mix2(mix2(mix2(salt, u), mix2(uu, uuu)), 0x0b);
        self.hashes[11] = mix2(mix2(mix2(salt, g1), mix2(g2, ql)), qu);
        self.hashes[12] = if !self.channel_planar && c > 0 {
            mix2(mix2(salt, pc_cur), mix2(pc_left, 0x0d))
        } else {
            mix2(mix2(salt, l), mix2(ll, u))
        };
        self.hashes[13] = if !self.channel_planar && c >= 2 {
            if c == 2 {
                mix2(mix2(mix2(salt, pc2_cur), mix2(pc_cur, l)), 0x0e)
            } else {
                let r0 = f.get(xi, yi, 0);
                let g = f.get(xi, yi, 1);
                mix2(mix2(mix2(salt, r0), mix2(g, l)), 0x0e)
            }
        } else if !self.channel_planar && c == 1 {
            mix2(mix2(salt, pc_cur), mix2(l, u))
        } else {
            mix2(mix2(mix2(salt, l), mix2(u, uul)), 0x0f)
        };
        if self.tuning.format_version >= 13
            && !self.channel_planar
            && img.channels >= 4
            && c == 3
        {
            self.r39_hash(&f, xi, yi);
        }
        self.hashes[14] = mix2(mix2(mix2(l >> 2, u >> 2), mix2(ul >> 2, uu >> 2)), salt);
        // Context from the MED prediction errors of the left and upper pixels.
        let med_l = med_predict(ll, ul, lul);
        let med_u = med_predict(ul, uu, uul);
        let e1 = grad8(l as i32 - med_l as i32);
        let e2 = grad8(u as i32 - med_u as i32);
        self.hashes[15] = mix2(mix2(mix2(salt, e1), mix2(e2, med >> 3)), (ql << 4) | qu);
        // Run length of identical samples on the current row.
        let run = (l == ll) as u32 + (l == lll) as u32 + (l == llll) as u32;
        self.hashes[16] = mix2(mix2(salt, l), run);

        // Position inside the JPEG 8x8 block (the DCT-II grid). Blocking and
        // ringing artefacts are strongly phase dependent.
        let phase = ((x & 7) as u32) | (((y & 7) as u32) << 3);
        self.hashes[17] = mix2(salt, phase);

        let cphase = ((x & 1) as u32) | (((y & 1) as u32) << 1);

        // 4:2:0 chroma: chroma was coded on a half-resolution grid, so the
        // chroma samples two pixels away are the relevant neighbourhood.
        self.hashes[18] = if !self.channel_planar && c > 0 {
            let pc0 = f.get(xi, yi, c - 1);
            let pcl = f.get(xi - 2, yi, c - 1);
            let pcu = f.get(xi, yi - 2, c - 1);
            mix2(mix2(salt, cphase), mix2(q8(pc0), mix2(q8(pcl), q8(pcu))))
        } else {
            mix2(mix2(salt, phase), q8(u))
        };

        // The co-sited 2x2 luma block: in 4:2:0 this is the block the chroma
        // sample was derived from, and (x&1, y&1) is the position inside it.
        self.hashes[19] = if !self.channel_planar && c > 0 {
            let g0 = f.get(xi, yi, 0);
            let g1 = f.get(xi - 1, yi, 0);
            let g2 = f.get(xi, yi - 1, 0);
            let g3 = f.get(xi - 1, yi - 1, 0);
            mix2(
                mix2(salt, cphase),
                mix2(mix2(q8(g0), q8(g1)), mix2(q8(g2), q8(g3))),
            )
        } else {
            mix2(mix2(salt, phase), mix2(ql, qu))
        };

        let ind_hash = mix2(mix2(salt, l), mix2(u, ul));
        if self.indirect_on() {
            self.indirect.begin_byte(ind_hash);
        }

        let activity = (l as i32 - u as i32).unsigned_abs() + (u as i32 - ul as i32).unsigned_abs();
        let act = match activity {
            0..=3 => 0,
            4..=11 => 1,
            12..=31 => 2,
            _ => 3,
        };
        let transfer_act = if activity == 0 {
            0
        } else if activity <= 3 {
            1
        } else if activity <= 11 {
            2
        } else {
            3
        };
        self.ch = c.min(3);
        let gate_state = if self.tuning.format_version >= 13 && aux == 0 {
            let raw_high = if img.channels >= 3 && !self.channel_planar {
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
        self.left_byte = l as u8;
        self.direct_index = aux == 0;
        self.med_q = med >> 4;
        self.pred_state = self.matchm.len_bucket().max(self.indirect.len_bucket());
        self.sel_base = (self.ch * 4 + gate_state) * 4 + self.pred_state;
        // Spatial predictors, cheapest first: MED, average, planar, GAP.
        if !flat_kind {
            self.preds[0].set(med);
            self.preds[1].set((l + u) >> 1);
            self.preds[2].set((l + u).saturating_sub(ul).min(255));
        }
        let dh = (l as i32 - ll as i32).abs()
            + (u as i32 - ul as i32).abs()
            + (ur as i32 - u as i32).abs();
        let dv = (l as i32 - ul as i32).abs()
            + (u as i32 - uu as i32).abs()
            + (ur as i32 - nne as i32).abs();
        let gap = if dv - dh > 32 {
            l
        } else if dv - dh < -32 {
            u
        } else {
            ((l as i32 + u as i32) / 2 + (ur as i32 - ul as i32) / 4).clamp(0, 255) as u32
        };
        if !flat_kind {
            self.preds[3].set(gap);
            // Raw neighbours: the 2D neighbourhood, diagonals and two-back samples.
            self.preds[4].set(l);
            self.preds[5].set(u);
            self.preds[6].set(ll);
            self.preds[7].set(uu);
            self.preds[8].set(ul);
            self.preds[9].set(ur);
            self.preds[12].set(lll);
            self.preds[13].set(uuu);
            // Linear continuation along the row/column (2L-LL, 2U-UU).
            self.preds[10].set((2 * l as i32 - ll as i32).clamp(0, 255) as u32);
            self.preds[11].set((2 * u as i32 - uu as i32).clamp(0, 255) as u32);
            // The co-located/left values of the previous channel predict chroma.
            // R39: for RGBA alpha use reconstructed raw B instead of B-G.
            if !self.channel_planar && c > 0 {
                if self.tuning.format_version >= 13 && img.channels >= 4 && c == 3 {
                    self.r39_preds(&f, xi, yi);
                } else if c <= 2 {
                    self.preds[14].set(pc_cur);
                    self.preds[15].set(pc_left);
                } else {
                    self.preds[14].set(f.get(xi, yi, c - 1));
                    self.preds[15].set(f.get(xi - 1, yi, c - 1));
                }
            } else {
                self.preds[14].reset();
                self.preds[15].reset();
            }
            // Mean of the two diagonal continuations.
            let dl = 2 * ul as i32 - uul as i32;
            let dr = 2 * ur as i32 - uur as i32;
            self.preds[16].set(((dl + dr) / 2).clamp(0, 255) as u32);
        }

        // R21/R29: per-column diagonal H and vertical Up-V candidates for
        // slot 28, ranked by hits with ties H-, H+, V-, V+.
        if !flat_kind && self.tuning.format_version >= 15 {
            self.preds[28].reset();
            self.r21_valid = false;
            self.r29_valid = 0;
            if c < 4 {
                let idx = ((x & 2047) * 4 + c) as u32;
                let base = idx as usize * 4;
                let mut h_cand = [0u8; 2];
                if x >= 2 && x + 1 < img.width as usize && y >= 1 {
                    h_cand = [
                        (l.wrapping_add(ul).wrapping_sub(lul) & 255) as u8,
                        (l.wrapping_add(ur).wrapping_sub(u) & 255) as u8,
                    ];
                    self.r21_cand = h_cand;
                    self.r21_idx = idx;
                    self.r21_valid = true;
                }
                let mut v_cand = [0u8; 2];
                let mut v_valid = 0u8;
                if y >= 2 {
                    if x >= 1 {
                        v_cand[0] =
                            (u.wrapping_add(ul).wrapping_sub(uul) & 255) as u8;
                        v_valid |= 1;
                    }
                    if x + 1 < img.width as usize {
                        v_cand[1] =
                            (u.wrapping_add(ur).wrapping_sub(nne) & 255) as u8;
                        v_valid |= 2;
                    }
                }
                if v_valid != 0 {
                    self.r29_cand = v_cand;
                    self.r29_valid = v_valid;
                    self.r21_idx = idx;
                }
                let mut best_hits = 0u32;
                let mut best_pred = 0u8;
                let mut have = false;
                if self.r21_valid && self.r21_med[idx as usize].count_ones() <= 2 {
                    for (s, &cand) in h_cand.iter().enumerate() {
                        let hits = self.r21_mask[base + s].count_ones();
                        if hits >= 7 && (!have || hits > best_hits) {
                            best_hits = hits;
                            best_pred = cand;
                            have = true;
                        }
                    }
                }
                if v_valid != 0 && self.r29_med[idx as usize].count_ones() <= 2 {
                    for s in 0..2usize {
                        if v_valid & (1 << s) == 0 {
                            continue;
                        }
                        let hits = self.r21_mask[base + 2 + s].count_ones();
                        if hits >= 7 && (!have || hits > best_hits) {
                            best_hits = hits;
                            best_pred = v_cand[s];
                            have = true;
                        }
                    }
                }
                if have {
                    self.preds[28].set(best_pred as u32);
                }
            }
        }

        // R24: cyclic 64-column tile rotation fallback for slot 28 when the
        // per-column diagonal certification did not propose a byte.
        if self.tuning.format_version >= 15
            && !self.preds[28].valid
            && x & 63 != 0
            && y >= 2
            && c < 4
        {
            let w = img.width as usize;
            let n_spans = (w + 63) / 64;
            let span = x >> 6;
            if span < n_spans && n_spans > 0 && self.tile_rot.len() >= 4 * n_spans {
                let s = self.tile_rot[c * n_spans + span];
                if s != i8::MIN {
                    let s0 = span * 64;
                    let t = (w - s0).min(64);
                    let local = x - s0;
                    let mut j = local as i32 + s as i32;
                    if j < 0 {
                        j += t as i32;
                    } else if j >= t as i32 {
                        j -= t as i32;
                    }
                    let h = self.tile_hprev[c * w + s0 + j as usize];
                    self.preds[28].set(l.wrapping_add(h as u32) & 255);
                }
            }
        }

        // R31: tile gradient stencil in slot 28. For each raw lane compare
        // H above, H left and H two rows above over the last eight columns
        // of the current 8-column strip; issue S_L + H - pc_cur when the
        // rolling candidate/med certificates are strong.
        self.r31_obs = false;
        if !flat_kind && self.tuning.format_version >= 17 && NP >= N_PRED_EXPERTS_V14 && x >= 2 && y >= 2 {
            let lane_opt = if self.config.lifted_rgb {
                match c {
                    1 => Some((0usize, 0u32)),
                    2 => Some((1usize, 16u32)),
                    _ => None,
                }
            } else if c < 4 {
                Some((c, 0u32))
            } else {
                None
            };
            if let Some((lane, shift)) = lane_opt {
                let (rl, ru, rul, rll, ru2, rul2) = if self.config.lifted_rgb {
                    let src_l = (self.src_cache.l >> shift) & 0xff;
                    let src_u = (self.src_cache.u >> shift) & 0xff;
                    let src_ul = (self.src_cache.ul >> shift) & 0xff;
                    let raw_at = |px: isize, py: isize| -> u8 {
                        let p = f.raw_pixel_at(px, py, interior);
                        match shift {
                            0 => p[0] as u8,
                            16 => p[2] as u8,
                            _ => 0,
                        }
                    };
                    let rll = raw_at(xi - 2, yi);
                    let ru2 = raw_at(xi, yi - 2);
                    let rul2 = raw_at(xi - 1, yi - 2);
                    (
                        src_l as u8,
                        src_u as u8,
                        src_ul as u8,
                        rll,
                        ru2,
                        rul2,
                    )
                } else {
                    let ch = c;
                    (
                        f.get(xi - 1, yi, ch) as u8,
                        f.get(xi, yi - 1, ch) as u8,
                        f.get(xi - 1, yi - 1, ch) as u8,
                        f.get(xi - 2, yi, ch) as u8,
                        f.get(xi, yi - 2, ch) as u8,
                        f.get(xi - 1, yi - 2, ch) as u8,
                    )
                };
                let hc = [
                    ru.wrapping_sub(rul),
                    rl.wrapping_sub(rll),
                    ru2.wrapping_sub(rul2),
                ];
                let sums = self.r31_sum[lane];
                let mut best = 0usize;
                for k in 1..3 {
                    if sums[k] < sums[best] {
                        best = k;
                    }
                }
                let hidden = self.r31_cand_mask[lane];
                let hmed = self.r31_med_mask[lane];
                let armed = self.r31_n[lane] >= 16
                    && hidden.count_ones() >= 10
                    && hmed.count_ones() <= 3;
                let pc = if self.config.lifted_rgb { pc_cur as u8 } else { 0 };
                let raw_pred = rl.wrapping_add(hc[best]);
                let pred = raw_pred.wrapping_sub(pc);
                if armed {
                    self.preds[28].set(pred as u32);
                }
                self.r31_obs = true;
                self.r31_lane = lane as u8;
                self.r31_pc = pc;
                self.r31_pred = pred;
                self.r31_raw_l = rl;
                self.r31_h = hc;
            }
        }

        // R31: index repeated 16-wide segment gradients in slot 29. Only
        // completed spans are inserted (after local 15); at local 4 the three
        // already decoded internal H select a past source span, whose H at
        // the same offset predicts L+H. Stop the span match on first miss and
        // keep scoring continuation hits while unarmed.
        if self.tuning.format_version >= 16 && NP >= N_PRED_EXPERTS_V14 && c < 4 {
            self.preds[29].reset();
            self.seg_pred_ok = false;
            self.seg_ins_ok = false;
            self.short_pred_ok = false;
            self.short_ins_ok = false;
            self.trans_pred_ok = false;
            self.trans_ins_ok = false;
            let w = img.width as usize;
            let local = x & 15;
            let span0 = x & !15;
            let n_spans = (w + 15) / 16;
            if self.prev_tag.len() < n_spans * 4 {
                self.prev_tag.resize(n_spans * 4, 0);
            }
            let sp_index = (span0 >> 4) * 4 + c;
            let full = span0 + 16 <= w && y < img.height as usize;
            if local == 0 {
                self.seg_active[c] = false;
            }
            if local == 0 || local == 4 {
                self.trans_active[c] = false;
            }
            if full {
                let channels = img.channels as usize;
                let stride = w * channels;
                let samples = &img.samples;
                let cur_abs = y * w + span0;
                if local >= 1 && local <= 3 {
                    if local == 1 {
                        self.trans_active[c] = false;
                        let pt = self.prev_tag[sp_index];
                        if pt != 0 {
                            let bin =
                                (pt.wrapping_mul(0x9e37_79b1) >> 21) as usize;
                            let e = self.trans_entry[bin];
                            if e.key == pt && e.support >= 3 {
                                let src_abs = e.succ_ptr as usize;
                                if src_abs + 15 < cur_abs {
                                    self.trans_active[c] = true;
                                    self.trans_src[c] = e.succ_ptr;
                                }
                            }
                        }
                    }
                    if self.trans_active[c] {
                        let src = self.trans_src[c] as usize;
                        let a = (samples[(src + local) * channels + c] & 0xff)
                            as u32;
                        let b = (samples[(src + local - 1) * channels + c]
                            & 0xff) as u32;
                        let pred =
                            l.wrapping_add(a.wrapping_sub(b) & 0xff) & 255;
                        self.trans_pred = pred as u8;
                        self.trans_pred_ok = true;
                        self.preds[29].set(pred);
                    }
                }
                if local == 3 || local == 4 || local == 15 {
                    let p = y * stride + span0 * channels + c;
                    let s0 = (samples[p] & 0xff) as u32;
                    let s1 = (samples[p + channels] & 0xff) as u32;
                    let s2 = (samples[p + 2 * channels] & 0xff) as u32;
                    let h1 = s1.wrapping_sub(s0) & 0xff;
                    let h2 = s2.wrapping_sub(s1) & 0xff;
                    if local == 3 || local == 15 {
                        if h1 != h2 {
                            let stag = h1 | (h2 << 8) | ((c as u32) << 16);
                            if local == 3 {
                                let bin =
                                    (stag.wrapping_mul(0x9e37_79b1) >> 21) as usize;
                                let e = self.short_entry[bin];
                                if e.tag == stag {
                                    let src_abs = e.src as usize;
                                    if src_abs + 15 < cur_abs {
                                        let src = e.src as usize;
                                        let a = (samples[(src + 3) * channels + c]
                                            & 0xff) as u32;
                                        let b = (samples[(src + 2) * channels + c]
                                            & 0xff) as u32;
                                        let pred =
                                            l.wrapping_add(a.wrapping_sub(b) & 0xff) & 255;
                                        self.short_pred = pred as u8;
                                        self.short_pred_ok = true;
                                        if self.short_trials[c] >= 32
                                            && self.short_hits[c].count_ones() >= 30
                                            && !self.trans_pred_ok
                                        {
                                            self.preds[29].set(pred);
                                        }
                                    }
                                }
                            } else {
                                self.short_ins_ok = true;
                                self.short_ins_tag = stag;
                                self.short_abs = cur_abs as u32;
                            }
                        }
                    }
                    if local == 4 || local == 15 {
                        let s3 = (samples[p + 3 * channels] & 0xff) as u32;
                        let h3 = s3.wrapping_sub(s2) & 0xff;
                        if h1 != h2 && h1 != h3 && h2 != h3 {
                            let tag = h1
                                | (h2 << 8)
                                | (h3 << 16)
                                | ((c as u32) << 24);
                            if local == 4 {
                                let bin =
                                    (tag.wrapping_mul(0x9e37_79b1) >> 20) as usize;
                                let e = self.seg_entry[bin];
                                if e.tag == tag {
                                    let src_abs = e.src as usize;
                                    if src_abs + 15 < cur_abs {
                                        self.seg_src[c] = e.src;
                                        self.seg_active[c] = true;
                                    }
                                }
                            } else {
                                self.seg_ins_ok = true;
                                self.seg_ins_tag = tag;
                                self.seg_abs = cur_abs as u32;
                                self.trans_ins_ok = true;
                                self.trans_old_tag = self.prev_tag[sp_index];
                                self.trans_new_tag = tag;
                                self.trans_abs = cur_abs as u32;
                                self.trans_prev_idx = sp_index;
                            }
                        } else if local == 15 {
                            self.prev_tag[sp_index] = 0;
                        }
                    }
                }
                if local >= 4 && self.seg_active[c] {
                    let src = self.seg_src[c] as usize;
                    let a =
                        (samples[(src + local) * channels + c] & 0xff) as u32;
                    let b =
                        (samples[(src + local - 1) * channels + c] & 0xff) as u32;
                    let pred = l.wrapping_add(a.wrapping_sub(b) & 0xff) & 255;
                    self.seg_pred = pred as u8;
                    self.seg_pred_ok = true;
                    if self.seg_hits[c].count_ones() >= 6 {
                        self.preds[29].set(pred);
                    }
                }
            }
        }

        // v17 R03: independent raw lane reconstructions offered in slot 29.
        if self.tuning.format_version >= 17
            && self.config.lifted_rgb
            && NP >= N_PRED_EXPERTS_V14
            && c < 3
        {
            let offer = if c == 0 {
                if self.rlane_ok[0] && self.rlane_ok[1] {
                    Some(self.rlane_pred[0].wrapping_sub(self.rlane_pred[1]))
                } else {
                    None
                }
            } else if c == 1 {
                if self.rlane_ok[0] {
                    Some(self.rlane_pred[0].wrapping_sub(pc_cur as u8))
                } else {
                    None
                }
            } else if self.rlane_ok[2] {
                Some(self.rlane_pred[2].wrapping_sub(pc_cur as u8))
            } else {
                None
            };
            if let Some(pred) = offer {
                self.preds[29].set(pred as u32);
            }
        }

        // R34: reuse last pixel's validated G continuation pointer to predict
        // the low six bits of the leading lifted A channel (R-G), assuming
        // raw R increments stay multiples of 64. No current-pixel G read.
        self.r34_ok = false;
        if self.tuning.format_version >= 16
            && NP >= N_PRED_EXPERTS_V14
            && c == 0
            && self.config.lifted_rgb
        {
            let local = x & 15;
            if local == 0 {
                self.g_ptr_valid = false;
            }
            if local >= 5
                && self.g_ptr_valid
                && self.seg_hits[1].count_ones() >= 7
                && x >= 9
                && y < img.height as usize
            {
                let w = img.width as usize;
                let channels = img.channels as usize;
                let stride = w * channels;
                let samples = &img.samples;
                let base = y * stride;
                let mut prev_r = 0u32;
                let mut first_d = 0u32;
                let mut varied = false;
                let mut ok = true;
                for k in 0..9usize {
                    let xi = x - 9 + k;
                    let a = (samples[base + xi * channels] & 0xff) as u32;
                    let g = (samples[base + xi * channels + 1] & 0xff) as u32;
                    let r = a.wrapping_add(g) & 0xff;
                    if k > 0 {
                        let d = r.wrapping_sub(prev_r) & 0xff;
                        if d & 63 != 0 {
                            ok = false;
                            break;
                        }
                        if k == 1 {
                            first_d = d;
                        } else if d != first_d {
                            varied = true;
                        }
                    }
                    prev_r = r;
                }
                if ok && varied {
                    let src = self.g_ptr_src as usize;
                    let gs = (samples[(src + local) * channels + 1] & 0xff) as u32;
                    let gl =
                        (samples[(src + local - 1) * channels + 1] & 0xff) as u32;
                    let h_gref = gs.wrapping_sub(gl) & 0xff;
                    self.r34_low6 = (l.wrapping_sub(h_gref) & 0x3f) as u8;
                    self.r34_ok = true;
                }
            }
        }

        if !flat_kind && self.tuning.format_version >= 14 {
            let vpred = (2 * u as i32 - uu as i32) & 255;
            self.cert_pred = vpred as u8;
            self.cert_med = med as u8;
            if self.cert[c.min(3)].armed {
                self.preds[32].set(vpred as u32);
            } else {
                self.preds[32].reset();
            }
        }
        if self.tuning.format_version >= 17 {
            if NP >= N_PRED_EXPERTS_V14
                && !self.channel_planar
                && img.channels >= 3
                && c < 3
                && y > 0
                && x < self.r11_lock_q.len()
            {
                let q = self.r11_lock_q[x] as usize;
                if q > 0 && y > q {
                    let side = img.width as usize;
                    let chn = img.channels as usize;
                    let stride = side * chn;
                    let base = y * stride + x * chn + c;
                    let uu_v = (img.samples[base - stride] & 0xff) as u32;
                    let s1 = (img.samples[base - q * stride] & 0xff) as u32;
                    let s2 =
                        (img.samples[base - (q + 1) * stride] & 0xff) as u32;
                    let pred = uu_v.wrapping_add(s1).wrapping_sub(s2) & 0xff;
                    self.r11_cur_pred = pred as u8;
                    self.r11_cur_ok = true;
                    if self
                        .r19_res_mask
                        .get(x)
                        .copied()
                        .unwrap_or(0)
                        == 0xffff
                    {
                        self.r19_cur_armed = true;
                    }
                    let idx = x * 4 + c;
                    if self
                        .r11_hit_mask
                        .get(idx)
                        .copied()
                        .unwrap_or(0)
                        .count_ones()
                        >= 7
                    {
                        self.preds[32].set(pred);
                    }
                    if !flat_kind && y >= 3 * q + 1 {
                        let s3 = (img.samples[base - 2 * q * stride] & 0xff) as u32;
                        let s4 =
                            (img.samples[base - (2 * q + 1) * stride] & 0xff) as u32;
                        let s5 = (img.samples[base - 3 * q * stride] & 0xff) as u32;
                        let s6 =
                            (img.samples[base - (3 * q + 1) * stride] & 0xff) as u32;
                        let v1 = s1.wrapping_sub(s2) & 0xff;
                        let v2 = s3.wrapping_sub(s4) & 0xff;
                        let v3 = s5.wrapping_sub(s6) & 0xff;
                        let maj = if v1 == v2 || v1 == v3 {
                            Some(v1)
                        } else if v2 == v3 {
                            Some(v2)
                        } else {
                            None
                        };
                        if let Some(vm) = maj {
                            let mp = uu_v.wrapping_add(vm) & 0xff;
                            self.r17_cur_maj = mp as u8;
                            self.r17_cur_ok = true;
                            let mh = self
                                .r17_maj_mask
                                .get(idx)
                                .copied()
                                .unwrap_or(0)
                                .count_ones();
                            let ch = self
                                .r17_copy_mask
                                .get(idx)
                                .copied()
                                .unwrap_or(0)
                                .count_ones();
                            if mh >= ch {
                                self.preds[32].set(mp);
                            }
                        }
                    }
                    if !flat_kind && !self.r16_ring.is_empty() && self.r16_n[c.min(3)] >= 32 {
                        let lane = c.min(3);
                        let m = self.r16_mode[lane];
                        let mut good = 0u32;
                        let base_ring = lane * 32;
                        for k in 0..32usize {
                            let v = self.r16_ring[base_ring + k];
                            let d = v.wrapping_sub(m) as i8;
                            if (-7..=7).contains(&d) {
                                good += 1;
                            }
                        }
                        let vsrc = s1.wrapping_sub(s2) & 0xff;
                        let r = (vsrc & 0xf) as i32;
                        let mi = m as i8 as i32;
                        let diff = (r - mi) & 15;
                        let s4 = if diff >= 8 { diff - 16 } else { diff };
                        let lift = (mi + s4) & 0xff;
                        let lp = uu_v.wrapping_add(lift as u32) & 0xff;
                        self.r16_cur_lift = lp as u8;
                        self.r16_cur_ok = true;
                        let lh = self.r16_lift_mask[lane].count_ones();
                        let ch = self.r16_copy_mask[lane].count_ones();
                        if good >= 28
                            && self.r16_trials[lane] >= 32
                            && lh >= ch + 2
                        {
                            self.r16_offer = true;
                        }
                    }
                }
            }
        }

        // Causal references. Version 12 always runs the adaptive universal
        // lag predictors; legacy v11 streams use the stored feature modes.
        if NP > N_PRED_EXPERTS {
            if self.tuning.format_version >= 12 {
                self.ref_valid = false;
                self.ref_byte = 0;
                if x == 0 && c == 0 {
                    if self.tuning.format_version >= 16 {
                        self.nom_active = false;
                        self.nom_miss = 0;
                    }
                    if self.tuning.format_version >= 13 {
                        self.fold_row_scores(y);
                    }
                    self.update_best(img, img.width as usize, y);
                    if self.tuning.format_version >= 16 {
                        self.promote_strong_lag(img.channels as usize);
                    }
                    for d in self.dc.iter_mut() {
                        d.reset();
                    }
                    if self.tuning.format_version >= 13 {
                        self.dc25_latest = [0; 4];
                    }
                }
                self.preds[17].reset();
                self.preds[18].reset();
                self.preds[19].reset();
                self.preds[20].reset();
                self.preds[21].reset();
                self.preds[22].reset();
                self.preds[23].reset();
                self.preds[24].reset();
                self.ref25_valid = false;
                if self.tuning.format_version >= 13 {
                    self.preds[25].reset();
                }
                if self.tuning.format_version >= 14 {
                    self.preds[30].reset();
                    self.v30_cur_ok = false;
                    self.v30_cur = 0;
                    self.preds[31].reset();
                    self.v31_cur_ok = false;
                    self.v31_cur = 0;
                }
                let q = self.row_best[c][0].lag as usize;
                if q > 0 && y >= q {
                    let r = f.get(xi, yi - q as isize, c) & 0xff;
                    self.ref_byte = r as u8;
                    self.ref_valid = true;
                    if x >= 1 {
                        let latest = self.dc[c].latest as u32;
                        self.preds[17].set((r + latest) & 0xff);
                        let mode = self.dc[c].mode as u32;
                        self.preds[19].set((r + mode) & 0xff);
                        if self.tuning.format_version >= 13 {
                            for (k, slot) in [20usize, 21, 22].into_iter().enumerate() {
                                let qk = self.row_best[c][k + 1].lag as usize;
                                if qk > 0 && y >= qk {
                                    let rk = f.get(xi, yi - qk as isize, c) & 0xff;
                                    let rkl = f.get(xi - 1, yi - qk as isize, c) & 0xff;
                                    let dk = l.wrapping_sub(rkl) & 0xff;
                                    self.preds[slot].set((rk + dk) & 0xff);
                                }
                            }
                        }
                    }
                }
                let p = self.col_best[c][0].lag as usize;
                if p > 0 && x >= p && y >= 1 {
                    let r = f.get(xi - p as isize, yi, c) & 0xff;
                    let up = f.get(xi, yi - 1, c) & 0xff;
                    let ru = f.get(xi - p as isize, yi - 1, c) & 0xff;
                    let pred = r.wrapping_add(up).wrapping_sub(ru) & 0xff;
                    self.preds[18].set(pred);
                    if self.tuning.format_version >= 13 {
                        for (k, slot) in [23usize, 24].into_iter().enumerate() {
                            let pk = self.col_best[c][k + 1].lag as usize;
                            if pk > 0 && x >= pk && y >= 1 {
                                let r = f.get(xi - pk as isize, yi, c) & 0xff;
                                let ru = f.get(xi - pk as isize, yi - 1, c) & 0xff;
                                let pred = r.wrapping_add(up).wrapping_sub(ru) & 0xff;
                                self.preds[slot].set(pred);
                            }
                        }
                    }
                }
                if self.tuning.format_version >= 13 {
                    let q25 = self.shift_q[c] as usize;
                    if q25 > 0 && y >= q25 {
                        let w = img.width as usize;
                        let mut xm = x + self.shift_off[c];
                        if xm >= w {
                            xm -= w;
                        }
                        let r = f.get(xm as isize, yi - q25 as isize, c) & 0xff;
                        self.ref25_byte = r as u8;
                        self.ref25_valid = true;
                        if x >= 1 {
                            let latest = self.dc25_latest[c] as u32;
                            self.preds[25].set((r + latest) & 0xff);
                        }
                    }
                }
                if self.tuning.format_version >= 14 {
                    let q30 = self.v30_q[c] as usize;
                    if q30 > 0 && y >= q30 {
                        let w = img.width as usize;
                        let mut xm = x + self.v30_off[c];
                        if xm >= w {
                            xm -= w;
                        }
                        let r = f.get(xm as isize, yi - q30 as isize, c) & 0xff;
                        let ru = f.get(xm as isize, yi - q30 as isize - 1, c) & 0xff;
                        let pred = u.wrapping_add(r).wrapping_sub(ru) & 0xff;
                        self.v30_cur = pred as u8;
                        self.v30_cur_ok = true;
                        if self.v30_cert[c].armed {
                            self.preds[30].set(pred);
                        }
                    }
                    let q31 = self.v31_q[c] as usize;
                    if q31 > 0 && y >= q31 {
                        let w = img.width as usize;
                        let mut xm = x + self.v31_off[c];
                        if xm >= w {
                            xm -= w;
                        }
                        let r = f.get(xm as isize, yi - q31 as isize, c) & 0xff;
                        let ru = f.get(xm as isize, yi - q31 as isize - 1, c) & 0xff;
                        let pred = u.wrapping_add(r).wrapping_sub(ru) & 0xff;
                        self.v31_cur = pred as u8;
                        self.v31_cur_ok = true;
                        if self.v31_cert[c].armed {
                            self.preds[31].set(pred);
                        }
                    }
                }
                if self.tuning.format_version >= 17 && self.r16_offer {
                    self.preds[30].set(self.r16_cur_lift as u32);
                }
            } else {
                self.ref_valid = false;
                if x == 0 {
                    for d in self.dc.iter_mut() {
                        d.reset();
                    }
                }
                if self.config.ref_mode != 0 {
                    let q = self.config.period_y as isize;
                    let row_ref = self.config.ref_mode & 1 != 0 && q > 0 && yi >= q;
                    let col_ref = self.config.ref_mode & 2 != 0
                        && self.config.period_x > 0
                        && x >= self.config.period_x as usize;
                    if row_ref && (self.config.ref_mode & 2 == 0 || !col_ref) {
                        let shift = q * self.config.shift_y as isize;
                        if shift != 0 {
                            let xr = (xi - shift).rem_euclid(img.width as isize);
                            let r = f.get(xr, yi - q, c);
                            self.set_reference(22, r, c);
                        } else {
                            let r = f.get(xi, yi - q, c);
                            self.set_reference(17, r, c);
                        }
                    } else if col_ref && self.config.ref_mode & 1 == 0 {
                        let r = f.get(xi - self.config.period_x as isize, yi, c);
                        self.set_reference(18, r, c);
                    } else {
                        self.preds[17].reset();
                        self.preds[18].reset();
                        self.preds[19].reset();
                        self.preds[22].reset();
                    }
                } else {
                    self.preds[17].reset();
                    self.preds[18].reset();
                    self.preds[19].reset();
                    self.preds[22].reset();
                }
            }
        }

        if self.tuning.format_version >= 16 && self.dir_valid && x >= 4 {
            let ci = c.min(3);
            let q = self.dir_q as usize;
            if self.dir_enabled[ci] && q > 0 && y >= q {
                let r = f.get(xi, yi - q as isize, c) & 0xff;
                let rl = f.get(xi - 1, yi - q as isize, c) & 0xff;
                let pred = l.wrapping_add(r).wrapping_sub(rl) & 0xff;
                self.preds[22].set(pred);
                self.dir_cur = pred as u8;
                self.dir_cur_ok = true;
            }
        }
        if self.tuning.format_version >= 17 && self.dir2_active && x >= 13 {
            let q = self.dir2_q as usize;
            if q > 0 && y >= q {
                let r = f.get(xi, yi - q as isize, c) & 0xff;
                let rl = f.get(xi - 1, yi - q as isize, c) & 0xff;
                let pred = l.wrapping_add(r).wrapping_sub(rl) & 0xff;
                self.preds[22].set(pred);
                self.dir2_cur = pred as u8;
                self.dir2_cur_ok = true;
                self.r05_cur_src = r as u8;
            }
        }
        if self.tuning.format_version >= 17 && self.dir2_active && x >= 13 {
            let ci = c.min(3);
            let q = self.dir2_q as usize;
            if q > 0
                && y >= q
                && self.r05_stable_seen[ci] >= 16
                && self.r05_until[ci] > x as u32
            {
                let r = f.get(xi, yi - q as isize, c) & 0xff;
                let pred = r.wrapping_add(self.r05_stable[ci] as u32) & 0xff;
                self.preds[19].set(pred);
            }
        }

        if NM > N_MODELS_V10 {
            // v11 contexts: 20 phase, 21 reference confidence, 22 wrapped
            // delta, 23 mismatch/run; 24/25 stay zero until their feature is
            // armed so they act as neutral priors.
            self.hashes[20] = mix2(salt, phase);
            let delta = self.dc[self.ch].latest as u32;
            self.hashes[21] = if self.ref_valid {
                mix2(mix2(salt, self.ref_byte as u32), delta)
            } else {
                0
            };
            self.hashes[22] = mix2(mix2(salt, delta), (ql << 4) | qu);
            self.hashes[23] = mix2(salt, (delta != 0) as u32 | ((self.ref_valid as u32) << 1));
            self.hashes[24] = if self.tuning.format_version >= 14 {
                mix2(
                    salt,
                    mix2(
                        q8(l.wrapping_sub(ul) & 255),
                        mix2(
                            q8(u.wrapping_sub(uu) & 255),
                            q8(ul.wrapping_sub(uul) & 255),
                        ),
                    ),
                )
            } else {
                0
            };
            self.hashes[25] = 0;
        }

        if self.tuning.format_version >= 15 {
            // R01: vertical raw reconstruction in slot 26. At c=1 the stored
            // byte is G and the previous channel is A=R-G, so raw R_U minus
            // A_now predicts G; at c=2 stored is B-G and pc_cur is G, so raw
            // B_U minus G_now predicts B-G. Both channels certify against MED
            // independently.
            if !flat_kind {
            self.preds[26].reset();
            self.src_cur_ok = false;
            if !self.channel_planar && img.channels >= 3 && y > 0 && (c == 1 || c == 2) {
                let s = if c == 1 {
                    self.src_cache.u & 0xff
                } else {
                    (self.src_cache.u >> 16) & 0xff
                };
                let pred = s.wrapping_sub(pc_cur) & 0xff;
                self.src_cur = pred as u8;
                self.src_cur_ok = true;
                if self.src_cert[c].armed {
                    self.preds[26].set_pooled(pred, c as u32);
                }
            }
            // R13: raw R reconstruction across banks using R11's certified
            // partner distance for channel 0. Read only completed pixels.
            self.r13_cur_ok = false;
            if self.tuning.format_version >= 16
                && !self.channel_planar
                && img.channels >= 3
                && y > 0
                && c == 1
                && x >= 1
            {
                let idx0 = x * 4;
                if let Some(st) = self.col_partner.get(idx0) {
                    let p = st.dist as usize;
                    if st.support >= 5 && p > 0 && p <= x {
                        let xp = x - p;
                        let channels = img.channels as usize;
                        let stride = img.width as usize * channels;
                        let ptr = img.samples.as_ptr();
                        let row = y * stride;
                        let rup = (y - 1) * stride;
                        let a_now =
                            unsafe { (*ptr.add(row + x * channels + 0) & 0xff) as u32 };
                        let raw_at = |col: usize, rowoff: usize| -> u32 {
                            let idx = rowoff + col * channels;
                            unsafe {
                                (((*ptr.add(idx) & 0xff) + (*ptr.add(idx + 1) & 0xff))
                                    & 0xff) as u32
                            }
                        };
                        let r_up_x = raw_at(x, rup);
                        let r_cur_xp = raw_at(xp, row);
                        let r_up_xp = raw_at(xp, rup);
                        let pred = r_up_x
                            .wrapping_add(r_cur_xp)
                            .wrapping_sub(r_up_xp)
                            .wrapping_sub(a_now)
                            & 0xff;
                        self.r13_cur = pred as u8;
                        self.r13_cur_ok = true;
                        if self.r13_cert[1].armed {
                            let new_hits = self.r13_cert[1].cand.count_ones();
                            let old_hits = self.src_cert[1].cand.count_ones();
                            if !self.preds[26].valid || new_hits > old_hits {
                                self.preds[26].set_pooled(pred, 1);
                            }
                        }
                    }
                }
            }
            // R14: raw B reconstruction across banks using R11's certified
            // partner distance for channel 2. Never reads current raw B.
            self.r14_cur_ok = false;
            if self.tuning.format_version >= 16
                && !self.channel_planar
                && img.channels >= 3
                && y > 0
                && c == 2
                && x >= 1
            {
                let idx2 = x * 4 + 2;
                if let Some(st) = self.col_partner.get(idx2) {
                    let p = st.dist as usize;
                    if st.support >= 5 && p > 0 && p <= x {
                        let xp = x - p;
                        let channels = img.channels as usize;
                        let stride = img.width as usize * channels;
                        let ptr = img.samples.as_ptr();
                        let row = y * stride;
                        let rup = (y - 1) * stride;
                        let raw_b = |col: usize, rowoff: usize| -> u32 {
                            let idx = rowoff + col * channels;
                            unsafe {
                                (((*ptr.add(idx + 2) & 0xff)
                                    + (*ptr.add(idx + 1) & 0xff))
                                    & 0xff) as u32
                            }
                        };
                        let b_up_x = raw_b(x, rup);
                        let b_cur_xp = raw_b(xp, row);
                        let b_up_xp = raw_b(xp, rup);
                        let pred = b_up_x
                            .wrapping_add(b_cur_xp)
                            .wrapping_sub(b_up_xp)
                            .wrapping_sub(pc_cur)
                            & 0xff;
                        self.r14_cur = pred as u8;
                        self.r14_cur_ok = true;
                        if self.r14_cert[2].armed {
                            let new_hits = self.r14_cert[2].cand.count_ones();
                            let old_hits = self.r14_old_cert[2].cand.count_ones();
                            if !self.preds[26].valid || new_hits > old_hits {
                                self.preds[26].set_pooled(pred, 2);
                            }
                        }
                    }
                }
            }
            }
            // R18: raw R/B vertical cancellation into slot 26 for lifted
            // colour. The raw channels stay smooth across G-only marks while
            // subtracting the already decoded current A or G recovers the
            // stored byte. Requires 15/16 raw hits and at least three wins
            // over the stored V copy.
            if self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && !self.channel_planar
                && img.channels >= 3
                && (c == 1 || c == 2)
                && x < self.r11_lock_q.len()
            {
                let q = self.r11_lock_q[x] as usize;
                if q > 0 && y > q {
                    let side = img.width as usize;
                    let chn = img.channels as usize;
                    let stored = |row: usize, lane: usize| -> u32 {
                        (img.samples[(row * side + x) * chn + lane] & 0xff) as u32
                    };
                    let raw_at = |row: usize| -> u32 {
                        let g = stored(row, 1);
                        if c == 1 {
                            stored(row, 0).wrapping_add(g) & 0xff
                        } else {
                            stored(row, 2).wrapping_add(g) & 0xff
                        }
                    };
                    let raw_u = raw_at(y - 1);
                    let raw_q = raw_at(y - q);
                    let raw_q1 = raw_at(y - q - 1);
                    let raw_pred =
                        raw_u.wrapping_add(raw_q).wrapping_sub(raw_q1) & 0xff;
                    let pred = raw_pred.wrapping_sub(pc_cur) & 0xff;
                    self.r18_cur_ok = true;
                    self.r18_cur_raw = raw_pred as u8;
                    self.r18_cur_pc = pc_cur as u8;
                    self.r18_cur_stored = pred as u8;
                    if !flat_kind {
                        let lane = if c == 1 { 0usize } else { 1usize };
                        let idx = x * 2 + lane;
                        let raw_hits = self
                            .r18_raw_mask
                            .get(idx)
                            .copied()
                            .unwrap_or(0)
                            .count_ones();
                        let wins = self
                            .r18_win_mask
                            .get(idx)
                            .copied()
                            .unwrap_or(0)
                            .count_ones();
                        if raw_hits >= 15 && wins >= 3 && !self.preds[26].valid {
                            self.preds[26].set_pooled(pred, c as u32);
                        }
                    }
                }
            }
            // R02: horizontal raw slopes in slot 27. Two equal raw
            // horizontal slopes from x>=3 extrapolate the raw source, then
            // subtract the lifted previous channel once to get the stored
            // byte.
            if !flat_kind {
            self.preds[27].reset();
            self.slope_cur_ok = false;
            self.smooth_cur_ok = false;
            if x == 0 && c == 0 {
                self.src_slope = [0; 4];
            }
            if !self.channel_planar
                && img.channels >= 3
                && x >= 2
                && (c == 1 || c == 2)
            {
                let shift = if c == 1 { 0 } else { 16 };
                let s_l = (self.src_cache.l >> shift) & 0xff;
                let s_ll = if x - 2 < self.raw_cur.len() {
                    (self.raw_cur[x - 2] >> shift) & 0xff
                } else {
                    0
                };
                let slope = s_l.wrapping_sub(s_ll) & 0xff;
                let prev = self.src_slope[c];
                let pred = (s_l + slope).wrapping_sub(pc_cur) & 0xff;
                if x >= 3 && slope == prev as u32 {
                    self.slope_cur = pred as u8;
                    self.slope_cur_ok = true;
                }
                self.src_slope[c] = slope as u8;
                if self.tuning.format_version >= 16 && x >= 4 {
                    let s1 = if x - 3 < self.raw_cur.len() {
                        (self.raw_cur[x - 3] >> shift) & 0xff
                    } else {
                        0
                    };
                    let s2 = if x - 4 < self.raw_cur.len() {
                        (self.raw_cur[x - 4] >> shift) & 0xff
                    } else {
                        0
                    };
                    let d1 = (s_l.wrapping_sub(s_ll) & 0xff) as u8 as i8 as i32;
                    let d2 = (s_ll.wrapping_sub(s1) & 0xff) as u8 as i8 as i32;
                    let d3 = (s1.wrapping_sub(s2) & 0xff) as u8 as i8 as i32;
                    let med_slope =
                        d1 + d2 + d3 - d1.min(d2).min(d3) - d1.max(d2).max(d3);
                    let pred_smooth =
                        ((s_l as i32 + med_slope) & 255).wrapping_sub(pc_cur as i32) & 255;
                    self.smooth_cur = pred_smooth as u8;
                    self.smooth_cur_ok = true;
                }
                if self.tuning.format_version >= 16 {
                    if self.smooth_cur_ok && self.smooth_cert[c].armed {
                        if self.slope_cur_ok {
                            self.preds[27].set(pred);
                        } else {
                            self.preds[27].set(self.smooth_cur as u32);
                        }
                    } else if self.slope_cur_ok && self.slope_cert[c].armed {
                        self.preds[27].set(pred);
                    }
                } else if self.slope_cur_ok && self.slope_cert[c].armed {
                    self.preds[27].set(pred);
                }
            }
            }
            // R21 (v17): raw horizontal gradients repeat from the row above.
            // T = S_L + S_U - S_UL for raw R/B through SourceCache, issued as
            // T - pc_cur in slot 27 only after a strong independent per-lane
            // 16-trial record.
            if self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && !self.channel_planar
                && img.channels >= 3
                && x >= 1
                && y >= 1
                && (c == 1 || c == 2)
            {
                let lane = c - 1;
                let shift = if c == 1 { 0 } else { 16 };
                let s_l = (self.src_cache.l >> shift) & 0xff;
                let s_u = (self.src_cache.u >> shift) & 0xff;
                let s_ul = (self.src_cache.ul >> shift) & 0xff;
                let t = s_l.wrapping_add(s_u).wrapping_sub(s_ul) & 0xff;
                let pred = t.wrapping_sub(pc_cur) & 0xff;
                self.raw_h_raw[lane] = t as u8;
                self.raw_h_pc[lane] = pc_cur as u8;
                self.raw_h_lane = lane as u8;
                let hits = self.raw_h_mask[lane].count_ones();
                let med_hits = self.raw_h_med[lane].count_ones();
                if hits >= 15 && hits >= med_hits + 5 {
                    let old_hits = if self.preds[27].valid {
                        if self.smooth_cur_ok && self.smooth_cert[c].armed {
                            self.smooth_cert[c].cand.count_ones()
                        } else if self.slope_cur_ok && self.slope_cert[c].armed {
                            self.slope_cert[c].cand.count_ones()
                        } else {
                            0
                        }
                    } else {
                        0
                    };
                    if !self.preds[27].valid || hits > old_hits {
                        self.preds[27].set(pred);
                    }
                }
                // R27 (v17): transfer a confirmed nonzero raw horizontal step
                // residue mod 4 for this lane and column parity.
                let parity = x & 1;
                let res = self.lowstep_res[lane][parity];
                if self.lowstep_run[lane][parity] >= 16 && res != 0 {
                    self.r27_pred = s_l
                        .wrapping_add(res as u32)
                        .wrapping_sub(pc_cur) as u8
                        & 3;
                    self.r27_ok = true;
                }
            }
            // R28 (v17): vertical raw slope modes offered to slot 26.
            if self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && !self.channel_planar
                && img.channels >= 3
                && y >= 1
                && (c == 1 || c == 2)
            {
                let lane = c - 1;
                let shift = if c == 1 { 0 } else { 16 };
                let width = img.width as usize;
                let col_idx = lane * width + x;
                self.r28_lane = lane as u8;
                self.r28_pc = pc_cur as u8;
                self.r28_col = col_idx;
                self.r28_valid = true;
                if let Some(col) = self.r28_cols.get(col_idx) {
                    if col.samples >= 64 {
                        let leaders = col.leaders;
                        let counts = col.counts;
                        let cover = col.cover;
                        let s_u = (self.src_cache.u >> shift) & 0xff;
                        let pred = s_u
                            .wrapping_add(leaders[0] as u32)
                            .wrapping_sub(pc_cur)
                            & 0xff;
                        self.r28_pred = pred as u8;
                        self.r28_pred_ok = true;
                        let hits = self.r28_mask[lane].count_ones();
                        let med_hits = self.r28_med[lane].count_ones();
                        if cover >= 62
                            && self.r28_trials[lane] >= 32
                            && hits >= 12
                            && med_hits <= 4
                            && !self.preds[26].valid
                        {
                            self.preds[26].set_pooled(pred, c as u32);
                        }
                        if cover >= 63
                            && self.r28_trials[lane] >= 32
                            && med_hits <= 6
                        {
                            self.r29_base =
                                s_u.wrapping_sub(pc_cur) as u8;
                            self.r29_leaders = leaders;
                            self.r29_counts = counts;
                            self.r29_ok = true;
                        }
                    }
                }
            }
            // R30 (v17): binary raw horizontal steps (0/1) leave two equally
            // likely candidates S_L and S_L+1 translated by pc_cur.
            if self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && !self.channel_planar
                && img.channels >= 3
                && x >= 1
                && (c == 1 || c == 2)
            {
                let lane = c - 1;
                let shift = if c == 1 { 0 } else { 16 };
                self.r30_lane = lane as u8;
                self.r30_pc = pc_cur as u8;
                self.r30_valid = true;
                if self.r30_run[lane] >= 12 {
                    if !self.r30_armed[lane]
                        && self.r30_trials[lane] >= 16
                        && self.r30_med[lane].count_ones() <= 6
                    {
                        self.r30_armed[lane] = true;
                    }
                    if self.r30_armed[lane] {
                        let s_l = (self.src_cache.l >> shift) & 0xff;
                        let base = s_l.wrapping_sub(pc_cur);
                        self.r30_b0 = base as u8;
                        self.r30_b1 = base.wrapping_add(1) as u8;
                        self.r30_ok = true;
                    }
                }
            }
            // R26 (v17): infer the low two bits of leading A from the raw R
            // horizontal gradient and a confirmed raw-G step residue mod 4.
            if self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && !self.channel_planar
                && c == 0
                && x >= 1
                && y >= 1
                && self.g_res_run >= 128
                && self.g_last_step != 0
            {
                let r_l = self.src_cache.l & 0xff;
                let r_u = self.src_cache.u & 0xff;
                let r_ul = self.src_cache.ul & 0xff;
                let t_r = r_l.wrapping_add(r_u).wrapping_sub(r_ul) & 0xff;
                let g_l = (self.src_cache.l >> 8) & 0xff;
                self.r26_pred =
                    t_r.wrapping_sub(g_l).wrapping_sub(self.g_res_step as u32) as u8 & 3;
                self.r26_ok = true;
            }
            // R24 (v17): two-row raw gradient T=S_L+S(x,y-2)-S(x-1,y-2)
            // offered to slot 26 after a 24-trial lane record.
            if !flat_kind
                && self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && !self.channel_planar
                && img.channels >= 3
                && y >= 2
                && x >= 1
                && (c == 1 || c == 2)
            {
                let lane = c - 1;
                let shift = if c == 1 { 0 } else { 16 };
                let s_l = (self.src_cache.l >> shift) & 0xff;
                let r2 = f.raw_pixel_at(xi, yi - 2, interior);
                let r2l = f.raw_pixel_at(xi - 1, yi - 2, interior);
                let s2 = if c == 1 { r2[0] } else { r2[2] };
                let s2l = if c == 1 { r2l[0] } else { r2l[2] };
                let t = s_l.wrapping_add(s2).wrapping_sub(s2l) & 0xff;
                let pred = t.wrapping_sub(pc_cur) & 0xff;
                self.raw_2r_pred = pred as u8;
                self.raw_2r_lane = lane as u8;
                let hits = self.raw_2r_mask[lane].count_ones();
                let med_hits = self.raw_2r_med[lane].count_ones();
                let eligible = self.raw_2r_trials[lane] >= 24
                    && ((hits >= 18 && hits >= med_hits + 8 && (self.raw_2r_mask[lane] & 1) != 0)
                        || (hits >= 15
                            && self.raw_2r_near[lane].count_ones() == 24
                            && med_hits <= 4));
                if eligible && !self.preds[26].valid {
                    self.preds[26].set(pred);
                }
            }
        }

        // Kind-7 flat profile: replace the default predictor set with a
        // flat-content expert set. The default model keeps its original
        // 34-predictor meanings because this branch is gated on kind == 7.
        if crate::codec::is_flat_kind(self.config.kind) {
            let c8 = |v: i32| v.clamp(0, 255) as u32;
            let l32 = l as i32;
            let u32 = u as i32;
            let ul32 = ul as i32;
            let ur32 = ur as i32;
            let ll32 = ll as i32;
            let uu32 = uu as i32;
            let lll32 = lll as i32;
            let llll32 = llll as i32;
            let uuu32 = uuu as i32;
            let chroma = c == 0 || c == 2;
            let en = |slot: u32| -> bool { (self.pred_mask >> slot) & 1 != 0 };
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
            let ph = c8(3 * l32 - 3 * ll32 + lll32);
            let pv = c8(3 * u32 - 3 * uu32 + uuu32);
            let qh = c8(4 * l32 - 6 * ll32 + 4 * lll32 - llll32);
            let plane = c8(l32 + u32 - ul32);
            let avg = (l + u) >> 1;
            if en(0) {
                self.preds[0].set(if l == u && u == ul { l } else { med });
            }
            // F01: circular LOCO-I on D/E; G uses G22 adaptive MED bias or
            // plateau-up; alpha retains plateau-up.
            if en(1) {
                let old_p1 = if l == u && u == uu { u } else { med };
                let p1 = if chroma {
                    out(flat_m(l32, unwrap(u), unwrap(ul)))
                } else if c == 1 && x > 0 && y > 0 && x + 1 < img.width as usize {
                    let sgn = |v: i32| -> usize {
                        if v > 0 {
                            2
                        } else if v < 0 {
                            0
                        } else {
                            1
                        }
                    };
                    let key = sgn(l32 - ul32)
                        + 3 * (sgn(u32 - ul32)
                            + 3 * (sgn(ur32 - u32) + 3 * sgn(l32 - ll32)));
                    let s = self.flat_g22[key];
                    let m = med as i32;
                    self.flat_g22_active = true;
                    self.flat_g22_key = key as u8;
                    self.flat_g22_m = m;
                    out(m + flat_r(s, 32).clamp(-3, 3))
                } else {
                    old_p1
                };
                self.preds[1].set(p1);
            }
            // F03: plateau escape by one level on exits; old plateau-diag otherwise.
            let exit = x > 0 && y > 0 && l == u && u == ul;
            if en(2) {
                let p2 = if c < 3 && exit {
                    let lu = unwrap(l);
                    let llu = unwrap(ll);
                    let uu_w = unwrap(u);
                    let uuu_w = unwrap(uu);
                    let uru = unwrap(ur);
                    let t = (lu - llu) + (uu_w - uuu_w) + (uru - uu_w);
                    let delta = if t > 0 {
                        1
                    } else if t < 0 {
                        -1
                    } else if c == 1 && lu >= 224 {
                        -1
                    } else {
                        1
                    };
                    let mut pred = lu + delta;
                    if out(pred) == l {
                        pred = lu - if lu >= 128 { 1 } else { -1 };
                    }
                    out(pred)
                } else if ul == u && u == ur {
                    u
                } else {
                    med
                };
                self.preds[2].set(p2);
            }
            if en(3) {
                let old3 = if l == ll { l } else { med };
                let p3 = if c < 3 && x >= 8 {
                    let mut a = [0i32; 8];
                    for i in 0..8 {
                        let raw = f.get(xi - 8 + i as isize, yi, c);
                        a[i] = unwrap(raw);
                    }
                    let dir = if a[7] > a[0] {
                        1
                    } else if a[7] < a[0] {
                        -1
                    } else {
                        0
                    };
                    let mut valid = dir != 0;
                    if valid {
                        for i in 1..8 {
                            let d = (a[i] - a[i - 1]) * dir;
                            if d != 0 && d != 1 {
                                valid = false;
                                break;
                            }
                        }
                    }
                    let mut chosen: Option<u32> = None;
                    if valid {
                        let a0 = a[0];
                        for q in 2..=8i32 {
                            let mut keys = [0i32; 256];
                            let mut counts = [0i32; 256];
                            let mut n = 0usize;
                            let mut total = 0i32;
                            for p in 1..q {
                                let mut lo = 0i32;
                                let mut hi = q - 1;
                                for i in 0..8i32 {
                                    let d = dir * (a[i as usize] - a0);
                                    let lb = q * d - i * p;
                                    let hb = q * (d + 1) - 1 - i * p;
                                    lo = lo.max(lb);
                                    hi = hi.min(hb);
                                    if lo > hi {
                                        break;
                                    }
                                }
                                if lo <= hi {
                                    for ph in lo..=hi {
                                        let pred = a0 + dir * ((8 * p + ph) / q);
                                        if let Some(pos) = keys[..n].iter().position(|&v| v == pred) {
                                            counts[pos] += 1;
                                        } else if n < 256 {
                                            keys[n] = pred;
                                            counts[n] = 1;
                                            n += 1;
                                        }
                                        total += 1;
                                    }
                                }
                            }
                            if total > 0 {
                                let mut best = 0usize;
                                for j in 1..n {
                                    if counts[j] > counts[best] {
                                        best = j;
                                    }
                                }
                                if counts[best] * 2 > total {
                                    chosen = Some(out(keys[best]));
                                }
                                break;
                            }
                        }
                    }
                    chosen.unwrap_or(old3)
                } else {
                    old3
                };
                self.preds[3].set(p3);
            }
            if en(4) {
                self.preds[4].set(if u == uu { u } else { med });
            }
            if en(5) {
                self.preds[5].set(l);
            }
            if en(6) {
                self.preds[6].set(u);
            }
            if en(7) {
                self.preds[7].set(avg);
            }
            if en(8) {
                self.preds[8].set(plane);
            }
            if en(9) {
                self.preds[9].set(gap);
            }
            if en(10) {
                self.preds[10].set(c8(2 * l32 - ll32));
            }
            if en(11) {
                self.preds[11].set(c8(2 * u32 - uu32));
            }
            if en(12) {
                self.preds[12].set(ph);
            }
            if en(13) {
                self.preds[13].set(pv);
            }
            if en(14) {
                let old14 = qh;
                // F10: quantized long-baseline horizontal slope.
                let p14 = if c < 3 && x >= 3 && y >= 1 {
                    let lu = unwrap(l);
                    let llu = unwrap(ll);
                    let lllu = unwrap(lll);
                    let llllu = unwrap(llll);
                    let s = flat_r(lu - llllu, 3);
                    let err = ((lu - llu - s).abs())
                        .max((llu - lllu - s).abs())
                        .max((lllu - llllu - s).abs());
                    if err <= 1 {
                        out(lu + s)
                    } else {
                        out(flat_m(lu, unwrap(u), unwrap(ul)))
                    }
                } else {
                    old14
                };
                self.preds[14].set(p14);
            }
            if en(15) {
                let pp = l32 + u32 - ul32;
                let pa = (pp - l32).abs();
                let pb = (pp - u32).abs();
                let pc = (pp - ul32).abs();
                let paeth = if pa <= pb && pa <= pc {
                    l
                } else if pb <= pc {
                    u
                } else {
                    ul
                };
                self.preds[15].set(paeth);
            }
            // F11: four-direction edge copy; old edge-directed fallback.
            let p16 = if en(16) {
                let dh = (l32 - ll32).abs() + (u32 - ul32).abs() + (ur32 - u32).abs();
                let dv =
                    (l32 - ul32).abs() + (u32 - uu32).abs() + (ur32 - nne as i32).abs();
                let old_edge = if dv - dh > 12 {
                    l
                } else if dh - dv > 12 {
                    u
                } else {
                    c8((l32 + u32) / 2 + (ur32 - ul32) / 4)
                };
                let p16 = if c < 3 && x >= 2 && y >= 2 {
                    let lu = unwrap(l);
                    let uu_w = unwrap(u);
                    let ul_w = unwrap(ul);
                    let ur_w = unwrap(ur);
                    let ll_w = unwrap(ll);
                    let uuu_w2 = unwrap(uu);
                    let lul_w = unwrap(lul);
                    let uul_w = unwrap(uul);
                    let nne_w = unwrap(nne);
                    let uur_w = unwrap(uur);
                    let nw2_w = unwrap(f.get(xi - 2, yi - 2, c));
                    let cl = 3 * ((lu - ll_w).abs() + (uu_w - ul_w).abs());
                    let cu = 3 * ((uu_w - uuu_w2).abs() + (lu - ul_w).abs());
                    let cul = 2
                        * ((ul_w - nw2_w).abs() + (uu_w - uul_w).abs() + (lu - lul_w).abs());
                    let cur =
                        2 * ((ur_w - uur_w).abs() + (uu_w - nne_w).abs() + (lu - uu_w).abs());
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
                } else {
                    old_edge
                };
                self.preds[16].set(p16);
                p16
            } else {
                med
            };
            if en(17) {
                self.preds[17].set(c8((ph as i32 + pv as i32) / 2));
            }
            let hcurv = (l32 - ll32) - (ul32 - lul as i32);
            let vcurv = (u32 - uu32) - (ul32 - uul as i32);
            let p18 = if en(18) {
                let mixed = l32 - ul32 - ll32 + lul as i32;
                let old18 = c8(plane as i32 + (mixed + hcurv - vcurv) / 4);
                // F02: circular plane on D/E.
                let p18 = if c < 3 && chroma {
                    out(l32 + u32 - ul32)
                } else {
                    old18
                };
                self.preds[18].set(p18);
                p18
            } else {
                med
            };
            if en(19) {
                let uuuu = f.get(xi, yi - 4, c) as i32;
                self.preds[19].set(c8(4 * u32 - 6 * uu32 + 4 * uuu32 - uuuu));
            }
            if en(20) {
                self.preds[20].set(c8(l32 + (u32 - ul32) / 2));
            }
            if en(21) {
                let cc_horiz = if !self.channel_planar && c > 0 {
                    l.wrapping_add(pc_cur).wrapping_sub(pc_left) & 255
                } else {
                    c8(l32 + (l32 - ll32) / 2)
                };
                let old21 = cc_horiz;
                // F20: red residual transferred into blue on lane 2.
                let p21 = if c == 2 && x > 0 && y > 0 {
                    let g0 = pc_cur as i32;
                    let d0 = pc2_cur as i32;
                    let g_l = f.get(xi - 1, yi, 1) as i32;
                    let g_u = f.get(xi, yi - 1, 1) as i32;
                    let g_ul = f.get(xi - 1, yi - 1, 1) as i32;
                    let rl = flat_b(f.get(xi - 1, yi, 0) as i32 + g_l);
                    let ru = flat_b(f.get(xi, yi - 1, 0) as i32 + g_u);
                    let rul = flat_b(f.get(xi - 1, yi - 1, 0) as i32 + g_ul);
                    let bl = flat_b(l32 + g_l);
                    let bu = flat_b(u32 + g_u);
                    let bul = flat_b(ul32 + g_ul);
                    let er = flat_b(d0 + g0) - flat_m(rl, ru, rul);
                    let blue = flat_c(flat_m(bl, bu, bul) + er.clamp(-16, 16));
                    flat_b(blue - g0) as u32
                } else {
                    old21
                };
                self.preds[21].set(p21);
            }
            if en(22) {
                self.preds[22].set(c8(l32 + 3 * (u32 - ul32) / 4));
            }
            if en(23) {
                let old23 = c8(u32 + 3 * (l32 - ul32) / 4);
                // F22: green-guided chroma edge copy on lane 2.
                let p23 = if c == 2 && x > 0 && y > 0 && x + 1 < img.width as usize {
                    let g_l = f.get(xi - 1, yi, 1) as i32;
                    let g_u = f.get(xi, yi - 1, 1) as i32;
                    let g_ur = f.get(xi + 1, yi - 1, 1) as i32;
                    let g_ul = f.get(xi - 1, yi - 1, 1) as i32;
                    let d0 = pc2_cur as i32;
                    let eps = [l, u, f.get(xi + 1, yi - 1, 2), ul];
                    let gs = [g_l, g_u, g_ur, g_ul];
                    let ds = [
                        f.get(xi - 1, yi, 0) as i32,
                        f.get(xi, yi - 1, 0) as i32,
                        f.get(xi + 1, yi - 1, 0) as i32,
                        f.get(xi - 1, yi - 1, 0) as i32,
                    ];
                    let g0 = pc_cur as i32;
                    let mut best = eps[0];
                    let mut best_cost =
                        2 * (g0 - gs[0]).abs() + flat_s(d0 - ds[0]).abs();
                    for k in 1..4 {
                        let cost = 2 * (g0 - gs[k]).abs() + flat_s(d0 - ds[k]).abs();
                        if cost < best_cost {
                            best_cost = cost;
                            best = eps[k];
                        }
                    }
                    best
                } else {
                    old23
                };
                self.preds[23].set(p23);
            }
            if en(24) {
                let mut mp = [med as i32, plane as i32, ph as i32, pv as i32];
                mp.sort_unstable();
                self.preds[24].set(c8((mp[1] + mp[2]) / 2));
            }
            let tile_total = self.flat_block_total[c.min(3)] as i32;
            let tile_mode_cnt = self.flat_block_mode_cnt[c.min(3)] as i32;
            let tile_pred = if en(25) || en(29) {
                let dl = (l32 - ll32).abs();
                let du = (u32 - uu32).abs();
                if tile_total >= 4 && tile_mode_cnt * 2 >= tile_total {
                    self.flat_block_mode[c.min(3)] as u32
                } else if dl < du {
                    c8(2 * l32 - ll32)
                } else if du < dl {
                    c8(2 * u32 - uu32)
                } else if (l32 - uu32).abs() < (u32 - ul32).abs() {
                    l
                } else {
                    plane
                }
            } else {
                med
            };
            if en(26) {
                let old26 = c8(l32 + ((u32 - ul32) + (l32 - ll32)) / 2);
                // G08: last occurrence of an exact spatial context.
                let p26 = if c < 3 && x >= 2 && y >= 1 && x + 1 < img.width as usize {
                    let key = (l as u64)
                        | ((ll as u64) << 8)
                        | ((u as u64) << 16)
                        | ((ul as u64) << 24)
                        | ((ur as u64) << 32);
                    let lane = c.min(3);
                    let idx = lane * 16384
                        + ((key.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 50) as usize);
                    self.flat_g08_active = true;
                    self.flat_g08_idx = idx;
                    self.flat_g08_key = key;
                    let e = self.flat_g08[idx];
                    if e.valid && e.tag == key && e.conf >= 2 {
                        self.flat_g08_ok = true;
                        e.byte as u32
                    } else {
                        old26
                    }
                } else {
                    old26
                };
                self.preds[26].set(p26);
            }
            if en(27) {
                let old27 = c8(plane as i32 + (hcurv + vcurv) / 4);
                // F05: symmetric mixed-derivative surface.
                let p27 = if c < 3 && x >= 2 && y >= 2 {
                    let lu = unwrap(l);
                    let llu = unwrap(ll);
                    let ulu = unwrap(ul);
                    let lulu = unwrap(lul);
                    let uu_w = unwrap(u);
                    let uuu_w = unwrap(uu);
                    let uulu = unwrap(uul);
                    let p_plane = lu + uu_w - ulu;
                    let aa = lu - llu - ulu + lulu;
                    let tt = uu_w - uuu_w - ulu + uulu;
                    let k = if (aa - tt).abs() <= 2 {
                        flat_r(aa + tt, 2)
                    } else {
                        flat_mid3(0, aa, tt)
                    };
                    out(p_plane + k.clamp(-4, 4))
                } else {
                    old27
                };
                self.preds[27].set(p27);
            }
            let p28 = if en(28) {
                let old28 = {
                    let diag = ((2 * ul32 - uul as i32) + (2 * ur32 - uur as i32)) / 2;
                    c8(diag)
                };
                // F07: centered vertical extrapolation.
                let p28 = if c < 3 && x >= 2 && y >= 2 {
                    let ul_w = unwrap(ul);
                    let uul_w = unwrap(uul);
                    let u_w = unwrap(u);
                    let uu_w = unwrap(uu);
                    let ur_w = unwrap(ur);
                    let nne_w = unwrap(nne);
                    let vv = 2 * u_w - uu_w;
                    out(flat_r((2 * ul_w - uul_w) + 2 * vv + (2 * ur_w - nne_w), 4))
                } else {
                    old28
                };
                self.preds[28].set(p28);
                p28
            } else {
                med
            };
            if en(25) {
                // G21: recent coding loss chooses an expert in the current bucket.
                let p25 = if c < 3 && x >= 2 && y >= 2 && x + 1 < img.width as usize {
                    let cands = [
                        med as u8,
                        l as u8,
                        u as u8,
                        p16 as u8,
                        p18 as u8,
                        p28 as u8,
                    ];
                    let lane = c.min(3);
                    let b0 = ((l32 - u32).abs() > 8) as usize;
                    let b1 = (l == ll) as usize;
                    let b2 = (u == uu) as usize;
                    let bucket = lane * 8 + b0 * 4 + b1 * 2 + b2;
                    self.flat_g21_active = true;
                    self.flat_g21_bucket = bucket as u8;
                    self.flat_g21_cands = cands;
                    if self.flat_g21_count[bucket] >= 8 {
                        let mut best = 0usize;
                        for k in 1..6 {
                            if self.flat_g21_loss[bucket][k] < self.flat_g21_loss[bucket][best] {
                                best = k;
                            }
                        }
                        cands[best] as u32
                    } else {
                        tile_pred
                    }
                } else {
                    tile_pred
                };
                self.preds[25].set(p25);
            }
            if en(29) {
                self.preds[29].set(if tile_total > 0 {
                    self.flat_block_mode[c.min(3)] as u32
                } else {
                    med
                });
            }
            if en(30) {
                self.preds[30].set(c8((2 * l32 + ll32) / 3));
            }
            if en(31) {
            let old31 = pc_cur & 255;
            let p31 = if c == 0 && x > 0 && y > 0 {
                // G20: achromatic material hypothesis on D.
                let ds = [l32, u32, ul32];
                let es = [
                    f.get(xi - 1, yi, 2) as i32,
                    f.get(xi, yi - 1, 2) as i32,
                    f.get(xi - 1, yi - 1, 2) as i32,
                ];
                let mut neutral = 0;
                let mut zero_pair = false;
                for k in 0..3 {
                    if flat_s(ds[k]).abs() <= 2 && flat_s(es[k]).abs() <= 2 {
                        neutral += 1;
                    }
                    if ds[k] == 0 && es[k] == 0 {
                        zero_pair = true;
                    }
                }
                if neutral >= 2 && zero_pair {
                    0
                } else {
                    old31
                }
            } else if c == 1 && x > 0 && y > 0 {
                // F18: saturated red infers green on lane 1.
                let d0 = pc_cur as i32;
                let rl = flat_b(l32 + f.get(xi - 1, yi, 0) as i32);
                let ru = flat_b(u32 + f.get(xi, yi - 1, 0) as i32);
                let rul = flat_b(ul32 + f.get(xi - 1, yi - 1, 0) as i32);
                let n255 = (rl == 255) as i32 + (ru == 255) as i32 + (rul == 255) as i32;
                let pred = if n255 >= 2 {
                    255 - d0
                } else {
                    flat_m(rl, ru, rul) - d0
                };
                flat_b(pred) as u32
            } else if c == 2 && x >= 2 && y >= 2 && x + 1 < img.width as usize {
                // G15: interpolate on a local color segment.
                let coords: [(isize, isize); 8] = [
                    (-1, 0),
                    (0, -1),
                    (-1, -1),
                    (1, -1),
                    (-2, 0),
                    (0, -2),
                    (-2, -1),
                    (-1, -2),
                ];
                let mut gvals = [0i32; 8];
                let mut reds = [0i32; 8];
                let mut blues = [0i32; 8];
                let fast_rgb = f.shift == 0 && f.ch >= 3;
                for k in 0..8 {
                    let dx = coords[k].0;
                    let dy = coords[k].1;
                    if fast_rgb {
                        let rgb = f.rgb_raw_fast(xi + dx, yi + dy);
                        reds[k] = rgb[0];
                        gvals[k] = rgb[1];
                        blues[k] = rgb[2];
                    } else {
                        let g = f.get(xi + dx, yi + dy, 1) as i32;
                        let d = f.get(xi + dx, yi + dy, 0) as i32;
                        let e = f.get(xi + dx, yi + dy, 2) as i32;
                        gvals[k] = g;
                        reds[k] = flat_b(d + g);
                        blues[k] = flat_b(e + g);
                    }
                }
                let mut a = 0usize;
                let mut b = 0usize;
                for k in 1..8 {
                    if gvals[k] < gvals[a] {
                        a = k;
                    }
                    if gvals[k] > gvals[b] {
                        b = k;
                    }
                }
                let spread = gvals[b] - gvals[a];
                let g0 = pc_cur as i32;
                let d0 = pc2_cur as i32;
                let r0 = flat_b(g0 + d0);
                let mut pred31 = old31;
                if spread >= 12 && gvals[a] <= g0 && g0 <= gvals[b] {
                    let interp = |vals: &[i32; 8], g: i32| -> i32 {
                        vals[a] + flat_r((g - gvals[a]) * (vals[b] - vals[a]), spread)
                    };
                    if (interp(&reds, g0) - r0).abs() <= 2 {
                        let mut ok = true;
                        for k in 0..3 {
                            if (interp(&blues, gvals[k]) - blues[k]).abs() > 3 {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            pred31 = flat_b(interp(&blues, g0) - g0) as u32;
                            self.flat_g15_ok = true;
                        }
                    }
                }
                pred31
            } else {
                old31
            };
            self.preds[31].set(p31);
            }

            if en(32) {
            let old32 = pc_left & 255;
            // F19: blue plane minus known green on lane 2.
            let p32 = if c == 2 && x > 0 && y > 0 {
                let bl = flat_b(l32 + f.get(xi - 1, yi, 1) as i32);
                let bu = flat_b(u32 + f.get(xi, yi - 1, 1) as i32);
                let bul = flat_b(
                    f.get(xi - 1, yi - 1, 2) as i32 + f.get(xi - 1, yi - 1, 1) as i32,
                );
                let green = pc_cur as i32;
                let pred = flat_c(bl + bu - bul) - green;
                flat_b(pred) as u32
            } else {
                old32
            };
            self.preds[32].set(p32);
            }

            if en(33) {
            let pc_up = if !self.channel_planar && c > 0 && y > 0 {
                f.get(xi, yi - 1, c - 1)
            } else {
                pc_cur
            };
            let old33 = if !self.channel_planar && c > 0 {
                u.wrapping_add(pc_cur).wrapping_sub(pc_up) & 255
            } else {
                c8(u32 + (u32 - uu32) / 2)
            };
            // F21: chroma residual against chroma plane on lane 2.
            let p33 = if c == 2 && x > 0 && y > 0 {
                let d0 = pc2_cur as i32;
                let dl = f.get(xi - 1, yi, 0) as i32;
                let du = f.get(xi, yi - 1, 0) as i32;
                let dul = f.get(xi - 1, yi - 1, 0) as i32;
                let e = flat_s(d0 - dl - du + dul).clamp(-8, 8);
                flat_b(l32 + u32 - ul32 + e) as u32
            } else {
                old33
            };
            self.preds[33].set(p33);
            }

            self.v33_suffix_ready = false;
            // H03: calibrate the distance to each binary child of the prefix.
            self.flat_h03_active = false;
            if !self.pred_compact && c < 3 && x >= 2 && y >= 2 {
                let dspan = |a: i32, b: i32| -> i32 {
                    let v = if chroma { flat_s(a - b) } else { a - b };
                    v.abs()
                };
                let blen = |v: i32| -> i32 {
                    (32 - (v.abs() as u32).leading_zeros()) as i32
                };
                let lift_from = |raw: u32, base: i32| -> i32 {
                    if chroma {
                        base + flat_s(raw as i32 - base)
                    } else {
                        raw as i32
                    }
                };
                let a_val = (dspan(u32, l32) + dspan(ul32, l32)).min(7);
                let m_cur = out(flat_m(l32, unwrap(u), unwrap(ul))) as i32;
                let m_l = out(flat_m(
                    ll32,
                    lift_from(ul, ll32),
                    lift_from(lul, ll32),
                )) as i32;
                let m_u = out(flat_m(
                    ul32,
                    lift_from(uu, ul32),
                    lift_from(uul, ul32),
                )) as i32;
                let n0 = (blen(dspan(l32, m_l) + dspan(u32, m_u))).min(5);
                self.flat_h03_m = m_cur;
                self.flat_h03_a = a_val as u8;
                self.flat_h03_n = n0 as u8;
                self.flat_h03_active = true;
            }
            // H01: prepare the conditional seven-value error law key.
            if c < 3 && x >= 2 && y > 0 && x + 1 < img.width as usize {
                let a = unwrap(u) - l32;
                let b = unwrap(ul) - l32;
                if a.abs() <= 3 && b.abs() <= 3 {
                    let q = (unwrap(ll) - l32).signum() + 1;
                    let t = (unwrap(ur) - unwrap(u)).signum() + 1;
                    let p = if c == 0 {
                        0
                    } else {
                        flat_s(pc_cur as i32 - pc_left as i32).clamp(-2, 2)
                    };
                    let i = (c * 7 + (a + 3) as usize) * 7 + (b + 3) as usize;
                    self.flat_h01_key =
                        ((i * 3 + q as usize) * 3 + t as usize) * 5 + (p + 2) as usize;
                    self.flat_h01_center = flat_m(l32, l32 + a, l32 + b);
                    self.flat_h01_exit = exit;
                }
            }
            if en(30) {
            // H02: marginalize unknown raw colors through the Diff transform.
            if c < 3 && !self.channel_planar && self.layout_channels >= 3 {
                let ok = |j: usize| {
                    self.flat_h02_key[j] != usize::MAX
                        && self.flat_h02_hist[self.flat_h02_key[j]][5] >= 8
                };
                if (c < 2 && ok(0) && ok(1)) || (c == 2 && ok(2)) {
                    let m = self.flat_h02_m;
                    self.flat_h02_base = match c {
                        0 => m[0] - m[1] - 4,
                        1 => m[1] - 4,
                        _ => m[2] - pc_cur as i32 - 4,
                    };
                    let mut w = [0u32; 9];
                    if c < 2 {
                        for i in 0..5usize {
                            let r = m[0] + i as i32 - 2;
                            if !(0..=255).contains(&r) {
                                continue;
                            }
                            for j in 0..5usize {
                                let g = m[1] + j as i32 - 2;
                                if !(0..=255).contains(&g)
                                    || (c == 1 && flat_b(r - g) != pc_cur as i32)
                                {
                                    continue;
                                }
                                let idx = if c == 0 { 4 + i - j } else { j + 2 };
                                w[idx] += (self.flat_h02_hist[self.flat_h02_key[0]][i]
                                    as u32
                                    + 1)
                                    * (self.flat_h02_hist[self.flat_h02_key[1]][j] as u32 + 1);
                            }
                        }
                    } else {
                        for i in 0..5usize {
                            let b = m[2] + i as i32 - 2;
                            if (0..=255).contains(&b) {
                                w[i + 2] =
                                    self.flat_h02_hist[self.flat_h02_key[2]][i] as u32 + 1;
                            }
                        }
                    }
                    if exit {
                        let id = flat_b(l32 - self.flat_h02_base) as usize;
                        if id < 9 {
                            w[id] = 0;
                        }
                    }
                    self.flat_h02_w = w;
                    self.flat_h02_active = true;
                }
            }
            }
            let fmask = self.flat_fmask;
            // J01: departure from a clamped raw channel on G / E fallback.
            if fmask & 1 != 0 && (c == 1 || c == 2) && x >= 2 && y >= 2
                && x + 1 < img.width as usize
            {
                let fast_pair = f.shift == 0 && f.ch >= 3;
                let raw_q = |dx: isize, dy: isize| -> i32 {
                    if fast_pair {
                        f.pair_raw_fast(xi + dx, yi + dy, c)
                    } else if c == 1 {
                        flat_b(
                            f.get(xi + dx, yi + dy, 0) as i32
                                + f.get(xi + dx, yi + dy, 1) as i32,
                        )
                    } else {
                        flat_b(
                            f.get(xi + dx, yi + dy, 2) as i32
                                + f.get(xi + dx, yi + dy, 1) as i32,
                        )
                    }
                };
                let h0 = raw_q(-1, 0);
                if (h0 == 0 || h0 == 255)
                    && raw_q(0, -1) == h0
                    && raw_q(-1, -1) == h0
                {
                    let offs: [(isize, isize); 8] = [
                        (-1, 0),
                        (0, -1),
                        (-1, -1),
                        (1, -1),
                        (-2, 0),
                        (0, -2),
                        (-2, -1),
                        (-1, -2),
                    ];
                    let mut ndiff = 0usize;
                    for &(dx, dy) in &offs {
                        if raw_q(dx, dy) != h0 {
                            ndiff += 1;
                        }
                    }
                    let diff = if c == 1 {
                        flat_s(pc_cur as i32 - pc_left as i32).abs()
                    } else {
                        (pc_cur as i32 - pc_left as i32).abs()
                    };
                    let slope = ((32 - (diff as u32).leading_zeros()) as usize).min(3);
                    let v = flat_b(h0 - pc_cur as i32) as u8;
                    if !(c == 2 && self.flat_g15_ok) && !(exit && v as i32 == l32) {
                        self.flat_j01_active = true;
                        self.flat_j01_v = v;
                        self.flat_j01_lane = (c - 1) as u8;
                        self.flat_j01_h = (h0 == 255) as u8;
                        self.flat_j01_ndiff = ndiff.min(3) as u8;
                        self.flat_j01_slope = slope as u8;
                    }
                }
            }
            // J02: local RGB occupancy mass on slot 17.
            if fmask & 2 != 0 && c < 3 && self.flat_j02_occ_n != 0 {
                let mut seen = [false; 256];
                let mut slot = [u8::MAX; 256];
                let mut distinct = 0i32;
                let mut vals = [0u8; 49];
                let mut vw = [0u32; 49];
                let mut nv = 0usize;
                let on = self.flat_j02_occ_n as usize;
                for idx in 0..on {
                    let [r, g, b] = self.flat_j02_raw[idx];
                    let d = flat_b(r as i32 - g as i32) as u8;
                    let e = flat_b(b as i32 - g as i32) as u8;
                    if c == 1 && d as u32 != pc_cur {
                        continue;
                    }
                    if c == 2 && (d as u32 != pc2_cur || g as u32 != pc_cur) {
                        continue;
                    }
                    let target = if c == 0 { d } else if c == 1 { g } else { e };
                    if !seen[target as usize] {
                        seen[target as usize] = true;
                        distinct += 1;
                    }
                    if exit && target as i32 == l32 {
                        continue;
                    }
                    let w = self.flat_j02_occ_w[idx];
                    let sp = slot[target as usize];
                    if sp != u8::MAX {
                        vw[sp as usize] += w;
                    } else if nv < 49 {
                        slot[target as usize] = nv as u8;
                        vals[nv] = target;
                        vw[nv] = w;
                        nv += 1;
                    }
                }
                if distinct >= 2 && nv > 0 {
                    self.flat_j02_vals = vals;
                    self.flat_j02_vw = vw;
                    self.flat_j02_n = nv as u8;
                    self.flat_j02_active = true;
                }
            }
            // J03: latent quantization interval mass on slot 20.
            if fmask & 4 != 0
                && (c == 1 || c == 2)
                && !self.channel_planar
                && self.layout_channels >= 3
                && x >= 2
                && y >= 3
                && x + 2 < img.width as usize
            {
                let fast_raw = f.shift == 0 && f.ch >= 3;
                let raw_at = |dx: isize, dy: isize| -> i32 {
                    if fast_raw {
                        f.j03_raw_fast(xi + dx, yi + dy, c)
                    } else if c == 1 {
                        f.get(xi + dx, yi + dy, 1) as i32
                    } else {
                        flat_b(
                            f.get(xi + dx, yi + dy, 2) as i32
                                + f.get(xi + dx, yi + dy, 1) as i32,
                        )
                    }
                };
                let mut tv = [0i32; 17];
                for row in 0..3isize {
                    for col in 0..5isize {
                        tv[(row * 5 + col) as usize] = raw_at(col - 2, row - 3);
                    }
                }
                tv[15] = raw_at(-1, 0);
                tv[16] = raw_at(-2, 0);
                let mut mn = i32::MAX;
                let mut mx = i32::MIN;
                for &v in &tv {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
                let span = mx - mn;
                if (1..=5).contains(&span) {
                    let lv = raw_at(-1, 0);
                    let uv = raw_at(0, -1);
                    let ulv = raw_at(-1, -1);
                    let lmn = lv.min(uv).min(ulv);
                    let lmx = lv.max(uv).max(ulv);
                    let q = lv + uv + ulv - lmn - lmx;
                    let mut gx = [0i32; 6];
                    let mut gn = 0usize;
                    for row in 0..3isize {
                        for col in 0..2isize {
                            let a = tv[(row * 5 + col) as usize];
                            let b0 = tv[(row * 5 + col + 3) as usize];
                            gx[gn] = flat_r(16 * (b0 - a), 3);
                            gn += 1;
                        }
                    }
                    gx[..6].sort_unstable();
                    let gx_med = gx[2];
                    let mut gy = [
                        flat_r(16 * (tv[16] - tv[0]), 3),
                        flat_r(16 * (tv[15] - tv[1]), 3),
                    ];
                    gy.sort_unstable();
                    let gy_med = gy[0];
                    let mut aa = [0i32; 17];
                    for idx in 0..15usize {
                        let row = (idx / 5) as i32;
                        let col = (idx % 5) as i32;
                        let dx = col - 2;
                        let dy = row - 3;
                        aa[idx] = 16 * (tv[idx] - q) - gx_med * dx - gy_med * dy;
                    }
                    aa[15] = 16 * (tv[15] - q) + gx_med;
                    aa[16] = 16 * (tv[16] - q) + 2 * gx_med;
                    let losses = j03_loss_table(&aa);
                    let mut minloss = i32::MAX;
                    for &loss in &losses {
                        minloss = minloss.min(loss);
                    }
                    if minloss <= 64 {
                        let mut offw = [0u32; 5];
                        for t in -32..=32i32 {
                            let loss = losses[(t + 32) as usize];
                            let wt = 17 - loss + minloss;
                            if wt > 0 {
                                let q8 = t + 8;
                                let off = if q8 >= 0 {
                                    q8 / 16
                                } else {
                                    -((-q8 + 15) / 16)
                                };
                                offw[(off + 2) as usize] += wt as u32;
                            }
                        }
                        let mut vals = [0u8; 8];
                        let mut vw = [0u32; 8];
                        let mut nv = 0usize;
                        for oi in 0..5usize {
                            let w = offw[oi];
                            if w == 0 {
                                continue;
                            }
                            let raw = q + oi as i32 - 2;
                            if !(0..=255).contains(&raw) {
                                continue;
                            }
                            let target = if c == 1 {
                                raw as u8
                            } else {
                                flat_b(raw - pc_cur as i32) as u8
                            };
                            if exit && target as i32 == l32 {
                                continue;
                            }
                            if let Some(pos) = vals[..nv].iter().position(|&x| x == target) {
                                vw[pos] += w;
                            } else if nv < 8 {
                                vals[nv] = target;
                                vw[nv] = w;
                                nv += 1;
                            }
                        }
                        if nv > 0 {
                            self.flat_j03_vals = vals;
                            self.flat_j03_vw = vw;
                            self.flat_j03_n = nv as u8;
                            self.flat_j03_active = true;
                        }
                    }
                }
            }
            // J04: prepare the signed probability-error feedback state.
            if fmask & 8 != 0 && c < 3 && x >= 1 && y >= 1 {
                let dspan = |a: i32, b: i32| -> i32 {
                    let v = if chroma { flat_s(a - b) } else { a - b };
                    v.abs()
                };
                let a_val = dspan(u32, l32).max(dspan(ul32, l32));
                let a_bucket = ((32 - (a_val as u32).leading_zeros()) as usize).min(4);
                let du = if chroma { flat_s(u32 - l32) } else { u32 - l32 };
                let m = out(flat_m(l32, unwrap(u), unwrap(ul))) as u8;
                self.flat_j04_active = true;
                self.flat_j04_lane = c as u8;
                self.flat_j04_a = a_bucket as u8;
                self.flat_j04_sgn = (du.signum() + 1) as u8;
                self.flat_j04_exit = exit;
                self.flat_j04_m = m;
            }
            // J05: order-statistic class mass on slot 24.
            if fmask & 16 != 0 && c < 3 && x >= 2 && y >= 2
                && x + 1 < img.width as usize
            {
                let lv = [
                    unwrap(l),
                    unwrap(u),
                    unwrap(ul),
                    unwrap(ur),
                    unwrap(ll),
                    unwrap(uu),
                ];
                let mut sorted = lv;
                sorted.sort_unstable();
                let mut levels = [0i32; 6];
                let mut m = 0usize;
                for &v in &sorted {
                    if m == 0 || levels[m - 1] != v {
                        levels[m] = v;
                        m += 1;
                    }
                }
                if (3..=6).contains(&m) {
                    let span = levels[m - 1] - levels[0];
                    if (2..=48).contains(&span) {
                        let rank_of = |v: i32| -> usize {
                            levels[..m].iter().position(|&x| x == v).unwrap()
                        };
                        let rl = rank_of(lv[0]);
                        let ru = rank_of(lv[1]);
                        let rul = rank_of(lv[2]);
                        let sb = ((32 - (span as u32).leading_zeros()) as usize).min(3);
                        let key = (((((c * 4 + (m - 3)) * 6 + rl) * 6 + ru) * 6 + rul) * 4
                            + sb);
                        self.flat_j05_active = true;
                        self.flat_j05_key = key;
                        self.flat_j05_levels = levels;
                        self.flat_j05_m = m as u8;
                        self.flat_j05_l32 = l32;
                        self.flat_j05_lraw = l as u8;
                        self.flat_j05_exit = exit;
                        let h = self.flat_j05[key];
                        let mut total = 0u32;
                        for k in 0..=2 * m {
                            total += h[k] as u32;
                        }
                        if total >= 24 {
                            let mut vals = [0u8; 80];
                            let mut vw = [0u32; 80];
                            let mut slot = [u8::MAX; 256];
                            let mut nv = 0usize;
                            let mut addw = |val: i32, w: u32| {
                                if w == 0 {
                                    return;
                                }
                                let target = if c == 1 {
                                    if (0..=255).contains(&val) {
                                        Some(val as u8)
                                    } else {
                                        None
                                    }
                                } else {
                                    Some(flat_b(val) as u8)
                                };
                                if let Some(t) = target {
                                    if exit && t as i32 == l32 {
                                        return;
                                    }
                                    let sp = slot[t as usize];
                                    if sp != u8::MAX {
                                        vw[sp as usize] += w;
                                    } else if nv < 80 {
                                        slot[t as usize] = nv as u8;
                                        vals[nv] = t;
                                        vw[nv] = w;
                                        nv += 1;
                                    }
                                }
                            };
                            if h[0] > 0 {
                                let cw = 4096u32 * (h[0] as u32 + 1);
                                let mut lvs = [(0i32, 0u32); 8];
                                let mut cnt = 0usize;
                                for off in 1..=8i32 {
                                    let val = levels[0] - off;
                                    if c == 1 && !(0..=255).contains(&val) {
                                        continue;
                                    }
                                    lvs[cnt] = (val, (8 - cnt) as u32);
                                    cnt += 1;
                                }
                                if cnt > 0 {
                                    let tot: u32 = lvs[..cnt].iter().map(|x| x.1).sum();
                                    for &(val, tap) in &lvs[..cnt] {
                                        let w = flat_r((cw * tap) as i32, tot as i32) as u32;
                                        addw(val, w);
                                    }
                                }
                            }
                            for k in 0..m {
                                let cnt = h[1 + 2 * k] as u32;
                                if cnt > 0 {
                                    addw(levels[k], 4096u32 * (cnt + 1));
                                }
                            }
                            for k in 0..m - 1 {
                                let cnt = h[2 + 2 * k] as u32;
                                if cnt > 0 {
                                    let width = levels[k + 1] - levels[k] - 1;
                                    if width > 0 {
                                        let w = flat_r(
                                            (4096u32 * (cnt + 1)) as i32,
                                            width,
                                        ) as u32;
                                        for val in levels[k] + 1..levels[k + 1] {
                                            addw(val, w);
                                        }
                                    }
                                }
                            }
                            if h[2 * m] > 0 {
                                let cw = 4096u32 * (h[2 * m] as u32 + 1);
                                let mut lvs = [(0i32, 0u32); 8];
                                let mut cnt = 0usize;
                                for off in 1..=8i32 {
                                    let val = levels[m - 1] + off;
                                    if c == 1 && !(0..=255).contains(&val) {
                                        continue;
                                    }
                                    lvs[cnt] = (val, (8 - cnt) as u32);
                                    cnt += 1;
                                }
                                if cnt > 0 {
                                    let tot: u32 = lvs[..cnt].iter().map(|x| x.1).sum();
                                    for &(val, tap) in &lvs[..cnt] {
                                        let w = flat_r((cw * tap) as i32, tot as i32) as u32;
                                        addw(val, w);
                                    }
                                }
                            }
                            if nv > 0 {
                                self.flat_j05_vals = vals;
                                self.flat_j05_vw = vw;
                                self.flat_j05_n = nv as u8;
                            }
                        }
                    }
                }
            }
            // K08: palette-permutation pattern dictionary on slot 26.
            if self.flat_fmask & 0x1000 != 0
                && self.flat_k08_valid
                && !self.flat_g08_ok
            {
                let e = self.flat_k08[self.flat_k08_index];
                let mut total = 0u32;
                for k in 0..6 {
                    total += e.counts[k] as u32;
                }
                if e.tag == self.flat_k08_tag
                    && total >= 8
                    && (e.counts[5] as u32) * 4 <= total
                {
                    let mut vals = [0u8; 5];
                    let mut vw = [0u32; 5];
                    let mut nv = 0usize;
                    for k in 0..self.flat_k08_distinct as usize {
                        let w = e.counts[k] as u32;
                        if w == 0 {
                            continue;
                        }
                        let rep = self.flat_k08_reps[k];
                        if exit && rep as i32 == l32 {
                            continue;
                        }
                        vals[nv] = rep;
                        vw[nv] = w;
                        nv += 1;
                    }
                    if nv > 0 {
                        self.flat_k08_vals = vals;
                        self.flat_k08_vw = vw;
                        self.flat_k08_n = nv as u8;
                        self.flat_k08_active = true;
                    }
                }
            }
            // K10: online nonlinear spatial interaction energy on slot 7.
            if self.flat_fmask & 0x4000 != 0
                && c < 3
                && x >= 3
                && y >= 3
                && x + 2 < img.width as usize
            {
                let dspan = |a: u32, b: u32| -> i32 {
                    let v = if chroma { flat_s(a as i32 - b as i32) } else { a as i32 - b as i32 };
                    v.abs()
                };
                let a_val = dspan(u, l).max(dspan(ul, l));
                if a_val <= 6 {
                    self.flat_k10_valid = true;
                    self.flat_k10_taps = [
                        l as i32,
                        u as i32,
                        ul as i32,
                        ur as i32,
                        ll as i32,
                        uu as i32,
                        lul as i32,
                        uul as i32,
                        f.get(xi + 1, yi - 2, c) as i32,
                        f.get(xi + 2, yi - 1, c) as i32,
                        f.get(xi - 2, yi - 2, c) as i32,
                        f.get(xi - 3, yi, c) as i32,
                        f.get(xi, yi - 3, c) as i32,
                    ];
                    self.flat_k10_m = out(flat_m(l32, unwrap(u), unwrap(ul))) as u8;
                    self.flat_k10_exit = exit;
                    self.flat_k10_l = l as u8;
                    self.flat_k10_bucket = (c * 2 + (a_val <= 1) as usize) as u8;
                }
            }
            if !self.pred_compact && c < 3 {
                self.flat_l02_exit = exit;
                self.flat_l02_l = l as u8;
            }
        }

        // Maintain the list of predictor experts that are valid for this
        // byte; inactive experts stay at a zero mixer input without paying a
        // per-bit scan over every reserved slot. Permanent spatial slots are
        // always live, so only invalid conditional slots need clearing.
        if flat_kind && self.tuning.pred_experts && self.n_preds == 34 {
            if self.pred_mask == u64::MAX {
                // The flat expert section above sets every slot valid, so the
                // live list is the fixed 0..34 order.
                for e in 0..self.n_preds {
                    self.live_preds[e] = e as u8;
                }
                self.n_live_preds = self.n_preds;
            } else {
                self.n_live_preds = 0;
                for e in 0..self.n_preds {
                    if (self.pred_mask >> e) & 1 != 0 {
                        self.live_preds[self.n_live_preds] = e as u8;
                        self.n_live_preds += 1;
                    } else {
                        self.inputs[self.pred_base + e] = 0;
                    }
                }
            }
        } else if self.tuning.pred_experts {
            self.n_live_preds = 0;
            let pmask = self.pred_mask;
            for e in 0..self.n_preds {
                let allowed = (pmask >> e) & 1 != 0;
                if allowed && self.preds[e].valid {
                    self.live_preds[self.n_live_preds] = e as u8;
                    self.n_live_preds += 1;
                } else if !allowed || !(e < 17 && e != 14 && e != 15) {
                    self.inputs[self.pred_base + e] = 0;
                }
            }
        } else {
            for a in 0..self.n_live_preds {
                let e = self.live_preds[a] as usize;
                self.inputs[self.pred_base + e] = 0;
            }
            self.n_live_preds = 0;
        }

        for a in 0..self.n_active_ctx {
            let slot = unsafe { *self.active_ctx.get_unchecked(a) } as usize;
            unsafe {
                *self.dense_hashes.get_unchecked_mut(a) =
                    *self.hashes.get_unchecked(slot);
            }
        }
        self.raw_mass_ok = false;
        if self.tuning.format_version >= 17 && self.raw_h_lane < 2 {
            let lane = self.raw_h_lane as usize;
            let h = &self.raw_sr_hist[lane];
            let total: u32 = h.iter().map(|&v| v as u32).sum();
            if total >= 32
                && (h[3] as u32) * 32 <= total
                && self.raw_h_med[lane].count_ones() <= 6
            {
                self.raw_mass_ok = true;
                self.raw_mass_center =
                    self.raw_h_raw[lane].wrapping_sub(self.raw_h_pc[lane]);
            }
        }
        self.inputs[self.bias_pos] = 256; // bias
        self.mix_gate = if self.tuning.mix_med {
            (self.sel_base * 16 + self.med_q as usize) * 8
        } else {
            self.sel_base * 8
        };
        self.mix_end = if self.n_live_preds == 0 {
            self.pred_base
        } else if self.pred_compact {
            self.pred_base + self.n_live_preds
        } else {
            self.pred_base + 1 + self.live_preds[self.n_live_preds - 1] as usize
        };
        self.prefix = 1;
        self.bitpos = 0;
    }

    /// Arm the row-Q reference expert with a causal reference byte and the
    /// latest modular delta of the current row/channel.
    #[inline]
    fn set_reference(&mut self, slot: usize, r: u32, c: usize) {
        self.ref_byte = (r & 0xff) as u8;
        self.ref_valid = true;
        let latest = if self.config.dc_mode != 0 {
            self.dc[c].latest as u32
        } else {
            0
        };
        self.preds[slot].set((r + latest) & 0xff);
        if self.config.dc_mode == 2 {
            // Eight-sample modular mode: robust to the one or two jitter
            // cells per row that would mislead the latest delta.
            let mode = self.dc[c].mode as u32;
            self.preds[19].set((r + mode) & 0xff);
        } else {
            self.preds[19].reset();
        }
    }

    #[inline]
    fn predict_flat_top5(&mut self) -> i32 {
        if self.flat_full {
            self.predict_flat_top5_impl::<true, false, false, false, false, false>()
        } else if self.flat_fast {
            if self.flat_compact_on {
                self.predict_flat_top5_impl::<true, true, true, true, true, true>()
            } else {
                self.predict_flat_top5_impl::<true, true, true, true, true, false>()
            }
        } else if self.flat_all && !self.flat_uni {
            self.predict_flat_top5_impl::<true, true, false, false, false, false>()
        } else {
            self.predict_flat_top5_impl::<false, false, false, false, false, false>()
        }
    }

    #[inline(always)]
    fn predict_flat_top5_impl<
        const ALL: bool,
        const V21: bool,
        const UNI: bool,
        const NOMATCH: bool,
        const EXT: bool,
        const COMPACT: bool,
    >(&mut self) -> i32 {
        let v21_flag: bool = if ALL { V21 } else { self.flat_v21 };
        let uni_flag: bool = if ALL { UNI } else { self.flat_uni };
        let nomatch_flag: bool = if ALL { NOMATCH } else { self.flat_uni };
        let ext_flag: bool = if ALL { EXT } else { self.flat_uni };
        let opt_flag: bool = if ALL && UNI { true } else { self.flat_v22 };
        let compact_flag: bool = if ALL { COMPACT } else { self.flat_compact_on };
        let bitpos = self.bitpos;
        let prefix = self.prefix;
        let prefix_byte = prefix & 255;
        let ps = unsafe { *self.salts.get_unchecked(prefix_byte as usize) };
        let masks = self.flat_masks.as_ptr();
        let tbl = self.stretch_tbl;
        let tblp = self.stretch_padded;
        let ch = self.ch as u32;
        let left_byte = if (ALL || self.flat_v18) {
            self.flat_ctx1_byte as u32
        } else {
            self.left_byte as u32
        };
        let direct = self.direct_index;
        if compact_flag
            && direct
            && self.n_direct_ctx == 1
            && self.n_active_ctx == 6
        {
            let ct = if ALL {
                unsafe { self.flat_ct.as_ref().unwrap_unchecked() }
            } else {
                self.flat_ct.as_ref().unwrap()
            };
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
        } else if compact_flag
            && direct
            && self.n_direct_ctx == 1
            && self.n_active_ctx == 5
        {
            let ct = if ALL {
                unsafe { self.flat_ct.as_ref().unwrap_unchecked() }
            } else {
                self.flat_ct.as_ref().unwrap()
            };
            let raw = (ch << 16) | (prefix_byte << 8) | left_byte;
            unsafe {
                let idx0 = (raw as usize) & *masks;
                *self.idx.get_unchecked_mut(0) = idx0;
                *self.inputs.get_unchecked_mut(0) =
                    *tblp.get_unchecked(ct.get_unchecked(0).raw_premasked(idx0)) as i32;
                macro_rules! ct_lane {
                    ($a:expr) => {{
                        let idx = (*self.dense_hashes.get_unchecked($a) ^ ps) as usize
                            & *masks.add($a);
                        *self.idx.get_unchecked_mut($a) = idx;
                        *self.inputs.get_unchecked_mut($a) =
                            *tblp.get_unchecked(ct.get_unchecked($a).raw_premasked(idx)) as i32;
                    }};
                }
                ct_lane!(1);
                ct_lane!(2);
                ct_lane!(3);
                ct_lane!(4);
            }
        } else if compact_flag
            && direct
            && self.n_direct_ctx == 1
            && self.n_active_ctx == 4
        {
            let ct = if ALL {
                unsafe { self.flat_ct.as_ref().unwrap_unchecked() }
            } else {
                self.flat_ct.as_ref().unwrap()
            };
            let raw = (ch << 16) | (prefix_byte << 8) | left_byte;
            unsafe {
                let idx0 = (raw as usize) & *masks;
                *self.idx.get_unchecked_mut(0) = idx0;
                *self.inputs.get_unchecked_mut(0) =
                    *tblp.get_unchecked(ct.get_unchecked(0).raw_premasked(idx0)) as i32;
                macro_rules! ct_lane4 {
                    ($a:expr) => {{
                        let idx = (*self.dense_hashes.get_unchecked($a) ^ ps) as usize
                            & *masks.add($a);
                        *self.idx.get_unchecked_mut($a) = idx;
                        *self.inputs.get_unchecked_mut($a) =
                            *tblp.get_unchecked(ct.get_unchecked($a).raw_premasked(idx)) as i32;
                    }};
                }
                ct_lane4!(1);
                ct_lane4!(2);
                ct_lane4!(3);
            }
        } else if (ALL && !(V21 && UNI)) || (direct && self.n_direct_ctx == 1 && self.n_active_ctx == 4) {
            // Common flat-top5 layout: slot 1 direct-indexed plus slots
            // 8/12/13 hashed. Unrolled to avoid loop bookkeeping per byte.
            let raw = (ch << 16) | (prefix_byte << 8) | left_byte;
            unsafe {
                let c0 = self.counters.get_unchecked(0);
                let idx0 = (raw as usize) & *masks;
                let p0 = c0.raw_premasked(idx0);
                self.idx[0] = idx0;
                self.inputs[0] = *tblp.get_unchecked(p0) as i32;
                let c1 = self.counters.get_unchecked(1);
                let idx1 = (self.dense_hashes[1] ^ ps) as usize & *masks.add(1);
                let p1 = c1.raw_premasked(idx1);
                self.idx[1] = idx1;
                self.inputs[1] = *tblp.get_unchecked(p1) as i32;
                let c2 = self.counters.get_unchecked(2);
                let idx2 = (self.dense_hashes[2] ^ ps) as usize & *masks.add(2);
                let p2 = c2.raw_premasked(idx2);
                self.idx[2] = idx2;
                self.inputs[2] = *tblp.get_unchecked(p2) as i32;
                let c3 = self.counters.get_unchecked(3);
                let idx3 = (self.dense_hashes[3] ^ ps) as usize & *masks.add(3);
                let p3 = c3.raw_premasked(idx3);
                self.idx[3] = idx3;
                self.inputs[3] = *tblp.get_unchecked(p3) as i32;
            }
        } else if ALL
            && (UNI || !V21)
            && self.n_direct_ctx == 1
            && self.n_active_ctx == 5
        {
            let raw = (ch << 16) | (prefix_byte << 8) | left_byte;
            unsafe {
                let c0 = self.counters.get_unchecked(0);
                let idx0 = (raw as usize) & *masks;
                let p0 = c0.raw_premasked(idx0);
                self.idx[0] = idx0;
                self.inputs[0] = *tblp.get_unchecked(p0) as i32;
                macro_rules! ctx_lane {
                    ($a:expr) => {{
                        let counter = self.counters.get_unchecked($a);
                        let idx = (self.dense_hashes[$a] ^ ps) as usize & *masks.add($a);
                        let p = counter.raw_premasked(idx);
                        self.idx[$a] = idx;
                        self.inputs[$a] = *tblp.get_unchecked(p) as i32;
                    }};
                }
                ctx_lane!(1);
                ctx_lane!(2);
                ctx_lane!(3);
                ctx_lane!(4);
            }
        } else {
            let mut a = 0usize;
            if direct {
                while a < self.n_direct_ctx {
                    let i = self.active_ctx[a] as usize;
                    let raw = if i == 0 {
                        (ch << 8) | prefix_byte
                    } else {
                        (ch << 16) | (prefix_byte << 8) | left_byte
                    };
                    let counter = unsafe { self.counters.get_unchecked(a) };
                    let idx = (raw as usize) & unsafe { *masks.add(a) };
                    let p = counter.raw_premasked(idx);
                    self.idx[a] = idx;
                    self.inputs[a] = unsafe { *tblp.get_unchecked(p) as i32 };
                    a += 1;
                }
            }
            while a < self.n_active_ctx {
                let counter = unsafe { self.counters.get_unchecked(a) };
                let idx = (self.dense_hashes[a] ^ ps) as usize
                    & unsafe { *masks.add(a) };
                let p = counter.raw_premasked(idx);
                self.idx[a] = idx;
                self.inputs[a] = unsafe { *tblp.get_unchecked(p) as i32 };
                a += 1;
            }
        }
        if self.flat_model_v9 && self.ch == 0 {
            self.inputs[self.pred_base + 3] = 0;
            self.inputs[self.pred_base + 4] = 0;
        }
        if ext_flag && bitpos >= 4 {
            if ALL {
                if compact_flag {
                    let ext = unsafe { self.flat_ext16.as_ref().unwrap_unchecked() };
                    let ext_masks = self.flat_ext_masks.as_ptr();
                    for e in 0..3 {
                        let idx = (self.flat_ext_hashes[e] ^ ps) as usize
                            & unsafe { *ext_masks.add(e) };
                        let raw = ext[e].raw_premasked(idx);
                        self.flat_ext_idx[e] = idx;
                        self.flat_ext_logits[e] = unsafe { *tblp.get_unchecked(raw) as i32 };
                    }
                } else {
                    let ext = unsafe { self.flat_ext.as_ref().unwrap_unchecked() };
                    let ext_masks = self.flat_ext_masks;
                    for e in 0..3 {
                        let idx = (self.flat_ext_hashes[e] ^ ps) as usize & ext_masks[e];
                        let raw = ext[e].raw_premasked(idx);
                        self.flat_ext_idx[e] = idx;
                        self.flat_ext_logits[e] = unsafe { *tblp.get_unchecked(raw) as i32 };
                    }
                }
            } else if let Some(ext16) = self.flat_ext16.as_ref() {
                for e in 0..3 {
                    let idx = (self.flat_ext_hashes[e] ^ ps) as usize & ext16[e].mask();
                    let raw = ext16[e].raw_premasked(idx);
                    self.flat_ext_idx[e] = idx;
                    self.flat_ext_logits[e] = unsafe { *tblp.get_unchecked(raw) as i32 };
                }
            } else if let Some(ext) = self.flat_ext.as_ref() {
                for e in 0..3 {
                    let idx = (self.flat_ext_hashes[e] ^ ps) as usize & ext[e].mask();
                    let raw = ext[e].raw_premasked(idx);
                    self.flat_ext_idx[e] = idx;
                    self.flat_ext_logits[e] = unsafe { *tblp.get_unchecked(raw) as i32 };
                }
            }
        }
        if uni_flag && !nomatch_flag {
            if self.tuning.use_match {
                let p = self.matchm.predict_bit(bitpos, prefix);
                unsafe {
                    *self.inputs.get_unchecked_mut(self.match_pos) =
                        p.map_or(0, |v| self.stretch_p(v));
                }
            } else {
                self.matchm.predict_bit(bitpos, prefix);
            }
        } else if uni_flag {
            if let Some(c5) = self.flat_ctx5.as_ref() {
                let idx5 = (self.flat_ctx5_hash ^ ps) as usize & self.flat_ctx5_mask;
                let raw5 = c5.raw_premasked(idx5);
                self.flat_ctx5_idx = idx5;
                unsafe {
                    *self.inputs.get_unchecked_mut(self.match_pos) =
                        *tblp.get_unchecked(raw5) as i32;
                }
            } else {
                let c5 = unsafe { self.flat_c5_16.as_ref().unwrap_unchecked() };
                let idx5 = (self.flat_ctx5_hash ^ ps) as usize & c5.mask();
                let raw5 = c5.raw_premasked(idx5);
                self.flat_ctx5_idx = idx5;
                unsafe {
                    *self.inputs.get_unchecked_mut(self.match_pos) =
                        *tblp.get_unchecked(raw5) as i32;
                }
            }
        } else if v21_flag {
            let c5 = unsafe { self.flat_ctx5.as_ref().unwrap_unchecked() };
            let idx5 = (self.flat_ctx5_hash ^ ps) as usize & self.flat_ctx5_mask;
            let raw5 = c5.raw_premasked(idx5);
            self.flat_ctx5_idx = idx5;
            unsafe {
                *self.inputs.get_unchecked_mut(self.match_pos) =
                    *tblp.get_unchecked(raw5) as i32;
            }
            if !opt_flag {
                self.matchm.predict_bit(bitpos, prefix);
            }
        } else if self.tuning.use_match {
            let p = self.matchm.predict_bit(bitpos, prefix);
            self.inputs[self.match_pos] = p.map_or(0, |v| self.stretch_p(v));
        } else {
            self.matchm.predict_bit(bitpos, prefix);
        }
        let prefix_low = prefix ^ (1u32 << bitpos);
        let shift = 8 - bitpos;
        let v3 = (ALL || self.flat_v3);
        let rescue_b = prefix.wrapping_mul(257).wrapping_mul(0x85EB_CA77);
        let bit_mul = bitpos.wrapping_mul(0x9E37_79B1);
        let res_half = 1i32 << (shift - 1);
        let res_mid = ((prefix_low << shift) as i32) + res_half;
        let pred_base = self.pred_base;
        let v21_pred = v21_flag;
        if self.pred_compact && self.n_live_preds == 5 {
            let rel_bin_table = self.flat_bin_table;
            let rel_base = self.flat_rescue_base;
            let rel_base_transfer = self.flat_rescue_base_transfer;
            macro_rules! pred_input {
                ($e:expr, $base:expr) => {{
                    let s = unsafe {
                        if v3 && (v21_pred || $e != 0) {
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
                        } else {
                            self.preds
                                .get_unchecked_mut($e)
                                .predict_rescue_hashed_stretch(
                                    bitpos, prefix_low, shift, rescue_b, bit_mul, tblp,
                                )
                        }
                    };
                    unsafe {
                        *self.inputs.get_unchecked_mut(pred_base + $e) = s;
                    }
                }};
            }
            pred_input!(0, rel_base);
            pred_input!(1, rel_base);
            pred_input!(2, rel_base_transfer);
            if !(self.flat_model_v9 && self.ch == 0) {
                pred_input!(3, rel_base);
                pred_input!(4, rel_base);
            }
        } else {
            let mut n = 0usize;
            while n < self.n_live_preds {
                let e = self.live_preds[n] as usize;
                let p = unsafe {
                    self.preds
                        .get_unchecked_mut(e)
                        .predict_rescue_hashed(bitpos, prefix_low, shift, rescue_b, bit_mul)
                };
                let o = self.pred_pos[e] as usize;
                unsafe {
                    *self.inputs.get_unchecked_mut(pred_base + o) =
                        *tbl.get_unchecked(p as usize) as i32;
                }
                n += 1;
            }
        }
        if ALL || self.flat_v2 {
            let mid = res_mid;
            let pbyte = self.flat_res_pbyte as i32;
            let delta_idx = (mid + 255 - pbyte) as usize;
            let bin = unsafe { *self.flat_bin_table.get_unchecked(delta_idx) as usize };
            let idx = (self.flat_res_base | ((bitpos as usize) << 7) | bin) & 4095;
            let raw = unsafe { self.flat_res.as_ref().unwrap_unchecked() }.raw_premasked(idx);
            self.flat_res_idx = idx;
            unsafe {
                *self.inputs.get_unchecked_mut(self.pred_base + 6) =
                    *tblp.get_unchecked(raw) as i32;
            }
        }
        if uni_flag {
            let half = res_half as usize;
            let rm_base = self.pred_base + 7;
            let rm_maps = self.flat_rm_maps;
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
                    let p1 = (((upper + 1) * 4096) / (mass + 2))
                        .clamp(1, 4095) as i32;
                    unsafe {
                        *self.flat_rm_upper.get_unchecked_mut($a) = upper;
                        *self.inputs.get_unchecked_mut(rm_base + $a) = self.stretch_p(p1);
                    }
                }};
            }
            macro_rules! rm_lane {
                ($a:expr) => {{
                    let pbyte = unsafe { *self.flat_rm_preds.get_unchecked($a) };
                    let start = ((((prefix_low << shift) as i32) + res_half - pbyte) as usize) & 255;
                    rm_lane_start!($a, start);
                }};
            }
            if rm_maps == 5 {
                rm_lane!(0);
                rm_lane!(1);
                rm_lane!(2);
                rm_lane!(3);
                rm_lane!(4);
            } else if rm_maps == 6 {
                rm_lane!(0);
                rm_lane!(1);
                rm_lane!(2);
                rm_lane!(3);
                rm_lane!(4);
                rm_lane!(5);
            } else if rm_maps == 8 {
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
            } else if rm_maps == 7 {
                rm_lane!(0);
                rm_lane!(1);
                rm_lane!(2);
                rm_lane!(3);
                rm_lane!(4);
                rm_lane!(5);
                rm_lane!(6);
            } else {
                for a in 0..rm_maps {
                    rm_lane!(a);
                }
            }
        }
        if self.tile26_on {
            self.inputs[self.pred_base + 5] = -288;
        }
        let sel;
        let sel2;
        let sel3;
        let out_sel;
        if (ALL || self.flat_v3) {
            let bit = bitpos as usize;
            let n1 = self.mixer.n_sets - 1;
            sel = (self.mix_gate + bit).min(n1);
            sel2 = self.sel2_base + bit;
            sel3 = self.sel3_base + bit;
            let fine = self.out_fine_base + bit;
            let coarse = self.out_coarse_base + bit;
            // SAFETY: flat-top5 models always allocate the output mixer.
            let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
            out_sel = mout.backoff_sel(fine, coarse, if self.tile28_on { if self.small28 { 1024 } else { 1 } } else if self.tile24_on { 0 } else { 8 });
        } else {
            let ch = self.ch;
            let gate_state = (self.sel_base >> 2) & 3;
            let pstate = self.sel_base & 3;
            let act = self.flat_act as usize;
            let med = self.med_q as usize & 15;
            let lbh = (self.left_byte as usize) >> 4;
            let n1 = self.mixer.n_sets - 1;
            sel = (self.mix_gate + bitpos as usize).min(n1);
            let n2 = unsafe { self.mixer_pred.as_ref().unwrap_unchecked() }.n_sets - 1;
            sel2 = if self.flat_mix_v3 {
                (((((ch * 16 + med) * 4 + act) * 4 + self.flat_orient as usize) * 4
                    + gate_state)
                    * 8
                    + bitpos as usize)
                    .min(n2)
            } else {
                (((ch * 16 + med) * 8) + bitpos as usize).min(n2)
            };
            let n3 = unsafe { self.mixer3.as_ref().unwrap_unchecked() }.n_sets - 1;
            sel3 = (((ch * 16 + lbh) * 8) + bitpos as usize).min(n3);
            let no = unsafe { self.mixer_out.as_ref().unwrap_unchecked() }.n_sets - 1;
            out_sel = if self.flat_mix_v3 {
                let fine = (((((ch * 4 + gate_state) * 4 + act) * 4
                    + self.flat_plateau as usize)
                    * 4
                    + pstate)
                    * 8
                    + bitpos as usize)
                    .min(no);
                let coarse = (ch * 8 + bitpos as usize).min(no);
                let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
                mout.backoff_sel(fine, coarse, 16)
            } else {
                (ch * 8 + bitpos as usize).min(no)
            };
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
        let (pr_a, pr_b, pr_c) = if n == 22 {
            Mixer::predict_three_n22(&mut self.mixer, mixer_pred, mixer3, view)
        } else if n == 21 {
            Mixer::predict_three_n21(&mut self.mixer, mixer_pred, mixer3, view)
        } else if n == 20 {
            Mixer::predict_three_n20(&mut self.mixer, mixer_pred, mixer3, view)
        } else if n == 19 {
            Mixer::predict_three_const::<19>(&mut self.mixer, mixer_pred, mixer3, view)
        } else if n == 16 {
            Mixer::predict_three_const::<16>(&mut self.mixer, mixer_pred, mixer3, view)
        } else if n == 18 {
            Mixer::predict_three_const::<18>(&mut self.mixer, mixer_pred, mixer3, view)
        } else if n == 12 {
            Mixer::predict_three_n12(&mut self.mixer, mixer_pred, mixer3, view)
        } else {
            Mixer::predict_three_arbitrary(&mut self.mixer, mixer_pred, mixer3, view, n)
        };
        let l3 = self.stretch_p(pr_c);
        let lane3 = if ALL || self.flat_v5 {
            let off = self.pred_base + self.flat_lane3_off;
            unsafe { (self.inputs.get_unchecked(off) >> 1) & self.flat_lane3_mask }
        } else {
            0
        };
        let base_logits = [
            self.stretch_p(pr_a),
            self.stretch_p(pr_b),
            l3,
            lane3,
        ];
        if ext_flag {
            if bitpos >= 4 {
                let mut logits = [0i32; 8];
                logits[..4].copy_from_slice(&base_logits);
                logits[4..7].copy_from_slice(&self.flat_ext_logits);
                self.flat_logits = logits;
                let pr = unsafe { self.mixer_out.as_mut().unwrap_unchecked() }.predict_n8(&logits);
                pr.clamp(1, 4095)
            } else {
                self.flat_logits[..4].copy_from_slice(&base_logits);
                let pr = unsafe { self.mixer_out.as_mut().unwrap_unchecked() }.predict_n8_lo4(&base_logits);
                pr.clamp(1, 4095)
            }
        } else {
            self.flat_logits[..4].copy_from_slice(&base_logits);
            let pr = unsafe { self.mixer_out.as_mut().unwrap_unchecked() }.predict_n4(&base_logits);
            pr.clamp(1, 4095)
        }
    }

    #[inline]
    fn update_flat_top5(&mut self, bit: u32) {
        if self.flat_full {
            self.update_flat_top5_impl::<true, false, false, false, false, false>(bit)
        } else if self.flat_fast {
            if self.flat_compact_on {
                self.update_flat_top5_impl::<true, true, true, true, true, true>(bit)
            } else {
                self.update_flat_top5_impl::<true, true, true, true, true, false>(bit)
            }
        } else if self.flat_all && !self.flat_uni {
            self.update_flat_top5_impl::<true, true, false, false, false, false>(bit)
        } else {
            self.update_flat_top5_impl::<false, false, false, false, false, false>(bit)
        }
    }

    #[inline(always)]
    fn update_flat_top5_impl<
        const ALL: bool,
        const V21: bool,
        const UNI: bool,
        const NOMATCH: bool,
        const EXT: bool,
        const COMPACT: bool,
    >(&mut self, bit: u32) {
        let v21_flag: bool = if ALL { V21 } else { self.flat_v21 };
        let uni_flag: bool = if ALL { UNI } else { self.flat_uni };
        let nomatch_flag: bool = if ALL { NOMATCH } else { self.flat_uni };
        let ext_flag: bool = if ALL { EXT } else { self.flat_uni };
        let opt_flag: bool = if ALL && UNI { true } else { self.flat_v22 };
        let compact_flag: bool = if ALL { COMPACT } else { self.flat_compact_on };
        let target = bit as i32 * 65535;
        if ALL && self.bitpos == 7 && !opt_flag {
            let byte = (((self.prefix & 0x7f) << 1) | bit) as u8;
            self.matchm.prefetch_after_byte(byte);
        }
        if ALL && self.bitpos < 7 {
            let pb = ((self.prefix << 1) | bit) & 255;
            let ps = unsafe { *self.salts.get_unchecked(pb as usize) };
            let left_byte = if ALL || self.flat_v18 {
                self.flat_ctx1_byte as u32
            } else {
                self.left_byte as u32
            };
            let raw = ((self.ch as u32) << 16) | (pb << 8) | left_byte;
            let masks = self.flat_masks.as_ptr();
            let next_bit = self.bitpos + 1;
            let n_ctx = if ALL && V21 && UNI {
                self.n_active_ctx.min(self.flat_masks.len())
            } else if ALL && !V21 && self.n_active_ctx == 4 {
                4
            } else {
                self.n_active_ctx.min(self.flat_masks.len())
            };
            unsafe {
                if compact_flag {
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
                } else {
                    self.counters
                        .get_unchecked(0)
                        .prefetch_premasked((raw as usize) & *masks);
                    for a in 1..n_ctx {
                        let idx = (*self.dense_hashes.get_unchecked(a) ^ ps) as usize
                            & unsafe { *masks.add(a) };
                        self.counters.get_unchecked(a).prefetch_premasked(idx);
                    }
                }
                if v21_flag {
                    if let Some(c5) = self.flat_ctx5.as_ref() {
                        let idx5 = (self.flat_ctx5_hash ^ ps) as usize & self.flat_ctx5_mask;
                        c5.prefetch_premasked(idx5);
                    } else if let Some(c5) = self.flat_c5_16.as_ref() {
                        let idx5 = (self.flat_ctx5_hash ^ ps) as usize & c5.mask();
                        c5.prefetch_premasked(idx5);
                    }
                }
                if V21 && UNI && next_bit >= 4 {
                    if compact_flag {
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
                    } else {
                        let ext = self.flat_ext.as_ref().unwrap_unchecked();
                        for e in 0..3usize {
                            let idx = (self.flat_ext_hashes[e] ^ ps) as usize
                                & self.flat_ext_masks[e];
                            ext[e].prefetch_premasked(idx);
                        }
                    }
                }
                let sel2_next = self.sel2_base + next_bit as usize;
                self.mixer_pred
                    .as_ref()
                    .unwrap_unchecked()
                    .prefetch_row(sel2_next);
            }
        }
        let n = self.n_active_ctx;
        let rows = self.flat_rows.as_ptr();
        let mut ctx5_updated = false;
        if compact_flag && n == 6 {
            if self.flat_model_v8 {
                let idx = self.idx.as_ptr();
                let idx5 = self.flat_ctx5_idx;
                let target12 = (bit * 4095) as u16;
                let ct = self.flat_ct.as_mut().unwrap();
                if let Some(c5) = self.flat_c5_16.as_mut() {
                    unsafe {
                        Compact16::update_alt2_seven(ct, c5, idx, idx5, target12);
                    }
                } else {
                    unsafe {
                        Compact16::update_alt2_six(ct, idx, target12);
                    }
                }
                ctx5_updated = true;
            } else {
                let ct = self.flat_ct.as_mut().unwrap().as_mut_ptr();
                let idx = self.idx.as_ptr();
                if self.flat_model_v7 {
                    unsafe {
                        (*ct.add(0)).update_alt(*idx, bit);
                        (*ct.add(1)).update_alt(*idx.add(1), bit);
                        (*ct.add(2)).update_alt(*idx.add(2), bit);
                        (*ct.add(3)).update_alt(*idx.add(3), bit);
                        (*ct.add(4)).update_alt(*idx.add(4), bit);
                        (*ct.add(5)).update_alt(*idx.add(5), bit);
                    }
                } else {
                    unsafe {
                        (*ct.add(0)).update(*idx, bit);
                        (*ct.add(1)).update(*idx.add(1), bit);
                        (*ct.add(2)).update(*idx.add(2), bit);
                        (*ct.add(3)).update(*idx.add(3), bit);
                        (*ct.add(4)).update(*idx.add(4), bit);
                        (*ct.add(5)).update(*idx.add(5), bit);
                    }
                }
            }
        } else if compact_flag && n == 5 {
            let ct = self.flat_ct.as_mut().unwrap().as_mut_ptr();
            let idx = self.idx.as_ptr();
            unsafe {
                (*ct.add(0)).update(*idx, bit);
                (*ct.add(1)).update(*idx.add(1), bit);
                (*ct.add(2)).update(*idx.add(2), bit);
                (*ct.add(3)).update(*idx.add(3), bit);
                (*ct.add(4)).update(*idx.add(4), bit);
            }
        } else if compact_flag && n == 4 {
            let ct = self.flat_ct.as_mut().unwrap().as_mut_ptr();
            let idx = self.idx.as_ptr();
            unsafe {
                (*ct.add(0)).update(*idx, bit);
                (*ct.add(1)).update(*idx.add(1), bit);
                (*ct.add(2)).update(*idx.add(2), bit);
                (*ct.add(3)).update(*idx.add(3), bit);
            }
        } else if ALL && V21 && UNI && n == 5 {
            let idx = self.idx.as_ptr();
            let counters = self.counters.as_mut_ptr();
            let row = unsafe { *rows };
            unsafe {
                (*counters.add(0)).update_premasked_target_row(*idx.add(0), target, row);
                (*counters.add(1)).update_premasked_target_row(*idx.add(1), target, row);
                (*counters.add(2)).update_premasked_target_row(*idx.add(2), target, row);
                (*counters.add(3)).update_premasked_target_row(*idx.add(3), target, row);
                (*counters.add(4)).update_premasked_target_row(*idx.add(4), target, row);
            }
        } else if n == 4 {
            let idx = self.idx.as_ptr();
            let counters = self.counters.as_mut_ptr();
            unsafe {
                (*counters.add(0)).update_premasked_target_row(*idx.add(0), target, *rows);
                (*counters.add(1)).update_premasked_target_row(*idx.add(1), target, *rows.add(1));
                (*counters.add(2)).update_premasked_target_row(*idx.add(2), target, *rows.add(2));
                (*counters.add(3)).update_premasked_target_row(*idx.add(3), target, *rows.add(3));
            }
        } else if n == 5 && uni_flag {
            let idx = self.idx.as_ptr();
            let counters = self.counters.as_mut_ptr();
            let row = unsafe { *rows };
            unsafe {
                (*counters.add(0)).update_premasked_target_row(*idx.add(0), target, row);
                (*counters.add(1)).update_premasked_target_row(*idx.add(1), target, row);
                (*counters.add(2)).update_premasked_target_row(*idx.add(2), target, row);
                (*counters.add(3)).update_premasked_target_row(*idx.add(3), target, row);
                (*counters.add(4)).update_premasked_target_row(*idx.add(4), target, row);
            }
        } else {
            let idx = self.idx.as_ptr();
            let counters = self.counters.as_mut_ptr();
            let mut a = 0usize;
            while a < n {
                unsafe {
                    (*counters.add(a)).update_premasked_target_row(
                        *idx.add(a),
                        target,
                        *rows.add(a.min(3)),
                    );
                }
                a += 1;
            }
        }
        if v21_flag && !ctx5_updated {
            if let Some(c5) = self.flat_ctx5.as_mut() {
                let row5 = self.flat_c5_row;
                c5.update_premasked_target_row(self.flat_ctx5_idx, target, row5);
            } else if let Some(c5) = self.flat_c5_16.as_mut() {
                if self.flat_model_v8 {
                    c5.update_alt2(self.flat_ctx5_idx, bit);
                } else {
                    c5.update_alt(self.flat_ctx5_idx, bit);
                }
            }
        }
        if !opt_flag || (uni_flag && !nomatch_flag) {
            self.matchm.update_bit(bit);
        }
        if v21_flag {
            let (pconf, presc) = if self.flat_model_v7 {
                (&PRED_CONF_UPDATE_ROW_V7, &PRED_RESCUE_UPDATE_ROW_V7)
            } else {
                (&PRED_CONF_UPDATE_ROW_V21, &PRED_RESCUE_UPDATE_ROW_V21)
            };
            if self.n_live_preds == 5 {
                let preds = self.preds.as_mut_ptr();
                unsafe {
                    (*preds.add(0)).update_live_desc_rows(target, pconf, presc);
                    (*preds.add(1)).update_live_desc_rows(target, pconf, presc);
                    (*preds.add(2)).update_live_desc_rows(target, pconf, presc);
                    if !(self.flat_model_v9 && self.ch == 0) {
                        (*preds.add(3)).update_live_desc_rows(target, pconf, presc);
                        (*preds.add(4)).update_live_desc_rows(target, pconf, presc);
                    }
                }
            } else {
                let mut k = 0usize;
                while k < self.n_live_preds {
                    let e = self.live_preds[k] as usize;
                    if !(self.flat_model_v9 && self.ch == 0 && (e == 3 || e == 4)) {
                        unsafe { self.preds.get_unchecked_mut(e) }.update_desc_rows(
                            target, pconf, presc,
                        );
                    }
                    k += 1;
                }
            }
        } else if self.n_live_preds == 5 {
            let preds = self.preds.as_mut_ptr();
            unsafe {
                (*preds.add(0)).update_live_desc(bit, target);
                (*preds.add(1)).update_live_desc(bit, target);
                (*preds.add(2)).update_live_desc(bit, target);
                (*preds.add(3)).update_live_desc(bit, target);
                (*preds.add(4)).update_live_desc(bit, target);
            }
        } else {
            let mut k = 0usize;
            while k < self.n_live_preds {
                let e = self.live_preds[k] as usize;
                unsafe { self.preds.get_unchecked_mut(e) }.update_desc(bit, target);
                k += 1;
            }
        }
        if ALL || self.flat_v2 {
            if ALL {
                let res = unsafe { self.flat_res.as_mut().unwrap_unchecked() };
                res.update_premasked_target(self.flat_res_idx, target);
            } else if let Some(res) = self.flat_res.as_mut() {
                res.update_premasked_target(self.flat_res_idx, target);
            }
        }
        if uni_flag {
            let rm_maps = self.flat_rm_maps;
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
                if rm_maps == 8 {
                    rm_mass_upd!(0);
                    rm_mass_upd!(1);
                    rm_mass_upd!(2);
                    rm_mass_upd!(3);
                    rm_mass_upd!(4);
                    rm_mass_upd!(5);
                    rm_mass_upd!(6);
                    rm_mass_upd!(7);
                } else if rm_maps == 7 {
                    rm_mass_upd!(0);
                    rm_mass_upd!(1);
                    rm_mass_upd!(2);
                    rm_mass_upd!(3);
                    rm_mass_upd!(4);
                    rm_mass_upd!(5);
                    rm_mass_upd!(6);
                } else if rm_maps == 6 {
                    rm_mass_upd!(0);
                    rm_mass_upd!(1);
                    rm_mass_upd!(2);
                    rm_mass_upd!(3);
                    rm_mass_upd!(4);
                    rm_mass_upd!(5);
                } else if rm_maps == 5 {
                    rm_mass_upd!(0);
                    rm_mass_upd!(1);
                    rm_mass_upd!(2);
                    rm_mass_upd!(3);
                    rm_mass_upd!(4);
                } else {
                    for a in 0..rm_maps {
                        rm_mass_upd!(a);
                    }
                }
            }
        }
        if ext_flag && self.bitpos >= 4 {
            if compact_flag {
                if ALL {
                    let ext16 = unsafe { self.flat_ext16.as_mut().unwrap_unchecked() };
                    if self.flat_model_v8 {
                        unsafe {
                            Compact16::update_alt2_three(
                                ext16,
                                self.flat_ext_idx.as_ptr(),
                                (bit * 4095) as u16,
                            );
                        }
                    } else if self.flat_model_v7 {
                        for e in 0..3 {
                            ext16[e].update_alt(self.flat_ext_idx[e], bit);
                        }
                    } else {
                        for e in 0..3 {
                            ext16[e].update(self.flat_ext_idx[e], bit);
                        }
                    }
                } else if let Some(ext16) = self.flat_ext16.as_mut() {
                    if self.flat_model_v8 {
                        unsafe {
                            Compact16::update_alt2_three(
                                ext16,
                                self.flat_ext_idx.as_ptr(),
                                (bit * 4095) as u16,
                            );
                        }
                    } else if self.flat_model_v7 {
                        for e in 0..3 {
                            ext16[e].update_alt(self.flat_ext_idx[e], bit);
                        }
                    } else {
                        for e in 0..3 {
                            ext16[e].update(self.flat_ext_idx[e], bit);
                        }
                    }
                }
            } else if ALL {
                let row = self.flat_ext_row;
                let ext = unsafe { self.flat_ext.as_mut().unwrap_unchecked() };
                for e in 0..3 {
                    ext[e].update_premasked_target_row(self.flat_ext_idx[e], target, row);
                }
            } else if let Some(ext) = self.flat_ext.as_mut() {
                let row = self.flat_ext_row;
                for e in 0..3 {
                    ext[e].update_premasked_target_row(self.flat_ext_idx[e], target, row);
                }
            }
        }
        let n_mix = self.mixer.n;
        let view = unsafe { self.inputs.get_unchecked(..n_mix) };
        if self.flat_mix_v3 {
            let u1 = self.mixer.bump_use_count_sel();
            let s1 = if uni_flag {
                if self.tile28_on {
                    if self.small28 { flat_top5_lr_shift(u1) } else { flat_top5_lr_m1_v24(u1) }
                } else if self.tile24_on { flat_top5_lr_m1_v24(u1) } else { flat_top5_lr_shift(u1) }
            } else if v21_flag {
                flat_v21_lr1(u1)
            } else {
                flat_top5_lr_shift(u1)
            };
            let m2_uses = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() }
                .bump_use_count_sel();
            let s2 = if ALL || self.flat_v3 {
                if self.flat_model_v7 {
                    if self.tile24_on {
                        lr_profile(m2_uses, 1280, 8192) + 1
                    } else {
                        lr_profile(m2_uses, 2560, 8192) + 1
                    }
                } else {
                    lr_profile(m2_uses, 2048, 4096)
                }
            } else {
                flat_top5_lr_shift(m2_uses)
            };
            let u3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() }
                .bump_use_count_sel();
            let s3 = if uni_flag {
                if self.tile28_on {
                    if self.small28 { flat_top5_lr_shift(u3) } else { flat_top5_lr_m3_v24(u3) }
                } else if self.tile24_on { flat_top5_lr_m3_v24(u3) } else { flat_top5_lr_shift(u3) }
            } else if v21_flag {
                flat_v21_lr3(u3)
            } else {
                flat_top5_lr_shift(u3)
            };
            let m1 = &mut self.mixer;
            let m2 = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() };
            let m3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
            if n_mix == 22 {
                Mixer::update_three_n22_shift(m1, m2, m3, bit, view, s1, s2, s3)
            } else if n_mix == 21 {
                Mixer::update_three_n21_shift(m1, m2, m3, bit, view, s1, s2, s3);
            } else if n_mix == 20 {
                Mixer::update_three_n20_shift(m1, m2, m3, bit, view, s1, s2, s3);
            } else if n_mix == 19 {
                Mixer::update_three_const_shift::<19>(m1, m2, m3, bit, view, s1, s2, s3);
            } else if n_mix == 16 {
                Mixer::update_three_const_shift::<16>(m1, m2, m3, bit, view, s1, s2, s3);
            } else if n_mix == 18 {
                Mixer::update_three_const_shift::<18>(m1, m2, m3, bit, view, s1, s2, s3);
            } else if n_mix == 12 {
                if s1 == 12 && s2 == 12 && s3 == 12 {
                    Mixer::update_three_n12(m1, m2, m3, bit, view);
                } else {
                    Mixer::update_three_n12_shift(m1, m2, m3, bit, view, s1, s2, s3);
                }

            } else {
                Mixer::update_three_arbitrary_shift(
                    m1, m2, m3, bit, view, s1, s2, s3,
                );
            }
        } else {
            let m1 = &mut self.mixer;
            let m2 = unsafe { self.mixer_pred.as_mut().unwrap_unchecked() };
            let m3 = unsafe { self.mixer3.as_mut().unwrap_unchecked() };
            if n_mix == 12 {
                Mixer::update_three_n12(m1, m2, m3, bit, view);
            } else {
                Mixer::update_three_arbitrary(m1, m2, m3, bit, view, n_mix);
            }
        }
        let logits = self.flat_logits.as_ptr();
        if ext_flag {
            let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
            let nlog = if self.bitpos >= 4 { 8 } else { 4 };
            if self.flat_mix_v3 {
                let uses = mout.bump_use_count_sel();
                let threshold = if self.tile28_on { if self.small28 { 2048 } else { 512 } } else if self.tile24_on { 512 } else if self.flat_model_v7 { 1536 } else { 4096 };
                let sh = if uses <= threshold { 12 } else { 13 };
                if nlog == 8 {
                    let slice = unsafe { std::slice::from_raw_parts(logits, 8) };
                    mout.update_n8_shift(bit, slice, sh);
                } else {
                    let slice = unsafe { std::slice::from_raw_parts(logits, 4) };
                    mout.update_n8_lo4_shift(bit, slice, sh);
                }
            } else {
                let slice = unsafe { std::slice::from_raw_parts(logits, nlog) };
                mout.update_with(bit, slice);
            }
        } else if self.flat_mix_v3 {
            let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
            let uses = mout.bump_use_count_sel();
            let threshold = if self.tile28_on { if self.small28 { 2048 } else { 512 } } else if self.tile24_on { 512 } else if self.flat_model_v7 { 1536 } else { 4096 };
            let sh = if uses <= threshold { 12 } else { 13 };
            let slice = unsafe { std::slice::from_raw_parts(logits, 4) };
            mout.update_n4_shift(bit, slice, sh);
        } else {
            let mout = unsafe { self.mixer_out.as_mut().unwrap_unchecked() };
            let slice = unsafe { std::slice::from_raw_parts(logits, 4) };
            mout.update_n4(bit, slice);
        }
        self.prefix = (self.prefix << 1) | bit;
        self.bitpos += 1;
    }

    /// True when the full flat-top5 model can take the fused encode path.
    #[inline(always)]
    pub fn flat_full_fast(&self) -> bool {
        self.flat_fast || self.flat_full
    }

    /// Fused eight-bit encode for the full flat-top5 paths (V20 and V21
    /// unified mode 2). Mirrors the codec bit loop exactly, including the
    /// optional forced terminal bit.
    #[inline]
    pub fn encode_flat_full_byte(
        &mut self,
        enc: &mut crate::arith::Encoder,
        byte: u8,
        dep: bool,
        left_byte: u32,
    ) -> bool {
        if self.flat_full {
            self.encode_flat_full_byte_v20(enc, byte, dep, left_byte)
        } else if self.flat_compact_on {
            self.encode_flat_full_byte_impl::<true, true, true, true, true>(enc, byte, dep, left_byte)
        } else {
            self.encode_flat_full_byte_noncompact(enc, byte, dep, left_byte)
        }
    }

    #[inline(never)]
    fn encode_flat_full_byte_v20(
        &mut self,
        enc: &mut crate::arith::Encoder,
        byte: u8,
        dep: bool,
        left_byte: u32,
    ) -> bool {
        self.encode_flat_full_byte_impl::<false, false, false, false, false>(
            enc, byte, dep, left_byte,
        )
    }

    #[inline(never)]
    fn encode_flat_full_byte_noncompact(
        &mut self,
        enc: &mut crate::arith::Encoder,
        byte: u8,
        dep: bool,
        left_byte: u32,
    ) -> bool {
        self.encode_flat_full_byte_impl::<true, true, true, true, false>(
            enc, byte, dep, left_byte,
        )
    }

    #[inline(always)]
    fn encode_flat_full_byte_impl<
        const V21: bool,
        const UNI: bool,
        const NOMATCH: bool,
        const EXT: bool,
        const COMPACT: bool,
    >(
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
                let _ = self.predict_flat_top5_impl::<true, V21, UNI, NOMATCH, EXT, COMPACT>();
                self.update_flat_top5_impl::<true, V21, UNI, NOMATCH, EXT, COMPACT>(bit);
            } else {
                let p = self.predict_flat_top5_impl::<true, V21, UNI, NOMATCH, EXT, COMPACT>() as u32;
                enc.encode(bit, p);
                self.update_flat_top5_impl::<true, V21, UNI, NOMATCH, EXT, COMPACT>(bit);
            }
        }
        true
    }

    #[inline(always)]
    fn end_byte_flat_top5(&mut self, byte: u8) {
        if self.flat_full {
            self.matchm.end_byte_lite(byte);
            return;
        }
        if self.flat_uni && !self.flat_rm_bypass && !self.flat_rm_cdf.is_empty() {
            let maps = self.flat_rm_maps;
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
                    let row = std::slice::from_raw_parts_mut(
                        cdf_ptr.add(base),
                        FLAT_RM_ROW,
                    );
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
        if self.tile_row_ols && !self.tile14_on {
            let slot = self.tile_cur_idx;
            // The next 16-row boundary refits the Gram matrix directly from
            // decoded pixels, so the final row's accumulation is discarded.
            if slot < self.tile_ga.len() && (self.cur_y as usize & (FLAT_TILE_SIZE - 1)) != FLAT_TILE_SIZE - 1 {
                let feats = self.tile_cur_feat;
                let t = flat_s(byte as i32 - self.tile_cur_t);
                let nfeat = if self.channel_planar || self.cur_c == 0 { 5 } else { 8 };
                if self.tile_cw == 1 {
                    flat_tile_gram_add::<1>(
                        &mut self.tile_ga[slot],
                        &mut self.tile_gb[slot],
                        &feats,
                        t,
                        nfeat,
                    );
                } else {
                    flat_tile_gram_add::<4>(
                        &mut self.tile_ga[slot],
                        &mut self.tile_gb[slot],
                        &feats,
                        t,
                        nfeat,
                    );
                }
            }
        }
        if self.tile14_on && self.tile14_cur_nf > 0 {
            let slot = self.tile14_cur_slot;
            if slot < self.tile14_row_a.len() {
                let nf = self.tile14_cur_nf;
                let t = flat_s(byte as i32 - self.tile14_cur_t);
                let fp = self.tile14_cur_feat.as_ptr();
                let row_a = &mut self.tile14_row_a[slot];
                let row_b = &mut self.tile14_row_b[slot];
                match nf {
                    14 => flat_tile14_add_14(row_a, row_b, fp, t),
                    17 => flat_tile14_add_17(row_a, row_b, fp, t),
                    18 => flat_tile14_add_18(row_a, row_b, fp, t),
                    21 => flat_tile14_add_21(row_a, row_b, fp, t),
                    22 => flat_tile14_add_22(row_a, row_b, fp, t),
                    24 => flat_tile14_add_24(row_a, row_b, fp, t),
                    25 => flat_tile14_add_25(row_a, row_b, fp, t),
                    26 => flat_tile14_add_26(row_a, row_b, fp, t),
                    28 => flat_tile14_add_28(row_a, row_b, fp, t),
                    31 => flat_tile14_add_31(row_a, row_b, fp, t),
                    32 => flat_tile14_add_32(row_a, row_b, fp, t),
                    34 => flat_tile14_add_34(row_a, row_b, fp, t),
                    _ => flat_tile14_add_35(row_a, row_b, fp, t),
                }
            }
        }
        if !self.flat_v22 {
            self.matchm.end_byte(byte);
        }
    }

    /// Probability (12 bit) that the next bit is 1.
    #[inline]
    pub fn predict(&mut self) -> i32 {
        if self.pred_compact {
            self.predict_flat_top5()
        } else {
            self.predict_general()
        }
    }
    #[inline(never)]
    fn predict_general(&mut self) -> i32 {
        let prefix_byte = self.prefix & 255;
        let ps = self.salts[prefix_byte as usize];
        let tbl = self.stretch_tbl;
        let direct = self.direct_index;
        let ch = self.ch as u32;
        let left_byte = self.left_byte as u32;
        // SAFETY: `active_ctx` maps dense ordinals to original slots in
        // ascending order; `counters`, `idx`, `dense_hashes` and `inputs` are
        // indexed by the dense ordinal.
        if direct && self.n_direct_ctx == 2 {
            unsafe {
                let c0 = self.counters.get_unchecked(0);
                let idx0 = (((ch << 8) | prefix_byte) as usize) & c0.mask();
                let p0 = c0.p_premasked(idx0);
                *self.idx.get_unchecked_mut(0) = idx0;
                *self.inputs.get_unchecked_mut(0) = *tbl.get_unchecked(p0 as usize) as i32;
                let c1 = self.counters.get_unchecked(1);
                let idx1 =
                    (((ch << 16) | (prefix_byte << 8) | left_byte) as usize) & c1.mask();
                let p1 = c1.p_premasked(idx1);
                *self.idx.get_unchecked_mut(1) = idx1;
                *self.inputs.get_unchecked_mut(1) = *tbl.get_unchecked(p1 as usize) as i32;
            }
        } else {
            for a in 0..self.n_direct_ctx {
                let i = unsafe { *self.active_ctx.get_unchecked(a) } as usize;
                let counter = unsafe { self.counters.get_unchecked(a) };
                let idx = if direct {
                    let raw = if i == 0 {
                        (ch << 8) | prefix_byte
                    } else {
                        (ch << 16) | (prefix_byte << 8) | left_byte
                    };
                    raw as usize & counter.mask()
                } else {
                    (unsafe { *self.dense_hashes.get_unchecked(a) } ^ ps) as usize
                        & counter.mask()
                };
                let p = counter.p_premasked(idx);
                unsafe {
                    *self.idx.get_unchecked_mut(a) = idx;
                    *self.inputs.get_unchecked_mut(a) = *tbl.get_unchecked(p as usize) as i32;
                }
            }
        }
        for a in self.n_direct_ctx..self.n_active_ctx {
            let counter = unsafe { self.counters.get_unchecked(a) };
            let idx = (unsafe { *self.dense_hashes.get_unchecked(a) } ^ ps) as usize
                & counter.mask();
            let p = counter.p_premasked(idx);
            unsafe {
                *self.idx.get_unchecked_mut(a) = idx;
                *self.inputs.get_unchecked_mut(a) = *tbl.get_unchecked(p as usize) as i32;
            }
        }
        if self.tuning.use_match {
            let p = self.matchm.predict_bit(self.bitpos, self.prefix);
            self.inputs[self.match_pos] = p.map_or(0, |v| self.stretch_p(v));
        } else {
            self.matchm.predict_bit(self.bitpos, self.prefix);
        }
        if self.indirect_on() {
            let p = self.indirect.predict_bit(self.bitpos, self.prefix);
            self.inputs[self.indirect_pos] = p.map_or(0, |v| self.stretch_p(v));
        }
        let pred_base = self.pred_base;
        if self.tuning.format_version >= 9 {
            let bitpos = self.bitpos;
            let prefix = self.prefix;
            let prefix_low = prefix ^ (1u32 << bitpos);
            let shift = 8 - bitpos;
            let rescue_b = prefix.wrapping_mul(257).wrapping_mul(0x85EB_CA77);
            let bit_mul = bitpos.wrapping_mul(0x9E37_79B1);
            let live = &self.live_preds;
            let live = &live[..self.n_live_preds];
            let pred_pos = &self.pred_pos;
            let preds = &mut self.preds;
            let inputs = &mut self.inputs;
            let tbl = self.stretch_tbl;
            let mut chunks = live.chunks_exact(4);
            for chunk in &mut chunks {
                let e0 = chunk[0] as usize;
                let e1 = chunk[1] as usize;
                let e2 = chunk[2] as usize;
                let e3 = chunk[3] as usize;
                let p0 = unsafe {
                    preds.get_unchecked_mut(e0).predict_rescue_hashed(
                        bitpos, prefix_low, shift, rescue_b, bit_mul,
                    )
                };
                let p1 = unsafe {
                    preds.get_unchecked_mut(e1).predict_rescue_hashed(
                        bitpos, prefix_low, shift, rescue_b, bit_mul,
                    )
                };
                let p2 = unsafe {
                    preds.get_unchecked_mut(e2).predict_rescue_hashed(
                        bitpos, prefix_low, shift, rescue_b, bit_mul,
                    )
                };
                let p3 = unsafe {
                    preds.get_unchecked_mut(e3).predict_rescue_hashed(
                        bitpos, prefix_low, shift, rescue_b, bit_mul,
                    )
                };
                let o0 = unsafe { *pred_pos.get_unchecked(e0) as usize };
                let o1 = unsafe { *pred_pos.get_unchecked(e1) as usize };
                let o2 = unsafe { *pred_pos.get_unchecked(e2) as usize };
                let o3 = unsafe { *pred_pos.get_unchecked(e3) as usize };
                // SAFETY: probabilities are 12-bit values in 0..4096 and
                // compact/live positions stay within the mixer input slice.
                unsafe {
                    *inputs.get_unchecked_mut(pred_base + o0) =
                        *tbl.get_unchecked(p0 as usize) as i32;
                    *inputs.get_unchecked_mut(pred_base + o1) =
                        *tbl.get_unchecked(p1 as usize) as i32;
                    *inputs.get_unchecked_mut(pred_base + o2) =
                        *tbl.get_unchecked(p2 as usize) as i32;
                    *inputs.get_unchecked_mut(pred_base + o3) =
                        *tbl.get_unchecked(p3 as usize) as i32;
                }
            }
            for &e in chunks.remainder() {
                let e = e as usize;
                let p = unsafe {
                    preds.get_unchecked_mut(e).predict_rescue_hashed(
                        bitpos, prefix_low, shift, rescue_b, bit_mul,
                    )
                };
                let o = unsafe { *pred_pos.get_unchecked(e) as usize };
                // SAFETY: probabilities are 12-bit values in 0..4096.
                let s = unsafe { *tbl.get_unchecked(p as usize) as i32 };
                unsafe {
                    *inputs.get_unchecked_mut(pred_base + o) = s;
                }
            }
        } else {
            for a in 0..self.n_live_preds {
                let e = self.live_preds[a] as usize;
                let p = self.preds[e].predict(self.bitpos, self.prefix, false);
                let o = self.pred_pos[e] as usize;
                self.inputs[pred_base + o] = p.map_or(0, |v| self.stretch_p(v));
            }
        }
        if crate::codec::is_flat_kind(self.config.kind) && NP >= N_PRED_EXPERTS_V14 {
            let bitpos = self.bitpos;
            let s = 7 - bitpos;
            let pf = self.prefix ^ (1u32 << bitpos);
            self.flat_j01_upd_key = usize::MAX;
            self.flat_j04_key = usize::MAX;
            self.flat_k10_upd_active = false;
            let fmask = self.flat_fmask;
            if self.flat_h01_key != usize::MAX {
                let h = &self.flat_h01[self.flat_h01_key];
                if h[7] >= 8 {
                    let mut a = [1u32, 1u32];
                    for i in 0..7usize {
                        let v = self.flat_h01_center + i as i32 - 3;
                        if (self.flat_h01_exit && i == 3)
                            || (self.cur_c == 1 && !(0..=255).contains(&v))
                        {
                            continue;
                        }
                        let vv = (v & 255) as u32;
                        if (vv >> (s + 1)) == pf {
                            a[((vv >> s) & 1) as usize] += h[i] as u32;
                        }
                    }
                    if a[0] + a[1] > 2 {
                        let p = ((4096u64 * a[1] as u64) / (a[0] + a[1]) as u64)
                            .clamp(1, 4095) as i32;
                        let pos = self.pred_pos[4] as usize;
                        self.inputs[self.pred_base + pos] =
                            self.stretch_p(p).clamp(-1536, 1536);
                        self.preds[4].desc = DESC_SKIP;
                    }
                }
            }
            if self.flat_h02_active {
                let mut a0 = 0u32;
                let mut a1 = 0u32;
                for i in 0..9usize {
                    let wt = self.flat_h02_w[i];
                    let v = flat_b(self.flat_h02_base + i as i32) as u32;
                    let hit = (((v >> (s + 1)) == pf) as u32).wrapping_neg();
                    let w = wt & hit;
                    let m = (v >> s) & 1;
                    a0 = a0.wrapping_add(w & m.wrapping_sub(1));
                    a1 = a1.wrapping_add(w & m.wrapping_neg());
                }
                let z = a0 + a1;
                if z > 0 {
                    let prior = 1 + z / 128;
                    let p = ((4096u64 * (a1 as u64 + prior as u64))
                        / (z as u64 + 2 * prior as u64))
                        .clamp(1, 4095) as i32;
                    self.inputs[self.pred_base + 30] =
                        self.stretch_p(p).clamp(-1280, 1280);
                    self.preds[30].desc = DESC_SKIP;
                }
            }
            if self.flat_h03_active {
                let w = 1u32 << s;
                let p = self.prefix ^ (1u32 << bitpos);
                let v0 = 2 * w * p;
                let v1 = v0 + w;
                let m = self.flat_h03_m;
                let dist = |v: u32| -> i32 {
                    if self.cur_c == 1 {
                        let vi = v as i32;
                        (vi - m).max(m - vi - w as i32 + 1).max(0)
                    } else {
                        let t = flat_b(m - v as i32);
                        (256 - t).min((t - w as i32 + 1).max(0))
                    }
                };
                let d0 = dist(v0);
                let d1 = dist(v1);
                let j = (d1 < d0) as u32;
                let bl = |v: i32| -> usize {
                    (32 - (v.abs() as u32).leading_zeros()) as usize
                };
                let key = (((((self.cur_c as usize * 8 + self.flat_h03_a as usize) * 6
                    + self.flat_h03_n as usize)
                    * 8
                    + s as usize)
                    * 9
                    + bl(d0 - d1).min(8))
                    * 5)
                    + bl(d0.min(d1)).min(4);
                let h = self.flat_h03[key];
                self.flat_h03_key = key;
                self.flat_h03_j = j as u8;
                let total = h[0] as u32 + h[1] as u32;
                if total >= 4 {
                    let p = (4096u32 * (1 + h[(1 ^ j) as usize] as u32) / (2 + total))
                        .clamp(1, 4095) as i32;
                    self.inputs[self.pred_base + 22] = self.stretch_p(p);
                    self.preds[22].desc = DESC_SKIP;
                }
            }
            if fmask & 1 != 0 && self.flat_j01_active {
                let v = self.flat_j01_v as u32;
                if (v >> (s + 1)) == pf {
                    let vbit = ((v >> s) & 1) as u8;
                    let key = ((((self.flat_j01_lane as usize * 2 + self.flat_j01_h as usize)
                        * 8
                        + s as usize)
                        * 4
                        + self.flat_j01_ndiff as usize)
                        * 4
                        + self.flat_j01_slope as usize);
                    let h = self.flat_j01[key];
                    self.flat_j01_upd_key = key;
                    self.flat_j01_upd_vbit = vbit;
                    let total = h[0] as u32 + h[1] as u32;
                    if total >= 24 {
                        let stay = h[0] as u32;
                        let dep = h[1] as u32;
                        let (w0, w1) = if vbit == 0 { (stay, dep) } else { (dep, stay) };
                        let z = w0 + w1;
                        let prior = 1 + z / 128;
                        let p = ((4096u64 * (w1 as u64 + prior as u64))
                            / (z as u64 + 2 * prior as u64))
                            .clamp(1, 4095) as i32;
                        let slot = if self.cur_c == 1 { 32 } else { 31 };
                        self.inputs[self.pred_base + slot] =
                            self.stretch_p(p).clamp(-1280, 1280);
                        self.preds[slot].desc = DESC_SKIP;
                    }
                }
            }
            if fmask & 2 != 0 && self.flat_j02_active {
                let (a0, a1) = flat_mass(
                    &self.flat_j02_vals,
                    &self.flat_j02_vw,
                    self.flat_j02_n as usize,
                    s,
                    pf,
                );
                let z = a0 + a1;
                if z > 0 {
                    let prior = 1 + z / 128;
                    let p = ((4096u64 * (a1 as u64 + prior as u64))
                        / (z as u64 + 2 * prior as u64))
                        .clamp(1, 4095) as i32;
                    self.inputs[self.pred_base + 17] =
                        self.stretch_p(p).clamp(-1280, 1280);
                    self.preds[17].desc = DESC_SKIP;
                }
            }
            if fmask & 4 != 0 && self.flat_j03_active {
                let (a0, a1) = flat_mass(
                    &self.flat_j03_vals,
                    &self.flat_j03_vw,
                    self.flat_j03_n as usize,
                    s,
                    pf,
                );
                let z = a0 + a1;
                if z > 0 {
                    let prior = 1 + z / 128;
                    let p = ((4096u64 * (a1 as u64 + prior as u64))
                        / (z as u64 + 2 * prior as u64))
                        .clamp(1, 4095) as i32;
                    self.inputs[self.pred_base + 20] =
                        self.stretch_p(p).clamp(-1280, 1280);
                    self.preds[20].desc = DESC_SKIP;
                }
            }
            if fmask & 8 != 0 && self.flat_j04_active && s <= 4 {
                let m = self.flat_j04_m as u32;
                let contains = ((m >> (s + 1)) == pf) as usize;
                let mbit = ((m >> s) & 1) as usize;
                let key = (((((((self.flat_j04_lane as usize * 5 + s as usize) * 2
                    + self.flat_j04_exit as usize)
                    * 5
                    + self.flat_j04_a as usize)
                    * 3
                    + self.flat_j04_sgn as usize)
                    * 2
                    + contains)
                    * 2)
                    + mbit);
                let e = self.flat_j04[key];
                self.flat_j04_key = key;
                if e[1] >= 32 && e[0].abs() >= 2048 {
                    self.inputs[self.pred_base + 19] = flat_r(e[0], 64).clamp(-768, 768);
                    self.preds[19].desc = DESC_SKIP;
                }
            }
            if fmask & 16 != 0 && self.flat_j05_n > 0 {
                let (a0, a1) = flat_mass(
                    &self.flat_j05_vals,
                    &self.flat_j05_vw,
                    self.flat_j05_n as usize,
                    s,
                    pf,
                );
                let z = a0 + a1;
                if z > 0 {
                    let prior = 1 + z / 128;
                    let p = ((4096u64 * (a1 as u64 + prior as u64))
                        / (z as u64 + 2 * prior as u64))
                        .clamp(1, 4095) as i32;
                    self.inputs[self.pred_base + 24] =
                        self.stretch_p(p).clamp(-1280, 1280);
                    self.preds[24].desc = DESC_SKIP;
                }
            }
            if fmask & 0x1000 != 0 && self.flat_k08_active {
                let (a0, a1) = flat_mass(
                    &self.flat_k08_vals,
                    &self.flat_k08_vw,
                    self.flat_k08_n as usize,
                    s,
                    pf,
                );
                let z = a0 + a1;
                if z > 0 {
                    let prior = 1 + z / 128;
                    let p = ((4096u64 * (a1 as u64 + prior as u64))
                        / (z as u64 + 2 * prior as u64))
                        .clamp(1, 4095) as i32;
                    self.inputs[self.pred_base + 26] =
                        self.stretch_p(p).clamp(-1280, 1280);
                    self.preds[26].desc = DESC_SKIP;
                }
            }
            if fmask & 0x4000 != 0 && self.flat_k10_valid && s == 0 {
                let p = pf;
                let v0 = (2 * p) as i32;
                let v1 = v0 + 1;
                let m = self.flat_k10_m as i32;
                let dist = |v: i32| -> i32 {
                    if self.cur_c == 1 {
                        (v - m).abs()
                    } else {
                        flat_s(v - m).abs()
                    }
                };
                let lv = self.flat_k10_l as i32;
                if dist(v0) <= 3
                    && dist(v1) <= 3
                    && !(self.flat_k10_exit && (v0 == lv || v1 == lv))
                {
                    const RINGS: [usize; 13] = [0, 0, 1, 1, 2, 2, 3, 3, 3, 3, 4, 5, 5];
                    let taps = self.flat_k10_taps;
                    let feat = |v: i32| -> [i32; 28] {
                        let mut fv = [0i32; 28];
                        for k in 0..13usize {
                            let d = if self.cur_c == 1 {
                                (taps[k] - v).abs()
                            } else {
                                flat_s(taps[k] - v).abs()
                            };
                            let cl = d.min(3) as usize;
                            fv[RINGS[k] * 4 + cl] += 1;
                        }
                        let e0 = fv[0];
                        fv[24] = e0 * fv[4];
                        fv[25] = e0 * fv[8];
                        fv[26] = e0 * fv[12];
                        fv[27] = e0 * fv[20];
                        fv
                    };
                    let f0 = feat(v0);
                    let f1 = feat(v1);
                    let mut f = [0i32; 28];
                    for i in 0..28 {
                        f[i] = f1[i] - f0[i];
                    }
                    let b = self.flat_k10_bucket as usize;
                    let mut dot = 0i64;
                    let mut sq = 0i64;
                    for i in 0..28 {
                        let fi = f[i] as i64;
                        dot += self.flat_k10_w[b * 28 + i] as i64 * fi;
                        sq += fi * fi;
                    }
                    let t = dot.clamp(-4096, 4096) as i32;
                    let q = (2048 + flat_r(2047 * t, 512 + t.abs())).clamp(1, 4095);
                    if self.flat_k10_n[b] >= 128 && t.abs() >= 64 {
                        self.inputs[self.pred_base + 7] =
                            self.stretch_p(q).clamp(-1280, 1280);
                        self.preds[7].desc = DESC_SKIP;
                    }
                    self.flat_k10_upd_active = true;
                    self.flat_k10_upd_bucket = b as u8;
                    self.flat_k10_upd_f = f;
                    self.flat_k10_upd_q = q;
                    self.flat_k10_upd_sq = sq.min(i32::MAX as i64) as i32;
                }
            }
            if !self.pred_compact && s == 0 {
                let lv = self.flat_l02_l as u32;
                if self.flat_l02_exit && pf == (lv >> 1) {
                    let forced = 1 - (self.flat_l02_l & 1);
                    self.inputs[self.pred_base + 2] =
                        if forced == 1 { 2047 } else { -2047 };
                    self.preds[2].desc = DESC_SKIP;
                }
            }
        }
        if self.v33_suffix_ready
            && self.bitpos >= 5
            && NP >= N_PRED_EXPERTS_V14
            && self.preds[33].valid
        {
            let pbit = (self.v33_suffix_pred as u32 >> (7 - self.bitpos)) & 1;
            self.inputs[self.pred_base + 33] = if pbit == 1 { 1024 } else { -1024 };
            self.preds[33].mode = 3;
            self.preds[33].desc = DESC_SKIP;
        }
        self.mixer.sel = (self.mix_gate + self.bitpos as usize).min(self.mixer.n_sets - 1);
        let bitpos = self.bitpos;
        let r19_armed = self.tuning.format_version >= 17
            && self.r19_cur_armed
            && self.r11_cur_ok
            && (4..8).contains(&bitpos)
            && ((self.r11_cur_pred as u32 >> (8 - bitpos))
                != (self.prefix ^ (1u32 << bitpos)));
        let r19_idx = if r19_armed {
            let lane = (self.cur_c as usize).min(3);
            lane * 4 + (bitpos - 4) as usize
        } else {
            0
        };
        let r19_bit = if r19_armed {
            (self.r11_cur_pred as u32 >> (7 - bitpos)) & 1
        } else {
            0
        };
        self.r19_upd = if r19_armed {
            (r19_idx as u8) | ((r19_bit as u8) << 4)
        } else {
            0x20
        };
        let r19_s = if r19_armed {
            self.stretch_p(self.r19_cnt.p(r19_idx)).clamp(0, 1152)
        } else {
            0
        };
        self.raw_low_upd = 0x20;
        let mut raw_same = false;
        let mut bias = 0;
        let mut r8_bias = 0i32;
        let r49_bit = self.tuning.format_version >= 17
            && self.r49_armed
            && self.bitpos >= 8 - self.r49_k as u32;
        if r49_bit {
            if (self.r49_pred >> (7 - self.bitpos)) & 1 != 0 {
                bias += 1024;
            } else {
                bias -= 1024;
            }
        }
        if self.tuning.format_version >= 16
            && self.raw_low_armed
            && bitpos >= 2
            && !r49_bit
        {
            let rawbit = (self.raw_low_pred >> (7 - bitpos)) & 1;
            if rawbit as u32 == r19_bit {
                raw_same = true;
            }
            let idx = self.raw_low_lane as usize * 6 + (bitpos - 2) as usize;
            if self.raw_low_lane < 2 {
                self.raw_low_upd = (idx as u8) | ((rawbit as u8) << 4);
            }
            let s = self.stretch_p(self.raw_low_cnt.p(idx)).clamp(-1856, 1856);
            if rawbit != 0 {
                bias += s;
            } else {
                bias -= s;
            }
        }
        if self.r34_ok && bitpos >= 2 {
            let r34bit = (self.r34_low6 >> (7 - bitpos)) & 1;
            if r34bit as u32 == r19_bit {
                raw_same = true;
            }
            if r34bit != 0 {
                bias += 896;
            } else {
                bias -= 896;
            }
        }
        let r19_add = if r19_armed && r19_s > 0 && !raw_same {
            r19_s
        } else {
            0
        };
        let mut new_bias = 0;
        if r19_add > 0 {
            if r19_bit == 1 {
                new_bias += r19_add;
            } else {
                new_bias -= r19_add;
            }
        }
        if self.tuning.format_version >= 17
            && self.r26_ok
            && self.bitpos >= 6
            && self.g_suf_trials >= 32
            && self.g_suf_mask.count_ones() >= 30
            && (self.g_suf_mask & 1) != 0
        {
            let bit = if self.bitpos == 6 {
                (self.r26_pred >> 1) & 1
            } else {
                self.r26_pred & 1
            };
            let consistent = self.bitpos == 6
                || ((self.prefix & 1) as u8) == ((self.r26_pred >> 1) & 1);
            if consistent {
                if bit != 0 {
                    r8_bias += 768;
                } else {
                    r8_bias -= 768;
                }
            }
        }
        if self.tuning.format_version >= 17 && self.r27_ok && self.bitpos >= 6 {
            let bit = if self.bitpos == 6 {
                (self.r27_pred >> 1) & 1
            } else {
                self.r27_pred & 1
            };
            if bit != 0 {
                r8_bias += 896;
            } else {
                r8_bias -= 896;
            }
        }
        if self.raw_mass_ok {
            let lane = self.raw_h_lane as usize;
            let h = &self.raw_sr_hist[lane];
            let center = self.raw_mass_center;
            let bitpos = self.bitpos;
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            for k in 0..3usize {
                let cnt = h[k] as u32;
                if cnt == 0 {
                    continue;
                }
                let cand = center
                    .wrapping_add(k as u8)
                    .wrapping_sub(1) as u32;
                let expected = (1u32 << bitpos) | (cand >> (8 - bitpos));
                if self.prefix == expected {
                    if (cand >> (7 - bitpos)) & 1 != 0 {
                        m1 += cnt;
                    } else {
                        m0 += cnt;
                    }
                }
            }
            if m0 + m1 != 0 {
                let p = (((m1 + 1) * 4096) / (m0 + m1 + 2)).clamp(1, 4095);
                let add = (self.stretch_p(p as i32) / 2).clamp(-1024, 1024);
                r8_bias += add;
            }
        }
        if self.tuning.format_version >= 17 && self.r30_ok {
            let bitpos = self.bitpos;
            let b0 = self.r30_b0 as u32;
            let b1 = self.r30_b1 as u32;
            let e0 = (1u32 << bitpos) | (b0 >> (8 - bitpos));
            let e1 = (1u32 << bitpos) | (b1 >> (8 - bitpos));
            let m0 = self.prefix == e0;
            let m1 = self.prefix == e1;
            if m0 || m1 {
                let bit0 = (b0 >> (7 - bitpos)) & 1;
                let bit1 = (b1 >> (7 - bitpos)) & 1;
                if (!m0 || !m1 || bit0 == bit1) {
                    let bit = if m0 { bit0 } else { bit1 };
                    if bit != 0 {
                        r8_bias += 768;
                    } else {
                        r8_bias -= 768;
                    }
                }
            }
        }
        if self.tuning.format_version >= 17 && self.r29_ok {
            let bitpos = self.bitpos;
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            for k in 0..4usize {
                let cnt = self.r29_counts[k] as u32;
                if cnt == 0 {
                    continue;
                }
                let cand = self.r29_base.wrapping_add(self.r29_leaders[k]) as u32;
                let expected = (1u32 << bitpos) | (cand >> (8 - bitpos));
                if self.prefix == expected {
                    if (cand >> (7 - bitpos)) & 1 != 0 {
                        m1 += cnt;
                    } else {
                        m0 += cnt;
                    }
                }
            }
            if m0 + m1 != 0 {
                let p = (((m1 + 1) * 4096) / (m0 + m1 + 2)).clamp(1, 4095);
                r8_bias += (self.stretch_p(p as i32) / 2).clamp(-1152, 1152);
            }
        }
        bias += r8_bias.clamp(-1536, 1536);
        if self.tuning.format_version >= 17 && self.dir2_cur_ok {
            let mag = self.r08_bias[self.ch.min(3)] as i32;
            if mag != 0 {
                let bitpos = self.bitpos;
                let pred = self.dir2_cur as u32;
                let prefix_low = self.prefix ^ (1u32 << bitpos);
                if (pred >> (8 - bitpos)) == prefix_low {
                    if (pred >> (7 - bitpos)) & 1 != 0 {
                        bias += mag;
                    } else {
                        bias -= mag;
                    }
                    bias = bias.clamp(-1536, 1536);
                }
            }
        }
        if self.tuning.format_version >= 17
            && self.r11_cur_ok
            && !(self.r18_cur_ok && self.r18_cur_stored != self.r11_cur_pred)
        {
            let cx = self.cur_x as usize;
            let cc = (self.cur_c as usize).min(3);
            if self
                .r20_mask
                .get(cx * 4 + cc)
                .copied()
                .unwrap_or(0)
                == 0xffff
            {
                let pred = self.r11_cur_pred as u32;
                if (pred >> (8 - bitpos)) == (self.prefix ^ (1u32 << bitpos)) {
                    let pbit = (pred >> (7 - bitpos)) & 1;
                    if pbit == 1 {
                        new_bias += 1024;
                    } else {
                        new_bias -= 1024;
                    }
                }
            }
        }
        new_bias = new_bias.clamp(-1536, 1536);
        bias += new_bias;
        if self.r32_valid {
            let bitpos = self.bitpos;
            let shift = 8 - bitpos;
            let prefix_low = (self.prefix ^ (1u32 << bitpos)) as u8;
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            const DELTAS: [i32; 5] = [-8, -4, 0, 4, 8];
            for k in 0..5usize {
                let cand = (self.r32_base as i32 + DELTAS[k]) as u8;
                if cand.wrapping_shr(shift) == prefix_low {
                    let w = self.r32_w[k] as u32;
                    if (cand >> (shift - 1)) & 1 != 0 {
                        m1 += w;
                    } else {
                        m0 += w;
                    }
                }
            }
            if m0 + m1 != 0 {
                let p12 = ((m1 + 1) * 4096 / (m0 + m1 + 2)).clamp(1, 4095) as usize;
                let s = (self.stretch_tbl[p12] as i32) / 2;
                bias += s.clamp(-1024, 1024);
            }
        }
        if self.tuning.format_version >= 17 && self.r50_active {
            let bitpos = self.bitpos;
            let b0 = self.r50_c0;
            let b1 = self.r50_c1;
            let s0 = ((1u32 << bitpos) | ((b0 as u32) >> (8 - bitpos))) == self.prefix;
            let s1 = ((1u32 << bitpos) | ((b1 as u32) >> (8 - bitpos))) == self.prefix;
            let bit0 = ((b0 as u32) >> (7 - bitpos)) & 1;
            let bit1 = ((b1 as u32) >> (7 - bitpos)) & 1;
            let common = match (s0, s1) {
                (true, false) => Some(bit0),
                (false, true) => Some(bit1),
                (true, true) if bit0 == bit1 => Some(bit0),
                _ => None,
            };
            if let Some(b) = common {
                if b != 0 {
                    bias += 896;
                } else {
                    bias -= 896;
                }
            }
        }
        if self.tuning.format_version >= 18 {
            if self.r21_vote {
                let bitpos = self.bitpos;
                let pred = self.r21_cand_byte as u32;
                if (pred >> (8 - bitpos)) == (self.prefix ^ (1u32 << bitpos)) {
                    if (pred >> (7 - bitpos)) & 1 != 0 {
                        bias += self.r26_mag;
                    } else {
                        bias -= self.r26_mag;
                    }
                }
            } else if self.r26_boost && self.r21_cand_valid {
                let bitpos = self.bitpos;
                let pred = self.r21_cand_byte as u32;
                if (pred >> (8 - bitpos)) == (self.prefix ^ (1u32 << bitpos)) {
                    if (pred >> (7 - bitpos)) & 1 != 0 {
                        bias += 1536;
                    } else {
                        bias -= 1536;
                    }
                }
            }
            if self.r22_mag != 0 && self.r21_cand_valid {
                let bitpos = self.bitpos;
                let pred = self.r21_cand_byte as u32;
                if (pred >> (8 - bitpos)) == (self.prefix ^ (1u32 << bitpos)) {
                    if (pred >> (7 - bitpos)) & 1 != 0 {
                        bias += self.r22_mag;
                    } else {
                        bias -= self.r22_mag;
                    }
                }
            }
            if self.r23_vote && self.r21_cand_valid {
                let bitpos = self.bitpos;
                let pred = self.r23_pred as u32;
                if (pred >> (8 - bitpos)) == (self.prefix ^ (1u32 << bitpos)) {
                    if (pred >> (7 - bitpos)) & 1 != 0 {
                        bias += 1280;
                    } else {
                        bias -= 1280;
                    }
                }
            }
            if self.r24_on && self.r21_cand_valid {
                let bitpos = self.bitpos;
                if bitpos < 4 {
                    let lane = self.r21_cand_lane as usize;
                    let base = self.r21_cand_byte as u32;
                    let mut m0 = 0u32;
                    let mut m1 = 0u32;
                    for k in 0..16usize {
                        let w = self.r24_hist[lane][k] as u32 + 1;
                        let cand = base.wrapping_add((k as u32) << 4) & 0xff;
                        let expected = (1u32 << bitpos) | (cand >> (8 - bitpos));
                        if self.prefix == expected {
                            if (cand >> (7 - bitpos)) & 1 != 0 {
                                m1 += w;
                            } else {
                                m0 += w;
                            }
                        }
                    }
                    if m0 + m1 != 0 {
                        let p = (((m1 + 1) * 4096) / (m0 + m1 + 2)).clamp(1, 4095) as usize;
                        let s = ((self.stretch_tbl[p] as i32) / 2).clamp(-1024, 1024);
                        bias += s;
                    }
                } else {
                    if (self.r21_cand_byte >> (7 - bitpos)) & 1 != 0 {
                        bias += 1024;
                    } else {
                        bias -= 1024;
                    }
                }
            }
        }
        if self.tuning.format_version >= 18 && self.r11v_cur_ok {
            let lane = self.r11v_lane as usize;
            let bucket = self.r11v_bucket as usize;
            if lane < 4 && bucket < 2 {
                let hit = self.r11v_hit[lane][bucket];
                let med = self.r11v_med[lane][bucket];
                let hc = hit.count_ones();
                if hc >= 30 && hc >= med.count_ones() + 4 {
                    let pred = self.r11v_cur_pred as u32;
                    let bitpos = self.bitpos;
                    let prefix_low = self.prefix ^ (1u32 << bitpos);
                    if (pred >> (8 - bitpos)) == prefix_low
                        && !(self.r17v_cur_armed && bitpos >= 5)
                    {
                        let b = (pred >> (7 - bitpos)) & 1;
                        if b != 0 {
                            bias += 1280;
                        } else {
                            bias -= 1280;
                        }
                    }
                }
            }
        }
        if self.tuning.format_version >= 18
            && self.r17v_cur_armed
            && self.r11v_cur_ok
            && (5..=7).contains(&self.bitpos)
        {
            let bitpos = self.bitpos;
            let pred = self.r11v_cur_pred as u32;
            let nlow = bitpos - 5;
            let mask = if nlow == 0 { 0 } else { (1u32 << nlow) - 1 };
            let prefix_low = self.prefix ^ (1u32 << bitpos);
            let expected = (pred >> (8 - bitpos)) & mask;
            if (prefix_low & mask) == expected {
                let b = (pred >> (7 - bitpos)) & 1;
                if b != 0 {
                    bias += 1024;
                } else {
                    bias -= 1024;
                }
            }
        }
        if self.tuning.format_version >= 18 && self.r11v_short_ok {
            let lane = self.r11v_short_lane as usize;
            let bucket = self.r11v_short_bucket as usize;
            if lane < 4 && bucket < 2 {
                let hit = self.r11v_short_hit[lane][bucket];
                let hc = hit.count_ones();
                if hc >= 30 && hc >= self.r11v_short_med_mask[lane][bucket].count_ones() + 4 {
                    let pred = self.r11v_short_pred as u32;
                    let bitpos = self.bitpos;
                    let prefix_low = self.prefix ^ (1u32 << bitpos);
                    if (pred >> (8 - bitpos)) == prefix_low {
                        let b = (pred >> (7 - bitpos)) & 1;
                        if b != 0 {
                            bias += 640;
                        } else {
                            bias -= 640;
                        }
                    }
                }
            }
        }
        if self.tuning.format_version >= 18 && self.r16v_cur_n > 0 {
            let bitpos = self.bitpos;
            let prefix_low = self.prefix ^ (1u32 << bitpos);
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            for j in 0..self.r16v_cur_n as usize {
                let b = self.r16v_cur_b[j] as u32;
                if (b >> (8 - bitpos)) == prefix_low {
                    let wt = self.r16v_cur_w[j] as u32;
                    if (b >> (7 - bitpos)) & 1 != 0 {
                        m1 += wt;
                    } else {
                        m0 += wt;
                    }
                }
            }
            if m0 + m1 != 0 {
                let p = ((4096u64 * (m1 as u64 + 1)) / (m0 as u64 + m1 as u64 + 2))
                    .clamp(1, 4095) as usize;
                bias += (self.stretch_tbl[p] as i32 / 2).clamp(-1024, 1024);
            }
        }
        if self.tuning.format_version >= 18 && self.r18v_cur_n > 0 {
            let bitpos = self.bitpos;
            let prefix_low = self.prefix ^ (1u32 << bitpos);
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            for j in 0..self.r18v_cur_n as usize {
                let b = self.r18v_cur_b[j] as u32;
                if (b >> (8 - bitpos)) == prefix_low {
                    let wt = self.r18v_cur_w[j] as u32;
                    if (b >> (7 - bitpos)) & 1 != 0 {
                        m1 += wt;
                    } else {
                        m0 += wt;
                    }
                }
            }
            if m0 + m1 != 0 {
                let p = ((4096u64 * (m1 as u64 + 1)) / (m0 as u64 + m1 as u64 + 2))
                    .clamp(1, 4095) as usize;
                bias += (self.stretch_tbl[p] as i32 / 2).clamp(-1024, 1024);
            }
        }
        if self.tuning.format_version >= 18 && self.r19v_cur_n > 0 {
            let bitpos = self.bitpos;
            let prefix_low = self.prefix ^ (1u32 << bitpos);
            let mut m0 = 0u32;
            let mut m1 = 0u32;
            for j in 0..self.r19v_cur_n as usize {
                let b = self.r19v_cur_b[j] as u32;
                if (b >> (8 - bitpos)) == prefix_low {
                    let wt = self.r19v_cur_w[j] as u32;
                    if (b >> (7 - bitpos)) & 1 != 0 {
                        m1 += wt;
                    } else {
                        m0 += wt;
                    }
                }
            }
            if m0 + m1 != 0 {
                let p = ((4096u64 * (m1 as u64 + 1)) / (m0 as u64 + m1 as u64 + 2))
                    .clamp(1, 4095) as usize;
                bias += (self.stretch_tbl[p] as i32 / 2).clamp(-1024, 1024);
            }
        }
        if self.tuning.format_version >= 17 {
            bias = bias.clamp(-1536, 1536);
        }
        let pr = if self.mix_end >= self.bias_pos {
            self.mixer
                .predict_with_logit(&self.inputs[..self.mix_n], bias)
        } else {
            let end = ((self.mix_end + 3) & !3).min(self.bias_pos);
            self.mixer
                .predict_with_logit_bounded(&self.inputs[..end], bias, 256)
        };
        let q = pr.clamp(1, 4095);
        if self.tuning.format_version >= 18 && self.r9_n != 0 {
            let bpos = self.bitpos;
            let plow = self.prefix ^ (1u32 << bpos);
            let lo = plow << (8 - bpos);
            let width = 1u32 << (8 - bpos);
            let mid = lo + width / 2;
            let hi = lo + width;
            let mut sum = 0i32;
            let mut count = 0i32;
            for k in 0..self.r9_n as usize {
                let mut m0 = r9_seg_mass(
                    self.r9_kind[k],
                    self.r9_base[k],
                    self.r9_len[k],
                    lo,
                    mid,
                );
                let mut m1 = r9_seg_mass(
                    self.r9_kind[k],
                    self.r9_base[k],
                    self.r9_len[k],
                    mid,
                    hi,
                );
                if k == 0 && self.r9_ep_active {
                    for i in 0..self.r9_ep_n as usize {
                        let v = self.r9_ep_cand[i] as u32;
                        if v >= lo && v < mid {
                            m0 += self.r9_ep_extra;
                        } else if v >= mid && v < hi {
                            m1 += self.r9_ep_extra;
                        }
                    }
                }
                if m0 + m1 == 0 {
                    continue;
                }
                let p = ((4096u64 * (m1 as u64 + 1)) / (m0 as u64 + m1 as u64 + 2))
                    .clamp(1, 4095) as i32;
                sum += p;
                count += 1;
            }
            if count != 0 {
                let mut p = (sum + count / 2) / count;
                if self.r9_weight == 3 {
                    p = (3 * p + 2048 + 2) >> 2;
                }
                let lane = self.r9_lane as usize;
                let n = self.r9_test_n[lane] as u32;
                let mut num = self.r9_test_miss[lane] as u32 + 1;
                let mut den = n + 64;
                if num * 1024 < den {
                    num = 1;
                    den = 1024;
                } else if num * 8 > den {
                    num = 1;
                    den = 8;
                }
                let out = ((p as u32) * (den - num)
                    + (q as u32) * num
                    + den / 2)
                    / den;
                let ret = (out as i32).clamp(1, 4095);
                if crate::codec::is_flat_kind(self.config.kind) {
                    self.flat_j04_p = ret;
                }
                return ret;
            }
        }
        if crate::codec::is_flat_kind(self.config.kind) {
            self.flat_j04_p = q;
        }
        q
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        if self.pred_compact {
            self.update_flat_top5(bit);
        } else {
            self.update_general(bit);
        }
    }
    #[inline(never)]
    fn update_general(&mut self, bit: u32) {
        let target = (bit as i32) * 65535;
        {
            let n = self.n_active_ctx;
            let row = self.counter_row;
            let counters = self.counters.as_mut_ptr();
            let idxs = self.idx.as_ptr();
            let mut a = 0usize;
            while a + 4 <= n {
                // SAFETY: a..a+4 is within n_active_ctx <= counters.len()/idx len.
                unsafe {
                    (*counters.add(a)).update_premasked_target_row(*idxs.add(a), target, row);
                    (*counters.add(a + 1))
                        .update_premasked_target_row(*idxs.add(a + 1), target, row);
                    (*counters.add(a + 2))
                        .update_premasked_target_row(*idxs.add(a + 2), target, row);
                    (*counters.add(a + 3))
                        .update_premasked_target_row(*idxs.add(a + 3), target, row);
                }
                a += 4;
            }
            while a < n {
                unsafe {
                    (*counters.add(a)).update_premasked_target_row(*idxs.add(a), target, row);
                }
                a += 1;
            }
        }
        self.matchm.update_bit(bit);
        if self.indirect_on() {
            self.indirect.update_bit(bit);
        }
        if self.mix_end >= self.bias_pos {
            self.mixer.update_with(bit, &self.inputs[..self.mix_n]);
        } else {
            let end = ((self.mix_end + 3) & !3).min(self.bias_pos);
            self.mixer
                .update_with_bounded(bit, &self.inputs[..end], 256);
        }
        {
            let live = &self.live_preds[..self.n_live_preds];
            let preds = &mut self.preds;
            let mut chunks = live.chunks_exact(4);
            for chunk in &mut chunks {
                let e0 = chunk[0] as usize;
                let e1 = chunk[1] as usize;
                let e2 = chunk[2] as usize;
                let e3 = chunk[3] as usize;
                unsafe {
                    preds.get_unchecked_mut(e0).update_desc(bit, target);
                    preds.get_unchecked_mut(e1).update_desc(bit, target);
                    preds.get_unchecked_mut(e2).update_desc(bit, target);
                    preds.get_unchecked_mut(e3).update_desc(bit, target);
                }
            }
            for &e in chunks.remainder() {
                let e = e as usize;
                unsafe { preds.get_unchecked_mut(e) }.update_desc(bit, target);
            }
        }
        let raw_upd = self.raw_low_upd;
        if raw_upd < 0x20 {
            let pred_bit = (raw_upd >> 4) as u32;
            self.raw_low_cnt.update(
                (raw_upd & 0x0f) as usize,
                (pred_bit == bit) as u32,
            );
        }
        let r19 = self.r19_upd;
        if r19 < 0x20 {
            let pred_bit = (r19 >> 4) as u32;
            self.r19_cnt
                .update((r19 & 0x0f) as usize, (pred_bit == bit) as u32);
        }
        if crate::codec::is_flat_kind(self.config.kind) && self.flat_h03_active {
            let h = &mut self.flat_h03[self.flat_h03_key];
            if h[0] as u32 + h[1] as u32 >= 512 {
                h[0] >>= 1;
                h[1] >>= 1;
            }
            let idx = ((bit as u8) ^ self.flat_h03_j) as usize;
            h[idx] += 1;
        }
        if crate::codec::is_flat_kind(self.config.kind) {
            let fmask = self.flat_fmask;
            if fmask & 1 != 0 && self.flat_j01_upd_key != usize::MAX {
                let h = &mut self.flat_j01[self.flat_j01_upd_key];
                if h[0] as u32 + h[1] as u32 >= 1024 {
                    h[0] >>= 1;
                    h[1] >>= 1;
                }
                let idx = ((bit as u8) ^ self.flat_j01_upd_vbit) as usize;
                h[idx] = h[idx].saturating_add(1);
            }
            if fmask & 8 != 0 && self.flat_j04_key != usize::MAX {
                let p = self.flat_j04_p;
                let e = &mut self.flat_j04[self.flat_j04_key];
                let decay = flat_r(e[0], 64);
                e[0] = (e[0] - decay + 4096 * bit as i32 - p).clamp(-65536, 65536);
                e[1] = (e[1] + 1).min(65535);
            }
            if fmask & 0x4000 != 0 && self.flat_k10_upd_active {
                let b = self.flat_k10_upd_bucket as usize;
                let q = self.flat_k10_upd_q;
                let f = self.flat_k10_upd_f;
                let den = 4096 * (4 + self.flat_k10_upd_sq);
                let err = 4096 * bit as i32 - q;
                for i in 0..28 {
                    if f[i] == 0 {
                        continue;
                    }
                    let num = 16 * err * f[i];
                    let delta = flat_r(num, den);
                    let idx = b * 28 + i;
                    self.flat_k10_w[idx] =
                        (self.flat_k10_w[idx] + delta).clamp(-512, 512);
                }
                self.flat_k10_n[b] = self.flat_k10_n[b].saturating_add(1);
            }
        }
        self.prefix = (self.prefix << 1) | bit;
        self.bitpos += 1;
    }

    /// Record the joint plateau route for the current pixel's blue lane
    /// (channel 2) from the RGB shortcut state. Called for every red byte,
    /// including the fast copied-red bypass path.
    #[inline]
    pub fn set_flat_blue_route(&mut self, m: u8, copies: u8) {
        if !self.flat_v7 {
            return;
        }
        self.flat_blue_route = if m & 4 == 0 {
            0
        } else if copies & 4 != 0 {
            1
        } else {
            2
        };
    }

    /// Record the joint plateau route computed by the RGB shortcut state for
    /// the current pixel's red (channel 0) byte. Only revision-8 streams use
    /// this signal in prepared hashes and mixer selectors.
    #[inline]
    pub fn set_flat_route(&mut self, m: u8, copies: u8) {
        if self.flat_v7 && self.cur_c == 0 {
            self.flat_blue_route = if m & 4 == 0 {
                0
            } else if copies & 4 != 0 {
                1
            } else {
                2
            };
        }
        if !self.flat_v4 || self.cur_c != 0 || self.n_active_ctx != 4 {
            return;
        }
        let route = if m & 2 == 0 {
            0u8
        } else if copies & 2 != 0 {
            1
        } else {
            2
        };
        const ROUTE_SALT: [u32; 3] = [0, 0x9E37_79B1, 0x85EB_CA77];
        self.dense_hashes[3] ^= ROUTE_SALT[route as usize];
        if self.flat_v9 && route == 0 && self.flat_blue_route == 1 {
            // Blue-copy evidence for red mixer routing/orientation when the
            // green route is absent.
            let old = self.flat_sel2_code;
            if self.flat_orient != 0 {
                self.sel2_base -= self.flat_orient as usize * 16;
            }
            let new = match old {
                0 | 6 => 7u8,
                2 => 3u8,
                4 => 5u8,
                _ => old,
            };
            if new != old {
                let contrib = |code: u8| {
                    (((code >> 1) as usize * 8) + (code & 1) as usize) * 8
                };
                self.sel2_base = self.sel2_base - contrib(old) + contrib(new);
                self.flat_sel2_code = new;
            }
        } else if route != 0 {
            let old = self.flat_sel2_code;
            let new = if old == 0 {
                if self.flat_v7 && route == 2 { 3u8 } else { 7u8 }
            } else if self.flat_v7 && old == 1 && route == 1 {
                5u8
            } else {
                old
            };
            if new != old {
                let contrib = |code: u8| {
                    (((code >> 1) as usize * 8) + (code & 1) as usize) * 8
                };
                self.sel2_base = self.sel2_base - contrib(old) + contrib(new);
                self.flat_sel2_code = new;
            }
        }
    }

    /// Account for one byte bit that was coded without model prediction
    /// (version-19 shortcut). The normal model update is skipped, but the
    /// match model still consumes its predict/update pair, pending bit-only
    /// tags are invalidated, and the prefix/bitpos advance exactly once.
    #[inline]
    pub fn bypass_bit(&mut self, bit: u32) {
        let _ = self.matchm.predict_bit(self.bitpos, self.prefix);
        self.matchm.update_bit(bit);
        self.r19_upd = 0x20;
        self.raw_low_upd = 0x20;
        self.prefix = (self.prefix << 1) | bit;
        self.bitpos += 1;
    }

    /// Bypass all eight bits of a recovered byte.
    #[inline]
    pub fn bypass_byte(&mut self, byte: u8) {
        self.flat_rm_bypass = true;
        if !self.flat_v22 {
            self.matchm.bypass_byte_bits(byte);
        }
        self.r19_upd = 0x20;
        self.raw_low_upd = 0x20;
        self.prefix = 0x100 | byte as u32;
        self.bitpos = 8;
    }

    #[inline(always)]
    pub fn end_byte(&mut self, byte: u8) {
        if self.pred_compact {
            self.end_byte_flat_top5(byte);
        } else {
            self.end_byte_general(byte);
        }
    }

    /// Fast end-of-byte path for the fused flat-top5 encode loop.
    #[inline(always)]
    pub fn end_byte_fast(&mut self, byte: u8) {
        self.end_byte_flat_top5(byte);
    }
    #[inline(never)]
    fn end_byte_general(&mut self, byte: u8) {
        if crate::codec::is_flat_kind(self.config.kind) {
            let lane = self.cur_c.min(3) as usize;
            let b = byte as usize;
            let cnt = self.flat_block_hist[lane][b].saturating_add(1);
            self.flat_block_hist[lane][b] = cnt;
            self.flat_block_total[lane] = self.flat_block_total[lane].saturating_add(1);
            if cnt > self.flat_block_mode_cnt[lane] {
                self.flat_block_mode_cnt[lane] = cnt;
                self.flat_block_mode[lane] = byte;
            }
            if self.flat_g22_active {
                let k = self.flat_g22_key as usize;
                let s = self.flat_g22[k];
                let delta = (byte as i32 - self.flat_g22_m).clamp(-4, 4);
                self.flat_g22[k] = s + delta - flat_r(s, 32);
            }
            if self.flat_g08_active {
                let idx = self.flat_g08_idx;
                let key = self.flat_g08_key;
                let e = &mut self.flat_g08[idx];
                if e.valid && e.tag == key && e.byte == byte {
                    e.conf = e.conf.saturating_add(1).min(3);
                } else {
                    *e = FlatCtxEntry {
                        tag: key,
                        byte,
                        conf: 1,
                        valid: true,
                    };
                }
            }
            if self.flat_g21_active {
                let b = self.flat_g21_bucket as usize;
                let cands = self.flat_g21_cands;
                for k in 0..6 {
                    let bits = 8 - ((cands[k] ^ byte).leading_zeros() as u32);
                    let l = self.flat_g21_loss[b][k];
                    self.flat_g21_loss[b][k] = l + 32 * bits - l / 16;
                }
                self.flat_g21_count[b] = self.flat_g21_count[b].saturating_add(1).min(8);
            }
            if self.flat_h01_key != usize::MAX {
                let e = byte as i32 - self.flat_h01_center;
                let e = if lane == 1 { e } else { flat_s(e) };
                if e.abs() <= 3 && !(self.flat_h01_exit && e == 0) {
                    let h = &mut self.flat_h01[self.flat_h01_key];
                    if h[7] >= 128 {
                        h[7] = 0;
                        for j in 0..7 {
                            h[j] >>= 1;
                            h[7] += h[j];
                        }
                    }
                    h[(e + 3) as usize] += 1;
                    h[7] += 1;
                }
            }
            if (self.pred_mask >> 30) & 1 != 0 {
                if lane < 2 {
                    self.flat_h02_dg[lane] = byte;
                }
            if lane == 2 && !self.channel_planar && self.layout_channels >= 3 {
                let g = self.flat_h02_dg[1] as i32;
                let col = [
                    flat_b(g + self.flat_h02_dg[0] as i32),
                    g,
                    flat_b(byte as i32 + g),
                ];
                for j in 0..3 {
                    let e = col[j] - self.flat_h02_m[j];
                    if self.flat_h02_key[j] != usize::MAX && e.abs() <= 2 {
                        let h = &mut self.flat_h02_hist[self.flat_h02_key[j]];
                        if h[5] >= 128 {
                            h[5] = 0;
                            for k in 0..5 {
                                h[k] >>= 1;
                                h[5] += h[k];
                            }
                        }
                        h[(e + 2) as usize] += 1;
                        h[5] += 1;
                    }
                }
            }
            }
            if self.flat_fmask & 16 != 0 && self.flat_j05_active {
                if !(self.flat_j05_exit && byte == self.flat_j05_lraw) {
                    let m = self.flat_j05_m as usize;
                    let target_lift = if lane == 1 {
                        byte as i32
                    } else {
                        self.flat_j05_l32 + flat_s(byte as i32 - self.flat_j05_l32)
                    };
                    let levels = &self.flat_j05_levels;
                    let class = if target_lift < levels[0] {
                        0usize
                    } else if target_lift > levels[m - 1] {
                        2 * m
                    } else {
                        let mut found = 0usize;
                        for k in 0..m {
                            if target_lift == levels[k] {
                                found = 2 * k + 1;
                                break;
                            }
                            if k + 1 < m
                                && target_lift > levels[k]
                                && target_lift < levels[k + 1]
                            {
                                found = 2 * k + 2;
                                break;
                            }
                        }
                        found
                    };
                    let h = &mut self.flat_j05[self.flat_j05_key];
                    let mut total = 0u32;
                    for k in 0..13 {
                        total += h[k] as u32;
                    }
                    if total >= 256 {
                        for k in 0..13 {
                            h[k] >>= 1;
                        }
                    }
                    h[class] = h[class].saturating_add(1);
                }
            }
            if self.flat_fmask & 0x1000 != 0 && self.flat_k08_valid {
                let mut label = 5usize;
                for k in 0..self.flat_k08_distinct as usize {
                    if self.flat_k08_reps[k] == byte {
                        label = k;
                        break;
                    }
                }
                let e = &mut self.flat_k08[self.flat_k08_index];
                if e.tag != self.flat_k08_tag {
                    e.tag = self.flat_k08_tag;
                    e.counts = [0; 6];
                }
                e.counts[label] = e.counts[label].saturating_add(1);
            }
        }
        if self.tuning.format_version >= 18 && self.r21_w > 0 {
            let lane = self.cur_c as usize;
            let x = self.cur_x as usize;
            if lane < self.r21_ch && x < self.r21_w {
                self.r21_row[lane * self.r21_w + x] = byte;
            }
            if self.r21_cand_valid {
                let idx = (self.r21_cand_tmod as usize) * 4 + self.r21_cand_lane as usize;
                let chit = (self.r21_cand_byte == byte) as u32;
                let mhit = (self.med_cur == byte) as u32;
                self.r21_hit[idx] = (self.r21_hit[idx] << 1) | chit;
                self.r21_med_mask[idx] = (self.r21_med_mask[idx] << 1) | mhit;
                let miss = (self.r21_cand_byte != byte) as u32;
                let lane = self.r21_cand_lane as usize;
                let t = self.r21_cand_t as usize;
                let w = self.r21_w;
                let base = lane * w;
                self.r22_pt_mask[base + t] = (self.r22_pt_mask[base + t] << 1) | miss;
                if self.r22_pt_cnt[base + t] < 32 {
                    self.r22_pt_cnt[base + t] += 1;
                }
                const OFF: [usize; 5] = [0, 0, 4, 12, 28];
                const MODS: [usize; 5] = [0, 4, 8, 16, 32];
                let fbase = lane * 60;
                for k in 1..5usize {
                    let idx2 = fbase + OFF[k] + (t % MODS[k]);
                    self.r22_fold_mask[idx2] =
                        (self.r22_fold_mask[idx2] << 1) | miss;
                    if self.r22_fold_cnt[idx2] < 32 {
                        self.r22_fold_cnt[idx2] += 1;
                    }
                }
                let slot = (self.r22_trial_n[lane] as usize) & 63;
                for k in 0..5usize {
                    let target = if miss != 0 { 256i32 } else { 0i32 };
                    let diff = self.r22_p8[k] as i32 - target;
                    let sq = (diff * diff) as u32;
                    let ridx = (lane * 5 + k) * 64 + slot;
                    let old = self.r22_sq_ring[ridx];
                    self.r22_sq_ring[ridx] = sq;
                    self.r22_sq_sum[lane][k] =
                        self.r22_sq_sum[lane][k] + sq as u64 - old as u64;
                }
                self.r22_trial_n[lane] = self.r22_trial_n[lane].wrapping_add(1);
                if self.r23_active {
                    let ridx = (((self.r21_cand_t as usize & 7) * 4
                        + self.r23_lane as usize)
                        * 2)
                        + self.r23_class as usize;
                    let eh = (self.r23_pred == byte) as u16;
                    let ph = (self.r23_base == byte) as u16;
                    self.r23_ext_mask[ridx] = (self.r23_ext_mask[ridx] << 1) | eh;
                    self.r23_p1_mask[ridx] = (self.r23_p1_mask[ridx] << 1) | ph;
                    if self.r23_trials[ridx] < 16 {
                        self.r23_trials[ridx] += 1;
                    }
                    self.r23_active = false;
                }
                let t = self.r21_cand_t as usize;
                if t < self.r21_w {
                    let lane = self.r21_cand_lane as usize;
                    let err = byte.wrapping_sub(self.r21_cand_byte);
                    let bin = ((err as u32) >> 4) as usize & 15;
                    let pos = (self.r24_pos[lane] as usize) & 63;
                    if self.r24_n[lane] >= 64 {
                        let old = self.r24_ring[lane * 64 + pos];
                        let obin = ((old as u32) >> 4) as usize & 15;
                        self.r24_hist[lane][obin] =
                            self.r24_hist[lane][obin].saturating_sub(1);
                        if old & 15 == 0 {
                            self.r24_mult[lane] =
                                self.r24_mult[lane].saturating_sub(1);
                        }
                    } else {
                        self.r24_n[lane] += 1;
                    }
                    self.r24_ring[lane * 64 + pos] = err;
                    self.r24_hist[lane][bin] += 1;
                    if err & 15 == 0 {
                        self.r24_mult[lane] += 1;
                    }
                    self.r24_pos[lane] = ((pos + 1) & 63) as u8;
                }
                let cc = self.r21_cand_lane as usize;
                if cc < 3 {
                    self.r26_pix_miss[cc] = self.r21_cand_byte != byte;
                }
                if self.r26_cur_trial {
                    let ridx = self.r26_cur_idx as usize;
                    let hit = (self.r21_cand_byte == byte) as u32;
                    self.r26_mask[ridx] = (self.r26_mask[ridx] << 1) | hit;
                    if self.r26_trials[ridx] < 32 {
                        self.r26_trials[ridx] += 1;
                    }
                    self.r26_cur_trial = false;
                }
                self.r21_cand_valid = false;
            }
            if lane + 1 == self.r21_ch && x + 1 == self.r21_w {
                let y = self.cur_y as usize;
                self.r21_finish_row(y);
            }
        }
        if self.tuning.format_version >= 18 {
            self.r9_finish_byte(byte);
        }
        if self.tuning.format_version >= 18 && self.r11v_short_trial {
            let lane = self.r11v_short_lane as usize;
            let bucket = self.r11v_short_bucket as usize;
            if lane < 4 && bucket < 2 {
                let hit = self.r11v_short_ok && self.r11v_short_pred == byte;
                let med = self.r11v_short_med == byte;
                self.r11v_short_hit[lane][bucket] =
                    (self.r11v_short_hit[lane][bucket] << 1) | hit as u32;
                self.r11v_short_med_mask[lane][bucket] =
                    (self.r11v_short_med_mask[lane][bucket] << 1) | med as u32;
            }
            self.r11v_short_trial = false;
        }
        if self.tuning.format_version >= 18 && self.r11v_trial {
            let lane = self.r11v_lane as usize;
            let bucket = self.r11v_bucket as usize;
            if lane < 4 && bucket < 2 {
                let hit = self.r11v_cur_ok && self.r11v_cur_pred == byte;
                let med = self.r11v_cur_med == byte;
                self.r11v_hit[lane][bucket] =
                    (self.r11v_hit[lane][bucket] << 1) | hit as u32;
                self.r11v_med[lane][bucket] =
                    (self.r11v_med[lane][bucket] << 1) | med as u32;
            }
            if lane < 4 {
                let low_hit = self.r11v_cur_ok
                    && ((self.r11v_cur_pred ^ byte) & 7) == 0;
                let full_hit = self.r11v_cur_ok && self.r11v_cur_pred == byte;
                self.r17v_low[lane] =
                    (self.r17v_low[lane] << 1) | low_hit as u64;
                self.r17v_full[lane] =
                    (self.r17v_full[lane] << 1) | full_hit as u64;
                if self.r17v_n[lane] < 64 {
                    self.r17v_n[lane] += 1;
                }
            }
            if self.r20v_row_recovered && self.r11v_cur_ok {
                let hit = (self.r11v_cur_pred == byte) as u32;
                self.r20v_mask = (self.r20v_mask << 1) | hit;
                if self.r20v_n < 32 {
                    self.r20v_n += 1;
                }
            }
            self.r11v_trial = false;
        }
        if self.tuning.format_version >= 17 {
            if !crate::codec::is_flat_kind(self.config.kind)
                && !self.r16_ring.is_empty()
                && (self.cur_c as usize) < 4
            {
                let lane = self.cur_c as usize;
                let v = byte.wrapping_sub(self.r16_cur_u);
                self.r16_tick = self.r16_tick.wrapping_add(1);
                let tick = self.r16_tick;
                let pos = self.r16_pos[lane] as usize & 31;
                let n = self.r16_n[lane];
                let old = self.r16_ring[lane * 32 + pos];
                let removed = n >= 32;
                let stat = &mut self.r16_stat[lane];
                if removed {
                    let e = &mut stat[old as usize];
                    let cnt = ((*e >> 32) as u16).saturating_sub(1) as u64;
                    *e = (cnt << 32) | (*e & 0xffff_ffff);
                }
                let e = &mut stat[v as usize];
                let cnt = ((*e >> 32) as u16).saturating_add(1) as u64;
                *e = (cnt << 32) | tick as u64;
                self.r16_ring[lane * 32 + pos] = v;
                self.r16_pos[lane] = ((pos + 1) & 31) as u8;
                if n < 32 {
                    self.r16_n[lane] = n + 1;
                }
                let mode = self.r16_mode[lane];
                let recompute = n == 0 || (removed && old == mode && old != v);
                if recompute {
                    let mut best = 0u64;
                    let mut bestv = mode;
                    for (bin, &x) in stat.iter().enumerate() {
                        if x > best {
                            best = x;
                            bestv = bin as u8;
                        }
                    }
                    self.r16_mode[lane] = bestv;
                } else if v != mode {
                    if stat[v as usize] > stat[mode as usize] {
                        self.r16_mode[lane] = v;
                    }
                }
            }
            if self.r11_cur_ok {
                let cx = self.cur_x as usize;
                let cc = (self.cur_c as usize).min(3);
                let idx = cx * 4 + cc;
                let hit = (self.r11_cur_pred == byte) as u8;
                if let Some(m) = self.r11_hit_mask.get_mut(idx) {
                    *m = (*m << 1) | hit;
                }
                if (self.r11_cur_pred ^ byte) & 0xf == 0 {
                    self.r11_row_res_bits |= 1 << cc;
                }
            }
            if self.cur_c == 2 && self.r11_row_active {
                let cx = self.cur_x as usize;
                let all = (self.r11_row_res_bits & 0x7) == 0x7;
                let mut unlock = false;
                if let Some(m) = self.r11_res_mask.get_mut(cx) {
                    *m = (*m << 1) | all as u8;
                    if m.count_ones() <= 6 {
                        unlock = true;
                    }
                }
                if unlock {
                    if let Some(q) = self.r11_lock_q.get_mut(cx) {
                        *q = 0;
                    }
                    if let Some(p) = self.r11_prev_q.get_mut(cx) {
                        *p = 0;
                    }
                    let hb = cx * 4;
                    for k in 0..4 {
                        if let Some(m) = self.r11_hit_mask.get_mut(hb + k) {
                            *m = 0;
                        }
                    }
                    for k in 0..2 {
                        if let Some(m) = self.r18_raw_mask.get_mut(cx * 2 + k) {
                            *m = 0;
                        }
                        if let Some(m) = self.r18_win_mask.get_mut(cx * 2 + k) {
                            *m = 0;
                        }
                    }
                    for k in 0..4 {
                        if let Some(m) = self.r20_mask.get_mut(cx * 4 + k) {
                            *m = 0;
                        }
                        if let Some(m) = self.r17_maj_mask.get_mut(cx * 4 + k) {
                            *m = 0;
                        }
                        if let Some(m) = self.r17_copy_mask.get_mut(cx * 4 + k) {
                            *m = 0;
                        }
                    }
                    if let Some(m) = self.r19_res_mask.get_mut(cx) {
                        *m = 0;
                    }
                }
            }
            if self.cur_c == 2 && self.r11_row_active {
                let cx = self.cur_x as usize;
                let all = (self.r11_row_res_bits & 0x7) == 0x7;
                if let Some(m) = self.r19_res_mask.get_mut(cx) {
                    if all {
                        *m = (*m << 1) | 1;
                    } else {
                        *m = 0;
                    }
                }
            }
            if self.r17_cur_ok && self.r11_cur_ok {
                let cx = self.cur_x as usize;
                let cc = (self.cur_c as usize).min(3);
                let idx = cx * 4 + cc;
                let mh = (self.r17_cur_maj == byte) as u16;
                let ch = (self.r11_cur_pred == byte) as u16;
                if let Some(m) = self.r17_maj_mask.get_mut(idx) {
                    *m = (*m << 1) | mh;
                }
                if let Some(m) = self.r17_copy_mask.get_mut(idx) {
                    *m = (*m << 1) | ch;
                }
            }
            if self.r18_cur_ok {
                let cx = self.cur_x as usize;
                let cc = self.cur_c as usize;
                let lane = if cc == 1 { 0usize } else { 1usize };
                let actual_raw = self.r18_cur_pc.wrapping_add(byte);
                let raw_ok = actual_raw == self.r18_cur_raw;
                let stored_ok =
                    self.r11_cur_ok && self.r11_cur_pred == byte;
                let win = raw_ok && self.r11_cur_ok && !stored_ok;
                let idx = cx * 2 + lane;
                if let Some(m) = self.r18_raw_mask.get_mut(idx) {
                    *m = ((*m << 1) | raw_ok as u16) & 0xffff;
                }
                if let Some(m) = self.r18_win_mask.get_mut(idx) {
                    *m = ((*m << 1) | win as u16) & 0xffff;
                }
            }
            if self.r16_cur_ok && self.r11_cur_ok {
                let lane = (self.cur_c as usize).min(3);
                let lh = (self.r16_cur_lift == byte) as u32;
                let ch = (self.r11_cur_pred == byte) as u32;
                self.r16_lift_mask[lane] = (self.r16_lift_mask[lane] << 1) | lh;
                self.r16_copy_mask[lane] = (self.r16_copy_mask[lane] << 1) | ch;
                if self.r16_trials[lane] < 32 {
                    self.r16_trials[lane] += 1;
                }
            }
            if self.r11_cur_ok {
                let cx = self.cur_x as usize;
                let cc = (self.cur_c as usize).min(3);
                let hit = (self.r11_cur_pred == byte) as u16;
                if let Some(m) = self.r20_mask.get_mut(cx * 4 + cc) {
                    if hit != 0 {
                        *m = (*m << 1) | 1;
                    } else {
                        *m = 0;
                    }
                }
            }
        }
        if self.tuning.format_version >= 12 {
            if self.r32_obs {
                let lane = self.r32_lane as usize;
                let bucket = self.r32_bucket as usize;
                let actual = if self.config.lifted_rgb {
                    byte.wrapping_add(self.r32_pc)
                } else {
                    byte
                };
                let diff = actual.wrapping_sub(self.r32_t) as u8;
                let signed = if diff > 127 {
                    diff as i32 - 256
                } else {
                    diff as i32
                };
                let cat = match signed {
                    -8 => 0,
                    -4 => 1,
                    0 => 2,
                    4 => 3,
                    8 => 4,
                    _ => 5,
                };
                let med_ok = self.med_cur == byte;
                self.r32_cnt[lane][bucket].observe(cat, med_ok);
                self.r32_obs = false;
            }
            if self.r31_obs {
                let lane = self.r31_lane as usize;
                let actual_raw = if self.config.lifted_rgb {
                    byte.wrapping_add(self.r31_pc)
                } else {
                    byte
                };
                let actual_h = actual_raw.wrapping_sub(self.r31_raw_l);
                if self.cur_x & 7 == 0 {
                    self.r31_sum[lane] = [0; 3];
                }
                for k in 0..3usize {
                    let d = (actual_h.wrapping_sub(self.r31_h[k]) as i8).unsigned_abs() as u16;
                    self.r31_sum[lane][k] += d.min(12);
                }
                let hit = self.r31_pred == byte;
                let med_ok = self.med_cur == byte;
                self.r31_cand_mask[lane] =
                    (self.r31_cand_mask[lane] << 1) | hit as u16;
                self.r31_med_mask[lane] =
                    (self.r31_med_mask[lane] << 1) | med_ok as u16;
                if self.r31_n[lane] < 16 {
                    self.r31_n[lane] += 1;
                }
                self.r31_obs = false;
            }
            if self.ref_valid {
                let delta = byte.wrapping_sub(self.ref_byte);
                self.dc[self.ch].push(delta);
            }
            if self.tuning.format_version >= 13 && self.ref25_valid {
                self.dc25_latest[self.ch] = byte.wrapping_sub(self.ref25_byte);
            }
            if self.tuning.format_version >= 14 {
                let c = self.ch.min(3);
                let med_match = self.med_cur == byte;
                let cand_match = self.v30_cur_ok && self.v30_cur == byte;
                self.v30_cert[c].observe(cand_match, med_match);
                let cand31_match = self.v31_cur_ok && self.v31_cur == byte;
                self.v31_cert[c].observe(cand31_match, med_match);
                if self.tuning.format_version >= 16 {
                    if self.v33_partner_ok {
                        let idx = self.cur_x as usize * 4 + (self.cur_c as usize).min(3);
                        let matched = self.v33_partner == byte;
                        if let Some(st) = self.col_partner.get_mut(idx) {
                            if matched {
                                st.support = (st.support + 1).min(15);
                            } else {
                                st.support = st.support.saturating_sub(1);
                            }
                        }
                    }
                    if self.v33_cur_ok || self.v33_partner_ok {
                        let pred = if self.v33_cur_ok {
                            self.v33_cur
                        } else {
                            self.v33_partner
                        };
                        let hit = (byte.wrapping_sub(pred) & 7) == 0;
                        let idx = self.cur_x as usize * 4 + (self.cur_c as usize).min(3);
                        if let Some(st) = self.col_partner.get_mut(idx) {
                            st.residue_mask = (st.residue_mask << 1) | hit as u16;
                        }
                    }
                    if self.v33_cur_ok {
                        let cand33_match = self.v33_cur == byte;
                        self.v33_cert[c].observe(cand33_match, med_match);
                    }
                } else if self.v33_cur_ok {
                    let cand33_match = self.v33_cur == byte;
                    self.v33_cert[c].observe(cand33_match, med_match);
                }
            }
            if self.tuning.format_version >= 17 && self.raw_h_lane < 2 {
                let lane = self.raw_h_lane as usize;
                let actual_raw = byte.wrapping_add(self.raw_h_pc[lane]);
                let hit = actual_raw == self.raw_h_raw[lane];
                let med_hit = self.med_cur == byte;
                self.raw_h_mask[lane] = (self.raw_h_mask[lane] << 1) | hit as u16;
                self.raw_h_med[lane] = (self.raw_h_med[lane] << 1) | med_hit as u16;
                let err = actual_raw.wrapping_sub(self.raw_h_raw[lane]);
                let bin = match err {
                    0 => 1,
                    1 => 2,
                    255 => 0,
                    _ => 3,
                };
                let h = &mut self.raw_sr_hist[lane];
                h[bin] += 1;
                if h.iter().map(|&v| v as u32).sum::<u32>() >= 128 {
                    for v in h.iter_mut() {
                        *v >>= 1;
                    }
                }
                let shift = if lane == 0 { 0 } else { 16 };
                let s_l = ((self.src_cache.l >> shift) & 0xff) as u8;
                let step = actual_raw.wrapping_sub(s_l) & 3;
                let parity = (self.cur_x & 1) as usize;
                if step == self.lowstep_res[lane][parity]
                    && self.lowstep_run[lane][parity] > 0
                {
                    if self.lowstep_run[lane][parity] < 16 {
                        self.lowstep_run[lane][parity] += 1;
                    }
                } else {
                    self.lowstep_res[lane][parity] = step as u8;
                    self.lowstep_run[lane][parity] = 1;
                }
                self.raw_h_lane = 2;
            }
            if self.tuning.format_version >= 17 {
                if self.r30_valid {
                    let lane = self.r30_lane as usize;
                    let shift = if lane == 0 { 0 } else { 16 };
                    let actual_raw = byte.wrapping_add(self.r30_pc);
                    let s_l = ((self.src_cache.l >> shift) & 0xff) as u8;
                    let h = actual_raw.wrapping_sub(s_l);
                    if h == 0 || h == 1 {
                        if self.r30_run[lane] < 255 {
                            self.r30_run[lane] += 1;
                        }
                    } else {
                        self.r30_run[lane] = 0;
                        self.r30_armed[lane] = false;
                    }
                    let med_hit = self.med_cur == byte;
                    self.r30_med[lane] =
                        (self.r30_med[lane] << 1) | med_hit as u16;
                    if self.r30_trials[lane] < 16 {
                        self.r30_trials[lane] += 1;
                    }
                    self.r30_valid = false;
                }
                if self.r28_valid {
                    let lane = self.r28_lane as usize;
                    let actual_raw = byte.wrapping_add(self.r28_pc);
                    let shift = if lane == 0 { 0 } else { 16 };
                    let s_u = ((self.src_cache.u >> shift) & 0xff) as u8;
                    let v = actual_raw.wrapping_sub(s_u);
                    let col_idx = self.r28_col;
                    let top4_hit = self.r28_cols.get(col_idx).is_some_and(|col| {
                        col.leaders.iter().any(|&l| l == v)
                    });
                    if let Some(col) = self.r28_cols.get_mut(col_idx) {
                        col.ring[col.pos as usize] = v;
                        col.pos = (col.pos + 1) & 63;
                        col.samples += 1;
                        if col.samples % 16 == 0 {
                            let mut counts = [0u16; 256];
                            for &val in col.ring.iter() {
                                counts[val as usize] += 1;
                            }
                            let mut leaders = [0u8; 4];
                            let mut best = [0u16; 4];
                            for (val, &n) in counts.iter().enumerate() {
                                if n == 0 {
                                    continue;
                                }
                                let mut pos = 4usize;
                                for k in 0..4 {
                                    if n > best[k] {
                                        pos = k;
                                        break;
                                    }
                                }
                                if pos < 4 {
                                    for k in (pos + 1..4).rev() {
                                        best[k] = best[k - 1];
                                        leaders[k] = leaders[k - 1];
                                    }
                                    best[pos] = n;
                                    leaders[pos] = val as u8;
                                }
                            }
                            col.leaders = leaders;
                            let mut counts = [0u8; 4];
                            for k in 0..4 {
                                counts[k] = best[k].min(64) as u8;
                            }
                            col.counts = counts;
                            col.cover = best
                                .iter()
                                .map(|&v| v as u32)
                                .sum::<u32>()
                                .min(64) as u8;
                        }
                    }
                    if self.r28_pred_ok {
                        let hit = top4_hit;
                        let med_hit = self.med_cur == byte;
                        self.r28_mask[lane] = (self.r28_mask[lane] << 1) | hit as u32;
                        self.r28_med[lane] = (self.r28_med[lane] << 1) | med_hit as u32;
                        if self.r28_trials[lane] < 32 {
                            self.r28_trials[lane] += 1;
                        }
                        self.r28_pred_ok = false;
                    }
                    self.r28_valid = false;
                }
                if self.r26_ok {
                    let hit = (byte & 3) == self.r26_pred;
                    self.g_suf_mask = (self.g_suf_mask << 1) | hit as u32;
                    if self.g_suf_trials < 32 {
                        self.g_suf_trials += 1;
                    }
                    self.r26_ok = false;
                }
                if self.config.lifted_rgb
                    && !self.channel_planar
                    && self.ch.min(3) == 1
                {
                    if self.cur_x == 0 {
                        self.g_last_step = 0;
                    } else {
                        let g_l = ((self.src_cache.l >> 8) & 0xff) as u8;
                        let full = byte.wrapping_sub(g_l);
                        self.g_last_step = full;
                        let step = full & 3;
                        if step == self.g_res_step && self.g_res_run > 0 {
                            if self.g_res_run < 255 {
                                self.g_res_run += 1;
                            }
                        } else {
                            self.g_res_step = step;
                            self.g_res_run = 1;
                            self.g_suf_mask = 0;
                            self.g_suf_trials = 0;
                        }
                    }
                }
            }
            if self.tuning.format_version >= 17 && self.raw_2r_lane < 2 {
                let lane = self.raw_2r_lane as usize;
                let exact = self.raw_2r_pred == byte;
                let near = (self.raw_2r_pred.wrapping_sub(byte) as i8).unsigned_abs() <= 1;
                let med_hit = self.med_cur == byte;
                self.raw_2r_mask[lane] = (self.raw_2r_mask[lane] << 1) | exact as u32;
                self.raw_2r_near[lane] = (self.raw_2r_near[lane] << 1) | near as u32;
                self.raw_2r_med[lane] = (self.raw_2r_med[lane] << 1) | med_hit as u32;
                if self.raw_2r_trials[lane] < 24 {
                    self.raw_2r_trials[lane] += 1;
                }
                self.raw_2r_lane = 2;
            }
            if self.tuning.format_version >= 16 && self.raw_low_lane < 2 {
                let lane = self.raw_low_lane as usize;
                let s = byte.wrapping_add(self.raw_low_pc);
                if self.cur_x == 0 {
                    self.raw_low_mask[lane] = 0;
                    self.raw_low_nz[lane] = 0;
                    self.raw_low_prev[lane] = s;
                    if self.tuning.format_version >= 17 {
                        if self.cur_y == 0 {
                            self.r50_v_mask[lane] = 0;
                            self.r50_one_mask[lane] = 0;
                            self.r50_med_mask[lane] = 0;
                        } else {
                            let raw_u = if self.cur_c == 1 {
                                (self.src_cache.u & 0xff) as u32
                            } else {
                                ((self.src_cache.u >> 16) & 0xff) as u32
                            };
                            let v = (s as u32).wrapping_sub(raw_u) & 0xff;
                            let valid = v <= 1;
                            self.r50_v_mask[lane] =
                                (self.r50_v_mask[lane] << 1) | valid as u32;
                            self.r50_one_mask[lane] = (self.r50_one_mask[lane] << 1)
                                | ((v == 1) as u32);
                            self.r50_med_mask[lane] = (self.r50_med_mask[lane] << 1)
                                | ((self.med_cur == byte) as u32);
                        }
                    }
                } else {
                    let d = s.wrapping_sub(self.raw_low_prev[lane]);
                    let success = d & 0x3f == 0;
                    self.raw_low_mask[lane] =
                        (self.raw_low_mask[lane] << 1) | (success as u8);
                    self.raw_low_nz[lane] =
                        (self.raw_low_nz[lane] << 1) | ((d != 0) as u8);
                    self.raw_row_mask[lane] =
                        (self.raw_row_mask[lane] << 1) | (success as u32);
                    self.raw_row_nz[lane] =
                        (self.raw_row_nz[lane] << 1) | ((d != 0) as u32);
                    if self.raw_row_cnt[lane] < 32 {
                        self.raw_row_cnt[lane] += 1;
                    }
                    if self.raw_carry[lane] {
                        if success {
                            if self.raw_fresh_n[lane] == 0 {
                                self.raw_fresh_s[lane] = s;
                                self.raw_fresh_n[lane] = 1;
                            } else if self.raw_fresh_n[lane] == 1
                                && s != self.raw_fresh_s[lane]
                            {
                                self.raw_fresh_n[lane] = 2;
                            }
                        } else {
                            self.raw_carry[lane] = false;
                            self.raw_fresh_n[lane] = 0;
                        }
                    }
                    self.raw_low_prev[lane] = s;
                    if self.tuning.format_version >= 17 {
                        let cnt = self.r49_cur_cnt[lane] as usize;
                        if cnt == 0 {
                            self.r49_cur_first[lane] = d;
                            self.r49_cur_change[lane] = false;
                            self.r49_cur_or[lane] = 0;
                        } else if d != self.r49_cur_first[lane] {
                            self.r49_cur_change[lane] = true;
                        }
                        self.r49_cur_or[lane] |= d;
                        if cnt == 7 {
                            self.r49_last_or[lane] = self.r49_cur_or[lane];
                            self.r49_last_first[lane] = self.r49_cur_first[lane];
                            self.r49_last_change[lane] = self.r49_cur_change[lane];
                            self.r49_have[lane] = true;
                            self.r49_cur_or[lane] = 0;
                            self.r49_cur_cnt[lane] = 0;
                            self.r49_cur_change[lane] = false;
                        } else {
                            self.r49_cur_cnt[lane] = cnt as u8 + 1;
                        }
                        if self.r49_k != 0 {
                            let mask = ((1u16 << self.r49_k) - 1) as u8;
                            let cand_ok = (self.r49_pred ^ byte) & mask == 0;
                            let med_ok = (self.med_cur ^ byte) & mask == 0;
                            self.r49_cand[lane] =
                                (self.r49_cand[lane] << 1) | cand_ok as u16;
                            self.r49_med[lane] = (self.r49_med[lane] << 1) | med_ok as u16;
                            if self.r49_n[lane] < 16 {
                                self.r49_n[lane] += 1;
                            }
                        }
                    }
                    if self.tuning.format_version >= 17 {
                        if self.cur_y == 0 {
                            self.r50_v_mask[lane] = 0;
                            self.r50_one_mask[lane] = 0;
                            self.r50_med_mask[lane] = 0;
                        } else {
                            let raw_u = if self.cur_c == 1 {
                                (self.src_cache.u & 0xff) as u32
                            } else {
                                ((self.src_cache.u >> 16) & 0xff) as u32
                            };
                            let v = (s as u32).wrapping_sub(raw_u) & 0xff;
                            let valid = v <= 1;
                            self.r50_v_mask[lane] =
                                (self.r50_v_mask[lane] << 1) | valid as u32;
                            self.r50_one_mask[lane] =
                                (self.r50_one_mask[lane] << 1) | ((v == 1) as u32);
                            self.r50_med_mask[lane] = (self.r50_med_mask[lane] << 1)
                                | ((self.med_cur == byte) as u32);
                        }
                    }
                }
                self.raw_low_lane = 2;
                self.raw_low_armed = false;
            }
            self.pending_byte = byte;
            self.pending_x = self.cur_x;
            self.pending_y = self.cur_y;
            self.pending_c = self.cur_c;
            self.has_pending = true;
            if self.tuning.format_version >= 14
                && !crate::codec::is_flat_kind(self.config.kind)
            {
                let c = self.ch;
                self.cert[c].push(byte == self.cert_pred, byte == self.cert_med);
            }
            if self.tuning.format_version >= 15 {
                if self.src_cur_ok {
                    let c = self.ch;
                    let med_match = self.med_cur == byte;
                    self.src_cert[c].observe(self.src_cur == byte, med_match);
                }
                if self.tuning.format_version >= 16 && self.r13_cur_ok {
                    let c = self.ch;
                    let med_match = self.med_cur == byte;
                    self.r13_cert[c].observe(self.r13_cur == byte, med_match);
                }
                if self.tuning.format_version >= 16 && self.r14_cur_ok {
                    let c = self.ch;
                    let med_match = self.med_cur == byte;
                    self.r14_cert[c].observe(self.r14_cur == byte, med_match);
                    if self.src_cur_ok {
                        self.r14_old_cert[c]
                            .observe(self.src_cur == byte, med_match);
                    }
                }
                if self.slope_cur_ok {
                    let c = self.ch;
                    let med_match = self.med_cur == byte;
                    self.slope_cert[c].observe(self.slope_cur == byte, med_match);
                }
                if self.tuning.format_version >= 16 && self.smooth_cur_ok {
                    let c = self.ch;
                    let cand_near =
                        (self.smooth_cur.wrapping_sub(byte) as i8).unsigned_abs() <= 1;
                    let med_near =
                        (self.med_cur.wrapping_sub(byte) as i8).unsigned_abs() <= 1;
                    self.smooth_cert[c].observe(cand_near, med_near);
                }
            }
            if self.tuning.format_version >= 16 && self.dir_cur_ok {
                let ci = self.ch.min(3);
                let miss = (self.dir_cur != byte) as u8;
                self.dir_mask[ci] = ((self.dir_mask[ci] << 1) | miss) & 0xf;
                if self.dir_mask[ci].count_ones() >= 3 {
                    self.dir_enabled[ci] = false;
                }
                self.dir_cur_ok = false;
            }
            if self.tuning.format_version >= 17
                && self.config.lifted_rgb
                && self.layout_channels >= 3
            {
                let cur_c = self.cur_c as usize;
                if cur_c < 4 {
                    self.rlane_stored[cur_c] = byte;
                }
                if cur_c == 1 {
                    let g = byte;
                    let actual_r = self.rlane_stored[0].wrapping_add(g);
                    for (lane, actual) in [(0usize, actual_r), (1usize, g)] {
                        if self.rlane_ok[lane] {
                            let miss = (self.rlane_pred[lane] != actual) as u8;
                            self.rlane_miss[lane] =
                                (self.rlane_miss[lane] << 1) | miss;
                            if self.rlane_miss[lane].count_ones() >= 3 {
                                self.rlane_active[lane] = false;
                            }
                        }
                    }
                } else if cur_c == 2 {
                    let actual_b = byte.wrapping_add(self.rlane_stored[1]);
                    if self.rlane_ok[2] {
                        let miss = (self.rlane_pred[2] != actual_b) as u8;
                        self.rlane_miss[2] = (self.rlane_miss[2] << 1) | miss;
                        if self.rlane_miss[2].count_ones() >= 3 {
                            self.rlane_active[2] = false;
                        }
                    }
                }
            }
            if self.tuning.format_version >= 17 && self.dir2_cur_ok {
                let hit = self.dir2_cur == byte;
                if !hit {
                    self.dir2_col_miss = true;
                }
                let ci = self.ch.min(3);
                let off = byte.wrapping_sub(self.r05_cur_src);
                if self.r05_recent_n[ci] > 0 && off == self.r05_recent[ci] {
                    if self.r05_recent_n[ci] < u16::MAX {
                        self.r05_recent_n[ci] += 1;
                    }
                } else {
                    self.r05_recent[ci] = off;
                    self.r05_recent_n[ci] = 1;
                }
                if self.r05_recent_n[ci] == 12
                    && (self.r05_stable[ci] != self.r05_recent[ci]
                        || self.r05_stable_seen[ci] == 0)
                {
                    self.r05_stable[ci] = self.r05_recent[ci];
                    self.r05_stable_seen[ci] = 11;
                }
                if self.r05_stable_seen[ci] > 0 && off == self.r05_stable[ci] {
                    if self.r05_stable_seen[ci] < u16::MAX {
                        self.r05_stable_seen[ci] += 1;
                    }
                    self.r05_diff_prev[ci] = false;
                    self.r05_until[ci] = 0;
                } else if !self.r05_diff_prev[ci] {
                    self.r05_diff_prev[ci] = true;
                    if self.r05_stable_seen[ci] >= 16 {
                        self.r05_until[ci] = self.cur_x.saturating_add(13);
                    }
                }
                self.r08_mask24[ci] =
                    ((self.r08_mask24[ci] << 1) | hit as u32) & 0x00ff_ffff;
                self.r08_mask32[ci] = (self.r08_mask32[ci] << 1) | hit as u32;
                if hit {
                    if self.r08_streak[ci] < 32 {
                        self.r08_streak[ci] += 1;
                    }
                } else {
                    self.r08_streak[ci] = 0;
                    self.r08_bias[ci] = 0;
                }
                if self.r08_streak[ci] >= 8 {
                    if self.r08_mask32[ci] == 0xffff_ffff {
                        self.r08_bias[ci] = 1408;
                    } else if self.r08_mask24[ci].count_ones() >= 23 {
                        self.r08_bias[ci] = 896;
                    }
                }
                self.dir2_cur_ok = false;
                let nch = self.layout_channels as usize;
                if nch > 0 && self.cur_c as usize + 1 == nch {
                    if self.dir2_col_miss {
                        self.dir2_miss = self.dir2_miss.saturating_add(1);
                        if self.dir2_miss >= 3 {
                            self.dir2_active = false;
                        }
                    } else {
                        self.dir2_miss = 0;
                    }
                    self.dir2_col_miss = false;
                }
            }
            if self.tuning.format_version >= 16 {
                if self.seg_pred_ok {
                    let c = self.ch.min(3);
                    let hit = self.seg_pred == byte;
                    self.seg_hits[c] = (self.seg_hits[c] << 1) | hit as u8;
                    if !hit {
                        self.seg_active[c] = false;
                    }
                    if c == 1 {
                        self.g_ptr_valid = hit;
                        if hit {
                            self.g_ptr_src = self.seg_src[1];
                        }
                    }
                    self.seg_pred_ok = false;
                } else if self.ch.min(3) == 1 {
                    self.g_ptr_valid = false;
                }
                if self.trans_pred_ok {
                    let c = self.ch.min(3);
                    if self.trans_pred != byte {
                        self.trans_active[c] = false;
                    }
                    self.trans_pred_ok = false;
                }
                if self.trans_ins_ok {
                    let old = self.trans_old_tag;
                    let new = self.trans_new_tag;
                    if old != 0 && new != 0 {
                        let bin = (old.wrapping_mul(0x9e37_79b1) >> 21) as usize;
                        let e = &mut self.trans_entry[bin];
                        if e.key == old {
                            if e.succ_tag == new {
                                e.support = (e.support + 1).min(3);
                                e.succ_ptr = self.trans_abs;
                            } else {
                                e.succ_tag = new;
                                e.succ_ptr = self.trans_abs;
                                e.support = 1;
                            }
                        } else {
                            *e = TransEntry {
                                key: old,
                                succ_tag: new,
                                succ_ptr: self.trans_abs,
                                support: 1,
                            };
                        }
                    }
                    if self.trans_prev_idx < self.prev_tag.len() {
                        self.prev_tag[self.trans_prev_idx] = new;
                    }
                    self.trans_ins_ok = false;
                }
                if self.seg_ins_ok {
                    let tag = self.seg_ins_tag;
                    let bin = (tag.wrapping_mul(0x9e37_79b1) >> 20) as usize;
                    self.seg_entry[bin] = SegEntry {
                        tag,
                        src: self.seg_abs,
                    };
                    self.seg_ins_ok = false;
                }
                if self.short_pred_ok {
                    let c = self.ch.min(3);
                    let hit = self.short_pred == byte;
                    self.short_hits[c] = (self.short_hits[c] << 1) | hit as u32;
                    if self.short_trials[c] < 32 {
                        self.short_trials[c] += 1;
                    }
                    self.short_pred_ok = false;
                }
                if self.short_ins_ok {
                    let tag = self.short_ins_tag;
                    let bin = (tag.wrapping_mul(0x9e37_79b1) >> 21) as usize;
                    self.short_entry[bin] = SegEntry {
                        tag,
                        src: self.short_abs,
                    };
                    self.short_ins_ok = false;
                }
                if self.cur_x & 15 == 15 {
                    self.seg_active[self.ch.min(3)] = false;
                }
            }
            if self.tuning.format_version >= 15 && (self.r21_valid || self.r29_valid != 0) {
                let idx = self.r21_idx as usize;
                let base = idx * 4;
                let actual = byte;
                if self.r21_valid {
                    self.r21_mask[base] =
                        (self.r21_mask[base] << 1) | (self.r21_cand[0] == actual) as u8;
                    self.r21_mask[base + 1] = (self.r21_mask[base + 1] << 1)
                        | (self.r21_cand[1] == actual) as u8;
                    self.r21_med[idx] =
                        (self.r21_med[idx] << 1) | (self.med_cur == actual) as u8;
                    self.r21_valid = false;
                }
                if self.r29_valid != 0 {
                    if self.r29_valid & 1 != 0 {
                        self.r21_mask[base + 2] = (self.r21_mask[base + 2] << 1)
                            | (self.r29_cand[0] == actual) as u8;
                    }
                    if self.r29_valid & 2 != 0 {
                        self.r21_mask[base + 3] = (self.r21_mask[base + 3] << 1)
                            | (self.r29_cand[1] == actual) as u8;
                    }
                    self.r29_med[idx] =
                        (self.r29_med[idx] << 1) | (self.med_cur == actual) as u8;
                    self.r29_valid = 0;
                }
            }
        } else if self.ref_valid && self.config.dc_mode != 0 {
            let delta = byte.wrapping_sub(self.ref_byte);
            self.dc[self.ch].push(delta);
        }
        self.matchm.end_byte(byte);
        if self.indirect_on() {
            self.indirect.end_byte(byte);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::ImageData;

    #[test]
    fn r21_diagonal_mask_selection_and_bounds() {
        let mut img = ImageData {
            width: 8,
            height: 4,
            channels: 3,
            bits: 8,
            samples: vec![0; 8 * 4 * 3],
        };
        // Channel 1 at (3,2): L=10, ul=20, lul=5, u=7, ur=9.
        let mut set = |x: usize, y: usize, c: usize, v: u16| {
            img.samples[(y * 8 + x) * 3 + c] = v;
        };
        set(2, 2, 1, 10);
        set(2, 1, 1, 20);
        set(1, 1, 1, 5);
        set(3, 1, 1, 7);
        set(4, 1, 1, 9);
        let tuning = Tuning {
            format_version: 15,
            ..Tuning::default()
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            img.samples.len(),
            tuning,
            ModelConfig::default(),
        );
        m.configure_layout(8, 3, false);
        let idx = ((3 & 2047) * 4 + 1) as usize;
        let base = idx * 4;
        // Both signs have 7/8 hits; ties prefer the negative sign: 10+20-5=25.
        m.r21_mask[base] = 0b0111_1111;
        m.r21_mask[base + 1] = 0b0111_1111;
        m.start_byte(&img, 3, 2, 1, 0);
        assert!(m.preds[28].valid);
        assert_eq!(m.preds[28].pred, 25);
        // Positive sign with strictly more hits wins: 10+9-7=12.
        m.preds[28].reset();
        m.r21_mask[base + 1] = 0xff;
        m.start_byte(&img, 3, 2, 1, 0);
        assert!(m.preds[28].valid);
        assert_eq!(m.preds[28].pred, 12);
        // Three MED hits over the last eight samples disqualify both signs.
        m.r21_med[idx] = 0b0000_0111;
        m.start_byte(&img, 3, 2, 1, 0);
        assert!(!m.preds[28].valid);
        // Borders abstain: x<2 and x+1==width.
        m.r21_med[idx] = 0;
        m.start_byte(&img, 1, 2, 1, 0);
        assert!(!m.preds[28].valid);
        m.start_byte(&img, 7, 2, 1, 0);
        assert!(!m.preds[28].valid);
        // end_byte shifts decoded outcomes into the rolling masks.
        m.r21_mask[base] = 0;
        m.r21_mask[base + 1] = 0;
        m.r21_med[idx] = 0;
        // Candidate plus hit (byte 12), negative miss.
        m.start_byte(&img, 3, 2, 1, 0);
        for b in (0..8).rev() {
            let bit = (12u8 >> b) & 1;
            let _ = m.predict();
            m.update(bit as u32);
        }
        m.end_byte(12);
        assert_eq!(m.r21_mask[base], 0);
        assert_eq!(m.r21_mask[base + 1], 1);
        // MED at (3,2): l=10,u=7,ul=20 -> min(l,u)=7 (not 12).
        assert_eq!(m.r21_med[idx], 0);
    }

    #[test]
    fn r29_vertical_up_candidates_and_borders() {
        let mut img = ImageData {
            width: 8,
            height: 4,
            channels: 3,
            bits: 8,
            samples: vec![0; 8 * 4 * 3],
        };
        fn set(img: &mut ImageData, x: usize, y: usize, c: usize, v: u16) {
            img.samples[(y * 8 + x) * 3 + c] = v;
        }
        // Current (3,2) c=1: U=7, ul=20, uul=5 -> V- = 22; ur=9, nne=3 -> V+ = 13.
        set(&mut img, 3, 1, 1, 7);
        set(&mut img, 2, 1, 1, 20);
        set(&mut img, 2, 0, 1, 5);
        set(&mut img, 4, 1, 1, 9);
        set(&mut img, 4, 0, 1, 3);
        let tuning = Tuning {
            format_version: 15,
            ..Tuning::default()
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            img.samples.len(),
            tuning,
            ModelConfig::default(),
        );
        m.configure_layout(8, 3, false);
        let idx = ((3 & 2047) * 4 + 1) as usize;
        // Both V signs 8/8; tie prefers negative: U + V- = 22.
        m.r21_mask[idx * 4 + 2] = 0xff;
        m.r21_mask[idx * 4 + 3] = 0xff;
        m.start_byte(&img, 3, 2, 1, 0);
        assert!(m.preds[28].valid);
        assert_eq!(m.preds[28].pred, 22);
        // Positive with more hits wins: 13.
        m.r21_mask[idx * 4 + 2] = 0x7f;
        m.start_byte(&img, 3, 2, 1, 0);
        assert!(m.preds[28].valid);
        assert_eq!(m.preds[28].pred, 13);
        // Three MED hits disqualify V; zero H masks leave slot 28 invalid.
        m.r29_med[idx] = 0b0000_0111;
        m.start_byte(&img, 3, 2, 1, 0);
        assert!(!m.preds[28].valid);
        // Border x=0: only V+ is valid (no wrap).
        m.r29_med[idx] = 0;
        let idx0 = 1usize; // x=0, c=1
        set(&mut img, 0, 1, 1, 4);
        set(&mut img, 1, 1, 1, 6);
        set(&mut img, 1, 0, 1, 2);
        m.r21_mask[idx0 * 4 + 2] = 0xff;
        m.r21_mask[idx0 * 4 + 3] = 0xff;
        m.start_byte(&img, 0, 2, 1, 0);
        assert_eq!(m.r21_mask[idx0 * 4 + 2].count_ones(), 8);
        // Only plus lane is proposed; after end_byte only plus shifts.
        assert!(m.preds[28].valid);
        assert_eq!(m.preds[28].pred, (4 + 6 - 2) & 0xff);
        // Border x=7: only V- valid.
        let idx7 = (7 * 4 + 1) as usize;
        set(&mut img, 6, 1, 1, 9);
        set(&mut img, 6, 0, 1, 1);
        set(&mut img, 7, 1, 1, 3);
        m.r21_mask[idx7 * 4 + 2] = 0xff;
        m.r21_mask[idx7 * 4 + 3] = 0xff;
        m.start_byte(&img, 7, 2, 1, 0);
        assert!(m.preds[28].valid);
        assert_eq!(m.preds[28].pred, (3 + 9 - 1) & 0xff);
        assert_eq!(m.r21_mask[idx7 * 4 + 3].count_ones(), 8);
    }

    #[test]
    fn r24_tile_rotation_both_signs_and_partial_span() {
        let (w, h, ch) = (70usize, 3usize, 2usize);
        let mut img = ImageData {
            width: w as u32,
            height: h as u32,
            channels: ch as u8,
            bits: 8,
            samples: vec![0; w * h * ch],
        };
        let mut set = |x: usize, y: usize, c: usize, v: u8| {
            img.samples[(y * w + x) * ch + c] = v as u16;
        };
        // Span 0 (64 samples): row0 arbitrary; row1 uses a +19 rotated H for
        // channel 0 and a -19 (45) rotated H for channel 1.
        let mut row0 = [0u8; 64];
        for i in 0..64 {
            row0[i] = ((i * 7 + 13) % 97) as u8;
        }
        let mut h = [0u8; 64];
        let mut last = row0[63];
        for i in 0..64 {
            h[i] = row0[i].wrapping_sub(last);
            last = row0[i];
        }
        for c in 0..2usize {
            for i in 0..64 {
                set(i, 0, c, row0[i]);
            }
            let shift = if c == 0 { 19usize } else { 45usize };
            let mut row1 = [0u8; 64];
            row1[0] = 5;
            for i in 1..64 {
                let hi = h[(i + shift) % 64];
                row1[i] = row1[i - 1].wrapping_add(hi);
            }
            for i in 0..64 {
                set(i, 1, c, row1[i]);
            }
        }
        // Partial final span (length 6 < 8) must abstain.
        for c in 0..2usize {
            for x in 64..70 {
                set(x, 0, c, (x as u8).wrapping_mul(3));
                set(x, 1, c, (x as u8).wrapping_mul(5));
            }
        }
        let tuning = Tuning {
            format_version: 15,
            ..Tuning::default()
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            img.samples.len(),
            tuning,
            ModelConfig::default(),
        );
        m.configure_layout(w, ch, false);
        m.search_shift_reference(&img, w, 2);
        assert_eq!(m.tile_rot[0 * 2 + 0], 19);
        assert_eq!(m.tile_rot[1 * 2 + 0], -19);
        assert_eq!(m.tile_rot[0 * 2 + 1], i8::MIN);
        assert_eq!(m.tile_rot[1 * 2 + 1], i8::MIN);
    }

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
                    let img = ImageData {
                        width: w,
                        height: h,
                        channels: ch,
                        bits: 8,
                        samples,
                    };
                    let f = Frame::new(&img);
                    for y in 0..h as usize {
                        for x in 0..w as usize {
                            for c in 0..ch as usize {
                                let slow = f.neighbours_generic(x as isize, y as isize, c);
                                if x >= 4 && y >= 4 && x + 2 < w as usize {
                                    let fast = f.neighbours_interior(x, y, c);
                                    assert_eq!(fast, slow, "w={w} h={h} ch={ch} x={x} y={y} c={c}");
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
        // Row 4, column 4 is the first sample with all neighbours in range.
        let (x, y, w) = (4usize, 4usize, 7usize);
        assert!(x >= 4 && y >= 4 && x + 2 < w);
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
    fn raw_lift_reconstruction_and_channel_order() {
        // Diff lift stores R-G, G, B-G, A; alpha context terms must read
        // only already-decoded c1/c2 and reconstruct raw B mod 256.
        let r = 220u32;
        let g = 50u32;
        let b = 17u32;
        let a = 199u32;
        let s0 = r.wrapping_sub(g) & 0xff;
        let s2 = b.wrapping_sub(g) & 0xff;
        assert_eq!(s0.wrapping_add(g) & 0xff, r);
        assert_eq!(s2.wrapping_add(g) & 0xff, b);
        // At c=3 alpha, c0..c2 are decoded before the alpha byte.
        let decoded = [s0, g, s2, 0];
        let raw_b = decoded[2].wrapping_add(decoded[1]) & 0xff;
        assert_eq!(raw_b, b);
        // Alpha itself is stored raw; left raw A is available from channel 3.
        assert_eq!(a & 0xff, 199);
    }

    #[test]
    fn direct_order_indices_are_unique() {
        // Order 0: (channel, prefix) -> 1024 slots.
        let mut seen0 = vec![false; 1 << 10];
        for c in 0..4u32 {
            for prefix in 0..256u32 {
                let idx = (((c << 8) | prefix) as usize) & ((1 << 10) - 1);
                assert!(!seen0[idx], "order-0 collision at c={c} prefix={prefix}");
                seen0[idx] = true;
            }
        }
        assert!(seen0.iter().all(|&s| s));

        // Order 1: (channel, prefix, left byte) -> 262,144 slots.
        let mut seen1 = vec![false; 1 << 18];
        for c in 0..4u32 {
            for prefix in 0..256u32 {
                for l in 0..256u32 {
                    let idx = ((c << 16) | (prefix << 8) | l) as usize;
                    assert!(idx < (1 << 18));
                    assert!(
                        !seen1[idx],
                        "order-1 collision at c={c} prefix={prefix} l={l}"
                    );
                    seen1[idx] = true;
                }
            }
        }
        assert!(seen1.iter().all(|&s| s));
    }

    #[test]
    fn rescue_activates_at_every_bit_position() {
        for bitpos in 0..8u32 {
            let mut e = PredExpert::new();
            e.set(0b1010_1010);
            let expected = (1u32 << bitpos) | (0b1010_1010u32 >> (8 - bitpos));
            let prefix = expected ^ 1;
            let first = e.predict(bitpos, prefix, true).expect("rescue emits");
            for _ in 0..200 {
                e.update(1);
            }
            let later = e.predict(bitpos, prefix, true).unwrap();
            assert!(later > first, "bit {bitpos}: {later} <= {first}");
        }
    }

    #[test]
    fn rescue_is_disabled_for_v8() {
        let mut e = PredExpert::new();
        e.set(0b0000_0000);
        assert!(e.predict(4, 0b1_1111, false).is_none());
        assert!(e.predict(4, 0b1_1111, true).is_some());
    }

    #[test]
    fn conf_path_is_unchanged_when_prefix_matches() {
        let mut e = PredExpert::new();
        e.set(0b1111_0000);
        let p = e.predict(3, 0b1_111, true).expect("prefix matches");
        let before = p;
        e.update(1);
        let after = e.predict(3, 0b1_111, true).unwrap();
        assert!(after > before, "agreement should raise the confidence");
    }

    #[test]
    fn reference_dc_tracks_latest_and_newest_mode() {
        let mut dc = ReferenceDc::new();
        // 0/255 wrap is just a modular byte: the latest delta wins.
        dc.push(255);
        assert_eq!(dc.latest, 255);
        assert_eq!(dc.mode, 255);
        dc.push(1);
        dc.push(1);
        assert_eq!(dc.latest, 1);
        assert_eq!(dc.mode, 1);
        // Eight unique values, then a tie must go to the newest.
        let mut dc = ReferenceDc::new();
        for d in 0..8u8 {
            dc.push(d);
        }
        assert_eq!(dc.latest, 7);
        assert_eq!(dc.mode, 7);
        // Repeating an old value ties it with the newest: newest still wins.
        dc.push(7);
        dc.push(3);
        assert_eq!(dc.mode, 3);
        // Dropping the mode's sample rebuilds the histogram over the ring.
        for d in [9u8, 9, 9, 9, 9, 9, 9] {
            dc.push(d);
        }
        assert_eq!(dc.mode, 9);
        assert_eq!(dc.latest, 9);
        dc.reset();
        assert_eq!(dc.latest, 0);
        assert_eq!(dc.mode, 0);
        assert_eq!(dc.mode_count, 0);
    }
    #[test]
    fn reference_dc_generation_reset_wraps_and_clears_bins() {
        let mut dc = ReferenceDc::new();
        dc.gen_mode = true;
        // 65,535 resets wrap the u16 generation counter once.
        for _ in 0..65_535 {
            dc.reset();
        }
        for d in [7u8, 7, 7] {
            dc.push(d);
        }
        assert_eq!(dc.latest, 7);
        assert_eq!(dc.mode, 7);
        assert_eq!(dc.bin(7), 3);
        assert_eq!(dc.bin(8), 0);
        dc.reset();
        assert_eq!(dc.latest, 0);
        assert_eq!(dc.mode, 0);
        assert_eq!(dc.bin(7), 0);
        dc.push(9);
        assert_eq!(dc.mode, 9);
        assert_eq!(dc.bin(9), 1);
    }

    #[test]
    fn cert16_offers_thresholds() {
        let mut c = Cert16Offers::default();
        // 10 hits with 6 MED hits: margin four arms after 16 offers.
        for i in 0..16 {
            c.observe(i < 10, i < 6);
        }
        assert!(c.armed);
        // A lower hit rate (9/16) disarms immediately.
        c.observe(false, false);
        assert!(!c.armed);
        // 10 hits but only a margin of three against MED does not arm.
        let mut c = Cert16Offers::default();
        for i in 0..16 {
            c.observe(i < 10, i < 7);
        }
        assert!(!c.armed);
        // Sliding the oldest pair out turns that into 10 hits vs 6 MED hits.
        c.observe(true, false);
        assert!(c.armed);
    }

    #[test]
    fn r35_column_lag_first_copy_and_plane_reset() {
        for channels in 1..=4usize {
            let w = 4usize;
            let h = 5usize;
            let mut samples = vec![0u16; w * h * channels];
            let val = |x: usize, y: usize, c: usize| -> u16 {
                ((x * 17 + y * 23 + c * 51) & 0xff) as u16
            };
            for y in 0..h {
                for x in 0..w {
                    for c in 0..channels {
                        samples[(y * w + x) * channels + c] = val(x, y, c);
                    }
                }
            }
            let img = ImageData {
                width: w as u32,
                height: h as u32,
                channels: channels as u8,
                bits: 8,
                samples,
            };
            let tuning = Tuning {
                format_version: 15,
                ..Tuning::default()
            };
            let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
                img.samples.len(),
                tuning,
                ModelConfig::default(),
            );
            m.configure_layout(w, channels, false);
            for c in 0..channels {
                m.v33_cert[c].armed = true;
                m.start_byte(&img, 0, 0, c, 0);
                assert!(!m.v33_cert[c].armed, "reset per plane ch={channels} c={c}");
                // First copy of the vertical-difference triple abstains.
                m.start_byte(&img, 1, 4, c, 0);
                assert!(!m.v33_cur_ok, "first-copy abstention ch={channels} c={c}");
                // The next column with the same triple proposes U+V(x',y).
                m.start_byte(&img, 2, 4, c, 0);
                assert!(m.v33_cur_ok, "second-copy hit ch={channels} c={c}");
                let expected = val(2, 4, c) as u8;
                assert_eq!(m.v33_cur, expected, "prediction ch={channels} c={c}");
            }
        }
    }

    #[test]
    fn r11_column_partner_seed_support_and_offer() {
        let (w, h) = (3usize, 17usize);
        let base = |y: usize| ((y * 37) & 0xff) as u16;
        let col1 = |y: usize| -> u16 {
            let off = if y >= 13 {
                110u16
            } else if y >= 4 {
                50u16
            } else {
                0u16
            };
            (base(y) + off) & 0xff
        };
        let mut samples = vec![0u16; w * h];
        for y in 0..h {
            samples[y * w] = base(y);
            samples[y * w + 1] = col1(y);
            samples[y * w + 2] = base(y);
        }
        let img = ImageData {
            width: w as u32,
            height: h as u32,
            channels: 1,
            bits: 8,
            samples,
        };
        let tuning = Tuning {
            format_version: 16,
            ..Tuning::default()
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            img.samples.len(),
            tuning,
            ModelConfig::default(),
        );
        m.configure_layout(w, 1, false);
        m.v33_cert[0].armed = true;
        let mut supports = Vec::new();
        for y in 4..=16usize {
            m.start_byte(&img, 0, y, 0, 0);
            m.start_byte(&img, 1, y, 0, 0);
            let actual = col1(y) as u8;
            if y == 4 {
                assert!(m.v33_cur_ok, "x'=0 tag hit must seed partner dist");
                assert!(m.v33_partner_ok);
            }
            if y == 14 {
                assert!(!m.v33_cur_ok, "tag miss at support four");
                assert!(m.v33_partner_ok);
                assert!(!m.preds[33].valid, "support<5 must not offer slot 33");
            }
            if y == 15 {
                assert!(!m.v33_cur_ok, "tag miss at support five");
                assert!(m.v33_partner_ok);
                assert!(m.preds[33].valid, "support>=5 offers through tag miss");
            }
            m.end_byte(actual);
            supports.push(m.col_partner[1 * 4].support);
        }
        // y4 wrong (seed stays 0), y5..y7 tag misses with support 0,
        // y8 first correct seeds support 1, then rises to 5, y13 wrong
        // decrements, y14/y15 tag misses increment.
        assert_eq!(&supports[..4], &[0, 0, 0, 0]);
        assert_eq!(supports[4], 1);
        assert_eq!(&supports[5..10], &[2, 3, 4, 5, 4]);
        assert_eq!(&supports[10..], &[5, 6, 7]);

        // Replace at zero: a stale distance is replaced by the verified tag.
        m.col_partner[1 * 4] = PartnerState {
            dist: 63,
            support: 0,
            residue_mask: 0,
        };
        m.start_byte(&img, 0, 4, 0, 0);
        m.start_byte(&img, 1, 4, 0, 0);
        assert_eq!(m.col_partner[1 * 4].dist, 1);

        // Legacy v15 keeps excluding column zero as a partner.
        let old = Tuning {
            format_version: 15,
            ..Tuning::default()
        };
        let mut mo = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            img.samples.len(),
            old,
            ModelConfig::default(),
        );
        mo.configure_layout(w, 1, false);
        mo.start_byte(&img, 0, 4, 0, 0);
        mo.start_byte(&img, 1, 4, 0, 0);
        assert!(!mo.v33_cur_ok);
    }

    #[test]
    fn cert_wrapping_vertical_exhaustive() {
        for u in 0..256i32 {
            for uu in 0..256i32 {
                let wrapping = (2 * u - uu) & 255;
                let additive = (u + (u.wrapping_sub(uu))) & 255;
                assert_eq!(wrapping, additive, "u={u} uu={uu}");
            }
        }
        assert_eq!((2 * 0 - 255) & 255, 1);
        assert_eq!((2 * 255 - 0) & 255, 254);
    }

    #[test]
    fn shift_reference_fused_matches_expected_rows() {
        for &w in &[15usize, 16, 4096, 4097] {
            let h = 8usize;
            let ch = 4usize;
            let mut samples = vec![0u16; w * h * ch];
            for c in 0..ch {
                let mut seed = 0x1234_5678u32.wrapping_add((c as u32).wrapping_mul(0x9e37_79b9));
                let mut pattern = vec![0u8; w];
                for p in pattern.iter_mut() {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *p = seed as u8;
                }
                for y in 1..h {
                    for x in 0..w {
                        let idx = (y * w + x) * ch + c;
                        let prev = ((y - 1) * w + x) * ch + c;
                        let add = pattern[(x + y) % w] as u16;
                        samples[idx] = samples[prev].wrapping_add(add) & 0xff;
                    }
                }
            }
            let img = ImageData {
                width: w as u32,
                height: h as u32,
                channels: ch as u8,
                bits: 8,
                samples,
            };
            let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
                1024,
                Tuning::level(2),
                ModelConfig::default(),
            );
            for c in 0..ch {
                for k in 0..4 {
                    m.row_best[c][k] = LagScore {
                        lag: k as u8 + 1,
                        num: 1,
                        n: 1,
                    };
                }
            }
            m.search_shift_reference(&img, w, 7);
            for c in 0..ch {
                assert_eq!(m.v30_q[c], 1, "w={w} c={c}");
                assert_eq!(m.v30_dx[c], 1, "w={w} c={c}");
                assert_eq!(m.v30_off[c], 1, "w={w} c={c}");
                assert_eq!(m.v30_inc_q[c], 1, "w={w} c={c}");
                assert_eq!(m.v30_inc_dx[c], 1, "w={w} c={c}");
                assert_eq!(m.v30_inc_cost[c], 0, "w={w} c={c}");
                assert_eq!(m.v31_q[c], 1, "w={w} c={c}");
                assert_eq!(m.v31_s[c], 1, "w={w} c={c}");
                assert_eq!(m.v31_off[c], 1, "w={w} c={c}");
                assert_eq!(m.v31_inc_q[c], 1, "w={w} c={c}");
                assert_eq!(m.v31_inc_s[c], 1, "w={w} c={c}");
                assert_eq!(m.v31_inc_cost[c], 0, "w={w} c={c}");
            }
        }
    }

    #[test]
    fn rescue_hash_factor_matches_mix2() {
        for pred in 0..=255u8 {
            let mut old = PredExpert::new();
            old.set(pred as u32);
            let mut new = PredExpert::new();
            new.set(pred as u32);
            for bitpos in 0..8u32 {
                for prefix in (1u32 << bitpos)..(1u32 << (bitpos + 1)) {
                    let want = old.predict(bitpos, prefix, true).expect("valid expert");
                    let rescue_b = prefix
                        .wrapping_mul(257)
                        .wrapping_mul(0x85EB_CA77);
                    let got = new.predict_rescue_hashed(
                        bitpos,
                        prefix ^ (1u32 << bitpos),
                        8 - bitpos,
                        rescue_b,
                        bitpos.wrapping_mul(0x9E37_79B1),
                    );
                    assert_eq!(
                        new.pred_mul9,
                        (pred as u32).wrapping_mul(9).wrapping_mul(0x9E37_79B1)
                    );
                    assert_eq!(got, want, "pred={pred} bitpos={bitpos} prefix={prefix}");
                    let a = pred as u32 * 9 + bitpos;
                    assert_eq!(
                        mix2_prehashed(a, rescue_b),
                        mix2(a, prefix.wrapping_mul(257))
                    );
                }
            }
        }
    }

    #[test]
    fn live_predictor_list_alternates_and_clears_inputs() {
        let w = 4usize;
        let h = 4usize;
        let img = ImageData {
            width: w as u32,
            height: h as u32,
            channels: 1,
            bits: 8,
            samples: (0..(w * h) as u16).map(|v| v * 13).collect(),
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            1024,
            Tuning::level(2),
            ModelConfig::default(),
        );
        m.v30_q[0] = 1;
        m.v30_off[0] = 0;
        m.v31_q[0] = 1;
        m.v31_off[0] = 0;
        let patterns = [
            [false, false, false],
            [true, false, false],
            [false, true, false],
            [false, false, true],
            [true, false, true],
            [false, true, true],
            [true, true, false],
            [true, true, true],
            [false, false, false],
            [true, true, true],
        ];
        for (step, pat) in patterns.into_iter().enumerate() {
            m.v30_cert[0].armed = pat[0];
            m.v31_cert[0].armed = pat[1];
            m.cert[0].armed = pat[2];
            let x = 1usize;
            let y = 1usize;
            let c = 0usize;
            m.start_byte(&img, x, y, c, 0);
            let expected_live: Vec<u8> = (0..m.n_preds)
                .filter(|&e| m.preds[e].valid)
                .map(|e| e as u8)
                .collect();
            assert_eq!(
                &m.live_preds[..m.n_live_preds],
                expected_live.as_slice(),
                "step {step}"
            );
            assert!(m.preds[30].valid == pat[0]);
            assert!(m.preds[31].valid == pat[1]);
            assert!(m.preds[32].valid == pat[2]);
            for e in 0..m.n_preds {
                // Live slots are overwritten by predict; every invalid slot
                // must already be zero after start_byte.
                if !m.preds[e].valid {
                    assert_eq!(
                        m.inputs[m.pred_base + e], 0,
                        "stale input step {step} e={e}"
                    );
                }
            }
            m.predict();
            let bitpos = m.bitpos;
            let prefix = m.prefix;
            let rescue_b = prefix.wrapping_mul(257).wrapping_mul(0x85EB_CA77);
            let pred_base = m.pred_base;
            let mut expected_inputs = Vec::with_capacity(m.n_preds);
            for e in 0..m.n_preds {
                if m.preds[e].valid {
                    let p = m.preds[e].predict_rescue_hashed(
                        bitpos,
                        prefix ^ (1u32 << bitpos),
                        8 - bitpos,
                        rescue_b,
                        bitpos.wrapping_mul(0x9E37_79B1),
                    );
                    let s = m.stretch_tbl[p as usize] as i32;
                    expected_inputs.push((pred_base + e, s));
                } else {
                    expected_inputs.push((pred_base + e, 0));
                }
            }
            for (slot, want) in expected_inputs {
                assert_eq!(m.inputs[slot], want, "input step {step} slot {slot}");
            }
            m.update(0);
            m.end_byte(img.samples[y * w + x] as u8);
        }
    }

    #[test]
    fn unrolled_expert_prediction_matches_reference_for_all_live_counts() {
        type TestModel = Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>;
        let perm: Vec<u8> = (0..N_PRED_EXPERTS_V14)
            .map(|k| ((k * 13 + 5) % N_PRED_EXPERTS_V14) as u8)
            .collect();
        for n in 0..=N_PRED_EXPERTS_V14 {
            let chosen = &perm[..n];
            let mut a = TestModel::new_with(1024, Tuning::level(2), ModelConfig::default());
            let mut b = TestModel::new_with(1024, Tuning::level(2), ModelConfig::default());
            for (i, &e) in chosen.iter().enumerate() {
                let pred = ((e as u32 * 37 + i as u32 * 11 + 3) & 255) as u32;
                a.preds[e as usize].set(pred);
                b.preds[e as usize].set(pred);
            }
            for (i, &e) in chosen.iter().enumerate() {
                a.live_preds[i] = e;
                b.live_preds[i] = e;
            }
            a.n_live_preds = n;
            b.n_live_preds = n;
            let bitpos = 3u32;
            let prefix = 8 | ((n as u32 * 5 + 1) & 7);
            a.bitpos = bitpos;
            a.prefix = prefix;
            b.bitpos = bitpos;
            b.prefix = prefix;
            a.predict();
            let rescue_b = prefix.wrapping_mul(257).wrapping_mul(0x85EB_CA77);
            let bit_mul = bitpos.wrapping_mul(0x9E37_79B1);
            for &e in chosen {
                let e = e as usize;
                let p = b.preds[e].predict_rescue_hashed(
                    bitpos,
                    prefix ^ (1u32 << bitpos),
                    8 - bitpos,
                    rescue_b,
                    bit_mul,
                );
                b.inputs[b.pred_base + e] = b.stretch_tbl[p as usize] as i32;
            }
            for e in 0..N_PRED_EXPERTS_V14 {
                assert_eq!(a.preds[e].valid, b.preds[e].valid, "n={n} e={e}");
                assert_eq!(a.preds[e].mode, b.preds[e].mode, "n={n} e={e}");
                assert_eq!(a.preds[e].idx, b.preds[e].idx, "n={n} e={e}");
                assert_eq!(a.preds[e].rescue_idx, b.preds[e].rescue_idx, "n={n} e={e}");
                assert_eq!(a.preds[e].pbit, b.preds[e].pbit, "n={n} e={e}");
                assert_eq!(a.preds[e].desc, b.preds[e].desc, "n={n} e={e} desc");
                assert_eq!(
                    a.inputs[a.pred_base + e],
                    b.inputs[b.pred_base + e],
                    "n={n} e={e}"
                );
            }
        }
    }

    #[test]
    fn r47_v31_prefix_incumbent_outside_shortlist() {
        type TestModel = Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>;
        let w = 32usize;
        let h = 8usize;
        let base: Vec<u16> = (0..w).map(|x| (x * 7) as u16).collect();
        let make_img = |flip: bool| {
            let mut samples = Vec::with_capacity(w * h);
            for y in 0..h {
                for x in 0..w {
                    samples.push(base[x].wrapping_mul(y as u16) & 0xff);
                }
            }
            if flip {
                samples[(h - 2) * w] = samples[(h - 2) * w].wrapping_add(1) & 0xff;
                samples[(h - 2) * w + 1] =
                    samples[(h - 2) * w + 1].wrapping_add(1) & 0xff;
            }
            ImageData {
                width: w as u32,
                height: h as u32,
                channels: 1,
                bits: 8,
                samples,
            }
        };
        // Candidate q=2, s=0 is exact; incumbent q=1 is outside row_best.
        let img = make_img(false);
        let mut m = TestModel::new_with(1024, Tuning::level(2), ModelConfig::default());
        m.row_best[0][0] = LagScore { lag: 2, num: 1, n: 1 };
        m.v31_q[0] = 1;
        m.v31_s[0] = 0;
        m.v31_off[0] = 0;
        m.v31_inc_q[0] = 1;
        m.v31_inc_s[0] = 0;
        m.v31_inc_cost[0] = 0;
        m.start_byte(&img, 16, h - 1, 0, 0);
        assert_eq!(m.v31_q[0], 2);
        assert_eq!(m.v31_s[0], 0);
        assert_eq!(m.v31_off[0], 0);
        // Two mismatches (both halves differ): no accepted candidate, state
        // stays unchanged even though the incumbent is outside the shortlist.
        let img = make_img(true);
        let mut m = TestModel::new_with(1024, Tuning::level(2), ModelConfig::default());
        m.row_best[0][0] = LagScore { lag: 2, num: 1, n: 1 };
        m.v31_q[0] = 1;
        m.v31_s[0] = 0;
        m.v31_off[0] = 0;
        m.v31_inc_q[0] = 1;
        m.v31_inc_s[0] = 0;
        m.v31_inc_cost[0] = 7;
        m.start_byte(&img, 16, h - 1, 0, 0);
        assert_eq!(m.v31_q[0], 1);
        assert_eq!(m.v31_s[0], 0);
        assert_eq!(m.v31_inc_q[0], 1);
        assert_eq!(m.v31_inc_cost[0], 7);
    }

    #[test]
    fn r42_cached_column_deltas_match_scalar_scores() {
        for &w in &[1usize, 63, 64, 65] {
            let h = 6usize;
            for ch in 1..=3usize {
                let mut seed = 0x1234_5678_9abc_def0u64 ^ (w as u64);
                let mut samples = Vec::with_capacity(w * h * ch);
                for _ in 0..w * h * ch {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    samples.push(((seed >> 33) & 0xff) as u16);
                }
                let img = ImageData {
                    width: w as u32,
                    height: h as u32,
                    channels: ch as u8,
                    bits: 8,
                    samples,
                };
                let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
                    1024,
                    Tuning::level(2),
                    ModelConfig::default(),
                );
                let mut ref_col = [[0u32; REF_LAGS + 1]; 4];
                for y in 0..h {
                    for x in 0..w {
                        for c in 0..ch {
                            let idx = y * w * ch + x * ch + c;
                            let actual = img.samples[idx] as u32;
                            if y > 0 && x > 0 {
                                let up = img.samples[idx - w * ch] as u32;
                                let up_diff = actual.wrapping_sub(up) & 0xff;
                                for q in 1..=x.min(REF_LAGS) {
                                    let ri = idx - q * ch;
                                    let ru = ri - w * ch;
                                    let pred = (img.samples[ri] as u32)
                                        .wrapping_sub(img.samples[ru] as u32)
                                        & 0xff;
                                    if pred != up_diff {
                                        ref_col[c][q] += 16;
                                    }
                                }
                            }
                            m.pending_byte = actual as u8;
                            m.pending_x = x as u32;
                            m.pending_y = y as u32;
                            m.pending_c = c as u8;
                            m.has_pending = true;
                            m.observe_pending(&img);
                            for cc in 0..ch {
                                assert_eq!(
                                    &m.col_pending[cc][1..=REF_LAGS],
                                    &ref_col[cc][1..=REF_LAGS],
                                    "w={w} ch={ch} y={y} x={x} c={c} lane={cc}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn observe_pending_hoisted_differences_match_reference() {
        let w = 66usize;
        let h = 66usize;
        for ch in 1..=4usize {
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            let mut samples = Vec::with_capacity(w * h * ch);
            for _ in 0..w * h * ch {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                samples.push(((seed >> 33) & 0xff) as u16);
            }
            let img = ImageData {
                width: w as u32,
                height: h as u32,
                channels: ch as u8,
                bits: 8,
                samples,
            };
            let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
                1024,
                Tuning::level(2),
                ModelConfig::default(),
            );
            let mut ref_row = [[0u32; REF_LAGS + 1]; 4];
            let mut ref_col = [[0u32; REF_LAGS + 1]; 4];
            let mut ref_fast = [[0u32; REF_LAGS + 1]; 4];
            for y in 1..=65usize {
                for c in 0..ch {
                    let idx0 = y * w * ch + c;
                    m.pending_byte = img.samples[idx0] as u8;
                    m.pending_x = 0;
                    m.pending_y = y as u32;
                    m.pending_c = c as u8;
                    m.has_pending = true;
                    m.observe_pending(&img);
                }
                for x in 1..w {
                    for c in 0..ch {
                        let idx = y * w * ch + x * ch + c;
                        let actual = img.samples[idx] as u32;
                        let left = img.samples[idx - ch] as u32;
                        let up = img.samples[idx - w * ch] as u32;
                        for q in 1..=y.min(REF_LAGS) {
                            let ri = (y - q) * w * ch + x * ch + c;
                            let r = img.samples[ri] as u32;
                            let rl = img.samples[ri - ch] as u32;
                            let pred = (r.wrapping_add(left).wrapping_sub(rl)) & 0xff;
                            ref_row[c][q] += (actual != pred) as u32 * 16;
                        }
                        for p in 1..=x.min(REF_LAGS) {
                            let ci = y * w * ch + (x - p) * ch + c;
                            let ui = (y - 1) * w * ch + (x - p) * ch + c;
                            let r = img.samples[ci] as u32;
                            let ru = img.samples[ui] as u32;
                            let pred = (r.wrapping_add(up).wrapping_sub(ru)) & 0xff;
                            let inc = (actual != pred) as u32 * 16;
                            ref_col[c][p] += inc;
                            ref_fast[c][p] += inc;
                        }
                        m.pending_byte = actual as u8;
                        m.pending_x = x as u32;
                        m.pending_y = y as u32;
                        m.pending_c = c as u8;
                        m.has_pending = true;
                        m.observe_pending(&img);
                    }
                }
                for c in 0..ch {
                    assert_eq!(
                        &m.row_prefix[c][1..=REF_LAGS],
                        &ref_row[c][1..=REF_LAGS],
                        "row_prefix ch={ch} y={y} c={c}"
                    );
                    // R41: pending column increments are flushed into both
                    // scalar column totals at the row boundary.
                    for lag in 1..=REF_LAGS {
                        let pend = m.col_pending[c][lag];
                        m.col_pending[c][lag] = 0;
                        m.col_err[c][lag] =
                            m.col_err[c][lag].wrapping_add(pend);
                        m.col_fast[c][lag] =
                            m.col_fast[c][lag].wrapping_add(pend);
                    }
                    assert_eq!(
                        &m.col_err[c][1..=REF_LAGS],
                        &ref_col[c][1..=REF_LAGS],
                        "col_err ch={ch} y={y} c={c}"
                    );
                    assert_eq!(
                        &m.col_fast[c][1..=REF_LAGS],
                        &ref_fast[c][1..=REF_LAGS],
                        "col_fast ch={ch} y={y} c={c}"
                    );
                }
            }
        }
    }

    #[test]
    fn unrolled_expert_update_matches_reference_for_all_live_counts() {
        type TestModel = Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>;
        fn seed(m: &mut TestModel) {
            for e in 0..m.n_preds {
                let pred = &mut m.preds[e];
                pred.set((e * 7 + 3) as u32);
                pred.mode = 1;
                pred.idx = (e * 17 + 1) & pred.conf.mask();
                pred.pbit = (e & 1) as u8;
                pred.rescue_idx = (e * 19 + 2) & pred.rescue.mask();
                pred.desc = DESC_CONF
                    | pred.idx as u16
                    | (((pred.pbit == 0) as u16) << 13);
            }
        }
        for n in 0..=34usize {
            let mut a = TestModel::new_with(1024, Tuning::level(2), ModelConfig::default());
            let mut b = TestModel::new_with(1024, Tuning::level(2), ModelConfig::default());
            seed(&mut a);
            seed(&mut b);
            let mut live = [0u8; 34];
            for (i, slot) in live.iter_mut().take(n).enumerate() {
                *slot = i as u8;
                if i % 2 == 1 {
                    a.preds[i].mode = 2;
                    b.preds[i].mode = 2;
                    a.preds[i].desc = a.preds[i].rescue_idx as u16;
                    b.preds[i].desc = b.preds[i].rescue_idx as u16;
                }
            }
            a.n_live_preds = n;
            a.live_preds[..n].copy_from_slice(&live[..n]);
            let bit = (n & 1) as u32;
            a.update(bit);
            for i in 0..n {
                b.preds[i].update(bit);
            }
            for e in 0..a.n_preds {
                let pa = &a.preds[e];
                let pb = &b.preds[e];
                assert_eq!(pa.mode, pb.mode, "n={n} e={e} mode");
                assert_eq!(pa.idx, pb.idx, "n={n} e={e} idx");
                assert_eq!(pa.rescue_idx, pb.rescue_idx, "n={n} e={e} rescue_idx");
                assert_eq!(
                    pa.conf.p(pa.idx),
                    pb.conf.p(pb.idx),
                    "n={n} e={e} conf probability mismatch"
                );
                assert_eq!(
                    pa.rescue.p(pa.rescue_idx),
                    pb.rescue.p(pb.rescue_idx),
                    "n={n} e={e} rescue probability mismatch"
                );
            }
        }
    }

    #[test]
    fn certificate_arm_and_disarm_gates() {
        let mut c = Cert16V::default();
        // 11 matches is below the 12-match arming threshold.
        for i in 0..16 {
            c.push(i < 11, i < 9);
        }
        assert!(!c.armed);
        // 12 candidate matches with 10 MED matches (two fewer mismatches) arms.
        c = Cert16V::default();
        for i in 0..16 {
            c.push(i < 12, i < 10);
        }
        assert!(c.armed);
        // 12 candidate matches vs 11 MED matches is not a two-mismatch gap.
        c = Cert16V::default();
        for i in 0..16 {
            c.push(i < 12, i < 11);
        }
        assert!(!c.armed);
        // Armed stays armed at 6 matches, disarms below 6. The latest twelve
        // outcomes are candidate matches.
        c = Cert16V::default();
        for i in 0..16 {
            c.push(i >= 4, i >= 6);
        }
        assert!(c.armed);
        for _ in 0..10 {
            c.push(false, false);
        }
        assert!(c.armed, "six matches stay armed");
        c.push(false, false);
        assert!(!c.armed, "five matches disarm");
    }

    #[test]
    fn pooled_confidence_index_groups_by_channel_and_high_nibble() {
        let mut a = PredExpert::new();
        let mut b = PredExpert::new();
        a.set_pooled(0x12, 2);
        b.set_pooled(0x1f, 2);
        a.predict_rescue(4, 0x11);
        b.predict_rescue(4, 0x11);
        assert_eq!(a.desc & 0x0fff, b.desc & 0x0fff);
        assert_eq!(a.desc & 0x0fff, 4 * 256 + 16 * 2 + 1);
        assert_eq!(a.desc & DESC_CONF, DESC_CONF);
        assert_eq!(a.desc & DESC_INVERT, DESC_INVERT);
        assert_eq!(a.desc & DESC_SKIP, 0);
        // Rescue path is preserved on a prefix mismatch.
        a.predict_rescue(4, 0x10);
        assert_eq!(a.desc & DESC_CONF, 0);
        assert_eq!(a.desc & DESC_SKIP, 0);
    }

    #[test]
    fn source_cert_arms_after_16_with_14_hits_and_4_over_med() {
        let mut c = SourceCert::default();
        for _ in 0..15 {
            c.observe(true, false);
        }
        assert!(!c.armed, "needs all 16 eligible trials");
        c.observe(true, false);
        assert!(c.armed);
        c.observe(false, false);
        c.observe(false, false);
        assert!(c.armed, "14 hits still armed");
        c.observe(false, false);
        assert!(!c.armed, "13 hits disarms");
        let mut d = SourceCert::default();
        for _ in 0..16 {
            d.observe(true, true);
        }
        assert!(!d.armed, "equal to MED does not arm");
        let mut e = SourceCert::default();
        for _ in 0..16 {
            e.observe(true, false);
        }
        assert!(e.armed);
        // Candidate stays at 16 hits while MED reaches 12: margin 4 armed.
        for _ in 0..12 {
            e.observe(true, true);
        }
        assert!(e.armed);
        // MED reaches 13: only 3 fewer misses than MED, disarm.
        e.observe(true, true);
        assert!(!e.armed);
    }

    #[test]
    fn r01_delayed_joint_row_directory_resets_and_short_widths() {
        let (w, h, ch) = (14usize, 3usize, 3usize);
        let mut samples = vec![0u16; w * h * ch];
        for x in 0..w {
            for c in 0..ch {
                samples[x * ch + c] = ((x * 7 + c * 31 + x * x * 3) & 0xff) as u16;
                samples[(w + x) * ch + c] = ((x * 11 + c * 17 + 5) & 0xff) as u16;
                // Row 2 repeats row 0's stored H with a per-lane DC offset.
                samples[(2 * w + x) * ch + c] =
                    ((samples[x * ch + c] as u32 + 13 + c as u32 * 9) & 0xff) as u16;
            }
        }
        let img = ImageData {
            width: w as u32,
            height: h as u32,
            channels: ch as u8,
            bits: 8,
            samples,
        };
        let tuning = Tuning {
            format_version: 17,
            ..Tuning::default()
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            img.samples.len(),
            tuning,
            ModelConfig::default(),
        );
        m.configure_layout(w, ch, false);
        m.start_byte(&img, 13, 0, 0, 0);
        m.start_byte(&img, 13, 2, 0, 0);
        assert!(m.dir2_active, "row 2 should match row 0");
        assert_eq!(m.dir2_q, 2);
        assert!(m.preds[22].valid);
        let l = (img.samples[(2 * w + 12) * ch] & 0xff) as u32;
        let r = (img.samples[13 * ch] & 0xff) as u32;
        let rl = (img.samples[12 * ch] & 0xff) as u32;
        assert_eq!(m.preds[22].pred as u32, l.wrapping_add(r).wrapping_sub(rl) & 0xff);
        // Row reset clears the directory offer at x = 0.
        m.start_byte(&img, 0, 2, 0, 0);
        assert!(!m.dir2_active);
        assert_eq!(m.dir2_q, 0);

        // Width 13 never reaches the x = 13 probe and must not read past rows.
        let short = ImageData {
            width: 13,
            height: 2,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 13 * 2 * 3],
        };
        let mut ms = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            short.samples.len(),
            tuning,
            ModelConfig::default(),
        );
        ms.configure_layout(13, 3, false);
        ms.row_dir_probe(&short, 13, 1, 0);
        assert!(!ms.dir2_active);
    }

    #[test]
    fn r9_triangular_mass_split_wraps_all_bases() {
        for base in 0..=255u8 {
            let mut base_tri = [0u32; 256];
            let mut total = 0u32;
            for i in 0..31usize {
                let v = ((base as usize + i) & 255) as usize;
                let w = if i < 16 { i + 1 } else { 31 - i };
                base_tri[v] += w as u32 * 256;
                total += w as u32 * 256;
            }
            assert_eq!(total, 65536);
            for bpos in 0..=7u32 {
                for plow in 0..(1u32 << bpos) {
                    let lo = plow << (8 - bpos);
                    let width = 1u32 << (8 - bpos);
                    let mid = lo + width / 2;
                    let hi = lo + width;
                    let mut e0 = 0u32;
                    let mut e1 = 0u32;
                    for v in 0..256usize {
                        let vu = v as u32;
                        if vu >= lo && vu < mid {
                            e0 += base_tri[v];
                        } else if vu >= mid && vu < hi {
                            e1 += base_tri[v];
                        }
                    }
                    assert_eq!(r9_seg_mass(2, base, 31, lo, mid), e0);
                    assert_eq!(r9_seg_mass(2, base, 31, mid, hi), e1);
                }
            }
        }
    }

    #[test]
    fn r9_vertical_ring_pools_128_samples_and_skips_top_row() {
        let mut ring = R9Ring::<128>::new();
        for i in 0..128u32 {
            ring.push([(i % 16) as u8, ((i + 3) % 16) as u8, ((i * 5 + 1) % 16) as u8]);
        }
        assert!(ring.active);
        assert_eq!(ring.filled, 128);
        assert_eq!(ring.pos, 0);
        ring.push([20, 0, 0]);
        assert!(!ring.active);
        assert_eq!(ring.pos, 1);
    }

    #[test]
    fn r9_ring_certifies_and_invalidates() {
        let mut ring = R9Ring::<64>::new();
        for i in 0..64u32 {
            ring.push([(i % 16) as u8, ((i + 5) % 16) as u8, ((i * 3 + 7) % 16) as u8]);
        }
        assert!(ring.active);
        assert_eq!(ring.filled, 64);
        assert_eq!(ring.valid, 64);
        ring.push([16, 0, 0]);
        assert!(!ring.active);
        ring.push([0, 0, 0]);
        assert!(!ring.active, "recomputed mask is only refreshed per 64 pushes");
    }

    fn flat_top5_v4_config(with_v4: bool) -> ModelConfig {
        let mut fm = crate::codec::FLAT_JOINT_FEATURE
            | (7 << crate::codec::FLAT_REV_SHIFT)
            | crate::codec::FLAT_TOP5_DEDICATED_FEATURE
            | crate::codec::FLAT_TOP5_V2_FEATURE
            | crate::codec::FLAT_TOP5_V3_FEATURE;
        if with_v4 {
            fm |= crate::codec::FLAT_TOP5_V4_FEATURE;
        }
        ModelConfig {
            lifted_rgb: true,
            kind: crate::codec::KIND_FLAT_V2,
            feature_mask: fm,
            ..ModelConfig::default()
        }
    }

    #[test]
    fn flat_v4_route_edge_cases_and_disabled_path() {
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            flat_top5_v4_config(true),
        );
        m.configure_layout(16, 3, false);
        m.cur_c = 0;
        assert_eq!(m.n_active_ctx, 4);
        // Border/unconstrained route (m=0, copies=0): no salt, no selector move.
        m.dense_hashes[3] = 0x1234_5678;
        m.flat_sel2_code = 0;
        m.sel2_base = 4000;
        m.set_flat_route(0, 0);
        assert_eq!(m.dense_hashes[3], 0x1234_5678);
        assert_eq!(m.sel2_base, 4000);
        assert_eq!(m.flat_sel2_code, 0);
        // Green copy route.
        m.dense_hashes[3] = 0x1111_1111;
        m.set_flat_route(2, 2);
        assert_eq!(m.dense_hashes[3], 0x1111_1111 ^ 0x9E37_79B1);
        assert_eq!(m.sel2_base, 4000 + 200);
        assert_eq!(m.flat_sel2_code, 7);
        // Green departure route.
        m.dense_hashes[3] = 0x2222_2222;
        m.flat_sel2_code = 0;
        m.sel2_base = 4000;
        m.set_flat_route(2, 0);
        assert_eq!(m.dense_hashes[3], 0x2222_2222 ^ 0x85EB_CA77);
        assert_eq!(m.sel2_base, 4200);
        // Non-red channel does not touch red prepared state.
        m.cur_c = 1;
        m.dense_hashes[3] = 0x3333_3333;
        m.sel2_base = 4000;
        m.flat_sel2_code = 0;
        m.set_flat_route(2, 2);
        assert_eq!(m.dense_hashes[3], 0x3333_3333);
        assert_eq!(m.sel2_base, 4000);
        // Disabled V4 stream ignores route updates entirely.
        let mut m3 = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            flat_top5_v4_config(false),
        );
        m3.configure_layout(16, 3, false);
        m3.cur_c = 0;
        m3.dense_hashes[3] = 0x4444_4444;
        m3.flat_sel2_code = 0;
        m3.sel2_base = 4000;
        m3.set_flat_route(2, 2);
        assert_eq!(m3.dense_hashes[3], 0x4444_4444);
        assert_eq!(m3.sel2_base, 4000);
        assert_eq!(m3.flat_sel2_code, 0);
    }

    #[test]
    fn flat_v7_route_codes_and_blue_route_state() {
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let cfg = ModelConfig {
            lifted_rgb: true,
            kind: crate::codec::KIND_FLAT_V2,
            feature_mask: crate::codec::FLAT_JOINT_FEATURE
                | (7 << crate::codec::FLAT_REV_SHIFT)
                | crate::codec::FLAT_TOP5_DEDICATED_FEATURE
                | crate::codec::FLAT_TOP5_V2_FEATURE
                | crate::codec::FLAT_TOP5_V3_FEATURE
                | crate::codec::FLAT_TOP5_V4_FEATURE
                | crate::codec::FLAT_TOP5_V5_FEATURE
                | crate::codec::FLAT_TOP5_V6_FEATURE
                | crate::codec::FLAT_TOP5_V7_FEATURE,
            ..ModelConfig::default()
        };
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096, tuning, cfg,
        );
        m.configure_layout(16, 3, false);
        m.cur_c = 0;
        assert_eq!(m.n_active_ctx, 4);
        assert!(m.flat_v7);
        // V7 splits red low-activity routes: green copy -> 7, departure -> 3.
        m.flat_sel2_code = 0;
        m.sel2_base = 4000;
        m.set_flat_route(2, 2);
        assert_eq!(m.flat_sel2_code, 7);
        assert_eq!(m.sel2_base, 4200);
        m.flat_sel2_code = 0;
        m.sel2_base = 4000;
        m.set_flat_route(2, 0);
        assert_eq!(m.flat_sel2_code, 3);
        assert_eq!(m.sel2_base, 4072);
        // Red code 1 with a green-copy route relocates to code 5.
        m.flat_sel2_code = 1;
        m.sel2_base = 4000;
        m.set_flat_route(2, 2);
        assert_eq!(m.flat_sel2_code, 5);
        assert_eq!(m.sel2_base, 4128);
        // Blue route setter: constrained copy/departure, unconstrained mask,
        // and border/m==0 reset.
        m.set_flat_blue_route(4, 0);
        assert_eq!(m.flat_blue_route, 2);
        m.set_flat_blue_route(4, 4);
        assert_eq!(m.flat_blue_route, 1);
        m.set_flat_blue_route(0, 0);
        assert_eq!(m.flat_blue_route, 0);
        m.set_flat_blue_route(2, 0);
        assert_eq!(m.flat_blue_route, 0);
        // V6-only streams keep the historical mapping and ignore the setter.
        let mut v6 = flat_top5_v6_model(true, false);
        v6.cur_c = 0;
        v6.flat_sel2_code = 0;
        v6.sel2_base = 4000;
        v6.set_flat_route(2, 0);
        assert_eq!(v6.flat_sel2_code, 7);
        assert_eq!(v6.sel2_base, 4200);
        v6.set_flat_blue_route(4, 4);
        assert_eq!(v6.flat_blue_route, 0);
    }

    #[test]
    fn flat_v3_rescue_relative_index_bounds() {
        for &chroma in &[false, true] {
            for ch in 0..4usize {
                for act in 0..4usize {
                    for bitpos in 1..=7u32 {
                        let shift = 8 - bitpos;
                        let half = 1i32 << (shift - 1);
                        for pred in 0..256u32 {
                            let actual_prefix = pred >> shift;
                            let prefix_low =
                                if actual_prefix > 0 { actual_prefix - 1 } else { 1 };
                            assert_ne!(pred >> shift, prefix_low);
                            let mid = ((prefix_low << shift) as i32) + half;
                            let mut e = PredExpert::new();
                            e.set_rel(pred);
                            let p = e.predict_rescue_rel(
                                bitpos, prefix_low, shift, ch, act, chroma, mid, half,
                            );
                            assert!((1..=4095).contains(&p));
                            assert!(e.desc & DESC_SKIP == 0);
                            let idx = (e.desc & 0x0fff) as usize;
                            assert!(idx < 4096);
                            let _ = e.rescue.p_premasked(idx);
                        }
                    }
                }
            }
        }
    }

    fn flat_top5_v5_config(with_v5: bool) -> ModelConfig {
        let mut fm = crate::codec::FLAT_JOINT_FEATURE
            | (7 << crate::codec::FLAT_REV_SHIFT)
            | crate::codec::FLAT_TOP5_DEDICATED_FEATURE
            | crate::codec::FLAT_TOP5_V2_FEATURE
            | crate::codec::FLAT_TOP5_V3_FEATURE
            | crate::codec::FLAT_TOP5_V4_FEATURE;
        if with_v5 {
            fm |= crate::codec::FLAT_TOP5_V5_FEATURE;
        }
        ModelConfig {
            lifted_rgb: true,
            kind: crate::codec::KIND_FLAT_V2,
            feature_mask: fm,
            ..ModelConfig::default()
        }
    }

    fn flat_top5_test_model(with_v5: bool) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            flat_top5_v5_config(with_v5),
        );
        m.configure_layout(16, 3, false);
        m
    }

    #[test]
    fn flat_v5_confidence_bank_index_bounds() {
        for bank in [0usize, 1 << 11] {
            for pred in 0..256u32 {
                for bitpos in 0..8u32 {
                    let shift = 8 - bitpos;
                    let mut e = PredExpert::new();
                    e.set_rel(pred);
                    e.conf_lo = e.conf_lo | bank as u16;
                    // Force the matching-prefix confidence path.
                    let prefix_low = pred >> shift;
                    let p = e.predict_rescue_rel(
                        bitpos,
                        prefix_low,
                        shift,
                        2,
                        3,
                        true,
                        ((prefix_low << shift) as i32) + (1 << (shift - 1)),
                        1 << (shift - 1),
                    );
                    assert!((1..=4095).contains(&p));
                    assert_eq!(e.desc & DESC_SKIP, 0);
                    assert_ne!(e.desc & DESC_CONF, 0);
                    let idx = (e.desc & 0x0fff) as usize;
                    assert_eq!(idx, bitpos as usize * 256 + pred as usize + bank);
                    assert!(idx < 4096);
                    let _ = e.conf.p_premasked(idx);
                }
            }
        }
        // Hashed-rescue variant with the provenance bank for expert 0.
        for pred in 0..256u32 {
            let mut e = PredExpert::new();
            e.set(pred);
            e.conf_lo |= 1 << 11;
            let bitpos = 3u32;
            let shift = 8 - bitpos;
            let prefix_low = pred >> shift;
            let p = e.predict_rescue_hashed(
                bitpos,
                prefix_low,
                shift,
                0x1234_5678,
                0x9E37_79B1,
            );
            assert!((1..=4095).contains(&p));
            let idx = (e.desc & 0x0fff) as usize;
            assert_eq!(idx, bitpos as usize * 256 + pred as usize + (1 << 11));
            assert!(idx < 4096);
        }
    }

    #[test]
    fn flat_v5_saturation_and_guide_borders() {
        let mut samples = vec![0u16; 16 * 6 * 3];
        for (i, v) in samples.iter_mut().enumerate() {
            *v = ((i * 37) & 0xff) as u16;
        }
        let img = ImageData {
            width: 16,
            height: 6,
            channels: 3,
            bits: 8,
            samples,
        };
        // Raw red (channel 0 + channel 1) at pixel (0, 0) = 0 or 255.
        for &(r0, expect_sat) in &[(0u16, true), (255u16, true), (127u16, false)] {
            for &with_v5 in &[true, false] {
                let mut m = flat_top5_test_model(with_v5);
                let mut im = img.clone();
                im.samples[0] = 0;
                im.samples[1] = r0;
                m.start_byte(&im, 1, 0, 0, 0);
                m.start_byte(&im, 1, 0, 1, 0);
                assert_eq!(
                    m.flat_green_sat,
                    with_v5 && expect_sat,
                    "r0={r0} v5={with_v5}"
                );
                assert_eq!(
                    m.preds[3].conf_lo >= (1 << 11),
                    with_v5 && expect_sat,
                    "bank3 r0={r0} v5={with_v5}"
                );
                // x == 0 must never qualify.
                let mut im0 = img.clone();
                im0.samples[1] = r0;
                m.start_byte(&im0, 0, 0, 0, 0);
                m.start_byte(&im0, 0, 0, 1, 0);
                assert!(!m.flat_green_sat);
                assert!(m.preds[3].conf_lo < (1 << 11));
                // Channel 2 uses the blue guide, not green saturation.
                m.start_byte(&im, 1, 0, 0, 0);
                m.start_byte(&im, 1, 0, 2, 0);
                assert!(!m.flat_green_sat);
                assert!(m.preds[3].conf_lo < (1 << 11));
            }
        }
        // Blue left-exact guide at interior (x=1, y=1), channel 2.
        for &with_v5 in &[true, false] {
            let mut m = flat_top5_test_model(with_v5);
            let mut im = img.clone();
            let idx = |x: usize, y: usize, c: usize| (y * 16 + x) * 3 + c;
            im.samples[idx(1, 1, 0)] = 10;
            im.samples[idx(1, 1, 1)] = 20;
            im.samples[idx(0, 1, 0)] = 10;
            im.samples[idx(0, 1, 1)] = 20;
            m.start_byte(&im, 1, 1, 2, 0);
            assert!(m.flat_blue_exact);
            assert_eq!(m.preds[4].conf_lo >= (1 << 11), with_v5);
            // Border right edge (x + 1 == width) never qualifies.
            m.start_byte(&im, 15, 1, 2, 0);
            assert!(!m.flat_blue_exact);
            assert!(m.preds[4].conf_lo < (1 << 11));
            // Top row and x == 0 never qualify.
            m.start_byte(&im, 1, 0, 2, 0);
            assert!(!m.flat_blue_exact);
            m.start_byte(&im, 0, 1, 2, 0);
            assert!(!m.flat_blue_exact);
            // Guide from the up neighbour with cost 0 (cost <= 1 threshold).
            let mut im2 = img.clone();
            im2.samples[idx(2, 2, 0)] = 33;
            im2.samples[idx(2, 2, 1)] = 44;
            im2.samples[idx(2, 1, 0)] = 33;
            im2.samples[idx(2, 1, 1)] = 44;
            im2.samples[idx(1, 2, 0)] = 50;
            im2.samples[idx(1, 2, 1)] = 60;
            m.start_byte(&im2, 2, 2, 2, 0);
            assert!(m.flat_blue_exact);
            assert_eq!(m.preds[4].conf_lo >= (1 << 11), with_v5);
        }
        // Interior flat plateau arms the departure banks for experts 0..2.
        for &with_v5 in &[true, false] {
            let mut m = flat_top5_test_model(with_v5);
            let mut im = img.clone();
            for y in 0..6 {
                for x in 0..16 {
                    for c in 0..3 {
                        im.samples[(y * 16 + x) * 3 + c] = 100;
                    }
                }
            }
            m.start_byte(&im, 4, 4, 0, 0);
            assert_eq!(m.preds[0].conf_lo >= (1 << 11), with_v5);
            assert_eq!(m.preds[1].conf_lo >= (1 << 11), with_v5);
            assert_eq!(m.preds[2].conf_lo >= (1 << 11), with_v5);
            // Borders and V4 streams stay on the base bank.
            m.start_byte(&im, 0, 4, 0, 0);
            assert!(m.preds[0].conf_lo < (1 << 11));
            m.start_byte(&im, 4, 0, 0, 0);
            assert!(m.preds[0].conf_lo < (1 << 11));
            assert!(m.preds[1].conf_lo < (1 << 11));
            assert!(m.preds[2].conf_lo < (1 << 11));
        }
    }

    fn flat_top5_v6_model(
        with_v6: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        if with_v6 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE;
        } else {
            cfg.feature_mask &= !crate::codec::FLAT_TOP5_V6_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v8_model(
        with_v8: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE;
        if with_v8 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V8_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v9_model(
        with_v9: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE
            | crate::codec::FLAT_TOP5_V8_FEATURE;
        if with_v9 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V9_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v10_model(
        with_v10: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE
            | crate::codec::FLAT_TOP5_V8_FEATURE
            | crate::codec::FLAT_TOP5_V9_FEATURE;
        if with_v10 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V10_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v11_model(
        with_v11: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE
            | crate::codec::FLAT_TOP5_V8_FEATURE
            | crate::codec::FLAT_TOP5_V9_FEATURE
            | crate::codec::FLAT_TOP5_V10_FEATURE;
        if with_v11 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V11_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v12_model(
        with_v12: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE
            | crate::codec::FLAT_TOP5_V8_FEATURE
            | crate::codec::FLAT_TOP5_V9_FEATURE
            | crate::codec::FLAT_TOP5_V10_FEATURE
            | crate::codec::FLAT_TOP5_V11_FEATURE;
        if with_v12 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V12_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v13_model(
        with_v13: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE
            | crate::codec::FLAT_TOP5_V8_FEATURE
            | crate::codec::FLAT_TOP5_V9_FEATURE
            | crate::codec::FLAT_TOP5_V10_FEATURE
            | crate::codec::FLAT_TOP5_V11_FEATURE
            | crate::codec::FLAT_TOP5_V12_FEATURE;
        if with_v13 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V13_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_top5_v14_model(
        with_v14: bool,
        planar: bool,
    ) -> Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14> {
        let mut cfg = flat_top5_v5_config(true);
        cfg.channel_planar = planar;
        cfg.feature_mask |= crate::codec::FLAT_TOP5_V6_FEATURE
            | crate::codec::FLAT_TOP5_V7_FEATURE
            | crate::codec::FLAT_TOP5_V8_FEATURE
            | crate::codec::FLAT_TOP5_V9_FEATURE
            | crate::codec::FLAT_TOP5_V10_FEATURE
            | crate::codec::FLAT_TOP5_V11_FEATURE
            | crate::codec::FLAT_TOP5_V12_FEATURE
            | crate::codec::FLAT_TOP5_V13_FEATURE;
        if with_v14 {
            cfg.feature_mask |= crate::codec::FLAT_TOP5_V14_FEATURE;
        }
        let mut tuning = Tuning::level(2);
        tuning.format_version = 18;
        let mut m = Model::<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>::new_with(
            4096,
            tuning,
            cfg,
        );
        m.configure_layout(16, 3, planar);
        m
    }

    fn flat_v14_base_image() -> ImageData {
        let mut im = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        for y in 0..8 {
            for x in 0..16 {
                let idx = (y * 16 + x) * 3;
                im.samples[idx] = 10; // R-G, raw R = 110 with G = 100
                im.samples[idx + 1] = 100; // G
                im.samples[idx + 2] = 20; // B-G
            }
        }
        im
    }

    type FlatV13TestModel =
        Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>;

    fn prime_flat_v13(m: &mut FlatV13TestModel, im: &ImageData, tx: usize, ty: usize) {
        let w = im.width as usize;
        for y in 0..ty {
            for x in 0..w.min(tx + 3) {
                m.start_byte(im, x, y, 0, 0);
            }
        }
        for x in 0..=tx {
            m.start_byte(im, x, ty, 0, 0);
        }
    }

    #[inline]
    fn pack_raw_rgb(r: u32, g: u32, b: u32) -> u32 {
        (r & 0xff) | ((g & 0xff) << 8) | ((b & 0xff) << 16)
    }

    fn blue_departure_image(w: usize, h: usize) -> ImageData {
        let mut samples = vec![0u16; w * h * 3];
        // Uniform plateau around (5,5) with raw green 100 and blue delta 20.
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                samples[idx] = 10; // R-G
                samples[idx + 1] = 100; // G
                samples[idx + 2] = 20; // B-G
            }
        }
        // Current pixel green innovation +4, heuristics unchanged otherwise.
        let idx = (5 * w + 5) * 3;
        samples[idx] = 8;
        samples[idx + 1] = 104;
        ImageData {
            width: w as u32,
            height: h as u32,
            channels: 3,
            bits: 8,
            samples,
        }
    }

    #[test]
    fn flat_v6_blue_departure_guides_context_and_routes() {
        let im = blue_departure_image(16, 8);
        let mut v5 = flat_top5_v6_model(false, false);
        let mut v6 = flat_top5_v6_model(true, false);
        v5.start_byte(&im, 5, 5, 0, 0);
        v6.start_byte(&im, 5, 5, 0, 0);
        v5.start_byte(&im, 5, 5, 2, 0);
        v6.start_byte(&im, 5, 5, 2, 0);
        // p16 replaced by one-step guided departure; confidence key follows
        // the effective predictor rather than stale l|BANK.
        assert_eq!(v5.preds[2].pred, 20);
        assert_eq!(v6.preds[2].pred, 19);
        assert_eq!(v6.preds[2].conf_lo, 19);
        assert_eq!(v5.preds[2].conf_lo, 20 | (1 << 11));
        // C6 replaces slot12 only; slot13 and p21 are unchanged.
        assert_ne!(v6.hashes[12], v5.hashes[12]);
        assert_eq!(v6.hashes[13], v5.hashes[13]);
        assert_eq!(v6.preds[3].pred, v5.preds[3].pred);
        // M6 routes blue departure code1 to 7; M6b moves coarse rows off the
        // red fine-selector rows.
        assert_eq!(v5.flat_sel2_code, 1);
        assert_eq!(v6.flat_sel2_code, 7);
        assert_eq!(v5.out_coarse_base, 2 * 8);
        assert_eq!(v6.out_coarse_base, (2 * 4 + 1) * 512);
        assert!(v6.out_coarse_base >= 512);
        // Wraparound candidates at 0/255 stay in range.
        for &(l, g0, expect) in &[(0u16, 104u16, 255u16), (255, 96, 0)] {
            let mut im = im.clone();
            for &(x, y) in &[(4usize, 5usize), (5, 4), (4, 4), (6, 4)] {
                im.samples[(y * 16 + x) * 3 + 2] = l;
            }
            im.samples[(5 * 16 + 5) * 3 + 1] = g0;
            let mut m = flat_top5_v6_model(true, false);
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
            assert_eq!(m.preds[2].pred, expect as u8);
            assert_eq!(m.preds[2].conf_lo, expect);
            assert!(m.preds[2].conf_lo < (1 << 11));
        }
        // Borders and planar streams keep the V5 calculations.
        for &(x, y) in &[(0usize, 5usize), (5, 0)] {
            let mut a = flat_top5_v6_model(false, false);
            let mut b = flat_top5_v6_model(true, false);
            a.start_byte(&im, x, y, 0, 0);
            b.start_byte(&im, x, y, 0, 0);
            a.start_byte(&im, x, y, 2, 0);
            b.start_byte(&im, x, y, 2, 0);
            assert_eq!(a.hashes[12], b.hashes[12]);
            assert_eq!(a.preds[2].pred, b.preds[2].pred);
            assert_eq!(a.flat_sel2_code, b.flat_sel2_code);
        }
        let mut a = flat_top5_v6_model(false, true);
        let mut b = flat_top5_v6_model(true, true);
        a.start_byte(&im, 5, 5, 0, 0);
        b.start_byte(&im, 5, 5, 0, 0);
        a.start_byte(&im, 5, 5, 2, 0);
        b.start_byte(&im, 5, 5, 2, 0);
        assert_eq!(a.hashes[12], b.hashes[12]);
        assert_eq!(a.preds[2].pred, b.preds[2].pred);
        assert_eq!(a.flat_sel2_code, b.flat_sel2_code);
    }

    #[test]
    fn flat_v6_blue_red_only_routes_to_code3() {
        let mut im = blue_departure_image(16, 8);
        // Actionable departure at (5,5): channel 2 activity 2 (act=0, dep=0),
        // green MED exact (eg=0), red innovation er=2.
        for &(x, y) in &[(4usize, 5usize), (5, 4), (4, 4), (6, 4)] {
            im.samples[(y * 16 + x) * 3 + 2] = 20;
        }
        let idx = (5 * 16 + 5) * 3;
        im.samples[(5 * 16 + 4) * 3 + 2] = 20; // left
        im.samples[(4 * 16 + 5) * 3 + 2] = 20; // up
        im.samples[(4 * 16 + 4) * 3 + 2] = 20; // ul
        im.samples[(6 * 16 + 4) * 3 + 2] = 20; // ur
        im.samples[(5 * 16 + 5) * 3 + 2] = 20;
        // l=20, u=20, ul=20 -> activity 0; need activity != 0 with act=0:
        im.samples[(5 * 16 + 5) * 3 + 2] = 20;
        im.samples[(4 * 16 + 5) * 3 + 2] = 21; // u=21 -> activity 2
        im.samples[idx + 1] = 100; // eg = 0
        im.samples[idx] = 12; // raw R 112 vs MED raw R 110 -> er = 2
        let mut v5 = flat_top5_v6_model(false, false);
        let mut v6 = flat_top5_v6_model(true, false);
        v5.start_byte(&im, 5, 5, 0, 0);
        v6.start_byte(&im, 5, 5, 0, 0);
        v5.start_byte(&im, 5, 5, 2, 0);
        v6.start_byte(&im, 5, 5, 2, 0);
        assert_eq!(v5.flat_sel2_code, 0);
        assert_eq!(v6.flat_sel2_code, 3);
        // Nonzero green innovation must not take the blue_red_only route.
        im.samples[idx + 1] = 104;
        let mut v6 = flat_top5_v6_model(true, false);
        v6.start_byte(&im, 5, 5, 0, 0);
        v6.start_byte(&im, 5, 5, 2, 0);
        assert_eq!(v6.flat_sel2_code, 0);
    }

    #[test]
    fn flat_v8_blue_departure_red_sign_context() {
        let mut im = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        for y in 0..8 {
            for x in 0..16 {
                let idx = (y * 16 + x) * 3;
                im.samples[idx] = 10; // R-G
                im.samples[idx + 1] = 100; // G
                im.samples[idx + 2] = 20; // B-G
            }
        }
        // Activity 0, green innovation 0, red innovation +2 at (5,5).
        let idx = (5 * 16 + 5) * 3;
        im.samples[idx] = 12;
        let mut v7 = flat_top5_v8_model(false, false);
        let mut v8 = flat_top5_v8_model(true, false);
        assert!(!v7.flat_v8 && v8.flat_v8);
        for m in [&mut v7, &mut v8] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        let salt = mix2(3u32.wrapping_mul(0x9E37_79B1), 0x5EED_1234);
        assert_eq!(
            v8.hashes[12],
            mix2(salt ^ 0xD1B5_4A35, 0x800 | (20 << 1) | 1)
        );
        assert_eq!(
            v7.hashes[12],
            mix2(salt ^ 0xD1B5_4A35, (20 << 3) | 3)
        );
        assert_ne!(v8.hashes[12], v7.hashes[12]);
        assert_eq!(v8.hashes[13], v7.hashes[13]);
        assert_eq!(v8.preds[2].pred, v7.preds[2].pred);
        assert_eq!(v8.preds[3].pred, v7.preds[3].pred);
        assert_eq!(v8.flat_sel2_code, v7.flat_sel2_code);
        // Negative red error uses sign bit 0 and stays disjoint.
        let mut neg = im.clone();
        neg.samples[idx] = 8;
        let mut v8n = flat_top5_v8_model(true, false);
        v8n.start_byte(&neg, 5, 5, 0, 0);
        v8n.start_byte(&neg, 5, 5, 2, 0);
        assert_eq!(
            v8n.hashes[12],
            mix2(salt ^ 0xD1B5_4A35, 0x800 | (20 << 1))
        );
        assert_ne!(v8n.hashes[12], v8.hashes[12]);
        // Zero red error retains the V7/V6 key exactly.
        let mut zero = im.clone();
        zero.samples[idx] = 10;
        let mut v7z = flat_top5_v8_model(false, false);
        let mut v8z = flat_top5_v8_model(true, false);
        for m in [&mut v7z, &mut v8z] {
            m.start_byte(&zero, 5, 5, 0, 0);
            m.start_byte(&zero, 5, 5, 2, 0);
        }
        assert_eq!(v8z.hashes[12], v7z.hashes[12]);
        // Nonzero green innovation keeps the historical key.
        let mut eg = im.clone();
        eg.samples[idx + 1] = 104;
        let mut v7e = flat_top5_v8_model(false, false);
        let mut v8e = flat_top5_v8_model(true, false);
        for m in [&mut v7e, &mut v8e] {
            m.start_byte(&eg, 5, 5, 0, 0);
            m.start_byte(&eg, 5, 5, 2, 0);
        }
        assert_eq!(v8e.hashes[12], v7e.hashes[12]);
        // Active-blue V7 modeling stays unchanged.
        let mut active = im.clone();
        active.samples[((4 * 16 + 5) * 3) + 2] = 21;
        let mut v7a = flat_top5_v8_model(false, false);
        let mut v8a = flat_top5_v8_model(true, false);
        for m in [&mut v7a, &mut v8a] {
            m.start_byte(&active, 5, 5, 0, 0);
            m.start_byte(&active, 5, 5, 2, 0);
        }
        assert_eq!(v8a.hashes[12], v7a.hashes[12]);
        // Planar streams bypass the V8 blue interior context.
        let mut p7 = flat_top5_v8_model(false, true);
        let mut p8 = flat_top5_v8_model(true, true);
        for m in [&mut p7, &mut p8] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_eq!(p8.hashes[12], p7.hashes[12]);
    }

    #[test]
    fn flat_v8_blue_exact_route_orientation() {
        let mut im = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        for y in 0..8 {
            for x in 0..16 {
                let idx = (y * 16 + x) * 3;
                im.samples[idx] = 10;
                im.samples[idx + 1] = 100;
                im.samples[idx + 2] = 20;
            }
        }
        // Blue activity 2 (act 0, departure 0) with left-exact p23.
        im.samples[(4 * 16 + 5) * 3 + 2] = 21;
        let mut v7 = flat_top5_v8_model(false, false);
        let mut v8 = flat_top5_v8_model(true, false);
        for m in [&mut v7, &mut v8] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_eq!(v7.flat_sel2_code, 0);
        assert_eq!(v8.flat_sel2_code, 0);
        assert_eq!(v7.flat_orient, 2);
        assert_eq!(v8.sel2_base + 32, v7.sel2_base);

        // Cost-0 guide from the up neighbour with left_exact == false:
        // V8 selects orientation row 3 instead.
        let mut im2 = im.clone();
        im2.samples[((5 * 16) + 4) * 3] = 11; // left R-G
        im2.samples[((5 * 16) + 4) * 3 + 1] = 99; // left G
        let mut v7b = flat_top5_v8_model(false, false);
        let mut v8b = flat_top5_v8_model(true, false);
        for m in [&mut v7b, &mut v8b] {
            m.start_byte(&im2, 5, 5, 0, 0);
            m.start_byte(&im2, 5, 5, 2, 0);
        }
        assert_eq!(v7b.flat_sel2_code, 0);
        assert_eq!(v8b.flat_sel2_code, 0);
        assert_eq!(v7b.flat_orient, 2);
        assert_eq!(v8b.sel2_base, v7b.sel2_base + 16);

        // Borders and planar streams retain the V7 orientation choice.
        for &(x, y) in &[(0usize, 5usize), (5, 0)] {
            let mut a = flat_top5_v8_model(false, false);
            let mut b = flat_top5_v8_model(true, false);
            for m in [&mut a, &mut b] {
                m.start_byte(&im, x, y, 0, 0);
                m.start_byte(&im, x, y, 2, 0);
            }
            assert_eq!(a.sel2_base, b.sel2_base);
        }
        let mut a = flat_top5_v8_model(false, true);
        let mut b = flat_top5_v8_model(true, true);
        for m in [&mut a, &mut b] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_eq!(a.sel2_base, b.sel2_base);
    }

    #[test]
    fn flat_v9_upper_saturated_green_predictor_bank_lane_and_borders() {
        let base = {
            let mut im = ImageData {
                width: 16,
                height: 8,
                channels: 3,
                bits: 8,
                samples: vec![0u16; 16 * 8 * 3],
            };
            for y in 0..8 {
                for x in 0..16 {
                    let idx = (y * 16 + x) * 3;
                    im.samples[idx] = 10; // R-G
                    im.samples[idx + 1] = 100; // G
                    im.samples[idx + 2] = 20; // B-G
                }
            }
            im
        };
        // Upper raw red 255, upper green 100; left raw red 110 (not
        // saturated); current G 102 gives candidate 255 - 153 = 102.
        let mut im = base.clone();
        let idx = (5 * 16 + 5) * 3;
        im.samples[idx] = 153;
        im.samples[idx + 1] = 102;
        let uid = (4 * 16 + 5) * 3;
        im.samples[uid] = 155; // raw red 255 with upper G 100
        im.samples[uid + 1] = 100;
        let run = |im: &ImageData, with_v9: bool, planar: bool| {
            let mut m = flat_top5_v9_model(with_v9, planar);
            if !planar {
                m.raw_prev = vec![0; 16];
                m.raw_cur = vec![0; 16];
                m.raw_prev[5] = pack_raw_rgb(255, 100, 120);
                m.raw_prev[4] = pack_raw_rgb(110, 100, 120);
            }
            m.start_byte(im, 5, 5, 0, 0);
            m.start_byte(im, 5, 5, 1, 0);
            (m.preds[3].pred, m.preds[3].conf_lo, m.flat_lane3_off, m.flat_lane3_mask)
        };
        let v8 = run(&im, false, false);
        let v9 = run(&im, true, false);
        // Old p21 = 100 + 10 - 153 = 213; new p21 = 102.
        assert_eq!(v8.0, 213);
        assert_eq!(v9.0, 102);
        assert_eq!(v8.1, 213);
        assert_eq!(v9.1, 102 | (1 << 11));
        assert_eq!(v8.2, 0);
        assert_eq!(v8.3, 0);
        assert_eq!(v9.2, 3);
        assert_eq!(v9.3, -1);

        // Difference > 3 from up green: predictor and bank unchanged.
        let mut far = im.clone();
        far.samples[idx] = 153;
        far.samples[idx + 1] = 102;
        far.samples[uid] = 149; // raw red 255 with upper G 106
        far.samples[uid + 1] = 106;
        let mut v8f = flat_top5_v9_model(false, false);
        let mut v9f = flat_top5_v9_model(true, false);
        for m in [&mut v8f, &mut v9f] {
            m.raw_prev = vec![0; 16];
            m.raw_cur = vec![0; 16];
            m.raw_prev[5] = pack_raw_rgb(255, 106, 120);
            m.raw_prev[4] = pack_raw_rgb(110, 100, 120);
            m.start_byte(&far, 5, 5, 0, 0);
            m.start_byte(&far, 5, 5, 1, 0);
        }
        assert_eq!(v9f.preds[3].pred, v8f.preds[3].pred);
        assert_eq!(v9f.preds[3].conf_lo, v8f.preds[3].conf_lo);
        assert_eq!(v9f.flat_lane3_mask, v8f.flat_lane3_mask);

        // Unsaturated upper raw red: no new predictor.
        let mut v8u = flat_top5_v9_model(false, false);
        let mut v9u = flat_top5_v9_model(true, false);
        for m in [&mut v8u, &mut v9u] {
            m.raw_prev = vec![0; 16];
            m.raw_cur = vec![0; 16];
            m.raw_prev[5] = pack_raw_rgb(110, 100, 120);
            m.raw_prev[4] = pack_raw_rgb(110, 100, 120);
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 1, 0);
        }
        assert_eq!(v9u.preds[3].pred, v8u.preds[3].pred);

        // Saturated left raw red suppresses the new predictor (V5 bank only).
        let mut sat_left = base.clone();
        sat_left.samples[(5 * 16 + 4) * 3] = 156; // raw red 0
        let idxs = (5 * 16 + 5) * 3;
        sat_left.samples[idxs] = 153;
        sat_left.samples[idxs + 1] = 102;
        let mut v8s = flat_top5_v9_model(false, false);
        let mut v9s = flat_top5_v9_model(true, false);
        for m in [&mut v8s, &mut v9s] {
            m.raw_prev = vec![0; 16];
            m.raw_cur = vec![0; 16];
            m.raw_prev[5] = pack_raw_rgb(255, 100, 120);
            m.raw_prev[4] = pack_raw_rgb(0, 100, 120);
            m.start_byte(&sat_left, 5, 5, 0, 0);
            m.start_byte(&sat_left, 5, 5, 1, 0);
        }
        assert_eq!(v8s.preds[3].pred, 103);
        assert_eq!(v9s.preds[3].pred, 103);

        // Top/left borders and planar streams retain V8 behavior.
        for &(x, y) in &[(0usize, 5usize), (5, 0)] {
            let mut a = flat_top5_v9_model(false, false);
            let mut b = flat_top5_v9_model(true, false);
            for m in [&mut a, &mut b] {
                m.start_byte(&base, x, y, 0, 0);
                m.start_byte(&base, x, y, 1, 0);
            }
            assert_eq!(a.preds[3].pred, b.preds[3].pred);
            assert_eq!(a.preds[3].conf_lo, b.preds[3].conf_lo);
        }
        let mut a = flat_top5_v9_model(false, true);
        let mut b = flat_top5_v9_model(true, true);
        for m in [&mut a, &mut b] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 1, 0);
        }
        assert_eq!(a.preds[3].pred, b.preds[3].pred);
        assert_eq!(a.preds[3].conf_lo, b.preds[3].conf_lo);
    }

    #[test]
    fn flat_v9_route_blue_copy_evidence_and_v8_compat() {
        let mut a = flat_top5_v9_model(false, false);
        let mut b = flat_top5_v9_model(true, false);
        for m in [&mut a, &mut b] {
            m.cur_c = 0;
            assert_eq!(m.n_active_ctx, 4);
        }
        // Green route absent (m bit 2 clear), blue route constrained copy
        // (m/copies bit 4 set).
        for &(old, new, base_expect) in &[
            (0u8, 7u8, 4168usize),
            (1, 1, 3968),
            (2, 3, 3976),
            (3, 3, 3968),
            (4, 5, 3976),
            (5, 5, 3968),
            (6, 7, 3976),
            (7, 7, 3968),
        ] {
            for m in [&mut a, &mut b] {
                m.flat_sel2_code = old;
                m.sel2_base = 4000;
                m.flat_orient = 2;
                m.dense_hashes[3] = 0x1234_5678;
                m.set_flat_route(4, 4);
            }
            assert_eq!(a.flat_sel2_code, old, "v8 code {old}");
            assert_eq!(a.sel2_base, 4000, "v8 base {old}");
            assert_eq!(a.dense_hashes[3], 0x1234_5678);
            assert_eq!(b.flat_sel2_code, new, "v9 code {old}");
            assert_eq!(b.sel2_base, base_expect, "v9 base {old}");
            assert_eq!(b.dense_hashes[3], 0x1234_5678);
        }
        // Green-copy route still uses the historical V7/V8 mapping for both.
        for m in [&mut a, &mut b] {
            m.flat_sel2_code = 0;
            m.sel2_base = 4000;
            m.flat_orient = 2;
            m.set_flat_route(6, 6);
        }
        assert_eq!(a.flat_sel2_code, 7);
        assert_eq!(b.flat_sel2_code, 7);
        assert_eq!(a.sel2_base, 4200);
        assert_eq!(b.sel2_base, 4200);
        // Blue departure (blue route 2) does not trigger blue-copy evidence.
        for m in [&mut a, &mut b] {
            m.flat_sel2_code = 0;
            m.sel2_base = 4000;
            m.flat_orient = 2;
            m.set_flat_route(4, 0);
        }
        assert_eq!(a.flat_sel2_code, 0);
        assert_eq!(b.flat_sel2_code, 0);
        assert_eq!(a.sel2_base, 4000);
        assert_eq!(b.sel2_base, 4000);
    }

    #[test]
    fn flat_v9_blue_departure_red_only_orientation() {
        let mut im = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        for y in 0..8 {
            for x in 0..16 {
                let idx = (y * 16 + x) * 3;
                im.samples[idx] = 10; // R-G
                im.samples[idx + 1] = 100; // G
                im.samples[idx + 2] = 20; // B-G
            }
        }
        // Activity 0 (code 1), green innovation 0, red innovation +2.
        let idx = (5 * 16 + 5) * 3;
        im.samples[idx] = 12;
        let mut v8 = flat_top5_v9_model(false, false);
        let mut v9 = flat_top5_v9_model(true, false);
        for m in [&mut v8, &mut v9] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_eq!(v8.flat_sel2_code, 1);
        assert_eq!(v9.flat_sel2_code, 1);
        assert_eq!(v8.flat_orient, 2);
        assert_eq!(v9.sel2_base, v8.sel2_base + 16);
        // Zero red innovation keeps the V8 orientation.
        let mut zero = im.clone();
        zero.samples[idx] = 10;
        let mut v8z = flat_top5_v9_model(false, false);
        let mut v9z = flat_top5_v9_model(true, false);
        for m in [&mut v8z, &mut v9z] {
            m.start_byte(&zero, 5, 5, 0, 0);
            m.start_byte(&zero, 5, 5, 2, 0);
        }
        assert_eq!(v9z.sel2_base, v8z.sel2_base);
        // Nonzero green innovation keeps the V8 orientation.
        let mut eg = im.clone();
        eg.samples[idx + 1] = 104;
        let mut v8e = flat_top5_v9_model(false, false);
        let mut v9e = flat_top5_v9_model(true, false);
        for m in [&mut v8e, &mut v9e] {
            m.start_byte(&eg, 5, 5, 0, 0);
            m.start_byte(&eg, 5, 5, 2, 0);
        }
        assert_eq!(v9e.sel2_base, v8e.sel2_base);
        // Planar streams bypass the V9 blue interior change.
        let mut p8 = flat_top5_v9_model(false, true);
        let mut p9 = flat_top5_v9_model(true, true);
        for m in [&mut p8, &mut p9] {
            m.start_byte(&im, 5, 5, 0, 0);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_eq!(p9.sel2_base, p8.sel2_base);
    }

    #[test]
    fn flat_v9_live_descriptor_update_matches_checked_update() {
        for rescue_path in [false, true] {
            for pred in [0x5Au32, 0xA5, 0x00, 0xff] {
                for bitpos in 0..8u32 {
                    let shift = 8 - bitpos;
                    let matching = pred >> shift;
                    let prefix_low = if rescue_path {
                        matching ^ 1
                    } else {
                        matching
                    };
                    for bit in 0..=1u32 {
                        let mut a = PredExpert::new();
                        let mut b = PredExpert::new();
                        for e in [&mut a, &mut b] {
                            e.set_rel(pred);
                        }
                        let mid =
                            ((prefix_low << shift) as i32) + (1 << (shift - 1));
                        let pa = a.predict_rescue_rel_base(
                            bitpos,
                            prefix_low,
                            shift,
                            2 << 5,
                            true,
                            mid,
                            1 << (shift - 1),
                        );
                        let pb = b.predict_rescue_rel_base(
                            bitpos,
                            prefix_low,
                            shift,
                            2 << 5,
                            true,
                            mid,
                            1 << (shift - 1),
                        );
                        assert_eq!(pa, pb);
                        assert_eq!(a.desc, b.desc);
                        let d = a.desc;
                        assert_eq!(d & DESC_SKIP, 0);
                        let target = bit as i32 * 65535;
                        a.update_live_desc(bit, target);
                        b.update_desc(bit, target);
                        let idx = (d & 0x0fff) as usize;
                        if d & DESC_CONF != 0 {
                            assert_eq!(
                                a.conf.p_premasked(idx),
                                b.conf.p_premasked(idx),
                                "conf pred={pred} bitpos={bitpos} bit={bit}"
                            );
                        } else {
                            assert_eq!(
                                a.rescue.p_premasked(idx),
                                b.rescue.p_premasked(idx),
                                "rescue pred={pred} bitpos={bitpos} bit={bit}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flat_v10_departure_predictors_context_and_routes() {
        let idx_at = |x: usize, y: usize, c: usize| (y * 16 + x) * 3 + c;
        let mut base = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![100u16; 16 * 8 * 3],
        };
        // P10a: red and green activity-0 departures toward UR, bank event,
        // and unchanged V9/V10 on borders and planar streams.
        let mut red = base.clone();
        red.samples[idx_at(6, 4, 0)] = 104;
        let mut v9 = flat_top5_v10_model(false, false);
        let mut v10 = flat_top5_v10_model(true, false);
        v9.start_byte(&red, 5, 5, 0, 0);
        v10.start_byte(&red, 5, 5, 0, 0);
        assert_eq!(v9.preds[4].pred, 100);
        assert_eq!(v10.preds[4].pred, 101);
        assert_eq!(v9.preds[4].conf_lo, 100);
        assert_eq!(v10.preds[4].conf_lo, 101 | (1 << 11));
        // C10a2/C10a3 red slot-12 directional departure context.
        let salt1 = mix2(0x9E37_79B1, 0x5EED_1234);
        let l = 100u32;
        let d = flat_s(104 - 100);
        let q = (d.clamp(-2, 2) + 2) as u32;
        let key = (l << 4) | (q << 1) | 1;
        assert_eq!(v10.hashes[12], mix2(salt1 ^ 0x6D2B_79F5, key));
        assert_eq!(
            v9.hashes[12],
            mix2(mix2(salt1, l), mix2(100, 100))
        );
        // Green departure: old23 is also exactly L; red step uses raw delta.
        let mut green = base.clone();
        green.samples[idx_at(6, 4, 1)] = 104;
        let mut g9 = flat_top5_v10_model(false, false);
        let mut g10 = flat_top5_v10_model(true, false);
        for m in [&mut g9, &mut g10] {
            m.start_byte(&green, 5, 5, 0, 0);
            m.start_byte(&green, 5, 5, 1, 0);
        }
        assert_eq!(g9.preds[4].pred, 100);
        assert_eq!(g10.preds[4].pred, 101);
        assert_eq!(g9.preds[4].conf_lo, 100);
        assert_eq!(g10.preds[4].conf_lo, 101 | (1 << 11));
        // Border (x + 1 == width) and planar streams preserve V9 exactly.
        for &(x, y) in &[(15usize, 5usize), (5, 0)] {
            let mut a = flat_top5_v10_model(false, false);
            let mut b = flat_top5_v10_model(true, false);
            for m in [&mut a, &mut b] {
                m.start_byte(&base, x, y, 0, 0);
            }
            assert_eq!(a.preds[4].pred, b.preds[4].pred);
            assert_eq!(a.preds[4].conf_lo, b.preds[4].conf_lo);
        }
        let mut pa = flat_top5_v10_model(false, true);
        let mut pb = flat_top5_v10_model(true, true);
        pa.start_byte(&red, 5, 5, 0, 0);
        pb.start_byte(&red, 5, 5, 0, 0);
        assert_eq!(pa.preds[4].pred, pb.preds[4].pred);
        assert_eq!(pa.preds[4].conf_lo, pb.preds[4].conf_lo);
        assert_eq!(pa.hashes[12], pb.hashes[12]);

        // Blue activity-0 plateau with green innovation +2; blue UR differs
        // to exercise C10b support/opposition tagging.
        let mut blue_base = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: Vec::with_capacity(16 * 8 * 3),
        };
        for _ in 0..16 * 8 {
            blue_base.samples.extend_from_slice(&[10, 100, 20]);
        }
        let bidx = idx_at(5, 5, 0);
        blue_base.samples[bidx + 1] = 102; // green innovation +2
        blue_base.samples[bidx] = 8; // raw red current 110 -> er 0
        let salt3 = mix2(3u32.wrapping_mul(0x9E37_79B1), 0x5EED_1234);
        let old_key = (20u32 << 3) | 5;
        let old_hash = mix2(salt3 ^ 0xD1B5_4A35, old_key);
        // Opposition: du = +2, eg = +2 (same sign) -> tagged key.
        let mut opp = blue_base.clone();
        opp.samples[idx_at(6, 4, 2)] = 22;
        let mut o9 = flat_top5_v10_model(false, false);
        let mut o10 = flat_top5_v10_model(true, false);
        for m in [&mut o9, &mut o10] {
            m.start_byte(&opp, 5, 5, 0, 0);
            m.start_byte(&opp, 5, 5, 2, 0);
        }
        assert_eq!(o9.hashes[12], old_hash);
        assert_eq!(
            o10.hashes[12],
            mix2(salt3 ^ 0xD1B5_4A35, 0x1000 | (20 << 4) | (5 << 1))
        );
        assert_ne!(o10.hashes[12], o9.hashes[12]);
        // Agreement: du = -2, eg = +2 -> preserved V6 row.
        let mut agree = blue_base.clone();
        agree.samples[idx_at(6, 4, 2)] = 18;
        let mut a9 = flat_top5_v10_model(false, false);
        let mut a10 = flat_top5_v10_model(true, false);
        for m in [&mut a9, &mut a10] {
            m.start_byte(&agree, 5, 5, 0, 0);
            m.start_byte(&agree, 5, 5, 2, 0);
        }
        assert_eq!(a10.hashes[12], old_hash);
        assert_eq!(a9.hashes[12], old_hash);

        // M10a: blue departure code 7 orientation routing by red residual.
        let mut blue = blue_base.clone();
        blue.samples[idx_at(6, 4, 2)] = 20; // uniform blue activity 0
        let mut b9 = flat_top5_v10_model(false, false);
        let mut b10 = flat_top5_v10_model(true, false);
        for m in [&mut b9, &mut b10] {
            m.start_byte(&blue, 5, 5, 0, 0);
            m.start_byte(&blue, 5, 5, 2, 0);
        }
        assert_eq!(b9.flat_sel2_code, 7);
        assert_eq!(b10.flat_sel2_code, 7);
        let old_orient = b9.flat_orient as isize;
        assert_eq!(
            b10.sel2_base as isize,
            b9.sel2_base as isize - old_orient * 16
        );
        // er == eg == +2 routes orientation row 3 instead of generic row.
        blue.samples[bidx] = 10; // raw red 112 -> er 2
        let mut e9 = flat_top5_v10_model(false, false);
        let mut e10 = flat_top5_v10_model(true, false);
        for m in [&mut e9, &mut e10] {
            m.start_byte(&blue, 5, 5, 0, 0);
            m.start_byte(&blue, 5, 5, 2, 0);
        }
        assert_eq!(e10.flat_sel2_code, 7);
        assert_eq!(
            e10.sel2_base as isize,
            e9.sel2_base as isize + (3 - old_orient) * 16
        );
        // er nonzero and != eg keeps the V9 orientation row.
        blue.samples[bidx] = 9; // raw red 111 -> er 1
        let mut n9 = flat_top5_v10_model(false, false);
        let mut n10 = flat_top5_v10_model(true, false);
        for m in [&mut n9, &mut n10] {
            m.start_byte(&blue, 5, 5, 0, 0);
            m.start_byte(&blue, 5, 5, 2, 0);
        }
        assert_eq!(n10.sel2_base, n9.sel2_base);
        // Planar streams keep the V9 orientation.
        let mut blue_p = blue.clone();
        blue_p.samples[bidx] = 8;
        let mut p9 = flat_top5_v10_model(false, true);
        let mut p10 = flat_top5_v10_model(true, true);
        for m in [&mut p9, &mut p10] {
            m.start_byte(&blue_p, 5, 5, 0, 0);
            m.start_byte(&blue_p, 5, 5, 2, 0);
        }
        assert_eq!(p10.sel2_base, p9.sel2_base);
        assert_eq!(p9.flat_sel2_code, 1);
        assert_eq!(p10.flat_sel2_code, 1);
    }

    #[test]
    fn flat_v10_expert_padded_stretch_matches_old_all_states() {
        let padded = std::sync::LazyLock::force(&crate::tables::STRETCH_PADDED);
        let stretch = std::sync::LazyLock::force(&crate::tables::STRETCH);
        let mut e = ExpertTable::<4096, 63>::new();
        for p16 in 0..=65535u32 {
            e.slots[0] = p16;
            let p = e.p_premasked(0) as usize;
            let raw = e.raw_premasked(0);
            assert_eq!(padded[raw], stretch[p], "p16={p16}");
            assert_eq!(padded[4096 - raw], stretch[4096 - p], "inv p16={p16}");
        }
    }

    fn feed_model_byte(
        m: &mut Model<N_MODELS_V11, N_PRED_EXPERTS_V14, N_INPUTS_V14>,
        img: &ImageData,
        x: usize,
        y: usize,
        c: usize,
        byte: u8,
    ) {
        m.start_byte(img, x, y, c, 0);
        for k in 0..8u32 {
            let bit = ((byte >> (7 - k)) & 1) as u32;
            let _ = m.predict();
            m.update(bit);
        }
        m.end_byte(byte);
    }

    #[test]
    fn flat_v6_fast_bypass_matches_full_start_for_match_and_source_cache() {
        let (w, h) = (16usize, 7usize);
        let mut samples = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                samples.push(((x * 17 + y * 31) & 0xff) as u16);
                samples.push(((x * 5 + y * 13 + 40) & 0xff) as u16);
                samples.push(((x * 7 + y * 3 + 90) & 0xff) as u16);
            }
        }
        let img = ImageData {
            width: w as u32,
            height: h as u32,
            channels: 3,
            bits: 8,
            samples,
        };
        let targets = [
            (0usize, 0usize),
            (1, 0),
            (0, 1),
            (4, 4),
            (5, 4),
            (8, 5),
            (15, 6),
        ];
        for &(tx, ty) in &targets {
            let mut full = flat_top5_v6_model(true, false);
            let mut fast = flat_top5_v6_model(true, false);
            // Feed all preceding bytes with the ordinary path so both models
            // start with identical match/source state.
            'feed: for y in 0..h {
                for x in 0..w {
                    for c in 0..3usize {
                        if x == tx && y == ty && c == 0 {
                            break 'feed;
                        }
                        let b = img.samples[(y * w + x) * 3 + c] as u8;
                        feed_model_byte(&mut full, &img, x, y, c, b);
                        feed_model_byte(&mut fast, &img, x, y, c, b);
                    }
                }
            }
            full.start_byte(&img, tx, ty, 0, 0);
            fast.start_bypass_red_byte(&img, tx, ty, 0);
            let a = &full.src_cache;
            let b = &fast.src_cache;
            assert_eq!(
                (a.valid, a.x, a.y, a.l, a.u, a.ul, a.ur, a.med, a.raw_high, a.phase),
                (b.valid, b.x, b.y, b.l, b.u, b.ul, b.ur, b.med, b.raw_high, b.phase),
                "source cache at {tx},{ty}"
            );
            assert_eq!(full.raw_prev, fast.raw_prev);
            assert_eq!(full.raw_cur, fast.raw_cur);
            assert_eq!(
                (full.phase_xm, full.phase_ym),
                (fast.phase_xm, fast.phase_ym)
            );
            let red = img.samples[(ty * w + tx) * 3] as u8;
            full.bypass_byte(red);
            fast.bypass_byte(red);
            full.end_byte(red);
            fast.end_byte(red);
            // Subsequent green/blue predictions must stay bit-identical,
            // which exercises both match-model and source-cache state.
            for c in 1..3usize {
                full.start_byte(&img, tx, ty, c, 0);
                fast.start_byte(&img, tx, ty, c, 0);
                let b = img.samples[(ty * w + tx) * 3 + c] as u8;
                for k in 0..8u32 {
                    let bit = ((b >> (7 - k)) & 1) as u32;
                    let pf = full.predict();
                    let ps = fast.predict();
                    assert_eq!(pf, ps, "predict at {tx},{ty} c{c} bit{k}");
                    full.update(bit);
                    fast.update(bit);
                }
                full.end_byte(b);
                fast.end_byte(b);
            }
        }
    }

    #[test]
    fn flat_v11_blue_med_disagreement_and_red_return() {
        let idx_at = |x: usize, y: usize, c: usize| (y * 16 + x) * 3 + c;
        let base = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![100u16; 16 * 8 * 3],
        };
        let mut blue_img = |u_b: u16, ul_b: u16, cur_r: u16, cur_g: u16| {
            let mut im = base.clone();
            for y in 0..8 {
                for x in 0..16 {
                    im.samples[idx_at(x, y, 0)] = 10;
                    im.samples[idx_at(x, y, 1)] = 100;
                    im.samples[idx_at(x, y, 2)] = 20;
                }
            }
            im.samples[idx_at(5, 4, 2)] = u_b;
            im.samples[idx_at(4, 4, 2)] = ul_b;
            im.samples[idx_at(5, 5, 0)] = cur_r;
            im.samples[idx_at(5, 5, 1)] = cur_g;
            im
        };
        let salt3 = mix2(3u32.wrapping_mul(0x9E37_79B1), 0x5EED_1234);
        // C11a: zero-error blue MED agreement keeps suffix 6; disagreement
        // splits by signed off into suffixes 14/15.
        let agree = blue_img(20, 22, 10, 100);
        let pos = blue_img(200, 20, 10, 100);
        let neg = blue_img(50, 20, 10, 100);
        for (img, expected_key) in [
            (&agree, (20u32 << 4) | 6),
            (&pos, (200u32 << 4) | 15),
            (&neg, (50u32 << 4) | 14),
        ] {
            let mut v10 = flat_top5_v11_model(false, false);
            let mut v11 = flat_top5_v11_model(true, false);
            for m in [&mut v10, &mut v11] {
                m.start_byte(img, 5, 5, 0, 0);
                m.start_byte(img, 5, 5, 2, 0);
            }
            assert_eq!(
                v11.hashes[12],
                mix2(salt3 ^ 0xA24B_AED5, expected_key)
            );
            if expected_key & 15 == 6 {
                assert_eq!(v11.hashes[12], v10.hashes[12]);
            } else {
                assert_ne!(v11.hashes[12], v10.hashes[12]);
            }
        }
        let mut p10 = flat_top5_v11_model(false, false);
        let mut p11 = flat_top5_v11_model(true, false);
        for m in [&mut p10, &mut p11] {
            m.start_byte(&pos, 5, 5, 0, 0);
            m.start_byte(&pos, 5, 5, 2, 0);
        }
        let mut n11 = flat_top5_v11_model(true, false);
        n11.start_byte(&neg, 5, 5, 0, 0);
        n11.start_byte(&neg, 5, 5, 2, 0);
        assert_ne!(p11.hashes[12], n11.hashes[12]);
        // C11b: red-only error (eg == 0, er != 0) subdivides agreeing MED
        // by red-error sign outside the existing 12-bit key space, and keeps
        // the old suffix-7 key when MED estimates disagree.
        let er_pos_agree = blue_img(20, 22, 11, 100);
        let er_neg_agree = blue_img(20, 22, 9, 100);
        let er_disagree = blue_img(50, 20, 11, 100);
        for (img, expected) in [
            (&er_pos_agree, 0x1000u32 | (20 << 1) | 1),
            (&er_neg_agree, 0x1000u32 | (20 << 1)),
            (&er_disagree, (50u32 << 4) | 7),
        ] {
            let mut v11 = flat_top5_v11_model(true, false);
            v11.start_byte(img, 5, 5, 0, 0);
            v11.start_byte(img, 5, 5, 2, 0);
            assert_eq!(v11.hashes[12], mix2(salt3 ^ 0xA24B_AED5, expected));
        }
        // Planar blue streams and activity-0 blue streams keep V10 hashes.
        for img in [&agree, &pos, &er_pos_agree] {
            let mut a = flat_top5_v11_model(false, true);
            let mut b = flat_top5_v11_model(true, true);
            for m in [&mut a, &mut b] {
                m.start_byte(img, 5, 5, 0, 0);
                m.start_byte(img, 5, 5, 2, 0);
            }
            assert_eq!(a.hashes[12], b.hashes[12]);
        }

        // P11a: red departure returns one step toward LL when UR == L and
        // LL != L at activity 0 (also when UU differs, relaxed condition).
        let mut red = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![100u16; 16 * 8 * 3],
        };
        red.samples[idx_at(3, 5, 0)] = 104; // LL
        red.samples[idx_at(6, 4, 0)] = 100; // UR == L
        red.samples[idx_at(5, 3, 0)] = 120; // UU ignored by relaxed check
        let mut r10 = flat_top5_v11_model(false, false);
        let mut r11 = flat_top5_v11_model(true, false);
        r10.start_byte(&red, 5, 5, 0, 0);
        r11.start_byte(&red, 5, 5, 0, 0);
        assert_eq!(r10.preds[4].pred, 100);
        assert_eq!(r11.preds[4].pred, 101);
        assert_eq!(r10.preds[4].conf_lo, 100);
        assert_eq!(r11.preds[4].conf_lo, 101);
        assert_eq!(r10.flat_lane3_off, r11.flat_lane3_off);
        assert_eq!(r10.flat_lane3_mask, r11.flat_lane3_mask);
        // V10 priority preserved when UR != L (both take P10a).
        let mut prio = red.clone();
        prio.samples[idx_at(6, 4, 0)] = 104;
        let mut p10 = flat_top5_v11_model(false, false);
        let mut p11 = flat_top5_v11_model(true, false);
        p10.start_byte(&prio, 5, 5, 0, 0);
        p11.start_byte(&prio, 5, 5, 0, 0);
        assert_eq!(p10.preds[4].pred, p11.preds[4].pred);
        assert_eq!(p10.preds[4].conf_lo, p11.preds[4].conf_lo);
        // Border, non-zero activity, and planar streams stay on V10.
        for &(x, y) in &[(15usize, 5usize), (5, 0)] {
            let mut a = flat_top5_v11_model(false, false);
            let mut b = flat_top5_v11_model(true, false);
            a.start_byte(&red, x, y, 0, 0);
            b.start_byte(&red, x, y, 0, 0);
            assert_eq!(a.preds[4].pred, b.preds[4].pred);
            assert_eq!(a.preds[4].conf_lo, b.preds[4].conf_lo);
        }
        let mut act = red.clone();
        act.samples[idx_at(5, 4, 0)] = 102; // L != U -> activity != 0
        let mut a10 = flat_top5_v11_model(false, false);
        let mut a11 = flat_top5_v11_model(true, false);
        a10.start_byte(&act, 5, 5, 0, 0);
        a11.start_byte(&act, 5, 5, 0, 0);
        assert_eq!(a10.preds[4].pred, a11.preds[4].pred);
        let mut pa = flat_top5_v11_model(false, true);
        let mut pb = flat_top5_v11_model(true, true);
        pa.start_byte(&red, 5, 5, 0, 0);
        pb.start_byte(&red, 5, 5, 0, 0);
        assert_eq!(pa.preds[4].pred, pb.preds[4].pred);
        assert_eq!(pa.preds[4].conf_lo, pb.preds[4].conf_lo);
    }

    #[test]
    fn flat_v11_byte_salts_match_mix2() {
        for c in 0..3usize {
            let ch = c as u32 + 1;
            assert_eq!(
                FLAT_BYTE_SALTS[c],
                mix2(ch.wrapping_mul(0x9E37_79B1), 0x5EED_1234),
                "channel {c}"
            );
        }
        // Non-zero aux / channel >= 3 fallback still matches the formula.
        for &(c, aux) in &[(0usize, 1u32), (2, 7), (3, 0), (4, 2)] {
            let ch = c as u32 + 1;
            let salt = if aux == 0 && c < 3 {
                FLAT_BYTE_SALTS[c]
            } else {
                mix2(
                    ch.wrapping_mul(0x9E37_79B1) ^ aux.wrapping_mul(0x85EB_CA77),
                    0x5EED_1234,
                )
            };
            assert_eq!(
                salt,
                mix2(
                    ch.wrapping_mul(0x9E37_79B1) ^ aux.wrapping_mul(0x85EB_CA77),
                    0x5EED_1234
                )
            );
        }
    }

    #[test]
    fn flat_v12_blue_context_departure_and_reliability_route() {
        let idx_at = |x: usize, y: usize, c: usize| (y * 16 + x) * 3 + c;
        let base = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        let mut plateau = base.clone();
        for y in 0..8 {
            for x in 0..16 {
                plateau.samples[idx_at(x, y, 0)] = 10;
                plateau.samples[idx_at(x, y, 1)] = 100;
                plateau.samples[idx_at(x, y, 2)] = 20;
            }
        }
        let a11 = flat_top5_v12_model(false, false);
        let a12 = flat_top5_v12_model(true, false);
        assert!(!a11.flat_v12 && a12.flat_v12);
        assert_eq!(
            a12.hashes[0],
            a11.hashes[0]
        );

        // C12a: active blue with both raw/chroma residual errors nonzero and
        // unequal splits on the sign of their difference in the 0x2000 range.
        let mut found = false;
        'find_c12a: for &(cr, cg) in &[(10u16, 100u16), (22, 108), (250, 40)] {
            for &(bl, bu, bul) in &[
                (30u16, 20u16, 15u16),
                (12, 28, 40),
                (200, 40, 90),
                (0, 255, 128),
            ] {
                let mut im = plateau.clone();
                im.samples[idx_at(5, 5, 0)] = cr;
                im.samples[idx_at(5, 5, 1)] = cg;
                im.samples[idx_at(4, 5, 2)] = bl;
                im.samples[idx_at(5, 4, 2)] = bu;
                im.samples[idx_at(4, 4, 2)] = bul;
                let mut v11 = flat_top5_v12_model(false, false);
                let mut v12 = flat_top5_v12_model(true, false);
                v11.start_byte(&im, 5, 5, 0, 0);
                let med_raw = v11.src_cache.med;
                let er = flat_b(cr as i32 + cg as i32) - (med_raw & 0xff) as i32;
                let eg = cg as i32 - ((med_raw >> 8) & 0xff) as i32;
                let de = er - eg;
                let activity = flat_s(bl as i32 - bu as i32).unsigned_abs()
                    + flat_s(bu as i32 - bul as i32).unsigned_abs();
                if activity == 0 || er == 0 || eg == 0 || de == 0 {
                    continue;
                }
                v11.start_byte(&im, 5, 5, 2, 0);
                v12.start_byte(&im, 5, 5, 0, 0);
                v12.start_byte(&im, 5, 5, 2, 0);
                let qg = (eg.clamp(-3, 3) + 3) as u32;
                let med = v12.flat_med_ref as u32;
                let key = 0x2000 | (med << 4) | (qg << 1) | (de > 0) as u32;
                assert_eq!(
                    v12.hashes[12],
                    mix2(FLAT_BYTE_SALTS[2] ^ 0xA24B_AED5, key)
                );
                assert_ne!(v12.hashes[12], v11.hashes[12]);
                found = true;
                break 'find_c12a;
            }
        }
        assert!(found, "expected a C12a trigger case");

        // P12a: blue activity-0 departure with UR != L takes one step toward
        // UR and drops out of the P16 confidence bank.
        let mut dep = plateau.clone();
        dep.samples[idx_at(6, 4, 2)] = 24;
        let mut p11 = flat_top5_v12_model(false, false);
        let mut p12 = flat_top5_v12_model(true, false);
        for m in [&mut p11, &mut p12] {
            m.start_byte(&dep, 5, 5, 0, 0);
            m.start_byte(&dep, 5, 5, 2, 0);
        }
        assert_eq!(p11.preds[2].pred, 20);
        assert_eq!(p12.preds[2].pred, 21);
        assert_eq!(p11.preds[2].conf_lo, 20 | (1 << 11));
        assert_eq!(p12.preds[2].conf_lo, 21);
        assert_eq!(p11.flat_lane3_off, p12.flat_lane3_off);
        assert_eq!(p11.flat_lane3_mask, p12.flat_lane3_mask);
        // Planar blue streams bypass P12a.
        let mut pa = flat_top5_v12_model(false, true);
        let mut pb = flat_top5_v12_model(true, true);
        pa.start_byte(&dep, 5, 5, 0, 0);
        pa.start_byte(&dep, 5, 5, 2, 0);
        pb.start_byte(&dep, 5, 5, 0, 0);
        pb.start_byte(&dep, 5, 5, 2, 0);
        assert_eq!(pa.preds[2].pred, pb.preds[2].pred);

        // M12a2: blue activity 4..11 (code 2) left-exact cost-0 route picks
        // orientation 0 regardless of the spatial gradient orientation.
        let mut route = plateau.clone();
        route.samples[idx_at(4, 5, 2)] = 23;
        route.samples[idx_at(4, 4, 2)] = 21;
        let mut r11 = flat_top5_v12_model(false, false);
        let mut r12 = flat_top5_v12_model(true, false);
        for m in [&mut r11, &mut r12] {
            m.start_byte(&route, 5, 5, 0, 0);
            m.start_byte(&route, 5, 5, 2, 0);
        }
        assert_eq!(r11.flat_sel2_code, 2);
        assert_eq!(r12.flat_sel2_code, 2);
        assert_eq!(r11.flat_orient, 2);
        assert_eq!(r12.sel2_base + 32, r11.sel2_base);
    }

    #[test]
    fn flat_v13_residual_bin_tables_and_stretch_differential() {
        for &chroma in &[false, true] {
            let table = if chroma {
                &FLAT_RES_BIN_CHROMA
            } else {
                &FLAT_RES_BIN_GREEN
            };
            for pred in 0..=255i32 {
                for mid in 0..=255i32 {
                    let delta = mid - pred;
                    let d = if chroma {
                        -flat_s(-delta)
                    } else {
                        delta
                    };
                    let expected =
                        FLAT_RES_MAG[d.unsigned_abs() as usize] | (((d < 0) as u8) << 4);
                    assert_eq!(
                        table[(mid + 255 - pred) as usize],
                        expected,
                        "chroma={chroma} pred={pred} mid={mid}"
                    );
                }
            }
        }
        let stretch = &crate::tables::STRETCH_PADDED;
        for &chroma in &[false, true] {
            let table = if chroma {
                &FLAT_RES_BIN_CHROMA
            } else {
                &FLAT_RES_BIN_GREEN
            };
            for pred in 0..=255u32 {
                for bitpos in 0..=7u32 {
                    let shift = 8 - bitpos;
                    let half = 1i32 << (shift - 1);
                    for prefix_low in 0..(1u32 << bitpos) {
                        let mid = ((prefix_low << shift) as i32) + half;
                        let mut old = PredExpert::new();
                        let mut new = PredExpert::new();
                        old.set_rel(pred);
                        new.set_rel(pred);
                        let p_old = old.predict_rescue_rel_base(
                            bitpos, prefix_low, shift, 0, chroma, mid, half,
                        );
                        let p_new = new.predict_rescue_rel_base_stretch(
                            bitpos, prefix_low, shift, 0, table, mid, half, stretch,
                        );
                        assert_eq!(new.desc, old.desc);
                        assert_eq!(
                            p_new, stretch[p_old as usize] as i32,
                            "chroma={chroma} pred={pred} bitpos={bitpos} prefix={prefix_low}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn flat_v13_raw_blue_plateau_and_code3_reliability_route() {
        let idx_at = |x: usize, y: usize, c: usize| (y * 16 + x) * 3 + c;
        let mut im = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        for y in 0..8 {
            for x in 0..16 {
                im.samples[idx_at(x, y, 0)] = 10;
                im.samples[idx_at(x, y, 1)] = 100;
                im.samples[idx_at(x, y, 2)] = 20;
            }
        }
        // P13a: raw-blue neighbours L/U/UL all agree (raw B=120) while the
        // current red/green residuals and stored-blue activity are nonzero.
        im.samples[idx_at(4, 5, 1)] = 100;
        im.samples[idx_at(4, 5, 2)] = 20;
        im.samples[idx_at(5, 4, 1)] = 96;
        im.samples[idx_at(5, 4, 2)] = 24;
        im.samples[idx_at(4, 4, 1)] = 98;
        im.samples[idx_at(4, 4, 2)] = 22;
        im.samples[idx_at(5, 5, 0)] = 12;
        im.samples[idx_at(5, 5, 1)] = 104;
        im.samples[idx_at(5, 5, 2)] = 24;
        let mut v12 = flat_top5_v13_model(false, false);
        let mut v13 = flat_top5_v13_model(true, false);
        assert!(!v12.flat_v13 && v13.flat_v13);
        for m in [&mut v12, &mut v13] {
            prime_flat_v13(m, &im, 5, 5);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_ne!(v12.preds[3].pred, v13.preds[3].pred);
        assert_eq!(v13.preds[3].pred, 16); // flat_b(med raw blue 120 - G 104)
        // Planar streams bypass P13a.
        let mut p12 = flat_top5_v13_model(false, true);
        let mut p13 = flat_top5_v13_model(true, true);
        for m in [&mut p12, &mut p13] {
            prime_flat_v13(m, &im, 5, 5);
            m.start_byte(&im, 5, 5, 2, 0);
        }
        assert_eq!(p12.preds[3].pred, p13.preds[3].pred);

        // M13a: low-activity blue red-only route (code 3) with raw-blue
        // four-neighbour plateau picks orientation 0, while a three-neighbour
        // plateau (UR disagreeing) picks orientation 3.
        let mut four = ImageData {
            width: 16,
            height: 8,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 16 * 8 * 3],
        };
        for y in 0..8 {
            for x in 0..16 {
                four.samples[idx_at(x, y, 0)] = 10;
                four.samples[idx_at(x, y, 1)] = 100;
                four.samples[idx_at(x, y, 2)] = 20;
            }
        }
        four.samples[idx_at(4, 5, 1)] = 100;
        four.samples[idx_at(4, 5, 2)] = 20; // raw B 120
        four.samples[idx_at(5, 4, 1)] = 99;
        four.samples[idx_at(5, 4, 2)] = 21; // raw B 120
        four.samples[idx_at(4, 4, 1)] = 98;
        four.samples[idx_at(4, 4, 2)] = 22; // raw B 120
        four.samples[idx_at(6, 4, 1)] = 100;
        four.samples[idx_at(6, 4, 2)] = 20; // raw B 120
        four.samples[idx_at(5, 5, 0)] = 11;
        four.samples[idx_at(5, 5, 1)] = 100;
        four.samples[idx_at(5, 5, 2)] = 20;
        let mut f12 = flat_top5_v13_model(false, false);
        let mut f13 = flat_top5_v13_model(true, false);
        for m in [&mut f12, &mut f13] {
            prime_flat_v13(m, &four, 5, 5);
            m.start_byte(&four, 5, 5, 2, 0);
        }
        assert_eq!(f12.flat_sel2_code, 3);
        assert_eq!(f13.flat_sel2_code, 3);
        assert_ne!(f12.sel2_base, f13.sel2_base);

        let mut three = four.clone();
        three.samples[idx_at(6, 4, 1)] = 101; // UR raw B 121 != 120
        let mut t12 = flat_top5_v13_model(false, false);
        let mut t13 = flat_top5_v13_model(true, false);
        for m in [&mut t12, &mut t13] {
            prime_flat_v13(m, &three, 5, 5);
            m.start_byte(&three, 5, 5, 2, 0);
        }
        assert_eq!(t13.flat_sel2_code, 3);
        assert_ne!(t12.sel2_base, t13.sel2_base);
        // V13 orientation 0 (four-neighbour plateau) vs orientation 3
        // (three-neighbour plateau): one orientation step is 16.
        assert_eq!(f13.sel2_base + 48, t13.sel2_base);
    }

    #[test]
    fn flat_v14_q4_pair_mix_table_and_slot8_hash_differential() {
        for i in 0..256usize {
            let expected = mix2((i >> 4) as u32, (i & 15) as u32);
            assert_eq!(Q4_PAIR_MIX[i], expected, "entry {i}");
        }
        let salts = [
            0u32,
            1,
            FLAT_BYTE_SALTS[0],
            FLAT_BYTE_SALTS[1],
            FLAT_BYTE_SALTS[2],
            0xDEAD_BEEF,
        ];
        for &salt in &salts {
            for ql in 0..16u32 {
                for qu in 0..16u32 {
                    for qul in 0..16u32 {
                        for qur in 0..16u32 {
                            let direct = mix2(mix2(mix2(ql, qu), mix2(qul, qur)), salt);
                            let a = Q4_PAIR_MIX[((ql << 4) | qu) as usize];
                            let b = Q4_PAIR_MIX[((qul << 4) | qur) as usize];
                            let table = mix2(mix2(a, b), salt);
                            assert_eq!(
                                table, direct,
                                "salt={salt:#x} q=({ql},{qu},{qul},{qur})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn flat_v14_green_plateau_departure_context_predictor_and_routes() {
        let idx_at = |x: usize, y: usize, c: usize| (y * 16 + x) * 3 + c;
        // Base green low-activity pattern around (5,5): green activity 2
        // (code 0), raw-red L/U/UL/UR all 110, dgrad = -1 (old orient 2).
        let mut low = flat_v14_base_image();
        low.samples[idx_at(5, 4, 0)] = 9; // keep raw R 110 while G = 101
        low.samples[idx_at(5, 4, 1)] = 101;
        low.samples[idx_at(5, 5, 0)] = 10;
        low.samples[idx_at(4, 5, 0)] = 10;

        let mut v13 = flat_top5_v14_model(false, false);
        let mut v14 = flat_top5_v14_model(true, false);
        assert!(!v13.flat_v14 && v14.flat_v14);
        for m in [&mut v13, &mut v14] {
            prime_flat_v13(m, &low, 5, 5);
            m.start_byte(&low, 5, 5, 0, 0);
            m.start_byte(&low, 5, 5, 1, 0);
        }
        assert_eq!(v13.flat_sel2_code, 0);
        assert_eq!(v14.flat_sel2_code, 0);
        let old_orient = v13.flat_orient as usize;
        assert_eq!(old_orient, 2);
        // M14a full: four-neighbour raw-red plateau routes orientation 0.
        assert_eq!(v14.sel2_base, v13.sel2_base - old_orient * 16);

        // Three-neighbour raw-red plateau (UR raw red differs): orientation 3.
        let mut three = low.clone();
        three.samples[idx_at(6, 4, 0)] = 11; // raw R 111, stored G stays 100
        let mut t13 = flat_top5_v14_model(false, false);
        let mut t14 = flat_top5_v14_model(true, false);
        for m in [&mut t13, &mut t14] {
            prime_flat_v13(m, &three, 5, 5);
            m.start_byte(&three, 5, 5, 0, 0);
            m.start_byte(&three, 5, 5, 1, 0);
        }
        assert_eq!(t13.flat_sel2_code, 0);
        assert_eq!(t14.flat_sel2_code, 0);
        assert_eq!(t14.sel2_base, t13.sel2_base + (3 - t13.flat_orient as usize) * 16);

        // Non-plateau raw red with dgrad = -101 (old orient 3): full M14a
        // routes orientation 1 + (dgrad <= 0) = 2.
        let mut non = low.clone();
        non.samples[idx_at(5, 4, 0)] = 10; // raw red 111 (non-plateau)
        non.samples[idx_at(3, 5, 1)] = 200; // LL green -> dgrad -101
        let mut n13 = flat_top5_v14_model(false, false);
        let mut n14 = flat_top5_v14_model(true, false);
        for m in [&mut n13, &mut n14] {
            prime_flat_v13(m, &non, 5, 5);
            m.start_byte(&non, 5, 5, 0, 0);
            m.start_byte(&non, 5, 5, 1, 0);
        }
        assert_eq!(n13.flat_sel2_code, 0);
        assert_eq!(n14.flat_sel2_code, 0);
        assert_eq!(n13.flat_orient, 3);
        assert_eq!(n14.sel2_base as isize, n13.sel2_base as isize - 16);

        // Planar streams keep the exact V13 mixer route.
        let mut p13 = flat_top5_v14_model(false, true);
        let mut p14 = flat_top5_v14_model(true, true);
        for m in [&mut p13, &mut p14] {
            prime_flat_v13(m, &low, 5, 5);
            m.start_byte(&low, 5, 5, 0, 0);
            m.start_byte(&low, 5, 5, 1, 0);
        }
        assert_eq!(p13.sel2_base, p14.sel2_base);

        // M14b + C14a: flat green plateau (activity 0, code 1) with chroma
        // departure dd and UR green du covering rel=0/1/2 and dd=0.
        let flat = flat_v14_base_image();
        let mut flat_dd = flat.clone();
        flat_dd.samples[idx_at(5, 5, 0)] = 11; // dd = +1 vs left
        let salt1 = FLAT_BYTE_SALTS[1];
        for &(ur_g, dd_off, want_rel, want_q, sel_delta) in &[
            (100u16, 0i32, 0u32, 2u32, -2isize),
            (100, 1, 0, 3, -1),
            (101, 1, 2, 3, 1),
            (99, 1, 1, 3, 0),
        ] {
            let mut im = flat.clone();
            im.samples[idx_at(6, 4, 1)] = ur_g;
            if dd_off != 0 {
                im.samples[idx_at(5, 5, 0)] = 10 + dd_off as u16;
            }
            let mut a = flat_top5_v14_model(false, false);
            let mut b = flat_top5_v14_model(true, false);
            for m in [&mut a, &mut b] {
                prime_flat_v13(m, &im, 5, 5);
                m.start_byte(&im, 5, 5, 0, 0);
                m.start_byte(&im, 5, 5, 1, 0);
            }
            assert_eq!(a.flat_sel2_code, 1);
            assert_eq!(b.flat_sel2_code, 1);
            assert_eq!(
                b.sel2_base as isize,
                a.sel2_base as isize + sel_delta * 16,
                "ur_g={ur_g} dd_off={dd_off}"
            );
            let du = ur_g as i32 - 100;
            let dd = dd_off;
            let rel = if du == 0 {
                0
            } else if (du ^ dd) < 0 {
                1
            } else {
                2
            };
            assert_eq!(rel, want_rel);
            let key = (100u32 << 5) | (want_q << 2) | rel;
            assert_eq!(
                b.hashes[13],
                mix2(salt1 ^ 0x6D2B_79F5, key),
                "ur_g={ur_g} dd_off={dd_off}"
            );
        }

        // C14a border, saturation and activity guards preserve V13 slot 13.
        let mut border = flat.clone();
        border.samples[idx_at(15, 5, 0)] = 11;
        let mut b13 = flat_top5_v14_model(false, false);
        let mut b14 = flat_top5_v14_model(true, false);
        for m in [&mut b13, &mut b14] {
            prime_flat_v13(m, &border, 15, 5);
            m.start_byte(&border, 15, 5, 0, 0);
            m.start_byte(&border, 15, 5, 1, 0);
        }
        assert_eq!(b13.hashes[13], b14.hashes[13]);

        let mut sat = flat.clone();
        sat.samples[idx_at(4, 5, 0)] = 155; // left raw R 255
        sat.samples[idx_at(5, 5, 0)] = 156; // dd = +1, sat_r guards
        let mut s13 = flat_top5_v14_model(false, false);
        let mut s14 = flat_top5_v14_model(true, false);
        for m in [&mut s13, &mut s14] {
            prime_flat_v13(m, &sat, 5, 5);
            m.start_byte(&sat, 5, 5, 0, 0);
            m.start_byte(&sat, 5, 5, 1, 0);
        }
        assert_eq!(s13.flat_sel2_code, 1);
        assert_eq!(s14.flat_sel2_code, 1);
        assert_eq!(s13.hashes[13], s14.hashes[13]);
        assert_eq!(s13.sel2_base, s14.sel2_base);

        let mut active = flat.clone();
        active.samples[idx_at(5, 4, 1)] = 101; // activity 2, guard
        active.samples[idx_at(5, 5, 0)] = 11;
        let mut a13 = flat_top5_v14_model(false, false);
        let mut a14 = flat_top5_v14_model(true, false);
        for m in [&mut a13, &mut a14] {
            prime_flat_v13(m, &active, 5, 5);
            m.start_byte(&active, 5, 5, 0, 0);
            m.start_byte(&active, 5, 5, 1, 0);
        }
        assert_eq!(a13.flat_sel2_code, 0);
        assert_eq!(a14.flat_sel2_code, 0);
        assert_eq!(a13.hashes[13], a14.hashes[13]);
    }

}
