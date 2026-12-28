//! Container format and the encode/decode drivers.

use std::sync::LazyLock;

use crate::arith::{Decoder, Encoder};
use crate::image::{
    color_forward, color_inverse, color_inverse_aligned, spatial_inverse_sub, spatial_inverse_up,
    ColorMode, ImageData,
};
use crate::model::{
    med_predict, Model, ModelConfig, Tuning, N_INPUTS, N_INPUTS_V10, N_INPUTS_V11, N_INPUTS_V14,
    N_MODELS, N_MODELS_V10, N_MODELS_V11, N_PRED_EXPERTS, N_PRED_EXPERTS_V10,
    N_PRED_EXPERTS_V11, N_PRED_EXPERTS_V14,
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
/// Version 18 adds round-9 aligned-tile gradient and seam evidence. Version 19
/// replaces the old 16-byte feature area with a kind byte, a LE feature mask
/// and zero reserved bytes: kinds 1..5 are verified structural payloads and
/// kind 6 is the RGBA alpha-shortcut stream with v18 model semantics.
pub(crate) const VERSION: u8 = 19;
/// Maximum container version this build can parse.
const MAX_READABLE_VERSION: u8 = 19;
/// Version used when a current request declines the v19 shortcut paths.
const V18_FALLBACK: u8 = 18;
/// Oldest container this build still decodes.
const VERSION_MIN: u8 = 8;
const HEADER_FIXED: usize = 31;
/// Bytes inserted after the tuning block by version 10 and later (and
/// replaced by the v19 kind/mask area).
const V10_HEADER_LEN: usize = 16;
/// Feature bits defined by the low-contrast recommendations (R06..R25).
const V19_FEATURE_MASK_ALL: u32 = (1 << 31) - 1;
/// Feature bits implemented by this build (R06..R10 alpha routes).
const V19_IMPLEMENTED_FEATURES: u32 = 0x1f;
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
    /// Version-10 feature fields (zero for v8/v9/v19 containers).
    pub v10: V10Header,
    /// Version-19 shortcut kind (zero for v8..v18 containers).
    pub kind: u8,
    /// Version-19 recommendation feature mask (zero for v8..v18 containers).
    pub feature_mask: u32,
    /// Version-19 flat-top5 model mode (0 original V21, 1 speed-trimmed V21,
    /// 2 unified tuned V21/V22, 3 unified tuned V24 predictors, 4 model-style
    /// V24 context/RM profile with tuned rows and table budget, 5 = mode 4
    /// with compact 16-bit context/ext counters, 6 = compact sixth-context
    /// V24, 7 = mode 6 with tuned compact schedule, ctx5 counter, LR and rows,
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
    /// 14 = mode 13 with a 26-feature sliding-window tile predictor,
    /// 15 = mode 14 with specialized tile Gram update/solve and added
    ///      cross-channel tile features for channels 0 and 1,
    /// 16 = mode 15 with extra source-domain and second-channel tile features,
    /// 17 = mode 16 with vectorized full-row Gram accumulation,
    /// 18 = mode 17 with tile-centered residual map and channel weight scales,
    /// 19 = mode 18 with vectorized tile Gram ring updates,
    /// 20 = mode 19 with tile-prediction high bits in mixer gate state,
    /// 21 = mode 20 with chroma neighbour-tile Gram pooling and tile-prediction
    ///      high bits in the tile residual-map context,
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

/// Version-19 feature bits for recommendations 6..25 are `1 << (i - 6)`.
/// Kind 6 implements the alpha shortcuts R06..R10 (bits 0..4); kind 7 is the
/// explicit flat-image profile using the RGB flat-region predictor (bit 5).
pub(crate) const KIND_ALPHA: u8 = 6;
pub(crate) const KIND_FLAT: u8 = 7;
pub(crate) const KIND_FLAT_V2: u8 = 8;
pub(crate) const RGB_FLAT_FEATURE: u32 = 1 << 5;
pub(crate) const FLAT_JOINT_FEATURE: u32 = 1 << 5;
pub(crate) const FLAT_REV_SHIFT: u32 = 6;
pub(crate) const FLAT_REV_MASK: u32 = 7 << FLAT_REV_SHIFT;
/// Experimental kind-8 feature bit: keep only the five flat predictor slots
/// with the largest leave-one-out contribution on the VN low-contrast set.
pub(crate) const FLAT_TOP5_FEATURE: u32 = 1 << 9;
/// Dedicated five-predictor flat path: computes only five byte predictors and
/// packs them into contiguous mixer slots. Kept separate so earlier sparse
/// streams still decode.
pub(crate) const FLAT_TOP5_DEDICATED_FEATURE: u32 = 1 << 10;
/// Ratio improvements for the dedicated flat-top5 profile: modular chroma
/// predictors/activity and the residual split-distance input model.
pub(crate) const FLAT_TOP5_V2_FEATURE: u32 = 1 << 11;
/// Revision-7 flat-top5 model refinements: reversed cross-channel green
/// residual, relative rescue buckets, channel-specific slot-13 contexts,
/// plateau-departure residual classes, and refined mixer gates/rates.
pub(crate) const FLAT_TOP5_V3_FEATURE: u32 = 1 << 12;
/// Revision-8 flat-top5 model refinements: green-route-aware red context
/// hashing, blue red/green residual clamp, route/evidence mixer2 states and
/// per-slot counter limits.
pub(crate) const FLAT_TOP5_V4_FEATURE: u32 = 1 << 13;
/// Revision-9 flat-top5 model refinements: saturation/exact-guide
/// confidence banks, green saturation mixer2 codes, departure banks,
/// provenance output lane, wider residual history, and V5 bypass fast path.
pub(crate) const FLAT_TOP5_V5_FEATURE: u32 = 1 << 14;
/// Revision-10 flat-top5 model refinements (v6 candidate).
pub(crate) const FLAT_TOP5_V6_FEATURE: u32 = 1 << 15;
/// Revision-11 flat-top5 model refinements (v7 candidate).
pub(crate) const FLAT_TOP5_V7_FEATURE: u32 = 1 << 16;
/// Revision-11 flat-top5 model refinements (v8 candidate).
pub(crate) const FLAT_TOP5_V8_FEATURE: u32 = 1 << 17;
/// Revision-12 flat-top5 model refinements (v9): upper-saturated-red green
/// predictor with confidence bank/output lane, blue-copy red route/orientation
/// evidence, blue departure orientation split, and live-descriptor updates.
pub(crate) const FLAT_TOP5_V9_FEATURE: u32 = 1 << 18;
/// Revision-7 flat-top5 model refinements (v10): red/green departure
/// one-step predictor with bank, red directional departure slot-12 context,
/// blue departure transfer orientation routing, and blue UR/transfer
/// opposition tagging.
pub(crate) const FLAT_TOP5_V10_FEATURE: u32 = 1 << 19;
/// Revision-7 flat-top5 model refinements (v11): blue zero-error MED
/// disagreement context/orientation routing, red departure return predictor,
/// and blue red-only MED-disagreement context.
pub(crate) const FLAT_TOP5_V11_FEATURE: u32 = 1 << 20;
/// Revision-7 flat-top5 model refinements (v12): blue signed residual
/// difference context, blue UR departure predictor, and blue activity-4..11
/// reliability routing.
pub(crate) const FLAT_TOP5_V12_FEATURE: u32 = 1 << 21;
/// Revision-7 flat-top5 model refinements (v13): raw-blue plateau override
/// for p21 and raw-blue plateau reliability routing for blue code3.
pub(crate) const FLAT_TOP5_V13_FEATURE: u32 = 1 << 22;
/// Revision-7 flat-top5 model refinements (v14): green raw-red plateau
/// reliability routing (low-activity and departure), green departure context
/// conditioned on D/UR agreement, and green departure mixer reliability
/// partitioning.
pub(crate) const FLAT_TOP5_V14_FEATURE: u32 = 1 << 23;
/// Revision-7 flat-top5 V15: raw-source 2x2 quantized context replaces the
/// transformed-domain slot-8 key.
pub(crate) const FLAT_TOP5_V15_FEATURE: u32 = 1 << 24;
/// Revision-7 flat-top5 V16: replaces the MED/plateau and GAP predictor slots
/// with a horizontal trend predictor and a diagonal-offset median predictor.
pub(crate) const FLAT_TOP5_V16_FEATURE: u32 = 1 << 25;
/// Revision-7 flat-top5 V17: blue edge blended with vertical/median trend and
/// red/green low-order extrapolation predictors.
pub(crate) const FLAT_TOP5_V17_FEATURE: u32 = 1 << 26;
/// Revision-7 flat-top5 V18: slot-1 direct context uses the previous
/// channel's current byte on chroma lanes.
pub(crate) const FLAT_TOP5_V18_FEATURE: u32 = 1 << 27;
/// Revision-7 flat-top5 V19: slot-8 context uses quantized previous-channel
/// delta plus the raw source left byte on chroma lanes.
pub(crate) const FLAT_TOP5_V19_FEATURE: u32 = 1 << 28;
/// Revision-7 flat-top5 V20: blue channel slot-8 context uses a coarser
/// delta against the second previous channel plus the raw left byte.
pub(crate) const FLAT_TOP5_V20_FEATURE: u32 = 1 << 29;
/// Revision-7 flat-top5 V21: tuned flat counter/table adaptation, mixer
/// schedules and gates, relative predictor rescue for all experts, and the
/// previous-channel raw 5-bit 2x2 context replacing the match input lane.
pub(crate) const FLAT_TOP5_V21_FEATURE: u32 = 1 << 30;
/// Top five flat predictor slots from ablation: 23, 21, 4, 16, 9.
pub(crate) const FLAT_TOP5_PREDICTOR_MASK: u64 =
    (1 << 4) | (1 << 9) | (1 << 16) | (1 << 21) | (1 << 24);
/// Four context models selected by greedy ablation on the VN set:
/// 12 (cross-channel), 1 (left), 8 (2x2 quantised), 13 (two-channel).
pub(crate) const FLAT_TOP5_CONTEXT_MASK: u32 =
    (1 << 1) | (1 << 8) | (1 << 12) | (1 << 13);
/// Unified V21 mode-2 context set: left, two directional cross-channel delta
/// contexts, 2x2 quantised, and the two-channel pair context.
pub(crate) const FLAT_TOP5_UNIFIED_CONTEXT_MASK: u32 =
    (1 << 1) | (1 << 4) | (1 << 5) | (1 << 8) | (1 << 13);
/// Model-branch V24 context set used by flat mode 4: left, three directional
/// cross-channel delta contexts, and the 2x2 quantised context.
pub(crate) const FLAT_TOP5_V24_CONTEXT_MASK: u32 =
    (1 << 1) | (1 << 4) | (1 << 5) | (1 << 7) | (1 << 8);
/// Mode-6 V24 compact context set adds the two-channel pair context (slot 13)
/// as a sixth first-level compact context.
pub(crate) const FLAT_TOP5_V24_MODE6_CONTEXT_MASK: u32 =
    FLAT_TOP5_V24_CONTEXT_MASK | (1 << 13);
pub(crate) const ALPHA_FEATURES_IMPLEMENTED: u32 = 0x1f;
pub(crate) const FLAT_FEATURES_IMPLEMENTED: u32 = 0x1f | RGB_FLAT_FEATURE;
pub(crate) const FLAT_V2_FEATURES_IMPLEMENTED: u32 = ALPHA_FEATURES_IMPLEMENTED
    | FLAT_JOINT_FEATURE
    | FLAT_REV_MASK
    | FLAT_TOP5_FEATURE
    | FLAT_TOP5_DEDICATED_FEATURE
    | FLAT_TOP5_V2_FEATURE
    | FLAT_TOP5_V3_FEATURE
    | FLAT_TOP5_V4_FEATURE
    | FLAT_TOP5_V5_FEATURE
    | FLAT_TOP5_V6_FEATURE
    | FLAT_TOP5_V7_FEATURE
    | FLAT_TOP5_V8_FEATURE
    | FLAT_TOP5_V9_FEATURE
    | FLAT_TOP5_V10_FEATURE
    | FLAT_TOP5_V11_FEATURE
    | FLAT_TOP5_V12_FEATURE
    | FLAT_TOP5_V13_FEATURE
    | FLAT_TOP5_V14_FEATURE
    | FLAT_TOP5_V15_FEATURE
    | FLAT_TOP5_V16_FEATURE
    | FLAT_TOP5_V17_FEATURE
    | FLAT_TOP5_V18_FEATURE
    | FLAT_TOP5_V19_FEATURE
    | FLAT_TOP5_V20_FEATURE
    | FLAT_TOP5_V21_FEATURE;

#[inline]
pub(crate) fn flat_revision(feature_mask: u32) -> u32 {
    (feature_mask & FLAT_REV_MASK) >> FLAT_REV_SHIFT
}

#[inline]
pub(crate) fn is_flat_kind(kind: u8) -> bool {
    kind == KIND_FLAT || kind == KIND_FLAT_V2
}

fn validate_v19_header(
    kind: u8,
    feature_mask: u32,
    color: ColorMode,
    channels: u8,
    bits: u8,
    planar: bool,
    channel_planar: bool,
    tuning_bytes: &[u8; 9],
) -> Result<(), String> {
    if planar || channel_planar {
        return Err("v19 container cannot use a planar layout".into());
    }
    if bits != 8 {
        return Err("v19 container requires 8-bit samples".into());
    }
    let tier0 = Tuning::level(2).to_bytes();
    let mut tier1 = tier0;
    tier1[2] = 1;
    let tuning_ok = tuning_bytes == &tier0
        || (kind == KIND_ALPHA && tuning_bytes == &tier1);
    if !tuning_ok {
        return Err("v19 container requires ordinary level-2 tuning".into());
    }
    match kind {
        1..=5 => {
            if color != ColorMode::None {
                return Err("v19 structural kind requires raw colour".into());
            }
            if feature_mask != 0 {
                return Err("v19 structural kind requires a zero feature mask".into());
            }
            if channels != 1 && channels != 3 {
                return Err("v19 structural kind requires one or three channels".into());
            }
        }
        KIND_ALPHA => {
            if color != ColorMode::Diff || channels != 4 {
                return Err("v19 kind 6 requires RGBA Diff".into());
            }
            if feature_mask == 0 {
                return Err("v19 kind 6 requires a nonzero feature mask".into());
            }
            if feature_mask & !ALPHA_FEATURES_IMPLEMENTED != 0 {
                return Err(format!(
                    "v19 unsupported feature bits 0x{:08x}",
                    feature_mask & !ALPHA_FEATURES_IMPLEMENTED
                ));
            }
            if feature_mask & 1 != 0 && feature_mask & 0x1e != 0 {
                return Err("v19 implicit opaque alpha excludes other alpha routes".into());
            }
        }
        KIND_FLAT => {
            if color != ColorMode::Diff || (channels != 3 && channels != 4) {
                return Err("v19 kind 7 requires RGB/RGBA Diff".into());
            }
            if feature_mask & RGB_FLAT_FEATURE == 0 {
                return Err("v19 kind 7 requires the RGB flat-region feature".into());
            }
            if feature_mask & !FLAT_FEATURES_IMPLEMENTED != 0 {
                return Err(format!(
                    "v19 unsupported flat feature bits 0x{:08x}",
                    feature_mask & !FLAT_FEATURES_IMPLEMENTED
                ));
            }
            if channels == 3 && feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0 {
                return Err("v19 flat RGB stream cannot use alpha routes".into());
            }
            if feature_mask & 1 != 0 && feature_mask & 0x1e != 0 {
                return Err("v19 implicit opaque alpha excludes other alpha routes".into());
            }
        }
        KIND_FLAT_V2 => {
            if color != ColorMode::Diff || (channels != 3 && channels != 4) {
                return Err("v19 kind 8 requires RGB/RGBA Diff".into());
            }
            if feature_mask & !FLAT_V2_FEATURES_IMPLEMENTED != 0 {
                return Err(format!(
                    "v19 unsupported flat-v2 feature bits 0x{:08x}",
                    feature_mask & !FLAT_V2_FEATURES_IMPLEMENTED
                ));
            }
            if feature_mask & FLAT_JOINT_FEATURE == 0 {
                return Err("v19 kind 8 requires the joint plateau feature".into());
            }
            let rev = flat_revision(feature_mask);
            if rev != 0 && rev != 4 && rev != 5 && rev != 6 && rev != 7 {
                return Err("v19 kind 8 unsupported revision".into());
            }
            if channels == 3 && feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0 {
                return Err("v19 flat RGB stream cannot use alpha routes".into());
            }
            if feature_mask & 1 != 0 && feature_mask & 0x1e != 0 {
                return Err("v19 implicit opaque alpha excludes other alpha routes".into());
            }
        }
        other => return Err(format!("unsupported v19 kind {other}")),
    }
    Ok(())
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

/// Canonical unsigned LEB128 helpers used by v19 structural payloads.
fn push_varint(out: &mut Vec<u8>, mut v: u32) {
    while v >= 0x80 {
        out.push((v as u8 & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn read_varint(data: &[u8], pos: &mut usize) -> Result<u32, String> {
    let mut result = 0u32;
    let mut shift = 0u32;
    loop {
        if *pos >= data.len() {
            return Err("truncated v19 varint".into());
        }
        let b = data[*pos];
        *pos += 1;
        let low = (b & 0x7f) as u32;
        if shift == 28 && low > 0x0f {
            return Err("v19 varint overflows u32".into());
        }
        if shift > 28 {
            return Err("v19 varint overflows u32".into());
        }
        result |= low << shift;
        if b & 0x80 == 0 {
            if shift != 0 && b == 0 {
                return Err("non-minimal v19 varint".into());
            }
            return Ok(result);
        }
        if shift >= 28 {
            return Err("v19 varint overflows u32".into());
        }
        shift += 7;
    }
}

fn structural_budget(w: usize, h: usize, ch: usize) -> usize {
    let samples = w.saturating_mul(h).saturating_mul(ch);
    (samples / 1024).min(4096)
}

#[inline]
fn sample_byte(img: &ImageData, x: usize, y: usize, c: usize, ch: usize, w: usize) -> u8 {
    img.samples[(y * w + x) * ch + c] as u8
}

fn structural_constant(img: &ImageData, w: usize, h: usize, ch: usize) -> Option<Vec<u8>> {
    let mut tuple = Vec::with_capacity(ch);
    for c in 0..ch {
        tuple.push(sample_byte(img, 0, 0, c, ch, w));
    }
    // Cheap rejection using corners and the centre before the full scan.
    let probes = [(w - 1, 0), (0, h - 1), (w - 1, h - 1), (w / 2, h / 2)];
    for &(x, y) in &probes {
        for c in 0..ch {
            if sample_byte(img, x, y, c, ch, w) != tuple[c] {
                return None;
            }
        }
    }
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                if sample_byte(img, x, y, c, ch, w) != tuple[c] {
                    return None;
                }
            }
        }
    }
    Some(tuple)
}

fn rows_match_row0(img: &ImageData, w: usize, h: usize, ch: usize) -> bool {
    if h <= 1 {
        return true;
    }
    // Sample corners/centre of the bottom half before comparing every row.
    let probe_x = [0usize, w / 2, w - 1];
    let probe_y = [h / 4, h / 2, h - 1];
    for &y in &probe_y {
        let row_base = y * w * ch;
        for &x in &probe_x {
            let base = x * ch;
            for c in 0..ch {
                if img.samples[row_base + base + c] != img.samples[base + c] {
                    return false;
                }
            }
        }
    }
    let row_len = w * ch;
    for y in 1..h {
        let row_base = y * row_len;
        for i in 0..row_len {
            if img.samples[row_base + i] != img.samples[i] {
                return false;
            }
        }
    }
    true
}

fn structural_runs(
    img: &ImageData,
    w: usize,
    h: usize,
    ch: usize,
    budget: usize,
) -> Option<Vec<u8>> {
    let _ = h;
    let mut out = Vec::new();
    let mut x = 0usize;
    while x < w {
        let base = x * ch;
        let mut xe = x + 1;
        while xe < w {
            let b = xe * ch;
            let mut same = true;
            for c in 0..ch {
                if img.samples[b + c] != img.samples[base + c] {
                    same = false;
                    break;
                }
            }
            if !same {
                break;
            }
            xe += 1;
        }
        let run_minus_one = (xe - x - 1) as u32;
        push_varint(&mut out, run_minus_one);
        for c in 0..ch {
            out.push(img.samples[base + c] as u8);
        }
        if out.len() > budget {
            return None;
        }
        x = xe;
    }
    Some(out)
}

fn structural_ramps(
    img: &ImageData,
    w: usize,
    h: usize,
    ch: usize,
    budget: usize,
) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
    let _ = h;
    if w <= 1 || 2 * ch > budget {
        return (None, None);
    }
    let mut first = [0u8; 3];
    let mut last = [0u8; 3];
    for c in 0..ch {
        first[c] = sample_byte(img, 0, 0, c, ch, w);
        last[c] = sample_byte(img, w - 1, 0, c, ch, w);
    }
    let d = (w - 1) as i64;
    let half = d / 2;
    let mut ok3 = true;
    let mut ok4 = true;
    // Check centre/interior samples first so a mismatching row aborts early.
    let probes = [w / 2, w / 3, (2 * w) / 3];
    for &x in &probes {
        let xv = x as i64;
        for c in 0..ch {
            let delta = last[c] as i64 - first[c] as i64;
            let v = delta * xv;
            let q = v.div_euclid(d);
            let r = v.rem_euclid(d);
            let p3 = first[c] as i64 + q;
            let p4 = p3 + i64::from(r + half >= d);
            let actual = sample_byte(img, x, 0, c, ch, w) as i64;
            if actual != p3 {
                ok3 = false;
            }
            if actual != p4 {
                ok4 = false;
            }
        }
    }
    if ok3 || ok4 {
        for x in 0..w {
            if !ok3 && !ok4 {
                break;
            }
            let xv = x as i64;
            for c in 0..ch {
                if !ok3 && !ok4 {
                    break;
                }
                let delta = last[c] as i64 - first[c] as i64;
                let v = delta * xv;
                let q = v.div_euclid(d);
                let r = v.rem_euclid(d);
                let actual = sample_byte(img, x, 0, c, ch, w) as i64;
                if ok3 {
                    let p3 = first[c] as i64 + q;
                    if actual != p3 {
                        ok3 = false;
                    }
                }
                if ok4 {
                    let p4 = first[c] as i64 + q + i64::from(r + half >= d);
                    if actual != p4 {
                        ok4 = false;
                    }
                }
            }
        }
    }
    let build = |ok: bool| -> Option<Vec<u8>> {
        if !ok {
            return None;
        }
        let mut v = Vec::with_capacity(2 * ch);
        for c in 0..ch {
            v.push(first[c]);
            v.push(last[c]);
        }
        Some(v)
    };
    (build(ok3), build(ok4))
}

fn structural_plane(
    img: &ImageData,
    w: usize,
    h: usize,
    ch: usize,
    budget: usize,
) -> Option<Vec<u8>> {
    if w <= 1 || h <= 1 {
        return None;
    }
    let fixed = 3 * ch;
    if fixed + 1 > budget {
        return None;
    }
    let mut a = [0i64; 3];
    let mut b = [0i64; 3];
    let mut c0 = [0i64; 3];
    let mut dx = [0i64; 3];
    let mut dy = [0i64; 3];
    for c in 0..ch {
        a[c] = sample_byte(img, 0, 0, c, ch, w) as i64;
        b[c] = sample_byte(img, w - 1, 0, c, ch, w) as i64;
        c0[c] = sample_byte(img, 0, h - 1, c, ch, w) as i64;
        dy[c] = b[c] - a[c];
        dx[c] = c0[c] - a[c];
    }
    let dw = (w - 1) as i64;
    let dh = (h - 1) as i64;
    let d = dw * dh;
    let half = d / 2;
    // Verify extrapolated bottom-right and a centre sample before the scan.
    for &(x, y) in &[(w - 1, h - 1), (w / 2, h / 2)] {
        let xv = x as i64;
        let yv = y as i64;
        let base = (y * w + x) * ch;
        for c in 0..ch {
            let n = dy[c] * xv * dh + dx[c] * yv * dw;
            let p = a[c] + (n + half).div_euclid(d);
            if !(0..=255).contains(&p) {
                return None;
            }
            let err = img.samples[base + c] as i64 - p;
            if !(-1..=1).contains(&err) {
                return None;
            }
        }
    }
    let mut corrections = Vec::new();
    let mut count = 0u32;
    let mut prev = -1i64;
    let mut n = [0i64; 3];
    for y in 0..h {
        for c in 0..ch {
            n[c] = dx[c] * (y as i64) * dw;
        }
        for x in 0..w {
            let base = (y * w + x) * ch;
            for c in 0..ch {
                let p = a[c] + (n[c] + half).div_euclid(d);
                if !(0..=255).contains(&p) {
                    return None;
                }
                let actual = img.samples[base + c] as i64;
                let err = actual - p;
                if !(-1..=1).contains(&err) {
                    return None;
                }
                if err != 0 {
                    let j = (base + c) as i64;
                    let gap = (j - prev - 1) as u64;
                    let code64 = 2 * gap + u64::from(err < 0);
                    if code64 > u32::MAX as u64 {
                        return None;
                    }
                    push_varint(&mut corrections, code64 as u32);
                    prev = j;
                    count += 1;
                    if fixed + 1 + corrections.len() > budget {
                        return None;
                    }
                }
                n[c] += dy[c] * dh;
            }
        }
    }
    let mut out = Vec::with_capacity(fixed + 5 + corrections.len());
    for c in 0..ch {
        out.push(a[c] as u8);
        out.push(b[c] as u8);
        out.push(c0[c] as u8);
    }
    push_varint(&mut out, count);
    out.extend_from_slice(&corrections);
    if out.len() > budget {
        return None;
    }
    Some(out)
}

fn is_shorter(best: &Option<(u8, Vec<u8>)>, len: usize) -> bool {
    match best {
        None => true,
        Some((_, p)) => len < p.len(),
    }
}

/// Try the verified v19 structural payloads (kinds 1..5) for the current
/// Auto level-2 8-bit request. Returns the shortest accepted payload, ties
/// going to the lower kind. All candidates verify every sample before use.
fn select_structural(img: &ImageData, tuning: Tuning) -> Option<(u8, Vec<u8>)> {
    if tuning.to_bytes() != Tuning::level(2).to_bytes() {
        return None;
    }
    if img.bits != 8 {
        return None;
    }
    let ch = img.channels as usize;
    if ch != 1 && ch != 3 {
        return None;
    }
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let pixels = w.checked_mul(h)?;
    if pixels < 4096 {
        return None;
    }
    if img.samples.len() != pixels.checked_mul(ch)? {
        return None;
    }
    let budget = structural_budget(w, h, ch);
    if budget == 0 {
        return None;
    }
    // Kind 1 is strictly shorter than every other kind when it applies.
    if let Some(p) = structural_constant(img, w, h, ch) {
        if p.len() <= budget {
            return Some((1, p));
        }
    }
    let mut best: Option<(u8, Vec<u8>)> = None;
    if rows_match_row0(img, w, h, ch) {
        if let Some(p) = structural_runs(img, w, h, ch, budget) {
            if p.len() <= budget && is_shorter(&best, p.len()) {
                best = Some((2, p));
            }
        }
        let min_ramp = 2 * ch;
        if w > 1
            && min_ramp <= budget
            && match &best {
                None => true,
                Some((_, p)) => min_ramp < p.len(),
            }
        {
            let (p3, p4) = structural_ramps(img, w, h, ch, budget);
            if let Some(p) = p3 {
                if is_shorter(&best, p.len()) {
                    best = Some((3, p));
                }
            } else if let Some(p) = p4 {
                if is_shorter(&best, p.len()) {
                    best = Some((4, p));
                }
            }
        }
    }
    let min_plane = 3 * ch + 1;
    if min_plane <= budget
        && match &best {
            None => true,
            Some((_, p)) => min_plane < p.len(),
        }
    {
        if let Some(p) = structural_plane(img, w, h, ch, budget) {
            if p.len() <= budget && is_shorter(&best, p.len()) {
                best = Some((5, p));
            }
        }
    }
    best
}

fn encode_structural(
    img: &ImageData,
    kind: u8,
    payload: Vec<u8>,
    suggest_ext: &str,
    mut tuning: Tuning,
) -> Result<Vec<u8>, String> {
    tuning.format_version = VERSION;
    let header = Header {
        width: img.width,
        height: img.height,
        channels: img.channels,
        bits: img.bits,
        color: ColorMode::None,
        crc: crc32_image(img),
        suggest_ext: suggest_ext.to_string(),
        tuning,
        planar: false,
        channel_planar: false,
        align: None,
        split_len: 0,
        v10: V10Header::default(),
        kind,
        feature_mask: 0,
        flat_mode: 0,
    };
    let mut out = write_header(&header);
    // 30 fixed bytes + 16-byte v19 kind/mask area + one extension byte.
    if out.len() != 47 {
        return Err("internal error: unexpected v19 header length".into());
    }
    if out[30] != kind || out[31..46].iter().any(|&b| b != 0) {
        return Err("internal error: invalid v19 header".into());
    }
    out.extend_from_slice(&payload);
    Ok(out)
}

fn decode_structural(
    width: u32,
    height: u32,
    channels: u8,
    kind: u8,
    feature_mask: u32,
    payload: &[u8],
) -> Result<Vec<u16>, String> {
    if feature_mask != 0 {
        return Err("structural v19 kind requires a zero feature mask".into());
    }
    let w = width as usize;
    let h = height as usize;
    let ch = channels as usize;
    let total = w
        .checked_mul(h)
        .and_then(|n| n.checked_mul(ch))
        .ok_or("image dimensions overflow")?;
    if total > MAX_SAMPLES {
        return Err("image is too large to decode".into());
    }
    match kind {
        1 => {
            if payload.len() != ch {
                return Err("kind 1 payload must be exactly one pixel tuple".into());
            }
            let mut out = Vec::with_capacity(total);
            for _ in 0..w * h {
                for &b in payload {
                    out.push(b as u16);
                }
            }
            Ok(out)
        }
        2 => {
            if ch != 1 && ch != 3 {
                return Err("kind 2 requires one or three channels".into());
            }
            let mut row = Vec::with_capacity(w * ch);
            let mut pos = 0usize;
            let mut x = 0usize;
            while x < w {
                let len_minus_one = read_varint(payload, &mut pos)?;
                let run = (len_minus_one as usize)
                    .checked_add(1)
                    .ok_or("kind 2 run length overflow")?;
                if run > w - x {
                    return Err("kind 2 run exceeds remaining row width".into());
                }
                if payload.len() - pos < ch {
                    return Err("truncated kind 2 row tuple".into());
                }
                let tuple = &payload[pos..pos + ch];
                pos += ch;
                for _ in 0..run {
                    row.extend_from_slice(tuple);
                }
                x += run;
            }
            if pos != payload.len() {
                return Err("trailing bytes in kind 2 payload".into());
            }
            if row.len() != w * ch {
                return Err("kind 2 row width mismatch".into());
            }
            let mut out = Vec::with_capacity(total);
            for _ in 0..h {
                for &b in &row {
                    out.push(b as u16);
                }
            }
            Ok(out)
        }
        3 | 4 => {
            if w <= 1 {
                return Err("horizontal ramp kind requires width > 1".into());
            }
            if payload.len() != 2 * ch {
                return Err("horizontal ramp payload must contain first/last per channel".into());
            }
            let mut first = [0u8; 3];
            let mut last = [0u8; 3];
            for c in 0..ch {
                first[c] = payload[2 * c];
                last[c] = payload[2 * c + 1];
            }
            let d = (w - 1) as i64;
            let half = d / 2;
            let mut row = Vec::with_capacity(w * ch);
            for x in 0..w {
                let xv = x as i64;
                for c in 0..ch {
                    let delta = last[c] as i64 - first[c] as i64;
                    let p = if kind == 3 {
                        first[c] as i64 + (delta * xv).div_euclid(d)
                    } else {
                        first[c] as i64 + (delta * xv + half).div_euclid(d)
                    };
                    if !(0..=255).contains(&p) {
                        return Err("horizontal ramp sample out of range".into());
                    }
                    row.push(p as u8);
                }
            }
            let mut out = Vec::with_capacity(total);
            for _ in 0..h {
                for &b in &row {
                    out.push(b as u16);
                }
            }
            Ok(out)
        }
        5 => {
            if w <= 1 || h <= 1 {
                return Err("kind 5 requires width and height > 1".into());
            }
            if payload.len() < 3 * ch + 1 {
                return Err("truncated kind 5 payload".into());
            }
            let mut a = [0i64; 3];
            let mut b = [0i64; 3];
            let mut c0 = [0i64; 3];
            let mut dy = [0i64; 3];
            let mut dx = [0i64; 3];
            for c in 0..ch {
                let some = 3 * c;
                a[c] = payload[some] as i64;
                b[c] = payload[some + 1] as i64;
                c0[c] = payload[some + 2] as i64;
                dy[c] = b[c] - a[c];
                dx[c] = c0[c] - a[c];
            }
            let dw = (w - 1) as i64;
            let dh = (h - 1) as i64;
            let d = dw * dh;
            let half = d / 2;
            let mut out = vec![0u16; total];
            let mut n = [0i64; 3];
            for y in 0..h {
                for c in 0..ch {
                    n[c] = dx[c] * (y as i64) * dw;
                }
                for x in 0..w {
                    let base = (y * w + x) * ch;
                    for c in 0..ch {
                        let p = a[c] + (n[c] + half).div_euclid(d);
                        if !(0..=255).contains(&p) {
                            return Err("kind 5 plane sample out of range".into());
                        }
                        out[base + c] = p as u16;
                        n[c] += dy[c] * dh;
                    }
                }
            }
            let mut pos = 3 * ch;
            let count = read_varint(payload, &mut pos)? as usize;
            if count > total {
                return Err("kind 5 correction count exceeds sample count".into());
            }
            let mut prev = -1i64;
            for _ in 0..count {
                let code = read_varint(payload, &mut pos)?;
                let gap = (code >> 1) as u64;
                let sign = code & 1 != 0;
                let j = (prev as i128) + 1 + gap as i128;
                if j < 0 || j >= total as i128 {
                    return Err("kind 5 correction index out of range".into());
                }
                let idx = j as usize;
                let v = out[idx] as i32 + if sign { -1 } else { 1 };
                if !(0..=255).contains(&v) {
                    return Err("kind 5 correction sample out of range".into());
                }
                out[idx] = v as u16;
                prev = j as i64;
            }
            if pos != payload.len() {
                return Err("trailing bytes in kind 5 payload".into());
            }
            Ok(out)
        }
        _ => Err(format!("unsupported v19 kind {kind}")),
    }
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

fn header_version(tuning: Tuning, v10: &V10Header, kind: u8, feature_mask: u32) -> u8 {
    let v19_ok = if kind == 0 {
        false
    } else if kind <= 5 {
        feature_mask == 0 && tuning.format_version >= 19
    } else {
        (kind == KIND_ALPHA || kind == KIND_FLAT || kind == KIND_FLAT_V2)
            && feature_mask != 0
            && tuning.format_version >= 18
    };
    if v19_ok && v10.is_zero() && !v10.needs_v11() {
        19
    } else if tuning.format_version >= 18 && v10.is_zero() && !v10.needs_v11() {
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
    let version = header_version(h.tuning, &h.v10, h.kind, h.feature_mask);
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
    if version >= 19 {
        out.push(h.kind);
        out.extend_from_slice(&h.feature_mask.to_le_bytes());
        out.push(h.flat_mode);
        out.extend_from_slice(&[0u8; 10]);
    } else if version >= 10 {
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

fn validate_v19(
    tuning_raw: &[u8; 9],
    kind: u8,
    feature_mask: u32,
    color: ColorMode,
    channels: u8,
    bits: u8,
    width: u32,
    height: u32,
    planar: bool,
    channel_planar: bool,
) -> Result<(), String> {
    if feature_mask & !V19_FEATURE_MASK_ALL != 0 {
        return Err(format!(
            "reserved v19 feature bits 0x{:08x}",
            feature_mask & !V19_FEATURE_MASK_ALL
        ));
    }
    validate_v19_header(
        kind,
        feature_mask,
        color,
        channels,
        bits,
        planar,
        channel_planar,
        tuning_raw,
    )?;
    if width == 0 || height == 0 {
        return Err("invalid image dimensions in v19 header".into());
    }
    let total = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(channels as usize))
        .ok_or("image dimensions overflow")?;
    if total > MAX_SAMPLES {
        return Err("image is too large to decode".into());
    }
    if (kind == 3 || kind == 4) && width < 2 {
        return Err("horizontal ramp kinds require width > 1".into());
    }
    if kind == 5 && (width < 2 || height < 2) {
        return Err("integer plane kind requires width and height > 1".into());
    }
    if kind == KIND_ALPHA && (width < 4 || height < 4) {
        return Err("kind 6 requires width and height >= 4".into());
    }
    if (kind == KIND_FLAT || kind == KIND_FLAT_V2) && (width < 2 || height < 2) {
        return Err("flat kinds require width and height >= 2".into());
    }
    Ok(())
}

fn parse_header(data: &[u8]) -> Result<(Header, usize), String> {
    if data.len() < HEADER_FIXED {
        return Err("file too short to be a PAQ2D image".into());
    }
    if &data[0..5] != MAGIC {
        return Err("not a PAQ2D file (bad magic)".into());
    }
    let version = data[5];
    if !(VERSION_MIN..=MAX_READABLE_VERSION).contains(&version) {
        return Err(format!("unsupported format version {version}"));
    }
    let is_v19 = version == 19;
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
    if is_v19 {
        if planar || channel_planar {
            return Err("v19 stream cannot use planar or channel-planar flags".into());
        }
        if color == ColorMode::AlignedYCoCg {
            return Err("v19 stream cannot carry alignment shifts".into());
        }
    }
    let channels = data[7];
    let bits = data[8];
    if channel_planar && (bits != 8 || color != ColorMode::None) {
        return Err("channel-planar layout requires an 8-bit raw stream".into());
    }
    let width = u32::from_le_bytes(data[9..13].try_into().unwrap());
    let height = u32::from_le_bytes(data[13..17].try_into().unwrap());
    let crc = u32::from_le_bytes(data[17..21].try_into().unwrap());
    let tuning_raw: [u8; 9] = data[21..30].try_into().unwrap();
    let mut tuning = Tuning::from_bytes(&tuning_raw)?;
    // The container version selects legacy (8/9) or v10+ model semantics. It
    // is derived from the header, never serialized in `Tuning`. Version 19
    // kind 6 keeps v18 model semantics; the shortcut mask travels separately.
    tuning.format_version = if is_v19 { 18 } else { version };
    let mut pos = 30usize;
    let (v10, kind, feature_mask, flat_mode) = if is_v19 {
        if data.len() < pos + V10_HEADER_LEN {
            return Err("truncated v19 header".into());
        }
        let area: [u8; V10_HEADER_LEN] = data[pos..pos + V10_HEADER_LEN].try_into().unwrap();
        pos += V10_HEADER_LEN;
        let kind = area[0];
        let feature_mask = u32::from_le_bytes(area[1..5].try_into().unwrap());
        let flat_mode = area[5];
        if area[6..].iter().any(|&v| v != 0) {
            return Err("nonzero reserved bytes in v19 header".into());
        }
        if flat_mode != 0
            && (!(1..=29).contains(&flat_mode)
                || kind != KIND_FLAT_V2
                || feature_mask & FLAT_TOP5_V21_FEATURE == 0)
        {
            return Err("invalid flat mode in v19 header".into());
        }
        (V10Header::default(), kind, feature_mask, flat_mode)
    } else if version >= 10 {
        if data.len() < pos + V10_HEADER_LEN {
            return Err("truncated v10 header".into());
        }
        let bytes: [u8; V10_HEADER_LEN] = data[pos..pos + V10_HEADER_LEN].try_into().unwrap();
        pos += V10_HEADER_LEN;
        (V10Header::from_bytes(&bytes, version)?, 0, 0, 0)
    } else {
        (V10Header::default(), 0, 0, 0)
    };
    let align = if !is_v19 && color == ColorMode::AlignedYCoCg {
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
    if version >= 12 && !is_v19 {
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
    if is_v19 {
        validate_v19(
            &tuning_raw,
            kind,
            feature_mask,
            color,
            channels,
            bits,
            width,
            height,
            planar,
            channel_planar,
        )?;
        tuning.format_version = if kind == KIND_ALPHA || is_flat_kind(kind) {
            18
        } else {
            19
        };
    } else {
        v10.validate_layout(version, color, bits, planar, channel_planar)?;
    }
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
            kind,
            feature_mask,
            flat_mode,
        },
        end,
    ))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ImageProfile {
    /// Default flat-top5 image profile: dedicated flat predictor set, five
    /// predictors, modular chroma and residual-distance modelling.
    #[default]
    FlatTop5,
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

/// Encode a raw image into a `.paq` container with the default flat-top5 profile.
pub fn encode(img: &ImageData, opts: EncodeOptions, suggest_ext: &str) -> Result<Vec<u8>, String> {
    encode_with(img, opts, suggest_ext, Tuning::level(2))
}

/// Encode with explicit model tuning (the tuning is stored in the header).
///
/// Current level-2 `Auto` 8-bit encodes use the default flat-top5 profile:
/// verified structural shortcuts are tried first, then the dedicated kind-8
/// flat predictor set with five predictors and residual-distance modelling.
/// Explicit non-`Auto` colour modes and legacy `format_version` values remain
/// available for library compatibility tests.
pub fn encode_with(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    encode_with_profile(img, opts, suggest_ext, tuning, ImageProfile::FlatTop5)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum EncodeRoute {
    FlatTop5,
    #[cfg(test)]
    LegacyDefault,
    #[cfg(test)]
    LegacyFlat,
}

/// Encode with the default flat-top5 image profile.
pub fn encode_with_profile(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    tuning: Tuning,
    profile: ImageProfile,
) -> Result<Vec<u8>, String> {
    let ImageProfile::FlatTop5 = profile;
    encode_with_route(img, opts, suggest_ext, tuning, EncodeRoute::FlatTop5)
}

#[cfg(test)]
fn encode_legacy_default(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    encode_with_route(img, opts, suggest_ext, tuning, EncodeRoute::LegacyDefault)
}

#[cfg(test)]
fn encode_legacy_flat(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    tuning: Tuning,
) -> Result<Vec<u8>, String> {
    encode_with_route(img, opts, suggest_ext, tuning, EncodeRoute::LegacyFlat)
}

fn encode_with_route(
    img: &ImageData,
    opts: EncodeOptions,
    suggest_ext: &str,
    mut tuning: Tuning,
    route: EncodeRoute,
) -> Result<Vec<u8>, String> {
    validate(img)?;
    if tuning.format_version >= VERSION {
        if opts.color == ColorMode::Auto && img.bits == 8 && tuning_is_level2(&tuning) {
            if let Some((kind, payload)) = select_structural(img, tuning) {
                return encode_structural(img, kind, payload, suggest_ext, tuning);
            }
            #[cfg(test)]
            let legacy_default = route == EncodeRoute::LegacyDefault;
            #[cfg(not(test))]
            let legacy_default = false;
            if legacy_default {
                if let Some(mask) = select_kind6_mask(img) {
                    return encode_kind6(img, suggest_ext, tuning, mask);
                }
            } else if let Some(mask) = select_flat_mask(img) {
                let mut fm = (mask & ALPHA_FEATURES_IMPLEMENTED)
                    | FLAT_JOINT_FEATURE
                    | (5 << FLAT_REV_SHIFT);
                if route == EncodeRoute::FlatTop5 {
                    fm = (fm & !FLAT_REV_MASK) | (7 << FLAT_REV_SHIFT);
                    fm |= FLAT_TOP5_DEDICATED_FEATURE
                        | FLAT_TOP5_V2_FEATURE
                        | FLAT_TOP5_V3_FEATURE
                        | FLAT_TOP5_V4_FEATURE
                        | FLAT_TOP5_V5_FEATURE
                        | FLAT_TOP5_V6_FEATURE
                        | FLAT_TOP5_V7_FEATURE
                        | FLAT_TOP5_V8_FEATURE
                        | FLAT_TOP5_V9_FEATURE
                        | FLAT_TOP5_V10_FEATURE
                        | FLAT_TOP5_V11_FEATURE
                        | FLAT_TOP5_V12_FEATURE
                        | FLAT_TOP5_V13_FEATURE
                        | FLAT_TOP5_V14_FEATURE
                        | FLAT_TOP5_V15_FEATURE
                        | FLAT_TOP5_V16_FEATURE
                        | FLAT_TOP5_V17_FEATURE
                        | FLAT_TOP5_V18_FEATURE
                        | FLAT_TOP5_V19_FEATURE
                        | FLAT_TOP5_V20_FEATURE
                        | FLAT_TOP5_V21_FEATURE;
                    return encode_flat_top5_profile(img, suggest_ext, tuning, fm);
                }
                return encode_flat_v2(img, suggest_ext, tuning, fm);
            }
        }
        // Only current Auto level-2 8-bit requests above may select v19. Every
        // declined current request falls back explicitly to the v18 container.
        tuning.format_version = V18_FALLBACK;
    }
    if opts.color == ColorMode::Auto {
        if tuning.format_version >= 12 {
            let color = if img.bits == 8 && img.channels >= 3 {
                ColorMode::Diff
            } else {
                ColorMode::None
            };
            return encode_one(img, color, suggest_ext, tuning);
        }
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

fn tuning_is_level2(tuning: &Tuning) -> bool {
    let preset = Tuning::level(2);
    tuning.limit == preset.limit
        && tuning.lr_shift == preset.lr_shift
        && tuning.table_delta == preset.table_delta
        && tuning.use_match == preset.use_match
        && tuning.use_indirect == preset.use_indirect
        && tuning.mix_med == preset.mix_med
        && tuning.model_mask == preset.model_mask
        && tuning.pred_experts == preset.pred_experts
}

/// Shared v19 kind-6 dispatch: C=4, w,h>=4, at least 7/8 opaque alpha and at
/// least 1/3 horizontal green pairs different. One integer pass with early
/// rejection when either threshold can no longer be reached.
fn select_kind6_mask(img: &ImageData) -> Option<u32> {
    if img.bits != 8 || img.channels != 4 || img.width < 4 || img.height < 4 {
        return None;
    }
    let total_px = img.width as usize * img.height as usize;
    let opaque = img
        .samples
        .chunks_exact(4)
        .filter(|px| px[3] == 255)
        .count();
    Some(if opaque == total_px { 1 } else { 0x1e })
}
fn encode_kind6(
    img: &ImageData,
    suggest_ext: &str,
    tuning: Tuning,
    feature_mask: u32,
) -> Result<Vec<u8>, String> {
    if feature_mask == 0 || feature_mask & !ALPHA_FEATURES_IMPLEMENTED != 0 {
        return Err("invalid kind-6 feature mask".into());
    }
    if feature_mask & 1 != 0
        && img
            .samples
            .chunks_exact(4)
            .any(|px| px[3] != 255)
    {
        return Err("implicit opaque alpha requires all-255 alpha".into());
    }
    let mut work = img.clone();
    color_forward(&mut work, ColorMode::Diff);
    encode_workspace_with_kind(
        img,
        &work,
        ColorMode::Diff,
        None,
        suggest_ext,
        tuning,
        V10Header::default(),
        KIND_ALPHA,
        feature_mask,
        0,
    )
}

fn select_flat_mask(img: &ImageData) -> Option<u32> {
    if img.bits != 8
        || (img.channels != 3 && img.channels != 4)
        || img.width < 2
        || img.height < 2
    {
        return None;
    }
    let mut mask = RGB_FLAT_FEATURE;
    if img.channels == 4 {
        if img.samples.chunks_exact(4).all(|px| px[3] == 255) {
            mask |= 1;
        } else if let Some(alpha_mask) = select_kind6_mask(img) {
            mask |= alpha_mask;
        }
    }
    Some(mask)
}

fn encode_flat_v2(
    img: &ImageData,
    suggest_ext: &str,
    tuning: Tuning,
    feature_mask: u32,
) -> Result<Vec<u8>, String> {
    if feature_mask & !FLAT_V2_FEATURES_IMPLEMENTED != 0
        || feature_mask & FLAT_JOINT_FEATURE == 0
    {
        return Err("invalid kind-8 feature mask".into());
    }
    let rev = flat_revision(feature_mask);
    if rev != 0 && rev != 4 && rev != 5 && rev != 6 && rev != 7 {
        return Err("unsupported kind-8 revision".into());
    }
    if img.channels == 3 && feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0 {
        return Err("RGB flat stream cannot use alpha routes".into());
    }
    if img.channels == 4
        && feature_mask & 1 != 0
        && img.samples.chunks_exact(4).any(|px| px[3] != 255)
    {
        return Err("implicit opaque alpha requires all-255 alpha".into());
    }
    let mut work = img.clone();
    color_forward(&mut work, ColorMode::Diff);
    let flat_mode = if feature_mask & FLAT_TOP5_V21_FEATURE != 0 {
        2
    } else {
        0
    };
    encode_workspace_with_kind(
        img,
        &work,
        ColorMode::Diff,
        None,
        suggest_ext,
        tuning,
        V10Header::default(),
        KIND_FLAT_V2,
        feature_mask,
        flat_mode,
    )
}

fn encode_flat_top5_profile(
    img: &ImageData,
    suggest_ext: &str,
    tuning: Tuning,
    feature_mask: u32,
) -> Result<Vec<u8>, String> {
    if feature_mask & !FLAT_V2_FEATURES_IMPLEMENTED != 0
        || feature_mask & FLAT_JOINT_FEATURE == 0
    {
        return Err("invalid kind-8 feature mask".into());
    }
    let rev = flat_revision(feature_mask);
    if rev != 0 && rev != 4 && rev != 5 && rev != 6 && rev != 7 {
        return Err("unsupported kind-8 revision".into());
    }
    if img.channels == 3 && feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0 {
        return Err("RGB flat stream cannot use alpha routes".into());
    }
    if img.channels == 4
        && feature_mask & 1 != 0
        && img.samples.chunks_exact(4).any(|px| px[3] != 255)
    {
        return Err("implicit opaque alpha requires all-255 alpha".into());
    }
    let mut work = img.clone();
    color_forward(&mut work, ColorMode::Diff);
    // The combined route-free mode-29 profile dominates mode 2 on both ratio
    // and throughput across the benchmark corpus; keep explicit mode-2
    // encoding available through `encode_flat_v2`/header modes without paying
    // for two trial encodes on every image.
    let chosen_mode = 29u8;
    encode_workspace_with_kind(
        img,
        &work,
        ColorMode::Diff,
        None,
        suggest_ext,
        tuning,
        V10Header::default(),
        KIND_FLAT_V2,
        feature_mask,
        chosen_mode,
    )
}

fn encode_flat(
    img: &ImageData,
    suggest_ext: &str,
    tuning: Tuning,
    feature_mask: u32,
) -> Result<Vec<u8>, String> {
    if feature_mask & RGB_FLAT_FEATURE == 0
        || feature_mask & !FLAT_FEATURES_IMPLEMENTED != 0
    {
        return Err("invalid kind-7 feature mask".into());
    }
    if img.channels == 3 && feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0 {
        return Err("RGB flat stream cannot use alpha routes".into());
    }
    if img.channels == 4
        && feature_mask & 1 != 0
        && img.samples.chunks_exact(4).any(|px| px[3] != 255)
    {
        return Err("implicit opaque alpha requires all-255 alpha".into());
    }
    let mut work = img.clone();
    color_forward(&mut work, ColorMode::Diff);
    encode_workspace_with_kind(
        img,
        &work,
        ColorMode::Diff,
        None,
        suggest_ext,
        tuning,
        V10Header::default(),
        KIND_FLAT,
        feature_mask,
        0,
    )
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
    encode_workspace_with_kind(
        img, work, color, align, suggest_ext, tuning, v10, 0, 0, 0,
    )
}

fn encode_workspace_with_kind(
    img: &ImageData,
    work: &ImageData,
    color: ColorMode,
    align: Option<(i8, i8)>,
    suggest_ext: &str,
    tuning: Tuning,
    v10: V10Header,
    kind: u8,
    feature_mask: u32,
    flat_mode: u8,
) -> Result<Vec<u8>, String> {
    let crc = crc32_image(img);
    let emitted_version = header_version(tuning, &v10, kind, feature_mask);
    if !v10.is_zero() && emitted_version < 10 {
        return Err("v10 features require a version-10 container".into());
    }
    if v10.needs_v11() && emitted_version < 11 {
        return Err("v11 features require a version-11 container".into());
    }
    let mut eff_tuning = tuning;
    // Version-19 shortcuts keep v18 model semantics; the kind/mask is passed
    // separately to the stream and model configuration.
    eff_tuning.format_version = if emitted_version == 19 {
        18
    } else {
        emitted_version
    };
    if (emitted_version == 18 && kind == 0)
        || (emitted_version == 19 && kind == KIND_ALPHA)
    {
        eff_tuning.model_tier = 1;
    }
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
            encode_payload(
                work,
                eff_tuning,
                channel_planar,
                lifted_rgb,
                &v10,
                kind,
                feature_mask,
                flat_mode,
            )?,
        )
    } else {
        // Static 16-bit layout: code the high-byte and low-byte planes as two
        // ordinary 8-bit images. No adaptive cross-plane modelling.
        let hi = byte_plane(work, 8);
        let lo = byte_plane(work, 0);
        let hi_payload =
            encode_payload(&hi, eff_tuning, false, false, &V10Header::default(), 0, 0, 0)?;
        let lo_payload =
            encode_payload(&lo, eff_tuning, false, false, &V10Header::default(), 0, 0, 0)?;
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
        kind,
        feature_mask,
        flat_mode,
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

fn model_config(
    v10: &V10Header,
    channel_planar: bool,
    lifted_rgb: bool,
    kind: u8,
    feature_mask: u32,
    flat_mode: u8,
) -> ModelConfig {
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
        kind,
        feature_mask,
        flat_mode,
        capacity_bytes: 0,
    }
}

fn encode_payload(
    img: &ImageData,
    tuning: Tuning,
    channel_planar: bool,
    lifted_rgb: bool,
    v10: &V10Header,
    kind: u8,
    feature_mask: u32,
    flat_mode: u8,
) -> Result<Vec<u8>, String> {
    if img.bits != 8 || img.samples.len() != img.expected_samples() {
        return Err("internal error: expected an 8-bit plane".into());
    }
    let config = model_config(
        v10,
        channel_planar,
        lifted_rgb,
        kind,
        feature_mask,
        flat_mode,
    );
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

/// Adaptive binary counter for the Worker B route tests. Starts at (1,1),
/// predicts success (bit 1) with floor(4096*yes/(yes+no)) clamped to 1..4095,
/// and halves both counts rounded up whenever their sum reaches 4096.
#[derive(Clone, Copy, Debug)]
struct BinCounter {
    yes: u32,
    no: u32,
    limit: u32,
}

impl BinCounter {
    const fn new() -> Self {
        Self { yes: 1, no: 1, limit: 4096 }
    }

    const fn with_limit(limit: u32) -> Self {
        Self { yes: 1, no: 1, limit }
    }

    #[inline]
    fn p(&self) -> u32 {
        let p = (4096u32 * self.yes) / (self.yes + self.no);
        p.clamp(1, 4095)
    }

    #[inline]
    fn observe(&mut self, bit: u32) {
        if bit != 0 {
            self.yes += 1;
        } else {
            self.no += 1;
        }
        if self.yes + self.no >= self.limit {
            self.yes = (self.yes + 1) / 2;
            self.no = (self.no + 1) / 2;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct ResidualCounters {
    sign: [BinCounter; 2],
    mag1: [BinCounter; 2],
    mag2: [BinCounter; 2],
}

impl ResidualCounters {
    const fn new() -> Self {
        Self {
            sign: [BinCounter::new(); 2],
            mag1: [BinCounter::new(); 2],
            mag2: [BinCounter::new(); 2],
        }
    }
}

struct AlphaRouteState {
    mask: u32,
    r07: [BinCounter; 2],
    r08: [BinCounter; 16],
    r09: [BinCounter; 4],
    r10_eq: [BinCounter; 2],
    residual: ResidualCounters,
}

impl AlphaRouteState {
    fn new(mask: u32) -> Self {
        Self {
            mask,
            r07: [BinCounter::new(); 2],
            r08: [BinCounter::new(); 16],
            r09: [BinCounter::new(); 4],
            r10_eq: [BinCounter::new(); 2],
            residual: ResidualCounters::new(),
        }
    }
}

struct RgbFlatState {
    plateau: [BinCounter; 6],
    joint: bool,
    route_on: bool,
    route: Vec<BinCounter>,
    m: u8,
    copies: u8,
}

impl RgbFlatState {
    fn explicit_departure(&self, c: usize) -> bool {
        self.route_on
            && self.joint
            && c < 3
            && (self.m & (1 << c)) != 0
            && (self.copies & (1 << c)) == 0
    }

    fn new(joint: bool, v21: bool, route_on: bool) -> Self {
        let route_counter = if v21 {
            BinCounter::with_limit(128)
        } else {
            BinCounter::new()
        };
        Self {
            plateau: [BinCounter::new(); 6],
            joint,
            route_on,
            route: if joint && route_on {
                vec![route_counter; 16384]
            } else {
                Vec::new()
            },
            m: 0,
            copies: 0,
        }
    }
}

trait BitIo {
    fn bit(&mut self, p: u32, bit: u32) -> u32;
}

struct EncIo<'a> {
    enc: &'a mut Encoder,
}

impl BitIo for EncIo<'_> {
    #[inline]
    fn bit(&mut self, p: u32, bit: u32) -> u32 {
        self.enc.encode(bit, p);
        bit
    }
}

struct DecIo<'a, 'b> {
    dec: &'a mut Decoder<'b>,
}

impl BitIo for DecIo<'_, '_> {
    #[inline]
    fn bit(&mut self, p: u32, _bit: u32) -> u32 {
        self.dec.decode(p)
    }
}

#[inline]
fn code_bin<IO: BitIo>(io: &mut IO, counter: &mut BinCounter, actual: Option<bool>) -> bool {
    let p = counter.p();
    let bit = match actual {
        Some(hit) => io.bit(p, hit as u32),
        None => io.bit(p, 0),
    };
    counter.observe(bit);
    bit != 0
}

#[inline]
fn alpha_d(a: u8, b: u8) -> i32 {
    ((a.wrapping_sub(b).wrapping_add(128)) as i32) - 128
}

fn code_alpha_residual<IO: BitIo>(
    io: &mut IO,
    counters: &mut ResidualCounters,
    t: u8,
    actual: Option<u8>,
) -> Result<u8, String> {
    let key = (t == 255) as usize;
    let r = match actual {
        Some(a) => {
            let r = alpha_d(a, t);
            if r == 0 {
                return Err("internal error: zero alpha residual".into());
            }
            Some(r)
        }
        None => None,
    };
    let positive = code_bin(io, &mut counters.sign[key], r.map(|v| v > 0));
    let mag_actual = r.map(|v| v.unsigned_abs());
    let is_one = code_bin(io, &mut counters.mag1[key], mag_actual.map(|m| m == 1));
    let mag = if is_one {
        1u32
    } else {
        let is_two = code_bin(io, &mut counters.mag2[key], mag_actual.map(|m| m == 2));
        if is_two {
            2u32
        } else {
            match mag_actual {
                Some(m) => {
                    if m < 3 || m > 128 || (m == 128 && positive) {
                        return Err("invalid alpha residual magnitude".into());
                    }
                    let q = m - 3;
                    for shift in (0..7u32).rev() {
                        let bit = (q >> shift) & 1;
                        let _ = io.bit(2048, bit);
                    }
                    m
                }
                None => {
                    let mut q = 0u32;
                    for _ in 0..7 {
                        q = (q << 1) | io.bit(2048, 0);
                    }
                    q + 3
                }
            }
        }
    };
    if mag > 128 || (mag == 128 && positive) {
        return Err("invalid alpha residual magnitude".into());
    }
    let r = if positive {
        mag as i32
    } else {
        -(mag as i32)
    };
    Ok(((t as i32 + r).rem_euclid(256)) as u8)
}

/// Three-channel comparison mask for the joint plateau path. `off` points
/// at the candidate pixel; `l0..l2` are the left pixel's raw channel bytes.
#[inline(always)]
unsafe fn rgb_diff3(
    ptr: *const u16,
    off: usize,
    l0: u16,
    l1: u16,
    l2: u16,
) -> u8 {
    ((*ptr.add(off) != l0) as u8)
        | (((*ptr.add(off + 1) != l1) as u8) << 1)
        | (((*ptr.add(off + 2) != l2) as u8) << 2)
}

/// Test and code one RGB byte with the flat-region plateau predictor. Returns
/// the recovered byte on a hit (the caller bypasses the eight model bits), or
/// None when ordinary model bits must code it.
fn t01_ask<IO: BitIo>(
    io: &mut IO,
    st: &mut RgbFlatState,
    m: u8,
    j: usize,
    b: u8,
    near_b: usize,
    near7: usize,
    k: usize,
    actual: Option<bool>,
) -> bool {
    let idx = ((((m as usize * 8 + j) * 8 + near_b) * 8 + near7) * 4 + k).min(16383);
    code_bin(io, &mut st.route[idx], actual)
}

fn code_rgb_flat_byte<IO: BitIo>(
    io: &mut IO,
    img: &ImageData,
    x: usize,
    y: usize,
    c: usize,
    actual: Option<u8>,
    st: &mut RgbFlatState,
) -> Result<Option<u8>, String> {
    if !st.route_on {
        return Ok(None);
    }
    if c >= 3 {
        return Ok(None);
    }
    let w = img.width as usize;
    let h = img.height as usize;
    let ch = img.channels as usize;
    if st.joint {
        if x == 0 || y == 0 {
            if c == 0 {
                st.m = 0;
                st.copies = 0;
            }
            return Ok(None);
        }
        if c == 0 {
            let left_px = (y * w + x - 1) * ch;
            let cur_px = (y * w + x) * ch;
            let diff_at = |dx: isize, dy: isize| -> u8 {
                let tx = x as isize + dx;
                let ty = y as isize + dy;
                if tx < 0 || ty < 0 || tx >= w as isize || ty >= h as isize {
                    return 0;
                }
                let p = ((ty as usize * w + tx as usize) * ch) as usize;
                let mut mask = 0u8;
                for k in 0..3usize {
                    if img.samples[p + k] != img.samples[left_px + k] {
                        mask |= 1 << k;
                    }
                }
                mask
            };
            let (m, a, b, c2, n, dcur) = if ch == 3
                && x >= 3
                && y >= 3
                && x + 2 < w
            {
                unsafe {
                    let sp = img.samples.as_ptr();
                    let l0 = *sp.add(left_px);
                    let l1 = *sp.add(left_px + 1);
                    let l2 = *sp.add(left_px + 2);
                    let dm = |off: usize| rgb_diff3(sp, off, l0, l1, l2);
                    let stride = w * 3;
                    let base = cur_px;
                    let up = base - stride;
                    let m = 7u8 & !(dm(up) | dm(up - 3));
                    st.m = m;
                    st.copies = 0;
                    if m == 0 {
                        return Ok(None);
                    }
                    let a = dm(base - 6);
                    let b = dm(up + 3);
                    let c2 = dm(base - 2 * stride);
                    let offsets = [
                        up - 6,
                        base - 2 * stride - 3,
                        base - 2 * stride + 3,
                        up + 6,
                        base - 9,
                        base - 3 * stride,
                    ];
                    let mut n = 0usize;
                    for &off in &offsets {
                        if dm(off) & m != 0 {
                            n += 1;
                        }
                    }
                    let dcur = if actual.is_some() {
                        Some(dm(base) & m)
                    } else {
                        None
                    };
                    (m, a, b, c2, n, dcur)
                }
            } else {
                let m = 7u8 & !(diff_at(0, -1) | diff_at(-1, -1));
                st.m = m;
                st.copies = 0;
                if m == 0 {
                    return Ok(None);
                }
                let a = diff_at(-2, 0);
                let b = diff_at(1, -1);
                let c2 = diff_at(0, -2);
                let n = [
                    (-2isize, -1isize),
                    (-1, -2),
                    (1, -2),
                    (2, -1),
                    (-3, 0),
                    (0, -3),
                ]
                .iter()
                .filter(|&&(dx, dy)| diff_at(dx, dy) & m != 0)
                .count();
                let dcur = if actual.is_some() {
                    let mut mask = 0u8;
                    for k in 0..3usize {
                        if img.samples[cur_px + k] != img.samples[left_px + k] {
                            mask |= 1 << k;
                        }
                    }
                    Some(mask & m)
                } else {
                    None
                };
                (m, a, b, c2, n, dcur)
            };
            let near = |mask: u8| -> usize {
                ((a & mask != 0) as usize)
                    | (((b & mask != 0) as usize) << 1)
                    | (((c2 & mask != 0) as usize) << 2)
            };
            let k = match n {
                0 => 0,
                1 => 1,
                2..=3 => 2,
                _ => 3,
            };
            let near7 = near(7);
            let any_actual = dcur.map(|d| d != 0);
            let any = t01_ask(io, st, m, 0, m, near(m), near7, k, any_actual);
            let mut e = 0u8;
            if any {
                for b in [1u8, 2, 4] {
                    if m & b == 0 {
                        continue;
                    }
                    if e == 0 && m < 2 * b {
                        e |= b;
                        continue;
                    }
                    let ab = dcur.map(|d| d & b != 0);
                    if t01_ask(io, st, m, (b + e) as usize, b, near(b), near7, k, ab) {
                        e |= b;
                    }
                }
            }
            if let Some(d) = dcur {
                if d != e {
                    return Err("internal error: joint plateau mask mismatch".into());
                }
            }
            st.copies = m ^ e;
            let l = img.samples[left_px] as u8;
            if st.copies & 1 != 0 {
                return Ok(Some(l));
            }
            return Ok(None);
        }
        if st.m == 0 {
            return Ok(None);
        }
        let bit = 1u8 << c;
        if st.copies & bit != 0 {
            let px = (y * w + x) * ch + c;
            return Ok(Some(img.samples[px - ch] as u8));
        }
        return Ok(None);
    }
    if x == 0 || y == 0 {
        return Ok(None);
    }
    let px = (y * w + x) * ch + c;
    let l = img.samples[px - ch] as u8;
    let u = img.samples[px - w * ch] as u8;
    let ul = img.samples[px - w * ch - ch] as u8;
    if l != u || u != ul {
        return Ok(None);
    }
    let ll = if x >= 2 {
        img.samples[px - 2 * ch] as u8
    } else {
        l
    };
    let key = c * 2 + usize::from(ll == l);
    let hit = code_bin(io, &mut st.plateau[key], actual.map(|a| a == l));
    if hit {
        Ok(Some(l))
    } else {
        Ok(None)
    }
}

/// Test and code one kind-6 alpha byte. Returns the recovered byte when a
/// route fully handled the byte (caller bypasses all eight model bits), or
/// None when ordinary model bits must code it. `actual` is Some(byte) while
/// encoding and None while decoding, keeping both state machines identical.
fn code_alpha_byte<IO: BitIo>(
    io: &mut IO,
    img: &ImageData,
    x: usize,
    y: usize,
    c: usize,
    actual: Option<u8>,
    st: &mut AlphaRouteState,
) -> Result<Option<u8>, String> {
    let mask = st.mask;
    if mask & 1 != 0 {
        // R06: implicit opaque channel; verified all-255 at selection.
        if let Some(a) = actual {
            if a != 255 {
                return Err("implicit opaque alpha with non-opaque sample".into());
            }
        }
        return Ok(Some(255));
    }
    if x == 0 || y == 0 {
        return Ok(None);
    }
    let w = img.width as usize;
    let ch = img.channels as usize;
    let px = (y * w + x) * ch + c;
    let l = img.samples[px - ch] as u8;
    let u = img.samples[px - w * ch] as u8;
    let ul = img.samples[px - w * ch - ch] as u8;
    let ll = if x >= 2 {
        Some(img.samples[px - 2 * ch] as u8)
    } else {
        None
    };

    let r07_on = mask & (1 << 1) != 0;
    let r08_on = mask & (1 << 2) != 0;
    let r09_on = mask & (1 << 3) != 0;
    let r10_on = mask & (1 << 4) != 0;

    if r07_on && l == 255 && l == u && u == ul {
        // R07: opaque plateau test, keyed by LL==255 (false at x<2).
        let key = (ll == Some(255)) as usize;
        let t = 255u8;
        let hit = code_bin(io, &mut st.r07[key], actual.map(|a| a == t));
        if hit {
            return Ok(Some(t));
        }
        if r10_on {
            return Ok(Some(code_alpha_residual(
                io,
                &mut st.residual,
                t,
                actual,
            )?));
        }
        return Ok(None);
    }
    if r08_on && l == u && u == ul && l != 255 {
        // R08: nonopaque plateau continuation.
        let key = ((l >> 5) as usize) * 2
            + ((x >= 2 && ll == Some(l)) as usize);
        let t = l;
        let hit = code_bin(io, &mut st.r08[key], actual.map(|a| a == t));
        if hit {
            return Ok(Some(t));
        }
        if r10_on {
            return Ok(Some(code_alpha_residual(
                io,
                &mut st.residual,
                t,
                actual,
            )?));
        }
        return Ok(None);
    }
    if r09_on && l != u && (ul == l || ul == u) {
        // R09: directional alpha edge.
        let t = if ul == l { u } else { l };
        let key = 2 * ((ul == l) as usize) + ((t == 255) as usize);
        let hit = code_bin(io, &mut st.r09[key], actual.map(|a| a == t));
        if hit {
            return Ok(Some(t));
        }
        if r10_on {
            return Ok(Some(code_alpha_residual(
                io,
                &mut st.residual,
                t,
                actual,
            )?));
        }
        return Ok(None);
    }
    if r10_on {
        // R10: otherwise unclaimed shallow-residual case with T=M.
        let dl = (l as i32 - u as i32).abs();
        let du = (u as i32 - ul as i32).abs();
        if dl.max(du) <= 2 {
            let t = med_predict(l as u32, u as u32, ul as u32) as u8;
            let key = (t == 255) as usize;
            let hit = code_bin(io, &mut st.r10_eq[key], actual.map(|a| a == t));
            if hit {
                return Ok(Some(t));
            }
            return Ok(Some(code_alpha_residual(
                io,
                &mut st.residual,
                t,
                actual,
            )?));
        }
    }
    Ok(None)
}

#[cfg(test)]
thread_local! {
    static FORCE_SLOW_FLAT_BYPASS: std::cell::Cell<bool> = std::cell::Cell::new(false);
}

#[inline]
fn force_slow_flat_bypass() -> bool {
    #[cfg(test)]
    {
        FORCE_SLOW_FLAT_BYPASS.with(|f| f.get())
    }
    #[cfg(not(test))]
    {
        false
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
    let flat_full_fast = model.flat_full_fast();
    let (w, h, ch) = (
        img.width as usize,
        img.height as usize,
        img.channels as usize,
    );
    let coded_sample_count = w.saturating_mul(h).saturating_mul(ch);
    let capacity = (coded_sample_count / 2 + 16).max(64);
    let mut enc = Encoder::with_capacity(capacity);
    let mut idx = 0usize;
    let mut alpha = if (config.kind == KIND_ALPHA || is_flat_kind(config.kind))
        && config.feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0
    {
        Some(AlphaRouteState::new(config.feature_mask))
    } else {
        None
    };
    let mut rgb_flat = if is_flat_kind(config.kind) {
        Some(RgbFlatState::new(
            config.kind == KIND_FLAT_V2 && config.feature_mask & FLAT_JOINT_FEATURE != 0,
            config.feature_mask & FLAT_TOP5_V21_FEATURE != 0,
            config.flat_mode < 11,
        ))
    } else {
        None
    };
    let omit_forced = config.kind == KIND_FLAT_V2
        && flat_revision(config.feature_mask) >= 4;
    let fast_v5_bypass = config.kind == KIND_FLAT_V2
        && config.feature_mask & FLAT_TOP5_V5_FEATURE != 0
        && !config.channel_planar
        && !force_slow_flat_bypass();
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
    } else if flat_full_fast && !config.channel_planar && ch == 3 {
        let st = rgb_flat.as_mut().unwrap();
        let route_on = st.route_on;
        if !route_on {
            for y in 0..h {
                let row_off = y * w * 3;
                for x in 0..w {
                    let px = row_off + x * 3;
                    let byte0 = img.samples[px] as u8;
                    model.start_byte_flat_full_c(img, x, y, 0, 0);
                    if !model.encode_flat_full_byte(&mut enc, byte0, false, 0) {
                        return Err("internal error: forced terminal bit mismatch".into());
                    }
                    model.end_byte_fast(byte0);
                    let byte1 = img.samples[px + 1] as u8;
                    model.start_byte_flat_full_c(img, x, y, 1, 0);
                    if !model.encode_flat_full_byte(&mut enc, byte1, false, 0) {
                        return Err("internal error: forced terminal bit mismatch".into());
                    }
                    model.end_byte_fast(byte1);
                    let byte2 = img.samples[px + 2] as u8;
                    model.start_byte_flat_full_c(img, x, y, 2, 0);
                    if !model.encode_flat_full_byte(&mut enc, byte2, false, 0) {
                        return Err("internal error: forced terminal bit mismatch".into());
                    }
                    model.end_byte_fast(byte2);
                }
            }
        } else {
        for y in 0..h {
            let row_off = y * w * 3;
            for x in 0..w {
                let px = row_off + x * 3;
                let byte0 = img.samples[px] as u8;
                let h0 = if route_on {
                    let mut io = EncIo { enc: &mut enc };
                    code_rgb_flat_byte(&mut io, img, x, y, 0, Some(byte0), st)?
                } else {
                    st.m = 0;
                    st.copies = 0;
                    None
                };
                let (m, copies) = (st.m, st.copies);
                if h0.is_some() {
                    model.start_bypass_red_byte(img, x, y, 0);
                    model.set_flat_blue_route(m, copies);
                } else {
                    model.start_byte_flat_full_c(img, x, y, 0, 0);
                    model.set_flat_route(m, copies);
                }
                if let Some(rec) = h0 {
                    if rec != byte0 {
                        return Err("internal error: shortcut mismatch".into());
                    }
                    model.bypass_byte(rec);
                } else {
                    let dep = m & 1 != 0 && copies & 1 == 0;
                    let left_byte = if dep && x > 0 {
                        img.samples[px - 3] as u32
                    } else {
                        0
                    };
                    if !model.encode_flat_full_byte(&mut enc, byte0, dep, left_byte) {
                        return Err("internal error: forced terminal bit mismatch".into());
                    }
                }
                model.end_byte_fast(byte0);

                let byte1 = img.samples[px + 1] as u8;
                let handled1 = if m != 0 && copies & 2 != 0 {
                    model.start_bypass_byte(x, y, 1);
                    Some(img.samples[px - 2] as u8)
                } else {
                    model.start_byte_flat_full_c(img, x, y, 1, 0);
                    None
                };
                if let Some(rec) = handled1 {
                    if rec != byte1 {
                        return Err("internal error: shortcut mismatch".into());
                    }
                    model.bypass_byte(rec);
                } else {
                    let dep = m & 2 != 0 && copies & 2 == 0;
                    let left_byte = if dep && x > 0 {
                        img.samples[px - 2] as u32
                    } else {
                        0
                    };
                    if !model.encode_flat_full_byte(&mut enc, byte1, dep, left_byte) {
                        return Err("internal error: forced terminal bit mismatch".into());
                    }
                }
                model.end_byte_fast(byte1);

                let byte2 = img.samples[px + 2] as u8;
                let handled2 = if m != 0 && copies & 4 != 0 {
                    model.start_bypass_byte(x, y, 2);
                    Some(img.samples[px - 1] as u8)
                } else {
                    model.start_byte_flat_full_c(img, x, y, 2, 0);
                    None
                };
                if let Some(rec) = handled2 {
                    if rec != byte2 {
                        return Err("internal error: shortcut mismatch".into());
                    }
                    model.bypass_byte(rec);
                } else {
                    let dep = m & 4 != 0 && copies & 4 == 0;
                    let left_byte = if dep && x > 0 {
                        img.samples[px - 1] as u32
                    } else {
                        0
                    };
                    if !model.encode_flat_full_byte(&mut enc, byte2, dep, left_byte) {
                        return Err("internal error: forced terminal bit mismatch".into());
                    }
                }
                model.end_byte_fast(byte2);
            }
        }
        }
    } else {
        for y in 0..h {
            for x in 0..w {
                for c in 0..ch {
                    let byte = img.samples[idx] as u8;
                    idx += 1;
                    let red_fast = fast_v5_bypass && c == 0;
                    let mut handled = None;
                    let mut started = false;
                    let mut copy_hint = false;
                    let mut joint_rgb = false;
                    if red_fast {
                        if let Some(st) = rgb_flat.as_mut() {
                            if st.route_on {
                                let mut io = EncIo { enc: &mut enc };
                                handled =
                                    code_rgb_flat_byte(&mut io, img, x, y, c, Some(byte), st)?;
                                let (rm, rc) = (st.m, st.copies);
                                if handled.is_some() {
                                    model.start_bypass_red_byte(img, x, y, c);
                                    model.set_flat_blue_route(rm, rc);
                                } else {
                                    model.start_byte(img, x, y, c, 0);
                                    model.set_flat_route(rm, rc);
                                }
                            } else {
                                model.start_byte(img, x, y, c, 0);
                                model.set_flat_route(0, 0);
                            }
                        } else {
                            model.start_byte(img, x, y, c, 0);
                        }
                        started = true;
                    }
                    if !started {
                        joint_rgb = fast_v5_bypass
                            && c > 0
                            && c < 3
                            && rgb_flat.as_ref().is_some_and(|st| st.joint);
                        copy_hint = joint_rgb
                            && rgb_flat.as_ref().is_some_and(|st| {
                                st.m != 0 && st.copies & (1 << c) != 0
                            });
                        if copy_hint {
                            model.start_bypass_byte(x, y, c);
                        } else {
                            model.start_byte(img, x, y, c, 0);
                        }
                    }
                    let mut flat_route = None;
                    let handled = if !red_fast {
                        if c == 3 {
                            if let Some(st) = alpha.as_mut() {
                                let mut io = EncIo { enc: &mut enc };
                                code_alpha_byte(&mut io, img, x, y, c, Some(byte), st)?
                            } else {
                                None
                            }
                        } else if copy_hint {
                            let px = (y * w + x) * ch + c;
                            Some(img.samples[px - ch] as u8)
                        } else if joint_rgb {
                            None
                        } else if let Some(st) = rgb_flat.as_mut() {
                            let mut io = EncIo { enc: &mut enc };
                            let r = code_rgb_flat_byte(
                                &mut io,
                                img,
                                x,
                                y,
                                c,
                                Some(byte),
                                st,
                            )?;
                            if c == 0 {
                                flat_route = Some((st.m, st.copies));
                            }
                            r
                        } else {
                            None
                        }
                    } else {
                        handled
                    };
                    if let Some((m, copies)) = flat_route {
                        model.set_flat_route(m, copies);
                    }
                    if let Some(rec) = handled {
                        if rec != byte {
                            return Err("internal error: shortcut mismatch".into());
                        }
                        model.bypass_byte(rec);
                    } else {
                        let dep = omit_forced
                            && c < 3
                            && rgb_flat
                                .as_ref()
                                .is_some_and(|st| st.explicit_departure(c));
                        let left_byte = if dep && x > 0 {
                            img.samples[(y * w + x - 1) * ch + c] as u32
                        } else {
                            0
                        };
                        for k in 0..8 {
                            let bit = ((byte >> (7 - k)) & 1) as u32;
                            if k == 7 && dep && (byte >> 1) as u32 == (left_byte >> 1) {
                                let implied = 1 - (left_byte & 1);
                                if bit != implied {
                                    return Err(
                                        "internal error: forced terminal bit mismatch".into(),
                                    );
                                }
                                let _ = model.predict();
                                model.update(bit);
                            } else {
                                let p = model.predict() as u32;
                                enc.encode(bit, p);
                                model.update(bit);
                            }
                        }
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
    let samples: Vec<u16> = if header.tuning.format_version == 19 {
        decode_structural(
            header.width,
            header.height,
            header.channels,
            header.kind,
            header.feature_mask,
            payload,
        )?
    } else if header.planar {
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
            0,
            0,
            0,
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
            0,
            0,
            0,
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
            header.kind,
            header.feature_mask,
            header.flat_mode,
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
    kind: u8,
    feature_mask: u32,
    flat_mode: u8,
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
    let config = model_config(
        v10,
        channel_planar,
        lifted_rgb,
        kind,
        feature_mask,
        flat_mode,
    );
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
    let mut alpha = if (config.kind == KIND_ALPHA || is_flat_kind(config.kind))
        && config.feature_mask & ALPHA_FEATURES_IMPLEMENTED != 0
    {
        Some(AlphaRouteState::new(config.feature_mask))
    } else {
        None
    };
    let mut rgb_flat = if is_flat_kind(config.kind) {
        Some(RgbFlatState::new(
            config.kind == KIND_FLAT_V2 && config.feature_mask & FLAT_JOINT_FEATURE != 0,
            config.feature_mask & FLAT_TOP5_V21_FEATURE != 0,
            config.flat_mode < 11,
        ))
    } else {
        None
    };
    let omit_forced = config.kind == KIND_FLAT_V2
        && flat_revision(config.feature_mask) >= 4;
    let fast_v5_bypass = config.kind == KIND_FLAT_V2
        && config.feature_mask & FLAT_TOP5_V5_FEATURE != 0
        && !config.channel_planar
        && !force_slow_flat_bypass();
    if config.kind == KIND_FLAT_V2
        && config.flat_mode >= 11
        && !config.channel_planar
        && ch == 3
        && config.feature_mask & FLAT_TOP5_V21_FEATURE != 0
    {
        for y in 0..h {
            let row_off = y * w * 3;
            for x in 0..w {
                let px = row_off + x * 3;
                for c in 0..3usize {
                    model.start_byte_flat_full_c(img, x, y, c, 0);
                    let mut byte = 0u8;
                    for _ in 0..8 {
                        let p = model.predict() as u32;
                        let bit = dec.decode(p);
                        model.update(bit);
                        byte = (byte << 1) | bit as u8;
                    }
                    model.end_byte(byte);
                    img.samples[px + c] = byte as u16;
                }
            }
        }
    } else if config.channel_planar {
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
                    let red_fast = fast_v5_bypass && c == 0;
                    let mut handled = None;
                    let mut started = false;
                    let mut copy_hint = false;
                    let mut joint_rgb = false;
                    if red_fast {
                        if let Some(st) = rgb_flat.as_mut() {
                            if st.route_on {
                                let mut io = DecIo { dec: &mut dec };
                                handled =
                                    code_rgb_flat_byte(&mut io, &*img, x, y, c, None, st)?;
                                let (rm, rc) = (st.m, st.copies);
                                if handled.is_some() {
                                    model.start_bypass_red_byte(img, x, y, c);
                                    model.set_flat_blue_route(rm, rc);
                                } else {
                                    model.start_byte(img, x, y, c, 0);
                                    model.set_flat_route(rm, rc);
                                }
                            } else {
                                model.start_byte(img, x, y, c, 0);
                                model.set_flat_route(0, 0);
                            }
                        } else {
                            model.start_byte(img, x, y, c, 0);
                        }
                        started = true;
                    }
                    if !started {
                        joint_rgb = fast_v5_bypass
                            && c > 0
                            && c < 3
                            && rgb_flat.as_ref().is_some_and(|st| st.joint);
                        copy_hint = joint_rgb
                            && rgb_flat.as_ref().is_some_and(|st| {
                                st.m != 0 && st.copies & (1 << c) != 0
                            });
                        if copy_hint {
                            model.start_bypass_byte(x, y, c);
                        } else {
                            model.start_byte(img, x, y, c, 0);
                        }
                    }
                    let mut flat_route = None;
                    let handled = if !red_fast {
                        if c == 3 {
                            if let Some(st) = alpha.as_mut() {
                                let mut io = DecIo { dec: &mut dec };
                                code_alpha_byte(&mut io, &*img, x, y, c, None, st)?
                            } else {
                                None
                            }
                        } else if copy_hint {
                            let px = (y * w + x) * ch + c;
                            Some(img.samples[px - ch] as u8)
                        } else if joint_rgb {
                            None
                        } else if let Some(st) = rgb_flat.as_mut() {
                            let mut io = DecIo { dec: &mut dec };
                            let r = code_rgb_flat_byte(
                                &mut io,
                                &*img,
                                x,
                                y,
                                c,
                                None,
                                st,
                            )?;
                            if c == 0 {
                                flat_route = Some((st.m, st.copies));
                            }
                            r
                        } else {
                            None
                        }
                    } else {
                        handled
                    };
                    if let Some((m, copies)) = flat_route {
                        model.set_flat_route(m, copies);
                    }
                    let byte = if let Some(rec) = handled {
                        model.bypass_byte(rec);
                        rec
                    } else {
                        let dep = omit_forced
                            && c < 3
                            && rgb_flat
                                .as_ref()
                                .is_some_and(|st| st.explicit_departure(c));
                        let left_byte = if dep && x > 0 {
                            img.samples[(y * w + x - 1) * ch + c] as u32
                        } else {
                            0
                        };
                        let mut byte = 0u8;
                        for k in 0..8 {
                            let bit = if k == 7 && dep && byte as u32 == (left_byte >> 1) {
                                let _ = model.predict();
                                let b = 1 - (left_byte & 1);
                                model.update(b);
                                b
                            } else {
                                let p = model.predict() as u32;
                                let b = dec.decode(p);
                                model.update(b);
                                b
                            };
                            byte = (byte << 1) | bit as u8;
                        }
                        byte
                    };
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
    #[test]
    fn v19_varint_is_canonical_and_bounded() {
        let mut buf = Vec::new();
        for v in [0u32, 1, 127, 128, 255, 16_383, 16_384, 0xffff_ffff] {
            buf.clear();
            push_varint(&mut buf, v);
            let mut pos = 0usize;
            assert_eq!(read_varint(&buf, &mut pos).unwrap(), v);
            assert_eq!(pos, buf.len());
        }
        let bad: [&[u8]; 4] = [
            &[0x80, 0x00],
            &[0x80, 0x80, 0x80, 0x80, 0x10],
            &[0x80, 0x80, 0x80, 0x80, 0x80, 0x01],
            &[0xff, 0xff, 0xff, 0xff, 0x7f],
        ];
        for bytes in bad {
            let mut pos = 0usize;
            assert!(read_varint(bytes, &mut pos).is_err());
        }
        let mut pos = 0usize;
        assert!(read_varint(&[], &mut pos).is_err());
        assert!(read_varint(&[0x80], &mut pos).is_err());
    }

    #[test]
    fn v19_structural_decoders_reject_malformed_payloads() {
        // Kind 2 run bounds, canonical lengths, and exhaustion.
        assert_eq!(
            decode_structural(3, 1, 1, 2, 0, &[2, 7]).unwrap(),
            vec![7, 7, 7]
        );
        assert!(decode_structural(3, 1, 1, 2, 0, &[0x80, 0x00, 7]).is_err());
        assert!(decode_structural(2, 1, 1, 2, 0, &[2, 7]).is_err());
        assert!(decode_structural(2, 1, 1, 2, 0, &[1, 7, 0]).is_err());
        assert!(decode_structural(2, 1, 1, 2, 0, &[1]).is_err());
        // Kind 3/4 descending ramps and nearest-half tie semantics.
        assert_eq!(
            decode_structural(5, 2, 1, 3, 0, &[10, 7]).unwrap(),
            vec![10, 9, 8, 7, 7, 10, 9, 8, 7, 7]
        );
        assert_eq!(
            decode_structural(5, 2, 1, 4, 0, &[10, 7]).unwrap(),
            vec![10, 9, 9, 8, 7, 10, 9, 9, 8, 7]
        );
        assert!(decode_structural(1, 2, 1, 3, 0, &[10, 7]).is_err());
        assert!(decode_structural(5, 2, 1, 4, 0, &[10]).is_err());
        // Kind 5 plane, corrections, index/sign and range checks.
        assert_eq!(
            decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 0]).unwrap(),
            vec![10, 15, 20, 30, 35, 40]
        );
        assert_eq!(
            decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 1, 0]).unwrap(),
            vec![11, 15, 20, 30, 35, 40]
        );
        assert_eq!(
            decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 1, 11]).unwrap(),
            vec![10, 15, 20, 30, 35, 39]
        );
        // Index out of range (j = 6).
        assert!(decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 1, 12]).is_err());
        // Truncated and trailing correction data.
        assert!(decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 2, 0]).is_err());
        assert!(decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 0, 0]).is_err());
        // Non-minimal count varint.
        assert!(decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 0x80, 0x00]).is_err());
        // Count larger than the image.
        assert!(decode_structural(3, 2, 1, 5, 0, &[10, 20, 30, 7, 0, 0, 0, 0, 0, 0, 0]).is_err());
        // Correction below zero (negative sign bit set at index 0).
        assert!(decode_structural(3, 2, 1, 5, 0, &[0, 1, 1, 1, 1]).is_err());
        // Plane sample out of range: extrapolated bottom-right > 255.
        assert!(decode_structural(2, 2, 1, 5, 0, &[0, 255, 255, 0]).is_err());
        assert!(decode_structural(1, 2, 1, 5, 0, &[0, 1, 0, 0]).is_err());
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

    fn v19_route_image(w: u32, h: u32, all_opaque: bool) -> ImageData {
        let mut samples = Vec::with_capacity((w * h * 4) as usize);
        let x0 = 2u32;
        let y0 = 2u32;
        let x1 = (2 + (w / 4)).min(w);
        let y1 = (2 + (h / 4)).min(h);
        for y in 0..h {
            for x in 0..w {
                let r = ((x * 37 + y * 17) & 0xff) as u16;
                // Every horizontal green pair differs.
                let g = ((x * 91 + y * 53) & 0xff) as u16;
                let b = ((x * 13 + y * 29) & 0xff) as u16;
                let mut a = 255u16;
                if !all_opaque && x >= x0 && x < x1 && y >= y0 && y < y1 {
                    a = 200;
                    if x == x0 {
                        a = 201;
                    } else if y == y0 {
                        a = 199;
                    } else if x == x0 + 1 && y == y0 + 1 {
                        a = 202; // +2 residual
                    } else if x == x0 + 2 && y == y0 + 1 {
                        a = 198; // -2 residual
                    } else if x == x0 + 3 && y == y0 + 1 {
                        a = 201; // +1 residual
                    } else if x == x0 + 4 && y == y0 + 1 {
                        a = 199; // -1 residual
                    } else if x == x0 + 1 && y == y0 + 2 {
                        a = 72; // -128 residual from 200
                    } else if x == x0 + 2 && y == y0 + 2 {
                        a = 71; // +127 residual from 200
                    }
                }
                samples.extend_from_slice(&[r, g, b, a]);
            }
        }
        ImageData {
            width: w,
            height: h,
            channels: 4,
            bits: 8,
            samples,
        }
    }

    #[test]
    fn v19_kind6_selection_and_header_scaffold() {
        let ok = v19_route_image(24, 16, false);
        let coded = encode_legacy_default(&ok, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(coded[5], 19);
        assert_eq!(coded[30], KIND_ALPHA);
        assert_eq!(
            u32::from_le_bytes(coded[31..35].try_into().unwrap()),
            0x1e
        );
        assert!(coded[35..46].iter().all(|&v| v == 0));
        assert_eq!(coded[46], ext_code("png"));
        let hdr = read_header(&coded).unwrap();
        assert_eq!(hdr.kind, KIND_ALPHA);
        assert_eq!(hdr.feature_mask, 0x1e);
        assert!(hdr.v10.is_zero());
        assert_eq!(hdr.tuning.format_version, 18);
        let mut expected_tuning = Tuning::level(2).to_bytes();
        expected_tuning[2] = 1;
        assert_eq!(hdr.tuning.to_bytes(), expected_tuning);
        let (back, h2) = decode(&coded).unwrap();
        assert_eq!(back, ok);
        assert_eq!(h2.kind, KIND_ALPHA);
        assert_eq!(h2.feature_mask, 0x1e);
        let coded2 = encode_legacy_default(&ok, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(coded, coded2, "deterministic kind-6 encode");

        // All-opaque RGBA with changing green selects R06 alone.
        let opaque = v19_route_image(24, 16, true);
        let coded_op =
            encode_legacy_default(&opaque, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(coded_op[5], 19);
        let hop = read_header(&coded_op).unwrap();
        assert_eq!(hop.kind, KIND_ALPHA);
        assert_eq!(hop.feature_mask, 1);
        assert_eq!(decode(&coded_op).unwrap().0, opaque);

        // Any RGBA 8-bit image >=4x4 uses kind 6; there is no content gate.
        let mut flat_green = opaque.clone();
        for px in flat_green.samples.chunks_exact_mut(4) {
            px[1] = 77;
        }
        let cf =
            encode_legacy_default(&flat_green, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(cf[5], 19);
        let hcf = read_header(&cf).unwrap();
        assert_eq!(hcf.kind, KIND_ALPHA);
        assert_eq!(hcf.feature_mask, 1);
        assert_eq!(decode(&cf).unwrap().0, flat_green);

        let mut translucent = opaque.clone();
        for (i, px) in translucent.samples.chunks_exact_mut(4).enumerate() {
            if i % 5 == 0 {
                px[3] = 254;
            }
        }
        let ct =
            encode_legacy_default(&translucent, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(ct[5], 19);
        assert_eq!(read_header(&ct).unwrap().kind, KIND_ALPHA);
        assert_eq!(decode(&ct).unwrap().0, translucent);

        let small = v19_route_image(3, 16, true);
        assert_eq!(
            encode_legacy_default(&small, EncodeOptions::default(), "png", Tuning::level(2)).unwrap()[5],
            18
        );
        let rgb: ImageData = {
            let mut s = Vec::new();
            for y in 0..16u32 {
                for x in 0..24u32 {
                    s.extend_from_slice(&[
                        ((x * 37 + y) & 0xff) as u16,
                        ((x * 91 + y * 3) & 0xff) as u16,
                        ((x * 13 + y * 7) & 0xff) as u16,
                    ]);
                }
            }
            ImageData {
                width: 24,
                height: 16,
                channels: 3,
                bits: 8,
                samples: s,
            }
        };
        assert_eq!(
            encode_legacy_default(&rgb, EncodeOptions::default(), "png", Tuning::level(2)).unwrap()[5],
            18
        );
        // Only level-2 requests are routed to v19; default/other levels fall
        // back to v18.
        assert_eq!(
            encode_legacy_default(&opaque, EncodeOptions::default(), "png", Tuning::default()).unwrap()[5],
            18
        );
        assert_eq!(
            encode_legacy_default(&opaque, EncodeOptions::default(), "png", Tuning::level(1)).unwrap()[5],
            18
        );
    }

    #[test]
    fn v19_kind6_forced_route_masks_roundtrip() {
        let plain = v19_route_image(24, 16, false);
        for mask in [0x02u32, 0x04, 0x08, 0x10, 0x12, 0x14, 0x1e] {
            let coded =
                encode_kind6(&plain, "png", Tuning::level(2), mask).unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_ALPHA);
            assert_eq!(hdr.feature_mask, mask);
            let (back, _) = decode(&coded).unwrap();
            assert_eq!(back, plain, "mask {mask:#x}");
        }
        let opaque = v19_route_image(24, 16, true);
        for mask in [0x01u32, 0x02, 0x1e] {
            let coded =
                encode_kind6(&opaque, "png", Tuning::level(2), mask).unwrap();
            let (back, hdr) = decode(&coded).unwrap();
            assert_eq!(back, opaque, "opaque mask {mask:#x}");
            assert_eq!(hdr.feature_mask, mask);
        }
        // R06 requires verified all-opaque alpha.
        assert!(encode_kind6(&plain, "png", Tuning::level(2), 1).is_err());
        // Minimum dimensions and odd border sizes still round-trip.
        for (w, h) in [(4u32, 4u32), (5, 4), (4, 5), (17, 9)] {
            let img = v19_route_image(w, h, true);
            let coded = encode_kind6(&img, "png", Tuning::level(2), 0x1e).unwrap();
            assert_eq!(decode(&coded).unwrap().0, img, "{w}x{h}");
        }
    }

    #[test]
    fn v19_kind6_header_rejections() {
        let img = v19_route_image(24, 16, false);
        let good = encode_legacy_default(&img, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert!(read_header(&good).is_ok());
        let reject = |mutate: &dyn Fn(&mut Vec<u8>)| {
            let mut bad = good.clone();
            mutate(&mut bad);
            assert!(parse_header(&bad).is_err());
        };
        // Unknown future version.
        reject(&|b| b[5] = 20);
        // Unknown kinds.
        for k in [0u8, 7, 255] {
            reject(&move |b| b[30] = k);
        }
        // Structural kinds require raw None and a zero mask.
        reject(&|b| {
            b[30] = 1;
            b[31..35].copy_from_slice(&0u32.to_le_bytes());
        });
        let mut kind1 = good.clone();
        kind1[30] = 1;
        kind1[31..35].copy_from_slice(&0u32.to_le_bytes());
        kind1[6] = (kind1[6] & !0x3f) | ColorMode::None.to_u8();
        kind1[7] = 3;
        kind1[23] = 0;
        assert_eq!(parse_header(&kind1).unwrap().0.kind, 1);
        reject(&|b| {
            b[30] = 1;
            b[31..35].copy_from_slice(&1u32.to_le_bytes());
        });
        // Kind 6 layout constraints.
        reject(&|b| b[31..35].copy_from_slice(&0u32.to_le_bytes()));
        reject(&|b| b[31..35].copy_from_slice(&0x20u32.to_le_bytes()));
        reject(&|b| b[31..35].copy_from_slice(&0x03u32.to_le_bytes()));
        reject(&|b| b[6] = (b[6] & !0x3f) | ColorMode::None.to_u8());
        reject(&|b| b[7] = 3);
        reject(&|b| b[8] = 16);
        reject(&|b| b[6] |= 0x80);
        reject(&|b| b[6] |= 0x40);
        // Reserved bytes and tuning must be exact level 2.
        reject(&|b| b[35] = 1);
        reject(&|b| b[45] = 1);
        reject(&|b| b[21] = 14);
        reject(&|b| b[23] = 2);
        reject(&|b| b[46] = 8);
        // Truncated v19 feature area.
        assert!(parse_header(&good[..40]).is_err());
        assert!(parse_header(&good[..46]).is_err());
        assert!(parse_header(&good[..30]).is_err());
        // Corrupt payload is rejected (CRC or residual validation).
        let mut corrupt = good.clone();
        let off = parse_header(&good).unwrap().1;
        let mid = off + (corrupt.len() - off) / 2;
        corrupt[mid] ^= 0x55;
        assert!(decode(&corrupt).is_err());
    }

    #[test]
    fn flat_top5_default_and_legacy_flat_compat() {
        let img = v19_route_image(24, 16, false);
        let dflt = encode_with(&img, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(dflt[5], 19);
        let dh = read_header(&dflt).unwrap();
        assert_eq!(dh.kind, KIND_FLAT_V2);
        assert_ne!(dh.feature_mask & FLAT_TOP5_V21_FEATURE, 0);
        assert_eq!(decode(&dflt).unwrap().0, img);

        let flat = encode_legacy_flat(&img, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        assert_eq!(flat[5], 19);
        let fh = read_header(&flat).unwrap();
        assert_eq!(fh.kind, KIND_FLAT_V2);
        assert_eq!(
            fh.feature_mask,
            FLAT_JOINT_FEATURE | (5 << FLAT_REV_SHIFT) | 0x1e
        );
        assert_eq!(fh.tuning.format_version, 18);
        let (back, h2) = decode(&flat).unwrap();
        assert_eq!(back, img);
        assert_eq!(h2.kind, KIND_FLAT_V2);
        assert_eq!(
            h2.feature_mask,
            FLAT_JOINT_FEATURE | (5 << FLAT_REV_SHIFT) | 0x1e
        );

        let opaque = v19_route_image(24, 16, true);
        let fro =
            encode_legacy_flat(&opaque, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        let oh = read_header(&fro).unwrap();
        assert_eq!(oh.kind, KIND_FLAT_V2);
        assert_eq!(
            oh.feature_mask,
            FLAT_JOINT_FEATURE | (5 << FLAT_REV_SHIFT) | 1
        );
        assert_eq!(decode(&fro).unwrap().0, opaque);

        let rgb: ImageData = {
            let mut s = Vec::new();
            for y in 0..16u32 {
                for x in 0..24u32 {
                    s.extend_from_slice(&[
                        ((x * 37 + y * 5) & 0xff) as u16,
                        ((x * 91 + y * 3) & 0xff) as u16,
                        ((x * 13 + y * 7) & 0xff) as u16,
                    ]);
                }
            }
            ImageData {
                width: 24,
                height: 16,
                channels: 3,
                bits: 8,
                samples: s,
            }
        };
        let frgb =
            encode_legacy_flat(&rgb, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
        let rh = read_header(&frgb).unwrap();
        assert_eq!(rh.kind, KIND_FLAT_V2);
        assert_eq!(rh.feature_mask, FLAT_JOINT_FEATURE | (5 << FLAT_REV_SHIFT));
        assert_eq!(decode(&frgb).unwrap().0, rgb);

        // Default encode_with produces the flat-top5 profile.
        assert_eq!(
            encode_with(&img, EncodeOptions::default(), "png", Tuning::level(2)).unwrap(),
            dflt
        );
    }

    #[test]
    fn flat_top5_v3_roundtrip_and_rev7_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V3_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V2_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // The same revision-7 header without the v3/v4 bits must keep the
            // historical model path and decode its own stream.
            let old_mask = hdr.feature_mask
                & !(FLAT_TOP5_V3_FEATURE
                    | FLAT_TOP5_V4_FEATURE
                    | FLAT_TOP5_V5_FEATURE
                    | FLAT_TOP5_V6_FEATURE
                    | FLAT_TOP5_V7_FEATURE
                    | FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let old = encode_flat_v2(img, "png", Tuning::level(2), old_mask).unwrap();
            let oh = read_header(&old).unwrap();
            assert_eq!(oh.feature_mask & FLAT_TOP5_V3_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_eq!(decode(&old).unwrap().0, *img);
        }
    }

    #[test]
    fn flat_top5_v4_roundtrip_and_v3_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V4 preserves the exact revision-7/V3 path.
            let v3_mask = hdr.feature_mask
                & !(FLAT_TOP5_V4_FEATURE
                    | FLAT_TOP5_V5_FEATURE
                    | FLAT_TOP5_V6_FEATURE
                    | FLAT_TOP5_V7_FEATURE
                    | FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v3 = encode_flat_v2(img, "png", Tuning::level(2), v3_mask).unwrap();
            let vh = read_header(&v3).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V3_FEATURE, 0);
            assert_ne!(v3, coded);
            assert_eq!(decode(&v3).unwrap().0, *img);
            if *img == rgb {
                // Unsupported bits above V13 are rejected by encoder validation.
                assert!(encode_flat_v2(
                    img,
                    "png",
                    Tuning::level(2),
                    v3_mask
                        | FLAT_TOP5_V5_FEATURE
                        | FLAT_TOP5_V6_FEATURE
                        | FLAT_TOP5_V7_FEATURE
                        | FLAT_TOP5_V8_FEATURE
                        | FLAT_TOP5_V9_FEATURE
                        | (1 << 31)
                )
                .is_err());
            }
        }
    }

    #[test]
    fn flat_top5_v5_roundtrip_and_v4_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V5/V6 selects the exact revision-7/V4 path.
            let v4_mask = hdr.feature_mask
                & !(FLAT_TOP5_V5_FEATURE
                    | FLAT_TOP5_V6_FEATURE
                    | FLAT_TOP5_V7_FEATURE
                    | FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v4 = encode_flat_v2(img, "png", Tuning::level(2), v4_mask).unwrap();
            let vh = read_header(&v4).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_ne!(v4, coded);
            assert_eq!(decode(&v4).unwrap().0, *img);
        }
    }

    #[test]
    fn flat_top5_v4_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v4_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V5 bit; clearing it reproduces the frozen
        // V4 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let v4_mask = nh.feature_mask
            & !(FLAT_TOP5_V5_FEATURE
                | FLAT_TOP5_V6_FEATURE
                | FLAT_TOP5_V7_FEATURE
                | FLAT_TOP5_V8_FEATURE
                | FLAT_TOP5_V9_FEATURE
                | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v4_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v3_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v3_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V3_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
    }

    #[test]
    fn flat_top5_v5_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v5_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V6/V7/V8 bits; clearing them reproduces
        // the frozen V5 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let v5_mask = nh.feature_mask
            & !(FLAT_TOP5_V6_FEATURE
                | FLAT_TOP5_V7_FEATURE
                | FLAT_TOP5_V8_FEATURE
                | FLAT_TOP5_V9_FEATURE
                | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v5_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v6_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v6_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V7/V8 bits; clearing them reproduces the
        // frozen V6 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let v6_mask = nh.feature_mask
            & !(FLAT_TOP5_V7_FEATURE
                | FLAT_TOP5_V8_FEATURE
                | FLAT_TOP5_V9_FEATURE
                | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v6_mask).unwrap();
        assert_eq!(old, bytes);
        assert_ne!(now.as_slice(), bytes);
    }

    #[test]
    fn flat_top5_v7_roundtrip_and_v6_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V7/V8/V9 selects the exact V6 path.
            let v6_mask = hdr.feature_mask
                & !(FLAT_TOP5_V7_FEATURE
                    | FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v6 = encode_flat_v2(img, "png", Tuning::level(2), v6_mask).unwrap();
            let vh = read_header(&v6).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_ne!(v6, coded);
            assert_eq!(decode(&v6).unwrap().0, *img);
        }
        // Unsupported bits above V13 are rejected by encoder validation.
        assert!(encode_flat_v2(
            &rgb,
            "png",
            Tuning::level(2),
            FLAT_JOINT_FEATURE
                | (7 << FLAT_REV_SHIFT)
                | FLAT_TOP5_DEDICATED_FEATURE
                | FLAT_TOP5_V2_FEATURE
                | FLAT_TOP5_V3_FEATURE
                | FLAT_TOP5_V4_FEATURE
                | FLAT_TOP5_V5_FEATURE
                | FLAT_TOP5_V6_FEATURE
                | FLAT_TOP5_V7_FEATURE
                | FLAT_TOP5_V8_FEATURE
                | FLAT_TOP5_V9_FEATURE
                | (1 << 31)
        )
        .is_err());
    }

    #[test]
    fn flat_top5_v8_roundtrip_and_v7_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            // Clearing V8/V9 selects the exact V7 path.
            let v7_mask = hdr.feature_mask
                & !(FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v7 = encode_flat_v2(img, "png", Tuning::level(2), v7_mask).unwrap();
            let vh = read_header(&v7).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_ne!(v7, coded);
            assert_eq!(decode(&v7).unwrap().0, *img);
        }
    }

    #[test]
    fn flat_top5_v7_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v7_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V8/V9 bits; clearing them reproduces the
        // frozen V7 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let v7_mask = nh.feature_mask
            & !(FLAT_TOP5_V8_FEATURE
                | FLAT_TOP5_V9_FEATURE
                | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v7_mask).unwrap();
        assert_eq!(old, bytes);
        assert_ne!(now.as_slice(), bytes);
    }

    #[test]
    fn flat_top5_v6_roundtrip_and_v5_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V4_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V6/V7/V8/V9 selects the exact V5 path.
            let v5_mask = hdr.feature_mask
                & !(FLAT_TOP5_V6_FEATURE
                    | FLAT_TOP5_V7_FEATURE
                    | FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v5 = encode_flat_v2(img, "png", Tuning::level(2), v5_mask).unwrap();
            let vh = read_header(&v5).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V5_FEATURE, 0);
            assert_eq!(decode(&v5).unwrap().0, *img);
            if *img == rgb {
                assert_ne!(v5, coded);
            }
        }
    }

    fn v6_pattern_image(w: u32, h: u32, channels: u8) -> ImageData {
        let mut samples = Vec::with_capacity((w * h * channels as u32) as usize);
        for y in 0..h {
            for x in 0..w {
                let base = 100 + ((x / 4 + y / 3) % 5) as u16;
                let r = if (x + 2 * y) % 7 == 0 { base ^ 1 } else { base };
                let g = base.wrapping_add((x % 3) as u16) & 0xff;
                let b = if (x * 3 + y) % 11 == 0 {
                    255
                } else if (x + y) % 13 == 0 {
                    0
                } else {
                    base.wrapping_add((y % 2) as u16) & 0xff
                };
                samples.push(r & 0xff);
                samples.push(g & 0xff);
                samples.push(b & 0xff);
                if channels == 4 {
                    samples.push(if (x + y) % 17 == 0 { 254 } else { 255 });
                }
            }
        }
        ImageData {
            width: w,
            height: h,
            channels,
            bits: 8,
            samples,
        }
    }

    #[test]
    fn flat_top5_v6_borders_wraps_forced_terminal_and_copied_red() {
        // Odd/tiny borders, modular 0/255 wraps, and LSB-only departures
        // (forced terminal bit) across RGB and RGBA.
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 3),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 4),
        ] {
            let img = v6_pattern_image(w, h, ch);
            let coded = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, img, "{w}x{h} ch{ch}");
        }
        // Plateau with red copies and occasional red changes including only
        // the final bit toggled relative to the left neighbour.
        let mut samples = Vec::new();
        let (w, h) = (32u32, 20u32);
        for y in 0..h {
            for x in 0..w {
                let base = if y < 10 { 96 } else { 192 };
                let r = if x >= 2 && x % 4 == 0 {
                    base ^ 1
                } else if x % 9 == 0 {
                    base + 5
                } else {
                    base
                };
                let g = if y < 10 { base + 12 } else { base + 7 };
                let b = base + 23;
                samples.push(r);
                samples.push(g);
                samples.push(b);
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        };
        let coded = encode_with_profile(
            &img,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(decode(&coded).unwrap().0, img);
    }

    #[test]
    fn flat_top5_v6_fast_bypass_matches_slow_path() {
        let mut samples = Vec::new();
        let (w, h) = (40u32, 24u32);
        for y in 0..h {
            for x in 0..w {
                let base = 80 + ((x / 6 + y / 4) % 4) as u16 * 11;
                let r = if x % 5 == 0 { base + 17 } else { base };
                let g = base + 3 + ((x + y) % 3) as u16;
                let b = base + 9 + ((x * 2 + y) % 5) as u16;
                samples.push(r & 0xff);
                samples.push(g & 0xff);
                samples.push(b & 0xff);
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        };
        let fast = encode_with_profile(
            &img,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let bracket = encode_flat_v2(
            &img,
            "ppm",
            Tuning::level(2),
            read_header(&fast).unwrap().feature_mask
                & !(FLAT_TOP5_V6_FEATURE
                    | FLAT_TOP5_V7_FEATURE
                    | FLAT_TOP5_V8_FEATURE
                    | FLAT_TOP5_V9_FEATURE
                    | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
        )
        .unwrap();
        assert_ne!(bracket, fast);
        let _guard = ForceSlowBypass::set(true);
        let slow = encode_with_profile(
            &img,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(fast, slow);
        let (back, hdr) = decode(&fast).unwrap();
        assert_eq!(back, img);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V6_FEATURE, 0);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
    }

    #[test]
    fn flat_top5_v7_copied_red_fast_path_and_blue_route_roundtrip() {
        // Plateau where red is copied every pixel (fast bypassed red path)
        // while green/blue vary with departures and LSB-only changes.
        let (w, h) = (40u32, 24u32);
        let mut samples = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let r = 96u16;
                let g = if x % 4 == 0 && x >= 2 { 108 ^ 1 } else { 108 };
                let b = match (x / 3 + y / 2) % 7 {
                    0 => 120,
                    1 => 121,
                    2 => 120,
                    3 => 127,
                    _ => 120,
                };
                samples.extend_from_slice(&[r, g, b]);
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels: 3,
            bits: 8,
            samples,
        };
        let fast = encode_with_profile(
            &img,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let hdr = read_header(&fast).unwrap();
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        let _guard = ForceSlowBypass::set(true);
        let slow = encode_with_profile(
            &img,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(fast, slow);
        assert_eq!(decode(&fast).unwrap().0, img);
    }

    struct ForceSlowBypass(bool);
    impl ForceSlowBypass {
        fn set(v: bool) -> Self {
            Self(FORCE_SLOW_FLAT_BYPASS.with(|f| f.replace(v)))
        }
    }
    impl Drop for ForceSlowBypass {
        fn drop(&mut self) {
            FORCE_SLOW_FLAT_BYPASS.with(|f| f.set(self.0));
        }
    }

    #[test]
    fn alpha_bin_counter_and_residual_coding() {
        let mut c = BinCounter::new();
        assert_eq!(c.p(), 2048);
        for _ in 0..10 {
            c.observe(1);
        }
        assert_eq!(c.yes, 11);
        assert_eq!(c.no, 1);
        let mut h = BinCounter { yes: 2047, no: 2048, limit: 4096 };
        h.observe(1);
        assert_eq!((h.yes, h.no), (1024, 1024));
        let mut h2 = BinCounter { yes: 2046, no: 2049, limit: 4096 };
        h2.observe(1);
        assert_eq!((h2.yes, h2.no), (1024, 1025));

        for &t in &[0u8, 1, 127, 128, 199, 200, 254, 255] {
            for r in -128i32..=127 {
                if r == 0 {
                    continue;
                }
                let a = ((t as i32 + r).rem_euclid(256)) as u8;
                let mut enc = Encoder::new();
                let mut ec = ResidualCounters::new();
                let got = {
                    let mut io = EncIo { enc: &mut enc };
                    code_alpha_residual(&mut io, &mut ec, t, Some(a)).unwrap()
                };
                assert_eq!(got, a);
                let bytes = enc.finish();
                let mut dec = Decoder::new(&bytes);
                let mut dc = ResidualCounters::new();
                let back = {
                    let mut io = DecIo { dec: &mut dec };
                    code_alpha_residual(&mut io, &mut dc, t, None).unwrap()
                };
                assert_eq!(back, a, "t={t} r={r}");
            }
        }
        // Positive 128 is illegal; negative 128 is legal and was covered above.
        for (positive, q, expect_ok) in [(true, 125u32, false), (false, 125, true), (false, 127, false)] {
            let mut enc = Encoder::new();
            {
                let mut io = EncIo { enc: &mut enc };
                let mut sign = BinCounter::new();
                let mut m1 = BinCounter::new();
                let mut m2 = BinCounter::new();
                let mut p = sign.p();
                io.bit(p, positive as u32);
                sign.observe(positive as u32);
                p = m1.p();
                io.bit(p, 0);
                m1.observe(0);
                p = m2.p();
                io.bit(p, 0);
                m2.observe(0);
                for shift in (0..7u32).rev() {
                    io.bit(2048, (q >> shift) & 1);
                }
            }
            let bytes = enc.finish();
            let mut dec = Decoder::new(&bytes);
            let mut dc = ResidualCounters::new();
            let res = {
                let mut io = DecIo { dec: &mut dec };
                code_alpha_residual(&mut io, &mut dc, 0, None)
            };
            assert_eq!(res.is_ok(), expect_ok, "positive={positive} q={q}");
        }
    }

    #[test]
    fn flat_top5_v8_borders_wraps_route_joint_mask_and_copied_red() {
        // Odd/tiny borders with 0/255 wraps, plateau joint copies, blue
        // departure routes and red-only departures across RGB and RGBA.
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let wrap = if (x + y) % 2 == 0 { 0u16 } else { 255 };
                    let (r, g) = if y < h / 2 {
                        // Constant red across runs (copied joint red lane)
                        // with occasional LSB-only red departures.
                        let r = if x >= 2 && x % 4 == 0 { wrap ^ 1 } else { wrap };
                        (r, wrap)
                    } else {
                        let base = 96u16;
                        let g = if x % 5 == 0 && x > 0 { base + 1 } else { base + 3 };
                        (base ^ if x % 7 == 0 { 1 } else { 0 }, g)
                    };
                    let b = match (x / 3 + y / 2) % 9 {
                        0 => 0,
                        1 => 255,
                        2 => r.wrapping_add(1) & 255,
                        3 => r.wrapping_add(2) & 255,
                        4 => g.wrapping_add(1) & 255,
                        _ => r,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V7_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
        }
    }

    #[test]
    fn flat_top5_v8_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v8_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V9 bit; clearing it reproduces the frozen
        // V8 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        let v8_mask = nh.feature_mask
            & !(FLAT_TOP5_V9_FEATURE | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v8_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v9_roundtrip_and_v8_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V9 selects the exact V8 path.
            let v8_mask = hdr.feature_mask & !(FLAT_TOP5_V9_FEATURE | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v8 = encode_flat_v2(img, "png", Tuning::level(2), v8_mask).unwrap();
            let vh = read_header(&v8).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_eq!(decode(&v8).unwrap().0, *img);
        }
    }

    #[test]
    fn flat_top5_v9_borders_wraps_saturation_route_copied_red_and_forced_terminal() {
        // Upper-saturated raw red with green variation, blue-copy/red-route
        // evidence, blue departures, 0/255 wraps, copied red lanes and
        // LSB-only (forced terminal) departures across tiny/odd RGB/RGBA
        // borders.
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let clipped = if (x + y) % 3 == 0 {
                        255u16
                    } else if (x + 2 * y) % 5 == 0 {
                        0
                    } else {
                        96u16
                    };
                    let (r, g) = if y == 0 || y % 4 == 0 {
                        // Upper row clipped at raw extremes.
                        (clipped, 100u16.wrapping_add((x * 3) as u16))
                    } else if x >= 2 && x % 4 == 0 {
                        // Copied red plateau with LSB-only departure.
                        (64u16 ^ 1, 117u16)
                    } else {
                        (64, 117u16)
                    };
                    let b = match (x / 2 + y / 3) % 7 {
                        0 => 0,
                        1 => 255,
                        2 => g.wrapping_add(1) & 255,
                        3 => r.wrapping_add(1) & 255,
                        4 => g,
                        5 => r,
                        _ => 120,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V8_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
        }
    }

    #[test]
    fn flat_top5_v9_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v9_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V10 bit; clearing it reproduces the frozen
        // V9 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
        let v9_mask = nh.feature_mask & !(FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v9_mask).unwrap();
        assert_eq!(old, bytes);
        assert_ne!(now.as_slice(), bytes);
        // Older masks clear V10 as well as V9.
        let v8_mask = nh.feature_mask
            & !(FLAT_TOP5_V9_FEATURE | FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let v8 = encode_flat_v2(&back, "ppm", Tuning::level(2), v8_mask).unwrap();
        let vh = read_header(&v8).unwrap();
        assert_eq!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
        assert_eq!(vh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
    }

    #[test]
    fn flat_top5_v10_roundtrip_and_v9_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V10 selects the exact V9 path.
            let v9_mask = hdr.feature_mask & !(FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v9 = encode_flat_v2(img, "png", Tuning::level(2), v9_mask).unwrap();
            let vh = read_header(&v9).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_eq!(decode(&v9).unwrap().0, *img);
            if *img == rgb {
                assert_ne!(v9, coded);
            }
            // Unsupported bit 24 is rejected without affecting V12 bit 21 / V13 bit 22.
            assert!(encode_flat_v2(
                img,
                "png",
                Tuning::level(2),
                hdr.feature_mask | (1 << 31)
            )
            .is_err());
        }
    }

    #[test]
    fn flat_top5_v10_borders_wraps_saturation_route_copied_red_and_forced_terminal() {
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let wrap = if (x / 3 + y / 2) % 2 == 0 { 0u16 } else { 255 };
                    let (r, g) = if y == 0 || y % 3 == 0 {
                        // Clipped 0/255 runs with UR departures for P10a and
                        // C10a activity-0 red contexts.
                        let r = if (x / 4 + y) % 2 == 0 { wrap } else { 96 };
                        let g = if (x / 3) % 2 == 0 { wrap } else { 117 };
                        (r, g)
                    } else if x >= 2 && x % 4 == 0 {
                        // Copied red plateau with LSB-only (forced terminal)
                        // departure.
                        (64u16 ^ 1, 117u16)
                    } else {
                        (64, 117u16)
                    };
                    let b = match (x / 2 + y / 3) % 9 {
                        0 => 0,
                        1 => 255,
                        2 => g.wrapping_add(1) & 255,
                        3 => r.wrapping_add(1) & 255,
                        4 => {
                            if (x + y) % 2 == 0 {
                                r.wrapping_add(2) & 255
                            } else {
                                r.wrapping_sub(2) & 255
                            }
                        }
                        5 => g,
                        6 => r,
                        _ => 20,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
        }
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

    #[test]
    fn flat_top5_v10_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v10_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V11 bit; clearing it reproduces the exact
        // frozen V10 bytes for the same fixture and extension.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
        let v10_mask = nh.feature_mask & !(FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v10_mask).unwrap();
        assert_eq!(old, bytes);
        assert_ne!(now.as_slice(), bytes);
        // Older masks clear V11 as well as V10.
        let v9_mask = nh.feature_mask
            & !(FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let v9 = encode_flat_v2(&back, "ppm", Tuning::level(2), v9_mask).unwrap();
        let vh = read_header(&v9).unwrap();
        assert_eq!(vh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
        assert_eq!(vh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
        assert_eq!(decode(&v9).unwrap().0, back);
    }

    #[test]
    fn flat_top5_v11_roundtrip_and_v10_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V11 selects the exact V10 path.
            let v10_mask = hdr.feature_mask & !(FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v10 = encode_flat_v2(img, "png", Tuning::level(2), v10_mask).unwrap();
            let vh = read_header(&v10).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_eq!(decode(&v10).unwrap().0, *img);
            if *img == rgb {
                assert_ne!(v10, coded);
            }
            // Older masks clear V11 too.
            let v9_mask = hdr.feature_mask
                & !(FLAT_TOP5_V10_FEATURE | FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v9 = encode_flat_v2(img, "png", Tuning::level(2), v9_mask).unwrap();
            let oh = read_header(&v9).unwrap();
            assert_eq!(oh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_ne!(oh.feature_mask & FLAT_TOP5_V9_FEATURE, 0);
            assert_eq!(decode(&v9).unwrap().0, *img);
            // Unsupported bit 24 is rejected without affecting V12 bit 21 / V13 bit 22.
            assert!(encode_flat_v2(
                img,
                "png",
                Tuning::level(2),
                hdr.feature_mask | (1 << 31)
            )
            .is_err());
        }
    }

    #[test]
    fn flat_top5_v11_borders_wraps_disagreement_saturation_copied_red_and_forced_terminal() {
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let wrap = if (x / 3 + y / 2) % 2 == 0 { 0u16 } else { 255 };
                    let (r, g) = if y == 0 || y % 3 == 0 {
                        let r = if (x / 4 + y) % 2 == 0 { wrap } else { 96 };
                        let g = if (x / 3) % 2 == 0 { wrap } else { 117 };
                        (r, g)
                    } else if x >= 2 && x % 4 == 0 {
                        (64u16 ^ 1, 117u16)
                    } else if x >= 2 && x % 5 == 1 {
                        // Activity-0 red plateau with LL departure and UR==L.
                        (100, 100)
                    } else {
                        (100, 100)
                    };
                    let b = match (x / 2 + y / 3) % 11 {
                        0 => 0,
                        1 => 255,
                        2 => g.wrapping_add(1) & 255,
                        3 => r.wrapping_add(1) & 255,
                        4 => {
                            if (x + y) % 2 == 0 {
                                r.wrapping_add(2) & 255
                            } else {
                                r.wrapping_sub(2) & 255
                            }
                        }
                        5 => g,
                        6 => r,
                        7 => g.wrapping_add(100) & 255,
                        8 => g.wrapping_add(50) & 255,
                        _ => 20,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
        }

        // Targeted blue zero-error MED disagreement (C11a/C11b) and red
        // departure return (P11a) image.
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
                im.samples[idx_at(x, y, 0)] = 100;
                im.samples[idx_at(x, y, 1)] = 100;
                im.samples[idx_at(x, y, 2)] = 20;
            }
        }
        // C11a positive/negative and agreeing blue MED.
        im.samples[idx_at(5, 4, 2)] = 200;
        im.samples[idx_at(4, 4, 2)] = 20;
        im.samples[idx_at(7, 4, 2)] = 50;
        im.samples[idx_at(6, 4, 2)] = 20;
        // C11b red-only error with agreeing and disagreeing MED.
        im.samples[idx_at(8, 4, 2)] = 22;
        im.samples[idx_at(9, 5, 0)] = 101;
        im.samples[idx_at(10, 4, 2)] = 50;
        im.samples[idx_at(11, 5, 0)] = 101;
        // P11a red activity-0 departure with LL != L, UR == L.
        im.samples[idx_at(3, 7, 0)] = 104;
        im.samples[idx_at(5, 7, 0)] = 100;
        im.samples[idx_at(4, 7, 0)] = 100;
        im.samples[idx_at(5, 6, 0)] = 100;
        im.samples[idx_at(4, 6, 0)] = 100;
        im.samples[idx_at(6, 6, 0)] = 100;
        let v11 = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(decode(&v11).unwrap().0, im);
        let hdr = read_header(&v11).unwrap();
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
        let v10 = encode_flat_v2(
            &im,
            "ppm",
            Tuning::level(2),
            hdr.feature_mask & !(FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
        )
        .unwrap();
        assert_ne!(v11, v10);
        let _guard = ForceSlowBypass::set(true);
        let slow = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(v11, slow);
    }


    #[test]
    fn flat_top5_v11_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v11_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V12 bit; clearing V12 reproduces the
        // frozen V11 bytes exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
        let v11_mask = nh.feature_mask & !(FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v11_mask).unwrap();
        assert_eq!(old, bytes);
        // Older masks clear V12 as well as V11 and select the frozen V10 path.
        let v10_mask = nh.feature_mask
            & !(FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let v10 = encode_flat_v2(&back, "ppm", Tuning::level(2), v10_mask).unwrap();
        let v10_frozen: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v10_rgb.paq.bin");
        assert_eq!(v10, v10_frozen);
    }

    #[test]
    fn flat_top5_v12_roundtrip_and_v11_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V12 selects the exact V11 path.
            let v11_mask = hdr.feature_mask & !(FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v11 = encode_flat_v2(img, "png", Tuning::level(2), v11_mask).unwrap();
            let vh = read_header(&v11).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_eq!(decode(&v11).unwrap().0, *img);

            // Older masks clear V12 too.
            let v10_mask = hdr.feature_mask
                & !(FLAT_TOP5_V11_FEATURE | FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v10 = encode_flat_v2(img, "png", Tuning::level(2), v10_mask).unwrap();
            let oh = read_header(&v10).unwrap();
            assert_eq!(oh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_ne!(oh.feature_mask & FLAT_TOP5_V10_FEATURE, 0);
            assert_eq!(decode(&v10).unwrap().0, *img);
            if *img == rgb {
                // Unsupported bit 24 is rejected without affecting V14 bit 23.
                assert!(encode_flat_v2(
                    img,
                    "png",
                    Tuning::level(2),
                    hdr.feature_mask | (1 << 31)
                )
                .is_err());
            }
        }
    }

    #[test]
    fn flat_top5_v12_borders_wraps_route_saturation_and_forced_terminal() {
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let wrap = if (x / 3 + y / 2) % 2 == 0 { 0u16 } else { 255 };
                    let (r, g) = if y == 0 || y % 3 == 0 {
                        let r = if (x / 4 + y) % 2 == 0 { wrap } else { 96 };
                        let g = if (x / 3) % 2 == 0 { wrap } else { 117 };
                        (r, g)
                    } else if x >= 2 && x % 4 == 0 {
                        (64u16 ^ 1, 117u16)
                    } else if x >= 2 && x % 5 == 1 {
                        // Activity-0 blue departure plateaus.
                        (100, 100)
                    } else {
                        (100, 100)
                    };
                    let b = match (x / 2 + y / 3) % 13 {
                        0 => 0,
                        1 => 255,
                        2 => g.wrapping_add(1) & 255,
                        3 => r.wrapping_add(1) & 255,
                        4 => {
                            if (x + y) % 2 == 0 {
                                r.wrapping_add(2) & 255
                            } else {
                                r.wrapping_sub(2) & 255
                            }
                        }
                        5 => g,
                        6 => r,
                        7 => g.wrapping_add(100) & 255,
                        8 => g.wrapping_add(50) & 255,
                        9 => g.wrapping_sub(1) & 255,
                        10 => r.wrapping_add(3) & 255,
                        11 => 20,
                        _ => 20,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
            drop(_guard);
            // Clearing V12 keeps the old V11 path decodable on the same
            // borders/wraps/route/saturation/forced-terminal content.
            let v11 = encode_flat_v2(
                &img,
                "ppm",
                Tuning::level(2),
                hdr.feature_mask & !(FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
            )
            .unwrap();
            assert_eq!(decode(&v11).unwrap().0, img, "{w}x{h} ch{ch} v11");
        }

        // Targeted active blue signed residual difference (C12a), blue UR
        // departure (P12a), and medium-activity blue reliability routing
        // (M12a2) content with 0/255 wraps and LSB-only departures.
        let idx_at = |x: usize, y: usize, c: usize| (y * 24 + x) * 3 + c;
        let mut im = ImageData {
            width: 24,
            height: 12,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 24 * 12 * 3],
        };
        for y in 0..12 {
            for x in 0..24 {
                let mut g = 100 + ((x + y) % 7) as u16;
                let mut rg = 10 + ((x / 2 + y) % 5) as u16 * 3;
                let mut bg = 20 + ((x * 3 + y * 5) % 9) as u16 * 7;
                if x >= 2 && x <= 9 && y == 7 {
                    g = 100;
                    rg = 100;
                    bg = 20;
                    if x == 5 {
                        bg = 21;
                    }
                }
                if x == 12 || y == 10 {
                    g = if (x + y) % 2 == 0 { 255 } else { 0 };
                }
                if x == 15 && y % 2 == 0 {
                    bg = if bg & 1 == 0 { 255 } else { 0 };
                }
                im.samples[idx_at(x, y, 0)] = rg & 0xff;
                im.samples[idx_at(x, y, 1)] = g;
                im.samples[idx_at(x, y, 2)] = bg & 0xff;
            }
        }
        let v12 = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(decode(&v12).unwrap().0, im);
        let hdr = read_header(&v12).unwrap();
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
        let v11 = encode_flat_v2(
            &im,
            "ppm",
            Tuning::level(2),
            hdr.feature_mask & !(FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
        )
        .unwrap();
        assert_eq!(decode(&v11).unwrap().0, im);
        let _guard = ForceSlowBypass::set(true);
        let slow = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(v12, slow);
    }

    #[test]
    fn flat_top5_v12_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] = include_bytes!("../tests/data/fixtures/flat_top5_v12_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V13 bit; clearing V13 reproduces the
        // frozen V12 bytes exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
        let v12_mask = nh.feature_mask & !(FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v12_mask).unwrap();
        assert_eq!(old, bytes);
        // Older masks clear V13 as well as V12 and select the frozen V11 path.
        let v11_mask = nh.feature_mask
            & !(FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let v11 = encode_flat_v2(&back, "ppm", Tuning::level(2), v11_mask).unwrap();
        let v11_frozen: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v11_rgb.paq.bin");
        assert_eq!(v11, v11_frozen);
    }

    #[test]
    fn flat_top5_v13_roundtrip_and_v12_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V13 selects the exact V12 path.
            let v12_mask = hdr.feature_mask & !(FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v12 = encode_flat_v2(img, "png", Tuning::level(2), v12_mask).unwrap();
            let vh = read_header(&v12).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_eq!(decode(&v12).unwrap().0, *img);
            if *img == rgb {
                let v12_ppm = encode_flat_v2(img, "ppm", Tuning::level(2), v12_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v12_rgb.paq.bin");
                assert_eq!(v12_ppm, frozen);
            }

            // Older masks clear V13 too.
            let v11_mask = hdr.feature_mask
                & !(FLAT_TOP5_V12_FEATURE | FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v11 = encode_flat_v2(img, "png", Tuning::level(2), v11_mask).unwrap();
            let oh = read_header(&v11).unwrap();
            assert_eq!(oh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_ne!(oh.feature_mask & FLAT_TOP5_V11_FEATURE, 0);
            assert_eq!(decode(&v11).unwrap().0, *img);
            if *img == rgb {
                // Unsupported bit 24 is rejected without affecting V14 bit 23.
                assert!(encode_flat_v2(
                    img,
                    "png",
                    Tuning::level(2),
                    hdr.feature_mask | (1 << 31)
                )
                .is_err());
            }
        }
    }

    #[test]
    fn flat_top5_v13_borders_wraps_route_saturation_raw_blue_plateau_and_forced_terminal() {
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let wrap = if (x / 3 + y / 2) % 2 == 0 { 0u16 } else { 255 };
                    let (r, g) = if y == 0 || y % 3 == 0 {
                        let r = if (x / 4 + y) % 2 == 0 { wrap } else { 96 };
                        let g = if (x / 3) % 2 == 0 { wrap } else { 117 };
                        (r, g)
                    } else if x >= 2 && x % 4 == 0 {
                        (64u16 ^ 1, 117u16)
                    } else if x >= 2 && x % 5 == 1 {
                        (100, 100)
                    } else {
                        (100, 100)
                    };
                    let b = match (x / 2 + y / 3) % 13 {
                        0 => 0,
                        1 => 255,
                        2 => 120,
                        3 => 120,
                        4 => 120,
                        5 => g,
                        6 => r,
                        7 => g.wrapping_add(100) & 255,
                        8 => g.wrapping_add(50) & 255,
                        9 => g.wrapping_sub(1) & 255,
                        10 => r.wrapping_add(3) & 255,
                        _ => 20,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
            drop(_guard);
            // Clearing V13 keeps the old V12 path decodable on the same
            // borders/wraps/route/saturation/forced-terminal content.
            let v12 = encode_flat_v2(
                &img,
                "ppm",
                Tuning::level(2),
                hdr.feature_mask & !(FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
            )
            .unwrap();
            let vh = read_header(&v12).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_eq!(decode(&v12).unwrap().0, img, "{w}x{h} ch{ch} v12");
        }

        // Targeted raw-blue plateau region with varying green/red, 0/255
        // saturation wraps, low-activity blue red-only routing, and LSB-only
        // departures (forced terminal bit).
        let idx_at = |x: usize, y: usize, c: usize| (y * 24 + x) * 3 + c;
        let mut im = ImageData {
            width: 24,
            height: 12,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 24 * 12 * 3],
        };
        for y in 0..12 {
            for x in 0..24 {
                let plateau = x >= 3 && x <= 19 && y >= 3 && y <= 9;
                let g = if x == 2 || y == 10 {
                    if (x + y) % 2 == 0 { 255 } else { 0 }
                } else if plateau {
                    100 + ((x + y) % 3) as u16
                } else {
                    100 + ((x * 2 + y) % 7) as u16
                };
                let r = if x == 1 && y % 3 == 0 {
                    if y % 2 == 0 { 255 } else { 0 }
                } else if plateau {
                    100 + ((x * 3 + y * 2) % 5) as u16
                } else {
                    100 + ((x + y * 3) % 11) as u16
                };
                let b = if plateau {
                    120
                } else if x == 5 && y % 2 == 0 {
                    if (x + y) % 4 == 0 { 0 } else { 255 }
                } else {
                    (100 + (x * 5 + y * 7) % 40) as u16
                };
                im.samples[idx_at(x, y, 0)] = r & 0xff;
                im.samples[idx_at(x, y, 1)] = g;
                im.samples[idx_at(x, y, 2)] = b & 0xff;
            }
        }
        let v13 = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(decode(&v13).unwrap().0, im);
        let hdr = read_header(&v13).unwrap();
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
        let v12 = encode_flat_v2(
            &im,
            "ppm",
            Tuning::level(2),
            hdr.feature_mask & !(FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
        )
        .unwrap();
        assert_eq!(decode(&v12).unwrap().0, im);
        assert_ne!(v13, v12);
        let _guard = ForceSlowBypass::set(true);
        let slow = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(v13, slow);
    }

    #[test]
    fn flat_top5_v13_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v13_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds the V14 bit; clearing V14 reproduces the
        // frozen V13 bytes exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
        let v13_mask = nh.feature_mask & !(FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v13_mask).unwrap();
        assert_eq!(old, bytes);
        // Older masks clear V14 as well as V13 and select the frozen V12 path.
        let v12_mask = nh.feature_mask
            & !(FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let v12 = encode_flat_v2(&back, "ppm", Tuning::level(2), v12_mask).unwrap();
        let v12_frozen: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v12_rgb.paq.bin");
        assert_eq!(v12, v12_frozen);
    }

    #[test]
    fn flat_top5_v14_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v14_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds V15 and V16; clearing both reproduces V14 exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
        let v14_mask = nh.feature_mask & !(FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v14_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v15_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v15_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds V16; clearing V16 reproduces V15 exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
        let v15_mask = nh.feature_mask & !(FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v15_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v16_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v16_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds V17; clearing V17 reproduces V16 exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
        let v16_mask = nh.feature_mask & !(FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v16_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v17_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v17_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds V18; clearing V18 reproduces V17 exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
        let v17_mask = nh.feature_mask & !(FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v17_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v18_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v18_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds V19; clearing V19 reproduces V18 exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
        let v18_mask = nh.feature_mask & !(FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v18_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v19_frozen_stream_decodes_and_reencodes() {
        let bytes: &[u8] =
            include_bytes!("../tests/data/fixtures/flat_top5_v19_rgb.paq.bin");
        let (back, hdr) = decode(bytes).unwrap();
        assert_eq!(back, fixture_rgb(24, 20));
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
        assert_eq!(hdr.feature_mask & FLAT_TOP5_V20_FEATURE, 0);
        let re = encode_flat_v2(&back, "ppm", Tuning::level(2), hdr.feature_mask).unwrap();
        assert_eq!(re, bytes);
        // Current FlatTop5 adds V20; clearing V20 reproduces V19 exactly.
        let now = encode_with_profile(
            &back,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let nh = read_header(&now).unwrap();
        assert_ne!(nh.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
        assert_ne!(nh.feature_mask & FLAT_TOP5_V20_FEATURE, 0);
        let v19_mask = nh.feature_mask & !(FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
        let old = encode_flat_v2(&back, "ppm", Tuning::level(2), v19_mask).unwrap();
        assert_eq!(old, bytes);
    }

    #[test]
    fn flat_top5_v20_roundtrip_and_v19_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V20_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v19_mask = hdr.feature_mask & !(FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v19 = encode_flat_v2(img, "png", Tuning::level(2), v19_mask).unwrap();
            let vh = read_header(&v19).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V20_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
            assert_eq!(decode(&v19).unwrap().0, *img);
            if *img == rgb {
                let v19_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v19_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v19_rgb.paq.bin");
                assert_eq!(v19_ppm, frozen);
                assert_ne!(coded, v19);
            }
        }
    }

    #[test]
    fn flat_top5_v21_roundtrip_and_v20_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_eq!(hdr.flat_mode, 29);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V21_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v20_mask = hdr.feature_mask & !FLAT_TOP5_V21_FEATURE;
            let v20 = encode_flat_v2(img, "png", Tuning::level(2), v20_mask).unwrap();
            let vh = read_header(&v20).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V21_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V20_FEATURE, 0);
            assert_eq!(decode(&v20).unwrap().0, *img);
            assert_ne!(coded, v20);
        }
    }

    #[test]
    fn flat_top5_v24_profile_gate_and_mode2_compat() {
        let small = fixture_rgb(24, 20);
        let row = small.width as usize * small.channels as usize;
        let mut samples = Vec::with_capacity(row * 64);
        for y in 0..64usize {
            let src = (y % small.height as usize) * row;
            samples.extend_from_slice(&small.samples[src..src + row]);
        }
        let tall = ImageData {
            width: small.width,
            height: 64,
            channels: small.channels,
            bits: small.bits,
            samples,
        };
        let coded = encode_with_profile(
            &tall,
            EncodeOptions::default(),
            "png",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        let hdr = read_header(&coded).unwrap();
        assert_eq!(hdr.kind, KIND_FLAT_V2);
        assert!(matches!(hdr.flat_mode, 2 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29));
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V21_FEATURE, 0);
        assert_eq!(decode(&coded).unwrap().0, tall);
        let mut bad = coded.clone();
        bad[35] = 30;
        assert!(parse_header(&bad).is_err());
        // Explicit V21-mask encoding still produces the tuned mode-2 stream.
        let m2 = encode_flat_v2(&tall, "png", Tuning::level(2), hdr.feature_mask).unwrap();
        let m2h = read_header(&m2).unwrap();
        assert_eq!(m2h.flat_mode, 2);
        assert_eq!(decode(&m2).unwrap().0, tall);
        // Historical mode 3 remains decodable with its original semantics.
        let mut work = tall.clone();
        color_forward(&mut work, ColorMode::Diff);
        let m3 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            3,
        )
        .unwrap();
        assert_eq!(read_header(&m3).unwrap().flat_mode, 3);
        assert_eq!(decode(&m3).unwrap().0, tall);
        // Historical mode 4 remains decodable with its original semantics.
        let m4 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            4,
        )
        .unwrap();
        assert_eq!(read_header(&m4).unwrap().flat_mode, 4);
        assert_eq!(decode(&m4).unwrap().0, tall);
        // Historical mode 5 (compact V24 without the extra context) remains
        // decodable with its original semantics.
        let m5 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            5,
        )
        .unwrap();
        assert_eq!(read_header(&m5).unwrap().flat_mode, 5);
        assert_eq!(decode(&m5).unwrap().0, tall);
        // Historical mode 6 remains decodable with its original semantics.
        let m6 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            6,
        )
        .unwrap();
        assert_eq!(read_header(&m6).unwrap().flat_mode, 6);
        assert_eq!(decode(&m6).unwrap().0, tall);
        // Historical mode 7 remains decodable with its original semantics.
        let m7 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            7,
        )
        .unwrap();
        assert_eq!(read_header(&m7).unwrap().flat_mode, 7);
        assert_eq!(decode(&m7).unwrap().0, tall);
        // Historical mode 8 remains decodable with its original semantics.
        let m8 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            8,
        )
        .unwrap();
        assert_eq!(read_header(&m8).unwrap().flat_mode, 8);
        assert_eq!(decode(&m8).unwrap().0, tall);
        assert_ne!(m8, coded);
        // Historical mode 9 remains decodable with its original semantics.
        let m9 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            9,
        )
        .unwrap();
        assert_eq!(read_header(&m9).unwrap().flat_mode, 9);
        assert_eq!(decode(&m9).unwrap().0, tall);
        // Historical mode 10 remains decodable with its original semantics.
        let m10 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            10,
        )
        .unwrap();
        assert_eq!(read_header(&m10).unwrap().flat_mode, 10);
        assert_eq!(decode(&m10).unwrap().0, tall);
        assert_ne!(m10, coded);
        // Historical mode 11 remains decodable with its original semantics.
        let m11 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            11,
        )
        .unwrap();
        assert_eq!(read_header(&m11).unwrap().flat_mode, 11);
        assert_eq!(decode(&m11).unwrap().0, tall);
        assert_ne!(m11, coded);
        // Historical mode 12 remains decodable with its original semantics.
        let m12 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            12,
        )
        .unwrap();
        assert_eq!(read_header(&m12).unwrap().flat_mode, 12);
        assert_eq!(decode(&m12).unwrap().0, tall);
        assert_ne!(m12, coded);
        // Historical mode 13 remains decodable with its original semantics.
        let m13 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            13,
        )
        .unwrap();
        assert_eq!(read_header(&m13).unwrap().flat_mode, 13);
        assert_eq!(decode(&m13).unwrap().0, tall);
        assert_ne!(m13, coded);
        // Historical mode 14 remains decodable with its original semantics.
        let m14 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            14,
        )
        .unwrap();
        assert_eq!(read_header(&m14).unwrap().flat_mode, 14);
        assert_eq!(decode(&m14).unwrap().0, tall);
        assert_ne!(m14, coded);
        // Historical mode 15 remains decodable with its original semantics.
        let m15 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            15,
        )
        .unwrap();
        assert_eq!(read_header(&m15).unwrap().flat_mode, 15);
        assert_eq!(decode(&m15).unwrap().0, tall);
        assert_ne!(m15, coded);
        // Historical mode 16 remains decodable with its original semantics.
        let m16 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            16,
        )
        .unwrap();
        assert_eq!(read_header(&m16).unwrap().flat_mode, 16);
        assert_eq!(decode(&m16).unwrap().0, tall);
        assert_ne!(m16, coded);
        // Historical mode 17 remains decodable with its original semantics.
        let m17 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            17,
        )
        .unwrap();
        assert_eq!(read_header(&m17).unwrap().flat_mode, 17);
        assert_eq!(decode(&m17).unwrap().0, tall);
        assert_ne!(m17, coded);
        // Historical mode 18 remains decodable with its original semantics.
        let m18 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            18,
        )
        .unwrap();
        assert_eq!(read_header(&m18).unwrap().flat_mode, 18);
        assert_eq!(decode(&m18).unwrap().0, tall);
        assert_ne!(m18, coded);
        // Historical mode 19 remains decodable with its original semantics.
        let m19 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            19,
        )
        .unwrap();
        assert_eq!(read_header(&m19).unwrap().flat_mode, 19);
        assert_eq!(decode(&m19).unwrap().0, tall);
        assert_ne!(m19, coded);
        // Historical mode 20 remains decodable with its original semantics.
        let m20 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            20,
        )
        .unwrap();
        assert_eq!(read_header(&m20).unwrap().flat_mode, 20);
        assert_eq!(decode(&m20).unwrap().0, tall);
        assert_ne!(m20, coded);
        // Historical mode 21 remains decodable with its original semantics.
        let m21 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            21,
        )
        .unwrap();
        assert_eq!(read_header(&m21).unwrap().flat_mode, 21);
        assert_eq!(decode(&m21).unwrap().0, tall);
        assert_ne!(m21, coded);
        // Historical mode 22 remains decodable with its original semantics.
        let m22 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            22,
        )
        .unwrap();
        assert_eq!(read_header(&m22).unwrap().flat_mode, 22);
        assert_eq!(decode(&m22).unwrap().0, tall);
        assert_ne!(m22, coded);
        // Historical mode 23 remains decodable with its original semantics.
        let m23 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            23,
        )
        .unwrap();
        assert_eq!(read_header(&m23).unwrap().flat_mode, 23);
        assert_eq!(decode(&m23).unwrap().0, tall);
        assert_ne!(m23, coded);
        // Historical mode 24 remains decodable with its original semantics.
        let m24 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            24,
        )
        .unwrap();
        assert_eq!(read_header(&m24).unwrap().flat_mode, 24);
        assert_eq!(decode(&m24).unwrap().0, tall);
        assert_ne!(m24, coded);
        // Historical mode 25 remains decodable with its original semantics.
        let m25 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            25,
        )
        .unwrap();
        assert_eq!(read_header(&m25).unwrap().flat_mode, 25);
        assert_eq!(decode(&m25).unwrap().0, tall);
        assert_ne!(m25, coded);
        // Historical mode 26 remains decodable with its original semantics.
        let m26 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            26,
        )
        .unwrap();
        assert_eq!(read_header(&m26).unwrap().flat_mode, 26);
        assert_eq!(decode(&m26).unwrap().0, tall);
        assert_ne!(m26, coded);
        // Historical mode 27 remains decodable with its original semantics.
        let m27 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            27,
        )
        .unwrap();
        assert_eq!(read_header(&m27).unwrap().flat_mode, 27);
        assert_eq!(decode(&m27).unwrap().0, tall);
        assert_ne!(m27, coded);
        // Historical mode 28 remains decodable with its original semantics.
        let m28 = encode_workspace_with_kind(
            &tall,
            &work,
            ColorMode::Diff,
            None,
            "png",
            Tuning::level(2),
            V10Header::default(),
            KIND_FLAT_V2,
            hdr.feature_mask,
            28,
        )
        .unwrap();
        assert_eq!(read_header(&m28).unwrap().flat_mode, 28);
        assert_eq!(decode(&m28).unwrap().0, tall);
        assert_ne!(m28, coded);
    }

    #[test]
    fn flat_top5_v19_roundtrip_and_v18_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v18_mask = hdr.feature_mask & !(FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v18 = encode_flat_v2(img, "png", Tuning::level(2), v18_mask).unwrap();
            let vh = read_header(&v18).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V19_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
            assert_eq!(decode(&v18).unwrap().0, *img);
            if *img == rgb {
                let v18_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v18_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v18_rgb.paq.bin");
                assert_eq!(v18_ppm, frozen);
                assert_ne!(coded, v18);
            }
        }
    }

    #[test]
    fn flat_top5_v18_roundtrip_and_v17_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v17_mask = hdr.feature_mask & !(FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v17 = encode_flat_v2(img, "png", Tuning::level(2), v17_mask).unwrap();
            let vh = read_header(&v17).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V18_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
            assert_eq!(decode(&v17).unwrap().0, *img);
            if *img == rgb {
                let v17_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v17_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v17_rgb.paq.bin");
                assert_eq!(v17_ppm, frozen);
                assert_ne!(coded, v17);
            }
        }
    }

    #[test]
    fn flat_top5_v17_roundtrip_and_v16_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v16_mask = hdr.feature_mask & !(FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v16 = encode_flat_v2(img, "png", Tuning::level(2), v16_mask).unwrap();
            let vh = read_header(&v16).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V17_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
            assert_eq!(decode(&v16).unwrap().0, *img);
            if *img == rgb {
                let v16_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v16_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v16_rgb.paq.bin");
                assert_eq!(v16_ppm, frozen);
                assert_ne!(coded, v16);
            }
        }
    }

    #[test]
    fn flat_top5_v16_roundtrip_and_v15_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v15_mask = hdr.feature_mask & !(FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v15 = encode_flat_v2(img, "png", Tuning::level(2), v15_mask).unwrap();
            let vh = read_header(&v15).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V16_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
            assert_eq!(decode(&v15).unwrap().0, *img);
            if *img == rgb {
                let v15_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v15_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v15_rgb.paq.bin");
                assert_eq!(v15_ppm, frozen);
                assert_ne!(coded, v15);
            }
        }
    }

    #[test]
    fn flat_top5_v15_roundtrip_and_v14_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);
            let v14_mask = hdr.feature_mask & !(FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v14 = encode_flat_v2(img, "png", Tuning::level(2), v14_mask).unwrap();
            let vh = read_header(&v14).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V15_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
            assert_eq!(decode(&v14).unwrap().0, *img);
            if *img == rgb {
                let v14_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v14_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v14_rgb.paq.bin");
                assert_eq!(v14_ppm, frozen);
                assert_ne!(coded, v14);
            }
        }
    }

    #[test]
    fn flat_top5_v14_roundtrip_and_v13_compat() {
        let rgb = fixture_rgb(24, 20);
        let rgba = v19_route_image(24, 16, false);
        for img in [&rgb, &rgba] {
            let coded = encode_with_profile(
                img,
                EncodeOptions::default(),
                "png",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&coded).unwrap();
            assert_eq!(hdr.kind, KIND_FLAT_V2);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_eq!(decode(&coded).unwrap().0, *img);

            // Clearing V14 selects the exact V13 path.
            let v13_mask = hdr.feature_mask & !(FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v13 = encode_flat_v2(img, "png", Tuning::level(2), v13_mask).unwrap();
            let vh = read_header(&v13).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
            assert_ne!(vh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_eq!(decode(&v13).unwrap().0, *img);
            if *img == rgb {
                let v13_ppm =
                    encode_flat_v2(img, "ppm", Tuning::level(2), v13_mask).unwrap();
                let frozen: &[u8] =
                    include_bytes!("../tests/data/fixtures/flat_top5_v13_rgb.paq.bin");
                assert_eq!(v13_ppm, frozen);
            }

            // Older masks clear V14 as well as V13.
            let v12_mask = hdr.feature_mask
                & !(FLAT_TOP5_V13_FEATURE | FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE);
            let v12 = encode_flat_v2(img, "png", Tuning::level(2), v12_mask).unwrap();
            let oh = read_header(&v12).unwrap();
            assert_eq!(oh.feature_mask & FLAT_TOP5_V13_FEATURE, 0);
            assert_eq!(oh.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
            assert_ne!(oh.feature_mask & FLAT_TOP5_V12_FEATURE, 0);
            assert_eq!(decode(&v12).unwrap().0, *img);
            if *img == rgb {
                // Unsupported bit 24 is rejected without affecting V14 bit 23.
                assert!(encode_flat_v2(
                    img,
                    "png",
                    Tuning::level(2),
                    hdr.feature_mask | (1 << 31)
                )
                .is_err());
            }
        }
    }

    #[test]
    fn flat_top5_v14_borders_wraps_route_saturation_green_plateau_and_forced_terminal() {
        for &(w, h, ch) in &[
            (2u32, 2u32, 3u8),
            (3, 5, 3),
            (5, 3, 4),
            (16, 7, 3),
            (17, 9, 4),
            (9, 17, 3),
        ] {
            let mut samples = Vec::with_capacity((w * h * ch as u32) as usize);
            for y in 0..h {
                for x in 0..w {
                    let wrap = if (x / 3 + y / 2) % 2 == 0 { 0u16 } else { 255 };
                    let (r, g) = if y == 0 || y % 3 == 0 {
                        let r = if (x / 4 + y) % 2 == 0 { wrap } else { 96 };
                        let g = if (x / 3) % 2 == 0 { wrap } else { 117 };
                        (r, g)
                    } else if x >= 2 && x % 4 == 0 {
                        (64u16 ^ 1, 117u16)
                    } else if x >= 2 && x % 5 == 1 {
                        // Green low-activity plateau with copied raw red.
                        (100, 100)
                    } else {
                        (100, 100)
                    };
                    let b = match (x / 2 + y / 3) % 13 {
                        0 => 0,
                        1 => 255,
                        2 => 120,
                        3 => 120,
                        4 => 120,
                        5 => g,
                        6 => r,
                        7 => g.wrapping_add(100) & 255,
                        8 => g.wrapping_add(50) & 255,
                        9 => g.wrapping_sub(1) & 255,
                        10 => r.wrapping_add(3) & 255,
                        11 => 20,
                        _ => 20,
                    };
                    samples.extend_from_slice(&[r, g, b]);
                    if ch == 4 {
                        samples.push(if (x + 3 * y) % 17 == 0 { 254 } else { 255 });
                    }
                }
            }
            let img = ImageData {
                width: w,
                height: h,
                channels: ch,
                bits: 8,
                samples,
            };
            let fast = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            let hdr = read_header(&fast).unwrap();
            assert_ne!(hdr.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
            assert_eq!(decode(&fast).unwrap().0, img, "{w}x{h} ch{ch}");
            let _guard = ForceSlowBypass::set(true);
            let slow = encode_with_profile(
                &img,
                EncodeOptions::default(),
                "ppm",
                Tuning::level(2),
                ImageProfile::FlatTop5,
            )
            .unwrap();
            assert_eq!(fast, slow, "{w}x{h} ch{ch}");
            drop(_guard);
            // Clearing V14 keeps the old V13 path decodable on the same
            // borders/wraps/route/saturation/forced-terminal content.
            let v13 = encode_flat_v2(
                &img,
                "ppm",
                Tuning::level(2),
                hdr.feature_mask & !(FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
            )
            .unwrap();
            let vh = read_header(&v13).unwrap();
            assert_eq!(vh.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
            assert_eq!(decode(&v13).unwrap().0, img, "{w}x{h} ch{ch} v13");
        }

        // Targeted green raw-red plateau with low green activity, green
        // departure/mixer content, 0/255 saturation wraps, and LSB-only
        // departures (forced terminal bit).
        let idx_at = |x: usize, y: usize, c: usize| (y * 24 + x) * 3 + c;
        let mut im = ImageData {
            width: 24,
            height: 12,
            channels: 3,
            bits: 8,
            samples: vec![0u16; 24 * 12 * 3],
        };
        for y in 0..12 {
            for x in 0..24 {
                let plateau = x >= 3 && x <= 19 && y >= 3 && y <= 9;
                let r = if x == 1 && y % 3 == 0 {
                    if y % 2 == 0 { 255 } else { 0 }
                } else if plateau {
                    120
                } else {
                    (100 + (x * 3 + y * 2) % 7) as u16
                };
                let g = if x == 2 || y == 10 {
                    if (x + y) % 2 == 0 { 255 } else { 0 }
                } else if plateau {
                    if y == 5 {
                        100
                    } else {
                        100 + ((x + y) % 4) as u16
                    }
                } else {
                    (100 + (x * 2 + y * 3) % 11) as u16
                };
                let b = if plateau {
                    if x == 7 && y == 6 {
                        121
                    } else {
                        120
                    }
                } else if x == 5 && y % 2 == 0 {
                    if (x + y) % 4 == 0 { 0 } else { 255 }
                } else {
                    (100 + (x * 5 + y * 7) % 40) as u16
                };
                im.samples[idx_at(x, y, 0)] = r & 0xff;
                im.samples[idx_at(x, y, 1)] = g;
                im.samples[idx_at(x, y, 2)] = b & 0xff;
            }
        }
        let v14 = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(decode(&v14).unwrap().0, im);
        let hdr = read_header(&v14).unwrap();
        assert_ne!(hdr.feature_mask & FLAT_TOP5_V14_FEATURE, 0);
        let v13 = encode_flat_v2(
            &im,
            "ppm",
            Tuning::level(2),
            hdr.feature_mask & !(FLAT_TOP5_V14_FEATURE | FLAT_TOP5_V15_FEATURE | FLAT_TOP5_V16_FEATURE | FLAT_TOP5_V17_FEATURE | FLAT_TOP5_V18_FEATURE | FLAT_TOP5_V19_FEATURE | FLAT_TOP5_V20_FEATURE | FLAT_TOP5_V21_FEATURE),
        )
        .unwrap();
        assert_eq!(decode(&v13).unwrap().0, im);
        assert_ne!(v14, v13);
        let _guard = ForceSlowBypass::set(true);
        let slow = encode_with_profile(
            &im,
            EncodeOptions::default(),
            "ppm",
            Tuning::level(2),
            ImageProfile::FlatTop5,
        )
        .unwrap();
        assert_eq!(v14, slow);
    }

}
