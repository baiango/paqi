//! The 2D context mixing model.
//!
//! Per sample byte the model builds a set of context hashes from the 2D
//! neighbourhood of the pixel (left, up, diagonals, gradients), from the
//! already decoded channels at the same pixel, and from a byte level match
//! model. Each context feeds an adaptive probability counter; the stretched
//! probabilities are combined by a logistic mixer whose weights are selected
//! by channel, bit position, local activity and match state, then refined by
//! two SSE/APM stages.

use crate::counter::CounterTable;
use crate::image::ImageData;
use crate::indirect::IndirectModel;
use crate::match_model::MatchModel;
use crate::mixer::{Apm, Mixer};
use crate::tables::{grad, q8, squash, stretch};

pub const N_MODELS: usize = 20;
const N_INPUTS: usize = N_MODELS + 3; // + match model + indirect model + bias

/// Tunable constants (exposed so benchmark binaries can explore them).
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    pub limit: u32,
    pub lr_shift: u32,
    pub apm_rate: u32,
    /// Added to the log2 table size derived from the image size.
    pub table_delta: i32,
    pub use_match: bool,
    pub use_indirect: bool,
    /// Include the MED prediction in the mixer gate selection.
    pub mix_med: bool,
    /// Add a third SSE stage keyed by the quantised left/up pair.
    pub apm3: bool,
    /// Bitmask of enabled context models.
    pub model_mask: u32,
    /// Key the first SSE stage on the (left, up) quantised pair.
    pub apm_pair: bool,
    /// Average two mixers with different gate contexts.
    pub two_mix: bool,
}

pub const ALL_MODELS: u32 = (1u32 << N_MODELS) - 1;

impl Default for Tuning {
    fn default() -> Self {
        Self {
            limit: 15,
            lr_shift: 12,
            apm_rate: 7,
            table_delta: 0,
            use_match: true,
            use_indirect: true,
            mix_med: false,
            apm3: false,
            model_mask: ALL_MODELS,
            apm_pair: false,
            two_mix: true,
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
                ..base
            },
            2 => Self {
                model_mask: MEDIUM,
                table_delta: -1,
                ..base
            },
            _ => base,
        }
    }

    pub fn is_enabled(&self, i: usize) -> bool {
        self.model_mask & (1 << i) != 0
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
        if self.apm3 {
            flags |= 8;
        }
        if self.apm_pair {
            flags |= 16;
        }
        if self.two_mix {
            flags |= 32;
        }
        let mask = (self.model_mask & ALL_MODELS).max(1).to_le_bytes();
        [
            self.limit.clamp(4, 255) as u8,
            self.lr_shift.clamp(8, 24) as u8,
            self.apm_rate.clamp(2, 12) as u8,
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
        let apm_rate = b[2] as u32;
        let table_delta = b[3] as i8 as i32;
        let flags = b[4];
        let mask = u32::from_le_bytes([b[5], b[6], b[7], b[8]]);
        if !(4..=255).contains(&limit)
            || !(8..=24).contains(&lr_shift)
            || !(2..=12).contains(&apm_rate)
            || !(-8..=8).contains(&table_delta)
            || mask == 0
            || mask & !ALL_MODELS != 0
        {
            return Err("invalid model parameters in header".into());
        }
        Ok(Self {
            limit,
            lr_shift,
            apm_rate,
            table_delta,
            use_match: flags & 1 != 0,
            use_indirect: flags & 2 != 0,
            mix_med: flags & 4 != 0,
            apm3: flags & 8 != 0,
            model_mask: mask,
            apm_pair: flags & 16 != 0,
            two_mix: flags & 32 != 0,
        })
    }
}

/// Base table size (log2 slots) per model. Small, dense contexts get small
/// tables; high-order spatial contexts get more.
const TABLE_BITS: [u32; N_MODELS] = [
    10, // order 0
    13, // order 1 (left)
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

#[inline]
fn mix2(a: u32, b: u32) -> u32 {
    let mut h = a.wrapping_mul(0x9E37_79B1) ^ b.wrapping_mul(0x85EB_CA77);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2545_F491);
    h ^ (h >> 13)
}

struct Frame<'a> {
    img: &'a ImageData,
    w: isize,
    h: isize,
    ch: usize,
    shift: u32,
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

    /// Full precision sample value, 0 outside the image.
    #[inline]
    fn get_full(&self, x: isize, y: isize, c: usize) -> u32 {
        if x < 0 || y < 0 || x >= self.w || y >= self.h {
            return 0;
        }
        let i = ((y as usize * self.w as usize) + x as usize) * self.ch + c;
        self.img.samples[i] as u32
    }
}

#[inline]
fn med_predict(l: u32, u: u32, ul: u32) -> u32 {
    if ul >= l.max(u) {
        l.min(u)
    } else if ul <= l.min(u) {
        l.max(u)
    } else {
        (l + u).saturating_sub(ul)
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

pub struct Model {
    counters: Vec<CounterTable>,
    mixer: Mixer,
    mixer2: Mixer,
    apm1: Apm,
    apm2: Apm,
    apm3: Apm,
    matchm: MatchModel,
    indirect: IndirectModel,
    tuning: Tuning,
    salts: [u32; 256],
    idx: [usize; N_MODELS],
    inputs: [i32; N_INPUTS],
    hashes: [u32; N_MODELS],
    prefix: u32,
    bitpos: u32,
    sel_base: usize,
    ch: usize,
    act: usize,
    ql: u32,
    qu: u32,
    med_q: u32,
    pred_state: usize,
}

impl Model {
    pub fn new(total_bytes: usize) -> Self {
        Self::new_with(total_bytes, Tuning::default())
    }

    pub fn new_with(total_bytes: usize, tuning: Tuning) -> Self {
        let cap =
            (((usize::BITS - total_bytes.max(1).leading_zeros()) as i32) + 1 + tuning.table_delta)
                .clamp(10, 24) as u32;
        let counters = TABLE_BITS
            .iter()
            .map(|&b| CounterTable::with_limit(b.min(cap), tuning.limit))
            .collect();
        Self {
            counters,
            mixer: Mixer::with_lr(N_INPUTS, 4 * 4 * 4 * 16 * 8, tuning.lr_shift),
            mixer2: Mixer::with_lr(N_INPUTS, 4 * 16 * 8, tuning.lr_shift + 1),
            apm1: Apm::with_rate(16 * 16 * 8, tuning.apm_rate),
            apm2: Apm::with_rate(16 * 4 * 8, tuning.apm_rate),
            apm3: Apm::with_rate(16 * 16 * 8, tuning.apm_rate),
            matchm: MatchModel::new(total_bytes),
            indirect: IndirectModel::new(total_bytes),
            tuning,
            salts: build_prefix_salts(),
            idx: [0; N_MODELS],
            inputs: [0; N_INPUTS],
            hashes: [0; N_MODELS],
            prefix: 1,
            bitpos: 0,
            sel_base: 0,
            ch: 0,
            act: 0,
            ql: 0,
            qu: 0,
            med_q: 0,
            pred_state: 0,
        }
    }

    /// Prepare to code one byte of the sample at (x, y, channel `c`).
    /// `aux` is 0 for 8 bit images / the high byte of 16 bit images, and
    /// `2*high_byte + 1` for the low byte of a 16 bit sample.
    pub fn start_byte(&mut self, img: &ImageData, x: usize, y: usize, c: usize, aux: u32) {
        self.matchm.begin_byte();
        let f = Frame::new(img);
        let (xi, yi) = (x as isize, y as isize);

        let l = f.get(xi - 1, yi, c);
        let ll = f.get(xi - 2, yi, c);
        let lll = f.get(xi - 3, yi, c);
        let llll = f.get(xi - 4, yi, c);
        let u = f.get(xi, yi - 1, c);
        let uu = f.get(xi, yi - 2, c);
        let uuu = f.get(xi, yi - 3, c);
        let ul = f.get(xi - 1, yi - 1, c);
        let ur = f.get(xi + 1, yi - 1, c);
        let lul = f.get(xi - 2, yi - 1, c);
        let uul = f.get(xi - 1, yi - 2, c);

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
        let g1 = grad(l as i32 - ul as i32);
        let g2 = grad(u as i32 - ul as i32);

        self.hashes[0] = mix2(salt, 0x01);
        self.hashes[1] = mix2(mix2(salt, l), 0x02);
        self.hashes[2] = mix2(mix2(mix2(salt, ll), l), 0x03);
        self.hashes[3] = mix2(mix2(mix2(salt, lll), mix2(ll, l)), 0x04);
        self.hashes[4] = mix2(mix2(salt, l), mix2(u, 0x05));
        self.hashes[5] = mix2(mix2(salt, u), mix2(ul, 0x06));
        // Two previous channels at once (their current and left values).
        self.hashes[6] = if c > 1 {
            let p1 = f.get(xi, yi, c - 1);
            let p2 = f.get(xi, yi, c - 2);
            let l1 = f.get(xi - 1, yi, c - 1);
            let l2 = f.get(xi - 1, yi, c - 2);
            mix2(mix2(salt, mix2(q8(p1), q8(p2))), mix2(q8(l1), q8(l2)))
        } else if c == 1 {
            let pc = f.get(xi, yi, 0);
            let pl = f.get(xi - 1, yi, 0);
            mix2(mix2(salt, mix2(q8(pc), q8(pl))), mix2(q8(l), q8(u)))
        } else {
            mix2(mix2(salt, mix2(q8(l), q8(u))), mix2(q8(ul), q8(uu)))
        };
        self.hashes[7] = mix2(mix2(mix2(salt, med >> 3), g1), mix2(g2, 0x08));
        self.hashes[8] = mix2(mix2(mix2(ql, qu), mix2(qul, qur)), salt);
        self.hashes[9] = mix2(mix2(mix2(ql, qll), mix2(qu, quu)), salt);
        self.hashes[10] = mix2(mix2(mix2(salt, u), mix2(uu, uuu)), 0x0b);
        self.hashes[11] = mix2(mix2(mix2(salt, g1), mix2(g2, ql)), qu);
        self.hashes[12] = if c > 0 {
            let pc = f.get(xi, yi, c - 1);
            let pl = f.get(xi - 1, yi, c - 1);
            mix2(mix2(salt, pc), mix2(pl, 0x0d))
        } else {
            mix2(mix2(salt, l), mix2(ll, u))
        };
        self.hashes[13] = if c >= 2 {
            let r0 = f.get(xi, yi, 0);
            let g = f.get(xi, yi, 1);
            mix2(mix2(mix2(salt, r0), mix2(g, l)), 0x0e)
        } else if c == 1 {
            let pc = f.get(xi, yi, 0);
            mix2(mix2(salt, pc), mix2(l, u))
        } else {
            mix2(mix2(mix2(salt, l), mix2(u, uul)), 0x0f)
        };
        self.hashes[14] = mix2(mix2(mix2(l >> 2, u >> 2), mix2(ul >> 2, uu >> 2)), salt);
        // Context from the MED prediction errors of the left and upper pixels.
        let med_l = med_predict(ll, ul, lul);
        let med_u = med_predict(ul, uu, uul);
        let e1 = grad(l as i32 - med_l as i32);
        let e2 = grad(u as i32 - med_u as i32);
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
        self.hashes[18] = if c > 0 {
            let pc0 = f.get(xi, yi, c - 1);
            let pcl = f.get(xi - 2, yi, c - 1);
            let pcu = f.get(xi, yi - 2, c - 1);
            mix2(mix2(salt, cphase), mix2(q8(pc0), mix2(q8(pcl), q8(pcu))))
        } else {
            mix2(mix2(salt, phase), q8(u))
        };

        // The co-sited 2x2 luma block: in 4:2:0 this is the block the chroma
        // sample was derived from, and (x&1, y&1) is the position inside it.
        self.hashes[19] = if c > 0 {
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
        self.indirect.begin_byte(ind_hash);

        let activity = (l as i32 - u as i32).unsigned_abs() + (u as i32 - ul as i32).unsigned_abs();
        let act = match activity {
            0..=3 => 0,
            4..=11 => 1,
            12..=31 => 2,
            _ => 3,
        };
        self.ch = c.min(3);
        self.act = act;
        self.ql = ql;
        self.qu = qu;
        self.med_q = med >> 4;
        self.pred_state = self.matchm.len_bucket().max(self.indirect.len_bucket());
        self.sel_base = (self.ch * 4 + act) * 4 + self.pred_state;
        self.prefix = 1;
        self.bitpos = 0;
    }

    /// Probability (12 bit) that the next bit is 1.
    #[inline]
    pub fn predict(&mut self) -> i32 {
        let ps = self.salts[(self.prefix & 0xff) as usize];
        for i in 0..N_MODELS {
            if !self.tuning.is_enabled(i) {
                self.idx[i] = 0;
                self.inputs[i] = 0;
                continue;
            }
            let idx = (self.hashes[i] ^ ps) as usize & self.counters[i].mask();
            self.idx[i] = idx;
            self.inputs[i] = stretch(self.counters[i].p(idx));
        }
        self.inputs[N_MODELS] = if self.tuning.use_match {
            self.matchm
                .predict_bit(self.bitpos, self.prefix)
                .map(stretch)
                .unwrap_or(0)
        } else {
            self.matchm.predict_bit(self.bitpos, self.prefix);
            0
        };
        self.inputs[N_MODELS + 1] = if self.tuning.use_indirect {
            self.indirect
                .predict_bit(self.bitpos, self.prefix)
                .map(stretch)
                .unwrap_or(0)
        } else {
            self.indirect.predict_bit(self.bitpos, self.prefix);
            0
        };
        self.inputs[N_MODELS + 2] = 256; // bias

        self.mixer.sel = if self.tuning.mix_med {
            (self.sel_base * 16 + self.med_q as usize) * 8 + self.bitpos as usize
        } else {
            self.sel_base * 8 + self.bitpos as usize
        };
        self.mixer.sel = self.mixer.sel.min(self.mixer.n_sets - 1);
        self.mixer.set_inputs(&self.inputs);
        let pr = self.mixer.predict();
        let pr = if self.tuning.two_mix {
            self.mixer2.sel = (self.ch * 16 + self.med_q as usize) * 8 + self.bitpos as usize;
            self.mixer2.set_inputs(&self.inputs);
            let p2 = self.mixer2.predict();
            // Average in the logistic domain.
            squash((stretch(pr) + stretch(p2)) >> 1)
        } else {
            pr
        };

        let cx1 = if self.tuning.apm_pair {
            ((self.ql * 16 + self.qu) as usize) * 8 + self.bitpos as usize
        } else {
            (self.ch * 8 + self.bitpos as usize) * 16 + self.ql as usize
        };
        let a1 = self.apm1.pp(pr, cx1);
        let cx2 = (self.med_q as usize * 4 + self.pred_state) * 8 + self.bitpos as usize;
        let a2 = self.apm2.pp(a1, cx2);
        if self.tuning.apm3 {
            let cx3 = ((self.ql * 16 + self.qu) as usize * 8) + self.bitpos as usize;
            let a3 = self.apm3.pp(a2, cx3);
            ((a2 + 3 * a3) >> 2).clamp(1, 4095)
        } else {
            ((pr + 3 * a2) >> 2).clamp(1, 4095)
        }
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        for i in 0..N_MODELS {
            if self.tuning.is_enabled(i) {
                self.counters[i].update(self.idx[i], bit);
            }
        }
        self.matchm.update_bit(bit);
        self.indirect.update_bit(bit);
        self.mixer.update(bit);
        if self.tuning.two_mix {
            self.mixer2.update(bit);
        }
        self.apm1.update(bit);
        self.apm2.update(bit);
        if self.tuning.apm3 {
            self.apm3.update(bit);
        }
        self.prefix = (self.prefix << 1) | bit;
        self.bitpos += 1;
    }

    #[inline]
    pub fn end_byte(&mut self, byte: u8) {
        self.matchm.end_byte(byte);
        self.indirect.end_byte(byte);
    }
}
