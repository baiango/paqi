//! PAQI binary context-mixing entropy backend for AVM syntax decisions.
//!
//! AVM's range coder codes binary flags, CDF symbols, and bypass literals.
//! This module keeps the same syntax decision stream but codes it with PAQI's
//! carryless binary arithmetic coder and a context mixer. AVM's CDF supplies
//! the base probability; new PAQI contexts model call-site/bit-history,
//! CDF-shape/bit-history, calibration buckets, and per-CDF node history.

use std::slice;

use crate::counter::CounterTable;
use crate::tables::{squash, stretch};

const CTX_BITS: u32 = 18;
const CTX_LIMIT: u32 = 63;
const BASE_COUNTERS: usize = 7;
const LAST_SYM_COUNTER: usize = BASE_COUNTERS;
const RUN_COUNTER: usize = BASE_COUNTERS + 1;
const NODE_MOTIF_COUNTER: usize = BASE_COUNTERS + 2;
const PROB_TRANS_COUNTER: usize = BASE_COUNTERS + 3;
const R01_COUNTER: usize = BASE_COUNTERS + 4;
const R02_COUNTER: usize = BASE_COUNTERS + 5;
const R03_COUNTER: usize = BASE_COUNTERS + 6;
const R04_COUNTER: usize = BASE_COUNTERS + 7;
const R05_COUNTER: usize = BASE_COUNTERS + 8;
const R06_COUNTER: usize = BASE_COUNTERS + 9;
const R07_COUNTER: usize = BASE_COUNTERS + 10;
const R08_COUNTER: usize = BASE_COUNTERS + 11;
const R09_COUNTER: usize = BASE_COUNTERS + 12;
const R10_COUNTER: usize = BASE_COUNTERS + 13;
const SCAN_SIGN_COUNTER: usize = BASE_COUNTERS + 14;
const POS_SUFFIX_COUNTER: usize = BASE_COUNTERS + 15;
const POS_EXTENT_COUNTER: usize = BASE_COUNTERS + 16;
const GAP_SEQ_COUNTER: usize = BASE_COUNTERS + 17;
const CALL_SEQ_COUNTER: usize = BASE_COUNTERS + 18;
const ALPHABET_SEQ_COUNTER: usize = BASE_COUNTERS + 19;
const R4_R07_COUNTER: usize = BASE_COUNTERS + 20;
const R4_R10_COUNTER: usize = BASE_COUNTERS + 21;
const R11_COUNTER: usize = BASE_COUNTERS + 22;
const R13_COUNTER: usize = BASE_COUNTERS + 23;
const R14_COUNTER: usize = BASE_COUNTERS + 24;
const N_COUNTERS: usize = BASE_COUNTERS + 25;
const LAST_SYM_INPUT: usize = BASE_COUNTERS + 1;
const SUFFIX_INPUT: usize = BASE_COUNTERS + 2;
const SYM_INPUT: usize = BASE_COUNTERS + 3;
const RUN_INPUT: usize = BASE_COUNTERS + 4;
const NODE_MOTIF_INPUT: usize = BASE_COUNTERS + 5;
const PROB_TRANS_INPUT: usize = BASE_COUNTERS + 6;
const R01_INPUT: usize = BASE_COUNTERS + 7;
const R02_INPUT: usize = BASE_COUNTERS + 8;
const R03_INPUT: usize = BASE_COUNTERS + 9;
const R04_INPUT: usize = BASE_COUNTERS + 10;
const R05_INPUT: usize = BASE_COUNTERS + 11;
const R06_INPUT: usize = BASE_COUNTERS + 12;
const R07_INPUT: usize = BASE_COUNTERS + 13;
const R08_INPUT: usize = BASE_COUNTERS + 14;
const R09_INPUT: usize = BASE_COUNTERS + 15;
const R10_INPUT: usize = BASE_COUNTERS + 16;
const SCAN_SIGN_INPUT: usize = BASE_COUNTERS + 17;
const POS_SUFFIX_INPUT: usize = BASE_COUNTERS + 18;
const POS_EXTENT_INPUT: usize = BASE_COUNTERS + 19;
const GAP_SEQ_INPUT: usize = BASE_COUNTERS + 20;
const CALL_SEQ_INPUT: usize = BASE_COUNTERS + 21;
const ALPHABET_SEQ_INPUT: usize = BASE_COUNTERS + 22;
const R4_R07_INPUT: usize = BASE_COUNTERS + 23;
const R4_R10_INPUT: usize = BASE_COUNTERS + 24;
const R11_INPUT: usize = BASE_COUNTERS + 25;
const R13_INPUT: usize = BASE_COUNTERS + 26;
const R14_INPUT: usize = BASE_COUNTERS + 27;
const SCAN_EDGE_INPUT: usize = 35;
const SCAN_MASS_INPUT: usize = 36;
const SCAN_TC_INPUT: usize = 37;
const NODE_TC_INPUT: usize = 38;
const R13_BASE_INPUT: usize = 39;
const R13_N_INPUTS: usize = 20;
const R13_N_TABLES: usize = 10;
const R13_CT_BITS: u32 = 14;
const R13_CT_LIMIT: u32 = 31;
const N_INPUTS: usize = R13_BASE_INPUT + R13_N_INPUTS;
const NEW_COUNTERS: usize = 3;
const CDF_SHAPE_INPUT: usize = 5;
const ESTABLISHED_COLUMN_LAST: usize = PROB_TRANS_INPUT;
const EXTRA_COUNTERS: [usize; 11] = [
    R01_COUNTER, R02_COUNTER, R03_COUNTER, R04_COUNTER, R05_COUNTER,
    R06_COUNTER, R07_COUNTER, R08_COUNTER, R09_COUNTER, R10_COUNTER,
    SCAN_SIGN_COUNTER,
];
const EXTRA2_COUNTERS: [usize; 10] = [
    POS_SUFFIX_COUNTER,
    POS_EXTENT_COUNTER,
    GAP_SEQ_COUNTER,
    CALL_SEQ_COUNTER,
    ALPHABET_SEQ_COUNTER,
    R4_R07_COUNTER,
    R4_R10_COUNTER,
    R11_COUNTER,
    R13_COUNTER,
    R14_COUNTER,
];
const HASH_SETS: usize = 256;
const ACTIVE_ROOT_ROWS: usize = 32 * 4;
const SIGN_LITERAL_SEL: usize = 391;
const BOOL_CONT_SEL: usize = 411;
const BOOL_FIRST_SEL: usize = 412;
const N_SETS: usize = 573;
const FLAGGED_ROOT_ZERO_SEL: usize = 261;
const FLAGGED_ROOT_ACTIVE_SEL: usize = 263;
const LR_SHIFT: u32 = 12;
const LR_SHIFT_BOOL: u32 = 11;
const LR_SHIFT_LITERAL_WIDE: u32 = 8;
const LR_SHIFT_LITERAL: u32 = 9;
const LR_SHIFT_UNARY: u32 = 9;
const COUNTER_LOGIT_CAP: i32 = 768;
const SYM_ENTRIES: usize = 1024;
const SYM_HALVE: u16 = 128;
const SUFFIX_ENTRIES: usize = 16_384;
const SUFFIX_RING_BITS: usize = 65_536;
const SUFFIX_MAX_DIST: u64 = 65_536 - 64;

const fn scan_coords() -> [(u8, u8); 1024] {
    let mut table = [(0u8, 0u8); 1024];
    let mut idx = 0usize;
    let mut d = 0u32;
    while d <= 62 {
        let start = d.saturating_sub(31);
        let end = if d < 31 { d } else { 31 };
        let mut x = start;
        while x <= end {
            table[idx] = (x as u8, (d - x) as u8);
            idx += 1;
            x += 1;
        }
        d += 1;
    }
    table
}
const XY: [(u8, u8); 1024] = scan_coords();

#[inline]
fn scan_plane_at(plane: &[u8; 1024], x: u32, y: u32) -> u32 {
    if x < 32 && y < 32 {
        u32::from(plane[(32 * x + y) as usize])
    } else {
        0
    }
}

#[inline]
fn scan_plane_off(plane: &[u8; 1024], x: i32, y: i32) -> u32 {
    if x >= 0 && x < 32 && y >= 0 && y < 32 {
        u32::from(plane[(32 * x + y) as usize])
    } else {
        0
    }
}

#[inline]
fn scan_diag_level(plane: &[u8; 1024], x: u32, y: u32) -> u32 {
    if y == 0 {
        0
    } else {
        scan_plane_at(plane, x + 1, y - 1)
    }
}

#[inline]
fn scan_mass(plane: &[u8; 1024], x: u32, y: u32) -> u32 {
    scan_plane_at(plane, x + 1, y)
        + scan_plane_at(plane, x, y + 1)
        + scan_plane_at(plane, x + 1, y + 1)
        + scan_plane_at(plane, x + 2, y)
        + scan_plane_at(plane, x, y + 2)
}

#[inline]
fn scan_r(scan_end: u32, scan_i: u32) -> u32 {
    scan_end.saturating_sub(scan_i).min(1023)
}

#[inline]
fn active_root_sel(m: u32, side: u32, mass: u32, at_nonzero: bool, z: u8) -> usize {
    let group = 2 * m.min(7) + side + 16 * u32::from(mass != 0);
    FLAGGED_ROOT_ACTIVE_SEL
        + 4 * group as usize
        + 2 * usize::from(at_nonzero)
        + usize::from(z > 7)
}

#[inline]
fn active_root_transition_adjustment(flagged: bool, inputs: &[i32; N_INPUTS]) -> i64 {
    if flagged {
        -16384_i64 * inputs[R09_INPUT] as i64
    } else {
        0
    }
}

#[inline]
fn wide_compact_seed(kind: u32, nsym: u32, compact_input: i32) -> i64 {
    if kind == 2 && nsym > 1 {
        32768_i64 * compact_input as i64
    } else {
        0
    }
}

#[inline]
fn bool_compact_seed(kind: u32, input: i32) -> i64 {
    if kind == 0 {
        16384_i64 * input as i64
    } else {
        0
    }
}

#[inline]
fn bool_stage_seed(kind: u32, input: i32) -> i64 {
    if kind == 0 {
        16384_i64 * input as i64
    } else {
        0
    }
}

#[inline]
fn bool_short_suffix_seed(kind: u32, input: i32) -> i64 {
    if kind == 0 {
        16384_i64 * input as i64
    } else {
        0
    }
}

#[inline]
fn unary_stop_seed(kind: u32) -> i64 {
    if kind == 3 {
        128_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn binary_cdf_share(kind: u32, nsym: u32, share: i32) -> i32 {
    if kind == 4 && nsym == 2 {
        (65536 + share) / 2
    } else {
        share
    }
}

#[inline]
fn bool_typed_k4_key(bool_run: u32, typed_calls: u32) -> u32 {
    mix_hash(bool_run, typed_calls)
}

#[inline]
fn unary_bracket_key(node: u32, last_sign_tok: u32, next_entry: u16) -> u32 {
    let next_tok = u32::from(next_entry & 7);
    mix_hash(node, (last_sign_tok << 3) | next_tok)
}

#[inline]
fn sign_literal_gate(
    kind: u32,
    nsym: u32,
    prev_kind: u32,
    scan_cursor: usize,
    scan_len: usize,
) -> bool {
    kind == 2 && nsym == 1 && prev_kind != 3 && scan_cursor < scan_len
}

#[inline]
fn sign_literal_sel(loc: u32, one_run: u8) -> usize {
    let (sx, sy) = XY[(loc as usize).min(1023)];
    let par = 2 * u32::from(sx & 1) + u32::from(sy & 1);
    SIGN_LITERAL_SEL + 5 * par as usize + one_run as usize
}

#[inline]
fn six_way_posterior_cancel(kind: u32, nsym: u32, sym_input: i32) -> i64 {
    if kind == 4 && nsym == 6 {
        -16384_i64 * (sym_input as i64)
    } else {
        0
    }
}

#[inline]
fn non_four_call_seed(kind: u32, nsym: u32, call_seq_input: i32) -> i64 {
    if kind == 4 && nsym != 4 {
        16384_i64 * (call_seq_input as i64)
    } else {
        0
    }
}

#[inline]
fn wide_cdf_departure_gain(kind: u32, nsym: u32, dot: i64, x0: i32) -> i64 {
    if kind == 4 && nsym >= 7 {
        8192_i64 * ((dot >> 16) - i64::from(x0))
    } else {
        0
    }
}

#[inline]
fn inactive_four_way_base_slope(
    kind: u32,
    nsym: u32,
    scan_active: bool,
    x0: i32,
) -> i64 {
    if kind == 4 && nsym == 4 && !scan_active {
        16384_i64 * (x0 as i64)
    } else {
        0
    }
}

#[inline]
fn six_way_learning_step(d: i64, kind: u32, nsym: u32) -> i64 {
    if kind == 4 && nsym == 6 {
        rounddiv(d, 2)
    } else {
        d
    }
}

const OCCUPANCY_PRIOR: i64 = 256_i64 * 65536;

#[inline]
fn r21_adjustment(flag: bool, at_zero: bool, scan_end: u32, x: u32, z: u8) -> i64 {
    if flag && at_zero && scan_end >= 128 && x == 0 && z > 7 {
        OCCUPANCY_PRIOR
    } else {
        0
    }
}

#[inline]
fn r22_share_floor(flag: bool, z: u8, share: i32) -> i32 {
    if flag && z > 7 {
        share.max(57344)
    } else {
        share
    }
}

#[inline]
fn r23_shrink_adjustment(active: bool, dot: i64, x0: i32) -> i64 {
    if active {
        let delta = (dot >> 16) - i64::from(x0);
        -8192_i64 * delta
    } else {
        0
    }
}

#[inline]
fn r24_adjustment(flag: bool, at_zero: bool, scan_end: u32, m: u32) -> i64 {
    if flag && at_zero && scan_end >= 128 && m >= 6 {
        -OCCUPANCY_PRIOR
    } else {
        0
    }
}

#[inline]
fn r25_adjustment(
    flag: bool,
    at_zero: bool,
    scan_end: u32,
    m: u32,
    mass: u32,
) -> i64 {
    if flag && at_zero && scan_end >= 128 && m > 0 && mass == 0 {
        -OCCUPANCY_PRIOR
    } else {
        0
    }
}

#[inline]
fn r06_adjustment(root: bool, tc: u32, scan_end: u32, pb: u32) -> i64 {
    if root && tc == 0 && scan_end >= 128 && pb >= 8 {
        -160_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r07_adjustment(root: bool, tc: u32, pb: u32) -> i64 {
    if root && tc == 1 && pb < 14 {
        160_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r08_adjustment(root: bool, pb: u32) -> i64 {
    if root && pb < 8 {
        128_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r09_adjustment(root: bool, tc: u32, m: u32) -> i64 {
    if root && tc == 4 && m == 0 {
        64_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r10_adjustment(root: bool, z: u32) -> i64 {
    if root && z >= 128 {
        256_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r16_adjustment(kind: u32, nsym: u32, prev_pb: u32) -> i64 {
    if kind == 2 && nsym == 2 && prev_pb >= 22 {
        384_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r17_adjustment(kind: u32, nsym: u32, node: u32, pb: u32, prev_pb: u32) -> i64 {
    if kind == 4 && nsym == 8 && node == 0x408 && pb < 10 && prev_pb >= 14 {
        384_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r18_adjustment(kind: u32, pb: u32, six: u32) -> i64 {
    if kind == 0 && pb >= 26 && six != 0 {
        -384_i64 * 65536
    } else {
        0
    }
}

#[inline]
fn r19_adjustment(kind: u32, suffix_input: i32) -> i64 {
    if kind == 0 {
        8192_i64 * i64::from(suffix_input)
    } else {
        0
    }
}

#[inline]
fn r20_adjustment(kind: u32, nsym: u32, node_motif_input: i32) -> i64 {
    if kind == 4 && nsym >= 7 {
        8192_i64 * i64::from(node_motif_input)
    } else {
        0
    }
}

#[inline]
fn mix_hash(a: u32, b: u32) -> u32 {
    let mut x = a
        .wrapping_mul(0x9E37_79B1)
        ^ b.wrapping_mul(0x85EB_CA77)
        ^ 0x5EED_1234;
    x ^= x >> 15;
    x = x.wrapping_mul(0x2545_F491);
    x ^ (x >> 13)
}

#[inline]
fn rounddiv(a: i64, b: i64) -> i64 {
    debug_assert!(b > 0);
    let a = a as i128;
    let b = b as i128;
    let r = if a >= 0 {
        (a + b / 2) / b
    } else {
        -(((-a) + b / 2) / b)
    };
    r as i64
}

#[inline]
fn hedge_prob(a: i32, m: i32, b: i32) -> i32 {
    rounddiv(
        a as i64 * m as i64 + (65536 - a) as i64 * b as i64,
        65536,
    )
    .clamp(1, 4095) as i32
}

#[inline]
fn hedge_posterior(a: i32, bit: u32, m: i32, b: i32) -> i64 {
    let a = a as i64;
    let lm = if bit != 0 { m as i64 } else { 4096 - m as i64 };
    let lb = if bit != 0 { b as i64 } else { 4096 - b as i64 };
    rounddiv(65536 * a * lm, a * lm + (65536 - a) * lb)
}

#[inline]
fn hedge_update(a: i32, bit: u32, m: i32, b: i32) -> i32 {
    let post = hedge_posterior(a, bit, m, b);
    let next = post + rounddiv(57344 - post, 256);
    next.clamp(1024, 64512) as i32
}

#[inline]
fn hedge_update_literal(a: i32, bit: u32, m: i32, b: i32) -> i32 {
    let post = hedge_posterior(a, bit, m, b);
    let next = post + rounddiv(57344 - post, 4096);
    next.clamp(64, 65472) as i32
}

#[inline]
fn hedge_update_cdf_narrow(a: i32, bit: u32, m: i32, b: i32) -> i32 {
    let post = hedge_posterior(a, bit, m, b);
    let next = post + rounddiv(32768 - post, 64);
    next.clamp(1024, 64512) as i32
}

#[inline]
fn slow_established_step(d: i64, kind: u32, nsym: u32, col: usize) -> i64 {
    if kind == 4 && nsym == 4 && col <= ESTABLISHED_COLUMN_LAST {
        rounddiv(d, 2)
    } else {
        d
    }
}

#[inline]
fn wide_literal_prefix_seed(kind: u32, nsym: u32, prefix_input: i32) -> i64 {
    if kind == 2 && nsym > 1 {
        8192_i64 * prefix_input as i64
    } else {
        0
    }
}

#[inline]
fn k1_key(site: u32, hist: u32) -> u32 {
    mix_hash(site, hist & 3)
}

#[inline]
fn k4_key(kind: u32, nsym: u32, node: u32, prev_pb: u32, pb: u32, _tag: u32) -> u32 {
    if kind == 4 {
        mix_hash(mix_hash(nsym, node), (prev_pb << 5) | pb)
    } else {
        mix_hash(mix_hash(kind, nsym), node)
    }
}

#[inline]
fn bool_k4_key(pb: u32, kind_hist: u8) -> u32 {
    mix_hash(pb, u32::from(kind_hist) & 15)
}

#[inline]
fn bool_k5_key(pb: u32, ev: u32) -> u32 {
    mix_hash(pb, ev & 0xffff)
}

#[inline]
fn width_one_literal_k5_key(site: u32, hist: u32) -> u32 {
    mix_hash(site, hist & 0xffff)
}

#[inline]
fn width_one_literal_k4_key(origin: u32, ev: u32) -> u32 {
    mix_hash(origin, ev & 0xffff)
}

#[inline]
fn bool_compact_key(compact: u32) -> u32 {
    mix_hash(0, compact & 0xffff)
}

#[inline]
fn bool_stage_key(bool_run: u32, last_n: u32) -> u32 {
    mix_hash(bool_run, last_n)
}

#[inline]
fn wide_compact_key(nsym: u32, node: u32, compact: u32) -> u32 {
    mix_hash(mix_hash(nsym, node), compact)
}

#[inline]
fn wide_literal_k4_key(nsyms: u32, node: u32, hist: u32) -> u32 {
    mix_hash(mix_hash(2, nsyms), node * 256 + (hist & 3))
}

#[inline]
fn wide_literal_k5_key(nsyms: u32, node: u32, hist: u32) -> u32 {
    mix_hash(mix_hash(nsyms, node), hist & 255)
}

#[inline]
fn unary_k4_key(node: u32, ev: u32) -> u32 {
    mix_hash(node, ev & 0xffff)
}

#[inline]
fn sign_scan_key(hist: u16) -> u32 {
    mix_hash(u32::from(hist), 0)
}

#[inline]
fn k6_key(site: u32, hist: u32) -> u32 {
    mix_hash(site, hist & 0xfff)
}

#[inline]
fn k9_key(nsym: u32, node: u32, hist: u32) -> u32 {
    mix_hash(mix_hash(nsym, node), hist & 0xffff)
}

#[inline]
fn k10_key(pb: u32, prev_pb: u32, hist: u32) -> u32 {
    mix_hash((pb << 5) | prev_pb, hist & 15)
}

#[inline]
fn p_bucket(p12: i32) -> u32 {
    ((stretch(p12) + 2048) >> 7) as u32
}

#[inline]
fn cdf_tag(icdf: &[u16], nsyms: usize) -> u32 {
    let mut h = mix_hash(nsyms as u32, 0xC0DE_1234);
    for i in 0..nsyms.min(4) {
        h = mix_hash(h, icdf[i] as u32);
    }
    h
}

struct BitEncoder {
    x1: u32,
    x2: u32,
    out: Vec<u8>,
}

impl BitEncoder {
    fn new() -> Self {
        Self { x1: 0, x2: 0xffff_ffff, out: Vec::new() }
    }
    #[inline]
    fn encode(&mut self, bit: u32, p: u32) {
        let p = p.clamp(1, 4095);
        let range = (self.x2 - self.x1) as u64;
        let xmid = self.x1 + ((range * p as u64) >> 12) as u32;
        if bit != 0 {
            self.x2 = xmid;
        } else {
            self.x1 = xmid + 1;
        }
        while (self.x1 ^ self.x2) < (1 << 24) {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        let q = (u64::from(self.x1) + 0x00ff_ffff) >> 24;
        assert!(q <= 255);
        assert!((q << 24) <= u64::from(self.x2));
        self.out.push(q as u8);
        self.out
    }
}

struct BitDecoder {
    data: Vec<u8>,
    pos: usize,
    x1: u32,
    x2: u32,
    x: u32,
}

impl BitDecoder {
    fn new(data: &[u8]) -> Self {
        let data = data.to_vec();
        let mut d = Self { data, pos: 0, x1: 0, x2: 0xffff_ffff, x: 0 };
        for _ in 0..4 {
            let b = d.next_byte();
            d.x = (d.x << 8) | b as u32;
        }
        d
    }
    #[inline]
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() {
            let b = self.data[self.pos];
            self.pos += 1;
            b
        } else {
            self.pos += 1;
            0
        }
    }
    #[inline]
    fn decode(&mut self, p: u32) -> u32 {
        let p = p.clamp(1, 4095);
        let range = (self.x2 - self.x1) as u64;
        let xmid = self.x1 + ((range * p as u64) >> 12) as u32;
        let bit;
        if self.x <= xmid {
            bit = 1;
            self.x2 = xmid;
        } else {
            bit = 0;
            self.x1 = xmid + 1;
        }
        while (self.x1 ^ self.x2) < (1 << 24) {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
            let b = self.next_byte();
            self.x = (self.x << 8) | b as u32;
        }
        bit
    }
}

#[derive(Clone, Copy)]
struct SymbolEntry {
    valid: bool,
    key: u32,
    counts: [u16; 16],
    total: u16,
}

impl SymbolEntry {
    const EMPTY: Self = Self { valid: false, key: 0, counts: [0; 16], total: 0 };
}

#[derive(Clone, Copy)]
struct SuffixEntry {
    valid: bool,
    sig: u64,
    pos: u64,
}

#[inline]
fn sym_node_residual(
    counts: &[u16; 16],
    lo: usize,
    hi: usize,
    mid: usize,
    pbase12: i32,
) -> i32 {
    let mut a = 0u32;
    let mut n = 0u32;
    for s in lo..hi {
        let c = counts[s] as u32;
        n += c;
        if s >= mid {
            a += c;
        }
    }
    let q = rounddiv(4096 * a as i64 + pbase12 as i64, n as i64 + 1);
    (stretch(q as i32) - stretch(pbase12)).clamp(-768, 768)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Prediction {
    pr: i32,
    final_p: i32,
    share: i32,
    base_p: i32,
    sel: usize,
    kind: u32,
    nsym: u32,
    node: u32,
    pb: u32,
    idxs: [usize; N_COUNTERS],
    inputs: [i32; N_INPUTS],
    suffix_idx: usize,
    extra: [Option<usize>; 11],
    extra2: [Option<usize>; 10],
    scan_idxs: [u32; NEW_COUNTERS],
    node_tc_idx: u32,
    scan_sign_loc: Option<usize>,
    #[allow(dead_code)]
    match_pos: Option<u64>,
}

struct Model {
    hist: u32,
    kind_hist: [u8; 5],
    prev_kind: u32,
    prev_pb: u32,
    z: u8,
    gap: u8,
    level: u8,
    ev: u32,
    pbh: u32,
    prev_shape: u32,
    lit_hist: u8,
    lit_run: u32,
    one_run: u8,
    lit_l: u16,
    one_burst: u32,
    scan_end: u32,
    scan_i: u32,
    scan_ext: bool,
    scan_active: bool,
    scan_ext_ok: bool,
    at: [u8; 1024],
    scan_list: [u16; 1024],
    scan_len: usize,
    scan_cursor: usize,
    sign_hist: [u16; 1024],
    six: u32,
    byte: u32,
    gaps: u32,
    calls: u32,
    alphabets: u32,
    r4_q: u32,
    prev_entry: u32,
    origin: u32,
    compact: u32,
    bool_run: u32,
    last_n: u32,
    tc: u32,
    plane: [u8; 1024],
    last_sign_tok: u32,
    typed_calls: u32,
    counts: [CounterTable; N_COUNTERS],
    newcts: [CounterTable; NEW_COUNTERS],
    node_tc: CounterTable,
    weights: Vec<i32>,
    sparse: Vec<i16>,
    live: [u32; 5],
    shared: [[i32; N_INPUTS]; 5],
    bias: [i32; N_SETS],
    visits: [u8; N_SETS],
    shares: [i32; 5],
    wide_share: [i32; 25],
    gain: [i32; 32],
    r: i32,
    last_sym: [u8; 17],
    bit_ring: Vec<u64>,
    bit_pos: u64,
    suffix: Vec<SuffixEntry>,
    sym_entries: Vec<SymbolEntry>,
    sym_active_counts: [u16; 16],
    sym_active_index: usize,
    cal: Vec<(i64, i64)>,
    pending: (usize, i32),
    slope: [[(i64, i64); 8]; 25],
    todo: [(u8, u8, i8); 10],
    used: usize,
    signs12: u16,
    prevbool: i32,
    lastword: [u32; 25],
    r13cts: [CounterTable; R13_N_TABLES],
    r13_last_site: u32,
    r13_cur_site: u32,
    r13_cur_h: u8,
    r13_cur_idxs: [u32; R13_N_TABLES],
    r13_cur_mask: u32,
    r13_err_hist: [u8; 5],
    r13_dec: u32,
    r13_last_visit: [u32; 256],
    r13_prev2_pb: u32,
    r13_prev2_nsym: u32,
    r13_row_res: [i32; N_SETS],
    r13_last_pos: [[u32; 2]; 5],
    r13_last_err: i32,
    r13_res_streak: i32,
    r13_temp: [i64; 5],
    r13_cbias: [i32; 45],
    r13_var: [i64; 5],
    r13_shock: u8,
    r13_alpha: [(i64, i64); 45],
    r13_e_t: i32,
    r13_e_tk: u8,
    r13_e_alpha_cls: u8,
    r13_e_alpha_f: i32,
    r13_e_alpha_out: i32,
    odds14: [i32; 80],
    stash14: (usize, i32, i32),
    mirror14: [u8; 1024],
    uq14: [u32; 32],
    older14: [u32; 25],
    valid14: [u8; 25],
    conc14: i32,
    masses14: [u32; 16],
    tail14: [i32; 17],
    score15: Vec<(i64, i64)>,
    jobs15: [(u16, i8); 25],
    len15: usize,
    old_end15: u32,
    old_len15: u32,
    area15: i32,
    cross15: i32,
    hot15: u32,
    last15: [i32; 17],
    acc15: [i32; 5],
    lag15: [i32; 5],
    run15: [i32; 5],
    rot15: [i32; 32],
    debt15: i32,
    mean16: Vec<i32>,
    fit16: Vec<(i64, i64)>,
    list16: [(u8, i8); 25],
    n16: usize,
    fit17: [[i64; 5]; 26],
    job17: (usize, i64, i64, i32),
    w19: [[i64; 8]; 26],
    visits19: [u32; 26],
    task19: (usize, [i32; 8]),
    cell20: Vec<(i64, i64)>,
    meta20: [(i64, i64); 25],
    work20: [(usize, i64, i64); 10],
    len20: usize,
    p20: i32,
    rows20: [u32; 32],
    cols20: [u32; 32],
    hits20: u32,
    ext20: u32,
    sig20: [i32; 1024],
    fit21: [(i64, i64); 25 * 16],
    jobs21: [(usize, i64); 16],
    n21: usize,
    err21: [i16; 1024],
    pos21: usize,
    fit22: [(i64, i64); 400],
    jobs22: [(usize, i64); 25],
    n22: usize,
    prev22: [u8; 1024],
    mom22: [i32; 6],
    prior22: [i16; 1024],
    signs22: [i32; 4],
    fit23: [(i64, i64); 400],
    jobs23: [(usize, i64); 25],
    n23: usize,
    res23: [i32; 5],
    bank23: [i32; 5],
    rx23: [u32; 32],
    ry23: [u32; 32],
    shape23: [i32; 4],
    count23: i32,
    last23: i32,
    fit24: Vec<(i64, i64)>,
    jobs24: [(usize, i64); 25],
    n24: usize,
    occ24: Vec<i32>,
    mag24: Vec<i32>,
    sg24: Vec<i32>,
    diag24: [i32; 65],
    extra24: [u8; 1024],
    #[cfg(test)]
    trace: Vec<Prediction>,
}

impl Model {
    fn new() -> Self {
        let counts = [
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(CTX_BITS, CTX_LIMIT),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(16, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(15, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(15, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(14, 31),
            CounterTable::with_limit(14, 31),
        ];
        let newcts = [
            CounterTable::with_limit(10, 31),
            CounterTable::with_limit(8, 31),
            CounterTable::with_limit(14, 31),
        ];
        let mut weights = vec![0i32; N_SETS * N_INPUTS];
        for s in 0..N_SETS {
            weights[s * N_INPUTS] = 1 << 16;
            weights[s * N_INPUTS + 3] = 8192;
        }
        let suffix = vec![SuffixEntry { valid: false, sig: 0, pos: 0 }; SUFFIX_ENTRIES];
        let r13cts: [CounterTable; R13_N_TABLES] =
            std::array::from_fn(|_| CounterTable::with_limit(R13_CT_BITS, R13_CT_LIMIT));
        Self {
            hist: 0,
            kind_hist: [0; 5],
            prev_kind: 5,
            prev_pb: 0,
            z: 0,
            gap: 0,
            level: 0,
            ev: 0,
            pbh: 0,
            prev_shape: 0,
            lit_hist: 0,
            lit_run: 0,
            one_run: 0,
            lit_l: 0,
            one_burst: 0,
            scan_end: 0,
            scan_i: 0,
            scan_ext: false,
            scan_active: false,
            scan_ext_ok: false,
            at: [0; 1024],
            scan_list: [0; 1024],
            scan_len: 0,
            scan_cursor: 0,
            sign_hist: [0; 1024],
            six: 0,
            byte: 0,
            gaps: 0,
            calls: 0,
            alphabets: 0,
            r4_q: 0,
            prev_entry: 0,
            origin: 0,
            compact: 0,
            bool_run: 0,
            last_n: 0,
            tc: 0,
            plane: [0; 1024],
            last_sign_tok: 0,
            typed_calls: 0,
            counts,
            newcts,
            node_tc: CounterTable::with_limit(14, 31),
            weights,
            sparse: vec![0; 25 * 4096],
            live: [u32::MAX; 5],
            shared: [[0; N_INPUTS]; 5],
            bias: [0; N_SETS],
            visits: [0; N_SETS],
            shares: [57344; 5],
            wide_share: [57344; 25],
            gain: [0; 32],
            r: 0,
            last_sym: [16; 17],
            bit_ring: vec![0u64; SUFFIX_RING_BITS / 64],
            bit_pos: 0,
            suffix,
            sym_entries: vec![SymbolEntry::EMPTY; SYM_ENTRIES],
            sym_active_counts: [0; 16],
            sym_active_index: 0,
            cal: vec![(0, 0); 25 * 256],
            pending: (usize::MAX, 0),
            slope: [[(0, 0); 8]; 25],
            todo: [(0, 0, 0); 10],
            used: 0,
            signs12: 0,
            prevbool: 0,
            lastword: [0; 25],
            r13cts,
            r13_last_site: 0,
            r13_cur_site: 0,
            r13_cur_h: 0,
            r13_cur_idxs: [0; R13_N_TABLES],
            r13_cur_mask: 0,
            r13_err_hist: [0; 5],
            r13_dec: 0,
            r13_last_visit: [u32::MAX; 256],
            r13_prev2_pb: 0,
            r13_prev2_nsym: 0,
            r13_row_res: [0; N_SETS],
            r13_last_pos: [[u32::MAX; 2]; 5],
            r13_last_err: 0,
            r13_res_streak: 0,
            r13_temp: [0; 5],
            r13_cbias: [0; 45],
            r13_var: [4_000_000; 5],
            r13_shock: 0,
            r13_alpha: [(0, 0); 45],
            r13_e_t: 0,
            r13_e_tk: 0,
            r13_e_alpha_cls: 0,
            r13_e_alpha_f: 0,
            r13_e_alpha_out: 0,
            odds14: [0; 80],
            stash14: (80, 0, 0),
            mirror14: [0; 1024],
            uq14: [0; 32],
            older14: [0; 25],
            valid14: [0; 25],
            conc14: 0,
            masses14: [0; 16],
            tail14: [0; 17],
            score15: vec![(0, 0); 25 * 32],
            jobs15: [(0, 0); 25],
            len15: 0,
            old_end15: 0,
            old_len15: 0,
            area15: 0,
            cross15: 0,
            hot15: 0,
            last15: [0; 17],
            acc15: [0; 5],
            lag15: [0; 5],
            run15: [0; 5],
            rot15: [0; 32],
            debt15: 0,
            mean16: vec![0; 25 * 9 * 4],
            fit16: vec![(0, 0); 25 * 9],
            list16: [(0, 0); 25],
            n16: 0,
            fit17: [[0; 5]; 26],
            job17: (0, 0, 0, 0),
            w19: [[0; 8]; 26],
            visits19: [0; 26],
            task19: (0, [0; 8]),
            cell20: vec![(0, 0); 25 * 512],
            meta20: [(0, 0); 25],
            work20: [(0, 0, 0); 10],
            len20: 0,
            p20: 0,
            rows20: [0; 32],
            cols20: [0; 32],
            hits20: 0,
            ext20: 0,
            sig20: [0; 1024],
            fit21: [(0, 0); 25 * 16],
            jobs21: [(0, 0); 16],
            n21: 0,
            err21: [0; 1024],
            pos21: 1024,
            fit22: [(0, 0); 400],
            jobs22: [(0, 0); 25],
            n22: 0,
            prev22: [0; 1024],
            mom22: [0; 6],
            prior22: [0; 1024],
            signs22: [0; 4],
            fit23: [(0, 0); 400],
            jobs23: [(0, 0); 25],
            n23: 0,
            res23: [0; 5],
            bank23: [0; 5],
            rx23: [0; 32],
            ry23: [0; 32],
            shape23: [0; 4],
            count23: 0,
            last23: 0,
            fit24: vec![(0, 0); 400],
            jobs24: [(0, 0); 25],
            n24: 0,
            occ24: vec![0; 1024],
            mag24: vec![0; 1024],
            sg24: vec![0; 1024],
            diag24: [0; 65],
            extra24: [0; 1024],
            #[cfg(test)]
            trace: Vec::new(),
        }
    }

    #[inline]
    fn ring_bit(&self, pos: u64) -> u32 {
        let p = (pos & (SUFFIX_RING_BITS as u64 - 1)) as usize;
        ((self.bit_ring[p >> 6] >> (p & 63)) & 1) as u32
    }

    #[inline]
    fn set_ring_bit(&mut self, pos: u64, bit: u32) {
        let p = (pos & (SUFFIX_RING_BITS as u64 - 1)) as usize;
        let mask = 1u64 << (p & 63);
        if bit != 0 {
            self.bit_ring[p >> 6] |= mask;
        } else {
            self.bit_ring[p >> 6] &= !mask;
        }
    }

    #[inline]
    fn suffix_predict(&self, kind: u32, idx: usize) -> (i32, Option<u64>) {
        if self.bit_pos < 32 {
            return (0, None);
        }
        let sig = ((kind as u64) << 32) | u64::from(self.hist);
        let e = self.suffix[idx];
        if !e.valid || e.sig != sig {
            return (0, None);
        }
        let t = self.bit_pos;
        let j = e.pos;
        if j < 32 || t <= j || t - j > SUFFIX_MAX_DIST {
            return (0, None);
        }
        let mut extra = 0u32;
        for age in 33u64..=64 {
            if j < age {
                break;
            }
            if self.ring_bit(t - age) != self.ring_bit(j - age) {
                break;
            }
            extra += 1;
        }
        let mag = 256 + 16 * extra as i32;
        let stored = self.ring_bit(j);
        let input = if stored != 0 { mag } else { -mag };
        (input, Some(j))
    }

    #[inline]
    fn suffix_commit(&mut self, kind: u32, bit: u32, idx: usize) {
        let sig = ((kind as u64) << 32) | u64::from(self.hist);
        let pos = self.bit_pos;
        self.suffix[idx] = SuffixEntry { valid: true, sig, pos };
        self.set_ring_bit(pos, bit);
        self.bit_pos = pos + 1;
    }

    #[inline]
    fn raw_dot(
        &self,
        sel: usize,
        ki: usize,
        kind: u32,
        x0: i32,
        inputs: &[i32; N_INPUTS],
    ) -> i64 {
        let base = sel * N_INPUTS;
        let mut dot: i64 = 0;
        for i in 0..N_INPUTS {
            let w = (self.weights[base + i] as i64) + (self.shared[ki][i] as i64);
            dot += w * (inputs[i] as i64);
        }
        dot += 256_i64 * (self.bias[sel] as i64);
        dot += 16384_i64 * (inputs[SYM_INPUT] as i64);
        dot += 8192_i64 * (inputs[LAST_SYM_INPUT] as i64);
        if kind == 4 {
            dot -= 8192_i64 * (x0 as i64);
        }
        dot
    }

    #[inline]
    fn predict(
        &mut self,
        pbase12: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) -> Prediction {
        let x0 = stretch(pbase12);
        let h16 = self.hist & 0xffff;
        let pb = p_bucket(pbase12);
        let k1 = if kind == 3 {
            unary_bracket_key(
                node,
                self.last_sign_tok,
                self.scan_list[self.scan_cursor.min(1023)],
            )
        } else {
            k1_key(site, self.hist)
        };
        let mut k2 = mix_hash(tag, h16);
        if kind == 0 {
            k2 = mix_hash(pb, self.prev_pb);
        } else if kind == 2 && nsym == 1 {
            k2 = mix_hash(1234 + self.lit_run, self.lit_hist as u32);
        } else if kind == 2 && nsym > 1 {
            let d = (nsym - 1).saturating_sub(node).min(6);
            let prefix = self.hist & ((1u32 << d) - 1);
            k2 = mix_hash(mix_hash(nsym, node), prefix);
        } else if kind == 4 {
            if nsym != 4 {
                k2 = mix_hash(mix_hash(nsym, node), self.typed_calls);
            } else {
                let tail = (self.prev_kind << 8) | (self.hist & 255);
                k2 = mix_hash(mix_hash(kind, pb), tail);
            }
        } else if (kind as usize) < self.kind_hist.len() {
            k2 = mix_hash(mix_hash(kind, pb), u32::from(self.kind_hist[kind as usize]));
        }
        let k3 = mix_hash(mix_hash(kind, nsym), mix_hash(node, pb));
        let k4 = if kind == 0 {
            bool_typed_k4_key(self.bool_run, self.typed_calls)
        } else if kind == 2 && nsym > 1 {
            wide_literal_k4_key(nsym, node, self.hist)
        } else if kind == 2 && nsym == 1 {
            width_one_literal_k4_key(self.origin, self.ev)
        } else if kind == 3 {
            unary_k4_key(node, self.ev)
        } else {
            k4_key(kind, nsym, node, self.prev_pb, pb, tag)
        };
        let k5 = if kind == 0 {
            bool_k5_key(pb, self.ev)
        } else if kind == 2 && nsym > 1 {
            wide_literal_k5_key(nsym, node, self.hist)
        } else if kind == 4 {
            mix_hash(shape, u32::from(self.z))
        } else if kind == 2 && nsym == 1 {
            width_one_literal_k5_key(site, self.hist)
        } else {
            mix_hash(mix_hash(site, tag), pb)
        };
        let k6 = if kind == 2 && nsym == 1 {
            mix_hash(self.one_burst, self.prev_entry)
        } else {
            k6_key(site, self.hist)
        };
        let k7 = if kind == 0 {
            mix_hash(self.ev, self.bool_run)
        } else {
            mix_hash(site, self.hist)
        };
        let keys = [k1, k2, k3, k4, k5, k6, k7];
        let mut idxs = [0usize; N_COUNTERS];
        let mut inputs = [0i32; N_INPUTS];
        inputs[0] = x0;
        for i in 0..BASE_COUNTERS {
            let idx = (keys[i] as usize) & self.counts[i].mask();
            idxs[i] = idx;
            inputs[i + 1] = stretch(self.counts[i].p_premasked(idx)).clamp(
                -COUNTER_LOGIT_CAP,
                COUNTER_LOGIT_CAP,
            );
        }
        if kind == 4 {
            let last = self.last_sym[nsym as usize] as u32;
            let key = mix_hash(mix_hash(nsym, node), (last << 5) | pb);
            let idx = (key as usize) & self.counts[LAST_SYM_COUNTER].mask();
            idxs[LAST_SYM_COUNTER] = idx;
            inputs[LAST_SYM_INPUT] =
                stretch(self.counts[LAST_SYM_COUNTER].p_premasked(idx))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            let run_key = mix_hash(u32::from(self.z), (self.prev_pb << 5) | pb);
            let run_idx = (run_key as usize) & self.counts[RUN_COUNTER].mask();
            idxs[RUN_COUNTER] = run_idx;
            inputs[RUN_INPUT] = stretch(self.counts[RUN_COUNTER].p_premasked(run_idx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            let motif_key = k9_key(nsym, node, self.hist);
            let motif_idx = (motif_key as usize) & self.counts[NODE_MOTIF_COUNTER].mask();
            idxs[NODE_MOTIF_COUNTER] = motif_idx;
            inputs[NODE_MOTIF_INPUT] =
                stretch(self.counts[NODE_MOTIF_COUNTER].p_premasked(motif_idx))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            let trans_key = k10_key(pb, self.prev_pb, self.hist);
            let trans_idx = (trans_key as usize) & self.counts[PROB_TRANS_COUNTER].mask();
            idxs[PROB_TRANS_COUNTER] = trans_idx;
            inputs[PROB_TRANS_INPUT] =
                stretch(self.counts[PROB_TRANS_COUNTER].p_premasked(trans_idx))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
        }
        let mut extra: [Option<usize>; 11] = [None; 11];
        if kind == 4 && nsym == 4 && self.scan_active {
            let r = self.scan_end.saturating_sub(self.scan_i);
            let key = mix_hash(r, u32::from(self.scan_ext));
            let idx = (key as usize) & self.counts[R01_COUNTER].mask();
            inputs[R01_INPUT] = stretch(self.counts[R01_COUNTER].p_premasked(idx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[0] = Some(idx);

            let node_key = mix_hash(nsym, node);
            let key2 = mix_hash(self.scan_end, mix_hash(node_key, self.scan_i));
            let idx2 = (key2 as usize) & self.counts[R02_COUNTER].mask();
            inputs[R02_INPUT] = stretch(self.counts[R02_COUNTER].p_premasked(idx2))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[1] = Some(idx2);

            if !self.scan_ext {
                let r3 = self.scan_end.saturating_sub(self.scan_i).min(1023) as usize;
                let key3 = mix_hash(u32::from(self.at[r3]), mix_hash(nsym, node));
                let idx3 = (key3 as usize) & self.counts[R03_COUNTER].mask();
                inputs[R03_INPUT] =
                    stretch(self.counts[R03_COUNTER].p_premasked(idx3))
                        .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
                extra[2] = Some(idx3);
            }
        }
        if kind == 4 && nsym == 6 {
            let key = mix_hash(self.six, self.byte);
            let idx = (key as usize) & self.counts[R05_COUNTER].mask();
            inputs[R05_INPUT] = stretch(self.counts[R05_COUNTER].p_premasked(idx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[4] = Some(idx);
        }
        let mut scan_sign_loc = None;
        if kind == 2 && nsym == 1 && self.prev_kind != 3 && self.scan_cursor < self.scan_len {
            let entry = self.scan_list[self.scan_cursor.min(1023)];
            let loc = u32::from(entry >> 3);
            let tok = u32::from(entry & 7);
            let key4 = mix_hash(loc, tok);
            let idx4 = (key4 as usize) & self.counts[R04_COUNTER].mask();
            inputs[R04_INPUT] = stretch(self.counts[R04_COUNTER].p_premasked(idx4))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[3] = Some(idx4);

            let loc_usize = loc as usize;
            let key15 = sign_scan_key(self.sign_hist[loc_usize]);
            let idx15 = (key15 as usize) & self.counts[SCAN_SIGN_COUNTER].mask();
            inputs[SCAN_SIGN_INPUT] =
                stretch(self.counts[SCAN_SIGN_COUNTER].p_premasked(idx15))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[10] = Some(idx15);
            scan_sign_loc = Some(loc_usize);
        }
        if kind == 4 {
            let gap_key = mix_hash(
                (u32::from(self.gap) << 2) | u32::from(self.level),
                u32::from(self.z),
            );
            let idx = (gap_key as usize) & self.counts[R06_COUNTER].mask();
            inputs[R06_INPUT] = stretch(self.counts[R06_COUNTER].p_premasked(idx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[5] = Some(idx);

            let s_key = mix_hash(nsym, node);
            let key7 = mix_hash(s_key, self.ev);
            let idx7 = (key7 as usize) & self.counts[R07_COUNTER].mask();
            inputs[R07_INPUT] = stretch(self.counts[R07_COUNTER].p_premasked(idx7))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[6] = Some(idx7);

            let key8 = mix_hash(s_key, self.pbh & 0xF_FFFF);
            let idx8 = (key8 as usize) & self.counts[R08_COUNTER].mask();
            inputs[R08_INPUT] = stretch(self.counts[R08_COUNTER].p_premasked(idx8))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[7] = Some(idx8);

            let key9 = mix_hash((self.prev_pb << 5) | pb, self.hist);
            let idx9 = (key9 as usize) & self.counts[R09_COUNTER].mask();
            inputs[R09_INPUT] = stretch(self.counts[R09_COUNTER].p_premasked(idx9))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[8] = Some(idx9);

            let key10 = mix_hash(u32::from(self.z), self.prev_shape);
            let idx10 = (key10 as usize) & self.counts[R10_COUNTER].mask();
            inputs[R10_INPUT] = stretch(self.counts[R10_COUNTER].p_premasked(idx10))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra[9] = Some(idx10);
        }
        let mut extra2: [Option<usize>; 10] = [None; 10];
        let active = kind == 4 && nsym == 4 && self.scan_active;
        if active {
            let r = self.scan_end.saturating_sub(self.scan_i);
            let key = mix_hash(r, self.hist & 255);
            let idx = (key as usize) & self.counts[POS_SUFFIX_COUNTER].mask();
            inputs[POS_SUFFIX_INPUT] =
                stretch(self.counts[POS_SUFFIX_COUNTER].p_premasked(idx))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[0] = Some(idx);

            let extent_key = mix_hash(r, self.scan_end >> 8);
            let extent_idx = (extent_key as usize) & self.counts[POS_EXTENT_COUNTER].mask();
            inputs[POS_EXTENT_INPUT] =
                stretch(self.counts[POS_EXTENT_COUNTER].p_premasked(extent_idx))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[1] = Some(extent_idx);
        }
        if kind == 4 {
            let gap_seq_key = mix_hash(pb, self.gaps);
            let gap_seq_idx = (gap_seq_key as usize) & self.counts[GAP_SEQ_COUNTER].mask();
            inputs[GAP_SEQ_INPUT] =
                stretch(self.counts[GAP_SEQ_COUNTER].p_premasked(gap_seq_idx))
                    .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[2] = Some(gap_seq_idx);

            let s_key = mix_hash(nsym, node);
            if nsym != 4 {
                let call_key = mix_hash(s_key, self.calls);
                let call_idx = (call_key as usize) & self.counts[CALL_SEQ_COUNTER].mask();
                inputs[CALL_SEQ_INPUT] =
                    stretch(self.counts[CALL_SEQ_COUNTER].p_premasked(call_idx))
                        .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
                extra2[3] = Some(call_idx);

                let alpha_key = mix_hash(s_key, self.alphabets & 0xffff);
                let alpha_idx = (alpha_key as usize) & self.counts[ALPHABET_SEQ_COUNTER].mask();
                inputs[ALPHABET_SEQ_INPUT] =
                    stretch(self.counts[ALPHABET_SEQ_COUNTER].p_premasked(alpha_idx))
                        .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
                extra2[4] = Some(alpha_idx);
            }
        }
        if kind == 2 && nsym == 1 && self.prev_kind == 3 {
            let qkey = mix_hash(self.r4_q, self.prev_entry);
            let qidx = (qkey as usize) & self.counts[R4_R07_COUNTER].mask();
            inputs[R4_R07_INPUT] = stretch(self.counts[R4_R07_COUNTER].p_premasked(qidx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[5] = Some(qidx);
        }
        if kind == 2 && nsym == 1 && self.prev_kind != 3 && self.scan_cursor < self.scan_len {
            let entry = self.scan_list[self.scan_cursor.min(1023)];
            let loc = u32::from(entry >> 3);
            let okey = mix_hash(loc, self.origin);
            let oidx = (okey as usize) & self.counts[R4_R10_COUNTER].mask();
            inputs[R4_R10_INPUT] = stretch(self.counts[R4_R10_COUNTER].p_premasked(oidx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[6] = Some(oidx);
        }
        if kind == 0 {
            let ckey = bool_compact_key(self.compact);
            let cidx = (ckey as usize) & self.counts[R11_COUNTER].mask();
            inputs[R11_INPUT] = stretch(self.counts[R11_COUNTER].p_premasked(cidx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[7] = Some(cidx);

            let skey = bool_stage_key(self.bool_run, self.last_n);
            let sidx = (skey as usize) & self.counts[R13_COUNTER].mask();
            inputs[R13_INPUT] = stretch(self.counts[R13_COUNTER].p_premasked(sidx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[8] = Some(sidx);
        }
        if kind == 2 && nsym > 1 {
            let wkey = wide_compact_key(nsym, node, self.compact);
            let widx = (wkey as usize) & self.counts[R14_COUNTER].mask();
            inputs[R14_INPUT] = stretch(self.counts[R14_COUNTER].p_premasked(widx))
                .clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            extra2[9] = Some(widx);
        }
        let mut geo_r = 0u32;
        let mut geo_x = 0u32;
        let mut geo_y = 0u32;
        let mut geo_m = 0u32;
        let mut geo_side = 0u32;
        let mut geo_mass = 0u32;
        let mut scan_idxs = [u32::MAX; NEW_COUNTERS];
        if active {
            let r = scan_r(self.scan_end, self.scan_i);
            geo_r = r;
            let (x8, y8) = XY[r.saturating_sub(1) as usize];
            let x = u32::from(x8);
            let y = u32::from(y8);
            geo_x = x;
            geo_y = y;
            let m = x.min(y);
            geo_m = m;
            geo_side = u32::from(x > y);
            let d = scan_diag_level(&self.plane, x, y);
            let idx0 = (mix_hash(2 * m + geo_side, d) as usize) & self.newcts[0].mask();
            scan_idxs[0] = idx0 as u32;
            inputs[SCAN_EDGE_INPUT] =
                stretch(self.newcts[0].p_premasked(idx0)).clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            let mass = scan_mass(&self.plane, x, y);
            geo_mass = mass;
            let idx1 = (mix_hash(mass, 0) as usize) & self.newcts[1].mask();
            scan_idxs[1] = idx1 as u32;
            inputs[SCAN_MASS_INPUT] =
                stretch(self.newcts[1].p_premasked(idx1)).clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
            let idx2 = (mix_hash(r, self.tc) as usize) & self.newcts[2].mask();
            scan_idxs[2] = idx2 as u32;
            inputs[SCAN_TC_INPUT] =
                stretch(self.newcts[2].p_premasked(idx2)).clamp(-COUNTER_LOGIT_CAP, COUNTER_LOGIT_CAP);
        }
        let mut node_tc_idx: u32 = u32::MAX;
        if active {
            let sk: u32 = mix_hash(nsym, node);
            let key: u32 = mix_hash(sk, 8 * geo_r + self.tc);
            let idx: usize = key as usize & self.node_tc.mask();
            node_tc_idx = idx as u32;
            inputs[NODE_TC_INPUT] = stretch(self.node_tc.p_premasked(idx)).clamp(-768, 768);
        }
        let suffix_idx = (mix_hash(kind, self.hist) as usize) & (SUFFIX_ENTRIES - 1);
        let (mut suffix_input, match_pos) = self.suffix_predict(kind, suffix_idx);
        if kind == 4 && h16 == 0 {
            suffix_input = 0;
        }
        if kind == 0 {
            suffix_input *= 2;
        }
        inputs[SUFFIX_INPUT] = suffix_input;
        if kind == 4 {
            let lo = ((node >> 8) & 0xff) as usize;
            let hi = (node & 0xff) as usize;
            let alt_root = (node & (1 << 16)) != 0;
            let mid = if alt_root { 1 } else { (lo + hi) / 2 };
            inputs[SYM_INPUT] =
                sym_node_residual(&self.sym_active_counts, lo, hi, mid, pbase12);
        }
        let flagged = active && node == 0x0001_0004;
        let root = flagged && !self.scan_ext;
        let inner = active && !flagged && !self.scan_ext;
        let (x, y): (u32, u32) = (geo_x, geo_y);
        let tc = self.tc;
        let edge = 2 * geo_m.min(7) + geo_side;
        let sign = sign_literal_gate(
            kind,
            nsym,
            self.prev_kind,
            self.scan_cursor,
            self.scan_len,
        );
        let mut sel = if kind == 2 && nsym == 1 {
            if sign {
                let loc = u32::from(self.scan_list[self.scan_cursor.min(1023)] >> 3);
                sign_literal_sel(loc, self.one_run)
            } else {
                256 + self.one_run as usize
            }
        } else if kind == 0 {
            BOOL_CONT_SEL + usize::from(self.bool_run == 0)
        } else if flagged {
            active_root_sel(
                geo_m,
                geo_side,
                geo_mass,
                self.at[geo_r as usize] != 0,
                self.z,
            )
        } else if kind == 4 && nsym == 4 && node == 0x0001_0004 {
            FLAGGED_ROOT_ZERO_SEL + usize::from(self.z > 7)
        } else {
            (mix_hash(mix_hash(kind, nsym), node) as usize) & (HASH_SETS - 1)
        };
        if root {
            sel = 413usize + (2 * edge + ((tc >> 1) & 1)) as usize;
        }
        if inner {
            let group: Option<usize> = match node {
                0x002 => Some(0), 0x004 => Some(1),
                0x104 => Some(2), 0x204 => Some(3), _ => None,
            };
            if let Some(j) = group {
                let cell: u32 = 4 * x.min(3) + y.min(3);
                sel = 445 + 32 * j + (2 * cell + ((tc >> 1) & 1)) as usize;
            }
        }
        let ki = kind as usize;
        self.r13_cur_site = site;
        self.r13_cur_mask = 0;
        self.r13_cur_idxs = [u32::MAX; 10];
        macro_rules! ct14 {
            ($slot:expr,$key:expr) => {{
                let j:usize=$slot; let key:u32=$key;
                let i=key as usize & self.r13cts[j].mask();
                inputs[39+j]=stretch(self.r13cts[j].p_premasked(i)).clamp(-768,768);
                self.r13_cur_idxs[j]=i as u32; self.r13_cur_mask|=1u32<<j;
            }}
        }
        let first14 = kind == 4 && (node == nsym || node == 0x10004);
        if first14 && nsym >= 5 {
            inputs[49] = self.conc14 * x0.signum();
        }
        if first14 {
            inputs[51] = 48 * self.tail14[nsym as usize] * x0.signum();
        }
        if root {
            let (a, b, c) = (inputs[37], inputs[38], inputs[36]);
            if a * b > 0 && a * c < 0 {
                inputs[55] = a.signum() * a.abs().min(b.abs()).min(c.abs()) / 2;
            }
        }
        if kind == 0 && inputs[32] != 0 && inputs[33] != 0 {
            let a = inputs[32] - x0;
            let b = inputs[33] - x0;
            if a * b > 0 {
                inputs[58] = a.signum() * a.abs().min(b.abs()).min(256);
            }
        }
        let mut dot = self.raw_dot(sel, ki, kind, x0, &inputs);
        self.live = [u32::MAX; 5];
        let mut add = |j: usize, a: u32, b: u32| {
            let i = j * 4096 + (mix_hash(a, b) as usize & 4095);
            self.live[j % 5] = i as u32;
            let w = i64::from(self.sparse[i]);
            dot += w.signum() * (w.abs() - 96).max(0) << 16;
        };
        let band = (x + y) >> 2;
        let dens = (16 * self.scan_len as u32 / (self.scan_i.min(1024) + 1)).min(16);
        let near = u32::from(self.at[geo_r as usize] & 3);
        let sk = mix_hash(nsym, node);
        if root {
            add(0, geo_r, (self.scan_len as u32).min(7)); // R01
            add(2, x + 32 * y, near); // R03
            add(4, geo_r, (shape >> 4) & 255); // R05
        }
        if active && !root {
            let t = node | ((self.scan_ext as u32) << 17);
            add(5, t, band * 16 + geo_mass.min(15)); // R06
        }
        if kind == 4 && !active {
            add(10, sk, shape); // R11
            add(11, sk, (self.scan_len.min(15) as u32) * 8 + tc); // R12
        }
        dot += wide_literal_prefix_seed(kind, nsym, inputs[2]);
        if kind == 4 {
            dot += (self.gain[pb as usize] as i64) * (x0 as i64);
            let delta = (dot >> 16) - x0 as i64;
            dot += (self.r as i64) * delta;
            dot += 8192_i64 * (inputs[CDF_SHAPE_INPUT] as i64);
        }
        if flagged {
            dot -= 16384_i64 * (inputs[SYM_INPUT] as i64);
            dot += 16384_i64 * 256;
        }
        if kind == 4 && nsym == 6 {
            dot += 32768_i64 * (inputs[R05_INPUT] as i64);
        }
        if kind == 4 && nsym != 4 {
            dot += 16384_i64 * (inputs[R07_INPUT] as i64);
        }
        if kind == 4 && nsym == 4 {
            dot += 49152_i64 * (inputs[R01_INPUT] as i64);
            dot += 16384_i64 * (inputs[R03_INPUT] as i64);
            dot -= 8192_i64 * (x0 as i64);
        }
        if kind == 2 && nsym > 1 {
            dot += 32768_i64 * (inputs[CDF_SHAPE_INPUT] as i64);
        }
        if kind == 0 {
            dot += 16384_i64 * (inputs[CDF_SHAPE_INPUT] as i64);
            dot -= 40960_i64 * (x0 as i64);
        }
        dot += active_root_transition_adjustment(flagged, &inputs);
        dot += wide_compact_seed(kind, nsym, inputs[R14_INPUT]);
        dot += unary_stop_seed(kind);
        dot += bool_compact_seed(kind, inputs[R11_INPUT]);
        dot += bool_stage_seed(kind, inputs[R13_INPUT]);
        dot += bool_short_suffix_seed(kind, inputs[6]);
        dot += six_way_posterior_cancel(kind, nsym, inputs[SYM_INPUT]);
        dot += non_four_call_seed(kind, nsym, inputs[CALL_SEQ_INPUT]);
        dot += wide_cdf_departure_gain(kind, nsym, dot, x0);
        dot += inactive_four_way_base_slope(kind, nsym, self.scan_active, x0);
        if active {
            let at_zero = self.at[geo_r as usize] == 0;
            dot += r21_adjustment(flagged, at_zero, self.scan_end, geo_x, self.z);
            dot += r23_shrink_adjustment(active, dot, inputs[0]);
            dot += r24_adjustment(flagged, at_zero, self.scan_end, geo_m);
            dot += r25_adjustment(flagged, at_zero, self.scan_end, geo_m, geo_mass);
        }
        if inner && node == 0x002 && (tc & 2) != 0 {
            dot += 256_i64 * 65536;
        }
        if inner && node == 0x204 {
            dot -= 256_i64 * 65536;
        }
        let end = self.scan_end;
        let m = geo_mass;
        let z = u32::from(self.z);
        dot += r06_adjustment(root, tc, end, pb);
        dot += r07_adjustment(root, tc, pb);
        dot += r08_adjustment(root, pb);
        dot += r09_adjustment(root, tc, m);
        dot += r10_adjustment(root, z);
        dot += r16_adjustment(kind, nsym, self.prev_pb);
        dot += r17_adjustment(kind, nsym, node, pb, self.prev_pb);
        dot += r18_adjustment(kind, pb, self.six);
        dot += r19_adjustment(kind, inputs[SUFFIX_INPUT]);
        dot += r20_adjustment(kind, nsym, inputs[NODE_MOTIF_INPUT]);
        if root {
            dot += 8192_i64 * i64::from(inputs[SCAN_EDGE_INPUT]);
        }
        if inner && m == 0 {
            dot -= 256_i64 * 65536;
        }
        if root && end < 128 && m == 0 {
            dot -= 64_i64 * 65536;
        }
        if kind == 4 && nsym != 4 && self.bool_run >= 3 {
            dot -= 128_i64 * 65536;
        }
        if self.bit_pos >= 64 {
            let u = scan_plane_at(&self.plane, x + 1, y);
            let v = scan_plane_at(&self.plane, x, y + 1);
            let bh = self.kind_hist[0] & 7;
            let cdf = kind == 4;
            if root && u + v == 1 && inputs[38] < 0 {
                dot -= 64_i64 << 16;
            }
            if inner && node == 2 && (shape >> 8) & 15 == 0 && inputs[19] < 0 {
                dot += 128_i64 << 16;
            }
            if inner && node == 4 && geo_m > 0 && inputs[10] > 0 {
                dot -= 128_i64 << 16;
            }
            if inner && node == 0x104 && geo_m > 0 && inputs[26] < 0 {
                dot -= 128_i64 << 16;
            }
            if inner && node == 0x204 && geo_m > 0 && inputs[36] < 0 {
                dot -= 160_i64 << 16;
            }
            if inner && node == 0x104 && m == 0 && inputs[38] > 0 {
                dot += 320_i64 << 16;
            }
            if cdf && nsym == 4 && !active && bh == 6 && inputs[20] < 0 {
                dot -= 160_i64 << 16;
            }
            if cdf && nsym == 4 && !active && (shape >> 8) & 15 == 13 {
                dot -= 160_i64 << 16;
            }
            if cdf && nsym == 4 && !active && end >= 384 {
                dot += 160_i64 << 16;
            }
            if kind == 0 && self.level == 0 && inputs[7] > 0 {
                dot += 256_i64 << 16;
            }
            if kind == 0 && self.ev & 15 == 5 {
                dot -= 64_i64 << 16;
            }
            if sign && bh == 6 && inputs[17] < 0 {
                dot += 96_i64 << 16;
            }
            if kind == 2 && nsym == 1 && !sign && self.last_sign_tok == 6 && inputs[4] > 0 {
                dot -= 128_i64 << 16;
            }
            if kind == 2 && nsym == 2 && self.hist & 7 == 3 && inputs[4] < 0 {
                dot += 288_i64 << 16;
            }
            if kind == 2 && nsym == 2 && (self.prev_shape >> 8) & 15 == 1 && inputs[4] > 0 {
                dot -= 160_i64 << 16;
            }
            if kind == 2 && nsym >= 3 && node == 7 {
                dot -= 192_i64 << 16;
            }
            if cdf && nsym == 2 && self.r4_q == 1 && inputs[12] > 0 {
                dot += 256_i64 << 16;
            }
            if cdf && nsym == 5 && self.z != self.gap && inputs[4] < 0 {
                dot -= 128_i64 << 16;
            }
            if cdf && nsym == 6 && self.six == 3 && inputs[11] < 0 {
                dot += 96_i64 << 16;
            }
            if cdf && nsym == 6 && end >= 384 && inputs[18] > 0 {
                dot += 96_i64 << 16;
            }
            if cdf && nsym == 7 && (self.ev & 15) == 1 && inputs[5] < 0 {
                dot -= 96_i64 << 16;
            }
            if cdf && nsym == 8 && (self.ev & 15) == 6 && inputs[6] < 0 {
                dot += 288_i64 << 16;
            }
        }
        let pr = squash((dot >> 16) as i32).clamp(1, 4095);
        let base_p = pbase12.clamp(1, 4095);
        let share = if kind == 2 && nsym > 1 {
            self.wide_share[nsym as usize]
        } else {
            self.shares[ki]
        };
        let share: i32 = if active && self.scan_ext {
            share.max(49152)
        } else {
            share
        };
        let share = binary_cdf_share(kind, nsym, share);
        let share = r22_share_floor(flagged, self.z, share);
        let h = hedge_prob(share, pr, base_p);
        let mut k = 16_i64;
        if root && tc == 0 && end >= 128 && inputs[22] >= 1 {
            k = 28;
        }
        if root && tc == 1 && end >= 128 && geo_r < 64 {
            k = 28;
        }
        if root && tc == 2 && end >= 128 && base_p < 384 {
            k = 10;
        }
        if root && tc == 3 && end >= 128 && base_p >= 896 {
            k = 22;
        }
        if root && tc == 4 && end < 128 && pr >= 1024 {
            k = 12;
        }
        if root && tc == 6 && end >= 128 && base_p >= 896 { k = 24; }
        if root && tc == 7 && inputs[5] < -384 { k = 10; }
        if inner && node == 0x002 && end >= 128 && pr >= 3712 { k = 11; }
        if inner && node == 0x104 && base_p >= 512 { k = 12; }
        if inner && node == 0x204 && end >= 128 && base_p < 384 { k = 48; }
        if active && self.scan_ext && m >= 3 { k = 22; }
        if kind == 4 && nsym == 5 && pr >= 256 { k = 12; }
        if kind == 4 && nsym == 6 && self.scan_len >= 8 && inputs[18] < -256 { k = 14; }
        if kind == 4 && nsym == 8 && self.scan_len >= 8 && self.prev_pb < 10 { k = 28; }
        if kind == 4 && nsym == 8 && self.scan_len < 8 && inputs[19] >= 256 { k = 10; }
        if sign && self.bool_run >= 4 { k = 9; }
        if kind == 2 && nsym >= 3 && inputs[2] < 1 { k = 14; }
        let final_p = if k == 16 { h } else {
            let a = i64::from(h) * k;
            let d = a + 16 * i64::from(4096 - h);
            ((4096 * a + d / 2) / d).clamp(1, 4095) as i32
        };
        let blend = |v: i32, w: i32| ((16 - w) * h + w * v + 8) >> 4;
        let mut out = final_p;
        if k == 16 && self.bit_pos >= 32 {
            if root && tc == 0 && pr < 768 {
                out = pr;
            }
            if root && tc == 1 && pr - base_p >= 512 {
                out = blend(squash(inputs[15]), 4);
            }
            if root && tc == 2 && inputs[15] >= 384 {
                out = pr;
            }
            if root && tc == 3 && base_p >= 2048 {
                out = blend(base_p, 12);
            }
            if root && tc == 4 && pr >= base_p {
                out = blend(squash(inputs[15]), 2);
            }
            if root && tc == 5 && base_p < 768 {
                out = pr;
            }
            if root && tc == 6 && base_p >= 1536 {
                out = blend(base_p, 12);
            }
            if inner && node == 0x002 && inputs[12] >= 1 {
                out = blend(base_p, 6);
            }
            if inner && node == 0x004 && inputs[35] >= -128 {
                out = blend(squash(inputs[14]), 1);
            }
            if inner && node == 0x104 && z >= 4 {
                out = blend(squash(inputs[35]), 1);
            }
            if inner && node == 0x204 && geo_r >= 24 {
                out = pr;
            }
            if kind == 4 && nsym == 4 && !self.scan_active && base_p >= 768 {
                out = blend(squash(inputs[20]), 2);
            }
            if kind == 4 && nsym == 3 && end >= 64 {
                out = blend(squash(inputs[28]), 2);
            }
            if kind == 4 && nsym == 5 && node < 4 {
                out = blend(squash(inputs[23]), 1);
            }
            if kind == 4 && nsym == 6 && node >= 8 {
                out = blend(squash(inputs[18]), 1);
            }
            if kind == 4 && nsym == 8 && self.scan_len >= 1 {
                out = blend(squash(inputs[2]), 1);
            }
            if kind == 0 && self.bool_run == 0 && self.one_run >= 1 {
                out = blend(base_p, 6);
            }
            if sign && self.bool_run >= 1 {
                out = blend(squash(inputs[4]), 8);
            }
            if kind == 2 && nsym == 2 && self.prev_pb < 24 {
                out = blend(squash(inputs[2]), 4);
            }
            if kind == 2 && nsym >= 3 && self.bool_run >= 1 {
                out = blend(squash(inputs[2]), 8);
            }
            if kind == 3 && inputs[4] >= -128 {
                out = pr;
            }
        }
        let a = (out >> 9) as u32;
        let b = (base_p >> 9) as u32;
        let c = (pr > base_p) as u32;
        let f = (k != 16) as u32;
        let g = (self.scan_i < 8) as u32;
        let l = node >> 8;
        let u = scan_plane_at(&self.plane, x + 1, y);
        let v = scan_plane_at(&self.plane, x, y + 1);
        let r = geo_r;
        let q = kind == 4 && !active;
        let mut pick: Option<(usize, u32)> = None;
        if root && r <= 4 { pick = Some((0, 2 * r + c)); }
        if root && r > 4 && x == 0 { pick = Some((1, 2 * tc + c)); }
        if root && r > 4 && x != 0 && y == 0 { pick = Some((2, 2 * x.min(15) + c)); }
        if root && r > 4 && x * y != 0 && m == 0 { pick = Some((3, 4 * tc + 2 * g + c)); }
        if root && r > 4 && x * y != 0 && m != 0 { pick = Some((4, 4 * tc + 2 * u32::from(u > v) + c)); }
        if inner && node == 2 { pick = Some((5, 2 * tc + c)); }
        if inner && node == 4 { pick = Some((6, 4 * geo_m.min(7) + 2 * c + f)); }
        if inner && node == 0x104 { pick = Some((7, 4 * tc + 2 * u32::from(m != 0) + c)); }
        if inner && node == 0x204 { pick = Some((8, 4 * m.min(7) + 2 * c + f)); }
        if active && self.scan_ext {
            pick = Some((9, 4 * (l & 3) + 2 * u32::from(node > 65535) + c));
        }
        if q && nsym == 3 { pick = Some((11, 4 * b + 2 * c + u32::from(node == 3))); }
        if q && nsym == 4 && node == 0x10004 {
            pick = Some((12, 4 * b + 2 * c + u32::from(self.z > 0)));
        }
        if q && nsym == 4 && node != 0x10004 {
            pick = Some((13, 4 * (l & 3) + 2 * c + u32::from(node == 2)));
        }
        if q && nsym == 5 { pick = Some((14, 4 * (node & 7) + 2 * c + f)); }
        if q && nsym == 6 {
            pick = Some((15, 4 * self.six.min(7) + 2 * c + u32::from(node == 6)));
        }
        if q && nsym == 7 { pick = Some((16, 4 * l + 2 * c + u32::from(node == 7))); }
        if q && nsym == 8 && l < 4 { pick = Some((17, 4 * l + 2 * c + f)); }
        if q && nsym >= 8 && !(nsym == 8 && l < 4) {
            let t = if nsym == 8 {
                4 * l + 2 * c + f
            } else {
                4 * (nsym - 9).min(3) + 2 * c + u32::from(node == nsym)
            };
            pick = Some((18, t));
        }
        if kind == 0 && self.bool_run == 0 {
            pick = Some((19, 4 * b + 2 * c + u32::from(self.prev_kind == 2)));
        }
        if kind == 0 && self.bool_run != 0 {
            pick = Some((20, 4 * self.bool_run.min(7) + 2 * c + (self.hist & 1)));
        }
        if sign {
            pick = Some((
                21,
                4 * (self.prev_entry & 7) + 2 * u32::from(self.scan_cursor == 0) + c,
            ));
        }
        if kind == 2 && nsym == 1 && !sign {
            pick = Some((
                22,
                4 * self.r4_q.min(7) + 2 * u32::from(self.prev_kind == 3) + c,
            ));
        }
        if kind == 2 && nsym > 1 {
            pick = Some((
                23,
                4 * node.min(7) + 2 * u32::from(node + 1 == nsym) + c,
            ));
        }
        if matches!(kind, 1 | 3) {
            pick = Some((
                24,
                4 * node.min(7) + 2 * u32::from(kind == 1) + c,
            ));
        }
        self.pending = (usize::MAX, 0);
        if let Some((j, t)) = pick {
            debug_assert!(t < 32);
            let i = 256 * j + (8 * t + a) as usize;
            self.pending = (i, out);
            let (s, hess) = self.cal[i];
            let warm = if j == 21 || j == 22 { 65536 } else { 4096 };
            if hess >= warm {
                let d = (4096 * s / (hess + 4096 * 32)).clamp(-3072, 3072);
                let p = i64::from(out);
                out = (out + ((p * (4096 - p) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
            }
        }
        // R23: error-variance adaptive shrink to 1/2.
        if kind < 5 {
            let v = self.r13_var[kind as usize];
            let extra = (v.saturating_sub(4_000_000) >> 10).clamp(0, 768) as i32;
            if extra > 0 {
                let t = stretch(out);
                let scaled = ((i64::from(t) * i64::from(4096 - extra)) >> 12) as i32;
                out = squash(scaled.clamp(-2047, 2047)).clamp(1, 4095);
            }
        }
        self.used = 0;
        let mut adj = 0i64;
        let mut put = |id: usize, i: u32, f: i32| {
            if self.bit_pos < 64 {
                return;
            }
            let f = f.clamp(-3, 3);
            if f == 0 {
                return;
            }
            let j = id - 1;
            let (s, n) = self.slope[j][i as usize];
            adj += i64::from(f) * (s / (n + 4096)).clamp(-192, 192);
            self.todo[self.used] = (j as u8, i as u8, f as i8);
            self.used += 1;
        };
        #[allow(non_snake_case)]
        let I = |x: u32| x as i32;
        #[allow(non_snake_case)]
        let B = |x: bool| u32::from(x);
        #[allow(non_snake_case)]
        let S = |x: bool| if x { 1i32 } else { -1 };
        let h8 = 2 * B(geo_m == 0) + B(end >= 128);
        if root {
            #[allow(non_snake_case)]
            let P = |dx: u32, dy: u32| scan_plane_at(&self.plane, x + dx, y + dy);
            let g = 4 * geo_side + 2 * B(geo_m == 0) + B(end >= 128);
            let (a2, b2, c2) = (P(2, 0), P(0, 2), P(1, 1));
            put(3, g, 2 * I(c2) - I(a2 + b2));
            put(5, g, I(P(3, 0) + P(0, 3)) - I(a2 + b2));
        }
        if root && r > 1 && r < 1023 {
            let t = |k: usize| I(u32::from(self.at[k] & 3));
            let k = r as usize;
            put(7, h8, 2 * t(k) - t(k - 1) - t(k + 1));
        }
        if active && self.scan_ext {
            let t = self.scan_list[self.scan_len.saturating_sub(2).min(1023)] & 7;
            if self.scan_len >= 2 {
                put(9, 2 * B(node > 65535) + B(m != 0), i32::from(t) - 2);
            }
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let loc = usize::from(en >> 3);
            let (sx, sy) = XY[loc.min(1023)];
            let g = 2 * B(sx == 0 || sy == 0) + B(en & 7 > 1);
            if self.scan_cursor > 0 {
                put(
                    17,
                    g,
                    S(self.signs12 & 1 != 0)
                        * S((self.prev_entry >> 3).abs_diff(loc as u32) == 1),
                );
            }
            if self.scan_cursor >= 2 {
                put(18, g, S(self.signs12 & 2 != 0) * S((sx ^ sy) & 1 != 0));
            }
            if self.scan_cursor >= 4 {
                put(19, g, I((self.signs12 & 15).count_ones()) - 2);
            }
        }
        if kind == 0 && self.bool_run > 0 {
            put(21, pb >> 2, (pbase12 - self.prevbool) / 256);
        }
        if kind == 0 {
            put(22, pb >> 2, I(u32::from(self.kind_hist[0].count_ones())) - 4);
        }
        if kind == 2 && nsym > 1 && nsym <= 24 && node + 1 < nsym {
            let word = self.lastword[nsym as usize];
            put(
                23,
                node.min(7),
                S((word >> node) & 1 != 0)
                    * S(((word >> (node + 1)) & 1) == (self.hist & 1)),
            );
        }
        out = (out + adj.clamp(-384, 384) as i32).clamp(1, 4095);
        let mut j14 = 80usize;
        if sign {
            j14 = usize::from(self.scan_list[self.scan_cursor] & 7)
                + 8 * usize::from(self.scan_cursor == 0);
        }
        if kind == 2 && nsym == 1 && !sign {
            j14 = 16 + 8 * usize::from(self.prev_kind == 3) + self.one_run as usize;
        }
        if kind == 0 {
            j14 = 48 + (pb >> 1) as usize;
        }
        if kind == 4 {
            j14 = 64
                + 4 * usize::from(active)
                + 8 * usize::from(nsym == 4)
                + 2 * usize::from(node > 65535)
                + usize::from(pr > base_p);
        }
        self.stash14 = (j14, out, base_p);
        if j14 < 80 && self.odds14[j14] > 768 {
            let a = squash(self.odds14[j14] - 768);
            out = ((4096 - a) * out + a * base_p + 2048) >> 12;
        }
        self.len15 = 0;
        let mut delta15 = 0i64;
        let mut learn = |id: usize, c: u32, f: i32| {
            let f = f.clamp(-3, 3);
            if f == 0 {
                return;
            }
            debug_assert!(c < 32);
            let ix = 32 * (id - 1) + c as usize;
            let (s, h) = self.score15[ix];
            self.jobs15[self.len15] = (ix as u16, f as i8);
            self.len15 += 1;
            if h < 65536 {
                return;
            }
            delta15 += i64::from(f) * (4096 * s / (h + (1 << 21))).clamp(-1024, 1024);
        };
        let class = if root {
            0
        } else if inner {
            1
        } else if active {
            2
        } else if kind == 4 {
            3
        } else if sign {
            4
        } else if kind == 2 && nsym == 1 {
            5
        } else if kind == 2 {
            6
        } else if kind == 0 {
            7
        } else {
            8
        };
        let axis = 2 * B(x == 0 || y == 0) + B(end >= 128);
        let p15 = i64::from(out);
        // R01 — Endpoint jump.
        if root && self.old_end15 != 0 {
            learn(1, axis, (end as i32 - self.old_end15 as i32) / 16);
        }
        // R02 — Previous support size.
        if root && self.old_len15 > 0 {
            learn(2, 2 * axis + B(m != 0), self.old_len15.ilog2() as i32 - 4);
        }
        // R05 — Open diagonal bridge.
        if root && y >= 2 {
            learn(
                5,
                2 * axis + B(m != 0),
                I(scan_plane_at(&self.plane, x + 2, y - 2))
                    - I(scan_diag_level(&self.plane, x, y)),
            );
        }
        if sign {
            let ent = self.scan_list[self.scan_cursor];
            let loc15 = usize::from(ent >> 3).min(1023);
            let tok15 = ent & 7;
            let (sx15, sy15) = XY[loc15];
            let pos = |i: usize| usize::from(self.scan_list[i] >> 3).min(1023);
            let px15 = XY[pos(self.scan_cursor.saturating_sub(1))].0;
            let xx = XY[pos(self.scan_cursor.saturating_sub(2))].0;
            let turn15 = (sx15 > px15) != (px15 > xx);
            let gap15 = pos(self.scan_cursor.saturating_sub(1)).abs_diff(loc15);
            let next15 = pos((self.scan_cursor + 1).min(self.scan_len - 1)).abs_diff(loc15);
            let sg15 = S(self.signs12 & 1 != 0);
            if sign && self.scan_cursor >= 2 {
                learn(
                    7,
                    4 * B(sx15 == 0 || sy15 == 0) + 2 * B(tok15 > 1) + B(gap15 == 1),
                    sg15 * S(self.signs12 & 2 != 0),
                );
            }
        }
        let lo15 = (node >> 8) & 255;
        let hi15 = node & 255;
        let valid15 = lo15 + 1 < hi15 && hi15 <= nsym && nsym <= 16;
        let mid15 = if node == 0x10004 { 1 } else { (lo15 + hi15) / 2 };
        let prev15 = u32::from(self.last_sym[nsym.min(16) as usize]);
        if valid15 && kind == 4 && !first14 {
            learn(
                11,
                2 * class + B(nsym == 4),
                I(hi15 + lo15) - 2 * I(mid15),
            );
        }
        if valid15 && kind == 4 && hi15 - lo15 > 2 {
            learn(
                13,
                4 * class + B(first14),
                (self.masses14[mid15 as usize] as i32
                    - self.masses14[(mid15 - 1) as usize] as i32)
                    / 2048,
            );
        }
        if valid15 && kind == 4 && first14 {
            learn(14, nsym, self.last15[nsym as usize] / 512);
        }
        if valid15
            && kind == 4
            && !first14
            && prev15 < nsym
            && (prev15 < lo15 || prev15 >= hi15)
        {
            learn(15, 4 * class + B(nsym == 4), S(prev15 >= hi15));
        }
        if true {
            learn(16, class, (self.lag15[ki] - self.acc15[ki] / 16) / 512);
        }
        if true {
            learn(17, class, self.run15[ki] / 2);
        }
        if kind == 4 && !first14 {
            learn(19, 4 * class + B(nsym == 4), self.debt15 / 512);
        }
        if match_pos.is_some() {
            learn(20, class, S(inputs[9] > 0) * S(self.hist & 1 != 0));
        }
        if j14 < 80 && self.odds14[j14] > 768 {
            learn(21, class, (out - self.stash14.1) / 64);
        }
        if true {
            learn(
                22,
                class,
                (pr - base_p).signum() * ((pr - base_p).abs() / 512).pow(2),
            );
        }
        if true {
            learn(23, class, (self.stash14.1 - h) / 64);
        }
        if true {
            learn(
                24,
                class,
                ((out - 2048) / 128) * (4 - (out - 2048).abs() / 512) / 4,
            );
        }
        if true {
            learn(25, class, ((out - 2048).abs() - 1536).max(0) / 128);
        }
        let d15 = delta15.clamp(-1536, 1536);
        out = (out + rounddiv(p15 * (4096 - p15) * d15, 1 << 24) as i32).clamp(1, 4095);
        self.n16 = 0;
        let mut sum16 = 0i64;
        let mut center = |id: usize, raw: i32| {
            let i = (id - 1) * 9 + class as usize;
            let a = &mut self.mean16[4 * i + (out as usize >> 10)];
            let diff = raw.clamp(-1024, 1024) - *a / 128;
            *a += diff;
            let f = (diff / 96).clamp(-6, 6);
            if f == 0 {
                return;
            }
            self.list16[self.n16] = (i as u8, f as i8);
            self.n16 += 1;
            let (s, h) = self.fit16[i];
            if self.bit_pos >= 32768 && h >= 1 << 19 {
                sum16 += i64::from(f) * (4096 * s / (h + (1 << 23))).clamp(-384, 384);
            }
        };
        if root {
            center(1, I(r) * 2 - I(end));
        }
        if root {
            center(
                2,
                I(self.scan_len.min(1024) as u32) * 32 - I(self.scan_i.min(1024)) * 4,
            );
        }
        if active {
            let entry = self.at[r as usize];
            center(
                5,
                I((entry & 0x55).count_ones()) * 256 - I((entry & 0xaa).count_ones()) * 256,
            );
        }
        let xx = |i: usize| inputs[i];
        let w16 = |i: u32| self.masses14[i as usize] as i32;
        if kind == 4 {
            center(6, xx(19) - xx(27));
        }
        if kind == 4 {
            center(7, xx(21) - xx(13));
        }
        if kind == 4 && nsym != 4 {
            center(8, xx(28) - xx(29));
        }
        if active {
            center(9, xx(14) - xx(26));
        }
        if active {
            center(10, xx(38) - xx(37));
        }
        if valid15 && kind == 4 && hi15 - lo15 >= 3 {
            center(11, (w16(hi15 - 1) - w16(lo15)) / 16);
        }
        if valid15 && kind == 4 && lo15 > 0 {
            center(12, w16(lo15 - 1) / 16);
        }
        if valid15 && kind == 4 && prev15 < nsym {
            center(14, S(prev15 >= mid15) * (w16(prev15) / 16));
        }
        if valid15 && kind == 4 {
            center(
                15,
                128 * (i32::from(self.sym_active_counts[mid15 as usize])
                    - i32::from(self.sym_active_counts[(mid15 - 1) as usize])),
            );
        }
        if sign {
            center(16, xx(17) - xx(31));
        }
        if kind == 0 {
            center(17, xx(32) - xx(33));
        }
        if kind == 2 && nsym > 1 {
            center(18, xx(34) - xx(2));
        }
        if kind == 3 {
            center(20, xx(1) - xx(4));
        }
        if true {
            center(21, ((dot >> 16) as i32).clamp(-2048, 2048) - stretch(h));
        }
        if kind == 4 {
            center(22, ((i64::from(self.gain[pb as usize]) * i64::from(x0)) >> 13) as i32);
        }
        if true {
            center(24, ((i64::from(self.shared[ki][0]) * i64::from(x0)) >> 14) as i32);
        }
        if true {
            center(25, xx(3) - stretch(pr));
        }
        let p16 = i64::from(out);
        out = (out
            + rounddiv(
                p16 * (4096 - p16) * sum16.clamp(-1536, 1536),
                1 << 24,
            ) as i32)
            .clamp(1, 4095);
        // P17: (j,raw) from exactly one route below, default (0usize,0i32).
        let (j, raw) = if root && r <= 4 {
            (1usize, 256 * I(r) - 640)
        } else if root && r > 4 && x == 0 {
            (2usize, 128 * I(y) - 1024)
        } else if root && r > 4 && x > 0 && y == 0 {
            (3usize, 128 * I(x) - 1024)
        } else if root && r > 4 && x * y != 0 && m == 0 {
            (4usize, 128 * I(z.min(16)) - 512)
        } else if root && r > 4 && x * y != 0 && m != 0 {
            (5usize, 256 * I(u * v) - 256 * I(u + v))
        } else if inner && node == 2 {
            (6usize, 256 * I(tc & 1) - 128)
        } else if inner && node == 4 {
            (7usize, 128 * I((x + y).min(16)) - 768)
        } else if inner && node == 0x104 {
            (8usize, 256 * I(u.max(v)) - 256)
        } else if inner && node == 0x204 {
            (9usize, 128 * I(m) - 384)
        } else if active && self.scan_ext {
            (10usize, 256 * I(self.scan_len.min(8) as u32) - 512)
        } else if kind == 4 && !active {
            if nsym == 2 || nsym == 3 {
                (11usize, 128 * I(end.max(1).ilog2()) - 640)
            } else if nsym == 4 {
                (12usize, 128 * I((self.gaps & 31).min(12)) - 384)
            } else if nsym == 5 || nsym == 6 {
                (13usize, 256 * I(self.six.min(6)) - 512)
            } else if nsym == 7 || nsym == 8 {
                (14usize, 256 * I(self.bool_run.min(6)) - 256)
            } else if nsym >= 9 {
                (15usize, 128 * I(mid15) - 512)
            } else {
                (0usize, 0i32)
            }
        } else if sign {
            let en = self.scan_list[self.scan_cursor];
            let loc = usize::from(en >> 3).min(1023);
            let (a, b) = XY[loc];
            let sh = self.sign_hist[loc];
            let k0 = self.scan_cursor;
            if k0 == 0 {
                (16usize, 256 * S(sh & 1 != 0))
            } else if k0 > 0 && a == 0 {
                (17usize, 256 * S(self.signs12 & 1 != 0) * S(b & 1 != 0))
            } else if k0 > 0 && a != 0 && b == 0 {
                (18usize, 256 * S(self.signs12 & 1 != 0) * S(a & 1 != 0))
            } else if k0 > 0 && a != 0 && b != 0 && en & 7 == 1 {
                (19usize, 128 * (I((sh & 255).count_ones()) - 4))
            } else if k0 > 0 && a != 0 && b != 0 && en & 7 != 1 {
                (20usize, 256 * S(sh & 1 != 0) * S(sh & 2 != 0))
            } else {
                (0usize, 0i32)
            }
        } else if kind == 0 && self.bool_run > 0 {
            (22usize, 128 * I(self.bool_run.min(12)) - 512)
        } else if kind == 2 && nsym == 1 && !sign {
            (23usize, 256 * I(self.r4_q.min(6)) - 256)
        } else if kind == 3 && nsym <= 24 && node < nsym {
            (25usize, 128 * (I(self.uq14[nsym as usize]) - I(node)))
        } else {
            (0usize, 0i32)
        };
        let f = i64::from(((base_p - out) / 64).clamp(-16, 16));
        let g = i64::from((raw / 64).clamp(-16, 16));
        self.job17 = (j, f, g, out);
        if j != 0 && self.bit_pos >= 32768 {
            let [a, b, c, s, t] = self.fit17[j];
            let (a, c) = (a + (1 << 25), c + (1 << 25));
            let det = (a * c - b * b) >> 12;
            let d = (f * ((s * c - t * b) / det).clamp(-512, 512)
                + g * ((t * a - s * b) / det).clamp(-512, 512))
                .clamp(-2048, 2048);
            let p = i64::from(out);
            out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095);
        }
        // P19: (id,features) from exactly one route below, default (0,[0;8]).
        self.task19 = (0, [0; 8]);
        let a19 = x * y != 0;
        let z19 = u + v == 0;
        let q19 = kind == 4 && !active;
        let b19 = self.bool_run == 0;
        let (id19, ta19, tb19, tc19) = if root && !a19 {
            (1usize, 35usize, 37usize, 5usize)
        } else if root && a19 && m == 0 {
            (2usize, 36usize, 38usize, 19usize)
        } else if root && a19 && z19 && m != 0 {
            (3usize, 35usize, 36usize, 26usize)
        } else if root && a19 && !z19 && u * v == 0 {
            (4usize, 35usize, 38usize, 5usize)
        } else if root && a19 && u * v != 0 {
            (5usize, 36usize, 37usize, 14usize)
        } else if inner && node == 2 {
            (6usize, 38usize, 36usize, 3usize)
        } else if inner && node == 4 {
            (7usize, 38usize, 5usize, 35usize)
        } else if inner && node == 0x104 {
            (8usize, 38usize, 36usize, 10usize)
        } else if inner && node == 0x204 {
            (9usize, 37usize, 35usize, 3usize)
        } else if active && self.scan_ext {
            (10usize, 3usize, 5usize, 19usize)
        } else if q19 && nsym == 2 {
            (11usize, 8usize, 12usize, 27usize)
        } else if q19 && nsym == 3 {
            (12usize, 3usize, 5usize, 19usize)
        } else if q19 && nsym == 4 {
            (13usize, 10usize, 18usize, 26usize)
        } else if q19 && (nsym == 5 || nsym == 6) {
            (14usize, 5usize, 18usize, 27usize)
        } else if q19 && nsym >= 7 {
            (15usize, 10usize, 19usize, 28usize)
        } else if sign {
            let en = self.scan_list[self.scan_cursor.min(1023)];
            let loc = usize::from(en >> 3).min(1023);
            let (sx, sy) = XY[loc];
            let l = loc != 0;
            let f0 = self.scan_cursor == 0;
            let d = sx == 0 || sy == 0;
            let t = en & 7 == 1;
            if !l {
                (16usize, 17usize, 24usize, 4usize)
            } else if f0 {
                (17usize, 17usize, 24usize, 2usize)
            } else if d {
                (18usize, 17usize, 24usize, 5usize)
            } else if t {
                (19usize, 17usize, 24usize, 6usize)
            } else {
                (0usize, 0usize, 0usize, 0usize)
            }
        } else if kind == 0 && b19 {
            (21usize, 32usize, 33usize, 5usize)
        } else if kind == 0 && !b19 {
            (22usize, 32usize, 33usize, 6usize)
        } else if kind == 2 && nsym == 1 && !sign {
            (23usize, 2usize, 4usize, 6usize)
        } else if kind == 2 && nsym > 1 {
            (24usize, 2usize, 34usize, 5usize)
        } else if kind == 3 {
            (25usize, 1usize, 4usize, 5usize)
        } else {
            (0usize, 0usize, 0usize, 0usize)
        };
        if id19 != 0 {
            let f = [
                8,
                (out - 2048) / 128,
                ((base_p - out) / 32).clamp(-16, 16),
                ((pr - out) / 32).clamp(-16, 16),
                ((h - out) / 16).clamp(-16, 16),
                inputs[ta19] / 48,
                inputs[tb19] / 48,
                inputs[tc19] / 48,
            ];
            self.task19 = (id19, f);
            if self.bit_pos >= 32768 {
                let mut t = 0i64;
                for i in 0..8 {
                    t += self.w19[id19][i] * i64::from(f[i]);
                }
                let d = rounddiv(t, 1 << 19).clamp(-2048, 2048);
                let p = i64::from(out);
                out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32)
                    .clamp(1, 4095);
            }
        }
        // P20: learned out-of-sample votes from selected context families.
        self.p20 = out;
        self.len20 = 0;
        let mut sum20 = 0i64;
        let mut emit = |j: usize, key: u32, s: i32| {
            if s == 0 {
                return;
            }
            let i = (j - 1) * 512 + (key as usize & 511);
            let (a, b) = self.cell20[i];
            let d = (4096 * a / (b + 131072)).clamp(-2048, 2048) * i64::from(s);
            let (t, w) = self.meta20[j - 1];
            sum20 += d * (t * 256 / (w + (1 << 39))).clamp(0, 192);
            self.work20[self.len20] = (i, i64::from(s), d);
            self.len20 += 1;
        };
        let H = self.hits20;
        let C = H.count_ones();
        let E = self.ext20;
        let L = self.scan_len.min(7) as u32;
        if root {
            emit(
                1,
                16 * self.rows20[x as usize].min(15) + self.cols20[y as usize].min(15),
                1,
            );
        }
        if root {
            emit(2, 32 * (x + y).min(15) + C.min(31), 1);
        }
        if root {
            emit(3, 64 * (x + y).min(7) + 8 * x.min(7) + y.min(7), 1);
        }
        if root {
            emit(4, 64 * m.min(7) + 8 * E.min(7) + L, 1);
        }
        if root {
            emit(5, 64 * tc + 8 * (H & 7) + ((H >> 3) & 7), 1);
        }
        let pxy20 = scan_plane_at(&self.plane, x + 1, y + 1);
        let diag20 = scan_diag_level(&self.plane, x, y);
        let masses20 = self.masses14;
        let cnt20 = self.hits20.count_ones();
        let at20 = u32::from(self.at[r as usize]);
        if root {
            emit(6, 64 * (x + y).min(7) + 16 * u + 4 * v + pxy20, 1);
        }
        if root {
            emit(7, 64 * geo_side + 16 * diag20 + 4 * u + v, 1);
        }
        if root {
            emit(8, 16 * end.max(1).ilog2() + ((32 * r) / (end + 1)).min(15), 1);
        }
        if root {
            emit(9, 16 * pb + (masses20[3] >> 9).min(15), 1);
        }
        if root {
            emit(10, 16 * (at20 & 15) + cnt20.min(15), 1);
        }
        if inner || (active && self.scan_ext) {
            let j: u32 = match node {
                2 => 0,
                4 => 1,
                0x104 => 2,
                0x204 => 3,
                _ => 4,
            };
            emit(11, 64 * j + 8 * x.min(7) + y.min(7), 1);
            let P = scan_plane_at(&self.plane, x + 1, y + 1);
            emit(12, 64 * j + 16 * u + 4 * v + P, 1);
            let H = self.hits20;
            let C = H.count_ones();
            let E = self.ext20;
            emit(13, 64 * j + 8 * E.min(7) + C.min(7), 1);
            let A = u32::from(self.at[r as usize]);
            emit(14, 64 * j + 8 * tc + (A & 7), 1);
            emit(15, 64 * j + 32 * B(self.scan_ext) + pb, 1);
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let loc = usize::from(en >> 3).min(1023);
            let (a, b) = XY[loc];
            let (a, b) = (a as usize, b as usize);
            let at = |i: usize, k: usize| if i < 32 && k < 32 { self.sig20[32 * i + k] } else { 0 };
            let g = 4 * B(en & 7 > 1) + 2 * B(a == 0) + B(b == 0);
            let tok = u32::from(en & 7);
            emit(16, 8 * g + tok, at(a + 1, b));
            emit(17, 8 * g + tok, at(a, b + 1));
            emit(18, 8 * g + tok, if b > 0 { at(a + 1, b - 1) } else { 0 });
            emit(19, 64 * g + 8 * (a.min(7) as u32) + b.min(7) as u32, 1);
            if self.scan_cursor > 0 {
                emit(
                    20,
                    64 * g + 8 * (self.prev_entry & 7) + tok,
                    S(self.signs12 & 1 != 0),
                );
            }
        }
        #[allow(non_snake_case)]
        let M = self.masses14;
        let sk = mix_hash(nsym, node);
        if q && nsym >= 2 {
            emit(21, 32 * (nsym - 2) + 2 * self.last_n.min(15) + B(first14), 1);
        }
        if q {
            emit(22, mix_hash(sk, (M[0] >> 10) + 32 * (M[1] >> 11)), 1);
        }
        if kind == 0 {
            emit(23, 16 * pb + 4 * self.bool_run.min(3) + (self.typed_calls & 3), 1);
        }
        if kind == 3 {
            emit(
                25,
                64 * node.min(7) + 8 * self.last_sign_tok.min(7) + (self.prev_entry >> 3).min(7),
                1,
            );
        }
        if self.bit_pos >= 32768 {
            let p = i64::from(out);
            let d = rounddiv(sum20, 256).clamp(-2048, 2048);
            out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095);
        }
        // P21: spatial feature slopes trained against final error.
        self.n21 = 0;
        self.pos21 = 1024;
        let mut total21 = 0i64;
        let mut add21 = |id: usize, k: u32, f: i32| {
            if f == 0 {
                return;
            }
            let i = (id - 1) * 16 + k as usize;
            let f = i64::from(f.clamp(-8, 8));
            let (a, b) = self.fit21[i];
            total21 += (4096 * a * f / (b + (1 << 24))).clamp(-1024, 1024);
            self.jobs21[self.n21] = (i, f);
            self.n21 += 1;
        };
        if root || inner {
            let t = r.saturating_sub(1) as usize;
            let l = |i: i32, j: i32| scan_plane_off(&self.plane, x as i32 + i, y as i32 + j) as i32;
            let back = |d: usize| {
                let (a, b) = XY[(t + d).min(1023)];
                if t + d > 1023 {
                    0
                } else {
                    self.plane[32 * a as usize + b as usize] as i32
                }
            };
            let g = 4 * B(x * y == 0) + 2 * B(u + v > 0) + B(base_p >= 2048);
            let j = 2 * match node {
                2 => 0,
                4 => 1,
                0x104 => 2,
                0x204 => 3,
                _ => 4,
            } + B(x * y == 0);
            let er = |i: u32, j: u32| {
                if i < 32 && j < 32 {
                    i32::from(self.err21[(32 * i + j) as usize]) / 512
                } else {
                    0
                }
            };
            if root {
                self.pos21 = 32 * x as usize + y as usize;
                add21(1, g, 3 * (l(2, -1) + l(-1, 2)));
                add21(2, g, 3 * (l(3, 0) + l(0, 3)));
                add21(3, g, 3 * (l(2, -2) + l(3, -3)));
                add21(4, g, 2 * (l(1, 2) + l(2, 1) + l(2, 2)));
                add21(5, g, 2 * (l(2, 0) - l(0, 2)) * S(x > y));
                if (10..32).contains(&end) {
                    add21(6, g, 4 * back(4));
                }
                if (36..128).contains(&end) {
                    add21(7, g, 4 * back(8));
                }
                if (136..512).contains(&end) {
                    add21(8, g, 4 * back(16));
                }
                add21(21, g, er(x + 1, y) + er(x, y + 1));
                add21(22, g, if y > 0 { er(x + 1, y - 1) } else { 0 });
                add21(23, g, er(x + 1, y + 1) + er(x + 2, y) + er(x, y + 2));
            }
            if inner {
                add21(12, j, 2 * (l(3, 0) + l(0, 3) + l(2, 0) + l(0, 2)));
                add21(14, j, 2 * (l(1, 2) + l(2, 1) + l(2, 2)));
                add21(15, j, 2 * (back(4) + back(8) + back(16)));
                add21(24, j, i32::from(self.err21[(32 * x + y) as usize]) / 512);
            }
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let (a, b) = XY[usize::from(en >> 3).min(1023)];
            let g = 4 * B(en & 7 > 1) + 2 * B(a == 0) + B(b == 0);
            let s = |i: i32, j: i32| {
                let (i, j) = (i + i32::from(a), j + i32::from(b));
                if (0..32).contains(&i) && (0..32).contains(&j) {
                    self.sig20[(32 * i + j) as usize]
                } else {
                    0
                }
            };
            add21(16, g, 6 * s(2, 0));
            add21(17, g, 6 * s(0, 2));
            add21(19, g, 6 * s(2, -2));
            add21(20, g, 4 * (s(2, -1) + s(-1, 2)));
            add21(25, g, 6 * s(1, 0) * s(0, 1) * s(1, 1));
        }
        if self.bit_pos >= 32768 {
            let p = i64::from(out);
            let d = rounddiv(total21, 2).clamp(-2048, 2048);
            out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095);
        }
        // P22: spatial and shape feature slopes trained from final error.
        self.n22 = 0;
        let mut sum22 = 0i64;
        let mut add22 = |id: usize, k: u32, f: i32| {
            if f == 0 {
                return;
            }
            let i = (id - 1) * 16 + k as usize;
            let f = i64::from(f.clamp(-8, 8));
            let (a, b) = self.fit22[i];
            sum22 += (4096 * a * f / (b + (1 << 25))).clamp(-1024, 1024);
            self.jobs22[self.n22] = (i, f);
            self.n22 += 1;
        };
        if root || inner {
            let O = |i: u32, j: u32| scan_plane_at(&self.prev22, i, j) as i32;
            let o = O(x, y);
            if root {
                let g = 4 * B(x * y == 0) + 2 * B(m > 0) + B(end >= 64);
                add22(1, g, 4 * o);
                add22(2, g, 2 * (O(x + 1, y) + O(x, y + 1) + O(x + 1, y + 1)));
                add22(3, g, 4 * (o - O(y, x)));
                add22(4, g, 4 * o * S((self.hits20 & 7).count_ones() >= 2));
            }
            if inner {
                let j = 2 * match node {
                    2 => 0,
                    4 => 1,
                    0x104 => 2,
                    0x204 => 3,
                    _ => 4,
                } + B(x * y == 0);
                add22(5, j, 4 * o);
            }
        }
        let [n, hx, hy, heavy, odd, level] = self.mom22;
        if n > 0 && root {
            let g = 4 * B(x * y == 0) + 2 * B(m > 0) + B(end >= 64);
            add22(6, g, 8 * (hx - hy) * S(x > y) / n);
            add22(7, g, 16 * heavy / n - 4);
            add22(8, g, 8 * odd * S((x + y) & 1 != 0) / n);
            add22(9, g, 4 * level / n - 6);
        }
        if n > 0 && inner {
            let j = 2 * match node {
                2 => 0,
                4 => 1,
                0x104 => 2,
                0x204 => 3,
                _ => 4,
            } + B(x * y == 0);
            add22(10, j, 8 * level / n - 12);
        }
        let w22 = I(self.masses14[0]) / 8;
        let prior22 = &self.prior22;
        let f22 = |i: i32, j: i32| -> i32 {
            if i < 0 || i >= 32 || j < 0 || j >= 32 {
                return 0;
            }
            let v = i32::from(prior22[(32 * i + j) as usize]);
            if v == 0 {
                0
            } else {
                (v - w22) / 128
            }
        };
        if root || inner {
            let g = 4 * B(x * y == 0) + 2 * B(m > 0) + B(end >= 64);
            let j = 2 * match node {
                2 => 0,
                4 => 1,
                0x104 => 2,
                0x204 => 3,
                _ => 4,
            } + B(x * y == 0);
            if root {
                add22(11, g, f22(I(x) + 1, I(y)) + f22(I(x), I(y) + 1));
                add22(12, g, f22(I(x) + 1, I(y)) - f22(I(x), I(y) + 1));
            }
            if root && y > 0 {
                add22(13, g, f22(I(x) + 1, I(y) - 1));
            }
            if root {
                add22(
                    14,
                    g,
                    f22(I(x) + 2, I(y))
                        + f22(I(x), I(y) + 2)
                        + f22(I(x) + 1, I(y) + 1),
                );
            }
            if inner {
                add22(15, j, f22(I(x) + 1, I(y)) + f22(I(x), I(y) + 1));
            }
        }
        let ma = I(self.masses14[1]);
        let mb = I(self.masses14[2]);
        let mc = I(self.masses14[3]);
        if root {
            let g = 4 * B(x * y == 0) + 2 * B(m > 0) + B(end >= 64);
            add22(16, g, (ma * mc - mb * mb) / 1048576);
            add22(17, g, 16 * mc / (ma + mb + mc).max(1) - 4);
            add22(18, g, (I(u) - I(v)) * S(ma > 2 * mb) * 3);
        }
        if inner {
            let j = 2 * match node {
                2 => 0,
                4 => 1,
                0x104 => 2,
                0x204 => 3,
                _ => 4,
            } + B(x * y == 0);
            add22(19, j, (w22 - 2048) * S(m > 0) / 256);
            add22(20, j, ((mc - mb) / 512) * S(tc & 4 != 0));
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let (a, b) = XY[usize::from(en >> 3).min(1023)];
            let (a, b) = (i32::from(a), i32::from(b));
            let k = 4 * B(en & 7 > 1) + 2 * B(a == 0) + B(b == 0);
            let l = |i: i32, j: i32| scan_plane_off(&self.plane, a + i, b + j) as i32;
            let t = |i: i32, j: i32| {
                let (i, j) = (a + i, b + j);
                if (0..32).contains(&i) && (0..32).contains(&j) {
                    self.sig20[(32 * i + j) as usize]
                } else {
                    0
                }
            };
            add22(21, k, 3 * t(1, 0) * (l(-1, 0) - 1));
            add22(22, k, 3 * t(0, 1) * (l(0, -1) - 1));
            add22(24, k, 2 * self.signs22[(2 * (a & 1) + (b & 1)) as usize]);
        }
        if self.bit_pos >= 32768 {
            let p = i64::from(out);
            let d = rounddiv(sum22, 2).clamp(-2048, 2048);
            out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095);
        }
        // P23: routed signed-error residual slopes trained from final error.
        self.n23 = 0;
        let mut sum23 = 0i64;
        let mut add23 = |id: usize, k: u32, f: i32| {
            if f == 0 {
                return;
            }
            let i = (id - 1) * 16 + k as usize;
            let f = i64::from(f.clamp(-8, 8));
            let (a, b) = self.fit23[i];
            sum23 += (4096 * a * f / (b + (1 << 25))).clamp(-1024, 1024);
            self.jobs23[self.n23] = (i, f);
            self.n23 += 1;
        };
        let g23 = 4 * B(x * y == 0) + 2 * B(m > 0) + B(end >= 64);
        let j23 = 2 * match node {
            2 => 0,
            4 => 1,
            0x104 => 2,
            0x204 => 3,
            _ => 4,
        } + B(x * y == 0);
        if root || inner {
            let a = I(scan_plane_at(&self.plane, y, x + 1));
            let b = I(scan_plane_at(&self.plane, y + 1, x));
            let k = 2 * g23 + ((x + y) & 1);
            if root {
                add23(1, k, 3 * (a + b - I(u + v)));
                add23(2, k, 4 * (a - b));
            } else {
                add23(5, j23, 3 * (a + b - I(u + v)));
            }
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let (a, b) = XY[usize::from(en >> 3).min(1023)];
            let (a, b) = (i32::from(a), i32::from(b));
            let k = 8 * B(en & 7 > 1) + 4 * B(a == 0) + 2 * B(b == 0) + B((a + b) & 1 != 0);
            let t = |i: i32, j: i32| {
                if (0..32).contains(&i) && (0..32).contains(&j) {
                    self.sig20[(32 * i + j) as usize]
                } else {
                    0
                }
            };
            let l = t(b, a + 1);
            let h = t(b + 1, a);
            add23(6, k, 6 * l);
            add23(7, k, 6 * h);
        }
        if (root || inner) && r > 0 {
            let axis = |mask: u32, p: u32| (mask >> p).trailing_zeros().min(9) as i32;
            let dx = axis(self.ry23[y as usize], x);
            let dy = axis(self.rx23[x as usize], y);
            let nx = 9 - dx;
            let ny = 9 - dy;
            if root {
                add23(11, g23, nx.min(ny));
                add23(13, g23, 2 * (nx.max(ny) - 4) * S(x + y >= 8));
                add23(14, g23, 6 * I(B(dx == dy && dx < 9)));
            } else {
                add23(15, j23, nx + ny - 8);
            }
        }
        let rr = &self.res23;
        let bk = &self.bank23;
        if root {
            add23(16, g23, (rr[0] - rr[1]) * S(x > y) / 1024);
            add23(17, g23, rr[2] / 1024);
            add23(18, g23, (bk[0] + bk[1]) / 2048);
        }
        if inner {
            add23(19, j23, (rr[0] + rr[1]) / 1024);
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            add23(20, 2 * B(en & 7 > 1) + B(self.scan_cursor == 0), bk[4] / 1024);
        }
        if (root || inner) && self.count23 > 0 {
            let n = self.count23;
            let d = |i: usize| (I(self.masses14[i]) / 8 - self.shape23[i] / n) / 128;
            if root {
                add23(21, g23, d(0));
                add23(22, g23, d(1) - d(2) - d(3));
                add23(24, g23, (self.last23 - self.shape23[0] / n) / 128);
            }
        }
        if self.bit_pos >= 32768 {
            let p = i64::from(out);
            let d = rounddiv(sum23, 2).clamp(-2048, 2048);
            out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095);
        }
        // P24: stride, sign, persistent error, diagonal and extension slopes.
        self.n24 = 0;
        let mut sum24 = 0i64;
        let mut add24 = |id: usize, k: u32, f: i32| {
            if f == 0 {
                return;
            }
            let i = 16 * (id - 1) + k as usize;
            let f = i64::from(f.clamp(-8, 8));
            let (a, b) = self.fit24[i];
            sum24 += (4096 * a * f / (b + (1 << 25))).clamp(-1024, 1024);
            self.jobs24[self.n24] = (i, f);
            self.n24 += 1;
        };
        let g23 = 4 * B(x * y == 0) + 2 * B(m > 0) + B(end >= 64);
        let j23 = 2 * match node {
            2 => 0,
            4 => 1,
            0x104 => 2,
            0x204 => 3,
            _ => 4,
        } + B(x * y == 0);
        let stride24 = match end {
            0..=15 => 4usize,
            16..=63 => 8,
            64..=255 => 16,
            _ => 32,
        };
        if (root || inner) && r > 0 {
            let t = (r - 1) as usize;
            let w = stride24;
            let l = |i: usize| {
                if i < 1024 {
                    let (a, b) = XY[i];
                    I(scan_plane_at(&self.plane, a.into(), b.into()))
                } else {
                    0
                }
            };
            let left = if t % w > 0 { l(t + w - 1) } else { 0 };
            let right = if t % w + 1 < w { l(t + w + 1) } else { 0 };
            let k = 4 * B(t % w == 0) + 2 * B(t % w + 1 == w) + B(m > 0) + 8 * B(w >= 16);
            if root {
                add24(1, k, 3 * (left + right));
                add24(2, k, 4 * (left - right));
            }
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let t = usize::from(en >> 3).min(1023);
            let w = stride24;
            let s = |i: usize| {
                if i < 1024 {
                    let (a, b) = XY[i];
                    self.sig20[32 * a as usize + b as usize]
                } else {
                    0
                }
            };
            let k = 8 * B(en & 7 > 1) + 4 * B(w >= 16) + 2 * B(t % w == 0) + B(t < w);
            add24(6, k, 6 * s(t + w));
            add24(7, k, 6 * s(t + 2 * w));
            if t % w > 0 {
                add24(8, k, 6 * s(t + w - 1));
            }
            if t % w + 1 < w {
                add24(9, k, 6 * s(t + w + 1));
            }
            if t % w + 1 < w {
                add24(10, k, 6 * s(t + 1) * s(t + w) * s(t + w + 1));
            }
        }
        if root || inner {
            let i = (32 * x + y) as usize;
            if root {
                add24(11, g23, self.occ24[i] / 1024);
                add24(12, g23, self.mag24[i] / 1024);
            } else {
                add24(13, j23, self.occ24[i] / 1024);
                add24(14, j23, self.mag24[i] / 1024);
            }
        }
        if root || inner {
            let d = (x + y) as usize;
            let [a, b, c] = [self.diag24[d], self.diag24[d + 1], self.diag24[d + 2]];
            let k = 2 * g23 + B(x > y);
            if root {
                add24(16, k, 2 * a);
                add24(17, k, 2 * (b - c));
                add24(18, k, 2 * (b + c - I(m)));
            } else {
                add24(20, j23, 2 * (a + b - c));
            }
        }
        if root || inner {
            let l = |a, b| I(scan_plane_at(&self.extra24, a, b));
            let a = l(x + 1, y);
            let b = l(x, y + 1);
            let c = l(x + 1, y + 1) + l(x + 2, y) + l(x, y + 2);
            if root {
                add24(21, g23, 4 * (a + b));
                add24(22, g23, 3 * c);
                add24(23, g23, 4 * I(scan_diag_level(&self.extra24, x, y)));
            } else {
                add24(24, j23, 3 * (a + b + c));
            }
        }
        if sign {
            let en = self.scan_list[self.scan_cursor];
            let (a, b) = XY[usize::from(en >> 3).min(1023)];
            let i = 32 * a as usize + b as usize;
            let f = |i: usize| self.sig20[i] * i32::from(self.extra24[i]);
            let h = if a < 31 { f(i + 32) } else { 0 };
            let v = if b < 31 { f(i + 1) } else { 0 };
            add24(25, 2 * B(en & 7 > 1) + B(a > b), 3 * (h + v));
        }
        if self.bit_pos >= 32768 {
            let p = i64::from(out);
            let d = rounddiv(sum24, 2).clamp(-2048, 2048);
            out = (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095);
        }
        let final_p = out;
        let pred = Prediction {
            pr,
            final_p,
            share,
            base_p,
            sel,
            kind,
            nsym,
            node,
            pb,
            idxs,
            inputs,
            suffix_idx,
            extra,
            extra2,
            scan_idxs,
            node_tc_idx,
            scan_sign_loc,
            match_pos,
        };
        #[cfg(test)]
        self.trace.push(pred);
        pred
    }

    #[inline]
    fn update(&mut self, bit: u32, pred: &Prediction) {
        let (j14, o, t) = self.stash14;
        if j14 < 80 {
            let f = |p: i32| if bit == 1 { p } else { 4096 - p };
            let a = &mut self.odds14[j14];
            *a = (*a + stretch(((4096 * f(t)) / (f(t) + f(o))).clamp(1, 4095)))
                .clamp(-1536, 1536);
        }
        let (i, p) = self.pending;
        if i != usize::MAX {
            let p = i64::from(p);
            let (s, h) = &mut self.cal[i];
            *s += 4096 * i64::from(bit) - p;
            *h += (p * (4096 - p) + 2048) >> 12;
            if *h >= 1 << 26 { *h /= 2; *s /= 2; }
        }
        for &(j, i, f) in &self.todo[..self.used] {
            let (s, n) = &mut self.slope[j as usize][i as usize];
            let f = i64::from(f);
            *s += f * (4096 * i64::from(bit) - i64::from(pred.final_p));
            *n += f * f;
            if *n >= 262144 { *s /= 2; *n /= 2; }
        }
        self.used = 0;
        let err13 = i64::from(bit) * 4096 - i64::from(pred.final_p);
        {
            let v = &mut self.r13_var[pred.kind.min(4) as usize];
            *v = ((*v * 7 + err13 * err13) / 8).clamp(0, 1 << 24);
        }
        let mut m = self.r13_cur_mask;
        self.r13_cur_mask = 0;
        while m != 0 {
            let slot = m.trailing_zeros() as usize;
            m &= m - 1;
            let idx = self.r13_cur_idxs[slot];
            if idx != u32::MAX {
                self.r13cts[slot].update_premasked(idx as usize, bit);
            }
        }
        let p15 = i64::from(pred.final_p);
        let e15 = 4096 * i64::from(bit) - p15;
        let h15 = (p15 * (4096 - p15) + 2048) >> 12;
        for &(ix, f) in &self.jobs15[..self.len15] {
            let (s, h) = &mut self.score15[ix as usize];
            let f = i64::from(f);
            *s += f * e15;
            *h += f * f * h15;
            if *h >= 1 << 28 {
                *s /= 2;
                *h /= 2;
            }
        }
        self.len15 = 0;
        for &(i, f) in &self.list16[..self.n16] {
            let (s, h) = &mut self.fit16[i as usize];
            let f = i64::from(f);
            *s += f * e15;
            *h += f * f * h15;
            if *h >= 1 << 29 {
                *s /= 2;
                *h /= 2;
            }
        }
        self.n16 = 0;
        // U17: collect from bit zero, even below output warmup.
        let (j, f, g, p) = self.job17;
        if j != 0 {
            let p = i64::from(p);
            let e = 4096 * i64::from(bit) - p;
            let v = (p * (4096 - p) + 2048) >> 12;
            let w = &mut self.fit17[j];
            w[0] += f * f * v;
            w[1] += f * g * v;
            w[2] += g * g * v;
            w[3] += f * e;
            w[4] += g * e;
            if w[0] + w[2] >= 1 << 29 || w[3].abs().max(w[4].abs()) >= 1 << 29 {
                for a in w {
                    *a /= 2;
                }
            }
        }
        // U19: collect from bit zero, even below output warmup.
        let (id19, f19) = self.task19;
        if id19 != 0 {
            let n = &mut self.visits19[id19];
            *n = (*n + 1).min(262144);
            let step = rounddiv(e15 * 32768, 8192 + i64::from(*n));
            for i in 0..8 {
                let w = &mut self.w19[id19][i];
                *w = (*w + step * i64::from(f19[i])).clamp(-(1 << 27), 1 << 27);
            }
        }
        // U20: train from bit zero, even below output warmup.
        let p = i64::from(self.p20);
        let v = (p * (4096 - p) + 2048) >> 12;
        for &(i, s, d) in &self.work20[..self.len20] {
            let (a, b) = &mut self.cell20[i];
            *a += s * (4096 * i64::from(bit) - p);
            *b += v;
            if *b >= 1 << 27 || a.abs() >= 1 << 27 {
                *a /= 2;
                *b /= 2;
            }
            let (t, w) = &mut self.meta20[i / 512];
            *t += d * e15 * 4096;
            *w += d * d * v;
            if *w >= 1 << 48 || t.abs() >= 1 << 48 {
                *t /= 2;
                *w /= 2;
            }
        }
        if let Some(loc) = pred.scan_sign_loc {
            let (a, b) = XY[loc.min(1023)];
            self.sig20[32 * a as usize + b as usize] = 2 * bit as i32 - 1;
        }
        // U21: train spatial feature slopes from bit zero.
        for &(i, f) in &self.jobs21[..self.n21] {
            let (a, b) = &mut self.fit21[i];
            *a += f * e15;
            *b += f * f * h15;
            if (*a).abs().max(*b) >= 1 << 32 {
                *a /= 2;
                *b /= 2;
            }
        }
        if self.pos21 < 1024 {
            self.err21[self.pos21] = e15 as i16;
        }
        // U22: train selected slopes from bit zero, even below output warmup.
        for &(i, f) in &self.jobs22[..self.n22] {
            let (a, b) = &mut self.fit22[i];
            *a += f * e15;
            *b += f * f * h15;
            if (*a).abs().max(*b) >= 1 << 32 {
                *a /= 2;
                *b /= 2;
            }
        }
        if let Some(loc) = pred.scan_sign_loc {
            let (a, b) = XY[loc.min(1023)];
            let z = &mut self.signs22[(2 * (a & 1) + (b & 1)) as usize];
            *z = (*z + 2 * bit as i32 - 1).clamp(-32, 32);
        }
        // U23: train routed residual slopes from bit zero and update residuals.
        for &(i, f) in &self.jobs23[..self.n23] {
            let (a, b) = &mut self.fit23[i];
            *a += f * e15;
            *b += f * f * h15;
            if a.abs().max(*b) >= 1 << 32 {
                *a /= 2;
                *b /= 2;
            }
        }
        let slot = if self.pos21 < 1024 {
            usize::from(self.pos21 / 32 <= self.pos21 % 32)
        } else if pred.kind == 4 && pred.nsym == 4 && self.scan_active && !self.scan_ext {
            2
        } else if pred.scan_sign_loc.is_some() {
            4
        } else {
            3
        };
        if slot != 3 {
            let a = &mut self.res23[slot];
            *a += e15 as i32 - *a / 32;
        }
        // U24: train queued slopes and update persistent C memories from bit zero.
        for &(i, f) in &self.jobs24[..self.n24] {
            let (a, b) = &mut self.fit24[i];
            *a += f * e15;
            *b += f * f * h15;
            if a.abs().max(*b) >= 1 << 32 {
                *a /= 2;
                *b /= 2;
            }
        }
        // C
        let bump24 = |v: &mut i32| *v += e15 as i32 - *v / 16;
        if self.pos21 < 1024 {
            bump24(&mut self.occ24[self.pos21]);
        } else if pred.kind == 4 && pred.nsym == 4 && self.scan_active && !self.scan_ext {
            let (a, b) = XY[scan_r(self.scan_end, self.scan_i).saturating_sub(1) as usize];
            bump24(&mut self.mag24[32 * a as usize + b as usize]);
        } else if let Some(loc) = pred.scan_sign_loc {
            let (a, b) = XY[loc.min(1023)];
            bump24(&mut self.sg24[32 * a as usize + b as usize]);
        }
        let i15 = pred.kind as usize;
        let e = e15 as i32;
        if pred.kind == 4 && (pred.node == pred.nsym || pred.node == 0x10004) {
            self.last15[pred.nsym as usize] = e;
        }
        self.lag15[i15] = e;
        self.acc15[i15] += e - self.acc15[i15] / 16;
        let q = &mut self.run15[i15];
        *q = if e > 0 {
            (*q).max(0).saturating_add(1)
        } else {
            (*q).min(0).saturating_sub(1)
        };
        if pred.kind == 4 {
            self.debt15 += e;
        }
        if sign_literal_gate(pred.kind, pred.nsym, self.prev_kind, self.scan_cursor, self.scan_len) {
            let e = self.scan_list[self.scan_cursor];
            let loc = usize::from(e >> 3).min(1023);
            let (a, b) = XY[loc];
            self.mirror14[32 * a as usize + b as usize] = 1 + bit as u8;
        }
        if pred.kind == 3 && (bit == 1 || pred.node + 1 == pred.nsym) {
            self.uq14[pred.nsym.min(31) as usize] = pred.node + 2 - bit;
        }
        if pred.kind == 2 && (2..=24).contains(&pred.nsym) && pred.node == 0 {
            let i = pred.nsym as usize;
            self.older14[i] = self.lastword[i];
            self.valid14[i] = self.valid14[i].saturating_add(1);
        }
        if pred.scan_sign_loc.is_some() {
            self.signs12 = (self.signs12 << 1) | bit as u16;
        }
        if pred.kind == 0 {
            self.prevbool = pred.base_p;
        }
        if pred.kind == 2 && pred.node == 0 && pred.nsym > 1 && pred.nsym <= 24 {
            self.lastword[pred.nsym as usize] =
                ((self.hist << 1) | bit) & ((1u32 << pred.nsym) - 1);
        }
        for (slot, &counter) in EXTRA_COUNTERS.iter().enumerate() {
            if let Some(idx) = pred.extra[slot] {
                self.counts[counter].update_premasked(idx, bit);
            }
        }
        for (slot, &counter) in EXTRA2_COUNTERS.iter().enumerate() {
            if let Some(idx) = pred.extra2[slot] {
                self.counts[counter].update_premasked(idx, bit);
            }
        }
        for (j, &idx) in pred.scan_idxs.iter().enumerate() {
            if idx != u32::MAX {
                self.newcts[j].update_premasked(idx as usize, bit);
            }
        }
        if pred.node_tc_idx != u32::MAX {
            self.node_tc.update_premasked(pred.node_tc_idx as usize, bit);
        }
        if let Some(loc) = pred.scan_sign_loc {
            self.sign_hist[loc] =
                ((u32::from(self.sign_hist[loc]) << 1) | (bit & 1)) as u16;
        }
        if let Some(loc) = pred.scan_sign_loc {
            let (a, b) = XY[loc.min(1023)];
            self.sig20[32 * a as usize + b as usize] = 2 * bit as i32 - 1;
        }
        let err = (bit as i64) * 4096 - pred.pr as i64;
        for i in self.live {
            if i != u32::MAX {
                let w = &mut self.sparse[i as usize];
                let d = if pred.kind == 4 { 256 } else if pred.kind == 0 { 128 } else { 1024 };
                *w = (i64::from(*w) + rounddiv(err, d) - i64::from(*w) / 128)
                    .clamp(-512, 512) as i16;
            }
        }
        let shift = if pred.kind == 0 {
            LR_SHIFT_BOOL
        } else if pred.kind == 2 {
            if pred.nsym > 1 {
                LR_SHIFT_LITERAL_WIDE
            } else {
                LR_SHIFT_LITERAL
            }
        } else if pred.kind == 3 {
            LR_SHIFT_UNARY
        } else {
            LR_SHIFT
        };
        let base = pred.sel * N_INPUTS;
        let ki = pred.kind as usize;
        self.visits[pred.sel] = self.visits[pred.sel].saturating_add(1).min(64);
        let warm_bool = pred.kind == 0 && self.visits[pred.sel] < 64;
        for i in 0..N_INPUTS {
            let mut d = rounddiv(err * pred.inputs[i] as i64, 1i64 << shift);
            if i == SUFFIX_INPUT {
                d *= 4;
            }
            if pred.kind == 4 && (pred.nsym != 4 || pred.share >= 32768) {
                d *= 2;
            }
            if i == R01_INPUT {
                d *= 8;
            }
            if i == POS_SUFFIX_INPUT || i == POS_EXTENT_INPUT {
                d *= 4;
            }
            if i == GAP_SEQ_INPUT
                || i == CALL_SEQ_INPUT
                || i == ALPHABET_SEQ_INPUT
                || i == R11_INPUT
                || i == R14_INPUT
            {
                d *= 2;
            }
            if i == SCAN_EDGE_INPUT || i == SCAN_MASS_INPUT || i == SCAN_TC_INPUT {
                d *= 4;
            }
            if i == NODE_TC_INPUT {
                d *= 4;
            }
            if warm_bool {
                d *= 4;
            }
            d = slow_established_step(d, pred.kind, pred.nsym, i);
            d = six_way_learning_step(d, pred.kind, pred.nsym);
            if pred.kind == 0 && self.bool_run > 0 {
                d = rounddiv(d, 2);
            }
            if pred.kind == 4 && pred.nsym == 3 {
                d *= 2;
            }
            if pred.kind == 4 && pred.nsym == 5 && i == SUFFIX_INPUT {
                d *= 2;
            }
            if pred.kind == 4 && pred.nsym == 2 {
                d *= 2;
            }
            let g = if pred.kind == 2 { rounddiv(d, 2) } else { rounddiv(d, 4) };
            self.shared[ki][i] =
                (self.shared[ki][i] as i64 + g).clamp(-(1 << 22), 1 << 22) as i32;
            self.weights[base + i] = (self.weights[base + i] as i64 + (d - g))
                .clamp(-(1 << 22), 1 << 22) as i32;
        }
        let b = self.bias[pred.sel] as i64;
        let nb = b + rounddiv(err * 256, 1 << 13) - b / 4096;
        self.bias[pred.sel] = nb.clamp(-32768, 32768) as i32;
        let next_share = if pred.kind == 2 {
            hedge_update_literal(pred.share, bit, pred.pr, pred.base_p)
        } else if pred.kind == 4 && pred.nsym != 4 {
            hedge_update_cdf_narrow(pred.share, bit, pred.pr, pred.base_p)
        } else {
            hedge_update(pred.share, bit, pred.pr, pred.base_p)
        };
        if pred.kind == 2 && pred.nsym > 1 {
            self.wide_share[pred.nsym as usize] = next_share;
        } else {
            self.shares[ki] = next_share;
        }
        if pred.kind == 4 {
            let idx = pred.pb as usize;
            let g = self.gain[idx] as i64;
            let ng = g + rounddiv(err * pred.inputs[0] as i64, 8192) - g / 1024;
            self.gain[idx] = ng.clamp(-16384, 16384) as i32;
            let gap = stretch(pred.pr) as i64 - pred.inputs[0] as i64;
            let nr = self.r as i64 + rounddiv(err * gap, 2048) - (self.r / 1024) as i64;
            self.r = nr.clamp(-16384, 16384) as i32;
        }
        for i in 0..BASE_COUNTERS {
            self.counts[i].update_premasked(pred.idxs[i], bit);
        }
        if pred.kind == 4 {
            self.counts[LAST_SYM_COUNTER]
                .update_premasked(pred.idxs[LAST_SYM_COUNTER], bit);
            self.counts[RUN_COUNTER].update_premasked(pred.idxs[RUN_COUNTER], bit);
            self.counts[NODE_MOTIF_COUNTER]
                .update_premasked(pred.idxs[NODE_MOTIF_COUNTER], bit);
            self.counts[PROB_TRANS_COUNTER]
                .update_premasked(pred.idxs[PROB_TRANS_COUNTER], bit);
        }
        if pred.kind == 2 {
            self.lit_hist = (self.lit_hist << 1) | (bit as u8 & 1);
            self.lit_run = (self.lit_run + 1).min(4);
            if pred.nsym == 1 {
                self.one_run = (self.one_run + 1).min(4);
                self.one_burst = self.one_burst.saturating_add(1);
            } else {
                self.one_run = 0;
                self.one_burst = 0;
            }
            self.lit_l = ((u32::from(self.lit_l) << 1) | (bit & 1)) as u16;
        } else {
            self.lit_run = 0;
            self.one_run = 0;
            self.one_burst = 0;
        }
        if (pred.kind as usize) < self.kind_hist.len() {
            let kh = &mut self.kind_hist[pred.kind as usize];
            *kh = (*kh << 1) | bit as u8;
        }
        self.pbh = (self.pbh << 5) | pred.pb;
        if pred.kind != 4 {
            self.ev = (self.ev << 8) | (pred.kind << 1) | bit;
            self.compact = (self.compact << 4) | (8 + 2 * pred.kind + bit);
        }
        if pred.kind == 0 {
            self.typed_calls = (self.typed_calls << 5) | (17 + bit);
        } else if pred.kind == 1 {
            self.typed_calls = (self.typed_calls << 5) | (19 + bit);
        } else if pred.kind == 2 && pred.node == 0 {
            self.typed_calls = (self.typed_calls << 5) | (20 + pred.nsym.min(9));
        } else if pred.kind == 3 && (bit == 1 || pred.node + 1 == pred.nsym) {
            self.typed_calls = (self.typed_calls << 5) | 31;
        }
        if pred.kind == 0 {
            self.bool_run = self.bool_run.saturating_add(1);
        } else {
            self.bool_run = 0;
        }
        if pred.kind != 2 {
            self.origin = pred.kind;
        }
        if pred.kind == 3 && (bit == 1 || pred.node + 1 == pred.nsym) {
            self.r4_q = pred.node + 1 - bit;
        }
        if pred.kind == 0 || pred.kind == 1 {
            self.calls = (self.calls << 4) | (pred.kind + 9);
        } else if pred.kind == 2 && pred.node == 0 {
            self.calls = (self.calls << 4) | 11;
        } else if pred.kind == 3 && (bit == 1 || pred.node + 1 == pred.nsym) {
            self.calls = (self.calls << 4) | 12;
        }
        if pred.kind == 2 && pred.node == 0 && (1..=8).contains(&pred.nsym) {
            let n = pred.nsym;
            let value = ((self.hist << 1) | bit) & ((1u32 << n) - 1);
            let b = u32::from(self.kind_hist[0]) & 1;
            self.scan_end = ((2 | b) << n) | value;
        }
        if pred.kind == 2 && pred.node == 0 && pred.nsym == 8 {
            self.byte = ((self.hist << 1) | bit) & 255;
        }
        if pred.kind == 2 && pred.nsym == 1 {
            if self.prev_kind != 3 && self.scan_cursor < self.scan_len {
                self.last_sign_tok =
                    u32::from(self.scan_list[self.scan_cursor.min(1023)] & 7);
            }
            if self.scan_cursor < self.scan_len {
                self.prev_entry = u32::from(self.scan_list[self.scan_cursor.min(1023)]);
            }
            if self.prev_kind != 3 {
                self.scan_cursor = self.scan_cursor.saturating_add(1).min(1024);
            }
        } else if pred.kind == 0 || pred.kind == 2 {
            self.scan_cursor = 0;
        }
        if pred.kind != 4 {
            self.scan_active = false;
            self.scan_i = 0;
            self.scan_ext = false;
            self.scan_ext_ok = false;
        }
        self.prev_pb = pred.pb;
        self.prev_kind = pred.kind;
        self.suffix_commit(pred.kind, bit, pred.suffix_idx);
        self.hist = (self.hist << 1) | bit;
    }

    #[inline]
    fn sym_begin(&mut self, w: &[u32; 16], nsyms: usize) {
        self.debt15 = 0;
        let mut argmax = 0usize;
        let mut ss = i64::from(w[0]).pow(2);
        let mut tot = i64::from(w[0]);
        for s in 1..nsyms {
            ss += i64::from(w[s]).pow(2);
            tot += i64::from(w[s]);
            if w[s] > w[argmax] {
                argmax = s;
            }
        }
        self.conc14 = ((128 * (nsyms as i64 * ss - tot * tot)) / (tot * tot).max(1)).min(384) as i32;
        self.masses14 = *w;
        let key = ((nsyms as u32) << 8) | argmax as u32;
        let idx = (mix_hash(nsyms as u32, argmax as u32) as usize) & (SYM_ENTRIES - 1);
        let entry = &mut self.sym_entries[idx];
        if !entry.valid || entry.key != key {
            *entry = SymbolEntry { valid: true, key, ..SymbolEntry::EMPTY };
        }
        self.sym_active_counts = entry.counts;
        self.sym_active_index = idx;
    }

    #[inline]
    fn sym_finish(&mut self, symb: usize) {
        if symb >= 16 {
            return;
        }
        let entry = &mut self.sym_entries[self.sym_active_index];
        entry.counts[symb] = entry.counts[symb].saturating_add(1);
        entry.total = entry.total.saturating_add(1);
        if entry.total >= SYM_HALVE {
            let mut total = 0u32;
            for c in entry.counts.iter_mut() {
                *c >>= 1;
                total += *c as u32;
            }
            entry.total = total as u16;
        }
    }

    #[inline]
    fn sym_end(&mut self, nsyms: usize, lo: usize, shape: u32) {
        if nsyms == 3 {
            self.prev22 = self.plane;
            self.mom22 = [0; 6];
            self.prior22 = [0; 1024];
            self.signs22 = [0; 4];
        }
        let visit = nsyms == 4 && self.scan_active && !self.scan_ext;
        let (a, b) = XY[scan_r(self.scan_end, self.scan_i).saturating_sub(1) as usize];
        if nsyms == 3 {
            self.diag24 = [0; 65];
            let (i, j) = XY[self.scan_end.min(1023) as usize];
            self.diag24[(i + j) as usize] = 1;
        } else if visit && lo != 0 {
            let v = &mut self.diag24[(a + b) as usize];
            *v = (*v + 1).min(1024);
        }
        if nsyms == 3 {
            self.extra24 = [0; 1024];
        } else if nsyms == 4
            && self.scan_active
            && self.scan_ext
            && self.scan_ext_ok
            && self.scan_len > 0
        {
            let t = usize::from(self.scan_list[self.scan_len - 1] >> 3).min(1023);
            let (i, j) = XY[t];
            self.extra24[32 * i as usize + j as usize] = lo as u8;
        } else if visit {
            self.extra24[32 * a as usize + b as usize] = 0;
        }
        if nsyms == 3 {
            self.rx23 = [0; 32];
            self.ry23 = [0; 32];
            let (i, j) = XY[self.scan_end.min(1023) as usize];
            self.rx23[i as usize] = 1 << j;
            self.ry23[j as usize] = 1 << i;
            self.bank23 = self.res23;
            self.res23 = [0; 5];
            self.count23 = 0;
            self.shape23 = [0; 4];
            self.last23 = 0;
        }
        if visit {
            if lo != 0 {
                self.rx23[a as usize] |= 1 << b;
                self.ry23[b as usize] |= 1 << a;
            }
            if self.count23 < 1024 {
                self.count23 += 1;
                for h in 0..4 {
                    self.shape23[h] += (self.masses14[h] / 8) as i32;
                }
            }
            self.last23 = (self.masses14[0] / 8) as i32;
            if lo != 0 && self.mom22[0] < 1024 {
                self.mom22[0] += 1;
                self.mom22[1] += i32::from(a > b);
                self.mom22[2] += i32::from(a < b);
                self.mom22[3] += i32::from(lo >= 2);
                self.mom22[4] += if (a + b) & 1 != 0 { 1 } else { -1 };
                self.mom22[5] += lo as i32;
            }
            let pidx = 32 * a as usize + b as usize;
            self.prior22[pidx] = (self.masses14[0] / 8).max(1) as i16;
        }
        if nsyms == 3 {
            self.err21 = [0; 1024];
            self.rows20 = [0; 32];
            self.cols20 = [0; 32];
            self.sig20 = [0; 1024];
            self.hits20 = 1;
            self.ext20 = 0;
            let (a, b) = XY[self.scan_end.min(1023) as usize];
            self.rows20[a as usize] = 1;
            self.cols20[b as usize] = 1;
        } else if nsyms == 4 && self.scan_active {
            if self.scan_ext {
                self.ext20 = self.ext20.saturating_add(u32::from(lo != 0));
            } else {
                self.hits20 = (self.hits20 << 1) | u32::from(lo != 0);
                if lo != 0 {
                    let (a, b) = XY[scan_r(self.scan_end, self.scan_i).saturating_sub(1) as usize];
                    self.rows20[a as usize] = self.rows20[a as usize].saturating_add(1);
                    self.cols20[b as usize] = self.cols20[b as usize].saturating_add(1);
                }
            }
        }
        let s = lo as u32;
        if nsyms == 3 {
            self.old_end15 = self.hot15;
            self.hot15 = self.scan_end;
            self.old_len15 = self.scan_len as u32;
        }
        self.tail14[nsyms] =
            (13 - self.masses14[lo].max(1).ilog2() as i32).clamp(-2, 4);
        if nsyms == 3 {
            self.plane = [0; 1024];
            let (x, y) = XY[self.scan_end.min(1023) as usize];
            self.plane[32 * usize::from(x) + usize::from(y)] = s as u8 + 1;
            self.tc = ((s + 1) & 1) << 2;
        } else if nsyms == 4 && self.scan_active {
            if self.scan_ext {
                self.tc ^= (s & 1) << 2;
            } else {
                let r = scan_r(self.scan_end, self.scan_i);
                let (x, y) = XY[r.saturating_sub(1) as usize];
                self.plane[32 * usize::from(x) + usize::from(y)] = s as u8;
                let t = self.tc;
                self.tc = (t >> 1) | ((t & 4) ^ (((t ^ s) & 1) << 2));
            }
        }
        self.last_sym[nsyms] = lo as u8;
        self.ev = (self.ev << 8) | ((nsyms as u32) << 4) | lo as u32;
        self.prev_shape = shape;
        self.calls = (self.calls << 4) | nsyms as u32;
        self.alphabets = (self.alphabets << 4) | nsyms as u32;
        self.compact = (self.compact << 4) | nsyms as u32;
        self.last_n = nsyms as u32;
        self.typed_calls = (self.typed_calls << 5) | nsyms as u32;
        self.sym_finish(lo);
        if nsyms == 4 {
            if lo != 0 {
                self.gaps = (self.gaps << 5) | u32::from(self.z.min(31));
                self.gap = self.z;
                self.level = lo as u8;
            }
            self.z = if lo == 0 { self.z.saturating_add(1) } else { 0 };
        }
        if nsyms == 3 {
            self.scan_active = true;
            self.scan_i = 0;
            self.scan_ext = lo == 2;
            self.scan_list[0] = ((self.scan_end << 3) | (lo as u32 + 1)) as u16;
            self.scan_len = 1;
            self.scan_cursor = 0;
            self.scan_ext_ok = true;
            self.prev_entry = 0;
            self.last_sign_tok = 0;
            self.six = 0;
        } else if nsyms == 4 {
            if self.scan_active {
                if self.scan_ext {
                    if self.scan_ext_ok && self.scan_len > 0 {
                        let last = &mut self.scan_list[self.scan_len - 1];
                        *last = last.saturating_add(lo as u16);
                    }
                    self.scan_ext_ok = false;
                    self.scan_ext = false;
                } else {
                    let old_i = self.scan_i;
                    if lo != 0 && self.scan_len < 1024 {
                        let pos = self.scan_end.saturating_sub(old_i.saturating_add(1));
                        self.scan_list[self.scan_len] = ((pos << 3) | lo as u32) as u16;
                        self.scan_len += 1;
                        self.scan_ext_ok = lo == 3;
                    } else {
                        self.scan_ext_ok = false;
                    }
                    let r = self.scan_end.saturating_sub(old_i).min(1023) as usize;
                    self.at[r] = (self.at[r] << 2) | lo as u8;
                    self.scan_i = old_i.saturating_add(1);
                    self.scan_ext = lo == 3;
                }
            }
        } else {
            self.scan_active = false;
            self.scan_i = 0;
            self.scan_ext = false;
            self.scan_ext_ok = false;
        }
        if nsyms == 6 {
            self.six = self.six.saturating_add(1);
        }
    }
}

struct EncState {
    enc: BitEncoder,
    model: Model,
}

struct DecState {
    dec: BitDecoder,
    model: Model,
}

impl EncState {
    #[inline]
    fn code_bit(
        &mut self,
        bit: u32,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) {
        let pred = self.model.predict(pbase, site, kind, nsym, node, tag, shape);
        self.enc.encode(bit, pred.final_p as u32);
        self.model.update(bit, &pred);
    }
}

impl DecState {
    #[inline]
    fn code_bit(
        &mut self,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) -> u32 {
        let pred = self.model.predict(pbase, site, kind, nsym, node, tag, shape);
        let bit = self.dec.decode(pred.final_p as u32);
        self.model.update(bit, &pred);
        bit
    }
}

fn cdf_probs(icdf: &[u16], nsyms: usize, out: &mut [u32; 16]) {
    let mut prev = 32768u32;
    for s in 0..nsyms {
        let cur = icdf[s] as u32;
        let p = prev.saturating_sub(cur).max(1);
        out[s] = p;
        prev = cur;
    }
}

fn cdf_node_prob(w: &[u32; 16], lo: usize, hi: usize, mid: usize) -> i32 {
    let total: u32 = w[lo..hi].iter().sum();
    let upper: u32 = w[mid..hi].iter().sum();
    let p = ((upper as u64 * 4096 + (total as u64 / 2)) / total.max(1) as u64) as i32;
    p.clamp(1, 4095)
}

/// Coarse 4-bit shape for a CDF: symbol count followed by the cumulative mass
/// (in sixteenths) at the first, middle and penultimate cuts.
fn cdf_shape(w: &[u32; 16], nsyms: usize) -> u32 {
    let total: u64 = w[..nsyms].iter().map(|&x| x as u64).sum();
    let mut shape = nsyms as u32;
    let cuts = [1usize, (nsyms + 1) / 2, nsyms - 1];
    for &j in &cuts {
        let part: u64 = w[..j].iter().map(|&x| x as u64).sum();
        let q = if total == 0 { 0 } else { (16 * part / total).min(15) as u32 };
        shape = (shape << 4) | q;
    }
    shape
}

/// Binary tree split point for a CDF range. Skewed four-symbol CDFs isolate
/// symbol zero at the root so the common leaf costs one decision.
fn split(w: &[u32; 16], nsym: usize, lo: usize, hi: usize) -> usize {
    if nsym == 4 && lo == 0 && hi == 4 {
        let total: u64 = w[..4].iter().map(|&x| x as u64).sum();
        if 4 * (w[0] as u64) >= total {
            return 1;
        }
    }
    (lo + hi) / 2
}

fn enc_cdf_impl(st: &mut EncState, symb: u32, icdf: &[u16], nsyms: usize, site: u32) {
    let mut w = [0u32; 16];
    cdf_probs(icdf, nsyms, &mut w);
    let tag = cdf_tag(icdf, nsyms);
    let shape = cdf_shape(&w, nsyms);
    st.model.sym_begin(&w, nsyms);
    let mut lo = 0usize;
    let mut hi = nsyms;
    while hi - lo > 1 {
        let mid = split(&w, nsyms, lo, hi);
        let p1 = cdf_node_prob(&w, lo, hi, mid);
        let bit = if symb as usize >= mid { 1 } else { 0 };
        let alt_root = nsyms == 4 && lo == 0 && hi == 4 && mid == 1;
        let mut node = ((lo as u32) << 8) | hi as u32;
        if alt_root {
            node |= 1 << 16;
        }
        st.code_bit(bit, p1, site, 4, nsyms as u32, node, tag, shape);
        if bit != 0 { lo = mid; } else { hi = mid; }
    }
    st.model.sym_end(nsyms, lo, shape);
}

fn dec_cdf_impl(st: &mut DecState, icdf: &[u16], nsyms: usize, site: u32) -> u32 {
    let mut w = [0u32; 16];
    cdf_probs(icdf, nsyms, &mut w);
    let tag = cdf_tag(icdf, nsyms);
    let shape = cdf_shape(&w, nsyms);
    st.model.sym_begin(&w, nsyms);
    let mut lo = 0usize;
    let mut hi = nsyms;
    while hi - lo > 1 {
        let mid = split(&w, nsyms, lo, hi);
        let p1 = cdf_node_prob(&w, lo, hi, mid);
        let alt_root = nsyms == 4 && lo == 0 && hi == 4 && mid == 1;
        let mut node = ((lo as u32) << 8) | hi as u32;
        if alt_root {
            node |= 1 << 16;
        }
        let bit = st.code_bit(p1, site, 4, nsyms as u32, node, tag, shape);
        if bit != 0 { lo = mid; } else { hi = mid; }
    }
    st.model.sym_end(nsyms, lo, shape);
    lo as u32
}

fn enc_literal_impl(st: &mut EncState, value: u32, bits: i32, site: u32) {
    let bits = bits.max(0).min(24) as u32;
    for k in (0..bits).rev() {
        let bit = (value >> k) & 1;
        st.code_bit(bit, 2048, site, 2, bits, k, 0, 0);
    }
}

fn dec_literal_impl(st: &mut DecState, bits: i32, site: u32) -> u32 {
    let bits = bits.max(0).min(24) as u32;
    let mut v = 0u32;
    for k in (0..bits).rev() {
        let bit = st.code_bit(2048, site, 2, bits, k, 0, 0);
        v = (v << 1) | bit;
    }
    v
}

fn enc_unary_impl(st: &mut EncState, value: u32, max_bits: i32, site: u32) {
    let max_bits = max_bits.max(0).min(24) as u32;
    let nbits = if value < max_bits { value + 1 } else { max_bits };
    for k in 0..nbits {
        let bit = if value < max_bits && k == value { 1 } else { 0 };
        st.code_bit(bit, 2048, site, 3, max_bits, k, 0, 0);
    }
}

fn dec_unary_impl(st: &mut DecState, max_bits: i32, site: u32) -> u32 {
    let max_bits = max_bits.max(0).min(24) as u32;
    let mut k = 0u32;
    while k < max_bits {
        let bit = st.code_bit(2048, site, 3, max_bits, k, 0, 0);
        if bit != 0 { return k; }
        k += 1;
    }
    max_bits
}

// --- C ABI ---

#[no_mangle]
pub extern "C" fn paqi_avm_enc_new() -> *mut EncState {
    Box::into_raw(Box::new(EncState { enc: BitEncoder::new(), model: Model::new() }))
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_cdf(
    st: *mut EncState,
    symb: i32,
    icdf: *const u16,
    nsyms: i32,
    site: u32,
) {
    let st = &mut *st;
    let n = nsyms.max(1).min(16) as usize;
    let ic = slice::from_raw_parts(icdf, n);
    if n > 1 {
        enc_cdf_impl(st, symb.max(0) as u32, ic, n, site);
    }
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_bypass(st: *mut EncState, bit: i32, site: u32) {
    let st = &mut *st;
    st.code_bit((bit != 0) as u32, 2048, site, 1, 1, 0, 0, 0);
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_bool(st: *mut EncState, bit: i32, p12: i32, site: u32) {
    let st = &mut *st;
    st.code_bit((bit != 0) as u32, p12.clamp(1, 4095), site, 0, 2, 0, 0, 0);
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_literal(
    st: *mut EncState,
    value: i32,
    bits: i32,
    site: u32,
) {
    let st = &mut *st;
    enc_literal_impl(st, value as u32, bits, site);
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_unary(
    st: *mut EncState,
    value: i32,
    max_bits: i32,
    site: u32,
) {
    let st = &mut *st;
    enc_unary_impl(st, value.max(0) as u32, max_bits, site);
}

thread_local! {
    static AVM_LAST_OUT: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}

#[no_mangle]
pub extern "C" fn paqi_avm_enc_finish(st: *mut EncState) -> usize {
    if st.is_null() {
        return 0;
    }
    unsafe {
        let state = Box::from_raw(st);
        let out = state.enc.finish();
        let n = out.len();
        AVM_LAST_OUT.with(|cell| *cell.borrow_mut() = Some(out));
        n
    }
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_data(dst: *mut u8, cap: usize) -> usize {
    AVM_LAST_OUT.with(|cell| {
        if let Some(v) = cell.borrow().as_ref() {
            let n = v.len();
            if !dst.is_null() && cap >= n {
                std::ptr::copy_nonoverlapping(v.as_ptr(), dst, n);
            }
            n
        } else {
            0
        }
    })
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_clear() {
    AVM_LAST_OUT.with(|cell| {
        cell.borrow_mut().take();
    });
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_new(data: *const u8, len: usize) -> *mut DecState {
    let slice = if data.is_null() || len == 0 { &[][..] } else { slice::from_raw_parts(data, len) };
    Box::into_raw(Box::new(DecState { dec: BitDecoder::new(slice), model: Model::new() }))
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_cdf(
    st: *mut DecState,
    icdf: *const u16,
    nsyms: i32,
    site: u32,
) -> i32 {
    let st = &mut *st;
    let n = nsyms.max(1).min(16) as usize;
    let ic = slice::from_raw_parts(icdf, n);
    if n <= 1 {
        0
    } else {
        dec_cdf_impl(st, ic, n, site) as i32
    }
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_bypass(st: *mut DecState, site: u32) -> i32 {
    let st = &mut *st;
    st.code_bit(2048, site, 1, 1, 0, 0, 0) as i32
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_bool(st: *mut DecState, p12: i32, site: u32) -> i32 {
    let st = &mut *st;
    st.code_bit(p12.clamp(1, 4095), site, 0, 2, 0, 0, 0) as i32
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_literal(st: *mut DecState, bits: i32, site: u32) -> i32 {
    let st = &mut *st;
    dec_literal_impl(st, bits, site) as i32
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_unary(
    st: *mut DecState,
    max_bits: i32,
    site: u32,
) -> i32 {
    let st = &mut *st;
    dec_unary_impl(st, max_bits, site) as i32
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_free(st: *mut DecState) {
    if !st.is_null() {
        drop(Box::from_raw(st));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone)]
    struct TestEvent {
        kind: usize,
        val: usize,
        param: u32,
        site: u32,
        icdf: [u16; 16],
        p12: i32,
    }

    fn make_icdf(ns: usize) -> [u16; 16] {
        let mut ic = [0u16; 16];
        let mut rem = 32768u32;
        for s in 0..ns {
            let left = (ns - s) as u32;
            let w = if left == 1 {
                rem
            } else {
                (rem / left).max(1).min(rem - (left - 1))
            };
            rem -= w;
            ic[s] = rem as u16;
        }
        ic
    }

    fn encode_event(st: &mut EncState, e: &TestEvent) {
        match e.kind {
            0 => st.code_bit(e.val as u32, e.p12, e.site, 0, 2, 0, 0, 0),
            1 => st.code_bit(e.val as u32, 2048, e.site, 1, 1, 0, 0, 0),
            2 => enc_literal_impl(st, e.val as u32, e.param as i32, e.site),
            3 => enc_unary_impl(st, e.val as u32, e.param as i32, e.site),
            _ => enc_cdf_impl(
                st,
                e.val as u32,
                &e.icdf[..e.param as usize],
                e.param as usize,
                e.site,
            ),
        }
    }

    fn decode_event(st: &mut DecState, e: &TestEvent) -> usize {
        match e.kind {
            0 => st.code_bit(e.p12, e.site, 0, 2, 0, 0, 0) as usize,
            1 => st.code_bit(2048, e.site, 1, 1, 0, 0, 0) as usize,
            2 => dec_literal_impl(st, e.param as i32, e.site) as usize,
            3 => dec_unary_impl(st, e.param as i32, e.site) as usize,
            _ => dec_cdf_impl(
                st,
                &e.icdf[..e.param as usize],
                e.param as usize,
                e.site,
            ) as usize,
        }
    }

    fn run_events(ev: &[TestEvent]) -> (Vec<u8>, Vec<usize>, Vec<Prediction>) {
        let mut enc_state = EncState { enc: BitEncoder::new(), model: Model::new() };
        for e in ev {
            encode_event(&mut enc_state, e);
        }
        let enc_trace = enc_state.model.trace.clone();
        let bytes = enc_state.enc.finish();

        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: Model::new() };
        let mut decoded = Vec::with_capacity(ev.len());
        for (idx, e) in ev.iter().enumerate() {
            let got = decode_event(&mut dec_state, e);
            assert_eq!(got, e.val, "event {idx} kind {}", e.kind);
            decoded.push(got);
        }
        assert_eq!(enc_trace, dec_state.model.trace, "prediction traces differ");
        (bytes, decoded, enc_trace)
    }

    #[test]
    fn roundtrip_events() {
        let mut ev = Vec::new();
        for &(site, p12) in &[(10u32, 1i32), (11, 4095), (12, 2048)] {
            for bit in 0..=1usize {
                ev.push(TestEvent { kind: 0, val: bit, param: 2, site, icdf: [0; 16], p12 });
            }
        }
        for site in [20u32, 21] {
            for bit in 0..=1usize {
                ev.push(TestEvent { kind: 1, val: bit, param: 1, site, icdf: [0; 16], p12: 2048 });
            }
        }
        for &(site, bits, val) in &[
            (30u32, 1u32, 0usize),
            (30, 1, 1),
            (31, 24, 0),
            (31, 24, 0x00ff_ffffusize),
            (32, 24, 0x00a5_a55a),
        ] {
            ev.push(TestEvent { kind: 2, val, param: bits, site, icdf: [0; 16], p12: 2048 });
        }
        for &(site, cap, val) in &[
            (40u32, 5u32, 0usize),
            (40, 5, 4),
            (40, 5, 5),
            (41, 6, 0),
            (41, 6, 5),
            (41, 6, 6),
            (42, 21, 0),
            (42, 21, 20),
            (42, 21, 21),
        ] {
            ev.push(TestEvent { kind: 3, val, param: cap, site, icdf: [0; 16], p12: 2048 });
        }
        for ns in 2..=16usize {
            let ic = make_icdf(ns);
            for &val in &[0usize, ns / 2, ns - 1] {
                ev.push(TestEvent {
                    kind: 4,
                    val,
                    param: ns as u32,
                    site: 100 + ns as u32,
                    icdf: ic,
                    p12: 2048,
                });
            }
        }
        let mut seed = 1u64;
        for _ in 0..800 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let kind = (seed >> 33) % 5;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let site = ((seed >> 33) % 20) as u32;
            match kind {
                0 => ev.push(TestEvent {
                    kind: 0,
                    val: ((seed >> 48) & 1) as usize,
                    param: 2,
                    site,
                    icdf: [0; 16],
                    p12: 1 + ((seed >> 20) % 4094) as i32,
                }),
                1 => ev.push(TestEvent {
                    kind: 1,
                    val: ((seed >> 48) & 1) as usize,
                    param: 1,
                    site,
                    icdf: [0; 16],
                    p12: 2048,
                }),
                2 => {
                    let bits = 1 + ((seed >> 44) % 7) as u32;
                    let val = ((seed >> 20) as u32) & ((1u32 << bits) - 1);
                    ev.push(TestEvent {
                        kind: 2,
                        val: val as usize,
                        param: bits,
                        site,
                        icdf: [0; 16],
                        p12: 2048,
                    });
                }
                3 => {
                    let maxb = 1 + ((seed >> 44) % 5) as u32;
                    let val = ((seed >> 20) as u32) % (maxb + 1);
                    ev.push(TestEvent {
                        kind: 3,
                        val: val as usize,
                        param: maxb,
                        site,
                        icdf: [0; 16],
                        p12: 2048,
                    });
                }
                _ => {
                    let ns = 2 + ((seed >> 40) % 15) as usize;
                    let ic = make_icdf(ns);
                    let symb = ((seed >> 48) as usize) % ns;
                    ev.push(TestEvent {
                        kind: 4,
                        val: symb,
                        param: ns as u32,
                        site,
                        icdf: ic,
                        p12: 2048,
                    });
                }
            }
        }
        let (bytes, decoded, trace) = run_events(&ev);
        assert!(!bytes.is_empty());
        assert_eq!(decoded.len(), ev.len());
        assert!(!trace.is_empty());
        let again = run_events(&ev);
        assert_eq!(bytes, again.0);
    }

    #[test]
    fn finish_one_byte_bounds() {
        assert_eq!(BitEncoder::new().finish(), vec![0]);
        for bit in 0..=1u32 {
            let mut e = BitEncoder::new();
            e.encode(bit, 2048);
            let out = e.finish();
            assert_eq!(out.len(), 1);
        }
    }

    #[test]
    fn context_keys_and_initial_state() {
        assert_eq!(k1_key(7, 0x03), k1_key(7, 0xf3));
        assert_ne!(k1_key(7, 0x03), k1_key(7, 0x02));
        assert_ne!(k4_key(0, 2, 0, 0, 0, 0), k4_key(1, 1, 0, 0, 0, 0));
        assert_ne!(k4_key(2, 1, 0, 0, 0, 0), k4_key(3, 5, 0, 0, 0, 0));
        assert_eq!(
            k4_key(4, 4, 0x10004, 7, 11, 55),
            mix_hash(mix_hash(4, 0x10004), (7 << 5) | 11)
        );
        assert_eq!(k4_key(4, 4, 0x10004, 7, 11, 55), k4_key(4, 4, 0x10004, 7, 11, 99));
        assert_ne!(k4_key(4, 4, 0x10004, 7, 11, 55), k4_key(4, 4, 0x10004, 6, 11, 55));
        assert_eq!(bool_k4_key(11, 0b1010_0110), bool_k4_key(11, 0b0000_0110));
        assert_ne!(
            wide_literal_k4_key(3, 2, 0b0001),
            wide_literal_k4_key(3, 2, 0b0010)
        );
        assert_eq!(k6_key(9, 0xabc0_1234), k6_key(9, 0xdef1_1234));
        assert_ne!(k6_key(9, 0x0000_1234), k6_key(9, 0x0000_0c34));

        let m = Model::new();
        assert_eq!(m.prev_pb, 0);
        assert_eq!(m.prev_kind, 5);
        assert_eq!(m.z, 0);
        assert_eq!(m.kind_hist, [0; 5]);
        assert_eq!(m.lit_hist, 0);
        assert_eq!(m.lit_run, 0);
        assert_eq!(m.one_run, 0);
        assert_eq!(m.gain, [0; 32]);
        assert_eq!(m.r, 0);
        assert_eq!(m.last_sym, [16; 17]);
        assert_eq!(m.shares, [57344; 5]);
        assert!(m.bias.iter().all(|&b| b == 0));
        assert_eq!(m.bit_pos, 0);
        for s in 0..N_SETS {
            assert_eq!(m.weights[s * N_INPUTS], 1 << 16);
            assert_eq!(m.weights[s * N_INPUTS + 3], 8192);
        }
    }

    #[test]
    fn rounding_shared_update_and_bias() {
        assert_eq!(rounddiv(2047, 4096), 0);
        assert_eq!(rounddiv(2048, 4096), 1);
        assert_eq!(rounddiv(-2047, 4096), 0);
        assert_eq!(rounddiv(-2048, 4096), -1);

        let mut m = Model::new();
        let pred = m.predict(2048, 5, 0, 2, 0, 0, 0);
        assert_eq!(pred.pr, 2048);
        let sel = pred.sel;
        let mut p = pred;
        p.inputs = [0; N_INPUTS];
        m.update(1, &p);
        let expect = rounddiv((4096 - 2048) * 256, 1 << 13);
        assert_eq!(m.bias[sel] as i64, expect);

        let mut m = Model::new();
        let p = m.predict(1234, 7, 4, 4, 4, 123, 0);
        let w0 = m.weights[p.sel * N_INPUTS..(p.sel + 1) * N_INPUTS].to_vec();
        let s0 = m.shared[4];
        m.update(1, &p);
        for i in 0..N_INPUTS {
            let mut d = rounddiv((4096 - p.pr) as i64 * p.inputs[i] as i64, 1 << LR_SHIFT);
            if i == SUFFIX_INPUT {
                d *= 4;
            }
            if p.share >= 32768 {
                d *= 2;
            }
            d = slow_established_step(d, p.kind, p.nsym, i);
            let g = rounddiv(d, 4);
            assert_eq!(m.shared[4][i] as i64, s0[i] as i64 + g);
            assert_eq!(m.weights[p.sel * N_INPUTS + i] as i64, w0[i] as i64 + d - g);
        }
    }

    #[test]
    fn cdf_shape_and_split() {
        assert_eq!(CTX_LIMIT, 63);
        let mut w = [0u32; 16];
        w[0] = 3000;
        w[1] = 500;
        w[2] = 300;
        w[3] = 200;
        assert_eq!(split(&w, 4, 0, 4), 1);
        w[0] = 2000;
        w[1] = 1000;
        w[2] = 500;
        w[3] = 500;
        assert_eq!(split(&w, 4, 0, 4), 1);
        assert_eq!(split(&w, 4, 0, 2), 1);
        w[0] = 999;
        w[1] = 1001;
        w[2] = 1000;
        w[3] = 1000;
        assert_eq!(split(&w, 4, 0, 4), 2);
        let shape = cdf_shape(&w, 4);
        assert_eq!(shape >> 12, 4);
        assert_eq!(cdf_shape(&w, 2), cdf_shape(&w, 2));
    }

    #[test]
    fn hedge_prior_and_share_update() {
        for &a in &[1024i32, 57344, 64512] {
            for p in 1..=4095 {
                assert_eq!(hedge_prob(a, p, p), p);
            }
        }
        for &a in &[1024i32, 20000, 57344, 64512] {
            for &m in &[1i32, 512, 2048, 3500, 4095] {
                for &b in &[1i32, 777, 2048, 3001, 4095] {
                    assert_eq!(hedge_update(a, 1, m, b), hedge_update(a, 0, 4096 - m, 4096 - b));
                }
            }
        }
        let mut m = Model::new();
        let pred = m.predict(3072, 4, 0, 2, 0, 0, 0);
        assert_eq!(pred.share, 57344);
        assert_eq!(pred.final_p, hedge_prob(57344, pred.pr, 3072));
        m.update(1, &pred);
        assert_ne!(m.shares[0], 57344);
        assert_eq!(m.shares[1..], [57344; 4]);
    }

    #[test]
    fn symbol_posterior_projection() {
        fn reference(counts: &[u16; 16], lo: usize, hi: usize, pbase: i32) -> i32 {
            let mid = (lo + hi) / 2;
            let mut a = 0u32;
            let mut n = 0u32;
            for s in lo..hi {
                let c = counts[s] as u32;
                n += c;
                if s >= mid {
                    a += c;
                }
            }
            let q = rounddiv(4096 * a as i64 + pbase as i64, n as i64 + 1);
            (stretch(q as i32) - stretch(pbase)).clamp(-768, 768)
        }
        let mut m = Model::new();
        let mut w = [0u32; 16];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = (16 - i) as u32;
        }
        m.sym_begin(&w, 16);
        let idx = m.sym_active_index;
        assert_eq!(m.predict(1234, 3, 4, 16, 16, 55, 0).inputs[SYM_INPUT], 0);
        m.sym_finish(2);
        assert_eq!(m.sym_entries[idx].counts[2], 1);
        m.sym_begin(&w, 16);
        assert_eq!(m.sym_active_counts[2], 1);
        let unseen = (8u32 << 8) | 16u32;
        assert_eq!(m.predict(1234, 3, 4, 16, unseen, 55, 0).inputs[SYM_INPUT], 0);
        assert_eq!(
            m.predict(1234, 3, 4, 16, 8u32, 55, 0).inputs[SYM_INPUT],
            reference(&m.sym_active_counts, 0, 8, 1234)
        );
        let loaded = [5u16, 3, 2, 1, 4, 0, 7, 2, 1, 1, 0, 3, 2, 4, 1, 6];
        m.sym_entries[idx].counts = loaded;
        m.sym_entries[idx].total = loaded.iter().sum();
        m.sym_begin(&w, 16);
        for lo in 0..16usize {
            for hi in (lo + 2)..=16usize {
                let node = ((lo as u32) << 8) | hi as u32;
                let got = m.predict(777, 3, 4, 16, node, 55, 0).inputs[SYM_INPUT];
                assert_eq!(got, reference(&loaded, lo, hi, 777));
            }
        }
    }

    #[test]
    fn suffix_predictor_bounds() {
        let mut m = Model::new();
        let idx = 3usize;
        let sig = (4u64 << 32) | 0x1234u64;
        m.suffix[idx] = SuffixEntry { valid: true, sig, pos: 10 };
        m.bit_pos = 50;
        m.hist = 0x1234;
        assert_eq!(m.suffix_predict(4, idx), (0, None));
        m.suffix[idx].pos = 32;
        m.bit_pos = 50;
        m.set_ring_bit(32, 1);
        m.set_ring_bit(49, 0);
        let (input, pos) = m.suffix_predict(4, idx);
        assert_eq!(pos, Some(32));
        assert!(input > 0);
        m.hist = 0x9999;
        assert_eq!(m.suffix_predict(4, idx), (0, None));
    }

    #[test]
    fn round2_run_shape_and_extra_counters() {
        let ic4 = make_icdf(4);
        let ic6 = make_icdf(6);
        let mut st = EncState { enc: BitEncoder::new(), model: Model::new() };
        assert_eq!(st.model.z, 0);
        encode_event(&mut st, &TestEvent { kind: 4, val: 0, param: 4, site: 1, icdf: ic4, p12: 2048 });
        assert_eq!(st.model.z, 1);
        assert_eq!(st.model.last_sym[4], 0);
        encode_event(&mut st, &TestEvent { kind: 4, val: 2, param: 4, site: 2, icdf: ic4, p12: 2048 });
        assert_eq!(st.model.z, 0);
        encode_event(&mut st, &TestEvent { kind: 4, val: 0, param: 6, site: 3, icdf: ic6, p12: 2048 });
        assert_eq!(st.model.z, 0);

        let mut m = Model::new();
        let mut wa = [0u32; 16];
        wa[0] = 10; wa[1] = 20; wa[2] = 5; wa[3] = 5;
        let mut wb = [0u32; 16];
        wb[0] = 1; wb[1] = 30; wb[2] = 5; wb[3] = 5;
        m.sym_begin(&wa, 4);
        let idx = m.sym_active_index;
        m.sym_entries[idx].counts[1] = 7;
        m.sym_begin(&wb, 4);
        assert_eq!(m.sym_active_index, idx);
        assert_eq!(m.sym_active_counts[1], 7);

        let mut m = Model::new();
        let site = 9u32;
        let p = m.predict(2048, site, 4, 4, 4, 55, 0x1234);
        let k5 = mix_hash(0x1234, 0);
        assert_eq!(p.idxs[4], (k5 as usize) & m.counts[4].mask());
        let k6 = mix_hash(site, 0);
        assert_eq!(p.idxs[5], (k6 as usize) & m.counts[5].mask());
        let k4 = k4_key(4, 4, 4, 0, p.pb, 55);
        assert_eq!(p.idxs[3], (k4 as usize) & m.counts[3].mask());
        assert_eq!(p.idxs[RUN_COUNTER], (mix_hash(0, p.pb) as usize) & m.counts[RUN_COUNTER].mask());
        assert_eq!(p.idxs[NODE_MOTIF_COUNTER], (k9_key(4, 4, 0) as usize) & m.counts[NODE_MOTIF_COUNTER].mask());
        assert_eq!(p.idxs[PROB_TRANS_COUNTER], (k10_key(p.pb, 0, 0) as usize) & m.counts[PROB_TRANS_COUNTER].mask());
        let b = m.predict(2048, site, 0, 2, 0, 0, 0);
        assert_eq!(b.idxs[RUN_COUNTER], 0);
        assert_eq!(b.inputs[RUN_INPUT], 0);
        assert_eq!(b.inputs[NODE_MOTIF_INPUT], 0);
        assert_eq!(b.inputs[PROB_TRANS_INPUT], 0);
    }

    #[test]
    fn round2_mixer_seeds_shifts_and_gain() {
        let mut m = Model::new();
        let mut inputs = [0i32; N_INPUTS];
        inputs[SYM_INPUT] = 256;
        inputs[LAST_SYM_INPUT] = -256;
        assert_eq!(m.raw_dot(0, 0, 0, 0, &inputs), 16384 * 256 - 8192 * 256);
        let mut cdf_inputs = [0i32; N_INPUTS];
        assert_eq!(m.raw_dot(0, 4, 4, 1024, &cdf_inputs), -8192 * 1024);
        inputs[SYM_INPUT] = 0;
        inputs[LAST_SYM_INPUT] = 0;
        let x0 = stretch(2048);
        cdf_inputs[0] = x0;
        assert_eq!(m.raw_dot(0, 4, 4, x0, &cdf_inputs), 57344 * x0 as i64);

        let mut b = Model::new();
        let mut p = b.predict(2048, 9, 0, 2, 0, 0, 0);
        p.pr = 3072;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 4;
        b.update(1, &p);
        assert_eq!(
            (b.weights[p.sel * N_INPUTS] as i64 - (1 << 16)) + b.shared[0][0] as i64,
            8
        );

        let mut w = Model::new();
        let mut p = w.predict(2048, 9, 2, 2, 1, 0, 0);
        p.pr = 3072;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 1;
        w.update(1, &p);
        assert_eq!(
            (w.weights[p.sel * N_INPUTS] as i64 - (1 << 16)) + w.shared[2][0] as i64,
            4
        );
        let mut w1 = Model::new();
        let mut p = w1.predict(2048, 9, 2, 1, 0, 0, 0);
        p.pr = 3072;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 1;
        w1.update(1, &p);
        assert_eq!(
            (w1.weights[p.sel * N_INPUTS] as i64 - (1 << 16)) + w1.shared[2][0] as i64,
            2
        );

        let mut s = Model::new();
        let mut p = s.predict(2048, 9, 4, 4, 4, 0, 0);
        p.share = 10000;
        p.pr = 2048;
        p.inputs = [0; N_INPUTS];
        p.inputs[SUFFIX_INPUT] = 2;
        s.update(1, &p);
        assert_eq!(
            (s.weights[p.sel * N_INPUTS + SUFFIX_INPUT] as i64)
                + s.shared[4][SUFFIX_INPUT] as i64, 2
        );

        let mut cdf = Model::new();
        let mut p = cdf.predict(2048, 9, 4, 6, 6, 0, 0);
        p.share = 10000;
        p.pr = 2048;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 4;
        cdf.update(1, &p);
        let err = (4096 - p.pr) as i64;
        assert_eq!(cdf.gain[p.pb as usize], rounddiv(err * p.inputs[0] as i64, 8192) as i32);
        let gap = stretch(p.pr) as i64 - p.inputs[0] as i64;
        assert_eq!(cdf.r as i64, rounddiv(err * gap, 2048));

        let mut rows = Model::new();
        let mut sels = Vec::new();
        for _ in 0..6 {
            let p = rows.predict(2048, 30, 2, 1, 0, 0, 0);
            sels.push(p.sel);
            rows.update(0, &p);
        }
        assert_eq!(sels, [256, 257, 258, 259, 260, 260]);
        let p = rows.predict(2048, 30, 2, 3, 2, 0, 0);
        assert!(p.sel < HASH_SETS);
        rows.update(0, &p);
        assert_eq!(rows.one_run, 0);
    }

    #[test]
    fn round3_helpers_and_initial_state() {
        assert_eq!(bool_k5_key(11, 0x1234), mix_hash(11, 0x1234));
        assert_eq!(wide_literal_k5_key(3, 2, 0x123456), mix_hash(mix_hash(3, 2), 0x56));
        assert_eq!(width_one_literal_k4_key(7, 2), mix_hash(7, 2));
        assert_eq!(unary_k4_key(3, 0x1234), mix_hash(3, 0x1234));
        assert_eq!(sign_scan_key(0xabcd), mix_hash(0xabcd, 0));
        assert_eq!(wide_literal_prefix_seed(2, 3, 256), 8192 * 256);
        assert_eq!(wide_literal_prefix_seed(2, 1, 256), 0);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);

        let m = Model::new();
        assert_eq!(m.gap, 0);
        assert_eq!(m.level, 0);
        assert_eq!(m.ev, 0);
        assert_eq!(m.pbh, 0);
        assert_eq!(m.prev_shape, 0);
        assert_eq!(m.wide_share, [57344; 25]);
        assert!(m.visits.iter().all(|&v| v == 0));
        assert_eq!(m.lit_l, 0);
        assert_eq!(m.one_burst, 0);
        assert_eq!(m.scan_end, 0);
        assert_eq!(m.scan_i, 0);
        assert!(!m.scan_active);
        assert!(!m.scan_ext);
        assert!(!m.scan_ext_ok);
        assert_eq!(m.scan_len, 0);
        assert_eq!(m.scan_cursor, 0);
        assert!(m.at.iter().all(|&x| x == 0));
        assert!(m.scan_list.iter().all(|&x| x == 0));
        assert!(m.sign_hist.iter().all(|&x| x == 0));
        assert_eq!(m.six, 0);
        assert_eq!(m.byte, 0);
        assert_eq!(m.gaps, 0);
        assert_eq!(m.calls, 0);
        assert_eq!(m.alphabets, 0);
        assert_eq!(m.r4_q, 0);
        assert_eq!(m.prev_entry, 0);
        assert_eq!(m.origin, 0);
        assert_eq!(m.compact, 0);
        assert_eq!(m.bool_run, 0);
        assert_eq!(m.last_n, 0);
        assert_eq!(m.counts[SCAN_SIGN_COUNTER].mask(), 65535);
        for i in 0..N_COUNTERS {
            let want = if i <= 6 {
                262143
            } else if i == 7 {
                16383
            } else if i <= 21 {
                65535
            } else if i == 24 || i == 26 {
                32767
            } else {
                16383
            };
            assert_eq!(m.counts[i].mask(), want, "counter {i}");
        }
        assert_eq!(m.tc, 0);
        assert!(m.plane.iter().all(|&x| x == 0));
        assert_eq!(m.last_sign_tok, 0);
        assert_eq!(m.typed_calls, 0);
        assert_eq!(m.newcts[0].mask(), 1023);
        assert_eq!(m.newcts[1].mask(), 255);
        assert_eq!(m.newcts[2].mask(), 16383);
        assert_eq!(m.node_tc.mask(), 16383);
        for s in 0..N_SETS {
            for i in 0..N_INPUTS {
                let want = if i == 0 {
                    1 << 16
                } else if i == 3 {
                    8192
                } else {
                    0
                };
                assert_eq!(m.weights[s * N_INPUTS + i], want);
            }
        }
    }

    #[test]
    fn round3_scan_and_literal_contexts() {
        let mut m = Model::new();
        m.scan_end = 20;
        m.scan_active = true;
        m.scan_i = 0;
        m.scan_ext = false;
        m.scan_list[0] = (20u16 << 3) | 1;
        m.scan_len = 1;
        m.scan_cursor = 0;
        m.sign_hist[20] = 5;

        let p = m.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(
            p.extra[3],
            Some((mix_hash(20, 1) as usize) & m.counts[R04_COUNTER].mask())
        );
        assert_eq!(
            p.extra[10],
            Some((sign_scan_key(5) as usize) & m.counts[SCAN_SIGN_COUNTER].mask())
        );
        assert_eq!(p.scan_sign_loc, Some(20));
        m.update(1, &p);
        assert_eq!(m.scan_cursor, 1);
        assert_eq!(m.sign_hist[20], 11);

        let mut c = Model::new();
        c.scan_end = 20;
        c.scan_active = true;
        c.scan_i = 0;
        c.scan_ext = false;
        c.at[20] = 0b1011;
        let p = c.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(
            p.extra[0],
            Some((mix_hash(20, 0) as usize) & c.counts[R01_COUNTER].mask())
        );
        let node_key = mix_hash(4, 4);
        let k2 = mix_hash(20, mix_hash(node_key, 0));
        assert_eq!(p.extra[1], Some((k2 as usize) & c.counts[R02_COUNTER].mask()));
        let k3 = mix_hash(0b1011, node_key);
        assert_eq!(p.extra[2], Some((k3 as usize) & c.counts[R03_COUNTER].mask()));

        let mut l = Model::new();
        l.hist = 0x0001_2345;
        let b = l.predict(2048, 7, 2, 3, 2, 0, 0);
        assert_eq!(
            b.idxs[4],
            (wide_literal_k5_key(3, 2, l.hist) as usize) & l.counts[4].mask()
        );
        l.hist = 0x0000_2345;
        let b = l.predict(2048, 7, 2, 3, 1, 0, 0);
        assert_eq!(
            b.idxs[4],
            (wide_literal_k5_key(3, 1, l.hist) as usize) & l.counts[4].mask()
        );
        let u = l.predict(2048, 7, 3, 5, 2, 0, 0);
        assert_eq!(
            u.idxs[3],
            (unary_k4_key(2, l.ev) as usize) & l.counts[3].mask()
        );
    }

    #[test]
    fn round3_cdf_suffix_and_selector_features() {
        let mut m = Model::new();
        m.gap = 2;
        m.level = 3;
        m.z = 7;
        m.ev = 0x0104_6207;
        m.pbh = 0x12345;
        m.prev_shape = 0x999;
        m.prev_pb = 5;
        let pbase = 1234;
        let p = m.predict(pbase, 7, 4, 4, 4, 55, 0x1234);
        let s_key = mix_hash(4, 4);
        assert_eq!(
            p.extra[5],
            Some((mix_hash((2 << 2) | 3, 7) as usize) & m.counts[R06_COUNTER].mask())
        );
        assert_eq!(
            p.extra[6],
            Some((mix_hash(s_key, 0x0104_6207) as usize) & m.counts[R07_COUNTER].mask())
        );
        assert_eq!(
            p.extra[7],
            Some((mix_hash(s_key, 0x12345) as usize) & m.counts[R08_COUNTER].mask())
        );
        assert_eq!(
            p.extra[8],
            Some((mix_hash((5 << 5) | p.pb, 0) as usize) & m.counts[R09_COUNTER].mask())
        );
        assert_eq!(
            p.extra[9],
            Some((mix_hash(7, 0x999) as usize) & m.counts[R10_COUNTER].mask())
        );

        let mut sel = Model::new();
        sel.z = 7;
        assert_eq!(sel.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 261);
        sel.z = 8;
        assert_eq!(sel.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 262);
        sel.z = 255;
        assert_eq!(sel.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 262);
        assert!(sel.predict(2048, 7, 4, 4, 4, 0, 0).sel < HASH_SETS);

        let mut bool_suffix = Model::new();
        bool_suffix.hist = 0x0000_1234;
        let idx = (mix_hash(0, bool_suffix.hist) as usize) & (SUFFIX_ENTRIES - 1);
        bool_suffix.suffix[idx] = SuffixEntry {
            valid: true,
            sig: bool_suffix.hist as u64,
            pos: 32,
        };
        bool_suffix.bit_pos = 50;
        bool_suffix.set_ring_bit(32, 1);
        let bp = bool_suffix.predict(2048, 9, 0, 2, 0, 0, 0);
        assert_eq!(bp.inputs[SUFFIX_INPUT], 512);

        let mut cdf_suffix = Model::new();
        cdf_suffix.hist = 0x1234_0000;
        let idx = (mix_hash(4, cdf_suffix.hist) as usize) & (SUFFIX_ENTRIES - 1);
        cdf_suffix.suffix[idx] = SuffixEntry {
            valid: true,
            sig: (4u64 << 32) | cdf_suffix.hist as u64,
            pos: 32,
        };
        cdf_suffix.bit_pos = 50;
        cdf_suffix.set_ring_bit(32, 1);
        let cp = cdf_suffix.predict(2048, 9, 4, 4, 4, 0, 0);
        assert_eq!(cp.inputs[SUFFIX_INPUT], 0);
        assert_eq!(cp.match_pos, Some(32));
    }

    #[test]
    fn round3_hedge_and_step_rules() {
        for &(a, bit, m, b) in &[
            (32768i32, 1u32, 2048i32, 2048i32),
            (57344, 0, 3072, 1024),
            (20000, 1, 3000, 777),
        ] {
            let post = hedge_posterior(a, bit, m, b);
            assert_eq!(
                hedge_update_literal(a, bit, m, b) as i64,
                (post + rounddiv(57344 - post, 4096)).clamp(64, 65472)
            );
            assert_eq!(
                hedge_update_cdf_narrow(a, bit, m, b) as i64,
                (post + rounddiv(32768 - post, 64)).clamp(1024, 64512)
            );
            assert_eq!(
                hedge_update(a, bit, m, b) as i64,
                (post + rounddiv(57344 - post, 256)).clamp(1024, 64512)
            );
        }
        assert_eq!(slow_established_step(3, 4, 4, 13), 2);
        assert_eq!(slow_established_step(3, 4, 4, 14), 3);
        assert_eq!(slow_established_step(3, 4, 6, 0), 3);
        assert_eq!(slow_established_step(3, 0, 2, 0), 3);

        let mut wide = Model::new();
        let p = wide.predict(3072, 9, 2, 3, 2, 0, 0);
        let old_share = wide.shares[2];
        wide.update(1, &p);
        assert_ne!(wide.wide_share[3], 57344);
        assert_eq!(wide.shares[2], old_share);

        let mut narrow = Model::new();
        let p = narrow.predict(2048, 9, 4, 6, 6, 0, 0);
        let old_p4 = narrow.shares[4];
        narrow.update(1, &p);
        assert_eq!(
            narrow.shares[4] as i64,
            hedge_update_cdf_narrow(p.share, 1, p.pr, p.base_p) as i64
        );
        assert_ne!(narrow.shares[4], old_p4);

        let mut visits = Model::new();
        for _ in 0..70 {
            let p = visits.predict(2048, 9, 0, 2, 0, 0, 0);
            visits.update(1, &p);
        }
        assert!(visits.visits.iter().any(|&v| v == 64));
    }

    #[test]
    fn round4_keys_and_context_gates() {
        assert_eq!(bool_compact_key(0x1234_5678), mix_hash(0, 0x5678));
        assert_eq!(bool_stage_key(3, 8), mix_hash(3, 8));
        assert_eq!(
            wide_compact_key(4, 2, 0x1234_5678),
            mix_hash(mix_hash(4, 2), 0x1234_5678)
        );
        assert_eq!(
            width_one_literal_k4_key(3, 0x1234_5678),
            mix_hash(3, 0x5678)
        );
        let m = Model::new();
        assert_eq!(m.counts[POS_SUFFIX_COUNTER].mask(), 16383);
        assert_eq!(m.counts[POS_EXTENT_COUNTER].mask(), 16383);
        assert_eq!(m.counts[GAP_SEQ_COUNTER].mask(), 32767);
        assert_eq!(m.counts[CALL_SEQ_COUNTER].mask(), 16383);
        assert_eq!(m.counts[ALPHABET_SEQ_COUNTER].mask(), 32767);
        assert_eq!(m.counts[R4_R07_COUNTER].mask(), 16383);
        assert_eq!(m.counts[R4_R10_COUNTER].mask(), 16383);
        assert_eq!(m.counts[R11_COUNTER].mask(), 16383);
        assert_eq!(m.counts[R13_COUNTER].mask(), 16383);
        assert_eq!(m.counts[R14_COUNTER].mask(), 16383);

        let mut m = Model::new();
        m.scan_end = 20;
        m.scan_i = 3;
        m.scan_active = true;
        m.scan_ext = false;
        m.hist = 0x1234;
        m.gaps = 0x12345;
        m.calls = 0x9bc6;
        m.alphabets = 0x3446;
        let p = m.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(
            p.extra2[0],
            Some((mix_hash(17, 0x34) as usize) & m.counts[POS_SUFFIX_COUNTER].mask())
        );
        assert_eq!(
            p.extra2[1],
            Some((mix_hash(17, 20 >> 8) as usize) & m.counts[POS_EXTENT_COUNTER].mask())
        );
        assert_eq!(
            p.extra2[2],
            Some((mix_hash(p.pb, 0x12345) as usize) & m.counts[GAP_SEQ_COUNTER].mask())
        );
        let p6 = m.predict(2048, 7, 4, 6, 0x206, 0, 0);
        let s6 = mix_hash(6, 0x206);
        assert_eq!(
            p6.extra2[3],
            Some((mix_hash(s6, 0x9bc6) as usize) & m.counts[CALL_SEQ_COUNTER].mask())
        );
        assert_eq!(
            p6.extra2[4],
            Some((mix_hash(s6, 0x3446) as usize) & m.counts[ALPHABET_SEQ_COUNTER].mask())
        );

        let mut one = Model::new();
        one.scan_list[0] = (17u16 << 3) | 1;
        one.scan_len = 1;
        one.scan_cursor = 0;
        one.prev_kind = 3;
        one.r4_q = 2;
        one.prev_entry = 166;
        let rem = one.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(
            rem.extra2[5],
            Some((mix_hash(2, 166) as usize) & one.counts[R4_R07_COUNTER].mask())
        );
        assert_eq!(rem.extra2[6], None);
        assert_eq!(rem.scan_sign_loc, None);
        one.prev_kind = 4;
        one.origin = 4;
        let sign = one.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(sign.extra2[5], None);
        assert_eq!(
            sign.extra2[6],
            Some((mix_hash(17, 4) as usize) & one.counts[R4_R10_COUNTER].mask())
        );

        let mut b = Model::new();
        b.bool_run = 2;
        b.last_n = 8;
        b.compact = 0x69cf;
        b.ev = 0x1234_5678;
        let bp = b.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(
            bp.extra2[7],
            Some((bool_compact_key(0x69cf) as usize) & b.counts[R11_COUNTER].mask())
        );
        assert_eq!(
            bp.extra2[8],
            Some((bool_stage_key(2, 8) as usize) & b.counts[R13_COUNTER].mask())
        );
        assert_eq!(
            bp.idxs[6],
            (mix_hash(0x1234_5678, 2) as usize) & b.counts[6].mask()
        );

        let mut w = Model::new();
        w.compact = 0x1234_5678;
        w.one_burst = 2;
        w.prev_entry = 166;
        let wp = w.predict(2048, 7, 2, 3, 2, 0, 0);
        assert_eq!(
            wp.extra2[9],
            Some((wide_compact_key(3, 2, 0x1234_5678) as usize) & w.counts[R14_COUNTER].mask())
        );
        let w1 = w.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(
            w1.idxs[5],
            (mix_hash(2, 166) as usize) & w.counts[5].mask()
        );

        let mut rows = Model::new();
        rows.scan_end = 40;
        rows.scan_i = 23;
        rows.scan_active = true;
        for &(at, z, expect) in &[(0u8, 7u8, 271usize), (0, 8, 272), (4, 7, 273), (4, 8, 274)] {
            rows.at[17] = at;
            rows.z = z;
            assert_eq!(rows.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 417);
            rows.scan_ext = true;
            assert_eq!(rows.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, expect);
            rows.scan_ext = false;
            assert_eq!(active_root_sel(1, 0, 0, at != 0, z), expect);
        }
        rows.scan_active = false;
        rows.z = 8;
        assert_eq!(rows.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 262);
    }

    #[test]
    fn round4_alignment_histories_and_mixer_terms() {
        let mut st = EncState { enc: BitEncoder::new(), model: Model::new() };
        st.model.scan_list[0] = (20u16 << 3) | 1;
        st.model.scan_list[1] = (17u16 << 3) | 2;
        st.model.scan_len = 2;
        st.model.scan_cursor = 0;
        st.model.prev_kind = 2;
        encode_event(&mut st, &TestEvent { kind: 2, val: 0, param: 1, site: 7, icdf: [0; 16], p12: 2048 });
        assert_eq!(st.model.scan_cursor, 1);
        assert_eq!(st.model.prev_entry, (20u32 << 3) | 1);
        encode_event(&mut st, &TestEvent { kind: 3, val: 0, param: 5, site: 8, icdf: [0; 16], p12: 2048 });
        assert_eq!(st.model.prev_kind, 3);
        assert_eq!(st.model.r4_q, 0);
        encode_event(&mut st, &TestEvent { kind: 2, val: 0, param: 1, site: 7, icdf: [0; 16], p12: 2048 });
        assert_eq!(st.model.scan_cursor, 1);
        assert_eq!(st.model.prev_entry, (17u32 << 3) | 2);
        assert_eq!(st.model.origin, 3);

        let mut h = EncState { enc: BitEncoder::new(), model: Model::new() };
        encode_event(&mut h, &TestEvent { kind: 0, val: 1, param: 2, site: 1, icdf: [0; 16], p12: 2048 });
        assert_eq!(h.model.compact, 9);
        assert_eq!(h.model.bool_run, 1);
        assert_eq!(h.model.calls, 9);
        encode_event(&mut h, &TestEvent { kind: 3, val: 0, param: 5, site: 2, icdf: [0; 16], p12: 2048 });
        assert_eq!(h.model.compact, 0x9f);
        assert_eq!(h.model.calls, 0x9c);
        assert_eq!(h.model.bool_run, 0);
        assert_eq!(h.model.r4_q, 0);
        assert_eq!(h.model.origin, 3);
        let ic6 = make_icdf(6);
        encode_event(&mut h, &TestEvent { kind: 4, val: 0, param: 6, site: 3, icdf: ic6, p12: 2048 });
        assert_eq!(h.model.calls, 0x9c6);
        assert_eq!(h.model.compact, 0x9f6);
        assert_eq!(h.model.alphabets, 6);
        assert_eq!(h.model.last_n, 6);
        assert_eq!(h.model.origin, 4);
    }

    #[test]
    fn round5_geometry_scan_counters_and_terms() {
        assert_eq!(XY[0], (0, 0));
        assert_eq!(XY[1], (0, 1));
        assert_eq!(XY[2], (1, 0));
        assert_eq!(XY[10], (0, 4));
        assert_eq!(XY[527], (31, 0));
        assert_eq!(XY[528], (1, 31));
        assert_eq!(XY[1023], (31, 31));

        let mut m = Model::new();
        m.scan_end = 20;
        m.scan_i = 2;
        m.scan_active = true;
        m.scan_ext = false;
        m.tc = 2;
        m.hist = 0x1234;
        m.plane[32 * 3 + 2] = 3;
        m.plane[32 * 3 + 3] = 1;
        m.plane[32 * 2 + 4] = 2;
        m.plane[32 * 3 + 4] = 3;
        m.plane[32 * 4 + 3] = 2;
        m.plane[32 * 2 + 5] = 1;
        let p = m.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(p.scan_idxs[0] as usize, (mix_hash(4, 3) as usize) & 1023);
        assert_eq!(p.scan_idxs[1] as usize, (mix_hash(9, 0) as usize) & 255);
        assert_eq!(p.scan_idxs[2] as usize, (mix_hash(18, 2) as usize) & 16383);
        assert_eq!(scan_mass(&m.plane, 2, 3), 9);
        assert_eq!(scan_diag_level(&m.plane, 2, 3), 3);
        m.scan_active = false;
        let q = m.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(q.scan_idxs, [u32::MAX; 3]);
        assert_eq!(q.inputs[SCAN_EDGE_INPUT], 0);
        assert_eq!(q.inputs[SCAN_MASS_INPUT], 0);
        assert_eq!(q.inputs[SCAN_TC_INPUT], 0);

        let mut inp = [0i32; N_INPUTS];
        inp[R09_INPUT] = 256;
        assert_eq!(active_root_transition_adjustment(true, &inp), -16384 * 256);
        assert_eq!(active_root_transition_adjustment(false, &inp), 0);

        assert_eq!(wide_compact_seed(2, 3, -128), -4194304);
        assert_eq!(wide_compact_seed(2, 1, 128), 0);
        assert_eq!(unary_stop_seed(3), 128 * 65536);
        assert_eq!(unary_stop_seed(2), 0);
        assert_eq!(bool_compact_seed(0, 128), 2097152);
        assert_eq!(bool_stage_seed(0, -256), -4194304);
        assert_eq!(bool_short_suffix_seed(0, 256), 4194304);
        assert_eq!(bool_compact_seed(4, 128), 0);
        assert_eq!(six_way_posterior_cancel(4, 6, 256), -16384 * 256);
        assert_eq!(six_way_posterior_cancel(4, 4, 256), 0);
        assert_eq!(non_four_call_seed(4, 6, 256), 16384 * 256);
        assert_eq!(non_four_call_seed(4, 4, 256), 0);
        assert_eq!(
            wide_cdf_departure_gain(4, 7, 100 << 16, 64),
            8192 * (100 - 64)
        );
        assert_eq!(wide_cdf_departure_gain(4, 6, 100 << 16, 64), 0);
        assert_eq!(inactive_four_way_base_slope(4, 4, false, 256), 16384 * 256);
        assert_eq!(inactive_four_way_base_slope(4, 4, true, 256), 0);
        assert_eq!(six_way_learning_step(3, 4, 6), 2);
        assert_eq!(six_way_learning_step(3, 4, 4), 3);
        assert_eq!(binary_cdf_share(4, 2, 57344), 61440);
        assert_eq!(binary_cdf_share(4, 2, 32769), 49152);
        assert_eq!(binary_cdf_share(0, 2, 32769), 32769);
    }

    #[test]
    fn round5_plane_tc_and_context_selection() {
        let mut m = Model::new();
        m.scan_end = 0;
        m.sym_end(3, 0, 0);
        assert_eq!(m.tc, 4);
        assert_eq!(m.plane[0], 1);
        m.sym_end(4, 3, 0);
        assert_eq!(m.tc, 2);
        assert_eq!(m.plane[0], 3);
        assert_eq!(m.scan_i, 1);
        assert!(m.scan_ext);
        let before = m.plane;
        m.sym_end(4, 1, 0);
        assert_eq!(m.tc, 6);
        assert_eq!(m.plane, before);
        m.sym_end(4, 0, 0);
        assert_eq!(m.tc, 7);
        assert_eq!(m.plane[0], 0);

        let mut s = Model::new();
        s.scan_active = true;
        s.scan_end = 20;
        s.scan_i = 3;
        s.plane[32 * 3 + 2] = 3;
        s.at[17] = 0;
        s.z = 0;
        let p = s.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p.sel, 417);
        let expect = active_root_sel(1, 0, 0, false, 0);
        assert_eq!(expect, 271);
        s.scan_ext = true;
        assert_eq!(s.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, expect);

        let mut b = Model::new();
        b.bool_run = 0;
        assert_eq!(b.predict(2048, 7, 0, 2, 0, 0, 0).sel, BOOL_FIRST_SEL);
        b.bool_run = 1;
        assert_eq!(b.predict(2048, 7, 0, 2, 0, 0, 0).sel, BOOL_CONT_SEL);

        assert_eq!(sign_literal_sel(0, 2), 393);
        assert_eq!(sign_literal_sel(1, 2), 398);
        assert_eq!(sign_literal_sel(2, 2), 403);
        assert_eq!(sign_literal_sel(4, 2), 408);

        let mut u = Model::new();
        u.last_sign_tok = 6;
        u.scan_list[0] = 2;
        u.scan_len = 1;
        u.scan_cursor = 0;
        let up = u.predict(2048, 7, 3, 5, 1, 0, 0);
        let key = unary_bracket_key(1, 6, 2);
        assert_eq!(up.idxs[0], (key as usize) & u.counts[0].mask());
        assert_eq!(key, mix_hash(1, 50));
    }

    #[test]
    fn round5_calibration_share_and_typed_history() {
        assert_eq!(r21_adjustment(true, true, 128, 0, 8), 256 * 65536);
        assert_eq!(r21_adjustment(true, true, 128, 0, 7), 0);
        assert_eq!(r21_adjustment(true, false, 128, 0, 8), 0);
        assert_eq!(r22_share_floor(true, 8, 12000), 57344);
        assert_eq!(r22_share_floor(true, 7, 12000), 12000);
        assert_eq!(r22_share_floor(false, 8, 12000), 12000);
        assert_eq!(r23_shrink_adjustment(true, 100 << 16, 64), -8192 * (100 - 64));
        assert_eq!(r23_shrink_adjustment(false, 100 << 16, 64), 0);
        assert_eq!(r24_adjustment(true, true, 128, 6), -256 * 65536);
        assert_eq!(r24_adjustment(true, true, 128, 5), 0);
        assert_eq!(r25_adjustment(true, true, 128, 2, 0), -256 * 65536);
        assert_eq!(r25_adjustment(true, true, 128, 2, 1), 0);

        let mut c = Model::new();
        let pc = c.predict(2048, 7, 4, 2, 2, 0, 0);
        assert_eq!(pc.share, 61440);
        assert_eq!(pc.final_p, hedge_prob(61440, pc.pr, 2048));

        let mut h = EncState { enc: BitEncoder::new(), model: Model::new() };
        encode_event(&mut h, &TestEvent { kind: 0, val: 1, param: 2, site: 1, icdf: [0; 16], p12: 2048 });
        assert_eq!(h.model.typed_calls, 18);
        encode_event(&mut h, &TestEvent { kind: 2, val: 5, param: 3, site: 2, icdf: [0; 16], p12: 2048 });
        assert_eq!(h.model.typed_calls, (18 << 5) | 23);
        encode_event(&mut h, &TestEvent { kind: 3, val: 0, param: 5, site: 3, icdf: [0; 16], p12: 2048 });
        assert_eq!(h.model.typed_calls, (18 << 10) | (23 << 5) | 31);
        let ic6 = make_icdf(6);
        encode_event(&mut h, &TestEvent { kind: 4, val: 0, param: 6, site: 4, icdf: ic6, p12: 2048 });
        assert_eq!(
            h.model.typed_calls,
            ((((18 << 5) | 23) << 5) | 31) << 5 | 6
        );
    }

    #[test]
    fn round6_r01_root_selector_axis_tc() {
        let mut m = Model::new();
        assert_eq!(XY[128], (8, 7));
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = 129;
        m.scan_i = 0;
        m.tc = 2;
        let p = m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p.sel, 444);
        m.tc = 1;
        assert_eq!(m.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 443);
        m.tc = 3;
        assert_eq!(m.predict(2048, 7, 4, 4, 0x10004, 0, 0).sel, 444);

        m.tc = 2;
        m.scan_ext = true;
        let ext = m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(ext.sel, active_root_sel(7, 1, 0, false, 0));
        assert_eq!(ext.sel, 323);
        assert_ne!(ext.sel, 444);

        m.scan_ext = false;
        let not_flagged = m.predict(2048, 7, 4, 4, 0x008, 0, 0);
        assert_eq!(
            not_flagged.sel,
            (mix_hash(mix_hash(4, 4), 0x008) as usize) & (HASH_SETS - 1)
        );
    }

    #[test]
    fn round6_r02_inner_coord_tc_selector() {
        let mut m = Model::new();
        assert_eq!(XY[24], (3, 3));
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = 25;
        m.scan_i = 0;
        m.tc = 2;
        assert_eq!(m.predict(2048, 7, 4, 4, 0x002, 0, 0).sel, 476);
        assert_eq!(m.predict(2048, 7, 4, 4, 0x004, 0, 0).sel, 508);
        assert_eq!(m.predict(2048, 7, 4, 4, 0x104, 0, 0).sel, 540);
        assert_eq!(m.predict(2048, 7, 4, 4, 0x204, 0, 0).sel, 572);
        m.tc = 1;
        assert_eq!(m.predict(2048, 7, 4, 4, 0x204, 0, 0).sel, 445 + 96 + 30);
        m.tc = 2;

        assert_eq!(XY[40], (4, 4));
        m.scan_end = 41;
        assert_eq!(m.predict(2048, 7, 4, 4, 0x204, 0, 0).sel, 572);

        m.scan_end = 25;
        m.scan_ext = true;
        let ext = m.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert_eq!(
            ext.sel,
            (mix_hash(mix_hash(4, 4), 0x204) as usize) & (HASH_SETS - 1)
        );
        assert_ne!(ext.sel, 572);

        m.scan_ext = false;
        let invalid = m.predict(2048, 7, 4, 4, 0x106, 0, 0);
        assert_eq!(
            invalid.sel,
            (mix_hash(mix_hash(4, 4), 0x106) as usize) & (HASH_SETS - 1)
        );
        assert!(invalid.sel < HASH_SETS);
    }

    #[test]
    fn round6_r03_node_tc_counter() {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = 25;
        m.scan_i = 0;
        m.tc = 2;
        let p = m.predict(2048, 7, 4, 4, 0x004, 0, 0);
        let sk = mix_hash(4, 0x004);
        let key = mix_hash(sk, 8 * 25 + 2);
        let idx = (key as usize) & m.node_tc.mask();
        assert_eq!(p.node_tc_idx, idx as u32);
        assert_eq!(
            p.inputs[NODE_TC_INPUT],
            stretch(m.node_tc.p_premasked(idx)).clamp(-768, 768)
        );
        assert_eq!(p.inputs[NODE_TC_INPUT], 0);
        assert_eq!(m.node_tc.p_premasked(idx), 2048);
        m.update(1, &p);
        assert_eq!(m.node_tc.p_premasked(idx), 3072);

        let mut cold = Model::new();
        cold.scan_active = false;
        let q = cold.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(q.node_tc_idx, u32::MAX);
        assert_eq!(q.inputs[NODE_TC_INPUT], 0);
        cold.update(1, &q);

        let mut d = Model::new();
        d.scan_active = true;
        d.scan_ext = false;
        d.scan_end = 25;
        d.scan_i = 0;
        d.tc = 2;
        let a = d.predict(2048, 7, 4, 4, 4, 0, 0);
        let b = d.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(
            a.node_tc_idx,
            (mix_hash(mix_hash(4, 4), 8 * 25 + 2) as usize & 16383) as u32
        );
        assert_eq!(
            b.node_tc_idx,
            (mix_hash(mix_hash(4, 0x10004), 8 * 25 + 2) as usize & 16383) as u32
        );
        assert_ne!(a.node_tc_idx, b.node_tc_idx);

        let mut g = Model::new();
        g.scan_active = true;
        g.scan_ext = false;
        g.scan_end = 25;
        g.scan_i = 0;
        g.tc = 2;
        let mut gp = g.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_ne!(gp.node_tc_idx, u32::MAX);
        let old_shared = g.shared[4];
        let old_row = g.weights[gp.sel * N_INPUTS..(gp.sel + 1) * N_INPUTS].to_vec();
        gp.pr = 3072;
        gp.share = 10000;
        gp.inputs = [0; N_INPUTS];
        gp.inputs[NODE_TC_INPUT] = 2;
        g.update(1, &gp);
        let base = rounddiv((4096 - 3072) * 2, 1 << LR_SHIFT);
        let d = base * 4;
        let gg = rounddiv(d, 4);
        let local_diff = g.weights[gp.sel * N_INPUTS + NODE_TC_INPUT] as i64
            - old_row[NODE_TC_INPUT] as i64;
        let shared_diff = g.shared[4][NODE_TC_INPUT] as i64 - old_shared[NODE_TC_INPUT] as i64;
        assert_eq!(local_diff, d - gg);
        assert_eq!(shared_diff, gg);
        assert_eq!(local_diff + shared_diff, d);
        assert_eq!(d, 4 * base);
    }

    #[test]
    fn round6_r04_low_pair_tc_phase_one() {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = 25;
        m.scan_i = 0;
        m.tc = 1;
        let p1 = m.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(p1.pr, squash(-256).clamp(1, 4095));
        m.tc = 2;
        let p2 = m.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(p2.pr, squash(0).clamp(1, 4095));
        m.tc = 3;
        assert_eq!(
            m.predict(2048, 7, 4, 4, 0x002, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );
        m.tc = 2;
        assert_eq!(
            m.predict(2048, 7, 4, 4, 0x004, 0, 0).pr,
            squash(-256).clamp(1, 4095)
        );
        m.scan_ext = true;
        assert_eq!(
            m.predict(2048, 7, 4, 4, 0x002, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );
    }

    #[test]
    fn round6_r05_upper_pair_base_token() {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = 25;
        m.scan_i = 0;
        m.tc = 0;
        let p = m.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert_eq!(p.pr, squash(-512).clamp(1, 4095));
        m.scan_ext = true;
        let ext = m.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert_eq!(ext.pr, squash(0).clamp(1, 4095));
        assert_ne!(ext.pr, p.pr);

        m.scan_ext = false;
        assert_eq!(
            m.predict(2048, 7, 4, 4, 0x104, 0, 0).pr,
            squash(-256).clamp(1, 4095)
        );
        assert_eq!(
            m.predict(2048, 7, 4, 4, 0x002, 0, 0).pr,
            squash(-256).clamp(1, 4095)
        );
    }

    #[test]
    fn round6_r06_base_root_tc_zero() {
        assert_eq!(r06_adjustment(true, 0, 128, 8), -160 * 65536);
        assert_eq!(r06_adjustment(true, 0, 127, 8), 0);
        assert_eq!(r06_adjustment(true, 0, 128, 7), 0);
        assert_eq!(r06_adjustment(true, 1, 128, 8), 0);
        assert_eq!(r06_adjustment(false, 0, 128, 8), 0);
    }

    #[test]
    fn round6_r07_tc_one_below_bucket_14() {
        assert_eq!(r07_adjustment(true, 1, 7), 160 * 65536);
        assert_eq!(r07_adjustment(true, 1, 13), 160 * 65536);
        assert_eq!(r07_adjustment(true, 1, 14), 0);
        assert_eq!(r07_adjustment(true, 0, 7), 0);
        assert_eq!(r07_adjustment(false, 1, 7), 0);
    }

    #[test]
    fn round6_r08_soften_very_low_base_occupancy() {
        assert_eq!(r08_adjustment(true, 7), 128 * 65536);
        assert_eq!(r08_adjustment(true, 0), 128 * 65536);
        assert_eq!(r08_adjustment(true, 8), 0);
        assert_eq!(r08_adjustment(false, 7), 0);
        assert_eq!(
            r07_adjustment(true, 1, 7) + r08_adjustment(true, 7),
            288 * 65536
        );
        assert_eq!(
            r06_adjustment(true, 0, 128, 7) + r08_adjustment(true, 7),
            128 * 65536
        );
        assert_eq!(
            r06_adjustment(true, 0, 128, 8) + r08_adjustment(true, 8),
            -160 * 65536
        );
    }

    #[test]
    fn round6_r09_tc_four_empty_neighborhood() {
        assert_eq!(r09_adjustment(true, 4, 0), 64 * 65536);
        assert_eq!(r09_adjustment(true, 4, 1), 0);
        assert_eq!(r09_adjustment(true, 3, 0), 0);
        assert_eq!(r09_adjustment(true, 5, 0), 0);
        assert_eq!(r09_adjustment(false, 4, 0), 0);
    }

    #[test]
    fn round6_r10_long_zero_run_end() {
        assert_eq!(r10_adjustment(true, 127), 0);
        assert_eq!(r10_adjustment(true, 128), 256 * 65536);
        assert_eq!(r10_adjustment(true, 255), 256 * 65536);
        assert_eq!(r10_adjustment(false, 128), 0);
        assert_eq!(r10_adjustment(false, 255), 0);
    }

    #[test]
    fn round6_r11_bool_continuation_step() {
        assert_eq!(rounddiv(-3, 2), -2);
        for &(bool_run, expect_d) in &[(1u32, -2i64), (0, -3)] {
            let mut m = Model::new();
            m.bool_run = bool_run;
            let mut p = m.predict(2048, 7, 0, 2, 0, 0, 0);
            assert_eq!(p.sel, if bool_run > 0 { BOOL_CONT_SEL } else { BOOL_FIRST_SEL });
            m.visits[p.sel] = 64;
            p.pr = 2048;
            p.inputs = [0; N_INPUTS];
            p.inputs[0] = 3;
            m.update(0, &p);
            let g = rounddiv(expect_d, 4);
            assert_eq!(m.shared[0][0] as i64, g);
            assert_eq!(
                m.weights[p.sel * N_INPUTS] as i64 - (1 << 16),
                expect_d - g
            );
            assert_eq!(
                m.weights[p.sel * N_INPUTS] as i64 - (1 << 16) + m.shared[0][0] as i64,
                expect_d
            );
        }
    }

    #[test]
    fn round6_r12_three_way_cdf_step() {
        let mut m = Model::new();
        let mut p = m.predict(2048, 7, 4, 3, 3, 0, 0);
        p.pr = 2048;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 6;
        m.update(1, &p);
        assert_eq!(m.shared[4][0] as i64, 3);
        assert_eq!(m.weights[p.sel * N_INPUTS] as i64 - (1 << 16), 9);
        assert_eq!(
            m.weights[p.sel * N_INPUTS] as i64 - (1 << 16) + m.shared[4][0] as i64,
            12
        );
    }

    #[test]
    fn round6_r13_five_way_suffix_step() {
        let mut m = Model::new();
        let mut p = m.predict(2048, 7, 4, 5, 5, 0, 0);
        p.pr = 2048;
        p.inputs = [0; N_INPUTS];
        p.inputs[SUFFIX_INPUT] = 2;
        p.inputs[LAST_SYM_INPUT] = 2;
        m.update(1, &p);
        let base = p.sel * N_INPUTS;
        assert_eq!(m.shared[4][SUFFIX_INPUT] as i64, 4);
        assert_eq!(m.weights[base + SUFFIX_INPUT] as i64, 12);
        assert_eq!(
            m.weights[base + SUFFIX_INPUT] as i64 + m.shared[4][SUFFIX_INPUT] as i64,
            16
        );
        assert_eq!(m.shared[4][LAST_SYM_INPUT] as i64, 1);
        assert_eq!(m.weights[base + LAST_SYM_INPUT] as i64, 1);
        assert_eq!(
            m.weights[base + LAST_SYM_INPUT] as i64 + m.shared[4][LAST_SYM_INPUT] as i64,
            2
        );
    }

    #[test]
    fn round6_r14_binary_cdf_step() {
        let mut m = Model::new();
        let mut p = m.predict(2048, 7, 4, 2, 2, 0, 0);
        p.pr = 2048;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 2;
        m.update(1, &p);
        assert_eq!(m.shared[4][0] as i64, 1);
        assert_eq!(m.weights[p.sel * N_INPUTS] as i64 - (1 << 16), 3);
        assert_eq!(
            m.weights[p.sel * N_INPUTS] as i64 - (1 << 16) + m.shared[4][0] as i64,
            4
        );

        let mut b = Model::new();
        b.bool_run = 0;
        let mut p = b.predict(2048, 7, 0, 2, 0, 0, 0);
        b.visits[p.sel] = 64;
        p.pr = 2048;
        p.inputs = [0; N_INPUTS];
        p.inputs[0] = 1;
        b.update(1, &p);
        assert_eq!(b.shared[0][0] as i64, 0);
        assert_eq!(b.weights[p.sel * N_INPUTS] as i64 - (1 << 16), 1);
        assert_eq!(
            b.weights[p.sel * N_INPUTS] as i64 - (1 << 16) + b.shared[0][0] as i64,
            1
        );
    }

    #[test]
    fn round6_r15_extension_share_floor() {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = true;
        m.scan_end = 20;
        m.scan_i = 3;
        m.shares[4] = 12000;
        let p = m.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(p.share, 49152);
        assert_eq!(p.final_p, hedge_prob(49152, p.pr, 2048));

        let mut h = Model::new();
        h.scan_active = true;
        h.scan_ext = true;
        h.scan_end = 20;
        h.scan_i = 3;
        h.shares[4] = 60000;
        let p = h.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(p.share, 60000);

        let mut f = Model::new();
        f.scan_active = true;
        f.scan_ext = true;
        f.scan_end = 20;
        f.scan_i = 3;
        f.z = 8;
        f.shares[4] = 12000;
        let p = f.predict(2048, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p.share, 57344);
        assert!(p.share >= 57344);

        let mut n = Model::new();
        n.scan_active = true;
        n.scan_ext = false;
        n.scan_end = 20;
        n.scan_i = 3;
        n.shares[4] = 12000;
        let p = n.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(p.share, 12000);
    }

    #[test]
    fn round6_r16_literal_leading_bit_prior() {
        assert_eq!(r16_adjustment(2, 2, 21), 0);
        assert_eq!(r16_adjustment(2, 2, 22), 384_i64 * 65536);
        assert_eq!(r16_adjustment(2, 3, 31), 0);
        assert_eq!(r16_adjustment(4, 2, 31), 0);

        let mut low = Model::new();
        low.prev_pb = 21;
        let p_low = low.predict(2048, 7, 2, 2, 1, 0, 0);
        assert_eq!(p_low.pr, 2048);
        let mut high = Model::new();
        high.prev_pb = 22;
        let p_high = high.predict(2048, 7, 2, 2, 1, 0, 0);
        let expect = squash((r16_adjustment(2, 2, 22) >> 16) as i32).clamp(1, 4095);
        assert_eq!(p_high.pr, expect);
        assert!(p_high.pr > p_low.pr);

        let mut st = EncState { enc: BitEncoder::new(), model: Model::new() };
        st.model.prev_pb = 22;
        enc_literal_impl(&mut st, 0, 2, 9);
        let trace = &st.model.trace;
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0].pr, expect);
        assert_eq!(st.model.prev_pb, 16);
        assert_eq!(r16_adjustment(2, 2, st.model.prev_pb), 0);
    }

    #[test]
    fn round6_r17_eight_way_prior_drop() {
        assert_eq!(r17_adjustment(4, 8, 0x408, 9, 14), 384_i64 * 65536);
        assert_eq!(r17_adjustment(4, 8, 0x408, 10, 14), 0);
        assert_eq!(r17_adjustment(4, 8, 0x408, 9, 13), 0);
        assert_eq!(r17_adjustment(4, 8, 8, 9, 14), 0);
        assert_eq!(r17_adjustment(4, 7, 0x408, 9, 14), 0);
        assert_eq!(r17_adjustment(4, 9, 0x408, 9, 14), 0);
        assert_eq!(r17_adjustment(2, 8, 0x408, 9, 14), 0);

        let mut gated = Model::new();
        gated.prev_pb = 14;
        assert_eq!(p_bucket(193), 9);
        let p_gate = gated.predict(193, 7, 4, 8, 0x408, 0, 0);
        let x0 = stretch(193);
        let raw = 57344_i64 * i64::from(x0);
        let base_dot = raw + wide_cdf_departure_gain(4, 8, raw, x0);
        let expect = squash(((base_dot + r17_adjustment(4, 8, 0x408, 9, 14)) >> 16) as i32)
            .clamp(1, 4095);
        let base_pr = squash((base_dot >> 16) as i32).clamp(1, 4095);
        assert_eq!(p_gate.pr, expect);
        assert!(p_gate.pr > base_pr);

        let mut off_pb = Model::new();
        off_pb.prev_pb = 14;
        assert_eq!(p_bucket(194), 10);
        let p_pb10 = off_pb.predict(194, 7, 4, 8, 0x408, 0, 0);
        let x10 = stretch(194);
        let raw10 = 57344_i64 * i64::from(x10);
        let base10 = raw10 + wide_cdf_departure_gain(4, 8, raw10, x10);
        assert_eq!(p_pb10.pr, squash((base10 >> 16) as i32).clamp(1, 4095));

        let mut off_prev = Model::new();
        off_prev.prev_pb = 13;
        let p_prev13 = off_prev.predict(193, 7, 4, 8, 0x408, 0, 0);
        assert_eq!(p_prev13.pr, base_pr);

        let mut off_node = Model::new();
        off_node.prev_pb = 14;
        let p_node8 = off_node.predict(193, 7, 4, 8, 8, 0, 0);
        assert_eq!(p_node8.pr, base_pr);
    }

    #[test]
    fn round6_r18_confident_bool_after_six_way() {
        assert_eq!(r18_adjustment(0, 26, 1), -384_i64 * 65536);
        assert_eq!(r18_adjustment(0, 25, 1), 0);
        assert_eq!(r18_adjustment(0, 26, 0), 0);
        assert_eq!(r18_adjustment(2, 26, 1), 0);

        let x0 = stretch(4069);
        let base_dot = 24576_i64 * i64::from(x0);
        let base_pr = squash((base_dot >> 16) as i32).clamp(1, 4095);
        let mut off_zero = Model::new();
        assert_eq!(p_bucket(4069), 26);
        let p_zero = off_zero.predict(4069, 7, 0, 2, 0, 0, 0);
        assert_eq!(p_zero.pr, base_pr);

        let mut gated = Model::new();
        gated.six = 1;
        let p_gate = gated.predict(4069, 7, 0, 2, 0, 0, 0);
        let expect = squash(((base_dot + r18_adjustment(0, 26, 1)) >> 16) as i32)
            .clamp(1, 4095);
        assert_eq!(p_gate.pr, expect);
        assert!(p_gate.pr < p_zero.pr);

        let mut off_pb = Model::new();
        off_pb.six = 1;
        assert_eq!(p_bucket(4068), 25);
        let p_pb25 = off_pb.predict(4068, 7, 0, 2, 0, 0, 0);
        let x25 = stretch(4068);
        assert_eq!(
            p_pb25.pr,
            squash(((24576_i64 * i64::from(x25)) >> 16) as i32).clamp(1, 4095)
        );

        let mut reset = Model::new();
        reset.six = 5;
        reset.sym_end(3, 0, 0);
        assert_eq!(reset.six, 0);
        let p_reset = reset.predict(4069, 7, 0, 2, 0, 0, 0);
        assert_eq!(p_reset.pr, base_pr);
    }

    #[test]
    fn round6_r19_bool_suffix_initial_vote() {
        assert_eq!(r19_adjustment(0, 512), 4_194_304);
        assert_eq!(r19_adjustment(0, -256), -2_097_152);
        assert_eq!(r19_adjustment(0, 0), 0);
        assert_eq!(r19_adjustment(2, 512), 0);

        let mut hit = Model::new();
        hit.hist = 0x0000_1234;
        let idx = (mix_hash(0, hit.hist) as usize) & (SUFFIX_ENTRIES - 1);
        hit.suffix[idx] = SuffixEntry { valid: true, sig: hit.hist as u64, pos: 32 };
        hit.bit_pos = 50;
        hit.set_ring_bit(32, 1);
        let p_hit = hit.predict(2048, 9, 0, 2, 0, 0, 0);
        assert_eq!(p_hit.inputs[SUFFIX_INPUT], 512);
        let expect_hit = squash((r19_adjustment(0, 512) >> 16) as i32).clamp(1, 4095);
        assert_eq!(p_hit.pr, expect_hit);
        assert!(p_hit.pr > 2048);

        let mut miss = Model::new();
        miss.hist = 0x0000_1234;
        let p_miss = miss.predict(2048, 9, 0, 2, 0, 0, 0);
        assert_eq!(p_miss.inputs[SUFFIX_INPUT], 0);
        assert_eq!(p_miss.pr, 2048);

        let mut zero_stored = Model::new();
        zero_stored.hist = 0x0000_1234;
        let idx = (mix_hash(0, zero_stored.hist) as usize) & (SUFFIX_ENTRIES - 1);
        zero_stored.suffix[idx] =
            SuffixEntry { valid: true, sig: zero_stored.hist as u64, pos: 32 };
        zero_stored.bit_pos = 50;
        let p_zero = zero_stored.predict(2048, 9, 0, 2, 0, 0, 0);
        assert_eq!(p_zero.inputs[SUFFIX_INPUT], -512);
        let expect_zero = squash((r19_adjustment(0, -512) >> 16) as i32).clamp(1, 4095);
        assert_eq!(p_zero.pr, expect_zero);
        assert!(p_zero.pr < 2048);
    }

    #[test]
    fn round6_r20_large_cdf_node_motif_seed() {
        assert_eq!(r20_adjustment(4, 7, -256), -2_097_152);
        assert_eq!(r20_adjustment(4, 7, 256), 2_097_152);
        assert_eq!(r20_adjustment(4, 6, -256), 0);
        assert_eq!(r20_adjustment(2, 7, -256), 0);
        assert_eq!(r20_adjustment(4, 16, 0), 0);

        let hist = 0x0000_1234u32;
        let node = 0x0000_0007u32;
        for &(bit, positive) in &[(1u32, true), (0u32, false)] {
            let mut m = Model::new();
            m.hist = hist;
            let idx =
                (k9_key(7, node, hist) as usize) & m.counts[NODE_MOTIF_COUNTER].mask();
            m.counts[NODE_MOTIF_COUNTER].update_premasked(idx, bit);
            let p = m.predict(2048, 9, 4, 7, node, 0, 0);
            let motif = p.inputs[NODE_MOTIF_INPUT];
            assert!(if positive { motif > 0 } else { motif < 0 });
            let expect = squash((r20_adjustment(4, 7, motif) >> 16) as i32).clamp(1, 4095);
            assert_eq!(p.pr, expect);
            if positive {
                assert!(p.pr > 2048);
            } else {
                assert!(p.pr < 2048);
            }
        }

        let mut cold = Model::new();
        cold.hist = hist;
        let p_cold = cold.predict(2048, 9, 4, 7, node, 0, 0);
        assert_eq!(p_cold.inputs[NODE_MOTIF_INPUT], 0);
        assert_eq!(p_cold.pr, 2048);

        let mut small = Model::new();
        small.hist = hist;
        let idx =
            (k9_key(6, 0x0006, hist) as usize) & small.counts[NODE_MOTIF_COUNTER].mask();
        small.counts[NODE_MOTIF_COUNTER].update_premasked(idx, 1);
        let p_six = small.predict(2048, 9, 4, 6, 0x0006, 0, 0);
        assert!(p_six.inputs[NODE_MOTIF_INPUT] > 0);
        assert_eq!(p_six.pr, 2048);
    }

    #[test]
    fn round6_r21_root_edge_seed() {
        let mut m = Model::new();
        m.scan_end = 20;
        m.scan_i = 2;
        m.scan_active = true;
        m.scan_ext = false;
        m.plane[32 * 3 + 3] = 1;
        let (x, y) = XY[17];
        let (x, y) = (u32::from(x), u32::from(y));
        let d = scan_diag_level(&m.plane, x, y);
        let idx = (mix_hash(2 * x.min(y) + u32::from(x > y), d) as usize)
            & m.newcts[0].mask();
        let base = m.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(base.pr, squash(56));

        m.newcts[0].update_premasked(idx, 1);
        let pos_edge = stretch(m.newcts[0].p_premasked(idx)).clamp(-768, 768);
        assert!(pos_edge > 0);
        let pos = m.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        let pos_dot = (56_i64 << 16) + 8192_i64 * i64::from(pos_edge);
        assert_eq!(pos.pr, squash((pos_dot >> 16) as i32).clamp(1, 4095));

        m.scan_ext = true;
        let ext = m.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(ext.pr, squash(56));
        m.scan_ext = false;

        let mut n = Model::new();
        n.scan_end = 20;
        n.scan_i = 2;
        n.scan_active = true;
        n.scan_ext = false;
        n.plane[32 * 3 + 3] = 1;
        n.newcts[0].update_premasked(idx, 0);
        let neg_edge = stretch(n.newcts[0].p_premasked(idx)).clamp(-768, 768);
        assert!(neg_edge < 0);
        let neg = n.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        let neg_dot = (56_i64 << 16) + 8192_i64 * i64::from(neg_edge);
        assert_eq!(neg.pr, squash((neg_dot >> 16) as i32).clamp(1, 4095));
    }

    #[test]
    fn round6_r22_inner_empty_neighborhood() {
        let mut m = Model::new();
        m.scan_end = 20;
        m.scan_i = 2;
        m.scan_active = true;
        let empty = m.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(empty.pr, squash(-256));

        m.plane[32 * 3 + 3] = 1;
        let mass = m.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(mass.pr, squash(0));

        let mut n = Model::new();
        n.scan_end = 20;
        n.scan_i = 2;
        n.scan_active = true;
        n.tc = 2;
        let child_empty = n.predict(2048, 7, 4, 4, 2, 55, 0);
        assert_eq!(child_empty.pr, squash(0));
        n.plane[32 * 3 + 3] = 1;
        let child_mass = n.predict(2048, 7, 4, 4, 2, 55, 0);
        assert_eq!(child_mass.pr, squash(256));

        let mut f = Model::new();
        f.scan_end = 20;
        f.scan_i = 2;
        f.scan_active = true;
        f.plane[32 * 3 + 3] = 1;
        let flagged = f.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(flagged.pr, squash(56));

        let mut e = Model::new();
        e.scan_end = 20;
        e.scan_i = 2;
        e.scan_active = true;
        e.scan_ext = true;
        let ext = e.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(ext.pr, squash(56));
    }

    #[test]
    fn round6_r23_short_scan_empty_mass() {
        let mut m = Model::new();
        m.scan_end = 127;
        m.scan_i = 0;
        m.scan_active = true;
        m.at[127] = 1;
        let short_empty = m.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(short_empty.pr, squash(-8));

        m.scan_end = 128;
        m.scan_i = 1;
        let long_empty = m.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(long_empty.pr, squash(56 - 160));

        let (x, y) = XY[126];
        let (x, y) = (x as usize, y as usize);
        m.scan_end = 127;
        m.scan_i = 0;
        m.plane[32 * (x + 1) + y] = 1;
        let short_mass = m.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(short_mass.pr, squash(56));

        let mut e = Model::new();
        e.scan_end = 127;
        e.scan_i = 0;
        e.scan_active = true;
        e.scan_ext = true;
        e.at[127] = 1;
        let ext = e.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(ext.pr, squash(56));

        let mut inner = Model::new();
        inner.scan_end = 127;
        inner.scan_i = 0;
        inner.scan_active = true;
        inner.at[127] = 1;
        let inner_p = inner.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(inner_p.pr, squash(-256));
    }

    #[test]
    fn round6_r24_non_four_k2_typed_calls() {
        let mut a = Model::new();
        a.prev_kind = 2;
        a.hist = 0x1234;
        a.typed_calls = 0x1111_2222;
        let pa = a.predict(2048, 7, 4, 6, 0x408, 55, 0);
        let mask = a.counts[1].mask();
        assert_eq!(
            pa.idxs[1],
            (mix_hash(mix_hash(6, 0x408), a.typed_calls) as usize) & mask
        );

        let mut b = Model::new();
        b.prev_kind = 2;
        b.hist = 0x1234;
        b.typed_calls = 0x3333_4444;
        let pb = b.predict(2048, 7, 4, 6, 0x408, 55, 0);
        assert_eq!(
            pb.idxs[1],
            (mix_hash(mix_hash(6, 0x408), b.typed_calls) as usize) & mask
        );
        assert_ne!(pa.idxs[1], pb.idxs[1]);

        let p2 = a.predict(2048, 7, 4, 2, 0x2, 55, 0);
        assert_eq!(
            p2.idxs[1],
            (mix_hash(mix_hash(2, 0x2), a.typed_calls) as usize) & mask
        );

        let mut c = Model::new();
        c.prev_kind = 2;
        c.hist = 0x1234;
        c.typed_calls = 0x1111_2222;
        let pc = c.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        let pbucket = p_bucket(2048);
        let tail = (c.prev_kind << 8) | (c.hist & 255);
        let expect = (mix_hash(mix_hash(4, pbucket), tail) as usize) & c.counts[1].mask();
        assert_eq!(pc.idxs[1], expect);

        let mut d = Model::new();
        d.prev_kind = 2;
        d.hist = 0x1234;
        d.typed_calls = 0xdead_beef;
        let pd = d.predict(2048, 7, 4, 4, 0x10004, 55, 0);
        assert_eq!(pd.idxs[1], expect);
    }

    #[test]
    fn round6_r25_bool_burst_lower_branch() {
        let mut m = Model::new();
        m.bool_run = 2;
        let p2 = m.predict(2048, 7, 4, 6, 4, 55, 0);
        assert_eq!(p2.pr, squash(0));
        m.bool_run = 3;
        let p3 = m.predict(2048, 7, 4, 6, 4, 55, 0);
        assert_eq!(p3.pr, squash(-128));
        m.bool_run = 7;
        let p7 = m.predict(2048, 7, 4, 6, 4, 55, 0);
        assert_eq!(p7.pr, squash(-128));

        let mut four = Model::new();
        four.bool_run = 3;
        let pf = four.predict(2048, 7, 4, 4, 4, 55, 0);
        assert_eq!(pf.pr, squash(0));

        let mut r = Model::new();
        r.bool_run = 3;
        let first = r.predict(2048, 7, 4, 6, 4, 55, 0);
        assert_eq!(first.pr, squash(-128));
        r.update(1, &first);
        assert_eq!(r.bool_run, 0);
        let next0 = r.predict(2048, 7, 4, 6, 4, 55, 0);
        r.bool_run = 2;
        let next2 = r.predict(2048, 7, 4, 6, 4, 55, 0);
        assert_eq!(next0.pr, next2.pr);
        r.bool_run = 3;
        let next3 = r.predict(2048, 7, 4, 6, 4, 55, 0);
        assert!(next3.pr < next0.pr);

        let ic6 = make_icdf(6);
        let ev = vec![
            TestEvent { kind: 0, val: 1, param: 2, site: 1, icdf: [0; 16], p12: 2048 },
            TestEvent { kind: 0, val: 1, param: 2, site: 1, icdf: [0; 16], p12: 2048 },
            TestEvent { kind: 0, val: 0, param: 2, site: 1, icdf: [0; 16], p12: 2048 },
            TestEvent { kind: 4, val: 3, param: 6, site: 2, icdf: ic6, p12: 2048 },
            TestEvent { kind: 4, val: 5, param: 6, site: 2, icdf: ic6, p12: 2048 },
        ];
        let (_, decoded, _) = run_events(&ev);
        assert_eq!(decoded, vec![1, 1, 0, 3, 5]);

        let mut h = EncState { enc: BitEncoder::new(), model: Model::new() };
        for i in 0..3u32 {
            encode_event(
                &mut h,
                &TestEvent {
                    kind: 0,
                    val: (i & 1) as usize,
                    param: 2,
                    site: 1,
                    icdf: [0; 16],
                    p12: 2048,
                },
            );
        }
        assert_eq!(h.model.bool_run, 3);
        encode_event(
            &mut h,
            &TestEvent { kind: 4, val: 0, param: 6, site: 2, icdf: ic6, p12: 2048 },
        );
        assert_eq!(h.model.bool_run, 0);
    }

    fn calibrate_prob(h: i32, k: i64) -> i32 {
        if k == 16 {
            h
        } else {
            let a = i64::from(h) * k;
            let d = a + 16 * i64::from(4096 - h);
            ((4096 * a + d / 2) / d).clamp(1, 4095) as i32
        }
    }

    fn root_state(end: u32, scan_i: u32, tc: u32) -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = end;
        m.scan_i = scan_i;
        m.tc = tc;
        m
    }

    fn seed_r09_positive(m: &mut Model, pbase: i32) {
        let pb = p_bucket(pbase);
        let key = mix_hash((m.prev_pb << 5) | pb, m.hist);
        let idx = (key as usize) & m.counts[R09_COUNTER].mask();
        m.counts[R09_COUNTER].update_premasked(idx, 1);
    }

    fn root_codec_roundtrip<F: Fn() -> Model>(
        make: F,
        pbase: i32,
        bits: &[u32],
    ) -> Vec<Prediction> {
        let mut enc_state = EncState { enc: BitEncoder::new(), model: make() };
        for &b in bits {
            enc_state.code_bit(b, pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        }
        let enc_trace = enc_state.model.trace.clone();
        let bytes = enc_state.enc.finish();
        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: make() };
        for (i, &b) in bits.iter().enumerate() {
            let got = dec_state.code_bit(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
            assert_eq!(got, b, "root codec bit {i}");
        }
        assert_eq!(enc_trace, dec_state.model.trace, "root prediction traces differ");
        enc_trace
    }

    #[test]
    fn round7_output_calibration_rounding_and_bounds() {
        for h in [1, 1454, 2048, 3099, 4095] {
            assert_eq!(calibrate_prob(h, 16), h);
        }
        for &(h, k, want) in &[
            (1, 28, 2),
            (2048, 28, 2607),
            (4095, 28, 4095),
            (1, 10, 1),
            (2048, 10, 1575),
            (4095, 10, 4094),
            (1, 22, 1),
            (2048, 22, 2371),
            (4095, 22, 4095),
            (1, 12, 1),
            (2048, 12, 1755),
            (4095, 12, 4095),
        ] {
            assert_eq!(calibrate_prob(h, k), want, "h={h} k={k}");
        }
        // 4096*a/d = 2009.500048...: half-up gives 2010, truncation 2009.
        let a = 1454i64 * 28;
        let d = a + 16 * i64::from(4096 - 1454);
        assert_eq!((4096 * a) / d, 2009);
        assert_eq!((4096 * a + d / 2) / d, 2010);
        assert_eq!(calibrate_prob(1454, 28), 2010);
        assert_eq!(calibrate_prob(1, 1), 1);
        assert_eq!(calibrate_prob(4095, 4095), 4095);
    }

    #[test]
    fn round7_r01_root_tc0_r09_transition_lift() {
        let pbase = 2048;
        let mut m = root_state(128, 0, 0);
        let base = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(base.inputs[22] < 1);
        assert_eq!(base.share, 57344);
        assert_eq!(base.final_p, hedge_prob(base.share, base.pr, base.base_p));

        seed_r09_positive(&mut m, pbase);
        let raw = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(raw.inputs[22] >= 1);
        assert_eq!(
            raw.final_p,
            calibrate_prob(hedge_prob(raw.share, raw.pr, raw.base_p), 28)
        );
        assert_ne!(raw.final_p, hedge_prob(raw.share, raw.pr, raw.base_p));

        // Compensate the fixed transition subtraction to compare pr/share.
        m.bias[raw.sel] = 64 * raw.inputs[22];
        let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p.pr, base.pr);
        assert_eq!(p.share, base.share);
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 28)
        );

        let mut tc1 = root_state(128, 0, 1);
        seed_r09_positive(&mut tc1, pbase);
        let p1 = tc1.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(p1.inputs[22] >= 1);
        assert_eq!(p1.final_p, hedge_prob(p1.share, p1.pr, p1.base_p));

        let mut short = root_state(127, 0, 0);
        seed_r09_positive(&mut short, pbase);
        let ps = short.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(ps.inputs[22] >= 1);
        assert_eq!(ps.final_p, hedge_prob(ps.share, ps.pr, ps.base_p));

        let mut ex = root_state(128, 0, 0);
        seed_r09_positive(&mut ex, pbase);
        let pn = ex.predict(pbase, 7, 4, 4, 0x0001_0005, 0, 0);
        assert!(pn.inputs[22] >= 1);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));
        let pk = ex.predict(pbase, 7, 1, 4, 0x0001_0004, 0, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let trace = root_codec_roundtrip(
            || {
                let mut m = root_state(128, 0, 0);
                seed_r09_positive(&mut m, pbase);
                m
            },
            pbase,
            &[1, 0, 1, 1, 0, 1],
        );
        assert_eq!(
            trace[0].final_p,
            calibrate_prob(hedge_prob(trace[0].share, trace[0].pr, trace[0].base_p), 28)
        );
    }

    #[test]
    fn round7_r02_root_tc1_long_scan_origin_lift() {
        let pbase = 2048;
        let mut m = root_state(129, 66, 1);
        let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(scan_r(129, 66), 63);
        assert_eq!(p.share, 57344);
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 28)
        );
        assert_ne!(p.final_p, hedge_prob(p.share, p.pr, p.base_p));

        // geo_r == 64 is outside geo_r < 64.
        let mut edge = root_state(129, 65, 1);
        let pe = edge.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(scan_r(129, 65), 64);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));

        // end == 127 is outside end >= 128 even with geo_r < 64.
        let mut short = root_state(127, 64, 1);
        let ps = short.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(scan_r(127, 64), 63);
        assert_eq!(ps.final_p, hedge_prob(ps.share, ps.pr, ps.base_p));

        // tc == 5 shares the root selector parity and has identical pr/share.
        let mut tc5 = root_state(129, 66, 5);
        let p5 = tc5.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p5.pr, p.pr);
        assert_eq!(p5.share, p.share);
        assert_eq!(p5.final_p, hedge_prob(p5.share, p5.pr, p5.base_p));
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 28)
        );

        // Excluded node / kind.
        let mut ex = root_state(129, 66, 1);
        let pn = ex.predict(pbase, 7, 4, 4, 0x0001_0005, 0, 0);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));
        let pk = ex.predict(pbase, 7, 1, 4, 0x0001_0004, 0, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let trace = root_codec_roundtrip(|| root_state(129, 66, 1), pbase, &[0, 1, 1, 0, 1]);
        assert_eq!(
            trace[0].final_p,
            calibrate_prob(hedge_prob(trace[0].share, trace[0].pr, trace[0].base_p), 28)
        );
    }

    #[test]
    fn round7_r03_root_tc2_low_base_tail_lower() {
        let mut m = root_state(128, 0, 2);
        let p = m.predict(383, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p.base_p, 383);
        assert_eq!(p.share, 57344);
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 10)
        );
        assert_ne!(p.final_p, hedge_prob(p.share, p.pr, p.base_p));

        // base_p == 384 is outside base_p < 384.
        let mut edge = root_state(128, 0, 2);
        let pe = edge.predict(384, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pe.base_p, 384);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));

        // end == 127 is outside end >= 128.
        let mut short = root_state(127, 0, 2);
        let ps = short.predict(383, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(ps.final_p, hedge_prob(ps.share, ps.pr, ps.base_p));

        // tc == 3 shares pr/share and does not fire R03 or R04.
        let mut tc3 = root_state(128, 0, 3);
        let p3 = tc3.predict(383, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p3.pr, p.pr);
        assert_eq!(p3.share, p.share);
        assert_eq!(p3.final_p, hedge_prob(p3.share, p3.pr, p3.base_p));
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 10)
        );

        // Excluded node / kind.
        let mut ex = root_state(128, 0, 2);
        let pn = ex.predict(383, 7, 4, 4, 0x0001_0005, 0, 0);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));
        let pk = ex.predict(383, 7, 1, 4, 0x0001_0004, 0, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let trace = root_codec_roundtrip(|| root_state(128, 0, 2), 383, &[1, 0, 0, 1, 1]);
        assert_eq!(
            trace[0].final_p,
            calibrate_prob(hedge_prob(trace[0].share, trace[0].pr, trace[0].base_p), 10)
        );
    }

    #[test]
    fn round7_r04_root_tc3_high_base_occupancy_lift() {
        let mut m = root_state(128, 0, 3);
        let p = m.predict(896, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p.base_p, 896);
        assert_eq!(p.share, 57344);
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 22)
        );
        assert_ne!(p.final_p, hedge_prob(p.share, p.pr, p.base_p));

        // base_p == 895 is outside base_p >= 896.
        let mut edge = root_state(128, 0, 3);
        let pe = edge.predict(895, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pe.base_p, 895);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));

        // end == 127 is outside end >= 128.
        let mut short = root_state(127, 0, 3);
        let ps = short.predict(896, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(ps.final_p, hedge_prob(ps.share, ps.pr, ps.base_p));

        // tc == 2 shares pr/share; R03 does not fire at base_p >= 896.
        let mut tc2 = root_state(128, 0, 2);
        let p2 = tc2.predict(896, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p2.pr, p.pr);
        assert_eq!(p2.share, p.share);
        assert_eq!(p2.final_p, hedge_prob(p2.share, p2.pr, p2.base_p));
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 22)
        );

        // Excluded node / kind.
        let mut ex = root_state(128, 0, 3);
        let pn = ex.predict(896, 7, 4, 4, 0x0001_0005, 0, 0);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));
        let pk = ex.predict(896, 7, 1, 4, 0x0001_0004, 0, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let trace = root_codec_roundtrip(|| root_state(128, 0, 3), 896, &[0, 0, 1, 1, 0]);
        assert_eq!(
            trace[0].final_p,
            calibrate_prob(hedge_prob(trace[0].share, trace[0].pr, trace[0].base_p), 22)
        );
    }

    #[test]
    fn round7_r05_root_tc4_short_scan_mixer_temper() {
        let pbase = 2048;
        let mut m = root_state(127, 100, 4);
        let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(scan_r(127, 100), 27);
        assert!(p.pr >= 1024);
        assert_eq!(p.share, 57344);
        assert_eq!(
            p.final_p,
            calibrate_prob(hedge_prob(p.share, p.pr, p.base_p), 12)
        );
        assert_ne!(p.final_p, hedge_prob(p.share, p.pr, p.base_p));

        // pr < 1024 side.
        let mut low = root_state(127, 100, 4);
        let pl = low.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pl.pr < 1024);
        assert_eq!(pl.final_p, hedge_prob(pl.share, pl.pr, pl.base_p));

        // end == 128 is outside end < 128 even when pr >= 1024.
        let mut long = root_state(128, 100, 4);
        let pe = long.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pe.pr >= 1024);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));

        // With nonzero neighborhood mass, tc == 5 has identical pr/share.
        let (rx, ry) = XY[26];
        let (rx, ry) = (usize::from(rx), usize::from(ry));
        let mut m_mass = root_state(127, 100, 4);
        m_mass.plane[32 * (rx + 1) + ry] = 1;
        let pm = m_mass.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pm.pr >= 1024);
        assert_eq!(
            pm.final_p,
            calibrate_prob(hedge_prob(pm.share, pm.pr, pm.base_p), 12)
        );
        let mut tc5 = root_state(127, 100, 5);
        tc5.plane[32 * (rx + 1) + ry] = 1;
        let p5 = tc5.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p5.pr, pm.pr);
        assert_eq!(p5.share, pm.share);
        assert_eq!(p5.final_p, hedge_prob(p5.share, p5.pr, p5.base_p));

        // Excluded node / kind.
        let mut ex = root_state(127, 100, 4);
        let pn = ex.predict(pbase, 7, 4, 4, 0x0001_0005, 0, 0);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));
        let pk = ex.predict(pbase, 7, 1, 4, 0x0001_0004, 0, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let trace =
            root_codec_roundtrip(|| root_state(127, 100, 4), pbase, &[1, 1, 0, 1, 0, 1]);
        assert_eq!(
            trace[0].final_p,
            calibrate_prob(hedge_prob(trace[0].share, trace[0].pr, trace[0].base_p), 12)
        );
    }

    fn calibrate_output(h: i32, k: i64) -> i32 {
        if k == 16 {
            h
        } else {
            let a = i64::from(h) * k;
            let d = a + 16 * i64::from(4096 - h);
            ((4096 * a + d / 2) / d).clamp(1, 4095) as i32
        }
    }

    fn root_model(tc: u32, end: u32, gap: u8) -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = end;
        m.scan_i = 0;
        m.tc = tc;
        m.gap = gap;
        m
    }

    fn check_root_calibration(
        p: &Prediction,
        k: i64,
        expect_share: i32,
        expect_base_p: i32,
    ) {
        let h = hedge_prob(p.share, p.pr, p.base_p);
        assert_eq!(p.share, expect_share);
        assert_eq!(p.base_p, expect_base_p);
        assert_eq!(p.final_p, calibrate_output(h, k));
        if k == 16 {
            assert_eq!(p.final_p, h);
        } else {
            assert_ne!(p.final_p, h);
        }
    }

    fn run_configured_bits<F: Fn(&mut Model)>(
        configure: F,
        entries: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) -> (Vec<u8>, Vec<u32>, Vec<Prediction>) {
        let mut enc_model = Model::new();
        configure(&mut enc_model);
        let mut enc_state = EncState { enc: BitEncoder::new(), model: enc_model };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            r8_clear_r13_wrappers(&mut enc_state.model);
            enc_state.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let enc_trace = enc_state.model.trace.clone();
        let bytes = enc_state.enc.finish();

        let mut dec_model = Model::new();
        configure(&mut dec_model);
        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: dec_model };
        let mut decoded = Vec::with_capacity(entries.len());
        for &(_, pbase, site, kind, nsym, node, tag, shape) in entries {
            r8_clear_r13_wrappers(&mut dec_state.model);
            decoded.push(dec_state.code_bit(pbase, site, kind, nsym, node, tag, shape));
        }
        assert_eq!(enc_trace, dec_state.model.trace, "prediction traces differ");
        (bytes, decoded, enc_trace)
    }

    #[test]
    fn round7_output_calibration_formula_boundaries_and_rounding() {
        let boundaries: &[(i64, [i32; 3])] = &[
            (10, [1, 1575, 4094]),
            (11, [1, 1669, 4095]),
            (13, [1, 1836, 4095]),
            (16, [1, 2048, 4095]),
            (24, [1, 2458, 4095]),
            (48, [3, 3072, 4095]),
        ];
        for &(k, expected) in boundaries {
            assert_eq!(calibrate_output(1, k), expected[0]);
            assert_eq!(calibrate_output(2048, k), expected[1]);
            assert_eq!(calibrate_output(4095, k), expected[2]);
            for h in [1i32, 2, 17, 512, 2048, 3000, 4094, 4095] {
                let out = calibrate_output(h, k);
                assert!((1..=4095).contains(&out));
            }
        }
        // k=16 is the exact identity over all probabilities.
        for h in 1..=4095 {
            assert_eq!(calibrate_output(h, 16), h);
        }
        // Half-up rounding: floor would give 1 and 2 here; the +d/2 term rounds up.
        assert_eq!(4096 * (2 * 13) / (2 * 13 + 16 * 4094), 1);
        assert_eq!(calibrate_output(2, 13), 2);
        assert_eq!(4096 * (2 * 24) / (2 * 24 + 16 * 4094), 2);
        assert_eq!(calibrate_output(2, 24), 3);
        assert_eq!(calibrate_output(3, 10), 2);
        assert_eq!(calibrate_output(4, 11), 3);
    }
    #[test]
    fn round7_r07_root_tc6_long_scan_high_base() {
        let fire = root_model(6, 128, 0).predict(896, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&fire, 24, 57344, 896);

        let long = root_model(6, 256, 0).predict(1400, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&long, 24, 57344, 1400);

        let end127 = root_model(6, 127, 0).predict(896, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&end127, 16, 57344, 896);
        let base895 = root_model(6, 128, 0).predict(895, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&base895, 16, 57344, 895);

        let tc5 = root_model(5, 128, 0).predict(896, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&tc5, 16, 57344, 896);
        let tc7 = root_model(7, 128, 0).predict(896, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&tc7, 16, 57344, 896);

        let inner = root_model(6, 128, 0).predict(896, 7, 4, 4, 0x004, 0, 0);
        check_root_calibration(&inner, 16, 57344, 896);
        let ext = {
            let mut m = root_model(6, 128, 0);
            m.scan_ext = true;
            m.predict(896, 7, 4, 4, 0x10004, 0, 0)
        };
        check_root_calibration(&ext, 16, 57344, 896);
        let other_kind = root_model(6, 128, 0).predict(896, 7, 1, 4, 0, 0, 0);
        assert_eq!(
            other_kind.final_p,
            hedge_prob(other_kind.share, other_kind.pr, other_kind.base_p)
        );

        // Repeat prediction: calibration only changes final_p; pr/share/base_p stable.
        let mut rep = root_model(6, 128, 0);
        let a = rep.predict(896, 7, 4, 4, 0x10004, 0, 0);
        let b = rep.predict(896, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(a, b);
        assert_eq!(a.pr, b.pr);
        assert_eq!(a.share, b.share);
        assert_eq!(a.base_p, b.base_p);

        // Encoder/decoder trace and roundtrip with the rule firing and not firing.
        let entries = [
            (1u32, 896i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0u32),
            (0, 896, 7, 4, 4, 0x10004, 0, 0),
            (1, 1024, 7, 4, 4, 0x004, 0, 0),
        ];
        let run = |end: u32| {
            run_configured_bits(
                |m| {
                    m.scan_active = true;
                    m.scan_ext = false;
                    m.scan_end = end;
                    m.scan_i = 0;
                    m.tc = 6;
                },
                &entries,
            )
        };
        let (_bytes_fire, decoded_fire, trace_fire) = run(128);
        let (_bytes_edge, decoded_edge, trace_edge) = run(127);
        assert_eq!(decoded_fire, decoded_edge);
        assert_eq!(decoded_fire, vec![1, 0, 1]);
        let h_fire = hedge_prob(
            trace_fire[0].share,
            trace_fire[0].pr,
            trace_fire[0].base_p,
        );
        assert_eq!(trace_fire[0].base_p, 896);
        assert_eq!(trace_fire[0].final_p, calibrate_output(h_fire, 24));
        assert_ne!(trace_fire[0].final_p, h_fire);
        let h_edge = hedge_prob(
            trace_edge[0].share,
            trace_edge[0].pr,
            trace_edge[0].base_p,
        );
        assert_eq!(trace_edge[0].final_p, h_edge);
    }

    #[test]
    fn round7_r08_root_tc7_negative_shape() {
        let mut fire_m = root_model(7, 25, 0);
        let p0 = fire_m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let idx = p0.idxs[4];
        fire_m.counts[4].update_premasked(idx, 0);
        fire_m.counts[4].update_premasked(idx, 0);
        fire_m.counts[4].update_premasked_target(idx, 10911);
        let fire = fire_m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(fire.inputs[5], -385);
        check_root_calibration(&fire, 10, 57344, 2048);

        let mut edge_m = root_model(7, 25, 0);
        let p0 = edge_m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let idx = p0.idxs[4];
        edge_m.counts[4].update_premasked(idx, 0);
        edge_m.counts[4].update_premasked(idx, 0);
        edge_m.counts[4].update_premasked_target(idx, 10913);
        let edge = edge_m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(edge.inputs[5], -384);
        check_root_calibration(&edge, 16, 57344, 2048);
        assert_eq!(hedge_prob(edge.share, edge.pr, edge.base_p), edge.final_p);

        let mut tc6 = root_model(6, 25, 0);
        let p0 = tc6.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let idx = p0.idxs[4];
        tc6.counts[4].update_premasked(idx, 0);
        tc6.counts[4].update_premasked(idx, 0);
        tc6.counts[4].update_premasked_target(idx, 10911);
        let tc6p = tc6.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(tc6p.inputs[5], -385);
        check_root_calibration(&tc6p, 16, 57344, 2048);

        let mut tc0 = root_model(0, 25, 0);
        let p0 = tc0.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let idx = p0.idxs[4];
        tc0.counts[4].update_premasked(idx, 0);
        tc0.counts[4].update_premasked(idx, 0);
        tc0.counts[4].update_premasked_target(idx, 10911);
        let tc0p = tc0.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(tc0p.inputs[5], -385);
        check_root_calibration(&tc0p, 16, 57344, 2048);

        let mut inner = root_model(7, 25, 0);
        let p0 = inner.predict(2048, 7, 4, 4, 0x004, 0, 0);
        let idx = p0.idxs[4];
        inner.counts[4].update_premasked(idx, 0);
        inner.counts[4].update_premasked(idx, 0);
        inner.counts[4].update_premasked_target(idx, 10911);
        let inner_p = inner.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(inner_p.inputs[5], -385);
        check_root_calibration(&inner_p, 16, 57344, 2048);

        let mut ext = root_model(7, 25, 0);
        let p0 = ext.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let idx = p0.idxs[4];
        ext.counts[4].update_premasked(idx, 0);
        ext.counts[4].update_premasked(idx, 0);
        ext.counts[4].update_premasked_target(idx, 10911);
        ext.scan_ext = true;
        let ext_p = ext.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(ext_p.inputs[5], -385);
        check_root_calibration(&ext_p, 16, 57344, 2048);

        let other_kind = root_model(7, 25, 0).predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(
            other_kind.final_p,
            hedge_prob(other_kind.share, other_kind.pr, other_kind.base_p)
        );

        // Repeat prediction: calibration only changes final_p; pr/share/base_p stable.
        let a = fire_m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let b = fire_m.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(a, b);
        assert_eq!(a.pr, b.pr);
        assert_eq!(a.share, b.share);

        // Encoder/decoder trace and roundtrip with R08 firing and at the edge.
        let shape_idx = |m: &Model| (mix_hash(0, 0) as usize) & m.counts[4].mask();
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0u32),
            (0, 2048, 7, 4, 4, 0x10004, 0, 0),
            (1, 2048, 7, 4, 4, 0x004, 0, 0),
        ];
        let run = |target: i32| {
            run_configured_bits(
                move |m| {
                    m.scan_active = true;
                    m.scan_ext = false;
                    m.scan_end = 25;
                    m.scan_i = 0;
                    m.tc = 7;
                    let idx = shape_idx(m);
                    m.counts[4].update_premasked(idx, 0);
                    m.counts[4].update_premasked(idx, 0);
                    if target >= 0 {
                        m.counts[4].update_premasked_target(idx, target);
                    }
                },
                &entries,
            )
        };
        let (_bytes_fire, decoded_fire, trace_fire) = run(10911);
        let (_bytes_edge, decoded_edge, trace_edge) = run(10913);
        assert_eq!(decoded_fire, decoded_edge);
        assert_eq!(decoded_fire, vec![1, 0, 1]);
        assert_eq!(trace_fire[0].inputs[5], -385);
        assert_eq!(trace_edge[0].inputs[5], -384);
        let h_fire = hedge_prob(
            trace_fire[0].share,
            trace_fire[0].pr,
            trace_fire[0].base_p,
        );
        assert_eq!(trace_fire[0].final_p, calibrate_output(h_fire, 10));
        assert_ne!(trace_fire[0].final_p, h_fire);
        let h_edge = hedge_prob(
            trace_edge[0].share,
            trace_edge[0].pr,
            trace_edge[0].base_p,
        );
        assert_eq!(trace_edge[0].final_p, h_edge);
    }

    #[test]
    fn round7_r09_inner_low_pair_saturated_confidence() {
        let mut probe = root_model(6, 128, 0);
        let mut lo = 1i32;
        let mut hi = 4095i32;
        while lo < hi {
            let mid = (lo + hi) / 2;
            let p = probe.predict(mid, 7, 4, 4, 0x002, 0, 0);
            if p.pr >= 3712 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let fire_base = lo;
        let edge_base = fire_base - 1;
        assert!(fire_base > 1);
        let edge = root_model(6, 128, 0).predict(edge_base, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(edge.base_p, edge_base);
        assert!(edge.pr < 3712);
        check_root_calibration(&edge, 16, 57344, edge_base);
        assert_eq!(hedge_prob(edge.share, edge.pr, edge.base_p), edge.final_p);

        let fire = root_model(6, 128, 0).predict(fire_base, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(fire.base_p, fire_base);
        assert!(fire.pr >= 3712);
        check_root_calibration(&fire, 11, 57344, fire_base);

        let high = root_model(6, 4096, 0).predict(4095, 7, 4, 4, 0x002, 0, 0);
        assert!(high.pr >= 3712);
        check_root_calibration(&high, 11, 57344, 4095);

        let end127 = root_model(6, 127, 0).predict(4095, 7, 4, 4, 0x002, 0, 0);
        assert!(end127.pr >= 3712);
        check_root_calibration(&end127, 16, 57344, 4095);

        let other_inner = root_model(6, 128, 0).predict(4095, 7, 4, 4, 0x004, 0, 0);
        assert!(other_inner.pr >= 3712);
        check_root_calibration(&other_inner, 16, 57344, 4095);

        let root = root_model(5, 128, 0).predict(4095, 7, 4, 4, 0x10004, 0, 0);
        check_root_calibration(&root, 16, 57344, 4095);

        let ext = {
            let mut m = root_model(6, 128, 0);
            m.scan_ext = true;
            m.predict(4095, 7, 4, 4, 0x002, 0, 0)
        };
        check_root_calibration(&ext, 16, 57344, 4095);

        let other_kind = root_model(6, 128, 0).predict(4095, 7, 1, 4, 0, 0, 0);
        assert_eq!(
            other_kind.final_p,
            hedge_prob(other_kind.share, other_kind.pr, other_kind.base_p)
        );

        // Repeat prediction: calibration only changes final_p; pr/share/base_p stable.
        let mut rep = root_model(6, 128, 0);
        let a = rep.predict(fire_base, 7, 4, 4, 0x002, 0, 0);
        let b = rep.predict(fire_base, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(a, b);
        assert_eq!(a.pr, b.pr);
        assert_eq!(a.share, b.share);

        // Encoder/decoder trace and roundtrip at both sides of pr >= 3712.
        let fire_entries = [
            (1u32, fire_base, 7u32, 4u32, 4u32, 0x002u32, 0u32, 0u32),
            (0, fire_base, 7, 4, 4, 0x002, 0, 0),
            (1, 2048, 7, 4, 4, 0x004, 0, 0),
        ];
        let edge_entries = [
            (1u32, edge_base, 7u32, 4u32, 4u32, 0x002u32, 0u32, 0u32),
            (0, edge_base, 7, 4, 4, 0x002, 0, 0),
            (1, 2048, 7, 4, 4, 0x004, 0, 0),
        ];
        let configure = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 128;
            m.scan_i = 0;
            m.tc = 6;
        };
        let (_bytes_fire, decoded_fire, trace_fire) =
            run_configured_bits(configure, &fire_entries);
        let (_bytes_edge, decoded_edge, trace_edge) =
            run_configured_bits(configure, &edge_entries);
        assert_eq!(decoded_fire, decoded_edge);
        assert_eq!(decoded_fire, vec![1, 0, 1]);
        assert!(trace_fire[0].pr >= 3712);
        assert!(trace_edge[0].pr < 3712);
        let h_fire = hedge_prob(
            trace_fire[0].share,
            trace_fire[0].pr,
            trace_fire[0].base_p,
        );
        assert_eq!(trace_fire[0].final_p, calibrate_output(h_fire, 11));
        assert_ne!(trace_fire[0].final_p, h_fire);
        let h_edge = hedge_prob(
            trace_edge[0].share,
            trace_edge[0].pr,
            trace_edge[0].base_p,
        );
        assert_eq!(trace_edge[0].final_p, h_edge);
    }

    fn round7_calibration_value(h: i32, k: i64) -> i32 {
        if k == 16 {
            h
        } else {
            let a = i64::from(h) * k;
            let d = a + 16 * i64::from(4096 - h);
            ((4096 * a + d / 2) / d).clamp(1, 4095) as i32
        }
    }

    fn round7_run_model_trace(
        enc_model: Model,
        dec_model: Model,
        steps: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) -> Vec<Prediction> {
        let mut enc = EncState { enc: BitEncoder::new(), model: enc_model };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in steps {
            r8_clear_r13_wrappers(&mut enc.model);
            enc.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let trace = enc.model.trace.clone();
        let bytes = enc.enc.finish();
        let mut dec = DecState { dec: BitDecoder::new(&bytes), model: dec_model };
        for (idx, &(bit, pbase, site, kind, nsym, node, tag, shape)) in steps.iter().enumerate() {
            r8_clear_r13_wrappers(&mut dec.model);
            assert_eq!(
                dec.code_bit(pbase, site, kind, nsym, node, tag, shape),
                bit,
                "step {idx}"
            );
        }
        assert_eq!(trace, dec.model.trace, "prediction traces differ");
        trace
    }

    #[test]
    fn round7_calibration_rounding_and_bounds() {
        for h in [1i32, 2048, 4095] {
            assert_eq!(round7_calibration_value(h, 16), h);
        }
        assert_eq!(round7_calibration_value(1, 12), 1);
        assert_eq!(round7_calibration_value(2048, 12), 1755);
        assert_eq!(round7_calibration_value(4095, 12), 4095);
        assert_eq!(round7_calibration_value(1, 48), 3);
        assert_eq!(round7_calibration_value(2048, 48), 3072);
        assert_eq!(round7_calibration_value(4095, 48), 4095);
        assert_eq!(round7_calibration_value(1, 22), 1);
        assert_eq!(round7_calibration_value(2048, 22), 2371);
        assert_eq!(round7_calibration_value(4095, 22), 4095);
        assert_eq!(round7_calibration_value(1, 28), 2);
        assert_eq!(round7_calibration_value(2048, 28), 2607);
        assert_eq!(round7_calibration_value(4095, 28), 4095);
        assert_eq!(round7_calibration_value(1, 14), 1);
        assert_eq!(round7_calibration_value(2048, 14), 1911);
        assert_eq!(round7_calibration_value(4095, 14), 4095);
    }

    #[test]
    fn round7_r11_upper_pair_tail_softening() {
        let setup = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 2;
            m
        };
        let mut hit = setup();
        let p = hit.predict(512, 7, 4, 4, 0x104, 55, 0);
        let h = hedge_prob(p.share, p.pr, p.base_p);
        assert_eq!(p.base_p, 512);
        assert_eq!(p.pr, 305);
        assert_eq!(p.share, 57344);
        assert_eq!(h, 331);
        assert_eq!(p.final_p, round7_calibration_value(h, 12));
        assert!(p.final_p < h);

        let mut miss = setup();
        let pm = miss.predict(511, 7, 4, 4, 0x104, 55, 0);
        let hm = hedge_prob(pm.share, pm.pr, pm.base_p);
        assert_eq!(pm.base_p, 511);
        assert_eq!(pm.pr, 304);
        assert_eq!(pm.share, 57344);
        assert_eq!(hm, 330);
        assert_eq!(pm.final_p, hm);

        let mut node_miss = setup();
        let pn = node_miss.predict(512, 7, 4, 4, 0x002, 55, 0);
        assert_eq!(pn.base_p, 512);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));

        let mut ext = setup();
        ext.scan_ext = true;
        let pe = ext.predict(512, 7, 4, 4, 0x104, 55, 0);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));

        let mut flagged = setup();
        let pf = flagged.predict(512, 7, 4, 4, 0x0001_0004, 55, 0);
        assert_eq!(pf.final_p, hedge_prob(pf.share, pf.pr, pf.base_p));

        let mut inactive = Model::new();
        let pi = inactive.predict(512, 7, 4, 4, 0x104, 55, 0);
        assert_eq!(pi.final_p, hedge_prob(pi.share, pi.pr, pi.base_p));

        let trace = round7_run_model_trace(
            setup(),
            setup(),
            &[
                (1, 512, 7, 4, 4, 0x104, 55, 0),
                (0, 512, 7, 4, 4, 0x104, 55, 0),
                (1, 511, 7, 4, 4, 0x104, 55, 0),
            ],
        );
        assert_eq!(trace.len(), 3);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, p.pr);
        assert_eq!(trace[0].share, p.share);
    }

    #[test]
    fn round7_r12_upper_pair_rare_tail_rescue() {
        let setup = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 128;
            m.scan_i = 2;
            m
        };
        let mut hit = setup();
        let p = hit.predict(383, 7, 4, 4, 0x204, 55, 0);
        let h = hedge_prob(p.share, p.pr, p.base_p);
        assert_eq!(p.base_p, 383);
        assert_eq!(p.pr, 92);
        assert_eq!(p.share, 57344);
        assert_eq!(h, 128);
        assert_eq!(p.final_p, round7_calibration_value(h, 48));
        assert_eq!(p.final_p, 361);
        assert!(p.final_p > h);
        assert_eq!(round7_calibration_value(1, 48), 3);
        assert_eq!(round7_calibration_value(2048, 48), 3072);
        assert_eq!(round7_calibration_value(4095, 48), 4095);
        assert_eq!(round7_calibration_value(2048, 16), 2048);

        let mut miss_base = setup();
        let pm = miss_base.predict(384, 7, 4, 4, 0x204, 55, 0);
        let hm = hedge_prob(pm.share, pm.pr, pm.base_p);
        assert_eq!(pm.base_p, 384);
        assert_eq!(pm.pr, 92);
        assert_eq!(pm.share, 57344);
        assert_eq!(hm, 129);
        assert_eq!(pm.final_p, hm);

        let mut miss_end = setup();
        miss_end.scan_end = 127;
        let pe = miss_end.predict(383, 7, 4, 4, 0x204, 55, 0);
        let he = hedge_prob(pe.share, pe.pr, pe.base_p);
        assert_eq!(pe.base_p, 383);
        assert_eq!(pe.pr, 92);
        assert_eq!(pe.share, 57344);
        assert_eq!(he, 128);
        assert_eq!(pe.final_p, he);

        let mut node_miss = setup();
        let pn = node_miss.predict(383, 7, 4, 4, 0x104, 55, 0);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));

        let mut kind_miss = setup();
        let pk = kind_miss.predict(383, 7, 2, 2, 0x204, 55, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let mut ext = setup();
        ext.scan_ext = true;
        let px = ext.predict(383, 7, 4, 4, 0x204, 55, 0);
        assert_eq!(px.final_p, hedge_prob(px.share, px.pr, px.base_p));

        let mut flagged = setup();
        let pf = flagged.predict(383, 7, 4, 4, 0x0001_0004, 55, 0);
        assert_eq!(pf.final_p, hedge_prob(pf.share, pf.pr, pf.base_p));

        let mut inactive = Model::new();
        let pi = inactive.predict(383, 7, 4, 4, 0x204, 55, 0);
        assert_eq!(pi.final_p, hedge_prob(pi.share, pi.pr, pi.base_p));

        let trace = round7_run_model_trace(
            setup(),
            setup(),
            &[
                (1, 383, 7, 4, 4, 0x204, 55, 0),
                (0, 384, 7, 4, 4, 0x204, 55, 0),
                (1, 383, 7, 4, 4, 0x204, 55, 0),
            ],
        );
        assert_eq!(trace.len(), 3);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, p.pr);
        assert_eq!(trace[0].share, p.share);
    }

    #[test]
    fn round7_r13_dense_extension_odds_lift() {
        let setup = |mass: u8| {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = true;
            m.scan_end = 20;
            m.scan_i = 2;
            let (x, y) = XY[17];
            let (x, y) = (usize::from(x), usize::from(y));
            m.plane[32 * (x + 1) + y] = mass;
            m
        };
        let mut hit = setup(3);
        let p = hit.predict(2048, 7, 4, 4, 0x104, 55, 0);
        let h = hedge_prob(p.share, p.pr, p.base_p);
        assert_eq!(p.base_p, 2048);
        assert_eq!(p.pr, 2048);
        assert_eq!(p.share, 57344);
        assert_eq!(h, 2048);
        assert_eq!(p.final_p, round7_calibration_value(h, 22));
        assert_eq!(p.final_p, 2371);
        assert!(p.final_p > h);
        assert_eq!(round7_calibration_value(1, 22), 1);
        assert_eq!(round7_calibration_value(2048, 22), 2371);
        assert_eq!(round7_calibration_value(4095, 22), 4095);
        assert_eq!(round7_calibration_value(1, 16), 1);
        assert_eq!(round7_calibration_value(4095, 16), 4095);

        let mut below = setup(2);
        let pm = below.predict(2048, 7, 4, 4, 0x104, 55, 0);
        let hm = hedge_prob(pm.share, pm.pr, pm.base_p);
        assert_eq!(pm.pr, 2048);
        assert_eq!(pm.share, 57344);
        assert_eq!(hm, 2048);
        assert_eq!(pm.final_p, hm);

        let mut no_ext = setup(3);
        no_ext.scan_ext = false;
        let pn = no_ext.predict(2048, 7, 4, 4, 0x002, 55, 0);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));

        let mut kind_miss = setup(3);
        let pk = kind_miss.predict(2048, 7, 2, 2, 0x104, 55, 0);
        assert_eq!(pk.final_p, hedge_prob(pk.share, pk.pr, pk.base_p));

        let mut inactive = setup(3);
        inactive.scan_active = false;
        let pi = inactive.predict(2048, 7, 4, 4, 0x104, 55, 0);
        assert_eq!(pi.final_p, hedge_prob(pi.share, pi.pr, pi.base_p));

        let mut nsym_miss = setup(3);
        let pns = nsym_miss.predict(2048, 7, 4, 6, 0x104, 55, 0);
        assert_eq!(pns.final_p, hedge_prob(pns.share, pns.pr, pns.base_p));

        let trace = round7_run_model_trace(
            setup(3),
            setup(3),
            &[
                (1, 2048, 7, 4, 4, 0x104, 55, 0),
                (0, 2048, 7, 4, 4, 0x104, 55, 0),
                (1, 2048, 7, 4, 4, 0x104, 55, 0),
            ],
        );
        assert_eq!(trace.len(), 3);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, p.pr);
        assert_eq!(trace[0].share, p.share);
    }

    fn round7_calibrate(h: i32, k: i64) -> i32 {
        if k == 16 {
            h
        } else {
            let a = i64::from(h) * k;
            let d = a + 16 * i64::from(4096 - h);
            ((4096 * a + d / 2) / d).clamp(1, 4095) as i32
        }
    }

    fn run_events_with<F: Fn(&mut Model)>(
        ev: &[TestEvent],
        seed: F,
    ) -> (Vec<u8>, Vec<usize>, Vec<Prediction>) {
        let mut enc_state = EncState { enc: BitEncoder::new(), model: Model::new() };
        seed(&mut enc_state.model);
        for e in ev {
            encode_event(&mut enc_state, e);
        }
        let enc_trace = enc_state.model.trace.clone();
        let bytes = enc_state.enc.finish();

        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: Model::new() };
        seed(&mut dec_state.model);
        let mut decoded = Vec::with_capacity(ev.len());
        for (idx, e) in ev.iter().enumerate() {
            let got = decode_event(&mut dec_state, e);
            assert_eq!(got, e.val, "event {idx} kind {}", e.kind);
            decoded.push(got);
        }
        assert_eq!(enc_trace, dec_state.model.trace, "prediction traces differ");
        (bytes, decoded, enc_trace)
    }

    #[test]
    fn round7_r16_non_four_five_way_high_pr() {
        assert_eq!(round7_calibrate(1, 12), 1);
        assert_eq!(round7_calibrate(2048, 12), 1755);
        assert_eq!(round7_calibrate(4095, 12), 4095);
        assert_eq!(round7_calibrate(1234, 16), 1234);
        assert_eq!(round7_calibrate(995, 12), 794);
        assert_eq!(round7_calibrate(3409, 12), 3229);
        assert_eq!(4096 * 3409 * 12 / (3409 * 12 + 16 * (4096 - 3409)), 3228);

        let mut m = Model::new();
        let mid = m.predict(2048, 7, 4, 5, 0x0005, 55, 0);
        assert_eq!(mid.pr, 2048);
        assert_eq!(mid.share, 57344);
        let hmid = hedge_prob(mid.share, mid.pr, mid.base_p);
        assert_eq!(hmid, 2048);
        assert_eq!(mid.final_p, 1755);

        let mut lo = 1i32;
        let mut hi = 4095i32;
        while lo < hi {
            let p = (lo + hi) / 2;
            if m.predict(p, 7, 4, 5, 0x0005, 55, 0).pr >= 256 {
                hi = p;
            } else {
                lo = p + 1;
            }
        }
        let above = m.predict(lo, 7, 4, 5, 0x0005, 55, 0);
        let below = m.predict(lo - 1, 7, 4, 5, 0x0005, 55, 0);
        assert!(below.pr < 256);
        assert!(above.pr >= 256);
        assert_eq!(below.share, 57344);
        assert_eq!(above.share, 57344);
        assert_eq!(below.final_p, hedge_prob(below.share, below.pr, below.base_p));
        let habove = hedge_prob(above.share, above.pr, above.base_p);
        assert_eq!(above.final_p, round7_calibrate(habove, 12));
        assert_ne!(above.final_p, habove);

        let wrong_kind = m.predict(2048, 7, 1, 5, 0x0005, 55, 0);
        let wrong_nsym = m.predict(2048, 7, 4, 4, 0x0005, 55, 0);
        assert_eq!(
            wrong_kind.final_p,
            hedge_prob(wrong_kind.share, wrong_kind.pr, wrong_kind.base_p)
        );
        assert_eq!(
            wrong_nsym.final_p,
            hedge_prob(wrong_nsym.share, wrong_nsym.pr, wrong_nsym.base_p)
        );

        let sel = mid.sel;
        m.shares[4] = 1;
        m.bias[sel] = 289_000;
        let h1 = m.predict(1, 7, 4, 5, 0x0005, 55, 0);
        assert!(h1.pr >= 256 && h1.pr < 32769);
        assert_eq!(hedge_prob(h1.share, h1.pr, h1.base_p), 1);
        assert_eq!(h1.final_p, 1);

        m.shares[4] = 57344;
        m.bias[sel] = 1_000_000;
        let h4095 = m.predict(4095, 7, 4, 5, 0x0005, 55, 0);
        assert_eq!(hedge_prob(h4095.share, h4095.pr, h4095.base_p), 4095);
        assert_eq!(h4095.final_p, 4095);

        let ic5 = make_icdf(5);
        let ev: Vec<TestEvent> = [0usize, 4, 3, 1]
            .into_iter()
            .map(|val| TestEvent {
                kind: 4,
                val,
                param: 5,
                site: 2,
                icdf: ic5,
                p12: 2048,
            })
            .collect();
        let (_, decoded, trace) = run_events_with(&ev, |_| {});
        assert_eq!(decoded, vec![0, 4, 3, 1]);
        assert!(trace.iter().any(|p| {
            p.kind == 4
                && p.nsym == 5
                && p.final_p
                    == round7_calibrate(hedge_prob(p.share, p.pr, p.base_p), 12)
                && p.final_p != hedge_prob(p.share, p.pr, p.base_p)
        }));
    }

    #[test]
    fn round7_r17_non_four_six_way_long_list_negative_r05() {
        assert_eq!(round7_calibrate(1, 14), 1);
        assert_eq!(round7_calibrate(2048, 14), 1911);
        assert_eq!(round7_calibrate(4095, 14), 4095);
        assert_eq!(round7_calibrate(1234, 16), 1234);
        assert_eq!(round7_calibrate(4, 14), 4);
        assert_eq!(4096 * 4 * 14 / (4 * 14 + 16 * (4096 - 4)), 3);
        assert_eq!(round7_calibrate(3769, 14), 3726);
        assert_eq!(4096 * 3769 * 14 / (3769 * 14 + 16 * (4096 - 3769)), 3726);

        let mut m = Model::new();
        m.scan_len = 8;
        let idx = (mix_hash(0, 0) as usize) & m.counts[15].mask();
        m.counts[15].update_premasked(idx, 0);
        let hit = m.predict(2048, 7, 4, 6, 0x0006, 55, 0);
        assert!(hit.inputs[18] < -256);
        assert_eq!(hit.share, 57344);
        let expect_pr =
            squash(((32768_i64 * i64::from(hit.inputs[18])) >> 16) as i32).clamp(1, 4095);
        assert_eq!(hit.pr, expect_pr);
        let hhit = hedge_prob(hit.share, hit.pr, hit.base_p);
        assert_eq!(hit.final_p, round7_calibrate(hhit, 14));
        assert_ne!(hit.final_p, hhit);

        m.scan_len = 7;
        let short = m.predict(2048, 7, 4, 6, 0x0006, 55, 0);
        assert_eq!(short.pr, hit.pr);
        assert_eq!(short.share, hit.share);
        assert_eq!(short.final_p, hedge_prob(short.share, short.pr, short.base_p));
        m.scan_len = 8;

        let mut pos = Model::new();
        pos.scan_len = 8;
        let pidx = (mix_hash(0, 0) as usize) & pos.counts[15].mask();
        pos.counts[15].update_premasked(pidx, 1);
        let positive = pos.predict(2048, 7, 4, 6, 0x0006, 55, 0);
        assert!(positive.inputs[18] > 0);
        assert_eq!(positive.share, 57344);
        assert_eq!(
            positive.final_p,
            hedge_prob(positive.share, positive.pr, positive.base_p)
        );

        let wrong_kind = m.predict(2048, 7, 1, 6, 0x0006, 55, 0);
        let wrong_nsym = m.predict(2048, 7, 4, 4, 0x0006, 55, 0);
        assert_eq!(
            wrong_kind.final_p,
            hedge_prob(wrong_kind.share, wrong_kind.pr, wrong_kind.base_p)
        );
        assert_eq!(
            wrong_nsym.final_p,
            hedge_prob(wrong_nsym.share, wrong_nsym.pr, wrong_nsym.base_p)
        );

        let sel = hit.sel;
        m.bias[sel] = -1_000_000;
        let h1 = m.predict(1, 7, 4, 6, 0x0006, 55, 0);
        assert_eq!(hedge_prob(h1.share, h1.pr, h1.base_p), 1);
        assert_eq!(h1.final_p, 1);
        m.bias[sel] = 1_000_000;
        let h4095 = m.predict(4095, 7, 4, 6, 0x0006, 55, 0);
        assert_eq!(hedge_prob(h4095.share, h4095.pr, h4095.base_p), 4095);
        assert_eq!(h4095.final_p, 4095);

        let ic6 = make_icdf(6);
        let ev: Vec<TestEvent> = [0usize, 5, 2, 4]
            .into_iter()
            .map(|val| TestEvent {
                kind: 4,
                val,
                param: 6,
                site: 2,
                icdf: ic6,
                p12: 2048,
            })
            .collect();
        let (_, decoded, trace) = run_events_with(&ev, |model| {
            model.scan_len = 8;
            let i = (mix_hash(0, 0) as usize) & model.counts[15].mask();
            model.counts[15].update_premasked(i, 0);
        });
        assert_eq!(decoded, vec![0, 5, 2, 4]);
        assert!(trace.iter().any(|p| {
            p.kind == 4
                && p.nsym == 6
                && p.final_p
                    == round7_calibrate(hedge_prob(p.share, p.pr, p.base_p), 14)
                && p.final_p != hedge_prob(p.share, p.pr, p.base_p)
        }));
    }

    #[test]
    fn round7_r19_non_four_eight_way_long_list_low_prev_pb() {
        assert_eq!(round7_calibrate(1, 28), 2);
        assert_eq!(round7_calibrate(2048, 28), 2607);
        assert_eq!(round7_calibrate(4095, 28), 4095);
        assert_eq!(round7_calibrate(1234, 16), 1234);
        assert_eq!(round7_calibrate(1454, 28), 2010);
        assert_eq!(4096 * 1454 * 28 / (1454 * 28 + 16 * (4096 - 1454)), 2009);
        assert_eq!(round7_calibrate(359, 28), 589);

        let mut m = Model::new();
        m.scan_len = 8;
        m.prev_pb = 9;
        let hit = m.predict(2048, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(hit.pr, 2048);
        assert_eq!(hit.share, 57344);
        let hhit = hedge_prob(hit.share, hit.pr, hit.base_p);
        assert_eq!(hhit, 2048);
        assert_eq!(hit.final_p, 2607);
        assert_eq!(hit.final_p, round7_calibrate(hhit, 28));
        assert_ne!(hit.final_p, hhit);

        m.prev_pb = 10;
        let high_pb = m.predict(2048, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(high_pb.pr, hit.pr);
        assert_eq!(high_pb.share, hit.share);
        assert_eq!(high_pb.final_p, hhit);
        m.prev_pb = 9;

        m.scan_len = 7;
        let short = m.predict(2048, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(short.pr, hit.pr);
        assert_eq!(short.share, hit.share);
        assert_eq!(short.final_p, hhit);
        m.scan_len = 8;

        let wrong_kind = m.predict(2048, 7, 1, 8, 0x0008, 55, 0);
        let wrong_nsym = m.predict(2048, 7, 4, 7, 0x0008, 55, 0);
        assert_eq!(
            wrong_kind.final_p,
            hedge_prob(wrong_kind.share, wrong_kind.pr, wrong_kind.base_p)
        );
        assert_eq!(
            wrong_nsym.final_p,
            hedge_prob(wrong_nsym.share, wrong_nsym.pr, wrong_nsym.base_p)
        );

        let sel = hit.sel;
        m.bias[sel] = -1_000_000;
        let h1 = m.predict(1, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(hedge_prob(h1.share, h1.pr, h1.base_p), 1);
        assert_eq!(h1.final_p, 2);
        m.bias[sel] = 1_000_000;
        let h4095 = m.predict(4095, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(hedge_prob(h4095.share, h4095.pr, h4095.base_p), 4095);
        assert_eq!(h4095.final_p, 4095);

        let ic8 = make_icdf(8);
        let ev: Vec<TestEvent> = [0usize, 7, 4, 6]
            .into_iter()
            .map(|val| TestEvent {
                kind: 4,
                val,
                param: 8,
                site: 2,
                icdf: ic8,
                p12: 2048,
            })
            .collect();
        let (_, decoded, trace) = run_events_with(&ev, |model| {
            model.scan_len = 8;
            model.prev_pb = 9;
        });
        assert_eq!(decoded, vec![0, 7, 4, 6]);
        assert!(trace.iter().any(|p| {
            p.kind == 4
                && p.nsym == 8
                && p.final_p
                    == round7_calibrate(hedge_prob(p.share, p.pr, p.base_p), 28)
                && p.final_p != hedge_prob(p.share, p.pr, p.base_p)
        }));
    }

    #[test]
    fn round7_r20_non_four_eight_way_short_list_positive_gap() {
        assert_eq!(round7_calibrate(1, 10), 1);
        assert_eq!(round7_calibrate(2048, 10), 1575);
        assert_eq!(round7_calibrate(4095, 10), 4094);
        assert_eq!(round7_calibrate(1234, 16), 1234);
        assert_eq!(round7_calibrate(2873, 10), 2437);
        assert_eq!(4096 * 2873 * 10 / (2873 * 10 + 16 * (4096 - 2873)), 2436);
        assert_eq!(round7_calibrate(1441, 10), 1037);

        let idx = (mix_hash(0, 0) as usize) & Model::new().counts[16].mask();
        let mut m = Model::new();
        m.counts[16].update_premasked(idx, 1);
        m.scan_len = 7;
        m.prev_pb = 10;
        let hit = m.predict(2048, 7, 4, 8, 0x0008, 55, 0);
        assert!(hit.inputs[19] >= 256);
        assert_eq!(hit.pr, 2048);
        assert_eq!(hit.share, 57344);
        let hhit = hedge_prob(hit.share, hit.pr, hit.base_p);
        assert_eq!(hhit, 2048);
        assert_eq!(hit.final_p, 1575);
        assert_eq!(hit.final_p, round7_calibrate(hhit, 10));
        assert_ne!(hit.final_p, hhit);

        let mut neg = Model::new();
        neg.counts[16].update_premasked(idx, 0);
        neg.scan_len = 7;
        neg.prev_pb = 10;
        let below = neg.predict(2048, 7, 4, 8, 0x0008, 55, 0);
        assert!(below.inputs[19] < 256);
        assert_eq!(below.pr, hit.pr);
        assert_eq!(below.share, hit.share);
        assert_eq!(below.final_p, hhit);

        m.scan_len = 8;
        let long = m.predict(2048, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(long.pr, hit.pr);
        assert_eq!(long.share, hit.share);
        assert_eq!(long.final_p, hhit);
        m.scan_len = 7;

        let wrong_kind = m.predict(2048, 7, 1, 8, 0x0008, 55, 0);
        let wrong_nsym = m.predict(2048, 7, 4, 7, 0x0008, 55, 0);
        assert_eq!(
            wrong_kind.final_p,
            hedge_prob(wrong_kind.share, wrong_kind.pr, wrong_kind.base_p)
        );
        assert_eq!(
            wrong_nsym.final_p,
            hedge_prob(wrong_nsym.share, wrong_nsym.pr, wrong_nsym.base_p)
        );

        let sel = hit.sel;
        m.bias[sel] = -1_000_000;
        let h1 = m.predict(1, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(hedge_prob(h1.share, h1.pr, h1.base_p), 1);
        assert_eq!(h1.final_p, 1);
        m.bias[sel] = 1_000_000;
        let h4095 = m.predict(4095, 7, 4, 8, 0x0008, 55, 0);
        assert_eq!(hedge_prob(h4095.share, h4095.pr, h4095.base_p), 4095);
        assert_eq!(h4095.final_p, 4094);

        let ic8 = make_icdf(8);
        let ev: Vec<TestEvent> = [0usize, 7, 4, 6]
            .into_iter()
            .map(|val| TestEvent {
                kind: 4,
                val,
                param: 8,
                site: 2,
                icdf: ic8,
                p12: 2048,
            })
            .collect();
        let (_, decoded, trace) = run_events_with(&ev, |model| {
            model.scan_len = 7;
            model.prev_pb = 10;
            let i = (mix_hash(0, 0) as usize) & model.counts[16].mask();
            model.counts[16].update_premasked(i, 1);
        });
        assert_eq!(decoded, vec![0, 7, 4, 6]);
        assert!(trace.iter().any(|p| {
            p.kind == 4
                && p.nsym == 8
                && p.inputs[19] >= 256
                && p.final_p
                    == round7_calibrate(hedge_prob(p.share, p.pr, p.base_p), 10)
                && p.final_p != hedge_prob(p.share, p.pr, p.base_p)
        }));
    }

    fn round7_calib(h: i32, k: i64) -> i32 {
        if k == 16 {
            h
        } else {
            let a = i64::from(h) * k;
            let d = a + 16 * i64::from(4096 - h);
            ((4096 * a + d / 2) / d).clamp(1, 4095) as i32
        }
    }

    fn assert_round7_wrapper(k: i64, mid: i32, high: i32) {
        for h in [1, 2048, 4095] {
            assert_eq!(round7_calib(h, 16), h);
        }
        assert_eq!(round7_calib(1, k), 1);
        assert_eq!(round7_calib(2048, k), mid);
        assert_eq!(round7_calib(4095, k), high);
        for h in 1..=4095i32 {
            let expected = if k == 16 {
                h
            } else {
                let a = i64::from(h) * k;
                let d = a + 16 * i64::from(4096 - h);
                let num = 4096 * a;
                let q = num / d;
                let r = num % d;
                let rounded = q + i64::from(2 * r >= d);
                rounded.clamp(1, 4095) as i32
            };
            assert_eq!(round7_calib(h, k), expected, "h={h} k={k}");
        }
    }

    fn round7_sign_model(bool_run: u32) -> Model {
        let mut m = Model::new();
        m.prev_kind = 5;
        m.scan_len = 1;
        m.scan_cursor = 0;
        m.scan_list[0] = (5u16 << 3) | 1;
        m.bool_run = bool_run;
        m
    }

    #[test]
    fn round7_r23_sign_after_bool_burst() {
        assert_round7_wrapper(9, 1475, 4094);

        let mut hit = round7_sign_model(4);
        let p_hit = hit.predict(2048, 7, 2, 1, 0, 0, 0);
        let h_hit = hedge_prob(p_hit.share, p_hit.pr, p_hit.base_p);
        assert_eq!(p_hit.pr, 2048);
        assert_eq!(p_hit.share, 57344);
        assert_eq!(p_hit.final_p, round7_calib(h_hit, 9));
        assert_eq!(p_hit.final_p, 1475);
        assert_ne!(p_hit.final_p, h_hit);

        let mut miss_below = round7_sign_model(3);
        let p_below = miss_below.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p_below.pr, p_hit.pr);
        assert_eq!(p_below.share, p_hit.share);
        assert_eq!(
            p_below.final_p,
            hedge_prob(p_below.share, p_below.pr, p_below.base_p)
        );

        let mut above = round7_sign_model(7);
        let p_above = above.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p_above.pr, p_hit.pr);
        assert_eq!(p_above.share, p_hit.share);
        assert_eq!(p_above.final_p, round7_calib(h_hit, 9));

        let mut no_cursor = round7_sign_model(4);
        no_cursor.scan_len = 0;
        let p_no_cursor = no_cursor.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(
            p_no_cursor.final_p,
            hedge_prob(p_no_cursor.share, p_no_cursor.pr, p_no_cursor.base_p)
        );

        let mut after_unary = round7_sign_model(4);
        after_unary.prev_kind = 3;
        let p_unary = after_unary.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(
            p_unary.final_p,
            hedge_prob(p_unary.share, p_unary.pr, p_unary.base_p)
        );

        let mut two_sym = round7_sign_model(4);
        let p_two = two_sym.predict(2048, 7, 2, 2, 1, 0, 0);
        assert_eq!(
            p_two.final_p,
            hedge_prob(p_two.share, p_two.pr, p_two.base_p)
        );

        let mut cdf = round7_sign_model(4);
        let p_cdf = cdf.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(
            p_cdf.final_p,
            hedge_prob(p_cdf.share, p_cdf.pr, p_cdf.base_p)
        );

        let ev = TestEvent {
            kind: 2,
            val: 1,
            param: 1,
            site: 7,
            icdf: [0; 16],
            p12: 2048,
        };
        let mut enc_state = EncState {
            enc: BitEncoder::new(),
            model: round7_sign_model(4),
        };
        encode_event(&mut enc_state, &ev);
        let bytes = enc_state.enc.finish();
        let mut dec_state = DecState {
            dec: BitDecoder::new(&bytes),
            model: round7_sign_model(4),
        };
        assert_eq!(decode_event(&mut dec_state, &ev), 1);
        assert_eq!(enc_state.model.trace, dec_state.model.trace);
        let p_trace = &enc_state.model.trace[0];
        assert_eq!(
            p_trace.final_p,
            round7_calib(
                hedge_prob(p_trace.share, p_trace.pr, p_trace.base_p),
                9
            )
        );
        assert_eq!(p_trace.final_p, 1475);
    }

    #[test]
    fn round7_r25_wide_literal_neutral_prefix() {
        assert_round7_wrapper(14, 1911, 4095);

        let hist = 0x1234u32;
        let node = 1u32;
        let nsym = 3u32;
        let d = (nsym - 1).saturating_sub(node).min(6);
        let prefix = hist & ((1u32 << d) - 1);
        let mut probe = Model::new();
        probe.hist = hist;
        let idx2 = (mix_hash(mix_hash(nsym, node), prefix) as usize)
            & probe.counts[1].mask();
        assert!(stretch(probe.counts[1].p_premasked(idx2)).clamp(-768, 768) < 1);

        let mut hit = Model::new();
        hit.hist = hist;
        let p_hit = hit.predict(2048, 7, 2, nsym, node, 0, 0);
        assert!(p_hit.inputs[2] < 1);
        assert_eq!(p_hit.pr, 2048);
        assert_eq!(p_hit.share, 57344);
        let h_hit = hedge_prob(p_hit.share, p_hit.pr, p_hit.base_p);
        assert_eq!(p_hit.final_p, round7_calib(h_hit, 14));
        assert_eq!(p_hit.final_p, 1911);
        assert_ne!(p_hit.final_p, h_hit);

        let mut miss = Model::new();
        miss.hist = hist;
        let mut n_updates = 0usize;
        while stretch(miss.counts[1].p_premasked(idx2)).clamp(-768, 768) < 1 {
            miss.counts[1].update_premasked(idx2, 1);
            n_updates += 1;
            assert!(n_updates < 100);
        }
        let p_miss = miss.predict(2048, 7, 2, nsym, node, 0, 0);
        assert!(p_miss.inputs[2] >= 1);
        assert_eq!(p_miss.share, 57344);
        assert_eq!(
            p_miss.final_p,
            hedge_prob(p_miss.share, p_miss.pr, p_miss.base_p)
        );
        assert!(p_miss.pr > p_hit.pr);

        let mut nsym2 = Model::new();
        nsym2.hist = hist;
        let p_nsym2 = nsym2.predict(2048, 7, 2, 2, 0, 0, 0);
        assert!(p_nsym2.inputs[2] < 1);
        assert_eq!(
            p_nsym2.final_p,
            hedge_prob(p_nsym2.share, p_nsym2.pr, p_nsym2.base_p)
        );

        let mut nsym1 = Model::new();
        nsym1.hist = hist;
        let p_nsym1 = nsym1.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(
            p_nsym1.final_p,
            hedge_prob(p_nsym1.share, p_nsym1.pr, p_nsym1.base_p)
        );

        let mut cdf = Model::new();
        let p_cdf = cdf.predict(2048, 7, 4, 4, 4, 0, 0);
        assert_eq!(
            p_cdf.final_p,
            hedge_prob(p_cdf.share, p_cdf.pr, p_cdf.base_p)
        );

        let ev = TestEvent {
            kind: 2,
            val: 5,
            param: 3,
            site: 9,
            icdf: [0; 16],
            p12: 2048,
        };
        let (_, decoded, trace) = run_events(std::slice::from_ref(&ev));
        assert_eq!(decoded, vec![5]);
        let p_trace = &trace[0];
        assert!(p_trace.inputs[2] < 1);
        assert_eq!(p_trace.final_p, 1911);
        assert_eq!(
            p_trace.final_p,
            round7_calib(
                hedge_prob(p_trace.share, p_trace.pr, p_trace.base_p),
                14
            )
        );
    }

    type R8Entry = (u32, i32, u32, u32, u32, u32, u32, u32);

    fn r8_blend(v: i32, w: i32, h: i32) -> i32 {
        ((16 - w) * h + w * v + 8) >> 4
    }

    fn r8_assert_pred_fields_eq(a: &Prediction, b: &Prediction) {
        assert_eq!(a.pr, b.pr);
        assert_eq!(a.share, b.share);
        assert_eq!(a.base_p, b.base_p);
        assert_eq!(a.sel, b.sel);
        assert_eq!(a.kind, b.kind);
        assert_eq!(a.nsym, b.nsym);
        assert_eq!(a.node, b.node);
        assert_eq!(a.pb, b.pb);
        assert_eq!(a.idxs, b.idxs);
        assert_eq!(a.inputs, b.inputs);
        assert_eq!(a.suffix_idx, b.suffix_idx);
        assert_eq!(a.extra, b.extra);
        assert_eq!(a.extra2, b.extra2);
        assert_eq!(a.scan_idxs, b.scan_idxs);
        assert_eq!(a.node_tc_idx, b.node_tc_idx);
        assert_eq!(a.scan_sign_loc, b.scan_sign_loc);
        assert_eq!(a.match_pos, b.match_pos);
    }

    fn r8_assert_state_eq(a: &Model, b: &Model, p: &Prediction) {
        assert_eq!(a.hist, b.hist);
        assert_eq!(a.kind_hist, b.kind_hist);
        assert_eq!(a.prev_kind, b.prev_kind);
        assert_eq!(a.prev_pb, b.prev_pb);
        assert_eq!(a.z, b.z);
        assert_eq!(a.gap, b.gap);
        assert_eq!(a.level, b.level);
        assert_eq!(a.ev, b.ev);
        assert_eq!(a.pbh, b.pbh);
        assert_eq!(a.prev_shape, b.prev_shape);
        assert_eq!(a.lit_hist, b.lit_hist);
        assert_eq!(a.lit_run, b.lit_run);
        assert_eq!(a.one_run, b.one_run);
        assert_eq!(a.lit_l, b.lit_l);
        assert_eq!(a.one_burst, b.one_burst);
        assert_eq!(a.scan_end, b.scan_end);
        assert_eq!(a.scan_i, b.scan_i);
        assert_eq!(a.scan_ext, b.scan_ext);
        assert_eq!(a.scan_active, b.scan_active);
        assert_eq!(a.scan_ext_ok, b.scan_ext_ok);
        assert_eq!(a.at, b.at);
        assert_eq!(a.scan_list, b.scan_list);
        assert_eq!(a.scan_len, b.scan_len);
        assert_eq!(a.scan_cursor, b.scan_cursor);
        assert_eq!(a.sign_hist, b.sign_hist);
        assert_eq!(a.six, b.six);
        assert_eq!(a.byte, b.byte);
        assert_eq!(a.gaps, b.gaps);
        assert_eq!(a.calls, b.calls);
        assert_eq!(a.alphabets, b.alphabets);
        assert_eq!(a.r4_q, b.r4_q);
        assert_eq!(a.prev_entry, b.prev_entry);
        assert_eq!(a.origin, b.origin);
        assert_eq!(a.compact, b.compact);
        assert_eq!(a.bool_run, b.bool_run);
        assert_eq!(a.last_n, b.last_n);
        assert_eq!(a.tc, b.tc);
        assert_eq!(a.plane, b.plane);
        assert_eq!(a.last_sign_tok, b.last_sign_tok);
        assert_eq!(a.typed_calls, b.typed_calls);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.shared, b.shared);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.visits, b.visits);
        assert_eq!(a.shares, b.shares);
        assert_eq!(a.wide_share, b.wide_share);
        assert_eq!(a.gain, b.gain);
        assert_eq!(a.r, b.r);
        assert_eq!(a.last_sym, b.last_sym);
        assert_eq!(a.bit_ring, b.bit_ring);
        assert_eq!(a.bit_pos, b.bit_pos);
        assert_eq!(a.sym_active_counts, b.sym_active_counts);
        assert_eq!(a.sym_active_index, b.sym_active_index);
        for i in 0..N_COUNTERS {
            assert_eq!(
                a.counts[i].p_premasked(p.idxs[i]),
                b.counts[i].p_premasked(p.idxs[i]),
                "counts[{i}] at idx {}",
                p.idxs[i]
            );
        }
        for (slot, &counter) in EXTRA_COUNTERS.iter().enumerate() {
            if let Some(idx) = p.extra[slot] {
                assert_eq!(
                    a.counts[counter].p_premasked(idx),
                    b.counts[counter].p_premasked(idx),
                    "extra counts[{counter}]"
                );
            }
        }
        for (slot, &counter) in EXTRA2_COUNTERS.iter().enumerate() {
            if let Some(idx) = p.extra2[slot] {
                assert_eq!(
                    a.counts[counter].p_premasked(idx),
                    b.counts[counter].p_premasked(idx),
                    "extra2 counts[{counter}]"
                );
            }
        }
        for (j, &idx) in p.scan_idxs.iter().enumerate() {
            if idx != u32::MAX {
                assert_eq!(a.newcts[j].p_premasked(idx as usize), b.newcts[j].p_premasked(idx as usize));
            }
        }
        if p.node_tc_idx != u32::MAX {
            assert_eq!(
                a.node_tc.p_premasked(p.node_tc_idx as usize),
                b.node_tc.p_premasked(p.node_tc_idx as usize)
            );
        }
        assert_eq!(a.suffix.len(), b.suffix.len());
        for (x, y) in a.suffix.iter().zip(b.suffix.iter()) {
            assert_eq!(x.valid, y.valid);
            assert_eq!(x.sig, y.sig);
            assert_eq!(x.pos, y.pos);
        }
        assert_eq!(a.sym_entries.len(), b.sym_entries.len());
        for (x, y) in a.sym_entries.iter().zip(b.sym_entries.iter()) {
            assert_eq!(x.valid, y.valid);
            assert_eq!(x.key, y.key);
            assert_eq!(x.counts, y.counts);
            assert_eq!(x.total, y.total);
        }
    }

    fn r8_clear_r13_wrappers(m: &mut Model) {
        m.r13_temp = [0; 5];
        m.r13_cbias = [0; 45];
        m.r13_var = [4_000_000; 5];
        m.r13_shock = 0;
        m.r13_alpha = [(0, 0); 45];
    }

    fn r8_verify_history<F, G>(
        make: F,
        entries: &[R8Entry],
        expected: G,
    ) -> Vec<Prediction>
    where
        F: Fn() -> Model,
        G: Fn(usize, &Prediction, &Prediction) -> i32,
    {
        let mut enc = EncState { enc: BitEncoder::new(), model: make() };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            r8_clear_r13_wrappers(&mut enc.model);
            enc.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let trace = enc.model.trace.clone();
        let bytes = enc.enc.finish();
        let mut dec = DecState { dec: BitDecoder::new(&bytes), model: make() };
        for (idx, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            r8_clear_r13_wrappers(&mut dec.model);
            assert_eq!(
                dec.code_bit(pbase, site, kind, nsym, node, tag, shape),
                bit,
                "r8 codec bit {idx}"
            );
        }
        assert_eq!(trace, dec.model.trace, "r8 codec traces differ");

        let mut fire = make();
        let mut base = make();
        for (idx, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            r8_clear_r13_wrappers(&mut fire);
            r8_clear_r13_wrappers(&mut base);
            let p_fire = fire.predict(pbase, site, kind, nsym, node, tag, shape);
            let saved = base.bit_pos;
            base.bit_pos = 31;
            let p_base = base.predict(pbase, site, kind, nsym, node, tag, shape);
            base.bit_pos = saved;
            r8_assert_pred_fields_eq(&p_fire, &p_base);
            assert_eq!(p_fire, trace[idx], "r8 trace mismatch at step {idx}");
            assert_eq!(p_fire.final_p, expected(idx, &p_fire, &p_base));
            fire.update(bit, &p_fire);
            base.update(bit, &p_base);
            r8_assert_state_eq(&fire, &base, &p_fire);
        }
        trace
    }

    #[test]
    fn round8_r01_root_tc0_low_pr() {
        let mut probe = root_state(127, 0, 0);
        probe.bit_pos = 32;
        let mut lo = 1i32;
        let mut hi = 4095i32;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if probe.predict(mid, 7, 4, 4, 0x0001_0004, 0, 0).pr >= 768 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let edge_pbase = lo;
        assert!(edge_pbase > 1);

        let mut below_m = root_state(127, 0, 0);
        below_m.bit_pos = 32;
        let below = below_m.predict(edge_pbase - 1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(below.pr < 768);
        let h_below = hedge_prob(below.share, below.pr, below.base_p);
        assert_eq!(below.final_p, below.pr);
        assert_ne!(below.final_p, h_below);

        let mut edge_m = root_state(127, 0, 0);
        edge_m.bit_pos = 32;
        let edge = edge_m.predict(edge_pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(edge.pr >= 768);
        let h_edge = hedge_prob(edge.share, edge.pr, edge.base_p);
        assert_eq!(edge.final_p, h_edge);

        // Extreme low and high probabilities.
        let mut low_m = root_state(127, 0, 0);
        low_m.bit_pos = 32;
        let low = low_m.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(low.pr < 768);
        assert_eq!(low.final_p, low.pr);
        let mut high_m = root_state(127, 0, 0);
        high_m.bit_pos = 32;
        let high = high_m.predict(4095, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(high.pr >= 768);
        assert_eq!(
            high.final_p,
            hedge_prob(high.share, high.pr, high.base_p)
        );

        // 31/32 committed-bit guard.
        let mut g31 = root_state(127, 0, 0);
        g31.bit_pos = 31;
        let p31 = g31.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(p31.pr < 768);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));
        assert_ne!(p31.final_p, p31.pr);

        // Non-16 k precedence: root tc0 k=28 with positive R09 transition.
        let mut k28 = root_state(128, 0, 0);
        k28.bit_pos = 32;
        seed_r09_positive(&mut k28, 1);
        let pk = k28.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pk.inputs[22] >= 1);
        assert!(pk.pr < 768);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        assert_eq!(pk.final_p, calibrate_prob(hk, 28));
        assert_ne!(pk.final_p, pk.pr);
        assert_ne!(pk.final_p, hk);

        // Off-syntax identity: wrong tc, inner, extension, inactive, kind/nsym/node.
        for &(tc, node, kind, nsym, scan_ext, active) in &[
            (0u32, 0x0000_0008u32, 4u32, 4u32, false, true),
            (1, 0x0000_0008, 4, 4, false, true),
            (0, 0x0001_0004, 4, 4, true, true),
            (0, 0x0001_0004, 4, 2, false, false),
            (0, 0x0001_0004, 1, 4, false, true),
            (0, 0x0001_0004, 4, 2, false, true),
            (0, 0x0001_0005, 4, 4, false, true),
        ] {
            let mut m = root_state(127, 0, tc);
            m.bit_pos = 32;
            m.scan_ext = scan_ext;
            m.scan_active = active;
            let p = m.predict(1, 7, kind, nsym, node, 0, 0);
            assert_eq!(
                p.final_p,
                hedge_prob(p.share, p.pr, p.base_p),
                "off-syntax tc={tc} node={node:#x} kind={kind} nsym={nsym} ext={scan_ext} active={active}"
            );
        }

        let make = || {
            let mut m = root_state(127, 0, 0);
            m.bit_pos = 32;
            m
        };
        let entries = [
            (1u32, edge_pbase - 1, 7u32, 4u32, 4u32, 0x0001_0004u32, 0u32, 0u32),
            (0, edge_pbase - 1, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, 1, 7, 4, 4, 0x0001_0004, 0, 0),
            (0, 640, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, 1, 7, 4, 4, 0x0005, 0, 0),
        ];
        let trace = r8_verify_history(make, &entries, |_idx, p, pbase| {
            if p.kind == 4
                && p.nsym == 4
                && p.node == 0x0001_0004
                && p.pr < 768
                && p.final_p == p.pr
            {
                p.pr
            } else {
                pbase.final_p
            }
        });
        assert_eq!(trace[0].final_p, trace[0].pr);
        assert_eq!(trace[0].pr, below.pr);
    }

    #[test]
    fn round8_r02_root_tc1_upward_departure_blend() {
        let pbase = 2048;
        let probe = {
            let mut m = root_state(127, 0, 1);
            m.bit_pos = 32;
            m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0)
        };
        let sel = probe.sel;
        let build = |bias: i32| {
            let mut m = root_state(127, 0, 1);
            m.bit_pos = 32;
            m.bias[sel] = bias;
            m
        };
        let mut lo = -600_000i32;
        let mut hi = 600_000i32;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mut m = build(mid);
            let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
            if p.pr - p.base_p >= 512 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let edge_bias = lo;
        let mut below_m = build(edge_bias - 1);
        let below = below_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(below.pr - below.base_p < 512);
        assert!(below.pr - below.base_p >= 509);
        assert_eq!(below.final_p, hedge_prob(below.share, below.pr, below.base_p));

        let mut fire_m = build(edge_bias);
        let fire = fire_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(fire.pr - fire.base_p >= 512);
        let h = hedge_prob(fire.share, fire.pr, fire.base_p);
        assert_eq!(squash(0), 2048);
        assert_eq!(fire.inputs[15], 0);
        let neutral = r8_blend(2048, 4, h);
        assert_eq!(fire.final_p, neutral);
        assert_ne!(fire.final_p, h);

        // Extreme recurrence votes.
        let idx = fire.extra[1].expect("R02 input counter must be active");
        let mut hi_m = build(edge_bias);
        for _ in 0..40 {
            hi_m.counts[R02_COUNTER].update_premasked(idx, 1);
        }
        let hi_v = hi_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        // Re-seed after predicting (predict is read-only for counters).
        assert_eq!(hi_v.inputs[15], 768);
        let h_hi = hedge_prob(hi_v.share, hi_v.pr, hi_v.base_p);
        assert_eq!(hi_v.final_p, r8_blend(squash(768), 4, h_hi));
        assert_ne!(hi_v.final_p, neutral);

        let mut lo_m = build(edge_bias);
        for _ in 0..40 {
            lo_m.counts[R02_COUNTER].update_premasked(idx, 0);
        }
        let lo_v = lo_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(lo_v.inputs[15], -768);
        let h_lo = hedge_prob(lo_v.share, lo_v.pr, lo_v.base_p);
        assert_eq!(lo_v.final_p, r8_blend(squash(-768), 4, h_lo));
        assert_ne!(lo_v.final_p, neutral);

        // 31/32 committed-bit guard.
        let mut g31 = build(edge_bias);
        g31.bit_pos = 31;
        let p31 = g31.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(p31.pr - p31.base_p >= 512);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));

        // Non-16 k precedence: root tc1 long-scan origin lift k=28.
        let mut kprobe = root_state(129, 66, 1);
        kprobe.bit_pos = 32;
        let kp0 = kprobe.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        let ksel = kp0.sel;
        let kbuild = |bias: i32| {
            let mut m = root_state(129, 66, 1);
            m.bit_pos = 32;
            m.bias[ksel] = bias;
            m
        };
        let mut klo = -600_000i32;
        let mut khi = 600_000i32;
        while klo < khi {
            let mid = klo + (khi - klo) / 2;
            let mut m = kbuild(mid);
            let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
            if p.pr - p.base_p >= 512 {
                khi = mid;
            } else {
                klo = mid + 1;
            }
        }
        let mut k28 = kbuild(klo);
        let pk = k28.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pk.pr - pk.base_p >= 512);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        let blend_k = r8_blend(squash(pk.inputs[15]), 4, hk);
        assert_eq!(pk.final_p, calibrate_prob(hk, 28));
        assert_ne!(pk.final_p, blend_k);

        // Off-syntax identity with condition true.
        for &(tc, node, kind, nsym, scan_ext, active) in &[
            (0u32, 0x0000_0008u32, 4u32, 4u32, false, true),
            (1, 0x0000_0008, 4, 4, false, true),
            (0, 0x0001_0004, 4, 4, true, true),
            (0, 0x0001_0004, 4, 2, false, false),
            (0, 0x0001_0004, 1, 4, false, true),
            (0, 0x0001_0004, 4, 2, false, true),
            (0, 0x0001_0005, 4, 4, false, true),
        ] {
            let mut m = root_state(127, 0, tc);
            m.bit_pos = 32;
            m.scan_ext = scan_ext;
            m.scan_active = active;
            let p0 = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            m.bias[p0.sel] = 500_000;
            let p = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            assert!(p.pr - p.base_p >= 512);
            assert_eq!(
                p.final_p,
                hedge_prob(p.share, p.pr, p.base_p),
                "off-syntax tc={tc} node={node:#x} kind={kind} nsym={nsym} ext={scan_ext} active={active}"
            );
        }

        let make = || build(edge_bias);
        let entries = [
            (1u32, pbase, 7u32, 4u32, 4u32, 0x0001_0004u32, 0u32, 0u32),
            (0, pbase, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, pbase, 7, 4, 4, 0x0001_0004, 0, 0),
            (0, pbase, 7, 4, 4, 0x0000_0008, 0, 0),
            (1, pbase, 7, 4, 4, 0x0001_0005, 0, 0),
        ];
        let trace = r8_verify_history(make, &entries, |idx, p, pbase_pred| {
            if idx < 3 {
                assert!(p.kind == 4 && p.nsym == 4 && p.node == 0x0001_0004);
                assert!(p.pr - p.base_p >= 512);
                let h = hedge_prob(p.share, p.pr, p.base_p);
                r8_blend(squash(p.inputs[15]), 4, h)
            } else {
                pbase_pred.final_p
            }
        });
        assert_eq!(trace[0].final_p, neutral);
    }

    #[test]
    fn round8_r03_root_tc2_strong_recurrence() {
        let pbase = 2048;
        let probe = {
            let mut m = root_state(127, 0, 2);
            m.bit_pos = 32;
            m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0)
        };
        let idx = probe.extra[1].expect("R02 input counter must be active");
        let seeded = |target: i32| {
            let mut m = root_state(127, 0, 2);
            m.bit_pos = 32;
            for _ in 0..3 {
                m.counts[R02_COUNTER].update_premasked_target(idx, target);
            }
            m
        };
        let mut lo = 0i32;
        let mut hi = 65535i32;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let m = seeded(mid);
            let v = stretch(m.counts[R02_COUNTER].p_premasked(idx)).clamp(-768, 768);
            if v >= 384 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let fire_target = lo;
        let mut below_m = seeded(fire_target - 1);
        let below = below_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(below.inputs[15] < 384);
        assert_eq!(below.inputs[15], 383);
        assert_eq!(below.final_p, hedge_prob(below.share, below.pr, below.base_p));

        let mut fire_m = seeded(fire_target);
        let fire = fire_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(fire.inputs[15] >= 384);
        assert_eq!(fire.inputs[15], 384);
        assert_ne!(fire.final_p, hedge_prob(fire.share, fire.pr, fire.base_p));
        assert_eq!(fire.final_p, fire.pr);

        // Neutral and extreme recurrence votes.
        let neutral = {
            let mut m = root_state(127, 0, 2);
            m.bit_pos = 32;
            m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0)
        };
        assert_eq!(neutral.inputs[15], 0);
        assert_eq!(neutral.final_p, hedge_prob(neutral.share, neutral.pr, neutral.base_p));

        let mut pos_m = root_state(127, 0, 2);
        pos_m.bit_pos = 32;
        for _ in 0..40 {
            pos_m.counts[R02_COUNTER].update_premasked(idx, 1);
        }
        let pos = pos_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pos.inputs[15], 768);
        assert_eq!(pos.final_p, pos.pr);

        let mut neg_m = root_state(127, 0, 2);
        neg_m.bit_pos = 32;
        for _ in 0..40 {
            neg_m.counts[R02_COUNTER].update_premasked(idx, 0);
        }
        let neg = neg_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(neg.inputs[15], -768);
        assert_eq!(neg.final_p, hedge_prob(neg.share, neg.pr, neg.base_p));

        // Extreme pr values on the fire side.
        for &pb in &[1i32, 4095i32] {
            let mut m = seeded(fire_target);
            let p = m.predict(pb, 7, 4, 4, 0x0001_0004, 0, 0);
            assert_eq!(p.inputs[15], 384);
            assert_eq!(p.final_p, p.pr);
        }

        // 31/32 committed-bit guard.
        let mut g31 = seeded(fire_target);
        g31.bit_pos = 31;
        let p31 = g31.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p31.inputs[15], 384);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));

        // Non-16 k precedence: root tc2 low base k=10.
        let low_probe = {
            let mut m = root_state(128, 0, 2);
            m.bit_pos = 32;
            m.predict(383, 7, 4, 4, 0x0001_0004, 0, 0)
        };
        let low_idx = low_probe.extra[1].expect("R02 input counter active");
        let mut k10 = root_state(128, 0, 2);
        k10.bit_pos = 32;
        for _ in 0..40 {
            k10.counts[R02_COUNTER].update_premasked(low_idx, 1);
        }
        let pk = k10.predict(383, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pk.base_p, 383);
        assert!(pk.inputs[15] >= 384);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        assert_eq!(pk.final_p, calibrate_prob(hk, 10));
        assert_ne!(pk.final_p, pk.pr);

        // Off-syntax identity with condition true.
        for &(tc, node, kind, nsym, scan_ext, active) in &[
            (0u32, 0x0000_0008u32, 4u32, 4u32, false, true),
            (1, 0x0000_0008, 4, 4, false, true),
            (0, 0x0001_0004, 4, 4, true, true),
            (0, 0x0001_0004, 4, 2, false, false),
            (0, 0x0001_0004, 1, 4, false, true),
            (0, 0x0001_0004, 4, 2, false, true),
            (0, 0x0001_0005, 4, 4, false, true),
        ] {
            let mut m = root_state(127, 0, tc);
            m.bit_pos = 32;
            m.scan_ext = scan_ext;
            m.scan_active = active;
            let p0 = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            if let Some(i) = p0.extra[1] {
                for _ in 0..40 {
                    m.counts[R02_COUNTER].update_premasked(i, 1);
                }
            }
            let p = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            if p0.extra[1].is_some() {
                assert_eq!(p.inputs[15], 768);
            }
            assert_eq!(
                p.final_p,
                hedge_prob(p.share, p.pr, p.base_p),
                "off-syntax tc={tc} node={node:#x} kind={kind} nsym={nsym} ext={scan_ext} active={active}"
            );
        }

        let make = || seeded(fire_target);
        let entries = [
            (1u32, pbase, 7u32, 4u32, 4u32, 0x0001_0004u32, 0u32, 0u32),
            (1, pbase, 7, 4, 4, 0x0001_0004, 0, 0),
            (0, pbase, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, pbase, 7, 4, 4, 0x0000_0008, 0, 0),
            (1, pbase, 7, 4, 4, 0x0001_0005, 0, 0),
        ];
        let trace = r8_verify_history(make, &entries, |idx, p, pbase_pred| {
            if idx < 3 {
                assert!(p.kind == 4 && p.nsym == 4 && p.node == 0x0001_0004);
                assert!(p.inputs[15] >= 384);
                p.pr
            } else {
                pbase_pred.final_p
            }
        });
        assert_eq!(trace[0].final_p, trace[0].pr);
        assert_eq!(trace[0].inputs[15], 384);
    }

    #[test]
    fn round8_r04_root_tc3_high_occupancy_base_anchor() {
        let mut below_m = root_state(127, 0, 3);
        below_m.bit_pos = 32;
        let below = below_m.predict(2047, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(below.base_p, 2047);
        let h_below = hedge_prob(below.share, below.pr, below.base_p);
        assert_eq!(below.final_p, h_below);

        let mut fire_m = root_state(127, 0, 3);
        fire_m.bit_pos = 32;
        let fire = fire_m.predict(2048, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(fire.base_p, 2048);
        let h_fire = hedge_prob(fire.share, fire.pr, fire.base_p);
        let expected = r8_blend(2048, 12, h_fire);
        assert_eq!(fire.final_p, expected);
        assert_ne!(fire.final_p, h_fire);

        // Extreme base_p values: low side no fire, high side blend.
        let mut low_m = root_state(127, 0, 3);
        low_m.bit_pos = 32;
        let low = low_m.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(low.base_p, 1);
        assert_eq!(low.final_p, hedge_prob(low.share, low.pr, low.base_p));
        let mut high_m = root_state(127, 0, 3);
        high_m.bit_pos = 32;
        let high = high_m.predict(4095, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(high.base_p, 4095);
        let h_high = hedge_prob(high.share, high.pr, high.base_p);
        assert_eq!(high.final_p, r8_blend(4095, 12, h_high));
        assert_eq!(high.final_p, 4094);

        // 31/32 committed-bit guard.
        let mut g31 = root_state(127, 0, 3);
        g31.bit_pos = 31;
        let p31 = g31.predict(2048, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));
        assert_eq!(p31.final_p, h_fire);

        // Non-16 k precedence: root tc3 long-scan high base k=22.
        let mut k22 = root_state(128, 0, 3);
        k22.bit_pos = 32;
        let pk = k22.predict(2048, 7, 4, 4, 0x0001_0004, 0, 0);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        let blend_k = r8_blend(pk.base_p, 12, hk);
        assert_eq!(pk.final_p, calibrate_prob(hk, 22));
        assert_ne!(pk.final_p, blend_k);

        // Off-syntax identity with condition true.
        for &(tc, node, kind, nsym, scan_ext, active) in &[
            (0u32, 0x0000_0008u32, 4u32, 4u32, false, true),
            (1, 0x0000_0008, 4, 4, false, true),
            (0, 0x0001_0004, 4, 4, true, true),
            (0, 0x0001_0004, 4, 2, false, false),
            (0, 0x0001_0004, 1, 4, false, true),
            (0, 0x0001_0004, 4, 2, false, true),
            (0, 0x0001_0005, 4, 4, false, true),
        ] {
            let mut m = root_state(127, 0, tc);
            m.bit_pos = 32;
            m.scan_ext = scan_ext;
            m.scan_active = active;
            let p = m.predict(2048, 7, kind, nsym, node, 0, 0);
            assert_eq!(p.base_p, 2048);
            assert_eq!(
                p.final_p,
                hedge_prob(p.share, p.pr, p.base_p),
                "off-syntax tc={tc} node={node:#x} kind={kind} nsym={nsym} ext={scan_ext} active={active}"
            );
        }

        let make = || {
            let mut m = root_state(127, 0, 3);
            m.bit_pos = 32;
            m
        };
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x0001_0004u32, 0u32, 0u32),
            (0, 2047, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, 3000, 7, 4, 4, 0x0001_0004, 0, 0),
            (0, 2048, 7, 4, 4, 0x0000_0008, 0, 0),
            (1, 2048, 7, 4, 4, 0x0001_0005, 0, 0),
        ];
        let trace = r8_verify_history(make, &entries, |idx, p, pbase_pred| {
            if idx < 3 {
                assert!(p.kind == 4 && p.nsym == 4 && p.node == 0x0001_0004);
                if p.base_p >= 2048 {
                    let h = hedge_prob(p.share, p.pr, p.base_p);
                    r8_blend(p.base_p, 12, h)
                } else {
                    pbase_pred.final_p
                }
            } else {
                pbase_pred.final_p
            }
        });
        assert_eq!(trace[0].final_p, expected);
        assert_eq!(trace[1].final_p, hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p));
    }

    #[test]
    fn round8_r05_root_tc4_upward_mixer_blend() {
        let pbase = 2048;
        let probe = {
            let mut m = root_state(128, 0, 4);
            m.bit_pos = 32;
            m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0)
        };
        let sel = probe.sel;
        let build = |bias: i32| {
            let mut m = root_state(128, 0, 4);
            m.bit_pos = 32;
            m.bias[sel] = bias;
            m
        };
        let mut lo = -600_000i32;
        let mut hi = 600_000i32;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let mut m = build(mid);
            let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
            if p.pr >= p.base_p {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let edge_bias = lo;
        let mut below_m = build(edge_bias - 1);
        let below = below_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(below.pr < below.base_p);
        assert_eq!(below.final_p, hedge_prob(below.share, below.pr, below.base_p));

        let mut edge_m = build(edge_bias);
        let edge = edge_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(edge.pr >= edge.base_p);
        let h_edge = hedge_prob(edge.share, edge.pr, edge.base_p);
        assert_eq!(edge.final_p, r8_blend(2048, 2, h_edge));

        let fire_bias = edge_bias + 2000;
        let mut fire_m = build(fire_bias);
        let fire = fire_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(fire.pr >= fire.base_p);
        let h = hedge_prob(fire.share, fire.pr, fire.base_p);
        assert_eq!(fire.inputs[15], 0);
        let neutral = r8_blend(2048, 2, h);
        assert_eq!(fire.final_p, neutral);
        assert_ne!(fire.final_p, h);

        // Neutral and extreme recurrence votes.
        let idx = fire.extra[1].expect("R02 input counter must be active");
        let mut hi_m = build(fire_bias);
        for _ in 0..40 {
            hi_m.counts[R02_COUNTER].update_premasked(idx, 1);
        }
        let hi_v = hi_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(hi_v.inputs[15], 768);
        let h_hi = hedge_prob(hi_v.share, hi_v.pr, hi_v.base_p);
        assert_eq!(hi_v.final_p, r8_blend(squash(768), 2, h_hi));
        assert_ne!(hi_v.final_p, neutral);

        let mut lo_m = build(fire_bias);
        for _ in 0..40 {
            lo_m.counts[R02_COUNTER].update_premasked(idx, 0);
        }
        let lo_v = lo_m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(lo_v.inputs[15], -768);
        let h_lo = hedge_prob(lo_v.share, lo_v.pr, lo_v.base_p);
        assert_eq!(lo_v.final_p, r8_blend(squash(-768), 2, h_lo));
        assert_ne!(lo_v.final_p, neutral);

        // 31/32 committed-bit guard.
        let mut g31 = build(fire_bias);
        g31.bit_pos = 31;
        let p31 = g31.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(p31.pr >= p31.base_p);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));

        // Non-16 k precedence: root tc4 short-scan mixer temper k=12.
        let kbuild = |bias: i32| {
            let mut m = root_state(127, 0, 4);
            m.bit_pos = 32;
            m.bias[sel] = bias;
            m
        };
        let mut klo = -600_000i32;
        let mut khi = 600_000i32;
        while klo < khi {
            let mid = klo + (khi - klo) / 2;
            let mut m = kbuild(mid);
            let p = m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
            if p.pr >= p.base_p {
                khi = mid;
            } else {
                klo = mid + 1;
            }
        }
        let mut k12 = kbuild(klo);
        let pk = k12.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pk.pr >= pk.base_p);
        assert!(pk.pr >= 1024);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        let blend_k = r8_blend(squash(pk.inputs[15]), 2, hk);
        assert_eq!(pk.final_p, calibrate_prob(hk, 12));
        assert_ne!(pk.final_p, blend_k);

        // Off-syntax identity with condition true.
        for &(tc, node, kind, nsym, scan_ext, active) in &[
            (0u32, 0x0000_0008u32, 4u32, 4u32, false, true),
            (1, 0x0000_0008, 4, 4, false, true),
            (0, 0x0001_0004, 4, 4, true, true),
            (0, 0x0001_0004, 4, 2, false, false),
            (0, 0x0001_0004, 1, 4, false, true),
            (0, 0x0001_0004, 4, 2, false, true),
            (0, 0x0001_0005, 4, 4, false, true),
        ] {
            let mut m = root_state(128, 0, tc);
            m.bit_pos = 32;
            m.scan_ext = scan_ext;
            m.scan_active = active;
            let p0 = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            m.bias[p0.sel] = 500_000;
            let p = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            assert!(p.pr >= p.base_p);
            assert_eq!(
                p.final_p,
                hedge_prob(p.share, p.pr, p.base_p),
                "off-syntax tc={tc} node={node:#x} kind={kind} nsym={nsym} ext={scan_ext} active={active}"
            );
        }

        let make = || build(fire_bias);
        let entries = [
            (1u32, pbase, 7u32, 4u32, 4u32, 0x0001_0004u32, 0u32, 0u32),
            (0, pbase, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, pbase, 7, 4, 4, 0x0001_0004, 0, 0),
            (0, pbase, 7, 4, 4, 0x0000_0008, 0, 0),
            (1, pbase, 7, 4, 4, 0x0001_0005, 0, 0),
        ];
        let trace = r8_verify_history(make, &entries, |idx, p, pbase_pred| {
            if idx < 3 {
                assert!(p.kind == 4 && p.nsym == 4 && p.node == 0x0001_0004);
                if p.pr >= p.base_p {
                    let h = hedge_prob(p.share, p.pr, p.base_p);
                    r8_blend(squash(p.inputs[15]), 2, h)
                } else {
                    pbase_pred.final_p
                }
            } else {
                pbase_pred.final_p
            }
        });
        assert_eq!(trace[0].final_p, neutral);
    }

    fn r8_w2_blend(h: i32, v: i32, w: i32) -> i32 {
        ((16 - w) * h + w * v + 8) >> 4
    }

    fn r8_assert_counter_eq(a: &CounterTable, b: &CounterTable, label: &str) {
        let n = a.mask() + 1;
        assert_eq!(b.mask() + 1, n, "{label} mask");
        for i in 0..n {
            assert_eq!(
                a.p_premasked(i),
                b.p_premasked(i),
                "{label}[{i}] differs"
            );
        }
    }

    fn r8_w2_assert_state_eq(a: &Model, b: &Model) {
        assert_eq!(a.hist, b.hist);
        assert_eq!(a.kind_hist, b.kind_hist);
        assert_eq!(a.prev_kind, b.prev_kind);
        assert_eq!(a.prev_pb, b.prev_pb);
        assert_eq!(a.z, b.z);
        assert_eq!(a.gap, b.gap);
        assert_eq!(a.level, b.level);
        assert_eq!(a.ev, b.ev);
        assert_eq!(a.pbh, b.pbh);
        assert_eq!(a.prev_shape, b.prev_shape);
        assert_eq!(a.lit_hist, b.lit_hist);
        assert_eq!(a.lit_run, b.lit_run);
        assert_eq!(a.one_run, b.one_run);
        assert_eq!(a.lit_l, b.lit_l);
        assert_eq!(a.one_burst, b.one_burst);
        assert_eq!(a.scan_end, b.scan_end);
        assert_eq!(a.scan_i, b.scan_i);
        assert_eq!(a.scan_ext, b.scan_ext);
        assert_eq!(a.scan_active, b.scan_active);
        assert_eq!(a.scan_ext_ok, b.scan_ext_ok);
        assert_eq!(a.at, b.at);
        assert_eq!(a.scan_list, b.scan_list);
        assert_eq!(a.scan_len, b.scan_len);
        assert_eq!(a.scan_cursor, b.scan_cursor);
        assert_eq!(a.sign_hist, b.sign_hist);
        assert_eq!(a.six, b.six);
        assert_eq!(a.byte, b.byte);
        assert_eq!(a.gaps, b.gaps);
        assert_eq!(a.calls, b.calls);
        assert_eq!(a.alphabets, b.alphabets);
        assert_eq!(a.r4_q, b.r4_q);
        assert_eq!(a.prev_entry, b.prev_entry);
        assert_eq!(a.origin, b.origin);
        assert_eq!(a.compact, b.compact);
        assert_eq!(a.bool_run, b.bool_run);
        assert_eq!(a.last_n, b.last_n);
        assert_eq!(a.tc, b.tc);
        assert_eq!(a.plane, b.plane);
        assert_eq!(a.last_sign_tok, b.last_sign_tok);
        assert_eq!(a.typed_calls, b.typed_calls);
        for i in 0..N_COUNTERS {
            r8_assert_counter_eq(&a.counts[i], &b.counts[i], &format!("counts[{i}]"));
        }
        for i in 0..NEW_COUNTERS {
            r8_assert_counter_eq(&a.newcts[i], &b.newcts[i], &format!("newcts[{i}]"));
        }
        r8_assert_counter_eq(&a.node_tc, &b.node_tc, "node_tc");
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.shared, b.shared);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.visits, b.visits);
        assert_eq!(a.shares, b.shares);
        assert_eq!(a.wide_share, b.wide_share);
        assert_eq!(a.gain, b.gain);
        assert_eq!(a.r, b.r);
        assert_eq!(a.last_sym, b.last_sym);
        assert_eq!(a.bit_ring, b.bit_ring);
        assert_eq!(a.bit_pos, b.bit_pos);
        assert_eq!(a.suffix.len(), b.suffix.len());
        for (i, (x, y)) in a.suffix.iter().zip(&b.suffix).enumerate() {
            assert_eq!((x.valid, x.sig, x.pos), (y.valid, y.sig, y.pos), "suffix[{i}]");
        }
        assert_eq!(a.sym_entries.len(), b.sym_entries.len());
        for (i, (x, y)) in a.sym_entries.iter().zip(&b.sym_entries).enumerate() {
            assert_eq!(
                (x.valid, x.key, x.counts, x.total),
                (y.valid, y.key, y.counts, y.total),
                "sym_entries[{i}]"
            );
        }
        assert_eq!(a.sym_active_counts, b.sym_active_counts);
        assert_eq!(a.sym_active_index, b.sym_active_index);
    }

    fn r8_check_state_update_baseline(
        configure: impl Fn(&mut Model),
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
        bit: u32,
        expect_final: i32,
    ) -> Prediction {
        let mut a = Model::new();
        configure(&mut a);
        let mut b = Model::new();
        configure(&mut b);
        let pa = a.predict(pbase, site, kind, nsym, node, tag, shape);
        let pb = b.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(pa, pb);
        assert_eq!(pa.final_p, expect_final);
        let mut baseline_pred = pb;
        baseline_pred.final_p = hedge_prob(pb.share, pb.pr, pb.base_p);
        assert_eq!(pa.pr, baseline_pred.pr);
        assert_eq!(pa.share, baseline_pred.share);
        assert_eq!(pa.inputs, baseline_pred.inputs);
        assert_eq!(pa.sel, baseline_pred.sel);
        a.update(bit, &pa);
        b.update(bit, &baseline_pred);
        r8_w2_assert_state_eq(&a, &b);
        pa
    }

    #[test]
    fn round8_r06_root_tc5_sparse_base_mixer_pr() {
        let config = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 0;
            m.tc = 5;
            m.bit_pos = 32;
        };

        let mut hit = Model::new();
        config(&mut hit);
        let p = hit.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p.base_p, 767);
        assert_eq!(p.share, 57344);
        assert_eq!(p.final_p, p.pr);
        let sel = p.sel;

        // Extreme and neutral votes.
        let mut hi = Model::new();
        config(&mut hi);
        hi.bias[sel] = 1_000_000;
        let ph = hi.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(ph.pr, 4095);
        assert_eq!(ph.share, 57344);
        let hh = hedge_prob(ph.share, ph.pr, ph.base_p);
        assert!(hh < 4095);
        assert_eq!(ph.final_p, 4095);

        let mut lo = Model::new();
        config(&mut lo);
        lo.bias[sel] = -1_000_000;
        let pl = lo.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pl.pr, 1);
        assert_eq!(pl.share, 57344);
        let hl = hedge_prob(pl.share, pl.pr, pl.base_p);
        assert!(hl > 1);
        assert_eq!(pl.final_p, 1);

        let mut neutral = Model::new();
        config(&mut neutral);
        neutral.shares[4] = 65536;
        let pn = neutral.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pn.share, 65536);
        assert_eq!(pn.final_p, pn.pr);
        assert_eq!(pn.final_p, hedge_prob(pn.share, pn.pr, pn.base_p));

        // Threshold neighbor: base_p == 768 does not fire.
        let mut edge = Model::new();
        config(&mut edge);
        edge.bias[sel] = 1_000_000;
        let pe = edge.predict(768, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pe.base_p, 768);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));
        assert_ne!(pe.final_p, pe.pr);

        // Off-syntax identities: tc neighbors, inner node, extension, inactive.
        for tc in [4u32, 6, 7] {
            let mut off = Model::new();
            config(&mut off);
            off.tc = tc;
            off.bias[sel] = -1_000_000;
            let po = off.predict(767, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(po.final_p, hedge_prob(po.share, po.pr, po.base_p), "tc={tc}");
        }
        let mut inner = Model::new();
        config(&mut inner);
        inner.bias[sel] = 1_000_000;
        let pi = inner.predict(767, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(pi.final_p, hedge_prob(pi.share, pi.pr, pi.base_p));
        let mut ext = Model::new();
        config(&mut ext);
        ext.scan_ext = true;
        ext.bias[sel] = 1_000_000;
        let px = ext.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(px.final_p, hedge_prob(px.share, px.pr, px.base_p));
        let mut inactive = Model::new();
        config(&mut inactive);
        inactive.scan_active = false;
        inactive.bias[sel] = 1_000_000;
        let pin = inactive.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pin.final_p, hedge_prob(pin.share, pin.pr, pin.base_p));

        // Non-16 k precedence: adjacent round-7 k overrides stay calibrated.
        let mut k24 = Model::new();
        k24.scan_active = true;
        k24.scan_ext = false;
        k24.scan_end = 128;
        k24.scan_i = 0;
        k24.tc = 6;
        k24.bit_pos = 32;
        let p24 = k24.predict(896, 7, 4, 4, 0x10004, 0, 0);
        let h24 = hedge_prob(p24.share, p24.pr, p24.base_p);
        assert_eq!(p24.final_p, calibrate_prob(h24, 24));
        let mut k12 = Model::new();
        k12.scan_active = true;
        k12.scan_ext = false;
        k12.scan_end = 20;
        k12.scan_i = 0;
        k12.tc = 4;
        k12.bit_pos = 32;
        k12.bias[sel] = 1_000_000;
        let p12 = k12.predict(767, 7, 4, 4, 0x10004, 0, 0);
        let h12 = hedge_prob(p12.share, p12.pr, p12.base_p);
        assert_eq!(p12.final_p, calibrate_prob(h12, 12));

        // 31/32 committed-bit guard; pr/share/inputs/sel unchanged.
        let mut base = Model::new();
        config(&mut base);
        base.bit_pos = 31;
        base.bias[sel] = 1_000_000;
        let p31 = base.predict(767, 7, 4, 4, 0x10004, 0, 0);
        let mut fire = Model::new();
        config(&mut fire);
        fire.bias[sel] = 1_000_000;
        let p32 = fire.predict(767, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p31.pr, p32.pr);
        assert_eq!(p31.share, p32.share);
        assert_eq!(p31.base_p, p32.base_p);
        assert_eq!(p31.inputs, p32.inputs);
        assert_eq!(p31.sel, p32.sel);
        assert_eq!(p31.idxs, p32.idxs);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));
        assert_eq!(p32.final_p, p32.pr);

        // Update state is identical to the pre-round-8 baseline prediction.
        let base_cfg = |m: &mut Model| {
            config(m);
            m.bias[sel] = 1_000_000;
        };
        let _ = r8_check_state_update_baseline(
            base_cfg,
            767,
            7,
            4,
            4,
            0x10004,
            0,
            0,
            1,
            4095,
        );

        // Encoder/decoder traces around the threshold.
        let entries = [
            (1u32, 767i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0u32),
            (0, 767, 7, 4, 4, 0x10004, 0, 0),
            (1, 768, 7, 4, 4, 0x10004, 0, 0),
        ];
        let (_, decoded, trace) = run_configured_bits(
            |m| {
                config(m);
                m.bias[sel] = 1_000_000;
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace[0].final_p, trace[0].pr);
        assert_eq!(trace[1].final_p, trace[1].pr);
        assert_eq!(
            trace[2].final_p,
            hedge_prob(trace[2].share, trace[2].pr, trace[2].base_p)
        );
    }

    #[test]
    fn round8_r07_root_tc6_dense_short_base_anchor() {
        let config = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 0;
            m.tc = 6;
            m.bit_pos = 32;
        };

        // Blend rounding and neutral/extreme votes.
        assert_eq!(r8_w2_blend(2048, 2048, 12), 2048);
        assert_eq!(r8_w2_blend(1, 4095, 12), 3072);
        assert_eq!(r8_w2_blend(4095, 1, 12), 1025);

        let mut probe = Model::new();
        config(&mut probe);
        let p0 = probe.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        let sel = p0.sel;

        let mut hi = Model::new();
        config(&mut hi);
        hi.bias[sel] = 1_000_000;
        let ph = hi.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(ph.pr, 4095);
        assert_eq!(ph.base_p, 1536);
        assert_eq!(ph.share, 57344);
        let hh = hedge_prob(ph.share, ph.pr, ph.base_p);
        assert_eq!(ph.final_p, r8_w2_blend(hh, ph.base_p, 12));
        assert_ne!(ph.final_p, hh);
        assert!((1..=4095).contains(&ph.final_p));

        let mut lo = Model::new();
        config(&mut lo);
        lo.bias[sel] = -1_000_000;
        let pl = lo.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pl.pr, 1);
        let hl = hedge_prob(pl.share, pl.pr, pl.base_p);
        assert_eq!(pl.final_p, r8_w2_blend(hl, pl.base_p, 12));
        assert_ne!(pl.final_p, hl);
        assert!((1..=4095).contains(&pl.final_p));

        let mut neutral = Model::new();
        config(&mut neutral);
        neutral.shares[4] = 65536;
        let pn = neutral.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        let hn = hedge_prob(pn.share, pn.pr, pn.base_p);
        assert_eq!(hn, pn.pr);
        assert_eq!(pn.final_p, r8_w2_blend(hn, pn.base_p, 12));

        // Threshold neighbor: base_p == 1535 does not fire.
        let mut edge = Model::new();
        config(&mut edge);
        edge.bias[sel] = 1_000_000;
        let pe = edge.predict(1535, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pe.base_p, 1535);
        let he = hedge_prob(pe.share, pe.pr, pe.base_p);
        assert_eq!(pe.final_p, he);
        assert_ne!(pe.final_p, r8_w2_blend(he, pe.base_p, 12));

        // Off-syntax identities: tc neighbors, inner node, extension, inactive.
        for tc in [5u32, 7] {
            let mut off = Model::new();
            config(&mut off);
            off.tc = tc;
            off.bias[sel] = 1_000_000;
            let po = off.predict(1536, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(po.final_p, hedge_prob(po.share, po.pr, po.base_p), "tc={tc}");
        }
        let mut tc4 = Model::new();
        config(&mut tc4);
        tc4.tc = 4;
        tc4.scan_end = 128;
        let p4 = tc4.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p4.final_p, hedge_prob(p4.share, p4.pr, p4.base_p));
        let mut inner = Model::new();
        config(&mut inner);
        inner.bias[sel] = 1_000_000;
        let pi = inner.predict(1536, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(pi.final_p, hedge_prob(pi.share, pi.pr, pi.base_p));
        let mut ext = Model::new();
        config(&mut ext);
        ext.scan_ext = true;
        ext.bias[sel] = 1_000_000;
        let px = ext.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(px.final_p, hedge_prob(px.share, px.pr, px.base_p));
        let mut inactive = Model::new();
        config(&mut inactive);
        inactive.scan_active = false;
        inactive.bias[sel] = 1_000_000;
        let pin = inactive.predict(1536, 7, 4, 2, 0x10004, 0, 0);
        assert_eq!(pin.final_p, hedge_prob(pin.share, pin.pr, pin.base_p));

        // Non-16 k precedence: long tc6 root uses round-7 k=24 instead.
        let mut long = Model::new();
        long.scan_active = true;
        long.scan_ext = false;
        long.scan_end = 128;
        long.scan_i = 0;
        long.tc = 6;
        long.bit_pos = 32;
        long.bias[sel] = 1_000_000;
        let plong = long.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        let hlong = hedge_prob(plong.share, plong.pr, plong.base_p);
        assert_eq!(plong.base_p, 1536);
        assert_eq!(plong.final_p, calibrate_prob(hlong, 24));
        assert_ne!(plong.final_p, r8_w2_blend(hlong, plong.base_p, 12));

        // 31/32 committed-bit guard; pr/share/inputs/sel unchanged.
        let mut base = Model::new();
        config(&mut base);
        base.bit_pos = 31;
        base.bias[sel] = 1_000_000;
        let p31 = base.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        let mut fire = Model::new();
        config(&mut fire);
        fire.bias[sel] = 1_000_000;
        let p32 = fire.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p31.pr, p32.pr);
        assert_eq!(p31.share, p32.share);
        assert_eq!(p31.base_p, p32.base_p);
        assert_eq!(p31.inputs, p32.inputs);
        assert_eq!(p31.sel, p32.sel);
        assert_eq!(p31.idxs, p32.idxs);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));
        assert_eq!(p32.final_p, r8_w2_blend(hh, p32.base_p, 12));

        // Update state is identical to the pre-round-8 baseline prediction.
        let base_cfg = |m: &mut Model| {
            config(m);
            m.bias[sel] = 1_000_000;
        };
        let mut probe2 = Model::new();
        base_cfg(&mut probe2);
        let pp = probe2.predict(1536, 7, 4, 4, 0x10004, 0, 0);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        let _ = r8_check_state_update_baseline(
            base_cfg,
            1536,
            7,
            4,
            4,
            0x10004,
            0,
            0,
            1,
            r8_w2_blend(hp, 1536, 12),
        );

        // Encoder/decoder traces around the threshold.
        let entries = [
            (1u32, 1536i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0u32),
            (0, 1535, 7, 4, 4, 0x10004, 0, 0),
            (1, 1536, 7, 4, 4, 0x10004, 0, 0),
        ];
        let (_, decoded, trace) = run_configured_bits(
            |m| {
                config(m);
                m.bias[sel] = 1_000_000;
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 0, 1]);
        let h0 = hedge_prob(trace[0].share, trace[0].pr, trace[0].base_p);
        assert_eq!(trace[0].final_p, r8_w2_blend(h0, trace[0].base_p, 12));
        let h1 = hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p);
        assert_eq!(trace[1].final_p, h1);
        let h2 = hedge_prob(trace[2].share, trace[2].pr, trace[2].base_p);
        assert_eq!(trace[2].final_p, r8_w2_blend(h2, trace[2].base_p, 12));
    }

    fn r8_motif_idx(m: &Model, nsym: u32, node: u32) -> usize {
        let key = k9_key(nsym, node, m.hist);
        (key as usize) & m.counts[NODE_MOTIF_COUNTER].mask()
    }

    #[test]
    fn round8_r09_inner_low_pair_positive_motif_tempering() {
        let config = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 0;
            m.bit_pos = 32;
        };

        let mut probe = Model::new();
        config(&mut probe);
        let p0 = probe.predict(2048, 7, 4, 4, 0x002, 0, 0);
        let idx = p0.idxs[NODE_MOTIF_COUNTER];
        assert_eq!(idx, r8_motif_idx(&probe, 4, 0x002));
        let sel = p0.sel;

        // Threshold neighbors: input == 0 off/neutral, input == 1 fires.
        let mut neutral = Model::new();
        config(&mut neutral);
        neutral.bias[sel] = 1_000_000;
        let pn = neutral.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(pn.inputs[12], 0);
        let hn = hedge_prob(pn.share, pn.pr, pn.base_p);
        assert_eq!(pn.final_p, hn);
        assert_ne!(pn.final_p, pn.pr);

        let mut hit = Model::new();
        config(&mut hit);
        hit.counts[NODE_MOTIF_COUNTER].update_premasked_target(idx, 32816);
        hit.bias[sel] = 1_000_000;
        let ph = hit.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(ph.inputs[12], 1);
        assert_eq!(ph.pr, 4095);
        assert_eq!(ph.share, 57344);
        let hh = hedge_prob(ph.share, ph.pr, ph.base_p);
        assert_eq!(ph.final_p, r8_w2_blend(hh, ph.base_p, 6));
        assert_ne!(ph.final_p, hh);
        assert!((1..=4095).contains(&ph.final_p));

        let mut neg = Model::new();
        config(&mut neg);
        neg.counts[NODE_MOTIF_COUNTER].update_premasked_target(idx, 32700);
        neg.bias[sel] = 1_000_000;
        let pneg = neg.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert!(pneg.inputs[12] < 1);
        assert_eq!(pneg.final_p, hedge_prob(pneg.share, pneg.pr, pneg.base_p));

        // Blend formula neutral/extreme rounding and bounds.
        assert_eq!(r8_w2_blend(2048, 2048, 6), 2048);
        assert_eq!(r8_w2_blend(1, 4095, 6), 1536);
        assert_eq!(r8_w2_blend(4095, 1, 6), 2560);
        let mut neutral_share = Model::new();
        config(&mut neutral_share);
        neutral_share
            .counts[NODE_MOTIF_COUNTER]
            .update_premasked_target(idx, 32816);
        neutral_share.shares[4] = 65536;
        neutral_share.bias[sel] = 1_000_000;
        let pns = neutral_share.predict(2048, 7, 4, 4, 0x002, 0, 0);
        let hns = hedge_prob(pns.share, pns.pr, pns.base_p);
        assert_eq!(hns, pns.pr);
        assert_eq!(pns.final_p, r8_w2_blend(hns, pns.base_p, 6));

        // Extreme base_p votes stay in bounds and follow the weighted blend.
        for base in [1i32, 4095] {
            let mut be = Model::new();
            config(&mut be);
            be.counts[NODE_MOTIF_COUNTER].update_premasked_target(idx, 32816);
            be.bias[sel] = 1_000_000;
            let pbe = be.predict(base, 7, 4, 4, 0x002, 0, 0);
            assert_eq!(pbe.base_p, base);
            assert_eq!(pbe.inputs[12], 1);
            let hbe = hedge_prob(pbe.share, pbe.pr, pbe.base_p);
            assert_eq!(pbe.final_p, r8_w2_blend(hbe, base, 6));
            assert!((1..=4095).contains(&pbe.final_p));
        }

        // Extreme motif counter votes: +768 fires, -768 stays baseline.
        let mut pos_ext = Model::new();
        config(&mut pos_ext);
        for _ in 0..48 {
            pos_ext.counts[NODE_MOTIF_COUNTER].update_premasked(idx, 1);
        }
        pos_ext.bias[sel] = 1_000_000;
        let ppos = pos_ext.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(ppos.inputs[12], 768);
        let hpos = hedge_prob(ppos.share, ppos.pr, ppos.base_p);
        assert_eq!(ppos.final_p, r8_w2_blend(hpos, ppos.base_p, 6));

        let mut neg_ext = Model::new();
        config(&mut neg_ext);
        for _ in 0..48 {
            neg_ext.counts[NODE_MOTIF_COUNTER].update_premasked(idx, 0);
        }
        neg_ext.bias[sel] = 1_000_000;
        let pne = neg_ext.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(pne.inputs[12], -768);
        assert_eq!(pne.final_p, hedge_prob(pne.share, pne.pr, pne.base_p));

        // Off-syntax identities: node neighbors, root, extension, inactive.
        for node in [0x104u32, 0x204] {
            let mut off = Model::new();
            config(&mut off);
            let oi = r8_motif_idx(&off, 4, node);
            off.counts[NODE_MOTIF_COUNTER].update_premasked_target(oi, 32816);
            let po = off.predict(256, 7, 4, 4, node, 0, 0);
            assert!(po.inputs[12] >= 1);
            assert_eq!(
                po.final_p,
                hedge_prob(po.share, po.pr, po.base_p),
                "node={node:#x}"
            );
        }
        let mut root = Model::new();
        config(&mut root);
        root.tc = 6;
        let ri = r8_motif_idx(&root, 4, 0x10004);
        root.counts[NODE_MOTIF_COUNTER].update_premasked_target(ri, 32816);
        let prt = root.predict(256, 7, 4, 4, 0x10004, 0, 0);
        assert!(prt.inputs[12] >= 1);
        assert_eq!(prt.final_p, hedge_prob(prt.share, prt.pr, prt.base_p));
        let mut ext = Model::new();
        config(&mut ext);
        ext.scan_ext = true;
        let ei = r8_motif_idx(&ext, 4, 0x002);
        ext.counts[NODE_MOTIF_COUNTER].update_premasked_target(ei, 32816);
        let px = ext.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert!(px.inputs[12] >= 1);
        assert_eq!(px.final_p, hedge_prob(px.share, px.pr, px.base_p));
        let mut inactive = Model::new();
        config(&mut inactive);
        inactive.scan_active = false;
        let ii = r8_motif_idx(&inactive, 4, 0x002);
        inactive
            .counts[NODE_MOTIF_COUNTER]
            .update_premasked_target(ii, 32816);
        let pin = inactive.predict(256, 7, 4, 4, 0x002, 0, 0);
        assert!(pin.inputs[12] >= 1);
        assert_eq!(pin.final_p, hedge_prob(pin.share, pin.pr, pin.base_p));

        // Non-16 k precedence: long saturated node 002 uses round-7 k=11.
        let mut k11 = Model::new();
        k11.scan_active = true;
        k11.scan_ext = false;
        k11.scan_end = 128;
        k11.scan_i = 0;
        k11.bit_pos = 32;
        let probe11 = k11.predict(2048, 7, 4, 4, 0x002, 0, 0);
        let sel11 = probe11.sel;
        let idx11 = probe11.idxs[NODE_MOTIF_COUNTER];
        k11.counts[NODE_MOTIF_COUNTER].update_premasked(idx11, 1);
        k11.bias[sel11] = 1_000_000;
        let pk = k11.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert!(pk.inputs[12] >= 1);
        assert!(pk.pr >= 3712);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        assert_eq!(pk.final_p, calibrate_prob(hk, 11));
        assert_ne!(pk.final_p, r8_w2_blend(hk, pk.base_p, 6));

        // 31/32 committed-bit guard; pr/share/inputs/sel unchanged.
        let mut base = Model::new();
        config(&mut base);
        base.bit_pos = 31;
        base.counts[NODE_MOTIF_COUNTER].update_premasked_target(idx, 32816);
        base.bias[sel] = 1_000_000;
        let p31 = base.predict(2048, 7, 4, 4, 0x002, 0, 0);
        let mut fire = Model::new();
        config(&mut fire);
        fire.counts[NODE_MOTIF_COUNTER].update_premasked_target(idx, 32816);
        fire.bias[sel] = 1_000_000;
        let p32 = fire.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(p31.inputs, p32.inputs);
        assert_eq!(p31.pr, p32.pr);
        assert_eq!(p31.share, p32.share);
        assert_eq!(p31.base_p, p32.base_p);
        assert_eq!(p31.sel, p32.sel);
        assert_eq!(p31.idxs, p32.idxs);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));
        assert_eq!(p32.final_p, r8_w2_blend(hh, p32.base_p, 6));

        // Update state is identical to the pre-round-8 baseline prediction.
        let base_cfg = |m: &mut Model| {
            config(m);
            let i = r8_motif_idx(m, 4, 0x002);
            m.counts[NODE_MOTIF_COUNTER].update_premasked_target(i, 32816);
            m.bias[sel] = 1_000_000;
        };
        let _ = r8_check_state_update_baseline(
            base_cfg,
            2048,
            7,
            4,
            4,
            0x002,
            0,
            0,
            1,
            r8_w2_blend(hh, 2048, 6),
        );

        // Encoder/decoder traces: threshold hit vs neutral input 0.
        let entries = [(1u32, 2048i32, 7u32, 4u32, 4u32, 0x002u32, 0u32, 0u32)];
        let run = |seed: bool| {
            run_configured_bits(
                move |m| {
                    config(m);
                    m.bias[sel] = 1_000_000;
                    if seed {
                        let i = r8_motif_idx(m, 4, 0x002);
                        m.counts[NODE_MOTIF_COUNTER].update_premasked_target(i, 32816);
                    }
                },
                &entries,
            )
        };
        let (_, decoded_fire, trace_fire) = run(true);
        let (_, decoded_edge, trace_edge) = run(false);
        assert_eq!(decoded_fire, vec![1]);
        assert_eq!(decoded_edge, vec![1]);
        assert_eq!(trace_fire[0].inputs[12], 1);
        let ht = hedge_prob(
            trace_fire[0].share,
            trace_fire[0].pr,
            trace_fire[0].base_p,
        );
        assert_eq!(trace_fire[0].final_p, r8_w2_blend(ht, trace_fire[0].base_p, 6));
        assert_eq!(trace_edge[0].inputs[12], 0);
        assert_eq!(
            trace_edge[0].final_p,
            hedge_prob(trace_edge[0].share, trace_edge[0].pr, trace_edge[0].base_p)
        );
    }

    fn r8_edge_idx0(m: &Model, end: u32, scan_i: u32) -> usize {
        let r = scan_r(end, scan_i);
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let x = u32::from(x8);
        let y = u32::from(y8);
        let mm = x.min(y);
        let side = u32::from(x > y);
        let d = scan_diag_level(&m.plane, x, y);
        (mix_hash(2 * mm + side, d) as usize) & m.newcts[0].mask()
    }

    #[test]
    fn round8_r10_inner_balanced_diagonal_vote() {
        let config = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 0;
            m.bit_pos = 32;
        };

        let mut probe = Model::new();
        config(&mut probe);
        let p0 = probe.predict(2048, 7, 4, 4, 0x004, 0, 0);
        let idx0 = p0.scan_idxs[0] as usize;
        assert_eq!(idx0, r8_edge_idx0(&probe, 20, 0));
        let idx14 = p0.extra[0].unwrap();
        let sel = p0.sel;

        // Threshold neighbors for inputs[35]: -128 fires, -129 does not.
        let mut hit = Model::new();
        config(&mut hit);
        hit.newcts[0].update_premasked_target(idx0, 16656);
        hit.bias[sel] = 1_000_000;
        let ph = hit.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(ph.inputs[35], -128);
        assert_eq!(ph.pr, 4095);
        let hh = hedge_prob(ph.share, ph.pr, ph.base_p);
        let vh = squash(ph.inputs[14]);
        assert_eq!(ph.final_p, r8_w2_blend(hh, vh, 1));
        assert_ne!(ph.final_p, hh);
        assert!((1..=4095).contains(&ph.final_p));

        let mut edge = Model::new();
        config(&mut edge);
        edge.newcts[0].update_premasked_target(idx0, 16528);
        edge.bias[sel] = 1_000_000;
        let pe = edge.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pe.inputs[35], -129);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));

        // Neutral default input[35] == 0 fires and neutral input[14] == 0
        // yields squash(0) == 2048.
        let mut neutral = Model::new();
        config(&mut neutral);
        neutral.bias[sel] = 1_000_000;
        let pn = neutral.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pn.inputs[35], 0);
        assert_eq!(pn.inputs[14], 0);
        assert_eq!(squash(pn.inputs[14]), 2048);
        let hn = hedge_prob(pn.share, pn.pr, pn.base_p);
        assert_eq!(pn.final_p, r8_w2_blend(hn, 2048, 1));

        // Blend formula neutral/extreme rounding and bounds.
        assert_eq!(r8_w2_blend(2048, 2048, 1), 2048);
        assert_eq!(r8_w2_blend(1, 4095, 1), 257);
        assert_eq!(r8_w2_blend(4095, 1, 1), 3839);

        // Extreme input[14] votes: +/-768 logits.
        for (bit, want_input) in [(1u32, 768i32), (0, -768)] {
            let mut iv = Model::new();
            config(&mut iv);
            for _ in 0..48 {
                iv.counts[R01_COUNTER].update_premasked(idx14, bit);
            }
            iv.bias[sel] = 1_000_000;
            let piv = iv.predict(2048, 7, 4, 4, 0x004, 0, 0);
            assert_eq!(piv.inputs[14], want_input);
            assert_eq!(piv.inputs[35], 0);
            let hiv = hedge_prob(piv.share, piv.pr, piv.base_p);
            let viv = squash(piv.inputs[14]);
            assert_eq!(piv.final_p, r8_w2_blend(hiv, viv, 1));
            assert!((1..=4095).contains(&piv.final_p));
        }

        // Extreme input[35] votes: +768 fires, -768 stays baseline.
        let mut pos_ext = Model::new();
        config(&mut pos_ext);
        for _ in 0..48 {
            pos_ext.newcts[0].update_premasked(idx0, 1);
        }
        pos_ext.bias[sel] = 1_000_000;
        let ppos = pos_ext.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(ppos.inputs[35], 768);
        let hpos = hedge_prob(ppos.share, ppos.pr, ppos.base_p);
        assert_eq!(ppos.final_p, r8_w2_blend(hpos, squash(ppos.inputs[14]), 1));

        let mut neg_ext = Model::new();
        config(&mut neg_ext);
        for _ in 0..48 {
            neg_ext.newcts[0].update_premasked(idx0, 0);
        }
        neg_ext.bias[sel] = 1_000_000;
        let pne = neg_ext.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pne.inputs[35], -768);
        assert_eq!(pne.final_p, hedge_prob(pne.share, pne.pr, pne.base_p));

        // Off-syntax identities: node neighbors, root, extension, inactive.
        for node in [0x002u32, 0x104, 0x204] {
            let mut off = Model::new();
            config(&mut off);
            let po = off.predict(256, 7, 4, 4, node, 0, 0);
            assert_eq!(
                po.final_p,
                hedge_prob(po.share, po.pr, po.base_p),
                "node={node:#x}"
            );
        }
        let mut root = Model::new();
        config(&mut root);
        root.tc = 6;
        let prt = root.predict(256, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(prt.final_p, hedge_prob(prt.share, prt.pr, prt.base_p));
        let mut ext = Model::new();
        config(&mut ext);
        ext.scan_ext = true;
        let px = ext.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(px.final_p, hedge_prob(px.share, px.pr, px.base_p));
        let mut inactive = Model::new();
        config(&mut inactive);
        inactive.scan_active = false;
        let pin = inactive.predict(256, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pin.final_p, hedge_prob(pin.share, pin.pr, pin.base_p));

        // Non-16 k precedence: inner node 004 (kind 4, nsym 4, active,
        // non-extension) has no overlapping round-7 k != 16 rule; the
        // nearest reachable non-16 path (extension k=22) stays calibrated.
        let mut k22 = Model::new();
        k22.scan_active = true;
        k22.scan_ext = true;
        k22.scan_end = 20;
        k22.scan_i = 2;
        let (mx, my) = XY[17];
        let (mx, my) = (usize::from(mx), usize::from(my));
        k22.plane[32 * (mx + 1) + my] = 3;
        k22.bit_pos = 32;
        let pk = k22.predict(2048, 7, 4, 4, 0x004, 0, 0);
        let hk = hedge_prob(pk.share, pk.pr, pk.base_p);
        assert_eq!(pk.final_p, calibrate_prob(hk, 22));
        assert_ne!(pk.final_p, r8_w2_blend(hk, squash(pk.inputs[14]), 1));

        // 31/32 committed-bit guard; pr/share/inputs/sel unchanged.
        let mut base = Model::new();
        config(&mut base);
        base.bit_pos = 31;
        base.bias[sel] = 1_000_000;
        let p31 = base.predict(2048, 7, 4, 4, 0x004, 0, 0);
        let mut fire = Model::new();
        config(&mut fire);
        fire.bias[sel] = 1_000_000;
        let p32 = fire.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(p31.inputs, p32.inputs);
        assert_eq!(p31.pr, p32.pr);
        assert_eq!(p31.share, p32.share);
        assert_eq!(p31.base_p, p32.base_p);
        assert_eq!(p31.sel, p32.sel);
        assert_eq!(p31.idxs, p32.idxs);
        assert_eq!(p31.final_p, hedge_prob(p31.share, p31.pr, p31.base_p));
        assert_eq!(p32.final_p, r8_w2_blend(hh, vh, 1));

        // Update state is identical to the pre-round-8 baseline prediction.
        let base_cfg = |m: &mut Model| {
            config(m);
            m.bias[sel] = 1_000_000;
        };
        let mut probe2 = Model::new();
        base_cfg(&mut probe2);
        let pp = probe2.predict(2048, 7, 4, 4, 0x004, 0, 0);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        let vp = squash(pp.inputs[14]);
        let _ = r8_check_state_update_baseline(
            base_cfg,
            2048,
            7,
            4,
            4,
            0x004,
            0,
            0,
            1,
            r8_w2_blend(hp, vp, 1),
        );

        // Encoder/decoder traces: default hit vs -129 edge.
        let entries = [(1u32, 2048i32, 7u32, 4u32, 4u32, 0x004u32, 0u32, 0u32)];
        let run = |edge_seed: bool| {
            run_configured_bits(
                move |m| {
                    config(m);
                    m.bias[sel] = 1_000_000;
                    if edge_seed {
                        let i = r8_edge_idx0(m, 20, 0);
                        m.newcts[0].update_premasked_target(i, 16528);
                    }
                },
                &entries,
            )
        };
        let (_, decoded_fire, trace_fire) = run(false);
        let (_, decoded_edge, trace_edge) = run(true);
        assert_eq!(decoded_fire, vec![1]);
        assert_eq!(decoded_edge, vec![1]);
        assert_eq!(trace_fire[0].inputs[35], 0);
        let ht = hedge_prob(
            trace_fire[0].share,
            trace_fire[0].pr,
            trace_fire[0].base_p,
        );
        assert_eq!(
            trace_fire[0].final_p,
            r8_w2_blend(ht, squash(trace_fire[0].inputs[14]), 1)
        );
        assert_eq!(trace_edge[0].inputs[35], -129);
        assert_eq!(
            trace_edge[0].final_p,
            hedge_prob(trace_edge[0].share, trace_edge[0].pr, trace_edge[0].base_p)
        );
    }

    fn round8_blend(h: i32, v: i32, w: i32) -> i32 {
        ((16 - w) * h + w * v + 8) >> 4
    }

    fn round8_state_hash(m: &Model, p: &Prediction) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        macro_rules! hz {
            ($($e:expr),+ $(,)?) => { $( $e.hash(&mut h); )+ };
        }
        hz!(
            m.hist, m.kind_hist, m.prev_kind, m.prev_pb, m.z, m.gap, m.level,
            m.ev, m.pbh, m.prev_shape, m.lit_hist, m.lit_run, m.one_run,
            m.lit_l, m.one_burst, m.scan_end, m.scan_i, m.scan_ext,
            m.scan_active, m.scan_ext_ok, &m.at[..], &m.scan_list[..],
            m.scan_len, m.scan_cursor, &m.sign_hist[..], m.six, m.byte,
            m.gaps, m.calls, m.alphabets, m.r4_q, m.prev_entry, m.origin,
            m.compact, m.bool_run, m.last_n, m.tc, &m.plane[..],
            m.last_sign_tok, m.typed_calls, &m.weights[..], m.shared, m.bias,
            m.visits, m.shares, m.wide_share, m.gain, m.r,
            &m.last_sym[..], &m.bit_ring[..], m.bit_pos,
            m.sym_active_counts, m.sym_active_index,
        );
        for e in &m.suffix {
            hz!(e.valid, e.sig, e.pos);
        }
        for e in &m.sym_entries {
            hz!(e.valid, e.key, &e.counts[..], e.total);
        }
        for (i, &idx) in p.idxs.iter().enumerate() {
            m.counts[i].p_premasked(idx).hash(&mut h);
        }
        for (slot, &c) in EXTRA_COUNTERS.iter().enumerate() {
            if let Some(idx) = p.extra[slot] {
                m.counts[c].p_premasked(idx).hash(&mut h);
            }
        }
        for (slot, &c) in EXTRA2_COUNTERS.iter().enumerate() {
            if let Some(idx) = p.extra2[slot] {
                m.counts[c].p_premasked(idx).hash(&mut h);
            }
        }
        for (j, &idx) in p.scan_idxs.iter().enumerate() {
            if idx != u32::MAX {
                m.newcts[j].p_premasked(idx as usize).hash(&mut h);
            }
        }
        if p.node_tc_idx != u32::MAX {
            m.node_tc.p_premasked(p.node_tc_idx as usize).hash(&mut h);
        }
        if let Some(loc) = p.scan_sign_loc {
            m.sign_hist[loc].hash(&mut h);
        }
        h.finish()
    }

    fn round8_probe<F: Fn() -> Model>(
        setup: F,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
        bit: u32,
    ) -> (Prediction, Prediction) {
        let mut off = setup();
        off.bit_pos = 31;
        let p_off = off.predict(pbase, site, kind, nsym, node, tag, shape);

        let mut on = setup();
        on.bit_pos = 32;
        let p_on = on.predict(pbase, site, kind, nsym, node, tag, shape);
        let mut expected = p_off;
        expected.final_p = p_on.final_p;
        assert_eq!(p_on, expected, "R guard may only change final_p");

        let mut a = setup();
        a.bit_pos = 32;
        let pa = a.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(pa, p_on);
        let mut b = setup();
        b.bit_pos = 32;
        let mut pb = b.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(pb, p_on);
        pb.final_p = p_off.final_p;
        a.update(bit, &pa);
        b.update(bit, &pb);
        assert_eq!(
            round8_state_hash(&a, &pa),
            round8_state_hash(&b, &pb),
            "R guard must not change post-update state"
        );
        (p_on, p_off)
    }

    #[test]
    fn round8_r11_inner_high_node_sparse_edge_vote() {
        let setup = |z: u8| {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 2;
            m.tc = 0;
            m.z = z;
            m
        };
        let args = (256, 7, 4, 4, 0x104, 0, 0);
        let (p, base) = round8_probe(
            || setup(4), args.0, args.1, args.2, args.3, args.4, args.5, args.6, 1,
        );
        let h = hedge_prob(base.share, base.pr, base.base_p);
        assert_eq!(base.final_p, h);
        assert_eq!(base.share, 57344);
        assert!(base.pr < base.base_p);
        assert_eq!(p.inputs[35], 0);
        assert_eq!(p.inputs[35], base.inputs[35]);
        assert_eq!(p.sel, base.sel);
        assert!((445 + 64..445 + 96).contains(&p.sel));
        assert_eq!(p.final_p, round8_blend(h, squash(0), 1));
        assert_ne!(p.final_p, h);

        // Threshold neighbor z == 3 is outside z >= 4.
        let (edge, edge_base) = round8_probe(
            || setup(3), 256, 7, 4, 4, 0x104, 0, 0, 1,
        );
        assert_eq!(edge_base.final_p, hedge_prob(edge_base.share, edge_base.pr, edge_base.base_p));
        assert_eq!(edge.final_p, edge_base.final_p);

        // Extreme votes from the pooled edge counter.
        let seed_vote = |bit: u32| {
            move || {
                let mut m = setup(4);
                let r = scan_r(m.scan_end, m.scan_i);
                let (x8, y8) = XY[r.saturating_sub(1) as usize];
                let (x, y) = (u32::from(x8), u32::from(y8));
                let mmin = x.min(y);
                let side = u32::from(x > y);
                let d = scan_diag_level(&m.plane, x, y);
                let idx = (mix_hash(2 * mmin + side, d) as usize) & m.newcts[0].mask();
                for _ in 0..40 {
                    m.newcts[0].update_premasked(idx, bit);
                }
                m
            }
        };
        let (pos, pos_base) = round8_probe(seed_vote(1), 256, 7, 4, 4, 0x104, 0, 0, 1);
        assert!(pos.inputs[35] > 0);
        assert_eq!(pos.inputs[35], pos_base.inputs[35]);
        let vpos = squash(pos.inputs[35]);
        let hpos = hedge_prob(pos.share, pos.pr, pos.base_p);
        assert_eq!(pos.final_p, round8_blend(hpos, vpos, 1));
        assert!(vpos > squash(0));
        assert_ne!(pos.final_p, p.final_p);

        let (neg, neg_base) = round8_probe(seed_vote(0), 256, 7, 4, 4, 0x104, 0, 0, 0);
        assert!(neg.inputs[35] < 0);
        assert_eq!(neg.inputs[35], neg_base.inputs[35]);
        let vneg = squash(neg.inputs[35]);
        let hneg = hedge_prob(neg.share, neg.pr, neg.base_p);
        assert_eq!(neg.final_p, round8_blend(hneg, vneg, 1));
        assert!(vneg < squash(0));
        assert_ne!(neg.final_p, p.final_p);

        // Off-syntax: z below threshold, wrong node, extension, inactive, kind/nsym.
        let wrong_node = setup(4).predict(256, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(wrong_node.final_p, hedge_prob(wrong_node.share, wrong_node.pr, wrong_node.base_p));
        let mut ext = setup(4);
        ext.scan_ext = true;
        let pe = ext.predict(256, 7, 4, 4, 0x104, 0, 0);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));
        let inactive = Model::new().predict(256, 7, 4, 4, 0x104, 0, 0);
        assert_eq!(inactive.final_p, hedge_prob(inactive.share, inactive.pr, inactive.base_p));
        let other_kind = setup(4).predict(256, 7, 4, 6, 0x104, 0, 0);
        assert_eq!(other_kind.final_p, hedge_prob(other_kind.share, other_kind.pr, other_kind.base_p));

        // Non-16 k precedence: base_p >= 512 gives k = 12 on the same node.
        let mut prec = setup(4);
        prec.bit_pos = 32;
        let pp = prec.predict(512, 7, 4, 4, 0x104, 0, 0);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        assert_eq!(pp.final_p, calibrate_output(hp, 12));
        assert_ne!(pp.final_p, round8_blend(hp, squash(pp.inputs[35]), 1));

        // Encode/decode trace: R11 fires at bit_pos == 32.
        let configure = |m: &mut Model| {
            let mut s = setup(4);
            std::mem::swap(m, &mut s);
            m.bit_pos = 32;
        };
        let entries = [
            (1u32, 256i32, 7u32, 4u32, 4u32, 0x104u32, 0u32, 0u32),
            (0, 256, 7, 4, 4, 0x104, 0, 0),
            (1, 256, 7, 4, 4, 0x104, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, base.pr);
        assert_eq!(trace[0].share, base.share);
        assert_eq!(trace[0].inputs, base.inputs);
        assert_eq!(trace[0].sel, base.sel);
    }

    #[test]
    fn round8_r12_inner_upper_pair_learned_confidence() {
        let setup = |end: u32, i: u32| {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = end;
            m.scan_i = i;
            m.tc = 0;
            m.z = 0;
            m
        };
        let (p, base) = round8_probe(|| setup(24, 0), 2048, 7, 4, 4, 0x204, 0, 0, 1);
        let h = hedge_prob(base.share, base.pr, base.base_p);
        assert_eq!(base.final_p, h);
        assert_ne!(h, base.pr);
        assert_eq!(base.share, 57344);
        assert_eq!(p.pr, base.pr);
        assert_eq!(p.share, base.share);
        assert_eq!(p.inputs, base.inputs);
        assert_eq!(p.sel, base.sel);
        assert!((445 + 96..445 + 128).contains(&p.sel));
        assert_eq!(p.final_p, p.pr);
        assert_ne!(p.final_p, h);

        // Threshold neighbors: geo_r == 23 is outside geo_r >= 24.
        let (edge, edge_base) = round8_probe(
            || setup(23, 0), 2048, 7, 4, 4, 0x204, 0, 0, 1,
        );
        assert_eq!(scan_r(23, 0), 23);
        assert_eq!(edge_base.final_p, hedge_prob(edge_base.share, edge_base.pr, edge_base.base_p));
        assert_eq!(edge.final_p, edge_base.final_p);
        let (edge2, edge2_base) = round8_probe(
            || setup(24, 1), 2048, 7, 4, 4, 0x204, 0, 0, 1,
        );
        assert_eq!(scan_r(24, 1), 23);
        assert_eq!(edge2.final_p, edge2_base.final_p);

        // Neutral and extreme probability votes keep pr regardless of hedge.
        let extreme = |bias_val: i32| {
            move || {
                let mut m = setup(24, 0);
                let sel = m.predict(2048, 7, 4, 4, 0x204, 0, 0).sel;
                m.bias[sel] = bias_val;
                m
            }
        };
        let (hi, hi_base) = round8_probe(extreme(1_000_000), 2048, 7, 4, 4, 0x204, 0, 0, 1);
        assert_eq!(hi.pr, 4095);
        assert_eq!(hi.pr, hi_base.pr);
        assert_eq!(hi.final_p, 4095);
        assert_eq!(hi.final_p, hi.pr);
        assert_eq!(hi.inputs, hi_base.inputs);
        assert_eq!(hi.sel, hi_base.sel);

        let (lo, lo_base) = round8_probe(extreme(-1_000_000), 2048, 7, 4, 4, 0x204, 0, 0, 0);
        assert_eq!(lo.pr, 1);
        assert_eq!(lo.pr, lo_base.pr);
        assert_eq!(lo.final_p, 1);
        assert_eq!(lo.final_p, lo.pr);
        assert_eq!(lo.inputs, lo_base.inputs);
        assert_eq!(lo.sel, lo_base.sel);

        // Off-syntax identity: wrong node, extension, inactive, other nsym, root.
        for (node, kind, nsym) in [
            (0x104u32, 4u32, 4u32),
            (0x002, 4, 4),
            (0x10004, 4, 4),
            (0x204, 1, 4),
            (0x204, 4, 6),
        ] {
            let pp = setup(24, 0).predict(2048, 7, kind, nsym, node, 0, 0);
            let hh = hedge_prob(pp.share, pp.pr, pp.base_p);
            let expected = if node == 0x104 && kind == 4 && nsym == 4 {
                calibrate_output(hh, 12)
            } else {
                hh
            };
            assert_eq!(pp.final_p, expected, "node={node} kind={kind} nsym={nsym}");
        }
        let mut ext = setup(24, 0);
        ext.scan_ext = true;
        let pe = ext.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert_eq!(pe.final_p, hedge_prob(pe.share, pe.pr, pe.base_p));
        let inactive = Model::new().predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert_eq!(
            inactive.final_p,
            hedge_prob(inactive.share, inactive.pr, inactive.base_p)
        );

        // Non-16 k precedence: end >= 128 and base_p < 384 give k = 48.
        let mut prec = setup(128, 0);
        prec.bit_pos = 32;
        let pp = prec.predict(256, 7, 4, 4, 0x204, 0, 0);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        assert_eq!(scan_r(128, 0), 128);
        assert_eq!(pp.final_p, calibrate_output(hp, 48));
        assert_ne!(pp.final_p, pp.pr);

        // Encode/decode trace: R12 fires at bit_pos == 32.
        let configure = |m: &mut Model| {
            let mut s = setup(24, 0);
            std::mem::swap(m, &mut s);
            m.bit_pos = 32;
        };
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x204u32, 0u32, 0u32),
            (0, 2048, 7, 4, 4, 0x204, 0, 0),
            (1, 2048, 7, 4, 4, 0x204, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, base.pr);
        assert_eq!(trace[0].share, base.share);
        assert_eq!(trace[0].inputs, base.inputs);
        assert_eq!(trace[0].sel, base.sel);
    }

    #[test]
    fn round8_r13_inactive_cdf_event_recurrence_vote() {
        let setup = || {
            let mut m = Model::new();
            m.scan_active = false;
            m.scan_ext = false;
            m.scan_end = 0;
            m.scan_i = 0;
            m.tc = 0;
            m.z = 0;
            m
        };
        let (p, base) = round8_probe(|| setup(), 768, 7, 4, 4, 0x008, 0, 0, 1);
        let h = hedge_prob(base.share, base.pr, base.base_p);
        assert_eq!(base.base_p, 768);
        assert_eq!(base.final_p, h);
        assert_eq!(base.share, 57344);
        assert_eq!(base.sel, (mix_hash(mix_hash(4, 4), 0x008) as usize) & (HASH_SETS - 1));
        assert_eq!(p.inputs[20], 0);
        assert_eq!(p.inputs[20], base.inputs[20]);
        assert_eq!(p.pr, base.pr);
        assert_eq!(p.share, base.share);
        assert_eq!(p.inputs, base.inputs);
        assert_eq!(p.sel, base.sel);
        assert_eq!(p.final_p, round8_blend(h, squash(0), 2));
        assert_ne!(p.final_p, h);

        // Threshold neighbor base_p == 767 is outside base_p >= 768.
        let (edge, edge_base) = round8_probe(|| setup(), 767, 7, 4, 4, 0x008, 0, 0, 1);
        assert_eq!(edge_base.base_p, 767);
        assert_eq!(edge_base.final_p, hedge_prob(edge_base.share, edge_base.pr, edge_base.base_p));
        assert_eq!(edge.final_p, edge_base.final_p);

        // Neutral and extreme R07 event/node recurrence votes.
        let seed_vote = |bit: u32| {
            move || {
                let mut m = setup();
                let s_key = mix_hash(4, 0x008);
                let idx = (mix_hash(s_key, m.ev) as usize)
                    & m.counts[R07_COUNTER].mask();
                for _ in 0..40 {
                    m.counts[R07_COUNTER].update_premasked(idx, bit);
                }
                m
            }
        };
        let (pos, pos_base) = round8_probe(seed_vote(1), 768, 7, 4, 4, 0x008, 0, 0, 1);
        assert!(pos.inputs[20] > 0);
        assert_eq!(pos.inputs[20], pos_base.inputs[20]);
        assert_eq!(pos.pr, pos_base.pr);
        assert_eq!(pos.share, pos_base.share);
        assert_eq!(pos.sel, pos_base.sel);
        let vpos = squash(pos.inputs[20]);
        let hpos = hedge_prob(pos.share, pos.pr, pos.base_p);
        assert_eq!(pos.final_p, round8_blend(hpos, vpos, 2));
        assert!(vpos > squash(0));
        assert_ne!(pos.final_p, p.final_p);

        let (neg, neg_base) = round8_probe(seed_vote(0), 768, 7, 4, 4, 0x008, 0, 0, 0);
        assert!(neg.inputs[20] < 0);
        assert_eq!(neg.inputs[20], neg_base.inputs[20]);
        assert_eq!(neg.pr, neg_base.pr);
        assert_eq!(neg.share, neg_base.share);
        assert_eq!(neg.sel, neg_base.sel);
        let vneg = squash(neg.inputs[20]);
        let hneg = hedge_prob(neg.share, neg.pr, neg.base_p);
        assert_eq!(neg.final_p, round8_blend(hneg, vneg, 2));
        assert!(vneg < squash(0));
        assert_ne!(neg.final_p, p.final_p);

        // Off-syntax identity: active scan, other nsym/kind, below threshold, flagged root.
        let mut active = setup();
        active.scan_active = true;
        active.scan_end = 20;
        let pa = active.predict(768, 7, 4, 4, 0x008, 0, 0);
        assert_eq!(pa.final_p, hedge_prob(pa.share, pa.pr, pa.base_p));
        for (kind, nsym, node) in [(1u32, 4u32, 0x008u32), (4, 6, 0x008), (4, 2, 0x008), (4, 4, 0x10004)] {
            let pp = setup().predict(768, 7, kind, nsym, node, 0, 0);
            let hh = hedge_prob(pp.share, pp.pr, pp.base_p);
        let expected = hh;
        assert_eq!(
            pp.final_p,
            expected,
            "kind={kind} nsym={nsym} node={node}"
        );
        }

        // Non-16 k precedence on nearby hash path (R13 is disjoint from non-16 k).
        let mut prec = setup();
        prec.bit_pos = 32;
        prec.scan_len = 8;
        let idx = (mix_hash(0, 0) as usize) & prec.counts[15].mask();
        prec.counts[15].update_premasked(idx, 0);
        let pp = prec.predict(2048, 7, 4, 6, 0x0006, 55, 0);
        assert!(pp.inputs[18] < -256);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        assert_eq!(pp.final_p, calibrate_output(hp, 14));
        assert_ne!(pp.final_p, hp);

        // Encode/decode trace: R13 fires at bit_pos == 32.
        let configure = |m: &mut Model| {
            let mut s = setup();
            std::mem::swap(m, &mut s);
            m.bit_pos = 32;
        };
        let entries = [
            (1u32, 768i32, 7u32, 4u32, 4u32, 0x008u32, 0u32, 0u32),
            (0, 768, 7, 4, 4, 0x008, 0, 0),
            (1, 768, 7, 4, 4, 0x008, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, base.pr);
        assert_eq!(trace[0].share, base.share);
        assert_eq!(trace[0].inputs, base.inputs);
        assert_eq!(trace[0].sel, base.sel);
    }

    #[test]
    fn round8_r14_long_scan_entry_call_sequence_vote() {
        let setup = |end: u32| {
            let mut m = Model::new();
            m.scan_active = false;
            m.scan_ext = false;
            m.scan_end = end;
            m.scan_i = 0;
            m.tc = 0;
            m.z = 0;
            m
        };
        let (p, base) = round8_probe(|| setup(64), 2048, 7, 4, 3, 0x003, 0, 0, 1);
        let h = hedge_prob(base.share, base.pr, base.base_p);
        assert_eq!(base.final_p, h);
        assert_eq!(base.share, 57344);
        assert_eq!(p.inputs[28], 0);
        assert_eq!(p.inputs[28], base.inputs[28]);
        assert_eq!(p.pr, base.pr);
        assert_eq!(p.share, base.share);
        assert_eq!(p.inputs, base.inputs);
        assert_eq!(p.sel, base.sel);
        assert_eq!(p.final_p, round8_blend(h, squash(0), 2));
        if h != squash(0) {
            assert_ne!(p.final_p, h);
        }

        // Threshold neighbor end == 63 is outside end >= 64.
        let (edge, edge_base) = round8_probe(
            || setup(63), 2048, 7, 4, 3, 0x003, 0, 0, 1,
        );
        assert_eq!(edge_base.final_p, hedge_prob(edge_base.share, edge_base.pr, edge_base.base_p));
        assert_eq!(edge.final_p, edge_base.final_p);

        // Neutral and extreme call-sequence votes.
        let seed_vote = |bit: u32| {
            move || {
                let mut m = setup(64);
                let s_key = mix_hash(3, 0x003);
                let idx = (mix_hash(s_key, m.calls) as usize)
                    & m.counts[CALL_SEQ_COUNTER].mask();
                for _ in 0..40 {
                    m.counts[CALL_SEQ_COUNTER].update_premasked(idx, bit);
                }
                m
            }
        };
        let (pos, pos_base) = round8_probe(seed_vote(1), 2048, 7, 4, 3, 0x003, 0, 0, 1);
        assert!(pos.inputs[28] > 0);
        assert_eq!(pos.inputs[28], pos_base.inputs[28]);
        assert_eq!(pos.pr, pos_base.pr);
        assert_eq!(pos.share, pos_base.share);
        assert_eq!(pos.inputs, pos_base.inputs);
        assert_eq!(pos.sel, pos_base.sel);
        let vpos = squash(pos.inputs[28]);
        let hpos = hedge_prob(pos.share, pos.pr, pos.base_p);
        assert_eq!(pos.final_p, round8_blend(hpos, vpos, 2));
        assert!(vpos > squash(0));

        let (neg, neg_base) = round8_probe(seed_vote(0), 2048, 7, 4, 3, 0x003, 0, 0, 0);
        assert!(neg.inputs[28] < 0);
        assert_eq!(neg.inputs[28], neg_base.inputs[28]);
        assert_eq!(neg.pr, neg_base.pr);
        assert_eq!(neg.share, neg_base.share);
        assert_eq!(neg.inputs, neg_base.inputs);
        assert_eq!(neg.sel, neg_base.sel);
        let vneg = squash(neg.inputs[28]);
        let hneg = hedge_prob(neg.share, neg.pr, neg.base_p);
        assert_eq!(neg.final_p, round8_blend(hneg, vneg, 2));
        assert!(vneg < squash(0));

        // Off-syntax identity: wrong kind, wrong nsym, below threshold, active scan.
        for (kind, nsym) in [(1u32, 3u32), (4, 2), (4, 4), (4, 6)] {
            let pp = setup(64).predict(512, 7, kind, nsym, 0x003, 0, 0);
            let hh = hedge_prob(pp.share, pp.pr, pp.base_p);
            assert_eq!(pp.final_p, hh, "kind={kind} nsym={nsym}");
        }
        let mut active = setup(64);
        active.scan_active = true;
        active.scan_end = 20;
        let pa = active.predict(256, 7, 4, 4, 0x104, 0, 0);
        assert_eq!(pa.final_p, hedge_prob(pa.share, pa.pr, pa.base_p));

        // Non-16 k precedence on nearby hash path (R14 is disjoint from non-16 k).
        let mut prec = setup(64);
        prec.bit_pos = 32;
        prec.scan_len = 8;
        let idx = (mix_hash(0, 0) as usize) & prec.counts[15].mask();
        prec.counts[15].update_premasked(idx, 0);
        let pp = prec.predict(2048, 7, 4, 6, 0x0006, 55, 0);
        assert!(pp.inputs[18] < -256);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        assert_eq!(pp.final_p, calibrate_output(hp, 14));
        assert_ne!(pp.final_p, hp);

        // Encode/decode trace: R14 fires at bit_pos == 32.
        let configure = |m: &mut Model| {
            let mut s = setup(64);
            std::mem::swap(m, &mut s);
            m.bit_pos = 32;
        };
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 3u32, 0x003u32, 0u32, 0u32),
            (0, 2048, 7, 4, 3, 0x003, 0, 0),
            (1, 2048, 7, 4, 3, 0x003, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, base.pr);
        assert_eq!(trace[0].share, base.share);
        assert_eq!(trace[0].inputs, base.inputs);
        assert_eq!(trace[0].sel, base.sel);
    }

    #[test]
    fn round8_r15_five_way_low_child_shape_vote() {
        let setup = |node: u32, z: u8, prev_shape: u32| {
            let mut m = Model::new();
            m.scan_active = false;
            m.scan_ext = false;
            m.scan_end = 0;
            m.scan_i = 0;
            m.tc = 0;
            m.z = z;
            m.prev_shape = prev_shape;
            let _ = node;
            m
        };
        // Find the pr >= 256 threshold (k = 12) on the same five-way path.
        let mut probe = Model::new();
        let mut lo = 1i32;
        let mut hi = 4095i32;
        while lo < hi {
            let mid = (lo + hi) / 2;
            if probe.predict(mid, 7, 4, 5, 3, 0, 0).pr >= 256 {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        let k12_base = lo;
        let k16_base = lo - 1;
        assert!(k16_base >= 1);
        let (p, base) = round8_probe(
            || setup(3, 0, 0), k16_base, 7, 4, 5, 3, 0, 0, 1,
        );
        assert!(base.pr < 256);
        let h = hedge_prob(base.share, base.pr, base.base_p);
        assert_eq!(base.final_p, h);
        assert_eq!(base.share, 57344);
        assert_eq!(p.inputs[23], 0);
        assert_eq!(p.inputs[23], base.inputs[23]);
        assert_eq!(p.pr, base.pr);
        assert_eq!(p.share, base.share);
        assert_eq!(p.inputs, base.inputs);
        assert_eq!(p.sel, base.sel);
        assert_eq!(p.final_p, round8_blend(h, squash(0), 1));
        assert_ne!(p.final_p, h);

        // Threshold neighbor node == 4 is outside node < 4.
        let (edge, edge_base) = round8_probe(
            || setup(4, 0, 0), k16_base, 7, 4, 5, 4, 0, 0, 1,
        );
        assert!(edge_base.pr < 256);
        assert_eq!(edge_base.final_p, hedge_prob(edge_base.share, edge_base.pr, edge_base.base_p));
        assert_eq!(edge.final_p, edge_base.final_p);

        // Neutral and extreme R10 shape votes.
        let seed_vote = |bit: u32| {
            move || {
                let mut m = setup(3, 0, 0);
                let idx = (mix_hash(0, 0) as usize) & m.counts[R10_COUNTER].mask();
                for _ in 0..40 {
                    m.counts[R10_COUNTER].update_premasked(idx, bit);
                }
                m
            }
        };
        let (pos, pos_base) = round8_probe(seed_vote(1), k16_base, 7, 4, 5, 3, 0, 0, 1);
        assert!(pos.inputs[23] > 0);
        assert_eq!(pos.inputs[23], pos_base.inputs[23]);
        assert_eq!(pos.pr, pos_base.pr);
        assert_eq!(pos.share, pos_base.share);
        assert_eq!(pos.inputs, pos_base.inputs);
        assert_eq!(pos.sel, pos_base.sel);
        let vpos = squash(pos.inputs[23]);
        let hpos = hedge_prob(pos.share, pos.pr, pos.base_p);
        assert_eq!(pos.final_p, round8_blend(hpos, vpos, 1));
        assert!(vpos > squash(0));
        assert_ne!(pos.final_p, p.final_p);

        let (neg, neg_base) = round8_probe(seed_vote(0), k16_base, 7, 4, 5, 3, 0, 0, 0);
        assert!(neg.inputs[23] < 0);
        assert_eq!(neg.inputs[23], neg_base.inputs[23]);
        assert_eq!(neg.pr, neg_base.pr);
        assert_eq!(neg.share, neg_base.share);
        assert_eq!(neg.inputs, neg_base.inputs);
        assert_eq!(neg.sel, neg_base.sel);
        let vneg = squash(neg.inputs[23]);
        let hneg = hedge_prob(neg.share, neg.pr, neg.base_p);
        assert_eq!(neg.final_p, round8_blend(hneg, vneg, 1));
        assert!(vneg < squash(0));
        assert_ne!(neg.final_p, p.final_p);

        // Off-syntax identity: wrong kind, wrong nsym, node >= 4.
        for (kind, nsym) in [(1u32, 5u32), (4, 4), (4, 6)] {
            let pp = setup(3, 0, 0).predict(512, 7, kind, nsym, 3, 0, 0);
            let hh = hedge_prob(pp.share, pp.pr, pp.base_p);
            assert_eq!(pp.final_p, hh, "kind={kind} nsym={nsym}");
        }

        // Non-16 k precedence: pr >= 256 sets k = 12 while node < 4 holds.
        let mut prec = setup(3, 0, 0);
        prec.bit_pos = 32;
        let pp = prec.predict(k12_base, 7, 4, 5, 3, 0, 0);
        assert!(pp.pr >= 256);
        let hp = hedge_prob(pp.share, pp.pr, pp.base_p);
        assert_eq!(pp.final_p, calibrate_output(hp, 12));
        assert_ne!(pp.final_p, round8_blend(hp, squash(pp.inputs[23]), 1));

        // Encode/decode trace: R15 fires at bit_pos == 32.
        let configure = |m: &mut Model| {
            let mut s = setup(3, 0, 0);
            std::mem::swap(m, &mut s);
            m.bit_pos = 32;
        };
        let entries = [
            (1u32, k16_base, 7u32, 4u32, 5u32, 3u32, 0u32, 0u32),
            (0, k16_base, 7, 4, 5, 3, 0, 0),
            (1, k16_base, 7, 4, 5, 3, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace[0].final_p, p.final_p);
        assert_eq!(trace[0].pr, base.pr);
        assert_eq!(trace[0].share, base.share);
        assert_eq!(trace[0].inputs, base.inputs);
        assert_eq!(trace[0].sel, base.sel);
    }

    fn round8_blend_ref(h: i32, v: i32, w: i32) -> i32 {
        ((16 - w) * h + w * v + 8) >> 4
    }

    fn round7_k_ref(m: &Model, p: &Prediction) -> i64 {
        let kind = p.kind;
        let nsym = p.nsym;
        let node = p.node;
        let end = m.scan_end;
        let active = kind == 4 && nsym == 4 && m.scan_active;
        let flagged = active && node == 0x0001_0004;
        let root = flagged && !m.scan_ext;
        let inner = active && !flagged && !m.scan_ext;
        let geo_r = if active { scan_r(m.scan_end, m.scan_i) } else { 0 };
        let geo_mass = if active {
            let (x8, y8) = XY[geo_r.saturating_sub(1) as usize];
            scan_mass(&m.plane, u32::from(x8), u32::from(y8))
        } else {
            0
        };
        let sign = sign_literal_gate(
            kind,
            nsym,
            m.prev_kind,
            m.scan_cursor,
            m.scan_len,
        );
        let mut k = 16i64;
        if root && m.tc == 0 && end >= 128 && p.inputs[22] >= 1 {
            k = 28;
        }
        if root && m.tc == 1 && end >= 128 && geo_r < 64 {
            k = 28;
        }
        if root && m.tc == 2 && end >= 128 && p.base_p < 384 {
            k = 10;
        }
        if root && m.tc == 3 && end >= 128 && p.base_p >= 896 {
            k = 22;
        }
        if root && m.tc == 4 && end < 128 && p.pr >= 1024 {
            k = 12;
        }
        if root && m.tc == 6 && end >= 128 && p.base_p >= 896 {
            k = 24;
        }
        if root && m.tc == 7 && p.inputs[5] < -384 {
            k = 10;
        }
        if inner && node == 0x002 && end >= 128 && p.pr >= 3712 {
            k = 11;
        }
        if inner && node == 0x104 && p.base_p >= 512 {
            k = 12;
        }
        if inner && node == 0x204 && end >= 128 && p.base_p < 384 {
            k = 48;
        }
        if active && m.scan_ext && geo_mass >= 3 {
            k = 22;
        }
        if kind == 4 && nsym == 5 && p.pr >= 256 {
            k = 12;
        }
        if kind == 4 && nsym == 6 && m.scan_len >= 8 && p.inputs[18] < -256 {
            k = 14;
        }
        if kind == 4 && nsym == 8 && m.scan_len >= 8 && m.prev_pb < 10 {
            k = 28;
        }
        if kind == 4 && nsym == 8 && m.scan_len < 8 && p.inputs[19] >= 256 {
            k = 10;
        }
        if sign && m.bool_run >= 4 {
            k = 9;
        }
        if kind == 2 && nsym >= 3 && p.inputs[2] < 1 {
            k = 14;
        }
        k
    }

    fn round8_reference_final(m: &Model, p: &Prediction, bit_pos: u64) -> i32 {
        let h = hedge_prob(p.share, p.pr, p.base_p);
        let k = round7_k_ref(m, p);
        let mut out = calibrate_output(h, k);
        if k == 16 && bit_pos >= 32 {
            let blend = |v: i32, w: i32| round8_blend_ref(h, v, w);
            let kind = p.kind;
            let nsym = p.nsym;
            let node = p.node;
            let inputs = &p.inputs;
            if kind == 4 && nsym == 6 && node >= 8 {
                out = blend(squash(inputs[18]), 1);
            }
            if kind == 4 && nsym == 8 && m.scan_len >= 1 {
                out = blend(squash(inputs[2]), 1);
            }
            if kind == 0 && m.bool_run == 0 && m.one_run >= 1 {
                out = blend(p.base_p, 6);
            }
        }
        out
    }

    fn assert_round8_state_eq(a: &Model, b: &Model, p: &Prediction) {
        assert_eq!(a.hist, b.hist);
        assert_eq!(a.kind_hist, b.kind_hist);
        assert_eq!(a.prev_kind, b.prev_kind);
        assert_eq!(a.prev_pb, b.prev_pb);
        assert_eq!(a.z, b.z);
        assert_eq!(a.gap, b.gap);
        assert_eq!(a.level, b.level);
        assert_eq!(a.ev, b.ev);
        assert_eq!(a.pbh, b.pbh);
        assert_eq!(a.prev_shape, b.prev_shape);
        assert_eq!(a.lit_hist, b.lit_hist);
        assert_eq!(a.lit_run, b.lit_run);
        assert_eq!(a.one_run, b.one_run);
        assert_eq!(a.lit_l, b.lit_l);
        assert_eq!(a.one_burst, b.one_burst);
        assert_eq!(a.scan_end, b.scan_end);
        assert_eq!(a.scan_i, b.scan_i);
        assert_eq!(a.scan_ext, b.scan_ext);
        assert_eq!(a.scan_active, b.scan_active);
        assert_eq!(a.scan_ext_ok, b.scan_ext_ok);
        assert_eq!(a.at, b.at);
        assert_eq!(a.scan_list, b.scan_list);
        assert_eq!(a.scan_len, b.scan_len);
        assert_eq!(a.scan_cursor, b.scan_cursor);
        assert_eq!(a.sign_hist, b.sign_hist);
        assert_eq!(a.six, b.six);
        assert_eq!(a.byte, b.byte);
        assert_eq!(a.gaps, b.gaps);
        assert_eq!(a.calls, b.calls);
        assert_eq!(a.alphabets, b.alphabets);
        assert_eq!(a.r4_q, b.r4_q);
        assert_eq!(a.prev_entry, b.prev_entry);
        assert_eq!(a.origin, b.origin);
        assert_eq!(a.compact, b.compact);
        assert_eq!(a.bool_run, b.bool_run);
        assert_eq!(a.last_n, b.last_n);
        assert_eq!(a.tc, b.tc);
        assert_eq!(a.plane, b.plane);
        assert_eq!(a.last_sign_tok, b.last_sign_tok);
        assert_eq!(a.typed_calls, b.typed_calls);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.shared, b.shared);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.visits, b.visits);
        assert_eq!(a.shares, b.shares);
        assert_eq!(a.wide_share, b.wide_share);
        assert_eq!(a.gain, b.gain);
        assert_eq!(a.r, b.r);
        assert_eq!(a.last_sym, b.last_sym);
        assert_eq!(a.bit_ring, b.bit_ring);
        assert_eq!(a.bit_pos, b.bit_pos);
        assert_eq!(a.sym_active_counts, b.sym_active_counts);
        assert_eq!(a.sym_active_index, b.sym_active_index);
        let sa = a.suffix[p.suffix_idx];
        let sb = b.suffix[p.suffix_idx];
        assert_eq!(sa.valid, sb.valid);
        assert_eq!(sa.sig, sb.sig);
        assert_eq!(sa.pos, sb.pos);
        let ea = a.sym_entries[a.sym_active_index];
        let eb = b.sym_entries[b.sym_active_index];
        assert_eq!(ea.valid, eb.valid);
        assert_eq!(ea.key, eb.key);
        assert_eq!(ea.counts, eb.counts);
        assert_eq!(ea.total, eb.total);
        for i in 0..BASE_COUNTERS {
            assert_eq!(
                a.counts[i].p_premasked(p.idxs[i]),
                b.counts[i].p_premasked(p.idxs[i])
            );
        }
        for c in [LAST_SYM_COUNTER, RUN_COUNTER, NODE_MOTIF_COUNTER, PROB_TRANS_COUNTER] {
            assert_eq!(
                a.counts[c].p_premasked(p.idxs[c]),
                b.counts[c].p_premasked(p.idxs[c])
            );
        }
        for (slot, &counter) in EXTRA_COUNTERS.iter().enumerate() {
            if let Some(idx) = p.extra[slot] {
                assert_eq!(
                    a.counts[counter].p_premasked(idx),
                    b.counts[counter].p_premasked(idx)
                );
            }
        }
        for (slot, &counter) in EXTRA2_COUNTERS.iter().enumerate() {
            if let Some(idx) = p.extra2[slot] {
                assert_eq!(
                    a.counts[counter].p_premasked(idx),
                    b.counts[counter].p_premasked(idx)
                );
            }
        }
        for j in 0..NEW_COUNTERS {
            if p.scan_idxs[j] != u32::MAX {
                let idx = p.scan_idxs[j] as usize;
                assert_eq!(
                    a.newcts[j].p_premasked(idx),
                    b.newcts[j].p_premasked(idx)
                );
            }
        }
        if p.node_tc_idx != u32::MAX {
            let idx = p.node_tc_idx as usize;
            assert_eq!(
                a.node_tc.p_premasked(idx),
                b.node_tc.p_premasked(idx)
            );
        }
    }

    fn round8_guard_pair<F: Fn(&mut Model)>(
        configure: F,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) -> (Prediction, Prediction, Prediction, i64) {
        let mut off = Model::new();
        configure(&mut off);
        off.bit_pos = 31;
        let mut on = Model::new();
        configure(&mut on);
        on.bit_pos = 32;
        let p_off = off.predict(pbase, site, kind, nsym, node, tag, shape);
        let p_on = on.predict(pbase, site, kind, nsym, node, tag, shape);
        let mut a = p_off;
        let mut b = p_on;
        a.final_p = 0;
        b.final_p = 0;
        assert_eq!(a, b, "non-final_p prediction fields must match the guard-off baseline");
        let h = hedge_prob(p_on.share, p_on.pr, p_on.base_p);
        let k = round7_k_ref(&off, &p_off);
        assert_eq!(p_off.final_p, calibrate_output(h, k));
        assert_eq!(p_on.final_p, round8_reference_final(&off, &p_on, 32));

        let mut new_state = Model::new();
        configure(&mut new_state);
        new_state.bit_pos = 32;
        let p_new = new_state.predict(pbase, site, kind, nsym, node, tag, shape);
        let mut base_state = Model::new();
        configure(&mut base_state);
        base_state.bit_pos = 32;
        let p_base_raw = base_state.predict(pbase, site, kind, nsym, node, tag, shape);
        let mut p_base = p_base_raw;
        p_base.final_p = calibrate_output(
            hedge_prob(p_base.share, p_base.pr, p_base.base_p),
            k,
        );
        assert_eq!(p_new.final_p, p_on.final_p);
        new_state.update(1, &p_new);
        base_state.update(1, &p_base);
        assert_round8_state_eq(&new_state, &base_state, &p_new);
        (p_off, p_on, p_base, k)
    }

    fn assert_round8_trace<F: Fn(&mut Model) + Copy>(
        configure: F,
        steps: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) -> Vec<Prediction> {
        let mut enc_model = Model::new();
        configure(&mut enc_model);
        let mut dec_model = Model::new();
        configure(&mut dec_model);
        let trace = round7_run_model_trace(enc_model, dec_model, steps);
        let mut replay = Model::new();
        configure(&mut replay);
        let mut baseline = Model::new();
        configure(&mut baseline);
        for (i, p) in trace.iter().enumerate() {
            let bit_pos = replay.bit_pos;
            let h = hedge_prob(p.share, p.pr, p.base_p);
            let k = round7_k_ref(&replay, p);
            assert_eq!(p.final_p, round8_reference_final(&replay, p, bit_pos), "trace {i}");
            let mut p_base = *p;
            p_base.final_p = calibrate_output(h, k);
            replay.update(steps[i].0, p);
            baseline.update(steps[i].0, &p_base);
            assert_round8_state_eq(&replay, &baseline, p);
        }
        trace
    }

    #[test]
    fn round8_r16_six_way_position_suffix() {
        let h_for = |p: &Prediction| hedge_prob(p.share, p.pr, p.base_p);

        // Neutral vote: fresh position-suffix counter gives input 18 == 0.
        let (_, neutral, _, k) = round8_guard_pair(
            |_| {},
            1500,
            7,
            4,
            6,
            8,
            55,
            0,
        );
        assert_eq!(k, 16);
        assert_eq!(neutral.inputs[18], 0);
        let h = h_for(&neutral);
        assert_eq!(neutral.final_p, round8_blend_ref(h, 2048, 1));
        assert_ne!(neutral.final_p, h);

        // Threshold neighbor node < 8 does not fire; node == 8 does.
        let (_, node7, _, _) = round8_guard_pair(
            |_| {},
            1500,
            7,
            4,
            6,
            7,
            55,
            0,
        );
        assert_eq!(node7.final_p, h_for(&node7));
        let (_, node8, _, _) = round8_guard_pair(
            |_| {},
            1500,
            7,
            4,
            6,
            8,
            55,
            0,
        );
        assert_eq!(
            node8.final_p,
            round8_blend_ref(h_for(&node8), squash(node8.inputs[18]), 1)
        );

        // Extreme positive and negative position votes.
        let seed_vote = |bit: u32| {
            move |x: &mut Model| {
                let idx = (mix_hash(x.six, x.byte) as usize)
                    & x.counts[R05_COUNTER].mask();
                for _ in 0..200 {
                    x.counts[R05_COUNTER].update_premasked(idx, bit);
                }
            }
        };
        let (_, neg, _, _) = round8_guard_pair(
            seed_vote(0),
            1500,
            7,
            4,
            6,
            8,
            55,
            0,
        );
        assert!(neg.inputs[18] <= -256);
        assert_eq!(
            neg.final_p,
            round8_blend_ref(h_for(&neg), squash(neg.inputs[18]), 1)
        );
        assert!(neg.final_p < h_for(&neg));
        let (_, pos, _, _) = round8_guard_pair(
            seed_vote(1),
            1500,
            7,
            4,
            6,
            8,
            55,
            0,
        );
        assert!(pos.inputs[18] >= 256);
        assert_eq!(
            pos.final_p,
            round8_blend_ref(h_for(&pos), squash(pos.inputs[18]), 1)
        );
        assert!(pos.final_p > h_for(&pos));

        // Off-syntax identities.
        for (kind, nsym, node) in [
            (4u32, 5u32, 8u32),
            (4, 7, 8),
            (4, 6, 7),
            (0, 6, 8),
            (2, 1, 8),
        ] {
            let (_, p, _, k) = round8_guard_pair(
                |_| {},
                1500,
                7,
                kind,
                nsym,
                node,
                55,
                0,
            );
            assert_eq!(p.final_p, calibrate_output(h_for(&p), k));
        }

        // Non-16 k precedence: R05 < -256 and scan_len >= 8 select k=14;
        // round-7 calibration wins and R16 must not override it.
        let (_, k14, _, k) = round8_guard_pair(
            move |x: &mut Model| {
                x.scan_len = 8;
                let idx = (mix_hash(x.six, x.byte) as usize)
                    & x.counts[R05_COUNTER].mask();
                for _ in 0..200 {
                    x.counts[R05_COUNTER].update_premasked(idx, 0);
                }
            },
            1500,
            7,
            4,
            6,
            8,
            55,
            0,
        );
        assert_eq!(k, 14);
        assert!(k14.inputs[18] <= -256);
        assert_eq!(
            k14.final_p,
            calibrate_output(h_for(&k14), 14)
        );
        assert_ne!(
            k14.final_p,
            round8_blend_ref(h_for(&k14), squash(k14.inputs[18]), 1)
        );
        // Same state with scan_len 7 keeps k=16 and fires.
        let (_, k16, _, k7) = round8_guard_pair(
            move |x: &mut Model| {
                x.scan_len = 7;
                let idx = (mix_hash(x.six, x.byte) as usize)
                    & x.counts[R05_COUNTER].mask();
                for _ in 0..200 {
                    x.counts[R05_COUNTER].update_premasked(idx, 0);
                }
            },
            1500,
            7,
            4,
            6,
            8,
            55,
            0,
        );
        assert_eq!(k7, 16);
        assert_eq!(
            k16.final_p,
            round8_blend_ref(h_for(&k16), squash(k16.inputs[18]), 1)
        );

        // 31/32 committed-bit guard and identical history.
        let mut g31 = Model::new();
        g31.bit_pos = 31;
        let p31 = g31.predict(1500, 7, 4, 6, 8, 55, 0);
        assert_eq!(p31.final_p, h_for(&p31));
        let mut g32 = Model::new();
        g32.bit_pos = 32;
        let p32 = g32.predict(1500, 7, 4, 6, 8, 55, 0);
        assert_eq!(p32.final_p, round8_blend_ref(h_for(&p32), 2048, 1));
        let mut p31_fields = p31;
        let mut p32_fields = p32;
        p31_fields.final_p = 0;
        p32_fields.final_p = 0;
        assert_eq!(p31_fields, p32_fields);

        // Encode/decode trace, including node threshold and k=14 path.
        let trace = assert_round8_trace(
            |m| m.bit_pos = 30,
            &[
                (1, 1500, 7, 4, 6, 8, 55, 0),
                (0, 1500, 7, 4, 6, 7, 55, 0),
                (1, 1500, 7, 4, 6, 8, 55, 0),
            ],
        );
        assert_eq!(trace[0].final_p, h_for(&trace[0]));
        assert_eq!(trace[1].final_p, h_for(&trace[1]));
        assert_eq!(
            trace[2].final_p,
            round8_blend_ref(h_for(&trace[2]), squash(trace[2].inputs[18]), 1)
        );
    }

    #[test]
    fn round8_r18_eight_way_scan_list_k2() {
        let h_for = |p: &Prediction| hedge_prob(p.share, p.pr, p.base_p);
        let node = 8u32;

        // Threshold neighbors: scan_len 0 does not fire, scan_len 1 fires.
        let (_, zero_len, _, k0) = round8_guard_pair(
            |_| {},
            1500,
            7,
            4,
            8,
            node,
            55,
            0,
        );
        assert_eq!(k0, 16);
        assert_eq!(zero_len.inputs[2], 0);
        assert_eq!(zero_len.final_p, h_for(&zero_len));

        let (_, one_len, _, k1) = round8_guard_pair(
            |x| x.scan_len = 1,
            1500,
            7,
            4,
            8,
            node,
            55,
            0,
        );
        assert_eq!(k1, 16);
        assert_eq!(one_len.inputs[2], 0);
        assert_eq!(
            one_len.final_p,
            round8_blend_ref(h_for(&one_len), 2048, 1)
        );
        assert_ne!(one_len.final_p, h_for(&one_len));

        // Extreme positive and negative typed-call K2 votes.
        let k2_idx = |m: &Model| {
            let key = mix_hash(mix_hash(8, node), m.typed_calls);
            (key as usize) & m.counts[1].mask()
        };
        let seed_vote = move |bit: u32| {
            move |x: &mut Model| {
                x.scan_len = 1;
                let idx = k2_idx(x);
                for _ in 0..200 {
                    x.counts[1].update_premasked(idx, bit);
                }
            }
        };
        let (_, neg, _, _) = round8_guard_pair(
            seed_vote(0),
            1500,
            7,
            4,
            8,
            node,
            55,
            0,
        );
        assert!(neg.inputs[2] <= -256, "input2={}", neg.inputs[2]);
        assert_eq!(
            neg.final_p,
            round8_blend_ref(h_for(&neg), squash(neg.inputs[2]), 1)
        );
        assert!(neg.final_p < h_for(&neg));
        let (_, pos, _, _) = round8_guard_pair(
            seed_vote(1),
            1500,
            7,
            4,
            8,
            node,
            55,
            0,
        );
        assert!(pos.inputs[2] >= 256, "input2={}", pos.inputs[2]);
        assert_eq!(
            pos.final_p,
            round8_blend_ref(h_for(&pos), squash(pos.inputs[2]), 1)
        );
        assert!(pos.final_p > h_for(&pos));

        // Off-syntax identities.
        for (kind, nsym, node_off, scan_len) in [
            (4u32, 5u32, 8u32, 1usize),
            (4, 6, 0, 1),
            (4, 7, 0, 1),
            (0, 8, 8, 1),
            (2, 1, 8, 1),
        ] {
            let (_, p, _, k) = round8_guard_pair(
                move |x| x.scan_len = scan_len,
                1500,
                7,
                kind,
                nsym,
                node_off,
                55,
                0,
            );
            assert_eq!(p.final_p, calibrate_output(h_for(&p), k));
        }
        // nsym=6 with node 0 keeps R16 off; scan_len 1 keeps k 16.
        let (_, nsym6, _, k6) = round8_guard_pair(
            |x| x.scan_len = 1,
            1500,
            7,
            4,
            6,
            0,
            55,
            0,
        );
        assert_eq!(k6, 16);
        assert_eq!(nsym6.final_p, h_for(&nsym6));

        // Non-16 k precedence: scan_len >= 8 and prev_pb < 10 select k=28;
        // R18 must not override.
        let (_, k28, _, k_hi) = round8_guard_pair(
            |x| x.scan_len = 8,
            1500,
            7,
            4,
            8,
            node,
            55,
            0,
        );
        assert_eq!(k_hi, 28);
        assert_eq!(k28.final_p, calibrate_output(h_for(&k28), 28));
        assert_ne!(
            k28.final_p,
            round8_blend_ref(h_for(&k28), squash(k28.inputs[2]), 1)
        );
        // Short list with positive gap counter selects k=10; R18 must not override.
        let (_, k10, _, k_short) = round8_guard_pair(
            move |x: &mut Model| {
                x.scan_len = 1;
                let idx = (mix_hash(0u32, 0u32) as usize)
                    & x.counts[R06_COUNTER].mask();
                for _ in 0..200 {
                    x.counts[R06_COUNTER].update_premasked(idx, 1);
                }
            },
            1500,
            7,
            4,
            8,
            node,
            55,
            0,
        );
        assert_eq!(k_short, 10);
        assert!(k10.inputs[19] >= 256, "input19={}", k10.inputs[19]);
        assert_eq!(k10.final_p, calibrate_output(h_for(&k10), 10));
        assert_ne!(
            k10.final_p,
            round8_blend_ref(h_for(&k10), squash(k10.inputs[2]), 1)
        );

        // 31/32 committed-bit guard.
        let mut g31 = Model::new();
        g31.scan_len = 1;
        g31.bit_pos = 31;
        let p31 = g31.predict(1500, 7, 4, 8, node, 55, 0);
        assert_eq!(p31.final_p, h_for(&p31));
        let mut g32 = Model::new();
        g32.scan_len = 1;
        g32.bit_pos = 32;
        let p32 = g32.predict(1500, 7, 4, 8, node, 55, 0);
        assert_eq!(
            p32.final_p,
            round8_blend_ref(h_for(&p32), 2048, 1)
        );
        let mut f31 = p31;
        let mut f32 = p32;
        f31.final_p = 0;
        f32.final_p = 0;
        assert_eq!(f31, f32);

        // Encode/decode trace across the guard transition.
        let trace = assert_round8_trace(
            |m| {
                m.scan_len = 1;
                m.bit_pos = 30;
            },
            &[
                (0, 1500, 7, 4, 8, node, 55, 0),
                (0, 1500, 7, 4, 8, node, 55, 0),
                (1, 1500, 7, 4, 8, node, 55, 0),
            ],
        );
        assert_eq!(trace[0].final_p, h_for(&trace[0]));
        assert_eq!(trace[1].final_p, h_for(&trace[1]));
        assert!(trace[2].inputs[19] < 256);
        assert_eq!(
            trace[2].final_p,
            round8_blend_ref(h_for(&trace[2]), squash(trace[2].inputs[2]), 1)
        );
    }

    #[test]
    fn round8_r19_first_bool_after_one_bit() {
        let h_for = |p: &Prediction| hedge_prob(p.share, p.pr, p.base_p);

        // Threshold neighbors: one_run 0 baseline, one_run 1 fires; bool_run > 0 off.
        let (_, one0, _, k0) = round8_guard_pair(
            |_| {},
            1500,
            7,
            0,
            2,
            0,
            0,
            0,
        );
        assert_eq!(k0, 16);
        assert_eq!(one0.final_p, h_for(&one0));
        let (_, one1, _, k1) = round8_guard_pair(
            |x| x.one_run = 1,
            1500,
            7,
            0,
            2,
            0,
            0,
            0,
        );
        assert_eq!(k1, 16);
        assert_eq!(one1.base_p, 1500);
        assert_eq!(
            one1.final_p,
            round8_blend_ref(h_for(&one1), one1.base_p, 6)
        );
        assert_ne!(one1.final_p, h_for(&one1));
        let (_, one4, _, _) = round8_guard_pair(
            |x| x.one_run = 4,
            1500,
            7,
            0,
            2,
            0,
            0,
            0,
        );
        assert_eq!(
            one4.final_p,
            round8_blend_ref(h_for(&one4), one4.base_p, 6)
        );

        for br in [1u32, 2, 7] {
            let (_, p, _, k) = round8_guard_pair(
                move |x| {
                    x.bool_run = br;
                    x.one_run = 1;
                },
                1500,
                7,
                0,
                2,
                0,
                0,
                0,
            );
            assert_eq!(k, 16);
            assert_eq!(p.final_p, calibrate_output(h_for(&p), k));
        }

        // Neutral and extreme base_p votes. A bias shifts pr so the neutral
        // vote moves the prediction toward 2048.
        let (_, neutral, _, _) = round8_guard_pair(
            |x| {
                x.one_run = 1;
                x.bias[BOOL_CONT_SEL + 1] = 4096;
            },
            2048,
            7,
            0,
            2,
            0,
            0,
            0,
        );
        assert_eq!(neutral.base_p, 2048);
        assert_ne!(neutral.pr, 2048);
        assert_eq!(
            neutral.final_p,
            round8_blend_ref(h_for(&neutral), 2048, 6)
        );
        assert_ne!(neutral.final_p, h_for(&neutral));
        for pbase in [1i32, 4095] {
            let (_, extreme, _, _) = round8_guard_pair(
                |x| x.one_run = 1,
                pbase,
                7,
                0,
                2,
                0,
                0,
                0,
            );
            assert_eq!(extreme.base_p, pbase);
            assert_eq!(
                extreme.final_p,
                round8_blend_ref(h_for(&extreme), pbase, 6)
            );
            assert!((1..=4095).contains(&extreme.final_p));
        }

        // Off-syntax identities.
        for (kind, nsym, node) in [
            (1u32, 2u32, 0u32),
            (2, 1, 0),
            (4, 2, 0),
            (4, 6, 0),
            (4, 7, 0),
            (4, 8, 0),
        ] {
            let (_, p, _, k) = round8_guard_pair(
                move |x| {
                    x.one_run = 1;
                },
                1500,
                7,
                kind,
                nsym,
                node,
                0,
                0,
            );
            assert_eq!(p.final_p, calibrate_output(h_for(&p), k));
        }

        // kind==0 has no round-7 k override, so k stays 16 for all states.
        let (_, wide, _, k) = round8_guard_pair(
            move |x: &mut Model| {
                x.one_run = 1;
                x.scan_active = true;
                x.scan_ext = true;
                x.scan_end = 300;
                x.scan_len = 16;
                x.prev_pb = 31;
            },
            1500,
            7,
            0,
            2,
            0,
            0,
            0,
        );
        assert_eq!(k, 16);
        assert_eq!(
            wide.final_p,
            round8_blend_ref(h_for(&wide), wide.base_p, 6)
        );

        // 31/32 committed-bit guard.
        let mut g31 = Model::new();
        g31.one_run = 1;
        g31.bit_pos = 31;
        let p31 = g31.predict(1500, 7, 0, 2, 0, 0, 0);
        assert_eq!(p31.final_p, h_for(&p31));
        let mut g32 = Model::new();
        g32.one_run = 1;
        g32.bit_pos = 32;
        let p32 = g32.predict(1500, 7, 0, 2, 0, 0, 0);
        assert_eq!(
            p32.final_p,
            round8_blend_ref(h_for(&p32), p32.base_p, 6)
        );
        let mut f31 = p31;
        let mut f32 = p32;
        f31.final_p = 0;
        f32.final_p = 0;
        assert_eq!(f31, f32);

        // Encode/decode trace: guard off at 31, fire at 33 after bool reset.
        let trace = assert_round8_trace(
            |m| m.bit_pos = 30,
            &[
                (1, 1500, 7, 2, 1, 0, 0, 0),
                (0, 1500, 7, 0, 2, 0, 0, 0),
                (0, 1500, 7, 2, 1, 0, 0, 0),
                (1, 1500, 7, 0, 2, 0, 0, 0),
            ],
        );
        assert_eq!(trace[0].final_p, h_for(&trace[0]));
        assert_eq!(trace[1].final_p, h_for(&trace[1]));
        assert_eq!(trace[2].final_p, h_for(&trace[2]));
        assert_eq!(
            trace[3].final_p,
            round8_blend_ref(h_for(&trace[3]), trace[3].base_p, 6)
        );
        assert_ne!(trace[3].final_p, h_for(&trace[3]));
    }

    fn r8_w5_blend(h: i32, v: i32, w: i32) -> i32 {
        ((16 - w) * h + w * v + 8) >> 4
    }

    fn r8_baseline_h(p: &Prediction) -> i32 {
        hedge_prob(p.share, p.pr, p.base_p)
    }

    fn r8_assert_same_non_final(a: &Prediction, b: &Prediction) {
        let mut a2 = *a;
        let mut b2 = *b;
        a2.final_p = 0;
        b2.final_p = 0;
        assert_eq!(a2, b2, "non-final prediction fields differ");
    }

    fn r8_set_fresh_p12(table: &mut CounterTable, idx: usize, p12: i32) {
        assert_eq!(table.p_premasked(idx), 2048);
        let p16 = p12 * 16 - 8;
        assert!((16384..=49151).contains(&p16));
        let target = 32768 + 2 * (p16 - 32768);
        assert!((0..=65535).contains(&target));
        table.update_premasked_target(idx, target);
        assert_eq!(table.p_premasked(idx), p12);
    }

    fn r8_saturate(table: &mut CounterTable, idx: usize, positive: bool) {
        let target = if positive { 65535 } else { 0 };
        for _ in 0..500 {
            let s = stretch(table.p_premasked(idx));
            if (positive && s >= 768) || (!positive && s <= -768) {
                return;
            }
            table.update_premasked_target(idx, target);
        }
        panic!("counter did not saturate");
    }

    fn r8_assert_model_state_eq(a: &Model, b: &Model, pred: &Prediction) {
        assert_eq!(a.hist, b.hist);
        assert_eq!(a.kind_hist, b.kind_hist);
        assert_eq!(a.prev_kind, b.prev_kind);
        assert_eq!(a.prev_pb, b.prev_pb);
        assert_eq!(a.z, b.z);
        assert_eq!(a.gap, b.gap);
        assert_eq!(a.level, b.level);
        assert_eq!(a.ev, b.ev);
        assert_eq!(a.pbh, b.pbh);
        assert_eq!(a.prev_shape, b.prev_shape);
        assert_eq!(a.lit_hist, b.lit_hist);
        assert_eq!(a.lit_run, b.lit_run);
        assert_eq!(a.one_run, b.one_run);
        assert_eq!(a.lit_l, b.lit_l);
        assert_eq!(a.one_burst, b.one_burst);
        assert_eq!(a.scan_end, b.scan_end);
        assert_eq!(a.scan_i, b.scan_i);
        assert_eq!(a.scan_ext, b.scan_ext);
        assert_eq!(a.scan_active, b.scan_active);
        assert_eq!(a.scan_ext_ok, b.scan_ext_ok);
        assert_eq!(a.at, b.at);
        assert_eq!(a.scan_list, b.scan_list);
        assert_eq!(a.scan_len, b.scan_len);
        assert_eq!(a.scan_cursor, b.scan_cursor);
        assert_eq!(a.sign_hist, b.sign_hist);
        assert_eq!(a.six, b.six);
        assert_eq!(a.byte, b.byte);
        assert_eq!(a.gaps, b.gaps);
        assert_eq!(a.calls, b.calls);
        assert_eq!(a.alphabets, b.alphabets);
        assert_eq!(a.r4_q, b.r4_q);
        assert_eq!(a.prev_entry, b.prev_entry);
        assert_eq!(a.origin, b.origin);
        assert_eq!(a.compact, b.compact);
        assert_eq!(a.bool_run, b.bool_run);
        assert_eq!(a.last_n, b.last_n);
        assert_eq!(a.tc, b.tc);
        assert_eq!(a.plane, b.plane);
        assert_eq!(a.last_sign_tok, b.last_sign_tok);
        assert_eq!(a.typed_calls, b.typed_calls);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.shared, b.shared);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.visits, b.visits);
        assert_eq!(a.shares, b.shares);
        assert_eq!(a.wide_share, b.wide_share);
        assert_eq!(a.gain, b.gain);
        assert_eq!(a.r, b.r);
        assert_eq!(a.last_sym, b.last_sym);
        assert_eq!(a.bit_ring, b.bit_ring);
        assert_eq!(a.bit_pos, b.bit_pos);
        assert_eq!(a.sym_active_counts, b.sym_active_counts);
        assert_eq!(a.sym_active_index, b.sym_active_index);
        let ea = a.suffix[pred.suffix_idx];
        let eb = b.suffix[pred.suffix_idx];
        assert_eq!((ea.valid, ea.sig, ea.pos), (eb.valid, eb.sig, eb.pos));
        for i in 0..BASE_COUNTERS {
            let idx = pred.idxs[i];
            assert_eq!(
                a.counts[i].p_premasked(idx),
                b.counts[i].p_premasked(idx),
                "base counter {i}"
            );
        }
        if pred.kind == 4 {
            for c in [LAST_SYM_COUNTER, RUN_COUNTER, NODE_MOTIF_COUNTER, PROB_TRANS_COUNTER] {
                let idx = pred.idxs[c];
                assert_eq!(
                    a.counts[c].p_premasked(idx),
                    b.counts[c].p_premasked(idx),
                    "kind4 counter {c}"
                );
            }
        }
        for (slot, &c) in EXTRA_COUNTERS.iter().enumerate() {
            if let Some(idx) = pred.extra[slot] {
                assert_eq!(
                    a.counts[c].p_premasked(idx),
                    b.counts[c].p_premasked(idx),
                    "extra counter {c}"
                );
            }
        }
        for (slot, &c) in EXTRA2_COUNTERS.iter().enumerate() {
            if let Some(idx) = pred.extra2[slot] {
                assert_eq!(
                    a.counts[c].p_premasked(idx),
                    b.counts[c].p_premasked(idx),
                    "extra2 counter {c}"
                );
            }
        }
        for j in 0..NEW_COUNTERS {
            if pred.scan_idxs[j] != u32::MAX {
                let idx = pred.scan_idxs[j] as usize;
                assert_eq!(
                    a.newcts[j].p_premasked(idx),
                    b.newcts[j].p_premasked(idx),
                    "scan counter {j}"
                );
            }
        }
        if pred.node_tc_idx != u32::MAX {
            let idx = pred.node_tc_idx as usize;
            assert_eq!(
                a.node_tc.p_premasked(idx),
                b.node_tc.p_premasked(idx),
                "node_tc counter"
            );
        }
    }

    fn r8_check_update_matches_baseline<F: Fn() -> Model>(
        make: F,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
        bit: u32,
    ) -> Prediction {
        let mut a = make();
        let p = a.predict(pbase, site, kind, nsym, node, tag, shape);
        let mut baseline = p;
        baseline.final_p = hedge_prob(p.share, p.pr, p.base_p);
        assert_eq!(baseline.pr, p.pr);
        assert_eq!(baseline.share, p.share);
        assert_eq!(baseline.inputs, p.inputs);
        assert_eq!(baseline.sel, p.sel);
        assert_eq!(baseline.base_p, p.base_p);
        let mut b = make();
        let p2 = b.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(p, p2);
        a.update(bit, &p);
        b.update(bit, &baseline);
        r8_assert_model_state_eq(&a, &b, &p);
        p
    }

    fn r8_sign_model(bool_run: u32, bit_pos: u64) -> Model {
        let mut m = Model::new();
        m.prev_kind = 5;
        m.scan_len = 2;
        m.scan_cursor = 0;
        m.scan_list[0] = (5u16 << 3) | 1;
        m.scan_list[1] = (17u16 << 3) | 3;
        m.bool_run = bool_run;
        m.bit_pos = bit_pos;
        m
    }

    #[test]
    fn round8_r21_sign_after_bool_half_weight() {
        assert_eq!(squash(0), 2048);
        assert_eq!(squash(768), 3902);
        assert_eq!(squash(-768), 194);

        // Neutral vote at pbase 1000: h=1000 and blend pulls half-way to 2048.
        let mut neutral = r8_sign_model(1, 32);
        let pn = neutral.predict(1000, 7, 2, 1, 0, 0, 0);
        assert_eq!(pn.inputs[4], 0);
        let hn = r8_baseline_h(&pn);
        assert_ne!(hn, 2048);
        assert_eq!(pn.final_p, r8_w5_blend(hn, 2048, 8));
        assert_eq!(pn.final_p, 1525);
        assert_ne!(pn.final_p, hn);

        // Threshold neighbour: bool_run == 0 does not fire.
        let mut below = r8_sign_model(0, 32);
        let pb = below.predict(1000, 7, 2, 1, 0, 0, 0);
        r8_assert_same_non_final(&pn, &pb);
        assert_eq!(pb.final_p, r8_baseline_h(&pb));
        assert_eq!(pb.final_p, hn);

        // Extreme positive and negative votes.
        let mut probe = r8_sign_model(1, 32);
        let probe_p = probe.predict(2048, 7, 2, 1, 0, 0, 0);
        let k4_idx = probe_p.idxs[3];
        let mut pos = r8_sign_model(1, 32);
        r8_saturate(&mut pos.counts[3], k4_idx, true);
        let pp = pos.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pp.inputs[4], 768);
        assert_eq!(squash(pp.inputs[4]), 3902);
        let hp = r8_baseline_h(&pp);
        assert_eq!(hp, 2048);
        assert_eq!(pp.final_p, r8_w5_blend(hp, 3902, 8));
        assert_eq!(pp.final_p, 2975);

        let mut neg = r8_sign_model(1, 32);
        r8_saturate(&mut neg.counts[3], k4_idx, false);
        let pneg = neg.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pneg.inputs[4], -768);
        assert_eq!(squash(pneg.inputs[4]), 194);
        let hneg = r8_baseline_h(&pneg);
        assert_eq!(hneg, 2048);
        assert_eq!(pneg.final_p, r8_w5_blend(hneg, 194, 8));
        assert_eq!(pneg.final_p, 1121);

        // 31/32 committed bit guard and off-syntax identity.
        let mut guard31 = r8_sign_model(1, 31);
        r8_saturate(&mut guard31.counts[3], k4_idx, true);
        let p31 = guard31.predict(2048, 7, 2, 1, 0, 0, 0);
        r8_assert_same_non_final(&pp, &p31);
        assert_eq!(p31.final_p, r8_baseline_h(&p31));
        assert_eq!(p31.final_p, 2048);
        assert_ne!(p31.final_p, pp.final_p);

        // Off-syntax: non-sign literal / CDF / bool paths keep h.
        let mut off_kind = r8_sign_model(1, 32);
        let po = off_kind.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(po.final_p, r8_baseline_h(&po));
        let mut off_bool = r8_sign_model(1, 32);
        let pbool = off_bool.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(pbool.final_p, r8_baseline_h(&pbool));

        // Non-16 k precedence: bool_run >= 4 already selects k=9.
        let mut k9 = r8_sign_model(4, 32);
        let pk9 = k9.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pk9.inputs[4], 0);
        let hk9 = r8_baseline_h(&pk9);
        assert_eq!(pk9.final_p, calibrate_prob(hk9, 9));
        assert_eq!(pk9.final_p, 1475);
        assert_ne!(pk9.final_p, r8_w5_blend(hk9, 2048, 8));
        let mut k3 = r8_sign_model(3, 32);
        let pk3 = k3.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pk3.final_p, r8_w5_blend(r8_baseline_h(&pk3), 2048, 8));

        // Post-update state is identical to the pre-round-8 h baseline.
        let upd = r8_check_update_matches_baseline(
            || r8_sign_model(1, 32),
            2048,
            7,
            2,
            1,
            0,
            0,
            0,
            1,
        );
        assert_eq!(upd.final_p, r8_w5_blend(r8_baseline_h(&upd), squash(upd.inputs[4]), 8));

        // Encode/decode trace: bit_pos 31 skips R21, later sign after a bool fires it.
        let entries = [
            (1u32, 2048i32, 7u32, 2u32, 1u32, 0u32, 0u32, 0u32),
            (1, 2048, 7, 0, 2, 0, 0, 0),
            (0, 2048, 7, 2, 1, 0, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(
            |m| {
                *m = r8_sign_model(1, 31);
                m.scan_len = 2;
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 1, 0]);
        assert_eq!(trace[0].final_p, r8_baseline_h(&trace[0]));
        assert_eq!(
            trace[2].final_p,
            r8_w5_blend(r8_baseline_h(&trace[2]), squash(trace[2].inputs[4]), 8)
        );
        assert_ne!(trace[2].final_p, r8_baseline_h(&trace[2]));
    }

    fn r8_wide_model(prev_pb: u32, bit_pos: u64) -> Model {
        let mut m = Model::new();
        m.prev_pb = prev_pb;
        m.bit_pos = bit_pos;
        m
    }

    #[test]
    fn round8_r23_width_two_prefix_quarter_weight() {
        // Neutral K2 vote shrinks a non-neutral h at quarter weight.
        let mut neutral = r8_wide_model(0, 32);
        let pn = neutral.predict(1000, 7, 2, 2, 0, 0, 0);
        assert_eq!(pn.inputs[2], 0);
        let hn = r8_baseline_h(&pn);
        assert_ne!(hn, 2048);
        assert_eq!(pn.final_p, r8_w5_blend(hn, 2048, 4));
        assert_ne!(pn.final_p, hn);

        // Threshold neighbour: prev_pb 23 fires, prev_pb 24 does not.
        let mut p23m = r8_wide_model(23, 32);
        let p23 = p23m.predict(2048, 7, 2, 2, 0, 0, 0);
        let h23 = r8_baseline_h(&p23);
        assert_eq!(p23.final_p, r8_w5_blend(h23, squash(p23.inputs[2]), 4));
        assert_ne!(p23.final_p, h23);

        let mut p24m = r8_wide_model(24, 32);
        let p24 = p24m.predict(2048, 7, 2, 2, 0, 0, 0);
        r8_assert_same_non_final(&p23, &p24);
        assert_eq!(p24.final_p, r8_baseline_h(&p24));
        assert_ne!(p24.final_p, p23.final_p);

        let mut p22m = r8_wide_model(22, 32);
        let p22 = p22m.predict(2048, 7, 2, 2, 0, 0, 0);
        assert_eq!(
            p22.final_p,
            r8_w5_blend(r8_baseline_h(&p22), squash(p22.inputs[2]), 4)
        );

        // Extreme K2 votes +/-768.
        let idx2 = pn.idxs[1];
        let mut pos = r8_wide_model(0, 32);
        r8_saturate(&mut pos.counts[1], idx2, true);
        let pp = pos.predict(1000, 7, 2, 2, 0, 0, 0);
        assert_eq!(pp.inputs[2], 768);
        assert_eq!(squash(pp.inputs[2]), 3902);
        let hp = r8_baseline_h(&pp);
        assert_eq!(pp.final_p, r8_w5_blend(hp, 3902, 4));

        let mut neg = r8_wide_model(0, 32);
        r8_saturate(&mut neg.counts[1], idx2, false);
        let pneg = neg.predict(1000, 7, 2, 2, 0, 0, 0);
        assert_eq!(pneg.inputs[2], -768);
        assert_eq!(squash(pneg.inputs[2]), 194);
        let hneg = r8_baseline_h(&pneg);
        assert_eq!(pneg.final_p, r8_w5_blend(hneg, 194, 4));

        // 31/32 committed bit guard.
        let mut guard31 = r8_wide_model(0, 31);
        let p31 = guard31.predict(1000, 7, 2, 2, 0, 0, 0);
        r8_assert_same_non_final(&pn, &p31);
        assert_eq!(p31.final_p, r8_baseline_h(&p31));
        assert_ne!(p31.final_p, pn.final_p);

        // Off-syntax identity.
        let mut wide1 = r8_wide_model(0, 32);
        wide1.prev_kind = 3;
        let pw1 = wide1.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pw1.final_p, r8_baseline_h(&pw1));
        let mut cdf = r8_wide_model(0, 32);
        let pc = cdf.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pc.final_p, r8_baseline_h(&pc));
        let mut bool_m = r8_wide_model(0, 32);
        let pbool = bool_m.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(pbool.final_p, r8_baseline_h(&pbool));

        // Non-16 k precedence: nsym >= 3 with inputs[2] < 1 selects k=14.
        let mut probe = r8_wide_model(0, 32);
        let p3probe = probe.predict(2048, 7, 2, 3, 0, 0, 0);
        let idx2_3 = p3probe.idxs[1];
        let mut wk = r8_wide_model(0, 32);
        r8_saturate(&mut wk.counts[1], idx2_3, false);
        let pwk = wk.predict(2048, 7, 2, 3, 0, 0, 0);
        assert!(pwk.inputs[2] < 1);
        let hwk = r8_baseline_h(&pwk);
        assert_eq!(pwk.final_p, calibrate_prob(hwk, 14));
        assert_ne!(pwk.final_p, r8_w5_blend(hwk, squash(pwk.inputs[2]), 4));

        // Post-update state matches the h baseline for the same history.
        let upd = r8_check_update_matches_baseline(
            || r8_wide_model(0, 32),
            1000,
            7,
            2,
            2,
            0,
            0,
            0,
            1,
        );
        assert_eq!(
            upd.final_p,
            r8_w5_blend(r8_baseline_h(&upd), squash(upd.inputs[2]), 4)
        );

        // Encode/decode trace: bit_pos 31 skips R23; next wide bit has prev_pb 16.
        let entries = [
            (1u32, 2048i32, 7u32, 2u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 2, 2, 0, 0, 0),
        ];
        let (_bytes, decoded, trace) =
            run_configured_bits(|m| *m = r8_wide_model(0, 31), &entries);
        assert_eq!(decoded, vec![1, 0]);
        assert_eq!(trace[0].final_p, r8_baseline_h(&trace[0]));
        let h1 = r8_baseline_h(&trace[1]);
        assert_eq!(
            trace[1].final_p,
            r8_w5_blend(h1, squash(trace[1].inputs[2]), 4)
        );
        assert_ne!(trace[1].final_p, h1);
    }

    fn r8_first_wide_model(bool_run: u32, bit_pos: u64) -> Model {
        let mut m = Model::new();
        m.bool_run = bool_run;
        m.bit_pos = bit_pos;
        m
    }

    #[test]
    fn round8_r24_first_wide_after_bool_half_weight() {
        // K2 counter key for kind=2, nsym=3, node=0, fresh hist=0.
        let idx2 = (mix_hash(mix_hash(3, 0), 0) as usize)
            & r8_first_wide_model(0, 32).counts[1].mask();

        // Near-neutral positive vote: inputs[2] = 1 keeps k=16 and fires R24.
        let mut near = r8_first_wide_model(1, 32);
        r8_set_fresh_p12(&mut near.counts[1], idx2, 2050);
        let pn = near.predict(2048, 7, 2, 3, 0, 0, 0);
        assert_eq!(pn.inputs[2], 1);
        assert_eq!(squash(pn.inputs[2]), 2052);
        let hn = r8_baseline_h(&pn);
        assert_eq!(pn.final_p, r8_w5_blend(hn, 2052, 8));
        assert_ne!(pn.final_p, hn);
        assert_eq!(r8_w5_blend(2048, 2048, 8), 2048);

        // Threshold neighbour bool_run == 0 does not fire (still k=16).
        let mut below = r8_first_wide_model(0, 32);
        r8_set_fresh_p12(&mut below.counts[1], idx2, 2050);
        let pb = below.predict(2048, 7, 2, 3, 0, 0, 0);
        assert_eq!(pb.inputs[2], 1);
        r8_assert_same_non_final(&pn, &pb);
        assert_eq!(pb.final_p, r8_baseline_h(&pb));
        assert_ne!(pb.final_p, pn.final_p);

        // Positive extreme vote uses the blend; negative extreme/neutral hit k=14.
        let mut pos = r8_first_wide_model(1, 32);
        r8_saturate(&mut pos.counts[1], idx2, true);
        let pp = pos.predict(2048, 7, 2, 3, 0, 0, 0);
        assert_eq!(pp.inputs[2], 768);
        assert_eq!(squash(pp.inputs[2]), 3902);
        let hp = r8_baseline_h(&pp);
        assert_eq!(pp.final_p, r8_w5_blend(hp, 3902, 8));
        assert_ne!(pp.final_p, hp);

        let mut neg = r8_first_wide_model(1, 32);
        r8_saturate(&mut neg.counts[1], idx2, false);
        let pneg = neg.predict(2048, 7, 2, 3, 0, 0, 0);
        assert_eq!(pneg.inputs[2], -768);
        let hneg = r8_baseline_h(&pneg);
        assert_eq!(pneg.final_p, calibrate_prob(hneg, 14));
        assert_ne!(pneg.final_p, r8_w5_blend(hneg, squash(pneg.inputs[2]), 8));

        let mut neutral = r8_first_wide_model(1, 32);
        let pz = neutral.predict(2048, 7, 2, 3, 0, 0, 0);
        assert_eq!(pz.inputs[2], 0);
        let hz = r8_baseline_h(&pz);
        assert_eq!(pz.final_p, calibrate_prob(hz, 14));

        // Threshold neighbour nsym == 2 is not R24 (and prev_pb=24 disables R23).
        let mut nsym2 = r8_first_wide_model(1, 32);
        nsym2.prev_pb = 24;
        let p2 = nsym2.predict(2048, 7, 2, 2, 0, 0, 0);
        assert_eq!(p2.final_p, r8_baseline_h(&p2));

        // 31/32 committed bit guard.
        let mut guard31 = r8_first_wide_model(1, 31);
        r8_set_fresh_p12(&mut guard31.counts[1], idx2, 2050);
        let p31 = guard31.predict(2048, 7, 2, 3, 0, 0, 0);
        r8_assert_same_non_final(&pn, &p31);
        assert_eq!(p31.final_p, r8_baseline_h(&p31));
        assert_ne!(p31.final_p, pn.final_p);

        // Off-syntax identity.
        let mut wide1 = r8_first_wide_model(1, 32);
        wide1.prev_kind = 3;
        let pw1 = wide1.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pw1.final_p, r8_baseline_h(&pw1));
        let mut cdf = r8_first_wide_model(1, 32);
        let pc = cdf.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pc.final_p, r8_baseline_h(&pc));
        let mut bool_m = r8_first_wide_model(1, 32);
        let pbool = bool_m.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(pbool.final_p, r8_baseline_h(&pbool));

        // Post-update state matches the h baseline for the same history.
        let upd = r8_check_update_matches_baseline(
            || {
                let mut m = r8_first_wide_model(1, 32);
                r8_set_fresh_p12(&mut m.counts[1], idx2, 2050);
                m
            },
            2048,
            7,
            2,
            3,
            0,
            0,
            0,
            1,
        );
        assert_eq!(
            upd.final_p,
            r8_w5_blend(r8_baseline_h(&upd), squash(upd.inputs[2]), 8)
        );

        // Encode/decode trace: first wide bit fires R24; bool restores bool_run;
        // the next positive-prefix-empty wide bit takes k=14.
        let entries = [
            (1u32, 2048i32, 7u32, 2u32, 3u32, 0u32, 0u32, 0u32),
            (1, 2048, 7, 0, 2, 0, 0, 0),
            (0, 2048, 7, 2, 3, 0, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(
            |m| {
                let mut mm = r8_first_wide_model(1, 32);
                r8_set_fresh_p12(&mut mm.counts[1], idx2, 2050);
                *m = mm;
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 1, 0]);
        assert_eq!(trace[0].inputs[2], 1);
        assert_eq!(
            trace[0].final_p,
            r8_w5_blend(r8_baseline_h(&trace[0]), squash(trace[0].inputs[2]), 8)
        );
        assert_ne!(trace[0].final_p, r8_baseline_h(&trace[0]));
        assert!(trace[2].inputs[2] < 1);
        assert_eq!(
            trace[2].final_p,
            calibrate_prob(r8_baseline_h(&trace[2]), 14)
        );
    }

    fn r8_unary_model(bit_pos: u64) -> Model {
        let mut m = Model::new();
        m.bit_pos = bit_pos;
        m
    }

    #[test]
    fn round8_r25_unary_keep_learned_stop_probability() {
        assert_eq!(squash(768), 3902);
        assert_eq!(squash(-768), 194);

        // Neutral K4 vote: out=pr overrides hedge h.
        let mut neutral = r8_unary_model(32);
        let pn = neutral.predict(2048, 7, 3, 4, 0, 0, 0);
        assert_eq!(pn.inputs[4], 0);
        assert_eq!(pn.pr, 2550);
        let hn = r8_baseline_h(&pn);
        assert_ne!(pn.pr, hn);
        assert_eq!(pn.final_p, pn.pr);
        assert_ne!(pn.final_p, hn);

        // Threshold neighbours: inputs[4] == -128 fires, -129 does not.
        let idx4 = pn.idxs[3];
        let mut at_edge = r8_unary_model(32);
        r8_set_fresh_p12(&mut at_edge.counts[3], idx4, 1545);
        let pe = at_edge.predict(2048, 7, 3, 4, 0, 0, 0);
        assert_eq!(pe.inputs[4], -128);
        assert_eq!(pe.pr, pn.pr);
        assert_eq!(pe.final_p, pe.pr);
        assert_ne!(pe.final_p, r8_baseline_h(&pe));

        let mut below = r8_unary_model(32);
        r8_set_fresh_p12(&mut below.counts[3], idx4, 1544);
        let pb = below.predict(2048, 7, 3, 4, 0, 0, 0);
        assert_eq!(pb.inputs[4], -129);
        assert_eq!(pb.pr, pn.pr);
        assert_eq!(pb.final_p, r8_baseline_h(&pb));
        assert_ne!(pb.final_p, pb.pr);

        // Extreme positive vote still fires; negative extreme is off-syntax.
        let mut pos = r8_unary_model(32);
        r8_saturate(&mut pos.counts[3], idx4, true);
        let pp = pos.predict(2048, 7, 3, 4, 0, 0, 0);
        assert_eq!(pp.inputs[4], 768);
        assert_eq!(pp.final_p, pp.pr);
        assert_ne!(pp.final_p, r8_baseline_h(&pp));

        let mut neg = r8_unary_model(32);
        r8_saturate(&mut neg.counts[3], idx4, false);
        let pneg = neg.predict(2048, 7, 3, 4, 0, 0, 0);
        assert_eq!(pneg.inputs[4], -768);
        assert_eq!(pneg.final_p, r8_baseline_h(&pneg));
        assert_ne!(pneg.final_p, pneg.pr);

        // 31/32 committed bit guard.
        let mut guard31 = r8_unary_model(31);
        let p31 = guard31.predict(2048, 7, 3, 4, 0, 0, 0);
        r8_assert_same_non_final(&pn, &p31);
        assert_eq!(p31.final_p, r8_baseline_h(&p31));
        assert_ne!(p31.final_p, pn.final_p);

        // Off-syntax identity: wide literal, CDF and bool.
        let mut wide2 = r8_first_wide_model(1, 32);
        wide2.prev_pb = 24;
        let pw2 = wide2.predict(2048, 7, 2, 2, 0, 0, 0);
        assert_eq!(pw2.final_p, r8_baseline_h(&pw2));
        let mut cdf = r8_unary_model(32);
        let pc = cdf.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(pc.final_p, r8_baseline_h(&pc));
        let mut bool_m = r8_unary_model(32);
        let pbool = bool_m.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(pbool.final_p, r8_baseline_h(&pbool));

        // Non-16 k precedence still applies globally; unary itself has no k rule.
        let mut probe = r8_first_wide_model(0, 32);
        let pr0 = probe.predict(2048, 7, 2, 3, 0, 0, 0);
        let idx2 = pr0.idxs[1];
        let mut wk = r8_first_wide_model(0, 32);
        r8_saturate(&mut wk.counts[1], idx2, false);
        let pwk = wk.predict(2048, 7, 2, 3, 0, 0, 0);
        assert!(pwk.inputs[2] < 1);
        assert_eq!(
            pwk.final_p,
            calibrate_prob(r8_baseline_h(&pwk), 14)
        );

        // Post-update state matches the h baseline for the same history.
        let upd = r8_check_update_matches_baseline(
            || r8_unary_model(32),
            2048,
            7,
            3,
            4,
            0,
            0,
            0,
            0,
        );
        assert_eq!(upd.final_p, upd.pr);
        assert_ne!(upd.final_p, r8_baseline_h(&upd));

        // Encode/decode trace: bit_pos 31 skips R25; next unary bit fires it.
        let entries = [
            (0u32, 2048i32, 7u32, 3u32, 4u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 3, 4, 0, 0, 0),
        ];
        let (_bytes, decoded, trace) =
            run_configured_bits(|m| *m = r8_unary_model(31), &entries);
        assert_eq!(decoded, vec![0, 0]);
        assert_eq!(trace[0].final_p, r8_baseline_h(&trace[0]));
        assert!(trace[1].inputs[4] >= -128);
        assert_eq!(trace[1].final_p, trace[1].pr);
        assert_ne!(trace[1].final_p, r8_baseline_h(&trace[1]));
    }

    fn r9_base_dot(m: &Model, p: &Prediction, pbase12: i32) -> i64 {
        let kind = p.kind;
        let nsym = p.nsym;
        let node = p.node;
        let x0 = stretch(pbase12);
        let pb = p.pb;
        let active = kind == 4 && nsym == 4 && m.scan_active;
        let flagged = active && node == 0x0001_0004;
        let root = flagged && !m.scan_ext;
        let inner = active && !flagged && !m.scan_ext;
        let geo_r = if active { scan_r(m.scan_end, m.scan_i) } else { 0 };
        let (geo_x, geo_y, geo_m, geo_side) = if active {
            let (x8, y8) = XY[geo_r.saturating_sub(1) as usize];
            let x = u32::from(x8);
            let y = u32::from(y8);
            (x, y, x.min(y), u32::from(x > y))
        } else {
            (0, 0, 0, 0)
        };
        let geo_mass = if active { scan_mass(&m.plane, geo_x, geo_y) } else { 0 };
        let tc = m.tc;
        let z = u32::from(m.z);
        let mut dot = m.raw_dot(p.sel, kind as usize, kind, x0, &p.inputs);
        dot += wide_literal_prefix_seed(kind, nsym, p.inputs[2]);
        if kind == 4 {
            dot += (m.gain[pb as usize] as i64) * (x0 as i64);
            let delta = (dot >> 16) - x0 as i64;
            dot += (m.r as i64) * delta;
            dot += 8192_i64 * (p.inputs[CDF_SHAPE_INPUT] as i64);
        }
        if flagged {
            dot -= 16384_i64 * (p.inputs[SYM_INPUT] as i64);
            dot += 16384_i64 * 256;
        }
        if kind == 4 && nsym == 6 {
            dot += 32768_i64 * (p.inputs[R05_INPUT] as i64);
        }
        if kind == 4 && nsym != 4 {
            dot += 16384_i64 * (p.inputs[R07_INPUT] as i64);
        }
        if kind == 4 && nsym == 4 {
            dot += 49152_i64 * (p.inputs[R01_INPUT] as i64);
            dot += 16384_i64 * (p.inputs[R03_INPUT] as i64);
            dot -= 8192_i64 * (x0 as i64);
        }
        if kind == 2 && nsym > 1 {
            dot += 32768_i64 * (p.inputs[CDF_SHAPE_INPUT] as i64);
        }
        if kind == 0 {
            dot += 16384_i64 * (p.inputs[CDF_SHAPE_INPUT] as i64);
            dot -= 40960_i64 * (x0 as i64);
        }
        dot += active_root_transition_adjustment(flagged, &p.inputs);
        dot += wide_compact_seed(kind, nsym, p.inputs[R14_INPUT]);
        dot += unary_stop_seed(kind);
        dot += bool_compact_seed(kind, p.inputs[R11_INPUT]);
        dot += bool_stage_seed(kind, p.inputs[R13_INPUT]);
        dot += bool_short_suffix_seed(kind, p.inputs[6]);
        dot += six_way_posterior_cancel(kind, nsym, p.inputs[SYM_INPUT]);
        dot += non_four_call_seed(kind, nsym, p.inputs[CALL_SEQ_INPUT]);
        dot += wide_cdf_departure_gain(kind, nsym, dot, x0);
        dot += inactive_four_way_base_slope(kind, nsym, m.scan_active, x0);
        if active {
            let at_zero = m.at[geo_r as usize] == 0;
            dot += r21_adjustment(flagged, at_zero, m.scan_end, geo_x, m.z);
            dot += r23_shrink_adjustment(active, dot, p.inputs[0]);
            dot += r24_adjustment(flagged, at_zero, m.scan_end, geo_m);
            dot += r25_adjustment(flagged, at_zero, m.scan_end, geo_m, geo_mass);
        }
        if inner && node == 0x002 && (tc & 2) != 0 {
            dot += 256_i64 * 65536;
        }
        if inner && node == 0x204 {
            dot -= 256_i64 * 65536;
        }
        dot += r06_adjustment(root, tc, m.scan_end, pb);
        dot += r07_adjustment(root, tc, pb);
        dot += r08_adjustment(root, pb);
        dot += r09_adjustment(root, tc, geo_mass);
        dot += r10_adjustment(root, z);
        dot += r16_adjustment(kind, nsym, m.prev_pb);
        dot += r17_adjustment(kind, nsym, node, pb, m.prev_pb);
        dot += r18_adjustment(kind, pb, m.six);
        dot += r19_adjustment(kind, p.inputs[SUFFIX_INPUT]);
        dot += r20_adjustment(kind, nsym, p.inputs[NODE_MOTIF_INPUT]);
        if root {
            dot += 8192_i64 * i64::from(p.inputs[SCAN_EDGE_INPUT]);
        }
        if inner && geo_mass == 0 {
            dot -= 256_i64 * 65536;
        }
        if root && m.scan_end < 128 && geo_mass == 0 {
            dot -= 64_i64 * 65536;
        }
        if kind == 4 && nsym != 4 && m.bool_run >= 3 {
            dot -= 128_i64 * 65536;
        }
        dot
    }

    fn r9_expected_delta(m: &Model, p: &Prediction, shape: u32) -> i64 {
        if m.bit_pos < 64 {
            return 0;
        }
        let kind = p.kind;
        let nsym = p.nsym;
        let node = p.node;
        let active = kind == 4 && nsym == 4 && m.scan_active;
        let flagged = active && node == 0x0001_0004;
        let root = flagged && !m.scan_ext;
        let inner = active && !flagged && !m.scan_ext;
        let geo_r = if active { scan_r(m.scan_end, m.scan_i) } else { 0 };
        let (geo_x, geo_y, geo_m) = if active {
            let (x8, y8) = XY[geo_r.saturating_sub(1) as usize];
            let x = u32::from(x8);
            let y = u32::from(y8);
            (x, y, x.min(y))
        } else {
            (0, 0, 0)
        };
        let u = scan_plane_at(&m.plane, geo_x + 1, geo_y);
        let v = scan_plane_at(&m.plane, geo_x, geo_y + 1);
        let mut delta = 0i64;
        if root && u + v == 1 && p.inputs[38] < 0 {
            delta -= 64_i64 << 16;
        }
        if inner && node == 2 && (shape >> 8) & 15 == 0 && p.inputs[19] < 0 {
            delta += 128_i64 << 16;
        }
        if inner && node == 4 && geo_m > 0 && p.inputs[10] > 0 {
            delta -= 128_i64 << 16;
        }
        if inner && node == 0x104 && geo_m > 0 && p.inputs[26] < 0 {
            delta -= 128_i64 << 16;
        }
        if inner && node == 0x204 && geo_m > 0 && p.inputs[36] < 0 {
            delta -= 160_i64 << 16;
        }
        delta
    }

    fn r9_assert_term(m: &Model, p: &Prediction, pbase12: i32, shape: u32, want_delta: i64) {
        let got_delta = r9_expected_delta(m, p, shape);
        assert_eq!(got_delta, want_delta, "expected delta mismatch");
        let base_dot = r9_base_dot(m, p, pbase12);
        let base_pr = squash((base_dot >> 16) as i32).clamp(1, 4095);
        let want_pr = squash(((base_dot + got_delta) >> 16) as i32).clamp(1, 4095);
        assert_eq!(p.pr, want_pr, "pr must equal baseline dot plus term sum");
        if got_delta != 0 {
            assert_ne!(p.pr, base_pr, "term must change pr");
        } else {
            assert_eq!(p.pr, base_pr, "gate-false must leave pr unchanged");
        }
    }

    fn r9_assert_initial_weights(m: &Model) {
        assert_eq!(m.weights.len(), N_SETS * N_INPUTS);
        for s in 0..N_SETS {
            for i in 0..N_INPUTS {
                let want = match i {
                    0 => 1 << 16,
                    3 => 8192,
                    _ => 0,
                };
                assert_eq!(m.weights[s * N_INPUTS + i], want, "row {s} input {i}");
            }
        }
        assert_eq!(m.shared, [[0; N_INPUTS]; 5]);
        assert_eq!(m.bias, [0; N_SETS]);
        assert_eq!(m.visits, [0u8; N_SETS]);
        assert_eq!(m.shares, [57344; 5]);
        assert_eq!(m.wide_share, [57344; 25]);
        assert_eq!(m.gain, [0; 32]);
        assert_eq!(m.r, 0);
    }

    fn r9_snapshot(m: &Model) -> (Vec<i32>, [[i32; N_INPUTS]; 5], [i32; N_SETS], [u8; N_SETS]) {
        (m.weights.clone(), m.shared, m.bias, m.visits)
    }

    fn r9_assert_no_weight_mutation(
        m: &Model,
        snap: &(Vec<i32>, [[i32; N_INPUTS]; 5], [i32; N_SETS], [u8; N_SETS]),
    ) {
        assert_eq!(&m.weights, &snap.0);
        assert_eq!(&m.shared, &snap.1);
        assert_eq!(&m.bias, &snap.2);
        assert_eq!(&m.visits, &snap.3);
        assert_eq!(m.shares, [57344; 5]);
        assert_eq!(m.wide_share, [57344; 25]);
        assert_eq!(m.gain, [0; 32]);
        assert_eq!(m.r, 0);
    }

    fn r9_active_scan(bit_pos: u64, scan_end: u32, scan_i: u32) -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = scan_end;
        m.scan_i = scan_i;
        m.bit_pos = bit_pos;
        m
    }

    fn r9_root_model(bit_pos: u64, u: u8, v: u8, diag: u8) -> Model {
        let mut m = r9_active_scan(bit_pos, 5, 0); // r=5 -> (x,y)=(1,1)
        m.plane[32 * 2 + 1] = u;
        m.plane[32 * 1 + 2] = v;
        m.plane[32 * 2 + 2] = diag;
        m
    }

    fn r9_node_tc_idx(m: &Model, node: u32) -> usize {
        let geo_r = scan_r(m.scan_end, m.scan_i);
        let key = mix_hash(mix_hash(4, node), 8 * geo_r + m.tc);
        (key as usize) & m.node_tc.mask()
    }

    fn r9_seed_node_tc_neg(m: &mut Model, node: u32) {
        let idx = r9_node_tc_idx(m, node);
        m.node_tc.update_premasked(idx, 0);
    }

    fn r9_r06_idx(m: &Model) -> usize {
        let key = mix_hash(
            (u32::from(m.gap) << 2) | u32::from(m.level),
            u32::from(m.z),
        );
        (key as usize) & m.counts[R06_COUNTER].mask()
    }

    fn r9_seed_r06_neg(m: &mut Model) {
        let idx = r9_r06_idx(m);
        m.counts[R06_COUNTER].update_premasked(idx, 0);
    }

    fn r9_pos_extent_idx(m: &Model) -> usize {
        let r = scan_r(m.scan_end, m.scan_i);
        let key = mix_hash(r, m.scan_end >> 8);
        (key as usize) & m.counts[POS_EXTENT_COUNTER].mask()
    }

    fn r9_seed_pos_extent_neg(m: &mut Model) {
        let idx = r9_pos_extent_idx(m);
        m.counts[POS_EXTENT_COUNTER].update_premasked(idx, 0);
    }

    fn r9_scan_mass_idx(m: &Model) -> usize {
        let geo_r = scan_r(m.scan_end, m.scan_i);
        let (x8, y8) = XY[geo_r.saturating_sub(1) as usize];
        let mass = scan_mass(&m.plane, u32::from(x8), u32::from(y8));
        let key = mix_hash(mass, 0);
        (key as usize) & m.newcts[1].mask()
    }

    fn r9_seed_scan_mass_neg(m: &mut Model) {
        let idx = r9_scan_mass_idx(m);
        m.newcts[1].update_premasked(idx, 0);
    }

    #[test]
    fn round9_r01_root_nearest_axes_isolation() {
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_SETS, 573);
        r9_assert_initial_weights(&Model::new());

        // bit_pos 64 gate hit: u+v==1 and negative node TC subtract 64.
        let mut fire = r9_root_model(64, 1, 0, 0);
        r9_seed_node_tc_neg(&mut fire, 0x10004);
        let snap = r9_snapshot(&fire);
        let p_fire = fire.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_no_weight_mutation(&fire, &snap);
        assert!(p_fire.inputs[38] < 0);
        assert_eq!(r9_expected_delta(&fire, &p_fire, 0), -(64_i64 << 16));
        r9_assert_term(&fire, &p_fire, 2048, 0, -(64_i64 << 16));

        // bit_pos 63 gate off; same state must have zero term.
        let mut g63 = r9_root_model(63, 1, 0, 0);
        r9_seed_node_tc_neg(&mut g63, 0x10004);
        let snap63 = r9_snapshot(&g63);
        let p63 = g63.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_no_weight_mutation(&g63, &snap63);
        assert!(p63.inputs[38] < 0);
        r9_assert_term(&g63, &p63, 2048, 0, 0);
        assert_ne!(p63.pr, p_fire.pr);

        // u+v==2 gate off, same nonzero mass and diag level as fire.
        let mut uv2 = r9_root_model(64, 1, 1, 0);
        r9_seed_node_tc_neg(&mut uv2, 0x10004);
        let p_uv2 = uv2.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p_uv2.inputs[38], p_fire.inputs[38]);
        r9_assert_term(&uv2, &p_uv2, 2048, 0, 0);

        // Negative node-TC condition boundary: fresh input 38 == 0 is off.
        let mut pos = r9_root_model(64, 1, 0, 0);
        let p_pos = pos.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p_pos.inputs[38], 0);
        r9_assert_term(&pos, &p_pos, 2048, 0, 0);

        // Not root: inner node 004 and extension stay off.
        let mut inner = r9_root_model(64, 1, 0, 0);
        r9_seed_node_tc_neg(&mut inner, 0x004);
        let p_inner = inner.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert!(p_inner.inputs[38] < 0);
        r9_assert_term(&inner, &p_inner, 2048, 0, 0);
        let mut ext = r9_root_model(64, 1, 0, 0);
        r9_seed_node_tc_neg(&mut ext, 0x10004);
        ext.scan_ext = true;
        let p_ext = ext.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_term(&ext, &p_ext, 2048, 0, 0);

        // Encoder/decoder trace and roundtrip with the gate hit, then edge.
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0u32),
            (0u32, 2048i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0u32),
        ];
        let run = |bit_pos: u64, uv: (u8, u8)| {
            run_configured_bits(
                move |m| {
                    *m = r9_root_model(bit_pos, uv.0, uv.1, 0);
                    r9_seed_node_tc_neg(m, 0x10004);
                },
                &entries,
            )
        };
        let (_b_fire, dec_fire, trace_fire) = run(64, (1, 0));
        assert_eq!(dec_fire, vec![1, 0]);
        assert_eq!(trace_fire[0], p_fire);
        let (_b_edge, dec_edge, trace_edge) = run(63, (1, 0));
        assert_eq!(dec_edge, vec![1, 0]);
        assert_eq!(trace_edge[0], p63);
        assert_ne!(trace_fire[0].pr, trace_edge[0].pr);
    }

    #[test]
    fn round9_r02_inner_node2_zero_shape_negative_gap_level() {
        // Gate hit at bit_pos 64, shape nibble 0, negative input 19.
        let mut fire = r9_active_scan(64, 5, 0);
        r9_seed_r06_neg(&mut fire);
        let snap = r9_snapshot(&fire);
        let p_fire = fire.predict(2048, 7, 4, 4, 0x002, 0, 0);
        r9_assert_no_weight_mutation(&fire, &snap);
        assert!(p_fire.inputs[19] < 0);
        assert_eq!((0u32 >> 8) & 15, 0);
        assert_eq!(r9_expected_delta(&fire, &p_fire, 0), 128_i64 << 16);
        r9_assert_term(&fire, &p_fire, 2048, 0, 128_i64 << 16);

        // bit_pos 63 gate off.
        let mut g63 = r9_active_scan(63, 5, 0);
        r9_seed_r06_neg(&mut g63);
        let p63 = g63.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert!(p63.inputs[19] < 0);
        r9_assert_term(&g63, &p63, 2048, 0, 0);
        assert_ne!(p63.pr, p_fire.pr);

        // Shape nibble != 0 gate off (nibble 1 and 15 boundaries).
        for bad_shape in [1u32 << 8, 15u32 << 8] {
            let mut shape_off = r9_active_scan(64, 5, 0);
            r9_seed_r06_neg(&mut shape_off);
            let p = shape_off.predict(2048, 7, 4, 4, 0x002, 0, bad_shape);
            assert!(p.inputs[19] < 0);
            r9_assert_term(&shape_off, &p, 2048, bad_shape, 0);
        }

        // Nonnegative input 19 gate off.
        let mut nonneg = r9_active_scan(64, 5, 0);
        let p_nonneg = nonneg.predict(2048, 7, 4, 4, 0x002, 0, 0);
        assert_eq!(p_nonneg.inputs[19], 0);
        r9_assert_term(&nonneg, &p_nonneg, 2048, 0, 0);

        // Node != 2 gate off.
        let mut node_off = r9_active_scan(64, 5, 0);
        r9_seed_r06_neg(&mut node_off);
        let p_node = node_off.predict(2048, 7, 4, 4, 0x008, 0, 0);
        r9_assert_term(&node_off, &p_node, 2048, 0, 0);

        // Not inner: root and extension gate off (R01 also off with u+v==0).
        let mut root_off = r9_active_scan(64, 5, 0);
        r9_seed_r06_neg(&mut root_off);
        let p_root = root_off.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_term(&root_off, &p_root, 2048, 0, 0);
        let mut ext = r9_active_scan(64, 5, 0);
        r9_seed_r06_neg(&mut ext);
        ext.scan_ext = true;
        let p_ext = ext.predict(2048, 7, 4, 4, 0x002, 0, 0);
        r9_assert_term(&ext, &p_ext, 2048, 0, 0);

        // Encoder/decoder trace and roundtrip at gate hit and 63 edge.
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x002u32, 0u32, 0u32),
            (0u32, 2048i32, 7u32, 4u32, 4u32, 0x002u32, 0u32, 0u32),
        ];
        let run = |bit_pos: u64| {
            run_configured_bits(
                move |m| {
                    *m = r9_active_scan(bit_pos, 5, 0);
                    r9_seed_r06_neg(m);
                },
                &entries,
            )
        };
        let (_b_fire, dec_fire, trace_fire) = run(64);
        assert_eq!(dec_fire, vec![1, 0]);
        assert_eq!(trace_fire[0], p_fire);
        let (_b_edge, dec_edge, trace_edge) = run(63);
        assert_eq!(dec_edge, vec![1, 0]);
        assert_eq!(trace_edge[0], p63);
        assert_ne!(trace_fire[0].pr, trace_edge[0].pr);
    }

    #[test]
    fn round9_r03_inner_node4_interior_positive_sym_residual() {
        // Gate hit: inner node 004, geo_m > 0, positive input 10.
        let mut fire = r9_active_scan(64, 5, 0); // r=5 -> (1,1), geo_m=1
        fire.sym_active_counts[2] = 1;
        let snap = r9_snapshot(&fire);
        let p_fire = fire.predict(2048, 7, 4, 4, 0x004, 0, 0);
        r9_assert_no_weight_mutation(&fire, &snap);
        assert!(p_fire.inputs[10] > 0);
        assert_eq!(r9_expected_delta(&fire, &p_fire, 0), -(128_i64 << 16));
        r9_assert_term(&fire, &p_fire, 2048, 0, -(128_i64 << 16));

        // bit_pos 63 gate off.
        let mut g63 = r9_active_scan(63, 5, 0);
        g63.sym_active_counts[2] = 1;
        let p63 = g63.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert!(p63.inputs[10] > 0);
        r9_assert_term(&g63, &p63, 2048, 0, 0);
        assert_ne!(p63.pr, p_fire.pr);

        // Zero and negative input 10 gate off (threshold boundary > 0).
        let mut zero = r9_active_scan(64, 5, 0);
        let p_zero = zero.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert_eq!(p_zero.inputs[10], 0);
        r9_assert_term(&zero, &p_zero, 2048, 0, 0);
        let mut neg = r9_active_scan(64, 5, 0);
        neg.sym_active_counts[0] = 1;
        let p_neg = neg.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert!(p_neg.inputs[10] < 0);
        r9_assert_term(&neg, &p_neg, 2048, 0, 0);

        // geo_m == 0 gate off (r=1 -> (0,0)).
        let mut geo0 = r9_active_scan(64, 1, 0);
        geo0.sym_active_counts[2] = 1;
        let p_geo0 = geo0.predict(2048, 7, 4, 4, 0x004, 0, 0);
        assert!(p_geo0.inputs[10] > 0);
        r9_assert_term(&geo0, &p_geo0, 2048, 0, 0);

        // Node != 4 gate off.
        let mut node_off = r9_active_scan(64, 5, 0);
        node_off.sym_active_counts[2] = 1;
        let p_node = node_off.predict(2048, 7, 4, 4, 0x008, 0, 0);
        r9_assert_term(&node_off, &p_node, 2048, 0, 0);

        // Not inner: root and extension gate off (R01 off with u+v==0).
        let mut root_off = r9_active_scan(64, 5, 0);
        root_off.sym_active_counts[2] = 1;
        let p_root = root_off.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_term(&root_off, &p_root, 2048, 0, 0);
        let mut ext = r9_active_scan(64, 5, 0);
        ext.sym_active_counts[2] = 1;
        ext.scan_ext = true;
        let p_ext = ext.predict(2048, 7, 4, 4, 0x004, 0, 0);
        r9_assert_term(&ext, &p_ext, 2048, 0, 0);

        // Encoder/decoder trace and roundtrip at gate hit and 63 edge.
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x004u32, 0u32, 0u32),
            (0u32, 2048i32, 7u32, 4u32, 4u32, 0x004u32, 0u32, 0u32),
        ];
        let run = |bit_pos: u64| {
            run_configured_bits(
                move |m| {
                    *m = r9_active_scan(bit_pos, 5, 0);
                    m.sym_active_counts[2] = 1;
                },
                &entries,
            )
        };
        let (_b_fire, dec_fire, trace_fire) = run(64);
        assert_eq!(dec_fire, vec![1, 0]);
        assert_eq!(trace_fire[0], p_fire);
        let (_b_edge, dec_edge, trace_edge) = run(63);
        assert_eq!(dec_edge, vec![1, 0]);
        assert_eq!(trace_edge[0], p63);
        assert_ne!(trace_fire[0].pr, trace_edge[0].pr);
    }

    #[test]
    fn round9_r04_inner_node104_interior_negative_pos_extent() {
        // Gate hit: inner node 104, geo_m > 0, negative input 26.
        let mut fire = r9_active_scan(64, 5, 0); // r=5 -> (1,1), geo_m=1
        r9_seed_pos_extent_neg(&mut fire);
        let snap = r9_snapshot(&fire);
        let p_fire = fire.predict(2048, 7, 4, 4, 0x104, 0, 0);
        r9_assert_no_weight_mutation(&fire, &snap);
        assert!(p_fire.inputs[26] < 0);
        assert_eq!(r9_expected_delta(&fire, &p_fire, 0), -(128_i64 << 16));
        r9_assert_term(&fire, &p_fire, 2048, 0, -(128_i64 << 16));

        // bit_pos 63 gate off.
        let mut g63 = r9_active_scan(63, 5, 0);
        r9_seed_pos_extent_neg(&mut g63);
        let p63 = g63.predict(2048, 7, 4, 4, 0x104, 0, 0);
        assert!(p63.inputs[26] < 0);
        r9_assert_term(&g63, &p63, 2048, 0, 0);
        assert_ne!(p63.pr, p_fire.pr);

        // Nonnegative input 26 gate off (threshold boundary < 0).
        let mut nonneg = r9_active_scan(64, 5, 0);
        let p_nonneg = nonneg.predict(2048, 7, 4, 4, 0x104, 0, 0);
        assert_eq!(p_nonneg.inputs[26], 0);
        r9_assert_term(&nonneg, &p_nonneg, 2048, 0, 0);

        // geo_m == 0 gate off (r=1 -> (0,0)).
        let mut geo0 = r9_active_scan(64, 1, 0);
        r9_seed_pos_extent_neg(&mut geo0);
        let p_geo0 = geo0.predict(2048, 7, 4, 4, 0x104, 0, 0);
        assert!(p_geo0.inputs[26] < 0);
        r9_assert_term(&geo0, &p_geo0, 2048, 0, 0);

        // Node != 0x104 gate off.
        let mut node_off = r9_active_scan(64, 5, 0);
        r9_seed_pos_extent_neg(&mut node_off);
        let p_node = node_off.predict(2048, 7, 4, 4, 0x008, 0, 0);
        r9_assert_term(&node_off, &p_node, 2048, 0, 0);

        // Not inner: root and extension gate off (R01 off with u+v==0).
        let mut root_off = r9_active_scan(64, 5, 0);
        r9_seed_pos_extent_neg(&mut root_off);
        let p_root = root_off.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_term(&root_off, &p_root, 2048, 0, 0);
        let mut ext = r9_active_scan(64, 5, 0);
        r9_seed_pos_extent_neg(&mut ext);
        ext.scan_ext = true;
        let p_ext = ext.predict(2048, 7, 4, 4, 0x104, 0, 0);
        r9_assert_term(&ext, &p_ext, 2048, 0, 0);

        // Encoder/decoder trace and roundtrip at gate hit and 63 edge.
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x104u32, 0u32, 0u32),
            (0u32, 2048i32, 7u32, 4u32, 4u32, 0x104u32, 0u32, 0u32),
        ];
        let run = |bit_pos: u64| {
            run_configured_bits(
                move |m| {
                    *m = r9_active_scan(bit_pos, 5, 0);
                    r9_seed_pos_extent_neg(m);
                },
                &entries,
            )
        };
        let (_b_fire, dec_fire, trace_fire) = run(64);
        assert_eq!(dec_fire, vec![1, 0]);
        assert_eq!(trace_fire[0], p_fire);
        let (_b_edge, dec_edge, trace_edge) = run(63);
        assert_eq!(dec_edge, vec![1, 0]);
        assert_eq!(trace_edge[0], p63);
        assert_ne!(trace_fire[0].pr, trace_edge[0].pr);
    }

    #[test]
    fn round9_r05_inner_node204_interior_negative_scan_mass() {
        // Gate hit: inner node 204, geo_m > 0, negative input 36.
        let mut fire = r9_active_scan(64, 5, 0); // r=5 -> (1,1), geo_m=1
        r9_seed_scan_mass_neg(&mut fire);
        let snap = r9_snapshot(&fire);
        let p_fire = fire.predict(2048, 7, 4, 4, 0x204, 0, 0);
        r9_assert_no_weight_mutation(&fire, &snap);
        assert!(p_fire.inputs[36] < 0);
        assert_eq!(r9_expected_delta(&fire, &p_fire, 0), -(160_i64 << 16));
        r9_assert_term(&fire, &p_fire, 2048, 0, -(160_i64 << 16));

        // bit_pos 63 gate off.
        let mut g63 = r9_active_scan(63, 5, 0);
        r9_seed_scan_mass_neg(&mut g63);
        let p63 = g63.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert!(p63.inputs[36] < 0);
        r9_assert_term(&g63, &p63, 2048, 0, 0);
        assert_ne!(p63.pr, p_fire.pr);

        // Nonnegative input 36 gate off (threshold boundary < 0).
        let mut nonneg = r9_active_scan(64, 5, 0);
        let p_nonneg = nonneg.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert_eq!(p_nonneg.inputs[36], 0);
        r9_assert_term(&nonneg, &p_nonneg, 2048, 0, 0);

        // geo_m == 0 gate off (r=1 -> (0,0)).
        let mut geo0 = r9_active_scan(64, 1, 0);
        r9_seed_scan_mass_neg(&mut geo0);
        let p_geo0 = geo0.predict(2048, 7, 4, 4, 0x204, 0, 0);
        assert!(p_geo0.inputs[36] < 0);
        r9_assert_term(&geo0, &p_geo0, 2048, 0, 0);

        // Node != 0x204 gate off.
        let mut node_off = r9_active_scan(64, 5, 0);
        r9_seed_scan_mass_neg(&mut node_off);
        let p_node = node_off.predict(2048, 7, 4, 4, 0x008, 0, 0);
        r9_assert_term(&node_off, &p_node, 2048, 0, 0);

        // Not inner: root and extension gate off (R01 off with u+v==0).
        let mut root_off = r9_active_scan(64, 5, 0);
        r9_seed_scan_mass_neg(&mut root_off);
        let p_root = root_off.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        r9_assert_term(&root_off, &p_root, 2048, 0, 0);
        let mut ext = r9_active_scan(64, 5, 0);
        r9_seed_scan_mass_neg(&mut ext);
        ext.scan_ext = true;
        let p_ext = ext.predict(2048, 7, 4, 4, 0x204, 0, 0);
        r9_assert_term(&ext, &p_ext, 2048, 0, 0);

        // Encoder/decoder trace and roundtrip at gate hit and 63 edge.
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x204u32, 0u32, 0u32),
            (0u32, 2048i32, 7u32, 4u32, 4u32, 0x204u32, 0u32, 0u32),
        ];
        let run = |bit_pos: u64| {
            run_configured_bits(
                move |m| {
                    *m = r9_active_scan(bit_pos, 5, 0);
                    r9_seed_scan_mass_neg(m);
                },
                &entries,
            )
        };
        let (_b_fire, dec_fire, trace_fire) = run(64);
        assert_eq!(dec_fire, vec![1, 0]);
        assert_eq!(trace_fire[0], p_fire);
        let (_b_edge, dec_edge, trace_edge) = run(63);
        assert_eq!(dec_edge, vec![1, 0]);
        assert_eq!(trace_edge[0], p63);
        assert_ne!(trace_fire[0].pr, trace_edge[0].pr);
    }

    fn r9_assert_initial_model_contract() {
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);
        assert_eq!(N_COUNTERS + NEW_COUNTERS + 1, 36);
        let m = Model::new();
        assert_eq!(m.weights.len(), N_SETS * N_INPUTS);
        for s in 0..N_SETS {
            for i in 0..N_INPUTS {
                let want = if i == 0 {
                    1 << 16
                } else if i == 3 {
                    8192
                } else {
                    0
                };
                assert_eq!(m.weights[s * N_INPUTS + i], want, "weight s={s} i={i}");
            }
        }
        assert_eq!(m.shared, [[0; N_INPUTS]; 5]);
        assert_eq!(m.bias, [0; N_SETS]);
        assert_eq!(m.visits, [0; N_SETS]);
        assert_eq!(m.shares, [57344; 5]);
        assert_eq!(m.wide_share, [57344; 25]);
        assert_eq!(m.gain, [0; 32]);
        assert_eq!(m.r, 0);
        assert_eq!(m.last_sym, [16; 17]);
        assert_eq!(m.kind_hist, [0; 5]);
        assert_eq!(m.prev_kind, 5);
        assert_eq!(m.bit_pos, 0);
        let bits = [
            18u32, 18, 18, 18, 18, 18, 18, 14, 16, 16, 16, 16, 16, 16, 16, 16,
            16, 16, 16, 16, 16, 16, 14, 14, 15, 14, 15, 14, 14, 14, 14, 14,
        ];
        for i in 0..N_COUNTERS {
            assert_eq!(m.counts[i].mask(), (1usize << bits[i]) - 1, "counts mask {i}");
        }
        assert_eq!(m.newcts[0].mask(), (1usize << 10) - 1);
        assert_eq!(m.newcts[1].mask(), (1usize << 8) - 1);
        assert_eq!(m.newcts[2].mask(), (1usize << 14) - 1);
        assert_eq!(m.node_tc.mask(), (1usize << 14) - 1);
    }

    fn r9_pred_at<F: Fn(&mut Model)>(
        cfg: &F,
        bit_pos: u64,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) -> Prediction {
        let mut m = Model::new();
        cfg(&mut m);
        m.bit_pos = bit_pos;
        m.predict(pbase, site, kind, nsym, node, tag, shape)
    }

    fn r9_predict_untrained<F: Fn(&mut Model)>(
        cfg: &F,
        bit_pos: u64,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) -> Prediction {
        let mut m = Model::new();
        cfg(&mut m);
        m.bit_pos = bit_pos;
        let w = m.weights.clone();
        let shared = m.shared;
        let bias = m.bias;
        let visits = m.visits;
        let shares = m.shares;
        let wide_share = m.wide_share;
        let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(m.weights, w, "predict changed weights");
        assert_eq!(m.shared, shared, "predict changed shared weights");
        assert_eq!(m.bias, bias, "predict changed bias");
        assert_eq!(m.visits, visits, "predict changed visits");
        assert_eq!(m.shares, shares, "predict changed shares");
        assert_eq!(m.wide_share, wide_share, "predict changed wide_share");
        p
    }

    fn r9_assert_guard_off<F: Fn(&mut Model)>(
        cfg: &F,
        pbase: i32,
        site: u32,
        kind: u32,
        nsym: u32,
        node: u32,
        tag: u32,
        shape: u32,
    ) -> Prediction {
        let p63 = r9_pred_at(cfg, 63, pbase, site, kind, nsym, node, tag, shape);
        let p64 = r9_pred_at(cfg, 64, pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(p63, p64, "bit_pos 63/64 changed an inactive gate");
        p64
    }



    fn r9_w2_node_tc_idx(
        m: &Model,
        nsym: u32,
        node: u32,
        scan_end: u32,
        scan_i: u32,
        tc: u32,
    ) -> usize {
        let r = scan_r(scan_end, scan_i);
        let sk = mix_hash(nsym, node);
        let key = mix_hash(sk, 8 * r + tc);
        (key as usize) & m.node_tc.mask()
    }

    #[test]
    fn round9_r06_inner_104_empty_mass_positive_node_tc() {
        r9_assert_initial_model_contract();
        let base_cfg = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 20;
            m.scan_i = 0;
            m.tc = 0;
        };
        let hit_cfg = |m: &mut Model| {
            base_cfg(m);
            let i = r9_w2_node_tc_idx(m, 4, 0x104, 20, 0, 0);
            r8_set_fresh_p12(&mut m.node_tc, i, 2100);
        };
        let args = (2048, 7, 4, 4, 0x104, 0, 0);

        // Bit guard: predicate true at bit_pos 64, off at 63.
        let p63_hit = r9_pred_at(&hit_cfg, 63, args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        let p64_hit = r9_predict_untrained(
            &hit_cfg, 64, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(p64_hit.inputs[38] > 0);
        assert_ne!(p63_hit.pr, p64_hit.pr);
        assert_ne!(p63_hit.final_p, p64_hit.final_p);

        // Gate false: neutral/negative node-TC, wrong node, nonzero mass,
        // flagged root, and extension (inner false).
        let off_fresh = r9_assert_guard_off(
            &base_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_eq!(off_fresh.inputs[38], 0);
        let neg_cfg = |m: &mut Model| {
            base_cfg(m);
            let i = r9_w2_node_tc_idx(m, 4, 0x104, 20, 0, 0);
            r8_set_fresh_p12(&mut m.node_tc, i, 1990);
        };
        let neg = r9_assert_guard_off(
            &neg_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(neg.inputs[38] < 0);
        let other_node_cfg = |m: &mut Model| {
            base_cfg(m);
            let i = r9_w2_node_tc_idx(m, 4, 0x004, 20, 0, 0);
            r8_set_fresh_p12(&mut m.node_tc, i, 2100);
        };
        let other = r9_assert_guard_off(
            &other_node_cfg,
            2048, 7, 4, 4, 0x004, 0, 0,
        );
        assert!(other.inputs[38] > 0);
        let mass_cfg = |m: &mut Model| {
            hit_cfg(m);
            let (x8, y8) = XY[19];
            let (x, y) = (usize::from(x8), usize::from(y8));
            m.plane[32 * (x + 1) + y] = 1;
        };
        let mass = r9_assert_guard_off(
            &mass_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        let mut mass_probe = Model::new();
        mass_cfg(&mut mass_probe);
        let (mx, my) = XY[19];
        assert!(scan_mass(&mass_probe.plane, u32::from(mx), u32::from(my)) > 0);
        assert_eq!(mass.inputs[38], p64_hit.inputs[38]);
        let root_cfg = |m: &mut Model| {
            base_cfg(m);
            let i = r9_w2_node_tc_idx(m, 4, 0x10004, 20, 0, 0);
            r8_set_fresh_p12(&mut m.node_tc, i, 2100);
        };
        let root = r9_assert_guard_off(
            &root_cfg,
            2048, 7, 4, 4, 0x10004, 0, 0,
        );
        assert!(root.inputs[38] > 0);
        let ext_cfg = |m: &mut Model| {
            base_cfg(m);
            m.scan_ext = true;
            let i = r9_w2_node_tc_idx(m, 4, 0x104, 20, 0, 0);
            r8_set_fresh_p12(&mut m.node_tc, i, 2100);
        };
        let ext = r9_assert_guard_off(
            &ext_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(ext.inputs[38] > 0);

        // Exact +320 stretch-unit shift off the known -256 inner empty-mass base.
        assert_eq!(off_fresh.pr, squash(-256));
        assert_eq!(p63_hit.pr, off_fresh.pr);
        assert_eq!(p64_hit.pr, squash(-256 + 320));
        assert_eq!(p64_hit.pr, squash(64));
        let share = p64_hit.share;
        let h = hedge_prob(share, p64_hit.pr, p64_hit.base_p);
        assert_eq!(p64_hit.final_p, calibrate_prob(h, 12));
        let h_off = hedge_prob(share, off_fresh.pr, off_fresh.base_p);
        assert_eq!(off_fresh.final_p, calibrate_prob(h_off, 12));
        assert_ne!(p64_hit.pr, squash(-256 + 319));
        assert_ne!(p64_hit.pr, squash(-256 + 321));

        // Encoder/decoder trace and roundtrip around the 63/64 boundary.
        let entries = [
            (1u32, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
            (0, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
        ];
        let (_, decoded64, trace64) = run_configured_bits(
            |m| {
                hit_cfg(m);
                m.bit_pos = 64;
            },
            &entries,
        );
        assert_eq!(decoded64, vec![1, 0]);
        assert_eq!(trace64[0], p64_hit);
        let (_, decoded63, trace63) = run_configured_bits(
            |m| {
                hit_cfg(m);
                m.bit_pos = 63;
            },
            &entries,
        );
        assert_eq!(decoded63, vec![1, 0]);
        assert_eq!(trace63[0], p63_hit);
        assert_ne!(trace63[1].pr, trace63[0].pr);
    }

    fn r9_event_idx(m: &Model, nsym: u32, node: u32, ev: u32) -> usize {
        let s_key = mix_hash(nsym, node);
        let key = mix_hash(s_key, ev);
        (key as usize) & m.counts[R07_COUNTER].mask()
    }

    #[test]
    fn round9_r08_inactive_four_way_bool_110_negative_event() {
        r9_assert_initial_model_contract();
        let base_cfg = |m: &mut Model| {
            m.scan_active = false;
            m.scan_ext = false;
            m.scan_end = 0;
            m.scan_i = 0;
            m.tc = 0;
            m.z = 0;
        };
        let seed_neg = |m: &mut Model, nsym: u32, node: u32| {
            let i = r9_event_idx(m, nsym, node, m.ev);
            r8_set_fresh_p12(&mut m.counts[R07_COUNTER], i, 1990);
        };
        let seed_pos = |m: &mut Model, nsym: u32, node: u32| {
            let i = r9_event_idx(m, nsym, node, m.ev);
            r8_set_fresh_p12(&mut m.counts[R07_COUNTER], i, 2100);
        };
        let hit_cfg = |m: &mut Model| {
            base_cfg(m);
            m.kind_hist[0] = 6;
            seed_neg(m, 4, 0x008);
        };
        let args = (2048, 7, 4, 4, 0x008, 0, 0);

        // Bit guard: predicate true at bit_pos 64, off at 63.
        let p63_hit = r9_pred_at(&hit_cfg, 63, args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        let p64_hit = r9_predict_untrained(
            &hit_cfg, 64, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(p64_hit.inputs[20] < 0);
        assert_eq!(p64_hit.pr, squash(-160));
        assert_ne!(p63_hit.pr, p64_hit.pr);
        assert_ne!(p63_hit.final_p, p64_hit.final_p);

        // Exact -160 stretch-unit shift; bh is masked to 3 bits.
        let masked_cfg = |m: &mut Model| {
            hit_cfg(m);
            m.kind_hist[0] = 14;
        };
        let masked = r9_pred_at(&masked_cfg, 64, args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        let mut masked_model = Model::new();
        masked_cfg(&mut masked_model);
        assert_eq!(masked_model.kind_hist[0] & 7, 6);
        assert_eq!(masked.pr, squash(-160));
        assert_ne!(p64_hit.pr, squash(-159));
        assert_ne!(p64_hit.pr, squash(-161));
        assert_eq!(p64_hit.share, 57344);
        let h_hit = hedge_prob(p64_hit.share, p64_hit.pr, p64_hit.base_p);
        assert_eq!(
            p64_hit.final_p,
            r8_w2_blend(h_hit, squash(p64_hit.inputs[20]), 2)
        );

        // Gate false: bh 5/7, neutral/positive event vote, active, nsym != 4,
        // and non-CDF kind.
        for bh in [5u8, 7] {
            let cfg = |m: &mut Model| {
                hit_cfg(m);
                m.kind_hist[0] = bh;
            };
            let p = r9_assert_guard_off(
                &cfg,
                args.0, args.1, args.2, args.3, args.4, args.5, args.6,
            );
            assert!(p.inputs[20] < 0);
            assert_eq!(p.pr, 2048);
        }
        let fresh_cfg = |m: &mut Model| {
            base_cfg(m);
            m.kind_hist[0] = 6;
        };
        let fresh = r9_assert_guard_off(
            &fresh_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_eq!(fresh.inputs[20], 0);
        assert_eq!(fresh.pr, 2048);
        let pos_cfg = |m: &mut Model| {
            base_cfg(m);
            m.kind_hist[0] = 6;
            seed_pos(m, 4, 0x008);
        };
        let pos = r9_assert_guard_off(
            &pos_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(pos.inputs[20] > 0);
        let active_cfg = |m: &mut Model| {
            hit_cfg(m);
            m.scan_active = true;
            m.scan_end = 20;
        };
        let active = r9_assert_guard_off(
            &active_cfg,
            args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(active.inputs[20] < 0);
        let nsym5_cfg = |m: &mut Model| {
            base_cfg(m);
            m.kind_hist[0] = 6;
            seed_neg(m, 5, 0x008);
        };
        let nsym5 = r9_assert_guard_off(
            &nsym5_cfg,
            2048, 7, 4, 5, 0x008, 0, 0,
        );
        assert!(nsym5.inputs[20] < 0);
        let kind2_cfg = |m: &mut Model| {
            base_cfg(m);
            m.kind_hist[0] = 6;
        };
        let kind2 = r9_assert_guard_off(
            &kind2_cfg,
            2048, 7, 2, 4, 0x008, 0, 0,
        );
        assert_eq!(kind2.pr, 2048);

        // Encoder/decoder trace and roundtrip around the 63/64 boundary.
        let entries = [
            (1u32, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
            (0, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
        ];
        let (_, decoded64, trace64) = run_configured_bits(
            |m| {
                hit_cfg(m);
                m.bit_pos = 64;
            },
            &entries,
        );
        assert_eq!(decoded64, vec![1, 0]);
        assert_eq!(trace64[0], p64_hit);
        let (_, decoded63, trace63) = run_configured_bits(
            |m| {
                hit_cfg(m);
                m.bit_pos = 63;
            },
            &entries,
        );
        assert_eq!(decoded63, vec![1, 0]);
        assert_eq!(trace63[0], p63_hit);
        assert_ne!(trace63[1].pr, trace63[0].pr);
    }

    #[test]
    fn round9_r09_inactive_four_way_first_cut_thirteen() {
        r9_assert_initial_model_contract();
        let base_cfg = |m: &mut Model| {
            m.scan_active = false;
            m.scan_ext = false;
            m.scan_end = 0;
            m.scan_i = 0;
            m.tc = 0;
            m.z = 0;
        };
        let shape_hit = (4u32 << 12) | (13 << 8) | (3 << 4) | 1;
        let shape_lo = (4u32 << 12) | (12 << 8) | (3 << 4) | 1;
        let shape_hi = (4u32 << 12) | (14 << 8) | (3 << 4) | 1;
        assert_eq!((shape_hit >> 8) & 15, 13);
        assert_eq!((shape_lo >> 8) & 15, 12);
        assert_eq!((shape_hi >> 8) & 15, 14);
        let args = (2048, 7, 4, 4, 0x008, 0, shape_hit);

        // Bit guard: predicate true at bit_pos 64, off at 63.
        let p63_hit = r9_pred_at(&base_cfg, 63, args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        let p64_hit = r9_predict_untrained(
            &base_cfg, 64, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_eq!(p64_hit.pr, squash(-160));
        assert_ne!(p63_hit.pr, p64_hit.pr);
        assert_ne!(p63_hit.final_p, p64_hit.final_p);

        // Exact -160 shift; alternate other shape nibbles still hit.
        assert_ne!(p64_hit.pr, squash(-159));
        assert_ne!(p64_hit.pr, squash(-161));
        let alt_shape = (4u32 << 12) | (13 << 8);
        assert_eq!((alt_shape >> 8) & 15, 13);
        let alt = r9_pred_at(
            &base_cfg, 64, 2048, 7, 4, 4, 0x008, 0, alt_shape,
        );
        assert_eq!(alt.pr, squash(-160));
        assert_eq!(p64_hit.share, 57344);
        let h_hit = hedge_prob(p64_hit.share, p64_hit.pr, p64_hit.base_p);
        assert_eq!(
            p64_hit.final_p,
            r8_w2_blend(h_hit, squash(p64_hit.inputs[20]), 2)
        );

        // Gate false: cuts 12/14, active scan, other nsym, non-CDF kind.
        for shape in [shape_lo, shape_hi] {
            let p = r9_assert_guard_off(
                &base_cfg, 2048, 7, 4, 4, 0x008, 0, shape,
            );
            assert_eq!(p.pr, 2048);
            let h = hedge_prob(p.share, p.pr, p.base_p);
            assert_eq!(p.final_p, r8_w2_blend(h, squash(p.inputs[20]), 2));
        }
        let active_cfg = |m: &mut Model| {
            base_cfg(m);
            m.scan_active = true;
            m.scan_end = 20;
        };
        let active = r9_assert_guard_off(
            &active_cfg, 2048, 7, 4, 4, 0x008, 0, shape_hit,
        );
        assert_ne!(active.pr, squash(-160));
        let nsym3 = r9_assert_guard_off(
            &base_cfg, 2048, 7, 4, 3, 0x008, 0, shape_hit,
        );
        assert_ne!(nsym3.pr, squash(-160));
        let kind2 = r9_assert_guard_off(
            &base_cfg, 2048, 7, 2, 4, 0x008, 0, shape_hit,
        );
        assert_eq!(kind2.pr, 2048);

        // Overlap with R08: both negative votes sum to -320.
        let both_cfg = |m: &mut Model| {
            base_cfg(m);
            m.kind_hist[0] = 6;
            let i = r9_event_idx(m, 4, 0x008, m.ev);
            r8_set_fresh_p12(&mut m.counts[R07_COUNTER], i, 1990);
        };
        let both = r9_pred_at(
            &both_cfg, 64, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert!(both.inputs[20] < 0);
        assert_eq!(both.pr, squash(-160 - 160));
        let h_both = hedge_prob(both.share, both.pr, both.base_p);
        assert_eq!(
            both.final_p,
            r8_w2_blend(h_both, squash(both.inputs[20]), 2)
        );
        assert_ne!(both.pr, squash(-160));

        // Encoder/decoder trace and roundtrip around the 63/64 boundary.
        let entries = [
            (1u32, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
            (0, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
        ];
        let (_, decoded64, trace64) = run_configured_bits(
            |m| {
                base_cfg(m);
                m.bit_pos = 64;
            },
            &entries,
        );
        assert_eq!(decoded64, vec![1, 0]);
        assert_eq!(trace64[0], p64_hit);
        let (_, decoded63, trace63) = run_configured_bits(
            |m| {
                base_cfg(m);
                m.bit_pos = 63;
            },
            &entries,
        );
        assert_eq!(decoded63, vec![1, 0]);
        assert_eq!(trace63[0], p63_hit);
        assert_ne!(trace63[1].pr, trace63[0].pr);
    }

    #[test]
    fn round9_r10_inactive_four_way_long_extent() {
        r9_assert_initial_model_contract();
        let set_end = |m: &mut Model, end: u32| {
            m.scan_active = false;
            m.scan_ext = false;
            m.scan_end = end;
            m.scan_i = 0;
            m.tc = 0;
            m.z = 0;
        };
        let hit_cfg = |m: &mut Model| set_end(m, 384);
        let args = (2048, 7, 4, 4, 0x008, 0, 0);

        // Bit guard: predicate true at bit_pos 64, off at 63.
        let p63_hit = r9_pred_at(&hit_cfg, 63, args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        let p64_hit = r9_predict_untrained(
            &hit_cfg, 64, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_eq!(p64_hit.pr, squash(160));
        assert_ne!(p63_hit.pr, p64_hit.pr);
        assert_ne!(p63_hit.final_p, p64_hit.final_p);

        // Exact +160 shift, boundary 383/384, and higher extent.
        assert_eq!(p63_hit.pr, 2048);
        assert_ne!(p64_hit.pr, squash(159));
        assert_ne!(p64_hit.pr, squash(161));
        let hit512 = r9_pred_at(
            &|m| set_end(m, 512),
            64, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_eq!(hit512.pr, squash(160));
        assert_eq!(p64_hit.share, 57344);
        let h_hit = hedge_prob(p64_hit.share, p64_hit.pr, p64_hit.base_p);
        assert_eq!(
            p64_hit.final_p,
            r8_w2_blend(h_hit, squash(p64_hit.inputs[20]), 2)
        );

        // Gate false: end 383, active scan, other nsym, non-CDF kind.
        let edge_cfg = |m: &mut Model| set_end(m, 383);
        let edge = r9_assert_guard_off(
            &edge_cfg, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_eq!(edge.pr, 2048);
        let active_cfg = |m: &mut Model| {
            set_end(m, 384);
            m.scan_active = true;
        };
        let active = r9_assert_guard_off(
            &active_cfg, args.0, args.1, args.2, args.3, args.4, args.5, args.6,
        );
        assert_ne!(active.pr, squash(160));
        let nsym3 = r9_assert_guard_off(
            &hit_cfg, 2048, 7, 4, 3, 0x008, 0, 0,
        );
        assert_ne!(nsym3.pr, squash(160));
        let kind2 = r9_assert_guard_off(
            &hit_cfg, 2048, 7, 2, 4, 0x008, 0, 0,
        );
        assert_eq!(kind2.pr, 2048);

        // Overlap sums for R08, R09 and R10 on the shared inactive gate.
        let shape_hit = (4u32 << 12) | (13 << 8) | (3 << 4) | 1;
        let check_final = |p: &Prediction| {
            let h = hedge_prob(p.share, p.pr, p.base_p);
            assert_eq!(p.final_p, r8_w2_blend(h, squash(p.inputs[20]), 2));
        };
        let check_final_ref = &check_final;
        let seed_neg = |m: &mut Model| {
            let i = r9_event_idx(m, 4, 0x008, m.ev);
            r8_set_fresh_p12(&mut m.counts[R07_COUNTER], i, 1990);
        };
        let r08_only = r9_pred_at(
            &|m| {
                set_end(m, 383);
                m.kind_hist[0] = 6;
                seed_neg(m);
            },
            64, 2048, 7, 4, 4, 0x008, 0, 0,
        );
        assert!(r08_only.inputs[20] < 0);
        assert_eq!(r08_only.pr, squash(-160));
        check_final_ref(&r08_only);
        let r09_only = r9_pred_at(
            &|m| set_end(m, 383),
            64, 2048, 7, 4, 4, 0x008, 0, shape_hit,
        );
        assert_eq!(r09_only.pr, squash(-160));
        check_final_ref(&r09_only);
        let r10_only = p64_hit;
        assert_eq!(r10_only.pr, squash(160));
        check_final_ref(&r10_only);
        let r08_r10 = r9_pred_at(
            &|m| {
                set_end(m, 384);
                m.kind_hist[0] = 6;
                seed_neg(m);
            },
            64, 2048, 7, 4, 4, 0x008, 0, 0,
        );
        assert!(r08_r10.inputs[20] < 0);
        assert_eq!(r08_r10.pr, squash(0));
        check_final_ref(&r08_r10);
        let r09_r10 = r9_pred_at(
            &|m| set_end(m, 384),
            64, 2048, 7, 4, 4, 0x008, 0, shape_hit,
        );
        assert_eq!(r09_r10.pr, squash(0));
        check_final_ref(&r09_r10);
        let all_three = r9_pred_at(
            &|m| {
                set_end(m, 384);
                m.kind_hist[0] = 6;
                seed_neg(m);
            },
            64, 2048, 7, 4, 4, 0x008, 0, shape_hit,
        );
        assert!(all_three.inputs[20] < 0);
        assert_eq!(all_three.pr, squash(-160));
        check_final_ref(&all_three);

        // Encoder/decoder trace and roundtrip around the 63/64 boundary.
        let entries = [
            (1u32, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
            (0, args.0, args.1, args.2, args.3, args.4, args.5, args.6),
        ];
        let (_, decoded64, trace64) = run_configured_bits(
            |m| {
                hit_cfg(m);
                m.bit_pos = 64;
            },
            &entries,
        );
        assert_eq!(decoded64, vec![1, 0]);
        assert_eq!(trace64[0], p64_hit);
        let (_, decoded63, trace63) = run_configured_bits(
            |m| {
                hit_cfg(m);
                m.bit_pos = 63;
            },
            &entries,
        );
        assert_eq!(decoded63, vec![1, 0]);
        assert_eq!(trace63[0], p63_hit);
        assert_ne!(trace63[1].pr, trace63[0].pr);
    }

    fn r9_model(bit_pos: u64) -> Model {
        let mut m = Model::new();
        m.bit_pos = bit_pos;
        m
    }

    fn r9_w3_assert_initial_weights(m: &Model) {
        assert_eq!(m.weights.len(), N_SETS * N_INPUTS);
        for s in 0..N_SETS {
            for i in 0..N_INPUTS {
                let want = if i == 0 {
                    1 << 16
                } else if i == 3 {
                    8192
                } else {
                    0
                };
                assert_eq!(m.weights[s * N_INPUTS + i], want, "set {s} input {i}");
            }
        }
        assert!(m.shared.iter().all(|row| row.iter().all(|&v| v == 0)));
        assert!(m.bias.iter().all(|&v| v == 0));
        assert!(m.visits.iter().all(|&v| v == 0));
        assert_eq!(m.shares, [57344; 5]);
        assert_eq!(m.wide_share, [57344; 25]);
        assert_eq!(m.gain, [0; 32]);
        assert_eq!(m.r, 0);
    }

    fn r9_set_fresh_p12(table: &mut CounterTable, idx: usize, p12: i32) {
        r8_set_fresh_p12(table, idx, p12);
    }

    #[test]
    fn round9_r11_bool_level_zero_positive_k7() {
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);

        // Gate on (bit_pos 64): level=0 and positive k7 add 256 stretch units.
        let mut hit = r9_model(64);
        let idx7 = (mix_hash(hit.ev, hit.bool_run) as usize) & hit.counts[6].mask();
        r9_set_fresh_p12(&mut hit.counts[6], idx7, 2050);
        let s = stretch(hit.counts[6].p_premasked(idx7)).clamp(-768, 768);
        assert!(s > 0);
        r9_w3_assert_initial_weights(&hit);
        let ph = hit.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(ph.inputs[7], s);
        assert_eq!(ph.pr, squash(256).clamp(1, 4095));
        assert_ne!(ph.pr, squash(0));
        r9_w3_assert_initial_weights(&hit);

        // Gate off at bit_pos 63: identical state leaves pr at the base dot.
        let mut off_bit = r9_model(63);
        let idx7 = (mix_hash(off_bit.ev, off_bit.bool_run) as usize)
            & off_bit.counts[6].mask();
        r9_set_fresh_p12(&mut off_bit.counts[6], idx7, 2050);
        let p63 = off_bit.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(p63.inputs[7], s);
        assert_eq!(p63.pr, squash(0).clamp(1, 4095));
        r9_w3_assert_initial_weights(&off_bit);

        // Predicate misses: level != 0, k7 == 0, negative k7, and kind != 0.
        let mut lvl = r9_model(64);
        lvl.level = 1;
        let idx7 = (mix_hash(lvl.ev, lvl.bool_run) as usize) & lvl.counts[6].mask();
        r9_set_fresh_p12(&mut lvl.counts[6], idx7, 2050);
        let pl = lvl.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(pl.inputs[7], s);
        assert_eq!(pl.pr, squash(0).clamp(1, 4095));

        let zero = r9_model(64).predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(zero.inputs[7], 0);
        assert_eq!(zero.pr, squash(0).clamp(1, 4095));

        let mut neg = r9_model(64);
        let idx7 = (mix_hash(neg.ev, neg.bool_run) as usize) & neg.counts[6].mask();
        r9_set_fresh_p12(&mut neg.counts[6], idx7, 2046);
        assert!(stretch(neg.counts[6].p_premasked(idx7)) < 0);
        let pn = neg.predict(2048, 7, 0, 2, 0, 0, 0);
        assert!(pn.inputs[7] < 0);
        assert_eq!(pn.pr, squash(0).clamp(1, 4095));

        let mut other_kind = r9_model(64);
        let idx7 = (mix_hash(7u32, 0u32) as usize) & other_kind.counts[6].mask();
        r9_set_fresh_p12(&mut other_kind.counts[6], idx7, 2050);
        let pk = other_kind.predict(2048, 7, 1, 2, 0, 0, 0);
        assert!(pk.inputs[7] > 0);
        assert_eq!(pk.pr, squash(0).clamp(1, 4095));

        // Encoder/decoder trace and roundtrip with hit then miss.
        let entries = [
            (1u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 1, 2, 0, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(
            |m| {
                *m = r9_model(64);
                let idx7 = (mix_hash(m.ev, m.bool_run) as usize) & m.counts[6].mask();
                r9_set_fresh_p12(&mut m.counts[6], idx7, 2050);
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 0]);
        assert_eq!(trace[0].pr, squash(256).clamp(1, 4095));
        assert_eq!(trace[1].pr, squash(0).clamp(1, 4095));
    }

    #[test]
    fn round9_r12_bool_event_alias_discount() {
        // Gate on (bit_pos 64), ev low nibble 5: subtracts 64 stretch units.
        let mut hit = r9_model(64);
        hit.ev = 5;
        r9_w3_assert_initial_weights(&hit);
        let ph = hit.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(ph.pr, squash(-64).clamp(1, 4095));
        assert_ne!(ph.pr, squash(0));
        r9_w3_assert_initial_weights(&hit);

        // Alias in upper bits also fires (ev & 15 == 5).
        let mut alias = r9_model(64);
        alias.ev = 0x1234_5675;
        assert_eq!(alias.predict(2048, 7, 0, 2, 0, 0, 0).pr, ph.pr);

        // Gate off at bit_pos 63.
        let mut off = r9_model(63);
        off.ev = 5;
        let p63 = off.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(p63.pr, squash(0).clamp(1, 4095));
        r9_w3_assert_initial_weights(&off);

        // Predicate misses: other low nibbles and other kinds.
        for &ev in &[0u32, 4, 6, 0x15 & 0x10, 0x1234_5674] {
            let mut miss = r9_model(64);
            miss.ev = ev;
            assert_ne!(ev & 15, 5);
            let pm = miss.predict(2048, 7, 0, 2, 0, 0, 0);
            assert_eq!(pm.pr, squash(0).clamp(1, 4095), "ev {ev:#x}");
        }
        let mut other_kind = r9_model(64);
        other_kind.ev = 5;
        assert_eq!(
            other_kind.predict(2048, 7, 1, 2, 0, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );

        // Overlap: R11 (+256) and R12 (-64) sum to +192 when both fire.
        let mut both = r9_model(64);
        both.ev = 5;
        let idx7 = (mix_hash(both.ev, both.bool_run) as usize) & both.counts[6].mask();
        r9_set_fresh_p12(&mut both.counts[6], idx7, 2050);
        let pb = both.predict(2048, 7, 0, 2, 0, 0, 0);
        assert!(pb.inputs[7] > 0);
        assert_eq!(pb.pr, squash(192).clamp(1, 4095));
        assert_ne!(pb.pr, ph.pr);
        assert_ne!(pb.pr, squash(256).clamp(1, 4095));
        r9_w3_assert_initial_weights(&both);

        let mut both_63 = r9_model(63);
        both_63.ev = 5;
        let idx7 = (mix_hash(both_63.ev, both_63.bool_run) as usize)
            & both_63.counts[6].mask();
        r9_set_fresh_p12(&mut both_63.counts[6], idx7, 2050);
        assert_eq!(
            both_63.predict(2048, 7, 0, 2, 0, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );

        // Encoder/decoder trace and roundtrip: hit at 64, miss on kind 1.
        let entries = [
            (1u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 1, 2, 0, 0, 0),
        ];
        let (_bytes, decoded, trace) = run_configured_bits(
            |m| {
                *m = r9_model(64);
                m.ev = 5;
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 0]);
        assert_eq!(trace[0].pr, squash(-64).clamp(1, 4095));
        assert_eq!(trace[1].pr, squash(0).clamp(1, 4095));

        let (_bytes63, decoded63, trace63) = run_configured_bits(
            |m| {
                *m = r9_model(63);
                m.ev = 5;
            },
            &entries,
        );
        assert_eq!(decoded63, vec![1, 0]);
        assert_eq!(trace63[0].pr, squash(0).clamp(1, 4095));
    }

    fn r9_sign_model(bit_pos: u64) -> Model {
        let mut m = r9_model(bit_pos);
        m.prev_kind = 5;
        m.scan_len = 2;
        m.scan_cursor = 0;
        m.scan_list[0] = (5u16 << 3) | 1;
        m.scan_list[1] = (17u16 << 3) | 3;
        m.kind_hist[0] = 6;
        m
    }

    fn r9_r13_negative_r04(m: &mut Model) {
        let idx = (mix_hash(5u32, 1u32) as usize) & m.counts[R04_COUNTER].mask();
        r9_set_fresh_p12(&mut m.counts[R04_COUNTER], idx, 2000);
    }

    #[test]
    fn round9_r13_sign_bool_history_six_damps_negative_r04() {
        let mut hit = r9_sign_model(64);
        r9_r13_negative_r04(&mut hit);
        r9_w3_assert_initial_weights(&hit);
        let ph = hit.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(ph.inputs[17] < 0);
        assert_eq!(ph.pr, squash(96).clamp(1, 4095));
        assert_ne!(ph.pr, squash(0));
        r9_w3_assert_initial_weights(&hit);

        // Alias in upper bits of bh still matches (kind_hist[0] & 7 == 6).
        let mut alias = r9_sign_model(64);
        alias.kind_hist[0] = 0x16;
        r9_r13_negative_r04(&mut alias);
        assert_eq!(alias.predict(2048, 7, 2, 1, 0, 0, 0).pr, ph.pr);

        // Gate off at bit_pos 63.
        let mut off = r9_sign_model(63);
        r9_r13_negative_r04(&mut off);
        let p63 = off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(p63.inputs[17] < 0);
        assert_eq!(p63.pr, squash(0).clamp(1, 4095));

        // Predicate misses: bh != 6, inputs[17] >= 0, and sign false.
        for &kh in &[0u8, 5, 7] {
            let mut miss = r9_sign_model(64);
            miss.kind_hist[0] = kh;
            r9_r13_negative_r04(&mut miss);
            assert_eq!(
                miss.predict(2048, 7, 2, 1, 0, 0, 0).pr,
                squash(0).clamp(1, 4095),
                "kh {kh}"
            );
        }
        let mut zero_r04 = r9_sign_model(64);
        assert_eq!(
            zero_r04.predict(2048, 7, 2, 1, 0, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );
        let mut pos_r04 = r9_sign_model(64);
        let idx = (mix_hash(5u32, 1u32) as usize) & pos_r04.counts[R04_COUNTER].mask();
        r9_set_fresh_p12(&mut pos_r04.counts[R04_COUNTER], idx, 2100);
        let pp = pos_r04.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(pp.inputs[17] > 0);
        assert_eq!(pp.pr, squash(0).clamp(1, 4095));

        let mut no_sign = r9_sign_model(64);
        no_sign.prev_kind = 3;
        r9_r13_negative_r04(&mut no_sign);
        assert_eq!(
            no_sign.predict(2048, 7, 2, 1, 0, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );
        let mut no_scan = r9_sign_model(64);
        no_scan.scan_len = 0;
        r9_r13_negative_r04(&mut no_scan);
        assert_eq!(
            no_scan.predict(2048, 7, 2, 1, 0, 0, 0).pr,
            squash(0).clamp(1, 4095)
        );

        // Additive with an existing raw-dot term (input 3 weight 8192).
        let idx3 = {
            let mut probe = r9_sign_model(64);
            r9_r13_negative_r04(&mut probe);
            probe.predict(2048, 7, 2, 1, 0, 0, 0).idxs[2]
        };
        let mut sum = r9_sign_model(64);
        r9_r13_negative_r04(&mut sum);
        r9_set_fresh_p12(&mut sum.counts[2], idx3, 2050);
        let s3 = stretch(sum.counts[2].p_premasked(idx3)).clamp(-768, 768);
        assert!(s3 > 0);
        let ps = sum.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(ps.inputs[3], s3);
        let base_dot = 8192_i64 * i64::from(s3);
        assert_eq!(
            ps.pr,
            squash(((base_dot + (96_i64 << 16)) >> 16) as i32).clamp(1, 4095)
        );
        let mut sum63 = r9_sign_model(63);
        r9_r13_negative_r04(&mut sum63);
        r9_set_fresh_p12(&mut sum63.counts[2], idx3, 2050);
        assert_eq!(
            sum63.predict(2048, 7, 2, 1, 0, 0, 0).pr,
            squash((base_dot >> 16) as i32).clamp(1, 4095)
        );

        // No overlap with R11/R12 (kind 0) or R14 (!sign).
        let mut other = r9_sign_model(64);
        r9_r13_negative_r04(&mut other);
        other.ev = 5;
        other.level = 0;
        other.last_sign_tok = 6;
        let idx4 = (width_one_literal_k4_key(other.origin, other.ev) as usize)
            & other.counts[3].mask();
        r9_set_fresh_p12(&mut other.counts[3], idx4, 2050);
        let po = other.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(po.inputs[4] > 0);
        assert_eq!(po.pr, squash(96).clamp(1, 4095));

        // Encoder/decoder trace and roundtrip: hit at 64 and miss at 63.
        let entries = [(1u32, 2048i32, 7u32, 2u32, 1u32, 0u32, 0u32, 0u32)];
        let (_bytes, decoded, trace) = run_configured_bits(
            |m| {
                *m = r9_sign_model(64);
                r9_r13_negative_r04(m);
            },
            &entries,
        );
        assert_eq!(decoded, vec![1]);
        assert_eq!(trace[0].pr, squash(96).clamp(1, 4095));
        let (_bytes63, decoded63, trace63) = run_configured_bits(
            |m| {
                *m = r9_sign_model(63);
                r9_r13_negative_r04(m);
            },
            &entries,
        );
        assert_eq!(decoded63, vec![1]);
        assert_eq!(trace63[0].pr, squash(0).clamp(1, 4095));
    }

    fn r9_r14_model(bit_pos: u64) -> Model {
        let mut m = r9_model(bit_pos);
        m.last_sign_tok = 6;
        let idx = (width_one_literal_k4_key(m.origin, m.ev) as usize)
            & m.counts[3].mask();
        r9_set_fresh_p12(&mut m.counts[3], idx, 2050);
        m
    }

    #[test]
    fn round9_r14_nonsign_after_max_scan_token_discount() {
        // Gate on (bit_pos 64): kind 2, nsym 1, !sign, last_sign_tok 6, k4 > 0.
        let mut hit = r9_r14_model(64);
        r9_w3_assert_initial_weights(&hit);
        let ph = hit.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(ph.inputs[4] > 0);
        assert_eq!(ph.pr, squash(-128).clamp(1, 4095));
        assert_ne!(ph.pr, squash(0));
        r9_w3_assert_initial_weights(&hit);

        // Gate off at bit_pos 63.
        let mut off = r9_r14_model(63);
        let p63 = off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(p63.inputs[4] > 0);
        assert_eq!(p63.pr, squash(0).clamp(1, 4095));

        // Predicate misses: token != 6, k4 <= 0, sign true, nsym > 1.
        for &tok in &[0u32, 5, 7] {
            let mut miss = r9_r14_model(64);
            miss.last_sign_tok = tok;
            assert_eq!(
                miss.predict(2048, 7, 2, 1, 0, 0, 0).pr,
                squash(0).clamp(1, 4095),
                "tok {tok}"
            );
        }
        let mut zero = r9_model(64);
        zero.last_sign_tok = 6;
        let pz = zero.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(pz.inputs[4], 0);
        assert_eq!(pz.pr, squash(0).clamp(1, 4095));

        let idx4 = (width_one_literal_k4_key(0u32, 0u32) as usize)
            & r9_model(64).counts[3].mask();
        let mut negm = r9_model(64);
        negm.last_sign_tok = 6;
        r9_set_fresh_p12(&mut negm.counts[3], idx4, 2046);
        let pn = negm.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(pn.inputs[4] < 0);
        assert_eq!(pn.pr, squash(0).clamp(1, 4095));

        let mut sign_true = r9_r14_model(64);
        sign_true.prev_kind = 5;
        sign_true.scan_len = 2;
        sign_true.scan_cursor = 0;
        sign_true.scan_list[0] = (5u16 << 3) | 1;
        sign_true.scan_list[1] = (17u16 << 3) | 3;
        let ps = sign_true.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(ps.inputs[4] > 0);
        assert_eq!(ps.pr, squash(0).clamp(1, 4095));

        let mut nsym2 = r9_model(64);
        nsym2.last_sign_tok = 6;
        let idx_w = (wide_literal_k4_key(2, 0, 0) as usize) & nsym2.counts[3].mask();
        r9_set_fresh_p12(&mut nsym2.counts[3], idx_w, 2050);
        let pw = nsym2.predict(2048, 7, 2, 2, 0, 0, 0);
        assert!(pw.inputs[4] > 0);
        assert_eq!(pw.pr, squash(0).clamp(1, 4095));

        // Additive with existing raw-dot term (input 3 weight 8192).
        let idx3 = {
            let mut probe = r9_r14_model(64);
            probe.predict(2048, 7, 2, 1, 0, 0, 0).idxs[2]
        };
        let mut sum = r9_r14_model(64);
        r9_set_fresh_p12(&mut sum.counts[2], idx3, 2050);
        let s3 = stretch(sum.counts[2].p_premasked(idx3)).clamp(-768, 768);
        assert!(s3 > 0);
        let psum = sum.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(psum.inputs[3], s3);
        let base_dot = 8192_i64 * i64::from(s3);
        assert_eq!(
            psum.pr,
            squash(((base_dot - (128_i64 << 16)) >> 16) as i32).clamp(1, 4095)
        );
        let mut sum63 = r9_r14_model(63);
        r9_set_fresh_p12(&mut sum63.counts[2], idx3, 2050);
        assert_eq!(
            sum63.predict(2048, 7, 2, 1, 0, 0, 0).pr,
            squash((base_dot >> 16) as i32).clamp(1, 4095)
        );

        // No overlap with R11/R12 (kind 0), R13 (sign), R15 (kind 3).
        let mut other = r9_r14_model(64);
        other.ev = 5;
        other.level = 0;
        other.kind_hist[0] = 6;
        other.one_burst = 8;
        r9_r13_negative_r04(&mut other);
        let idx4 = (width_one_literal_k4_key(other.origin, other.ev) as usize)
            & other.counts[3].mask();
        r9_set_fresh_p12(&mut other.counts[3], idx4, 2050);
        let idx7 = (mix_hash(7u32, other.hist) as usize) & other.counts[6].mask();
        r9_set_fresh_p12(&mut other.counts[6], idx7, 2050);
        let po = other.predict(2048, 7, 2, 1, 0, 0, 0);
        assert!(po.inputs[4] > 0);
        assert!(po.inputs[7] > 0);
        assert_eq!(po.pr, squash(-128).clamp(1, 4095));

        // Encoder/decoder trace and roundtrip: hit at 64 and miss at 63.
        let entries = [(1u32, 2048i32, 7u32, 2u32, 1u32, 0u32, 0u32, 0u32)];
        let (_bytes, decoded, trace) =
            run_configured_bits(|m| *m = r9_r14_model(64), &entries);
        assert_eq!(decoded, vec![1]);
        assert_eq!(trace[0].pr, squash(-128).clamp(1, 4095));
        let (_bytes63, decoded63, trace63) =
            run_configured_bits(|m| *m = r9_r14_model(63), &entries);
        assert_eq!(decoded63, vec![1]);
        assert_eq!(trace63[0].pr, squash(0).clamp(1, 4095));
    }

    fn r9_assert_layout_and_initial_weights(m: &Model) {
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);
        assert_eq!(m.counts.len() + m.newcts.len() + 1, 36);
        for s in 0..N_SETS {
            for i in 0..N_INPUTS {
                let want = if i == 0 {
                    1 << 16
                } else if i == 3 {
                    8192
                } else {
                    0
                };
                assert_eq!(m.weights[s * N_INPUTS + i], want, "weights[{s},{i}]");
            }
        }
        assert_eq!(m.shared, [[0; N_INPUTS]; 5]);
        assert!(m.bias.iter().all(|&b| b == 0));
    }

    fn r9_pred<F: Fn() -> Model>(
        setup: &F,
        bit_pos: u64,
        args: (i32, u32, u32, u32, u32, u32, u32),
    ) -> Prediction {
        let mut m = setup();
        r9_assert_layout_and_initial_weights(&m);
        let weights_before = m.weights.clone();
        let shared_before = m.shared;
        let bias_before = m.bias;
        m.bit_pos = bit_pos;
        let p = m.predict(args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        assert_eq!(m.weights, weights_before, "predict mutated weights");
        assert_eq!(m.shared, shared_before, "predict mutated shared");
        assert_eq!(m.bias, bias_before, "predict mutated bias");
        p
    }

    fn r9_check_fire<F: Fn() -> Model>(
        setup: F,
        coeff: i64,
        args: (i32, u32, u32, u32, u32, u32, u32),
    ) -> (Prediction, Prediction) {
        let p62 = r9_pred(&setup, 62, args);
        let p63 = r9_pred(&setup, 63, args);
        let p64 = r9_pred(&setup, 64, args);
        let p65 = r9_pred(&setup, 65, args);
        assert_eq!(p62, p63, "guard must stay off below bit_pos 64");
        assert_eq!(p65, p64, "guard must stay on at bit_pos >= 64");
        assert_ne!(p63.pr, p64.pr, "firing feature must change pr");
        let mut ref_m = setup();
        r9_assert_layout_and_initial_weights(&ref_m);
        ref_m.bit_pos = 63;
        let p_ref0 = ref_m.predict(args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        assert_eq!(p_ref0, p63);
        let sel = p63.sel;
        ref_m.bias[sel] = ref_m.bias[sel]
            .checked_add((coeff * 256) as i32)
            .expect("bias overflow");
        let p_ref = ref_m.predict(args.0, args.1, args.2, args.3, args.4, args.5, args.6);
        assert_eq!(
            p64, p_ref,
            "feature must add exactly ({coeff} << 16) to dot on top of all other terms"
        );
        (p63, p64)
    }

    fn r9_check_inactive<F: Fn() -> Model>(
        setup: F,
        args: (i32, u32, u32, u32, u32, u32, u32),
    ) -> Prediction {
        let p63 = r9_pred(&setup, 63, args);
        let p64 = r9_pred(&setup, 64, args);
        assert_eq!(p63, p64, "inactive gate must not change the prediction");
        p64
    }

    fn r9_roundtrip_trace<F: Fn(&mut Model)>(
        configure: F,
        entries: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) -> Vec<Prediction> {
        let mut enc_model = Model::new();
        configure(&mut enc_model);
        r9_assert_layout_and_initial_weights(&enc_model);
        let mut enc = EncState { enc: BitEncoder::new(), model: enc_model };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            enc.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let enc_trace = enc.model.trace.clone();
        let bytes = enc.enc.finish();
        let mut dec_model = Model::new();
        configure(&mut dec_model);
        r9_assert_layout_and_initial_weights(&dec_model);
        let mut dec = DecState { dec: BitDecoder::new(&bytes), model: dec_model };
        for (idx, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            assert_eq!(
                dec.code_bit(pbase, site, kind, nsym, node, tag, shape),
                bit,
                "step {idx}"
            );
        }
        assert_eq!(enc.model.trace, dec.model.trace, "prediction traces differ");
        assert_eq!(enc.model.trace, enc_trace);
        let last = *enc_trace.last().expect("trace must not be empty");
        assert_eq!(
            round8_state_hash(&enc.model, &last),
            round8_state_hash(&dec.model, &last),
            "encoder and decoder model state differ"
        );
        assert_eq!(enc.model.weights, dec.model.weights);
        enc_trace
    }

    fn r9_r16_model(hist: u32, neg: bool, kind: u32, nsym: u32, node: u32, bit_pos: u64) -> Model {
        let mut m = Model::new();
        m.hist = hist;
        m.bit_pos = bit_pos;
        if neg && kind == 2 && nsym == 2 {
            let idx = (wide_literal_k4_key(nsym, node, hist) as usize) & m.counts[3].mask();
            r8_saturate(&mut m.counts[3], idx, false);
        }
        m
    }

    #[test]
    fn round9_r16_literal_two_symbol_011_reversal() {
        let args = (2048, 7, 2, 2, 1, 0, 0);
        let make_on = || r9_r16_model(3, true, 2, 2, 1, 64);
        let probe = r9_pred(&make_on, 64, args);
        assert_eq!(probe.inputs[4], -768);
        assert!(probe.inputs[4] < 0);
        let (p63, p64) = r9_check_fire(make_on, 288, args);
        assert_eq!(p63.inputs[4], p64.inputs[4]);
        assert!(p64.pr > p63.pr);
        assert_eq!(p63.final_p, r8_baseline_h(&p63));
        assert_ne!(p64.final_p, p63.final_p);

        // Gate false: hist low three bits != 3, input not negative, or wrong kind/nsym.
        let hist2 = r9_check_inactive(|| r9_r16_model(2, true, 2, 2, 1, 64), args);
        assert!(hist2.inputs[4] < 0);
        let neutral = r9_check_inactive(|| r9_r16_model(3, false, 2, 2, 1, 64), args);
        assert_eq!(neutral.inputs[4], 0);
        let pos = r9_check_inactive(
            || {
                let mut m = r9_r16_model(3, false, 2, 2, 1, 64);
                let idx = (wide_literal_k4_key(2, 1, 3) as usize) & m.counts[3].mask();
                r8_saturate(&mut m.counts[3], idx, true);
                m
            },
            args,
        );
        assert!(pos.inputs[4] > 0);
        r9_check_inactive(|| r9_r16_model(3, false, 2, 3, 1, 64), (2048, 7, 2, 3, 1, 0, 0));
        r9_check_inactive(|| r9_r16_model(3, false, 4, 2, 1, 64), (2048, 7, 4, 2, 1, 0, 0));

        // Encode/decode trace equality with the feature firing on the first bit.
        let entries = [
            (1u32, 2048i32, 7u32, 2u32, 2u32, 1u32, 0u32, 0u32),
            (0, 2048, 7, 2, 2, 1, 0, 0),
        ];
        let trace = r9_roundtrip_trace(|m| *m = r9_r16_model(3, true, 2, 2, 1, 64), &entries);
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], p64);
        assert_eq!(trace[0].inputs[4], -768);
    }

    fn r9_r17_model(
        prev_shape: u32,
        pos: bool,
        kind: u32,
        nsym: u32,
        node: u32,
        bit_pos: u64,
    ) -> Model {
        let mut m = Model::new();
        m.prev_shape = prev_shape;
        m.bit_pos = bit_pos;
        if pos && kind == 2 && nsym == 2 {
            let idx = (wide_literal_k4_key(nsym, node, m.hist) as usize) & m.counts[3].mask();
            r8_saturate(&mut m.counts[3], idx, true);
        }
        m
    }

    #[test]
    fn round9_r17_literal_two_symbol_prior_first_cut_discount() {
        let args = (2048, 7, 2, 2, 1, 0, 0);
        let make_on = || r9_r17_model(0x100, true, 2, 2, 1, 64);
        let probe = r9_pred(&make_on, 64, args);
        assert_eq!(probe.inputs[4], 768);
        assert!((probe.inputs[4]) > 0);
        let (p63, p64) = r9_check_fire(make_on, -160, args);
        assert_eq!(p63.inputs[4], p64.inputs[4]);
        assert!(p64.pr < p63.pr);
        assert_eq!(p63.final_p, r8_baseline_h(&p63));
        assert_ne!(p64.final_p, p63.final_p);

        // Low octet is ignored; the first-cut nibble at bits 8..11 is 1.
        let make_low = || r9_r17_model(0x1FF, true, 2, 2, 1, 64);
        let (_, low64) = r9_check_fire(make_low, -160, args);
        assert_eq!(low64.pr, p64.pr);

        // Gate false: prior shape nibble != 1, non-positive vote, or wrong kind/nsym.
        let shape2 = r9_check_inactive(|| r9_r17_model(0x200, true, 2, 2, 1, 64), args);
        assert_eq!(shape2.inputs[4], 768);
        let neutral = r9_check_inactive(|| r9_r17_model(0x100, false, 2, 2, 1, 64), args);
        assert_eq!(neutral.inputs[4], 0);
        let neg = r9_check_inactive(
            || {
                let mut m = r9_r17_model(0x100, false, 2, 2, 1, 64);
                let idx = (wide_literal_k4_key(2, 1, 0) as usize) & m.counts[3].mask();
                r8_saturate(&mut m.counts[3], idx, false);
                m
            },
            args,
        );
        assert_eq!(neg.inputs[4], -768);
        r9_check_inactive(
            || r9_r17_model(0x100, false, 2, 3, 1, 64),
            (2048, 7, 2, 3, 1, 0, 0),
        );
        r9_check_inactive(
            || r9_r17_model(0x100, false, 4, 2, 1, 64),
            (2048, 7, 4, 2, 1, 0, 0),
        );

        // Encode/decode trace equality with the feature firing on the first bit.
        let entries = [
            (1u32, 2048i32, 7u32, 2u32, 2u32, 1u32, 0u32, 0u32),
            (0, 2048, 7, 2, 2, 1, 0, 0),
        ];
        let trace = r9_roundtrip_trace(
            |m| *m = r9_r17_model(0x100, true, 2, 2, 1, 64),
            &entries,
        );
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], p64);
        assert_eq!(trace[0].inputs[4], 768);
    }

    #[test]
    fn round9_r18_literal_low_eighth_bit_bias() {
        let args = (2048, 7, 2, 8, 7, 0, 0);
        let make_fresh = || Model::new();
        let (p63, p64) = r9_check_fire(make_fresh, -192, args);
        assert!(p64.pr < p63.pr);
        assert_ne!(p64.final_p, p63.final_p);

        // Lower boundary nsym == 3 also fires the pooled node-7 bias.
        let (p3_63, p3_64) = r9_check_fire(make_fresh, -192, (2048, 7, 2, 3, 7, 0, 0));
        assert!(p3_64.pr < p3_63.pr);

        // Overlap-additivity: same exact dot shift alongside the round-8 wide wrapper.
        let overlap = || {
            let mut m = Model::new();
            m.bool_run = 1;
            let idx = (mix_hash(mix_hash(8, 7), 0) as usize) & m.counts[1].mask();
            r8_saturate(&mut m.counts[1], idx, true);
            m
        };
        let (ov63, p64_ov) = r9_check_fire(overlap, -192, args);
        assert!(ov63.inputs[2] > 0);
        assert_eq!(ov63.inputs[2], p64_ov.inputs[2]);
        assert_eq!(
            p64_ov.final_p,
            r8_w5_blend(r8_baseline_h(&p64_ov), squash(p64_ov.inputs[2]), 8)
        );
        assert_ne!(p64_ov.final_p, r8_baseline_h(&p64_ov));

        // Gate false: wrong node, nsym below 3, or wrong kind.
        let node6 = r9_check_inactive(make_fresh, (2048, 7, 2, 8, 6, 0, 0));
        assert_eq!(node6.node, 6);
        let node8 = r9_check_inactive(make_fresh, (2048, 7, 2, 8, 8, 0, 0));
        assert_eq!(node8.node, 8);
        let nsym2 = r9_check_inactive(make_fresh, (2048, 7, 2, 2, 7, 0, 0));
        assert_eq!(nsym2.nsym, 2);
        let kind4 = r9_check_inactive(make_fresh, (2048, 7, 4, 8, 7, 0, 0));
        assert_eq!(kind4.kind, 4);

        // Encode/decode trace equality: node 7 fires, node 6 does not.
        let entries = [
            (1u32, 2048i32, 7u32, 2u32, 8u32, 7u32, 0u32, 0u32),
            (0, 2048, 7, 2, 8, 6, 0, 0),
        ];
        let trace = r9_roundtrip_trace(|m| m.bit_pos = 64, &entries);
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], p64);
        assert_eq!(trace[1].node, 6);
    }

    fn r9_r19_model(
        r4_q: u32,
        sign: i8,
        kind: u32,
        nsym: u32,
        node: u32,
        bit_pos: u64,
    ) -> Model {
        let mut m = Model::new();
        m.r4_q = r4_q;
        m.bit_pos = bit_pos;
        if sign != 0 && kind == 4 && nsym == 2 {
            let idx =
                (k9_key(nsym, node, m.hist) as usize) & m.counts[NODE_MOTIF_COUNTER].mask();
            r8_saturate(&mut m.counts[NODE_MOTIF_COUNTER], idx, sign > 0);
        }
        m
    }

    #[test]
    fn round9_r19_binary_cdf_after_unary_quotient_one() {
        let args = (1500, 7, 4, 2, 2, 0, 0);
        let make_on = || r9_r19_model(1, 1, 4, 2, 2, 64);
        let probe = r9_pred(&make_on, 64, args);
        assert_eq!(probe.inputs[12], 768);
        let (p63, p64) = r9_check_fire(make_on, 256, args);
        assert_eq!(p63.inputs[12], p64.inputs[12]);
        assert!(p64.pr > p63.pr);
        assert_eq!(p63.final_p, r8_baseline_h(&p63));
        assert_eq!(p64.final_p, r8_baseline_h(&p64));
        assert_ne!(p64.final_p, p63.final_p);

        // Gate false: quotient != 1, non-positive motif vote, or wrong kind/nsym.
        let q0 = r9_check_inactive(|| r9_r19_model(0, 1, 4, 2, 2, 64), args);
        assert_eq!(q0.inputs[12], 768);
        let q2 = r9_check_inactive(|| r9_r19_model(2, 1, 4, 2, 2, 64), args);
        assert_eq!(q2.inputs[12], 768);
        let neutral = r9_check_inactive(|| r9_r19_model(1, 0, 4, 2, 2, 64), args);
        assert_eq!(neutral.inputs[12], 0);
        let neg = r9_check_inactive(|| r9_r19_model(1, -1, 4, 2, 2, 64), args);
        assert_eq!(neg.inputs[12], -768);
        let wrong_nsym = r9_check_inactive(
            || {
                let mut m = r9_r19_model(1, 0, 4, 3, 3, 64);
                let idx = (k9_key(3, 3, m.hist) as usize)
                    & m.counts[NODE_MOTIF_COUNTER].mask();
                r8_saturate(&mut m.counts[NODE_MOTIF_COUNTER], idx, true);
                m
            },
            (1500, 7, 4, 3, 3, 0, 0),
        );
        assert_eq!(wrong_nsym.inputs[12], 768);
        let wrong_kind = r9_check_inactive(
            || r9_r19_model(1, 0, 2, 2, 2, 64),
            (1500, 7, 2, 2, 2, 0, 0),
        );
        assert_eq!(wrong_kind.kind, 2);

        // Encode/decode trace equality with the feature firing on the first bit.
        let entries = [
            (1u32, 1500i32, 7u32, 4u32, 2u32, 2u32, 0u32, 0u32),
            (0, 1500, 7, 4, 2, 2, 0, 0),
        ];
        let trace = r9_roundtrip_trace(
            |m| *m = r9_r19_model(1, 1, 4, 2, 2, 64),
            &entries,
        );
        assert_eq!(trace.len(), 2);
        assert_eq!(trace[0], p64);
        assert_eq!(trace[0].inputs[12], 768);
    }

    fn r9_assert_fresh_weights(m: &Model) {
        assert_eq!(m.weights.len(), N_SETS * N_INPUTS);
        for s in 0..N_SETS {
            let row = &m.weights[s * N_INPUTS..(s + 1) * N_INPUTS];
            assert_eq!(row[0], 1 << 16, "row {s} input 0");
            assert_eq!(row[3], 8192, "row {s} input 3");
            for i in 0..N_INPUTS {
                if i != 0 && i != 3 {
                    assert_eq!(row[i], 0, "row {s} input {i}");
                }
            }
        }
        assert_eq!(m.shared, [[0; N_INPUTS]; 5]);
        assert_eq!(m.bias, [0; N_SETS]);
        assert_eq!(m.visits, [0; N_SETS]);
        assert_eq!(m.shares, [57344; 5]);
        assert_eq!(m.wide_share, [57344; 25]);
        assert_eq!(m.gain, [0; 32]);
        assert_eq!(m.r, 0);
    }

    #[test]
    fn round9_r21_five_way_unequal_gap_negative_k4() {
        let pbase = 2048;
        let pb = p_bucket(pbase);
        let mask = Model::new().counts[3].mask();
        let k4_idx = (mix_hash(mix_hash(5, 8), pb) as usize) & mask;
        let r21_term = -128_i64 << 16;

        // bit_pos 63 is outside the warmup gate; 64 fires.
        let mut on63 = Model::new();
        on63.bit_pos = 63;
        on63.z = 3;
        on63.gap = 2;
        r8_saturate(&mut on63.counts[3], k4_idx, false);
        r9_assert_fresh_weights(&on63);
        let p63 = on63.predict(pbase, 7, 4, 5, 8, 0, 0);
        assert_eq!(p63.inputs[4], -768);
        assert_eq!(p63.pr, 2048);
        r9_assert_fresh_weights(&on63);

        let mut on64 = Model::new();
        on64.bit_pos = 64;
        on64.z = 3;
        on64.gap = 2;
        r8_saturate(&mut on64.counts[3], k4_idx, false);
        r9_assert_fresh_weights(&on64);
        let p64 = on64.predict(pbase, 7, 4, 5, 8, 0, 0);
        assert_eq!(p64.inputs[4], -768);
        assert_eq!(
            p64.pr,
            squash((r21_term >> 16) as i32).clamp(1, 4095)
        );
        assert!(p64.pr < p63.pr);
        assert_eq!(p64.share, 57344);
        let h = hedge_prob(p64.share, p64.pr, p64.base_p);
        assert_eq!(p64.final_p, calibrate_prob(h, 12));
        assert_ne!(p64.final_p, h);
        r9_assert_fresh_weights(&on64);

        // Gate false: equal current/completed gap, non-negative k4 vote, neutral k4, wrong nsym, non-CDF kind.
        let mut equal = Model::new();
        equal.bit_pos = 64;
        equal.z = 2;
        equal.gap = 2;
        r8_saturate(&mut equal.counts[3], k4_idx, false);
        let peq = equal.predict(pbase, 7, 4, 5, 8, 0, 0);
        assert_eq!(peq.inputs[4], -768);
        assert_eq!(peq.pr, 2048);

        let mut pos = Model::new();
        pos.bit_pos = 64;
        pos.z = 3;
        pos.gap = 2;
        r8_saturate(&mut pos.counts[3], k4_idx, true);
        let ppos = pos.predict(pbase, 7, 4, 5, 8, 0, 0);
        assert_eq!(ppos.inputs[4], 768);
        assert_eq!(ppos.pr, 2048);

        let mut neutral = Model::new();
        neutral.bit_pos = 64;
        neutral.z = 3;
        neutral.gap = 2;
        let pn = neutral.predict(pbase, 7, 4, 5, 8, 0, 0);
        assert_eq!(pn.inputs[4], 0);
        assert_eq!(pn.pr, 2048);

        for nsym in [4u32, 6] {
            let idx = (mix_hash(mix_hash(nsym, 8), pb) as usize) & mask;
            let mut m64 = Model::new();
            m64.bit_pos = 64;
            m64.z = 3;
            m64.gap = 2;
            r8_saturate(&mut m64.counts[3], idx, false);
            let a64 = m64.predict(pbase, 7, 4, nsym, 8, 0, 0);
            assert!(a64.inputs[4] < 0);
            let mut m63 = Model::new();
            m63.bit_pos = 63;
            m63.z = 3;
            m63.gap = 2;
            r8_saturate(&mut m63.counts[3], idx, false);
            let a63 = m63.predict(pbase, 7, 4, nsym, 8, 0, 0);
            assert_eq!(a64, a63);
        }

        let kind2_idx = Model::new().predict(pbase, 7, 2, 5, 8, 0, 0).idxs[3];
        let mut k2_64 = Model::new();
        k2_64.bit_pos = 64;
        k2_64.z = 3;
        k2_64.gap = 2;
        r8_saturate(&mut k2_64.counts[3], kind2_idx, false);
        let pk2 = k2_64.predict(pbase, 7, 2, 5, 8, 0, 0);
        assert!(pk2.inputs[4] < 0);
        let mut k2_63 = Model::new();
        k2_63.bit_pos = 63;
        k2_63.z = 3;
        k2_63.gap = 2;
        r8_saturate(&mut k2_63.counts[3], kind2_idx, false);
        assert_eq!(pk2, k2_63.predict(pbase, 7, 2, 5, 8, 0, 0));

        // Encoder/decoder trace: bool bit advances bit_pos 63 -> 64, then the
        // five-way CDF with unequal gaps applies R21 at offset 64.
        let k4_after_bool = (mix_hash(mix_hash(5, 8), (pb << 5) | pb) as usize) & mask;
        let entries = [
            (0u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 4, 5, 8, 0, 0),
        ];
        let (bytes, decoded, trace) = run_configured_bits(
            |m| {
                m.bit_pos = 63;
                m.prev_pb = pb;
                m.z = 3;
                m.gap = 2;
                r8_saturate(&mut m.counts[3], k4_after_bool, false);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![0, 0]);
        assert_eq!(trace[0].pr, 2048);
        assert_eq!(trace[1].inputs[4], -768);
        assert_eq!(
            trace[1].pr,
            squash((r21_term >> 16) as i32).clamp(1, 4095)
        );
        assert_eq!(
            trace[1].final_p,
            calibrate_prob(hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p), 12)
        );
    }

    #[test]
    fn round9_r22_six_way_fourth_call_negative_run() {
        let pbase = 2048;
        let pb = p_bucket(pbase);
        let mask8 = Model::new().counts[RUN_COUNTER].mask();
        let run_idx = (mix_hash(0, pb) as usize) & mask8;
        let r22_term = 96_i64 << 16;

        let mut on63 = Model::new();
        on63.bit_pos = 63;
        on63.six = 3;
        r8_saturate(&mut on63.counts[RUN_COUNTER], run_idx, false);
        r9_assert_fresh_weights(&on63);
        let p63 = on63.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(p63.inputs[11], -768);
        assert_eq!(p63.pr, 2048);
        r9_assert_fresh_weights(&on63);

        let mut on64 = Model::new();
        on64.bit_pos = 64;
        on64.six = 3;
        r8_saturate(&mut on64.counts[RUN_COUNTER], run_idx, false);
        r9_assert_fresh_weights(&on64);
        let p64 = on64.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(p64.inputs[11], -768);
        assert_eq!(
            p64.pr,
            squash(((r22_term >> 16) as i32).clamp(-2047, 2047)).clamp(1, 4095)
        );
        assert!(p64.pr > p63.pr);
        assert_eq!(p64.share, 57344);
        let h = hedge_prob(p64.share, p64.pr, p64.base_p);
        assert_eq!(p64.final_p, h);
        r9_assert_fresh_weights(&on64);

        // Gate false: six != 3, wrong nsym, non-negative/neutral run vote, non-CDF kind.
        for six in [2u32, 4] {
            let mut m64 = Model::new();
            m64.bit_pos = 64;
            m64.six = six;
            r8_saturate(&mut m64.counts[RUN_COUNTER], run_idx, false);
            let a64 = m64.predict(pbase, 7, 4, 6, 0, 0, 0);
            assert_eq!(a64.inputs[11], -768);
            assert_eq!(a64.pr, 2048);
            let mut m63 = Model::new();
            m63.bit_pos = 63;
            m63.six = six;
            r8_saturate(&mut m63.counts[RUN_COUNTER], run_idx, false);
            assert_eq!(a64, m63.predict(pbase, 7, 4, 6, 0, 0, 0));
        }

        let mut pos = Model::new();
        pos.bit_pos = 64;
        pos.six = 3;
        r8_saturate(&mut pos.counts[RUN_COUNTER], run_idx, true);
        let ppos = pos.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(ppos.inputs[11], 768);
        assert_eq!(ppos.pr, 2048);

        let mut neutral = Model::new();
        neutral.bit_pos = 64;
        neutral.six = 3;
        let pn = neutral.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(pn.inputs[11], 0);
        assert_eq!(pn.pr, 2048);

        let mut wrong_nsym64 = Model::new();
        wrong_nsym64.bit_pos = 64;
        wrong_nsym64.six = 3;
        r8_saturate(&mut wrong_nsym64.counts[RUN_COUNTER], run_idx, false);
        let wn64 = wrong_nsym64.predict(pbase, 7, 4, 5, 0, 0, 0);
        assert_eq!(wn64.inputs[11], -768);
        let mut wrong_nsym63 = Model::new();
        wrong_nsym63.bit_pos = 63;
        wrong_nsym63.six = 3;
        r8_saturate(&mut wrong_nsym63.counts[RUN_COUNTER], run_idx, false);
        assert_eq!(wn64, wrong_nsym63.predict(pbase, 7, 4, 5, 0, 0, 0));

        let mut k2_64 = Model::new();
        k2_64.bit_pos = 64;
        k2_64.six = 3;
        let pk2 = k2_64.predict(pbase, 7, 2, 6, 0, 0, 0);
        let mut k2_63 = Model::new();
        k2_63.bit_pos = 63;
        k2_63.six = 3;
        assert_eq!(pk2, k2_63.predict(pbase, 7, 2, 6, 0, 0, 0));

        // Encoder/decoder trace: bool bit advances bit_pos 63 -> 64, then the
        // six-way CDF with six == 3 and negative run vote applies R22.
        let run_after_bool = (mix_hash(0, (pb << 5) | pb) as usize) & mask8;
        let entries = [
            (1u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 4, 6, 0, 0, 0),
        ];
        let (bytes, decoded, trace) = run_configured_bits(
            |m| {
                m.bit_pos = 63;
                m.six = 3;
                m.prev_pb = pb;
                r8_saturate(&mut m.counts[RUN_COUNTER], run_after_bool, false);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![1, 0]);
        assert_eq!(trace[0].pr, 2048);
        assert_eq!(trace[1].inputs[11], -768);
        assert_eq!(
            trace[1].pr,
            squash(((r22_term >> 16) as i32).clamp(-2047, 2047)).clamp(1, 4095)
        );
        assert_eq!(
            trace[1].final_p,
            hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p)
        );
    }

    #[test]
    fn round9_r23_six_way_high_extent_positive_r05() {
        let pbase = 2048;
        let pb = p_bucket(pbase);
        let mask_r05 = Model::new().counts[R05_COUNTER].mask();
        let r05_idx0 = (mix_hash(0, 0) as usize) & mask_r05;
        let base_r05 = 32768_i64 * 768;
        assert_eq!(base_r05 >> 16, 384);
        let r23_term = 96_i64 << 16;

        let mut on63 = Model::new();
        on63.bit_pos = 63;
        on63.scan_end = 384;
        r8_saturate(&mut on63.counts[R05_COUNTER], r05_idx0, true);
        r9_assert_fresh_weights(&on63);
        let p63 = on63.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(p63.inputs[18], 768);
        assert_eq!(
            p63.pr,
            squash((base_r05 >> 16) as i32).clamp(1, 4095)
        );
        r9_assert_fresh_weights(&on63);

        let mut on64 = Model::new();
        on64.bit_pos = 64;
        on64.scan_end = 384;
        r8_saturate(&mut on64.counts[R05_COUNTER], r05_idx0, true);
        r9_assert_fresh_weights(&on64);
        let p64 = on64.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(p64.inputs[18], 768);
        let expected_x = ((base_r05 + r23_term) >> 16) as i32;
        assert_eq!(expected_x, 480);
        assert_eq!(p64.pr, squash(expected_x).clamp(1, 4095));
        assert!(p64.pr > p63.pr);
        assert_eq!(p64.share, 57344);
        let h = hedge_prob(p64.share, p64.pr, p64.base_p);
        assert_eq!(p64.final_p, h);
        r9_assert_fresh_weights(&on64);

        // Gate false: end threshold 383, neutral/negative R05 vote, wrong nsym, non-CDF kind.
        let mut short64 = Model::new();
        short64.bit_pos = 64;
        short64.scan_end = 383;
        r8_saturate(&mut short64.counts[R05_COUNTER], r05_idx0, true);
        let ps64 = short64.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(ps64.inputs[18], 768);
        assert_eq!(ps64.pr, p63.pr);
        let mut short63 = Model::new();
        short63.bit_pos = 63;
        short63.scan_end = 383;
        r8_saturate(&mut short63.counts[R05_COUNTER], r05_idx0, true);
        assert_eq!(ps64, short63.predict(pbase, 7, 4, 6, 0, 0, 0));

        let mut neutral = Model::new();
        neutral.bit_pos = 64;
        neutral.scan_end = 384;
        let pn = neutral.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(pn.inputs[18], 0);
        assert_eq!(pn.pr, 2048);

        let mut neg = Model::new();
        neg.bit_pos = 64;
        neg.scan_end = 384;
        r8_saturate(&mut neg.counts[R05_COUNTER], r05_idx0, false);
        let pneg = neg.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(pneg.inputs[18], -768);
        assert_eq!(pneg.pr, squash(-384).clamp(1, 4095));
        let mut neg63 = Model::new();
        neg63.bit_pos = 63;
        neg63.scan_end = 384;
        r8_saturate(&mut neg63.counts[R05_COUNTER], r05_idx0, false);
        assert_eq!(pneg, neg63.predict(pbase, 7, 4, 6, 0, 0, 0));

        let mut wrong_nsym64 = Model::new();
        wrong_nsym64.bit_pos = 64;
        wrong_nsym64.scan_end = 384;
        r8_saturate(&mut wrong_nsym64.counts[R05_COUNTER], r05_idx0, true);
        let wn64 = wrong_nsym64.predict(pbase, 7, 4, 5, 0, 0, 0);
        assert_eq!(wn64.inputs[18], 0);
        let mut wrong_nsym63 = Model::new();
        wrong_nsym63.bit_pos = 63;
        wrong_nsym63.scan_end = 384;
        r8_saturate(&mut wrong_nsym63.counts[R05_COUNTER], r05_idx0, true);
        assert_eq!(wn64, wrong_nsym63.predict(pbase, 7, 4, 5, 0, 0, 0));

        let mut k2_64 = Model::new();
        k2_64.bit_pos = 64;
        k2_64.scan_end = 384;
        let pk2 = k2_64.predict(pbase, 7, 2, 6, 0, 0, 0);
        let mut k2_63 = Model::new();
        k2_63.bit_pos = 63;
        k2_63.scan_end = 384;
        assert_eq!(pk2, k2_63.predict(pbase, 7, 2, 6, 0, 0, 0));

        // Overlap: R22 (six==3, negative run) and R23 (end>=384, positive R05)
        // stack additively on top of the existing R05 seed.
        let mask_run = Model::new().counts[RUN_COUNTER].mask();
        let run_idx0 = (mix_hash(0, pb) as usize) & mask_run;
        let r05_idx3 = (mix_hash(3, 0) as usize) & mask_r05;

        let mut both = Model::new();
        both.bit_pos = 64;
        both.six = 3;
        both.scan_end = 384;
        r8_saturate(&mut both.counts[RUN_COUNTER], run_idx0, false);
        r8_saturate(&mut both.counts[R05_COUNTER], r05_idx3, true);
        let pboth = both.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(pboth.inputs[11], -768);
        assert_eq!(pboth.inputs[18], 768);
        assert_eq!(pboth.pr, squash((384 + 96 + 96) as i32).clamp(1, 4095));

        let mut r22_only = Model::new();
        r22_only.bit_pos = 64;
        r22_only.six = 3;
        r22_only.scan_end = 383;
        r8_saturate(&mut r22_only.counts[RUN_COUNTER], run_idx0, false);
        r8_saturate(&mut r22_only.counts[R05_COUNTER], r05_idx3, true);
        let p22 = r22_only.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(p22.pr, squash((384 + 96) as i32).clamp(1, 4095));

        let mut r23_only = Model::new();
        r23_only.bit_pos = 64;
        r23_only.six = 0;
        r23_only.scan_end = 384;
        r8_saturate(&mut r23_only.counts[R05_COUNTER], r05_idx0, true);
        let p23 = r23_only.predict(pbase, 7, 4, 6, 0, 0, 0);
        assert_eq!(p23.pr, squash((384 + 96) as i32).clamp(1, 4095));
        assert_ne!(pboth.pr, p22.pr);

        // Encoder/decoder trace: bool bit advances bit_pos 63 -> 64, then R23 fires.
        let entries = [
            (0u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 4, 6, 0, 0, 0),
        ];
        let (bytes, decoded, trace) = run_configured_bits(
            |m| {
                m.bit_pos = 63;
                m.scan_end = 384;
                r8_saturate(&mut m.counts[R05_COUNTER], r05_idx0, true);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![0, 0]);
        assert_eq!(trace[0].pr, 2048);
        assert_eq!(trace[1].inputs[18], 768);
        assert_eq!(trace[1].pr, squash(480).clamp(1, 4095));
        assert_eq!(
            trace[1].final_p,
            hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p)
        );

        // Same trace with R22+R23 overlapping sums to +192.
        let run_after_bool = (mix_hash(0, (pb << 5) | pb) as usize) & mask_run;
        let (bytes2, decoded2, trace2) = run_configured_bits(
            |m| {
                m.bit_pos = 63;
                m.six = 3;
                m.scan_end = 384;
                m.prev_pb = pb;
                r8_saturate(&mut m.counts[RUN_COUNTER], run_after_bool, false);
                r8_saturate(&mut m.counts[R05_COUNTER], r05_idx3, true);
            },
            &entries,
        );
        assert!(!bytes2.is_empty());
        assert_eq!(decoded2, vec![0, 0]);
        assert_eq!(trace2[0].pr, 2048);
        assert_eq!(trace2[1].inputs[11], -768);
        assert_eq!(trace2[1].inputs[18], 768);
        assert_eq!(trace2[1].pr, squash(576).clamp(1, 4095));
        assert_eq!(
            trace2[1].final_p,
            hedge_prob(trace2[1].share, trace2[1].pr, trace2[1].base_p)
        );
    }

    #[test]
    fn round9_r24_seven_way_event_one_negative_k5() {
        let pbase = 2048;
        let mask5 = Model::new().counts[4].mask();
        let k5_idx = (mix_hash(0, 0) as usize) & mask5;
        let r24_term = -96_i64 << 16;
        let base_dot_for = |v: i64| {
            let shape_dot = 8192_i64 * v;
            shape_dot + 8192_i64 * (shape_dot >> 16)
        };
        assert_eq!(base_dot_for(-768) >> 16, -108);
        assert_eq!((base_dot_for(-768) + r24_term) >> 16, -204);

        let mut on63 = Model::new();
        on63.bit_pos = 63;
        on63.ev = 1;
        r8_saturate(&mut on63.counts[4], k5_idx, false);
        r9_assert_fresh_weights(&on63);
        let p63 = on63.predict(pbase, 7, 4, 7, 0, 0, 0);
        assert_eq!(p63.inputs[5], -768);
        assert_eq!(
            p63.pr,
            squash(((base_dot_for(-768)) >> 16) as i32).clamp(1, 4095)
        );
        r9_assert_fresh_weights(&on63);

        let mut on64 = Model::new();
        on64.bit_pos = 64;
        on64.ev = 1;
        r8_saturate(&mut on64.counts[4], k5_idx, false);
        r9_assert_fresh_weights(&on64);
        let p64 = on64.predict(pbase, 7, 4, 7, 0, 0, 0);
        assert_eq!(p64.inputs[5], -768);
        assert_eq!(
            p64.pr,
            squash(((base_dot_for(-768) + r24_term) >> 16) as i32).clamp(1, 4095)
        );
        assert!(p64.pr < p63.pr);
        assert_eq!(p64.share, 57344);
        let h = hedge_prob(p64.share, p64.pr, p64.base_p);
        assert_eq!(p64.final_p, h);
        r9_assert_fresh_weights(&on64);

        // Gate false: ev low nibble != 1 (including bitmask edge 0x10/0x11),
        // non-negative/neutral k5 vote, wrong nsym, non-CDF kind.
        let mut ev11 = Model::new();
        ev11.bit_pos = 64;
        ev11.ev = 0x11;
        r8_saturate(&mut ev11.counts[4], k5_idx, false);
        let p11 = ev11.predict(pbase, 7, 4, 7, 0, 0, 0);
        assert_eq!(p11.pr, p64.pr);

        for ev in [0u32, 2, 0x10] {
            let mut m64 = Model::new();
            m64.bit_pos = 64;
            m64.ev = ev;
            r8_saturate(&mut m64.counts[4], k5_idx, false);
            let a64 = m64.predict(pbase, 7, 4, 7, 0, 0, 0);
            assert_eq!(a64.inputs[5], -768);
            assert_eq!(
                a64.pr,
                squash((base_dot_for(-768) >> 16) as i32).clamp(1, 4095)
            );
            let mut m63 = Model::new();
            m63.bit_pos = 63;
            m63.ev = ev;
            r8_saturate(&mut m63.counts[4], k5_idx, false);
            assert_eq!(a64, m63.predict(pbase, 7, 4, 7, 0, 0, 0));
        }

        let mut pos = Model::new();
        pos.bit_pos = 64;
        pos.ev = 1;
        r8_saturate(&mut pos.counts[4], k5_idx, true);
        let ppos = pos.predict(pbase, 7, 4, 7, 0, 0, 0);
        assert_eq!(ppos.inputs[5], 768);
        assert_eq!(
            ppos.pr,
            squash((base_dot_for(768) >> 16) as i32).clamp(1, 4095)
        );
        let mut pos63 = Model::new();
        pos63.bit_pos = 63;
        pos63.ev = 1;
        r8_saturate(&mut pos63.counts[4], k5_idx, true);
        assert_eq!(ppos, pos63.predict(pbase, 7, 4, 7, 0, 0, 0));

        let mut neutral = Model::new();
        neutral.bit_pos = 64;
        neutral.ev = 1;
        let pn = neutral.predict(pbase, 7, 4, 7, 0, 0, 0);
        assert_eq!(pn.inputs[5], 0);
        assert_eq!(pn.pr, 2048);

        for nsym in [6u32, 8] {
            let mut m64 = Model::new();
            m64.bit_pos = 64;
            m64.ev = 1;
            r8_saturate(&mut m64.counts[4], k5_idx, false);
            let a64 = m64.predict(pbase, 7, 4, nsym, 0, 0, 0);
            assert_eq!(a64.inputs[5], -768);
            let mut m63 = Model::new();
            m63.bit_pos = 63;
            m63.ev = 1;
            r8_saturate(&mut m63.counts[4], k5_idx, false);
            assert_eq!(a64, m63.predict(pbase, 7, 4, nsym, 0, 0, 0));
        }

        let mut kind2_64 = Model::new();
        kind2_64.bit_pos = 64;
        kind2_64.ev = 1;
        let pk2 = kind2_64.predict(pbase, 7, 2, 7, 0, 0, 0);
        let mut kind2_63 = Model::new();
        kind2_63.bit_pos = 63;
        kind2_63.ev = 1;
        assert_eq!(pk2, kind2_63.predict(pbase, 7, 2, 7, 0, 0, 0));

        // Encoder/decoder trace: bool bit 1 advances bit_pos 63 -> 64 and
        // sets ev low nibble to 1; the seven-way CDF then applies R24.
        let bool_k5 = (mix_hash(p_bucket(pbase), 0) as usize) & mask5;
        assert_ne!(bool_k5, k5_idx);
        let entries = [
            (1u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 4, 7, 0, 0, 0),
        ];
        let (bytes, decoded, trace) = run_configured_bits(
            |m| {
                m.bit_pos = 63;
                m.ev = 0;
                m.prev_pb = p_bucket(pbase);
                r8_saturate(&mut m.counts[4], k5_idx, false);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![1, 0]);
        assert_eq!(trace[0].pr, 2048);
        assert_eq!(trace[1].inputs[5], -768);
        assert_eq!(
            trace[1].pr,
            squash(((base_dot_for(-768) + r24_term) >> 16) as i32).clamp(1, 4095)
        );
        assert_eq!(
            trace[1].final_p,
            hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p)
        );
    }

    #[test]
    fn round9_r25_eight_way_event_six_negative_k6() {
        let pbase = 2048;
        let mask6 = Model::new().counts[5].mask();
        let k6_idx = (mix_hash(7, 0) as usize) & mask6;
        let r25_term = 288_i64 << 16;

        let mut on63 = Model::new();
        on63.bit_pos = 63;
        on63.ev = 6;
        r8_saturate(&mut on63.counts[5], k6_idx, false);
        r9_assert_fresh_weights(&on63);
        let p63 = on63.predict(pbase, 7, 4, 8, 0, 0, 0);
        assert_eq!(p63.inputs[6], -768);
        assert_eq!(p63.pr, 2048);
        r9_assert_fresh_weights(&on63);

        let mut on64 = Model::new();
        on64.bit_pos = 64;
        on64.ev = 6;
        r8_saturate(&mut on64.counts[5], k6_idx, false);
        r9_assert_fresh_weights(&on64);
        let p64 = on64.predict(pbase, 7, 4, 8, 0, 0, 0);
        assert_eq!(p64.inputs[6], -768);
        assert_eq!(
            p64.pr,
            squash(((r25_term >> 16) as i32).clamp(-2047, 2047)).clamp(1, 4095)
        );
        assert!(p64.pr > p63.pr);
        assert_eq!(p64.share, 57344);
        let h = hedge_prob(p64.share, p64.pr, p64.base_p);
        assert_eq!(p64.final_p, h);
        r9_assert_fresh_weights(&on64);

        // Gate false: ev low nibble != 6 (including bitmask edge 0x15/0x16),
        // non-negative/neutral k6 vote, wrong nsym, non-CDF kind.
        let mut ev16 = Model::new();
        ev16.bit_pos = 64;
        ev16.ev = 0x16;
        r8_saturate(&mut ev16.counts[5], k6_idx, false);
        let p16 = ev16.predict(pbase, 7, 4, 8, 0, 0, 0);
        assert_eq!(p16.pr, p64.pr);

        for ev in [0u32, 7, 0x15] {
            let mut m64 = Model::new();
            m64.bit_pos = 64;
            m64.ev = ev;
            r8_saturate(&mut m64.counts[5], k6_idx, false);
            let a64 = m64.predict(pbase, 7, 4, 8, 0, 0, 0);
            assert_eq!(a64.inputs[6], -768);
            assert_eq!(a64.pr, 2048);
            let mut m63 = Model::new();
            m63.bit_pos = 63;
            m63.ev = ev;
            r8_saturate(&mut m63.counts[5], k6_idx, false);
            assert_eq!(a64, m63.predict(pbase, 7, 4, 8, 0, 0, 0));
        }

        let mut pos = Model::new();
        pos.bit_pos = 64;
        pos.ev = 6;
        r8_saturate(&mut pos.counts[5], k6_idx, true);
        let ppos = pos.predict(pbase, 7, 4, 8, 0, 0, 0);
        assert_eq!(ppos.inputs[6], 768);
        assert_eq!(ppos.pr, 2048);
        let mut pos63 = Model::new();
        pos63.bit_pos = 63;
        pos63.ev = 6;
        r8_saturate(&mut pos63.counts[5], k6_idx, true);
        assert_eq!(ppos, pos63.predict(pbase, 7, 4, 8, 0, 0, 0));

        let mut neutral = Model::new();
        neutral.bit_pos = 64;
        neutral.ev = 6;
        let pn = neutral.predict(pbase, 7, 4, 8, 0, 0, 0);
        assert_eq!(pn.inputs[6], 0);
        assert_eq!(pn.pr, 2048);

        for nsym in [6u32, 7] {
            let mut m64 = Model::new();
            m64.bit_pos = 64;
            m64.ev = 6;
            r8_saturate(&mut m64.counts[5], k6_idx, false);
            let a64 = m64.predict(pbase, 7, 4, nsym, 0, 0, 0);
            assert_eq!(a64.inputs[6], -768);
            let mut m63 = Model::new();
            m63.bit_pos = 63;
            m63.ev = 6;
            r8_saturate(&mut m63.counts[5], k6_idx, false);
            assert_eq!(a64, m63.predict(pbase, 7, 4, nsym, 0, 0, 0));
        }

        let mut kind2_64 = Model::new();
        kind2_64.bit_pos = 64;
        kind2_64.ev = 6;
        r8_saturate(&mut kind2_64.counts[5], k6_idx, false);
        let pk2 = kind2_64.predict(pbase, 7, 2, 8, 0, 0, 0);
        assert_eq!(pk2.inputs[6], -768);
        let mut kind2_63 = Model::new();
        kind2_63.bit_pos = 63;
        kind2_63.ev = 6;
        r8_saturate(&mut kind2_63.counts[5], k6_idx, false);
        assert_eq!(pk2, kind2_63.predict(pbase, 7, 2, 8, 0, 0, 0));

        // Encoder/decoder trace: unary bit 0 advances bit_pos 63 -> 64 and
        // sets ev low nibble to 6; the eight-way CDF then applies R25.
        let unary_k6 = (mix_hash(9, 0) as usize) & mask6;
        assert_ne!(unary_k6, k6_idx);
        let cdf_k5 = (mix_hash(0, 0) as usize) & Model::new().counts[4].mask();
        let unary_k5 = (mix_hash(mix_hash(9, 0), p_bucket(pbase)) as usize)
            & Model::new().counts[4].mask();
        assert_ne!(unary_k5, cdf_k5);
        let entries = [
            (0u32, 2048i32, 9u32, 3u32, 4u32, 0u32, 0u32, 0u32),
            (0, 2048, 7, 4, 8, 0, 0, 0),
        ];
        let (bytes, decoded, trace) = run_configured_bits(
            |m| {
                m.bit_pos = 63;
                m.ev = 0;
                r8_saturate(&mut m.counts[5], k6_idx, false);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![0, 0]);
        assert_eq!(trace[0].pr, squash(128));
        assert_eq!(trace[1].inputs[6], -768);
        assert_eq!(
            trace[1].pr,
            squash(((r25_term >> 16) as i32).clamp(-2047, 2047)).clamp(1, 4095)
        );
        assert_eq!(
            trace[1].final_p,
            hedge_prob(trace[1].share, trace[1].pr, trace[1].base_p)
        );
    }

    fn r10_root_predict(m: &mut Model, pbase: i32, shape: u32) -> Prediction {
        m.predict(pbase, 7, 4, 4, 0x10004, 0, shape)
    }

    fn r10_codec_pair<F: Fn(&mut Model)>(
        cfg: F,
        entries: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) -> (Vec<u8>, Vec<Prediction>, Vec<i16>) {
        let mut em = Model::new();
        cfg(&mut em);
        let mut es = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            es.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let etrace = es.model.trace.clone();
        let espa = es.model.sparse.clone();
        let bytes = es.enc.finish();
        let mut dm = Model::new();
        cfg(&mut dm);
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: dm };
        for (ei, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            let got = ds.code_bit(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(got, bit, "sparse codec entry {ei}");
        }
        assert_eq!(etrace, ds.model.trace, "sparse codec prediction traces differ");
        assert_eq!(espa, ds.model.sparse, "sparse codec states differ");
        (bytes, etrace, espa)
    }

    fn r10_check_common<F: Fn(&mut Model), I: Fn(&Model, u32) -> usize>(
        name: &str,
        bank: usize,
        cfg: F,
        idx_of: I,
        shape: u32,
    ) {
        let make = || {
            let mut m = Model::new();
            cfg(&mut m);
            m
        };
        let idx_of_model = |m: &Model| idx_of(m, shape);

        // Fresh model: zero correction, masks/sizes, active and inactive live slots.
        let mut fresh = make();
        assert_eq!(fresh.sparse.len(), 25 * 4096, "{name} sparse size");
        assert!(fresh.sparse.iter().all(|&w| w == 0), "{name} sparse starts zero");
        assert_eq!(fresh.live, [u32::MAX; 5], "{name} live starts clear");
        let idx = idx_of_model(&fresh);
        assert!(idx >= bank * 4096 && idx < (bank + 1) * 4096, "{name} bank range");
        let p0 = r10_root_predict(&mut fresh, 2048, shape);
        assert_eq!(p0.kind, 4, "{name} kind");
        assert_eq!(fresh.live[bank], idx as u32, "{name} live slot");
        for j in 0..5 {
            if fresh.live[j] != u32::MAX {
                let i = fresh.live[j] as usize;
                assert!(i >= j * 4096 && i < (j + 1) * 4096, "{name} bank {j} bounds");
            }
        }
        assert_eq!(fresh.sparse[idx], 0);
        let mut unrelated = make();
        unrelated.sparse[24 * 4096 + 17] = 123;
        assert_eq!(
            r10_root_predict(&mut unrelated, 2048, shape),
            p0,
            "{name} unrelated bank must not contribute"
        );

        // Soft threshold: +/-96 contributes zero, +/-97 contributes one logit unit.
        let mut thr_base = make();
        let p0t = r10_root_predict(&mut thr_base, 1234, shape);
        for w in [96i16, -96] {
            let mut m = make();
            m.sparse[idx] = w;
            assert_eq!(r10_root_predict(&mut m, 1234, shape), p0t, "{name} threshold {w}");
        }
        for w in [97i16, -97] {
            let mut m = make();
            m.sparse[idx] = w;
            let p = r10_root_predict(&mut m, 1234, shape);
            let mut refm = make();
            refm.bias[p0t.sel] = (256 * w as i32) / 97;
            assert_eq!(p, r10_root_predict(&mut refm, 1234, shape), "{name} threshold {w}");
            assert_ne!(p.pr, p0t.pr, "{name} threshold {w} must move pr");
            if w > 0 {
                assert!(p.pr > p0t.pr, "{name} positive threshold direction");
            } else {
                assert!(p.pr < p0t.pr, "{name} negative threshold direction");
            }
        }

        // One positive and one negative update from zero match rounddiv err/256.
        let err_pos = 4096 - p0.pr as i64;
        let mut mp = make();
        let pp = r10_root_predict(&mut mp, 2048, shape);
        assert_eq!(pp, p0);
        let livep = mp.live;
        let before = mp.sparse.clone();
        mp.update(1, &pp);
        let want_pos = rounddiv(err_pos, 256).clamp(-512, 512) as i16;
        assert_eq!(mp.sparse[idx], want_pos, "{name} positive update");
        for (i, &old) in before.iter().enumerate() {
            if mp.sparse[i] != old {
                assert!(
                    livep.iter().any(|&l| l != u32::MAX && l as usize == i),
                    "{name} unexpected sparse write at {i}"
                );
            }
        }
        assert_eq!(mp.live[bank], idx as u32, "{name} live retains pending bank");
        assert_eq!(mp.sparse[24 * 4096 + 17], 0, "{name} isolation sentinel");

        let err_neg = -(p0.pr as i64);
        let mut mn = make();
        let pn = r10_root_predict(&mut mn, 2048, shape);
        mn.update(0, &pn);
        let want_neg = rounddiv(err_neg, 256).clamp(-512, 512) as i16;
        assert_eq!(mn.sparse[idx], want_neg, "{name} negative update");
        assert!(want_neg < 0, "{name} negative update sign");

        // Repeated key: same slot is reused and accumulates with decay.
        let mut mr = make();
        let pr0 = r10_root_predict(&mut mr, 2048, shape);
        mr.update(1, &pr0);
        let w1 = mr.sparse[idx];
        assert_eq!(w1, want_pos);
        let pr1 = r10_root_predict(&mut mr, 2048, shape);
        assert_eq!(mr.live[bank], idx as u32, "{name} repeated key index");
        assert_eq!(mr.sparse[idx], w1);
        let err2 = 4096 - pr1.pr as i64;
        mr.update(1, &pr1);
        let raw2 = i64::from(w1) + rounddiv(err2, 256) - i64::from(w1) / 128;
        assert_eq!(
            mr.sparse[idx],
            raw2.clamp(-512, 512) as i16,
            "{name} repeated key update"
        );

        // Decay term /128 with a non-clamped value.
        let mut md = make();
        md.sparse[idx] = 155;
        let pd = r10_root_predict(&mut md, 2048, shape);
        let errd = 4096 - pd.pr as i64;
        md.update(1, &pd);
        let rawd = 155i64 + rounddiv(errd, 256) - 155i64 / 128;
        assert_eq!(md.sparse[idx], rawd.clamp(-512, 512) as i16, "{name} decay update");
        assert_ne!(
            md.sparse[idx],
            (155i64 + rounddiv(errd, 256)).clamp(-512, 512) as i16,
            "{name} decay subtracts w/128"
        );

        // Positive and negative saturation clamps at +/-512.
        let mut ms = make();
        ms.sparse[idx] = 512;
        let ps = r10_root_predict(&mut ms, 1, shape);
        let rawsp = 512i64 + rounddiv(4096 - ps.pr as i64, 256) - 512i64 / 128;
        assert!(rawsp > 512, "{name} positive saturation precondition {rawsp}");
        ms.update(1, &ps);
        assert_eq!(ms.sparse[idx], 512, "{name} positive saturation");

        let mut mns = make();
        mns.sparse[idx] = -512;
        let pns = r10_root_predict(&mut mns, 4095, shape);
        let rawsn = -512i64 + rounddiv(-(pns.pr as i64), 256) - (-512i64) / 128;
        assert!(rawsn < -512, "{name} negative saturation precondition {rawsn}");
        mns.update(0, &pns);
        assert_eq!(mns.sparse[idx], -512, "{name} negative saturation");

        // Extension roots are off for root banks (other accepted sparse banks may run).
        let mut ext = make();
        ext.scan_ext = true;
        let pext = r10_root_predict(&mut ext, 2048, shape);
        assert!(
            !ext.live.iter().any(|&v| v != u32::MAX && (v as usize) / 4096 == bank),
            "{name} ext root bank inactive"
        );
        let snap = ext.sparse.clone();
        ext.update(1, &pext);
        assert_eq!(
            &ext.sparse[bank * 4096..(bank + 1) * 4096],
            &snap[bank * 4096..(bank + 1) * 4096],
            "{name} ext leaves root bank unchanged"
        );

        let mut off = Model::new();
        let poff = off.predict(2048, 7, 4, 4, 0x10004, 0, shape);
        assert!(
            !off.live.iter().any(|&v| v != u32::MAX && (v as usize) / 4096 == bank),
            "{name} inactive root bank inactive"
        );
        off.update(1, &poff);
        assert!(
            off.sparse[bank * 4096..(bank + 1) * 4096].iter().all(|&w| w == 0),
            "{name} inactive root bank unchanged"
        );

        // A root prediction followed by update retains the pending live bank.
        let mut clr = make();
        let pclr = r10_root_predict(&mut clr, 2048, shape);
        assert_ne!(clr.live[bank], u32::MAX);
        clr.update(1, &pclr);
        assert_ne!(clr.live[bank], u32::MAX, "{name} live retains pending bank");

        // Encoder/decoder trace and sparse state equality, including a bypass bit.
        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, shape),
            (0, 2048, 7, 4, 4, 0x10004, 0, shape),
            (1, 2048, 9, 1, 1, 0, 0, 0),
            (1, 2048, 7, 4, 4, 0x10004, 0, shape),
        ];
        let (bytes, trace, sparse) = r10_codec_pair(&cfg, &entries);
        assert!(!bytes.is_empty(), "{name} codec bytes");
        assert_eq!(trace.len(), entries.len());
        assert!(
            sparse[bank * 4096..(bank + 1) * 4096].iter().any(|&w| w != 0),
            "{name} codec updates bank"
        );
    }

    fn r10_r01_idx(m: &Model) -> usize {
        let r = scan_r(m.scan_end, m.scan_i);
        (mix_hash(r, (m.scan_len as u32).min(7)) as usize) & 4095
    }

    #[test]
    fn round10_r01_active_root_bank0() {
        let cfg = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 5;
            m.scan_i = 0;
            m.scan_len = 3;
            m.tc = 2;
        };
        r10_check_common(
            "R01",
            0,
            cfg,
            |m, _shape| r10_r01_idx(m),
            0x1230,
        );
    }

    fn r10_r03_idx(m: &Model) -> usize {
        let r = scan_r(m.scan_end, m.scan_i);
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let (x, y) = (u32::from(x8), u32::from(y8));
        let near = u32::from(m.at[r as usize] & 3);
        2 * 4096 + ((mix_hash(x + 32 * y, near) as usize) & 4095)
    }

    #[test]
    fn round10_r03_active_root_bank2() {
        let cfg = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 5;
            m.scan_i = 0;
            m.scan_len = 3;
            m.tc = 2;
            m.at[5] = 3;
        };
        r10_check_common(
            "R03",
            2,
            cfg,
            |m, _shape| r10_r03_idx(m),
            0x1230,
        );
    }

    fn r10_r05_idx(m: &Model, shape: u32) -> usize {
        let r = scan_r(m.scan_end, m.scan_i);
        4 * 4096 + ((mix_hash(r, (shape >> 4) & 255) as usize) & 4095)
    }

    #[test]
    fn round10_r05_active_root_bank4() {
        let cfg = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 5;
            m.scan_i = 0;
            m.scan_len = 3;
            m.tc = 2;
        };
        r10_check_common(
            "R05",
            4,
            cfg,
            |m, shape| r10_r05_idx(m, shape),
            0x1230,
        );
    }

    fn r10_w2_make() -> Model {
        let mut m = r9_active_scan(0, 100, 10);
        m.scan_len = 4;
        m.tc = 2;
        m.level = 3;
        m.at[90] = 2;
        m.plane = [1u8; 1024];
        m
    }

    fn r10_w2_idx(m: &Model, j: usize, node: u32, shape: u32) -> usize {
        let r = scan_r(m.scan_end, m.scan_i);
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let x = u32::from(x8);
        let y = u32::from(y8);
        let band = (x + y) >> 2;
        let dens = (16 * m.scan_len as u32 / (m.scan_i.min(1024) + 1)).min(16);
        let near = u32::from(m.at[r as usize] & 3);
        let edge = 2 * x.min(y).min(7) + u32::from(x > y);
        let geo_mass = scan_mass(&m.plane, x, y);
        let t = node | ((m.scan_ext as u32) << 17);
        let b = match j {
            5 => band * 16 + geo_mass.min(15),
            6 => 8 * dens + m.tc,
            7 => 32 * near + edge,
            8 => shape & 255,
            9 => (m.scan_i.min(15) << 3) | m.level as u32,
            _ => panic!("invalid sparse bank"),
        };
        j * 4096 + (mix_hash(t, b) as usize & 4095)
    }

    fn r10_w2_expected_pr(m: &Model, p: &Prediction, k: i64, pbase: i32) -> i32 {
        let base_dot = r9_base_dot(m, p, pbase);
        squash(((base_dot + 57344_i64 * k) >> 16) as i32).clamp(1, 4095)
    }

    fn r10_w2_k(w: i64) -> i64 {
        w.signum() * (w.abs() - 96).max(0)
    }

    type R10Entry = (u32, i32, u32, u32, u32, u32, u32, u32);

    fn r10_w2_codec<F: Fn(&mut Model)>(
        configure: F,
        entries: &[R10Entry],
    ) -> (Vec<u32>, Vec<Prediction>, Vec<i16>, [u32; 5]) {
        let mut enc_model = Model::new();
        configure(&mut enc_model);
        let mut enc_state = EncState { enc: BitEncoder::new(), model: enc_model };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            enc_state.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let enc_trace = enc_state.model.trace.clone();
        let enc_sparse = enc_state.model.sparse.clone();
        let enc_live = enc_state.model.live;
        let bytes = enc_state.enc.finish();

        let mut dec_model = Model::new();
        configure(&mut dec_model);
        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: dec_model };
        let mut decoded = Vec::with_capacity(entries.len());
        for &(_, pbase, site, kind, nsym, node, tag, shape) in entries {
            decoded.push(dec_state.code_bit(pbase, site, kind, nsym, node, tag, shape));
        }
        assert_eq!(enc_trace, dec_state.model.trace, "prediction traces differ");
        assert_eq!(enc_sparse, dec_state.model.sparse, "sparse banks differ");
        assert_eq!(enc_live, dec_state.model.live, "live slots differ");
        (decoded, enc_trace, enc_sparse, enc_live)
    }

    fn r10_w2_check_bank(j: usize, node: u32, shape: u32) {
        let idx = r10_w2_idx(&r10_w2_make(), j, node, shape);
        assert_eq!(idx / 4096, j);
        assert!(idx % 4096 < 4096);

        // Fresh zero sparse correction and live slot placement.
        let mut fresh = r10_w2_make();
        let p0 = fresh.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(p0.pr, r10_w2_expected_pr(&fresh, &p0, 0, 2048));
        assert_eq!(fresh.sparse[idx], 0);
        assert_eq!(fresh.live[j % 5], idx as u32);
        for s in 0..5 {
            if s != j % 5 {
                assert_eq!(fresh.live[s], u32::MAX);
            }
        }

        // Soft threshold boundaries: ±96 silent, ±97 one signed logit.
        let mut base_m = r10_w2_make();
        base_m.bias = [100; N_SETS];
        let base_pr = base_m.predict(2048, 7, 4, 4, node, 55, shape).pr;
        for &(w, k) in &[(96i16, 0i64), (-96, 0), (97, 1), (-97, -1)] {
            let mut m = r10_w2_make();
            m.bias = [100; N_SETS];
            m.sparse[idx] = w;
            let p = m.predict(2048, 7, 4, 4, node, 55, shape);
            assert_eq!(p.pr, r10_w2_expected_pr(&m, &p, k, 2048), "w={w}");
            if k == 0 {
                assert_eq!(p.pr, base_pr);
            } else {
                assert_ne!(p.pr, base_pr);
            }
        }

        // One-step positive and negative updates use rounddiv(err, 256).
        let mut mp = r10_w2_make();
        let pp = mp.predict(2048, 7, 4, 4, node, 55, shape);
        let errp = 4096 - pp.pr as i64;
        mp.update(1, &pp);
        assert_eq!(mp.sparse[idx] as i64, rounddiv(errp, 256));
        assert!(mp.sparse[idx] > 0);
        let mut mn = r10_w2_make();
        let pn = mn.predict(2048, 7, 4, 4, node, 55, shape);
        let errn = -(pn.pr as i64);
        mn.update(0, &pn);
        assert_eq!(mn.sparse[idx] as i64, rounddiv(errn, 256));
        assert!(mn.sparse[idx] < 0);

        // Repeated prediction on same key leaves one pending slot; one update.
        let mut mr = r10_w2_make();
        let pa = mr.predict(2048, 7, 4, 4, node, 55, shape);
        let pb = mr.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(pa, pb);
        assert_eq!(mr.live[j % 5], idx as u32);
        mr.update(1, &pa);
        assert_eq!(mr.sparse[idx] as i64, rounddiv(4096 - pa.pr as i64, 256));
        let pc = mr.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(
            pc.pr,
            r10_w2_expected_pr(&mr, &pc, r10_w2_k(i64::from(mr.sparse[idx])), 2048)
        );

        // Saturation clamp ±512 and decay/128 with zero delta.
        let mut ms = r10_w2_make();
        let ps = ms.predict(2048, 7, 4, 4, node, 55, shape);
        for _ in 0..2000 {
            ms.update(1, &ps);
        }
        assert_eq!(ms.sparse[idx], 512);
        let mut msn = r10_w2_make();
        let psn = msn.predict(2048, 7, 4, 4, node, 55, shape);
        for _ in 0..2000 {
            msn.update(0, &psn);
        }
        assert_eq!(msn.sparse[idx], -512);
        let mut md = r10_w2_make();
        md.sparse[idx] = 128;
        let mut pd = md.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(pd.pr, r10_w2_expected_pr(&md, &pd, 32, 2048));
        pd.pr = 4095;
        md.update(1, &pd);
        assert_eq!(md.sparse[idx], 127);
        let mut mdn = r10_w2_make();
        mdn.sparse[idx] = -128;
        let mut pdn = mdn.predict(2048, 7, 4, 4, node, 55, shape);
        pdn.pr = 1;
        mdn.update(0, &pdn);
        assert_eq!(mdn.sparse[idx], -127);

        // Cross-bank isolation: foreign bank cell stays untouched.
        let mut mi = r10_w2_make();
        let foreign_bank = if j == 5 { 6 } else { 5 };
        let foreign = foreign_bank * 4096 + 17;
        mi.sparse[foreign] = 500;
        let pi = mi.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(pi.pr, p0.pr);
        assert_eq!(mi.live[j % 5], idx as u32);
        let before = mi.sparse.clone();
        mi.update(1, &pi);
        assert_eq!(mi.sparse[foreign], 500);
        for (k, (&a, &b)) in before.iter().zip(&mi.sparse).enumerate() {
            if k == idx {
                assert_eq!(b as i64, rounddiv(4096 - pi.pr as i64, 256));
            } else {
                assert_eq!(a, b, "unexpected sparse change at {k}");
            }
        }

        // Inactive CDF prediction clears the active bank (other sparse banks may run).
        let mut mc = r10_w2_make();
        let pca = mc.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(mc.live[j % 5], idx as u32);
        mc.scan_active = false;
        let pci = mc.predict(2048, 7, 4, 4, node, 55, shape);
        assert!(
            !mc.live.iter().any(|&v| v != u32::MAX && (v as usize) / 4096 == j),
            "inactive CDF must clear bank {j}"
        );
        let snap = mc.sparse.clone();
        mc.update(1, &pci);
        assert_eq!(
            &mc.sparse[j * 4096..(j + 1) * 4096],
            &snap[j * 4096..(j + 1) * 4096]
        );
        assert_eq!(pca.pr, p0.pr);

        // Flagged root gate is off for bank j; extension turns the same node on.
        let mut mroot = r10_w2_make();
        let proot = mroot.predict(2048, 7, 4, 4, 0x0001_0004, 55, shape);
        assert!(
            !mroot.live.iter().any(|&v| v != u32::MAX && (v as usize) / 4096 == j),
            "flagged root must leave bank {j} inactive"
        );
        let snap_root = mroot.sparse.clone();
        mroot.update(1, &proot);
        assert_eq!(
            &mroot.sparse[j * 4096..(j + 1) * 4096],
            &snap_root[j * 4096..(j + 1) * 4096]
        );

        let mut mext = r10_w2_make();
        mext.scan_ext = true;
        let idxe = r10_w2_idx(&mext, j, 0x0001_0004, shape);
        assert_eq!(idxe / 4096, j);
        let pext = mext.predict(2048, 7, 4, 4, 0x0001_0004, 55, shape);
        assert_eq!(mext.live[j % 5], idxe as u32);
        assert_eq!(pext.pr, r10_w2_expected_pr(&mext, &pext, 0, 2048));
        mext.update(1, &pext);
        assert_eq!(mext.sparse[idxe] as i64, rounddiv(4096 - pext.pr as i64, 256));

        // Encoder/decoder trace, sparse and live equality with seeded weight.
        let seed = 200i16;
        let entries: [R10Entry; 3] = [
            (1, 2048, 7, 4, 4, node, 55, shape),
            (0, 2048, 7, 4, 4, node, 55, shape),
            (1, 2048, 7, 4, 4, node, 55, shape),
        ];
        let cfg_idx = idx;
        let (decoded, trace, sparse, live) = r10_w2_codec(
            move |m| {
                *m = r10_w2_make();
                m.sparse[cfg_idx] = seed;
            },
            &entries,
        );
        assert_eq!(decoded, vec![1, 0, 1]);
        let mut ref_m = r10_w2_make();
        ref_m.sparse[idx] = seed;
        let r0 = ref_m.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(trace[0].pr, r0.pr);
        assert_eq!(trace[0].pr, r10_w2_expected_pr(&ref_m, &r0, r10_w2_k(i64::from(seed)), 2048));
        ref_m.update(1, &r0);
        let r1 = ref_m.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(trace[1].pr, r1.pr);
        ref_m.update(0, &r1);
        let r2 = ref_m.predict(2048, 7, 4, 4, node, 55, shape);
        assert_eq!(trace[2].pr, r2.pr);
        ref_m.update(1, &r2);
        assert_eq!(sparse, ref_m.sparse);
        assert_eq!(live, ref_m.live);
    }

    #[test]
    fn round10_r06_active_band_mass_bank5() {
        r10_w2_check_bank(5, 0x008, 0x12a);
        let mut a = r10_w2_make();
        let _ = a.predict(2048, 7, 4, 4, 0x008, 55, 0x12a);
        let idxa = a.live[0];
        let mut b = r10_w2_make();
        b.plane = [0u8; 1024];
        let _ = b.predict(2048, 7, 4, 4, 0x008, 55, 0x12a);
        assert_ne!(idxa, b.live[0], "geo_mass must select a different R06 cell");
    }

    fn r10_check_sparse_item<F, G>(j: usize, configure: F, key_pair: G)
    where
        F: Fn(&mut Model),
        G: Fn(&Model, u32, u32, u32) -> (u32, u32),
    {
        let pbase = 2048i32;
        let site = 7u32;
        let kind = 4u32;
        let nsym = 4u32;
        let node = 2u32;
        let tag = 3u32;
        let shape = 0x0123u32;

        let mut fresh = Model::new();
        configure(&mut fresh);
        assert_eq!(fresh.sparse.len(), 25 * 4096);
        assert!(fresh.sparse.iter().all(|&w| w == 0));
        assert_eq!(fresh.live, [u32::MAX; 5]);
        let p0 = fresh.predict(pbase, site, kind, nsym, node, tag, shape);
        let (a, b) = key_pair(&fresh, nsym, node, shape);
        let idx = j * 4096 + (mix_hash(a, b) as usize & 4095);
        assert!(idx >= j * 4096 && idx < (j + 1) * 4096);
        assert_eq!(fresh.live[j % 5], idx as u32);
        let base_dot = r9_base_dot(&fresh, &p0, pbase);
        assert_eq!(p0.pr, squash((base_dot >> 16) as i32).clamp(1, 4095));
        assert!(p0.pr > 64 && p0.pr < 4032);

        // Threshold boundary: +-96 contributes zero, +-97 one logit unit.
        for w in [-97i16, -96, 0, 96, 97] {
            let mut m = Model::new();
            configure(&mut m);
            m.sparse[idx] = w;
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            let wi = i64::from(w);
            let delta = (wi.signum() * (wi.abs() - 96).max(0)) << 16;
            let want = squash(((base_dot + delta) >> 16) as i32).clamp(1, 4095);
            assert_eq!(p.pr, want, "sparse weight {w}");
            if w.abs() <= 96 {
                assert_eq!(p.pr, p0.pr, "silent weight {w}");
            } else {
                assert_ne!(p.pr, p0.pr, "active weight {w}");
            }
        }

        // Unrelated cells in another bank or another slot of this bank are ignored.
        let off = idx - j * 4096;
        let decoy1 = (j % 5) * 4096 + off;
        let decoy2 = j * 4096 + ((off + 1) & 4095);
        let mut decoy = Model::new();
        configure(&mut decoy);
        decoy.sparse[decoy1] = 400;
        decoy.sparse[decoy2] = -400;
        let pd = decoy.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(pd.pr, p0.pr);
        assert_eq!(decoy.live, fresh.live);

        // One-step positive and negative updates match rounddiv and stay in-bank.
        for bit in [1u32, 0u32] {
            let mut m = Model::new();
            configure(&mut m);
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(m.live[j % 5], idx as u32);
            let err = (bit as i64) * 4096 - p.pr as i64;
            assert_eq!(err > 0, bit == 1);
            let before = m.sparse.clone();
            m.update(bit, &p);
            let want = rounddiv(err, 256).clamp(-512, 512) as i16;
            assert_eq!(m.sparse[idx], want, "bit {bit}");
            for (k, &w) in m.sparse.iter().enumerate() {
                if k == idx {
                    continue;
                }
                if m.live.iter().any(|&i| i == k as u32) {
                    assert_eq!(w, want, "parallel live cell {k}");
                } else {
                    assert_eq!(w, before[k], "untouched cell {k}");
                }
            }
        }

        // Repeated key updates accumulate with decay.
        let mut m = Model::new();
        configure(&mut m);
        let mut want_w = 0i64;
        for rep in 0..3 {
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            let (a2, b2) = key_pair(&m, nsym, node, shape);
            assert_eq!(j * 4096 + (mix_hash(a2, b2) as usize & 4095), idx);
            assert_eq!(m.live[j % 5], idx as u32);
            let err = 4096 - p.pr as i64;
            want_w = (want_w + rounddiv(err, 256) - want_w / 128).clamp(-512, 512);
            m.update(1, &p);
            assert_eq!(m.sparse[idx], want_w as i16, "repeat {rep}");
        }

        // Saturation and decay follow the exact update rule.
        for w0 in [512i16, -512, 256, -256] {
            for (bit, pr_override) in [(1u32, Some(2048i32)), (0, Some(2048)), (1, None)] {
                let mut m = Model::new();
                configure(&mut m);
                m.sparse[idx] = w0;
                let mut p = m.predict(pbase, site, kind, nsym, node, tag, shape);
                if let Some(pr) = pr_override {
                    p.pr = pr;
                }
                let err = (bit as i64) * 4096 - p.pr as i64;
                m.update(bit, &p);
                let want = (i64::from(w0) + rounddiv(err, 256) - i64::from(w0) / 128)
                    .clamp(-512, 512) as i16;
                assert_eq!(m.sparse[idx], want, "w0 {w0} bit {bit}");
                if w0 == 512 && bit == 1 && p.pr == 2048 {
                    assert_eq!(want, 512);
                }
                if w0 == -512 && bit == 0 && p.pr == 2048 {
                    assert_eq!(want, -512);
                }
            }
        }

        // Inactive CDF gate fires both for nsym != 4 and for scan_active == false.
        let mut m = Model::new();
        configure(&mut m);
        m.scan_active = true;
        let p7 = m.predict(pbase, site, kind, 7, node, tag, shape);
        let li7 = m.live[j % 5] as usize;
        assert_eq!(li7 / 4096, j);
        let before7 = m.sparse.clone();
        m.update(1, &p7);
        assert_ne!(m.sparse[li7], before7[li7]);

        let mut m = Model::new();
        configure(&mut m);
        m.scan_active = false;
        let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
        let li = m.live[j % 5] as usize;
        assert_eq!(li, idx);
        let before = m.sparse.clone();
        m.update(1, &p);
        assert_ne!(m.sparse[li], before[li]);

        // Active four-way CDF and non-CDF kinds exclude these sparse banks.
        let mut m = Model::new();
        configure(&mut m);
        m.scan_active = false;
        let _ = m.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(m.live[j % 5], idx as u32);
        m.scan_active = true;
        m.sparse[idx] = 300;
        let snap = m.sparse.clone();
        let p = m.predict(pbase, site, kind, 4, node, tag, shape);
        assert!(
            !m.live
                .iter()
                .any(|&v| v != u32::MAX && matches!((v as usize) / 4096, 10 | 11)),
            "active four-way must clear CDF sparse banks"
        );
        m.update(1, &p);
        assert_eq!(
            &m.sparse[10 * 4096..12 * 4096],
            &snap[10 * 4096..12 * 4096]
        );

        let mut m = Model::new();
        configure(&mut m);
        let _ = m.predict(pbase, site, 2, nsym, node, tag, shape);
        assert!(
            !m.live
                .iter()
                .any(|&v| v != u32::MAX && matches!((v as usize) / 4096, 10 | 11))
        );

        // Encoder/decoder traces agree with nonzero sparse weights and mixed gates.
        let entries = [
            (1u32, pbase, site, kind, 7, node, tag, shape),
            (0, pbase, site, kind, 7, node, tag, shape),
            (1, pbase, site, kind, 4, node, tag, shape),
            (0, pbase, site, kind, 7, node, tag, shape),
        ];
        let (idx7, base7_pr) = {
            let mut t = Model::new();
            configure(&mut t);
            t.scan_active = true;
            let base = t.predict(pbase, site, kind, 7, node, tag, shape);
            let (a7, b7) = key_pair(&t, 7, node, shape);
            let i7 = j * 4096 + (mix_hash(a7, b7) as usize & 4095);
            (i7, base.pr)
        };
        let expected_first = {
            let mut t = Model::new();
            configure(&mut t);
            t.scan_active = true;
            t.sparse[idx7] = 300;
            t.predict(pbase, site, kind, 7, node, tag, shape).pr
        };
        let (bytes, decoded, trace) = run_configured_bits(
            |m| {
                configure(m);
                m.scan_active = true;
                m.sparse[idx7] = 300;
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![1, 0, 1, 0]);
        assert_eq!(trace.len(), entries.len());
        assert_eq!(trace[0].pr, expected_first);
        assert_ne!(trace[0].pr, base7_pr);
    }

    #[test]
    fn round10_r11_sparse_inactive_cdf_shape() {
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_SETS, 573);
        r10_check_sparse_item(
            10,
            |_m| {},
            |_m, nsym, node, shape| (mix_hash(nsym, node), shape),
        );
        let mut a = Model::new();
        let mut b = Model::new();
        a.predict(2048, 7, 4, 7, 2, 3, 0x111);
        b.predict(2048, 7, 4, 7, 2, 3, 0x222);
        assert_ne!(a.live[0], b.live[0]);
    }

    #[test]
    fn round10_r12_sparse_inactive_cdf_scan_len_tc() {
        r10_check_sparse_item(
            11,
            |m| {
                m.scan_len = 11;
                m.tc = 5;
            },
            |m, nsym, node, _shape| {
                (mix_hash(nsym, node), (m.scan_len.min(15) as u32) * 8 + m.tc)
            },
        );
        let mut a = Model::new();
        a.scan_len = 11;
        a.tc = 5;
        let pa = a.predict(2048, 7, 4, 4, 2, 3, 0);
        let mut b = Model::new();
        b.scan_len = 12;
        b.tc = 5;
        let pb = b.predict(2048, 7, 4, 4, 2, 3, 0);
        assert_eq!(pa.nsym, pb.nsym);
        assert_ne!(a.live[1], b.live[1]);
    }



    type R11Entry = (u32, i32, u32, u32, u32, u32, u32, u32);

    fn r11_model_root(r: u32, scan_i: u32, tc: u32, u: u8, v: u8) -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = scan_i + r;
        m.scan_i = scan_i;
        m.tc = tc;
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let (x, y) = (u32::from(x8), u32::from(y8));
        if x + 1 < 32 && y < 32 {
            m.plane[(32 * (x + 1) + y) as usize] = u;
        }
        if x < 32 && y + 1 < 32 {
            m.plane[(32 * x + y + 1) as usize] = v;
        }
        m
    }

    fn r11_r_for(x: u8, y: u8) -> u32 {
        for r in 1..=1023u32 {
            if XY[r as usize - 1] == (x, y) {
                return r;
            }
        }
        panic!("coordinate not in scan table");
    }

    fn r11_check_t(p: &Prediction, m: &Model, j: usize, want_t: u32) {
        assert!(want_t < 32, "t must fit five bits");
        let (idx, out_pre) = m.pending;
        let base = 256 * j;
        assert!(idx >= base && idx < base + 256, "pending bank {j} idx {idx}");
        let off = idx - base;
        assert_eq!((off / 8) as u32, want_t, "t mismatch");
        assert_eq!((off % 8) as u32, (out_pre >> 9) as u32, "a mismatch");
        assert!(p.final_p >= 1 && p.final_p <= 4095);
    }

    fn r11_expected_d(s: i64, hess: i64) -> i64 {
        (4096 * s / (hess + 4096 * 32)).clamp(-3072, 3072)
    }

    fn r11_apply_estimator(out_pre: i32, s: i64, hess: i64) -> i32 {
        let d = r11_expected_d(s, hess);
        let p = i64::from(out_pre);
        (out_pre + ((p * (4096 - p) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095)
    }

    fn r11_expected_update(s0: i64, h0: i64, bit: u32, out_pre: i32) -> (i64, i64) {
        let p = i64::from(out_pre);
        let mut s = s0 + 4096 * i64::from(bit) - p;
        let mut h = h0 + ((p * (4096 - p) + 2048) >> 12);
        if h >= 1 << 26 {
            h /= 2;
            s /= 2;
        }
        (s, h)
    }

    fn r11_codec_roundtrip<F: Fn(&mut Model) + Copy>(
        configure: F,
        entries: &[R11Entry],
    ) -> (
        Vec<u8>,
        Vec<u32>,
        Vec<Prediction>,
        Vec<(i64, i64)>,
        (usize, i32),
    ) {
        let mut enc_model = Model::new();
        configure(&mut enc_model);
        let mut enc_state = EncState { enc: BitEncoder::new(), model: enc_model };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            enc_state.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let enc_trace = enc_state.model.trace.clone();
        let enc_cal = enc_state.model.cal.clone();
        let enc_pending = enc_state.model.pending;
        let bytes = enc_state.enc.finish();

        let mut dec_model = Model::new();
        configure(&mut dec_model);
        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: dec_model };
        let mut decoded = Vec::with_capacity(entries.len());
        for &(_, pbase, site, kind, nsym, node, tag, shape) in entries {
            decoded.push(dec_state.code_bit(pbase, site, kind, nsym, node, tag, shape));
        }
        assert_eq!(enc_state.model.trace, dec_state.model.trace, "prediction traces differ");
        assert_eq!(enc_state.model.cal, dec_state.model.cal, "cal state differs");
        assert_eq!(enc_state.model.pending, dec_state.model.pending, "pending differs");
        assert_eq!(enc_state.model.weights, dec_state.model.weights);
        assert_eq!(enc_state.model.shared, dec_state.model.shared);
        assert_eq!(enc_state.model.bias, dec_state.model.bias);
        assert_eq!(enc_state.model.shares, dec_state.model.shares);
        assert_eq!(enc_state.model.wide_share, dec_state.model.wide_share);
        assert_eq!(enc_state.model.gain, dec_state.model.gain);
        assert_eq!(enc_state.model.r, dec_state.model.r);
        assert_eq!(enc_state.model.hist, dec_state.model.hist);
        assert_eq!(enc_state.model.scan_i, dec_state.model.scan_i);
        for (i, &(bit, ..)) in entries.iter().enumerate() {
            assert_eq!(decoded[i], bit, "event {i}");
        }
        (bytes, decoded, enc_trace, enc_cal, enc_pending)
    }

    fn r11_check_off_case<F: Fn() -> Model>(
        j: usize,
        make: F,
        pbase: i32,
        kind: u32,
        nsym: u32,
        node: u32,
    ) {
        let mut base = make();
        let p_base = base.predict(pbase, 7, kind, nsym, node, 0, 0);
        let base_pending = base.pending;
        let base_final = p_base.final_p;
        assert!(
            base_pending.0 == usize::MAX || base_pending.0 / 256 != j,
            "off gate wrongly picked bank {j}"
        );

        let mut seeded = make();
        let lo = j * 256;
        let hi = lo + 256;
        for k in lo..hi {
            seeded.cal[k] = (
                if k % 2 == 0 { 1i64 << 40 } else { -(1i64 << 40) },
                100_000,
            );
        }
        let p_seeded = seeded.predict(pbase, 7, kind, nsym, node, 0, 0);
        assert_eq!(seeded.pending, base_pending, "off gate pending changed by bank {j}");
        assert_eq!(p_seeded.final_p, base_final, "off gate was affected by bank {j}");
        let before = seeded.cal[lo..hi].to_vec();
        seeded.update(1, &p_seeded);
        assert_eq!(&seeded.cal[lo..hi], &before[..], "off gate updated bank {j}");
    }

    fn r11_check_calibration_mechanics<F: Fn() -> Model + Copy>(
        j: usize,
        make_fire: F,
        pbase_fire: i32,
        seed_s: i64,
        seed_hess: i64,
    ) {
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_SETS, 573);
        let mut fresh = Model::new();
        assert_eq!(fresh.cal.len(), 25 * 256);
        assert!(fresh.cal.iter().all(|&v| v == (0, 0)));
        assert_eq!(fresh.pending, (usize::MAX, 0));

        let mut m0 = make_fire();
        let p0 = m0.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        let pre0 = hedge_prob(p0.share, p0.pr, p0.base_p);
        assert_eq!(p0.final_p, pre0, "zero state must not calibrate");
        let (idx, out_pre) = m0.pending;
        assert_ne!(idx, usize::MAX);
        assert_eq!(idx / 256, j);
        let off = idx - 256 * j;
        assert!(off < 256);
        assert_eq!(off % 8, (out_pre >> 9) as usize);
        assert!((off / 8) < 32);
        assert_eq!(out_pre, pre0);
        assert!(m0.cal.iter().all(|&v| v == (0, 0)));

        // Zero-state update touches only the selected cell and leaves pending intact.
        let mut zero = make_fire();
        let pz = zero.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        zero.update(1, &pz);
        let pv = i64::from(out_pre);
        let inc = (pv * (4096 - pv) + 2048) >> 12;
        assert_eq!(zero.cal[idx], (4096 - pv, inc));
        for (k, &cell) in zero.cal.iter().enumerate() {
            if k != idx {
                assert_eq!(cell, (0, 0), "zero update touched cell {k}");
            }
        }
        assert_eq!(zero.pending, (idx, out_pre));

        // Below warm-up: no correction even with extreme score.
        for &hess in &[0i64, 1, seed_hess, 4095] {
            let mut m = make_fire();
            m.cal[idx] = (seed_s, hess);
            let p = m.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(m.pending, (idx, out_pre));
            assert_eq!(p.final_p, out_pre, "hess {hess} must be cold");
            assert_eq!(m.cal[idx], (seed_s, hess));
        }
        let mut below_extreme = make_fire();
        below_extreme.cal[idx] = (1i64 << 40, 4095);
        let pb = below_extreme.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pb.final_p, out_pre);
        assert_eq!(below_extreme.cal[idx], (1i64 << 40, 4095));

        // At and above warm-up: exact estimator; s == 0 is neutral.
        for &hess in &[4096i64, 4097, 8192, 128_000] {
            let mut m = make_fire();
            m.cal[idx] = (seed_s, hess);
            let p = m.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(m.pending, (idx, out_pre));
            assert_eq!(
                p.final_p,
                r11_apply_estimator(out_pre, seed_s, hess),
                "warm hess {hess}"
            );
            assert_eq!(m.cal[idx], (seed_s, hess));
        }
        let mut neutral = make_fire();
        neutral.cal[idx] = (0, 4096);
        let pn = neutral.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pn.final_p, out_pre);

        // Both bit signs update score/information exactly, using pre-cal out.
        for &bit in &[0u32, 1u32] {
            let s0 = 1234i64;
            let h0 = 1000i64;
            let mut m = make_fire();
            m.cal[idx] = (s0, h0);
            let p = m.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(p.final_p, out_pre);
            assert_eq!(m.pending, (idx, out_pre));
            m.update(bit, &p);
            let want = r11_expected_update(s0, h0, bit, out_pre);
            assert_eq!(m.cal[idx], want, "bit {bit}");
            assert_eq!(m.pending, (idx, out_pre));
            for (k, &cell) in m.cal.iter().enumerate() {
                if k != idx {
                    assert_eq!(cell, (0, 0), "bit {bit} touched cell {k}");
                }
            }
        }
        // Warm prediction calibration does not change which out is learned.
        let mut warm_upd = make_fire();
        warm_upd.cal[idx] = (seed_s, 4096);
        let pw = warm_upd.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pw.final_p, r11_apply_estimator(out_pre, seed_s, 4096));
        warm_upd.update(1, &pw);
        assert_eq!(
            warm_upd.cal[idx],
            r11_expected_update(seed_s, 4096, 1, out_pre)
        );

        // Halving at exactly 1<<26, with truncation toward zero for both signs.
        for &s1 in &[-5i64, 5i64] {
            let s0 = s1 - (4096 - pv);
            let h0 = (1i64 << 26) - inc;
            let mut m = make_fire();
            m.cal[idx] = (s0, h0);
            let p = m.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(m.pending, (idx, out_pre));
            m.update(1, &p);
            let h1 = h0 + inc;
            assert_eq!(h1, 1i64 << 26);
            assert_eq!(m.cal[idx], (s1 / 2, h1 / 2), "halve s1 {s1}");
            assert_eq!(m.pending, (idx, out_pre));
        }
        let h0 = (1i64 << 26) - inc - 1;
        let s0 = -7i64;
        let mut just_below = make_fire();
        just_below.cal[idx] = (s0, h0);
        let pjb = just_below.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        just_below.update(1, &pjb);
        let s1 = s0 + 4096 - pv;
        let h1 = h0 + inc;
        assert!(h1 < 1i64 << 26);
        assert_eq!(just_below.cal[idx], (s1, h1));

        // Score derivative clamping to +-3072 and unclamped exactness.
        for &(s, hess) in &[
            (1i64 << 40, 4096),
            (-(1i64 << 40), 4096),
            (8192i64, 4096),
            (-8192i64, 4096),
        ] {
            let mut m = make_fire();
            m.cal[idx] = (s, hess);
            let p = m.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
            assert_eq!(p.final_p, r11_apply_estimator(out_pre, s, hess));
            let raw_d = 4096 * s / (hess + 4096 * 32);
            if s.abs() > 1 << 30 {
                assert!(raw_d.abs() > 3072);
                assert_eq!(r11_expected_d(s, hess).abs(), 3072);
            } else {
                assert!(raw_d.abs() < 3072);
                assert_eq!(r11_expected_d(s, hess), raw_d);
            }
            assert!(p.final_p >= 1 && p.final_p <= 4095);
        }

        // Final probability clamp at both ends, using a biased mixer output.
        let sel = {
            let mut probe = make_fire();
            probe.predict(1, 7, 4, 4, 0x10004, 0, 0).sel
        };
        let mut low = make_fire();
        low.bias[sel] = -1_000_000;
        let p_low = low.predict(1, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!((p_low.pr, p_low.base_p), (1, 1));
        assert_eq!(p_low.final_p, 1);
        let (idx_low, out_low) = low.pending;
        assert_eq!(out_low, 1);
        assert_eq!(idx_low / 256, j);
        let raw_low = 1 + ((1i64 * (4096 - 1) * -3072 + (1 << 23)) >> 24) as i32;
        assert_eq!(raw_low, 0);
        let mut low2 = make_fire();
        low2.bias[sel] = -1_000_000;
        low2.cal[idx_low] = (-(1i64 << 40), 4096);
        let p_low2 = low2.predict(1, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p_low2.final_p, 1);
        assert_eq!(low2.pending, (idx_low, 1));

        let mut high = make_fire();
        high.bias[sel] = 1_000_000;
        let p_high = high.predict(4095, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!((p_high.pr, p_high.base_p), (4095, 4095));
        assert_eq!(p_high.final_p, 4095);
        let (idx_high, out_high) = high.pending;
        assert_eq!(out_high, 4095);
        assert_eq!(idx_high / 256, j);
        let raw_high =
            4095 + ((4095i64 * (4096 - 4095) * 3072 + (1 << 23)) >> 24) as i32;
        assert_eq!(raw_high, 4096);
        let mut high2 = make_fire();
        high2.bias[sel] = 1_000_000;
        high2.cal[idx_high] = (1i64 << 40, 4096);
        let p_high2 = high2.predict(4095, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(p_high2.final_p, 4095);
        assert_eq!(high2.pending, (idx_high, 4095));

        // Adjacent banks and other cells in this bank are neither read nor written.
        let mut decoy = make_fire();
        for k in 0..25 * 256 {
            if k != idx {
                decoy.cal[k] = (
                    if k % 2 == 0 { 1i64 << 30 } else { -(1i64 << 30) },
                    100_000,
                );
            }
        }
        let pd = decoy.predict(pbase_fire, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(pd.final_p, p0.final_p);
        assert_eq!(decoy.pending, (idx, out_pre));
        let before = decoy.cal.clone();
        decoy.update(1, &pd);
        for k in 0..25 * 256 {
            if k == idx {
                assert_ne!(decoy.cal[k], before[k]);
            } else {
                assert_eq!(decoy.cal[k], before[k], "decoy cell {k} touched");
            }
        }
        if j > 0 {
            for k in (j - 1) * 256..j * 256 {
                assert_eq!(decoy.cal[k], before[k]);
            }
        }
        if j + 1 < 25 {
            for k in (j + 1) * 256..(j + 2) * 256 {
                assert_eq!(decoy.cal[k], before[k]);
            }
        }
        assert_eq!(decoy.pending, (idx, out_pre));

        // Paired encoder/decoder trace and full calibration state equality.
        let entries: [R11Entry; 3] = [
            (1, pbase_fire, 7, 4, 4, 0x10004, 0, 0),
            (0, pbase_fire, 7, 4, 4, 0x10004, 0, 0),
            (1, pbase_fire, 7, 4, 4, 0x10004, 0, 0),
        ];
        let idx_codec = idx;
        let (bytes, decoded, trace, enc_cal, enc_pending) =
            r11_codec_roundtrip(
                move |m| {
                    *m = make_fire();
                    m.cal[idx_codec] = (8192, 4096);
                },
                &entries,
            );
        assert!(!bytes.is_empty());
        assert_eq!(decoded, vec![1, 0, 1]);
        assert_eq!(trace.len(), entries.len());
        assert_eq!(
            trace[0].final_p,
            r11_apply_estimator(out_pre, 8192, 4096)
        );
        assert!(enc_cal.iter().any(|&(s, h)| s != 0 || h != 0));
        assert_ne!(enc_pending.0, usize::MAX);
        assert_eq!(enc_pending.0 / 256, j);
    }

    #[test]
    fn round11_r01_root_near_origin() {
        for r in 0u32..=4 {
            for &(pbase, want_c) in &[(512i32, 1u32), (2048i32, 0u32)] {
                let mut m = r11_model_root(r, 0, 0, 0, 0);
                let p = m.predict(pbase, 7, 4, 4, 0x10004, 0, 0);
                assert_eq!(u32::from(p.pr > p.base_p), want_c, "r {r} pbase {pbase}");
                r11_check_t(&p, &m, 0, 2 * r + want_c);
            }
        }
        // Gate-off: r > 4, non-root, and unflagged node.
        r11_check_off_case(0, || r11_model_root(5, 0, 0, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(
            0,
            || {
                let mut m = r11_model_root(2, 0, 0, 0, 0);
                m.scan_ext = true;
                m
            },
            512,
            4,
            4,
            0x10004,
        );
        r11_check_off_case(
            0,
            || r11_model_root(2, 0, 0, 0, 0),
            512,
            4,
            4,
            0x004,
        );
        r11_check_calibration_mechanics(0, || r11_model_root(4, 0, 0, 0, 0), 512, 8192, 1000);
    }


    #[test]
    fn round11_r02_root_axis_parity() {
        let mut saw_c = [false; 2];
        for tc in 0u32..=7 {
            for &pbase in &[512i32, 4095i32] {
                let mut m = r11_model_root(7, 0, tc, 0, 0);
                let p = m.predict(pbase, 7, 4, 4, 0x10004, 0, 0);
                let c = u32::from(p.pr > p.base_p);
                saw_c[c as usize] = true;
                let t = 2 * tc + c;
                assert!(t <= 15 && t < 32);
                r11_check_t(&p, &m, 1, t);
            }
        }
        assert_eq!(saw_c, [true, true]);
        // x == 0 also fires at a second r > 4 position.
        let mut m = r11_model_root(11, 0, 3, 0, 0);
        let p = m.predict(512, 7, 4, 4, 0x10004, 0, 0);
        let c = u32::from(p.pr > p.base_p);
        r11_check_t(&p, &m, 1, 2 * 3 + c);

        // Gate-off: r <= 4, x != 0, scan extension, and unflagged node.
        r11_check_off_case(1, || r11_model_root(4, 0, 7, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(1, || r11_model_root(5, 0, 7, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(
            1,
            || {
                let mut m = r11_model_root(7, 0, 7, 0, 0);
                m.scan_ext = true;
                m
            },
            512,
            4,
            4,
            0x10004,
        );
        r11_check_off_case(1, || r11_model_root(7, 0, 7, 0, 0), 512, 4, 4, 0x004);
        r11_check_calibration_mechanics(1, || r11_model_root(7, 0, 5, 0, 0), 512, 8192, 1000);
    }


    #[test]
    fn round11_r03_root_opposite_axis_distance() {
        let mut saw_c = [false; 2];
        for &x in &[2u8, 15, 16, 31] {
            let r = r11_r_for(x, 0);
            for &pbase in &[512i32, 4095i32] {
                let mut m = r11_model_root(r, 0, 5, 0, 0);
                let p = m.predict(pbase, 7, 4, 4, 0x10004, 0, 0);
                let c = u32::from(p.pr > p.base_p);
                saw_c[c as usize] = true;
                let t = 2 * u32::from(x.min(15)) + c;
                assert!(t <= 31 && t < 32);
                r11_check_t(&p, &m, 2, t);
            }
        }
        assert_eq!(saw_c, [true, true]);
        // Far positions pool at min(x, 15) == 15 and reach t == 31.
        let r16 = r11_r_for(16, 0);
        let mut max_axis = r11_model_root(r16, 0, 5, 0, 0);
        let p16 = max_axis.predict(512, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(u32::from(p16.pr > p16.base_p), 1);
        r11_check_t(&p16, &max_axis, 2, 31);

        // Gate-off: x == 0, y != 0, r <= 4, scan extension, unflagged node.
        r11_check_off_case(2, || r11_model_root(7, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(2, || r11_model_root(5, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(2, || r11_model_root(3, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(
            2,
            || {
                let mut m = r11_model_root(6, 0, 5, 0, 0);
                m.scan_ext = true;
                m
            },
            512,
            4,
            4,
            0x10004,
        );
        r11_check_off_case(2, || r11_model_root(6, 0, 5, 0, 0), 512, 4, 4, 0x004);
        r11_check_calibration_mechanics(2, || r11_model_root(6, 0, 5, 0, 0), 512, 8192, 1000);
    }


    #[test]
    fn round11_r04_root_early_empty_neighborhood() {
        let mut saw_c = [false; 2];
        let mut max_t = 0u32;
        for tc in 0u32..=7 {
            for &scan_i in &[0u32, 8u32] {
                let g = u32::from(scan_i < 8);
                for &pbase in &[512i32, 4095i32] {
                    let mut m = r11_model_root(5, scan_i, tc, 0, 0);
                    let p = m.predict(pbase, 7, 4, 4, 0x10004, 0, 0);
                    let c = u32::from(p.pr > p.base_p);
                    saw_c[c as usize] = true;
                    let t = 4 * tc + 2 * g + c;
                    assert!(t <= 31 && t < 32);
                    max_t = max_t.max(t);
                    r11_check_t(&p, &m, 3, t);
                }
            }
        }
        assert_eq!(saw_c, [true, true]);
        assert_eq!(max_t, 31);
        // Both g values separate cells even with tc and c fixed.
        let mut g1 = r11_model_root(5, 0, 7, 0, 0);
        let p1 = g1.predict(512, 7, 4, 4, 0x10004, 0, 0);
        let c1 = u32::from(p1.pr > p1.base_p);
        assert_eq!(c1, 1);
        r11_check_t(&p1, &g1, 3, 4 * 7 + 2 + 1);
        let mut g0 = r11_model_root(5, 8, 7, 0, 0);
        let p0 = g0.predict(512, 7, 4, 4, 0x10004, 0, 0);
        let c0 = u32::from(p0.pr > p0.base_p);
        r11_check_t(&p0, &g0, 3, 4 * 7 + c0);
        assert_ne!(g1.pending.0, g0.pending.0);

        // Gate-off: nonzero mass, x == 0, y == 0, r <= 4, non-root.
        r11_check_off_case(3, || r11_model_root(5, 0, 5, 1, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(3, || r11_model_root(7, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(3, || r11_model_root(6, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(3, || r11_model_root(4, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(
            3,
            || {
                let mut m = r11_model_root(5, 0, 5, 0, 0);
                m.scan_ext = true;
                m
            },
            512,
            4,
            4,
            0x10004,
        );
        r11_check_off_case(3, || r11_model_root(5, 0, 5, 0, 0), 512, 4, 4, 0x004);
        r11_check_calibration_mechanics(3, || r11_model_root(5, 0, 5, 0, 0), 512, 8192, 1000);
    }


    #[test]
    fn round11_r05_root_directional_occupancy() {
        let mut saw_c = [false; 2];
        let mut saw_dir = [false; 2];
        let mut max_t = 0u32;
        for tc in 0u32..=7 {
            for &(u, v) in &[(1u8, 0u8), (0, 1), (1, 1), (2, 0), (0, 2)] {
                let dir = u32::from(u > v);
                saw_dir[dir as usize] = true;
                for &pbase in &[512i32, 4095i32] {
                    let mut m = r11_model_root(5, 0, tc, u, v);
                    let p = m.predict(pbase, 7, 4, 4, 0x10004, 0, 0);
                    let c = u32::from(p.pr > p.base_p);
                    saw_c[c as usize] = true;
                    let t = 4 * tc + 2 * dir + c;
                    assert!(t <= 31 && t < 32);
                    max_t = max_t.max(t);
                    r11_check_t(&p, &m, 4, t);
                }
            }
        }
        assert_eq!(saw_c, [true, true]);
        assert_eq!(saw_dir, [true, true]);
        assert_eq!(max_t, 31);
        // Horizontal vs vertical dominance and ties occupy different cells.
        let mut horiz = r11_model_root(5, 0, 7, 2, 0);
        let ph = horiz.predict(512, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(u32::from(ph.pr > ph.base_p), 1);
        r11_check_t(&ph, &horiz, 4, 31);
        let mut vert = r11_model_root(5, 0, 7, 0, 2);
        let pv = vert.predict(512, 7, 4, 4, 0x10004, 0, 0);
        r11_check_t(&pv, &vert, 4, 4 * 7 + u32::from(pv.pr > pv.base_p));
        let mut tie = r11_model_root(5, 0, 7, 2, 2);
        let pt = tie.predict(512, 7, 4, 4, 0x10004, 0, 0);
        r11_check_t(&pt, &tie, 4, 4 * 7 + u32::from(pt.pr > pt.base_p));
        assert_eq!(horiz.pending.0 / 256, 4);
        assert_ne!(horiz.pending.0, vert.pending.0);
        assert_eq!(vert.pending.0 / 256, 4);
        assert_eq!(vert.pending.0, tie.pending.0, "ties pool with vertical dominance");
        assert_eq!(tie.pending.0 / 256, 4);

        // Gate-off: empty mass, x == 0, y == 0, r <= 4, non-root.
        r11_check_off_case(4, || r11_model_root(5, 0, 5, 0, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(4, || r11_model_root(7, 0, 5, 1, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(4, || r11_model_root(6, 0, 5, 1, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(4, || r11_model_root(4, 0, 5, 1, 0), 512, 4, 4, 0x10004);
        r11_check_off_case(
            4,
            || {
                let mut m = r11_model_root(5, 0, 5, 1, 0);
                m.scan_ext = true;
                m
            },
            512,
            4,
            4,
            0x10004,
        );
        r11_check_off_case(4, || r11_model_root(5, 0, 5, 1, 0), 512, 4, 4, 0x004);
        r11_check_calibration_mechanics(4, || r11_model_root(5, 0, 5, 1, 0), 512, 8192, 1000);
    }

    type R11EntryW2 = (u32, i32, u32, u32, u32, u32, u32, u32);

    fn r11_cal_codec<F: Fn(&mut Model)>(
        name: &str,
        configure: F,
        entries: &[R11EntryW2],
    ) -> (Vec<u8>, Vec<Prediction>) {
        let mut em = Model::new();
        configure(&mut em);
        let mut es = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            es.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let etrace = es.model.trace.clone();
        let ecal = es.model.cal.clone();
        let epending = es.model.pending;
        let espa = es.model.sparse.clone();
        let elive = es.model.live;
        let eweights = es.model.weights.clone();
        let eshared = es.model.shared;
        let ebias = es.model.bias;
        let evisits = es.model.visits;
        let ehist = es.model.hist;
        let ebit_pos = es.model.bit_pos;
        let bytes = es.enc.finish();

        let mut dm = Model::new();
        configure(&mut dm);
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: dm };
        for (ei, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            let got = ds.code_bit(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(got, bit, "{name} codec entry {ei}");
        }
        assert_eq!(etrace, ds.model.trace, "{name} prediction traces differ");
        assert_eq!(ecal, ds.model.cal, "{name} cal state differs");
        assert_eq!(epending, ds.model.pending, "{name} pending state differs");
        assert_eq!(espa, ds.model.sparse, "{name} sparse state differs");
        assert_eq!(elive, ds.model.live, "{name} live state differs");
        assert_eq!(eweights, ds.model.weights, "{name} weights differ");
        assert_eq!(eshared, ds.model.shared, "{name} shared differ");
        assert_eq!(ebias, ds.model.bias, "{name} bias differs");
        assert_eq!(evisits, ds.model.visits, "{name} visits differ");
        assert_eq!(ehist, ds.model.hist, "{name} hist differs");
        assert_eq!(ebit_pos, ds.model.bit_pos, "{name} bit_pos differs");
        (bytes, etrace)
    }

    fn r11_assert_gate_off<F: Fn() -> Model>(
        name: &str,
        make: F,
        kind: u32,
        nsym: u32,
        node: u32,
    ) {
        let bank: usize = name[1..].parse::<usize>().unwrap() - 1;
        let mut m = make();
        let p = m.predict(2048, 7, kind, nsym, node, 0, 0);
        assert!(
            m.pending.0 == usize::MAX || m.pending.0 / 256 != bank,
            "{name} gate off pending selected its bank"
        );
        m.update(1, &p);
        assert!(
            m.cal[bank * 256..(bank + 1) * 256]
                .iter()
                .all(|&v| v == (0, 0)),
            "{name} gate off must leave its bank untouched"
        );
    }

    fn r11_check_cal_item<F, P, T>(
        name: &str,
        j: usize,
        make: F,
        pred: P,
        expected_t: T,
    ) where
        F: Fn() -> Model,
        P: Fn(&mut Model, i32) -> Prediction,
        T: Fn(&Model, &Prediction) -> u32,
    {
        let mut zero = make();
        assert_eq!(zero.cal.len(), 25 * 256, "{name} cal size");
        assert!(zero.cal.iter().all(|&v| v == (0, 0)), "{name} cal starts zero");
        assert_eq!(zero.pending, (usize::MAX, 0), "{name} pending starts clear");
        assert!(zero.bit_pos < 32, "{name} test model must skip round 8");

        let p0 = pred(&mut zero, 2048);
        assert!(
            zero.cal.iter().all(|&v| v == (0, 0)),
            "{name} predict must not write cal"
        );
        let (idx, pre) = zero.pending;
        assert_ne!(idx, usize::MAX, "{name} gate on pending");
        assert_eq!(idx / 256, j, "{name} selected bank");
        assert!(idx < 25 * 256);
        let t = ((idx % 256) / 8) as u32;
        assert!(t <= 31, "{name} t {t} exceeds 31");
        let a = (pre >> 9) as usize;
        assert_eq!(idx, 256 * j + 8 * t as usize + a, "{name} cell index");
        assert_eq!(pre, p0.final_p, "{name} zero-state identity");
        let base_out = calibrate_output(
            hedge_prob(p0.share, p0.pr, p0.base_p),
            round7_k_ref(&zero, &p0),
        );
        assert_eq!(pre, base_out, "{name} zero-state baseline output");
        assert_eq!(t, expected_t(&zero, &p0), "{name} T formula");

        // Nonzero cells anywhere except the selected cell, including adjacent
        // banks and adjacent t/a cells, must be ignored.
        let mut decoy = make();
        for (k, cell) in decoy.cal.iter_mut().enumerate() {
            if k != idx {
                *cell = (2_000_000, 8192);
            }
        }
        let pd = pred(&mut decoy, 2048);
        assert_eq!(pd.final_p, p0.final_p, "{name} adjacent-state isolation");
        assert_eq!(decoy.pending, (idx, pre), "{name} adjacent pending isolation");

        // Fresh-cell update for both bit values touches only the selected cell.
        for bit in [0u32, 1] {
            let mut m = make();
            let p = pred(&mut m, 2048);
            assert_eq!(m.pending, (idx, pre));
            m.update(bit, &p);
            let pi = i64::from(pre);
            let want_s = 4096 * i64::from(bit) - pi;
            let want_h = (pi * (4096 - pi) + 2048) >> 12;
            assert_eq!(m.cal[idx], (want_s, want_h), "{name} bit {bit} update");
            if bit == 1 {
                assert!(m.cal[idx].0 > 0, "{name} positive bit sign");
            } else {
                assert!(m.cal[idx].0 < 0, "{name} negative bit sign");
            }
            for (k, &cell) in m.cal.iter().enumerate() {
                if k != idx {
                    assert_eq!(cell, (0, 0), "{name} bit {bit} untouched cell {k}");
                }
            }
        }

        // Warm-up boundary: hess 4095 is still zero correction, hess 4096 fires.
        let s0 = 50_000i64;
        let mut below = make();
        below.cal[idx] = (s0, 4095);
        let pb = pred(&mut below, 2048);
        assert_eq!(pb.final_p, pre, "{name} below warm must not fire");
        assert_eq!(below.pending, (idx, pre));

        let mut at = make();
        at.cal[idx] = (s0, 4096);
        let pa = pred(&mut at, 2048);
        let pi = i64::from(pre);
        let d = (4096 * s0 / (4096 + 4096 * 32)).clamp(-3072, 3072);
        assert!(d > 0 && d < 3072, "{name} warm slope precondition");
        let want = (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
        assert_eq!(pa.final_p, want, "{name} at warm correction");
        assert_ne!(pa.final_p, pre, "{name} at warm changes output");
        assert_eq!(at.pending, (idx, pre), "{name} pending records pre-estimator out");

        // Slope clamp at +-3072.
        for sign in [1i64, -1] {
            let s = sign * 50_000_000;
            let mut m = make();
            m.cal[idx] = (s, 4096);
            let p = pred(&mut m, 2048);
            let raw = 4096 * s / (4096 + 4096 * 32);
            assert!(raw.abs() > 3072, "{name} slope clamp precondition");
            let d = raw.clamp(-3072, 3072);
            let want =
                (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
            let unclamped =
                (pre + ((pi * (4096 - pi) * raw + (1 << 23)) >> 24) as i32).clamp(1, 4095);
            assert_eq!(p.final_p, want, "{name} slope clamp sign {sign}");
            assert_ne!(p.final_p, unclamped, "{name} slope clamp is active sign {sign}");
        }

        // Output clamp at 1 and 4095 via opposite slope signs.
        let sel = p0.sel;
        for &(bias, pbase, s, expect) in &[
            (-10_000_000i32, 1i32, -50_000_000i64, 1i32),
            (10_000_000, 4095, 50_000_000, 4095),
        ] {
            let mut ext = make();
            ext.bias[sel] = bias;
            let pe = pred(&mut ext, pbase);
            let (eidx, epre) = ext.pending;
            assert_eq!(eidx / 256, j, "{name} clamp extreme bank");
            assert_eq!(epre, expect, "{name} clamp extreme pre-out {expect}");
            let mut m = make();
            m.bias[sel] = bias;
            m.cal[eidx] = (s, 4096);
            let p = pred(&mut m, pbase);
            let epi = i64::from(epre);
            let d = (4096 * s / (4096 + 4096 * 32)).clamp(-3072, 3072);
            let raw_sum = epre + ((epi * (4096 - epi) * d + (1 << 23)) >> 24) as i32;
            assert!(raw_sum < 1 || raw_sum > 4095, "{name} output clamp precondition");
            assert_eq!(p.final_p, expect, "{name} output clamp {expect}");
            assert_eq!(raw_sum.clamp(1, 4095), expect);
        }

        // Halving when hess reaches 1 << 26, for both bit values and signed s.
        let inc_h = (pi * (4096 - pi) + 2048) >> 12;
        assert!(inc_h > 0, "{name} halving increment precondition");
        for bit in [0u32, 1] {
            let inc_s = 4096 * i64::from(bit) - pi;
            let s_below = 5001i64;
            let h_below = (1i64 << 26) - inc_h - 1;
            let mut mb = make();
            mb.cal[idx] = (s_below, h_below);
            let pb2 = pred(&mut mb, 2048);
            assert_eq!(mb.pending, (idx, pre));
            mb.update(bit, &pb2);
            assert_eq!(
                mb.cal[idx],
                (s_below + inc_s, (1i64 << 26) - 1),
                "{name} just below halving bit {bit}"
            );

            let s_raw = if bit == 0 { 5001i64 } else { -5001i64 };
            let h_at = (1i64 << 26) - inc_h;
            let mut ma = make();
            ma.cal[idx] = (s_raw, h_at);
            let pa2 = pred(&mut ma, 2048);
            assert_eq!(ma.pending, (idx, pre));
            ma.update(bit, &pa2);
            assert_eq!(
                ma.cal[idx],
                ((s_raw + inc_s) / 2, 1i64 << 25),
                "{name} halving at threshold bit {bit}"
            );
        }
    }

    #[test]
    fn round11_r06_inner_node2_pair_phase_calibration() {
        let make = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 1;
            m.scan_i = 0;
            m.tc = 5;
            m.bit_pos = 0;
            m
        };
        let pred = |m: &mut Model, pbase: i32| m.predict(pbase, 7, 4, 4, 2, 0, 0);
        let expected_t = |m: &Model, p: &Prediction| {
            let c = u32::from(p.pr > p.base_p);
            2 * m.tc + c
        };
        r11_check_cal_item("R06", 5, make, pred, expected_t);

        // t boundary: tc=7 with c=1 -> 15; tc=15 with c=1 -> 31.
        for tc in [0u32, 1, 7, 15] {
            let mut m = make();
            m.tc = tc;
            let p = pred(&mut m, 1);
            assert!(p.pr > p.base_p, "R06 c=1 precondition");
            let (idx, _) = m.pending;
            let t = ((idx % 256) / 8) as u32;
            assert_eq!(t, (2 * tc + 1).min(31), "R06 tc={tc} t bound");
            assert!(t <= 31);
        }
        let mut m = make();
        m.tc = 7;
        let p = pred(&mut m, 4095);
        assert!(!(p.pr > p.base_p), "R06 c=0 precondition");
        let t = ((m.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 14);

        // Gate off: wrong kind/nsym/node and inactive scan.
        for &(kind, nsym, node) in &[(2u32, 4u32, 2u32), (4, 3, 2), (4, 4, 8), (4, 4, 0x10004)] {
            r11_assert_gate_off("R06", make, kind, nsym, node);
        }
        let off_scan = || {
            let mut m = make();
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R06", off_scan, 4, 4, 2);
        let off_ext = || {
            let mut m = make();
            m.scan_ext = true;
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R06", off_ext, 4, 4, 2);

        // Paired encoder/decoder trace and state with warmed calibration.
        let (idx, pre) = {
            let mut m = make();
            let _ = pred(&mut m, 2048);
            (m.pending.0, m.pending.1)
        };
        let entries: [R11EntryW2; 3] = [
            (1, 2048, 7, 4, 4, 2, 0, 0),
            (0, 2048, 7, 4, 4, 2, 0, 0),
            (1, 2048, 7, 4, 4, 2, 0, 0),
        ];
        let (bytes, trace) = r11_cal_codec(
            "R06",
            |m| {
                *m = make();
                m.cal[idx] = (50_000, 4096);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(trace.len(), entries.len());
        let pi = i64::from(pre);
        let d = (4096 * 50_000i64 / (4096 + 4096 * 32)).clamp(-3072, 3072);
        let want0 = (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
        assert_eq!(trace[0].final_p, want0);
        assert_ne!(trace[0].final_p, pre);
    }

    #[test]
    fn round11_r07_inner_node4_balanced_root_calibration() {
        let make = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 5;
            m.scan_i = 0;
            m.tc = 3;
            m.bit_pos = 0;
            m
        };
        let pred = |m: &mut Model, pbase: i32| m.predict(pbase, 7, 4, 4, 4, 0, 0);
        let expected_t = |m: &Model, p: &Prediction| {
            let c = u32::from(p.pr > p.base_p);
            let r = scan_r(m.scan_end, m.scan_i);
            let (x8, y8) = XY[r.saturating_sub(1) as usize];
            let gm = u32::from(x8).min(u32::from(y8));
            let f = u32::from(round7_k_ref(m, p) != 16);
            4 * gm.min(7) + 2 * c + f
        };
        r11_check_cal_item("R07", 6, make, pred, expected_t);

        // t boundary over geo_m values and c; odd f cells are reserved (f==0 here).
        for r in [1u32, 5, 13, 113] {
            for pbase in [1i32, 4095] {
                let mut m = make();
                m.scan_end = r;
                m.scan_i = 0;
                let p = pred(&mut m, pbase);
                let c = u32::from(p.pr > p.base_p);
                let (x8, y8) = XY[r.saturating_sub(1) as usize];
                let gm = u32::from(x8).min(u32::from(y8));
                let f = u32::from(round7_k_ref(&m, &p) != 16);
                assert_eq!(f, 0, "R07 k=16 on inner node 4");
                let (idx, _) = m.pending;
                let t = ((idx % 256) / 8) as u32;
                assert_eq!(t, 4 * gm.min(7) + 2 * c, "R07 r={r} pbase={pbase}");
                assert!(t <= 31);
                assert_eq!(t & 1, 0, "R07 odd cells reserved");
            }
        }
        let mut max_m = make();
        max_m.scan_end = 113;
        max_m.scan_i = 0;
        let p = pred(&mut max_m, 1);
        assert!(p.pr > p.base_p);
        let t = ((max_m.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 30);
        assert_eq!(t & 1, 0);

        // Gate off: wrong kind/nsym/node, inactive scan, and extension.
        for &(kind, nsym, node) in &[(2u32, 4u32, 4u32), (4, 3, 4), (4, 4, 8), (4, 4, 0x10004)] {
            r11_assert_gate_off("R07", make, kind, nsym, node);
        }
        let off_scan = || {
            let mut m = make();
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R07", off_scan, 4, 4, 4);
        let off_ext = || {
            let mut m = make();
            m.scan_ext = true;
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R07", off_ext, 4, 4, 4);

        // Paired encoder/decoder trace and state with warmed calibration.
        let (idx, pre) = {
            let mut m = make();
            let _ = pred(&mut m, 2048);
            (m.pending.0, m.pending.1)
        };
        let entries: [R11EntryW2; 3] = [
            (1, 2048, 7, 4, 4, 4, 0, 0),
            (0, 2048, 7, 4, 4, 4, 0, 0),
            (1, 2048, 7, 4, 4, 4, 0, 0),
        ];
        let (bytes, trace) = r11_cal_codec(
            "R07",
            |m| {
                *m = make();
                m.cal[idx] = (50_000, 4096);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(trace.len(), entries.len());
        let pi = i64::from(pre);
        let d = (4096 * 50_000i64 / (4096 + 4096 * 32)).clamp(-3072, 3072);
        let want0 = (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
        assert_eq!(trace[0].final_p, want0);
        assert_ne!(trace[0].final_p, pre);
    }

    #[test]
    fn round11_r08_inner_node104_pair_neighborhood_calibration() {
        let make = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 1;
            m.scan_i = 0;
            m.tc = 2;
            m.bit_pos = 0;
            m.plane[32] = 1;
            m
        };
        let pred = |m: &mut Model, pbase: i32| m.predict(pbase, 7, 4, 4, 0x104, 0, 0);
        let expected_t = |m: &Model, p: &Prediction| {
            let c = u32::from(p.pr > p.base_p);
            let r = scan_r(m.scan_end, m.scan_i);
            let (x8, y8) = XY[r.saturating_sub(1) as usize];
            let mass = scan_mass(&m.plane, u32::from(x8), u32::from(y8));
            4 * m.tc + 2 * u32::from(mass != 0) + c
        };
        r11_check_cal_item("R08", 7, make, pred, expected_t);

        // t boundary: tc=7 with nonzero neighborhood and c=1 -> 31.
        let mut max_m = make();
        max_m.tc = 7;
        let p = pred(&mut max_m, 1);
        assert!(p.pr > p.base_p);
        let r = scan_r(max_m.scan_end, max_m.scan_i);
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        assert_ne!(scan_mass(&max_m.plane, u32::from(x8), u32::from(y8)), 0);
        let (idx, _) = max_m.pending;
        let t = ((idx % 256) / 8) as u32;
        assert_eq!(t, 31);
        assert!(t <= 31);

        let mut max_c0 = make();
        max_c0.tc = 7;
        let p = pred(&mut max_c0, 4095);
        assert!(!(p.pr > p.base_p));
        let t = ((max_c0.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 30);

        let empty = || {
            let mut m = make();
            m.plane = [0u8; 1024];
            m.tc = 7;
            m
        };
        let mut em = empty();
        let p = pred(&mut em, 1);
        assert!(p.pr > p.base_p);
        let t = ((em.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 29, "R08 nonzero-neighborhood bit clears");

        // Gate off: wrong kind/nsym/node, inactive scan, and extension.
        for &(kind, nsym, node) in &[(2u32, 4u32, 0x104u32), (4, 3, 0x104), (4, 4, 8), (4, 4, 0x10004)] {
            r11_assert_gate_off("R08", make, kind, nsym, node);
        }
        let off_scan = || {
            let mut m = make();
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R08", off_scan, 4, 4, 0x104);
        let off_ext = || {
            let mut m = make();
            m.scan_ext = true;
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R08", off_ext, 4, 4, 0x104);

        // Paired encoder/decoder trace and state with warmed calibration.
        let (idx, pre) = {
            let mut m = make();
            let _ = pred(&mut m, 2048);
            (m.pending.0, m.pending.1)
        };
        let entries: [R11EntryW2; 3] = [
            (1, 2048, 7, 4, 4, 0x104, 0, 0),
            (0, 2048, 7, 4, 4, 0x104, 0, 0),
            (1, 2048, 7, 4, 4, 0x104, 0, 0),
        ];
        let (bytes, trace) = r11_cal_codec(
            "R08",
            |m| {
                *m = make();
                m.cal[idx] = (50_000, 4096);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(trace.len(), entries.len());
        let pi = i64::from(pre);
        let d = (4096 * 50_000i64 / (4096 + 4096 * 32)).clamp(-3072, 3072);
        let want0 = (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
        assert_eq!(trace[0].final_p, want0);
        assert_ne!(trace[0].final_p, pre);
    }

    #[test]
    fn round11_r09_inner_node204_local_energy_calibration() {
        let make = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 1;
            m.scan_i = 0;
            m.tc = 1;
            m.bit_pos = 0;
            m.plane[32] = 1;
            m
        };
        let pred = |m: &mut Model, pbase: i32| m.predict(pbase, 7, 4, 4, 0x204, 0, 0);
        let expected_t = |m: &Model, p: &Prediction| {
            let c = u32::from(p.pr > p.base_p);
            let r = scan_r(m.scan_end, m.scan_i);
            let (x8, y8) = XY[r.saturating_sub(1) as usize];
            let mass = scan_mass(&m.plane, u32::from(x8), u32::from(y8));
            let f = u32::from(round7_k_ref(m, p) != 16);
            4 * mass.min(7) + 2 * c + f
        };
        r11_check_cal_item("R09", 8, make, pred, expected_t);

        // t boundary: mass>=7, c=1, and k=48 (f=1) -> 31.
        let mut max_m = Model::new();
        max_m.scan_active = true;
        max_m.scan_ext = false;
        max_m.scan_end = 128;
        max_m.scan_i = 127;
        max_m.tc = 4;
        max_m.bit_pos = 0;
        max_m.plane[32] = 4;
        max_m.plane[1] = 3;
        let p = pred(&mut max_m, 1);
        let r = scan_r(max_m.scan_end, max_m.scan_i);
        assert_eq!(r, 1);
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        assert_eq!(scan_mass(&max_m.plane, u32::from(x8), u32::from(y8)), 7);
        assert_eq!(round7_k_ref(&max_m, &p), 48);
        assert!(p.pr > p.base_p);
        let (idx, _) = max_m.pending;
        let t = ((idx % 256) / 8) as u32;
        assert_eq!(t, 31);
        assert!(t <= 31);
        assert_eq!(t & 1, 1, "R09 odd cell reserved by f");

        // High mass merges at 7 and even cells return when k==16.
        let mut high_m = max_m;
        high_m.plane[32] = 200;
        high_m.plane[1] = 200;
        let ph = pred(&mut high_m, 2048);
        assert_eq!(round7_k_ref(&high_m, &ph), 16);
        assert!(!(ph.pr > ph.base_p));
        let t = ((high_m.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 28, "R09 mass clamps at 7 and f=0");

        // Gate off: wrong kind/nsym/node, inactive scan, and extension.
        for &(kind, nsym, node) in &[(2u32, 4u32, 0x204u32), (4, 3, 0x204), (4, 4, 8), (4, 4, 0x10004)] {
            r11_assert_gate_off("R09", make, kind, nsym, node);
        }
        let off_scan = || {
            let mut m = make();
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R09", off_scan, 4, 4, 0x204);
        let off_ext = || {
            let mut m = make();
            m.scan_ext = true;
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R09", off_ext, 4, 4, 0x204);

        // Paired encoder/decoder trace and state with warmed calibration.
        let (idx, pre) = {
            let mut m = make();
            let _ = pred(&mut m, 2048);
            (m.pending.0, m.pending.1)
        };
        let entries: [R11EntryW2; 3] = [
            (1, 2048, 7, 4, 4, 0x204, 0, 0),
            (0, 2048, 7, 4, 4, 0x204, 0, 0),
            (1, 2048, 7, 4, 4, 0x204, 0, 0),
        ];
        let (bytes, trace) = r11_cal_codec(
            "R09",
            |m| {
                *m = make();
                m.cal[idx] = (50_000, 4096);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(trace.len(), entries.len());
        let pi = i64::from(pre);
        let d = (4096 * 50_000i64 / (4096 + 4096 * 32)).clamp(-3072, 3072);
        let want0 = (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
        assert_eq!(trace[0].final_p, want0);
        assert_ne!(trace[0].final_p, pre);
    }

    #[test]
    fn round11_r10_active_extension_tail_calibration() {
        let make = || {
            let mut m = Model::new();
            m.scan_active = true;
            m.scan_ext = true;
            m.scan_end = 1;
            m.scan_i = 0;
            m.tc = 0;
            m.bit_pos = 0;
            m
        };
        let node = 0x308u32;
        let pred = |m: &mut Model, pbase: i32| m.predict(pbase, 7, 4, 4, node, 0, 0);
        let expected_t = |_m: &Model, p: &Prediction| {
            let c = u32::from(p.pr > p.base_p);
            let l = p.node >> 8;
            4 * (l & 3) + 2 * u32::from(p.node > 65535) + c
        };
        r11_check_cal_item("R10", 9, make, pred, expected_t);

        // t boundary over l&3 and the node>65535 bit; maximum is 15.
        for &nd in &[0x008u32, 0x108, 0x208, 0x308, 0x10308, 0x10008, 0x10004] {
            for pbase in [1i32, 4095] {
                let mut m = make();
                let p = m.predict(pbase, 7, 4, 4, nd, 0, 0);
                let c = u32::from(p.pr > p.base_p);
                let l = nd >> 8;
                let want = 4 * (l & 3) + 2 * u32::from(nd > 65535) + c;
                let (idx, _) = m.pending;
                assert_eq!(idx / 256, 9, "R10 node={nd:#x}");
                let t = ((idx % 256) / 8) as u32;
                assert_eq!(t, want, "R10 node={nd:#x} pbase={pbase}");
                assert!(t <= 31);
            }
        }
        let mut max_m = make();
        let p = max_m.predict(1, 7, 4, 4, 0x10308, 0, 0);
        assert!(p.pr > p.base_p);
        let t = ((max_m.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 15);
        let mut flagged_ext = make();
        let p = flagged_ext.predict(2048, 7, 4, 4, 0x10004, 0, 0);
        let c = u32::from(p.pr > p.base_p);
        let t = ((flagged_ext.pending.0 % 256) / 8) as u32;
        assert_eq!(t, 2 + c, "R10 flagged extension still uses active scan_ext gate");

        // Gate off: extension off with no inner gate node, and inactive scan/kind/nsym.
        let off_ext = || {
            let mut m = make();
            m.scan_ext = false;
            m
        };
        r11_assert_gate_off("R10", off_ext, 4, 4, 0x308);
        let off_root = || {
            let mut m = make();
            m.scan_ext = false;
            m
        };
        r11_assert_gate_off("R10", off_root, 4, 4, 0x10004);
        let off_scan = || {
            let mut m = make();
            m.scan_active = false;
            m
        };
        r11_assert_gate_off("R10", off_scan, 4, 4, 0x308);
        r11_assert_gate_off("R10", make, 2, 4, 0x308);
        r11_assert_gate_off("R10", make, 4, 3, 0x308);

        // Paired encoder/decoder trace and state with warmed calibration.
        let (idx, pre) = {
            let mut m = make();
            let _ = pred(&mut m, 2048);
            (m.pending.0, m.pending.1)
        };
        assert_eq!(idx / 256, 9);
        let entries: [R11EntryW2; 3] = [
            (1, 2048, 7, 4, 4, node, 0, 0),
            (0, 2048, 7, 4, 4, node, 0, 0),
            (1, 2048, 7, 4, 4, node, 0, 0),
        ];
        let (bytes, trace) = r11_cal_codec(
            "R10",
            |m| {
                *m = make();
                m.cal[idx] = (50_000, 4096);
            },
            &entries,
        );
        assert!(!bytes.is_empty());
        assert_eq!(trace.len(), entries.len());
        let pi = i64::from(pre);
        let d = (4096 * 50_000i64 / (4096 + 4096 * 32)).clamp(-3072, 3072);
        let want0 = (pre + ((pi * (4096 - pi) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095);
        assert_eq!(trace[0].final_p, want0);
        assert_ne!(trace[0].final_p, pre);
    }

    // ---- Round 11 worker C calibration (R11-R15) helpers ----

    fn cal_uncorrected_out(m: &Model, p: &Prediction) -> i32 {
        debug_assert!(m.bit_pos < 32);
        let h = hedge_prob(p.share, p.pr, p.base_p);
        let k = round7_k_ref(m, p);
        if k == 16 { h } else { calibrate_output(h, k) }
    }

    fn cal_apply_ref(out: i32, s: i64, hess: i64) -> i32 {
        if hess < 4096 {
            return out;
        }
        let d = (4096 * s / (hess + 4096 * 32)).clamp(-3072, 3072);
        let p = i64::from(out);
        (out + ((p * (4096 - p) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095)
    }

    fn cal_test_common<F, T>(
        name: &str,
        bank: usize,
        on_cfg: F,
        entry: R8Entry,
        t_of: T,
    )
    where
        F: Fn(&mut Model),
        T: Fn(&Model, &Prediction) -> u32,
    {
        let (_, pbase, site, kind, nsym, node, tag, shape) = entry;
        assert_eq!(N_COUNTERS + NEW_COUNTERS + 1, 36, "{name} counter tables");
        assert_eq!(N_INPUTS, 59, "{name} inputs");
        assert_eq!(N_SETS, 573, "{name} selector rows");

        let fresh = Model::new();
        assert_eq!(fresh.cal.len(), 25 * 256, "{name} cal size");
        assert!(
            fresh.cal.iter().all(|&(s, h)| s == 0 && h == 0),
            "{name} cal starts zero"
        );
        assert_eq!(fresh.pending, (usize::MAX, 0), "{name} pending starts clear");

        // Zero state: gate on resolves its cell and applies no correction.
        let mut m = Model::new();
        on_cfg(&mut m);
        let p0 = m.predict(pbase, site, kind, nsym, node, tag, shape);
        let out0 = cal_uncorrected_out(&m, &p0);
        assert_eq!(p0.final_p, out0, "{name} zero-state identity");
        let t0 = t_of(&m, &p0);
        assert!(t0 < 32, "{name} t <= 31, got {t0}");
        let a0 = (out0 >> 9) as u32;
        assert!(a0 < 8, "{name} a in 0..8");
        assert!(8 * t0 + a0 < 256, "{name} cell within bank");
        let i0 = 256 * bank + (8 * t0 + a0) as usize;
        assert_eq!(m.pending, (i0, out0), "{name} pending cell/p");
        assert!(i0 >= bank * 256 && i0 < (bank + 1) * 256);

        // Update from zero accumulates both bit signs with exact hessian weight.
        let inc0 = ((i64::from(out0) * (4096 - i64::from(out0)) + 2048) >> 12) as i64;
        for bit in [0u32, 1] {
            let mut m = Model::new();
            on_cfg(&mut m);
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(p, p0, "{name} repeated fresh prediction");
            m.update(bit, &p);
            let want_s = 4096 * i64::from(bit) - i64::from(out0);
            assert_eq!(m.cal[i0], (want_s, inc0), "{name} zero update bit={bit}");
            for (k, &(s, h)) in m.cal.iter().enumerate() {
                if k != i0 {
                    assert_eq!((s, h), (0, 0), "{name} zero update isolation cell {k}");
                }
            }
        }

        // Gate-off syntax leaves pending clear and cal untouched.
        let sentinel = (123_456_789i64, 1 << 20);
        let mut off = Model::new();
        on_cfg(&mut off);
        off.cal.fill(sentinel);
        let p_off = off.predict(pbase, site, 0, nsym, node, tag, shape);
        assert!(
            off.pending.0 == usize::MAX || off.pending.0 / 256 != bank,
            "{name} kind-off selected target bank"
        );
        let before = off.cal[bank * 256..(bank + 1) * 256].to_vec();
        off.update(1, &p_off);
        assert_eq!(
            &off.cal[bank * 256..(bank + 1) * 256],
            &before[..],
            "{name} kind-off target bank untouched"
        );

        let mut off6 = Model::new();
        on_cfg(&mut off6);
        off6.cal.fill(sentinel);
        let p_off6 = off6.predict(pbase, site, 4, 6, node, tag, shape);
        assert!(
            off6.pending.0 == usize::MAX || off6.pending.0 / 256 != bank,
            "{name} nsym-off selected target bank"
        );
        let before = off6.cal[bank * 256..(bank + 1) * 256].to_vec();
        off6.update(1, &p_off6);
        assert_eq!(
            &off6.cal[bank * 256..(bank + 1) * 256],
            &before[..],
            "{name} nsym-off target bank untouched"
        );

        if nsym == 4 {
            let mut offa = Model::new();
            on_cfg(&mut offa);
            offa.scan_active = true;
            offa.cal.fill(sentinel);
            let p_offa = offa.predict(pbase, site, kind, nsym, node, tag, shape);
            assert!(
                offa.pending.0 == usize::MAX || offa.pending.0 / 256 != bank,
                "{name} active-off selected target bank"
            );
            let before = offa.cal[bank * 256..(bank + 1) * 256].to_vec();
            offa.update(1, &p_offa);
            assert_eq!(
                &offa.cal[bank * 256..(bank + 1) * 256],
                &before[..],
                "{name} active-off target bank untouched"
            );
        }

        // t range over representative bases and pr/base relations.
        for &pb in &[1i32, 255, 512, 1023, 1024, 2048, 3071, 3583, 3584, 4094, 4095] {
            for &bias in &[0i32, 1_000_000, -1_000_000] {
                let mut m = Model::new();
                on_cfg(&mut m);
                if bias != 0 {
                    m.shares[4] = 65536;
                    m.bias.fill(bias);
                }
                let p = m.predict(pb, site, kind, nsym, node, tag, shape);
                let out = cal_uncorrected_out(&m, &p);
                let t = t_of(&m, &p);
                assert!(t < 32, "{name} range t <= 31 pb={pb} bias={bias} t={t}");
                let a = (out >> 9) as u32;
                assert!(a < 8, "{name} range a pb={pb} bias={bias}");
                let idx = 256 * bank + (8 * t + a) as usize;
                assert_eq!(m.pending, (idx, out), "{name} range pending pb={pb} bias={bias}");
                assert!(idx >= bank * 256 && idx < (bank + 1) * 256);
            }
        }

        // Below warm-up: no correction, accumulator still updates; adjacent cells isolated.
        let mut below = Model::new();
        on_cfg(&mut below);
        below.cal.fill(sentinel);
        below.cal[i0] = (1_000_000, 4095);
        let pb = below.predict(pbase, site, kind, nsym, node, tag, shape);
        assert_eq!(pb.final_p, out0, "{name} below warm identity");
        let mut pb_nf = pb;
        let mut p0_nf = p0;
        pb_nf.final_p = 0;
        p0_nf.final_p = 0;
        assert_eq!(pb_nf, p0_nf, "{name} non-final fields unchanged");
        assert_eq!(below.pending, (i0, out0));
        let before = below.cal.clone();
        below.update(1, &pb);
        for (k, &v) in below.cal.iter().enumerate() {
            if k != i0 {
                assert_eq!(v, before[k], "{name} below warm isolation cell {k}");
            }
        }
        let (s0, h0) = before[i0];
        let pi = i64::from(out0);
        let want_s = s0 + 4096 - pi;
        let want_h = h0 + ((pi * (4096 - pi) + 2048) >> 12);
        assert!(want_h < 1 << 26);
        assert_eq!(below.cal[i0], (want_s, want_h), "{name} below warm update");

        // At warm-up: exact positive and negative correction with adjacent isolation.
        for s in [33792i64, -33792] {
            let mut warm = Model::new();
            on_cfg(&mut warm);
            warm.cal.fill(sentinel);
            warm.cal[i0] = (s, 4096);
            let pw = warm.predict(pbase, site, kind, nsym, node, tag, shape);
            let want = cal_apply_ref(out0, s, 4096);
            assert_eq!(pw.final_p, want, "{name} warm correction s={s}");
            assert_ne!(pw.final_p, out0, "{name} warm correction moves output");
            assert_eq!(warm.pending, (i0, out0));
            assert_eq!(warm.cal[i0], (s, 4096), "{name} predict leaves cal");
            let mut wn = pw;
            let mut p0n = p0;
            wn.final_p = 0;
            p0n.final_p = 0;
            assert_eq!(wn, p0n, "{name} warm non-final fields unchanged");
            let before = warm.cal.clone();
            warm.update(0, &pw);
            for (k, &v) in warm.cal.iter().enumerate() {
                if k != i0 {
                    assert_eq!(v, before[k], "{name} warm update isolation cell {k}");
                }
            }
        }

        // d clamping to +/-3072.
        for s in [1i64 << 20, -(1i64 << 20)] {
            let raw_d = 4096 * s / (4096 + 4096 * 32);
            assert!(raw_d.abs() > 3072, "{name} d clamp precondition");
            let mut m = Model::new();
            on_cfg(&mut m);
            m.cal[i0] = (s, 4096);
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(p.final_p, cal_apply_ref(out0, s, 4096), "{name} d clamp s={s}");
            let d = s.signum() * 3072;
            let raw_out = out0
                + ((i64::from(out0) * (4096 - i64::from(out0)) * d + (1 << 23)) >> 24) as i32;
            assert_eq!(p.final_p, raw_out.clamp(1, 4095), "{name} d clamp raw s={s}");
        }

        // Output clamping at 1 and 4095 with d clamped to +/-3072.
        let mut hi0 = Model::new();
        on_cfg(&mut hi0);
        hi0.shares[4] = 65536;
        hi0.bias.fill(1_000_000);
        let phi0 = hi0.predict(4094, site, kind, nsym, node, tag, shape);
        let out_hi = cal_uncorrected_out(&hi0, &phi0);
        assert_eq!(out_hi, 4095, "{name} high output setup");
        let thi = t_of(&hi0, &phi0);
        assert!(thi < 32);
        let ihi = 256 * bank + (8 * thi + (out_hi >> 9) as u32) as usize;
        assert_eq!(hi0.pending, (ihi, out_hi));
        let raw_hi = out_hi
            + ((i64::from(out_hi) * (4096 - i64::from(out_hi)) * 3072 + (1 << 23)) >> 24)
                as i32;
        assert!(raw_hi > 4095, "{name} high clamp precondition");
        let mut hi = Model::new();
        on_cfg(&mut hi);
        hi.shares[4] = 65536;
        hi.bias.fill(1_000_000);
        hi.cal[ihi] = (1_000_000, 4096);
        let phi = hi.predict(4094, site, kind, nsym, node, tag, shape);
        assert_eq!(phi.final_p, 4095, "{name} high output clamp");

        let mut lo0 = Model::new();
        on_cfg(&mut lo0);
        lo0.shares[4] = 65536;
        lo0.bias.fill(-1_000_000);
        let plo0 = lo0.predict(1, site, kind, nsym, node, tag, shape);
        let out_lo = cal_uncorrected_out(&lo0, &plo0);
        assert_eq!(out_lo, 1, "{name} low output setup");
        let tlo = t_of(&lo0, &plo0);
        assert!(tlo < 32);
        let ilo = 256 * bank + (8 * tlo + (out_lo >> 9) as u32) as usize;
        assert_eq!(lo0.pending, (ilo, out_lo));
        let raw_lo = out_lo
            + ((i64::from(out_lo) * (4096 - i64::from(out_lo)) * -3072 + (1 << 23)) >> 24)
                as i32;
        assert!(raw_lo < 1, "{name} low clamp precondition");
        let mut lo = Model::new();
        on_cfg(&mut lo);
        lo.shares[4] = 65536;
        lo.bias.fill(-1_000_000);
        lo.cal[ilo] = (-1_000_000, 4096);
        let plo = lo.predict(1, site, kind, nsym, node, tag, shape);
        assert_eq!(plo.final_p, 1, "{name} low output clamp");

        // Halving at 1<<26 and just below threshold for both bit signs.
        let thresh = 1i64 << 26;
        assert!(inc0 >= 1);
        for bit in [0u32, 1] {
            let s0 = if bit == 0 { 1_000_003i64 } else { -1_000_003 };
            let h0 = thresh - 1;
            let mut m = Model::new();
            on_cfg(&mut m);
            m.cal[i0] = (s0, h0);
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(m.pending, (i0, out0));
            m.update(bit, &p);
            let mut ws = s0 + 4096 * i64::from(bit) - pi;
            let mut wh = h0 + inc0;
            assert!(wh >= thresh);
            ws /= 2;
            wh /= 2;
            assert_eq!(m.cal[i0], (ws, wh), "{name} halving bit={bit}");
        }
        {
            let h0 = thresh - 1 - inc0;
            let s0 = 777_777i64;
            let mut m = Model::new();
            on_cfg(&mut m);
            m.cal[i0] = (s0, h0);
            let p = m.predict(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(m.pending, (i0, out0));
            m.update(0, &p);
            let ws = s0 - pi;
            let wh = h0 + inc0;
            assert_eq!(wh, thresh - 1);
            assert_eq!(m.cal[i0], (ws, wh), "{name} just below halving threshold");
        }

        // Paired encoder/decoder trace and state equality with a warmed cell.
        let seeded = |m: &mut Model| {
            on_cfg(m);
            m.cal[i0] = (33792, 4096);
        };
        let entries: [R8Entry; 6] = [
            (1, pbase, site, kind, nsym, node, tag, shape),
            (0, pbase, site, kind, nsym, node, tag, shape),
            (1, 3584, site, kind, nsym, node, tag, shape),
            (0, pbase, site, 0, nsym, node, tag, shape),
            (1, pbase, site, 4, 6, 0, tag, shape),
            (1, 2048, site, kind, nsym, node, tag, shape),
        ];
        let mut em = Model::new();
        seeded(&mut em);
        let mut es = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pb, si, ki, ns, nd, tg, sh) in &entries {
            es.code_bit(bit, pb, si, ki, ns, nd, tg, sh);
        }
        let enc_trace = es.model.trace.clone();
        let bytes = es.enc.finish();
        let mut dm = Model::new();
        seeded(&mut dm);
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: dm };
        for (ei, &(bit, pb, si, ki, ns, nd, tg, sh)) in entries.iter().enumerate() {
            assert_eq!(ds.code_bit(pb, si, ki, ns, nd, tg, sh), bit, "{name} codec step {ei}");
        }
        assert_eq!(enc_trace, ds.model.trace, "{name} paired traces");
        assert_eq!(es.model.cal, ds.model.cal, "{name} paired cal state");
        assert_eq!(es.model.pending, ds.model.pending, "{name} paired pending");
        let last = *enc_trace.last().unwrap();
        assert_round8_state_eq(&es.model, &ds.model, &last);
        let want_first = cal_apply_ref(out0, 33792, 4096);
        assert!(want_first != out0);
        assert_eq!(enc_trace[0].final_p, want_first, "{name} paired first correction");
    }


    #[test]
    fn round11_r12_inactive_three_way_calibration() {
        let cfg = |_m: &mut Model| {};
        let entry = (1u32, 2048i32, 7u32, 4u32, 3u32, 3u32, 0u32, 0x2345u32);
        cal_test_common(
            "R12",
            11,
            cfg,
            entry,
            |_m, p| {
                4 * ((p.base_p >> 9) as u32)
                    + 2 * u32::from(p.pr > p.base_p)
                    + u32::from(p.node == 3)
            },
        );

        // nsym 2 sibling is off for R12 and leaves cal untouched.
        let mut off2 = Model::new();
        off2.cal.fill((7, 4096));
        let p2 = off2.predict(2048, 7, 4, 2, 3, 0, 0x2345);
        assert_eq!(off2.pending, (usize::MAX, 0));
        let before = off2.cal.clone();
        off2.update(1, &p2);
        assert_eq!(off2.cal, before);

        // Node 3 vs other node toggles the extra cell bit.
        let mut a = Model::new();
        let pa = a.predict(2048, 7, 4, 3, 3, 0, 0x2345);
        let ta = 4 * ((pa.base_p >> 9) as u32) + 2 * u32::from(pa.pr > pa.base_p) + 1;
        let outa = cal_uncorrected_out(&a, &pa);
        assert_eq!(a.pending, (256 * 11 + (8 * ta + (outa >> 9) as u32) as usize, outa));
        let mut b = Model::new();
        let pb = b.predict(2048, 7, 4, 3, 2, 0, 0x2345);
        let tb = 4 * ((pb.base_p >> 9) as u32) + 2 * u32::from(pb.pr > pb.base_p);
        let outb = cal_uncorrected_out(&b, &pb);
        assert_eq!(b.pending, (256 * 11 + (8 * tb + (outb >> 9) as u32) as usize, outb));
        assert_ne!(ta, tb);

        // Max t = 31: b=7, c=1, node==3.
        let mut mx = Model::new();
        mx.shares[4] = 65536;
        mx.bias.fill(1_000_000);
        let pm = mx.predict(4094, 7, 4, 3, 3, 0, 0x2345);
        assert_eq!(pm.base_p, 4094);
        assert_eq!(pm.pr, 4095);
        let outm = cal_uncorrected_out(&mx, &pm);
        assert_eq!(outm, 4095);
        assert_eq!(4 * ((pm.base_p >> 9) as u32) + 2 + 1, 31);
        assert_eq!(mx.pending, (256 * 11 + (8 * 31 + 7) as usize, outm));
    }


    #[test]
    fn round11_r13_inactive_four_way_root_zero_streak_calibration() {
        let cfg = |m: &mut Model| {
            m.z = 1;
        };
        let entry = (1u32, 2048i32, 7u32, 4u32, 4u32, 0x10004u32, 0u32, 0x3456u32);
        cal_test_common(
            "R13",
            12,
            cfg,
            entry,
            |m, p| {
                4 * ((p.base_p >> 9) as u32)
                    + 2 * u32::from(p.pr > p.base_p)
                    + u32::from(m.z > 0)
            },
        );

        // z > 0 vs z == 0 toggles the extra bit.
        let mut a = Model::new();
        a.z = 4;
        let pa = a.predict(2048, 7, 4, 4, 0x10004, 0, 0x3456);
        let ta = 4 * ((pa.base_p >> 9) as u32) + 2 * u32::from(pa.pr > pa.base_p) + 1;
        let outa = cal_uncorrected_out(&a, &pa);
        assert_eq!(a.pending, (256 * 12 + (8 * ta + (outa >> 9) as u32) as usize, outa));
        let mut b = Model::new();
        b.z = 0;
        let pb = b.predict(2048, 7, 4, 4, 0x10004, 0, 0x3456);
        let tb = 4 * ((pb.base_p >> 9) as u32) + 2 * u32::from(pb.pr > pb.base_p);
        let outb = cal_uncorrected_out(&b, &pb);
        assert_eq!(b.pending, (256 * 12 + (8 * tb + (outb >> 9) as u32) as usize, outb));
        assert_ne!(ta, tb);

        // Different four-way node is not R13; its events leave bank 12 untouched.
        let mut offn = Model::new();
        offn.cal.fill((5, 4096));
        let pn = offn.predict(2048, 7, 4, 4, 0x002, 0, 0x3456);
        if offn.pending.0 != usize::MAX {
            assert_ne!(offn.pending.0 / 256, 12);
        }
        let before = offn.cal.clone();
        offn.update(1, &pn);
        for k in 0..offn.cal.len() {
            if k / 256 == 12 {
                assert_eq!(offn.cal[k], before[k]);
            }
        }

        // Max t = 31: b=7, c=1, z > 0.
        let mut mx = Model::new();
        mx.z = 9;
        mx.shares[4] = 65536;
        mx.bias.fill(1_000_000);
        let pm = mx.predict(4094, 7, 4, 4, 0x10004, 0, 0x3456);
        assert_eq!(pm.base_p, 4094);
        assert_eq!(pm.pr, 4095);
        let outm = cal_uncorrected_out(&mx, &pm);
        assert_eq!(outm, 4095);
        assert_eq!(4 * ((pm.base_p >> 9) as u32) + 2 + 1, 31);
        assert_eq!(mx.pending, (256 * 12 + (8 * 31 + 7) as usize, outm));
    }


    #[test]
    fn round11_r14_inactive_four_way_nonroot_calibration() {
        let cfg = |_m: &mut Model| {};
        let entry = (1u32, 2048i32, 7u32, 4u32, 4u32, 2u32, 0u32, 0x4567u32);
        cal_test_common(
            "R14",
            13,
            cfg,
            entry,
            |_m, p| {
                4 * (((p.node >> 8) & 3) as u32)
                    + 2 * u32::from(p.pr > p.base_p)
                    + u32::from(p.node == 2)
            },
        );

        // Node 2 and upper-node lower bits change the cell.
        let mut a = Model::new();
        let pa = a.predict(2048, 7, 4, 4, 2, 0, 0x4567);
        let ta = 4 * (((pa.node >> 8) & 3) as u32)
            + 2 * u32::from(pa.pr > pa.base_p)
            + u32::from(pa.node == 2);
        let outa = cal_uncorrected_out(&a, &pa);
        assert_eq!(a.pending, (256 * 13 + (8 * ta + (outa >> 9) as u32) as usize, outa));
        let mut b = Model::new();
        let pb = b.predict(2048, 7, 4, 4, 0x302, 0, 0x4567);
        let tb = 4 * (((pb.node >> 8) & 3) as u32)
            + 2 * u32::from(pb.pr > pb.base_p)
            + u32::from(pb.node == 2);
        let outb = cal_uncorrected_out(&b, &pb);
        assert_eq!(b.pending, (256 * 13 + (8 * tb + (outb >> 9) as u32) as usize, outb));
        assert_ne!(ta, tb);

        // Root node 0x10004 is not R14; its events leave bank 13 untouched.
        let mut offn = Model::new();
        offn.cal.fill((5, 4096));
        let pn = offn.predict(2048, 7, 4, 4, 0x10004, 0, 0x4567);
        if offn.pending.0 != usize::MAX {
            assert_ne!(offn.pending.0 / 256, 13);
        }
        let before = offn.cal.clone();
        offn.update(1, &pn);
        for k in 0..offn.cal.len() {
            if k / 256 == 13 {
                assert_eq!(offn.cal[k], before[k]);
            }
        }

        // Max t = 14 for this bank: l&3=3, c=1, node!=2.
        let mut mx = Model::new();
        mx.shares[4] = 65536;
        mx.bias.fill(1_000_000);
        let pm = mx.predict(4094, 7, 4, 4, 0x302, 0, 0x4567);
        assert_eq!(pm.base_p, 4094);
        assert_eq!(pm.pr, 4095);
        let outm = cal_uncorrected_out(&mx, &pm);
        assert_eq!(outm, 4095);
        assert_eq!(4 * (((pm.node >> 8) & 3) as u32) + 2 * 1 + 0, 14);
        assert_eq!(mx.pending, (256 * 13 + (8 * 14 + 7) as usize, outm));

        // node == 2 toggles extra bit with l = 0.
        let mut m2 = Model::new();
        m2.shares[4] = 65536;
        m2.bias.fill(1_000_000);
        let p2 = m2.predict(4094, 7, 4, 4, 2, 0, 0x4567);
        let out2 = cal_uncorrected_out(&m2, &p2);
        assert_eq!(out2, 4095);
        assert_eq!(4 * 0 + 2 + 1, 3);
        assert_eq!(m2.pending, (256 * 13 + (8 * 3 + 7) as usize, out2));
    }


    #[test]
    fn round11_r15_inactive_five_way_calibration() {
        let cfg = |_m: &mut Model| {};
        let entry = (1u32, 2048i32, 7u32, 4u32, 5u32, 0u32, 0u32, 0x5678u32);
        cal_test_common(
            "R15",
            14,
            cfg,
            entry,
            |m, p| {
                4 * ((p.node & 7) as u32)
                    + 2 * u32::from(p.pr > p.base_p)
                    + u32::from(round7_k_ref(m, p) != 16)
            },
        );

        // k == 16 vs k == 12 (positive five-way pr >= 256) toggles f.
        let mut low = Model::new();
        low.shares[4] = 65536;
        low.bias.fill(-1_000_000);
        let plo = low.predict(4094, 7, 4, 5, 7, 0, 0x5678);
        assert_eq!(plo.pr, 1);
        assert_eq!(round7_k_ref(&low, &plo), 16);
        let outlo = cal_uncorrected_out(&low, &plo);
        assert_eq!(outlo, 1);
        let tlo = 4 * ((plo.node & 7) as u32)
            + 2 * u32::from(plo.pr > plo.base_p)
            + u32::from(round7_k_ref(&low, &plo) != 16);
        assert_eq!(tlo, 28);
        assert_eq!(low.pending, (256 * 14 + (8 * tlo + (outlo >> 9) as u32) as usize, outlo));

        // Max t = 31: node&7 = 7, c = 1, f = 1.
        let mut mx = Model::new();
        mx.shares[4] = 65536;
        mx.bias.fill(1_000_000);
        let pm = mx.predict(4094, 7, 4, 5, 7, 0, 0x5678);
        assert_eq!(pm.base_p, 4094);
        assert_eq!(pm.pr, 4095);
        assert_eq!(round7_k_ref(&mx, &pm), 12);
        let outm = cal_uncorrected_out(&mx, &pm);
        assert_eq!(outm, 4095);
        assert_eq!(4 * ((pm.node & 7) as u32) + 2 + 1, 31);
        assert_eq!(mx.pending, (256 * 14 + (8 * 31 + 7) as usize, outm));

        // Different node&7 values map to different cells in the same bank.
        let mut a = Model::new();
        let pa = a.predict(2048, 7, 4, 5, 2, 0, 0x5678);
        let ta = 4 * ((pa.node & 7) as u32)
            + 2 * u32::from(pa.pr > pa.base_p)
            + u32::from(round7_k_ref(&a, &pa) != 16);
        let outa = cal_uncorrected_out(&a, &pa);
        assert_eq!(a.pending, (256 * 14 + (8 * ta + (outa >> 9) as u32) as usize, outa));
        let mut b = Model::new();
        let pb = b.predict(2048, 7, 4, 5, 5, 0, 0x5678);
        let tb = 4 * ((pb.node & 7) as u32)
            + 2 * u32::from(pb.pr > pb.base_p)
            + u32::from(round7_k_ref(&b, &pb) != 16);
        let outb = cal_uncorrected_out(&b, &pb);
        assert_eq!(b.pending, (256 * 14 + (8 * tb + (outb >> 9) as u32) as usize, outb));
        assert_ne!(ta, tb);
    }

    type R11WdEntry = (i32, u32, u32, u32, u32, u32, u32);

    fn r11_wd_cell_j(m: &Model, j: usize) -> Option<(usize, i32, u32)> {
        let (i, out) = m.pending;
        if i == usize::MAX {
            return None;
        }
        assert_eq!(i / 256, j, "pending cell {i} is not in bank {j}");
        let a = ((out >> 9) as u32) as usize;
        let rem = i - 256 * j;
        assert!(rem >= a);
        let t = (rem - a) / 8;
        assert_eq!(256 * j + 8 * t + a, i);
        Some((i, out, t as u32))
    }

    fn r11_wd_expected_update(out: i32, bit: u32) -> (i64, i64) {
        let p = i64::from(out);
        let s = 4096 * i64::from(bit) - p;
        let h = (p * (4096 - p) + 2048) >> 12;
        (s, h)
    }

    fn r11_wd_adjust(out: i32, d: i64) -> i32 {
        let p = i64::from(out);
        (out + ((p * (4096 - p) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095)
    }

    fn r11_wd_expected_final(out: i32, s: i64, hess: i64) -> i32 {
        if hess < 4096 {
            return out;
        }
        let d = (4096 * s / (hess + 4096 * 32)).clamp(-3072, 3072);
        r11_wd_adjust(out, d)
    }

    fn r11_wd_pred<F: Fn(&mut Model)>(configure: &F, e: R11WdEntry) -> (Model, Prediction) {
        let mut m = Model::new();
        configure(&mut m);
        let p = m.predict(e.0, e.1, e.2, e.3, e.4, e.5, e.6);
        (m, p)
    }

    fn r11_wd_codec_pair<F: Fn(&mut Model)>(
        configure: F,
        entries: &[(u32, R11WdEntry)],
    ) {
        let mut em = Model::new();
        configure(&mut em);
        let mut es = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, e) in entries {
            es.code_bit(bit, e.0, e.1, e.2, e.3, e.4, e.5, e.6);
        }
        let enc_trace = es.model.trace.clone();
        let bytes = es.enc.finish();
        let mut dm = Model::new();
        configure(&mut dm);
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: dm };
        let mut decoded = Vec::with_capacity(entries.len());
        for &(_, e) in entries {
            decoded.push(ds.code_bit(e.0, e.1, e.2, e.3, e.4, e.5, e.6));
        }
        let want: Vec<u32> = entries.iter().map(|&(b, _)| b).collect();
        assert_eq!(decoded, want);
        assert_eq!(enc_trace, ds.model.trace, "round11 prediction traces differ");
        assert_eq!(es.model.cal, ds.model.cal, "round11 calibration state differs");
        assert_eq!(es.model.pending, ds.model.pending);
        if let Some(last) = enc_trace.last() {
            r8_assert_state_eq(&es.model, &ds.model, last);
        }
        assert!(es.model.cal.iter().any(|&(s, h)| h > 0 && s != 0));
    }

    fn r11_wd_check_mechanics<F: Fn(&mut Model)>(
        j: usize,
        configure: F,
        on: R11WdEntry,
        offs: &[R11WdEntry],
    ) -> (usize, i32, u32) {
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(N_SETS, 573);
        let (mut m, p0) = r11_wd_pred(&configure, on);
        assert_eq!(m.cal.len(), 25 * 256);
        assert!(m.cal.iter().all(|&(s, h)| s == 0 && h == 0));
        assert_ne!(m.pending.0, usize::MAX);
        let (i, out, t) = r11_wd_cell_j(&m, j).expect("gate on must pick its bank");
        assert!(t < 32, "t={t} exceeds 31");
        assert_eq!(p0.final_p, out, "zero state must not adjust output");

        // Gate off: untouched bank and no update in this bank.
        for &off in offs {
            let (mut om, op) = r11_wd_pred(&configure, off);
            let raw = om.pending;
            assert!(
                raw.0 == usize::MAX || raw.0 / 256 != j,
                "gate off unexpectedly picked bank {j}: {:?}",
                raw
            );
            om.update(1, &op);
            for (k, &cell) in om.cal[j * 256..(j + 1) * 256].iter().enumerate() {
                assert_eq!(cell, (0, 0), "gate off touched bank {j} cell {k}");
            }
        }

        // Both bit signs and zero state.
        for bit in [0u32, 1] {
            let (mut bm, bp) = r11_wd_pred(&configure, on);
            bm.update(bit, &bp);
            let want = r11_wd_expected_update(out, bit);
            assert_eq!(bm.cal[i], want);
            assert!(bm.cal.iter().enumerate().all(|(k, &c)| k == i || c == (0, 0)));
        }
        let (s_zero, _) = r11_wd_expected_update(out, 0);
        let (s_one, _) = r11_wd_expected_update(out, 1);
        assert!(s_zero < 0 && s_one > 0);
        assert_eq!(s_one - s_zero, 4096);

        // Adjacent bank and same-bank cell isolation.
        let sentinel = (1_234_567i64, 7_654_321i64);
        let mut am = Model::new();
        configure(&mut am);
        for k in 0..am.cal.len() {
            let bank = k / 256;
            if bank == j - 1 || bank == j + 1 || (bank == j && k != i) {
                am.cal[k] = sentinel;
            }
        }
        let ap = am.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
        assert_eq!(ap.final_p, out, "neighbor banks must not affect output");
        assert_eq!(am.pending.0, i);
        am.update(1, &ap);
        assert_eq!(am.cal[i], r11_wd_expected_update(out, 1));
        for k in 0..am.cal.len() {
            if k == i {
                continue;
            }
            let bank = k / 256;
            if bank == j - 1 || bank == j + 1 || bank == j {
                assert_eq!(am.cal[k], sentinel, "neighbor cell {k} changed");
            } else {
                assert_eq!(am.cal[k], (0, 0), "unrelated bank cell {k} changed");
            }
        }

        // Warm-up boundary (standard 4096 information threshold).
        for &s in &[9900i64, -9900i64] {
            let (mut bm, bp) = r11_wd_pred(&configure, on);
            bm.cal[i] = (s, 4095);
            let below = bm.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
            assert_eq!(below.final_p, out, "below warm-up must not adjust");
            assert_eq!(bp.final_p, out);
            let (mut wm, _) = r11_wd_pred(&configure, on);
            wm.cal[i] = (s, 4096);
            let at = wm.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
            let want = r11_wd_expected_final(out, s, 4096);
            assert_eq!(at.final_p, want);
            if s > 0 {
                assert!(at.final_p > out, "positive evidence must raise output");
            } else {
                assert!(at.final_p < out, "negative evidence must lower output");
            }
        }

        // Clamping d to +-3072.
        let (mut pm, _) = r11_wd_pred(&configure, on);
        pm.cal[i] = (10_000_000, 4096);
        let pos = pm.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
        let raw_pos = 4096i64 * 10_000_000 / (4096 + 4096 * 32);
        assert!(raw_pos > 3072);
        assert_eq!(pos.final_p, r11_wd_adjust(out, 3072));
        assert_eq!(pos.final_p, r11_wd_expected_final(out, 10_000_000, 4096));
        let (mut nm, _) = r11_wd_pred(&configure, on);
        nm.cal[i] = (-10_000_000, 4096);
        let neg = nm.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
        assert!(raw_pos > 3072 && -raw_pos < -3072);
        assert_eq!(neg.final_p, r11_wd_adjust(out, -3072));
        assert_eq!(neg.final_p, r11_wd_expected_final(out, -10_000_000, 4096));

        // Output clamping at both probability edges.
        for &pb in &[1i32, 4095i32] {
            let e = (pb, on.1, on.2, on.3, on.4, on.5, on.6);
            let mut em = Model::new();
            configure(&mut em);
            em.shares = [0; 5];
            let ep = em.predict(e.0, e.1, e.2, e.3, e.4, e.5, e.6);
            let (i2, out2, t2) = r11_wd_cell_j(&em, j).expect("edge entry must hit gate");
            assert!(t2 < 32);
            assert_eq!(ep.final_p, out2);
            let d = if out2 < 2048 { -3072 } else { 3072 };
            em.cal[i2] = (if d > 0 { 10_000_000 } else { -10_000_000 }, 4096);
            let e2 = em.predict(e.0, e.1, e.2, e.3, e.4, e.5, e.6);
            let p = i64::from(out2);
            let raw = out2 + ((p * (4096 - p) * d + (1 << 23)) >> 24) as i32;
            assert_eq!(e2.final_p, raw.clamp(1, 4095));
            assert!(
                raw <= 0 || raw >= 4096,
                "edge clamp not exercised: pb={pb} out2={out2} raw={raw}"
            );
        }

        // Halving at 1 << 26, and just below it.
        let p_i64 = i64::from(out);
        let delta = (p_i64 * (4096 - p_i64) + 2048) >> 12;
        let (mut hm, _) = r11_wd_pred(&configure, on);
        hm.cal[i] = (1001, (1 << 26) - delta - 1);
        let hp = hm.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
        hm.update(1, &hp);
        let (ds1, _) = r11_wd_expected_update(out, 1);
        assert_eq!(hm.cal[i], (1001 + ds1, (1 << 26) - 1));
        let (mut hm2, _) = r11_wd_pred(&configure, on);
        hm2.cal[i] = (1001, (1 << 26) - delta);
        let hp2 = hm2.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
        hm2.update(0, &hp2);
        let (ds0, _) = r11_wd_expected_update(out, 0);
        assert_eq!(hm2.cal[i], ((1001 + ds0) / 2, 1 << 25));

        (i, out, t)
    }

    #[test]
    fn round11_r16_six_way_calibration() {
        let on = (2048i32, 7u32, 4u32, 6u32, 6u32, 55u32, 0u32);
        let offs = [
            (2048, 7, 4, 5, 5, 55, 0),
            (2048, 7, 4, 7, 7, 55, 0),
            (2048, 7, 0, 2, 0, 0, 0),
            (2048, 7, 2, 3, 2, 0, 0),
        ];
        let (i, out, t) =
            r11_wd_check_mechanics(15, |m| m.six = 3, on, &offs);
        assert_eq!(i, 256 * 15 + 8 * t as usize + (out >> 9) as usize);
        for &(six, node, pbase) in &[
            (0u32, 6u32, 2048i32),
            (3, 0x206, 2048),
            (7, 6, 3072),
            (99, 0x506, 1),
            (99, 6, 4095),
        ] {
            let mut m = Model::new();
            m.six = six;
            let p = m.predict(pbase, 7, 4, 6, node, 55, 0);
            let (_, _, tt) = r11_wd_cell_j(&m, 15).expect("on");
            let c = u32::from(p.pr > p.base_p);
            let want = 4 * six.min(7) + 2 * c + u32::from(node == 6);
            assert_eq!(tt, want);
            assert!(tt <= 31);
        }
        let entries: Vec<(u32, R11WdEntry)> = (0..24)
            .map(|k| {
                let bit = u32::from(k % 3 != 0);
                let node = match k % 3 {
                    0 => 6,
                    1 => 0x206,
                    _ => 0x506,
                };
                let pb = match k % 5 {
                    0 => 1,
                    4 => 4095,
                    _ => 2048,
                };
                (bit, (pb, 7, 4, 6, node, 55, 0))
            })
            .collect();
        r11_wd_codec_pair(|m| m.six = 5, &entries);
    }

    #[test]
    fn round11_r17_seven_way_calibration() {
        let on = (2048i32, 7u32, 4u32, 7u32, 0x307u32, 55u32, 0u32);
        let offs = [
            (2048, 7, 4, 5, 5, 55, 0),
            (2048, 7, 0, 2, 0, 0, 0),
            (2048, 7, 2, 3, 2, 0, 0),
            (2048, 7, 4, 6, 6, 55, 0),
        ];
        let (i, out, t) = r11_wd_check_mechanics(16, |_m| {}, on, &offs);
        assert_eq!(i, 256 * 16 + 8 * t as usize + (out >> 9) as usize);
        for &(node, pbase) in &[
            (7u32, 2048i32),
            (0x307, 2048),
            (0x607, 3072),
            (0x107, 1),
            (0x607, 4095),
        ] {
            let mut m = Model::new();
            let p = m.predict(pbase, 7, 4, 7, node, 55, 0);
            let (_, _, tt) = r11_wd_cell_j(&m, 16).expect("on");
            let c = u32::from(p.pr > p.base_p);
            let l = node >> 8;
            let want = 4 * l + 2 * c + u32::from(node == 7);
            assert_eq!(tt, want);
            assert!(tt <= 31);
            assert_eq!(l, node >> 8);
        }
        let entries: Vec<(u32, R11WdEntry)> = (0..24)
            .map(|k| {
                let bit = u32::from(k % 3 != 0);
                let node = match k % 4 {
                    0 => 7,
                    1 => 0x207,
                    2 => 0x407,
                    _ => 0x607,
                };
                let pb = match k % 5 {
                    0 => 1,
                    4 => 4095,
                    _ => 2048,
                };
                (bit, (pb, 7, 4, 7, node, 55, 0))
            })
            .collect();
        r11_wd_codec_pair(|_m| {}, &entries);
    }

    #[test]
    fn round11_r18_eight_way_low_calibration() {
        let on = (2048i32, 7u32, 4u32, 8u32, 0x208u32, 55u32, 0u32);
        let offs = [
            (2048, 7, 4, 5, 5, 55, 0),
            (2048, 7, 0, 2, 0, 0, 0),
            (2048, 7, 2, 3, 2, 0, 0),
            (2048, 7, 4, 8, 0x408, 55, 0),
        ];
        let (i, out, t) = r11_wd_check_mechanics(17, |_m| {}, on, &offs);
        assert_eq!(i, 256 * 17 + 8 * t as usize + (out >> 9) as usize);
        for &(scan_len, node, pbase) in &[
            (0u32, 0x008u32, 2048i32),
            (0, 0x208, 1),
            (0, 0x308, 4095),
            (8, 0x008, 2048),
            (8, 0x308, 3072),
        ] {
            let mut m = Model::new();
            m.scan_len = scan_len as usize;
            let p = m.predict(pbase, 7, 4, 8, node, 55, 0);
            let (_, _, tt) = r11_wd_cell_j(&m, 17).expect("on");
            let c = u32::from(p.pr > p.base_p);
            let f = u32::from(scan_len >= 8);
            let l = node >> 8;
            assert!(l < 4);
            let want = 4 * l + 2 * c + f;
            assert_eq!(tt, want);
            assert!(tt <= 31);
        }
        let entries: Vec<(u32, R11WdEntry)> = (0..24)
            .map(|k| {
                let bit = u32::from(k % 3 != 0);
                let node = match k % 4 {
                    0 => 0x008,
                    1 => 0x108,
                    2 => 0x208,
                    _ => 0x308,
                };
                let pb = match k % 5 {
                    0 => 1,
                    4 => 4095,
                    _ => 2048,
                };
                (bit, (pb, 7, 4, 8, node, 55, 0))
            })
            .collect();
        r11_wd_codec_pair(|_m| {}, &entries);
    }

    #[test]
    fn round11_r19_eight_plus_high_calibration() {
        let on = (2048i32, 7u32, 4u32, 8u32, 0x708u32, 55u32, 0u32);
        let offs = [
            (2048, 7, 4, 5, 5, 55, 0),
            (2048, 7, 0, 2, 0, 0, 0),
            (2048, 7, 2, 3, 2, 0, 0),
            (2048, 7, 4, 8, 0x208, 55, 0),
            (2048, 7, 4, 7, 7, 55, 0),
            (2048, 7, 4, 6, 6, 55, 0),
        ];
        let (i, out, t) = r11_wd_check_mechanics(18, |_m| {}, on, &offs);
        assert_eq!(i, 256 * 18 + 8 * t as usize + (out >> 9) as usize);
        let cases: &[(u32, u32, u32, i32)] = &[
            (8, 0u32, 0x408, 2048),
            (8, 0, 0x508, 1),
            (8, 0, 0x608, 4095),
            (8, 8, 0x708, 3072),
            (9, 0, 9, 2048),
            (10, 0, 10, 2048),
            (12, 0, 12, 1),
            (12, 0, 0x20C, 4095),
            (13, 0, 13, 3072),
            (16, 0, 16, 2048),
            (16, 0, 0x810, 2048),
        ];
        for &(nsym, scan_len, node, pbase) in cases {
            let mut m = Model::new();
            m.scan_len = scan_len as usize;
            let p = m.predict(pbase, 7, 4, nsym, node, 55, 0);
            let (_, _, tt) = r11_wd_cell_j(&m, 18).expect("on");
            let c = u32::from(p.pr > p.base_p);
            let f = u32::from(scan_len >= 8);
            let l = node >> 8;
            let want = if nsym == 8 {
                4 * l + 2 * c + f
            } else {
                4 * (nsym - 9).min(3) + 2 * c + u32::from(node == nsym)
            };
            assert_eq!(tt, want, "nsym={nsym} node={node:#x}");
            assert!(tt <= 31);
        }
        let entries: Vec<(u32, R11WdEntry)> = (0..24)
            .map(|k| {
                let bit = u32::from(k % 3 != 0);
                let (nsym, node) = match k % 5 {
                    0 => (8u32, 0x408u32),
                    1 => (8, 0x708),
                    2 => (9, 9),
                    3 => (12, 0x20C),
                    _ => (16, 0x810),
                };
                let pb = match k % 5 {
                    0 => 1,
                    4 => 4095,
                    _ => 2048,
                };
                (bit, (pb, 7, 4, nsym, node, 55, 0))
            })
            .collect();
        r11_wd_codec_pair(|_m| {}, &entries);
    }

    #[test]
    fn round11_r20_bool_entry_calibration() {
        let on = (2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32);
        let offs = [
            (2048, 7, 0, 2, 0, 0, 0),
            (2048, 7, 4, 5, 5, 55, 0),
            (2048, 7, 2, 3, 2, 0, 0),
        ];
        // First off entry is gated off by bool_run != 0 via configured closure below.
        let (i, out, t) =
            r11_wd_check_mechanics(19, |m| { m.prev_kind = 2; m.bool_run = 0; }, on, &offs[1..]);
        assert_eq!(i, 256 * 19 + 8 * t as usize + (out >> 9) as usize);
        // Explicit bool continuation gate off.
        {
            let mut m = Model::new();
            m.prev_kind = 2;
            m.bool_run = 1;
            let p = m.predict(on.0, on.1, on.2, on.3, on.4, on.5, on.6);
            assert!(m.pending.0 == usize::MAX || m.pending.0 / 256 != 19);
            m.update(1, &p);
            assert!(m.cal[19 * 256..20 * 256].iter().all(|&c| c == (0, 0)));
        }
        for &(pbase, prev_kind) in &[
            (1i32, 5u32),
            (511, 2),
            (512, 5),
            (1024, 2),
            (2048, 5),
            (3584, 2),
            (4095, 5),
            (4095, 2),
        ] {
            let mut m = Model::new();
            m.prev_kind = prev_kind;
            m.bool_run = 0;
            let p = m.predict(pbase, 7, 0, 2, 0, 0, 0);
            let (_, _, tt) = r11_wd_cell_j(&m, 19).expect("on");
            let b = (p.base_p >> 9) as u32;
            let c = u32::from(p.pr > p.base_p);
            let want = 4 * b + 2 * c + u32::from(prev_kind == 2);
            assert_eq!(tt, want);
            assert!(tt <= 31);
        }
        // Warm R20 by alternating bool entry (kind 0) with literals (kind 2),
        // which resets bool_run and sets prev_kind == 2 for the next bool.
        let mut entries: Vec<(u32, R11WdEntry)> = Vec::new();
        for k in 0..32u32 {
            if k % 2 == 0 {
                let bit = u32::from((k / 2) % 3 != 0);
                let pb = match (k / 2) % 5 {
                    0 => 1,
                    4 => 4095,
                    _ => 2048,
                };
                entries.push((bit, (pb, 7, 0, 2, 0, 0, 0)));
            } else {
                let bit = u32::from(k % 4 == 1);
                entries.push((bit, (2048, 7, 2, 2, 1, 0, 0)));
            }
        }
        r11_wd_codec_pair(|m| m.prev_kind = 5, &entries);
    }

    fn cal_warm(j: usize) -> i64 {
        if j == 21 || j == 22 { 65536 } else { 4096 }
    }

    fn cal_expected_out(base_out: i32, s: i64, hess: i64, warm: i64) -> i32 {
        if hess < warm {
            return base_out;
        }
        let d = (4096 * s / (hess + 4096 * 32)).clamp(-3072, 3072);
        let p = i64::from(base_out);
        (base_out + ((p * (4096 - p) * d + (1 << 23)) >> 24) as i32).clamp(1, 4095)
    }

    fn cal_codec_check<F: Fn() -> Model>(
        name: &str,
        j: usize,
        make: F,
        entries: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) {
        let mut es = EncState { enc: BitEncoder::new(), model: make() };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            es.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let etrace = es.model.trace.clone();
        let ecal = es.model.cal.clone();
        let epending = es.model.pending;
        let bytes = es.enc.finish();
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: make() };
        for (ei, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            let got = ds.code_bit(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(got, bit, "{name} codec entry {ei}");
        }
        assert_eq!(etrace, ds.model.trace, "{name} codec traces differ");
        assert_eq!(ecal, ds.model.cal, "{name} codec cal states differ");
        assert_eq!(epending, ds.model.pending, "{name} codec pending differs");
        let mut nonzero = 0usize;
        for (cell, &(sv, hv)) in ecal.iter().enumerate() {
            if (sv != 0 || hv != 0) && cell / 256 == j {
                nonzero += 1;
            }
        }
        assert!(nonzero > 0, "{name} codec did not trigger gate");
    }

    fn cal_check_gate_off<F: Fn() -> Model, P: Fn(&mut Model) -> Prediction>(
        name: &str,
        j: usize,
        make_off: F,
        predict_off: P,
    ) {
        let warm = cal_warm(j);
        let mut a = make_off();
        for cell in &mut a.cal[256 * j..256 * (j + 1)] {
            *cell = (1 << 30, warm * 4);
        }
        let before = a.cal[256 * j..256 * (j + 1)].to_vec();
        let p1 = predict_off(&mut a);
        assert!(
            a.pending.0 == usize::MAX || a.pending.0 / 256 != j,
            "{name} gate off selected bank"
        );
        let mut b = make_off();
        let p2 = predict_off(&mut b);
        assert_eq!(p1, p2, "{name} gate off read bank {j}");
        assert_eq!(&a.cal[256 * j..256 * (j + 1)], &before[..]);
        let mut c = make_off();
        let pc = predict_off(&mut c);
        let before_c = c.cal[256 * j..256 * (j + 1)].to_vec();
        c.update(1, &pc);
        assert_eq!(&c.cal[256 * j..256 * (j + 1)], &before_c[..]);
    }

    fn cal_verify_common<F, P, T>(
        name: &str,
        j: usize,
        pbase: i32,
        make: F,
        do_predict: P,
        t_of: T,
    ) where
        F: Fn() -> Model,
        P: Fn(&mut Model, i32) -> Prediction,
        T: Fn(&Model, &Prediction) -> u32,
    {
        let warm = cal_warm(j);
        let mut fresh = Model::new();
        assert_eq!(fresh.cal.len(), 25 * 256, "{name} cal size");
        assert!(fresh.cal.iter().all(|&c| c == (0, 0)), "{name} cal starts zero");
        assert_eq!(fresh.pending, (usize::MAX, 0), "{name} pending starts clear");

        let mut m0 = make();
        let p0 = do_predict(&mut m0, pbase);
        let t = t_of(&m0, &p0);
        assert!(t <= 31, "{name} t={t} exceeds 31");
        let out = p0.final_p;
        let a = (out >> 9) as u32;
        let idx = 256 * j + (8 * t + a) as usize;
        assert_eq!(m0.pending, (idx, out), "{name} pending index/value");
        assert!(m0.cal.iter().all(|&c| c == (0, 0)), "{name} predict mutated cal");

        // Adjacent cells in the same bank and the two neighbouring banks are inert.
        let same_cell = if idx % 256 == 0 {
            idx + 1
        } else {
            idx - 1
        };
        let mut neighbors = vec![same_cell];
        if j > 0 {
            neighbors.push(idx - 256);
        }
        if j < 24 {
            neighbors.push(idx + 256);
        }
        for other in neighbors {
            let mut m = make();
            m.cal[other] = (1 << 22, warm * 3);
            let saved = m.cal[other];
            let p = do_predict(&mut m, pbase);
            assert_eq!(p.final_p, out, "{name} neighbor cell {other} leaked");
            assert_eq!(m.pending, (idx, out), "{name} neighbor changed pending");
            assert_eq!(m.cal[other], saved, "{name} predict touched neighbor");
        }

        // Below and at warm-up, for both correction signs.
        let denom = warm + 4096 * 32;
        let s_test = denom / 8;
        for &s in &[s_test, -s_test] {
            let mut mb = make();
            mb.cal[idx] = (s, warm - 1);
            let pb = do_predict(&mut mb, pbase);
            assert_eq!(pb.final_p, out, "{name} below warm changed out");
            assert_eq!(mb.pending, (idx, out), "{name} below warm pending");
            let mut ma = make();
            ma.cal[idx] = (s, warm);
            let pa = do_predict(&mut ma, pbase);
            let want = cal_expected_out(out, s, warm, warm);
            assert_eq!(pa.final_p, want, "{name} at warm s={s}");
            assert_ne!(pa.final_p, out, "{name} at warm s={s} did not move");
            assert_eq!(ma.pending, (idx, out), "{name} at warm pending");
            if s > 0 {
                assert!(pa.final_p > out, "{name} positive correction direction");
            } else {
                assert!(pa.final_p < out, "{name} negative correction direction");
            }
        }

        // Update from zero: both bit signs, exact score and information update.
        let delta = (i64::from(out) * (4096 - i64::from(out)) + 2048) >> 12;
        for bit in [0u32, 1] {
            let mut m = make();
            let p = do_predict(&mut m, pbase);
            assert_eq!(m.pending, (idx, out));
            m.update(bit, &p);
            assert_eq!(
                m.cal[idx],
                (4096 * i64::from(bit) - i64::from(out), delta),
                "{name} update bit {bit}"
            );
            for (cell, &c) in m.cal.iter().enumerate() {
                if cell != idx {
                    assert_eq!(c, (0, 0), "{name} update touched cell {cell}");
                }
            }
        }

        // Halving at 1<<26, and no halving just below it.
        for bit in [0u32, 1] {
            let s0: i64 = if bit == 0 { -200001 } else { 200001 };
            let s_new = s0 + 4096 * i64::from(bit) - i64::from(out);
            let mut m = make();
            m.cal[idx] = (s0, (1 << 26) - delta);
            let p = do_predict(&mut m, pbase);
            assert_eq!(m.pending, (idx, out));
            m.update(bit, &p);
            assert_eq!(m.cal[idx], (s_new / 2, 1 << 25), "{name} halving bit {bit}");
            let mut m2 = make();
            m2.cal[idx] = (s0, (1 << 26) - delta - 1);
            let p2 = do_predict(&mut m2, pbase);
            assert_eq!(m2.pending, (idx, out));
            m2.update(bit, &p2);
            assert_eq!(m2.cal[idx], (s_new, (1 << 26) - 1), "{name} below halving bit {bit}");
        }

        // d clamping at +/-3072.
        let s_big = (denom * 3200 / 4096) + 1000;
        for &s in &[s_big, -s_big] {
            let d_raw = 4096 * s / denom;
            assert!(d_raw.abs() > 3072, "{name} d_raw={d_raw}");
            let mut m = make();
            m.cal[idx] = (s, warm);
            let p = do_predict(&mut m, pbase);
            let want = cal_expected_out(out, s, warm, warm);
            assert_eq!(p.final_p, want, "{name} d clamp s={s}");
            let d = d_raw.clamp(-3072, 3072);
            let p64 = i64::from(out);
            let raw = (i64::from(out) + ((p64 * (4096 - p64) * d + (1 << 23)) >> 24))
                .clamp(1, 4095) as i32;
            assert_eq!(p.final_p, raw, "{name} clamped reference s={s}");
        }

        // Output clamp at 1 and 4095, driven by a huge mixer bias.
        let sel = p0.sel;
        let mut mhi = make();
        mhi.bias[sel] = 2_000_000;
        let phi = do_predict(&mut mhi, 4095);
        assert_eq!(phi.final_p, 4095, "{name} upper extreme");
        let thi = t_of(&mhi, &phi);
        assert!(thi <= 31);
        let idx_hi = 256 * j + (8 * thi + ((phi.final_p >> 9) as u32)) as usize;
        mhi.cal[idx_hi] = (s_big, warm);
        let phi2 = do_predict(&mut mhi, 4095);
        assert_eq!(mhi.pending, (idx_hi, 4095), "{name} upper clamp pending");
        let raw_hi = 4095i64
            + ((i64::from(4095) * 1 * 3072 + (1 << 23)) >> 24);
        assert!(raw_hi > 4095);
        assert_eq!(phi2.final_p, 4095, "{name} upper output clamp");
        assert_eq!(phi2.final_p, cal_expected_out(4095, s_big, warm, warm));

        let mut mlo = make();
        mlo.bias[sel] = -2_000_000;
        let plo = do_predict(&mut mlo, 1);
        assert_eq!(plo.final_p, 1, "{name} lower extreme");
        let tlo = t_of(&mlo, &plo);
        assert!(tlo <= 31);
        let idx_lo = 256 * j + (8 * tlo + ((plo.final_p >> 9) as u32)) as usize;
        mlo.cal[idx_lo] = (-s_big, warm);
        let plo2 = do_predict(&mut mlo, 1);
        assert_eq!(mlo.pending, (idx_lo, 1), "{name} lower clamp pending");
        let raw_lo = 1i64
            + ((i64::from(1) * 4095 * -3072 + (1 << 23)) >> 24);
        assert!(raw_lo < 1);
        assert_eq!(plo2.final_p, 1, "{name} lower output clamp");
        assert_eq!(plo2.final_p, cal_expected_out(1, -s_big, warm, warm));
    }

    fn r21_cal_make() -> Model {
        let mut m = Model::new();
        m.bool_run = 5;
        m.hist = 0x12_3401;
        m
    }

    #[test]
    fn round11_r21_bool_continuation_bank20() {
        let (j, pbase) = (20usize, 2048i32);
        cal_check_gate_off(
            "R21",
            j,
            Model::new,
            |m| m.predict(2048, 7, 0, 2, 0, 0, 0),
        );
        cal_verify_common(
            "R21",
            j,
            pbase,
            r21_cal_make,
            |m, pb| m.predict(pb, 7, 0, 2, 0, 0, 0),
            |m, p| 4 * m.bool_run.min(7) + 2 * u32::from(p.pr > p.base_p) + (m.hist & 1),
        );
        for &(bool_run, hist, pb) in &[
            (1u32, 0u32, 1i32),
            (3, 1, 2048),
            (7, 0, 4095),
            (8, 1, 1),
            (99, 1, 1),
        ] {
            let mut m = Model::new();
            m.bool_run = bool_run;
            m.hist = hist;
            let p = m.predict(pb, 7, 0, 2, 0, 0, 0);
            let t = 4 * bool_run.min(7) + 2 * u32::from(p.pr > p.base_p) + hist;
            assert!(t <= 31, "R21 t={t}");
            assert_eq!(
                m.pending.0,
                256 * 20 + (8 * t + ((p.final_p >> 9) as u32)) as usize
            );
        }
        cal_codec_check(
            "R21",
            j,
            r21_cal_make,
            &[
                (1, 1234, 7, 0, 2, 0, 0, 0),
                (0, 2345, 7, 0, 2, 0, 0, 0),
                (1, 3456, 8, 0, 2, 0, 0, 0),
                (0, 456, 8, 0, 2, 0, 0, 0),
            ],
        );
    }

    fn r22_cal_make() -> Model {
        let mut m = Model::new();
        m.prev_kind = 2;
        m.scan_len = 4;
        m.scan_cursor = 0;
        m.prev_entry = 5;
        for i in 0..4usize {
            m.scan_list[i] = (((3 + i) as u16) << 3) | (i as u16 & 7);
        }
        m
    }

    #[test]
    fn round11_r22_sign_reliability_bank21() {
        let (j, pbase) = (21usize, 2048i32);
        cal_check_gate_off(
            "R22",
            j,
            || {
                let mut m = Model::new();
                m.prev_kind = 2;
                m
            },
            |m| m.predict(2048, 7, 2, 1, 0, 0, 0),
        );
        cal_verify_common(
            "R22",
            j,
            pbase,
            r22_cal_make,
            |m, pb| m.predict(pb, 7, 2, 1, 0, 0, 0),
            |m, p| {
                4 * (m.prev_entry & 7)
                    + 2 * u32::from(m.scan_cursor == 0)
                    + u32::from(p.pr > p.base_p)
            },
        );
        for &(cursor, prev_entry, pb) in &[
            (0usize, 0u32, 1i32),
            (0, 7, 2048),
            (1, 7, 4095),
            (3, 6, 1),
        ] {
            let mut m = r22_cal_make();
            m.scan_cursor = cursor;
            m.prev_entry = prev_entry;
            let p = m.predict(pb, 7, 2, 1, 0, 0, 0);
            let t = 4 * (prev_entry & 7)
                + 2 * u32::from(cursor == 0)
                + u32::from(p.pr > p.base_p);
            assert!(t <= 31, "R22 t={t}");
            assert_eq!(
                m.pending.0,
                256 * 21 + (8 * t + ((p.final_p >> 9) as u32)) as usize
            );
            if prev_entry & 7 == 7 && cursor == 0 && p.pr > p.base_p {
                assert_eq!(t, 31);
            }
        }
        cal_codec_check(
            "R22",
            j,
            r22_cal_make,
            &[
                (1, 1234, 7, 2, 1, 0, 0, 0),
                (0, 2345, 7, 2, 1, 0, 0, 0),
                (1, 3456, 8, 2, 1, 0, 0, 0),
                (0, 456, 8, 2, 1, 0, 0, 0),
                (1, 1500, 7, 0, 2, 0, 0, 0),
            ],
        );
    }

    fn r23_cal_make() -> Model {
        let mut m = Model::new();
        m.prev_kind = 3;
        m.r4_q = 5;
        m.scan_len = 0;
        m.scan_cursor = 0;
        m
    }

    #[test]
    fn round11_r23_unary_quotient_reliability_bank22() {
        let (j, pbase) = (22usize, 2048i32);
        cal_check_gate_off(
            "R23",
            j,
            r22_cal_make,
            |m| m.predict(2048, 7, 2, 1, 0, 0, 0),
        );
        cal_verify_common(
            "R23",
            j,
            pbase,
            r23_cal_make,
            |m, pb| m.predict(pb, 7, 2, 1, 0, 0, 0),
            |m, p| {
                4 * m.r4_q.min(7)
                    + 2 * u32::from(m.prev_kind == 3)
                    + u32::from(p.pr > p.base_p)
            },
        );
        for &(r4_q, prev_kind, pb) in &[
            (0u32, 3u32, 1i32),
            (3, 3, 2048),
            (7, 3, 1),
            (7, 2, 4095),
            (12, 3, 2048),
        ] {
            let mut m = r23_cal_make();
            m.r4_q = r4_q;
            m.prev_kind = prev_kind;
            let p = m.predict(pb, 7, 2, 1, 0, 0, 0);
            let t = 4 * r4_q.min(7)
                + 2 * u32::from(prev_kind == 3)
                + u32::from(p.pr > p.base_p);
            assert!(t <= 31, "R23 t={t}");
            assert_eq!(
                m.pending.0,
                256 * 22 + (8 * t + ((p.final_p >> 9) as u32)) as usize
            );
            if r4_q >= 7 && prev_kind == 3 && p.pr > p.base_p {
                assert_eq!(t, 31);
            }
        }
        cal_codec_check(
            "R23",
            j,
            r23_cal_make,
            &[
                (1, 1234, 7, 2, 1, 0, 0, 0),
                (0, 2345, 7, 2, 1, 0, 0, 0),
                (1, 3456, 8, 2, 1, 0, 0, 0),
                (0, 456, 8, 2, 1, 0, 0, 0),
            ],
        );
    }

    #[test]
    fn round11_r24_wide_literal_bitplane_reliability_bank23() {
        let (j, pbase) = (23usize, 2048i32);
        cal_check_gate_off(
            "R24",
            j,
            r23_cal_make,
            |m| m.predict(2048, 7, 2, 1, 0, 0, 0),
        );
        cal_verify_common(
            "R24",
            j,
            pbase,
            Model::new,
            |m, pb| m.predict(pb, 7, 2, 4, 2, 0, 0),
            |_m, p| {
                4 * p.node.min(7)
                    + 2 * u32::from(p.node + 1 == p.nsym)
                    + u32::from(p.pr > p.base_p)
            },
        );
        for &(node, nsym, pb) in &[
            (0u32, 2u32, 1i32),
            (1, 2, 2048),
            (7, 8, 1),
            (6, 8, 4095),
            (3, 5, 2048),
        ] {
            let mut m = Model::new();
            let p = m.predict(pb, 7, 2, nsym, node, 0, 0);
            let t = 4 * node.min(7)
                + 2 * u32::from(node + 1 == nsym)
                + u32::from(p.pr > p.base_p);
            assert!(t <= 31, "R24 t={t}");
            assert_eq!(
                m.pending.0,
                256 * 23 + (8 * t + ((p.final_p >> 9) as u32)) as usize
            );
            if node == 7 && nsym == 8 && p.pr > p.base_p {
                assert_eq!(t, 31);
            }
        }
        cal_codec_check(
            "R24",
            j,
            Model::new,
            &[
                (1, 1234, 7, 2, 4, 2, 0, 0),
                (0, 2345, 7, 2, 4, 1, 0, 0),
                (1, 3456, 8, 2, 5, 3, 0, 0),
                (0, 456, 8, 2, 8, 7, 0, 0),
            ],
        );
    }

    #[test]
    fn round11_r25_unary_bypass_reliability_bank24() {
        let (j, pbase) = (24usize, 2048i32);
        cal_check_gate_off(
            "R25",
            j,
            Model::new,
            |m| m.predict(2048, 7, 0, 2, 0, 0, 0),
        );
        cal_verify_common(
            "R25",
            j,
            pbase,
            Model::new,
            |m, pb| m.predict(pb, 7, 1, 1, 0, 0, 0),
            |_m, p| {
                4 * p.node.min(7)
                    + 2 * u32::from(p.kind == 1)
                    + u32::from(p.pr > p.base_p)
            },
        );
        for &(kind, node, nsym, pb) in &[
            (1u32, 0u32, 1u32, 1i32),
            (1, 7, 1, 2048),
            (1, 7, 1, 1),
            (3, 0, 5, 2048),
            (3, 7, 12, 4095),
            (3, 4, 6, 1),
        ] {
            let mut m = Model::new();
            let p = m.predict(pb, 7, kind, nsym, node, 0, 0);
            let t = 4 * node.min(7)
                + 2 * u32::from(kind == 1)
                + u32::from(p.pr > p.base_p);
            assert!(t <= 31, "R25 t={t}");
            assert_eq!(
                m.pending.0,
                256 * 24 + (8 * t + ((p.final_p >> 9) as u32)) as usize
            );
            if kind == 1 && node >= 7 && p.pr > p.base_p {
                assert_eq!(t, 31);
            }
        }
        cal_codec_check(
            "R25",
            j,
            Model::new,
            &[
                (1, 1234, 7, 1, 1, 0, 0, 0),
                (0, 2345, 7, 1, 1, 0, 0, 0),
                (1, 3456, 8, 3, 4, 2, 0, 0),
                (0, 456, 8, 3, 4, 1, 0, 0),
            ],
        );
    }

    fn r12_model(end: u32, scan_i: u32, tc: u32) -> Model {
        let mut m = root_state(end, scan_i, tc);
        m.bit_pos = 64;
        m
    }

    fn r12_xy(m: &Model) -> (u32, u32) {
        let r = scan_r(m.scan_end, m.scan_i);
        let (x, y) = XY[r.saturating_sub(1) as usize];
        (u32::from(x), u32::from(y))
    }

    fn r12_set(m: &mut Model, dx: u32, dy: u32, v: u8) {
        let (x, y) = r12_xy(m);
        m.plane[(32 * (x + dx) + (y + dy)) as usize] = v;
    }

    fn r12_g(m: &Model) -> u32 {
        let (x, y) = r12_xy(m);
        let geo_m = x.min(y);
        let geo_side = u32::from(x > y);
        4 * geo_side + 2 * u32::from(geo_m == 0) + u32::from(m.scan_end >= 128)
    }

    fn r12_expected_f(m: &Model, j: usize) -> i32 {
        let (x, y) = r12_xy(m);
        let p = |dx: u32, dy: u32| scan_plane_at(&m.plane, x + dx, y + dy);
        let (u, v) = (p(1, 0), p(0, 1));
        let (a2, b2, c2) = (p(2, 0), p(0, 2), p(1, 1));
        let raw = match j {
            0 => u as i32 - v as i32,
            1 => (u + v) as i32 - (a2 + b2) as i32,
            2 => 2 * (c2 as i32) - (a2 + b2) as i32,
            3 => (u * v) as i32 - ((u + v) / 2) as i32,
            4 => (p(3, 0) + p(0, 3)) as i32 - (a2 + b2) as i32,
            _ => unreachable!(),
        };
        raw.clamp(-3, 3)
    }

    fn r12_todo_entry(m: &Model, j: u8) -> Option<(u32, i32)> {
        m.todo[..m.used]
            .iter()
            .find(|&&(tj, _, _)| tj == j)
            .map(|&(_, i, f)| (u32::from(i), i32::from(f)))
    }

    fn r12_predict_root(m: &mut Model) -> Prediction {
        m.predict(2048, 7, 4, 4, 0x0001_0004, 0, 0)
    }

    fn r12_check_feature<Fp, Fm>(id: usize, plus: Fp, minus: Fm)
    where
        Fp: Fn(&mut Model),
        Fm: Fn(&mut Model),
    {
        let j = id - 1;
        for &(end, scan_i, exp_g) in &[(127u32, 100u32, 4u32), (128u32, 101u32, 5u32)] {
            let make_plus = || {
                let mut m = r12_model(end, scan_i, 5);
                plus(&mut m);
                m
            };
            let make_minus = || {
                let mut m = r12_model(end, scan_i, 5);
                minus(&mut m);
                m
            };
            let mut m0 = make_plus();
            assert_eq!(r12_g(&m0), exp_g);
            let p0 = r12_predict_root(&mut m0);
            let f = r12_expected_f(&m0, j);
            assert_ne!(f, 0);
            assert_eq!(r12_todo_entry(&m0, j as u8), Some((exp_g, f)));
            assert!(m0.used <= 10);

            let mut mp = make_plus();
            mp.slope[j][exp_g as usize] = (4096 * 64, 0);
            let pp = r12_predict_root(&mut mp);
            assert_eq!(
                pp.final_p,
                (p0.final_p + (f * 64).clamp(-384, 384)).clamp(1, 4095),
                "id={id} end={end} positive slope"
            );
            let mut mn = make_plus();
            mn.slope[j][exp_g as usize] = (-4096 * 64, 0);
            let pn = r12_predict_root(&mut mn);
            assert_eq!(
                pn.final_p,
                (p0.final_p - (f * 64).clamp(-384, 384)).clamp(1, 4095),
                "id={id} end={end} negative slope"
            );

            let mut mminus = make_minus();
            let fm = r12_expected_f(&mminus, j);
            assert_eq!(fm, -f, "id={id} mirrored feature");
            let p0m = r12_predict_root(&mut mminus);
            assert_eq!(r12_todo_entry(&mminus, j as u8), Some((exp_g, fm)));
            let mut mpos = make_minus();
            mpos.slope[j][exp_g as usize] = (4096 * 64, 0);
            let ppos = r12_predict_root(&mut mpos);
            assert_eq!(
                ppos.final_p,
                (p0m.final_p - (f * 64).clamp(-384, 384)).clamp(1, 4095),
                "id={id} end={end} inverted feature"
            );

            for bit in [0u32, 1] {
                let mut ml = make_plus();
                let pl = r12_predict_root(&mut ml);
                assert_eq!(r12_todo_entry(&ml, j as u8), Some((exp_g, f)));
                ml.update(bit, &pl);
                let fi = i64::from(f);
                let want = (
                    fi * (4096 * i64::from(bit) - i64::from(pl.final_p)),
                    fi * fi,
                );
                assert_eq!(
                    ml.slope[j][exp_g as usize], want,
                    "id={id} learn bit={bit}"
                );
                assert_eq!(ml.used, 0);
            }

            let mut train = make_plus();
            let p_train = r12_predict_root(&mut train);
            train.update(1, &p_train);
            let trained = train.slope[j][exp_g as usize];
            assert_eq!(trained.1, i64::from(f * f));
            let ratio = (trained.0 / (trained.1 + 4096)).clamp(-192, 192);
            let check_trained = |mut ws: Model, mut wz: Model, ff: i32| {
                ws.slope[j][exp_g as usize] = trained;
                wz.slope[j][exp_g as usize] = (0, 0);
                let pw = r12_predict_root(&mut ws);
                let pz = r12_predict_root(&mut wz);
                let contrib = (i64::from(ff) * ratio).clamp(-384, 384) as i32;
                assert_eq!(
                    pw.final_p,
                    (pz.final_p + contrib).clamp(1, 4095),
                    "id={id} trained sign ff={ff}"
                );
            };
            check_trained(make_plus(), make_plus(), f);
            check_trained(make_minus(), make_minus(), -f);
        }
    }

    #[test]
    fn round12_scaffold_dimensions_zero_guard_and_offgate() {
        assert_eq!(N_COUNTERS + NEW_COUNTERS + 1, 36);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);
        let make = || {
            let mut m = r12_model(127, 100, 5);
            r12_set(&mut m, 1, 1, 1);
            m
        };
        let mut m0 = make();
        let p0 = r12_predict_root(&mut m0);
        assert_eq!(p0.final_p, hedge_prob(p0.share, p0.pr, p0.base_p));
        assert_eq!(m0.pending.0 / 256, 4);
        assert!(m0.used >= 1);
        assert!(m0
            .slope
            .iter()
            .all(|row| row.iter().all(|&(s, n)| s == 0 && n == 0)));

        let mut g63 = make();
        g63.bit_pos = 63;
        let p63 = r12_predict_root(&mut g63);
        assert_eq!(g63.used, 0);
        assert_eq!(g63.todo, [(0u8, 0u8, 0i8); 10]);
        assert_eq!(p63.final_p, hedge_prob(p63.share, p63.pr, p63.base_p));
        g63.update(1, &p63);
        assert!(g63
            .slope
            .iter()
            .all(|row| row.iter().all(|&(s, n)| s == 0 && n == 0)));
        assert_eq!(g63.used, 0);

        let mut g64 = make();
        let p64 = r12_predict_root(&mut g64);
        assert!(g64.used >= 1);
        let g = r12_g(&g64);
        assert_eq!(
            r12_todo_entry(&g64, 2),
            Some((g, r12_expected_f(&g64, 2)))
        );
        g64.update(1, &p64);
        assert_eq!(g64.used, 0);
        assert!(g64.slope[2][g as usize].1 > 0);

        let mut off = make();
        let _ = r12_predict_root(&mut off);
        assert!(off.used >= 1);
        off.scan_ext = true;
        let p_off = r12_predict_root(&mut off);
        assert_eq!(off.used, 0);
        let before = off.slope;
        off.update(1, &p_off);
        assert_eq!(off.slope, before);
        assert_eq!(off.used, 0);

        let mut node_off = make();
        let _ = r12_predict_root(&mut node_off);
        assert!(node_off.used >= 1);
        let pn = node_off.predict(2048, 7, 4, 4, 0x0001_0005, 0, 0);
        assert_eq!(node_off.used, 0);
        let before_n = node_off.slope;
        node_off.update(0, &pn);
        assert_eq!(node_off.slope, before_n);
    }

    #[test]
    fn round12_slope_clip_bounds_and_halving() {
        let make = || {
            let mut m = r12_model(127, 100, 5);
            r12_set(&mut m, 1, 1, 1);
            m
        };
        let make_f1 = || {
            let mut m = r12_model(127, 100, 5);
            r12_set(&mut m, 1, 1, 1);
            r12_set(&mut m, 2, 0, 1);
            m
        };
        let g = r12_g(&make()) as usize;
        let mut base = make_f1();
        let pbase = r12_predict_root(&mut base);

        let mut ratio = make_f1();
        ratio.slope[2][g] = (1_000_000, 0);
        let pr = r12_predict_root(&mut ratio);
        assert_eq!(r12_todo_entry(&ratio, 2), Some((g as u32, 1)));
        assert_eq!(pr.final_p, (pbase.final_p + 192).clamp(1, 4095));
        let mut ratio_neg = make_f1();
        ratio_neg.slope[2][g] = (-1_000_000, 0);
        let prn = r12_predict_root(&mut ratio_neg);
        assert_eq!(prn.final_p, (pbase.final_p - 192).clamp(1, 4095));

        let make_hi = || {
            let mut m = r12_model(127, 100, 5);
            r12_set(&mut m, 1, 1, 7);
            m
        };
        let ghi = r12_g(&make_hi()) as usize;
        let mut hi0 = make_hi();
        let phi0 = r12_predict_root(&mut hi0);
        let mut hi = make_hi();
        hi.slope[2][ghi] = (1_000_000, 0);
        let phi = r12_predict_root(&mut hi);
        assert_eq!(r12_todo_entry(&hi, 2), Some((ghi as u32, 3)));
        assert_eq!(phi.final_p, (phi0.final_p + 384).clamp(1, 4095));

        let make_lo = || {
            let mut m = r12_model(127, 100, 5);
            r12_set(&mut m, 2, 0, 2);
            r12_set(&mut m, 0, 2, 2);
            m
        };
        let glo = r12_g(&make_lo()) as usize;
        let mut lo0 = make_lo();
        let plo0 = r12_predict_root(&mut lo0);
        let mut lo = make_lo();
        lo.slope[2][glo] = (1_000_000, 0);
        let plo = r12_predict_root(&mut lo);
        assert_eq!(r12_todo_entry(&lo, 2), Some((glo as u32, -3)));
        assert_eq!(plo.final_p, (plo0.final_p - 384).clamp(1, 4095));

        let mut low0 = make();
        low0.bias.fill(-1_000_000);
        let plow0 = low0.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(plow0.final_p, 1);
        let mut low = make();
        low.bias.fill(-1_000_000);
        low.slope[2][g] = (-1_000_000, 0);
        let plow = low.predict(1, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(plow.final_p, 1);

        let mut high0 = make();
        high0.bias.fill(1_000_000);
        let phigh0 = high0.predict(4095, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(phigh0.final_p, 4095);
        let mut high = make();
        high.bias.fill(1_000_000);
        high.slope[2][g] = (1_000_000, 0);
        let phigh = high.predict(4095, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(phigh.final_p, 4095);

        let mut near_low0 = make();
        let pnl0 = near_low0.predict(32, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(pnl0.final_p > 1 && pnl0.final_p <= 384, "p={}", pnl0.final_p);
        let mut near_low = make();
        near_low.slope[2][g] = (-1_000_000, 0);
        let pnl = near_low.predict(32, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pnl.final_p, 1);
        let mut near_high0 = make_hi();
        let pnh0 = near_high0.predict(3900, 7, 4, 4, 0x0001_0004, 0, 0);
        assert!(
            pnh0.final_p >= 3712 && pnh0.final_p < 4095,
            "p={}",
            pnh0.final_p
        );
        let mut near_high = make_hi();
        near_high.slope[2][ghi] = (1_000_000, 0);
        let pnh = near_high.predict(3900, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pnh.final_p, 4095);

        // Halving at n >= 262144: 262143 + 1 triggers, 262142 + 1 does not.
        let mut halo = make_f1();
        halo.slope[2][g] = (1_000_000, 262143);
        let ph = r12_predict_root(&mut halo);
        halo.update(1, &ph);
        let s_raw = 1_000_000 + (4096 - i64::from(ph.final_p));
        assert_eq!(halo.slope[2][g], (s_raw / 2, 131072));
        let mut nohalo = make_f1();
        nohalo.slope[2][g] = (1_000_000, 262142);
        let pnh = r12_predict_root(&mut nohalo);
        nohalo.update(1, &pnh);
        let s_raw = 1_000_000 + (4096 - i64::from(pnh.final_p));
        assert_eq!(nohalo.slope[2][g], (s_raw, 262143));
    }

    #[test]
    fn round12_old_state_unchanged_and_codec_roundtrip() {
        let g = {
            let mut m = root_state(4, 0, 5);
            r12_set(&mut m, 1, 1, 1);
            r12_g(&m) as usize
        };
        let make = |on: bool| {
            let mut m = root_state(4, 0, 5);
            m.bit_pos = 64;
            r12_set(&mut m, 1, 1, 1);
            if on {
                m.slope[2][g] = (4096 * 64, 0);
            }
            m
        };
        let mut ma = make(false);
        let mut mb = make(true);
        let pa = r12_predict_root(&mut ma);
        let pb = r12_predict_root(&mut mb);
        assert_ne!(pa.final_p, pb.final_p);
        assert_eq!(pa.pr, pb.pr);
        assert_eq!(pa.share, pb.share);
        assert_eq!(pa.base_p, pb.base_p);
        assert_eq!(pa.sel, pb.sel);
        assert_eq!(pa.kind, pb.kind);
        assert_eq!(pa.nsym, pb.nsym);
        assert_eq!(pa.node, pb.node);
        assert_eq!(pa.pb, pb.pb);
        assert_eq!(pa.idxs, pb.idxs);
        assert_eq!(pa.inputs, pb.inputs);
        assert_eq!(pa.suffix_idx, pb.suffix_idx);
        assert_eq!(pa.extra, pb.extra);
        assert_eq!(pa.extra2, pb.extra2);
        assert_eq!(pa.scan_idxs, pb.scan_idxs);
        assert_eq!(pa.node_tc_idx, pb.node_tc_idx);
        assert_eq!(pa.scan_sign_loc, pb.scan_sign_loc);
        assert_eq!(pa.match_pos, pb.match_pos);
        assert_eq!(ma.pending, mb.pending);
        assert_eq!(ma.weights, mb.weights);
        assert_eq!(ma.shared, mb.shared);
        assert_eq!(ma.bias, mb.bias);
        assert_eq!(ma.shares, mb.shares);
        assert_eq!(ma.wide_share, mb.wide_share);
        assert_eq!(ma.gain, mb.gain);
        assert_eq!(ma.r, mb.r);
        assert_eq!(ma.cal, mb.cal);

        ma.update(1, &pa);
        mb.update(1, &pb);
        assert_eq!(ma.pending, mb.pending);
        assert_eq!(ma.cal, mb.cal);
        assert_eq!(ma.weights, mb.weights);
        assert_eq!(ma.shared, mb.shared);
        assert_eq!(ma.bias, mb.bias);
        assert_eq!(ma.shares, mb.shares);
        assert_eq!(ma.wide_share, mb.wide_share);
        assert_eq!(ma.gain, mb.gain);
        assert_eq!(ma.r, mb.r);
        assert_eq!(ma.used, 0);
        assert_eq!(mb.used, 0);

        let entries: [(u32, i32, u32, u32, u32, u32, u32, u32); 6] = [
            (1, 2048, 7, 4, 4, 0x0001_0004, 0, 0),
            (0, 1500, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, 2048, 7, 4, 4, 0x0001_0005, 0, 0),
            (0, 900, 7, 4, 4, 0x0001_0004, 0, 0),
            (1, 3500, 7, 1, 1, 0, 0, 0),
            (1, 1700, 7, 4, 4, 0x0001_0004, 0, 0),
        ];
        let configure = |m: &mut Model| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 4;
            m.scan_i = 0;
            m.tc = 5;
            m.bit_pos = 64;
            r12_set(m, 1, 1, 1);
            r12_set(m, 2, 0, 1);
        };
        let mut em = Model::new();
        configure(&mut em);
        let mut es = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
            es.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let etrace = es.model.trace.clone();
        let eslope = es.model.slope;
        let etodo = es.model.todo;
        let epending = es.model.pending;
        let ecal = es.model.cal.clone();
        let eweights = es.model.weights.clone();
        let bytes = es.enc.finish();
        let mut dm = Model::new();
        configure(&mut dm);
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: dm };
        for (i, &(bit, pbase, site, kind, nsym, node, tag, shape)) in entries.iter().enumerate() {
            let got = ds.code_bit(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(got, bit, "round12 codec entry {i}");
        }
        assert_eq!(etrace, ds.model.trace);
        assert_eq!(eslope, ds.model.slope);
        assert_eq!(etodo, ds.model.todo);
        assert_eq!(es.model.used, ds.model.used);
        assert_eq!(es.model.used, 0);
        assert_eq!(epending, ds.model.pending);
        assert_eq!(ecal, ds.model.cal);
        assert_eq!(eweights, ds.model.weights);
        assert!(eslope
            .iter()
            .any(|row| row.iter().any(|&(s, n)| s != 0 && n != 0)));
    }

    #[test]
    fn round12_r03_diagonal_concentration_slope() {
        r12_check_feature(
            3,
            |m| r12_set(m, 1, 1, 1),
            |m| {
                r12_set(m, 2, 0, 1);
                r12_set(m, 0, 2, 1);
            },
        );
        let mut z = r12_model(127, 100, 5);
        r12_set(&mut z, 1, 1, 1);
        r12_set(&mut z, 2, 0, 2);
        let _ = r12_predict_root(&mut z);
        assert_eq!(r12_todo_entry(&z, 2), None);
        r12_check_feature(
            3,
            |m| r12_set(m, 1, 1, 7),
            |m| {
                r12_set(m, 2, 0, 4);
                r12_set(m, 0, 2, 4);
            },
        );
    }

    #[test]
    fn round12_r05_outer_decay_slope() {
        r12_check_feature(
            5,
            |m| r12_set(m, 3, 0, 1),
            |m| r12_set(m, 2, 0, 1),
        );
        let mut z = r12_model(127, 100, 5);
        r12_set(&mut z, 2, 0, 1);
        r12_set(&mut z, 0, 3, 1);
        let _ = r12_predict_root(&mut z);
        assert_eq!(r12_todo_entry(&z, 4), None);
        r12_check_feature(
            5,
            |m| r12_set(m, 3, 0, 7),
            |m| {
                r12_set(m, 2, 0, 4);
                r12_set(m, 0, 2, 4);
            },
        );
    }

    fn round12_root_r(r: u32, end: u32, bit_pos: u64, at: &[(usize, u8)]) -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = end;
        m.scan_i = end.saturating_sub(r);
        m.bit_pos = bit_pos;
        for &(idx, v) in at {
            m.at[idx] = v;
        }
        m
    }

    fn round12_root_predict(m: &mut Model, pbase: i32) -> Prediction {
        m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0)
    }

    const R07_AT: [(usize, u8); 3] = [(1, 0), (2, 3), (3, 0)];
    const R07_AT_NEG: [(usize, u8); 3] = [(1, 3), (2, 0), (3, 0)];

    #[test]
    fn round12_r07_signed_slope_scaffold() {
        // r=2, end=17: XY[1]=(0,1) => h8=2; at peak 3, flanks 0 => f=6 clamps to 3.
        let mut m = round12_root_r(2, 17, 64, &R07_AT);
        let p = round12_root_predict(&mut m, 2048);
        assert_eq!(m.used, 1);
        assert_eq!(m.todo[0], (6, 2, 3));

        // Zero slope leaves the pre-slope output untouched.
        let mut nofeat = round12_root_r(2, 17, 64, &[(1, 1), (2, 1), (3, 1)]);
        let p_none = round12_root_predict(&mut nofeat, 2048);
        assert_eq!(nofeat.used, 0);
        let mut z = round12_root_r(2, 17, 64, &R07_AT);
        let pz = round12_root_predict(&mut z, 2048);
        assert_eq!(pz.final_p, p.final_p);
        assert_eq!(p.final_p, p_none.final_p);

        // h8 spans 0..3 from geo_m and end.
        for &(r, end, expect_h8) in &[(5u32, 20u32, 0u32), (5, 140, 1), (2, 17, 2), (2, 140, 3)] {
            let at: &[(usize, u8)] = if r == 5 {
                &[(4, 0), (5, 3), (6, 0)]
            } else {
                &R07_AT
            };
            let mut s = round12_root_r(r, end, 64, at);
            round12_root_predict(&mut s, 2048);
            assert_eq!(s.todo[0], (6, expect_h8 as u8, 3));
        }

        // Guard 63/64.
        let mut base63 = round12_root_r(2, 17, 63, &R07_AT);
        let b63 = round12_root_predict(&mut base63, 2048);
        let mut m63 = round12_root_r(2, 17, 63, &R07_AT);
        m63.slope[6][2] = (100_000, 0);
        let p63 = round12_root_predict(&mut m63, 2048);
        assert_eq!(m63.used, 0);
        assert_eq!(p63.final_p, b63.final_p);

        let mut base64 = round12_root_r(2, 17, 64, &R07_AT);
        let b64 = round12_root_predict(&mut base64, 2048);
        let mut m64 = round12_root_r(2, 17, 64, &R07_AT);
        m64.slope[6][2] = (100_000, 0);
        let p64 = round12_root_predict(&mut m64, 2048);
        assert_eq!(m64.used, 1);
        assert_eq!(m64.todo[0], (6, 2, 3));
        let adj = 3 * (100_000i64 / 4096).clamp(-192, 192);
        assert_eq!(p64.final_p, (b64.final_p + adj as i32).clamp(1, 4095));

        // Feature sign inversion from peak/flank shape and slope sign.
        for &(at, f) in &[(&R07_AT, 3i8), (&R07_AT_NEG, -3i8)] {
            for &s in &[100_000i64, -100_000] {
                let mut b = round12_root_r(2, 17, 64, at);
                let pb = round12_root_predict(&mut b, 2048);
                let mut m = round12_root_r(2, 17, 64, at);
                m.slope[6][2] = (s, 0);
                let p = round12_root_predict(&mut m, 2048);
                assert_eq!(m.todo[0], (6, 2, f));
                let d = i64::from(f) * (s / 4096).clamp(-192, 192);
                assert_eq!(p.final_p, (pb.final_p + d as i32).clamp(1, 4095));
                if s > 0 {
                    assert_eq!(p.final_p > pb.final_p, f > 0);
                } else {
                    assert_eq!(p.final_p > pb.final_p, f < 0);
                }
            }
        }

        // Update sign follows bit/final_p, and used resets.
        for bit in [0u32, 1] {
            let mut m = round12_root_r(2, 17, 64, &R07_AT);
            m.slope[6][2] = (17, 23);
            let p = round12_root_predict(&mut m, 2048);
            let f = 3i64;
            let expect = 17 + f * (4096 * i64::from(bit) - i64::from(p.final_p));
            m.update(bit, &p);
            assert_eq!(m.slope[6][2], (expect, 23 + f * f));
            assert_eq!(m.used, 0);
        }

        // r bounds and off-gate clearing of the todo prefix.
        for &(r, expect_used) in &[(0u32, 0usize), (1, 0), (2, 1), (1022, 1), (1023, 0)] {
            let mut at = Vec::new();
            if r >= 2 && r < 1023 {
                let k = r as usize;
                at.push((k - 1, 0u8));
                at.push((k, 2));
                at.push((k + 1, 0));
            }
            let mut m = round12_root_r(r, 15 + r, 64, &at);
            let p = round12_root_predict(&mut m, 2048);
            assert_eq!(m.used, expect_used, "r={r}");
            if expect_used == 1 {
                assert_eq!(m.todo[0].0, 6, "r={r}");
                assert_eq!(m.todo[0].2, 3, "r={r}");
            }
            m.update(1, &p);
            assert_eq!(m.used, 0);
        }
        let mut m = round12_root_r(2, 17, 64, &R07_AT);
        round12_root_predict(&mut m, 2048);
        assert_eq!(m.used, 1);
        m.scan_end = 16;
        m.scan_i = 15; // r=1 off-gate
        let p_off = round12_root_predict(&mut m, 2048);
        assert_eq!(m.used, 0);
        let before = m.slope;
        m.update(1, &p_off);
        assert_eq!(m.slope, before);
        assert_eq!(m.used, 0);

        // Clipping: feature clamp -3..3, slope ratio +-192, adj +-384, output 1..4095.
        for &(s, expect_adj) in &[(1i64 << 40, 384i32), (-(1i64 << 40), -384)] {
            let mut b = round12_root_r(2, 17, 64, &R07_AT);
            let pb = round12_root_predict(&mut b, 2048);
            let mut m = round12_root_r(2, 17, 64, &R07_AT);
            m.slope[6][2] = (s, 0);
            let p = round12_root_predict(&mut m, 2048);
            assert_eq!(p.final_p, (pb.final_p + expect_adj).clamp(1, 4095));
            assert_eq!(m.todo[0].2, 3);
        }
        let sel = {
            let mut m = round12_root_r(2, 17, 64, &R07_AT);
            round12_root_predict(&mut m, 2048).sel
        };
        for &(bias, s, want) in &[
            (-10_000_000i32, -(1i64 << 40), 1i32),
            (10_000_000, 1i64 << 40, 4095),
        ] {
            let mut m = round12_root_r(2, 17, 64, &R07_AT);
            m.bias[sel] = bias;
            m.slope[6][2] = (s, 0);
            let p = round12_root_predict(&mut m, 2048);
            assert_eq!(p.final_p, want);
        }

        // Halving at n + f*f >= 262144.
        for bit in [0u32, 1] {
            for &(n0, halve) in &[(262_134i64, false), (262_135, true)] {
                let mut m = round12_root_r(2, 17, 64, &R07_AT);
                m.slope[6][2] = (5001, n0);
                let p = round12_root_predict(&mut m, 2048);
                let delta = 3 * (4096 * i64::from(bit) - i64::from(p.final_p));
                m.update(bit, &p);
                let ns = 5001 + delta;
                let nn = n0 + 9;
                if halve {
                    assert_eq!(m.slope[6][2], (ns / 2, nn / 2));
                } else {
                    assert_eq!(m.slope[6][2], (ns, nn));
                }
                assert_eq!(m.used, 0);
            }
        }

        // Pending and pre-round-12 prediction fields are unchanged by the slope adjustment.
        let mut base = round12_root_r(2, 17, 64, &R07_AT);
        let pb = round12_root_predict(&mut base, 2048);
        let mut m = round12_root_r(2, 17, 64, &R07_AT);
        m.slope[6][2] = (1i64 << 40, 0);
        let p = round12_root_predict(&mut m, 2048);
        assert_eq!(m.pending, base.pending);
        let mut normalized = p;
        normalized.final_p = pb.final_p;
        assert_eq!(normalized, pb);
    }

    #[test]
    fn round12_r07_roundtrip() {
        let make = || {
            let mut m = round12_root_r(2, 17, 64, &R07_AT);
            m.slope[6][2] = (50_000, 8192);
            m
        };
        let bits = [1u32, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0];
        let trace = root_codec_roundtrip(make, 2048, &bits);
        assert_eq!(trace.len(), bits.len());
        assert!(trace.windows(2).any(|w| w[0].final_p != w[1].final_p));
    }

    fn round12_ext(
        node: u32,
        scan_len: usize,
        entry: u16,
        bit_pos: u64,
        mass_nonzero: bool,
    ) -> Model {
        let _ = node;
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = true;
        m.scan_end = 18;
        m.scan_i = 15;
        m.bit_pos = bit_pos;
        m.scan_len = scan_len;
        if scan_len > 0 {
            let idx = scan_len.saturating_sub(2).min(1023);
            m.scan_list[idx] = entry;
        }
        if mass_nonzero {
            m.plane[64] = 1;
        }
        m
    }

    fn round12_ext_predict(m: &mut Model, node: u32) -> Prediction {
        m.predict(2048, 7, 4, 4, node, 0, 0)
    }

    #[test]
    fn round12_r09_signed_slope_scaffold() {
        // scan_len=2 -> index 0; entry 0x15 & 7 = 5 => f = 3; node=2,m=0 => i=0.
        let mut m = round12_ext(2, 2, 0x15, 64, false);
        let p = round12_ext_predict(&mut m, 2);
        assert_eq!(m.used, 1);
        assert_eq!(m.todo[0], (8, 0, 3));

        // Zero slope leaves pre-slope output equal to pending pre-calibration out.
        assert_ne!(m.pending.0, usize::MAX);
        assert_eq!(p.final_p, m.pending.1);
        let mut nz = round12_ext(2, 2, 0x15, 64, false);
        nz.slope[8][0] = (100_000, 0);
        let pnz = round12_ext_predict(&mut nz, 2);
        assert_ne!(pnz.final_p, p.final_p);

        // Index maps node>65535 and geo_mass!=0 into 0..3.
        for &(node, mass, expect_i) in &[
            (2u32, false, 0u32),
            (2, true, 1),
            (0x10004, false, 2),
            (0x10004, true, 3),
        ] {
            let mut s = round12_ext(node, 2, 0x15, 64, mass);
            round12_ext_predict(&mut s, node);
            assert_eq!(s.todo[0], (8, expect_i as u8, 3), "node={node:#x} mass={mass}");
        }

        // t - 2 and feature clamp: t=0 -> -2, t=2 -> 0 abstains, t=5/7 -> 3.
        for &(entry, expect) in &[(0x10u16, Some(-2i8)), (0x11, Some(-1)), (0x12, None), (0x15, Some(3)), (0x17, Some(3))] {
            let mut s = round12_ext(2, 2, entry, 64, false);
            round12_ext_predict(&mut s, 2);
            match expect {
                Some(f) => {
                    assert_eq!(s.used, 1);
                    assert_eq!(s.todo[0], (8, 0, f), "entry={entry:#x}");
                }
                None => assert_eq!(s.used, 0, "entry={entry:#x}"),
            }
        }

        // Guard 63/64.
        let mut b63 = round12_ext(2, 2, 0x15, 63, false);
        let p63b = round12_ext_predict(&mut b63, 2);
        let mut m63 = round12_ext(2, 2, 0x15, 63, false);
        m63.slope[8][0] = (100_000, 0);
        let p63 = round12_ext_predict(&mut m63, 2);
        assert_eq!(m63.used, 0);
        assert_eq!(p63.final_p, p63b.final_p);

        let mut m64 = round12_ext(2, 2, 0x15, 64, false);
        m64.slope[8][0] = (100_000, 0);
        let p64 = round12_ext_predict(&mut m64, 2);
        assert_eq!(m64.used, 1);
        assert_eq!(m64.todo[0], (8, 0, 3));
        let adj = 3 * (100_000i64 / 4096).clamp(-192, 192);
        assert_eq!(p64.final_p, (p.final_p + adj as i32).clamp(1, 4095));

        // Feature sign inversion across t values and slope signs.
        for &(entry, f) in &[(0x10u16, -2i8), (0x17, 3)] {
            for &s in &[100_000i64, -100_000] {
                let mut b = round12_ext(2, 2, entry, 64, false);
                let pb = round12_ext_predict(&mut b, 2);
                let mut m = round12_ext(2, 2, entry, 64, false);
                m.slope[8][0] = (s, 0);
                let p = round12_ext_predict(&mut m, 2);
                assert_eq!(m.todo[0], (8, 0, f));
                let d = i64::from(f) * (s / 4096).clamp(-192, 192);
                assert_eq!(p.final_p, (pb.final_p + d as i32).clamp(1, 4095));
                if s > 0 {
                    assert_eq!(p.final_p > pb.final_p, f > 0);
                } else {
                    assert_eq!(p.final_p > pb.final_p, f < 0);
                }
            }
        }

        // Update sign follows bit/final_p and used resets.
        for bit in [0u32, 1] {
            let mut m = round12_ext(2, 2, 0x15, 64, false);
            m.slope[8][0] = (17, 23);
            let p = round12_ext_predict(&mut m, 2);
            let f = 3i64;
            let expect = 17 + f * (4096 * i64::from(bit) - i64::from(p.final_p));
            m.update(bit, &p);
            assert_eq!(m.slope[8][0], (expect, 23 + f * f));
            assert_eq!(m.used, 0);
        }

        // scan_len bounds: 0/1 off-gate; 2,3,1023,1024,5000 map to in-bounds entries.
        for &(len, expect_used) in &[
            (0usize, 0usize),
            (1, 0),
            (2, 1),
            (3, 1),
            (1023, 1),
            (1024, 1),
            (5000, 1),
        ] {
            let mut m = round12_ext(2, len, 0x15, 64, false);
            let p = round12_ext_predict(&mut m, 2);
            assert_eq!(m.used, expect_used, "scan_len={len}");
            if expect_used == 1 {
                assert_eq!(m.todo[0], (8, 0, 3), "scan_len={len}");
            }
            m.update(1, &p);
            assert_eq!(m.used, 0);
        }

        // Off-gate predict clears todo prefix; update does not touch slope.
        let mut m = round12_ext(2, 2, 0x15, 64, false);
        round12_ext_predict(&mut m, 2);
        assert_eq!(m.used, 1);
        m.scan_len = 1;
        let p_off = round12_ext_predict(&mut m, 2);
        assert_eq!(m.used, 0);
        let before = m.slope;
        m.update(1, &p_off);
        assert_eq!(m.slope, before);
        assert_eq!(m.used, 0);

        // Clipping: feature clamp -3..3, slope ratio +-192, adj +-384, output 1..4095.
        for &(s, expect_adj) in &[(1i64 << 40, 384i32), (-(1i64 << 40), -384)] {
            let mut b = round12_ext(2, 2, 0x15, 64, false);
            let pb = round12_ext_predict(&mut b, 2);
            let mut m = round12_ext(2, 2, 0x15, 64, false);
            m.slope[8][0] = (s, 0);
            let p = round12_ext_predict(&mut m, 2);
            assert_eq!(p.final_p, (pb.final_p + expect_adj).clamp(1, 4095));
            assert_eq!(m.todo[0].2, 3);
        }
        let sel = {
            let mut m = round12_ext(2, 2, 0x15, 64, false);
            round12_ext_predict(&mut m, 2).sel
        };
        for &(bias, s, want) in &[
            (-10_000_000i32, -(1i64 << 40), 1i32),
            (10_000_000, 1i64 << 40, 4095),
        ] {
            let mut m = round12_ext(2, 2, 0x15, 64, false);
            m.bias[sel] = bias;
            m.slope[8][0] = (s, 0);
            let p = round12_ext_predict(&mut m, 2);
            assert_eq!(p.final_p, want);
        }

        // Halving at n + f*f >= 262144.
        for bit in [0u32, 1] {
            for &(n0, halve) in &[(262_134i64, false), (262_135, true)] {
                let mut m = round12_ext(2, 2, 0x15, 64, false);
                m.slope[8][0] = (5001, n0);
                let p = round12_ext_predict(&mut m, 2);
                let delta = 3 * (4096 * i64::from(bit) - i64::from(p.final_p));
                m.update(bit, &p);
                let ns = 5001 + delta;
                let nn = n0 + 9;
                if halve {
                    assert_eq!(m.slope[8][0], (ns / 2, nn / 2));
                } else {
                    assert_eq!(m.slope[8][0], (ns, nn));
                }
                assert_eq!(m.used, 0);
            }
        }

        // Pending and pre-round-12 fields unchanged.
        let mut base = round12_ext(2, 2, 0x15, 64, false);
        let pb = round12_ext_predict(&mut base, 2);
        let mut m = round12_ext(2, 2, 0x15, 64, false);
        m.slope[8][0] = (1i64 << 40, 0);
        let p = round12_ext_predict(&mut m, 2);
        assert_eq!(m.pending, base.pending);
        let mut normalized = p;
        normalized.final_p = pb.final_p;
        assert_eq!(normalized, pb);
    }

    #[test]
    fn round12_r09_roundtrip() {
        let make = || {
            let mut m = round12_ext(2, 2, 0x15, 64, false);
            m.slope[8][0] = (50_000, 8192);
            m
        };
        let bits = [1u32, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0];
        let mut enc_state = EncState { enc: BitEncoder::new(), model: make() };
        for &b in &bits {
            enc_state.code_bit(b, 2048, 7, 4, 4, 2, 0, 0);
        }
        let enc_trace = enc_state.model.trace.clone();
        let bytes = enc_state.enc.finish();
        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: make() };
        for (i, &b) in bits.iter().enumerate() {
            let got = dec_state.code_bit(2048, 7, 4, 4, 2, 0, 0);
            assert_eq!(got, b, "ext codec bit {i}");
        }
        assert_eq!(enc_trace, dec_state.model.trace);
        assert_eq!(enc_state.model.slope, dec_state.model.slope);
        assert!(enc_trace.windows(2).any(|w| w[0].final_p != w[1].final_p));
    }

    #[test]
    fn round12_sym_end_transitions() {
        let mut m = Model::new();
        m.scan_end = 40;
        m.scan_i = 7;
        m.scan_len = 9;
        m.scan_cursor = 4;
        m.scan_ext_ok = false;
        m.six = 5;
        m.prev_entry = 3;
        m.last_sign_tok = 4;
        m.slope[6][2] = (123, 456);
        m.used = 1;
        m.sym_end(3, 2, 0);
        assert!(m.scan_active);
        assert!(m.scan_ext);
        assert_eq!(m.scan_i, 0);
        assert_eq!(m.scan_len, 1);
        assert_eq!(m.scan_cursor, 0);
        assert!(m.scan_ext_ok);
        assert_eq!(m.prev_entry, 0);
        assert_eq!(m.last_sign_tok, 0);
        assert_eq!(m.six, 0);
        assert_eq!(m.scan_list[0], ((40u32 << 3) | 3) as u16);
        assert_eq!(m.slope[6][2], (123, 456));
        assert_eq!(m.used, 1);

        let mut s = Model::new();
        s.scan_end = 40;
        s.sym_end(3, 0, 0);
        assert!(s.scan_active && !s.scan_ext);
        s.sym_end(4, 3, 0);
        assert_eq!(s.scan_len, 2);
        assert_eq!(s.scan_list[1], ((39u32 << 3) | 3) as u16);
        assert_eq!(s.at[40], 3);
        assert_eq!(s.scan_i, 1);
        assert!(s.scan_ext && s.scan_ext_ok);
        s.sym_end(4, 2, 0);
        assert_eq!(s.scan_list[1], (((39u32 << 3) | 3) as u16).saturating_add(2));
        assert_eq!(s.scan_i, 1);
        assert!(!s.scan_ext && !s.scan_ext_ok);

        let mut other = Model::new();
        other.scan_active = true;
        other.scan_ext = true;
        other.scan_i = 3;
        other.scan_ext_ok = true;
        other.scan_end = 10;
        other.sym_end(5, 1, 0);
        assert!(!other.scan_active);
        assert_eq!(other.scan_i, 0);
        assert!(!other.scan_ext);
        assert!(!other.scan_ext_ok);
    }

    fn r17_sign_model(loc: usize, tok: u16, sh: u16, cursor: usize, scan_len: usize) -> Model {
        let mut m = Model::new();
        for i in 0..scan_len.min(1024) {
            m.scan_list[i] = ((loc as u16) << 3) | (tok & 7);
        }
        m.scan_len = scan_len;
        m.scan_cursor = cursor;
        m.prev_kind = 2;
        m.sign_hist[loc.min(1023)] = sh;
        m.prev_entry = (((loc + 1) as u32) << 3) | 1;
        m.signs12 = 1;
        m.bit_pos = 64;
        m
    }

    #[test]
    fn r17_zero_slope_guard_and_pending_pr_unchanged() {
        let m = Model::new();
        assert!(m.slope.iter().all(|row| row.iter().all(|&x| x == (0, 0))));
        assert_eq!(m.todo, [(0, 0, 0); 10]);
        assert_eq!(m.used, 0);
        assert_eq!(m.signs12, 0);

        let mut z = r17_sign_model(1, 3, 1, 1, 4);
        z.bit_pos = 63;
        let edge = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(z.used, 0);
        assert_eq!(z.todo, [(0, 0, 0); 10]);
        let pending_edge = z.pending;
        z.bit_pos = 64;
        let warm = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(z.used, 1);
        assert_eq!(z.todo[0], (16, 3, 1));
        assert_eq!(warm.final_p, edge.final_p);
        assert_eq!(warm.pr, edge.pr);
        assert_eq!(warm.share, edge.share);
        assert_eq!(warm.base_p, edge.base_p);
        assert_eq!(warm.sel, edge.sel);
        assert_eq!(z.pending, pending_edge);

        let mut g = r17_sign_model(1, 3, 1, 1, 4);
        g.slope[16][3] = (96 * 4096, 0);
        g.bit_pos = 63;
        let p63 = g.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(g.used, 0);
        let pending63 = g.pending;
        g.bit_pos = 64;
        let p64 = g.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(g.used, 1);
        assert_eq!(g.todo[0], (16, 3, 1));
        assert_eq!(p64.pr, p63.pr);
        assert_eq!(p64.share, p63.share);
        assert_eq!(p64.base_p, p63.base_p);
        assert_eq!(p64.sel, p63.sel);
        assert_eq!(g.pending, pending63);
        assert_eq!(p64.final_p, p63.final_p + 96);
    }

    #[test]
    fn r17_sign_inversion_off_gate_and_cursor_guards() {
        let mut mods = [
            r17_sign_model(1, 3, 1, 1, 4),
            r17_sign_model(1, 3, 1, 1, 4),
        ];
        mods[0].slope[16][3] = (96 * 4096, 0);
        mods[0].signs12 = 1; // latest sign positive, adjacent position => +1
        mods[1].slope[16][3] = (96 * 4096, 0);
        mods[1].signs12 = 0; // latest sign negative, adjacent position => -1
        for m in &mut mods {
            m.bit_pos = 63;
        }
        let base_pos = mods[0].predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        let base_neg = mods[1].predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        assert_eq!(base_pos, base_neg);
        for m in &mut mods {
            m.bit_pos = 64;
        }
        let out_pos = mods[0].predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        let out_neg = mods[1].predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        assert_eq!(out_pos - base_pos, 96);
        assert_eq!(out_neg - base_neg, -96);

        // Cursor 0 is excluded; cursor > 0 fires.
        let mut c0 = r17_sign_model(1, 3, 1, 0, 4);
        let p0 = c0.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(c0.used, 0);
        let mut c1 = r17_sign_model(1, 3, 1, 1, 4);
        c1.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(c1.used, 1);
        assert_eq!(c1.todo[0].0, 16);

        // Off-gate: no put, and stale todo is not applied.
        let mut off = r17_sign_model(1, 3, 1, 1, 4);
        off.slope[16][3] = (1234, 17);
        off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(off.used, 1);
        let saved = off.slope;
        off.prev_kind = 3;
        let gated = off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(off.used, 0);
        off.todo[0] = (16, 3, 3);
        off.update(1, &gated);
        assert_eq!(off.slope, saved);
        assert_eq!(off.used, 0);
        assert_eq!(off.signs12, 1);
        let _ = p0;
    }

    #[test]
    fn r17_signs12_update_clipping_halving_and_formula() {
        let mut m = r17_sign_model(1, 3, 1, 1, 8);
        m.slope[16][3] = (96 * 4096, 0);
        m.bit_pos = 63;
        let base = m.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        m.bit_pos = 64;
        let p = m.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p.final_p, base + 96);
        assert_eq!(m.signs12, 1);
        m.update(1, &p);
        assert_eq!(m.signs12, 0b11);
        assert_eq!(m.slope[16][3], (96 * 4096 + 4096 - i64::from(p.final_p), 1));
        let p2 = m.predict(2048, 7, 2, 1, 0, 0, 0);
        m.update(0, &p2);
        assert_eq!(m.signs12, 0b110);
        let p3 = m.predict(2048, 7, 2, 1, 0, 0, 0);
        m.update(1, &p3);
        assert_eq!(m.signs12, 0b1101);

        // Off-gate does not shift signs12.
        let mut ng = r17_sign_model(1, 3, 1, 1, 4);
        ng.prev_kind = 3;
        let off = ng.predict(2048, 7, 2, 1, 0, 0, 0);
        ng.update(1, &off);
        assert_eq!(ng.signs12, 1);

        let mut ratio = r17_sign_model(1, 3, 1, 1, 4);
        ratio.slope[16][3] = (1_000_000, 0);
        ratio.bit_pos = 63;
        let rbase = ratio.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        ratio.bit_pos = 64;
        assert_eq!(ratio.predict(2048, 7, 2, 1, 0, 0, 0).final_p, rbase + 192);

        let mut hi = r17_sign_model(1, 3, 1, 1, 4);
        hi.slope[16][3] = (192 * 4096, 0);
        assert_eq!(hi.predict(4095, 7, 2, 1, 0, 0, 0).final_p, 4095);
        let mut lo = r17_sign_model(1, 3, 1, 1, 4);
        lo.signs12 = 0;
        lo.slope[16][3] = (192 * 4096, 0);
        assert_eq!(lo.predict(1, 7, 2, 1, 0, 0, 0).final_p, 1);

        let mut half = r17_sign_model(1, 3, 1, 1, 4);
        let ph = half.predict(2048, 7, 2, 1, 0, 0, 0);
        half.slope[16][0] = (1001, 262143);
        half.todo[0] = (16, 0, 1);
        half.used = 1;
        let s_inc = 1001 + (4096 - i64::from(ph.final_p));
        half.update(1, &ph);
        assert_eq!(half.slope[16][0], (s_inc / 2, 131072));
        assert_eq!(half.used, 0);
    }

    #[test]
    fn r17_symmetric_roundtrip() {
        let entries: Vec<(u32, i32, u32, u32, u32, u32, u32, u32)> = (0..130)
            .map(|k| {
                let bit = ((k * 7 + k / 3) & 1) as u32;
                let pbase = 256 + ((k * 193) % 3300) as i32;
                (bit, pbase, 7, 2, 1, 0, 0, 0)
            })
            .collect();
        let configure = |m: &mut Model| {
            for i in 0..160 {
                m.scan_list[i] = (((i % 4) as u16) << 3) | ((i % 7) as u16 + 1);
            }
            m.scan_len = 160;
            m.scan_cursor = 0;
            m.prev_kind = 2;
        };
        let (bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert!(!bytes.is_empty());
        assert_eq!(decoded, entries.iter().map(|e| e.0).collect::<Vec<_>>());
        assert_eq!(trace.len(), entries.len());

        let mut st = EncState { enc: BitEncoder::new(), model: Model::new() };
        configure(&mut st.model);
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
            st.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        assert!(st.model.slope[16].iter().any(|&(s, n)| s != 0 && n != 0));
        assert_ne!(st.model.signs12, 0);
    }

    fn r18_sign_model(loc: usize, tok: u16, cursor: usize, scan_len: usize) -> Model {
        let mut m = Model::new();
        for i in 0..scan_len.min(1024) {
            m.scan_list[i] = ((loc as u16) << 3) | (tok & 7);
        }
        m.scan_len = scan_len;
        m.scan_cursor = cursor;
        m.prev_kind = 2;
        m.prev_entry = (((loc + 1) as u32) << 3) | 1;
        m.signs12 = 2;
        m.bit_pos = 64;
        m
    }

    #[test]
    fn r18_zero_guard_and_pending_pr_unchanged() {
        let mut z = r18_sign_model(1, 3, 2, 4);
        z.bit_pos = 63;
        let edge = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(z.used, 0);
        let pending_edge = z.pending;
        z.bit_pos = 64;
        let warm = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(z.used, 2);
        assert_eq!(warm.final_p, edge.final_p);
        assert_eq!(warm.pr, edge.pr);
        assert_eq!(warm.share, edge.share);
        assert_eq!(warm.base_p, edge.base_p);
        assert_eq!(warm.sel, edge.sel);
        assert_eq!(z.pending, pending_edge);

        let mut g = r18_sign_model(1, 3, 2, 4);
        g.slope[17][3] = (96 * 4096, 0);
        g.bit_pos = 63;
        let p63 = g.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(g.used, 0);
        let pending63 = g.pending;
        g.bit_pos = 64;
        let p64 = g.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(g.used, 2);
        assert_eq!(g.todo[1], (17, 3, 1));
        assert_eq!(p64.pr, p63.pr);
        assert_eq!(p64.share, p63.share);
        assert_eq!(p64.base_p, p63.base_p);
        assert_eq!(p64.sel, p63.sel);
        assert_eq!(g.pending, pending63);
        assert_eq!(p64.final_p, p63.final_p + 96);
    }

    #[test]
    fn r18_sign_inversion_cursor_and_off_gate() {
        let mut c0 = r18_sign_model(1, 3, 0, 4);
        c0.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(c0.used, 0);
        let mut c1 = r18_sign_model(1, 3, 1, 4);
        c1.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(c1.used, 1);
        assert_eq!(c1.todo[0].0, 16);
        let mut c2 = r18_sign_model(1, 3, 2, 4);
        c2.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(c2.used, 2);
        assert_eq!(c2.todo[1], (17, 3, 1));

        let mut pos = r18_sign_model(1, 3, 2, 4);
        let mut neg = r18_sign_model(1, 3, 2, 4);
        pos.signs12 = 2;
        neg.signs12 = 0;
        pos.slope[17][3] = (96 * 4096, 0);
        neg.slope[17][3] = (96 * 4096, 0);
        pos.bit_pos = 63;
        neg.bit_pos = 63;
        assert_eq!(pos.predict(2048, 7, 2, 1, 0, 0, 0).final_p,
                   neg.predict(2048, 7, 2, 1, 0, 0, 0).final_p);
        pos.bit_pos = 64;
        neg.bit_pos = 64;
        let pp = pos.predict(2048, 7, 2, 1, 0, 0, 0);
        let pn = neg.predict(2048, 7, 2, 1, 0, 0, 0);
        let mut base_pos = r18_sign_model(1, 3, 2, 4);
        base_pos.signs12 = 2;
        base_pos.bit_pos = 63;
        let bpos = base_pos.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        let mut base_neg = r18_sign_model(1, 3, 2, 4);
        base_neg.signs12 = 0;
        base_neg.bit_pos = 63;
        let bneg = base_neg.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        assert_eq!(bpos, bneg);
        assert_eq!(pp.final_p - bpos, 96);
        assert_eq!(pn.final_p - bneg, -96);

        let mut off = r18_sign_model(1, 3, 2, 4);
        off.slope[17][3] = (1234, 17);
        off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(off.used, 2);
        let saved = off.slope;
        off.prev_kind = 3;
        let gated = off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(off.used, 0);
        off.todo[0] = (17, 3, 3);
        off.update(1, &gated);
        assert_eq!(off.slope, saved);
        assert_eq!(off.used, 0);
        assert_eq!(off.signs12, 2);
    }

    fn base_out(m: &mut Model, pbase: i32) -> i32 {
        m.bit_pos = 63;
        m.predict(pbase, 7, 2, 1, 0, 0, 0).final_p
    }

    #[test]
    fn r18_signs12_clipping_halving_and_roundtrip() {
        let mut m = r18_sign_model(1, 3, 2, 8);
        let p = m.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(m.signs12, 2);
        m.update(1, &p);
        assert_eq!(m.signs12, 5);
        let p2 = m.predict(2048, 7, 2, 1, 0, 0, 0);
        m.update(0, &p2);
        assert_eq!(m.signs12, 10);

        let mut ratio = r18_sign_model(1, 3, 2, 4);
        ratio.slope[17][3] = (1_000_000, 0);
        let base = base_out(&mut r18_sign_model(1, 3, 2, 4), 2048);
        ratio.bit_pos = 64;
        assert_eq!(ratio.predict(2048, 7, 2, 1, 0, 0, 0).final_p, base + 192);

        let mut hi = r18_sign_model(1, 3, 2, 4);
        hi.slope[17][3] = (192 * 4096, 0);
        assert_eq!(hi.predict(4095, 7, 2, 1, 0, 0, 0).final_p, 4095);
        let mut lo = r18_sign_model(1, 3, 2, 4);
        lo.signs12 = 0;
        lo.slope[17][3] = (192 * 4096, 0);
        assert_eq!(lo.predict(1, 7, 2, 1, 0, 0, 0).final_p, 1);

        let mut half = r18_sign_model(1, 3, 2, 4);
        let ph = half.predict(2048, 7, 2, 1, 0, 0, 0);
        half.slope[17][0] = (1001, 262143);
        half.todo[0] = (17, 0, 1);
        half.used = 1;
        let s_inc = 1001 + (4096 - i64::from(ph.final_p));
        half.update(1, &ph);
        assert_eq!(half.slope[17][0], (s_inc / 2, 131072));

        let entries: Vec<(u32, i32, u32, u32, u32, u32, u32, u32)> = (0..130)
            .map(|k| {
                let bit = ((k * 7 + k / 3) & 1) as u32;
                let pbase = 256 + ((k * 193) % 3300) as i32;
                (bit, pbase, 7, 2, 1, 0, 0, 0)
            })
            .collect();
        let configure = |m: &mut Model| {
            for i in 0..160 {
                m.scan_list[i] = (((i % 4) as u16) << 3) | ((i % 7) as u16 + 1);
            }
            m.scan_len = 160;
            m.scan_cursor = 0;
            m.prev_kind = 2;
        };
        let (bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert!(!bytes.is_empty());
        assert_eq!(decoded, entries.iter().map(|e| e.0).collect::<Vec<_>>());
        assert_eq!(trace.len(), entries.len());
        let mut st = EncState { enc: BitEncoder::new(), model: Model::new() };
        configure(&mut st.model);
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
            st.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        assert!(st.model.slope[16].iter().any(|&(s, n)| s != 0 && n != 0));
        assert!(st.model.slope[17].iter().any(|&(s, n)| s != 0 && n != 0));
    }

    fn r19_sign_model(loc: usize, tok: u16, cursor: usize, scan_len: usize, signs: u16) -> Model {
        let mut m = Model::new();
        for i in 0..scan_len.min(1024) {
            m.scan_list[i] = ((loc as u16) << 3) | (tok & 7);
        }
        m.scan_len = scan_len;
        m.scan_cursor = cursor;
        m.prev_kind = 2;
        m.prev_entry = (((loc + 1) as u32) << 3) | 1;
        m.signs12 = signs;
        m.bit_pos = 64;
        m
    }

    #[test]
    fn r19_zero_guard_zero_feature_and_pending_pr_unchanged() {
        let mut z = r19_sign_model(1, 3, 4, 8, 15);
        z.bit_pos = 63;
        let edge = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(z.used, 0);
        let pending_edge = z.pending;
        z.bit_pos = 64;
        let warm = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(z.used, 3);
        assert_eq!(z.todo[2], (18, 3, 2));
        assert_eq!(warm.final_p, edge.final_p);
        assert_eq!(warm.pr, edge.pr);
        assert_eq!(warm.share, edge.share);
        assert_eq!(warm.base_p, edge.base_p);
        assert_eq!(warm.sel, edge.sel);
        assert_eq!(z.pending, pending_edge);

        let mut zero = r19_sign_model(1, 3, 4, 8, 3);
        zero.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(zero.used, 2);
        assert!(zero.todo[..zero.used].iter().all(|&(j, _, _)| j != 18));

        let mut g = r19_sign_model(1, 3, 4, 8, 15);
        g.slope[18][3] = (96 * 4096, 0);
        g.bit_pos = 63;
        let p63 = g.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(g.used, 0);
        let pending63 = g.pending;
        g.bit_pos = 64;
        let p64 = g.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(g.used, 3);
        assert_eq!(g.todo[2], (18, 3, 2));
        assert_eq!(p64.pr, p63.pr);
        assert_eq!(p64.share, p63.share);
        assert_eq!(p64.base_p, p63.base_p);
        assert_eq!(p64.sel, p63.sel);
        assert_eq!(g.pending, pending63);
        assert_eq!(p64.final_p, p63.final_p + 192);
    }

    #[test]
    fn r19_sign_inversion_cursor_and_off_gate() {
        for &(cursor, expect_used, expect_19) in &[(0usize, 0usize, false), (1, 1, false),
                                                   (2, 2, false), (3, 2, false), (4, 3, true)] {
            let mut m = r19_sign_model(1, 3, cursor, 8, 15);
            m.predict(2048, 7, 2, 1, 0, 0, 0);
            assert_eq!(m.used, expect_used, "cursor {cursor}");
            assert_eq!(
                m.todo[..m.used].iter().any(|&(j, _, _)| j == 18),
                expect_19,
                "cursor {cursor}"
            );
        }

        let mut base_pos = r19_sign_model(1, 3, 4, 8, 15);
        let mut base_neg = r19_sign_model(1, 3, 4, 8, 0);
        base_pos.bit_pos = 63;
        base_neg.bit_pos = 63;
        assert_eq!(
            base_pos.predict(2048, 7, 2, 1, 0, 0, 0).final_p,
            base_neg.predict(2048, 7, 2, 1, 0, 0, 0).final_p
        );
        let mut pos = r19_sign_model(1, 3, 4, 8, 15);
        let mut neg = r19_sign_model(1, 3, 4, 8, 0);
        pos.slope[18][3] = (96 * 4096, 0);
        neg.slope[18][3] = (96 * 4096, 0);
        let ppos = pos.predict(2048, 7, 2, 1, 0, 0, 0);
        let pneg = neg.predict(2048, 7, 2, 1, 0, 0, 0);

        let mut bpos = r19_sign_model(1, 3, 4, 8, 15);
        let mut bneg = r19_sign_model(1, 3, 4, 8, 0);
        bpos.bit_pos = 63;
        bneg.bit_pos = 63;
        let bp = bpos.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        let bn = bneg.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        assert_eq!(ppos.final_p - bp, 192);
        assert_eq!(pneg.final_p - bn, -192);

        let mut off = r19_sign_model(1, 3, 4, 8, 15);
        off.slope[18][3] = (1234, 17);
        off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(off.used, 3);
        let saved = off.slope;
        off.prev_kind = 3;
        let gated = off.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(off.used, 0);
        off.todo[0] = (18, 3, 3);
        off.update(1, &gated);
        assert_eq!(off.slope, saved);
        assert_eq!(off.used, 0);
        assert_eq!(off.signs12, 15);

        let mut past = r19_sign_model(1, 3, 4, 4, 15);
        past.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(past.used, 0);
    }

    #[test]
    fn r19_clipping_halving_signs12_and_roundtrip() {
        let mut clip = r19_sign_model(1, 3, 4, 8, 15);
        clip.slope[16][3] = (192 * 4096, 0);
        clip.slope[17][3] = (192 * 4096, 0);
        clip.slope[18][3] = (192 * 4096, 0);
        clip.bit_pos = 63;
        let base = clip.predict(2048, 7, 2, 1, 0, 0, 0).final_p;
        clip.bit_pos = 64;
        assert_eq!(clip.predict(2048, 7, 2, 1, 0, 0, 0).final_p, base + 384);

        let mut hi = r19_sign_model(1, 3, 4, 8, 15);
        hi.slope[18][3] = (192 * 4096, 0);
        assert_eq!(hi.predict(4095, 7, 2, 1, 0, 0, 0).final_p, 4095);
        let mut lo = r19_sign_model(1, 3, 4, 8, 0);
        lo.slope[18][3] = (192 * 4096, 0);
        assert_eq!(lo.predict(1, 7, 2, 1, 0, 0, 0).final_p, 1);

        let mut half = r19_sign_model(1, 3, 4, 8, 15);
        let ph = half.predict(2048, 7, 2, 1, 0, 0, 0);
        half.slope[18][0] = (1001, 262143);
        half.todo[0] = (18, 0, 1);
        half.used = 1;
        let s_inc = 1001 + (4096 - i64::from(ph.final_p));
        half.update(1, &ph);
        assert_eq!(half.slope[18][0], (s_inc / 2, 131072));

        let mut m = r19_sign_model(1, 3, 4, 12, 15);
        let p = m.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p.scan_sign_loc, Some(1));
        m.update(1, &p);
        assert_eq!(m.signs12, 31);
        let p2 = m.predict(2048, 7, 2, 1, 0, 0, 0);
        m.update(0, &p2);
        assert_eq!(m.signs12, 62);
        m.prev_kind = 3;
        let off = m.predict(2048, 7, 2, 1, 0, 0, 0);
        m.update(1, &off);
        assert_eq!(m.signs12, 62);

        let entries: Vec<(u32, i32, u32, u32, u32, u32, u32, u32)> = (0..140)
            .map(|k| {
                let bit = u32::from(k % 3 == 0);
                let pbase = 256 + ((k * 193) % 3300) as i32;
                (bit, pbase, 7, 2, 1, 0, 0, 0)
            })
            .collect();
        let configure = |m: &mut Model| {
            for i in 0..180 {
                m.scan_list[i] = (((i % 4) as u16) << 3) | ((i % 7) as u16 + 1);
            }
            m.scan_len = 180;
            m.scan_cursor = 0;
            m.prev_kind = 2;
        };
        let (bytes, decoded, trace) = run_configured_bits(configure, &entries);
        assert!(!bytes.is_empty());
        assert_eq!(decoded, entries.iter().map(|e| e.0).collect::<Vec<_>>());
        assert_eq!(trace.len(), entries.len());
        let mut st = EncState { enc: BitEncoder::new(), model: Model::new() };
        configure(&mut st.model);
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
            st.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        assert!(st.model.slope[18].iter().any(|&(s, n)| s != 0 && n != 0));
    }

    fn slope_r21_model(bit_pos: u64, bool_run: u32, prevbool: i32) -> Model {
        let mut m = Model::new();
        m.bit_pos = bit_pos;
        m.bool_run = bool_run;
        m.prevbool = prevbool;
        m.kind_hist[0] = 0x0f;
        m
    }

    #[test]
    fn round12_slope_zero_state_and_inert_off_gate() {
        let m = Model::new();
        assert_eq!(m.slope, [[(0i64, 0i64); 8]; 25]);
        assert_eq!(m.todo, [(0u8, 0u8, 0i8); 10]);
        assert_eq!(m.used, 0);
        assert_eq!(m.prevbool, 0);

        let mut off = slope_r21_model(100, 0, 1000);
        let p = off.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(off.used, 0);
        assert_eq!(off.slope, [[(0i64, 0i64); 8]; 25]);
        let _ = p;
    }

    #[test]
    fn round12_slope_r21_sign_inversion_and_update() {
        let pbase = 2048i32;
        let mut base = slope_r21_model(100, 1, pbase - 512);
        let p0 = base.predict(pbase, 7, 0, 2, 0, 0, 0);
        let base_pending = base.pending;
        let idx = (p0.pb >> 2) as usize;
        let saved = (40960i64, 4096i64);
        let q = saved.0 / (saved.1 + 4096);

        let mut pos = slope_r21_model(100, 1, pbase - 512);
        pos.slope[20][idx] = saved;
        let pp = pos.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(pos.used, 1);
        assert_eq!(pos.todo[0], (20, idx as u8, 2));
        assert_eq!(pp.final_p, (p0.final_p + (2 * q) as i32).clamp(1, 4095));
        assert_eq!(pp.pr, p0.pr);
        assert_eq!(pp.share, p0.share);
        assert_eq!(pp.base_p, p0.base_p);
        assert_eq!(pos.pending, base_pending);
        assert_eq!(pos.pending.1, p0.final_p);
        pos.update(1, &pp);
        base.update(1, &p0);
        assert_eq!(pos.cal, base.cal);
        assert_eq!(pos.used, 0);
        let f = 2i64;
        let delta = f * (4096 - i64::from(pp.final_p));
        assert_eq!(pos.slope[20][idx], (saved.0 + delta, saved.1 + 4));

        let mut neg = slope_r21_model(100, 1, pbase + 512);
        neg.slope[20][idx] = saved;
        let pn = neg.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(neg.todo[0], (20, idx as u8, -2));
        assert_eq!(pn.final_p, (p0.final_p - (2 * q) as i32).clamp(1, 4095));
        assert_eq!(pn.pr, p0.pr);
        assert_eq!(neg.pending, base_pending);
        neg.update(1, &pn);
        let mut base2 = slope_r21_model(100, 1, pbase + 512);
        let p02 = base2.predict(pbase, 7, 0, 2, 0, 0, 0);
        base2.update(1, &p02);
        assert_eq!(neg.cal, base2.cal);
        let delta_neg = -f * (4096 - i64::from(pn.final_p));
        assert_eq!(neg.slope[20][idx], (saved.0 + delta_neg, saved.1 + 4));
        assert_eq!(pn.final_p - p0.final_p, -(pp.final_p - p0.final_p));
    }

    #[test]
    fn round12_slope_guard_63_64_and_clipping_halving() {
        let pbase = 2048i32;
        let mut zero = slope_r21_model(64, 1, pbase - 512);
        let pz = zero.predict(pbase, 7, 0, 2, 0, 0, 0);
        let idx = (pz.pb >> 2) as usize;

        let mut at63 = slope_r21_model(63, 1, pbase - 512);
        at63.slope[20][idx] = (192i64 * 4096, 0);
        let p63 = at63.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(at63.used, 0);
        assert_eq!(p63.final_p, pz.final_p);

        let mut at64 = slope_r21_model(64, 1, pbase - 512);
        at64.slope[20][idx] = (192i64 * 4096, 0);
        let p64 = at64.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(at64.used, 1);
        assert_eq!(p64.final_p, (pz.final_p + 384).clamp(1, 4095));

        // Feature f is clamped to [-3, 3] and the quotient to [-192, 192].
        let mut bigf = slope_r21_model(100, 1, pbase - 2560);
        bigf.slope[20][idx] = (192i64 * 4096, 0);
        let pb = bigf.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(bigf.todo[0], (20, idx as u8, 3));
        assert_eq!(pb.final_p, (pz.final_p + 384).clamp(1, 4095));

        let mut negclip = slope_r21_model(100, 1, pbase + 2560);
        negclip.slope[20][idx] = (192i64 * 4096, 0);
        let pn = negclip.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(negclip.todo[0], (20, idx as u8, -3));
        assert_eq!(pn.final_p, (pz.final_p - 384).clamp(1, 4095));

        let mut negquot = slope_r21_model(100, 1, pbase - 2560);
        negquot.slope[20][idx] = (-(192i64 * 4096), 0);
        let pq = negquot.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(negquot.todo[0], (20, idx as u8, 3));
        assert_eq!(pq.final_p, (pz.final_p - 384).clamp(1, 4095));

        // Slope energy halves at n >= 262144 after the update.
        let mut half = slope_r21_model(100, 1, pbase - 512);
        half.slope[20][idx] = (12345, 262143);
        let ph = half.predict(pbase, 7, 0, 2, 0, 0, 0);
        let f = i64::from(half.todo[0].2);
        let old_s = 12345i64;
        let want_s = (old_s + f * (4096 - i64::from(ph.final_p))) / 2;
        half.update(1, &ph);
        assert_eq!(half.slope[20][idx], (want_s, (262143 + f * f) / 2));
        assert!(half.slope[20][idx].1 < 262144);
        assert_eq!(half.used, 0);
    }

    #[test]
    fn round12_slope_off_gate_clears_stale_todo() {
        let pbase = 2048i32;
        let mut m = slope_r21_model(100, 1, pbase - 512);
        let p = m.predict(pbase, 7, 0, 2, 0, 0, 0);
        let idx = (p.pb >> 2) as usize;
        m.slope[20][idx] = (99999, 1234);
        let reg = m.slope;
        assert_eq!(m.used, 1);
        // A second prediction without an update to the first clears used.
        let off = m.predict(pbase, 7, 1, 1, 0, 0, 0);
        assert_eq!(m.used, 0);
        m.update(1, &off);
        assert_eq!(m.slope, reg);
        assert_eq!(m.used, 0);

        // Normal on-gate update then off-gate predict/update leaves slope alone.
        let mut n = slope_r21_model(100, 1, pbase - 512);
        let pn = n.predict(pbase, 7, 0, 2, 0, 0, 0);
        n.update(1, &pn);
        let after = n.slope;
        let off = n.predict(pbase, 7, 1, 1, 0, 0, 0);
        assert_eq!(n.used, 0);
        n.update(0, &off);
        assert_eq!(n.slope, after);
    }

    #[test]
    fn round12_slope_r21_symmetric_roundtrip() {
        let mut ev = Vec::new();
        for i in 0..96usize {
            let p12 = [512i32, 1024, 2048, 3072, 3584][i % 5];
            ev.push(TestEvent {
                kind: 0,
                val: (i * 7 + 1) & 1,
                param: 2,
                site: 5,
                icdf: [0; 16],
                p12,
            });
        }
        for &(val, bits) in &[(3usize, 4u32), (0x55, 8), (0xabcd, 16), (0x123456, 24)] {
            ev.push(TestEvent {
                kind: 2,
                val,
                param: bits,
                site: 6,
                icdf: [0; 16],
                p12: 2048,
            });
        }
        for &(val, cap) in &[(2usize, 6u32), (5, 8), (0, 4)] {
            ev.push(TestEvent {
                kind: 3,
                val,
                param: cap,
                site: 7,
                icdf: [0; 16],
                p12: 2048,
            });
        }
        let ic = make_icdf(5);
        ev.push(TestEvent { kind: 4, val: 3, param: 5, site: 8, icdf: ic, p12: 2048 });
        ev.push(TestEvent { kind: 4, val: 1, param: 5, site: 8, icdf: ic, p12: 2048 });
        let (bytes, decoded, _) = run_events(&ev);
        assert!(!bytes.is_empty());
        assert_eq!(decoded.len(), ev.len());
    }

    #[test]
    fn round12_slope_r22_bool_hist_imbalance() {
        let pbase = 2048i32;
        let mut off = Model::new();
        off.bit_pos = 100;
        off.kind_hist[0] = 0x0f;
        let p_off = off.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(off.used, 0);

        let mut zero = Model::new();
        zero.bit_pos = 100;
        zero.kind_hist[0] = 0x1f;
        let p0 = zero.predict(pbase, 7, 0, 2, 0, 0, 0);
        let idx = (p0.pb >> 2) as usize;

        let mut pos = Model::new();
        pos.bit_pos = 100;
        pos.kind_hist[0] = 0x1f;
        pos.slope[21][idx] = (4096 * 10, 0);
        let pp = pos.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(pos.used, 1);
        assert_eq!(pos.todo[0], (21, idx as u8, 1));
        assert_eq!(pp.final_p, (p0.final_p + 10).clamp(1, 4095));
        pos.update(0, &pp);
        let want = 4096 * 10 - i64::from(pp.final_p);
        assert_eq!(pos.slope[21][idx], (want, 1));

        let mut neg_base = Model::new();
        neg_base.bit_pos = 100;
        neg_base.kind_hist[0] = 0x01;
        let pn0 = neg_base.predict(pbase, 7, 0, 2, 0, 0, 0);
        let mut neg = Model::new();
        neg.bit_pos = 100;
        neg.kind_hist[0] = 0x01;
        neg.slope[21][idx] = (4096 * 10, 0);
        let pn = neg.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(neg.todo[0], (21, idx as u8, -3));
        assert_eq!(pn.final_p, (pn0.final_p - 30).clamp(1, 4095));
        let _ = p_off;
    }

    #[test]
    fn round12_slope_r23_lastword_transition_and_width_bounds() {
        let pbase = 2048i32;
        // Width 3, node 0: bit0=1, bit1=0 vs hist bit0=0 => signs +1,-1 => f=-1.
        let mut base = Model::new();
        base.bit_pos = 100;
        base.hist = 0;
        base.lastword[3] = 0b011;
        let p0 = base.predict(pbase, 7, 2, 3, 0, 0, 0);
        let idx = 0usize;
        let mut pos = Model::new();
        pos.bit_pos = 100;
        pos.hist = 0;
        pos.lastword[3] = 0b011;
        pos.slope[22][idx] = (4096 * 10, 0);
        let pp = pos.predict(pbase, 7, 2, 3, 0, 0, 0);
        assert_eq!(pos.used, 1);
        assert_eq!(pos.todo[0], (22, idx as u8, -1));
        assert_eq!(pp.final_p, (p0.final_p - 10).clamp(1, 4095));

        // Positive sign and node clamped to 7 for wide literals.
        let mut wide = Model::new();
        wide.bit_pos = 100;
        wide.hist = 1;
        wide.lastword[10] = (1u32 << 8) | (1u32 << 9); // node 8/9 bits both 1
        wide.slope[22][7] = (4096 * 5, 0);
        let pw = wide.predict(pbase, 7, 2, 10, 8, 0, 0);
        assert_eq!(wide.used, 1);
        assert_eq!(wide.todo[0], (22, 7, 1));
        let mut wide_base = Model::new();
        wide_base.bit_pos = 100;
        wide_base.hist = 1;
        wide_base.lastword[10] = wide.lastword[10];
        let pw0 = wide_base.predict(pbase, 7, 2, 10, 8, 0, 0);
        assert_eq!(pw.final_p, (pw0.final_p + 5).clamp(1, 4095));

        // Width 1 never indexes lastword; invalid node widths stay off-gate.
        let mut one = Model::new();
        one.bit_pos = 100;
        let p1 = one.predict(pbase, 7, 2, 1, 0, 0, 0);
        assert_eq!(one.used, 0);
        one.update(1, &p1);
        assert_eq!(one.lastword, [0u32; 25]);
        for &(nsym, node) in &[(2u32, 1u32), (2, 2), (4, 3), (4, 4), (8, 7)] {
            let mut m = Model::new();
            m.bit_pos = 100;
            let p = m.predict(pbase, 7, 2, nsym, node, 0, 0);
            assert_eq!(m.used, 0, "nsym={nsym} node={node}");
            m.update(1, &p);
        }
        // All legal widths 2..=24 update lastword with the exact mask and no overflow.
        let h = 0x15a5_5a5au32;
        for nsym in 2..=24u32 {
            let mut m = Model::new();
            m.bit_pos = 100;
            m.hist = h;
            let p = m.predict(pbase, 7, 2, nsym, 0, 0, 0);
            m.update(1, &p);
            let want = ((h << 1) | 1) & ((1u32 << nsym) - 1);
            assert_eq!(m.lastword[nsym as usize], want, "nsym={nsym}");
            for (w, &word) in m.lastword.iter().enumerate() {
                if w != nsym as usize {
                    assert_eq!(word, 0, "nsym={nsym} touched width {w}");
                }
            }
        }
    }

    #[test]
    fn round12_slope_r23_lastword_update_before_hist_shift() {
        let pbase = 2048i32;
        let mut m = Model::new();
        m.bit_pos = 10;
        m.hist = 0b101;
        let p = m.predict(pbase, 7, 2, 3, 0, 0, 0);
        assert_eq!(m.used, 0);
        m.update(1, &p);
        assert_eq!(m.lastword[3], 0b011);
        assert_eq!(m.hist, 0b1011);

        let mut w = Model::new();
        w.bit_pos = 10;
        w.hist = 0x00ff_ffff;
        let pw = w.predict(pbase, 7, 2, 24, 0, 0, 0);
        w.update(0, &pw);
        assert_eq!(w.lastword[24], ((0x00ff_ffffu32 << 1) | 0) & ((1u32 << 24) - 1));
    }

    fn r13_run_codec<F: Fn(&mut Model)>(
        configure: F,
        entries: &[(u32, i32, u32, u32, u32, u32, u32, u32)],
    ) -> (Vec<Prediction>, Model, Model) {
        let mut em = Model::new();
        configure(&mut em);
        let mut es = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in entries {
            es.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let etrace = es.model.trace.clone();
        let bytes = es.enc.finish();
        let mut dm = Model::new();
        configure(&mut dm);
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: dm };
        let mut decoded = Vec::with_capacity(entries.len());
        for &(_, pbase, site, kind, nsym, node, tag, shape) in entries {
            decoded.push(ds.code_bit(pbase, site, kind, nsym, node, tag, shape));
        }
        let bits: Vec<u32> = entries.iter().map(|&(bit, ..)| bit).collect();
        assert_eq!(decoded, bits);
        assert_eq!(etrace, ds.model.trace);
        (etrace, es.model, ds.model)
    }

    #[test]
    fn r13_scaffold_dimensions_initial_state_and_scan_off() {
        assert_eq!(R13_BASE_INPUT, 39);
        assert_eq!(R13_N_INPUTS, 20);
        assert_eq!(R13_N_TABLES, 10);
        assert_eq!(R13_CT_BITS, 14);
        assert_eq!(R13_CT_LIMIT, 31);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);

        let m = Model::new();
        assert_eq!(m.weights.len(), N_SETS * N_INPUTS);
        for s in 0..N_SETS {
            for i in 0..N_INPUTS {
                let want = if i == 0 {
                    1 << 16
                } else if i == 3 {
                    8192
                } else {
                    0
                };
                assert_eq!(m.weights[s * N_INPUTS + i], want, "s={s} i={i}");
            }
        }
        assert_eq!(m.shared, [[0; N_INPUTS]; 5]);
        for t in 0..R13_N_TABLES {
            assert_eq!(m.r13cts[t].mask(), (1usize << R13_CT_BITS) - 1);
            assert_eq!(m.r13cts[t].p_premasked(0), 2048);
            assert_eq!(m.r13cts[t].p_premasked(16383), 2048);
        }
        assert_eq!(m.r13_last_site, 0);
        assert_eq!(m.r13_cur_site, 0);
        assert_eq!(m.r13_cur_h, 0);
        assert_eq!(m.r13_cur_idxs, [0; 10]);
        assert_eq!(m.r13_cur_mask, 0);
        assert_eq!(m.r13_err_hist, [0; 5]);
        assert_eq!(m.r13_dec, 0);
        assert_eq!(m.r13_last_visit, [u32::MAX; 256]);
        assert_eq!(m.r13_prev2_pb, 0);
        assert_eq!(m.r13_prev2_nsym, 0);
        assert_eq!(m.r13_row_res, [0; N_SETS]);
        assert_eq!(m.r13_last_pos, [[u32::MAX; 2]; 5]);
        assert_eq!(m.r13_last_err, 0);
        assert_eq!(m.r13_res_streak, 0);
        assert_eq!(m.r13_temp, [0; 5]);
        assert_eq!(m.r13_cbias, [0; 45]);
        assert_eq!(m.r13_var, [4_000_000; 5]);
        assert_eq!(m.r13_shock, 0);
        assert_eq!(m.r13_alpha, [(0, 0); 45]);
        assert_eq!((m.r13_e_t, m.r13_e_tk), (0, 0));
        assert_eq!((m.r13_e_alpha_cls, m.r13_e_alpha_f, m.r13_e_alpha_out), (0, 0, 0));
        assert_eq!(m.odds14, [0; 80]);
        assert_eq!(m.stash14, (80, 0, 0));

        let mut plane = [0u8; 1024];
        plane[32 * 7 + 11] = 93;
        assert_eq!(scan_plane_off(&plane, 7, 11), 93);
        assert_eq!(scan_plane_off(&plane, 0, 0), 0);
        assert_eq!(scan_plane_off(&plane, -1, 11), 0);
        assert_eq!(scan_plane_off(&plane, 7, -1), 0);
        assert_eq!(scan_plane_off(&plane, 32, 11), 0);
        assert_eq!(scan_plane_off(&plane, 7, 32), 0);
        assert_eq!(scan_plane_off(&plane, i32::MIN, 0), 0);
        assert_eq!(scan_plane_off(&plane, 0, i32::MAX), 0);
    }

    fn r13_wrap_r23(out: i32, v: i64) -> i32 {
        let extra = (v.saturating_sub(4_000_000) >> 10).clamp(0, 768) as i32;
        if extra == 0 {
            return out;
        }
        let t = stretch(out);
        let scaled = ((i64::from(t) * i64::from(4096 - extra)) >> 12) as i32;
        squash(scaled.clamp(-2047, 2047)).clamp(1, 4095)
    }

    #[test]
    fn r13_r23_variance_exact_math_clamps_and_updates() {
        let site = 7u32;
        let cases = [
            (0u32, 2u32, 4_000_000i64),
            (0, 2, 4_000_000 + (512 << 10)),
            (1, 1, 4_000_000 + (768 << 10)),
            (2, 1, 4_000_000 + (300 << 10)),
            (3, 1, 3_000_000),
            (4, 3, 4_000_000 + (768 << 10) + 999_999),
        ];
        for &(kind, nsym, v) in &cases {
            let mut m = Model::new();
            m.bit_pos = 0;
            m.r13_var[kind as usize] = v;
            let p = m.predict(3000, site, kind, nsym, 0, 0, 0);
            assert_ne!(m.pending.0, usize::MAX, "kind={kind} nsym={nsym}");
            let out0 = m.pending.1;
            assert_eq!(p.final_p, r13_wrap_r23(out0, v), "kind={kind} v={v}");
            if v <= 4_000_000 {
                assert_eq!(p.final_p, out0);
            }
            let extra = (v.saturating_sub(4_000_000) >> 10).clamp(0, 768) as i32;
            if extra > 768 {
                panic!("unexpected extra");
            }
            let scaled = ((i64::from(stretch(out0)) * i64::from(4096 - extra)) >> 12) as i32;
            if extra > 0 {
                assert_eq!(
                    p.final_p,
                    squash(scaled.clamp(-2047, 2047)).clamp(1, 4095)
                );
            }
            assert_eq!(m.r13_cur_site, site);
            assert_eq!(m.r13_cur_mask, 0);
            assert_eq!(m.r13_cur_idxs, [u32::MAX; 10]);
        }

        // extra clamp at 768 and saturation at output bounds.
        let mut cap = Model::new();
        cap.bit_pos = 0;
        cap.r13_var[0] = 1 << 30;
        let pc = cap.predict(3000, site, 0, 2, 0, 0, 0);
        let extra = 768i32;
        let t = stretch(cap.pending.1);
        let scaled = ((i64::from(t) * i64::from(4096 - extra)) >> 12) as i32;
        assert_eq!(pc.final_p, squash(scaled.clamp(-2047, 2047)).clamp(1, 4095));

        let mut hi = Model::new();
        hi.bit_pos = 0;
        hi.bias.fill(500_000);
        hi.r13_var[0] = 4_000_000 + (768 << 10);
        let ph = hi.predict(4095, site, 0, 2, 0, 0, 0);
        assert_eq!(
            ph.final_p,
            r13_wrap_r23(hi.pending.1, 4_000_000 + (768 << 10))
        );
        let mut lo = Model::new();
        lo.bit_pos = 0;
        lo.bias.fill(-500_000);
        lo.r13_var[0] = 4_000_000 + (768 << 10);
        let pl = lo.predict(1, site, 0, 2, 0, 0, 0);
        assert_eq!(
            pl.final_p,
            r13_wrap_r23(lo.pending.1, 4_000_000 + (768 << 10))
        );

        // Exact EMA update and clamps, per min(kind,4) slot.
        for &(old, bit, pbase) in &[
            (4_000_000i64, 1u32, 2048i32),
            (0, 0, 2048),
            (1, 1, 4095),
            (1_000_000, 1, 3000),
            (1 << 24, 0, 100),
        ] {
            let mut u = Model::new();
            u.bit_pos = 0;
            u.r13_var[0] = old;
            let pu = u.predict(pbase, site, 0, 2, 0, 0, 0);
            let err = i64::from(bit) * 4096 - i64::from(pu.final_p);
            let want = ((old * 7 + err * err) / 8).clamp(0, 1 << 24);
            u.update(bit, &pu);
            assert_eq!(u.r13_var[0], want, "old={old} bit={bit} pbase={pbase}");
            assert_eq!(u.r13_var[2], 4_000_000);
            assert_eq!(u.r13_cur_mask, 0);
            assert_eq!(u.r13_cur_idxs, [u32::MAX; 10]);
        }

        // Zero-state identity, then warm update changes the next prediction.
        let mut warm = Model::new();
        let pw = warm.predict(3000, site, 0, 2, 0, 0, 0);
        assert_eq!(pw.final_p, warm.pending.1);
        assert_eq!(warm.r13_var, [4_000_000; 5]);
        warm.update(0, &pw);
        let nv = warm.r13_var[0];
        let err = -(i64::from(pw.final_p));
        assert_eq!(nv, ((4_000_000i64 * 7 + err * err) / 8).clamp(0, 1 << 24));
        let pw2 = warm.predict(3000, site, 0, 2, 0, 0, 0);
        assert_eq!(pw2.final_p, r13_wrap_r23(warm.pending.1, nv));
    }

    #[test]
    fn r13_r23_zero_state_preserved_state_and_codec() {
        let site = 9u32;
        let mut z = Model::new();
        let p0 = z.predict(2048, site, 0, 2, 0, 0, 0);
        assert_ne!(z.pending.0, usize::MAX);
        assert_eq!(p0.final_p, z.pending.1);
        assert_eq!(z.r13_var, [4_000_000; 5]);
        assert_eq!(z.r13_cur_mask, 0);
        assert_eq!(z.r13_cur_idxs, [u32::MAX; 10]);
        z.update(1, &p0);
        assert_eq!(z.r13_cur_mask, 0);
        for t in 0..R13_N_TABLES {
            assert_eq!(z.r13cts[t].p_premasked(0), 2048, "slot {t}");
        }

        let make = |seed: bool| {
            let mut m = Model::new();
            m.bit_pos = 0;
            if seed {
                m.r13_var[0] = 4_000_000 + (512 << 10);
            }
            m
        };
        let mut a = make(false);
        let mut b = make(true);
        let pa = a.predict(3000, site, 0, 2, 0, 0, 0);
        let pb = b.predict(3000, site, 0, 2, 0, 0, 0);
        assert_eq!(pa.pr, pb.pr);
        assert_eq!(pa.share, pb.share);
        assert_eq!(pa.base_p, pb.base_p);
        assert_eq!(pa.sel, pb.sel);
        assert_eq!(pa.kind, pb.kind);
        assert_eq!(pa.nsym, pb.nsym);
        assert_eq!(pa.node, pb.node);
        assert_eq!(pa.pb, pb.pb);
        assert_eq!(pa.idxs, pb.idxs);
        assert_eq!(pa.inputs, pb.inputs);
        assert_eq!(pa.suffix_idx, pb.suffix_idx);
        assert_eq!(pa.extra, pb.extra);
        assert_eq!(pa.extra2, pb.extra2);
        assert_eq!(pa.scan_idxs, pb.scan_idxs);
        assert_eq!(pa.node_tc_idx, pb.node_tc_idx);
        assert_eq!(pa.scan_sign_loc, pb.scan_sign_loc);
        assert_eq!(a.pending, b.pending);
        assert_ne!(pa.final_p, pb.final_p);

        a.update(1, &pa);
        b.update(1, &pb);
        assert_eq!(a.pending, b.pending);
        assert_eq!(a.cal, b.cal);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.shared, b.shared);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.shares, b.shares);
        assert_eq!(a.wide_share, b.wide_share);
        assert_eq!(a.gain, b.gain);
        assert_eq!(a.r, b.r);
        assert_eq!(a.used, 0);
        assert_eq!(b.used, 0);
        assert_ne!(b.r13_var[0], 4_000_000 + (512 << 10));

        let entries = [
            (1u32, 2048i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 1500, 7, 1, 1, 0, 0, 0),
            (1, 3000, 8, 2, 1, 0, 0, 0),
            (0, 700, 8, 3, 4, 0, 0, 0),
            (1, 3500, 7, 4, 3, 0, 0, 0),
            (1, 2048, 7, 0, 2, 0, 0, 0),
        ];
        let configure = |m: &mut Model| {
            m.bit_pos = 0;
            m.r13_var = [
                4_000_000 + (700 << 10),
                4_000_000 + (512 << 10),
                4_000_000,
                4_000_000 + (200 << 10),
                4_000_000 + (768 << 10),
            ];
        };
        let (trace, em, dm) = r13_run_codec(configure, &entries);
        assert_eq!(trace.len(), entries.len());
        assert_eq!(em.r13_var, dm.r13_var);
        assert_eq!(em.r13_cur_mask, dm.r13_cur_mask);
        assert_eq!(em.r13_cur_mask, 0);
        assert_ne!(
            em.r13_var,
            [
                4_000_000 + (700 << 10),
                4_000_000 + (512 << 10),
                4_000_000,
                4_000_000 + (200 << 10),
                4_000_000 + (768 << 10),
            ]
        );
    }

    fn r14_sign_model(cursor: usize, tok: u16) -> Model {
        let mut m = Model::new();
        m.scan_len = cursor + 1;
        m.scan_cursor = cursor;
        m.scan_list[cursor] = tok;
        m.prev_kind = 2;
        m
    }

    fn r14_update_odds_ref(odds: i32, bit: u32, o: i32, t: i32) -> i32 {
        let f = |p: i32| if bit == 1 { p } else { 4096 - p };
        let q = ((4096 * f(t)) / (f(t) + f(o))).clamp(1, 4095);
        (odds + stretch(q)).clamp(-1536, 1536)
    }

    #[test]
    fn r14_w5_r21_sign_routing_and_sentinel() {
        for tok in 0..8u16 {
            let mut m = r14_sign_model(1, tok);
            let p = m.predict(3000, 7, 2, 1, 0, 0, 0);
            assert_eq!(m.stash14.0, tok as usize, "cursor>0 tok={tok}");
            assert_eq!(m.stash14.1, p.final_p);
            assert_eq!(m.stash14.2, p.base_p);

            let mut m0 = r14_sign_model(0, tok);
            let p0 = m0.predict(3000, 7, 2, 1, 0, 0, 0);
            assert_eq!(m0.stash14.0, 8 + tok as usize, "cursor=0 tok={tok}");
            assert_eq!(m0.stash14.1, p0.final_p);
            assert_eq!(m0.stash14.2, p0.base_p);
        }

        // Sign gate off conditions do not select an R21 cell; non-sign one-bit
        // literals fall through to R22 once enabled (cumulative).
        let mut prev3 = r14_sign_model(1, 3);
        prev3.prev_kind = 3;
        assert_eq!(prev3.predict(2048, 7, 2, 1, 0, 0, 0).final_p, prev3.stash14.1);
        assert_eq!(prev3.stash14.0, 24, "prev_kind=3 falls through");

        let mut end = r14_sign_model(1, 3);
        end.scan_cursor = end.scan_len;
        end.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(end.stash14.0, 16, "cursor==len falls through");

        for &(kind, nsym, node) in &[
            (1u32, 1u32, 0u32),
            (3, 3, 0),
        ] {
            let mut m = Model::new();
            m.scan_len = 1;
            m.scan_cursor = 0;
            m.scan_list[0] = 5;
            m.prev_kind = 2;
            let p = m.predict(2048, 7, kind, nsym, node, 0, 0);
            assert_eq!(m.stash14.0, 80, "unrouted kind={kind} nsym={nsym}");
            let before = m.odds14;
            m.update(1, &p);
            assert_eq!(m.odds14, before, "sentinel update kind={kind}");
        }

        // Only the routed cell changes on update.
        let mut r = r14_sign_model(0, 5);
        let p = r.predict(3000, 7, 2, 1, 0, 0, 0);
        assert_eq!(r.stash14.0, 13);
        let (j, o, t) = r.stash14;
        let before = r.odds14;
        r.update(1, &p);
        let want = r14_update_odds_ref(before[j], 1, o, t);
        assert_eq!(r.odds14[j], want);
        for k in 0..80 {
            if k != j {
                assert_eq!(r.odds14[k], before[k], "cell {k} touched");
            }
        }
    }

    #[test]
    fn r14_w5_r22_literal1_routing_priority_and_holes() {
        let mut seen = [false; 80];
        for prev_kind in 0..=6u32 {
            for run in 0..=4u8 {
                let mut m = Model::new();
                m.prev_kind = prev_kind;
                m.one_run = run;
                m.scan_len = 0;
                m.scan_cursor = 0;
                let p = m.predict(3000, 7, 2, 1, 0, 0, 0);
                let want = if prev_kind == 3 {
                    24 + run as usize
                } else {
                    16 + run as usize
                };
                assert_eq!(
                    m.stash14.0, want,
                    "prev_kind={prev_kind} run={run}"
                );
                assert_eq!(m.stash14.1, p.final_p);
                assert_eq!(m.stash14.2, p.base_p);
                seen[want] = true;
            }
        }
        for c in 16..32usize {
            let reachable = (16..=20).contains(&c) || (24..=28).contains(&c);
            assert_eq!(seen[c], reachable, "R22 cell {c}");
        }
        for hole in [21usize, 22, 23, 29, 30, 31] {
            assert!(!seen[hole], "R22 hole {hole} reachable");
        }

        // Sign takes priority for one-bit literal decisions; R22 does not override.
        let mut s = r14_sign_model(0, 5);
        s.one_run = 2;
        s.prev_kind = 2;
        let p = s.predict(3000, 7, 2, 1, 0, 0, 0);
        assert_eq!(s.stash14.0, 13, "sign routing must win over R22");
        assert_eq!(s.stash14.1, p.final_p);

        // Prev-kind 3 disables the sign gate and selects the upper R22 half.
        let mut up = r14_sign_model(0, 5);
        up.prev_kind = 3;
        up.one_run = 4;
        let pu = up.predict(3000, 7, 2, 1, 0, 0, 0);
        assert_eq!(up.stash14.0, 28);
        assert_eq!(up.stash14.1, pu.final_p);
    }

    #[test]
    fn r14_w5_r24_bool_log_odds_band_routing_and_holes() {
        let mut repr = [0i32; 32];
        for pb in 0..32usize {
            let want_pb = pb as u32;
            repr[pb] = (1..=4095)
                .find(|&p| p_bucket(p) == want_pb)
                .unwrap_or_else(|| panic!("no pbase for pb={pb}"));
        }
        let mut seen = [false; 80];
        for pb in 0..32usize {
            let pbase = repr[pb];
            let mut m = Model::new();
            let p = m.predict(pbase, 7, 0, 2, 0, 0, 0);
            assert_eq!(p.pb, pb as u32);
            let want = 48 + (pb >> 1);
            assert_eq!(m.stash14.0, want, "pb={pb} pbase={pbase}");
            assert_eq!(m.stash14.1, p.final_p);
            assert_eq!(m.stash14.2, p.base_p);
            seen[want] = true;
        }
        for c in 48..64usize {
            assert!(seen[c], "R24 cell {c} unreachable");
        }
        // Non-bool decisions never use R24 cells even at extreme probabilities.
        for pbase in [1i32, 4095] {
            let mut m = r14_sign_model(0, 4);
            let p = m.predict(pbase, 7, 2, 1, 0, 0, 0);
            assert_eq!(m.stash14.0, 12, "sign must not route to R24");
            assert_eq!(m.stash14.1, p.final_p);
            let mut lit = Model::new();
            lit.prev_kind = 2;
            lit.one_run = 1;
            let pl = lit.predict(pbase, 7, 2, 1, 0, 0, 0);
            assert_eq!(lit.stash14.0, 17, "literal1 must not route to R24");
            assert_eq!(lit.stash14.1, pl.final_p);
        }
    }

    #[test]
    fn r14_w5_r25_cdf_routing_and_holes() {
        let mut seen = [false; 80];
        let mut try_cell = |nsym: u32, scan_active: bool, node: u32, up: bool| {
            let mut m = Model::new();
            m.scan_active = scan_active;
            m.bias.fill(if up { 1_000_000 } else { -1_000_000 });
            let p = m.predict(2048, 7, 4, nsym, node, 0, 0);
            let active = nsym == 4 && scan_active;
            let want = 64
                + 4 * usize::from(active)
                + 8 * usize::from(nsym == 4)
                + 2 * usize::from(node > 65535)
                + usize::from(p.pr > p.base_p);
            assert_eq!(p.pr > p.base_p, up, "nsym={nsym} node={node}");
            assert_eq!(m.stash14.0, want, "nsym={nsym} active={scan_active} node={node} up={up}");
            assert_eq!(m.stash14.1, p.final_p);
            assert_eq!(m.stash14.2, p.base_p);
            seen[want] = true;
        };
        for nsym in [4u32, 5] {
            for scan_active in [false, true] {
                for node in [0u32, 65535, 65536] {
                    for up in [false, true] {
                        try_cell(nsym, scan_active, node, up);
                    }
                }
            }
        }
        for c in 64..80usize {
            let reachable = !(68..=71).contains(&c);
            assert_eq!(seen[c], reachable, "R25 cell {c}");
        }
        for hole in 68..=71usize {
            assert!(!seen[hole], "R25 hole {hole} reachable");
        }
        // nsym!=4 never sets the active bit even if scan_active is stale.
        let mut stale = Model::new();
        stale.scan_active = true;
        stale.bias.fill(-1_000_000);
        let ps = stale.predict(2048, 7, 4, 5, 0, 0, 0);
        assert_eq!(stale.stash14.0, 64);
        assert_eq!(stale.stash14.1, ps.final_p);
    }

    #[test]
    fn r14_w5_all_80_indices_and_unreachable_holes() {
        let mut seen = [false; 80];
        // R21: 0..15, sign token low bits plus cursor==0 bit.
        for tok in 0..8u16 {
            for cursor in [0usize, 1] {
                let mut m = r14_sign_model(cursor, tok);
                m.predict(3000, 7, 2, 1, 0, 0, 0);
                seen[m.stash14.0] = true;
            }
        }
        // R22: 16..20 and 24..28 via one_run 0..4 and prev_kind==3.
        for prev_kind in [0u32, 3, 5] {
            for run in 0..=4u8 {
                let mut m = Model::new();
                m.prev_kind = prev_kind;
                m.one_run = run;
                m.scan_len = 0;
                m.predict(3000, 7, 2, 1, 0, 0, 0);
                seen[m.stash14.0] = true;
            }
        }
        // R23 was rejected as a 4-byte cumulative regression and is not enabled:
        // all 32..47 cells stay unreachable sentinel 80.
        for node in 0..=15u32 {
            let mut m = Model::new();
            let p = m.predict(3000, 7, 2, 4, node, 0, 0);
            assert_eq!(m.stash14.0, 80, "disabled R23 node={node}");
            assert_eq!(m.stash14.1, p.final_p);
            let before = m.odds14;
            m.update(1, &p);
            assert_eq!(m.odds14, before, "disabled R23 update node={node}");
        }
        // R24: 48..63 via pb>>1.
        let mut reps = [0i32; 16];
        for pbase in 1..=4095i32 {
            let band = (p_bucket(pbase) >> 1) as usize;
            if reps[band] == 0 {
                reps[band] = pbase;
            }
        }
        for band in 0..16usize {
            assert_ne!(reps[band], 0, "no representative for R24 band {band}");
            let mut m = Model::new();
            m.predict(reps[band], 7, 0, 2, 0, 0, 0);
            seen[m.stash14.0] = true;
        }
        // R25: 64..79 reachable status.
        for nsym in [4u32, 5] {
            for active in [false, true] {
                for node in [0u32, 65536] {
                    for up in [false, true] {
                        let mut m = Model::new();
                        m.scan_active = active;
                        m.bias.fill(if up { 1_000_000 } else { -1_000_000 });
                        m.predict(2048, 7, 4, nsym, node, 0, 0);
                        seen[m.stash14.0] = true;
                    }
                }
            }
        }
        let holes = [
            21usize, 22, 23, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
            43, 44, 45, 46, 47, 68, 69, 70, 71,
        ];
        for c in 0..80usize {
            let expect = !holes.contains(&c);
            assert_eq!(seen[c], expect, "cell {c} seen={} expect={}", seen[c], expect);
        }
    }

    #[test]
    fn r14_w5_sentinel_after_routed_bit() {
        let mut m = Model::new();
        let p1 = m.predict(3000, 7, 2, 1, 0, 0, 0);
        let j1 = m.stash14.0;
        assert!(j1 < 80, "first decision must route");
        let (_, o1, t1) = m.stash14;
        m.update(1, &p1);
        let after_routed = m.odds14;
        assert_eq!(after_routed[j1], r14_update_odds_ref(0, 1, o1, t1));

        // Next decision is unrouted (kind 3): sentinel 80, no fallback to j1.
        let p2 = m.predict(3000, 7, 3, 3, 0, 0, 0);
        assert_eq!(m.stash14.0, 80);
        assert_eq!(m.stash14.1, p2.final_p);
        assert_eq!(m.stash14.2, p2.base_p);
        m.update(1, &p2);
        assert_eq!(m.odds14, after_routed, "sentinel must not reuse prior cell");

        // Also after a routed sign bit, a wide literal (R23 disabled) is sentinel.
        let mut s = r14_sign_model(0, 6);
        let ps = s.predict(3000, 7, 2, 1, 0, 0, 0);
        assert_eq!(s.stash14.0, 14);
        s.update(0, &ps);
        let after_sign = s.odds14;
        let pw = s.predict(3000, 7, 2, 4, 3, 0, 0);
        assert_eq!(s.stash14.0, 80);
        assert_eq!(s.stash14.1, pw.final_p);
        s.update(1, &pw);
        assert_eq!(s.odds14, after_sign);
    }

    #[test]
    fn r14_w5_common_scoring_identical_opposite_and_saturation() {
        // Identical expert predictions (t == o) contribute exactly zero.
        for bit in 0..=1u32 {
            for &p in &[1i32, 2048, 4095] {
                let mut m = Model::new();
                let pred = m.predict(2048, 7, 1, 1, 0, 0, 0);
                m.odds14[7] = 321;
                m.stash14 = (7, p, p);
                m.update(bit, &pred);
                assert_eq!(m.odds14[7], 321, "bit={bit} p={p}");
                assert!(m.odds14.iter().enumerate().all(|(k, &v)| k == 7 || v == 0));
            }
        }

        // Exact probability mass ratio and floor division for tails.
        for &(o, t) in &[
            (1i32, 4095i32),
            (4095, 1),
            (1000, 3000),
            (3000, 1000),
            (17, 4081),
            (4094, 4095),
        ] {
            for bit in 0..=1u32 {
                let mut m = Model::new();
                let pred = m.predict(2048, 7, 1, 1, 0, 0, 0);
                m.odds14[23] = 123;
                m.stash14 = (23, o, t);
                let want = r14_update_odds_ref(123, bit, o, t);
                m.update(bit, &pred);
                assert_eq!(m.odds14[23], want, "o={o} t={t} bit={bit}");
            }
        }
        assert_eq!(r14_update_odds_ref(0, 1, 4095, 1), -1536);
        assert_eq!(r14_update_odds_ref(0, 1, 1, 4095), 1536);
        assert_eq!(r14_update_odds_ref(0, 0, 4095, 1), 1536);
        assert_eq!(r14_update_odds_ref(0, 0, 1, 4095), -1536);

        // Saturation clamps to [-1536, 1536].
        for &(start, bit, o, t, want) in &[
            (1500i32, 1u32, 1i32, 4095i32, 1536i32),
            (1536, 1, 1, 4095, 1536),
            (-1500, 1, 4095, 1, -1536),
            (-1536, 1, 4095, 1, -1536),
            (1500, 1, 4095, 1, -547),
        ] {
            let mut m = Model::new();
            let pred = m.predict(2048, 7, 1, 1, 0, 0, 0);
            m.odds14[5] = start;
            m.stash14 = (5, o, t);
            m.update(bit, &pred);
            assert_eq!(m.odds14[5], want, "start={start} bit={bit} o={o} t={t}");
        }
        // Repeated updates stay saturated.
        let mut sat = Model::new();
        let pred = sat.predict(2048, 7, 1, 1, 0, 0, 0);
        sat.odds14[5] = 1536;
        sat.stash14 = (5, 1, 4095);
        for _ in 0..8 {
            sat.update(1, &pred);
            assert_eq!(sat.odds14[5], 1536);
        }
        sat.odds14[5] = -1536;
        sat.stash14 = (5, 4095, 1);
        for _ in 0..8 {
            sat.update(1, &pred);
            assert_eq!(sat.odds14[5], -1536);
        }
    }

    #[test]
    fn r14_w5_warm_boundary_and_preserved_fields() {
        let configure = |odds: i32| {
            move |m: &mut Model| {
                m.scan_len = 2;
                m.scan_cursor = 1;
                m.scan_list[1] = 5;
                m.prev_kind = 2;
                m.odds14[5] = odds;
            }
        };
        let mut lo = Model::new();
        configure(768)(&mut lo);
        lo.bit_pos = 65535;
        let mut hi = Model::new();
        configure(1500)(&mut hi);
        hi.bit_pos = 0;
        let plo = lo.predict(3000, 7, 2, 1, 0, 0, 0);
        let phi = hi.predict(3000, 7, 2, 1, 0, 0, 0);

        assert_eq!(lo.stash14.0, 5);
        assert_eq!(hi.stash14.0, 5);
        assert_eq!(lo.stash14.1, plo.final_p);
        assert_eq!(hi.stash14.1, lo.stash14.1);
        assert_eq!(hi.stash14.2, phi.base_p);
        assert_eq!(plo.final_p, lo.stash14.1, "odds==768 must not blend");
        let a = squash(1500 - 768);
        let want = ((4096 - a) * hi.stash14.1 + a * phi.base_p + 2048) >> 12;
        assert_eq!(phi.final_p, want, "conf blend formula");
        assert_ne!(phi.final_p, plo.final_p);
        assert_eq!(phi.pr, plo.pr);
        assert_eq!(phi.share, plo.share);
        assert_eq!(phi.base_p, plo.base_p);
        assert_eq!(phi.sel, plo.sel);
        assert_eq!(phi.kind, plo.kind);
        assert_eq!(phi.nsym, plo.nsym);
        assert_eq!(phi.node, plo.node);
        assert_eq!(phi.pb, plo.pb);
        assert_eq!(phi.idxs, plo.idxs);
        assert_eq!(phi.inputs, plo.inputs);
        assert_eq!(phi.extra, plo.extra);
        assert_eq!(phi.extra2, plo.extra2);
        assert_eq!(phi.scan_idxs, plo.scan_idxs);
        assert_eq!(phi.node_tc_idx, plo.node_tc_idx);
        assert_eq!(phi.scan_sign_loc, plo.scan_sign_loc);
        assert_eq!(lo.pending, hi.pending);

        // Update: non-final-p state stays identical; final-p consumers see blend.
        lo.update(1, &plo);
        hi.update(1, &phi);
        assert_eq!(lo.pending, hi.pending);
        assert_eq!(lo.cal, hi.cal);
        assert_eq!(lo.weights, hi.weights);
        assert_eq!(lo.shared, hi.shared);
        assert_eq!(lo.bias, hi.bias);
        assert_eq!(lo.shares, hi.shares);
        assert_eq!(lo.wide_share, hi.wide_share);
        assert_eq!(lo.gain, hi.gain);
        assert_eq!(lo.r, hi.r);
        assert_eq!(lo.odds14[5] - 768, hi.odds14[5] - 1500);
        assert_eq!(lo.odds14[..5], hi.odds14[..5]);
        assert_eq!(lo.odds14[6..], hi.odds14[6..]);
        let err_lo = 4096 - i64::from(plo.final_p);
        let err_hi = 4096 - i64::from(phi.final_p);
        assert_eq!(lo.r13_var[2], ((4_000_000i64 * 7 + err_lo * err_lo) / 8).clamp(0, 1 << 24));
        assert_eq!(hi.r13_var[2], ((4_000_000i64 * 7 + err_hi * err_hi) / 8).clamp(0, 1 << 24));
        assert_ne!(lo.r13_var[2], hi.r13_var[2]);
    }

    #[test]
    fn r14_w5_mixed_roundtrip_across_warmup() {
        let configure = |seed: i32| {
            move |m: &mut Model| {
                m.bit_pos = 65530;
                m.scan_len = 1024;
                m.prev_kind = 2;
                for i in 0..1024 {
                    m.scan_list[i] = ((i % 8) as u16) | (((i % 5) as u16) << 3);
                }
                m.odds14.fill(seed);
            }
        };
        let mut entries = Vec::new();
        let kinds = [
            (0u32, 2u32, 0u32),
            (2, 4, 3),
            (2, 1, 0),
            (1, 1, 0),
            (4, 4, 0),
            (4, 5, 5),
            (3, 3, 2),
        ];
        for i in 0..40usize {
            let pbase = [512i32, 1000, 2048, 3000, 3584][i % 5];
            let bit = ((i * 5 + 1) & 1) as u32;
            if i == 6 {
                entries.push((bit, 1000, 7, 2, 1, 0, 0, 0));
            } else {
                let (kind, nsym, node) = kinds[i % kinds.len()];
                entries.push((bit, pbase, 7, kind, nsym, node, 0, 0));
            }
        }
        let (trace_seed, em, dm) = r13_run_codec(configure(1500), &entries);
        let (trace_zero, emz, dmz) = r13_run_codec(configure(768), &entries);
        assert_eq!(trace_seed.len(), entries.len());
        assert_eq!(trace_zero.len(), entries.len());
        assert_eq!(em.odds14, dm.odds14);
        assert_eq!(em.stash14, dm.stash14);
        assert_eq!(emz.odds14, dmz.odds14);
        assert_eq!(emz.stash14, dmz.stash14);
        assert_eq!(em.bit_pos, 65530 + entries.len() as u64);
        assert_ne!(
            trace_seed[0].final_p, trace_zero[0].final_p,
            "odds above threshold must blend without bit-position gate"
        );
        assert_ne!(em.odds14, [1500; 80]);
        assert!(em.odds14[..16].iter().any(|&v| v != 0));
    }

    #[test]
    fn r13_tail_surprise_formula_roots_safety_and_roundtrip() {
        let mut m = Model::new();
        assert_eq!(m.masses14, [0; 16]);
        assert_eq!(m.tail14, [0; 17]);
        assert_eq!(m.predict(3000, 7, 4, 5, 5, 0, 0).inputs[51], 0);

        let cases = [
            (32768u32, -2i32),
            (16384, -1),
            (8192, 0),
            (4096, 1),
            (2048, 2),
            (1024, 3),
            (512, 4),
            (1, 4),
            (0, 4),
        ];
        for &(val, want) in &cases {
            let mut x = Model::new();
            let mut w = [0u32; 16];
            w[2] = val;
            x.sym_begin(&w, 5);
            assert_eq!(x.masses14, w);
            x.sym_end(5, 2, 0);
            assert_eq!(x.tail14[5], want, "val={val}");
        }

        let mut q = Model::new();
        let mut w = [0u32; 16];
        w[0] = 32768;
        w[1] = 8192;
        w[2] = 1024;
        w[3] = 2048;
        w[4] = 512;
        q.sym_begin(&w, 5);
        q.sym_end(5, 0, 0);
        assert_eq!(q.tail14[5], -2);
        q.sym_begin(&w, 5);
        q.sym_end(5, 2, 0);
        assert_eq!(q.tail14[5], 3);
        assert_eq!(q.tail14[4], 0);

        let mut r = Model::new();
        r.tail14[4] = -1;
        r.tail14[5] = 3;
        assert_eq!(r.predict(3000, 7, 4, 5, 5, 0, 0).inputs[51], 144);
        assert_eq!(r.predict(1000, 7, 4, 5, 5, 0, 0).inputs[51], -144);
        assert_eq!(r.predict(2048, 7, 4, 5, 5, 0, 0).inputs[51], 0);
        assert_eq!(r.predict(3000, 7, 4, 4, 4, 0, 0).inputs[51], -48);
        assert_eq!(r.predict(3000, 7, 4, 4, 0x10004, 0, 0).inputs[51], -48);
        assert_eq!(r.predict(3000, 7, 4, 5, 2, 0, 0).inputs[51], 0);
        assert_eq!(r.predict(3000, 7, 2, 5, 5, 0, 0).inputs[51], 0);

        // H masses copy depends only on the distribution, never the symbol.
        let mut a = Model::new();
        let mut b = Model::new();
        let dist = [1u32, 1, 1, 1, 8192, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        a.sym_begin(&dist, 5);
        b.sym_begin(&dist, 5);
        assert_eq!(a.masses14, b.masses14);
        assert_eq!(a.tail14, b.tail14);
        assert_eq!(
            a.predict(2800, 7, 4, 5, 5, 0, 0).inputs[51],
            b.predict(2800, 7, 4, 5, 5, 0, 0).inputs[51]
        );
        a.sym_end(5, 0, 0);
        b.sym_end(5, 4, 0);
        assert_eq!(a.masses14, b.masses14);
        assert_ne!(a.tail14[5], b.tail14[5]);

        // Empty/zero distribution and upper bound indices are safe.
        let mut z = Model::new();
        z.sym_begin(&[0u32; 16], 16);
        z.sym_end(16, 15, 0);
        assert_eq!(z.tail14[16], 4);
        let mut z0 = Model::new();
        z0.sym_end(0, 0, 0);
        assert_eq!(z0.tail14[0], 4);

        let make_icdf = |probs: &[u32]| -> Vec<u16> {
            let mut acc = 32768u32;
            let mut out = Vec::new();
            for &p in probs {
                acc -= p;
                out.push(acc as u16);
            }
            out
        };
        let ic4 = make_icdf(&[20000, 8000, 3000, 1768]);
        let ic5 = make_icdf(&[10000, 9000, 8000, 4000, 1768]);
        let mut es = EncState { enc: BitEncoder::new(), model: Model::new() };
        enc_cdf_impl(&mut es, 1, &ic4, 4, 7);
        enc_cdf_impl(&mut es, 3, &ic4, 4, 7);
        enc_cdf_impl(&mut es, 4, &ic5, 5, 8);
        enc_cdf_impl(&mut es, 0, &ic5, 5, 8);
        let etrace = es.model.trace.clone();
        let etail = es.model.tail14;
        let EncState { enc, model: em } = es;
        let bytes = enc.finish();
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: Model::new() };
        assert_eq!(dec_cdf_impl(&mut ds, &ic4, 4, 7), 1);
        assert_eq!(dec_cdf_impl(&mut ds, &ic4, 4, 7), 3);
        assert_eq!(dec_cdf_impl(&mut ds, &ic5, 5, 8), 4);
        assert_eq!(dec_cdf_impl(&mut ds, &ic5, 5, 8), 0);
        assert_eq!(ds.model.trace, etrace);
        assert_eq!(ds.model.tail14, etail);
        assert_eq!(ds.model.tail14, em.tail14);
        assert_eq!(ds.model.masses14, em.masses14);
    }

    #[test]
    fn r11_collision_concentration_ties_roots_and_symbol_independence() {
        let mut m = Model::new();
        assert_eq!(m.conc14, 0);
        let mut w = [0u32; 16];
        w[0] = 100;
        m.sym_begin(&w, 5);
        assert_eq!(m.conc14, 384);
        let w2 = [10u32; 16];
        m.sym_begin(&w2, 5);
        assert_eq!(m.conc14, 0);
        let mut w3 = [0u32; 16];
        w3[0] = 7;
        w3[1] = 7;
        m.sym_begin(&w3, 3);
        assert_eq!(m.conc14, 64);
        m.sym_begin(&[0u32; 16], 4);
        assert_eq!(m.conc14, 0);

        // Ordinary non-four root, sign orientation and gating.
        let mut orange = Model::new();
        orange.conc14 = 123;
        let root = orange.predict(3000, 7, 4, 5, 5, 0, 0);
        assert_eq!(root.inputs[49], 123);
        let neg = orange.predict(1000, 7, 4, 5, 5, 0, 0);
        assert_eq!(neg.inputs[49], -123);
        let zero = orange.predict(2048, 7, 4, 5, 5, 0, 0);
        assert_eq!(zero.inputs[49], 0);
        let child = orange.predict(3000, 7, 4, 5, 2, 0, 0);
        assert_eq!(child.inputs[49], 0);

        // Alternate root and four-way ordinary root are below nsym 5; four-way
        // alternate root checks first14 but does not emit R11.
        let alt = orange.predict(3000, 7, 4, 4, 0x10004, 0, 0);
        assert_eq!(alt.inputs[49], 0);
        let four = orange.predict(3000, 7, 4, 4, 4, 0, 0);
        assert_eq!(four.inputs[49], 0);
        let noncdf = orange.predict(3000, 7, 2, 5, 5, 0, 0);
        assert_eq!(noncdf.inputs[49], 0);

        // H depends only on the CDF weights, never on the realized symbol.
        let mut a = Model::new();
        let mut b = Model::new();
        let dist = [5u32, 9, 3, 1, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        a.sym_begin(&dist, 5);
        b.sym_begin(&dist, 5);
        assert_eq!(a.conc14, b.conc14);
        let pa = a.predict(2800, 7, 4, 5, 5, 0, 0);
        let pb = b.predict(2800, 7, 4, 5, 5, 0, 0);
        assert_eq!(pa.inputs[49], pb.inputs[49]);
        assert_eq!(pa.inputs[49], b.conc14);
        a.sym_end(5, 0, 0);
        b.sym_end(5, 4, 0);
        assert_eq!(a.conc14, b.conc14);
        assert_eq!(
            a.predict(2800, 7, 4, 5, 5, 0, 0).inputs[49],
            b.predict(2800, 7, 4, 5, 5, 0, 0).inputs[49]
        );

        let entries = [
            (1u32, 2048i32, 7u32, 4u32, 5u32, 5u32, 3u32, 0u32),
            (0, 1500, 7, 4, 5, 2, 3, 0),
            (1, 3000, 8, 4, 4, 0x10004, 4, 0),
            (0, 700, 8, 4, 4, 0x0004, 4, 0),
            (1, 2048, 7, 0, 2, 0, 0, 0),
        ];
        r13_run_codec(|_| {}, &entries);
    }

    fn r14_root_model() -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_i = 0;
        m.scan_end = 50;
        m
    }

    fn r14_set_level(t: &mut CounterTable, idx: usize, level: u8) {
        let (bit, n) = match level {
            0 => return,
            1 => (1, 8),
            2 => (1, 300),
            _ => (0, 200),
        };
        for _ in 0..n {
            t.update_premasked(idx, bit);
        }
    }

    #[test]
    fn r14_r17_conflict_tc_zero_opposite_votes_gate_and_learning() {
        let probe = {
            let mut m = r14_root_model();
            let p = m.predict(2048, 7, 4, 4, 0x0001_0004, 0, 0);
            (p.scan_idxs[1] as usize, p.scan_idxs[2] as usize, p.node_tc_idx as usize)
        };
        let make = |la: u8, lb: u8, lc: u8| {
            let mut m = r14_root_model();
            // inputs 37=scan TC (a), 38=node TC (b), 36=scan mass (c)
            r14_set_level(&mut m.newcts[2], probe.1, la);
            r14_set_level(&mut m.node_tc, probe.2, lb);
            r14_set_level(&mut m.newcts[1], probe.0, lc);
            m
        };

        // Common TC magnitude, opposite spatial mass: passes.
        for &(la, lb, lc, want_nonzero) in &[
            (2u8, 1u8, 3u8, true),  // +, smaller +, - => min is b
            (1, 2, 3, true),        // +, larger +, - => min is a
            (3, 3, 2, true),        // -, -, + => negative common magnitude
            (2, 2, 2, false),       // +, +, +: c agrees, off
            (2, 3, 1, false),       // +, -, -: b opposes a, off
            (0, 2, 3, false),       // a zero, off
            (2, 0, 3, false),       // b zero, off
            (2, 1, 0, false),       // c zero, off
        ] {
            let mut m = make(la, lb, lc);
            let p = m.predict(3000, 7, 4, 4, 0x0001_0004, 0, 0);
            let (a, b, c) = (p.inputs[37], p.inputs[38], p.inputs[36]);
            let expected = if a * b > 0 && a * c < 0 {
                a.signum() * a.abs().min(b.abs()).min(c.abs()) / 2
            } else {
                0
            };
            assert_eq!(p.inputs[55], expected, "levels={la},{lb},{lc} abc={a},{b},{c}");
            assert_eq!(p.inputs[55] != 0, want_nonzero, "levels={la},{lb},{lc}");
            assert_eq!(p.inputs[54], 0);
            assert_eq!(p.inputs[56], 0);
            assert_eq!(p.inputs[57], 0);
            assert_eq!(p.inputs[58], 0);

            let base = p.sel * N_INPUTS;
            assert_eq!(m.weights[base + 55], 0);
            assert_eq!(m.shared[4][55], 0);
            let mut zeroed = p.inputs;
            zeroed[55] = 0;
            assert_eq!(
                m.raw_dot(p.sel, 4, 4, stretch(3000), &p.inputs),
                m.raw_dot(p.sel, 4, 4, stretch(3000), &zeroed)
            );
        }

        // Signed one-bit learning for the accepted positive and negative feature.
        for &(la, lb, lc, bit) in &[(2u8, 1u8, 3u8, 1u32), (3, 3, 2, 1), (2, 1, 3, 0)] {
            let mut m = make(la, lb, lc);
            let p = m.predict(3000, 7, 4, 4, 0x0001_0004, 0, 0);
            let feat = p.inputs[55];
            assert_ne!(feat, 0);
            let base = p.sel * N_INPUTS;
            let w0 = m.weights[base + 55] as i64;
            let s0 = m.shared[4][55] as i64;
            m.update(bit, &p);
            let err = i64::from(bit) * 4096 - i64::from(p.pr);
            let mut d = rounddiv(err * feat as i64, 1 << LR_SHIFT);
            if p.share >= 32768 {
                d *= 2;
            }
            d = slow_established_step(d, p.kind, p.nsym, 55);
            d = six_way_learning_step(d, p.kind, p.nsym);
            let g = rounddiv(d, 4);
            assert_eq!(m.shared[4][55] as i64, s0 + g);
            assert_eq!(m.weights[base + 55] as i64, w0 + d - g);
            if bit == 0 && feat > 0 {
                assert!(d < 0);
            }
            if bit == 1 && feat > 0 {
                assert!(d > 0);
            }
            if bit == 1 && feat < 0 {
                assert!(d < 0);
            }
        }

        // Off-gate root/extension cases.
        let mut ext = make(2, 1, 3);
        ext.scan_ext = true;
        let pe = ext.predict(3000, 7, 4, 4, 0x0001_0004, 0, 0);
        assert_eq!(pe.inputs[55], 0);
        let mut nonroot = make(2, 1, 3);
        let pn = nonroot.predict(3000, 7, 4, 4, 0x0000_0004, 0, 0);
        assert_eq!(pn.inputs[55], 0);

        let entries = [
            (1u32, 3000i32, 7u32, 4u32, 4u32, 0x0001_0004u32, 0u32, 0u32),
            (0, 1500, 7, 0, 2, 0, 0, 0),
            (1, 2048, 7, 4, 4, 0x0001_0004, 0, 0),
        ];
        let configure = |m: &mut Model| {
            m.bit_pos = 0;
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_i = 0;
            m.scan_end = 50;
        };
        let (trace, em, dm) = r13_run_codec(configure, &entries);
        assert_eq!(trace.len(), entries.len());
        assert_eq!(em.weights, dm.weights);
        assert_eq!(em.shared, dm.shared);
    }

    #[test]
    fn r14_r20_bool_consensus_zero_opposite_gate_and_learning() {
        let probe = {
            let mut m = Model::new();
            let p = m.predict(2048, 7, 0, 2, 0, 0, 0);
            (p.extra2[7].unwrap(), p.extra2[8].unwrap())
        };
        let make = |lc: u8, ls: u8| {
            let mut m = Model::new();
            r14_set_level(&mut m.counts[R11_COUNTER], probe.0, lc);
            r14_set_level(&mut m.counts[R13_COUNTER], probe.1, ls);
            m
        };

        for &(lc, ls, want_nonzero) in &[
            (2u8, 2u8, true),
            (1, 2, true),
            (2, 1, true),
            (3, 3, true),
            (2, 3, false),
            (3, 2, false),
            (0, 2, false),
            (2, 0, false),
            (0, 0, false),
        ] {
            let mut m = make(lc, ls);
            let pbase = 2048;
            let x0 = stretch(pbase);
            let p = m.predict(pbase, 7, 0, 2, 0, 0, 0);
            let a0 = p.inputs[32];
            let b0 = p.inputs[33];
            let a = a0 - x0;
            let b = b0 - x0;
            let expected = if a0 != 0 && b0 != 0 && a * b > 0 {
                a.signum() * a.abs().min(b.abs()).min(256)
            } else {
                0
            };
            assert_eq!(p.inputs[58], expected, "lc={lc} ls={ls} in={a0},{b0}");
            assert_eq!(p.inputs[58] != 0, want_nonzero, "lc={lc} ls={ls}");
            if lc == 2 && ls == 2 {
                assert!(a.abs() > 256 && b.abs() > 256);
                assert_eq!(p.inputs[58], 256);
            }
            assert_eq!(p.inputs[54], 0);
            assert_eq!(p.inputs[55], 0);
            assert_eq!(p.inputs[56], 0);
            assert_eq!(p.inputs[57], 0);
            let base = p.sel * N_INPUTS;
            assert_eq!(m.weights[base + 58], 0);
            assert_eq!(m.shared[0][58], 0);
            let mut zeroed = p.inputs;
            zeroed[58] = 0;
            assert_eq!(
                m.raw_dot(p.sel, 0, 0, x0, &p.inputs),
                m.raw_dot(p.sel, 0, 0, x0, &zeroed)
            );
        }

        // Base-relative flip: both logits below a high prior are a negative consensus.
        let mut hi = make(2, 2);
        let pbase = 4095;
        let x0 = stretch(pbase);
        let p = hi.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert!(p.inputs[32] < x0 && p.inputs[33] < x0);
        assert_eq!(p.inputs[58], -256);

        // Exact equality to base suppresses the feature even with both counters nonzero.
        let mut eq = make(1, 1);
        let pval = eq.counts[R11_COUNTER].p_premasked(probe.0);
        let pe = eq.predict(pval, 7, 0, 2, 0, 0, 0);
        assert_ne!(pe.inputs[32], 0);
        assert_eq!(pe.inputs[32], stretch(pval));
        assert_eq!(pe.inputs[58], 0);

        // Signed local/shared learning after one bit (first bool visit doubles, then x4).
        for &(lc, ls, pbase, bit) in &[
            (2u8, 2u8, 2048i32, 1u32),
            (2, 2, 2048, 0),
            (2, 2, 4095, 1),
            (2, 2, 4095, 0),
        ] {
            let mut m = make(lc, ls);
            let p = m.predict(pbase, 7, 0, 2, 0, 0, 0);
            let feat = p.inputs[58];
            assert_ne!(feat, 0);
            let base = p.sel * N_INPUTS;
            let w0 = m.weights[base + 58] as i64;
            let s0 = m.shared[0][58] as i64;
            m.update(bit, &p);
            let err = i64::from(bit) * 4096 - i64::from(p.pr);
            let mut d = rounddiv(err * feat as i64, 1 << LR_SHIFT_BOOL);
            d *= 4; // first-visit bool warmup
            d = slow_established_step(d, 0, 2, 58);
            d = six_way_learning_step(d, 0, 2);
            let g = rounddiv(d, 4);
            assert_eq!(m.shared[0][58] as i64, s0 + g, "pbase={pbase} bit={bit}");
            assert_eq!(m.weights[base + 58] as i64, w0 + d - g, "pbase={pbase} bit={bit}");
            let expect_neg = (bit == 0) == (feat > 0);
            assert_eq!(d < 0, expect_neg, "pbase={pbase} bit={bit} feat={feat}");
        }

        // Non-bool decisions stay off-gate.
        let mut one = make(2, 2);
        let po = one.predict(3000, 7, 1, 1, 0, 0, 0);
        assert_eq!(po.inputs[58], 0);

        let entries = [
            (1u32, 3000i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (0, 1500, 7, 0, 2, 0, 0, 0),
            (1, 2048, 7, 4, 4, 0x0000_0103, 0, 0),
        ];
        let configure = |m: &mut Model| {
            m.bit_pos = 0;
            let idx = (mix_hash(0, m.compact & 0xffff) as usize)
                & m.counts[R11_COUNTER].mask();
            for _ in 0..300 {
                m.counts[R11_COUNTER].update_premasked(idx, 1);
            }
            let sidx = (mix_hash(m.bool_run, m.last_n) as usize)
                & m.counts[R13_COUNTER].mask();
            for _ in 0..300 {
                m.counts[R13_COUNTER].update_premasked(sidx, 1);
            }
        };
        let (trace, em, dm) = r13_run_codec(configure, &entries);
        assert_eq!(trace.len(), entries.len());
        assert_ne!(trace[0].inputs[58], 0);
        assert_eq!(em.weights, dm.weights);
        assert_eq!(em.shared, dm.shared);
    }

    fn r15_job_f(m: &Model, id: usize) -> Option<i32> {
        let mut found = None;
        for &(ix, f) in &m.jobs15[..m.len15] {
            let ix = ix as usize;
            assert!(ix < 25 * 32, "job index out of range: {ix}");
            if ix / 32 + 1 == id {
                assert!(found.is_none(), "duplicate job id {id}");
                found = Some(i32::from(f));
            }
        }
        found
    }

    fn r15_find_kind0_pbase(want_f: i32) -> (i32, i32) {
        for pbase in 2..4095 {
            let x0 = i64::from(stretch(pbase));
            let pr = squash(((24576i64 * x0) >> 16) as i32).clamp(1, 4095);
            let h = hedge_prob(57344, pr, pbase);
            let adj = 2048 - h;
            if (2048 - h) / 64 == want_f && adj.abs() <= 192 {
                return (pbase, adj);
            }
        }
        panic!("no pbase for want_f={want_f}");
    }

    fn r15_apply_kind0(m: &mut Model, want_f: i32) -> i32 {
        let (pbase, adj) = r15_find_kind0_pbase(want_f);
        m.bit_pos = 64;
        m.bool_run = 1;
        m.prev_kind = 2;
        m.prevbool = pbase - 256; // put(21) feature is +1
        let i = (p_bucket(pbase) >> 2) as usize;
        m.slope[20][i] = (i64::from(adj) * 4096, 0);
        pbase
    }

    fn r15_kind0_setup(want_f: i32) -> Model {
        let mut m = Model::new();
        r15_apply_kind0(&mut m, want_f);
        m
    }

    #[test]
    fn r15_scaffold_initial_state_and_zero_job_identity() {
        let m = Model::new();
        assert_eq!(m.score15, vec![(0i64, 0i64); 25 * 32]);
        assert_eq!(m.jobs15, [(0u16, 0i8); 25]);
        assert_eq!(m.len15, 0);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(N_COUNTERS + NEW_COUNTERS + 1 + R13_N_TABLES, 46);

        // Central ordinary prediction queues no jobs and is an identity.
        let mut z = Model::new();
        let p = z.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p.final_p, 2048);
        assert_eq!(z.stash14.1, p.final_p);
        assert_eq!(z.len15, 0);

        // Extreme outputs remain exact identities when all learned curvature is cold,
        // even though the unconditional R24/R25 jobs are queued.
        for &pbase in &[1i32, 4095] {
            let mut b = Model::new();
            let p = b.predict(pbase, 7, 2, 1, 0, 0, 0);
            assert!((1..=4095).contains(&p.final_p));
            assert_eq!(p.final_p, b.stash14.1, "pbase={pbase}");
            assert_eq!(p.final_p, pbase, "pbase={pbase}");
            let out = b.stash14.1;
            let want24 = (((out - 2048) / 128) * (4 - (out - 2048).abs() / 512) / 4)
                .clamp(-3, 3);
            let want25 = ((((out - 2048).abs() - 1536).max(0) / 128)).clamp(-3, 3);
            assert_eq!(r15_job_f(&b, 24), Some(want24), "pbase={pbase}");
            assert_eq!(r15_job_f(&b, 25), Some(want25), "pbase={pbase}");
            assert!(b.jobs15[..b.len15].iter().all(|&(ix, _)| ix as usize / 32 >= 23));
            assert_eq!(r15_job_f(&b, 22), None);
            assert_eq!(r15_job_f(&b, 23), None);
            assert_eq!(r15_job_f(&b, 21), None);
        }
    }

    #[test]
    fn r15_hand_computed_first_update_positive_and_negative() {
        // Documented example: (s,h)=(32768,65536), f=2, out=2048.
        // A clean warm model at the seeded cell gives coeff=62, d15=124 -> 2079.
        let mut probe = r15_kind0_setup(2);
        let pbase = r15_find_kind0_pbase(2).0;
        assert_eq!(probe.predict(pbase, 7, 0, 2, 0, 0, 0).final_p, 2048);
        assert_eq!(probe.stash14.1, 2048);
        assert_eq!(probe.len15, 1);
        assert_eq!(r15_job_f(&probe, 23), Some(2));
        assert_eq!(probe.jobs15[0].0 as usize, 32 * 22 + 7);
        let mut warm = Model::new();
        r15_apply_kind0(&mut warm, 2);
        warm.score15[32 * 22 + 7] = (32768, 65536);
        let pa = warm.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(pa.final_p, 2079);
        assert_eq!(warm.stash14.1, 2048);
        let coeff = 4096i64 * 32768 / (65536 + (1 << 21));
        assert_eq!(coeff, 62);
        let delta = 2 * coeff;
        assert_eq!(delta, 124);
        let want = (2048 + rounddiv(2048 * 2048 * delta, 1 << 24) as i32).clamp(1, 4095);
        assert_eq!(want, 2079);
        assert_eq!(warm.len15, 1);
        warm.update(1, &pa);
        assert_eq!(warm.score15[32 * 22 + 7], (36802, 69632));
        assert_eq!(warm.len15, 0);

        // Negative feature sign: identical geometry, f=-2.
        let (npbase, _) = r15_find_kind0_pbase(-2);
        let mut b = r15_kind0_setup(-2);
        b.score15[32 * 22 + 7] = (32768, 65536);
        let pb = b.predict(npbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(b.stash14.1, 2048);
        assert_eq!(r15_job_f(&b, 23), Some(-2));
        assert_eq!(pb.final_p, 2017);
        b.update(1, &pb);
        assert_eq!(b.score15[32 * 22 + 7], (28610, 69632));
        assert_eq!(b.len15, 0);

        // One curvature unit below warm: still queues, no correction, then learns.
        let mut c = r15_kind0_setup(2);
        c.score15[32 * 22 + 7] = (32768, 65535);
        let pc = c.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(pc.final_p, 2048);
        assert_eq!(r15_job_f(&c, 23), Some(2));
        c.update(1, &pc);
        assert_eq!(c.score15[32 * 22 + 7], (36864, 69631));
        assert_eq!(c.len15, 0);
    }

    #[test]
    fn r15_halving_negative_rounding_clamps_and_stale_jobs() {
        // Halving at h >= 1<<28 after adding the current job.
        let (pbase, _) = r15_find_kind0_pbase(2);
        let mut h = r15_kind0_setup(2);
        h.score15[32 * 22 + 7] = (0, (1 << 28) - 1);
        let ph = h.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(ph.final_p, 2048);
        h.update(1, &ph);
        assert_eq!(h.score15[32 * 22 + 7], (2048, 134_219_775));
        assert!(h.score15[32 * 22 + 7].1 < 1 << 28);

        // Truncation toward zero for a negative coefficient:
        // 4096*(-1000)/2162688 = -1 (not -2), so d15=-1 and output stays 2048.
        let (p1, _) = r15_find_kind0_pbase(1);
        let mut n = r15_kind0_setup(1);
        n.score15[32 * 22 + 7] = (-1000, 65536);
        let pn = n.predict(p1, 7, 0, 2, 0, 0, 0);
        assert_eq!(n.stash14.1, 2048);
        assert_eq!(r15_job_f(&n, 23), Some(1));
        assert_eq!(pn.final_p, 2048);
        let coeff = (4096i64 * -1000 / (65536 + (1 << 21))).clamp(-1024, 1024);
        assert_eq!(coeff, -1);
        n.update(1, &pn);
        assert_eq!(n.score15[32 * 22 + 7], (1048, 66560));
        // Negative output capping (rounddiv on negative delta) is symmetric.
        let mut neg = r15_kind0_setup(2);
        neg.score15[32 * 22 + 7] = (-32768, 65536);
        let pneg = neg.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(pneg.final_p, 2017);

        // Simultaneous d15 clamp: R24 f=3 plus R25 f=2 saturate together to 1536.
        for &(s_seed, want_sign) in &[(1_000_000i64, 1i64), (-1_000_000, -1)] {
            let mut c = Model::new();
            let ix24 = 32 * 23 + 5;
            let ix25 = 32 * 24 + 5;
            c.score15[ix24] = (s_seed, 65536);
            c.score15[ix25] = (s_seed, 65536);
            let pc = c.predict(3840, 7, 2, 1, 0, 0, 0);
            assert_eq!(r15_job_f(&c, 24), Some(3));
            assert_eq!(r15_job_f(&c, 25), Some(2));
            let pre = c.stash14.1;
            let d = 1536i64 * want_sign;
            let want = (pre
                + rounddiv(i64::from(pre) * i64::from(4096 - pre) * d, 1 << 24) as i32)
                .clamp(1, 4095);
            assert_eq!(pc.final_p, want, "s_seed={s_seed}");
            c.update(1, &pc);
            let e = 4096 - want as i64;
            assert_eq!(c.score15[ix24].0, s_seed + 3 * e);
            assert_eq!(c.score15[ix25].0, s_seed + 2 * e);
        }

        // Stale jobs are cleared by P and by U.
        let mut st = Model::new();
        let stale = 32 * 10 + 3;
        st.score15[stale] = (1234, 65536);
        st.jobs15[0] = (stale as u16, 3);
        st.len15 = 1;
        let pz = st.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(st.len15, 0);
        st.update(1, &pz);
        assert_eq!(st.score15[stale], (1234, 65536));

        // U clears the queue: a second update must not re-apply old jobs.
        let mut u = r15_kind0_setup(2);
        u.score15[32 * 22 + 7] = (32768, 65536);
        let pu = u.predict(pbase, 7, 0, 2, 0, 0, 0);
        assert_eq!(u.len15, 1);
        u.update(1, &pu);
        let after = u.score15[32 * 22 + 7];
        assert_eq!(u.len15, 0);
        u.update(1, &pu);
        assert_eq!(u.score15[32 * 22 + 7], after);
    }

    #[test]
    fn r15_r21_r22_formulas_and_j14_sentinel_gate() {
        // R22 positive and negative hedge curvature.
        for &(pbase, weight0, diff, want_f) in &[
            (1200i32, 0i64, 2048i32 - 1200, 1i32),
            (3000, 0, 2048 - 3000, -1),
        ] {
            let mut m = Model::new();
            m.bit_pos = 64;
            m.weights[256 * N_INPUTS] = weight0 as i32;
            let p = m.predict(pbase, 7, 2, 1, 0, 0, 0);
            assert_eq!(p.pr, 2048, "pbase={pbase}");
            assert_eq!(p.base_p, pbase);
            assert_eq!(p.pr - p.base_p, diff);
            let want = diff.signum() * (diff.abs() / 512).pow(2);
            assert_eq!(want, want_f);
            assert_eq!(r15_job_f(&m, 22), Some(want.clamp(-3, 3)), "pbase={pbase}");
            assert_eq!(m.jobs15[..m.len15].iter().find(|&&(ix, _)| ix as usize / 32 == 21)
                .map(|&(ix, _)| ix as usize % 32), Some(5));
        }

        // R21 is gated by j14<80 AND odds14[j14]>768, and uses post-wrapper out.
        let pbase = r15_find_kind0_pbase(2).0;
        let j14 = 48 + (p_bucket(pbase) >> 1) as usize;
        assert!(j14 < 80);
        for &(odds, expect_job) in &[(0i32, false), (768, false), (769, true), (1500, true)] {
            let mut m = r15_kind0_setup(2);
            m.odds14[j14] = odds;
            let p = m.predict(pbase, 7, 0, 2, 0, 0, 0);
            assert!(m.len15 > 0);
            let pre = m.stash14.1;
            let a = squash(odds - 768);
            let post = if odds > 768 {
                ((4096 - a) * pre + a * p.base_p + 2048) >> 12
            } else {
                pre
            };
            let want_f = ((post - pre) / 64).clamp(-3, 3);
            if expect_job {
                assert_eq!(r15_job_f(&m, 21), Some(want_f), "odds={odds}");
            } else {
                assert_eq!(r15_job_f(&m, 21), None, "odds={odds}");
            }
        }

        // Sentinel j14==80 (unrouted kind) must not read odds14 or queue R21.
        let mut sent = Model::new();
        sent.odds14.fill(1500);
        let ps = sent.predict(2048, 7, 1, 1, 0, 0, 0);
        assert_eq!(sent.stash14.0, 80);
        assert_eq!(r15_job_f(&sent, 21), None);
        assert!(sent.len15 == 0 || sent.jobs15[..sent.len15].iter().all(|&(ix, _)| ix as usize / 32 != 20));
        assert_eq!(ps.final_p, sent.stash14.1);
    }

    #[test]
    fn r15_score_bounds_and_codec_roundtrip() {
        // Score cells stay below saturation after updates and never overflow.
        let mut base = Model::new();
        let pred0 = base.predict(2048, 7, 2, 1, 0, 0, 0);
        for p in [1i32, 17, 512, 2048, 3584, 4095] {
            for &bit in &[0u32, 1] {
                for &f in &[-3i8, -1, 1, 3] {
                    let mut m = Model::new();
                    let ix = 32 * 22 + 7;
                    m.score15[ix] = (0, (1 << 28) - 1);
                    m.jobs15[0] = (ix as u16, f);
                    m.len15 = 1;
                    let mut pred = pred0;
                    pred.final_p = p;
                    for _ in 0..4 {
                        m.jobs15[0] = (ix as u16, f);
                        m.len15 = 1;
                        m.update(bit, &pred);
                        let (s, h) = m.score15[ix];
                        assert!(h >= 0 && h < 1 << 28, "p={p} bit={bit} f={f} h={h}");
                        assert!(s.abs() <= 4095 * h + 4095, "p={p} bit={bit} f={f} s={s} h={h}");
                    }
                    assert_eq!(m.len15, 0);
                }
            }
        }

        // Codec trace and learned score state stay identical across encode/decode.
        let configure = |m: &mut Model| {
            m.bit_pos = 64;
            m.scan_len = 4;
            m.scan_cursor = 1;
            m.prev_kind = 2;
            for i in 0..4 {
                m.scan_list[i] = ((i as u16 % 4) << 3) | 1;
            }
            m.odds14.fill(900);
            for (i, c) in m.score15.iter_mut().enumerate() {
                *c = (if i & 1 == 0 { 4000 } else { -4000 }, 65536 + (i as i64 % 5) * 1024);
            }
        };
        let entries = [
            (0u32, 1000i32, 7u32, 0u32, 2u32, 0u32, 0u32, 0u32),
            (1, 2048, 7, 0, 2, 0, 0, 0),
            (1, 3000, 7, 2, 1, 0, 0, 0),
            (0, 1500, 7, 2, 4, 3, 0, 0),
            (1, 3500, 7, 3, 3, 2, 0, 0),
            (0, 1200, 7, 4, 4, 0, 0, 0),
            (1, 2800, 7, 4, 5, 5, 0, 0),
            (0, 512, 7, 2, 6, 4, 0, 0),
            (1, 3584, 7, 0, 2, 0, 0, 0),
        ];
        let (trace, em, dm) = r13_run_codec(configure, &entries);
        assert_eq!(trace.len(), entries.len());
        assert_eq!(em.score15, dm.score15);
        assert_eq!(em.jobs15, dm.jobs15);
        assert_eq!(em.len15, 0);
        assert_eq!(dm.len15, 0);
        assert!(em.score15.iter().any(|&(s, _)| s != 0));
        for &(s, h) in &em.score15 {
            assert!(h >= 0 && h < 1 << 28);
            assert!(s.abs() <= 4095 * (h.max(1)) + 4095);
        }
        // At least one prediction's final_p must reflect a nonzero P correction.
        assert!(trace.iter().any(|p| p.final_p != p.pr || p.final_p != p.base_p));
        // All queued indices during mapping stayed inside the 25-bank table.
        assert!(em.jobs15.iter().all(|&(ix, _)| (ix as usize) < 25 * 32));
    }

    fn r16_w5_job_f(m: &Model, idx: usize) -> Option<i8> {
        m.list16[..m.n16]
            .iter()
            .find(|&&(i, _)| i as usize == idx)
            .map(|&(_, f)| f)
    }

    #[test]
    fn r16_w5_scaffold_dimensions_and_r21_formula() {
        let m = Model::new();
        assert_eq!(m.mean16, vec![0i32; 25 * 9 * 4]);
        assert_eq!(m.fit16, vec![(0i64, 0i64); 25 * 9]);
        assert_eq!(m.list16, [(0u8, 0i8); 25]);
        assert_eq!(m.n16, 0);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);
        assert_eq!(N_COUNTERS + NEW_COUNTERS + 1 + R13_N_TABLES, 46);

        // R21 is unconditional and indexes ID 21 / class 8 on the fresh kind-1 path.
        for &pbase in &[3000i32, 1000] {
            let sel = Model::new().predict(2048, 7, 1, 1, 0, 0, 0).sel;
            let mut b = Model::new();
            b.weights[sel * N_INPUTS] = 4 << 16;
            let p = b.predict(pbase, 7, 1, 1, 0, 0, 0);
            let x0 = stretch(pbase);
            let dot = b.raw_dot(p.sel, 1, 1, x0, &p.inputs);
            let raw = ((dot >> 16) as i32).clamp(-2048, 2048)
                - stretch(hedge_prob(p.share, p.pr, p.base_p));
            let rawc = raw.clamp(-1024, 1024);
            let i = 20 * 9 + 8;
            if rawc > 0 {
                assert!(pbase == 3000);
            } else {
                assert!(pbase == 1000);
            }
            let q = (p.final_p >> 10) as usize;
            assert_eq!(b.mean16[4 * i + q], rawc, "pbase={pbase}");
            let f = (rawc / 96).clamp(-6, 6);
            assert_eq!(r16_w5_job_f(&b, i), if f == 0 { None } else { Some(f as i8) });
            assert_ne!(rawc, 0, "pbase={pbase}");
            assert_eq!(p.final_p, b.stash14.1);
        }

        // Zero raw and zero difference do not queue or change means.
        let mut z = Model::new();
        let pz = z.predict(2048, 7, 1, 1, 0, 0, 0);
        assert_eq!(z.mean16.iter().map(|&x| x.abs()).sum::<i32>(), 0);
        assert_eq!(z.n16, 0);
        assert_eq!(r16_w5_job_f(&z, 20 * 9 + 8), None);
        assert_eq!(pz.final_p, z.stash14.1);

        // Negative difference from a settled mean uses truncation toward zero.
        let i = 20 * 9 + 8;
        let qi = (pz.final_p >> 10) as usize;
        let mut n = Model::new();
        n.mean16[4 * i + qi] = 128 * 192;
        let pn = n.predict(2048, 7, 1, 1, 0, 0, 0);
        assert_eq!(n.mean16[4 * i + qi], 128 * 192 - 192);
        assert_eq!(r16_w5_job_f(&n, i), Some(-2));
        assert_eq!(pn.final_p, n.stash14.1);

        // Constant input settles: repeated predictions converge to mean=128*raw and stop queuing.
        let sel = Model::new().predict(2048, 7, 1, 1, 0, 0, 0).sel;
        let mut c = Model::new();
        c.weights[sel * N_INPUTS] = 4 << 16;
        let pc = c.predict(3000, 7, 1, 1, 0, 0, 0);
        let raw = ((c.raw_dot(pc.sel, 1, 1, stretch(3000), &pc.inputs) >> 16) as i32)
            .clamp(-2048, 2048)
            - stretch(hedge_prob(pc.share, pc.pr, pc.base_p));
        let rawc = raw.clamp(-1024, 1024);
        assert!(rawc > 0);
        let qi = (pc.final_p >> 10) as usize;
        let idx = 20 * 9 + 8;
        let mut settled = false;
        for step in 0..5000 {
            let p = c.predict(3000, 7, 1, 1, 0, 0, 0);
            assert_eq!(p.final_p, c.stash14.1);
            if c.mean16[4 * idx + qi] == 128 * rawc
                && r16_w5_job_f(&c, idx).is_none()
            {
                settled = true;
                let a = c.mean16[4 * idx + qi];
                let _ = c.predict(3000, 7, 1, 1, 0, 0, 0);
                assert_eq!(c.mean16[4 * idx + qi], a);
                assert_eq!(r16_w5_job_f(&c, idx), None);
                assert!(step > 100);
                break;
            }
        }
        assert!(settled, "R21 constant mean did not settle");

        // Stale queue entries are cleared by predict and are not applied by update.
        let mut s = Model::new();
        let stale = 20 * 9 + 8;
        s.fit16[stale] = (1234, 1 << 20);
        s.list16[0] = (stale as u8, 3);
        s.n16 = 1;
        let ps = s.predict(2048, 7, 1, 1, 0, 0, 0);
        assert_eq!(s.n16, 0);
        s.update(1, &ps);
        assert_eq!(s.fit16[stale], (1234, 1 << 20));
        assert_eq!(s.n16, 0);
    }

    #[test]
    fn r16_w5_r21_warmup_gate_and_h_boundaries() {
        let idx = 20 * 9 + 8;
        let sel = Model::new().predict(2048, 7, 1, 1, 0, 0, 0).sel;
        let run = |bit_pos: u64, h: i64, s: i64| {
            let mut base = Model::new();
            base.weights[sel * N_INPUTS] = 4 << 16;
            let pre = base.predict(3000, 7, 1, 1, 0, 0, 0);
            assert_eq!(pre.final_p, base.stash14.1);
            let raw = ((base.raw_dot(pre.sel, 1, 1, stretch(3000), &pre.inputs) >> 16) as i32)
                .clamp(-2048, 2048)
                - stretch(hedge_prob(pre.share, pre.pr, pre.base_p));
            let rawc = raw.clamp(-1024, 1024);
            let f = (rawc / 96).clamp(-6, 6);
            assert_ne!(f, 0);
            let mut m = Model::new();
            m.weights[sel * N_INPUTS] = 4 << 16;
            m.bit_pos = bit_pos;
            m.fit16[idx] = (s, h);
            let p = m.predict(3000, 7, 1, 1, 0, 0, 0);
            assert_eq!(r16_w5_job_f(&m, idx), Some(f as i8));
            if bit_pos >= 32768 && h >= 1 << 19 {
                let sum = i64::from(f)
                    * (4096 * s / (h + (1 << 23))).clamp(-384, 384);
                let sum = sum.clamp(-1536, 1536);
                let p16 = i64::from(pre.final_p);
                let want = (pre.final_p
                    + rounddiv(p16 * (4096 - p16) * sum, 1 << 24) as i32)
                    .clamp(1, 4095);
                assert_eq!(p.final_p, want, "bit_pos={bit_pos} h={h}");
                assert_ne!(p.final_p, pre.final_p);
            } else {
                assert_eq!(p.final_p, pre.final_p, "bit_pos={bit_pos} h={h}");
            }
            p.final_p
        };
        let cold = run(32768, (1 << 19) - 1, 65536);
        assert!(cold > 0);
        run(32767, 1 << 20, 65536);
        run(32768, 1 << 19, 65536);
        // H=524287 does not fire; H=524288 does.
        let mut base = Model::new();
        base.weights[sel * N_INPUTS] = 4 << 16;
        let pre = base.predict(3000, 7, 1, 1, 0, 0, 0);
        let mut lo = Model::new();
        lo.weights[sel * N_INPUTS] = 4 << 16;
        lo.bit_pos = 32768;
        lo.fit16[idx] = (65536, (1 << 19) - 1);
        assert_eq!(lo.predict(3000, 7, 1, 1, 0, 0, 0).final_p, pre.final_p);
        let mut hi = Model::new();
        hi.weights[sel * N_INPUTS] = 4 << 16;
        hi.bit_pos = 32768;
        hi.fit16[idx] = (65536, 1 << 19);
        assert_ne!(hi.predict(3000, 7, 1, 1, 0, 0, 0).final_p, pre.final_p);

        // U trains immediately during warm-up and clears the queue.
        let mut w = Model::new();
        w.weights[sel * N_INPUTS] = 4 << 16;
        let pw = w.predict(3000, 7, 1, 1, 0, 0, 0);
        let f = r16_w5_job_f(&w, idx).unwrap();
        assert!(w.n16 >= 1);
        let p = i64::from(pw.final_p);
        let e = 4096 - p;
        let hh = (p * (4096 - p) + 2048) >> 12;
        w.update(1, &pw);
        assert_eq!(w.n16, 0);
        assert_eq!(w.fit16[idx], (i64::from(f) * e, i64::from(f) * i64::from(f) * hh));
        let after = w.fit16[idx];
        w.update(1, &pw);
        assert_eq!(w.fit16[idx], after);
    }

    #[test]
    fn r16_w5_r22_gain_gate_and_index() {
        for &(pbase, gain_v) in &[(3000i32, 8192i32), (1000, 8192), (3000, -8192)] {
            let pb = p_bucket(pbase);
            let x0 = stretch(pbase);
            let mut m = Model::new();
            m.gain[pb as usize] = gain_v;
            let p = m.predict(pbase, 7, 4, 4, 0, 0, 0);
            let raw = (i64::from(gain_v) * i64::from(x0) >> 13) as i32;
            let rawc = raw.clamp(-1024, 1024);
            let i = 21 * 9 + 3;
            let q = (p.final_p >> 10) as usize;
            assert_eq!(p.final_p, m.stash14.1);
            assert_eq!(m.mean16[4 * i + q], rawc, "pbase={pbase} gain={gain_v}");
            let f = (rawc / 96).clamp(-6, 6);
            assert_eq!(r16_w5_job_f(&m, i), if f == 0 { None } else { Some(f as i8) });
            assert_ne!(rawc, 0);
        }

        // pbase 2048 gives x0=0, so the gain contribution is exactly zero.
        let mut z = Model::new();
        z.gain.fill(12345);
        let pz = z.predict(2048, 7, 4, 4, 0, 0, 0);
        assert_eq!(r16_w5_job_f(&z, 21 * 9 + 3), None);
        assert_eq!(z.mean16[4 * (21 * 9 + 3) + (pz.final_p >> 10) as usize], 0);

        // Gate is kind==4 only: a kind-1 prediction never touches ID 22.
        let mut b = Model::new();
        b.gain.fill(12345);
        b.predict(3000, 7, 1, 1, 0, 0, 0);
        assert_eq!(r16_w5_job_f(&b, 21 * 9 + 3), None);
        assert!(b.mean16[4 * (21 * 9)..4 * (22 * 9)].iter().all(|&x| x == 0));

        // Raw clipping through a large gain term.
        let pbase = 4095i32;
        let pb = p_bucket(pbase);
        let x0 = stretch(pbase);
        let mut big = Model::new();
        big.gain[pb as usize] = i32::MAX / 2;
        let pbig = big.predict(pbase, 7, 4, 4, 0, 0, 0);
        let raw = ((i64::from(big.gain[pb as usize]) * i64::from(x0)) >> 13) as i32;
        assert!(raw > 1024);
        let i = 21 * 9 + 3;
        let q = (pbig.final_p >> 10) as usize;
        assert_eq!(big.mean16[4 * i + q], 1024);
    }

    #[test]
    fn r16_w5_r24_shared_formula_ki_classes_and_quartiles() {
        // Positive/negative/zero shared contributions use shared[kind][0]*x0 >> 14.
        for &(pbase, shared_v) in &[(3000i32, 8192i32), (1000, 8192), (3000, -8192)] {
            let x0 = stretch(pbase);
            let mut m = Model::new();
            m.shared[1][0] = shared_v;
            let p = m.predict(pbase, 7, 1, 1, 0, 0, 0);
            let raw = (i64::from(shared_v) * i64::from(x0) >> 14) as i32;
            let rawc = raw.clamp(-1024, 1024);
            assert_eq!(p.final_p, m.stash14.1);
            let idx = 23 * 9 + 8;
            let q = (p.final_p >> 10) as usize;
            assert_eq!(m.mean16[4 * idx + q], rawc, "pbase={pbase} shared={shared_v}");
            let f = (rawc / 96).clamp(-6, 6);
            assert_eq!(r16_w5_job_f(&m, idx), if f == 0 { None } else { Some(f as i8) });
            assert_ne!(rawc, 0);
        }
        // Uniform literal pbase=2048 has x0=0, hence zero contribution.
        let mut z = Model::new();
        z.shared.fill([12345; N_INPUTS]);
        let pz = z.predict(2048, 7, 1, 1, 0, 0, 0);
        assert_eq!(r16_w5_job_f(&z, 23 * 9 + 8), None);
        assert_eq!(z.mean16[4 * (23 * 9 + 8) + (pz.final_p >> 10) as usize], 0);

        // All nine classes map ID 24 to 9*(24-1)+class and use shared[kind][0].
        let setups: [(u32, u32, u32, bool, bool, u32, i32); 9] = [
            (4, 4, 0x10004, true, false, 5, 3000), // 0 root
            (4, 4, 0x002, true, false, 5, 3000),   // 1 inner
            (4, 4, 0x002, true, true, 5, 3000),    // 2 other active
            (4, 4, 0, false, false, 5, 3000),      // 3 other CDF
            (2, 1, 0, false, false, 5, 3000),      // 4 sign
            (2, 1, 0, false, false, 5, 3000),      // 5 one-bit literal
            (2, 2, 0, false, false, 5, 3000),      // 6 wide literal
            (0, 2, 0, false, false, 5, 3000),      // 7 bool
            (1, 1, 0, false, false, 5, 3000),      // 8 other
        ];
        for (class, &(kind, nsym, node, scan_active, scan_ext, prev_kind, pbase)) in
            setups.iter().enumerate()
        {
            let mut m = Model::new();
            m.prev_kind = prev_kind;
            if class <= 2 {
                m.scan_active = scan_active;
                m.scan_ext = scan_ext;
                m.scan_end = 0;
                m.scan_i = 0;
            }
            if class == 4 {
                m.scan_len = 1;
                m.scan_cursor = 0;
                m.scan_list[0] = 1;
            }
            // Give each kind's shared row a distinct coefficient; only its own row may fire.
            for k in 0..5 {
                m.shared[k][0] = 8192 * (k as i32 + 1);
            }
            let p = m.predict(pbase, 7, kind, nsym, node, 0, 0);
            let x0 = stretch(pbase);
            let raw = (i64::from(m.shared[kind as usize][0]) * i64::from(x0) >> 14) as i32;
            let rawc = raw.clamp(-1024, 1024);
            assert_ne!(rawc, 0, "class={class}");
            let idx = 23 * 9 + class;
            let q = (p.final_p >> 10) as usize;
            assert_eq!(m.mean16[4 * idx + q], rawc, "class={class}");
            // No other class slot for ID 24 was touched.
            for other in 0..9 {
                if other != class {
                    let start = 4 * (23 * 9 + other);
                    assert!(m.mean16[start..start + 4].iter().all(|&x| x == 0));
                }
            }
        }

        // Quartiles of `out` address separate mean slots for the same ID/class.
        let idx = 23 * 9 + 8;
        for &(pbase, want_q) in &[(128i32, 0usize), (1500, 1), (2600, 2), (3900, 3)] {
            let mut probe = Model::new();
            let pp = probe.predict(pbase, 7, 1, 1, 0, 0, 0);
            let q = (pp.final_p >> 10) as usize;
            assert_eq!(q, want_q, "pbase={pbase}");
            let mut m = Model::new();
            let seeded = [1024i32, -1024, 2048, -2048];
            for quart in 0..4 {
                m.mean16[4 * idx + quart] = seeded[quart];
            }
            let p = m.predict(pbase, 7, 1, 1, 0, 0, 0);
            assert_eq!((p.final_p >> 10) as usize, q);
            let a = seeded[q];
            let want = a - a / 128; // shared is zero, raw is zero
            assert_eq!(m.mean16[4 * idx + q], want, "pbase={pbase} q={q}");
            for quart in 0..4 {
                if quart != q {
                    assert_eq!(m.mean16[4 * idx + quart], seeded[quart]);
                }
            }
        }

        // Raw clipping via a large shared coefficient.
        let mut big = Model::new();
        big.shared[1][0] = i32::MAX / 2;
        let pbig = big.predict(4095, 7, 1, 1, 0, 0, 0);
        let x0 = stretch(4095);
        let raw = (i64::from(big.shared[1][0]) * i64::from(x0) >> 14) as i32;
        assert!(raw > 1024);
        let idx = 23 * 9 + 8;
        let q = (pbig.final_p >> 10) as usize;
        assert_eq!(big.mean16[4 * idx + q], 1024);
    }

    #[test]
    fn r16_w5_r25_dissent_formula_classes_and_input3() {
        // Fresh kind-1 model: inputs[3]=0 while stretch(pr) is signed.
        for &(pbase, want_pos) in &[(1000i32, true), (3000, false)] {
            let mut m = Model::new();
            let p = m.predict(pbase, 7, 1, 1, 0, 0, 0);
            assert_eq!(p.inputs[3], 0);
            let raw = (p.inputs[3] - stretch(p.pr)).clamp(-1024, 1024);
            assert_eq!(raw > 0, want_pos, "pbase={pbase}");
            assert_ne!(raw, 0);
            let idx = 24 * 9 + 8;
            let q = (p.final_p >> 10) as usize;
            assert_eq!(p.final_p, m.stash14.1);
            assert_eq!(m.mean16[4 * idx + q], raw, "pbase={pbase}");
            let f = (raw / 96).clamp(-6, 6);
            assert_eq!(r16_w5_job_f(&m, idx), if f == 0 { None } else { Some(f as i8) });
        }

        // Nonzero inputs[3] enters the dissent formula directly.
        let mut w = Model::new();
        let p0 = w.predict(1000, 7, 1, 1, 0, 0, 0);
        let cidx = p0.idxs[2];
        for _ in 0..32 {
            w.counts[2].update_premasked(cidx, 1);
        }
        let p = w.predict(1000, 7, 1, 1, 0, 0, 0);
        assert_ne!(p.inputs[3], 0);
        let raw = (p.inputs[3] - stretch(p.pr)).clamp(-1024, 1024);
        let idx = 24 * 9 + 8;
        let q = (p.final_p >> 10) as usize;
        assert_eq!(w.mean16[4 * idx + q], raw);
        let f = (raw / 96).clamp(-6, 6);
        assert_eq!(r16_w5_job_f(&w, idx), if f == 0 { None } else { Some(f as i8) });

        // Other classes use their own ID 25 class slot (kind 4 / class 3).
        let mut k4 = Model::new();
        let p4 = k4.predict(2800, 7, 4, 4, 0, 0, 0);
        let raw4 = (p4.inputs[3] - stretch(p4.pr)).clamp(-1024, 1024);
        assert_ne!(raw4, 0);
        let idx4 = 24 * 9 + 3;
        let q4 = (p4.final_p >> 10) as usize;
        assert_eq!(k4.mean16[4 * idx4 + q4], raw4);
        // ID 25 / class 8 (max fit index 224) was not touched by this kind-4 call.
        assert!(k4.fit16[24 * 9 + 8] == (0, 0));

        // Zero rational difference: fresh central kind-4 has pr=2048 and inputs[3]=0.
        let mut z = Model::new();
        let pz = z.predict(2048, 7, 4, 4, 0, 0, 0);
        if pz.inputs[3] == 0 && stretch(pz.pr) == 0 {
            assert_eq!(r16_w5_job_f(&z, 24 * 9 + 3), None);
        }
    }

    #[test]
    fn r16_w5_u16_halving_clipping_and_codec_roundtrip() {
        let pred = Model::new().predict(2048, 7, 1, 1, 0, 0, 0);
        let p = i64::from(pred.final_p);
        let h15 = (p * (4096 - p) + 2048) >> 12;
        assert_eq!(pred.final_p, 2048);
        assert_eq!(h15, 1024);
        let idx = 24 * 9 + 8;
        let f = 2i64;

        // One below the 2^29 halving boundary keeps both moments untouched.
        let mut below = Model::new();
        let hb = (1i64 << 29) - f * f * h15 - 1;
        below.fit16[idx] = (-3, hb);
        below.list16[0] = (idx as u8, f as i8);
        below.n16 = 1;
        below.update(1, &pred);
        assert_eq!(below.fit16[idx], (-3 + f * (4096 - p), hb + f * f * h15));
        assert_eq!(below.n16, 0);

        // At 2^29 halve both s and h; negative odd s truncates toward zero.
        let mut pos = Model::new();
        pos.fit16[idx] = (-3, (1i64 << 29) - f * f * h15);
        pos.list16[0] = (idx as u8, f as i8);
        pos.n16 = 1;
        pos.update(1, &pred);
        assert_eq!(pos.fit16[idx], ((-3 + f * (4096 - p)) / 2, 1i64 << 28));

        let mut neg = Model::new();
        neg.fit16[idx] = (-3, (1i64 << 29) - f * f * h15);
        neg.list16[0] = (idx as u8, f as i8);
        neg.n16 = 1;
        neg.update(0, &pred);
        assert_eq!(neg.fit16[idx], ((-3 - f * p) / 2, 1i64 << 28));
        assert_eq!(neg.fit16[idx].0, -2049);

        // P clamps pooled correction at +/-1536 and fit coefficient at +/-384.
        for &(s_seed, sign) in &[(1_000_000i64, 1i64), (-1_000_000, -1)] {
            let mut base = Model::new();
            base.shared[1][0] = i32::MAX / 2;
            let pre = base.predict(3000, 7, 1, 1, 0, 0, 0);
            assert_eq!(pre.final_p, base.stash14.1);
            let mut m = Model::new();
            m.shared[1][0] = i32::MAX / 2;
            m.bit_pos = 32768;
            let idx24 = 23 * 9 + 8;
            m.fit16[idx24] = (s_seed, 1 << 19);
            let pm = m.predict(3000, 7, 1, 1, 0, 0, 0);
            assert_eq!(r16_w5_job_f(&m, idx24), Some(6));
            let raw24 = ((i64::from(m.shared[1][0]) * i64::from(stretch(3000))) >> 14) as i32;
            assert!(raw24 > 1024);
            let coeff = (4096 * s_seed / ((1 << 19) + (1 << 23))).clamp(-384, 384);
            assert_eq!(coeff, sign * 384);
            let sum = (sign * 6 * 384).clamp(-1536, 1536);
            assert_eq!(sum, sign * 1536);
            let p16 = i64::from(pre.final_p);
            let want = (pre.final_p
                + rounddiv(p16 * (4096 - p16) * sum, 1 << 24) as i32)
                .clamp(1, 4095);
            assert_eq!(pm.final_p, want, "s_seed={s_seed}");
            assert_ne!(pm.final_p, pre.final_p, "s_seed={s_seed}");
        }

        // Codec roundtrip with warm fit/mean state and active P/U corrections.
        let configure = |m: &mut Model| {
            m.bit_pos = 32768;
            m.prev_kind = 2;
            for k in 0..5 {
                m.shared[k][0] = 16384;
            }
            m.bias.fill(1536);
            m.fit16.fill((65536, 1 << 19));
            for (i, x) in m.mean16.iter_mut().enumerate() {
                *x = (i as i32 % 7 - 3) * 64;
            }
        };
        let entries = [
            (0u32, 2048i32, 7u32, 1u32, 1u32, 0u32, 0u32, 0u32),
            (1, 1000, 7, 2, 1, 0, 0, 0),
            (0, 3000, 7, 2, 2, 0, 0, 0),
            (1, 2800, 7, 0, 2, 0, 0, 0),
            (0, 1500, 7, 4, 4, 0, 0, 0),
            (1, 3600, 7, 4, 4, 0, 0, 0),
            (0, 700, 7, 1, 1, 0, 0, 0),
            (1, 3300, 7, 3, 4, 2, 0, 0),
        ];
        let (trace, em, dm) = r13_run_codec(configure, &entries);
        assert_eq!(trace.len(), entries.len());
        assert_eq!(em.mean16, dm.mean16);
        assert_eq!(em.fit16, dm.fit16);
        assert_eq!(em.list16, dm.list16);
        assert_eq!(em.n16, 0);
        assert_eq!(dm.n16, 0);
        assert!(em.mean16.iter().any(|&x| x != 0));
        assert!(em.fit16.iter().any(|&(s, h)| (s, h) != (65536, 1 << 19)));
        for &(s, h) in &em.fit16 {
            assert!(h >= 0);
            if h != 0 {
                assert!(s.abs() <= 4095 * (h + 1));
            }
        }
    }

    #[test]
    fn round17_fit17_scaffold_and_routing_smoke() {
        let fresh = Model::new();
        assert_eq!(fresh.fit17, [[0i64; 5]; 26]);
        assert_eq!(fresh.job17, (0usize, 0i64, 0i64, 0i32));

        let mut sign = Model::new();
        sign.scan_len = 1;
        sign.scan_cursor = 0;
        sign.scan_list[0] = 0;
        sign.prev_kind = 2;
        let ps = sign.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(sign.job17.0, 16);
        assert_eq!(ps.final_p, sign.job17.3);

        let mut b = Model::new();
        b.bool_run = 1;
        let pb = b.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(b.job17.0, 22);
        assert_eq!(pb.final_p, b.job17.3);

        let mut l = Model::new();
        l.one_run = 1;
        l.prev_kind = 2;
        let pl = l.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(l.job17.0, 23);
        assert_eq!(pl.final_p, l.job17.3);

        let mut u = Model::new();
        u.uq14[4] = 3;
        let pu = u.predict(2048, 7, 3, 4, 2, 0, 0);
        assert_eq!(u.job17.0, 25);
        assert_eq!(pu.final_p, u.job17.3);

        let active = Model::new();
        let _ = active;
        let mut c = Model::new();
        let pc = c.predict(2048, 7, 4, 3, 2, 0, 0);
        assert_eq!(c.job17.0, 11);
        assert_eq!(pc.final_p, c.job17.3);

        let mut inner = Model::new();
        inner.scan_active = true;
        inner.scan_ext = false;
        inner.scan_end = 20;
        let pi = inner.predict(2048, 7, 4, 4, 2, 0, 0);
        assert_eq!(inner.job17.0, 6);
        assert_eq!(pi.final_p, inner.job17.3);

        let mut warm = Model::new();
        warm.bit_pos = 32768;
        warm.bool_run = 1;
        warm.fit17[22] = [1 << 25, 0, 1 << 25, 0, 1 << 27];
        let pw = warm.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(warm.job17.0, 22);
        assert_ne!(pw.final_p, warm.job17.3);
        warm.update(1, &pw);
        assert_ne!(warm.fit17[22], [0; 5]);
    }

    fn r19_root_model(r: u32, cells: &[(usize, usize, u8)]) -> Model {
        let mut m = Model::new();
        m.scan_active = true;
        m.scan_ext = false;
        m.scan_end = r;
        m.scan_i = 0;
        for &(x, y, v) in cells {
            m.plane[32 * x + y] = v;
        }
        m
    }

    fn r19_root_predict(m: &mut Model, pbase: i32) -> Prediction {
        m.predict(pbase, 7, 4, 4, 0x0001_0004, 0, 0)
    }

    fn r19_ref_features(p: &Prediction, a: usize, b: usize, c: usize) -> [i32; 8] {
        let out = p.final_p;
        let h = hedge_prob(p.share, p.pr, p.base_p);
        [
            8,
            (out - 2048) / 128,
            ((p.base_p - out) / 32).clamp(-16, 16),
            ((p.pr - out) / 32).clamp(-16, 16),
            ((h - out) / 16).clamp(-16, 16),
            p.inputs[a] / 48,
            p.inputs[b] / 48,
            p.inputs[c] / 48,
        ]
    }

    fn r19_assert_models_equal(a: &Model, b: &Model) {
        assert_eq!(a.task19, b.task19);
        assert_eq!(a.w19, b.w19);
        assert_eq!(a.visits19, b.visits19);
        assert_eq!(a.weights, b.weights);
        assert_eq!(a.shared, b.shared);
        assert_eq!(a.bias, b.bias);
        assert_eq!(a.visits, b.visits);
        assert_eq!(a.bit_pos, b.bit_pos);
        assert_eq!(a.hist, b.hist);
        assert_eq!(a.kind_hist, b.kind_hist);
        assert_eq!(a.prev_kind, b.prev_kind);
        assert_eq!(a.scan_active, b.scan_active);
        assert_eq!(a.scan_ext, b.scan_ext);
        assert_eq!(a.scan_list, b.scan_list);
        assert_eq!(a.scan_len, b.scan_len);
        assert_eq!(a.scan_cursor, b.scan_cursor);
        assert_eq!(a.signs12, b.signs12);
        assert_eq!(a.plane, b.plane);
        assert_eq!(a.at, b.at);
        assert_eq!(a.slope, b.slope);
        assert_eq!(a.fit17, b.fit17);
    }

    #[test]
    fn round19_scaffold_reset_and_r01_guard() {
        let fresh = Model::new();
        assert_eq!(fresh.w19, [[0i64; 8]; 26]);
        assert_eq!(fresh.visits19, [0u32; 26]);
        assert_eq!(fresh.task19, (0usize, [0i32; 8]));
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);

        // Unmatched/bypass routes reset stale state and never learn.
        let mut off = Model::new();
        off.task19 = (3, [9; 8]);
        let po = off.predict(2048, 7, 4, 1, 0, 0, 0);
        assert_eq!(off.task19, (0, [0; 8]));
        off.update(1, &po);
        assert_eq!(off.w19, [[0; 8]; 26]);
        assert_eq!(off.visits19, [0; 26]);

        let mut boolm = Model::new();
        boolm.task19 = (2, [7; 8]);
        let pb = boolm.predict(2048, 7, 1, 1, 0, 0, 0);
        assert_eq!(boolm.task19, (0, [0; 8]));
        boolm.update(1, &pb);
        assert_eq!(boolm.visits19, [0; 26]);

        // R01: root && !(x*y!=0), triple (35,37,5).
        for &(r, want) in &[(2u32, 1usize), (3, 1), (5, 2)] {
            let mut m = r19_root_model(r, &[]);
            let p = r19_root_predict(&mut m, 2048);
            assert_eq!(m.task19.0, want, "r={r}");
            if want == 1 {
                assert_eq!(m.task19.1, r19_ref_features(&p, 35, 37, 5));
            } else {
                assert_ne!(m.task19.0, 1);
                assert_eq!(m.task19.1, r19_ref_features(&p, 36, 38, 19));
            }
        }

        // Non-root boundaries now dispatch to their integrated routes.
        let mut ext = r19_root_model(2, &[]);
        ext.scan_ext = true;
        let pe = r19_root_predict(&mut ext, 2048);
        assert_eq!(ext.task19.0, 10);
        ext.update(1, &pe);
        assert_eq!(ext.visits19[10], 1);

        let mut inner = r19_root_model(2, &[]);
        let pi = inner.predict(2048, 7, 4, 4, 2, 0, 0);
        assert_eq!(inner.task19.0, 6);
        inner.update(1, &pi);
        assert_eq!(inner.visits19[6], 1);

        let mut inactive = r19_root_model(2, &[]);
        inactive.scan_active = false;
        let pa = r19_root_predict(&mut inactive, 2048);
        assert_eq!(inactive.task19.0, 13);
        inactive.update(1, &pa);
        assert_eq!(inactive.visits19[13], 1);
    }

    #[test]
    fn round19_warm_gate_features_and_signed_rounding() {
        let mut base = r19_root_model(2, &[]);
        base.bit_pos = 32767;
        let p0 = r19_root_predict(&mut base, 2048);
        let f0 = r19_ref_features(&p0, 35, 37, 5);
        assert_eq!(base.task19, (1, f0));

        // 32767 is before warmup: nonzero weights do not alter output.
        let mut edge = r19_root_model(2, &[]);
        edge.bit_pos = 32767;
        edge.w19[1][0] = 98_304;
        let pe = r19_root_predict(&mut edge, 2048);
        assert_eq!(pe.final_p, p0.final_p);
        assert_eq!(edge.task19, (1, f0));

        // 32768 applies the exact P19 update; 1<<24 * 8 / 2^19 = 256.
        let mut warm = r19_root_model(2, &[]);
        warm.bit_pos = 32768;
        warm.w19[1][0] = 1 << 24;
        let pw = r19_root_predict(&mut warm, 2048);
        assert_eq!(warm.task19, (1, f0));
        let out = i64::from(p0.final_p);
        let d = rounddiv((1 << 24) * 8, 1 << 19).clamp(-2048, 2048);
        assert_eq!(d, 256);
        let want = (out + rounddiv(out * (4096 - out) * d, 1 << 24)).clamp(1, 4095) as i32;
        assert_eq!(pw.final_p, want);
        assert_ne!(pw.final_p, p0.final_p);

        // Signed ties round away from zero in both directions.
        for &(w0, want_d) in &[(-98_304i64, -2i64), (-32_768, -1), (32_768, 1)] {
            let mut m = r19_root_model(2, &[]);
            m.bit_pos = 32768;
            m.w19[1][0] = w0;
            let p = r19_root_predict(&mut m, 2048);
            let d = rounddiv(w0 * 8, 1 << 19).clamp(-2048, 2048);
            assert_eq!(d, want_d, "w0={w0}");
            let want = (out + rounddiv(out * (4096 - out) * d, 1 << 24))
                .clamp(1, 4095) as i32;
            assert_eq!(p.final_p, want, "w0={w0}");
        }

        // Feature arithmetic matches Rust signed truncation and clamps.
        for &pbase in &[1i32, 700, 1500, 2048, 3000, 4095] {
            let mut m = r19_root_model(2, &[]);
            let p = r19_root_predict(&mut m, pbase);
            assert_eq!(m.task19.0, 1);
            assert_eq!(m.task19.1, r19_ref_features(&p, 35, 37, 5));
            assert!(m.task19.1[2].abs() <= 16);
            assert!(m.task19.1[3].abs() <= 16);
            assert!(m.task19.1[4].abs() <= 16);
        }
        // Negative coarse inputs exercise truncation toward zero.
        let mut neg = r19_root_model(2, &[]);
        let probe = r19_root_predict(&mut neg, 1500);
        for _ in 0..40 {
            neg.counts[4].update_premasked(probe.idxs[4], 0);
            neg.newcts[0].update_premasked(probe.scan_idxs[0] as usize, 0);
            neg.newcts[2].update_premasked(probe.scan_idxs[2] as usize, 0);
        }
        let pn = r19_root_predict(&mut neg, 1500);
        let f = r19_ref_features(&pn, 35, 37, 5);
        assert_eq!(neg.task19, (1, f));
        assert!(pn.inputs[35] < 0 || pn.inputs[37] < 0 || pn.inputs[5] < 0);
        for &v in &[pn.inputs[35], pn.inputs[37], pn.inputs[5]] {
            assert_eq!(v / 48, if v < 0 { -((-v) / 48) } else { v / 48 });
        }
    }

    #[test]
    fn round19_visit_saturation_weight_clamps_and_bounds() {
        // First update uses the exact step and increments visits from zero.
        let mut m = r19_root_model(2, &[]);
        let p = r19_root_predict(&mut m, 3000);
        let f = m.task19.1;
        let e15 = 4096i64 - i64::from(p.final_p);
        let step = rounddiv(e15 * 32768, 8192 + 1);
        m.update(1, &p);
        assert_eq!(m.visits19[1], 1);
        for i in 0..8 {
            assert_eq!(
                m.w19[1][i],
                (step * i64::from(f[i])).clamp(-(1 << 27), 1 << 27)
            );
        }
        assert_eq!(m.visits19[0], 0);
        assert_eq!(m.w19[0], [0; 8]);

        // Visit saturation at 262144.
        let mut sat = r19_root_model(2, &[]);
        sat.visits19[1] = 262_143;
        let ps = r19_root_predict(&mut sat, 3000);
        let fs = sat.task19.1;
        let es = 4096i64 - i64::from(ps.final_p);
        let steps = rounddiv(es * 32768, 8192 + 262_144);
        sat.update(1, &ps);
        assert_eq!(sat.visits19[1], 262_144);
        for i in 0..8 {
            assert_eq!(
                sat.w19[1][i],
                (steps * i64::from(fs[i])).clamp(-(1 << 27), 1 << 27)
            );
        }
        let again = r19_root_predict(&mut sat, 3000);
        let f2 = sat.task19.1;
        let e2 = 4096i64 - i64::from(again.final_p);
        let step2 = rounddiv(e2 * 32768, 8192 + 262_144);
        let before = sat.w19[1];
        sat.update(1, &again);
        assert_eq!(sat.visits19[1], 262_144);
        for i in 0..8 {
            assert_eq!(
                sat.w19[1][i],
                (before[i] + step2 * i64::from(f2[i])).clamp(-(1 << 27), 1 << 27)
            );
        }

        // Positive and negative weight clamps.
        let mut hi = r19_root_model(2, &[]);
        hi.w19[1][0] = (1 << 27) - 1000;
        let ph = r19_root_predict(&mut hi, 2048);
        hi.update(1, &ph);
        assert_eq!(hi.w19[1][0], 1 << 27);
        assert!(hi.w19[1].iter().all(|&w| (-(1 << 27)..=(1 << 27)).contains(&w)));

        let mut lo = r19_root_model(2, &[]);
        lo.w19[1][0] = -(1 << 27) + 1000;
        let pl = r19_root_predict(&mut lo, 2048);
        lo.update(0, &pl);
        assert_eq!(lo.w19[1][0], -(1 << 27));
        assert!(lo.w19[1].iter().all(|&w| (-(1 << 27)..=(1 << 27)).contains(&w)));

        // Output bounds: sweep stays in 1..4095 and saturated contexts clamp.
        let mut up = r19_root_model(2, &[]);
        up.bit_pos = 32768;
        up.bias.fill(500_000);
        up.w19[1][0] = 1 << 27;
        let pu = r19_root_predict(&mut up, 4095);
        assert_eq!(pu.final_p, 4095);
        let mut dn = r19_root_model(2, &[]);
        dn.bit_pos = 32768;
        dn.bias.fill(-500_000);
        dn.w19[1][0] = -(1 << 27);
        let pd = r19_root_predict(&mut dn, 1);
        assert_eq!(pd.final_p, 1);
        for pbase in [1i32, 100, 1024, 2048, 3072, 4000, 4095] {
            for &w0 in &[-(1 << 27), -(1 << 20), 0, 1 << 20, 1 << 27] {
                let mut m = r19_root_model(2, &[]);
                m.bit_pos = 32768;
                m.w19[1][0] = w0;
                let p = r19_root_predict(&mut m, pbase);
                assert!((1..=4095).contains(&p.final_p));
            }
        }
    }

    #[test]
    fn round19_r02_guard_and_exclusions() {
        // R02: root && A && m==0, triple (36,38,19). r=5 gives (x,y)=(1,1).
        let mut m = r19_root_model(5, &[]);
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.task19.0, 2);
        assert_eq!(m.task19.1, r19_ref_features(&p, 36, 38, 19));

        // R01 has priority when !A (x==0).
        let mut ax = r19_root_model(2, &[]);
        let pax = r19_root_predict(&mut ax, 2048);
        assert_eq!(ax.task19.0, 1);
        assert_eq!(ax.task19.1, r19_ref_features(&pax, 35, 37, 5));

        // Nonzero five-neighbor mass excludes R02.
        let mut mass_diag = r19_root_model(5, &[(2, 2, 1)]);
        let pd = r19_root_predict(&mut mass_diag, 2048);
        assert_eq!(mass_diag.task19.0, 3);
        assert_eq!(mass_diag.task19.1, r19_ref_features(&pd, 35, 36, 26));
        let mut mass_u = r19_root_model(5, &[(2, 1, 1)]);
        let pu = r19_root_predict(&mut mass_u, 2048);
        assert_eq!(mass_u.task19.0, 4);
        assert_eq!(mass_u.task19.1, r19_ref_features(&pu, 35, 38, 5));
        let mut mass_both = r19_root_model(5, &[(2, 1, 1), (1, 2, 1)]);
        let pb = r19_root_predict(&mut mass_both, 2048);
        assert_eq!(mass_both.task19.0, 5);
        assert_eq!(mass_both.task19.1, r19_ref_features(&pb, 36, 37, 14));

        // Non-root / inactive / extended scans dispatch outside R02.
        let mut ext = r19_root_model(5, &[]);
        ext.scan_ext = true;
        let pe = r19_root_predict(&mut ext, 2048);
        assert_eq!(ext.task19.0, 10);
        let mut inner = r19_root_model(5, &[]);
        let pi = inner.predict(2048, 7, 4, 4, 2, 0, 0);
        assert_eq!(inner.task19.0, 6);
        let mut inact = r19_root_model(5, &[]);
        inact.scan_active = false;
        r19_root_predict(&mut inact, 2048);
        assert_eq!(inact.task19.0, 13);
        ext.update(1, &pe);
        inner.update(1, &pi);
        assert_eq!(ext.visits19[10], 1);
        assert_eq!(inner.visits19[6], 1);
        assert_eq!(ext.visits19[1], 0);
        assert_eq!(inner.visits19[1], 0);
    }

    #[test]
    fn round19_r03_guard_and_exclusions() {
        // R03: root && A && Z && m!=0, triple (35,36,26).
        for cells in [
            vec![(2usize, 2usize, 1u8)],
            vec![(3, 1, 1)],
            vec![(1, 3, 1)],
        ] {
            let mut m = r19_root_model(5, &cells);
            let p = r19_root_predict(&mut m, 2048);
            assert_eq!(m.task19.0, 3, "cells={cells:?}");
            assert_eq!(m.task19.1, r19_ref_features(&p, 35, 36, 26));
        }

        // Empty stencil m==0 keeps R02 priority.
        let mut zero = r19_root_model(5, &[]);
        let pz = r19_root_predict(&mut zero, 2048);
        assert_eq!(zero.task19.0, 2);
        assert_eq!(zero.task19.1, r19_ref_features(&pz, 36, 38, 19));

        // !A keeps R01 priority even with diagonal mass.
        let mut edge = r19_root_model(2, &[(2, 1, 1)]);
        let pe = r19_root_predict(&mut edge, 2048);
        assert_eq!(edge.task19.0, 1);
        assert_eq!(edge.task19.1, r19_ref_features(&pe, 35, 37, 5));

        // Z false (u or v occupied) excludes R03.
        let mut u1 = r19_root_model(5, &[(2, 1, 1)]);
        let pu1 = r19_root_predict(&mut u1, 2048);
        assert_eq!(u1.task19.0, 4);
        assert_eq!(u1.task19.1, r19_ref_features(&pu1, 35, 38, 5));
        let mut v1 = r19_root_model(5, &[(1, 2, 1)]);
        let pv1 = r19_root_predict(&mut v1, 2048);
        assert_eq!(v1.task19.0, 4);
        assert_eq!(v1.task19.1, r19_ref_features(&pv1, 35, 38, 5));
        let mut both = r19_root_model(5, &[(2, 1, 1), (1, 2, 1)]);
        let pb = r19_root_predict(&mut both, 2048);
        assert_eq!(both.task19.0, 5);
        assert_eq!(both.task19.1, r19_ref_features(&pb, 36, 37, 14));

        // Non-root/excluded contexts.
        let mut ext = r19_root_model(5, &[(2, 2, 1)]);
        ext.scan_ext = true;
        let px = r19_root_predict(&mut ext, 2048);
        assert_eq!(ext.task19.0, 10);
        ext.update(1, &px);
        assert_eq!(ext.visits19[10], 1);
        assert_eq!(ext.visits19[3], 0);
    }

    #[test]
    fn round19_r04_guard_and_exclusions() {
        // R04: root && A && !Z && u*v==0, triple (35,38,5).
        for cells in [
            vec![(2usize, 1usize, 1u8)],
            vec![(1, 2, 1)],
            vec![(2, 1, 7), (2, 2, 3)],
        ] {
            let mut m = r19_root_model(5, &cells);
            let p = r19_root_predict(&mut m, 2048);
            assert_eq!(m.task19.0, 4, "cells={cells:?}");
            assert_eq!(m.task19.1, r19_ref_features(&p, 35, 38, 5));
        }

        // Both u and v occupied excludes R04.
        let mut both = r19_root_model(5, &[(2, 1, 1), (1, 2, 1)]);
        let pb = r19_root_predict(&mut both, 2048);
        assert_eq!(both.task19.0, 5);
        assert_eq!(both.task19.1, r19_ref_features(&pb, 36, 37, 14));

        // Z true boundaries keep R02/R03 priority.
        let mut empty = r19_root_model(5, &[]);
        let pe = r19_root_predict(&mut empty, 2048);
        assert_eq!(empty.task19.0, 2);
        assert_eq!(empty.task19.1, r19_ref_features(&pe, 36, 38, 19));
        let mut diag = r19_root_model(5, &[(2, 2, 1)]);
        let pd = r19_root_predict(&mut diag, 2048);
        assert_eq!(diag.task19.0, 3);
        assert_eq!(diag.task19.1, r19_ref_features(&pd, 35, 36, 26));

        // !A keeps R01 priority even with u occupied.
        let mut edge = r19_root_model(2, &[(2, 1, 1), (2, 2, 1)]);
        let pa = r19_root_predict(&mut edge, 2048);
        assert_eq!(edge.task19.0, 1);
        assert_eq!(edge.task19.1, r19_ref_features(&pa, 35, 37, 5));

        // Non-root/excluded contexts dispatch outside R04.
        let mut inner = r19_root_model(5, &[(2, 1, 1)]);
        let pi = inner.predict(2048, 7, 4, 4, 2, 0, 0);
        assert_eq!(inner.task19.0, 6);
        inner.update(1, &pi);
        assert_eq!(inner.visits19[6], 1);
        assert_eq!(inner.visits19[4], 0);
    }

    #[test]
    fn round19_r05_guard_and_exclusions() {
        // R05: root && A && u*v!=0, triple (36,37,14).
        for cells in [
            vec![(2usize, 1usize, 1u8), (1, 2, 1)],
            vec![(2, 1, 9), (1, 2, 4), (2, 2, 7)],
        ] {
            let mut m = r19_root_model(5, &cells);
            let p = r19_root_predict(&mut m, 2048);
            assert_eq!(m.task19.0, 5, "cells={cells:?}");
            assert_eq!(m.task19.1, r19_ref_features(&p, 36, 37, 14));
        }

        // One occupied neighbor stays on R04; none on R02/R03.
        let mut u1 = r19_root_model(5, &[(2, 1, 1)]);
        let pu = r19_root_predict(&mut u1, 2048);
        assert_eq!(u1.task19.0, 4);
        assert_eq!(u1.task19.1, r19_ref_features(&pu, 35, 38, 5));
        let mut v1 = r19_root_model(5, &[(1, 2, 1)]);
        let pv = r19_root_predict(&mut v1, 2048);
        assert_eq!(v1.task19.0, 4);
        assert_eq!(v1.task19.1, r19_ref_features(&pv, 35, 38, 5));
        let mut empty = r19_root_model(5, &[]);
        let pe = r19_root_predict(&mut empty, 2048);
        assert_eq!(empty.task19.0, 2);
        assert_eq!(empty.task19.1, r19_ref_features(&pe, 36, 38, 19));
        let mut diag = r19_root_model(5, &[(2, 2, 1)]);
        let pd = r19_root_predict(&mut diag, 2048);
        assert_eq!(diag.task19.0, 3);
        assert_eq!(diag.task19.1, r19_ref_features(&pd, 35, 36, 26));

        // !A keeps R01 priority even with both neighbors occupied.
        let mut edge = r19_root_model(2, &[(2, 1, 1), (1, 2, 1)]);
        let pa = r19_root_predict(&mut edge, 2048);
        assert_eq!(edge.task19.0, 1);
        assert_eq!(edge.task19.1, r19_ref_features(&pa, 35, 37, 5));

        // Non-root/excluded contexts dispatch outside R05.
        let mut ext = r19_root_model(5, &[(2, 1, 1), (1, 2, 1)]);
        ext.scan_ext = true;
        let px = r19_root_predict(&mut ext, 2048);
        assert_eq!(ext.task19.0, 10);
        ext.update(1, &px);
        assert_eq!(ext.visits19[10], 1);
        assert_eq!(ext.visits19[5], 0);
        let mut inner = r19_root_model(5, &[(2, 1, 1), (1, 2, 1)]);
        let pi = inner.predict(2048, 7, 4, 4, 2, 0, 0);
        assert_eq!(inner.task19.0, 6);
        inner.update(1, &pi);
        assert_eq!(inner.visits19[6], 1);
        assert_eq!(inner.visits19[5], 0);
    }

    fn r19_long_events() -> Vec<TestEvent> {
        let ic3 = make_icdf(3);
        let ic4 = make_icdf(4);
        let mut ev = Vec::new();
        // Small non-extended scan (r=4 -> x=0,y=2) triggers R01.
        ev.push(TestEvent {
            kind: 2, val: 0, param: 1, site: 3, icdf: [0; 16], p12: 2048,
        });
        ev.push(TestEvent {
            kind: 4, val: 0, param: 3, site: 4, icdf: ic3, p12: 2048,
        });
        ev.push(TestEvent {
            kind: 4, val: 1, param: 4, site: 5, icdf: ic4, p12: 2048,
        });
        // Extension event (CDF3 lo=2, then CDF4 lo=3).
        ev.push(TestEvent {
            kind: 2, val: 0x2A, param: 8, site: 3, icdf: [0; 16], p12: 2048,
        });
        ev.push(TestEvent {
            kind: 4, val: 2, param: 3, site: 4, icdf: ic3, p12: 2048,
        });
        ev.push(TestEvent {
            kind: 4, val: 3, param: 4, site: 5, icdf: ic4, p12: 2048,
        });
        // Non-extension scan followed by sign literals.
        ev.push(TestEvent {
            kind: 2, val: 0, param: 1, site: 6, icdf: [0; 16], p12: 2048,
        });
        ev.push(TestEvent {
            kind: 4, val: 0, param: 3, site: 4, icdf: ic3, p12: 2048,
        });
        for &bit in &[1usize, 0, 1, 1, 0] {
            ev.push(TestEvent {
                kind: 2, val: bit, param: 1, site: 7, icdf: [0; 16], p12: 2048,
            });
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        for block in 0..140usize {
            for _ in 0..10 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let val = ((seed >> 16) & 0x00ff_ffff) as usize;
                ev.push(TestEvent {
                    kind: 2, val, param: 24, site: 8, icdf: [0; 16], p12: 2048,
                });
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let w8 = ((seed >> 20) & 55) as usize + 24;
            ev.push(TestEvent {
                kind: 2, val: w8, param: 8, site: 3, icdf: [0; 16], p12: 2048,
            });
            // Alternate extension and non-extension scans.
            let lo3 = if block % 3 == 0 { 2 } else { block % 3 };
            ev.push(TestEvent {
                kind: 4, val: lo3, param: 3, site: 4, icdf: ic3, p12: 2048,
            });
            ev.push(TestEvent {
                kind: 4, val: (block + 1) % 4, param: 4, site: 5, icdf: ic4, p12: 2048,
            });
            for j in 1..4usize {
                ev.push(TestEvent {
                    kind: 4, val: 1 + (j & 1), param: 4, site: 5, icdf: ic4, p12: 2048,
                });
            }
            ev.push(TestEvent {
                kind: 2, val: block & 1, param: 1, site: 7, icdf: [0; 16], p12: 2048,
            });
            ev.push(TestEvent {
                kind: 2, val: (block * 7) & 1, param: 1, site: 9, icdf: [0; 16], p12: 2048,
            });
        }
        ev
    }

    #[test]
    fn round19_codec_trace_and_state_parity_with_long_scan() {
        let ev = r19_long_events();
        let mut es = EncState { enc: BitEncoder::new(), model: Model::new() };
        for e in &ev {
            encode_event(&mut es, e);
        }
        let etrace = es.model.trace.clone();
        let bytes = es.enc.finish();
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: Model::new() };
        for (idx, e) in ev.iter().enumerate() {
            let got = decode_event(&mut ds, e);
            assert_eq!(got, e.val, "event {idx} kind {}", e.kind);
        }
        assert_eq!(etrace, ds.model.trace, "long scan prediction traces differ");
        r19_assert_models_equal(&es.model, &ds.model);
        assert!(es.model.bit_pos >= 32768);
        assert!(es.model.visits19.iter().sum::<u32>() > 0);
        assert!(es.model.w19.iter().flatten().any(|&w| w != 0));

        // Configured root warmup parity for every owned route.
        let route_cases: [(usize, u32, Vec<(usize, usize, u8)>); 5] = [
            (1, 2, vec![]),
            (2, 5, vec![]),
            (3, 5, vec![(2, 2, 1)]),
            (4, 5, vec![(2, 1, 1)]),
            (5, 5, vec![(2, 1, 1), (1, 2, 1)]),
        ];
        let entries: Vec<(u32, i32, u32, u32, u32, u32, u32, u32)> = (0..96)
            .map(|k| {
                let bit = ((k * 5 + k / 4) & 1) as u32;
                let pbase = 256 + ((k * 211) % 3300) as i32;
                (bit, pbase, 7, 4, 4, 0x0001_0004, 0, 0)
            })
            .collect();
        for (want_id, r, cells) in route_cases {
            let configure = move |m: &mut Model| {
                *m = r19_root_model(r, &cells);
                m.bit_pos = 32767;
                m.task19 = (0, [0; 8]);
                m.w19[want_id] = [1234, -5678, 90, 0, -42, 7, 8, 9];
            };
            let mut em = Model::new();
            configure(&mut em);
            let mut enc = EncState { enc: BitEncoder::new(), model: em };
            for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
                enc.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
            }
            let trace = enc.model.trace.clone();
            assert_eq!(enc.model.visits19[want_id] as usize, entries.len());
            let raw = enc.enc.finish();
            let mut dm = Model::new();
            configure(&mut dm);
            let mut dec = DecState { dec: BitDecoder::new(&raw), model: dm };
            for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
                assert_eq!(dec.code_bit(pbase, site, kind, nsym, node, tag, shape), bit);
            }
            assert_eq!(trace, dec.model.trace, "route {want_id} traces differ");
            r19_assert_models_equal(&enc.model, &dec.model);
            assert!(enc.model.visits19[want_id] > 0);
            assert!(enc.model.w19[want_id].iter().any(|&w| w != 0));
        }
    }

    fn r20_apply(out: i32, sum: i64) -> i32 {
        let p = i64::from(out);
        let d = rounddiv(sum, 256).clamp(-2048, 2048);
        (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095)
    }

    fn r20_assert_models_equal(a: &Model, b: &Model) {
        r19_assert_models_equal(a, b);
        assert_eq!(a.cell20, b.cell20);
        assert_eq!(a.meta20, b.meta20);
        assert_eq!(a.work20, b.work20);
        assert_eq!(a.len20, b.len20);
        assert_eq!(a.p20, b.p20);
        assert_eq!(a.rows20, b.rows20);
        assert_eq!(a.cols20, b.cols20);
        assert_eq!(a.hits20, b.hits20);
        assert_eq!(a.ext20, b.ext20);
        assert_eq!(a.sig20, b.sig20);
    }

    #[test]
    fn round20_scaffold_fresh_zero_vote_and_defaults() {
        let fresh = Model::new();
        assert_eq!(fresh.cell20.len(), 25 * 512);
        assert!(fresh.cell20.iter().all(|&(a, b)| a == 0 && b == 0));
        assert_eq!(fresh.meta20, [(0i64, 0i64); 25]);
        assert_eq!(fresh.work20, [(0usize, 0i64, 0i64); 10]);
        assert_eq!(fresh.len20, 0);
        assert_eq!(fresh.p20, 0);
        assert_eq!(fresh.rows20, [0u32; 32]);
        assert_eq!(fresh.cols20, [0u32; 32]);
        assert_eq!(fresh.hits20, 0);
        assert_eq!(fresh.ext20, 0);
        assert_eq!(fresh.sig20, [0i32; 1024]);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);

        // Fresh root has one zero-vote R01 job: key 0, bank 0, d == 0.
        let mut m = r19_root_model(5, &[]);
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.len20, 10);
        assert_eq!(m.work20[0], (0usize, 1i64, 0i64));
        assert_eq!(m.work20[1], (512 + 32 * 2, 1, 0));
        assert_eq!(m.p20, p.final_p);
        // Learning still updates the cell from bit zero, but a zero d leaves
        // the family gain numerator/denominator at zero.
        m.update(1, &p);
        let p20 = i64::from(m.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        assert_eq!(m.cell20[0], (4096 - p20, v));
        assert_eq!(m.cell20[512 + 32 * 2], (4096 - p20, v));
        assert_eq!(m.meta20[0], (0, 0));
        assert_eq!(m.meta20[1], (0, 0));

        // Non-root integrated contexts emit only their own banks; R01 bank stays cold.
        let mut ext = r19_root_model(5, &[]);
        ext.scan_ext = true;
        let pe = r19_root_predict(&mut ext, 2048);
        assert_eq!(ext.len20, 5);
        ext.update(1, &pe);
        assert!(ext.cell20[..512].iter().all(|&(a, b)| a == 0 && b == 0));
        assert_eq!(ext.meta20[0], (0, 0));

        let mut inner = r19_root_model(5, &[]);
        let pi = inner.predict(2048, 7, 4, 4, 2, 0, 0);
        assert_eq!(inner.len20, 5);
        inner.update(1, &pi);
        assert!(inner.cell20[..512].iter().all(|&(a, b)| a == 0 && b == 0));

        let mut inact = r19_root_model(5, &[]);
        inact.scan_active = false;
        let pa = r19_root_predict(&mut inact, 2048);
        assert_eq!(inact.len20, 2);
        inact.update(1, &pa);
        assert!(inact.cell20[..512].iter().all(|&(a, b)| a == 0 && b == 0));

        let mut boolm = Model::new();
        let pbool = boolm.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(boolm.len20, 1);
        boolm.update(1, &pbool);
        assert!(boolm.cell20[..512].iter().all(|&(a, b)| a == 0 && b == 0));
    }

    #[test]
    fn round20_warmup_learning_at_32767_and_application_at_32768() {
        let a = 50_000i64;
        let b = 10_000i64;
        let t = 1i64 << 39;
        let w = 1i64 << 40;
        let de = (4096 * a / (b + 131072)).clamp(-2048, 2048);
        let g = (t * 256 / (w + (1 << 39))).clamp(0, 192);
        assert_ne!(de, 0);
        assert!(g > 0 && g < 192);

        // Baseline with an empty vote at 32768; P20 leaves final_p unchanged.
        let mut base = r19_root_model(5, &[]);
        base.bit_pos = 32768;
        let pb = r19_root_predict(&mut base, 2048);
        let out0 = base.p20;
        assert_eq!(pb.final_p, out0);

        // Same root state with a trained cell/gain applies D(out, d) exactly.
        let mut m = r19_root_model(5, &[]);
        m.bit_pos = 32768;
        m.cell20[0] = (a, b);
        m.meta20[0] = (t, w);
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.p20, out0);
        assert!(m.len20 >= 1);
        assert_eq!(m.work20[0], (0, 1, de));
        assert_eq!(p.final_p, r20_apply(out0, de * g));
        assert_ne!(p.final_p, m.p20);

        // At 32767 the vote is emitted but not applied.
        let mut pre = r19_root_model(5, &[]);
        pre.bit_pos = 32767;
        pre.cell20[0] = (a, b);
        pre.meta20[0] = (t, w);
        let pp = r19_root_predict(&mut pre, 2048);
        assert!(pre.len20 >= 1);
        assert_eq!(pre.work20[0], (0, 1, de));
        assert_eq!(pp.final_p, pre.p20);

        // Update at 32767 trains cell and meta from zero using pre-P20 p and e15.
        let mut learn = r19_root_model(5, &[]);
        learn.bit_pos = 32767;
        learn.cell20[0] = (a, b);
        learn.meta20[0] = (t, w);
        let p1 = r19_root_predict(&mut learn, 2048);
        let d1 = learn.work20[0].2;
        assert_eq!(d1, de);
        let pre20 = learn.p20;
        learn.update(1, &p1);
        let p20 = i64::from(pre20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let e15 = 4096 - i64::from(p1.final_p);
        let a1 = a + (4096 - p20);
        let b1 = b + v;
        let t1 = t + d1 * e15 * 4096;
        let w1 = w + d1 * d1 * v;
        assert!(a1.abs() < 1 << 27 && b1 < 1 << 27);
        assert!(t1.abs() < 1 << 48 && w1 < 1 << 48);
        assert_eq!(learn.cell20[0], (a1, b1));
        assert_eq!(learn.meta20[0], (t1, w1));
        assert_eq!(learn.p20, pre20);

        // Next bit at 32768 applies the freshly learned cell/gain.
        learn.fit23.fill((0, 0));
        learn.fit24.fill((0, 0));
        learn.bit_pos = 32768;
        let p2 = r19_root_predict(&mut learn, 2048);
        let de2 = (4096 * a1 / (b1 + 131072)).clamp(-2048, 2048);
        let g2 = (t1 * 256 / (w1 + (1 << 39))).clamp(0, 192);
        assert_eq!(learn.work20[0], (0, 1, de2));
        assert_eq!(p2.final_p, r20_apply(learn.p20, de2 * g2));
        assert_ne!(p2.final_p, learn.p20);
    }

    #[test]
    fn round20_signed_gain_nonnegative_clamp_and_halving() {
        let cases: [(i64, i64, i64, i64); 9] = [
            (50_000, 10_000, 0, 1 << 40),
            (50_000, 10_000, -(1i64 << 45), 1 << 40),
            (50_000, 10_000, 123_456, 1 << 40),
            (50_000, 10_000, 1i64 << 46, 0),
            (-50_000, 10_000, 1i64 << 39, 1 << 40),
            (1i64 << 25, 0, 1i64 << 39, 1 << 40),
            (-(1i64 << 25), 0, 1i64 << 39, 1 << 40),
            (0, 10_000, 1i64 << 39, 1 << 40),
            (70_000, 1 << 20, 5i64 << 38, 3i64 << 39),
        ];
        let mut saw_zero_vote = false;
        let mut saw_pos = false;
        let mut saw_neg = false;
        for &(a, b, t, w) in &cases {
            let mut m = r19_root_model(5, &[]);
            m.bit_pos = 32768;
            m.cell20[0] = (a, b);
            m.meta20[0] = (t, w);
            let p = r19_root_predict(&mut m, 2048);
            let de = (4096 * a / (b + 131072)).clamp(-2048, 2048);
            let g = (t * 256 / (w + (1 << 39))).clamp(0, 192);
            assert_eq!(m.work20[0], (0, 1, de), "case {:?}", (a, b, t, w));
            assert_eq!(p.final_p, r20_apply(m.p20, de * g));
            let sum = de * g;
            if sum == 0 {
                saw_zero_vote = true;
                assert_eq!(p.final_p, m.p20);
            } else if sum > 0 {
                saw_pos = true;
            } else {
                saw_neg = true;
            }
        }
        assert!(saw_zero_vote && saw_pos && saw_neg);
        // Explicit gain clamps.
        assert_eq!((1i64 << 46) * 256 / (1 << 39), 32768);
        assert_eq!((-(1i64 << 45)) * 256 / (1 << 39), -16384);
        // Output remains in bounds for extreme votes and probabilities.
        for &pbase in &[1i32, 100, 2048, 4000, 4095] {
            for &(a, t) in &[(1i64 << 25, 1i64 << 46), (-(1i64 << 25), 1i64 << 46)] {
                let mut m = r19_root_model(5, &[]);
                m.bit_pos = 32768;
                m.cell20[0] = (a, 0);
                m.meta20[0] = (t, 0);
                let p = r19_root_predict(&mut m, pbase);
                assert!((1..=4095).contains(&p.final_p));
            }
        }

        // Cell halving via |a| >= 1<<27 (positive exact).
        let mut ma = r19_root_model(5, &[]);
        ma.bit_pos = 32767;
        ma.cell20[0] = ((1 << 27) - 1, 1000);
        let pa = r19_root_predict(&mut ma, 2048);
        let p20 = i64::from(ma.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let a_raw = ((1 << 27) - 1) + (4096 - p20);
        let b_raw = 1000 + v;
        assert!(a_raw.abs() >= 1 << 27);
        ma.update(1, &pa);
        assert_eq!(ma.cell20[0], (a_raw / 2, b_raw / 2));

        // Cell halving via negative |a| threshold, truncating odd quotient.
        let mut mn = r19_root_model(5, &[]);
        mn.bit_pos = 32767;
        mn.cell20[0] = (-((1 << 27) - 1), 0);
        let pn = r19_root_predict(&mut mn, 2048);
        let p20n = i64::from(mn.p20);
        let vn = (p20n * (4096 - p20n) + 2048) >> 12;
        let a_rawn = -((1 << 27) - 1) - p20n;
        let b_rawn = vn;
        assert!(a_rawn.abs() >= 1 << 27);
        mn.update(0, &pn);
        assert_eq!(mn.cell20[0], (a_rawn / 2, b_rawn / 2));

        // Cell halving via b >= 1<<27 while a stays below threshold.
        let mut mb = r19_root_model(5, &[]);
        mb.bit_pos = 32767;
        mb.cell20[0] = (100_000, (1 << 27) - 1);
        let pbm = r19_root_predict(&mut mb, 2048);
        let p20b = i64::from(mb.p20);
        let vb = (p20b * (4096 - p20b) + 2048) >> 12;
        let a_rawb = 100_000 + (4096 - p20b);
        let b_rawb = ((1 << 27) - 1) + vb;
        assert!(a_rawb.abs() < 1 << 27 && b_rawb >= 1 << 27);
        mb.update(1, &pbm);
        assert_eq!(mb.cell20[0], (a_rawb / 2, b_rawb / 2));

        // Meta halving via w >= 1<<48 with nonzero d.
        let mut mw = r19_root_model(5, &[]);
        mw.bit_pos = 32767;
        mw.cell20[0] = (100_000, 10_000);
        mw.meta20[0] = (0, (1 << 48) - 1);
        let pw = r19_root_predict(&mut mw, 2048);
        let d = mw.work20[0].2;
        let p20w = i64::from(mw.p20);
        let vw = (p20w * (4096 - p20w) + 2048) >> 12;
        let e15 = 4096 - i64::from(pw.final_p);
        let t_raw = d * e15 * 4096;
        let w_raw = ((1 << 48) - 1) + d * d * vw;
        assert_ne!(d, 0);
        assert!(w_raw >= 1 << 48 && t_raw.abs() < 1 << 48);
        mw.update(1, &pw);
        assert_eq!(mw.meta20[0], (t_raw / 2, w_raw / 2));

        // Meta halving via |t| >= 1<<48, including negative truncation toward zero.
        let mut mt = r19_root_model(5, &[]);
        mt.bit_pos = 32767;
        mt.cell20[0] = (100_000, 10_000);
        mt.meta20[0] = (1i64 << 48, 5);
        let pt = r19_root_predict(&mut mt, 2048);
        let dt = mt.work20[0].2;
        let p20t = i64::from(mt.p20);
        let vt = (p20t * (4096 - p20t) + 2048) >> 12;
        let e15t = 4096 - i64::from(pt.final_p);
        let t_rawt = (1i64 << 48) + dt * e15t * 4096;
        let w_rawt = 5 + dt * dt * vt;
        assert!(t_rawt.abs() >= 1 << 48 && w_rawt < 1 << 48);
        mt.update(1, &pt);
        assert_eq!(mt.meta20[0], (t_rawt / 2, w_rawt / 2));

        let mut mtn = r19_root_model(5, &[]);
        mtn.bit_pos = 32767;
        mtn.cell20[0] = (100_000, 10_000);
        mtn.meta20[0] = (-((1i64 << 48) - 1), 5);
        let ptn = r19_root_predict(&mut mtn, 2048);
        let dtn = mtn.work20[0].2;
        let p20tn = i64::from(mtn.p20);
        let vtn = (p20tn * (4096 - p20tn) + 2048) >> 12;
        let e15tn = -i64::from(ptn.final_p);
        let t_rawtn = -((1i64 << 48) - 1) + dtn * e15tn * 4096;
        let w_rawtn = 5 + dtn * dtn * vtn;
        assert!(t_rawtn.abs() >= 1 << 48 && w_rawtn < 1 << 48);
        mtn.update(0, &ptn);
        assert_eq!(mtn.meta20[0], (t_rawtn / 2, w_rawtn / 2));
    }

    #[test]
    fn round20_lifecycle_seed_extension_ordinary_cursor_and_sign_order() {
        // Seed resets all state using the occupied endpoint.
        let mut m = Model::new();
        m.rows20[7] = 9;
        m.cols20[8] = 9;
        m.sig20[5] = 7;
        m.hits20 = 123;
        m.ext20 = 45;
        m.scan_end = 5000;
        m.sym_end(3, 0, 0);
        assert_eq!(m.rows20.iter().sum::<u32>(), 1);
        assert_eq!(m.cols20.iter().sum::<u32>(), 1);
        assert_eq!(m.rows20[31], 1);
        assert_eq!(m.cols20[31], 1);
        assert_eq!(m.hits20, 1);
        assert_eq!(m.ext20, 0);
        assert_eq!(m.sig20, [0; 1024]);
        assert!(m.scan_active);
        assert!(!m.scan_ext);

        // Ordinary event uses old scan_end/scan_i before existing cursor moves.
        let mut o = Model::new();
        o.scan_active = true;
        o.scan_ext = false;
        o.scan_end = 8;
        o.scan_i = 0;
        o.hits20 = 3;
        o.rows20[1] = 4;
        o.cols20[2] = 5;
        o.sig20[17] = -1;
        let r = scan_r(8, 0);
        let (ea, eb) = XY[r.saturating_sub(1) as usize];
        assert_eq!((ea, eb), (1, 2));
        o.sym_end(4, 2, 0);
        assert_eq!(o.hits20, (3 << 1) | 1);
        assert_eq!(o.rows20[ea as usize], 5);
        assert_eq!(o.cols20[eb as usize], 6);
        assert_eq!(o.ext20, 0);
        assert_eq!(o.sig20[17], -1);
        assert_eq!(o.scan_i, 1);

        // Zero ordinary event shifts a zero into hits and leaves axes alone.
        let mut z = Model::new();
        z.scan_active = true;
        z.scan_ext = false;
        z.scan_end = 8;
        z.scan_i = 1;
        z.hits20 = 5;
        let rz = scan_r(8, 1);
        let (za, zb) = XY[rz.saturating_sub(1) as usize];
        z.sym_end(4, 0, 0);
        assert_eq!(z.hits20, 5 << 1);
        assert_eq!(z.rows20[za as usize], 0);
        assert_eq!(z.cols20[zb as usize], 0);

        // Extension events count nonzero lo only and never touch hits/axes.
        let mut e = Model::new();
        e.scan_active = true;
        e.scan_ext = true;
        e.scan_end = 8;
        e.hits20 = 11;
        e.ext20 = 4;
        e.rows20[2] = 3;
        e.cols20[3] = 7;
        e.sym_end(4, 3, 0);
        assert_eq!(e.ext20, 5);
        assert_eq!(e.hits20, 11);
        assert_eq!(e.rows20[2], 3);
        assert_eq!(e.cols20[3], 7);
        assert!(!e.scan_ext);

        let mut e0 = Model::new();
        e0.scan_active = true;
        e0.scan_ext = true;
        e0.scan_end = 8;
        e0.hits20 = 11;
        e0.ext20 = 4;
        e0.sym_end(4, 0, 0);
        assert_eq!(e0.ext20, 4);
        assert_eq!(e0.hits20, 11);

        // Saturating arithmetic for hits/rows/cols/ext.
        let mut sat = Model::new();
        sat.scan_active = true;
        sat.scan_ext = false;
        sat.scan_end = 8;
        sat.scan_i = 0;
        sat.hits20 = u32::MAX;
        sat.rows20[1] = u32::MAX;
        sat.cols20[2] = u32::MAX;
        sat.sym_end(4, 1, 0);
        assert_eq!(sat.hits20, u32::MAX);
        assert_eq!(sat.rows20[1], u32::MAX);
        assert_eq!(sat.cols20[2], u32::MAX);
        let mut esat = Model::new();
        esat.scan_active = true;
        esat.scan_ext = true;
        esat.scan_end = 8;
        esat.hits20 = 1;
        esat.ext20 = u32::MAX;
        esat.sym_end(4, 2, 0);
        assert_eq!(esat.ext20, u32::MAX);
        assert_eq!(esat.hits20, 1);

        // Sign writes follow scan_cursor order and precede the cursor move.
        let mut s = Model::new();
        s.scan_active = true;
        s.scan_len = 2;
        s.scan_cursor = 0;
        s.prev_kind = 5;
        let loc0 = 6usize;
        let loc1 = 9usize;
        s.scan_list[0] = (((loc0 as u32) << 3) | 1) as u16;
        s.scan_list[1] = (((loc1 as u32) << 3) | 2) as u16;
        let p0 = s.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p0.scan_sign_loc, Some(loc0));
        s.update(1, &p0);
        let (a0, b0) = XY[loc0];
        assert_eq!(s.sig20[32 * a0 as usize + b0 as usize], 1);
        assert_eq!(s.scan_cursor, 1);
        let p1 = s.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(p1.scan_sign_loc, Some(loc1));
        s.update(0, &p1);
        let (a1, b1) = XY[loc1];
        assert_eq!(s.sig20[32 * a1 as usize + b1 as usize], -1);
        assert_eq!(s.sig20[32 * a0 as usize + b0 as usize], 1);
        assert_eq!(s.scan_cursor, 2);

        // Previous unary kind suppresses sign writes and cursor advance.
        let mut x = Model::new();
        x.scan_len = 1;
        x.prev_kind = 3;
        x.scan_list[0] = (((loc0 as u32) << 3) | 1) as u16;
        let px = x.predict(2048, 7, 2, 1, 0, 0, 0);
        assert_eq!(px.scan_sign_loc, None);
        x.update(1, &px);
        assert_eq!(x.sig20[32 * a0 as usize + b0 as usize], 0);
        assert_eq!(x.scan_cursor, 0);
    }

    #[test]
    fn round20_guarded_edges_and_r01_key_clamp() {
        // R01 key uses min(15) axes, including saturation and bank isolation.
        let mut m = r19_root_model(5, &[]);
        m.rows20[1] = 100;
        m.cols20[1] = 100;
        let p = r19_root_predict(&mut m, 2048);
        assert!(m.len20 >= 1);
        assert_eq!(m.work20[0], (255, 1, 0));
        assert_eq!(p.final_p, m.p20);
        m.update(1, &p);
        assert_eq!(m.meta20[0], (0, 0));
        assert!(m.cell20[255].0 != 0 || m.cell20[255].1 != 0);
        assert!(m.cell20[..256].iter().filter(|&&v| v != (0, 0)).count() == 1);

        let mut m2 = r19_root_model(5, &[]);
        m2.rows20[1] = 7;
        m2.cols20[1] = 5;
        let _ = r19_root_predict(&mut m2, 2048);
        assert!(m2.len20 >= 1);
        assert_eq!(m2.work20[0], (16 * 7 + 5, 1, 0));
    }

    #[test]
    fn round20_codec_trace_and_state_parity_through_warmup() {
        let mut ev = r19_long_events();
        let ic3 = make_icdf(3);
        let ic4 = make_icdf(4);
        // Finish with an extension seed + extension and signs so every
        // lifecycle field is nonzero at the end of the parity run.
        ev.push(TestEvent {
            kind: 4, val: 2, param: 3, site: 4, icdf: ic3, p12: 2048,
        });
        ev.push(TestEvent {
            kind: 4, val: 1, param: 4, site: 5, icdf: ic4, p12: 2048,
        });
        ev.push(TestEvent {
            kind: 2, val: 1, param: 1, site: 7, icdf: [0; 16], p12: 2048,
        });
        ev.push(TestEvent {
            kind: 2, val: 0, param: 1, site: 7, icdf: [0; 16], p12: 2048,
        });
        let mut es = EncState { enc: BitEncoder::new(), model: Model::new() };
        for e in &ev {
            encode_event(&mut es, e);
        }
        let etrace = es.model.trace.clone();
        let bytes = es.enc.finish();
        let mut ds = DecState { dec: BitDecoder::new(&bytes), model: Model::new() };
        for (idx, e) in ev.iter().enumerate() {
            let got = decode_event(&mut ds, e);
            assert_eq!(got, e.val, "event {idx} kind {}", e.kind);
        }
        assert_eq!(etrace, ds.model.trace, "long scan prediction traces differ");
        r20_assert_models_equal(&es.model, &ds.model);
        assert!(es.model.bit_pos >= 32768);
        assert!(es.model.cell20.iter().any(|&(a, b)| a != 0 || b != 0));
        assert!(es.model.meta20.iter().any(|&(t, w)| t != 0 || w != 0));
        assert!(es.model.rows20.iter().any(|&v| v != 0));
        assert!(es.model.cols20.iter().any(|&v| v != 0));
        assert_ne!(es.model.hits20, 0);
        assert_ne!(es.model.ext20, 0);
        assert!(es.model.sig20.iter().any(|&v| v != 0));
        assert_ne!(es.model.p20, 0);

        // Root warmup crossing 32768 with a preset cell/gain stays parity-exact.
        let entries: Vec<(u32, i32, u32, u32, u32, u32, u32, u32)> = (0..96)
            .map(|k| {
                let bit = ((k * 5 + k / 4) & 1) as u32;
                let pbase = 256 + ((k * 211) % 3300) as i32;
                (bit, pbase, 7, 4, 4, 0x0001_0004, 0, 0)
            })
            .collect();
        let configure = |m: &mut Model| {
            *m = r19_root_model(5, &[]);
            m.bit_pos = 32767;
            m.cell20[0] = (50_000, 10_000);
            m.meta20[0] = (1 << 39, 1 << 40);
        };
        let mut em = Model::new();
        configure(&mut em);
        let mut enc = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
            enc.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let trace = enc.model.trace.clone();
        let raw = enc.enc.finish();
        let mut dm = Model::new();
        configure(&mut dm);
        let mut dec = DecState { dec: BitDecoder::new(&raw), model: dm };
        for &(bit, pbase, site, kind, nsym, node, tag, shape) in &entries {
            assert_eq!(dec.code_bit(pbase, site, kind, nsym, node, tag, shape), bit);
        }
        assert_eq!(trace, dec.model.trace, "warmup root traces differ");
        r20_assert_models_equal(&enc.model, &dec.model);
        assert!(enc.model.bit_pos >= 32768);
        assert!(enc.model.meta20[0].0 != 0 && enc.model.meta20[0].1 != 0);
    }

    #[test]
    fn round20_r02_key_clamp_bank_and_update() {
        let mut m = r19_root_model(5, &[]);
        m.rows20[1] = 2;
        m.cols20[1] = 3;
        m.hits20 = 0b1011;
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.len20, 10);
        assert_eq!(m.work20[0], (16 * 2 + 3, 1, 0));
        assert_eq!(m.work20[1], (512 + 32 * 2 + 3, 1, 0));
        m.update(1, &p);
        let p20 = i64::from(m.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let a = 4096 - p20;
        for (idx, &(ca, cb)) in m.cell20[512..1024].iter().enumerate() {
            if idx == 67 {
                assert_eq!((ca, cb), (a, v), "idx={idx}");
            } else {
                assert_eq!((ca, cb), (0, 0), "idx={idx}");
            }
        }
        assert_eq!(m.meta20[1], (0, 0));

        // (x+y).min(15)=15, count_ones clamp to 31, max key 511 in bank 1.
        let (hx, hy) = XY[220];
        assert_eq!((hx, hy), (10, 10));
        let mut hi = r19_root_model(221, &[]);
        hi.hits20 = u32::MAX;
        let ph = r19_root_predict(&mut hi, 2048);
        assert_eq!(hi.len20, 10);
        assert_eq!(hi.work20[1], (512 + 511, 1, 0));
        hi.update(1, &ph);
        assert_ne!(hi.cell20[512 + 511], (0, 0));
        assert!(hi.cell20[512..1024]
            .iter()
            .enumerate()
            .all(|(i, &v)| i == 511 || v == (0, 0)));
    }

    #[test]
    fn round20_r03_key_clamp_bank_and_update() {
        let mut m = r19_root_model(5, &[]);
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.len20, 10);
        assert_eq!(m.work20[2], (2 * 512 + 137, 1, 0));
        m.update(1, &p);
        let p20 = i64::from(m.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let a = 4096 - p20;
        assert_eq!(m.cell20[2 * 512 + 137], (a, v));
        assert!(m.cell20[2 * 512..3 * 512]
            .iter()
            .enumerate()
            .all(|(i, &c)| i == 137 || c == (0, 0)));
        assert_eq!(m.meta20[2], (0, 0));

        // Coordinate clamps at (4,4): x+y.min(7)=7, x.min(7)=4, y.min(7)=4.
        let (hx, hy) = XY[40];
        assert_eq!((hx, hy), (4, 4));
        let mut hi = r19_root_model(41, &[]);
        let ph = r19_root_predict(&mut hi, 2048);
        assert_eq!(hi.len20, 10);
        assert_eq!(hi.work20[2], (2 * 512 + 484, 1, 0));
        hi.update(1, &ph);
        assert_ne!(hi.cell20[2 * 512 + 484], (0, 0));
        assert!(hi.cell20[2 * 512..3 * 512]
            .iter()
            .enumerate()
            .all(|(i, &c)| i == 484 || c == (0, 0)));
    }

    #[test]
    fn round20_r04_key_clamp_bank_and_update() {
        let mut m = r19_root_model(5, &[]);
        m.plane[32 * 2 + 1] = 1;
        m.ext20 = 10;
        m.scan_len = 9;
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.len20, 10);
        assert_eq!(m.work20[3], (3 * 512 + 127, 1, 0));
        m.update(1, &p);
        let p20 = i64::from(m.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let a = 4096 - p20;
        assert_eq!(m.cell20[3 * 512 + 127], (a, v));
        assert!(m.cell20[3 * 512..4 * 512]
            .iter()
            .enumerate()
            .all(|(i, &c)| i == 127 || c == (0, 0)));
        assert_eq!(m.meta20[3], (0, 0));

        // All three fields clamp to 7: 64*7 + 8*7 + 7 = 511.
        let mut hi = r19_root_model(5, &[]);
        hi.plane[32 * 2 + 1] = 9;
        hi.ext20 = 100;
        hi.scan_len = 100;
        let ph = r19_root_predict(&mut hi, 2048);
        assert_eq!(hi.len20, 10);
        assert_eq!(hi.work20[3], (3 * 512 + 511, 1, 0));
        hi.update(1, &ph);
        assert_ne!(hi.cell20[3 * 512 + 511], (0, 0));
        assert!(hi.cell20[3 * 512..4 * 512]
            .iter()
            .enumerate()
            .all(|(i, &c)| i == 511 || c == (0, 0)));
    }

    #[test]
    fn round20_r05_key_bank_mask_and_update() {
        let mut m = r19_root_model(5, &[]);
        m.tc = 5;
        m.hits20 = 0b101101;
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.len20, 10);
        assert_eq!(m.work20[4], (4 * 512 + 365, 1, 0));
        m.update(1, &p);
        let p20 = i64::from(m.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let a = 4096 - p20;
        assert_eq!(m.cell20[4 * 512 + 365], (a, v));
        assert!(m.cell20[4 * 512..5 * 512]
            .iter()
            .enumerate()
            .all(|(i, &c)| i == 365 || c == (0, 0)));
        assert_eq!(m.meta20[4], (0, 0));

        // Max key without wrapping: tc=7, low six hit bits all ones.
        let mut hi = r19_root_model(5, &[]);
        hi.tc = 7;
        hi.hits20 = 0b111111;
        let ph = r19_root_predict(&mut hi, 2048);
        assert_eq!(hi.work20[4], (4 * 512 + 511, 1, 0));
        hi.update(1, &ph);
        assert_ne!(hi.cell20[4 * 512 + 511], (0, 0));
        assert!(hi.cell20[4 * 512..5 * 512]
            .iter()
            .enumerate()
            .all(|(i, &c)| i == 511 || c == (0, 0)));
    }

    #[test]
    fn round20_bank_isolation_and_five_job_bound() {
        let configure = |m: &mut Model| {
            *m = r19_root_model(5, &[]);
            m.plane[32 * 2 + 1] = 2;
            m.rows20[1] = 3;
            m.cols20[1] = 4;
            m.hits20 = 0b1011;
            m.ext20 = 4;
            m.scan_len = 5;
            m.tc = 6;
        };
        let keys = [52usize, 67, 137, 165, 409];
        let idxs: Vec<usize> = (0..5).map(|j| j * 512 + keys[j]).collect();
        let mut m = Model::new();
        configure(&mut m);
        let p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.len20, 10);
        for j in 0..5 {
            assert_eq!(m.work20[j], (idxs[j], 1, 0), "j={j}");
        }
        assert!(m.work20[5..10].iter().all(|&(_, s, d)| s == 1 && d == 0));
        m.update(1, &p);
        let p20 = i64::from(m.p20);
        let v = (p20 * (4096 - p20) + 2048) >> 12;
        let a = 4096 - p20;
        for j in 0..5 {
            for (i, &c) in m.cell20[j * 512..(j + 1) * 512].iter().enumerate() {
                if i == keys[j] {
                    assert_eq!(c, (a, v), "bank {j} key {}", keys[j]);
                } else {
                    assert_eq!(c, (0, 0), "bank {j} idx {i}");
                }
            }
        }
        for bank in 5..10 {
            assert!(
                m.cell20[bank * 512..(bank + 1) * 512]
                    .iter()
                    .any(|&c| c != (0, 0)),
                "bank {bank}"
            );
        }

        // Multiple nonzero banks vote independently and train only their bank.
        let mut base = Model::new();
        configure(&mut base);
        base.bit_pos = 32768;
        let pb = r19_root_predict(&mut base, 2048);
        let out0 = base.p20;
        assert_eq!(pb.final_p, out0);

        let mut vm = Model::new();
        configure(&mut vm);
        vm.bit_pos = 32768;
        let mut dvals = [0i64; 5];
        let mut gvals = [0i64; 5];
        for j in 0..5 {
            vm.cell20[idxs[j]] = (50_000 + 1000 * j as i64, 10_000 + 500 * j as i64);
            vm.meta20[j] = (1i64 << (39 + (j & 1)), 1i64 << 40);
            let (ca, cb) = vm.cell20[idxs[j]];
            dvals[j] = (4096 * ca / (cb + 131072)).clamp(-2048, 2048);
            let (t, w) = vm.meta20[j];
            gvals[j] = (t * 256 / (w + (1 << 39))).clamp(0, 192);
        }
        let pv = r19_root_predict(&mut vm, 2048);
        assert_eq!(vm.len20, 10);
        for j in 0..5 {
            assert_eq!(vm.work20[j], (idxs[j], 1, dvals[j]), "j={j}");
        }
        let sum: i64 = (0..5).map(|j| dvals[j] * gvals[j]).sum();
        assert_eq!(pv.final_p, r20_apply(out0, sum));
        let before_meta = vm.meta20;
        vm.update(1, &pv);
        let vv = (i64::from(out0) * (4096 - i64::from(out0)) + 2048) >> 12;
        let e15 = 4096 - i64::from(pv.final_p);
        for j in 0..5 {
            let (ca, cb) = vm.cell20[idxs[j]];
            assert_eq!(cb, 10_000 + 500 * j as i64 + vv);
            assert_eq!(ca, 50_000 + 1000 * j as i64 + 4096 - i64::from(out0));
            let (t, w) = vm.meta20[j];
            assert_eq!(t, before_meta[j].0 + dvals[j] * e15 * 4096);
            assert_eq!(w, before_meta[j].1 + dvals[j] * dvals[j] * vv);
        }
        assert!(vm.cell20[10 * 512..].iter().all(|&c| c == (0, 0)));
        assert_eq!(&vm.meta20[5..], &[(0i64, 0i64); 20]);
    }

    const R21_ACTIVE: [bool; 5] = [true, true, true, true, true];

    fn r21_term(a: i64, b: i64, f: i32) -> i64 {
        let f = i64::from(f.clamp(-8, 8));
        (4096 * a * f / (b + (1 << 24))).clamp(-1024, 1024)
    }

    fn r21_apply(out: i32, total: i64) -> i32 {
        let p = i64::from(out);
        let d = rounddiv(total, 2).clamp(-2048, 2048);
        (out + rounddiv(p * (4096 - p) * d, 1 << 24) as i32).clamp(1, 4095)
    }

    fn r21_assert_models_equal(a: &Model, b: &Model) {
        r20_assert_models_equal(a, b);
        assert_eq!(a.fit21, b.fit21);
        assert_eq!(a.jobs21, b.jobs21);
        assert_eq!(a.n21, b.n21);
        assert_eq!(a.err21, b.err21);
        assert_eq!(a.pos21, b.pos21);
    }

    fn r21_ref_feature(m: &Model, id: usize, x: u32, y: u32) -> i32 {
        let l = |i: i32, j: i32| scan_plane_off(&m.plane, x as i32 + i, y as i32 + j) as i32;
        match id {
            1 => 3 * (l(2, -1) + l(-1, 2)),
            2 => 3 * (l(3, 0) + l(0, 3)),
            3 => 3 * (l(2, -2) + l(3, -3)),
            4 => 2 * (l(1, 2) + l(2, 1) + l(2, 2)),
            5 => 2 * (l(2, 0) - l(0, 2)) * if x > y { 1 } else { -1 },
            _ => 0,
        }
    }

    fn r21_ref_g(m: &Model, x: u32, y: u32, base_p: i32) -> u32 {
        let u = scan_plane_at(&m.plane, x + 1, y);
        let v = scan_plane_at(&m.plane, x, y + 1);
        4 * u32::from(x * y == 0) + 2 * u32::from(u + v > 0) + u32::from(base_p >= 2048)
    }

    fn r21_expected_jobs(m: &Model, r: u32, base_p: i32) -> Vec<(usize, i64)> {
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let (x, y) = (u32::from(x8), u32::from(y8));
        let g = r21_ref_g(m, x, y, base_p);
        let mut out = Vec::new();
        for id in 1..=5 {
            if !R21_ACTIVE[id - 1] {
                continue;
            }
            let f = r21_ref_feature(m, id, x, y).clamp(-8, 8);
            if f != 0 {
                out.push(((id - 1) * 16 + g as usize, i64::from(f)));
            }
        }
        out
    }

    fn r21_assert_jobs(m: &Model, r: u32, base_p: i32) {
        let want = r21_expected_jobs(m, r, base_p);
        assert_eq!(m.n21, want.len());
        assert_eq!(&m.jobs21[..m.n21], &want[..]);
    }

    fn r21_arm_all(m: &mut Model) {
        // r=25 -> (3,3); all five features distinct, g=0 at pbase 1000.
        m.plane[32 * 5 + 2] = 1; // R01
        m.plane[32 * 6 + 3] = 2; // R02
        m.plane[32 * 5 + 1] = 3; // R03 -> clamp 8
        m.plane[32 * 4 + 5] = 1; // R04
        m.plane[32 * 5 + 4] = 1;
        m.plane[32 * 5 + 3] = 5; // R05 -> clamp -8 at x==y
    }

    fn r21_arm_one(m: &mut Model, id: usize) {
        // r=25 -> (3,3), one in-bounds tap of the selected feature.
        let idx = match id {
            1 => 32 * 5 + 2,
            2 => 32 * 6 + 3,
            3 => 32 * 5 + 1,
            4 => 32 * 4 + 5,
            5 => 32 * 5 + 3,
            _ => 0,
        };
        m.plane[idx] = 1;
    }

    fn r21_first_active() -> usize {
        (1..=5).find(|&id| R21_ACTIVE[id - 1]).unwrap()
    }

    #[test]
    fn round21_scaffold_zero_init_signed_rounding_and_clamp() {
        let fresh = Model::new();
        assert_eq!(fresh.fit21, [(0i64, 0i64); 25 * 16]);
        assert_eq!(fresh.jobs21, [(0usize, 0i64); 16]);
        assert_eq!(fresh.n21, 0);
        assert_eq!(fresh.err21, [0i16; 1024]);
        assert_eq!(fresh.pos21, 1024);
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(NEW_COUNTERS, 3);
        assert_eq!(R13_N_TABLES, 10);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);

        let mut m = r19_root_model(25, &[]);
        r21_arm_all(&mut m);
        let p = r19_root_predict(&mut m, 1000);
        r21_assert_jobs(&m, 25, 1000);
        assert!(m.n21 <= 16);
        assert_eq!(m.pos21, 99);
        assert_eq!(p.final_p, m.p20);
        for id in 1..=5 {
            let row = &m.fit21[(id - 1) * 16..id * 16];
            assert!(row.iter().all(|&v| v == (0, 0)), "id={id}");
        }

        // Signed slope terms truncate toward zero; rounddiv halves symmetrically.
        let id = r21_first_active();
        let idx = (id - 1) * 16;
        let mut probe = r19_root_model(25, &[]);
        r21_arm_one(&mut probe, id);
        let f = r21_ref_feature(&probe, id, 3, 3).clamp(-8, 8);
        assert_ne!(f, 0);
        assert!((4096i64 * 12800 * i64::from(f)) % (1 << 24) != 0 || f == 0);
        let pos_term = r21_term(12800, 0, f);
        let neg_term = r21_term(-12800, 0, f);
        assert_eq!(neg_term, -pos_term);
        for &(a, term) in &[(12800i64, pos_term), (-12800, neg_term)] {
            let mut s = r19_root_model(25, &[]);
            r21_arm_one(&mut s, id);
            s.bit_pos = 32768;
            s.fit21[idx] = (a, 0);
            let ps = r19_root_predict(&mut s, 1000);
            assert_eq!(s.n21, 1);
            assert_eq!(s.jobs21[0], (idx, i64::from(f)));
            assert_eq!(ps.final_p, r21_apply(s.p20, term));
        }

        // Feature and term clamp to +/-8 and +/-1024.
        for &sign in &[1i64, -1] {
            let mut big = r19_root_model(25, &[]);
            r21_arm_one(&mut big, id);
            big.plane[32 * 5 + 2] = 9; // clamp feature if R01 is the active id
            big.bit_pos = 32768;
            big.fit21[idx] = (sign * (1 << 40), 0);
            let pb = r19_root_predict(&mut big, 1000);
            let want_f = r21_expected_jobs(&big, 25, 1000)[0].1 as i32;
            assert!(want_f == 8 || want_f == -8 || want_f == 6 || want_f == 3 || want_f == 2);
            let want = r21_term(sign * (1 << 40), 0, want_f);
            assert_eq!(want, if sign * i64::from(want_f) > 0 { 1024 } else { -1024 });
            assert_eq!(pb.final_p, r21_apply(big.p20, want));
        }

        // U21 trains from jobs and writes the root residual; halves at 2^32.
        for &bit in &[1u32, 0] {
            let mut u = r19_root_model(25, &[]);
            r21_arm_one(&mut u, id);
            let a0 = if bit == 1 { (1i64 << 32) - 1 } else { -((1i64 << 32) - 1) };
            let b0 = 5i64;
            u.fit21[idx] = (a0, b0);
            let pu = r19_root_predict(&mut u, 1000);
            let f = r21_expected_jobs(&u, 25, 1000)[0].1;
            let e15 = 4096 * i64::from(bit) - i64::from(pu.final_p);
            let h15 = (i64::from(pu.final_p) * (4096 - i64::from(pu.final_p)) + 2048) >> 12;
            u.update(bit, &pu);
            let mut a1 = a0 + f * e15;
            let mut b1 = b0 + f * f * h15;
            assert!(a1.abs().max(b1) >= 1 << 32);
            a1 /= 2;
            b1 /= 2;
            assert_eq!(u.fit21[idx], (a1, b1), "bit={bit}");
            assert_eq!(u.err21[99], e15 as i16);
        }
    }

    #[test]
    fn round21_warm_gate_32767_32768_jobs_and_residual_reset() {
        let id = r21_first_active();
        let idx = (id - 1) * 16;
        let mut probe = r19_root_model(25, &[]);
        r21_arm_one(&mut probe, id);
        let f = r21_ref_feature(&probe, id, 3, 3).clamp(-8, 8);
        let total = r21_term(12800, 0, f);
        assert_ne!(total, 0);

        // 32767 computes jobs but does not apply P21; 32768 applies.
        let mut pre = r19_root_model(25, &[]);
        r21_arm_one(&mut pre, id);
        pre.bit_pos = 32767;
        pre.fit21[idx] = (12800, 0);
        let pp = r19_root_predict(&mut pre, 1000);
        assert_eq!(pre.n21, 1);
        assert_eq!(pp.final_p, pre.p20);

        let mut warm = r19_root_model(25, &[]);
        r21_arm_one(&mut warm, id);
        warm.bit_pos = 32768;
        warm.fit21[idx] = (12800, 0);
        let pw = r19_root_predict(&mut warm, 1000);
        assert_eq!(warm.n21, 1);
        assert_eq!(pw.final_p, r21_apply(warm.p20, total));

        // Feature zero clears n21 so stale jobs are never trained.
        let mut stale = r19_root_model(25, &[]);
        r21_arm_all(&mut stale);
        let ps = r19_root_predict(&mut stale, 1000);
        r21_assert_jobs(&stale, 25, 1000);
        let stale_slot = stale.jobs21[0];
        stale.update(1, &ps);
        let before = stale.fit21;
        stale.plane = [0; 1024];
        let pz = r19_root_predict(&mut stale, 1000);
        assert_eq!(stale.n21, 0);
        assert_eq!(stale.jobs21[0], stale_slot);
        stale.update(0, &pz);
        assert_eq!(stale.fit21, before);
        assert_eq!(stale.err21[99], (4096 * 0 - i64::from(pz.final_p)) as i16);

        // Non-root / inner / extension / inactive routes emit no jobs and
        // reset pos21 to the sentinel; update leaves err21 and fit21 untouched.
        let mut cases = Vec::new();
        let mut inner = r19_root_model(25, &[]);
        r21_arm_all(&mut inner);
        cases.push((inner, 2u32, 4u32, 0x0002u32));
        let mut ext = r19_root_model(25, &[]);
        r21_arm_all(&mut ext);
        ext.scan_ext = true;
        cases.push((ext, 7u32, 4u32, 0x0001_0004u32));
        let mut inact = r19_root_model(25, &[]);
        r21_arm_all(&mut inact);
        inact.scan_active = false;
        cases.push((inact, 7u32, 4u32, 0x0001_0004u32));
        for (mut m, site, kind, node) in cases {
            m.err21[99] = 77;
            m.pos21 = 99;
            let p = m.predict(1000, site, kind, 4, node, 0, 0);
            assert_eq!(m.pos21, 1024);
            m.update(1, &p);
            assert_eq!(m.err21[99], 77);
            for id in 1..=5 {
                assert!(m.fit21[(id - 1) * 16..id * 16]
                    .iter()
                    .all(|&v| v == (0i64, 0i64)));
            }
        }

        // sym_end resets err21 only for the nsyms == 3 symbol-end path.
        let mut e3 = Model::new();
        e3.err21[0] = 1;
        e3.err21[1023] = -2;
        e3.sym_end(3, 0, 0);
        assert_eq!(e3.err21, [0i16; 1024]);
        let mut e4 = Model::new();
        e4.err21[0] = 1;
        e4.err21[1023] = -2;
        e4.sym_end(4, 0, 0);
        assert_eq!(e4.err21[0], 1);
        assert_eq!(e4.err21[1023], -2);
    }

    #[test]
    fn round21_r01_r05_mapping_guards_and_exclusions() {
        // Full job set mapping, only enabled rows touched by update.
        let mut m = r19_root_model(25, &[]);
        r21_arm_all(&mut m);
        let p = r19_root_predict(&mut m, 1000);
        r21_assert_jobs(&m, 25, 1000);
        assert_eq!(m.n21, R21_ACTIVE.iter().filter(|&&v| v).count());
        assert!(m.n21 <= 5);
        for (k, &(i, f)) in m.jobs21[..m.n21].iter().enumerate() {
            assert!(i < 25 * 16);
            assert_eq!(i % 16, 0, "g=0 at pbase 1000; job {k}");
            let id = i / 16 + 1;
            assert!(R21_ACTIVE[id - 1]);
            assert_eq!(f, r21_ref_feature(&m, id, 3, 3).clamp(-8, 8) as i64);
        }
        m.update(1, &p);
        for id in 1..=5 {
            let row = &m.fit21[(id - 1) * 16..id * 16];
            if R21_ACTIVE[id - 1] {
                assert!(row.iter().any(|&v| v != (0, 0)), "id={id}");
            } else {
                assert!(row.iter().all(|&v| v == (0, 0)), "id={id}");
            }
        }

        // g = 4*(x*y==0) + 2*(u+v>0) + (base_p>=2048) mapping.
        let mut hi = r19_root_model(25, &[]);
        r21_arm_all(&mut hi);
        let _ = r19_root_predict(&mut hi, 2048);
        r21_assert_jobs(&hi, 25, 2048);
        assert!(r21_ref_g(&hi, 3, 3, 2048) == 1);

        let mut uv = r19_root_model(25, &[]);
        r21_arm_all(&mut uv);
        uv.plane[32 * 4 + 3] = 1; // u
        let _ = r19_root_predict(&mut uv, 1000);
        assert_eq!(r21_ref_g(&uv, 3, 3, 1000), 2);
        r21_assert_jobs(&uv, 25, 1000);

        let mut xy0 = r19_root_model(7, &[]); // (0,3), x*y == 0
        for &idx in &[32 * 2 + 2, 32 * 3 + 3, 32 * 2 + 1, 32 * 5 + 1, 32 * 2 + 3] {
            xy0.plane[idx] = 1;
        }
        let _ = r19_root_predict(&mut xy0, 1000);
        assert_eq!(r21_ref_g(&xy0, 0, 3, 1000), 4);
        r21_assert_jobs(&xy0, 7, 1000);

        // Wrong-tap exclusion: R02 taps alone must not emit any enabled other ID.
        let mut ex = r19_root_model(25, &[]);
        ex.plane[32 * 6 + 3] = 5; // only R02-tap l(3,0)
        ex.plane[32 * 3 + 6] = 5; // only R02-tap l(0,3)
        let _ = r19_root_predict(&mut ex, 1000);
        r21_assert_jobs(&ex, 25, 1000);

        // R05 orientation: x>y is +, x==y ties toward negative.
        if R21_ACTIVE[4] {
            let mut gt = r19_root_model(6, &[]); // (2,0), x>y
            gt.plane[32 * 4] = 5; // l(2,0)
            let _ = r19_root_predict(&mut gt, 1000);
            assert_eq!(gt.jobs21[0].1, 8);
            let mut eq = r19_root_model(25, &[]); // (3,3), x==y
            eq.plane[32 * 5 + 3] = 5; // l(2,0)
            let _ = r19_root_predict(&mut eq, 1000);
            assert_eq!(eq.jobs21[0].1, -8);
        }

        // Root flag requires node 0x10004, active, and !scan_ext.
        for &(node, ext, active) in &[
            (0x0001_0004u32, false, true),
            (0x0002u32, false, true),
            (0x0001_0004u32, true, true),
            (0x0001_0004u32, false, false),
        ] {
            let mut g = r19_root_model(25, &[]);
            r21_arm_all(&mut g);
            g.scan_ext = ext;
            g.scan_active = active;
            let _ = g.predict(1000, 7, 4, 4, node, 0, 0);
            if node == 0x0001_0004 && active && !ext {
                assert!(g.n21 > 0);
            } else {
                assert_eq!(g.pos21, 1024);
                assert!(g.jobs21[..g.n21]
                    .iter()
                    .all(|&(i, _)| !((0..5 * 16).contains(&i))));
            }
        }
    }

    #[test]
    fn round21_codec_parity_through_warmup() {
        let configure = |m: &mut Model| {
            *m = r19_root_model(25, &[]);
            r21_arm_all(m);
            m.bit_pos = 32767;
            for id in 1..=5 {
                if R21_ACTIVE[id - 1] {
                    m.fit21[(id - 1) * 16] = (12800, 0);
                }
            }
        };
        let entries: Vec<(u32, i32)> = (0..24)
            .map(|k| {
                let bit = ((k * 5 + k / 3) & 1) as u32;
                let pbase = 512 + ((k * 197) % 3000) as i32;
                (bit, pbase)
            })
            .collect();
        let mut em = Model::new();
        configure(&mut em);
        let mut enc = EncState { enc: BitEncoder::new(), model: em };
        for &(bit, pbase) in &entries {
            enc.code_bit(bit, pbase, 7, 4, 4, 0x0001_0004, 0, 0);
        }
        let trace = enc.model.trace.clone();
        let raw = enc.enc.finish();
        let mut dm = Model::new();
        configure(&mut dm);
        let mut dec = DecState { dec: BitDecoder::new(&raw), model: dm };
        for &(bit, pbase) in &entries {
            assert_eq!(dec.code_bit(pbase, 7, 4, 4, 0x0001_0004, 0, 0), bit);
        }
        assert_eq!(trace, dec.model.trace);
        r21_assert_models_equal(&enc.model, &dec.model);
        assert!(enc.model.bit_pos >= 32768);
        assert!(enc.model.fit21.iter().any(|&(a, b)| a != 0 || b != 0));
        assert!(enc.model.err21.iter().any(|&e| e != 0));
    }

    #[test]
    fn round22_integrated_scaffold_routes_state_and_warmup() {
        let fresh = Model::new();
        assert_eq!(fresh.fit22, [(0i64, 0i64); 400]);
        assert_eq!(fresh.jobs22, [(0usize, 0i64); 25]);
        assert_eq!(fresh.n22, 0);
        assert_eq!(fresh.prev22, [0u8; 1024]);
        assert_eq!(fresh.mom22, [0i32; 6]);
        assert_eq!(fresh.prior22, [0i16; 1024]);
        assert_eq!(fresh.signs22, [0i32; 4]);

        // Root prediction emits integrated spatial/shape/error-plane jobs.
        let (rx, ry) = XY[scan_r(5, 0).saturating_sub(1) as usize];
        let mut m = r19_root_model(5, &[]);
        m.prev22[32 * rx as usize + ry as usize] = 1;
        m.hits20 = 3;
        let p = r19_root_predict(&mut m, 1000);
        assert!(m.n22 > 0 && m.n22 <= 25);
        let g = 4 * u32::from(rx * ry == 0);
        assert!(m.jobs22[..m.n22].iter().any(|&(i, f)| i == g as usize && f == 4));
        for &(i, f) in &m.jobs22[..m.n22] {
            let id = i / 16 + 1;
            assert!((1..=22).contains(&id) || id == 24);
            assert!((-8..=8).contains(&f));
        }
        m.update(1, &p);
        assert!(m.fit22.iter().any(|&(a, b)| a != 0 || b != 0));

        // Warm gate: armed slope trains at 32767 and applies at 32768.
        let idx = g as usize;
        let mut pre = r19_root_model(5, &[]);
        pre.prev22[32 * rx as usize + ry as usize] = 1;
        pre.hits20 = 3;
        pre.fit22[idx] = (12800, 0);
        pre.bit_pos = 32767;
        let pp = r19_root_predict(&mut pre, 1000);
        assert!(pre.n22 > 0);
        assert_eq!(pp.final_p, pre.p20);
        pre.update(1, &pp);
        assert_ne!(pre.fit22[idx], (12800, 0));

        let mut warm = r19_root_model(5, &[]);
        warm.prev22[32 * rx as usize + ry as usize] = 1;
        warm.hits20 = 3;
        warm.fit22[idx] = (12800, 0);
        warm.bit_pos = 32768;
        let pw = r19_root_predict(&mut warm, 1000);
        assert_ne!(pw.final_p, warm.p20);

        // Symbol lifecycle: seed copies old plane, resets slice state; ordinary
        // visit accumulates moments and prior mass; extension writes only prior.
        let mut s = Model::new();
        s.plane[32 * 2 + 3] = 7;
        s.sym_end(3, 0, 0);
        assert_eq!(s.prev22[32 * 2 + 3], 7);
        assert_eq!(s.mom22, [0; 6]);
        assert_eq!(s.prior22, [0; 1024]);
        assert_eq!(s.signs22, [0; 4]);
        s.scan_active = true;
        s.scan_ext = false;
        s.scan_end = 8;
        s.scan_i = 0;
        s.masses14[0] = 8192;
        let r = scan_r(8, 0);
        let (ea, eb) = XY[r.saturating_sub(1) as usize];
        s.sym_end(4, 2, 0);
        assert_eq!(s.mom22[0], 1);
        assert_eq!(s.mom22[3], 1);
        assert_eq!(s.mom22[5], 2);
        assert_eq!(s.prior22[32 * ea as usize + eb as usize], 1024);
        let saved_mom = s.mom22;
        let saved_prior = s.prior22;
        s.scan_ext = true;
        s.sym_end(4, 3, 0);
        assert_eq!(s.mom22, saved_mom);
        assert_eq!(s.prior22, saved_prior);
    }

    #[test]
    fn round23_integrated_scaffold_routes_state_and_warmup() {
        let fresh = Model::new();
        assert_eq!(fresh.fit23, [(0i64, 0i64); 400]);
        assert_eq!(fresh.jobs23, [(0usize, 0i64); 25]);
        assert_eq!(fresh.n23, 0);
        assert_eq!(fresh.res23, [0i32; 5]);
        assert_eq!(fresh.bank23, [0i32; 5]);
        assert_eq!(fresh.rx23, [0u32; 32]);
        assert_eq!(fresh.ry23, [0u32; 32]);
        assert_eq!(fresh.shape23, [0i32; 4]);
        assert_eq!(fresh.count23, 0);
        assert_eq!(fresh.last23, 0);

        // D root feature emits bank 15; update trains fit23 and residual slot.
        let mut m = r19_root_model(9, &[]);
        m.res23 = [1500, -500, 0, 0, 0];
        let p = r19_root_predict(&mut m, 1000);
        assert!(m.n23 > 0);
        assert!(m.jobs23[..m.n23].iter().any(|&(i, f)| i == 15 * 16 && f == 1));
        for &(i, f) in &m.jobs23[..m.n23] {
            let id = i / 16 + 1;
            assert!(matches!(id, 1 | 2 | 5 | 6 | 7 | 11 | 13 | 14 | 15 | 16..=22 | 24));
            assert!((-8..=8).contains(&f));
        }
        let old_res = m.res23;
        m.update(1, &p);
        assert!(m.fit23[15 * 16].0 != 0 || m.fit23[15 * 16].1 != 0);
        assert_ne!(m.res23[0], old_res[0]);

        // Warm gate: armed slope trains at 32767 and applies at 32768.
        let mut pre = r19_root_model(9, &[]);
        pre.res23 = [1500, -500, 0, 0, 0];
        pre.fit23[15 * 16] = (1 << 18, 0);
        pre.bit_pos = 32767;
        let pp = r19_root_predict(&mut pre, 1000);
        assert_eq!(pp.final_p, pre.p20);
        pre.update(1, &pp);
        assert_ne!(pre.fit23[15 * 16], (1 << 18, 0));
        let mut warm = r19_root_model(9, &[]);
        warm.res23 = [1500, -500, 0, 0, 0];
        warm.fit23[15 * 16] = (1 << 18, 0);
        warm.bit_pos = 32768;
        let pw = r19_root_predict(&mut warm, 1000);
        assert_ne!(pw.final_p, warm.p20);

        // Lifecycle visits update rx/ry/shape/count/last; seed snapshots and resets.
        let mut s = Model::new();
        s.scan_active = true;
        s.scan_ext = false;
        s.scan_end = 8;
        s.scan_i = 0;
        s.masses14[0] = 8192;
        s.masses14[1] = 800;
        s.masses14[2] = 400;
        s.masses14[3] = 1600;
        let r = scan_r(8, 0);
        let (ea, eb) = XY[r.saturating_sub(1) as usize];
        s.sym_end(4, 2, 0);
        assert_eq!(s.count23, 1);
        assert_eq!(s.shape23, [1024, 100, 50, 200]);
        assert_eq!(s.last23, 1024);
        assert_ne!(s.rx23[ea as usize] & (1 << eb), 0);
        assert_ne!(s.ry23[eb as usize] & (1 << ea), 0);
        s.res23 = [11, -22, 33, -44, 55];
        s.sym_end(3, 0, 0);
        assert_eq!(s.bank23, [11, -22, 33, -44, 55]);
        assert_eq!(s.res23, [0; 5]);
        assert_eq!(s.count23, 0);
        assert_eq!(s.shape23, [0; 4]);
        assert_eq!(s.last23, 0);
        let (si, sj) = XY[s.scan_end.min(1023) as usize];
        assert_eq!(s.rx23[si as usize], 1 << sj);
        assert_eq!(s.ry23[sj as usize], 1 << si);
    }

    fn r24_root_key(m: &Model, r: u32) -> (u32, usize) {
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let (x, y) = (u32::from(x8), u32::from(y8));
        let mass = scan_mass(&m.plane, x, y);
        let g = 4 * u32::from(x * y == 0) + 2 * u32::from(mass > 0) + u32::from(r >= 64);
        (g, (32 * x + y) as usize)
    }

    fn r24_inner_key(r: u32, node: u32, plane: &[u8; 1024]) -> (u32, usize) {
        let (x8, y8) = XY[r.saturating_sub(1) as usize];
        let (x, y) = (u32::from(x8), u32::from(y8));
        let group = match node {
            2 => 0,
            4 => 1,
            0x104 => 2,
            0x204 => 3,
            _ => 4,
        };
        (
            (2 * group + u32::from(x * y == 0)) as u32,
            (32 * x + y) as usize,
        )
    }

    #[test]
    fn round24_r11_scaffold_root_routing_and_vector() {
        let fresh = Model::new();
        assert_eq!(N_COUNTERS, 32);
        assert_eq!(N_COUNTERS + NEW_COUNTERS + 1 + R13_N_TABLES, 46);
        assert_eq!(N_INPUTS, 59);
        assert_eq!(N_SETS, 573);
        assert_eq!(fresh.fit24, vec![(0i64, 0i64); 400]);
        assert_eq!(fresh.jobs24, [(0usize, 0i64); 25]);
        assert_eq!(fresh.n24, 0);
        assert_eq!(fresh.occ24, vec![0i32; 1024]);
        assert_eq!(fresh.mag24, vec![0i32; 1024]);
        assert_eq!(fresh.sg24, vec![0i32; 1024]);

        // Root routing and exact e15=1024 truncation vector.
        let mut m = r19_root_model(5, &[]);
        let (g, idx) = r24_root_key(&m, 5);
        m.occ24[idx] = -4096;
        m.mag24[idx] = 2048;
        let mut p = r19_root_predict(&mut m, 2048);
        assert_eq!(m.n24, 2);
        assert_eq!(m.jobs24[0], (10 * 16 + g as usize, -4));
        assert_eq!(m.jobs24[1], (11 * 16 + g as usize, 2));
        p.final_p = 3072; // bit=1 => e15=1024
        m.update(1, &p);
        assert_eq!(m.occ24[idx], -2816);
        assert_eq!(m.mag24[idx], 2048);

        // ±8 clipping and warm gate apply.
        let mut clipped = r19_root_model(5, &[]);
        clipped.bit_pos = 32768;
        clipped.occ24[idx] = 20_000;
        clipped.fit24[10 * 16 + g as usize] = (1 << 18, 0);
        let pc = r19_root_predict(&mut clipped, 2048);
        assert_eq!(clipped.n24, 1);
        assert_eq!(clipped.jobs24[0], (10 * 16 + g as usize, 8));
        let mut base = r19_root_model(5, &[]);
        base.bit_pos = 32768;
        base.occ24[idx] = 20_000;
        let pb = r19_root_predict(&mut base, 2048);
        let gain = (4096i64 * (1 << 18) * 8 / (1 + (1 << 25))).clamp(-1024, 1024);
        let d = rounddiv(gain, 2).clamp(-2048, 2048);
        let p0 = i64::from(pb.final_p);
        let want = (p0 + rounddiv(p0 * (4096 - p0) * d, 1 << 24)).clamp(1, 4095) as i32;
        assert_eq!(pc.final_p, want);
        let mut clipped_neg = r19_root_model(5, &[]);
        clipped_neg.occ24[idx] = -20_000;
        r19_root_predict(&mut clipped_neg, 2048);
        assert_eq!(clipped_neg.jobs24[0], (10 * 16 + g as usize, -8));

        // Zero feature and zero route skip jobs; queue resets each prediction.
        let mut zero = r19_root_model(5, &[]);
        r19_root_predict(&mut zero, 2048);
        assert_eq!(zero.n24, 0);
        let mut q = r19_root_model(5, &[]);
        q.occ24[idx] = 4096;
        r19_root_predict(&mut q, 2048);
        assert_eq!(q.n24, 1);
        q.occ24[idx] = 0;
        let pq = r19_root_predict(&mut q, 2048);
        assert_eq!(q.n24, 0);
        let saved_fit = q.fit24.clone();
        q.update(1, &pq);
        assert_eq!(q.fit24, saved_fit);
        let mut boolm = Model::new();
        let pbool = boolm.predict(2048, 7, 0, 2, 0, 0, 0);
        assert_eq!(boolm.n24, 0);
        boolm.update(1, &pbool);
        assert_eq!(boolm.fit24, vec![(0i64, 0i64); 400]);

        // 2^32 halving after training.
        let mut h = r19_root_model(5, &[]);
        let slot = 10 * 16 + g as usize;
        h.occ24[idx] = 20_000;
        let mut ph = r19_root_predict(&mut h, 2048);
        let a0 = (1i64 << 32) - 1000;
        h.fit24[slot] = (a0, 0);
        ph.final_p = 1; // bit=1 => e15=4095, h15=1
        h.update(1, &ph);
        let a1 = a0 + 8 * 4095;
        let b1 = 8i64 * 8 * 1;
        assert!(a1 >= 1 << 32);
        assert_eq!(h.fit24[slot], (a1 / 2, b1 / 2));

        // 32767 queues/trains but does not apply; arrays persist across nsyms=3.
        let mut pre = r19_root_model(5, &[]);
        pre.bit_pos = 32767;
        pre.occ24[idx] = 20_000;
        pre.fit24[slot] = (1 << 18, 0);
        let pre_base = {
            let mut b = r19_root_model(5, &[]);
            b.bit_pos = 32767;
            b.occ24[idx] = 20_000;
            r19_root_predict(&mut b, 2048)
        };
        let pp = r19_root_predict(&mut pre, 2048);
        assert_eq!(pp.final_p, pre_base.final_p);
        assert_eq!(pre.n24, 1);
        pre.update(1, &pp);
        assert_ne!(pre.fit24[slot], (1 << 18, 0));
        pre.mag24[(idx + 1) % 1024] = 456;
        pre.sg24[(idx + 2) % 1024] = 789;
        let saved = (pre.occ24.clone(), pre.mag24.clone(), pre.sg24.clone());
        pre.sym_end(3, 0, 0);
        assert_eq!((pre.occ24.clone(), pre.mag24.clone(), pre.sg24.clone()), saved);
        // Persistence across a scan boundary: next root sees updated occ.
        pre.bit_pos = 0;
        let _ = r19_root_predict(&mut pre, 2048);
        assert_eq!(pre.jobs24[0].1, i64::from((pre.occ24[idx] / 1024).clamp(-8, 8)));
    }

    #[test]
    fn round24_r12_root_mag_routing_clip_and_skip() {
        let mut m = r19_root_model(5, &[]);
        let (g, idx) = r24_root_key(&m, 5);
        // Positive >8 clip, negative < -8 clip, and sub-unit skip.
        for &(seed, want) in &[(20_000, Some(8)), (-20_000, Some(-8)), (1023, None), (-1023, None)] {
            let mut t = r19_root_model(5, &[]);
            t.mag24[idx] = seed;
            r19_root_predict(&mut t, 2048);
            let jobs: Vec<_> = t.jobs24[..t.n24].to_vec();
            match want {
                Some(f) => {
                    assert_eq!(jobs.len(), 1, "seed {seed}");
                    assert_eq!(jobs[0], (11 * 16 + g as usize, f));
                }
                None => assert!(jobs.is_empty(), "seed {seed}"),
            }
        }
        // Exact gain at warm start with clipped root mag feature.
        let mut w = r19_root_model(5, &[]);
        w.bit_pos = 32768;
        w.mag24[idx] = 2048;
        w.fit24[11 * 16 + g as usize] = (1 << 17, 0);
        let pw = r19_root_predict(&mut w, 2048);
        let mut base = r19_root_model(5, &[]);
        base.bit_pos = 32768;
        base.mag24[idx] = 2048;
        let pb = r19_root_predict(&mut base, 2048);
        let gain = (4096i64 * (1 << 17) * 2 / (1 + (1 << 25))).clamp(-1024, 1024);
        let d = rounddiv(gain, 2).clamp(-2048, 2048);
        let p0 = i64::from(pb.final_p);
        let want = (p0 + rounddiv(p0 * (4096 - p0) * d, 1 << 24)).clamp(1, 4095) as i32;
        assert_eq!(pw.final_p, want);
        assert_eq!(m.n24, 0);
    }

    #[test]
    fn round24_r13_inner_occ_routing_update_and_vector() {
        // Inner routing through all node groups, node 4 included.
        for &node in &[2u32, 4, 0x104, 0x204, 0x304] {
            let mut m = r19_root_model(5, &[]);
            let (j, idx) = r24_inner_key(5, node, &m.plane);
            m.occ24[idx] = 4096;
            let p = m.predict(2048, 7, 4, 4, node, 0, 0);
            let jobs: Vec<_> = m.jobs24[..m.n24].to_vec();
            assert!(jobs.contains(&(12 * 16 + j as usize, 4)), "node {node:x}");
            for &(i, f) in &jobs {
                assert!((-8..=8).contains(&f));
                assert!(i >= 12 * 16);
            }
            // Inner update bumps mag24 at the inner coordinate and leaves occ24.
            m.mag24[idx] = 2048;
            let mut p = p;
            p.final_p = 3072; // e15=1024
            m.update(1, &p);
            assert_eq!(m.mag24[idx], 2048 + 1024 - 2048 / 16);
            assert_eq!(m.occ24[idx], 4096);
            // Inner clips feature to ±8 and skips zero.
            let mut clip = r19_root_model(5, &[]);
            clip.occ24[idx] = -20_000;
            clip.predict(2048, 7, 4, 4, node, 0, 0);
            assert_eq!(clip.jobs24[0], (12 * 16 + j as usize, -8));
            let mut zero = r19_root_model(5, &[]);
            zero.occ24[idx] = 1023;
            zero.predict(2048, 7, 4, 4, node, 0, 0);
            assert_eq!(zero.n24, 0);
        }
        // Truncation vector after root update gives inner occ -2.
        let mut m = r19_root_model(5, &[]);
        let (g, idx) = r24_root_key(&m, 5);
        m.occ24[idx] = -4096;
        m.mag24[idx] = 2048;
        let mut p = r19_root_predict(&mut m, 2048);
        p.final_p = 3072;
        m.update(1, &p);
        assert_eq!((m.occ24[idx], m.mag24[idx]), (-2816, 2048));
        let (j, _) = r24_inner_key(5, 4, &m.plane);
        m.predict(2048, 7, 4, 4, 4, 0, 0);
        let jobs: Vec<_> = m.jobs24[..m.n24].to_vec();
        assert!(jobs.contains(&(12 * 16 + j as usize, -2)));
        assert!(jobs.contains(&(13 * 16 + j as usize, 2)));
    }

    #[test]
    fn round24_r14_inner_mag_routing_clip_and_gain() {
        for &node in &[2u32, 4, 0x104, 0x204] {
            let mut m = r19_root_model(5, &[]);
            let (j, idx) = r24_inner_key(5, node, &m.plane);
            for &(seed, want) in &[(20_000, Some(8)), (-20_000, Some(-8)), (1023, None)] {
                let mut t = r19_root_model(5, &[]);
                t.mag24[idx] = seed;
                t.predict(2048, 7, 4, 4, node, 0, 0);
                let jobs: Vec<_> = t.jobs24[..t.n24].to_vec();
                match want {
                    Some(f) => {
                        assert_eq!(jobs.len(), 1, "node {node:x} seed {seed}");
                        assert_eq!(jobs[0], (13 * 16 + j as usize, f));
                    }
                    None => assert!(jobs.is_empty(), "node {node:x} seed {seed}"),
                }
            }
            // Warm gain for inner mag uses ID 14 and the common formula.
            let mut w = r19_root_model(5, &[]);
            w.bit_pos = 32768;
            w.mag24[idx] = 2048;
            w.fit24[13 * 16 + j as usize] = (1 << 17, 0);
            let pw = w.predict(2048, 7, 4, 4, node, 0, 0);
            let mut base = r19_root_model(5, &[]);
            base.bit_pos = 32768;
            base.mag24[idx] = 2048;
            let pb = base.predict(2048, 7, 4, 4, node, 0, 0);
            let gain = (4096i64 * (1 << 17) * 2 / (1 + (1 << 25))).clamp(-1024, 1024);
            let d = rounddiv(gain, 2).clamp(-2048, 2048);
            let p0 = i64::from(pb.final_p);
            let want = (p0 + rounddiv(p0 * (4096 - p0) * d, 1 << 24)).clamp(1, 4095) as i32;
            assert_eq!(pw.final_p, want, "node {node:x}");
        }
    }

    #[test]
    fn round24_roundtrip_encode_decode_routes_and_warm() {
        fn eq24(a: &Model, b: &Model) {
            r19_assert_models_equal(a, b);
            assert_eq!(a.fit24, b.fit24);
            assert_eq!(a.jobs24, b.jobs24);
            assert_eq!(a.n24, b.n24);
            assert_eq!(a.occ24, b.occ24);
            assert_eq!(a.mag24, b.mag24);
            assert_eq!(a.sg24, b.sg24);
        }
        let configure = |m: &mut Model, kind: u32, k: usize| {
            m.scan_active = true;
            m.scan_ext = false;
            m.scan_end = 5;
            m.scan_i = 0;
            m.scan_cursor = 0;
            m.scan_len = 1;
            let loc = if k % 4 == 0 { 0usize } else { 4usize };
            let tok = ((k * 3) & 7) as u16;
            m.scan_list[0] = ((loc as u16) << 3) | tok;
            if kind == 2 {
                m.prev_kind = 0;
            }
        };
        let events: Vec<(u32, i32, u32, u32, u32, u32, u32, u32)> = (0..24usize)
            .map(|k| {
                let bit = ((k * 7 + k / 3) & 1) as u32;
                let pbase = 512 + ((k * 293) % 3000) as i32;
                let (kind, nsym, node) = match k % 3 {
                    0 => (4u32, 4u32, 0x0001_0004u32),
                    1 => (4, 4, if k % 2 == 0 { 4 } else { 2 }),
                    _ => (2, 1, 0),
                };
                let site = 7u32;
                let tag = (k & 3) as u32;
                let shape = 0u32;
                (bit, pbase, site, kind, nsym, node, tag, shape)
            })
            .collect();
        let mut em = Model::new();
        em.bit_pos = 32760;
        let mut enc = EncState { enc: BitEncoder::new(), model: em };
        for (k, &(bit, pbase, site, kind, nsym, node, tag, shape)) in events.iter().enumerate() {
            configure(&mut enc.model, kind, k);
            enc.code_bit(bit, pbase, site, kind, nsym, node, tag, shape);
        }
        let trace = enc.model.trace.clone();
        assert!(enc.model.bit_pos >= 32768);
        assert!(enc.model.fit24.iter().any(|&(a, b)| a != 0 || b != 0));
        assert!(enc.model.occ24.iter().any(|&v| v != 0));
        assert!(enc.model.mag24.iter().any(|&v| v != 0));
        assert!(enc.model.sg24.iter().any(|&v| v != 0));
        let raw = enc.enc.finish();
        let mut dm = Model::new();
        dm.bit_pos = 32760;
        let mut dec = DecState { dec: BitDecoder::new(&raw), model: dm };
        for (k, &(want, pbase, site, kind, nsym, node, tag, shape)) in events.iter().enumerate() {
            configure(&mut dec.model, kind, k);
            let got = dec.code_bit(pbase, site, kind, nsym, node, tag, shape);
            assert_eq!(got, want, "event {k}");
        }
        assert_eq!(trace, dec.model.trace, "round24 traces differ");
        eq24(&enc.model, &dec.model);
    }
}
