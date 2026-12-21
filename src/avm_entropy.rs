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
const CTX_LIMIT: u32 = 31;
const N_COUNTERS: usize = 7;
const N_INPUTS: usize = N_COUNTERS + 1;
const N_SETS: usize = 256;
const LR_SHIFT: u32 = 12;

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
        for _ in 0..4 {
            self.out.push((self.x1 >> 24) as u8);
            self.x1 <<= 8;
        }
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

struct Model {
    hist: u32,
    counts: [CounterTable; N_COUNTERS],
    weights: Vec<i32>,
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
        ];
        let mut weights = vec![0i32; N_SETS * N_INPUTS];
        for s in 0..N_SETS {
            weights[s * N_INPUTS] = 1 << 16;
        }
        Self { hist: 0, counts, weights }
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
    ) -> (i32, usize, [usize; N_COUNTERS], [i32; N_INPUTS]) {
        let x0 = stretch(pbase12);
        let h16 = self.hist & 0xffff;
        let pb = p_bucket(pbase12);
        let k1 = mix_hash(site, h16);
        let k2 = mix_hash(tag, h16);
        let k3 = mix_hash(mix_hash(kind, nsym), mix_hash(node, pb));
        let k4 = mix_hash(tag, node);
        let k5 = mix_hash(mix_hash(site, tag), pb);
        let k6 = mix_hash(site, self.hist & 0xffffff);
        let k7 = mix_hash(site, self.hist);
        let keys = [k1, k2, k3, k4, k5, k6, k7];
        let mut idxs = [0usize; N_COUNTERS];
        let mut inputs = [0i32; N_INPUTS];
        inputs[0] = x0;
        for i in 0..N_COUNTERS {
            let idx = (keys[i] as usize) & self.counts[i].mask();
            idxs[i] = idx;
            inputs[i + 1] = stretch(self.counts[i].p_premasked(idx));
        }
        let sel = (mix_hash(mix_hash(kind, nsym), node) as usize) & (N_SETS - 1);
        let base = sel * N_INPUTS;
        let mut dot: i64 = 0;
        for i in 0..N_INPUTS {
            dot += (self.weights[base + i] as i64) * (inputs[i] as i64);
        }
        let pr = squash((dot >> 16) as i32).clamp(1, 4095);
        (pr, sel, idxs, inputs)
    }

    #[inline]
    fn update(
        &mut self,
        bit: u32,
        pr: i32,
        sel: usize,
        idxs: [usize; N_COUNTERS],
        inputs: [i32; N_INPUTS],
    ) {
        let err = (bit as i32) * 4096 - pr;
        let base = sel * N_INPUTS;
        for i in 0..N_INPUTS {
            let d = (err * inputs[i]) >> LR_SHIFT;
            self.weights[base + i] =
                (self.weights[base + i] + d).clamp(-(1 << 22), 1 << 22);
        }
        for i in 0..N_COUNTERS {
            self.counts[i].update_premasked(idxs[i], bit);
        }
        self.hist = (self.hist << 1) | bit;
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
    ) {
        let (pr, sel, idxs, inputs) =
            self.model.predict(pbase, site, kind, nsym, node, tag);
        self.enc.encode(bit, pr as u32);
        self.model.update(bit, pr, sel, idxs, inputs);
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
    ) -> u32 {
        let (pr, sel, idxs, inputs) =
            self.model.predict(pbase, site, kind, nsym, node, tag);
        let bit = self.dec.decode(pr as u32);
        self.model.update(bit, pr, sel, idxs, inputs);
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

fn enc_cdf_impl(st: &mut EncState, symb: u32, icdf: &[u16], nsyms: usize, site: u32) {
    let mut w = [0u32; 16];
    cdf_probs(icdf, nsyms, &mut w);
    let tag = cdf_tag(icdf, nsyms);
    let mut lo = 0usize;
    let mut hi = nsyms;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let p1 = cdf_node_prob(&w, lo, hi, mid);
        let bit = if symb as usize >= mid { 1 } else { 0 };
        let node = ((lo as u32) << 8) | hi as u32;
        st.code_bit(bit, p1, site, 4, nsyms as u32, node, tag);
        if bit != 0 { lo = mid; } else { hi = mid; }
    }
}

fn dec_cdf_impl(st: &mut DecState, icdf: &[u16], nsyms: usize, site: u32) -> u32 {
    let mut w = [0u32; 16];
    cdf_probs(icdf, nsyms, &mut w);
    let tag = cdf_tag(icdf, nsyms);
    let mut lo = 0usize;
    let mut hi = nsyms;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        let p1 = cdf_node_prob(&w, lo, hi, mid);
        let node = ((lo as u32) << 8) | hi as u32;
        let bit = st.code_bit(p1, site, 4, nsyms as u32, node, tag);
        if bit != 0 { lo = mid; } else { hi = mid; }
    }
    lo as u32
}

fn enc_literal_impl(st: &mut EncState, value: u32, bits: i32, site: u32) {
    let bits = bits.max(0).min(24) as u32;
    for k in (0..bits).rev() {
        let bit = (value >> k) & 1;
        st.code_bit(bit, 2048, site, 2, bits, k, 0);
    }
}

fn dec_literal_impl(st: &mut DecState, bits: i32, site: u32) -> u32 {
    let bits = bits.max(0).min(24) as u32;
    let mut v = 0u32;
    for k in (0..bits).rev() {
        let bit = st.code_bit(2048, site, 2, bits, k, 0);
        v = (v << 1) | bit;
    }
    v
}

fn enc_unary_impl(st: &mut EncState, value: u32, max_bits: i32, site: u32) {
    let max_bits = max_bits.max(0).min(24) as u32;
    let nbits = if value < max_bits { value + 1 } else { max_bits };
    for k in 0..nbits {
        let bit = if value < max_bits && k == value { 1 } else { 0 };
        st.code_bit(bit, 2048, site, 3, max_bits, k, 0);
    }
}

fn dec_unary_impl(st: &mut DecState, max_bits: i32, site: u32) -> u32 {
    let max_bits = max_bits.max(0).min(24) as u32;
    let mut k = 0u32;
    while k < max_bits {
        let bit = st.code_bit(2048, site, 3, max_bits, k, 0);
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
    st.code_bit((bit != 0) as u32, 2048, site, 1, 1, 0, 0);
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_enc_bool(st: *mut EncState, bit: i32, p12: i32, site: u32) {
    let st = &mut *st;
    st.code_bit((bit != 0) as u32, p12.clamp(1, 4095), site, 0, 2, 0, 0);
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
    st.code_bit(2048, site, 1, 1, 0, 0) as i32
}

#[no_mangle]
pub unsafe extern "C" fn paqi_avm_dec_bool(st: *mut DecState, p12: i32, site: u32) -> i32 {
    let st = &mut *st;
    st.code_bit(p12.clamp(1, 4095), site, 0, 2, 0, 0) as i32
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
    #[test]
    fn roundtrip_events() {
        let mut seed = 1u64;
        let mut ev = Vec::new();
        for _ in 0..500 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let kind = (seed >> 33) % 3;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let site = ((seed >> 33) % 20) as u32;
            if kind == 0 {
                let ns = 2 + ((seed >> 40) % 4) as usize;
                let mut ic = [0u16; 16];
                let mut prev = 32768u32;
                for i in 0..ns {
                    let p = 1000 + ((seed >> (i * 5)) & 0xff) as u32 * 20;
                    prev = prev.saturating_sub(p);
                    ic[i] = prev.min(32767) as u16;
                }
                ic[ns - 1] = 0;
                let symb = ((seed >> 48) as usize) % ns;
                ev.push((0usize, symb, ns as u32, site, ic));
            } else if kind == 1 {
                let bits = 1 + ((seed >> 44) % 7) as u32;
                let val = ((seed >> 20) as u32) & ((1 << bits) - 1);
                ev.push((1, val as usize, bits, site, [0u16; 16]));
            } else {
                let maxb = 1 + ((seed >> 44) % 5) as u32;
                let val = ((seed >> 20) as u32) % (maxb + 1);
                ev.push((2, val as usize, maxb, site, [0u16; 16]));
            }
        }
        let mut enc_state = EncState { enc: BitEncoder::new(), model: Model::new() };
        for e in &ev {
            match e.0 {
                0 => enc_cdf_impl(
                    &mut enc_state,
                    e.1 as u32,
                    &e.4[..e.2 as usize],
                    e.2 as usize,
                    e.3,
                ),
                1 => enc_literal_impl(&mut enc_state, e.1 as u32, e.2 as i32, e.3),
                _ => enc_unary_impl(&mut enc_state, e.1 as u32, e.2 as i32, e.3),
            }
        }
        let bytes = enc_state.enc.finish();
        let mut dec_state = DecState { dec: BitDecoder::new(&bytes), model: Model::new() };
        for (idx, e) in ev.iter().enumerate() {
            let got = match e.0 {
                0 => dec_cdf_impl(&mut dec_state, &e.4[..e.2 as usize], e.2 as usize, e.3) as usize,
                1 => dec_literal_impl(&mut dec_state, e.2 as i32, e.3) as usize,
                _ => dec_unary_impl(&mut dec_state, e.2 as i32, e.3) as usize,
            };
            assert_eq!(got, e.1, "event {idx} kind {}", e.0);
        }
    }
}
