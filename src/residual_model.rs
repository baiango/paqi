//! PAQI residual-coefficient models for AV2/Dav2d coefficient streams.
//!
//! These models are designed to be driven from a patched dav2d coefficient
//! reader (or any residual stream with the same causal features). They combine
//! hierarchical backoff context chains with a logistic mixer, separate models
//! for significance and magnitude bits, and raw binary sign bits.
//!
//! The C ABI is intentionally event-level so a decoder can interleave residual
//! coding with the remaining syntax:
//!   paqi_residual_enc_new / paqi_residual_dec_new
//!   paqi_residual_enc_sig / paqi_residual_dec_sig
//!   paqi_residual_enc_mag / paqi_residual_dec_mag
//!   paqi_residual_enc_sign / paqi_residual_dec_sign
//!   paqi_residual_enc_finish / paqi_residual_enc_data / paqi_residual_enc_clear
//!   paqi_residual_dec_free
//!
//! Feature fields follow the offline study in examples/avm_residual_study.rs.

use std::collections::HashMap;
use std::slice;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ResidualContext {
    pub plane: u32,
    pub pos: u32,
    pub c: u32,
    pub eob: u32,
    pub prevnz: u32,
    pub zrun: u32,
    pub prevlvl: u32,
    pub pmask: u32,
    pub rv: u32,
    pub dv: u32,
    pub ps1: u32,
    pub ps2: u32,
    pub nbl_s: u32,
    pub nbt_s: u32,
    pub nbl_l: u32,
    pub nbt_l: u32,
    pub le: u32,
    pub te: u32,
    pub cumnz: u32,
    pub cumabs: u32,
    pub maxlvl: u32,
}

#[derive(Clone, Copy)]
struct Feat {
    plane: u32,
    pos: u32,
    c: u32,
    eob: u32,
    prevnz: u32,
    zrun: u32,
    prevlvl: u32,
    pmask: u32,
    rv: u32,
    dv: u32,
    ps1: u32,
    ps2: u32,
    nbl_s: u32,
    nbt_s: u32,
    le: u32,
    te: u32,
    cumnz: u32,
    cumabs: u32,
    maxlvl: u32,
}

impl From<&ResidualContext> for Feat {
    fn from(c: &ResidualContext) -> Self {
        Self {
            plane: c.plane,
            pos: c.pos,
            c: c.c,
            eob: c.eob,
            prevnz: c.prevnz,
            zrun: c.zrun,
            prevlvl: c.prevlvl,
            pmask: c.pmask,
            rv: c.rv,
            dv: c.dv,
            ps1: c.ps1,
            ps2: c.ps2,
            nbl_s: c.nbl_s,
            nbt_s: c.nbt_s,
            le: c.le,
            te: c.te,
            cumnz: c.cumnz,
            cumabs: c.cumabs,
            maxlvl: c.maxlvl,
        }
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

type KeyFn = fn(&Feat, u32) -> u32;

struct Chain {
    funcs: Vec<KeyFn>,
    tabs: Vec<HashMap<u32, (f64, f64)>>,
    alpha: f64,
    limit: f64,
}

impl Chain {
    fn new(funcs: Vec<KeyFn>, alpha: f64) -> Self {
        let n = funcs.len();
        Self {
            funcs,
            tabs: (0..n).map(|_| HashMap::new()).collect(),
            alpha,
            limit: 127.0,
        }
    }
    fn pred(&self, f: &Feat, node: u32) -> (f64, Vec<u32>) {
        let mut p = 0.5f64;
        let mut keys = Vec::with_capacity(self.funcs.len());
        for (i, func) in self.funcs.iter().enumerate() {
            let k = func(f, node);
            keys.push(k);
            if let Some(&(n1, n)) = self.tabs[i].get(&k) {
                p = (n1 + self.alpha * p) / (n + self.alpha);
            }
        }
        (p.clamp(1e-7, 1.0 - 1e-7), keys)
    }
    fn update(&mut self, keys: &[u32], bit: u32) {
        for (i, &k) in keys.iter().enumerate() {
            let e = self.tabs[i].entry(k).or_insert((0.0, 0.0));
            e.0 += bit as f64;
            e.1 += 1.0;
            if e.1 > self.limit {
                e.0 *= 0.5;
                e.1 *= 0.5;
            }
        }
    }
}

fn k_plane(f: &Feat, n: u32) -> u32 { mix_hash(f.plane, n) }
fn k_plane_pos(f: &Feat, n: u32) -> u32 { mix_hash(f.plane | (f.pos << 2), n) }
fn k_plane_pos_c(f: &Feat, n: u32) -> u32 { mix_hash(f.plane | (f.pos << 2) | (f.c << 12), n) }
fn k_plane_eob_c(f: &Feat, n: u32) -> u32 { mix_hash(f.plane | (f.eob.min(12) << 2) | (f.c << 6), n) }
fn k_plane_c_eob(f: &Feat, n: u32) -> u32 { mix_hash(f.plane | (f.c << 2) | (f.eob.min(12) << 12), n) }
fn k_plane_pos_eob(f: &Feat, n: u32) -> u32 { mix_hash(f.plane | (f.pos << 2) | (f.eob.min(12) << 14), n) }
fn k_pos_eob_state(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(f.cumnz | (f.cumabs.min(15) << 4) | (f.maxlvl << 8), n),
    )
}
fn k_mag_c_eob_state(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.c << 2) | (f.eob.min(12) << 12),
        mix_hash(f.cumnz | (f.cumabs.min(15) << 4) | (f.maxlvl << 8), n),
    )
}
fn k_pos_eob_scan(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(f.ps1.min(7) | (f.ps2.min(7) << 3), n),
    )
}
fn k_pos_eob_raster_comb(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(mix_hash(f.rv.min(7), f.dv.min(7)), mix_hash(f.ps1.min(7), n)),
    )
}
fn k_pos_state2(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(
            f.prevnz | (f.prevlvl.min(7) << 2) | (f.cumnz << 5) | (f.maxlvl << 9),
            mix_hash(f.pmask, n),
        ),
    )
}
fn k_sig_fine_eob(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.eob.min(12) << 2) | (f.c << 6),
        mix_hash(
            f.prevnz | (f.zrun << 2) | (f.pmask << 5) | (f.cumnz << 13) | (f.maxlvl << 17),
            n,
        ),
    )
}
fn k_sig_pos_fine(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.c << 12),
        mix_hash(
            f.eob.min(12)
                | (f.prevnz << 4)
                | (f.zrun << 6)
                | (f.pmask << 9)
                | (f.cumnz << 17)
                | (f.maxlvl << 21),
            n,
        ),
    )
}
fn k_sig_raster_fine(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(
            f.c.min(31)
                | (f.prevnz << 5)
                | (f.zrun << 7)
                | (f.rv.min(3) << 10)
                | (f.dv.min(3) << 12)
                | (f.cumnz << 14),
            n,
        ),
    )
}

struct F64Mixer {
    weights: HashMap<u32, Vec<f64>>,
    lr: f64,
    init: f64,
}

impl F64Mixer {
    fn new(lr: f64, init: f64) -> Self {
        Self {
            weights: HashMap::new(),
            lr,
            init,
        }
    }
    fn bit(&mut self, bit: u32, ps: &[f64], sel: u32) -> f64 {
        let xs: Vec<f64> = ps
            .iter()
            .map(|&p| {
                let q = p.clamp(1e-7, 1.0 - 1e-7);
                (q / (1.0 - q)).ln()
            })
            .collect();
        let w = self
            .weights
            .entry(sel)
            .or_insert_with(|| vec![self.init; xs.len()]);
        let mut dot = 0.0;
        for i in 0..xs.len() {
            dot += w[i] * xs[i];
        }
        let pr = 1.0 / (1.0 + (-dot).exp());
        let err = bit as f64 - pr;
        for i in 0..xs.len() {
            w[i] += self.lr * err * xs[i];
        }
        pr
    }
}

struct Models {
    sig_chains: Vec<Chain>,
    mag_chains: Vec<Chain>,
    sig_mix: F64Mixer,
    mag_mix: F64Mixer,
}

impl Models {
    fn new() -> Self {
        Self {
            sig_chains: vec![
                Chain::new(vec![k_plane, k_plane_pos, k_plane_eob_c], 8.0),
                Chain::new(vec![k_plane, k_plane_pos, k_plane_eob_c, k_sig_fine_eob], 4.0),
                Chain::new(vec![k_plane, k_plane_pos, k_plane_pos_c, k_sig_pos_fine], 8.0),
                Chain::new(
                    vec![k_plane, k_plane_pos, k_plane_eob_c, k_sig_raster_fine],
                    8.0,
                ),
            ],
            mag_chains: vec![
                Chain::new(vec![k_plane, k_plane_pos, k_plane_pos_eob], 2.0),
                Chain::new(
                    vec![k_plane, k_plane_pos, k_plane_pos_eob, k_pos_eob_state],
                    4.0,
                ),
                Chain::new(
                    vec![
                        k_plane,
                        k_plane_pos,
                        k_plane_pos_eob,
                        k_pos_eob_raster_comb,
                        k_pos_eob_scan,
                    ],
                    4.0,
                ),
                Chain::new(vec![k_plane, k_plane_c_eob, k_mag_c_eob_state], 4.0),
                Chain::new(
                    vec![k_plane, k_plane_pos, k_plane_pos_eob, k_pos_state2],
                    4.0,
                ),
            ],
            sig_mix: F64Mixer::new(0.01, 0.5 / 4.0),
            mag_mix: F64Mixer::new(0.01, 0.5 / 5.0),
        }
    }
    fn pred_sig(&mut self, f: &Feat, bit: Option<u32>) -> f64 {
        let mut ps = Vec::with_capacity(self.sig_chains.len());
        let mut keys = Vec::with_capacity(self.sig_chains.len());
        for ch in self.sig_chains.iter() {
            let (p, k) = ch.pred(f, 0);
            ps.push(p);
            keys.push(k);
        }
        let sel = f.plane * 16 + f.pos.min(15);
        let pr = if let Some(bit) = bit {
            self.sig_mix.bit(bit, &ps, sel)
        } else {
            let xs: Vec<f64> = ps.iter().map(|p| (p / (1.0 - p)).ln()).collect();
            let w = self.sig_mix.weights.entry(sel).or_insert_with(|| {
                vec![self.sig_mix.init; xs.len()]
            });
            let mut dot = 0.0;
            for i in 0..xs.len() { dot += w[i] * xs[i]; }
            1.0 / (1.0 + (-dot).exp())
        };
        if let Some(bit) = bit {
            for (ch, k) in self.sig_chains.iter_mut().zip(keys.iter()) {
                ch.update(k, bit);
            }
        }
        pr
    }
    fn pred_mag(&mut self, f: &Feat, node: u32, bit: Option<u32>) -> f64 {
        let mut ps = Vec::with_capacity(self.mag_chains.len());
        let mut keys = Vec::with_capacity(self.mag_chains.len());
        for ch in self.mag_chains.iter() {
            let (p, k) = ch.pred(f, node);
            ps.push(p);
            keys.push(k);
        }
        let sel = f.plane * 16 + f.pos.min(15);
        let pr = if let Some(bit) = bit {
            self.mag_mix.bit(bit, &ps, sel)
        } else {
            let xs: Vec<f64> = ps.iter().map(|p| (p / (1.0 - p)).ln()).collect();
            let w = self.mag_mix.weights.entry(sel).or_insert_with(|| {
                vec![self.mag_mix.init; xs.len()]
            });
            let mut dot = 0.0;
            for i in 0..xs.len() { dot += w[i] * xs[i]; }
            1.0 / (1.0 + (-dot).exp())
        };
        if let Some(bit) = bit {
            for (ch, k) in self.mag_chains.iter_mut().zip(keys.iter()) {
                ch.update(k, bit);
            }
        }
        pr
    }
}

// 12-bit carryless binary arithmetic coder (same design as PAQI's arith.rs).
struct BitEncoder { x1: u32, x2: u32, out: Vec<u8> }
impl BitEncoder {
    fn new() -> Self { Self { x1: 0, x2: 0xffff_ffff, out: Vec::new() } }
    fn encode(&mut self, bit: u32, p12: u32) {
        let p = p12.clamp(1, 4095);
        let range = (self.x2 - self.x1) as u64;
        let xmid = self.x1 + ((range * p as u64) >> 12) as u32;
        if bit != 0 { self.x2 = xmid; } else { self.x1 = xmid + 1; }
        while (self.x1 ^ self.x2) < (1 << 24) {
            self.out.push((self.x2 >> 24) as u8);
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
        }
    }
    fn finish(mut self) -> Vec<u8> {
        for _ in 0..4 { self.out.push((self.x1 >> 24) as u8); self.x1 <<= 8; }
        self.out
    }
}
struct BitDecoder { data: Vec<u8>, pos: usize, x1: u32, x2: u32, x: u32 }
impl BitDecoder {
    fn new(data: &[u8]) -> Self {
        let mut d = Self { data: data.to_vec(), pos: 0, x1: 0, x2: 0xffff_ffff, x: 0 };
        for _ in 0..4 { let b = d.next_byte(); d.x = (d.x << 8) | b as u32; }
        d
    }
    fn next_byte(&mut self) -> u8 {
        if self.pos < self.data.len() { let b = self.data[self.pos]; self.pos += 1; b }
        else { self.pos += 1; 0 }
    }
    fn decode(&mut self, p12: u32) -> u32 {
        let p = p12.clamp(1, 4095);
        let range = (self.x2 - self.x1) as u64;
        let xmid = self.x1 + ((range * p as u64) >> 12) as u32;
        let bit;
        if self.x <= xmid { bit = 1; self.x2 = xmid; } else { bit = 0; self.x1 = xmid + 1; }
        while (self.x1 ^ self.x2) < (1 << 24) {
            self.x1 <<= 8;
            self.x2 = (self.x2 << 8) | 255;
            let b = self.next_byte();
            self.x = (self.x << 8) | b as u32;
        }
        bit
    }
}

fn p12(p: f64) -> u32 {
    ((p.clamp(1e-7, 1.0 - 1e-7) * 4096.0).round() as u32).clamp(1, 4095)
}

pub struct ResidualEnc {
    enc: BitEncoder,
    models: Models,
}
pub struct ResidualDec {
    dec: BitDecoder,
    models: Models,
}

impl ResidualEnc {
    pub fn new() -> Self { Self { enc: BitEncoder::new(), models: Models::new() } }
    pub fn sig(&mut self, bit: u32, ctx: &ResidualContext) {
        let f = Feat::from(ctx);
        let p = self.models.pred_sig(&f, Some(bit));
        self.enc.encode(bit, p12(p));
    }
    pub fn mag(&mut self, bit: u32, bitpos: u32, prefix: u32, ctx: &ResidualContext) {
        let f = Feat::from(ctx);
        let node = (bitpos << 16) | prefix;
        let p = self.models.pred_mag(&f, node, Some(bit));
        self.enc.encode(bit, p12(p));
    }
    pub fn sign(&mut self, bit: u32) {
        self.enc.encode(bit & 1, 2048);
    }
    pub fn finish(self) -> Vec<u8> { self.enc.finish() }
}
impl Default for ResidualEnc { fn default() -> Self { Self::new() } }

impl ResidualDec {
    pub fn new(data: &[u8]) -> Self { Self { dec: BitDecoder::new(data), models: Models::new() } }
    pub fn sig(&mut self, ctx: &ResidualContext) -> u32 {
        let f = Feat::from(ctx);
        let p = self.models.pred_sig(&f, None);
        let bit = self.dec.decode(p12(p));
        self.models.pred_sig(&f, Some(bit));
        bit
    }
    pub fn mag(&mut self, bitpos: u32, prefix: u32, ctx: &ResidualContext) -> u32 {
        let f = Feat::from(ctx);
        let node = (bitpos << 16) | prefix;
        let p = self.models.pred_mag(&f, node, None);
        let bit = self.dec.decode(p12(p));
        self.models.pred_mag(&f, node, Some(bit));
        bit
    }
    pub fn sign(&mut self) -> u32 { self.dec.decode(2048) }
}

// ---- C ABI ----

#[no_mangle]
pub extern "C" fn paqi_residual_enc_new() -> *mut ResidualEnc {
    Box::into_raw(Box::new(ResidualEnc::new()))
}
#[no_mangle]
pub extern "C" fn paqi_residual_dec_new(data: *const u8, len: usize) -> *mut ResidualDec {
    let s = if data.is_null() || len == 0 { &[][..] } else { unsafe { slice::from_raw_parts(data, len) } };
    Box::into_raw(Box::new(ResidualDec::new(s)))
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_enc_sig(st: *mut ResidualEnc, bit: i32, ctx: *const ResidualContext) {
    if st.is_null() || ctx.is_null() { return; }
    (*st).sig((bit != 0) as u32, &*ctx);
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_dec_sig(st: *mut ResidualDec, ctx: *const ResidualContext) -> i32 {
    if st.is_null() || ctx.is_null() { return 0; }
    (*st).sig(&*ctx) as i32
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_enc_mag(
    st: *mut ResidualEnc, bit: i32, bitpos: u32, prefix: u32, ctx: *const ResidualContext,
) {
    if st.is_null() || ctx.is_null() { return; }
    (*st).mag((bit != 0) as u32, bitpos, prefix, &*ctx);
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_dec_mag(
    st: *mut ResidualDec, bitpos: u32, prefix: u32, ctx: *const ResidualContext,
) -> i32 {
    if st.is_null() || ctx.is_null() { return 0; }
    (*st).mag(bitpos, prefix, &*ctx) as i32
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_enc_sign(st: *mut ResidualEnc, bit: i32) {
    if !st.is_null() { (*st).sign((bit != 0) as u32); }
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_dec_sign(st: *mut ResidualDec) -> i32 {
    if st.is_null() { 0 } else { (*st).sign() as i32 }
}
thread_local! {
    static LAST_RESIDUAL_OUT: std::cell::RefCell<Option<Vec<u8>>> = const { std::cell::RefCell::new(None) };
}
#[no_mangle]
pub extern "C" fn paqi_residual_enc_finish(st: *mut ResidualEnc) -> usize {
    if st.is_null() { return 0; }
    let state = unsafe { Box::from_raw(st) };
    let out = state.finish();
    let n = out.len();
    LAST_RESIDUAL_OUT.with(|c| *c.borrow_mut() = Some(out));
    n
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_enc_data(dst: *mut u8, cap: usize) -> usize {
    LAST_RESIDUAL_OUT.with(|c| {
        if let Some(v) = c.borrow().as_ref() {
            let n = v.len();
            if !dst.is_null() && cap >= n { std::ptr::copy_nonoverlapping(v.as_ptr(), dst, n); }
            n
        } else { 0 }
    })
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_enc_clear() {
    LAST_RESIDUAL_OUT.with(|c| { c.borrow_mut().take(); });
}
#[no_mangle]
pub unsafe extern "C" fn paqi_residual_dec_free(st: *mut ResidualDec) {
    if !st.is_null() { drop(Box::from_raw(st)); }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn residual_event_roundtrip() {
        let mut ctxs = Vec::new();
        let mut seed = 0x1234_5678u64;
        let mut rnd = || { seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1); (seed >> 33) as u32 };
        for i in 0..2000u32 {
            ctxs.push(ResidualContext {
                plane: rnd() % 3,
                pos: rnd() % 32,
                c: i % 16,
                eob: 1 + rnd() % 8,
                prevnz: rnd() % 3,
                zrun: rnd() % 4,
                prevlvl: rnd() % 8,
                pmask: rnd() & 0xff,
                rv: rnd() % 4,
                dv: rnd() % 4,
                ps1: rnd() % 4,
                ps2: rnd() % 4,
                nbl_s: rnd() % 2,
                nbt_s: rnd() % 2,
                nbl_l: rnd() % 4,
                nbt_l: rnd() % 4,
                le: rnd() % 8,
                te: rnd() % 8,
                cumnz: rnd() % 8,
                cumabs: rnd() % 8,
                maxlvl: rnd() % 8,
            });
        }
        let bits_sig: Vec<u32> = (0..ctxs.len()).map(|_| rnd() & 1).collect();
        let bits_mag: Vec<u32> = (0..ctxs.len() * 6).map(|_| rnd() & 1).collect();
        let bits_sign: Vec<u32> = (0..ctxs.len()).map(|_| rnd() & 1).collect();

        let mut enc = ResidualEnc::new();
        for i in 0..ctxs.len() {
            enc.sig(bits_sig[i], &ctxs[i]);
            let mut prefix = 0;
            for b in (0..6u32).rev() {
                let bit = bits_mag[i * 6 + (5 - b) as usize];
                enc.mag(bit, b, prefix, &ctxs[i]);
                prefix = (prefix << 1) | bit;
            }
            enc.sign(bits_sign[i]);
        }
        let bytes = enc.finish();
        let mut dec = ResidualDec::new(&bytes);
        for i in 0..ctxs.len() {
            assert_eq!(dec.sig(&ctxs[i]), bits_sig[i], "sig {i}");
            let mut prefix = 0;
            for b in (0..6u32).rev() {
                let got = dec.mag(b, prefix, &ctxs[i]);
                let want = bits_mag[i * 6 + (5 - b) as usize];
                assert_eq!(got, want, "mag {i} bit {b}");
                prefix = (prefix << 1) | got;
            }
            assert_eq!(dec.sign(), bits_sign[i], "sign {i}");
        }
    }
}
