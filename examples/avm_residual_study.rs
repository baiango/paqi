//! Offline study: how predictable are AVM's quantised residual coefficients
//! (dqcoeff) with PAQI-style context models?
//!
//! Input is the binary dump written by the avm-fast decoder hook
//! (`AVM_RESIDUAL_DUMP=residual.bin avmdec ...`) with magic "AVMRES1".
//! The study focuses on 32x32 DCT_DCT transform blocks (the dominant block
//! geometry in the q210 still) and measures the residual coefficient stream in
//! AVM's causal reverse-scan order: EOB is known, coefficients are visited from
//! EOB-1 down to 0 (EOB-1 is implied nonzero), and only already-decoded
//! higher-scan/all-neighbour data is used as context.
//!
//! The PAQI mixed model uses hierarchical backoff context chains and a logistic
//! mixer: each chain backs a fine context off to progressively coarser ones,
//! then the mixer combines chains over frequency, EOB, causal in-block
//! higher-scan coefficients/stats, co-located neighbour-block coefficients and
//! EOB/pattern state.
//!
//! Run: cargo run --release --example avm_residual_study -- residual.bin

use std::collections::HashMap;
use std::time::Instant;

use paqi::counter::CounterTable;

const TX: usize = 32;

struct Block {
    plane: usize,
    w: usize,
    h: usize,
    tx_type: u16,
    eob: usize,
    x: usize,
    y: usize,
    nz: usize,
    vals: Vec<i32>,
}

fn read_u16(d: &[u8], p: usize) -> u16 {
    u16::from_le_bytes([d[p], d[p + 1]])
}

fn gcd_i32(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}

fn parse(path: &str) -> Vec<Block> {
    let d = std::fs::read(path).expect("read residual dump");
    assert!(d.starts_with(b"AVMRES1\0"), "bad magic");
    let mut off = 12usize;
    let mut out = Vec::new();
    while off < d.len() {
        let plane = d[off] as usize;
        let w = d[off + 1] as usize;
        let h = d[off + 2] as usize;
        let tx_type = read_u16(&d, off + 4);
        let eob = read_u16(&d, off + 6) as usize;
        let x = u32::from_le_bytes(d[off + 8..off + 12].try_into().unwrap()) as usize;
        let y = u32::from_le_bytes(d[off + 12..off + 16].try_into().unwrap()) as usize;
        let nz = u32::from_le_bytes(d[off + 16..off + 20].try_into().unwrap()) as usize;
        let n = u32::from_le_bytes(d[off + 20..off + 24].try_into().unwrap()) as usize;
        off += 24;
        let mut vals = Vec::with_capacity(n);
        for i in 0..n {
            let p = off + i * 4;
            vals.push(i32::from_le_bytes(d[p..p + 4].try_into().unwrap()));
        }
        off += n * 4;
        out.push(Block {
            plane,
            w,
            h,
            tx_type,
            eob,
            x,
            y,
            nz,
            vals,
        });
    }
    out
}

fn diag_scan() -> ([u16; TX * TX], [u16; TX * TX]) {
    let mut scan = [0u16; TX * TX];
    let mut inv = [0u16; TX * TX];
    let mut k = 0usize;
    for s in 0..(2 * TX - 1) {
        let lo = (s + 1).saturating_sub(TX);
        let hi = s.min(TX - 1);
        for r in (lo..=hi).rev() {
            let c = s - r;
            let pos = r * TX + c;
            scan[k] = pos as u16;
            inv[pos] = k as u16;
            k += 1;
        }
    }
    (scan, inv)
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
    nbl_l: u32,
    nbt_l: u32,
    le: u32,
    te: u32,
    cumnz: u32,
    cumabs: u32,
    maxlvl: u32,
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

// ---- context key functions ----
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
fn k_pos_eob_raster_scan(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(
            mix_hash(f.rv.min(7) | (f.dv.min(7) << 3) | (f.ps1.min(7) << 6), n),
            0,
        ),
    )
}
fn k_pos_eob_raster(f: &Feat, n: u32) -> u32 {
    mix_hash(
        f.plane | (f.pos << 2) | (f.eob.min(12) << 14),
        mix_hash(f.rv.min(7) | (f.dv.min(7) << 3) | (f.ps1.min(7) << 6), n),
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
            f.prevnz
                | (f.zrun << 2)
                | (f.pmask << 5)
                | (f.cumnz << 13)
                | (f.maxlvl << 17),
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
        let prob = if bit != 0 { pr } else { 1.0 - pr };
        let bits = -prob.clamp(1e-9, 1.0 - 1e-9).log2();
        let err = bit as f64 - pr;
        for i in 0..xs.len() {
            w[i] += self.lr * err * xs[i];
        }
        bits
    }
}

struct SingleModel {
    table: CounterTable,
}

impl SingleModel {
    fn new() -> Self {
        Self {
            table: CounterTable::with_limit(20, 15),
        }
    }
    fn bit(&mut self, bit: u32, key: u32) -> f64 {
        let idx = (key as usize) & self.table.mask();
        let p = self.table.p_premasked(idx) as f64 / 4096.0;
        let prob = if bit != 0 { p } else { 1.0 - p };
        let bits = -prob.clamp(1e-9, 1.0).log2();
        self.table.update_premasked(idx, bit);
        bits
    }
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "residual.bin".to_string());
    let t0 = Instant::now();
    let blocks = parse(&path);
    let (scan, inv) = diag_scan();
    let scan_usize: Vec<usize> = scan.iter().map(|&v| v as usize).collect();
    let inv_usize: Vec<usize> = inv.iter().map(|&v| v as usize).collect();

    let mut plane_gcd = [0i32; 3];
    for b in &blocks {
        for &v in &b.vals {
            if v != 0 {
                plane_gcd[b.plane] = gcd_i32(plane_gcd[b.plane], v.abs());
            }
        }
    }
    let step = [
        plane_gcd[0].max(1),
        plane_gcd[1].max(1),
        plane_gcd[2].max(1),
    ];

    let mut all_blocks = 0usize;
    let mut all_nz = 0usize;
    let mut sel_blocks = 0usize;
    let mut active_blocks = 0usize;
    let mut slots = 0usize;
    let mut active_slots = 0usize;
    let mut nz_coeffs = 0usize;

    let mut base_zero_sig = SingleModel::new();
    let mut base_zero_mag = SingleModel::new();
    let mut base_freq_sig = SingleModel::new();
    let mut base_freq_mag = SingleModel::new();
    let mut bits_zero = [0f64; 2];
    let mut bits_freq = [0f64; 2];

    let mut sig_chains = vec![
        Chain::new(vec![k_plane, k_plane_pos, k_plane_eob_c], 8.0),
        Chain::new(
            vec![k_plane, k_plane_pos, k_plane_eob_c, k_sig_fine_eob],
            4.0,
        ),
        Chain::new(
            vec![k_plane, k_plane_pos, k_plane_pos_c, k_sig_pos_fine],
            8.0,
        ),
        Chain::new(
            vec![k_plane, k_plane_pos, k_plane_eob_c, k_sig_raster_fine],
            8.0,
        ),
    ];
    let mut mag_chains = vec![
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
        Chain::new(
            vec![k_plane, k_plane_c_eob, k_mag_c_eob_state],
            4.0,
        ),
        Chain::new(
            vec![k_plane, k_plane_pos, k_plane_pos_eob, k_pos_state2],
            4.0,
        ),
    ];
    let mut sig_mix = F64Mixer::new(0.01, 0.5 / 4.0);
    let mut mag_mix = F64Mixer::new(0.01, 0.5 / 5.0);
    let mut paqi_bits = [0f64; 2];

    let mut support_actual = 0usize;
    let mut support_pred = 0usize;
    let mut support_hit = 0usize;
    let mut support_total = 0usize;

    let mut seen: HashMap<(usize, usize, usize), usize> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        all_blocks += 1;
        all_nz += b.nz;
        if !(b.w == TX && b.h == TX && b.tx_type == 0) {
            continue;
        }
        sel_blocks += 1;
        let left_idx = if b.x >= TX {
            seen.get(&(b.plane, b.x - TX, b.y)).copied()
        } else {
            None
        };
        let top_idx = if b.y >= TX {
            seen.get(&(b.plane, b.x, b.y - TX)).copied()
        } else {
            None
        };
        if b.eob > 0 {
            active_blocks += 1;
            slots += b.eob;
            active_slots += b.eob - 1;
            let left = left_idx.map(|i| &blocks[i]);
            let top = top_idx.map(|i| &blocks[i]);
            let le = left.map(|q| q.nz.min(8) as u32).unwrap_or(0);
            let te = top.map(|q| q.nz.min(8) as u32).unwrap_or(0);
            let mut cum_nz = 0u32;
            let mut cum_abs = 0u32;
            let mut max_lvl = 0u32;
            let mut pmask = 0u32;
            let mut zrun = 0u32;
            for c in (0..b.eob).rev() {
                let is_last = c + 1 == b.eob;
                let pos = scan_usize[c];
                let r = pos / TX;
                let col = pos % TX;
                let val = b.vals[pos];
                let sig = (val != 0) as u32;
                if left.is_some() || top.is_some() {
                    let l = left.map_or(false, |q| q.vals[pos] != 0);
                    let t = top.map_or(false, |q| q.vals[pos] != 0);
                    let pred = (l || t) as usize;
                    support_total += 1;
                    support_actual += sig as usize;
                    support_pred += pred;
                    support_hit += (pred != 0 && sig != 0) as usize;
                }
                let st = step[b.plane];
                let at = |rr: isize, cc: isize| -> i32 {
                    if rr < 0 || cc < 0 || rr >= TX as isize || cc >= TX as isize {
                        return 0;
                    }
                    let pp = rr as usize * TX + cc as usize;
                    if inv_usize[pp] <= c {
                        0
                    } else {
                        b.vals[pp]
                    }
                };
                let rv_raw = at(r as isize, col as isize + 1);
                let dv_raw = at(r as isize + 1, col as isize);
                let ps1_raw = if c + 1 < b.eob { b.vals[scan_usize[c + 1]] } else { 0 };
                let ps2_raw = if c + 2 < b.eob { b.vals[scan_usize[c + 2]] } else { 0 };
                let nbl = left.map_or(0, |q| q.vals[pos]);
                let nbt = top.map_or(0, |q| q.vals[pos]);
                let feat = Feat {
                    plane: b.plane as u32,
                    pos: pos as u32,
                    c: c as u32,
                    eob: b.eob as u32,
                    prevnz: if c + 1 < b.eob { sig_of(ps1_raw) } else { 2 },
                    zrun: zrun.min(7),
                    prevlvl: (ps1_raw.abs() / st) as u32,
                    pmask: pmask & 0xff,
                    rv: (rv_raw.abs() / st) as u32,
                    dv: (dv_raw.abs() / st) as u32,
                    ps1: (ps1_raw.abs() / st) as u32,
                    ps2: (ps2_raw.abs() / st) as u32,
                    nbl_s: (nbl != 0) as u32,
                    nbt_s: (nbt != 0) as u32,
                    nbl_l: (nbl.abs() / st) as u32,
                    nbt_l: (nbt.abs() / st) as u32,
                    le,
                    te,
                    cumnz: cum_nz.min(15),
                    cumabs: (cum_abs / 2).min(15),
                    maxlvl: max_lvl.min(15),
                };
                if !is_last {
                    let fq = feat.plane | (feat.pos << 2) | (feat.eob.min(15) << 16);
                    bits_zero[0] += base_zero_sig.bit(sig, feat.plane | (feat.pos << 2));
                    bits_freq[0] += base_freq_sig.bit(sig, fq | (feat.c.min(16) << 24));
                    let node = 0u32;
                    let mut ps = Vec::with_capacity(sig_chains.len());
                    let mut keys = Vec::with_capacity(sig_chains.len());
                    for ch in sig_chains.iter() {
                        let (p, k) = ch.pred(&feat, node);
                        ps.push(p);
                        keys.push(k);
                    }
                    let sel = feat.plane * 16 + feat.pos.min(15);
                    paqi_bits[0] += sig_mix.bit(sig, &ps, sel);
                    for (ch, k) in sig_chains.iter_mut().zip(keys.iter()) {
                        ch.update(k, sig);
                    }
                }
                if val != 0 {
                    nz_coeffs += 1;
                    let level = (val.unsigned_abs() / step[b.plane].unsigned_abs()) as u32;
                    assert!(level < 64, "level too large: {level}");
                    let sfq = feat.plane | (feat.pos << 2);
                    let mut prefix = 0u32;
                    for bitpos in (0..6u32).rev() {
                        let bit = (level >> bitpos) & 1;
                        let node = (bitpos << 16) | prefix;
                        let mag_key = mix_hash(sfq, node);
                        bits_zero[1] += base_zero_mag.bit(bit, mix_hash(feat.plane, node));
                        bits_freq[1] += base_freq_mag.bit(bit, mag_key);
                        let mut ps = Vec::with_capacity(mag_chains.len());
                        let mut keys = Vec::with_capacity(mag_chains.len());
                        for ch in mag_chains.iter() {
                            let (p, k) = ch.pred(&feat, node);
                            ps.push(p);
                            keys.push(k);
                        }
                        let sel = feat.plane * 16 + feat.pos.min(15);
                        paqi_bits[1] += mag_mix.bit(bit, &ps, sel);
                        for (ch, k) in mag_chains.iter_mut().zip(keys.iter()) {
                            ch.update(k, bit);
                        }
                        prefix = (prefix << 1) | bit;
                    }
                    cum_nz += 1;
                    let lvl = (val.unsigned_abs() / step[b.plane].unsigned_abs()) as u32;
                    cum_abs += lvl;
                    max_lvl = max_lvl.max(lvl);
                    zrun = 0;
                    pmask = ((pmask << 1) | 1) & 0xffff;
                } else {
                    zrun += 1;
                    pmask = (pmask << 1) & 0xffff;
                }
                let _ = k_pos_eob_raster;
            }
        }
        seen.insert((b.plane, b.x, b.y), bi);
    }
    eprintln!("parsed in {:.2}s", t0.elapsed().as_secs_f64());

    let sign_bits = nz_coeffs as f64;
    let zero_total = bits_zero[0] + bits_zero[1] + sign_bits;
    let freq_total = bits_freq[0] + bits_freq[1] + sign_bits;
    let paqi_total = paqi_bits[0] + paqi_bits[1] + sign_bits;

    println!("AVM quantised residual (dqcoeff) offline study (reverse causal scan)");
    println!(
        "blocks     {} total, {} 32x32 DCT_DCT ({} active, eob sum {}, {} coded significance slots)",
        all_blocks, sel_blocks, active_blocks, slots, active_slots
    );
    println!(
        "coeffs     {} nonzero overall; {} nonzero in studied 32x32 blocks ({} sign bits)",
        all_nz, nz_coeffs, nz_coeffs
    );
    let prec = support_hit as f64 / support_pred.max(1) as f64;
    let rec = support_hit as f64 / support_actual.max(1) as f64;
    println!(
        "support    neighbour prediction on {} slots: precision {:.3}, recall {:.3} ({} hits / {} predicted / {} actual)",
        support_total, prec, rec, support_hit, support_pred, support_actual
    );
    println!("significance bits: zero/static {:8.1}  freq-context {:8.1}  PAQI mixed {:8.1}  (bytes {:8.1} / {:8.1} / {:8.1})",
        bits_zero[0], bits_freq[0], paqi_bits[0], bits_zero[0]/8.0, bits_freq[0]/8.0, paqi_bits[0]/8.0);
    println!("magnitude    bits: zero/static {:8.1}  freq-context {:8.1}  PAQI mixed {:8.1}  (bytes {:8.1} / {:8.1} / {:8.1})",
        bits_zero[1], bits_freq[1], paqi_bits[1], bits_zero[1]/8.0, bits_freq[1]/8.0, paqi_bits[1]/8.0);
    println!("sign         bits: raw bypass {:8.1}  (bytes {:8.1})", sign_bits, sign_bits/8.0);
    println!("total        bits: zero/static {:8.1}  freq-context {:8.1}  PAQI mixed {:8.1}  (bytes {:8.1} / {:8.1} / {:8.1})",
        zero_total, freq_total, paqi_total, zero_total/8.0, freq_total/8.0, paqi_total/8.0);
    println!("PAQI gain    {:.1} bytes vs zero/static, {:.1} bytes vs freq-context",
        (zero_total-paqi_total)/8.0, (freq_total-paqi_total)/8.0);
}

fn sig_of(v: i32) -> u32 {
    (v != 0) as u32
}
