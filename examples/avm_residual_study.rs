//! Offline study: how predictable are AVM's quantised residual coefficients
//! (dqcoeff) with PAQI-style context models?
//!
//! Input is the binary dump written by the avm-fast decoder hook
//! (`AVM_RESIDUAL_DUMP=residual.bin avmdec ...`) with magic "AVMRES1".
//! The study focuses on 32x32 DCT_DCT transform blocks (the dominant block
//! geometry in the q210 still) and measures the residual coefficient stream:
//! EOB-given significance, sign, and magnitude bits.
//!
//! Run: cargo run --release --example avm_residual_study -- residual.bin

use std::collections::HashMap;
use std::time::Instant;

use paqi::counter::CounterTable;
use paqi::tables::{squash, stretch};

const TX: usize = 32;
const NBITS_MAG: u32 = 6;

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

fn diag_scan() -> [u16; TX * TX] {
    let mut scan = [0u16; TX * TX];
    let mut k = 0usize;
    for s in 0..(2 * TX - 1) {
        let lo = (s + 1).saturating_sub(TX);
        let hi = s.min(TX - 1);
        for r in (lo..=hi).rev() {
            let c = s - r;
            scan[k] = (r * TX + c) as u16;
            k += 1;
        }
    }
    scan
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
fn nz_bucket(v: i32) -> u32 {
    if v == 0 {
        0
    } else if v.abs() <= 528 {
        1
    } else if v.abs() <= 1320 {
        2
    } else {
        3
    }
}

struct MixModel {
    tables: [CounterTable; 4],
    weights: Vec<i32>,
    sets: usize,
    lr_shift: u32,
}

impl MixModel {
    fn new(sets: usize, lr_shift: u32) -> Self {
        Self {
            tables: [
                CounterTable::with_limit(20, 31),
                CounterTable::with_limit(20, 31),
                CounterTable::with_limit(20, 31),
                CounterTable::with_limit(20, 31),
            ],
            weights: {
                let mut w = vec![0i32; sets * 5];
                for s in 0..sets {
                    w[s * 5] = 65536;
                }
                w
            },
            sets,
            lr_shift,
        }
    }

    fn bit(&mut self, bit: u32, keys: &[u32; 4], sel: usize) -> f64 {
        let mut xs = [0i32; 5];
        let mut idxs = [0usize; 4];
        for i in 0..4 {
            let idx = (keys[i] as usize) & self.tables[i].mask();
            idxs[i] = idx;
            xs[i] = stretch(self.tables[i].p_premasked(idx));
        }
        xs[4] = 256; // bias
        let base = sel * 5;
        let mut dot: i64 = 0;
        for i in 0..5 {
            dot += self.weights[base + i] as i64 * xs[i] as i64;
        }
        let pr = squash((dot >> 16) as i32).clamp(1, 4095);
        let prob = if bit != 0 { pr } else { 4096 - pr } as f64 / 4096.0;
        let bits = -prob.log2();
        let err = bit as i32 * 4096 - pr;
        for i in 0..5 {
            let d = (err * xs[i]) >> self.lr_shift;
            self.weights[base + i] =
                (self.weights[base + i] + d).clamp(-(1 << 22), 1 << 22);
        }
        for i in 0..4 {
            self.tables[i].update_premasked(idxs[i], bit);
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
            table: CounterTable::with_limit(20, 31),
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

fn gcd_i32(mut a: i32, mut b: i32) -> i32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "residual.bin".to_string());
    let t0 = Instant::now();
    let blocks = parse(&path);
    let scan = diag_scan();

    let mut plane_gcd = [0i32; 3];
    for b in &blocks {
        for &v in &b.vals {
            if v != 0 {
                let a = v.abs();
                let g = plane_gcd[b.plane];
                plane_gcd[b.plane] = gcd_i32(g, a);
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
    let mut nz_coeffs = 0usize;
    for b in &blocks {
        all_blocks += 1;
        all_nz += b.nz;
        if b.w == TX && b.h == TX && b.tx_type == 0 {
            sel_blocks += 1;
            if b.eob > 0 {
                active_blocks += 1;
                slots += b.eob;
            }
        }
    }

    // neighbour-support prediction metrics (left/top 32x32 block at same cell)
    let mut support_actual = 0usize;
    let mut support_pred = 0usize;
    let mut support_hit = 0usize;
    let mut support_total = 0usize;

    let mut base_zero_sig = SingleModel::new();
    let mut base_zero_sign = SingleModel::new();
    let mut base_zero_mag = SingleModel::new();
    let mut base_freq_sig = SingleModel::new();
    let mut base_freq_sign = SingleModel::new();
    let mut base_freq_mag = SingleModel::new();

    let mut paqi_sig = MixModel::new(64, 13);
    let mut paqi_sign = MixModel::new(64, 13);
    let mut paqi_mag = MixModel::new(64, 13);

    let mut bits_zero = [0f64; 3];
    let mut bits_freq = [0f64; 3];
    let mut bits_paqi = [0f64; 3];

    let mut seen: HashMap<(usize, usize, usize), usize> = HashMap::new();
    for (bi, b) in blocks.iter().enumerate() {
        if !(b.w == TX && b.h == TX && b.tx_type == 0) {
            continue;
        }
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
            let left_vals = left_idx.map(|i| &blocks[i].vals);
            let top_vals = top_idx.map(|i| &blocks[i].vals);
            for c in 0..b.eob {
                let pos = scan[c] as usize;
                let r = pos / TX;
                let col = pos % TX;
                let val = b.vals[pos];
                let sig = (val != 0) as u32;
                if left_vals.is_some() || top_vals.is_some() {
                    let l = left_vals.map(|v| v[pos] != 0).unwrap_or(false);
                    let t = top_vals.map(|v| v[pos] != 0).unwrap_or(false);
                    let pred = (l || t) as usize;
                    support_total += 1;
                    support_actual += sig as usize;
                    support_pred += pred;
                    support_hit += (pred != 0 && sig != 0) as usize;
                }
                let lval = if col > 0 { b.vals[pos - 1] } else { 0 };
                let uval = if r > 0 { b.vals[pos - TX] } else { 0 };
                let ulval = if r > 0 && col > 0 { b.vals[pos - TX - 1] } else { 0 };
                let nbl = left_vals.map(|v| v[pos]).unwrap_or(0);
                let nbt = top_vals.map(|v| v[pos]).unwrap_or(0);
                let prev_nz = if c > 0 {
                    (b.vals[scan[c - 1] as usize] != 0) as u32
                } else {
                    2
                };
                let fq = (b.plane as u32)
                    | ((pos as u32) << 2)
                    | ((b.eob.min(8) as u32) << 16);
                let sel = ((b.plane * 16 + pos.min(15)) & 63) as usize;

                let local_k = mix_hash(fq, mix_hash(nz_bucket(lval), mix_hash(nz_bucket(uval), nz_bucket(ulval))));
                let inter_k = mix_hash(fq, mix_hash(nz_bucket(nbl), mix_hash(nz_bucket(nbt), prev_nz)));
                let block_k = mix_hash(
                    (b.plane as u32) | ((b.eob.min(16) as u32) << 4),
                    (c.min(16) as u32) | ((prev_nz & 3) << 8),
                );

                bits_zero[0] += base_zero_sig.bit(sig, b.plane as u32 | ((pos as u32) << 2));
                bits_freq[0] += base_freq_sig.bit(sig, fq | ((c.min(16) as u32) << 24));
                bits_paqi[0] +=
                    paqi_sig.bit(sig, &[fq, local_k, inter_k, block_k], sel);

                if val != 0 {
                    nz_coeffs += 1;
                    let sign = (val < 0) as u32;
                    let mag = (val.unsigned_abs() / step[b.plane].unsigned_abs()) as u32;
                    assert!(mag < (1 << NBITS_MAG), "level too large: {mag}");
                    let sfq = (b.plane as u32) | ((pos as u32) << 2);
                    bits_zero[1] += base_zero_sign.bit(sign, b.plane as u32);
                    bits_freq[1] +=
                        base_freq_sign.bit(sign, sfq | ((c.min(16) as u32) << 24));
                    let sign_ctx = mix_hash(
                        sfq,
                        mix_hash(
                            (lval < 0) as u32 | (((uval < 0) as u32) << 1),
                            ((nbl < 0) as u32) | (((nbt < 0) as u32) << 1),
                        ),
                    );
                    bits_paqi[1] += paqi_sign.bit(
                        sign,
                        &[sfq, sign_ctx, mix_hash(block_k, 0x51), mix_hash(local_k, 0x52)],
                        sel,
                    );
                    let mut prefix = 0u32;
                    let mut neigh_ctx = mix_hash(nz_bucket(lval), mix_hash(nz_bucket(uval), mix_hash(nz_bucket(nbl), nz_bucket(nbt))));
                    for bitpos in (0..NBITS_MAG).rev() {
                        let bit = (mag >> bitpos) & 1;
                        let node = (bitpos << 16) | prefix;
                        let mag_key = mix_hash(sfq, node);
                        bits_zero[2] += base_zero_mag.bit(bit, mix_hash(b.plane as u32, node));
                        bits_freq[2] += base_freq_mag.bit(bit, mag_key);
                        let m0 = mix_hash(mag_key, neigh_ctx);
                        let m1 = mix_hash(
                            mix_hash(b.plane as u32 | ((b.eob.min(16) as u32) << 8), node),
                            prev_nz,
                        );
                        let m2 = mix_hash(mag_key, mix_hash(nz_bucket(lval), nz_bucket(uval)));
                        bits_paqi[2] += paqi_mag.bit(
                            bit,
                            &[mag_key, m0, m1, m2],
                            ((pos.min(31)) & 63) as usize,
                        );
                        prefix = (prefix << 1) | bit;
                    }
                    let _ = neigh_ctx;
                }
            }
        }
        seen.insert((b.plane, b.x, b.y), bi);
    }
    eprintln!("parsed in {:.2}s", t0.elapsed().as_secs_f64());
    println!("AVM quantised residual (dqcoeff) offline study");
    println!(
        "blocks     {} total, {} 32x32 DCT_DCT ({} active, eob sum {})",
        all_blocks, sel_blocks, active_blocks, slots
    );
    println!(
        "coeffs     {} nonzero overall; {} nonzero in studied 32x32 blocks",
        all_nz, nz_coeffs
    );
    let prec = support_hit as f64 / support_pred.max(1) as f64;
    let rec = support_hit as f64 / support_actual.max(1) as f64;
    println!(
        "support    neighbour prediction on {} slots: precision {:.3}, recall {:.3} ({} hits / {} predicted / {} actual)",
        support_total, prec, rec, support_hit, support_pred, support_actual
    );
    let labels = ["significance", "sign", "magnitude"];
    for i in 0..3 {
        println!(
            "{:<11} bits: zero/static {:8.1}  freq-context {:8.1}  PAQI mixed {:8.1}  (bytes {:8.1} / {:8.1} / {:8.1})",
            labels[i],
            bits_zero[i],
            bits_freq[i],
            bits_paqi[i],
            bits_zero[i] / 8.0,
            bits_freq[i] / 8.0,
            bits_paqi[i] / 8.0
        );
    }
    let tz: f64 = bits_zero.iter().sum();
    let tf: f64 = bits_freq.iter().sum();
    let tp: f64 = bits_paqi.iter().sum();
    println!(
        "total       bits: zero/static {:8.1}  freq-context {:8.1}  PAQI mixed {:8.1}  (bytes {:8.1} / {:8.1} / {:8.1})",
        tz, tf, tp, tz / 8.0, tf / 8.0, tp / 8.0
    );
    println!(
        "PAQI gain   {:.1} bytes vs zero/static, {:.1} bytes vs freq-context",
        (tz - tp) / 8.0,
        (tf - tp) / 8.0
    );
}
