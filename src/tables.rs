//! Probability tables shared by the mixing model.
//!
//! All probabilities in the coder are 12 bit (0..4096). The mixer works in the
//! logistic (stretch) domain scaled by 256, i.e. `stretch(p) = ln(p/(1-p))*256`.

use std::sync::LazyLock;

pub const P_SCALE: i32 = 4096;
pub const STRETCH_SCALE: i32 = 256;

fn build_squash() -> [i16; 4096] {
    let mut t = [0i16; 4096];
    for (i, slot) in t.iter_mut().enumerate() {
        let x = i as f64 - 2048.0;
        let p = 4096.0 / (1.0 + libm::exp(-x / 256.0));
        *slot = p.round().clamp(1.0, 4095.0) as i16;
    }
    t
}

fn build_stretch() -> [i16; 4096] {
    let mut t = [0i16; 4096];
    for (p, slot) in t.iter_mut().enumerate() {
        let pf = p.clamp(1, 4095) as f64;
        let x = libm::log(pf / (4096.0 - pf)) * 256.0;
        *slot = x.round().clamp(-2047.0, 2047.0) as i16;
    }
    t
}

pub static SQUASH: LazyLock<[i16; 4096]> = LazyLock::new(build_squash);
pub static STRETCH: LazyLock<[i16; 4096]> = LazyLock::new(build_stretch);

/// Map a logit (scaled by 256) to a 12 bit probability.
#[inline]
pub fn squash(x: i32) -> i32 {
    SQUASH[(x.clamp(-2047, 2047) + 2048) as usize] as i32
}

/// Map a 12 bit probability to a logit scaled by 256.
#[inline]
pub fn stretch(p: i32) -> i32 {
    STRETCH[p.clamp(0, 4095) as usize] as i32
}

/// 4-bit logarithmic quantiser for 8 bit sample values.
#[inline]
pub fn quant(v: u32) -> u32 {
    if v < 8 {
        v
    } else {
        let b = 31 - v.leading_zeros(); // 3..7 for v in 8..255
        (8 + 2 * (b - 3) + ((v >> (b - 1)) & 1)).min(15)
    }
}

/// A 256 entry table version of [`quant`], cheaper in inner loops.
pub static QUANT8: LazyLock<[u8; 256]> = LazyLock::new(|| {
    let mut t = [0u8; 256];
    for (v, slot) in t.iter_mut().enumerate() {
        *slot = quant(v as u32) as u8;
    }
    t
});

#[inline]
pub fn q8(v: u32) -> u32 {
    QUANT8[(v & 255) as usize] as u32
}

/// Quantise a signed gradient into a 4 bit code (sign + magnitude bucket).
#[inline]
pub fn grad(d: i32) -> u32 {
    let a = d.unsigned_abs();
    let m = match a {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=7 => 4,
        8..=15 => 5,
        16..=31 => 6,
        _ => 7,
    };
    m | ((d < 0) as u32) << 3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn squash_stretch_roundtrip() {
        for p in (1..4095).step_by(7) {
            let x = stretch(p);
            let q = squash(x);
            assert!((p - q).abs() <= 2, "p={p} q={q}");
        }
    }

    #[test]
    fn quant_monotonic() {
        let mut last = 0;
        for v in 0..256u32 {
            let q = quant(v);
            assert!(q >= last, "quant not monotonic at {v}");
            assert!(q < 16);
            last = q;
        }
    }

    #[test]
    fn quant_matches_table() {
        for v in 0..256usize {
            assert_eq!(QUANT8[v] as u32, quant(v as u32));
        }
    }
}
