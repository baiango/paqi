//! Adaptive probability counters.
//!
//! Each slot stores a 16 bit probability and an 8 bit observation count. The
//! adaptation rate starts fast (so new contexts learn quickly) and slows down
//! as the count grows, capped at a fixed rate so local statistics can still
//! shift. This is the same idea as the StateMap in lpaq, without the state
//! machine: a context slot *is* the predictor.
//!
//! Slot layout: low 16 bits = p (probability of a 1, scaled to 65536),
//! bits 16..24 = count (capped at `limit`).

pub const DEFAULT_LIMIT: u32 = 127;

const SHIFT_FOR: [u8; 256] = {
    let mut t = [0u8; 256];
    let mut n = 0usize;
    while n < 256 {
        let mut v = n + 1;
        let mut bits = 0u32;
        while v > 1 {
            v >>= 1;
            bits += 1;
        }
        t[n] = if 1 + bits > 7 { 7 } else { 1 + bits } as u8;
        n += 1;
    }
    t
};

pub struct CounterTable {
    slots: Vec<u32>,
    mask: usize,
    limit: u32,
}

impl CounterTable {
    pub fn new(bits: u32) -> Self {
        Self::with_limit(bits, DEFAULT_LIMIT)
    }

    pub fn with_limit(bits: u32, limit: u32) -> Self {
        let bits = bits.clamp(4, 26);
        let size = 1usize << bits;
        Self {
            slots: vec![0x8000u32; size],
            mask: size - 1,
            limit: limit.clamp(4, 255),
        }
    }

    #[inline]
    pub fn mask(&self) -> usize {
        self.mask
    }

    /// 12 bit probability for slot `idx`.
    #[inline]
    pub fn p(&self, idx: usize) -> i32 {
        self.p_premasked(idx & self.mask)
    }

    /// 12 bit probability for an `idx` already masked to table size.
    #[inline]
    pub fn p_premasked(&self, idx: usize) -> i32 {
        debug_assert!(idx < self.slots.len());
        // SAFETY: `mask == slots.len() - 1` and callers mask the index.
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p16 = (s & 0xffff) as i32;
        ((p16 + 8) >> 4).clamp(1, 4095)
    }

    #[inline]
    pub fn update(&mut self, idx: usize, bit: u32) {
        self.update_premasked(idx & self.mask, bit);
    }

    #[inline(always)]
    pub fn update_premasked(&mut self, idx: usize, bit: u32) {
        debug_assert!(idx < self.slots.len());
        // SAFETY: see `p_premasked`.
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p = (s & 0xffff) as i32;
        let n = s >> 16;
        let target = (bit as i32) * 65535;
        debug_assert!(n < 256);
        // SAFETY: `limit` is clamped to 255 and `n` starts at zero and is
        // capped at `limit`, so `n` is always in 0..=255.
        let shift = unsafe { *SHIFT_FOR.get_unchecked(n as usize) } as i32;
        let d = (target - p) >> shift;
        let carry = ((n < self.limit) as u32) << 16;
        unsafe {
            *self.slots.get_unchecked_mut(idx) =
                s.wrapping_add(d as u32).wrapping_add(carry);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_ones() {
        let mut c = CounterTable::new(4);
        for _ in 0..200 {
            c.update(3, 1);
        }
        assert!(c.p(3) > 3900);
    }

    #[test]
    fn learns_zeros() {
        let mut c = CounterTable::new(4);
        for _ in 0..200 {
            c.update(3, 0);
        }
        assert!(c.p(3) < 200);
    }

    #[test]
    fn adapts_to_change() {
        let mut c = CounterTable::new(4);
        for _ in 0..400 {
            c.update(1, 1);
        }
        assert!(c.p(1) > 3800);
        for _ in 0..400 {
            c.update(1, 0);
        }
        assert!(c.p(1) < 300);
    }

    #[test]
    fn probability_stays_in_range() {
        let mut c = CounterTable::new(4);
        for i in 0..10_000 {
            c.update(0, (i % 3 == 0) as u32);
            let p = c.p(0);
            assert!((1..4096).contains(&p));
        }
    }

    #[test]
    fn different_limits_work() {
        for limit in [4u32, 15, 63, 255] {
            let mut c = CounterTable::with_limit(4, limit);
            for _ in 0..1000 {
                c.update(0, 1);
            }
            assert!(c.p(0) > 3900);
        }
    }

    #[test]
    fn additive_update_matches_reference() {
        let limit = 255u32;
        let mut c = CounterTable::with_limit(4, limit);
        for p in 0..=65535u32 {
            for bit in 0..=1u32 {
                for n in [0u32, 1, 14, 15, 63, 254, 255] {
                    c.slots[0] = (n << 16) | p;
                    c.update_premasked(0, bit);
                    let target = (bit as i32) * 65535;
                    let shift = SHIFT_FOR[n as usize] as i32;
                    let np = (p as i32) + ((target - p as i32) >> shift);
                    let nn = (n + 1).min(limit);
                    let want = (np as u32 & 0xffff) | (nn << 16);
                    assert_eq!(c.slots[0], want, "p={p} bit={bit} n={n}");
                }
            }
        }
    }
}
