//! Compact 16-bit probability counters for the flat compact profile.
//!
//! Each slot packs a 12-bit probability and a 4-bit observation count. The
//! probability update follows a count-scheduled exponential moving average
//! with round-to-nearest steps so the smaller field does not stall in a
//! truncation dead zone.

pub struct Compact16 {
    slots: Vec<u16>,
    mask: usize,
}

impl Compact16 {
    pub fn new(bits: u32) -> Self {
        let bits = bits.clamp(8, 24);
        let size = 1usize << bits;
        Self {
            slots: vec![2048u16; size],
            mask: size - 1,
        }
    }

    #[inline(always)]
    pub fn mask(&self) -> usize {
        self.mask
    }

    #[inline(always)]
    pub fn raw_premasked(&self, idx: usize) -> usize {
        (unsafe { *self.slots.get_unchecked(idx) } & 0x0fff) as usize
    }

    #[inline(always)]
    pub fn prefetch_premasked(&self, idx: usize) {
        debug_assert!(idx < self.slots.len());
        let ptr = unsafe { self.slots.as_ptr().add(idx) as *const u32 };
        crate::tables::prefetch_l1_ptr(ptr);
    }

    #[inline(always)]
    pub fn update(&mut self, idx: usize, bit: u32) {
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p = (s & 0x0fff) as i32;
        let n1 = (s >> 12) as u32 + 1;
        let shift = 32 - n1.leading_zeros();
        let target = (bit as i32) * 4095;
        let round = 1 << (shift - 1);
        let np = (p + ((target - p + round) >> shift)) as u16;
        let nn = if n1 < 15 { n1 as u16 } else { 15 };
        unsafe {
            *self.slots.get_unchecked_mut(idx) = np | (nn << 12);
        }
    }

    /// Mode-7 schedule: slightly slower adaptation at counts 3 and 8.
    #[inline(always)]
    pub fn update_alt(&mut self, idx: usize, bit: u32) {
        const SHIFT_ALT_PACKED: u64 = 0x5444_4443_3333_2221;
        self.update_packed(idx, bit, SHIFT_ALT_PACKED);
    }

    /// Mode-8 schedule: slower initial updates and flat shift-3 adaptation
    /// through count 14, with the final shift-5 step at saturation.
    #[inline(always)]
    pub fn update_alt2(&mut self, idx: usize, bit: u32) {
        const SHIFT_ALT2_PACKED: u64 = 0x5333_3333_3332_2222;
        self.update_packed(idx, bit, SHIFT_ALT2_PACKED);
    }

    #[inline(always)]
    fn update_packed(&mut self, idx: usize, bit: u32, packed: u64) {
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p = (s & 0x0fff) as i32;
        let n = (s >> 12) as u32;
        let shift = ((packed >> (n * 4)) & 0x0f) as u32;
        let target = (bit as i32) * 4095;
        let round = 1 << (shift - 1);
        let np = (p + ((target - p + round) >> shift)) as u16;
        let nn = (n + 1).min(15) as u16;
        unsafe {
            *self.slots.get_unchecked_mut(idx) = np | (nn << 12);
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_update_matches_shift_table_reference() {
        const REF_SHIFT: [u32; 16] = [
            1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5,
        ];
        const REF_SHIFT_ALT: [u32; 16] = [
            1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5,
        ];
        const REF_SHIFT_ALT2: [u32; 16] = [
            2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 5,
        ];
        let mut t = Compact16::new(8);
        for n in 0..16u32 {
            for p in 0..4096u32 {
                for bit in 0..=1u32 {
                    let s = ((n as u16) << 12) | p as u16;
                    for (alt, table) in [
                        (0u8, &REF_SHIFT),
                        (1u8, &REF_SHIFT_ALT),
                        (2u8, &REF_SHIFT_ALT2),
                    ] {
                        t.slots[0] = s;
                        match alt {
                            1 => t.update_alt(0, bit),
                            2 => t.update_alt2(0, bit),
                            _ => t.update(0, bit),
                        }
                        let shift = table[n as usize];
                        let round = 1 << (shift - 1);
                        let target = (bit as i32) * 4095;
                        let np =
                            (p as i32 + ((target - p as i32 + round) >> shift)) as u16;
                        let nn = (n as u16 + 1).min(15);
                        assert_eq!(
                            t.slots[0],
                            (np & 0x0fff) | (nn << 12),
                            "alt={alt} n={n} p={p} bit={bit}"
                        );
                    }
                }
            }
        }
    }
}
