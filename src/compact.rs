//! Compact 16-bit probability counters for the flat compact profile.
//!
//! Each slot packs a 12-bit probability and a 4-bit observation count. The
//! probability update follows a count-scheduled exponential moving average
//! with round-to-nearest steps so the smaller field does not stall in a
//! truncation dead zone.

const SHIFT: [u32; 16] = [
    1, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 5,
];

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
        self.update_with_table(idx, bit, &SHIFT);
    }

    /// Mode-7 schedule: slightly slower adaptation at counts 3 and 8.
    #[inline(always)]
    pub fn update_alt(&mut self, idx: usize, bit: u32) {
        const SHIFT_ALT: [u32; 16] = [
            1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5,
        ];
        self.update_with_table(idx, bit, &SHIFT_ALT);
    }

    #[inline(always)]
    fn update_with_table(&mut self, idx: usize, bit: u32, shift_table: &[u32; 16]) {
        let s = unsafe { *self.slots.get_unchecked(idx) };
        let p = (s & 0x0fff) as i32;
        let n = ((s >> 12) & 15) as usize;
        let shift = unsafe { *shift_table.get_unchecked(n) };
        let target = (bit as i32) * 4095;
        let round = 1 << (shift - 1);
        let np = (p + ((target - p + round) >> shift)) as u16;
        let nn = (n as u16 + 1).min(15);
        unsafe {
            *self.slots.get_unchecked_mut(idx) = (np & 0x0fff) | (nn << 12);
        }
    }
}
