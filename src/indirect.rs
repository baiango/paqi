//! Indirect model: remembers, for each 2D neighbourhood context, the last
//! value that followed it.
//!
//! Images are full of contexts that repeat exactly (textures, edges, synthetic
//! graphics, repeated objects). When `(left, up, up-left)` occurs again the
//! sample that followed last time is a very strong guess, much more specific
//! than a probability counter keyed by the same context. A small confidence
//! counter tracks how often the guess has been right and feeds the mixer.

use crate::counter::CounterTable;

pub struct IndirectModel {
    table: Vec<u32>,
    mask: usize,
    hash: usize,
    pred: u8,
    valid: bool,
    bucket: usize,
    sm: CounterTable,
    sm_idx: usize,
    pbit: u8,
    bit_valid: bool,
}

impl IndirectModel {
    pub fn new(total_bytes: usize) -> Self {
        let bits = ((usize::BITS - total_bytes.max(1).leading_zeros()) + 1).clamp(14, 22);
        let size = 1usize << bits;
        Self {
            table: vec![0u32; size],
            mask: size - 1,
            hash: 0,
            pred: 0,
            valid: false,
            bucket: 0,
            sm: CounterTable::new(8),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
        }
    }

    /// A stand-in used when the tuning disables the model: one slot, no work.
    pub fn disabled() -> Self {
        Self {
            table: vec![0u32],
            mask: 0,
            hash: 0,
            pred: 0,
            valid: false,
            bucket: 0,
            sm: CounterTable::new(4),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
        }
    }

    /// `hash` must be a hash of the current 2D neighbourhood (channel included).
    pub fn begin_byte(&mut self, hash: u32) {
        self.hash = (hash as usize) & self.mask;
        let slot = self.table[self.hash];
        self.pred = slot as u8;
        let count = slot >> 8;
        self.valid = count > 0;
        self.bucket = count.min(15) as usize;
    }

    #[inline]
    pub fn len_bucket(&self) -> usize {
        if !self.valid {
            0
        } else if self.bucket < 4 {
            1
        } else if self.bucket < 12 {
            2
        } else {
            3
        }
    }

    #[inline]
    pub fn predict_bit(&mut self, bitpos: u32, prefix: u32) -> Option<i32> {
        self.bit_valid = false;
        if !self.valid {
            return None;
        }
        let expected = (1u32 << bitpos) | ((self.pred as u32) >> (8 - bitpos));
        if prefix != expected {
            return None;
        }
        let pbit = ((self.pred as u32) >> (7 - bitpos)) & 1;
        let idx = self.bucket * 8 + bitpos as usize;
        let pc = self.sm.p(idx);
        self.sm_idx = idx;
        self.pbit = pbit as u8;
        self.bit_valid = true;
        Some(if pbit == 1 { pc } else { 4096 - pc })
    }

    #[inline]
    pub fn update_bit(&mut self, bit: u32) {
        if self.bit_valid {
            self.sm
                .update(self.sm_idx, (bit == self.pbit as u32) as u32);
        }
    }

    #[inline]
    pub fn end_byte(&mut self, byte: u8) {
        let slot = self.table[self.hash];
        let (val, count) = (slot as u8, slot >> 8);
        let slot = if count > 0 && val == byte {
            byte as u32 | ((count + 1).min(255) << 8)
        } else {
            byte as u32 | (1 << 8)
        };
        self.table[self.hash] = slot;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_repeated_value() {
        let mut m = IndirectModel::new(1024);
        // "Context" 7 always produces byte 42.
        for _ in 0..10 {
            m.begin_byte(7);
            m.end_byte(42);
        }
        m.begin_byte(7);
        assert!(m.valid);
        assert_eq!(m.pred, 42);
    }

    #[test]
    fn tracks_last_value() {
        let mut m = IndirectModel::new(1024);
        m.begin_byte(3);
        m.end_byte(10);
        m.begin_byte(3);
        m.end_byte(20);
        m.begin_byte(3);
        assert_eq!(m.pred, 20);
    }
}
