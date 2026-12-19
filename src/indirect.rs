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
    table_v2: Vec<u64>,
    mask: usize,
    hash: usize,
    pred: u8,
    valid: bool,
    bucket: usize,
    val0: u8,
    val1: u8,
    has_two: bool,
    v2: bool,
    sm: CounterTable,
    sm_idx: usize,
    pbit: u8,
    bit_valid: bool,
}

#[inline]
fn unpack_v2(slot: u64) -> (u8, u8, u8, u8, bool, bool) {
    (
        (slot & 0xff) as u8,
        ((slot >> 8) & 0xff) as u8,
        ((slot >> 16) & 0xff) as u8,
        ((slot >> 24) & 0xff) as u8,
        (slot >> 32) & 1 != 0,
        (slot >> 33) & 1 != 0,
    )
}

#[inline]
fn pack_v2(v0: u8, c0: u8, v1: u8, c1: u8, a0: bool, a1: bool) -> u64 {
    v0 as u64
        | ((c0 as u64) << 8)
        | ((v1 as u64) << 16)
        | ((c1 as u64) << 24)
        | ((a0 as u64) << 32)
        | ((a1 as u64) << 33)
}

impl IndirectModel {
    pub fn new(total_bytes: usize) -> Self {
        let bits = ((usize::BITS - total_bytes.max(1).leading_zeros()) + 1).clamp(14, 22);
        let size = 1usize << bits;
        Self {
            table: vec![0u32; size],
            table_v2: Vec::new(),
            mask: size - 1,
            hash: 0,
            pred: 0,
            valid: false,
            bucket: 0,
            val0: 0,
            val1: 0,
            has_two: false,
            v2: false,
            sm: CounterTable::new(8),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
        }
    }

    /// Version-10 two-value table (feature bit 6). Allocated lazily only when
    /// the feature is armed; values are packed little-endian into u64.
    pub fn new_v2(total_bytes: usize) -> Self {
        let bits = ((usize::BITS - total_bytes.max(1).leading_zeros()) + 1).clamp(14, 22);
        let size = 1usize << bits;
        Self {
            table: Vec::new(),
            table_v2: vec![0u64; size],
            mask: size - 1,
            hash: 0,
            pred: 0,
            valid: false,
            bucket: 0,
            val0: 0,
            val1: 0,
            has_two: false,
            v2: true,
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
            table_v2: Vec::new(),
            mask: 0,
            hash: 0,
            pred: 0,
            valid: false,
            bucket: 0,
            val0: 0,
            val1: 0,
            has_two: false,
            v2: false,
            sm: CounterTable::new(4),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
        }
    }

    /// `hash` must be a hash of the current 2D neighbourhood (channel included).
    pub fn begin_byte(&mut self, hash: u32) {
        self.hash = (hash as usize) & self.mask;
        if self.v2 {
            let (v0, c0, v1, c1, a0, a1) = unpack_v2(self.table_v2[self.hash]);
            let pick0 = c0 > c1 || (c0 == c1 && (a0 || !a1));
            let (winner, wc) = if pick0 { (v0, c0) } else { (v1, c1) };
            self.pred = winner;
            self.valid = wc > 0;
            self.bucket = wc.min(15) as usize;
            self.val0 = v0;
            self.val1 = v1;
            self.has_two = c0 > 0 && c1 > 0;
        } else {
            let slot = self.table[self.hash];
            self.pred = slot as u8;
            let count = slot >> 8;
            self.valid = count > 0;
            self.bucket = count.min(15) as usize;
        }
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
        let idx = if self.v2 {
            let agree = self.has_two
                && (((self.val0 as u32) >> (7 - bitpos)) & 1)
                    == (((self.val1 as u32) >> (7 - bitpos)) & 1);
            (self.bucket * 2 + agree as usize) * 8 + bitpos as usize
        } else {
            self.bucket * 8 + bitpos as usize
        };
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
        if self.v2 {
            let (mut v0, mut c0, mut v1, mut c1, mut a0, mut a1) =
                unpack_v2(self.table_v2[self.hash]);
            let m0 = c0 > 0 && v0 == byte;
            let m1 = c1 > 0 && v1 == byte;
            if m0 || m1 {
                let pick0 = c0 > c1 || (c0 == c1 && (a0 || !a1));
                if m0 && (!m1 || pick0) {
                    c0 = c0.saturating_add(1);
                    a0 = true;
                    a1 = false;
                } else {
                    c1 = c1.saturating_add(1);
                    a1 = true;
                    a0 = false;
                }
            } else {
                let replace0 = if c0 == 0 {
                    true
                } else if c1 == 0 {
                    false
                } else if c0 < c1 {
                    true
                } else if c1 < c0 {
                    false
                } else {
                    // equal counts: replace the older entry deterministically
                    !a0 || a1
                };
                if replace0 {
                    v0 = byte;
                    c0 = 1;
                    a0 = true;
                    a1 = false;
                } else {
                    v1 = byte;
                    c1 = 1;
                    a1 = true;
                    a0 = false;
                }
            }
            self.table_v2[self.hash] = pack_v2(v0, c0, v1, c1, a0, a1);
        } else {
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

    #[test]
    fn v2_keeps_two_values_and_predicts_recent_tie() {
        let mut m = IndirectModel::new_v2(1024);
        for _ in 0..10 {
            m.begin_byte(7);
            m.end_byte(10);
            m.begin_byte(7);
            m.end_byte(20);
        }
        m.begin_byte(7);
        assert!(m.valid);
        assert_eq!(m.pred, 20);
        assert_eq!(m.bucket, 10);
        let (v0, c0, v1, c1, a0, a1) = unpack_v2(m.table_v2[m.hash]);
        assert_eq!((v0, c0, v1, c1), (10, 10, 20, 10));
        assert!(!a0 && a1, "most recent entry is marked");
    }

    #[test]
    fn v2_saturates_count_at_255() {
        let mut m = IndirectModel::new_v2(1024);
        for _ in 0..300 {
            m.begin_byte(5);
            m.end_byte(42);
        }
        let (v0, c0, _, c1, _, _) = unpack_v2(m.table_v2[m.hash]);
        assert_eq!(v0, 42);
        assert_eq!(c0, 255);
        assert_eq!(c1, 0);
    }

    #[test]
    fn v2_tie_replaces_the_older_entry() {
        let mut m = IndirectModel::new_v2(1024);
        m.begin_byte(1);
        m.end_byte(10);
        m.begin_byte(1);
        m.end_byte(20);
        // Both count 1; 20 is most recent, so C replaces 10 (slot 0).
        m.begin_byte(1);
        m.end_byte(30);
        let (v0, c0, v1, c1, _, _) = unpack_v2(m.table_v2[m.hash]);
        assert_eq!((v0, c0, v1, c1), (30, 1, 20, 1));
        // Now 30 is most recent, so D replaces 20 (slot 1).
        m.begin_byte(1);
        m.end_byte(40);
        let (v0, c0, v1, c1, _, _) = unpack_v2(m.table_v2[m.hash]);
        assert_eq!((v0, c0, v1, c1), (30, 1, 40, 1));
    }
}
