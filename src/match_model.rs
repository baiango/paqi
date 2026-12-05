//! Match model: predicts the next byte by finding the longest recent context
//! match in the already coded byte stream.
//!
//! Image streams are 2D, but repeated rows, synthetic graphics, dithered
//! gradients and text all produce long byte-stream matches, and photos can
//! match at short lengths. The model contributes a strongly skewed input to
//! the mixer when it agrees with the bits seen so far.

use crate::counter::CounterTable;

const MIN_MATCH: usize = 6;
const HASH_LEN: usize = 8;

#[derive(Clone)]
pub struct MatchModel {
    buf: Vec<u8>,
    table: Vec<u32>,
    mask: usize,
    ptr: usize,
    len: u32,
    pred: u8,
    valid: bool,
    sm: CounterTable,
    sm_idx: usize,
    pbit: u8,
    bit_valid: bool,
    pub input: i32,
}

impl MatchModel {
    pub fn new(total_bytes: usize) -> Self {
        let bits = (usize::BITS - total_bytes.max(1).leading_zeros()).clamp(12, 22);
        let size = 1usize << bits;
        Self {
            buf: Vec::with_capacity(total_bytes.max(16)),
            table: vec![0u32; size],
            mask: size - 1,
            ptr: 0,
            len: 0,
            pred: 0,
            valid: false,
            sm: CounterTable::new(8),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
            input: 0,
        }
    }

    #[inline]
    fn hash(bytes: &[u8]) -> usize {
        let mut h = 0x811c_9dc5u32;
        for &b in bytes {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
        (h ^ (h >> 15)) as usize
    }

    /// Prepare to code the next byte at position `buf.len()`.
    pub fn begin_byte(&mut self) {
        let pos = self.buf.len();
        if self.len > 0 {
            if self.ptr < pos && self.buf[self.ptr] == self.buf[pos - 1] {
                self.len += 1;
                self.ptr += 1;
            } else {
                self.len = 0;
            }
        }
        if pos >= HASH_LEN {
            let h = Self::hash(&self.buf[pos - HASH_LEN..pos]);
            let h = h & self.mask;
            let cand = self.table[h] as usize;
            self.table[h] = pos as u32;
            if self.len == 0 && cand > 0 && cand < pos {
                let max_back = cand.min(64);
                let mut k = 0usize;
                while k < max_back && self.buf[cand - 1 - k] == self.buf[pos - 1 - k] {
                    k += 1;
                }
                if k >= MIN_MATCH {
                    self.len = k as u32;
                    self.ptr = cand;
                }
            }
        }
        if self.len > 0 && self.ptr < pos {
            self.valid = true;
            self.pred = self.buf[self.ptr];
        } else {
            self.valid = false;
            self.len = 0;
        }
    }

    /// Match length bucket for the mixer / APM selectors.
    #[inline]
    pub fn len_bucket(&self) -> usize {
        if self.len == 0 {
            0
        } else if self.len < 8 {
            1
        } else if self.len < 24 {
            2
        } else {
            3
        }
    }

    /// Probability (12 bit) that the next bit is 1, or `None` when the match
    /// does not apply to the current partial byte.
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
        let idx = (self.len.min(15) as usize) * 8 + bitpos as usize;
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

    /// Record the byte that was just coded.
    #[inline]
    pub fn end_byte(&mut self, byte: u8) {
        self.buf.push(byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_repeated_sequence() {
        let seq: Vec<u8> = b"the quick brown fox jumps over the lazy dog".to_vec();
        let mut m = MatchModel::new(1024);
        let mut feed = Vec::new();
        while feed.len() < 200 {
            feed.extend_from_slice(&seq);
        }
        let mut matched = false;
        for &b in &feed {
            m.begin_byte();
            if m.len > 0 && m.pred == b {
                matched = true;
            }
            m.end_byte(b);
        }
        assert!(matched, "match model never predicted correctly");
    }

    #[test]
    fn no_prediction_without_history() {
        let mut m = MatchModel::new(1024);
        m.begin_byte();
        assert!(m.predict_bit(0, 1).is_none());
    }
}
