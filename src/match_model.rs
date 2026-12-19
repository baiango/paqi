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
/// Images up to this many coded bytes use six-byte match contexts: short
/// repeats are common in quantised or permuted planes, while on photos the
/// extra short matches are mostly noise and cost table space.
const SMALL_STREAM: usize = 262_144;

pub struct MatchModel {
    buf: Vec<u8>,
    table: Vec<u32>,
    mask: usize,
    min_match: usize,
    hash_len: usize,
    ptr: usize,
    len: u32,
    pred: u8,
    valid: bool,
    sm: CounterTable,
    sm_idx: usize,
    pbit: u8,
    bit_valid: bool,
    /// Version 9 streams use the word-at-a-time hash; version 8 streams must
    /// keep the original FNV hash so old files still decode.
    v9: bool,
    pub input: i32,
}

impl MatchModel {
    pub fn new(total_bytes: usize, format_version: u8) -> Self {
        let bits = (usize::BITS - total_bytes.max(1).leading_zeros()).clamp(12, 22);
        let size = 1usize << bits;
        let small = format_version >= 9 && total_bytes <= SMALL_STREAM;
        let (min_match, hash_len) = if small { (6, 6) } else { (MIN_MATCH, HASH_LEN) };
        Self {
            buf: Vec::with_capacity(total_bytes.max(16)),
            table: vec![0u32; size],
            mask: size - 1,
            min_match,
            hash_len,
            ptr: 0,
            len: 0,
            pred: 0,
            valid: false,
            sm: CounterTable::new(8),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
            v9: format_version >= 9,
            input: 0,
        }
    }

    /// Original version 8 hash, kept for decoding legacy containers.
    #[inline]
    fn hash_legacy(bytes: &[u8]) -> usize {
        let mut h = 0x811c_9dc5u32;
        for &b in bytes {
            h = (h ^ b as u32).wrapping_mul(0x0100_0193);
        }
        (h ^ (h >> 15)) as usize
    }

    #[inline]
    fn hash_for(&self, bytes: &[u8]) -> usize {
        if self.v9 {
            Self::hash(bytes)
        } else {
            Self::hash_legacy(bytes)
        }
    }

    /// Avalanche a little-endian word. Six-byte windows are zero padded in the
    /// top two bytes, so both lengths use the same mixer.
    #[inline]
    fn hash(bytes: &[u8]) -> usize {
        let w = if bytes.len() == 8 {
            u64::from_le_bytes(bytes.try_into().unwrap())
        } else {
            let mut w = [0u8; 8];
            w[..bytes.len()].copy_from_slice(bytes);
            u64::from_le_bytes(w)
        };
        let mut h = (w ^ (w >> 32)) as u32;
        h ^= h >> 16;
        h = h.wrapping_mul(0x9E37_79B1);
        (h ^ (h >> 15)) as usize
    }

    /// Prepare to code the next byte at position `buf.len()`.
    #[inline(always)]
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
        if pos >= self.hash_len {
            let h = self.hash_for(&self.buf[pos - self.hash_len..pos]);
            let h = h & self.mask;
            let cand = self.table[h] as usize;
            self.table[h] = pos as u32;
            if self.len == 0 && cand > 0 && cand < pos {
                let max_back = cand.min(64);
                let mut k = 0usize;
                while k < max_back && self.buf[cand - 1 - k] == self.buf[pos - 1 - k] {
                    k += 1;
                }
                if k >= self.min_match {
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
    #[inline(always)]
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
    #[inline(always)]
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

    #[inline(always)]
    pub fn update_bit(&mut self, bit: u32) {
        if self.bit_valid {
            self.sm
                .update(self.sm_idx, (bit == self.pbit as u32) as u32);
        }
    }

    /// Record the byte that was just coded.
    #[inline(always)]
    pub fn end_byte(&mut self, byte: u8) {
        self.buf.push(byte);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_reads_little_endian_words() {
        let bytes = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let w = u64::from_le_bytes(bytes);
        let mut h = (w ^ (w >> 32)) as u32;
        h ^= h >> 16;
        h = h.wrapping_mul(0x9E37_79B1);
        assert_eq!(MatchModel::hash(&bytes), (h ^ (h >> 15)) as usize);
        // The same bytes in reverse must hash differently.
        let mut rev = bytes;
        rev.reverse();
        assert_ne!(MatchModel::hash(&bytes), MatchModel::hash(&rev));
    }

    #[test]
    fn hash_pads_six_byte_windows() {
        let six = [9u8, 8, 7, 6, 5, 4];
        let eight = [9u8, 8, 7, 6, 5, 4, 0, 0];
        assert_eq!(MatchModel::hash(&six), MatchModel::hash(&eight));
        let other = [9u8, 8, 7, 6, 5, 3];
        assert_ne!(MatchModel::hash(&six), MatchModel::hash(&other));
    }

    #[test]
    fn finds_repeated_sequence() {
        let seq: Vec<u8> = b"the quick brown fox jumps over the lazy dog".to_vec();
        let mut m = MatchModel::new(1024, 9);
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
        let mut m = MatchModel::new(1024, 9);
        m.begin_byte();
        assert!(m.predict_bit(0, 1).is_none());
    }

    /// Feed `data`, then prepare the byte after it.
    fn after(m: &mut MatchModel, data: &[u8]) {
        for &b in data {
            m.begin_byte();
            m.end_byte(b);
        }
        m.begin_byte();
    }

    #[test]
    fn hash_length_follows_stream_size() {
        // Small streams hash six bytes; larger ones and legacy streams eight.
        let small = MatchModel::new(262_144, 9);
        assert_eq!((small.min_match, small.hash_len), (6, 6));
        let large = MatchModel::new(262_145, 9);
        assert_eq!((large.min_match, large.hash_len), (MIN_MATCH, HASH_LEN));
        let legacy = MatchModel::new(1024, 8);
        assert_eq!((legacy.min_match, legacy.hash_len), (MIN_MATCH, HASH_LEN));
    }

    #[test]
    fn six_byte_mode_finds_short_repeats() {
        // A distinct-byte pattern of `len` bytes repeated with a separator
        // between the copies. The backwards check can only confirm `len`
        // bytes, so a match exists exactly from length six upwards.
        for (len, found) in [(5u8, false), (6, true), (7, true), (8, true)] {
            let mut m = MatchModel::new(1024, 9);
            let pattern: Vec<u8> = (10..10 + len).collect();
            let mut stream = vec![200, 201, 202, 203];
            stream.extend_from_slice(&pattern);
            stream.push(99);
            stream.extend_from_slice(&pattern);
            after(&mut m, &stream);
            assert_eq!(m.len > 0, found, "match length {len}");
            if found {
                assert_eq!(m.pred, 99, "match length {len}");
            }
        }
    }

    #[test]
    fn eight_byte_mode_needs_eight_bytes() {
        let mut m = MatchModel::new(1 << 20, 9);
        let pattern: Vec<u8> = (10..17).collect();
        let mut stream = vec![200, 201, 202, 203];
        stream.extend_from_slice(&pattern);
        stream.push(99);
        stream.extend_from_slice(&pattern);
        after(&mut m, &stream);
        assert_eq!(m.len, 0);
    }
}
