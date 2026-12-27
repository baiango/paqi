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
/// Version-13 DC-normalized match domain: horizontal modular deltas hash in
/// the same context length as the raw domain; confirmation requires eight
/// matching delta bytes to keep short noise out of the normalized candidate.
const NORM_MIN_MATCH: usize = 8;

/// R37 per-column long same-column recurrence state.
#[derive(Clone, Copy, Default)]
struct Rec37State {
    q: u8,
    pred: u8,
    pred_ok: bool,
    locked: bool,
    hist: u8,
    filled: u8,
}

pub struct MatchModel {
    buf: Vec<u8>,
    table: Vec<u32>,
    mask: usize,
    min_match: usize,
    hash_len: usize,
    /// Right shift applied to the byte-reversed rolling window to obtain the
    /// hash word for `hash_len` (0 for 8, 16 for 6, 32 for 4).
    hash_shift: u32,
    /// Version-13 normalized (horizontal modular delta) match table and state.
    norm_table: Vec<u32>,
    norm_mask: usize,
    /// Version-14 contiguous horizontal delta buffer (old-v13 path keeps
    /// `norm_d_at` unchanged).
    dbuf: Vec<u8>,
    nlen: u32,
    nptr: usize,
    nptr_off: usize,
    dwindow: u64,
    last_d: u8,
    /// Version-14 vertical-Up normalized (vertical modular delta) domain.
    v14: bool,
    v_table: Vec<u32>,
    v_mask: usize,
    vbuf: Vec<u8>,
    vlen: u32,
    vptr: usize,
    vwindow: u64,
    last_v: u8,
    /// Version-14 second vertical difference domain
    /// Z[pos] = byte - 2*above + two_above (mod 256), row >= 2.
    z_table: Vec<u32>,
    z_mask: usize,
    zbuf: Vec<u8>,
    zlen: u32,
    zptr: usize,
    zwindow: u64,
    last_z: u8,
    /// Version-16 short normalized-interruption bridge state.
    v16: bool,
    bridge_dist: usize,
    bridge_left: u8,
    bridge_streak: u8,
    bridge_last1: u8,
    bridge_last2: u8,
    bridge_distinct: bool,
    /// Version-15 vertical triple successor table. Each entry packs valid
    /// (bit 63), full 26-bit tagged key (bits 8..33) and last successor V
    /// (bits 0..7).
    v15: bool,
    tri_table: Vec<u64>,
    /// Per-byte triple state: slot 0..15, tag 16..41, matched bit 42,
    /// probe valid bit 43, probe byte 44..51, ready bit 52.
    tri_state: u64,
    tri_old: u64,
    tri_mask: [u32; 4],
    tri_up_mask: [u32; 4],
    tri_trials: [u8; 4],
    tri_streak: [u32; 4],
    /// Version-15 short vertical recurrence table indexed directly by the
    /// previous two same-column V bytes. Entries pack support (bits 10..11),
    /// channel tag (bits 8..9) and successor V (bits 0..7). Per-byte state:
    /// index 0..15, old entry 16..31, ready bit 32, probe valid bit 33,
    /// probe byte 34..41.
    short_table: Vec<u16>,
    short_state: u64,
    short_mask: [u32; 4],
    short_trials: [u8; 4],
    /// Version-15 four-V successor table. Entries pack valid bit 63,
    /// channel bits 40..41, exact key bits 8..39 and successor V bits 0..7.
    /// Per-byte state: slot 0..15, key 16..47, channel 48..49, probe valid
    /// bit 50, probe byte 51..58, ready bit 59.
    quad_table: Vec<u64>,
    quad_state: u64,
    quad_mask: [u32; 4],
    quad_trials: [u8; 4],
    /// Version-15 vertical length-8/9 proposal evidence: rolling hits and
    /// trial count per channel, plus packed per-byte pending observation.
    vert_ev_mask: [u32; 4],
    vert_ev_trials: [u8; 4],
    vert_ev_state: u64,
    /// Version-15 six/seven-byte horizontal delta probe evidence.
    norm_probe_mask: [u32; 4],
    norm_probe_trials: [u8; 4],
    norm_probe_state: u64,
    /// Version-15 six-byte vertical reseed provisional evidence.
    pv_mask: [u32; 4],
    pv_trials: [u8; 4],
    pv_probe_state: u64,
    v_low: bool,
    ch_tag: usize,
    /// Current byte's normalized context.
    norm_enabled: bool,
    row_bytes: usize,
    row_channels: usize,
    row_stride: usize,
    row_planar: bool,
    row_off: usize,
    cur_left: u8,
    cur_row_start: bool,
    /// Origin of the chosen match: 0 = raw hash, 1 = periodic, 2 = normalized.
    origin: u8,
    /// Hash-candidate continuation pointer and length.
    ptr: usize,
    hlen: u32,
    /// Direct periodic-candidate length (0 when inactive or broken). The
    /// candidate pointer is always `pos - lag`, so no extra pointer is needed.
    plen: u32,
    /// Stored byte lag of the periodic candidate; 0 disables the feature.
    lag: usize,
    /// Active chosen match length (longer of hash and periodic, ties periodic).
    len: u32,
    pred: u8,
    valid: bool,
    sm: CounterTable,
    sm_idx: usize,
    pbit: u8,
    bit_valid: bool,
    /// R48: precomputed 8 * min(len, 15) + origin offset calibration base.
    match_base: usize,
    /// Rolling last-eight-byte window; newest byte in the low 8 bits.
    window: u64,
    /// Flat-top5 match-lite profile (match_lite >= 3): only the raw and
    /// horizontal-normalized candidate paths are active, with no vertical
    /// domains or probe state. Enables a dedicated fast byte boundary and a
    /// contiguous horizontal-delta buffer for exact candidate confirmation.
    lite: bool,
    /// Set when the match-lite path already issued the next-byte table
    /// prefetch during the preceding final-bit update, so end_byte does not
    /// repeat the hash computation.
    prefetch_done: bool,
    /// Precomputed hash-table indices for the next byte (when prefetched a
    /// byte early, the following begin can reuse them instead of rehashing).
    next_raw_idx: usize,
    next_norm_idx: usize,
    /// Version 9 streams use the word-at-a-time hash; version 8 streams must
    /// keep the original FNV hash so old files still decode.
    v9: bool,
    rec_tag: Vec<u64>,
    rec_y: Vec<u32>,
    /// R48: precomputed tag coordinate word per row offset and current row.
    rec_coord: Vec<u64>,
    rec_row: u32,
    rec_state: Vec<Rec37State>,
    pub input: i32,
}

impl MatchModel {
    pub fn new(total_bytes: usize, format_version: u8) -> Self {
        Self::new_with_level(total_bytes, format_version, 0)
    }

    /// Construct a match model with optional reduced candidate levels.
    /// `match_lite` 0 keeps all format-version features; 3 keeps the core raw,
    /// periodic and horizontal-normalized candidates used by flat-top5.
    pub(crate) fn new_with_level(total_bytes: usize, format_version: u8, match_lite: u8) -> Self {
        let bits = (usize::BITS - total_bytes.max(1).leading_zeros()).clamp(12, 22);
        let size = 1usize << bits;
        let small = format_version >= 9 && total_bytes <= SMALL_STREAM;
        let (min_match, hash_len) = if small { (6, 6) } else { (MIN_MATCH, HASH_LEN) };
        let norm_enabled = format_version >= 13 && match_lite < 4;
        let v14 = format_version >= 14 && match_lite < 3;
        let norm_bits = bits.saturating_sub(2).max(12);
        let norm_table = if norm_enabled {
            vec![0u32; 1usize << norm_bits]
        } else {
            Vec::new()
        };
        let v_table = if v14 {
            vec![0u32; 1usize << norm_bits]
        } else {
            Vec::new()
        };
        let z_bits = bits.saturating_sub(3).max(12);
        let z_table = if v14 {
            vec![0u32; 1usize << z_bits]
        } else {
            Vec::new()
        };
        let v15 = format_version >= 15 && v14 && match_lite < 2;
        let v16 = format_version >= 16 && v15 && match_lite < 1;
        let lite = match_lite >= 3 && norm_enabled && !v14 && !v15 && !v16;
        let rec_tag = if v16 { vec![0u64; 65536] } else { Vec::new() };
        let rec_y = if v16 { vec![0u32; 65536] } else { Vec::new() };
        let tri_table = if v15 {
            vec![0u64; 1usize << 16]
        } else {
            Vec::new()
        };
        let short_table = if v15 {
            vec![0u16; 1usize << 16]
        } else {
            Vec::new()
        };
        let quad_table = if v15 {
            vec![0u64; 1usize << 16]
        } else {
            Vec::new()
        };
        Self {
            buf: Vec::with_capacity(total_bytes.max(16)),
            table: vec![0u32; size],
            mask: size - 1,
            min_match,
            hash_len,
            hash_shift: match hash_len {
                6 => 16,
                4 => 32,
                _ => 0,
            },
            norm_table,
            norm_mask: if norm_enabled { (1usize << norm_bits) - 1 } else { 0 },
            dbuf: Vec::with_capacity(if v14 || lite { total_bytes.max(16) } else { 0 }),
            nlen: 0,
            nptr: 0,
            nptr_off: 0,
            dwindow: 0,
            last_d: 0,
            v14,
            v_table,
            v_mask: if v14 { (1usize << norm_bits) - 1 } else { 0 },
            vbuf: Vec::with_capacity(if v14 { total_bytes.max(16) } else { 0 }),
            vlen: 0,
            vptr: 0,
            vwindow: 0,
            last_v: 0,
            z_table,
            z_mask: if v14 { (1usize << z_bits) - 1 } else { 0 },
            zbuf: Vec::with_capacity(if v14 { total_bytes.max(16) } else { 0 }),
            zlen: 0,
            zptr: 0,
            zwindow: 0,
            last_z: 0,
            v15,
            bridge_dist: 0,
            bridge_left: 0,
            bridge_streak: 0,
            bridge_last1: 0,
            bridge_last2: 0,
            bridge_distinct: false,
            tri_table,
            tri_state: 0,
            tri_old: 0,
            tri_mask: [0; 4],
            tri_up_mask: [0; 4],
            tri_trials: [0; 4],
            tri_streak: [0; 4],
            short_table,
            short_state: 0,
            short_mask: [0; 4],
            short_trials: [0; 4],
            quad_table,
            quad_state: 0,
            quad_mask: [0; 4],
            quad_trials: [0; 4],
            vert_ev_mask: [0; 4],
            vert_ev_trials: [0; 4],
            vert_ev_state: 0,
            norm_probe_mask: [0; 4],
            norm_probe_trials: [0; 4],
            norm_probe_state: 0,
            pv_mask: [0; 4],
            pv_trials: [0; 4],
            pv_probe_state: 0,
            v_low: false,
            ch_tag: 0,
            norm_enabled,
            row_bytes: 0,
            row_channels: 0,
            row_stride: 0,
            row_planar: false,
            row_off: 0,
            cur_left: 0,
            cur_row_start: false,
            origin: 0,
            ptr: 0,
            hlen: 0,
            plen: 0,
            lag: 0,
            len: 0,
            pred: 0,
            valid: false,
            sm: CounterTable::new(if v15 { 10 } else { 8 }),
            sm_idx: 0,
            pbit: 0,
            bit_valid: false,
            match_base: 0,
            window: 0,
            lite,
            prefetch_done: false,
            next_raw_idx: 0,
            next_norm_idx: 0,
            v9: format_version >= 9,
            v16,
            rec_tag,
            rec_y,
            rec_coord: Vec::new(),
            rec_row: 0,
            rec_state: Vec::new(),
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

    /// Avalanche a little-endian word. Six-byte windows are zero padded in the
    /// top two bytes, so both lengths use the same mixer.
    #[cfg(test)]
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

    /// Hash the last `len` bytes (4, 6 or 8) from the rolling window. The
    /// window is shifted left as bytes arrive, so the byte-reverse plus right
    /// shift reconstructs the same little-endian zero-padded word as `hash`.
    #[inline]
    fn hash_window(window: u64, len: usize) -> usize {
        let rev = window.swap_bytes();
        let w = match len {
            8 => rev,
            6 => rev >> 16,
            4 => rev >> 32,
            _ => rev,
        };
        let mut h = (w ^ (w >> 32)) as u32;
        h ^= h >> 16;
        h = h.wrapping_mul(0x9E37_79B1);
        (h ^ (h >> 15)) as usize
    }


    /// Configure the raster layout used by the version-13 normalized match
    /// domain. Called once from the model on the first byte.
    #[inline]
    pub fn configure(&mut self, width: usize, channels: usize, channel_planar: bool) {
        if !self.norm_enabled || self.row_bytes != 0 {
            return;
        }
        let width = width.max(1);
        self.row_channels = channels.max(1);
        self.ch_tag = 0;
        if channel_planar {
            self.row_stride = 1;
            self.row_planar = true;
            self.row_bytes = width;
        } else {
            self.row_stride = self.row_channels;
            self.row_planar = false;
            self.row_bytes = width.saturating_mul(self.row_channels);
        }
        if self.v16 && self.row_bytes != 0 {
            let rb = self.row_bytes;
            let mut coords = Vec::with_capacity(rb);
            if self.row_planar {
                for off in 0..rb {
                    coords.push((off as u64) << 32);
                }
            } else {
                let chs = self.row_channels;
                for off in 0..rb {
                    let rx = (off / chs) as u64;
                    let rc = (off % chs) as u64;
                    coords.push((rx << 32) | (rc << 62));
                }
            }
            self.rec_coord = coords;
            self.rec_row = 0;
        }
    }

    #[inline(always)]
    fn is_row_start_off(&self, off: usize) -> bool {
        if self.row_planar {
            off == 0
        } else {
            off < self.row_channels
        }
    }

    #[inline]
    fn bridge_row_ok(&self, pos: usize, dist: usize) -> bool {
        if !self.v16 || self.row_bytes == 0 || dist == 0 || pos < dist {
            return false;
        }
        if self.row_off == 0 {
            return false;
        }
        let src = pos - dist;
        src % self.row_bytes != 0
    }

    #[inline]
    fn clear_bridge(&mut self) {
        self.bridge_dist = 0;
        self.bridge_left = 0;
        self.bridge_streak = 0;
        self.bridge_last1 = 0;
        self.bridge_last2 = 0;
        self.bridge_distinct = false;
    }

    #[inline(always)]
    fn norm_d_at(&self, idx: usize, off: usize) -> u8 {
        // SAFETY: callers only pass decoded positions `idx < buf.len()`, and
        // positions that are not row starts have `idx >= row_stride`.
        let b = unsafe { *self.buf.get_unchecked(idx) };
        if self.is_row_start_off(off) {
            b
        } else {
            b.wrapping_sub(unsafe { *self.buf.get_unchecked(idx - self.row_stride) })
        }
    }

    /// Lag in coded bytes of the previous periodic row. Planar streams code
    /// one channel plane at a time (`period_y * width`), interleaved streams
    /// include all channels per pixel (`period_y * width * channels`).
    #[inline]
    pub fn periodic_lag(period_y: u8, width: usize, channels: usize, channel_planar: bool) -> usize {
        let stride = if channel_planar {
            width
        } else {
            width.saturating_mul(channels)
        };
        stride.saturating_mul(period_y as usize)
    }

    /// Lag in coded bytes of the previous periodic column inside the same row.
    #[inline]
    pub fn periodic_lag_x(period_x: u8, channels: usize, channel_planar: bool) -> usize {
        let stride = if channel_planar { 1 } else { channels };
        stride.saturating_mul(period_x as usize)
    }

    /// Configure the direct periodic candidate. Calling it repeatedly with the
    /// same lag preserves the running match state; a new lag resets it.
    #[inline]
    pub fn begin_periodic(&mut self, lag: usize) {
        if self.lag != lag {
            self.lag = lag;
            self.plen = 0;
        }
    }

    /// Dedicated byte boundary for the match-lite profile (flat-top5):
    /// horizontal-normalized confirmation uses the contiguous delta buffer,
    /// and all vertical/probe domains are structurally absent. Produces the
    /// exact same state and predictions as the general path with
    /// `match_lite == 3`.
    #[inline(always)]
    pub(crate) fn begin_byte_lite(&mut self) {
        let pos = self.buf.len();
        debug_assert_eq!(self.dbuf.len(), pos);
        if self.hlen > 0 {
            // SAFETY: hlen > 0 guarantees ptr < pos and pos > 0.
            if self.ptr < pos
                && unsafe { *self.buf.get_unchecked(self.ptr) }
                    == unsafe { *self.buf.get_unchecked(pos - 1) }
            {
                self.hlen += 1;
                self.ptr += 1;
            } else {
                self.hlen = 0;
            }
        }
        if self.row_bytes != 0 {
            self.cur_row_start = self.is_row_start_off(self.row_off);
            self.cur_left = if self.cur_row_start {
                0
            } else {
                unsafe { *self.buf.get_unchecked(pos - self.row_stride) }
            };
            if self.nlen > 0 {
                let next_d = if self.nptr < pos {
                    unsafe { *self.dbuf.get_unchecked(self.nptr) }
                } else {
                    0xff
                };
                if self.nptr < pos && next_d == self.last_d {
                    self.nlen += 1;
                    self.nptr += 1;
                    self.nptr_off += 1;
                    if self.nptr_off == self.row_bytes {
                        self.nptr_off = 0;
                    }
                } else {
                    self.nlen = 0;
                }
            }
        }
        // Fetch both hash-table entries before testing either candidate so
        // the two independent random loads can overlap. The indices were
        // computed one byte early by prefetch_after_byte/end_byte_lite.
        let raw_cand = if pos >= self.hash_len {
            let idx = self.next_raw_idx;
            let cand = unsafe { *self.table.get_unchecked(idx) } as usize;
            unsafe {
                *self.table.get_unchecked_mut(idx) = pos as u32;
            }
            cand
        } else {
            0
        };
        let norm_cand_raw = if self.row_bytes != 0 && pos >= self.hash_len {
            let idx = self.next_norm_idx;
            let cand = unsafe { *self.norm_table.get_unchecked(idx) } as usize;
            unsafe {
                *self.norm_table.get_unchecked_mut(idx) = pos as u32;
            }
            cand
        } else {
            0
        };
        if self.hlen == 0 && raw_cand > 0 && raw_cand < pos {
            let max_back = raw_cand.min(64);
            let mut k = 0usize;
            let bp = self.buf.as_ptr();
            unsafe {
                while k + 8 <= max_back {
                    let a = (bp.add(pos - 8 - k) as *const u64).read_unaligned();
                    let b = (bp.add(raw_cand - 8 - k) as *const u64).read_unaligned();
                    let diff = u64::from_le(a) ^ u64::from_le(b);
                    if diff == 0 {
                        k += 8;
                    } else {
                        k += (diff.leading_zeros() >> 3) as usize;
                        break;
                    }
                }
                while k < max_back
                    && *bp.add(raw_cand - 1 - k) == *bp.add(pos - 1 - k)
                {
                    k += 1;
                }
            }
            if k >= self.min_match {
                self.hlen = k as u32;
                self.ptr = raw_cand;
            }
        }
        let mut best_len = if self.hlen > 0 && self.ptr < pos {
            self.hlen
        } else {
            0
        };
        let mut best_ptr = self.ptr;
        let mut origin = 0u8;
        if self.lag > 0 && pos >= self.lag {
            let cand = pos - self.lag;
            if self.plen > 0 && cand > 0 && self.buf[cand - 1] == self.buf[pos - 1] {
                self.plen = (self.plen + 1).min(255);
            } else {
                self.plen = 0;
            }
            if self.plen == 0 {
                let max_back = cand.min(64);
                let mut k = 0usize;
                let bp = self.buf.as_ptr();
                unsafe {
                    while k + 8 <= max_back {
                        let a = (bp.add(pos - 8 - k) as *const u64).read_unaligned();
                        let b = (bp.add(cand - 8 - k) as *const u64).read_unaligned();
                        let diff = u64::from_le(a) ^ u64::from_le(b);
                        if diff == 0 {
                            k += 8;
                        } else {
                            k += (diff.leading_zeros() >> 3) as usize;
                            break;
                        }
                    }
                    while k < max_back
                        && *bp.add(cand - 1 - k) == *bp.add(pos - 1 - k)
                    {
                        k += 1;
                    }
                }
                if k >= self.min_match {
                    self.plen = (k as u32).min(255);
                }
            }
            if self.plen > 0 {
                let p_len = self.plen;
                if best_len == 0 || p_len >= best_len {
                    best_len = p_len;
                    best_ptr = cand;
                    origin = 1;
                }
            }
        }
        let mut norm_cand: Option<(u32, u8)> = None;
        if self.row_bytes != 0 {
            if self.nlen == 0 && norm_cand_raw > 0 && norm_cand_raw < pos {
                let max_back = norm_cand_raw.min(64);
                let cand_off = norm_cand_raw % self.row_bytes;
                let mut k = 0usize;
                let dp = self.dbuf.as_ptr();
                unsafe {
                    while k + 8 <= max_back {
                        let a = (dp.add(pos - 8 - k) as *const u64).read_unaligned();
                        let b = (dp.add(norm_cand_raw - 8 - k) as *const u64)
                            .read_unaligned();
                        let diff = u64::from_le(a) ^ u64::from_le(b);
                        if diff == 0 {
                            k += 8;
                        } else {
                            k += (diff.leading_zeros() >> 3) as usize;
                            break;
                        }
                    }
                    while k < max_back
                        && *dp.add(pos - 1 - k)
                            == *dp.add(norm_cand_raw - 1 - k)
                    {
                        k += 1;
                    }
                }
                if k >= NORM_MIN_MATCH {
                    self.nlen = k as u32;
                    self.nptr = norm_cand_raw;
                    self.nptr_off = cand_off;
                }
            }
            if self.nlen > 0 && self.nptr < pos {
                let d_pred = unsafe { *self.dbuf.get_unchecked(self.nptr) };
                let pred = d_pred.wrapping_add(self.cur_left);
                let nl = self.nlen;
                if nl > best_len {
                    norm_cand = Some((nl, pred));
                }
            }
        }
        if let Some((nl, pred)) = norm_cand {
            self.valid = true;
            self.len = nl;
            self.pred = pred;
            self.origin = 2;
        } else if best_len > 0 && best_ptr < pos {
            self.valid = true;
            self.len = best_len;
            self.pred = unsafe { *self.buf.get_unchecked(best_ptr) };
            self.origin = origin;
        } else {
            self.valid = false;
            self.len = 0;
            self.origin = 0;
        }
        self.match_base = (self.len.min(15) as usize) * 8;
    }

    /// Prepare to code the next byte at position `buf.len()`.
    #[inline(always)]
    pub fn begin_byte(&mut self) {
        if self.lite {
            self.begin_byte_lite();
        } else {
            self.begin_byte_general();
        }
    }

    #[inline(never)]
    fn begin_byte_general(&mut self) {
        let pos = self.buf.len();
        if self.v14 && self.row_bytes != 0 {
            debug_assert_eq!(self.dbuf.len(), self.buf.len());
            debug_assert_eq!(pos % self.row_bytes, self.row_off);
        }
        if self.v16
            && self.bridge_dist > 0
            && (self.bridge_left == 0 || !self.bridge_row_ok(pos, self.bridge_dist))
        {
            self.clear_bridge();
        }
        if self.hlen > 0 {
            if self.ptr < pos && self.buf[self.ptr] == self.buf[pos - 1] {
                self.hlen += 1;
                self.ptr += 1;
            } else {
                self.hlen = 0;
            }
        }
        if pos >= self.hash_len {
            let h = if self.v9 {
                Self::hash_window(self.window, self.hash_len)
            } else {
                Self::hash_legacy(&self.buf[pos - self.hash_len..pos])
            };
            let h = h & self.mask;
            let cand = self.table[h] as usize;
            self.table[h] = pos as u32;
            if self.hlen == 0 && cand > 0 && cand < pos {
                let max_back = cand.min(64);
                let mut k = 0usize;
                let bp = self.buf.as_ptr();
                unsafe {
                    while k + 8 <= max_back {
                        let a = (bp.add(pos - 8 - k) as *const u64).read_unaligned();
                        let b = (bp.add(cand - 8 - k) as *const u64).read_unaligned();
                        let diff = u64::from_le(a) ^ u64::from_le(b);
                        if diff == 0 {
                            k += 8;
                        } else {
                            k += (diff.leading_zeros() >> 3) as usize;
                            break;
                        }
                    }
                    while k < max_back && *bp.add(cand - 1 - k) == *bp.add(pos - 1 - k) {
                        k += 1;
                    }
                }
                if k >= self.min_match {
                    self.hlen = k as u32;
                    self.ptr = cand;
                }
            }
        }
        let mut best_len = if self.hlen > 0 && self.ptr < pos {
            self.hlen
        } else {
            0
        };
        let mut best_ptr = self.ptr;
        let mut origin = 0u8;
        if self.lag > 0 && pos >= self.lag {
            let cand = pos - self.lag;
            if self.plen > 0 && cand > 0 && self.buf[cand - 1] == self.buf[pos - 1] {
                self.plen = (self.plen + 1).min(255);
            } else {
                self.plen = 0;
            }
            if self.plen == 0 {
                let max_back = cand.min(64);
                let mut k = 0usize;
                let bp = self.buf.as_ptr();
                unsafe {
                    while k + 8 <= max_back {
                        let a = (bp.add(pos - 8 - k) as *const u64).read_unaligned();
                        let b = (bp.add(cand - 8 - k) as *const u64).read_unaligned();
                        let diff = u64::from_le(a) ^ u64::from_le(b);
                        if diff == 0 {
                            k += 8;
                        } else {
                            k += (diff.leading_zeros() >> 3) as usize;
                            break;
                        }
                    }
                    while k < max_back && *bp.add(cand - 1 - k) == *bp.add(pos - 1 - k) {
                        k += 1;
                    }
                }
                if k >= self.min_match {
                    self.plen = (k as u32).min(255);
                }
            }
            if self.plen > 0 {
                let p_len = self.plen;
                if best_len == 0 || p_len >= best_len {
                    best_len = p_len;
                    best_ptr = cand;
                    origin = 1;
                }
            }
        }
        // Version-13 DC-normalized candidate operates on horizontal modular
        // deltas D[pos] = byte[pos] - byte[pos-stride] (row start: byte).
        let mut norm_cand: Option<(u32, u8)> = None;
        let mut bridge_cand: Option<(u32, u8)> = None;
        if self.norm_enabled && self.row_bytes != 0 {
            self.cur_row_start = self.is_row_start_off(self.row_off);
            self.cur_left = if self.cur_row_start {
                0
            } else {
                // SAFETY: a non-row-start byte has at least one earlier
                // channel-stride byte in the current row.
                unsafe { *self.buf.get_unchecked(pos - self.row_stride) }
            };
            if self.nlen > 0 {
                let next_d = if self.nptr < pos {
                    if self.v14 {
                        unsafe { *self.dbuf.get_unchecked(self.nptr) }
                    } else {
                        self.norm_d_at(self.nptr, self.nptr_off)
                    }
                } else {
                    0xff
                };
                if self.nptr < pos && next_d == self.last_d {
                    self.nlen += 1;
                    self.nptr += 1;
                    self.nptr_off += 1;
                    if self.nptr_off == self.row_bytes {
                        self.nptr_off = 0;
                    }
                } else {
                    if self.v16 && self.nlen >= 9 && pos >= 2 && self.nptr < pos - 1 {
                        let dist = (pos - 1) - self.nptr;
                        if self.bridge_row_ok(pos, dist) {
                            self.bridge_dist = dist;
                            self.bridge_left = 12;
                            self.bridge_streak = 0;
                            self.bridge_last1 = 0;
                            self.bridge_last2 = 0;
                            self.bridge_distinct = false;
                        } else {
                            self.clear_bridge();
                        }
                    }
                    self.nlen = 0;
                }
            }
            if self.v16
                && self.bridge_dist > 0
                && self.bridge_streak >= 3
                && self.bridge_distinct
                && self.bridge_row_ok(pos, self.bridge_dist)
            {
                let src = pos - self.bridge_dist;
                // SAFETY: `src < pos == dbuf.len()` for `dist >= 1`.
                let d_pred = unsafe { *self.dbuf.get_unchecked(src) };
                bridge_cand = Some((8, d_pred.wrapping_add(self.cur_left)));
            }
            if pos >= self.hash_len {
                let h = Self::hash_window(self.dwindow, self.hash_len) & self.norm_mask;
                // SAFETY: `norm_mask` matches the allocated table length.
                let cand = unsafe { *self.norm_table.get_unchecked(h) } as usize;
                unsafe {
                    *self.norm_table.get_unchecked_mut(h) = pos as u32;
                }
                if self.nlen == 0 && cand > 0 && cand < pos {
                    let max_back = cand.min(64);
                    let cand_off = cand % self.row_bytes;
                    if self.v14 {
                        let mut k = 0usize;
                        let dp = self.dbuf.as_ptr();
                        while k + 8 <= max_back {
                            let a = unsafe {
                                (dp.add(pos - 8 - k) as *const u64).read_unaligned()
                            };
                            let b = unsafe {
                                (dp.add(cand - 8 - k) as *const u64).read_unaligned()
                            };
                            let diff = u64::from_le(a) ^ u64::from_le(b);
                            if diff == 0 {
                                k += 8;
                            } else {
                                k += (diff.leading_zeros() >> 3) as usize;
                                break;
                            }
                        }
                        while k < max_back
                            && unsafe { *dp.add(pos - 1 - k) == *dp.add(cand - 1 - k) }
                        {
                            k += 1;
                        }
                        if k >= NORM_MIN_MATCH {
                            self.nlen = k as u32;
                            self.nptr = cand;
                            self.nptr_off = cand_off;
                        } else if self.v15
                            && self.hash_len == 6
                            && (k == 6 || k == 7)
                        {
                            let dprobe = unsafe { *dp.add(cand) };
                            if dprobe.wrapping_sub(9) < 239 {
                                let pred = dprobe.wrapping_add(self.cur_left);
                                let c = self.ch_tag;
                                self.norm_probe_state = 1
                                    | ((pred as u64) << 1)
                                    | ((c as u64) << 9);
                                if self.norm_probe_trials[c] >= 16
                                    && self.norm_probe_mask[c].count_ones() >= 15
                                {
                                    self.nlen = k as u32;
                                    self.nptr = cand;
                                    self.nptr_off = cand_off;
                                }
                            }
                        }
                    } else {
                        let mut k = 0usize;
                        let mut a_off = if self.row_off == 0 {
                            self.row_bytes - 1
                        } else {
                            self.row_off - 1
                        };
                        let mut c_off = if cand_off == 0 {
                            self.row_bytes - 1
                        } else {
                            cand_off - 1
                        };
                        while k < max_back {
                            let a = self.norm_d_at(pos - 1 - k, a_off);
                            let c = self.norm_d_at(cand - 1 - k, c_off);
                            if a != c {
                                break;
                            }
                            k += 1;
                            a_off = if a_off == 0 {
                                self.row_bytes - 1
                            } else {
                                a_off - 1
                            };
                            c_off = if c_off == 0 {
                                self.row_bytes - 1
                            } else {
                                c_off - 1
                            };
                        }
                        if k >= NORM_MIN_MATCH {
                            self.nlen = k as u32;
                            self.nptr = cand;
                            self.nptr_off = cand_off;
                        }
                    }
                }
            }
            if self.nlen > 0 && self.nptr < pos {
                let d_pred = if self.v14 {
                    unsafe { *self.dbuf.get_unchecked(self.nptr) }
                } else {
                    self.norm_d_at(self.nptr, self.nptr_off)
                };
                let pred = d_pred.wrapping_add(self.cur_left);
                let nl = self.nlen;
                if self.v14 || nl > best_len {
                    norm_cand = Some((nl, pred));
                }
            }
        }
        // Version-14 vertical-Up normalized candidate: V[pos] = byte[pos] -
        // byte[pos - row_bytes] after row 0 (row 0 stores raw bytes). Ties
        // prefer raw, then vertical, then horizontal.
        let mut vert_cand: Option<(u32, u8)> = None;
        if self.v14 && self.row_bytes != 0 {
            if self.vlen > 0 {
                if self.vptr < pos
                    && unsafe { *self.vbuf.get_unchecked(self.vptr) } == self.last_v
                {
                    self.vlen += 1;
                    self.vptr += 1;
                    if self.v_low && self.vlen >= 10 {
                        self.v_low = false;
                    }
                } else {
                    self.vlen = 0;
                    self.v_low = false;
                }
            }
            if pos >= self.hash_len {
                let h = Self::hash_window(self.vwindow, self.hash_len) & self.v_mask;
                // SAFETY: `v_mask` matches the allocated table length.
                let cand = unsafe { *self.v_table.get_unchecked(h) } as usize;
                unsafe {
                    *self.v_table.get_unchecked_mut(h) = pos as u32;
                };
                let mut confirmed = false;
                if self.vlen == 0 && cand >= NORM_MIN_MATCH && cand < pos
                    && pos >= NORM_MIN_MATCH
                {
                    // Materialized V bytes make confirmation one word compare.
                    let vp = self.vbuf.as_ptr();
                    let a = unsafe {
                        (vp.add(pos - NORM_MIN_MATCH) as *const u64).read_unaligned()
                    };
                    let b = unsafe {
                        (vp.add(cand - NORM_MIN_MATCH) as *const u64).read_unaligned()
                    };
                    if u64::from_le(a) == u64::from_le(b) {
                        self.vlen = NORM_MIN_MATCH as u32;
                        self.vptr = cand;
                        confirmed = true;
                    }
                }
                if !confirmed && self.v15 && self.vlen == 0 && cand >= 6 && cand < pos
                    && pos >= 6
                {
                    let vp = self.vbuf.as_ptr();
                    let same6 = unsafe {
                        (vp.add(pos - 6) as *const u32).read_unaligned()
                            == (vp.add(cand - 6) as *const u32).read_unaligned()
                            && (vp.add(pos - 2) as *const u16).read_unaligned()
                                == (vp.add(cand - 2) as *const u16).read_unaligned()
                    };
                    if same6 {
                        let pred_v = unsafe { *vp.add(cand) };
                        if pred_v.wrapping_sub(9) < 239 {
                            let c = self.ch_tag;
                            self.pv_probe_state =
                                1 | ((pred_v as u64) << 1) | ((c as u64) << 9);
                            if self.pv_trials[c] >= 16
                                && self.pv_mask[c].count_ones() >= 15
                            {
                                self.vlen = 6;
                                self.vptr = cand;
                                self.v_low = true;
                            }
                        }
                    }
                }
            }
            if self.vlen > 0 && self.vptr < pos && pos >= self.row_bytes {
                // SAFETY: `pos >= row_bytes` gives an above byte in `buf`,
                // and `vptr < pos` indexes a decoded V byte.
                let above = unsafe { *self.buf.get_unchecked(pos - self.row_bytes) };
                let v = unsafe { *self.vbuf.get_unchecked(self.vptr) };
                let pred = v.wrapping_add(above);
                if self.v15 && (self.vlen == 8 || self.vlen == 9) {
                    let c = self.ch_tag;
                    self.vert_ev_state =
                        1 | ((pred as u64) << 1) | ((c as u64) << 9);
                }
                vert_cand = Some((self.vlen, pred));
            }
        }
        // Version-14 second vertical difference candidate Z = B - 2U + UU.
        // Disabled structurally for rows 0 and 1 (pos < 2 * row_bytes).
        let mut z_cand: Option<(u32, u8)> = None;
        if self.v14 && self.row_bytes != 0 {
            let two_rows = self.row_bytes.saturating_mul(2);
            let z_min = two_rows.saturating_add(NORM_MIN_MATCH);
            if pos >= z_min {
                if self.zlen > 0 {
                    if self.zptr < pos
                        && unsafe { *self.zbuf.get_unchecked(self.zptr) } == self.last_z
                    {
                        self.zlen += 1;
                        self.zptr += 1;
                    } else {
                        self.zlen = 0;
                    }
                }
                if pos >= self.hash_len {
                    let h = Self::hash_window(self.zwindow, self.hash_len) & self.z_mask;
                    let cand = unsafe { *self.z_table.get_unchecked(h) } as usize;
                    unsafe {
                        *self.z_table.get_unchecked_mut(h) = pos as u32;
                    }
                    if self.zlen == 0 && cand >= z_min && cand < pos {
                        let zp = self.zbuf.as_ptr();
                        let a = unsafe {
                            (zp.add(pos - NORM_MIN_MATCH) as *const u64).read_unaligned()
                        };
                        let b = unsafe {
                            (zp.add(cand - NORM_MIN_MATCH) as *const u64).read_unaligned()
                        };
                        if u64::from_le(a) == u64::from_le(b) {
                            self.zlen = NORM_MIN_MATCH as u32;
                            self.zptr = cand;
                        }
                    }
                }
                if self.zlen > 0 && self.zptr < pos {
                    let u = unsafe { *self.buf.get_unchecked(pos - self.row_bytes) };
                    let uu = unsafe { *self.buf.get_unchecked(pos - two_rows) };
                    let base = u.wrapping_mul(2).wrapping_sub(uu);
                    let z = unsafe { *self.zbuf.get_unchecked(self.zptr) };
                    z_cand = Some((self.zlen, base.wrapping_add(z)));
                }
            }
        }
        // Version-15 same-column candidates share the previous two V reads
        // and the incrementally maintained channel tag.
        let mut tri_cand: Option<(u32, u8)> = None;
        let mut short_cand: Option<(u32, u8)> = None;
        let mut quad_cand: Option<(u32, u8)> = None;
        if self.v15 && self.row_bytes != 0 {
            let c = self.ch_tag;
            let three_rows = self.row_bytes * 3;
            if pos >= three_rows {
                let vp = self.vbuf.as_ptr();
                let v1b = unsafe { *vp.add(pos - self.row_bytes) };
                let v2b = unsafe { *vp.add(pos - self.row_bytes * 2) };
                let v1 = v1b as usize;
                let v2 = v2b as usize;
                let s_idx = (v2 << 8) | v1;
                let old = unsafe { *self.short_table.get_unchecked(s_idx) } as u64;
                let mut ss = s_idx as u64 | (old << 16) | (1u64 << 32);
                let support = ((old >> 10) & 3) as u32;
                let entry_c = ((old >> 8) & 3) as usize;
                let sv = (old & 0xff) as u32;
                // Ignore near-flat same-column differences where the existing
                // spatial predictors already predict at least as well.
                if support >= 2 && entry_c == c && sv.wrapping_sub(9) < 239 {
                    let above = unsafe { *self.buf.get_unchecked(pos - self.row_bytes) };
                    let pred = above.wrapping_add(sv as u8);
                    ss |= (1u64 << 33) | ((pred as u64) << 34);
                    if self.short_trials[c] >= 16
                        && self.short_mask[c].count_ones() >= 10
                    {
                        short_cand = Some((12, pred));
                    }
                }
                self.short_state = ss;
                let four_rows = self.row_bytes * 4;
                if pos >= four_rows {
                    let v3b = unsafe { *vp.add(pos - self.row_bytes * 3) };
                    let v3 = v3b as u32;
                    let k = (v3 << 16) | ((v2b as u32) << 8) | v1b as u32;
                    let tag = k ^ ((c as u32) << 24);
                    let set = (tag.wrapping_mul(0x9e37_79b1) >> 17) as usize;
                    let base = set << 1;
                    let e0 = unsafe { *self.tri_table.get_unchecked(base) };
                    let e1 = unsafe { *self.tri_table.get_unchecked(base + 1) };
                    const TAG_MASK: u64 = 0x03ff_ffff;
                    let w0 = e0 & (1u64 << 63) != 0
                        && ((e0 >> 8) & TAG_MASK) as u32 == tag;
                    let w1 = !w0
                        && e1 & (1u64 << 63) != 0
                        && ((e1 >> 8) & TAG_MASK) as u32 == tag;
                    let (slot, old, matched) = if w0 {
                        (base, e0, true)
                    } else if w1 {
                        (base + 1, e1, true)
                    } else if e0 & (1u64 << 63) == 0 {
                        (base, e0, false)
                    } else if e1 & (1u64 << 63) == 0 {
                        (base + 1, e1, false)
                    } else if ((e0 >> 34) & 7) <= ((e1 >> 34) & 7) {
                        (base, e0, false)
                    } else {
                        (base + 1, e1, false)
                    };
                    let mut ts =
                        (slot as u64) | ((tag as u64) << 16) | (1u64 << 52);
                    if matched {
                        let above =
                            unsafe { *self.buf.get_unchecked(pos - self.row_bytes) };
                        let pred = above.wrapping_add(old as u8);
                        ts |= (1u64 << 42) | (1u64 << 43) | ((pred as u64) << 44);
                        self.tri_old = old;
                        let hits = self.tri_mask[c].count_ones();
                        let up_hits = self.tri_up_mask[c].count_ones();
                        if self.tri_trials[c] >= 16
                            && self.tri_streak[c] >= 128
                            && hits >= 12
                            && hits >= up_hits + 4
                        {
                            tri_cand = Some((16, pred));
                        }
                    }
                    self.tri_state = ts;
                    let five_rows = self.row_bytes * 5;
                    if pos >= five_rows {
                        let v4b = unsafe { *vp.add(pos - self.row_bytes * 4) };
                        let v4 = v4b as u32;
                        let k4 = (v4 << 24)
                            | (v3 << 16)
                            | ((v2b as u32) << 8)
                            | v1b as u32;
                        let mix = k4 ^ ((c as u32).wrapping_mul(0x85ebca77));
                        let q_idx = (mix.wrapping_mul(0x9e37_79b1) >> 16) as usize;
                        let entry =
                            unsafe { *self.quad_table.get_unchecked(q_idx) };
                        let mut qs = (q_idx as u64)
                            | ((k4 as u64) << 16)
                            | ((c as u64) << 48)
                            | (1u64 << 59);
                        if entry & (1u64 << 63) != 0
                            && ((entry >> 8) & 0xffff_ffff) as u32 == k4
                            && ((entry >> 40) & 3) as usize == c
                        {
                            let succ_ok =
                                (entry as u32 & 0xff).wrapping_sub(9) < 239;
                            let key_ok = v1b.wrapping_sub(9) < 239
                                || v2b.wrapping_sub(9) < 239;
                            if succ_ok && key_ok {
                                let above = unsafe {
                                    *self.buf.get_unchecked(pos - self.row_bytes)
                                };
                                let pred = above.wrapping_add(entry as u8);
                                qs |= (1u64 << 50) | ((pred as u64) << 51);
                                if self.quad_trials[c] >= 16
                                    && self.quad_mask[c].count_ones() >= 12
                                {
                                    quad_cand = Some((20, pred));
                                }
                            }
                        }
                        self.quad_state = qs;
                    }
                }
            }
        }
        // R37: long same-column recurrence from the exact tag of the last
        // four same-column V values. Look up before inserting the current row;
        // cache a confirmed period q, shadow-score the prediction and only
        // present it as origin 6 when locked and strictly longer.
        let mut rec_cand: Option<(u32, u8)> = None;
        if self.v16 && self.row_bytes != 0 {
            let rb = self.row_bytes;
            if self.rec_state.len() < rb {
                self.rec_state.resize(rb, Rec37State::default());
            }
            let off = self.row_off;
            self.rec_state[off].pred_ok = false;
            let y = self.rec_row as usize;
            if y >= 5 {
                let vp = self.vbuf.as_ptr();
                let v1 = unsafe { *vp.add(pos - rb) };
                let v2 = unsafe { *vp.add(pos - 2 * rb) };
                let v3 = unsafe { *vp.add(pos - 3 * rb) };
                let v4 = unsafe { *vp.add(pos - 4 * rb) };
                let key4 = (v1 as u32)
                    | ((v2 as u32) << 8)
                    | ((v3 as u32) << 16)
                    | ((v4 as u32) << 24);
                let tag = (key4 as u64) | self.rec_coord[off];
                let h = tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
                let slot = ((h ^ (h >> 32)) as usize) & 65535;
                let old_y = self.rec_y[slot];
                let old_tag = self.rec_tag[slot];
                if !(v1 == v2 && v2 == v3 && v3 == v4)
                    && old_y != 0
                    && old_tag == tag
                {
                    let yp = old_y as usize;
                    if y > yp {
                        let q = y - yp;
                        if q <= 96 && y >= q + 5 {
                            let ok = unsafe {
                                *vp.add(pos - rb) == *vp.add(pos - (q + 1) * rb)
                                    && *vp.add(pos - 2 * rb)
                                        == *vp.add(pos - (q + 2) * rb)
                                    && *vp.add(pos - 3 * rb)
                                        == *vp.add(pos - (q + 3) * rb)
                                    && *vp.add(pos - 4 * rb)
                                        == *vp.add(pos - (q + 4) * rb)
                            };
                            if ok {
                                let st = unsafe { self.rec_state.get_unchecked_mut(off) };
                                if st.q != q as u8 {
                                    st.q = q as u8;
                                    st.hist = 0;
                                    st.filled = 0;
                                    st.locked = false;
                                }
                            }
                        }
                    }
                }
                self.rec_tag[slot] = tag;
                self.rec_y[slot] = y as u32;
            }
            let q = self.rec_state[off].q as usize;
            if q > 0 && y >= q + 5 {
                let vp = self.vbuf.as_ptr();
                let ok = unsafe {
                    *vp.add(pos - rb) == *vp.add(pos - (q + 1) * rb)
                        && *vp.add(pos - 2 * rb) == *vp.add(pos - (q + 2) * rb)
                        && *vp.add(pos - 3 * rb) == *vp.add(pos - (q + 3) * rb)
                        && *vp.add(pos - 4 * rb) == *vp.add(pos - (q + 4) * rb)
                };
                if ok {
                    let st = unsafe { self.rec_state.get_unchecked_mut(off) };
                    let vsrc = unsafe { *vp.add(pos - q * rb) };
                    let above = unsafe { *self.buf.get_unchecked(pos - rb) };
                    let pred = above.wrapping_add(vsrc);
                    st.pred = pred;
                    st.pred_ok = true;
                    if st.locked {
                        rec_cand = Some((12, pred));
                    }
                }
            }
        }
        if self.v14 {
            let mut chosen_len = if best_len > 0 && best_ptr < pos {
                best_len
            } else {
                0
            };
            let mut chosen_pred = if chosen_len > 0 {
                Some(self.buf[best_ptr])
            } else {
                None
            };
            let mut chosen_origin = origin;
            if let Some((vl, vp)) = vert_cand {
                let evidence = self.v15
                    && self.vert_ev_trials[self.ch_tag] >= 16
                    && self.vert_ev_mask[self.ch_tag].count_ones() >= 15;
                let low_ok = self.v15 && self.v_low && vl >= 6;
                if vl > chosen_len
                    && (self.hash_len != 6 || vl >= 10 || evidence || low_ok)
                {
                    chosen_len = vl;
                    chosen_pred = Some(vp);
                    chosen_origin = 3;
                }
            }
            if let Some((zl, zp)) = z_cand {
                if zl > chosen_len && (self.hash_len != 6 || zl >= 9) {
                    chosen_len = zl;
                    chosen_pred = Some(zp);
                    chosen_origin = 4;
                }
            }
            if let Some((nl, np)) = norm_cand {
                if nl > chosen_len {
                    chosen_len = nl;
                    chosen_pred = Some(np);
                    chosen_origin = 2;
                }
            }
            if let Some((bl, bp)) = bridge_cand {
                if bl > chosen_len {
                    chosen_len = bl;
                    chosen_pred = Some(bp);
                    chosen_origin = 2;
                }
            }
            if let Some((tl, tp)) = tri_cand {
                if tl > chosen_len {
                    chosen_len = tl;
                    chosen_pred = Some(tp);
                    chosen_origin = 5;
                }
            }
            if let Some((sl, sp)) = short_cand {
                if sl > chosen_len {
                    chosen_len = sl;
                    chosen_pred = Some(sp);
                    chosen_origin = 5;
                }
            }
            if let Some((ql, qp)) = quad_cand {
                if ql > chosen_len {
                    chosen_len = ql;
                    chosen_pred = Some(qp);
                    chosen_origin = 5;
                }
            }
            if let Some((rl, rp)) = rec_cand {
                if rl > chosen_len {
                    chosen_len = rl;
                    chosen_pred = Some(rp);
                    chosen_origin = 6;
                }
            }
            if let Some(pred) = chosen_pred {
                self.valid = true;
                self.len = chosen_len;
                self.pred = pred;
                self.origin = chosen_origin;
            } else {
                self.valid = false;
                self.len = 0;
                self.origin = 0;
            }
        } else if let Some((nl, pred)) = norm_cand {
            self.valid = true;
            self.len = nl;
            self.pred = pred;
            self.origin = 2;
        } else if best_len > 0 && best_ptr < pos {
            self.valid = true;
            self.len = best_len;
            self.pred = self.buf[best_ptr];
            self.origin = origin;
        } else {
            self.valid = false;
            self.len = 0;
            self.origin = 0;
        }
        let offset = if self.v16 && self.origin == 6 {
            768
        } else if self.v15 && self.origin == 5 {
            640
        } else {
            0
        };
        self.match_base = (self.len.min(15) as usize) * 8 + offset;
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
        let idx = self.match_base + bitpos as usize;
        let pc = self.sm.p(idx);
        self.sm_idx = idx;
        self.pbit = pbit as u8;
        self.bit_valid = true;
        Some(if pbit == 1 { pc } else { 4096 - pc })
    }

    /// Match-lite equivalent of `predict_bit` followed by a clamped stretch
    /// lookup: reads the raw counter value and indexes the padded stretch
    /// table directly, avoiding the clamp branch.
    #[inline(always)]
    pub fn predict_bit_stretch(
        &mut self,
        bitpos: u32,
        prefix: u32,
        stretch: &[i16; 4097],
    ) -> Option<i32> {
        self.bit_valid = false;
        if !self.valid {
            return None;
        }
        let expected = (1u32 << bitpos) | ((self.pred as u32) >> (8 - bitpos));
        if prefix != expected {
            return None;
        }
        let pbit = ((self.pred as u32) >> (7 - bitpos)) & 1;
        let idx = self.match_base + bitpos as usize;
        let raw = self.sm.raw_premasked(idx);
        self.sm_idx = idx;
        self.pbit = pbit as u8;
        self.bit_valid = true;
        let pos = if pbit == 1 { raw } else { 4096 - raw };
        Some(unsafe { *stretch.get_unchecked(pos) as i32 })
    }

    #[inline(always)]
    pub fn update_bit(&mut self, bit: u32) {
        if self.bit_valid {
            self.sm
                .update(self.sm_idx, (bit == self.pbit as u32) as u32);
        }
    }

    /// Bulk equivalent of eight predict/update-bit pairs for a byte coded
    /// without model prediction (bypass path). Byte-identical to the scalar
    /// loop, including final bit_valid/sm_idx/pbit state.
    #[inline]
    pub fn bypass_byte_bits(&mut self, byte: u8) {
        if !self.valid {
            self.bit_valid = false;
            return;
        }
        let eq = ((self.pred ^ byte).leading_zeros() as usize).min(8);
        let base = self.match_base;
        for k in 0..eq {
            self.sm.update(base + k, 1);
        }
        if eq < 8 {
            self.sm.update(base + eq, 0);
        }
        let last = eq.min(7);
        self.sm_idx = base + last;
        self.pbit = (((self.pred as u32) >> (7 - last)) & 1) as u8;
        self.bit_valid = eq >= 7;
    }

    /// Record the byte that was just coded.
    /// Issue the next-byte hash-table prefetch early (called at the final
    /// bit update, before the expensive model updates that follow). Reads the
    /// incoming byte without mutating byte-boundary state.
    #[inline]
    pub fn prefetch_after_byte(&mut self, byte: u8) {
        if !self.lite || self.row_bytes == 0 {
            return;
        }
        let raw_pos = self.buf.len() + 1;
        if raw_pos >= self.hash_len {
            let window = (self.window << 8) | byte as u64;
            let h = Self::hash_window(window, self.hash_len) & self.mask;
            crate::tables::prefetch_l1_ptr(unsafe { self.table.as_ptr().add(h) });
            let d = if self.cur_row_start {
                byte
            } else {
                byte.wrapping_sub(self.cur_left)
            };
            let dwindow = (self.dwindow << 8) | d as u64;
            let hn = Self::hash_window(dwindow, self.hash_len) & self.norm_mask;
            crate::tables::prefetch_l1_ptr(unsafe { self.norm_table.as_ptr().add(hn) });
            self.next_raw_idx = h;
            self.next_norm_idx = hn;
            self.prefetch_done = true;
        }
    }

    /// Dedicated end-of-byte path for the match-lite profile.
    #[inline(always)]
    pub(crate) fn end_byte_lite(&mut self, byte: u8) {
        self.window = (self.window << 8) | byte as u64;
        if self.row_bytes != 0 {
            let d = if self.cur_row_start {
                byte
            } else {
                byte.wrapping_sub(self.cur_left)
            };
            self.dwindow = (self.dwindow << 8) | d as u64;
            self.last_d = d;
            if !self.prefetch_done {
                let next_pos = self.buf.len() + 1;
                if next_pos >= self.hash_len {
                    let h = Self::hash_window(self.window, self.hash_len) & self.mask;
                    crate::tables::prefetch_l1_ptr(unsafe {
                        self.table.as_ptr().add(h)
                    });
                    self.next_raw_idx = h;
                    if self.norm_enabled {
                        let hn =
                            Self::hash_window(self.dwindow, self.hash_len) & self.norm_mask;
                        crate::tables::prefetch_l1_ptr(unsafe {
                            self.norm_table.as_ptr().add(hn)
                        });
                        self.next_norm_idx = hn;
                    }
                }
            }
            self.prefetch_done = false;
            self.dbuf.push(d);
            self.row_off += 1;
            if self.row_off == self.row_bytes {
                self.row_off = 0;
                self.ch_tag = 0;
                self.rec_row = self.rec_row.wrapping_add(1);
            } else {
                self.ch_tag += 1;
                if self.ch_tag >= self.row_stride {
                    self.ch_tag = 0;
                }
            }
        }
        self.buf.push(byte);
    }

    #[inline(always)]
    pub fn end_byte(&mut self, byte: u8) {
        if self.lite {
            self.end_byte_lite(byte);
        } else {
            self.end_byte_general(byte);
        }
    }

    #[inline(never)]
    fn end_byte_general(&mut self, byte: u8) {
        self.window = (self.window << 8) | byte as u64;
        if self.norm_enabled && self.row_bytes != 0 {
            let d = if self.cur_row_start {
                byte
            } else {
                byte.wrapping_sub(self.cur_left)
            };
            self.dwindow = (self.dwindow << 8) | d as u64;
            self.last_d = d;
            if self.v16 && self.bridge_dist > 0 {
                let pos = self.buf.len();
                if self.bridge_row_ok(pos, self.bridge_dist) {
                    let src = pos - self.bridge_dist;
                    let pred_d = unsafe { *self.dbuf.get_unchecked(src) };
                    if pred_d == d {
                        if self.bridge_streak >= 2 {
                            self.bridge_distinct = !(
                                self.bridge_last2 == self.bridge_last1
                                    && self.bridge_last1 == d
                            );
                        }
                        self.bridge_last2 = self.bridge_last1;
                        self.bridge_last1 = d;
                        self.bridge_streak = self.bridge_streak.saturating_add(1);
                    } else {
                        self.bridge_streak = 0;
                        self.bridge_distinct = false;
                    }
                } else {
                    self.clear_bridge();
                }
                if self.bridge_dist > 0 {
                    if self.bridge_left <= 1 {
                        self.clear_bridge();
                    } else {
                        self.bridge_left -= 1;
                    }
                }
            }
            if self.v14 {
                self.dbuf.push(d);
            }
            if self.v14 {
                let idx = self.buf.len();
                let v = if idx < self.row_bytes {
                    byte
                } else {
                    byte.wrapping_sub(unsafe { *self.buf.get_unchecked(idx - self.row_bytes) })
                };
                self.vwindow = (self.vwindow << 8) | v as u64;
                self.last_v = v;
                self.vbuf.push(v);
                if self.pv_probe_state != 0 {
                    let ev = self.pv_probe_state;
                    self.pv_probe_state = 0;
                    let c = ((ev >> 9) & 3) as usize;
                    let pred_v = ((ev >> 1) & 0xff) as u8;
                    let hit = (pred_v == v) as u32;
                    self.pv_mask[c] = ((self.pv_mask[c] << 1) | hit) & 0xffff;
                    if self.pv_trials[c] < 16 {
                        self.pv_trials[c] += 1;
                    }
                }
                let ts = self.tri_state;
                let ss = self.short_state;
                let qs = self.quad_state;
                if (ts | ss | qs) != 0 {
                    let c = self.ch_tag;
                    if ts != 0 {
                        let matched = ts & (1u64 << 42) != 0;
                        let tag = ((ts >> 16) & 0x03ff_ffff) as u32;
                        let slot = (ts & 0xffff) as usize;
                        let old = self.tri_old;
                        let above =
                            unsafe { *self.buf.get_unchecked(idx - self.row_bytes) };
                        let cand_hit = if ts & (1u64 << 43) != 0
                            && (((ts >> 44) & 0xff) as u8 == byte)
                        {
                            1u32
                        } else {
                            0u32
                        };
                        let up_hit = (above == byte) as u32;
                        self.tri_mask[c] =
                            ((self.tri_mask[c] << 1) | cand_hit) & 0xffff;
                        self.tri_up_mask[c] =
                            ((self.tri_up_mask[c] << 1) | up_hit) & 0xffff;
                        if self.tri_trials[c] < 16 {
                            self.tri_trials[c] += 1;
                        }
                        if cand_hit != 0 {
                            self.tri_streak[c] =
                                self.tri_streak[c].saturating_add(1);
                        } else {
                            self.tri_streak[c] = 0;
                        }
                        let keybits =
                            (1u64 << 63) | ((tag as u64) << 8);
                        let entry = if matched {
                            let sup = (old >> 34) & 7;
                            let old_succ = old as u8;
                            if old_succ == v {
                                keybits
                                    | (((sup + 1).min(7)) << 34)
                                    | v as u64
                            } else if sup > 2 {
                                keybits | ((sup - 2) << 34) | old_succ as u64
                            } else {
                                keybits | (1u64 << 34) | v as u64
                            }
                        } else {
                            keybits | (1u64 << 34) | v as u64
                        };
                        unsafe {
                            *self.tri_table.get_unchecked_mut(slot) = entry;
                        }
                    }
                    if ss != 0 {
                        let cand_hit = if ss & (1u64 << 33) != 0
                            && (((ss >> 34) & 0xff) as u8 == byte)
                        {
                            1u32
                        } else {
                            0u32
                        };
                        self.short_mask[c] =
                            ((self.short_mask[c] << 1) | cand_hit) & 0xffff;
                        if self.short_trials[c] < 16 {
                            self.short_trials[c] += 1;
                        }
                        let idx16 = (ss & 0xffff) as usize;
                        let old = ((ss >> 16) & 0xffff) as u32;
                        let support = (old >> 10) & 3;
                        let entry_c = ((old >> 8) & 3) as usize;
                        let succ = (old & 0xff) as u8;
                        let new_support = if support == 0 || entry_c != c {
                            1u32
                        } else if succ == v {
                            (support + 1).min(3)
                        } else {
                            1u32
                        };
                        let new_entry = ((new_support << 10) | ((c as u32) << 8)
                            | v as u32) as u16;
                        if new_entry != old as u16 {
                            unsafe {
                                *self.short_table.get_unchecked_mut(idx16) =
                                    new_entry;
                            }
                        }
                    }
                    if qs != 0 {
                        let slot = (qs & 0xffff) as usize;
                        let key = ((qs >> 16) & 0xffff_ffff) as u32;
                        if qs & (1u64 << 50) != 0 {
                            let above =
                                unsafe { *self.buf.get_unchecked(idx - self.row_bytes) };
                            let probe = ((qs >> 51) & 0xff) as u8 == byte;
                            let win = (probe && above != byte) as u32;
                            self.quad_mask[c] =
                                ((self.quad_mask[c] << 1) | win) & 0xffff;
                            if self.quad_trials[c] < 16 {
                                self.quad_trials[c] += 1;
                            }
                        }
                        let entry = (1u64 << 63)
                            | ((c as u64) << 40)
                            | ((key as u64) << 8)
                            | v as u64;
                        unsafe {
                            *self.quad_table.get_unchecked_mut(slot) = entry;
                        }
                    }
                }
                let two_rows = self.row_bytes.saturating_mul(2);
                let z = if idx < two_rows {
                    byte
                } else {
                    byte.wrapping_sub(
                        unsafe { *self.buf.get_unchecked(idx - self.row_bytes) }
                            .wrapping_mul(2),
                    )
                    .wrapping_add(unsafe { *self.buf.get_unchecked(idx - two_rows) })
                };
                self.zwindow = (self.zwindow << 8) | z as u64;
                self.last_z = z;
                self.zbuf.push(z);
            }
            if self.v16 && !self.rec_state.is_empty() {
                let st = &mut self.rec_state[self.row_off];
                if st.pred_ok {
                    let hit = st.pred == byte;
                    st.pred_ok = false;
                    st.hist = ((st.hist << 1) | hit as u8) & 0x0f;
                    if st.locked {
                        if st.hist.count_ones() <= 2 {
                            st.locked = false;
                            st.hist = 0;
                            st.filled = 0;
                        }
                    } else {
                        if st.filled < 4 {
                            st.filled += 1;
                        }
                        if st.filled == 4 && st.hist == 0x0f {
                            st.locked = true;
                        }
                    }
                }
            }
            self.row_off += 1;
            if self.row_off == self.row_bytes {
                self.row_off = 0;
                self.ch_tag = 0;
                self.rec_row = self.rec_row.wrapping_add(1);
            } else {
                self.ch_tag += 1;
                if self.ch_tag >= self.row_stride {
                    self.ch_tag = 0;
                }
            }
        }
        if self.vert_ev_state != 0 {
            let ev = self.vert_ev_state;
            self.vert_ev_state = 0;
            let c = ((ev >> 9) & 3) as usize;
            let pred = ((ev >> 1) & 0xff) as u8;
            let hit = (pred == byte) as u32;
            self.vert_ev_mask[c] = ((self.vert_ev_mask[c] << 1) | hit) & 0xffff;
            if self.vert_ev_trials[c] < 16 {
                self.vert_ev_trials[c] += 1;
            }
        }
        if self.norm_probe_state != 0 {
            let ev = self.norm_probe_state;
            self.norm_probe_state = 0;
            let c = ((ev >> 9) & 3) as usize;
            let pred = ((ev >> 1) & 0xff) as u8;
            let hit = (pred == byte) as u32;
            self.norm_probe_mask[c] =
                ((self.norm_probe_mask[c] << 1) | hit) & 0xffff;
            if self.norm_probe_trials[c] < 16 {
                self.norm_probe_trials[c] += 1;
            }
        }
        self.buf.push(byte);
        if self.v14 && self.row_bytes != 0 {
            debug_assert_eq!(self.dbuf.len(), self.buf.len());
            debug_assert_eq!(self.vbuf.len(), self.buf.len());
            debug_assert_eq!(self.zbuf.len(), self.buf.len());
        }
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
    fn rolling_window_hash_matches_old_hash_for_lengths() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut payload = vec![0u8; 10_001];
        for v in payload.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (seed >> 33) as u8;
        }
        for len in [4usize, 6, 8] {
            let mut window = 0u64;
            for i in 0..payload.len() {
                if i >= len {
                    let old = MatchModel::hash(&payload[i - len..i]);
                    let new = MatchModel::hash_window(window, len);
                    assert_eq!(old, new, "len {len} pos {i}");
                }
                window = (window << 8) | payload[i] as u64;
            }
        }
    }

    #[test]
    fn rolling_window_matches_old_model_state_machine() {
        let mut seed = 0x1234_5678u64;
        let mut payload = vec![0u8; 4096];
        for v in payload.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (seed >> 33) as u8;
        }
        for total in [1024usize, 1 << 20] {
            let mut m = MatchModel::new(total, 9);
            let mut win = 0u64;
            for (pos, &b) in payload.iter().enumerate() {
                m.begin_byte();
                if pos >= m.hash_len {
                    let old = MatchModel::hash(&m.buf[pos - m.hash_len..pos]);
                    let new = MatchModel::hash_window(win, m.hash_len);
                    assert_eq!(old, new, "total {total} pos {pos}");
                }
                m.end_byte(b);
                win = (win << 8) | b as u64;
            }
        }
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

    #[test]
    fn v14_vertical_domain_tracks_rows_for_all_widths_and_channels() {
        for &ch in &[1usize, 2, 3, 4] {
            for &w in &[1usize, 2, 3, 255, 256] {
                let row_bytes = w * ch;
                let mut m = MatchModel::new(row_bytes * 24, 14);
                m.configure(w, ch, false);
                let mut seed = 0x1234_5678_9abc_def0u64;
                let mut step = vec![0u8; row_bytes];
                for v in step.iter_mut() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *v = (seed >> 33) as u8;
                }
                if step.iter().all(|&v| v == 0) {
                    step[0] = 37;
                }
                let mut above = vec![0u8; row_bytes];
                for (i, v) in above.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    *v = ((seed >> 33) as u8).wrapping_add(i as u8);
                }
                let mut matched = 0usize;
                let mut saw_origin = false;
                for y in 0..24 {
                    for x in 0..row_bytes {
                        let byte = if y == 0 {
                            above[x]
                        } else {
                            above[x].wrapping_add(step[x])
                        };
                        m.begin_byte();
                        if y >= 2 && m.valid && m.origin == 3 {
                            saw_origin = true;
                            if m.pred == byte {
                                matched += 1;
                            }
                        }
                        m.end_byte(byte);
                        above[x] = byte;
                    }
                    assert_eq!(m.buf.len(), (y + 1) * row_bytes);
                    assert_eq!(m.vbuf.len(), m.buf.len());
                }
                assert!(saw_origin, "w={w} ch={ch}: vertical origin never selected");
                assert!(matched > 0, "w={w} ch={ch}: vertical domain never predicted");
            }
        }
    }

    #[test]
    fn v14_vertical_domain_respects_planar_row_stride() {
        for &w in &[3usize, 256] {
            let mut m = MatchModel::new(w * 10, 14);
            m.configure(w, 3, true);
            let step: Vec<u8> = (0..w).map(|x| (x * 13 + 7) as u8).collect();
            let mut above: Vec<u8> = (0..w).map(|x| (x * 5 + 11) as u8).collect();
            for y in 0..10 {
                for x in 0..w {
                    let byte = if y == 0 {
                        above[x]
                    } else {
                        above[x].wrapping_add(step[x])
                    };
                    m.begin_byte();
                    m.end_byte(byte);
                    above[x] = byte;
                }
            }
            assert_eq!(m.row_bytes, w);
            assert_eq!(m.row_stride, 1);
            assert_eq!(m.vbuf.len(), m.buf.len());
        }
    }

    #[test]
    fn v14_second_difference_domain_respects_row_border() {
        let w = 17usize;
        let ch = 3usize;
        let row_bytes = w * ch;
        let mut m = MatchModel::new(row_bytes * 14, 14);
        m.configure(w, ch, false);
        let mut seed = 0xdead_beef_cafe_1234u64;
        let mut zpat = vec![0u8; row_bytes];
        for v in zpat.iter_mut() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (seed >> 33) as u8;
        }
        let mut rows = vec![vec![0u8; row_bytes]; 4];
        for y in 0..2 {
            for v in rows[y].iter_mut() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = (seed >> 33) as u8;
            }
        }
        let mut saw_origin4 = false;
        let mut matched = 0usize;
        for y in 0..14 {
            if y >= 2 {
                for x in 0..row_bytes {
                    let r = (2usize.wrapping_mul(rows[(y - 1) & 3][x] as usize))
                        .wrapping_sub(rows[(y - 2) & 3][x] as usize)
                        .wrapping_add(zpat[x] as usize);
                    rows[y & 3][x] = (r & 0xff) as u8;
                }
            }
            for x in 0..row_bytes {
                let byte = rows[y & 3][x];
                m.begin_byte();
                if y < 2 {
                    assert_ne!(m.origin, 4, "Z domain must be disabled on row {y}");
                } else if m.valid && m.origin == 4 {
                    saw_origin4 = true;
                    if m.pred == byte {
                        matched += 1;
                    }
                }
                m.end_byte(byte);
            }
            assert_eq!(m.zbuf.len(), m.buf.len());
        }
        assert!(saw_origin4, "Z domain never selected");
        assert!(matched > 0, "Z domain never predicted correctly");
    }

    #[test]
    fn v15_vertical_triple_successor_predicts_after_stability_gate() {
        for &ch in &[1usize, 2, 3, 4] {
            let w = 3usize;
            let row_bytes = w * ch;
            let rows = 160usize;
            let mut m = MatchModel::new(row_bytes * rows, 15);
            m.configure(w, ch, false);
            // Isolate the new candidate by disabling the legacy hashed domains.
            m.hash_len = usize::MAX;
            let delta: Vec<u8> = (0..row_bytes)
                .map(|i| ((i * 37 + 11) & 0xff) as u8)
                .collect();
            let mut above = vec![0u8; row_bytes];
            let mut saw_origin5 = false;
            let mut matched = 0usize;
            for _y in 0..rows {
                for off in 0..row_bytes {
                    let byte = above[off].wrapping_add(delta[off]);
                    m.begin_byte();
                    if m.valid && m.origin == 5 {
                        saw_origin5 = true;
                        if m.pred == byte {
                            matched += 1;
                        }
                    }
                    m.end_byte(byte);
                    above[off] = byte;
                }
            }
            assert!(saw_origin5, "ch={ch}: origin 5 never selected");
            assert!(matched > 0, "ch={ch}: origin 5 never predicted");
        }
    }

    #[test]
    fn v15_short_vertical_recurrence_predicts_and_respects_magnitude_gate() {
        for &ch in &[1usize, 2, 3, 4] {
            let w = 3usize;
            let row_bytes = w * ch;
            let rows = 60usize;
            let mut m = MatchModel::new(row_bytes * rows, 15);
            m.configure(w, ch, false);
            m.hash_len = usize::MAX;
            let delta: Vec<u8> = (0..row_bytes)
                .map(|i| ((i * 53 + 29) & 0xff) as u8 | 16)
                .collect();
            let mut above = vec![0u8; row_bytes];
            let mut saw_len12 = false;
            let mut matched = 0usize;
            for _y in 0..rows {
                for off in 0..row_bytes {
                    let byte = above[off].wrapping_add(delta[off]);
                    m.begin_byte();
                    if m.valid && m.origin == 5 && m.len == 12 {
                        saw_len12 = true;
                        if m.pred == byte {
                            matched += 1;
                        }
                    }
                    m.end_byte(byte);
                    above[off] = byte;
                }
            }
            assert!(saw_len12, "ch={ch}: length-12 candidate never selected");
            assert!(matched > 0, "ch={ch}: length-12 candidate never predicted");
        }
        // Near-flat vertical differences are ignored by the magnitude gate.
        let mut m = MatchModel::new(16 * 32, 15);
        m.configure(4, 1, false);
        m.hash_len = usize::MAX;
        let mut above = [0u8; 4];
        for _ in 0..32 {
            for off in 0..4 {
                let byte = above[off].wrapping_add(2);
                m.begin_byte();
                assert!(!(m.valid && m.origin == 5 && m.len == 12));
                m.end_byte(byte);
                above[off] = byte;
            }
        }
    }

    #[test]
    fn v15_short_vertical_support_saturates_and_conflict_resets() {
        let mut m = MatchModel::new(32, 15);
        m.configure(1, 1, false);
        m.hash_len = usize::MAX;
        let mut above = 0u8;
        for _y in 0..6 {
            let byte = above.wrapping_add(20);
            m.begin_byte();
            m.end_byte(byte);
            above = byte;
        }
        let idx = (20usize << 8) | 20;
        let entry = m.short_table[idx] as u32;
        assert_eq!((entry >> 10) & 3, 3, "support should saturate at 3");
        assert_eq!(entry & 0xff, 20);
        // Conflict successor replaces the entry with support 1.
        let byte = above.wrapping_add(30);
        m.begin_byte();
        m.end_byte(byte);
        let entry = m.short_table[idx] as u32;
        assert_eq!((entry >> 10) & 3, 1);
        assert_eq!(entry & 0xff, 30);
    }

    #[test]
    fn v15_two_way_vertical_table_replacement_and_support() {
        fn setup() -> (MatchModel, usize, u32) {
            let mut m = MatchModel::new(64, 15);
            m.configure(1, 1, false);
            m.hash_len = usize::MAX;
            let vs = [0u8, 1, 2, 3];
            let mut acc = 0u8;
            for &v in &vs {
                acc = acc.wrapping_add(v);
                m.begin_byte();
                m.end_byte(acc);
            }
            let key = ((vs[1] as u32) << 16) | ((vs[2] as u32) << 8) | vs[3] as u32;
            let tag = key;
            let set = (tag.wrapping_mul(0x9e37_79b1) >> 17) as usize;
            (m, set << 1, tag)
        }
        fn entry(tag: u32, support: u64, succ: u8) -> u64 {
            (1u64 << 63) | (support << 34) | ((tag as u64) << 8) | succ as u64
        }
        // Victim preference: invalid way, then smaller support, tie way 0.
        for case in 0..3 {
            let (mut m, base, tag) = setup();
            let other0 = tag ^ 0x1000;
            let other1 = tag ^ 0x2000;
            let (e0, e1, expect) = match case {
                0 => (entry(other0, 7, 9), 0u64, base + 1),
                1 => (entry(other0, 5, 9), entry(other1, 2, 9), base + 1),
                _ => (entry(other0, 3, 9), entry(other1, 3, 9), base),
            };
            m.tri_table[base] = e0;
            m.tri_table[base + 1] = e1;
            m.begin_byte();
            assert_eq!((m.tri_state & 0xffff) as usize, expect, "case {case}");
            assert!(m.tri_state & (1u64 << 42) == 0, "case {case}");
            m.end_byte(6u8.wrapping_add(4));
            let got = m.tri_table[expect];
            assert_eq!(((got >> 8) & 0x03ff_ffff) as u32, tag, "case {case}");
            assert_eq!((got >> 34) & 7, 1, "case {case}");
            assert_eq!(got as u8, 4, "case {case}");
        }
        // Matched full key: equal increments, conflict -2 keeps, at zero replaces.
        let cases = [(4u8, 2u64, 4u8, 3u64, 4u8), (9, 4, 9, 2, 4), (9, 2, 4, 1, 4)];
        for (old_succ, old_sup, want_succ, want_sup, _) in cases {
            let (mut m, base, tag) = setup();
            m.tri_table[base] = entry(tag, old_sup, old_succ);
            m.tri_table[base + 1] = 0;
            m.begin_byte();
            assert!(m.tri_state & (1u64 << 42) != 0);
            assert_eq!((m.tri_state & 0xffff) as usize, base);
            m.end_byte(6u8.wrapping_add(4));
            let got = m.tri_table[base];
            assert_eq!(got as u8, want_succ);
            assert_eq!((got >> 34) & 7, want_sup);
        }
    }

    #[test]
    fn v15_four_delta_successor_predicts_and_respects_gates() {
        for &ch in &[1usize, 2, 3, 4] {
            let w = 3usize;
            let row_bytes = w * ch;
            let rows = 40usize;
            let mut m = MatchModel::new(row_bytes * rows, 15);
            m.configure(w, ch, false);
            m.hash_len = usize::MAX;
            let delta: Vec<u8> = (0..row_bytes)
                .map(|i| (20 + i * 7) as u8)
                .collect();
            let mut above = vec![0u8; row_bytes];
            let mut saw_len20 = false;
            let mut matched = 0usize;
            for _y in 0..rows {
                for off in 0..row_bytes {
                    let byte = above[off].wrapping_add(delta[off]);
                    m.begin_byte();
                    if m.valid && m.origin == 5 && m.len == 20 {
                        saw_len20 = true;
                        if m.pred == byte {
                            matched += 1;
                        }
                    }
                    m.end_byte(byte);
                    above[off] = byte;
                }
            }
            assert!(saw_len20, "ch={ch}: length-20 candidate never selected");
            assert!(matched > 0, "ch={ch}: length-20 candidate never predicted");
        }
        // Near-flat differences are filtered by both magnitude gates.
        let mut m = MatchModel::new(4 * 40, 15);
        m.configure(4, 1, false);
        m.hash_len = usize::MAX;
        let mut above = [0u8; 4];
        for _ in 0..40 {
            for off in 0..4 {
                let byte = above[off].wrapping_add(2);
                m.begin_byte();
                assert!(!(m.valid && m.origin == 5 && m.len == 20));
                m.end_byte(byte);
                above[off] = byte;
            }
        }
    }

    #[test]
    fn v15_vertical_short_proposal_evidence_tracks_hits() {
        let w = 8usize;
        let rows = 4usize;
        let row_bytes = w;
        let mut m = MatchModel::new(row_bytes * rows, 15);
        m.configure(w, 1, false);
        m.hash_len = 6;
        // Row 0: bytes 20, V=20. Row 1: bytes 40, V=20.
        for _ in 0..2 {
            for _ in 0..w {
                let byte = if m.buf.is_empty() { 20 } else { 40 };
                m.begin_byte();
                m.end_byte(byte);
            }
        }
        // Each subsequent byte gets a synthetic length-9 proposal.
        for pos in row_bytes * 2..row_bytes * rows {
            m.vlen = 8;
            m.vptr = pos - 2;
            m.begin_byte();
            assert!(m.vert_ev_state & 1 != 0, "proposal at {pos} not tracked");
            let pred = ((m.vert_ev_state >> 1) & 0xff) as u8;
            m.end_byte(pred);
        }
        assert_eq!(m.vert_ev_trials[0], 16);
        assert_eq!(m.vert_ev_mask[0].count_ones(), 16);
        assert!(m.vert_ev_mask[0].count_ones() >= 14);
    }

    #[test]
    fn v15_norm_six_byte_probe_evidence_tracks_hits() {
        let mut m = MatchModel::new(1024, 15);
        m.configure(8, 1, false);
        assert_eq!(m.hash_len, 6);
        for i in 0..16usize {
            m.begin_byte();
            let pred = (20 + i * 7) as u8;
            let byte = if i == 15 {
                pred.wrapping_add(3)
            } else {
                pred
            };
            m.norm_probe_state = 1 | ((pred as u64) << 1);
            m.end_byte(byte);
        }
        assert_eq!(m.norm_probe_trials[0], 16);
        assert_eq!(m.norm_probe_mask[0].count_ones(), 15);
    }

    #[test]
    fn v15_vertical_six_byte_reseed_probe_evidence_tracks_hits() {
        let w = 8usize;
        let mut m = MatchModel::new(w * 2, 15);
        m.configure(w, 1, false);
        assert_eq!(m.hash_len, 6);
        for i in 0..16usize {
            let byte = if i < w { 20u8 } else { 40u8 };
            m.begin_byte();
            let pred_v = if i == 15 { 21u8 } else { 20u8 };
            m.pv_probe_state = 1 | ((pred_v as u64) << 1);
            m.end_byte(byte);
        }
        assert_eq!(m.pv_trials[0], 16);
        assert_eq!(m.pv_mask[0].count_ones(), 15);
    }

    #[test]
    fn v15_match_calibration_separates_domains_and_max_index() {
        let mut m = MatchModel::new(1024, 15);
        m.sm = CounterTable::new(10);
        m.valid = true;
        m.pred = 0xa5;
        m.len = 15;
        let prefix7 = (1u32 << 7) | (0xa5u32 >> 1);
        for origin in 0..=4u8 {
            m.origin = origin;
            m.match_base = 15 * 8;
            assert!(m.predict_bit(7, prefix7).is_some());
            assert_eq!(m.sm_idx, 15 * 8 + 7);
            m.update_bit(1);
        }
        m.origin = 5;
        m.match_base = 5 * 128 + 15 * 8;
        assert!(m.predict_bit(7, prefix7).is_some());
        assert_eq!(m.sm_idx, 5 * 128 + 15 * 8 + 7);
        assert_eq!(m.sm_idx, 767);
        m.update_bit(1);
        // Prefix mismatch still abstains and disables update.
        m.origin = 5;
        let before = m.sm_idx;
        assert!(m.predict_bit(0, 2).is_none());
        m.update_bit(1);
        assert_eq!(m.sm_idx, before);
    }

    #[test]
    fn v14_materialized_delta_buffer_matches_row_state() {
        for &ch in &[1usize, 2, 3, 4] {
            for &w in &[1usize, 2, 3, 17, 255] {
                let mut m = MatchModel::new(w * ch * 6, 14);
                m.configure(w, ch, false);
                let mut seed = 0x1234_5678u32;
                for y in 0..6 {
                    for x in 0..w {
                        for c in 0..ch {
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            let b = (seed >> 24) as u8;
                            m.begin_byte();
                            assert_eq!(m.dbuf.len(), m.buf.len());
                            assert_eq!(m.buf.len() % m.row_bytes, m.row_off);
                            m.end_byte(b);
                            assert_eq!(m.dbuf.len(), m.buf.len());
                        }
                    }
                    assert_eq!(m.row_off, 0);
                    assert_eq!(m.buf.len(), (y + 1) * w * ch);
                }
                // dbuf entries equal the old norm_d_at definition.
                for idx in 0..m.buf.len() {
                    let off = idx % m.row_bytes;
                    assert_eq!(m.dbuf[idx], m.norm_d_at(idx, off));
                }
            }
        }
    }

    #[test]
    fn r50_bridge_recovers_after_short_interruption_and_respects_layout() {
        let w = 64usize;
        let ch = 3usize;
        let row_bytes = w * ch;
        let h = 9usize;
        let mut seed = 0x1234_5678u32;
        let mut base = vec![0u8; h * row_bytes];
        for b in base.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }
        // Row 6 repeats row 2's horizontal deltas with a different per-channel
        // DC offset, so raw rows differ but normalized H matches row 2.
        let dc = [37u8, 91, 143];
        for x in 0..w {
            for c in 0..ch {
                let i = 6 * row_bytes + x * ch + c;
                let src = 2 * row_bytes + x * ch + c;
                base[i] = base[src].wrapping_add(dc[c]);
            }
        }
        // One changed RGB pixel near the end of row 6 disturbs six H bytes.
        for c in 0..ch {
            let i = 6 * row_bytes + 60 * ch + c;
            base[i] = base[i].wrapping_add(55);
        }
        let mut m15 = MatchModel::new(h * row_bytes, 15);
        let mut m16 = MatchModel::new(h * row_bytes, 16);
        m15.configure(w, ch, false);
        m16.configure(w, ch, false);
        let mut saw_bridge = false;
        let mut saw_proposal = false;
        let mut saw_activation = false;
        for y in 0..h {
            for x in 0..w {
                for c in 0..ch {
                    let b = base[y * row_bytes + x * ch + c];
                    m15.begin_byte();
                    m16.begin_byte();
                    let pos = m16.buf.len();
                    // The bridge never mutates the main match pointers, and
                    // v15 streams keep the new state empty.
                    assert_eq!(m15.hlen, m16.hlen);
                    assert_eq!(m15.ptr, m16.ptr);
                    assert_eq!(m15.nlen, m16.nlen);
                    assert_eq!(m15.nptr, m16.nptr);
                    assert_eq!(m15.nptr_off, m16.nptr_off);
                    assert_eq!(m15.plen, m16.plen);
                    assert_eq!(m15.bridge_dist, 0);
                    assert_eq!(m15.bridge_streak, 0);
                    if y == 6 && x == 60 && c == 1 {
                        // The failed H is at pos - 1; distance is 4 rows.
                        assert_eq!(m16.bridge_dist, 4 * row_bytes);
                        assert_eq!(m16.bridge_left, 12);
                        saw_activation = true;
                    }
                    if y == 6 && x == 63 && c == 0 {
                        assert!(m16.bridge_dist > 0);
                        assert!(m16.bridge_streak >= 3);
                        assert!(m16.bridge_distinct);
                        let expected = m16.cur_left.wrapping_add(
                            m16.dbuf[pos - m16.bridge_dist],
                        );
                        assert!(m16.valid);
                        assert_eq!(m16.len, 8);
                        assert_eq!(m16.origin, 2);
                        assert_eq!(m16.pred, expected);
                        saw_proposal = true;
                    }
                    if m16.bridge_dist > 0 {
                        saw_bridge = true;
                    }
                    if y == 7 && x == 0 && c == 0 {
                        // Crossing the current row boundary clears the bridge.
                        assert_eq!(m16.bridge_dist, 0);
                        assert_eq!(m16.bridge_left, 0);
                        assert_eq!(m16.bridge_streak, 0);
                    }
                    m15.end_byte(b);
                    m16.end_byte(b);
                }
            }
        }
        assert!(saw_activation && saw_bridge && saw_proposal);
        // Shadow misses in the bridge never move the main normalized pointer.
        for byte in [11u8, 22, 33, 0, 255, 1, 2, 3, 4, 5] {
            m15.begin_byte();
            m16.begin_byte();
            assert_eq!(m15.nlen, m16.nlen);
            assert_eq!(m15.nptr, m16.nptr);
            assert_eq!(m15.hlen, m16.hlen);
            assert_eq!(m15.ptr, m16.ptr);
            m15.end_byte(byte);
            m16.end_byte(byte);
        }
    }

    #[test]
    fn r48_cached_recurrence_coordinates_match_rows() {
        for planar in [false, true] {
            for &ch in &[1usize, 2, 3, 4] {
                for &w in &[1usize, 2, 3, 7, 17, 65] {
                    let row_bytes = if planar { w } else { w * ch };
                    let rows = 6usize;
                    let mut m = MatchModel::new(row_bytes * rows, 16);
                    assert_eq!(m.row_bytes, 0);
                    assert!(m.rec_coord.is_empty());
                    assert_eq!(m.rec_row, 0);
                    m.configure(w, ch, planar);
                    assert_eq!(m.row_bytes, row_bytes);
                    assert_eq!(m.rec_coord.len(), row_bytes);
                    for off in 0..row_bytes {
                        let want = if planar {
                            (off as u64) << 32
                        } else {
                            (((off / ch) as u64) << 32) | (((off % ch) as u64) << 62)
                        };
                        assert_eq!(m.rec_coord[off], want, "off={off}");
                    }
                    for y in 0..rows {
                        assert_eq!(m.rec_row as usize, y);
                        for i in 0..row_bytes {
                            m.begin_byte();
                            m.end_byte(((y * 37 + i * 11 + 5) & 255) as u8);
                        }
                    }
                    assert_eq!(m.rec_row as usize, rows);
                }
            }
        }
    }

    #[test]
    fn periodic_lag_matches_layout() {
        assert_eq!(MatchModel::periodic_lag(9, 256, 3, true), 9 * 256);
        assert_eq!(MatchModel::periodic_lag(9, 256, 3, false), 9 * 256 * 3);
        assert_eq!(MatchModel::periodic_lag(0, 256, 3, false), 0);
        assert_eq!(MatchModel::periodic_lag_x(5, 3, true), 5);
        assert_eq!(MatchModel::periodic_lag_x(5, 3, false), 15);
    }

    #[test]
    fn periodic_candidate_latches_on_second_cycle_row_start() {
        // Three seed rows of width 100 repeated; row 4's preceding 64 bytes
        // match row 1, so the direct periodic candidate confirms at x=0.
        let w = 100usize;
        let q = 3usize;
        let seed: Vec<Vec<u8>> = (0..q)
            .map(|r| {
                (0..w)
                    .map(|x| ((x * 37 + r * 91 + 17) & 0xff) as u8)
                    .collect()
            })
            .collect();
        let mut m = MatchModel::new(5 * w, 10);
        let lag = MatchModel::periodic_lag(q as u8, w, 1, true);
        for y in 0..5 {
            for (x, &value) in seed[y % q].iter().enumerate() {
                m.begin_periodic(lag);
                m.begin_byte();
                if y == 4 {
                    assert!(m.plen >= 6, "periodic candidate did not confirm at {x}");
                    assert!(m.valid);
                    assert_eq!(m.pred, seed[1][x]);
                    assert_eq!(m.len, m.plen.max(m.hlen));
                    break;
                }
                m.end_byte(value);
            }
        }
    }
    #[test]
    fn bypass_byte_bits_matches_eight_bit_loop() {
        let build = || {
            let mut m = MatchModel::new(1024, 15);
            m.configure(16, 3, false);
            m.sm = CounterTable::new(12);
            m
        };
        let mut cases = Vec::new();
        for valid in [false, true] {
            for &pred in &[0u8, 0xff, 0x5a, 0xa5, 0x80, 0x01] {
                for &byte in &[0u8, 0xff, 0x5a, 0xa5, 0x80, 0x01, 0x7f] {
                    for &base in &[0usize, 8, 640, 767, 1024] {
                        cases.push((valid, pred, byte, base));
                    }
                }
            }
        }
        for (valid, pred, byte, base) in cases {
            let mut bulk = build();
            let mut scalar = build();
            bulk.valid = valid;
            bulk.pred = pred;
            bulk.match_base = base;
            scalar.valid = valid;
            scalar.pred = pred;
            scalar.match_base = base;
            bulk.bypass_byte_bits(byte);
            let mut prefix = 1u32;
            for k in 0..8u32 {
                let bit = ((byte >> (7 - k)) & 1) as u32;
                let _ = scalar.predict_bit(k, prefix);
                scalar.update_bit(bit);
                prefix = (prefix << 1) | bit;
            }
            assert_eq!(bulk.bit_valid, scalar.bit_valid, "{valid} {pred} {byte} {base}");
            assert_eq!(bulk.sm_idx, scalar.sm_idx, "{valid} {pred} {byte} {base}");
            assert_eq!(bulk.pbit, scalar.pbit, "{valid} {pred} {byte} {base}");
            for idx in base..base + 8 {
                assert_eq!(
                    bulk.sm.p(idx),
                    scalar.sm.p(idx),
                    "idx={idx} {valid} {pred} {byte} {base}"
                );
            }
        }
    }

}
