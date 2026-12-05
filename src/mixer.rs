//! Logistic mixing and secondary symbol estimation (SSE / APM).

use crate::tables::{squash, stretch};

/// A gated linear mixer in the logistic domain.
///
/// Several weight sets ("gates") are kept; the caller selects the one best
/// matching the local context. Weights are 16.16 fixed point.
#[derive(Clone)]
pub struct Mixer {
    pub n: usize,
    pub n_sets: usize,
    w: Vec<i32>,
    inputs: Vec<i32>,
    pub sel: usize,
    pub pr: i32,
    lr_shift: u32,
}

impl Mixer {
    pub fn new(n: usize, n_sets: usize) -> Self {
        Self::with_lr(n, n_sets, 14)
    }

    pub fn with_lr(n: usize, n_sets: usize, lr_shift: u32) -> Self {
        Self {
            n,
            n_sets,
            w: vec![(65536 / n as i32).max(1); n * n_sets],
            inputs: vec![0; n],
            sel: 0,
            pr: 2048,
            lr_shift: lr_shift.clamp(8, 24),
        }
    }

    #[inline]
    pub fn set_inputs(&mut self, inputs: &[i32]) {
        self.inputs[..inputs.len()].copy_from_slice(inputs);
    }

    #[inline]
    pub fn predict(&mut self) -> i32 {
        let base = self.sel * self.n;
        let mut dot: i64 = 0;
        for i in 0..self.n {
            dot += (self.w[base + i] as i64) * (self.inputs[i] as i64);
        }
        self.pr = squash((dot >> 16) as i32);
        self.pr
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        for i in 0..self.n {
            let d = (err * self.inputs[i]) >> self.lr_shift;
            let w = (self.w[base + i] + d).clamp(-(1 << 22), 1 << 22);
            self.w[base + i] = w;
        }
    }
}

/// Adaptive probability map: refines `pr` using a context, interpolating
/// between 33 knots spread evenly over the stretch domain.
#[derive(Clone)]
pub struct Apm {
    n: usize,
    t: Vec<u16>,
    idx: usize,
    rate: u32,
}

impl Apm {
    pub fn new(n: usize) -> Self {
        Self::with_rate(n, 6)
    }

    pub fn with_rate(n: usize, rate: u32) -> Self {
        let mut t = vec![0u16; n * 33];
        for c in 0..n {
            for i in 0..33 {
                let p = squash((i as i32 - 16) * 128);
                t[c * 33 + i] = (p as u16) << 4;
            }
        }
        Self {
            n,
            t,
            idx: 0,
            rate: rate.clamp(2, 12),
        }
    }

    /// Returns a refined 12 bit probability. Must be followed by [`Apm::update`]
    /// with the actual bit after coding.
    #[inline]
    pub fn pp(&mut self, pr: i32, cx: usize) -> i32 {
        let s = stretch(pr) + 2048; // 0..4095
        let w = (s & 127) as u32;
        let i = (s >> 7) as usize; // 0..31
        debug_assert!(cx < self.n);
        let base = cx * 33 + i;
        self.idx = base;
        let a = self.t[base] as i32;
        let b = self.t[base + 1] as i32;
        ((a * (128 - w as i32) + b * w as i32) >> 11).clamp(1, 4095)
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        let target = (bit as i32) * 65535;
        let base = self.idx;
        let a = self.t[base] as i32;
        let b = self.t[base + 1] as i32;
        self.t[base] = (a + ((target - a) >> self.rate)).clamp(1, 65535) as u16;
        self.t[base + 1] = (b + ((target - b) >> self.rate)).clamp(1, 65535) as u16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixer_learns_direction() {
        let mut m = Mixer::new(2, 1);
        m.set_inputs(&[512, -512]);
        for _ in 0..2000 {
            m.predict();
            m.update(1);
        }
        m.set_inputs(&[512, -512]);
        assert!(m.predict() > 3000);
    }

    #[test]
    fn apm_preserves_identity_initially() {
        let mut a = Apm::new(4);
        for pr in [10, 100, 1000, 2048, 3000, 4000, 4090] {
            let q = a.pp(pr, 0);
            assert!((q - pr).abs() < 60, "pr={pr} q={q}");
        }
    }

    #[test]
    fn apm_learns() {
        let mut a = Apm::new(1);
        for _ in 0..3000 {
            a.pp(2048, 0);
            a.update(1);
        }
        let q = a.pp(2048, 0);
        assert!(q > 3000, "q={q}");
    }
}
