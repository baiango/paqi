//! Logistic mixing.

use crate::tables::squash;

/// A gated linear mixer in the logistic domain.
///
/// Several weight sets ("gates") are kept; the caller selects the one best
/// matching the local context. Weights are 16.16 fixed point.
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
}
