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
    /// Indices of the inputs that are nonzero for the current bit. Zero
    /// inputs add nothing to the dot product and their weight update is
    /// exactly zero, so both loops skip them. Allocation happens once.
    active: Vec<u32>,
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
            active: Vec::with_capacity(n),
            sel: 0,
            pr: 2048,
            lr_shift: lr_shift.clamp(8, 24),
        }
    }

    #[inline]
    pub fn set_inputs(&mut self, inputs: &[i32]) {
        self.inputs[..inputs.len()].copy_from_slice(inputs);
        self.active.clear();
        for (i, &v) in self.inputs.iter().enumerate() {
            if v != 0 {
                self.active.push(i as u32);
            }
        }
    }

    #[inline]
    pub fn predict(&mut self) -> i32 {
        let base = self.sel * self.n;
        let mut dot: i64 = 0;
        for &i in &self.active {
            dot += (self.w[base + i as usize] as i64) * (self.inputs[i as usize] as i64);
        }
        self.pr = squash((dot >> 16) as i32);
        self.pr
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        for &i in &self.active {
            let idx = base + i as usize;
            let d = (err * self.inputs[i as usize]) >> self.lr_shift;
            let w = (self.w[idx] + d).clamp(-(1 << 22), 1 << 22);
            self.w[idx] = w;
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

    /// The active-input shortcut must be bit-identical to a dense mixer that
    /// touches every weight, including weights of zero inputs.
    #[test]
    fn sparse_inputs_match_dense() {
        const N: usize = 9;
        const SETS: usize = 3;
        let mut m = Mixer::with_lr(N, SETS, 12);
        let mut dense_w = vec![65536 / N as i32; N * SETS];
        let mut dense_inputs = [0i32; N];
        let mut dense_pr = 2048i32;
        let mut x = 0x1234_5678u32;
        for step in 0..600 {
            let sel = (step * 7) % SETS;
            for v in dense_inputs.iter_mut() {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let r = (x >> 16) as i32 % 2001 - 1000;
                *v = if x & 0x100 == 0 { 0 } else { r };
            }
            // Bias-like entry is always nonzero to mirror the real model.
            dense_inputs[0] = 256;
            m.sel = sel;
            m.set_inputs(&dense_inputs);
            let pr = m.predict();
            let base = sel * N;
            let mut dot: i64 = 0;
            for i in 0..N {
                dot += (dense_w[base + i] as i64) * (dense_inputs[i] as i64);
            }
            dense_pr = squash((dot >> 16) as i32);
            assert_eq!(pr, dense_pr, "step {step}");
            let bit = ((x >> 20) & 1) as u32;
            m.update(bit);
            let err = bit as i32 * 4096 - dense_pr;
            for i in 0..N {
                let d = (err * dense_inputs[i]) >> 12;
                dense_w[base + i] = (dense_w[base + i] + d).clamp(-(1 << 22), 1 << 22);
            }
            assert_eq!(m.w, dense_w, "weights step {step}");
        }
    }
}
