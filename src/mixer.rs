//! Logistic mixing.

/// A gated linear mixer in the logistic domain.
///
/// Several weight sets ("gates") are kept; the caller selects the one best
/// matching the local context. Weights are 16.16 fixed point.
pub struct Mixer {
    pub n: usize,
    pub n_sets: usize,
    w: Vec<i32>,
    inputs: Vec<i32>,
    squash_tbl: &'static [i16; 4096],
    pub sel: usize,
    pub pr: i32,
    lr_shift: u32,
}

impl Mixer {
    pub fn new(n: usize, n_sets: usize) -> Self {
        Self::with_lr(n, n_sets, 14)
    }

    pub fn with_lr(n: usize, n_sets: usize, lr_shift: u32) -> Self {
        Self::with_lr_scaled(n, n, n_sets, lr_shift)
    }

    /// Mixer with `n` stored inputs whose initial weight uses denominator
    /// `init_div`. This allows structurally zero inputs to be omitted without
    /// changing the weights of the remaining inputs.
    pub fn with_lr_scaled(n: usize, init_div: usize, n_sets: usize, lr_shift: u32) -> Self {
        Self {
            n,
            n_sets,
            w: vec![(65536 / init_div.max(1) as i32).max(1); n * n_sets],
            inputs: vec![0; n],
            squash_tbl: std::sync::LazyLock::force(&crate::tables::SQUASH),
            sel: 0,
            pr: 2048,
            lr_shift: lr_shift.clamp(8, 24),
        }
    }

    #[inline]
    pub fn set_inputs(&mut self, inputs: &[i32]) {
        self.inputs[..inputs.len()].copy_from_slice(inputs);
    }

    #[inline(always)]
    fn squash_logit(&self, x: i32) -> i32 {
        let idx = (x.clamp(-2047, 2047) + 2048) as usize;
        // SAFETY: the clamp keeps `idx` in 0..4096.
        unsafe { *self.squash_tbl.get_unchecked(idx) as i32 }
    }

    /// Dot-product prediction using a borrowed input slice without copying it
    /// into the mixer. The caller must keep the slice contents unchanged until
    /// the matching [`Mixer::update_with`] call.
    #[inline]
    pub fn predict_with(&mut self, inputs: &[i32]) -> i32 {
        self.predict_with_logit(inputs, 0)
    }

    /// Like [`Mixer::predict_with`] but adds an external signed logit (in the
    /// same integer units as `dot >> 16`) before the single squash clamp.
    #[inline]
    pub fn predict_with_logit(&mut self, inputs: &[i32], extra: i32) -> i32 {
        let base = self.sel * self.n;
        let ws = &self.w[base..base + self.n];
        let mut dot: i64 = 0;
        for (&w, &x) in ws.iter().zip(inputs.iter()) {
            dot += (w as i64) * (x as i64);
        }
        self.pr = self.squash_logit((dot >> 16) as i32 + extra);
        self.pr
    }

    /// R44: bounded dot-product prediction over a truncated live input slice,
    /// with the final bias input handled separately as `tail_x`.
    #[inline(always)]
    pub fn predict_with_logit_bounded(
        &mut self,
        inputs: &[i32],
        extra: i32,
        tail_x: i32,
    ) -> i32 {
        let base = self.sel * self.n;
        let ws = &self.w[base..base + self.n];
        let mut dot: i64 = 0;
        for (&w, &x) in ws.iter().zip(inputs.iter()) {
            dot += (w as i64) * (x as i64);
        }
        dot += (ws[self.n - 1] as i64) * (tail_x as i64);
        self.pr = self.squash_logit((dot >> 16) as i32 + extra);
        self.pr
    }

    /// Dot-product prediction with an extra logit-domain bias added before
    /// the single squash; the resulting probability is what `update_with`
    /// trains against. A zero bias is bit-identical to `predict_with`.
    #[inline]
    pub fn predict_with_bias(&mut self, inputs: &[i32], bias: i32) -> i32 {
        let base = self.sel * self.n;
        let ws = &self.w[base..base + self.n];
        let mut dot: i64 = 0;
        for (&w, &x) in ws.iter().zip(inputs.iter()) {
            dot += (w as i64) * (x as i64);
        }
        self.pr = self.squash_logit((dot >> 16) as i32 + bias);
        self.pr
    }

    /// Weight update using the same borrowed inputs as [`Mixer::predict_with`].
    #[inline]
    pub fn update_with(&mut self, bit: u32, inputs: &[i32]) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        let ws = &mut self.w[base..base + self.n];
        for (w, &x) in ws.iter_mut().zip(inputs.iter()) {
            let d = (err * x) >> self.lr_shift;
            *w = (*w + d).clamp(-(1 << 22), 1 << 22);
        }
    }

    /// R44: bounded weight update over a truncated live input slice plus the
    /// separate bias input.
    #[inline(always)]
    pub fn update_with_bounded(&mut self, bit: u32, inputs: &[i32], tail_x: i32) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        let lr_shift = self.lr_shift;
        let ws = &mut self.w[base..base + self.n];
        for (w, &x) in ws.iter_mut().zip(inputs.iter()) {
            let d = (err * x) >> lr_shift;
            *w = (*w + d).clamp(-(1 << 22), 1 << 22);
        }
        let d = (err * tail_x) >> lr_shift;
        ws[self.n - 1] = (ws[self.n - 1] + d).clamp(-(1 << 22), 1 << 22);
    }

    #[inline]
    pub fn predict(&mut self) -> i32 {
        let base = self.sel * self.n;
        let mut dot: i64 = 0;
        for i in 0..self.n {
            dot += (self.w[base + i] as i64) * (self.inputs[i] as i64);
        }
        self.pr = self.squash_logit((dot >> 16) as i32);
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

    #[test]
    fn zero_bias_matches_unbiased_and_bias_shifts_logit() {
        let mut a = Mixer::with_lr(8, 4, 4);
        let mut b = Mixer::with_lr(8, 4, 4);
        let inputs = [0i32, 200, -300, 512, -64, 700, -20, 256];
        for step in 0..32u32 {
            a.sel = step as usize & 3;
            b.sel = a.sel;
            assert_eq!(a.predict_with(&inputs), b.predict_with_bias(&inputs, 0));
        }
        for bias in [512, -512, 1280, -1280] {
            let mut m = Mixer::with_lr(8, 4, 1);
            let p0 = m.predict_with_bias(&inputs, 0);
            let p1 = m.predict_with_bias(&inputs, bias);
            if bias > 0 {
                assert!(p1 > p0, "positive bias {bias}: {p0} -> {p1}");
            } else {
                assert!(p1 < p0, "negative bias {bias}: {p0} -> {p1}");
            }
        }
    }

    #[test]
    fn borrowed_input_path_matches_copy_path() {
        let mut a = Mixer::with_lr(49, 8, 12);
        let mut b = Mixer::with_lr(49, 8, 12);
        let mut seed = 0x1234_5678u64;
        for step in 0..1000u32 {
            let inputs: Vec<i32> = (0..49)
                .map(|i| {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let v = ((seed >> 33) % 4097) as i32 - 2048;
                    if i == 48 { 256 } else { v }
                })
                .collect();
            let bit = (step * 7 + 3) & 1;
            a.sel = (step as usize * 5) & 7;
            b.sel = a.sel;
            a.set_inputs(&inputs);
            let pa = a.predict();
            let pb = b.predict_with(&inputs);
            assert_eq!(pa, pb, "step {step}");
            a.update(bit);
            b.update_with(bit, &inputs);
            assert_eq!(a.pr, b.pr);
            assert_eq!(a.w, b.w, "weights diverge at step {step}");
        }
    }
}
