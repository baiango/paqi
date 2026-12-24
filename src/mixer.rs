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

#[inline(always)]
fn dot_i64(ws: &[i32], xs: &[i32]) -> i64 {
    let n = ws.len().min(xs.len());
    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut acc0 = vdupq_n_s64(0);
        let mut acc1 = vdupq_n_s64(0);
        let mut acc2 = vdupq_n_s64(0);
        let mut acc3 = vdupq_n_s64(0);
        let mut i = 0usize;
        let wp = ws.as_ptr();
        let xp = xs.as_ptr();
        while i + 8 <= n {
            let w0 = vld1q_s32(wp.add(i));
            let x0 = vld1q_s32(xp.add(i));
            let w1 = vld1q_s32(wp.add(i + 4));
            let x1 = vld1q_s32(xp.add(i + 4));
            acc0 = vaddq_s64(acc0, vmull_s32(vget_low_s32(w0), vget_low_s32(x0)));
            acc1 = vaddq_s64(acc1, vmull_high_s32(w0, x0));
            acc2 = vaddq_s64(acc2, vmull_s32(vget_low_s32(w1), vget_low_s32(x1)));
            acc3 = vaddq_s64(acc3, vmull_high_s32(w1, x1));
            i += 8;
        }
        while i + 4 <= n {
            let w = vld1q_s32(wp.add(i));
            let x = vld1q_s32(xp.add(i));
            acc0 = vaddq_s64(acc0, vmull_s32(vget_low_s32(w), vget_low_s32(x)));
            acc1 = vaddq_s64(acc1, vmull_high_s32(w, x));
            i += 4;
        }
        let acc01 = vaddq_s64(acc0, acc1);
        let acc23 = vaddq_s64(acc2, acc3);
        let acc = vaddq_s64(acc01, acc23);
        let mut sum =
            vgetq_lane_s64::<0>(acc) + vgetq_lane_s64::<1>(acc);
        while i < n {
            sum += (*wp.add(i) as i64) * (*xp.add(i) as i64);
            i += 1;
        }
        return sum;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut sum = 0i64;
        for i in 0..n {
            sum += (ws[i] as i64) * (xs[i] as i64);
        }
        sum
    }
}

#[inline(always)]
fn update_weights(ws: &mut [i32], xs: &[i32], err: i32, lr_shift: u32) {
    let n = ws.len().min(xs.len());
    #[cfg(target_arch = "aarch64")]
    if lr_shift == 12 {
        unsafe {
            use std::arch::aarch64::*;
            let mut i = 0usize;
            let verr = vdupq_n_s32(err);
            let vlo = vdupq_n_s32(-(1 << 22));
            let vhi = vdupq_n_s32(1 << 22);
            let wp = ws.as_mut_ptr();
            let xp = xs.as_ptr();
            while i + 8 <= n {
                let w0 = vld1q_s32(wp.add(i));
                let x0 = vld1q_s32(xp.add(i));
                let w1 = vld1q_s32(wp.add(i + 4));
                let x1 = vld1q_s32(xp.add(i + 4));
                let d0 = vshrq_n_s32::<12>(vmulq_s32(verr, x0));
                let d1 = vshrq_n_s32::<12>(vmulq_s32(verr, x1));
                let n0 = vminq_s32(vmaxq_s32(vaddq_s32(w0, d0), vlo), vhi);
                let n1 = vminq_s32(vmaxq_s32(vaddq_s32(w1, d1), vlo), vhi);
                vst1q_s32(wp.add(i), n0);
                vst1q_s32(wp.add(i + 4), n1);
                i += 8;
            }
            while i + 4 <= n {
                let w = vld1q_s32(wp.add(i));
                let x = vld1q_s32(xp.add(i));
                let d = vshrq_n_s32::<12>(vmulq_s32(verr, x));
                let nw = vminq_s32(vmaxq_s32(vaddq_s32(w, d), vlo), vhi);
                vst1q_s32(wp.add(i), nw);
                i += 4;
            }
            while i < n {
                let d = (err * *xp.add(i)) >> 12;
                *wp.add(i) = (*wp.add(i) + d).clamp(-(1 << 22), 1 << 22);
                i += 1;
            }
            return;
        }
    }
    for i in 0..n {
        let d = (err * xs[i]) >> lr_shift;
        ws[i] = (ws[i] + d).clamp(-(1 << 22), 1 << 22);
    }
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
        let dot = dot_i64(ws, inputs);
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
        let mut dot = dot_i64(ws, inputs);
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
        let dot = dot_i64(ws, inputs);
        self.pr = self.squash_logit((dot >> 16) as i32 + bias);
        self.pr
    }

    /// Weight update using the same borrowed inputs as [`Mixer::predict_with`].
    #[inline]
    pub fn update_with(&mut self, bit: u32, inputs: &[i32]) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        let ws = &mut self.w[base..base + self.n];
        update_weights(ws, inputs, err, self.lr_shift);
    }

    /// R44: bounded weight update over a truncated live input slice plus the
    /// separate bias input.
    #[inline(always)]
    pub fn update_with_bounded(&mut self, bit: u32, inputs: &[i32], tail_x: i32) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        let lr_shift = self.lr_shift;
        let ws = &mut self.w[base..base + self.n];
        update_weights(ws, inputs, err, lr_shift);
        let d = (err * tail_x) >> lr_shift;
        ws[self.n - 1] = (ws[self.n - 1] + d).clamp(-(1 << 22), 1 << 22);
    }

    #[inline]
    pub fn predict(&mut self) -> i32 {
        let base = self.sel * self.n;
        let ws = &self.w[base..base + self.n];
        let dot = dot_i64(ws, &self.inputs);
        self.pr = self.squash_logit((dot >> 16) as i32);
        self.pr
    }

    #[inline]
    pub fn update(&mut self, bit: u32) {
        let err = (bit as i32) * 4096 - self.pr;
        let base = self.sel * self.n;
        let lr_shift = self.lr_shift;
        let ws = &mut self.w[base..base + self.n];
        update_weights(ws, &self.inputs, err, lr_shift);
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
