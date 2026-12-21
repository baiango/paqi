#!/usr/bin/env python3
"""g3_strata_lut3 -- shared row-base index field with three LUT permutations.

One shared Q=9 row-base walk field; each channel maps the base value through its
own 256-entry permutation and adds its own per-row DC. The channel relation is a
nonlinear permutation, so nothing linear (YCoCg-R, MED, GAP) is exact, yet PNG's
Sub filter cancels the DC per channel and the permutation residual repeats every
9 rows, so deflate matches whole rows. Raw rows never repeat. Deterministic,
seed 7404.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 7404
Q = 9
AMP = 6

def main():
    rng0 = np.random.default_rng(SEED)
    d = rng0.integers(-AMP, AMP + 1, (Q, N))
    base = np.concatenate([np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1) % 256
    rows = np.arange(N) % Q
    field = base[rows]                       # shared (N, N) base index field
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        lut = rng.permutation(256)
        off = rng.integers(0, 256, (N, 1))
        out[:, :, c] = (lut[field] + off) % 256
    Image.fromarray(out, "RGB").save("bench/synth2/g3/strata_lut3.png", optimize=True)

if __name__ == "__main__":
    main()
