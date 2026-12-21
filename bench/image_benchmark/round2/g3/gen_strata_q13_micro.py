#!/usr/bin/env python3
"""g3_strata_q13_micro -- Q=13 row bases, AMP=2: very fine horizontal banding.

out[y][x][c] = base_c[(y + 5c) % 13][x] + off_c[y] (mod 256) with a +-2 random
walk per base row. Thirteen distinct fine strata cycle down the image; PNG's Sub
filter cancels the per-row DC and the residual repeats every 13 rows, so deflate
matches whole rows. Raw rows differ by the DC, so the match model never latches.
Non-additive: adjacent rows use different bases. Deterministic, seed 7403.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 7403
Q = 13
AMP = 2

def main():
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate([np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1) % 256
        off = rng.integers(0, 256, (N, 1))
        rows = (np.arange(N) + 5 * c) % Q
        out[:, :, c] = (base[rows] + off) % 256
    Image.fromarray(out, "RGB").save("bench/synth2/g3/strata_q13_micro.png", optimize=True)

if __name__ == "__main__":
    main()
