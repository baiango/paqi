#!/usr/bin/env python3
"""g3_strata_q8_dual -- Q=8 row bases, per-row DC plus a smooth per-column offset.

out[y][x][c] = base_c[(y + 3c) % 8][x] + off_c[y] + col_c[x] (mod 256). The base
row still changes with y, so the field stays non-additive and MED keeps the
difference of two base steps; PNG's Sub filter cancels the per-row DC, and the
surviving residual is base(x)-base(x-1)+col(x)-col(x-1), identical every 8 rows,
so deflate matches whole rows. Raw rows never repeat (the DC changes per row).
Deterministic, seed 7402.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 7402
Q = 8
AMP = 6

def main():
    out = np.zeros((N, N, 3), np.uint8)
    xs = np.arange(N)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate([np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1) % 256
        off = rng.integers(0, 256, (N, 1))
        # smooth, strictly 1-D per-column offset (small steps, not a second walk)
        col = np.round(18.0 * np.sin(2 * np.pi * xs / 197.0 + 0.7 * c)).astype(np.int64)
        rows = (np.arange(N) + 3 * c) % Q
        out[:, :, c] = (base[rows] + off + col[None, :]) % 256
    Image.fromarray(out, "RGB").save("bench/synth2/g3/strata_q8_dual.png", optimize=True)

if __name__ == "__main__":
    main()
