#!/usr/bin/env python3
"""g3_strata_quant8 -- Q=9 row bases printed as an eight-ink strip.

The base row is quantised to eight ink levels and the per-row DC is applied as an
ink-register shift: out[y][x][c] = (32*q_c[base] + off_c[y]) mod 256. PNG's Sub
filter cancels the shift, leaving 32*(q(x)-q(x-1)), which repeats every 9 rows, so
deflate matches whole rows; raw rows never repeat because the shift changes per
row. The shift keeps the byte alphabet at 256 values (not 8), so the model cannot
collapse the image onto a small palette. Deterministic, seed 7405.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 7405
Q = 9
AMP = 6

def main():
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate([np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1) % 256
        off = rng.integers(0, 256, (N, 1))
        rows = (np.arange(N) + 3 * c) % Q
        q = (base * 8) // 256                    # eight ink levels
        out[:, :, c] = (32 * q[rows] + off) % 256
    Image.fromarray(out, "RGB").save("bench/synth2/g3/strata_quant8.png", optimize=True)

if __name__ == "__main__":
    main()
