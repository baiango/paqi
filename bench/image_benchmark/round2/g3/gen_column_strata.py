#!/usr/bin/env python3
"""g3_column_strata -- transposed row-base trap: vertical strata.

out[y][x][c] = base_c[x % Q][y] + off_c[x] (mod 256), where base_c is Q random
walks along y (step +-AMP) and off_c[x] is an i.i.d. per-column DC. The DC now
sits on columns, so PNG's Up filter cancels it exactly and every filtered row is
the same step vector; deflate matches whole rows. Raw columns never repeat
because the DC changes per column, so the byte-level match model cannot latch.
The field is not additive: adjacent columns carry different bases, so
MED = l + u - ul is wrong. Deterministic, seed 7401.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 7401
Q = 9
AMP = 6

def main():
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate([np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1) % 256
        off = rng.integers(0, 256, (N, 1))
        cols = (np.arange(N) + 3 * c) % Q
        # rows of `tmp` are the transposed strata; out[y, x] = tmp[x, y]
        tmp = (base[cols] + off) % 256          # tmp[x, y]
        out[:, :, c] = tmp.T
    Image.fromarray(out, "RGB").save("bench/synth2/g3/column_strata.png", optimize=True)

if __name__ == "__main__":
    main()
