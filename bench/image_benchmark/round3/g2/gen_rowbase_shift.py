#!/usr/bin/env python3
"""g2 slot 2 - one base walk per channel, cyclic phase drift per row, per-row DC.

Channel c has a single length-256 walk w with step in [-4,4] mod 256. Row y is
w rotated by s_y = (s0 + 3*y) mod 256, plus a per-row DC from a permutation.

PNG's Sub residual of row y is the walk-step sequence rotated by s_y, so it is
exactly the previous row's residual rotated by 3 bytes: deflate matches ~253 of
256 cells at distance 3. paqi's row-period detector needs *equal* residual rows
at a fixed lag q; a rotation by 3 is not equality, so no period is found. The
raw rows also never repeat (per-row DC), so the byte match model cannot latch.

A 1-2 cell +-1 jitter per row keeps every residual row unique as extra insurance.

Deterministic: fixed seed, numpy + PIL only.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
AMP = 4
DELTA = 3


def main():
    y, x = np.mgrid[0:N, 0:N]
    out = np.zeros((N, N, 3), np.int64)
    for c in range(3):
        rng = np.random.default_rng(SEED + 271 * c)
        d = rng.integers(-AMP, AMP + 1, N)
        base = np.concatenate([[0], np.cumsum(d)[:-1]]) % 256
        s = (int(rng.integers(0, 256)) + DELTA * y) % N
        field = (base[(x + s) % N] + rng.permutation(256).reshape(N, 1)) % 256
        for r in range(N):
            k = int(rng.integers(1, 3))
            pos = rng.choice(N, k, replace=False)
            amp = rng.integers(1, 2, k) * rng.choice([-1, 1], k)
            field[r, pos] = (field[r, pos] + amp) % 256
        out[:, :, c] = field

    img = out.astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowbase_shift.png")
    Image.fromarray(img, "RGB").save(path)
    print("rowbase_shift", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
