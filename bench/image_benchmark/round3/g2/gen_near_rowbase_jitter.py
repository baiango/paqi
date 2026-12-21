#!/usr/bin/env python3
"""g2 slot 1 - Q=9 row-base walks + per-row DC + sparse per-row jitter.

Each channel has Q=9 base rows, each a random walk with step in [-6,6] mod 256.
Row y uses base (y + 3c) mod 9 plus its own i.i.d. uniform DC drawn without
replacement (a fresh permutation per channel), so no two raw rows are equal.

On top of that, every row gets 1-3 sparse cells with a +-1/+ -2 perturbation.
PNG's Sub filter cancels the row DC, leaving the walk-step residual: rows are
*nearly* equal (jitter differs by a few cells) so deflate still matches most of
each 768-byte row. The spatial detector in paqi compares residual rows with an
exact hash + exact byte compare, so every row hash differs and no period >= 60%
coverage can ever be found.

Deterministic: fixed seed, numpy + PIL only.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 9
AMP = 6


def main():
    y, x = np.mgrid[0:N, 0:N]
    out = np.zeros((N, N, 3), np.int64)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        rows = (y + 3 * c) % Q
        dc = rng.permutation(256).reshape(N, 1)
        field = (base[rows, x] + dc) % 256
        for r in range(N):
            k = int(rng.integers(1, 3))
            pos = rng.choice(N, k, replace=False)
            amp = rng.integers(1, 3, k) * rng.choice([-1, 1], k)
            field[r, pos] = (field[r, pos] + amp) % 256
        out[:, :, c] = field

    img = out.astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "near_rowbase_jitter.png")
    Image.fromarray(img, "RGB").save(path)
    print("near_rowbase_jitter", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
