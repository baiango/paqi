#!/usr/bin/env python3
"""g2 slot 5 - transposed near-periodic column field (attacks Up / find_col_period).

For each channel there are Q=9 base columns, each a vertical walk with step in
[-4,4] mod 256. Column x replays base (x + 3c) mod 9 plus its own i.i.d. DC
drawn as a permutation (per-column offsets are all distinct).

PNG's Up filter cancels the column DC exactly; the filtered columns repeat with
period 9, i.e. deflate sees a match at distance 27 bytes (3 bytes per pixel) for
almost the whole row. paqi's find_col_period hashes whole Up-filtered columns
and needs exact equality: 1-3 jitter cells per column (and per-row DC noise)
make every column hash unique, so no vertical period is ever armed.

Deterministic: fixed seed, numpy + PIL only.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 5
AMP = 5


def main():
    y, x = np.mgrid[0:N, 0:N]
    out = np.zeros((N, N, 3), np.int64)
    for c in range(3):
        rng = np.random.default_rng(SEED + 523 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        cols = (x + 3 * c) % Q
        field = (base[cols, y] + rng.permutation(256).reshape(1, N)) % 256
        for xc in range(N):
            k = int(rng.integers(1, 3))
            pos = rng.choice(N, k, replace=False)
            amp = rng.integers(1, 3, k) * rng.choice([-1, 1], k)
            field[pos, xc] = (field[pos, xc] + amp) % 256
        out[:, :, c] = field

    img = out.astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "col_near_period.png")
    Image.fromarray(img, "RGB").save(path)
    print("col_near_period", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
