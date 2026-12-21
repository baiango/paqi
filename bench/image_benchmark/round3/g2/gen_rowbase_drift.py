#!/usr/bin/env python3
"""g2 slot 3 - Q=7 row bases that slowly drift down the image.

Seven base rows per channel, each a walk with step in [-5,5] mod 256. Row y
replays base y % 7 with a per-row DC from a permutation. Every full cycle the
bases mutate: a random 12-cell segment of each base gets +-1. So a row is very
close to the same base row one cycle earlier but never identical, and the drift
accumulates slowly enough that deflate keeps matching ~99% of every row while
paqi's exact-hash period detector sees zero equal residual rows.

A 1-2 cell jitter per row is added on top.

Deterministic: fixed seed, numpy + PIL only.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 7
AMP = 5
SEG = 12


def main():
    y, x = np.mgrid[0:N, 0:N]
    out = np.zeros((N, N, 3), np.int64)
    cycles = (N + Q - 1) // Q
    for c in range(3):
        rng = np.random.default_rng(SEED + 337 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        dc = rng.permutation(256).reshape(N, 1)
        field = np.zeros((N, N), np.int64)
        for cyc in range(cycles):
            b = (np.arange(N) // Q) == cyc
            field[b] = (base[(np.arange(N) % Q)[b]][:, :] + dc[b]) % 256
            if cyc + 1 < cycles:
                for q in range(Q):
                    a = int(rng.integers(0, N - SEG))
                    sgn = int(rng.choice([-1, 1]))
                    base[q, a:a + SEG] = (base[q, a:a + SEG] + sgn) % 256
        for r in range(N):
            k = int(rng.integers(1, 3))
            pos = rng.choice(N, k, replace=False)
            amp = rng.integers(1, 2, k) * rng.choice([-1, 1], k)
            field[r, pos] = (field[r, pos] + amp) % 256
        out[:, :, c] = field

    img = out.astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowbase_drift.png")
    Image.fromarray(img, "RGB").save(path)
    print("rowbase_drift", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
