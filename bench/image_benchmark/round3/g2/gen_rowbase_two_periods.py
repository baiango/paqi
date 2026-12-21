#!/usr/bin/env python3
"""g2 slot 4 - two base families interleaved row-on-row (two periods, one image).

Channel c owns base family A (5 walk rows) and family B (4 walk rows), walks
with step in [-6,6] mod 256. Even rows replay A, odd rows replay B, each family
advancing its own index, and every row gets its own DC from a permutation.

Sub cancels the DC. Even rows then repeat exactly at lag 10 (family A period 5
times two), odd rows at lag 8 (family B period 4 times two): two distinct stable
periods interleaved, so no single q covers more than ~50% of the image and the
period detector's 60% floor is unreachable. The 1-2 cell per-row jitter also
makes every residual row hash unique, which is what actually keeps the spatial
path from arming. Deflate still matches each row at a constant distance, which
is where PNG wins.

Deterministic: fixed seed, numpy + PIL only.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
QA = 5
QB = 4
AMP = 6


def walk(rng, q):
    d = rng.integers(-AMP, AMP + 1, (q, N))
    return np.concatenate(
        [np.zeros((q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
    ) % 256


def main():
    out = np.zeros((N, N, 3), np.int64)
    for c in range(3):
        rng = np.random.default_rng(SEED + 401 * c)
        a = walk(rng, QA)
        b = walk(rng, QB)
        field = np.zeros((N, N), np.int64)
        ca = cb = 0
        for r in range(N):
            if r % 2 == 0:
                field[r] = a[ca % QA]
                ca += 1
            else:
                field[r] = b[cb % QB]
                cb += 1
        field = (field + rng.permutation(256).reshape(N, 1)) % 256
        for r in range(N):
            k = int(rng.integers(1, 3))
            pos = rng.choice(N, k, replace=False)
            amp = rng.integers(1, 2, k) * rng.choice([-1, 1], k)
            field[r, pos] = (field[r, pos] + amp) % 256
        out[:, :, c] = field

    img = out.astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowbase_two_periods.png")
    Image.fromarray(img, "RGB").save(path)
    print("rowbase_two_periods", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
