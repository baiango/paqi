#!/usr/bin/env python3
"""g2 b4 slot 4 — shared walk bases through three LUT permutations.

One set of Q=7 walk bases is permuted by three independent 256-entry LUTs before
a single uniform per-row DC is added, so the DC cancels in Sub while the three
channels share an index but not a linear relation at all.

Deterministic: fixed seed, pure numpy + PIL.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 7
AMP = 6


def main():
    y, x = np.mgrid[0:N, 0:N]
    rng = np.random.default_rng(SEED)
    d = rng.integers(-AMP, AMP + 1, (Q, N))
    base = np.concatenate(
        [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
    ) % 256
    rows = y % Q
    walk = base[rows, x]
    off = rng.integers(0, 256, (N, 1))

    out = np.zeros((N, N, 3), np.int64)
    for c in range(3):
        perm = np.random.default_rng(SEED + 977 * c).permutation(256)
        out[:, :, c] = (perm[walk] + off) % 256

    img = np.clip(out, 0, 255).astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_perm.png")
    Image.fromarray(img, "RGB").save(path)
    print("strata_perm", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
