#!/usr/bin/env python3
"""Slot 3 - vertical twin of the row-base trap (column walks, per-column DCs).

Each column is a random walk (step +-2) over a small Q-column alphabet plus an
i.i.d. per-column DC.  The Up-filtered stream is therefore a run of identical
bytes per column (deflate codes 768 runs almost free), while the raw columns are
never literal copies.  The CM only reaches three rows vertically (u,uu,uuu) and
its horizontal neighbours are pure noise (7.9 bits/byte), so its vertical
contexts are the only horse it has - and those are diluted by the per-column DC.
MED is not exact: adjacent columns carry different walks and the per-column DCs
cancel out of it.

Deterministic: fixed seed, pure numpy + PIL.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 9
AMP = 2


def main():
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 404 + 17 * c)
        d = rng.integers(-AMP, AMP + 1, (N, Q))
        base = np.concatenate(
            [np.zeros((1, Q), np.int64), np.cumsum(d, axis=0)[:-1]], axis=0
        ) % 256
        off = rng.integers(0, 256, (1, N))
        cols = (np.arange(N) + 3 * c) % Q
        out[:, :, c] = (base[:, cols] + off) % 256

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "colbase_walk.png")
    Image.fromarray(out, "RGB").save(path, optimize=True)
    print("colbase_walk", out.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
