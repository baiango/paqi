#!/usr/bin/env python3
"""Slot 2 - nonlinear cross-channel map (independent permutations of one field).

A single Q-row index field (random walk, step +-2) drives all three channels,
but each channel reads it through an independent random permutation of 0..255
plus an i.i.d. per-row DC.  R = f(G) and B = g(R,G) with f,g non-affine, so
YCoCg-R cannot decorrelate the channels: every plane is the same field pushed
through an unrelated relabelling.  PNG's Sub residual is f(i(x))-f(i(x-1)),
which still cancels the DC and repeats every Q rows, so deflate matches rows.
The CM's order-1/order-2 byte contexts are diluted by the per-row DC and the
relabelling, and its cross-channel contexts cannot undo the permutation.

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
    rng = np.random.default_rng(SEED + 303)
    d = rng.integers(-AMP, AMP + 1, (Q, N))
    field = np.concatenate(
        [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
    ) % 256
    idx = field[np.arange(N) % Q]
    off = rng.integers(0, 256, (N, 1, 3))

    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        lut = np.random.default_rng(SEED + 7 * c + 11).permutation(256)
        out[:, :, c] = (lut[idx] + off[:, :, c]) % 256

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nlc_perm.png")
    Image.fromarray(out, "RGB").save(path, optimize=True)
    print("nlc_perm", out.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
