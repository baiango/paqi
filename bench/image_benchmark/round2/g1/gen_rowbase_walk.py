#!/usr/bin/env python3
"""Slot 1 - horizontal phase trap (row-base walks with random per-row DCs).

For each channel there are Q=9 distinct base rows, each a random walk of step
+-AMP (a 13-symbol residual alphabet) that wraps mod 256.  Row y of channel c
uses base (y + 3c) mod 9 plus an i.i.d. random DC.  Consequences:

* PNG's Sub residual of a row is base(x)-base(x-1): the DC cancels, so the
  filtered row repeats every Q rows and deflate matches whole 768-byte rows.
* The raw rows are never literal copies (the DC changes every row), so the
  byte-level match model never latches.
* The field is *not* additive: adjacent rows carry different bases, so
  MED = l+u-ul is wrong by the difference of two base steps.  All of the
  model's short-order contexts are diluted by the per-row DC as well.
* The order-1/up entropy estimate sees ~8 bits/byte vertically, so it cannot
  see the periodic residual at all.

Deterministic: fixed seed, pure numpy + PIL.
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
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        off = rng.integers(0, 256, (N, 1))
        rows = (np.arange(N) + 3 * c) % Q
        out[:, :, c] = (base[rows] + off) % 256

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowbase_walk.png")
    Image.fromarray(out, "RGB").save(path, optimize=True)
    print("rowbase_walk", out.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
