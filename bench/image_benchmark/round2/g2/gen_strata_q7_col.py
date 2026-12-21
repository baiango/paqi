#!/usr/bin/env python3
"""g2 b4 slot 2 — cool blue strata, Q=7 base rows, per-row and per-column DC.

Cool integer ramp on the Q=7 walk bases, then an independent uniform DC per row
and a small DC per column. Both offsets are constant along the filtering
direction that cancels them, so PNG's filtered rows still repeat with period Q,
while every raw row carries a fresh DC that the model's contexts must absorb.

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
    out = np.zeros((N, N, 3), np.int64)
    gain = (0.35, 0.50, 0.75)
    bias = (30.0, 70.0, 70.0)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        rows = (y + 3 * c) % Q
        tone = np.round(bias[c] + gain[c] * base[rows, x]).astype(np.int64) % 256
        off = rng.integers(0, 256, (N, 1))
        coff = rng.integers(-15, 16, (1, N))
        out[:, :, c] = (tone + off + coff) % 256

    img = np.clip(out, 0, 255).astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_q7_col.png")
    Image.fromarray(img, "RGB").save(path)
    print("strata_q7_col", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
