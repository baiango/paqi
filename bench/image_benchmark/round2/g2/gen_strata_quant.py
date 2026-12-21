#!/usr/bin/env python3
"""g2 b4 slot 5 — printed colour strips: Q=9, 12-step palette, per-row DC.

The walk is quantised to 12 palette steps per channel, then a per-row uniform DC
is added. Quantising before the DC keeps the PNG win (Sub cancels the DC and the
residual alphabet is the palette step set) while the printed-strip look comes
from the 12 flat tones per channel.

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

PAL12 = (
    np.array([20, 40, 65, 90, 115, 140, 165, 185, 205, 222, 236, 245]),
    np.array([18, 35, 55, 78, 102, 126, 150, 172, 192, 208, 222, 232]),
    np.array([15, 28, 42, 60, 78, 96, 115, 132, 148, 162, 175, 188]),
)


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
        off = rng.integers(0, 256, (N, 1))
        q = (base[rows, x] * 12) // 256
        out[:, :, c] = (PAL12[c][q] + off) % 256

    img = np.clip(out, 0, 255).astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_quant.png")
    Image.fromarray(img, "RGB").save(path)
    print("strata_quant", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
