#!/usr/bin/env python3
"""g2 b4 slot 3 — green/copper strata, Q=11 base rows, diagonal replay.

Q=11 walk bases through a green/copper integer ramp before the per-row DC. The
replayed base index shears by two steps every 32-pixel column block, so the band
sequence runs diagonally while each row still gets its own uniform DC.

Deterministic: fixed seed, pure numpy + PIL.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 11
AMP = 5


def main():
    y, x = np.mgrid[0:N, 0:N]
    out = np.zeros((N, N, 3), np.int64)
    gain = (0.70, 0.50, 0.32)
    bias = (45.0, 62.0, 32.0)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        rows = (y + 3 * c + 2 * (x // 32)) % Q
        tone = np.round(bias[c] + gain[c] * base[rows, x]).astype(np.int64) % 256
        off = rng.integers(0, 256, (N, 1))
        out[:, :, c] = (tone + off) % 256

    img = np.clip(out, 0, 255).astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_q11_diag.png")
    Image.fromarray(img, "RGB").save(path)
    print("strata_q11_diag", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
