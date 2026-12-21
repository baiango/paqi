#!/usr/bin/env python3
"""g2 b4 slot 1 — warm sandstone strata, Q=5 base rows + per-row DC.

Q short random-walk base rows (step +-4, mod 256) are mapped through a warm
integer ramp *before* a fresh i.i.d. uniform per-row DC 0..255 is added. Sub
cancels the DC exactly, so the filtered rows repeat with period Q and deflate
matches whole rows, while the raw rows never repeat (byte-match cannot latch)
and MED is wrong by the difference of two base steps.

Deterministic: fixed seed, pure numpy + PIL.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 5
AMP = 4


def main():
    y, x = np.mgrid[0:N, 0:N]
    out = np.zeros((N, N, 3), np.int64)
    gain = (0.85, 0.55, 0.35)
    bias = (40.0, 55.0, 40.0)
    for c in range(3):
        rng = np.random.default_rng(SEED + 101 * c)
        d = rng.integers(-AMP, AMP + 1, (Q, N))
        base = np.concatenate(
            [np.zeros((Q, 1), np.int64), np.cumsum(d, axis=1)[:, :-1]], axis=1
        ) % 256
        rows = (y + 3 * c) % Q
        tone = np.round(bias[c] + gain[c] * base[rows, x]).astype(np.int64) % 256
        off = rng.integers(0, 256, (N, 1))
        out[:, :, c] = (tone + off) % 256

    img = np.clip(out, 0, 255).astype(np.uint8)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strata_q5.png")
    Image.fromarray(img, "RGB").save(path)
    print("strata_q5", img.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
