#!/usr/bin/env python3
"""Slot 4 - joint triple vs planar planes (channel-planar entropy loss).

A single shared random walk over 64 palette indices (step -1/0/+1) drives one
Q-row field; the palette maps index i to 8*(i, 3i, 5i) mod 256, so each channel
is an affine relabelling of the same index.  A per-row DC that is a multiple of
8 keeps the components on the mod-8 grid and cancels in the Sub residual, so the
filtered rows repeat every Q rows while the raw rows never match literally.

The joint triple costs log2(3) = 1.6 bits/pixel, but any coder that sees one
plane at a time (raw RGB coded channel-planar) pays that again for each channel.
PNG's interleaved stream sees the 3-byte groups and LZ-matches whole rows; the
order-1 estimate, which is computed per channel, cannot see the joint saving.

Deterministic: fixed seed, pure numpy + PIL.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
Q = 9
MOD = 8
K = 64


def main():
    rng = np.random.default_rng(SEED + 707)
    steps = rng.integers(-1, 2, (Q, N))
    idx = (np.cumsum(steps, axis=1) - steps[:, 0:1]) % K
    dc = rng.integers(0, 256 // MOD, (N, 1, 3))
    rows = np.arange(N) % Q

    out = np.zeros((N, N, 3), np.uint8)
    out[:, :, 0] = (((idx * 1) % 32)[rows] * MOD + dc[:, :, 0]) % 256
    out[:, :, 1] = (((idx * 3) % 32)[rows] * MOD + dc[:, :, 1]) % 256
    out[:, :, 2] = (((idx * 5) % 32)[rows] * MOD + dc[:, :, 2]) % 256

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "palette_walk.png")
    Image.fromarray(out, "RGB").save(path, optimize=True)
    print("palette_walk", out.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
