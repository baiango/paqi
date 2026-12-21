#!/usr/bin/env python3
"""diagonal_ramp_pattern: each channel is a triangle ramp periodic along the
diagonal x + k*y (period >64 so no row lag 1..64 matches) plus a smaller
sinusoidal component periodic along y + m*x (period >64 so no column lag
1..64 matches), with full-range per-row DC and block-wise per-column DC."""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 3113
MIX = 0.01
COLBLOCK = 64  # per-column DC held constant in 64-column banks

rng = np.random.default_rng(SEED)
yy, xx = np.mgrid[0:H, 0:W].astype(np.int64)

L1s = (251, 241, 239)  # prime periods > 64 along x + k*y
L2s = (239, 251, 241)  # prime periods > 64 along y + m*x
ks = (3, 5, 7)         # row shift of the base ramp
ms = (5, 7, 3)         # column shift of the second component


def tri(t):
    t = t % 1.0
    return 255.0 * (1.0 - np.abs(2.0 * t - 1.0))


arr = np.empty((H, W, 3), dtype=np.uint8)
for c in range(3):
    t1 = (xx + ks[c] * yy) / L1s[c]
    t2 = (yy + ms[c] * xx) / L2s[c]
    f = (1.0 - MIX) * tri(t1) + MIX * (127.5 + 127.5 * np.sin(2.0 * np.pi * t2))
    q = np.clip(np.rint(f), 0, 255).astype(np.int64)
    row_dc = rng.integers(0, 256, size=(H, 1), dtype=np.int64)
    col_banks = rng.integers(0, 256, size=(W // COLBLOCK,), dtype=np.int64)
    col_dc = np.repeat(col_banks, COLBLOCK)[None, :]
    arr[:, :, c] = ((q + row_dc + col_dc) & 255).astype(np.uint8)

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "diagonal_ramp_pattern.png")
Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)
