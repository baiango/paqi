#!/usr/bin/env python3
"""rings_permute: concentric ring field with per-channel phase; each channel then
pushed through its own row/column transposition pattern (shuffled row order,
shuffled column order, and row<->column swap for the third channel)."""
import numpy as np
from PIL import Image

N = 256
LV = [18, 22, 26]
SEEDS = [11, 512, 4004]

y, x = np.mgrid[0:N, 0:N].astype(np.float64)
r = np.hypot(x - 127.5, y - 127.5)
img = np.zeros((N, N, 3), dtype=np.uint8)
for c in range(3):
    lv = LV[c]
    v = np.sin(0.35 * r + c * 2.1) + 0.35 * np.sin(0.07 * r + (x + y) * 0.02)
    v = (v - v.min()) / (v.max() - v.min())
    q = np.floor((v ** 2.2) * (lv - 1) + 0.5).astype(np.int64) * (255 // (lv - 1))
    rng = np.random.default_rng(SEEDS[c])
    py = rng.permutation(N)
    px = rng.permutation(N)
    if c == 2:
        out = q.T[py][:, px]        # transposed grid, then shuffled
    else:
        out = q[py][:, px]
    assert np.array_equal(np.sort(out.ravel()), np.sort(q.ravel())), "multiset changed!"
    print(f"channel {c}: multiset preserved (levels={lv}, mode={'T' if c == 2 else 'RC'})")
    img[:, :, c] = out.astype(np.uint8)

Image.fromarray(img, "RGB").save("bench/synth/g1/rings_permute.png", optimize=True)
