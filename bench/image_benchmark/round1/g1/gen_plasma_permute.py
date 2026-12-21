#!/usr/bin/env python3
"""plasma_permute: 24-level sine-sum plasma; each channel independently permuted
by an Arnold cat map with its own iteration count (7 / 9 / 11)."""
import numpy as np
from PIL import Image

N = 256
LV = 24
ITERS = [5, 10, 13]
SEEDS = [7, 41, 909]

y, x = np.mgrid[0:N, 0:N].astype(np.float64)
img = np.zeros((N, N, 3), dtype=np.uint8)
for c in range(3):
    rng = np.random.default_rng(SEEDS[c])
    f = rng.uniform(0.008, 0.05, 6)
    ph = rng.uniform(0, 6.28, 6)
    v = np.zeros((N, N))
    for i in range(0, 6, 2):
        v += np.sin(f[i] * x + f[i + 1] * y + ph[i]) * np.cos(f[i + 1] * x - f[i] * y + ph[i + 1])
    v = (v - v.min()) / (v.max() - v.min())
    q = np.round(v * (LV - 1)).astype(np.int64)
    q = rng.permutation(LV)[q]                     # per-channel value bijection
    q = q * (255 // (LV - 1))
    xx, yy = x.astype(np.int64).copy(), y.astype(np.int64).copy()
    for _ in range(ITERS[c]):
        xx, yy = (xx + yy) % N, (xx + 2 * yy) % N
    out = q[yy, xx]
    assert np.array_equal(np.sort(out.ravel()), np.sort(q.ravel())), "multiset changed!"
    print(f"channel {c}: multiset preserved (levels={LV}, cat={ITERS[c]})")
    img[:, :, c] = out.astype(np.uint8)

Image.fromarray(img, "RGB").save("bench/synth/g1/plasma_permute.png", optimize=True)
