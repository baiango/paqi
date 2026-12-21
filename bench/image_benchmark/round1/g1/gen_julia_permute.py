#!/usr/bin/env python3
"""julia_permute: Julia-set escape-time field quantised to 20 levels; each channel
independently pixel-permuted by a seeded argsort of a random key."""
import numpy as np
from PIL import Image

N = 256
LV = 20
SEEDS = [3, 77, 12345]
C = [complex(-0.7269, 0.1889), complex(-0.8, 0.156), complex(0.285, 0.01)]
MAXIT = 90

xs = np.linspace(-1.6, 1.6, N)
ys = np.linspace(-1.2, 1.2, N)
X, Y = np.meshgrid(xs, ys)
Z0 = X + 1j * Y

img = np.zeros((N, N, 3), dtype=np.uint8)
for c in range(3):
    z = Z0.copy()
    it = np.zeros((N, N))
    alive = np.ones((N, N), bool)
    for k in range(MAXIT):
        z[alive] = z[alive] * z[alive] + C[c]
        esc = alive & (np.abs(z) > 2)
        it[esc] = k
        alive &= ~esc
        if not alive.any():
            break
    it[alive] = MAXIT
    v = it / MAXIT
    q = np.round(v * (LV - 1)).astype(np.int64) * (255 // (LV - 1))
    rng = np.random.default_rng(SEEDS[c])
    perm = np.argsort(rng.random(N * N), kind="stable").reshape(N, N)
    out = q.ravel()[perm.ravel()].reshape(N, N)
    assert np.array_equal(np.sort(out.ravel()), np.sort(q.ravel())), "multiset changed!"
    print(f"channel {c}: multiset preserved (levels={LV})")
    img[:, :, c] = out.astype(np.uint8)

Image.fromarray(img, "RGB").save("bench/synth/g1/julia_permute.png", optimize=True)
