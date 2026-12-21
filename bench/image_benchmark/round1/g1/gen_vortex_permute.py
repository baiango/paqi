#!/usr/bin/env python3
"""vortex_permute: quantised polar vortex/warp field; each channel gets its own
seeded value LUT (bijection) plus its own full spatial permutation (argsort key).
Multiset preserved per channel -> scrambled smooth field, not uniform noise."""
import numpy as np
from PIL import Image

N = 256
LV = [16, 20, 24]
SEEDS = [101, 202, 303]

y, x = np.mgrid[0:N, 0:N].astype(np.float64)
cx = cy = 127.5
dx, dy = x - cx, y - cy
r = np.hypot(dx, dy)
th = np.arctan2(dy, dx)

img = np.zeros((N, N, 3), dtype=np.uint8)
for c in range(3):
    lv = LV[c]
    swirl = np.sin(6 * th + 0.11 * r * (1 + c) + c * 1.7) + 0.6 * np.sin(0.09 * r - 2 * th)
    v = (swirl - swirl.min()) / (swirl.max() - swirl.min())
    # skew the palette histogram (dominant low level) so PNG's filters stay cheap
    q = np.floor((v ** 2.5) * (lv - 1) + 0.5).astype(np.int64)
    rng = np.random.default_rng(SEEDS[c])
    lut = rng.permutation(lv)                             # bijection on the palette
    q = lut[q] * (255 // (lv - 1))
    perm = np.argsort(rng.random(N * N), kind="stable").reshape(N, N)
    out = q.ravel()[perm.ravel()].reshape(N, N)
    assert np.array_equal(np.sort(out.ravel()), np.sort(q.ravel())), "multiset changed!"
    print(f"channel {c}: multiset preserved (levels={lv})")
    img[:, :, c] = out.astype(np.uint8)

Image.fromarray(img, "RGB").save("bench/synth/g1/vortex_permute.png", optimize=True)
