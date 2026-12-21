#!/usr/bin/env python3
"""Arnold cat map on three independent smooth full-range bases (one per channel)
with different iteration counts 7 / 9 / 11: same histogram, disjoint structure."""
import numpy as np
from PIL import Image

N = 256
ITERS = [7, 9, 11]
y, x = np.mgrid[0:N, 0:N].astype(np.float64)


def base_field(c):
    # smooth, full-range, channel-specific low-frequency field (quantised, no noise)
    a = np.sin(2 * np.pi * (x * (1 + c) / (37 + 11 * c) + y * (2 - c) / (53 - 7 * c)))
    b = np.cos(2 * np.pi * (x * (3 - c) / (61 + 5 * c) - y * (1 + 2 * c) / (29 + 3 * c)))
    v = 127.5 + 88 * a + 60 * b
    v = np.clip(v, 0, 255)
    # quantise to 24 levels: keeps histogram small so PNG stays structured,
    # while the cat map destroys every spatial/cross-channel relation
    return (np.round(v / 255 * 23) * (255 // 23)).astype(np.int64)


def cat(v, k):
    xx, yy = x.astype(np.int64).copy(), y.astype(np.int64).copy()
    for _ in range(k):
        xx, yy = (xx + yy) % N, (xx + 2 * yy) % N
    out = np.empty_like(v)
    out[yy, xx] = v
    return out


chan = [cat(base_field(c), ITERS[c]) for c in range(3)]
img = np.clip(np.dstack(chan), 0, 255).astype(np.uint8)
Image.fromarray(img, "RGB").save("bench/synth/g1/arnold_cat_map.png", optimize=True)
