#!/usr/bin/env python3
"""subpixel_stripe_dc: three-channel RGB stripe palette with independent
per-pixel/per-channel phase offsets (faux subpixel) and an independent random
per-row DC offset per channel."""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 3105

rng = np.random.default_rng(SEED)
yy, xx = np.mgrid[0:H, 0:W].astype(np.int64)

# stripe palette of 3 primaries (bright / dim subpixel bank)
BRIGHT, DIM = 235, 16
palette = np.array([
    [BRIGHT, DIM, DIM],   # red stripe
    [DIM, BRIGHT, DIM],   # green stripe
    [DIM, DIM, BRIGHT],   # blue stripe
], dtype=np.int64)

phase = np.empty((H, W, 3), dtype=np.int64)
for c in range(3):
    # per-pixel channel phase offset in {0,1,2}
    phase[:, :, c] = rng.integers(0, 3, size=(H, W))

# stripe index at each pixel/channel = (x + channel-specific phase offset) mod 3
stripe = (xx[:, :, None] + phase) % 3
arr = np.empty((H, W, 3), dtype=np.int64)
for c in range(3):
    vals = palette[stripe[:, :, c], c]
    dc = rng.integers(0, 256, size=(H, 1), dtype=np.int64)
    arr[:, :, c] = (vals + dc) & 255

arr = arr.astype(np.uint8)
dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "subpixel_stripe_dc.png")
Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)
