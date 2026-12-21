#!/usr/bin/env python3
"""mixed_axis_shear: rows horizontally shifted by one rate, columns vertically
shifted by another, with per-row and per-column DC, over a smooth 2D base."""
import os
import numpy as np
from PIL import Image

SEED = 6104
H = W = 256
rng = np.random.default_rng(SEED)

# Smooth 2D base: coarse 16x16 field bilinearly upsampled (values multiples of 2)
coarse = (rng.integers(32, 104, size=(16, 16)) * 2).astype(np.float64)  # 64..206
cy = np.linspace(0, 15, H)
cx = np.linspace(0, 15, W)
y0 = np.floor(cy).astype(int); y1 = np.minimum(y0 + 1, 15); fy = (cy - y0)[:, None]
x0 = np.floor(cx).astype(int); x1 = np.minimum(x0 + 1, 15); fx = (cx - x0)[None, :]
base = ((1 - fy) * (1 - fx) * coarse[y0][:, x0]
        + (1 - fy) * fx * coarse[y0][:, x1]
        + fy * (1 - fx) * coarse[y1][:, x0]
        + fy * fx * coarse[y1][:, x1])
base = np.rint(base).astype(np.int32)

y = np.arange(H)[:, None]
x = np.arange(W)[None, :]
row_shift = (3 * np.arange(H)) % W     # horizontal shift rate +3 per row
col_shift = (5 * np.arange(W)) % H     # vertical shift rate +5 per column
ys = (y - col_shift[None, :]) % H
xs = (x - row_shift[:, None]) % W
G = base[ys, xs]

row_dc = rng.integers(32, 224, size=H).astype(np.int32)
col_dc = rng.integers(32, 224, size=W).astype(np.int32)
R = np.tile(row_dc[:, None], (1, W))
B = np.tile(col_dc[None, :], (H, 1))

arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mixed_axis_shear.png")
Image.fromarray(arr, "RGB").save(out)
