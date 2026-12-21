#!/usr/bin/env python3
"""col_row_alternating: alternate horizontal and vertical shear directions per
8-row block over a smooth 2D base, with per-row DC."""
import os
import numpy as np
from PIL import Image

SEED = 6115
H = W = 256
rng = np.random.default_rng(SEED)

# Smooth 2D base: coarse 24x24 field bilinearly upsampled (values multiples of 4)
NC = 24
coarse = (rng.integers(12, 53, size=(NC, NC)) * 4).astype(np.float64)  # 48..208
cy = np.linspace(0, NC - 1, H)
cx = np.linspace(0, NC - 1, W)
y0 = np.floor(cy).astype(int); y1 = np.minimum(y0 + 1, NC - 1); fy = (cy - y0)[:, None]
x0 = np.floor(cx).astype(int); x1 = np.minimum(x0 + 1, NC - 1); fx = (cx - x0)[None, :]
base = ((1 - fy) * (1 - fx) * coarse[y0][:, x0]
        + (1 - fy) * fx * coarse[y0][:, x1]
        + fy * (1 - fx) * coarse[y1][:, x0]
        + fy * fx * coarse[y1][:, x1])
base = np.rint(base).astype(np.int32)

ys = np.empty((H, W), dtype=np.int32)
xs = np.empty((H, W), dtype=np.int32)
yy = np.arange(H)[:, None]
xx = np.arange(W)[None, :]
for b in range(H // 8):
    y_a, y_b = b * 8, b * 8 + 8
    yrel = yy[y_a:y_b, :] - y_a                 # 0..7
    sign = 1 if (b // 2) % 2 == 0 else -1
    off = int(rng.integers(-127, 128))
    if b % 2 == 0:
        # horizontal shear: nonlinear progressive x-shift across the 8-row block
        dx = sign * (yrel * yrel * 13 + yrel * 11 + off)
        ys[y_a:y_b, :] = yy[y_a:y_b, :]
        xs[y_a:y_b, :] = (xx + dx) % W
    else:
        # vertical shear: nonlinear progressive y-shift across columns in the block
        dy = sign * (((xx % 64) * 13 + (xx // 64) * 41) + off)
        ys[y_a:y_b, :] = (yy[y_a:y_b, :] + dy) % H
        xs[y_a:y_b, :] = xx

G = base[ys, xs]

row_dc = rng.integers(32, 224, size=H).astype(np.int32)
R = np.tile(row_dc[:, None], (1, W))
B = np.full((H, W), 128, dtype=np.int32)

arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "col_row_alternating.png")
Image.fromarray(arr, "RGB").save(out)
