#!/usr/bin/env python3
"""per_channel_lut: one shared smooth 0..255 index field pushed through three
independent nonlinear 256-entry LUTs (different multi-fold waveforms) plus an
independent random per-row DC offset in each channel."""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 3102

rng = np.random.default_rng(SEED)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
u = xx / (W - 1)
v = yy / (H - 1)

# shared smooth index field, full 0..255 range
idx = (
    127.5
    + 78.0 * np.sin(2 * np.pi * (1.15 * u + 0.65 * v) + 0.4)
    + 48.0 * np.cos(2 * np.pi * (0.55 * u - 1.35 * v) + 1.7)
    + 22.0 * np.sin(2 * np.pi * (2.30 * u + 1.10 * v) + 2.6)
)
idx = np.clip(np.rint(idx), 0, 255).astype(np.int64)
i = np.arange(256, dtype=np.float64)

# three independent nonlinear 256-entry LUTs: warped triangle folds with
# different fold counts, phases and warp strengths
luts = []
for c in range(3):
    folds = [2.6, 3.4, 4.3][c]
    phase = [0.31, 1.87, 3.03][c]
    warp = [0.22, -0.30, 0.38][c]
    t = i / 255.0
    w = t + warp * t * t * (1.0 - t) * 4.0
    tri = np.abs(((w * folds + phase) % 2.0) - 1.0)
    # extra nonlinear gamma-like shaping
    if c == 1:
        tri = tri ** 1.35
    elif c == 2:
        tri = np.sqrt(np.clip(tri, 0.0, 1.0))
    val = np.clip(np.rint(tri * 255.0), 0, 255).astype(np.int64)
    luts.append(val)

arr = np.empty((H, W, 3), dtype=np.uint8)
for c in range(3):
    plane = luts[c][idx]
    # per-row DC: independent full-range modular offset each row/channel
    dc = rng.integers(0, 256, size=(H, 1), dtype=np.int64)
    arr[:, :, c] = ((plane + dc) & 255).astype(np.uint8)

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "per_channel_lut.png")
Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=5)
