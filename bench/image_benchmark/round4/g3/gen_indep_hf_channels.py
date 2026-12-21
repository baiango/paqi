#!/usr/bin/env python3
"""indep_hf_channels: three independent high-frequency triangle/edge fields
with different orientations, frequencies and phases (2.0-2.6 cycles across x,
0.5-1.1 across y), plus an independent full-range modular per-row DC offset in
each channel. The fixed G / R-G / B-G lift mixes the three fields."""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 3111

rng = np.random.default_rng(SEED)
yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
u = xx / W
v = yy / H

# (fx, fy, phase) per channel: independent high-frequency diagonal edge fields
params = [(2.0, 0.5, 0.1), (2.6, 0.8, 1.3), (2.2, 1.1, 2.4)]

arr = np.empty((H, W, 3), dtype=np.uint8)
for c in range(3):
    fx, fy, ph = params[c]
    t = (fx * u + fy * v + ph / (2.0 * np.pi)) % 1.0
    tri = 1.0 - np.abs(2.0 * t - 1.0)  # periodic triangle edge field
    q = np.clip(np.rint(tri * 255.0), 0, 255).astype(np.int64)
    dc = rng.integers(0, 256, size=(H, 1), dtype=np.int64)
    arr[:, :, c] = ((q + dc) & 255).astype(np.uint8)

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "indep_hf_channels.png")
Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)
