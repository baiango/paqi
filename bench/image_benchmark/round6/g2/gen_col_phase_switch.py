#!/usr/bin/env python3
"""col_phase_switch: vertical phase shift rate changes every 32 columns, over a
column-varying 64-level 2D base, with per-column DC."""
import os
import numpy as np
from PIL import Image

SEED = 6113
H = W = 256
rng = np.random.default_rng(SEED)

# Column-varying irregular 64-level base (not pure shifts of one column, so no
# single vertical-shift vector links whole columns).
base = 16 + 3 * rng.integers(0, 64, size=(H, W)).astype(np.int32)

rates = np.array([37, 109, -53, 83, -119, 61, -97, 29], dtype=np.int32)
rate_per_col = np.repeat(rates, 32)          # vertical phase shift rate per column
phase = np.empty(W, dtype=np.int32)
phase[0] = int(rng.integers(0, 256))
phase[1:] = (phase[0] + np.cumsum(rate_per_col[:-1])) % H

g_dc = rng.integers(-12, 13, size=W).astype(np.int32)
cols = np.arange(W)[None, :]
y = np.arange(H)[:, None]
G = base[(y + phase[None, :]) % H, cols] + g_dc[None, :]   # 4..217

col_dc = rng.integers(32, 224, size=W).astype(np.int32)
R = np.tile(col_dc, (H, 1))
B = np.full((H, W), 128, dtype=np.int32)

arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "col_phase_switch.png")
Image.fromarray(arr, "RGB").save(out)
