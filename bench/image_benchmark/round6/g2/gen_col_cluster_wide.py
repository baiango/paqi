#!/usr/bin/env python3
"""col_cluster_wide: column-base + per-column DC with wide vertical-jitter clusters."""
import os
import numpy as np
from PIL import Image

SEED = 6111
H = W = 256
rng = np.random.default_rng(SEED)

# Irregular 64-level vertical base sequence shared by columns (aperiodic over 256)
base = 16 + 3 * rng.integers(0, 64, size=H).astype(np.int32)

p0 = rng.integers(0, 256, size=W).astype(np.int32)     # per-column base phase
phase = np.empty((H, W), dtype=np.int32)
for x in range(W):
    y = 0
    first = True
    while y < H:
        if first or rng.random() < 0.62:
            n = int(rng.integers(6, 20))
            y1 = min(H, y + n)
            phase[y:y1, x] = p0[x]
            y = y1
            first = False
        if y < H:
            # wide contiguous vertical-jitter cluster 8..16 cells
            n = int(rng.integers(8, 17))
            y1 = min(H, y + n)
            off = int(rng.integers(24, 97)) * int(rng.choice([-1, 1]))
            phase[y:y1, x] = p0[x] + off
            y = y1

g_dc = rng.integers(-12, 13, size=W).astype(np.int32)
G = base[(np.arange(H)[:, None] + phase) % H] + g_dc[None, :]   # 4..217

col_dc = rng.integers(32, 224, size=W).astype(np.int32)
R = np.tile(col_dc, (H, 1))
B = np.full((H, W), 128, dtype=np.int32)

arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "col_cluster_wide.png")
Image.fromarray(arr, "RGB").save(out)
