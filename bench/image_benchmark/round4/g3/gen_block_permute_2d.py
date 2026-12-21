#!/usr/bin/env python3
"""block_permute_2d: one smooth scalar 16x16 tile, colourised by three
independent nonlinear palettes, placed as a grid of 16x16 tiles each rotated
or reflected by its own independent dihedral transform (shared across the
three colour channels), plus a full-range per-row DC offset per channel."""
import os
import numpy as np
from PIL import Image

W = H = 256
T = 16
SEED = 3114
FOLDS = (1.2, 1.6, 2.0)
PHASES = (0.1, 0.4, 0.75)

rng = np.random.default_rng(SEED)

# smooth scalar tile on [-0.5, 0.5]^2
ty, tx = np.mgrid[0:T, 0:T].astype(np.float64)
u = (tx + 0.5) / T - 0.5
v = (ty + 0.5) / T - 0.5
base = u + 0.3 * v + 0.8 * u ** 3 + 0.4 * v ** 2
base = (base - base.min()) / (base.max() - base.min())
T_scalar = np.clip(np.rint(base * 255.0), 0, 255).astype(np.int64)

# random dihedral transform index per 16x16 tile
tile_idx = rng.integers(0, 8, size=(H // T, W // T))

i = np.arange(256, dtype=np.float64)
arr = np.empty((H, W, 3), dtype=np.uint8)
for c in range(3):
    t = i / 255.0
    tri = np.abs(((t * FOLDS[c] + PHASES[c]) % 2.0) - 1.0)
    lut = np.clip(np.rint(tri * 255.0), 0, 255).astype(np.int64)
    q = lut[T_scalar]
    defs = []
    for k in range(4):
        r = np.rot90(q, k)
        defs.append(r.copy())
        defs.append(np.fliplr(r).copy())
    plane = np.empty((H, W), dtype=np.int64)
    for by in range(H // T):
        for bx in range(W // T):
            tsel = int(tile_idx[by, bx])
            plane[by * T:(by + 1) * T, bx * T:(bx + 1) * T] = defs[tsel]
    dc = rng.integers(0, 256, size=(H, 1), dtype=np.int64)
    arr[:, :, c] = ((plane + dc) & 255).astype(np.uint8)

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "block_permute_2d.png")
Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)
