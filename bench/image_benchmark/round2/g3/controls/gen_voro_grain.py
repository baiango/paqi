#!/usr/bin/env python3
"""g3_voro_grain -- two independent 2D cell maps plus a modulo grain plane.

Red and green are independent nearest-site (Voronoi) cell maps over a 3-level
palette; blue is the green cell field plus an independent full-range grain taken
modulo 256. Each RGB plane is trivial for a per-plane coder (flat cells, three
levels), but the build is forced through YCoCg-R, so the grain is smeared across
all three coded planes and no single plane preserves the cell structure.
Deterministic, seed 6101.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 6101
LEVELS = np.array([24, 132, 240], np.uint8)

def cells(rs, nsite, levels):
    cx = rs.randint(0, N, nsite)
    cy = rs.randint(0, N, nsite)
    col = rs.randint(0, len(levels), nsite)
    d2 = ((np.arange(N)[:, None, None] - cy[None, None, :]) ** 2
          + (np.arange(N)[None, :, None] - cx[None, None, :]) ** 2)
    return levels[col[d2.argmin(axis=2)]]

def main():
    rs = np.random.RandomState(SEED)
    red = cells(rs, 190, LEVELS)
    green = cells(rs, 150, LEVELS)
    grain = rs.randint(0, 256, (N, N))
    blue = ((green.astype(np.int32) + grain) % 256).astype(np.uint8)
    out = np.stack([red, green, blue], axis=-1)
    Image.fromarray(out, "RGB").save("bench/synth2/g3/controls/voro_grain.png", optimize=True)

if __name__ == "__main__":
    main()
