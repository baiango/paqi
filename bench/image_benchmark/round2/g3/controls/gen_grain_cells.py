#!/usr/bin/env python3
"""g3_grain_cells -- flat 2D cell art with an independent grain plane.

Red and green are two independent nearest-site (Voronoi) cell maps over a
3-level palette, drawn with anti-aliased edges; blue carries independent
full-range grain on top of the green cell field. Each RGB plane is trivial for
a per-plane coder (flat regions, few levels), but the build is forced through
YCoCg-R, so the grain is smeared across all three coded planes and the flat
per-plane structure is no longer recoverable from any single plane.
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
    d2 = (np.arange(N)[:, None, None] - cy[None, None, :]) ** 2 + (np.arange(N)[None, :, None] - cx[None, None, :]) ** 2
    idx = d2.argmin(axis=2)
    return levels[col[idx]]

def main():
    rs = np.random.RandomState(SEED)
    red = cells(rs, 190, LEVELS)
    green = cells(rs, 150, LEVELS)
    grain = rs.randint(-127, 128, (N, N)).astype(np.int32)
    blue = np.clip(green.astype(np.int32) + grain, 0, 255).astype(np.uint8)
    out = np.stack([red, green, blue], axis=-1)
    Image.fromarray(out, "RGB").save("bench/synth2/g3/controls/grain_cells.png", optimize=True)

if __name__ == "__main__":
    main()
