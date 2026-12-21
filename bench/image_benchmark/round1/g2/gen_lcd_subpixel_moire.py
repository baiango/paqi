#!/usr/bin/env python3
"""g2-4: `lcd_subpixel_moire` - faux-LCD RGB subpixel striping with raster grain.

What a human sees: vertical red/green/blue subpixel columns (period 3) whose
brightness is modulated by a smooth two-dimensional colour scene, producing the
familiar LCD moire / "screen door" look, plus fine grain.

Adversarial construction: the 3 px subpixel period is strongly regular and the
model does learn it; but each channel additionally carries an independent
50/50 +-22 grain draw.  The stripes are displaced by one subpixel between
channels, so the cross-channel contexts (which assume R/G/B alignment at the
same x) are systematically one pixel out of phase.

Why paqi struggles: after YCoCg-R the independent grain from R, G and B lands
in Y, Co and Cg simultaneously, so every coded plane contains an i.i.d.
component that no spatial context can predict; the mixer's estimator noise on
that component dominates.  The 3 px stripe period also beats against the model's
8x8 DCT phase context.  PNG codes the three RGB planes separately and Huffman
compresses each subpixel stripe + grain stream close to its entropy.

Deterministic: fixed PCG64 seed, numpy + PIL only.
"""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 1004
A = 22

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lcd_subpixel_moire.png")


def scene():
    y, x = np.mgrid[0:H, 0:W]
    u = x / (W - 1)
    v = y / (H - 1)
    r = 45 + 170 * (0.5 + 0.5 * np.sin(2 * np.pi * (1.1 * u + 0.6 * v)))
    g = 45 + 170 * (0.5 + 0.5 * np.sin(2 * np.pi * (0.7 * u + 1.2 * v) + 2.0))
    b = 45 + 170 * (0.5 + 0.5 * np.sin(2 * np.pi * (1.3 * u - 0.8 * v) + 4.0))
    return np.dstack([r, g, b])


def main():
    y, x = np.mgrid[0:H, 0:W]
    stripes = np.dstack([
        0.45 + 0.55 * (0.5 + 0.5 * np.cos(2 * np.pi * (x - c) / 3.0))
        for c in range(3)
    ])
    base = scene() * stripes
    rng = np.random.default_rng(SEED)
    sign = rng.integers(0, 2, size=(H, W, 3), dtype=np.int64) * 2 - 1
    arr = np.clip(np.rint(base + sign * A), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)


if __name__ == "__main__":
    main()
