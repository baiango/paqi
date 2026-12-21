#!/usr/bin/env python3
"""g2-3: `crt_color_bars` - CRT colour bars with scanline ripple and raster grain.

What a human sees: seven vertical colour bars (white, yellow, cyan, green,
magenta, red, blue) crossed by a fine scanline intensity ripple - a CRT test
card.

Adversarial construction: the bars are flat in x, the ripple has a *non-integer*
period of 2.71 px in y, and every pixel/channel additionally gets an
independent 50/50 +-22 grain draw.

Why paqi struggles: the vertical order-3 context and the match model expect
whole rows/columns to repeat; the 2.71 px ripple makes every row unique while
the bars still look perfectly regular to a human.  The i.i.d. grain defeats the
2D contexts and the phase contexts, and YCoCg-R mixes the three independent
grain draws so the cross-channel contexts cannot cancel them.  PNG filters the
bars and ripple away per row and then codes the grain close to its entropy.

Deterministic: fixed PCG64 seed, numpy + PIL only.
"""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 1003
A = 22

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "crt_color_bars.png")

BARS = np.array([
    [235, 235, 235],  # white
    [235, 235, 16],   # yellow
    [16, 235, 235],   # cyan
    [16, 235, 16],    # green
    [235, 16, 235],   # magenta
    [235, 16, 16],    # red
    [16, 16, 235],    # blue
], dtype=np.float64)


def main():
    y, x = np.mgrid[0:H, 0:W]
    bars = BARS[(x // 36) % 7]
    scan = 0.82 + 0.18 * np.cos(2 * np.pi * y / 2.71)
    base = bars * scan[..., None]
    rng = np.random.default_rng(SEED)
    sign = rng.integers(0, 2, size=(H, W, 3), dtype=np.int64) * 2 - 1
    arr = np.clip(np.rint(base + sign * A), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)


if __name__ == "__main__":
    main()
