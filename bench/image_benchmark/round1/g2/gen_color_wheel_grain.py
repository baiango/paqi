#!/usr/bin/env python3
"""g2-2: `color_wheel_grain` - radial hue wheel with stochastic dye scatter.

What a human sees: a colour wheel (hue around the circle, darkened towards the
rim) covered by a fine stochastic ink screen - a classic print/CRT alignment
test disc with grain.

Adversarial construction: the wheel is a purely 2-D smooth field, so MED/GAP
and the planar predictors can follow its curvature while gradient magnitude is
large near the centre; on top of it every channel gets an independent 50/50
+-24 ink decision.  The wheel gives the visible structure, the independent
scatter gives the model nothing local to learn.

Why paqi struggles: the wheel's hue rotates through every chroma direction, so
YCoCg-R's Co/Cg planes are simultaneously high-amplitude and high-curvature;
the independent per-channel scatter then becomes estimator noise in all three
coded planes.  PNG filters the smooth wheel per row and Huffman-codes the
scatter per plane with no cross-channel mixing to blur it.

Deterministic: fixed PCG64 seed, numpy + PIL only.
"""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 1002
A = 24

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "color_wheel_grain.png")


def wheel():
    y, x = np.mgrid[0:H, 0:W]
    u = x / (W - 1) - 0.5
    v = y / (H - 1) - 0.5
    r = np.hypot(u, v)
    hue = (np.arctan2(v, u) / (2 * np.pi)) % 1.0
    k = (5.0 + hue * 6.0) % 6.0
    f = k % 1.0
    rgb = np.dstack([
        np.clip(np.abs(k - 3) - 1, 0, 1),
        np.clip(2 - np.abs(k - 2), 0, 1),
        np.clip(2 - np.abs(k - 4), 0, 1),
    ])
    rgb = rgb * 0.85 + 0.10
    vignette = 0.35 + 0.65 * np.clip(r / 0.45, 0, 1)
    return rgb * vignette[..., None] * 255.0


def main():
    rng = np.random.default_rng(SEED)
    sign = rng.integers(0, 2, size=(H, W, 3), dtype=np.int64) * 2 - 1
    arr = np.clip(np.rint(wheel() + sign * A), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)


if __name__ == "__main__":
    main()
