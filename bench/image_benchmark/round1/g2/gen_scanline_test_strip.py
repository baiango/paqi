#!/usr/bin/env python3
"""g2-5: `scanline_test_strip` - horizontal print test strip with line-to-line drift.

What a human sees: a smooth hue ramp running top to bottom (red through green,
blue, magenta), like a printer/scanner density test strip, with a fine
stochastic ink texture.

Adversarial construction: every row carries one colour, but each row's colour
is jittered by an independent +-25 per channel (line-to-line exposure drift)
and every pixel/channel gets an independent 50/50 +-22 grain draw.

Why paqi struggles: because the drift is drawn per row, consecutive rows are
*not* shifted copies, so the match model's 8-byte hashes never repeat and the
vertical contexts (U, UL, UU) are misled; the smooth ramp still tells PNG's
row filters almost everything about the low-frequency tone, so PNG codes the
drift per row and the grain per plane.  The independent per-channel grain is
again spread across all three YCoCg-R planes, defeating the cross-channel
contexts.

Deterministic: fixed PCG64 seed, numpy + PIL only.
"""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 1005
A = 22
DRIFT = 25

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "scanline_test_strip.png")


def main():
    rng = np.random.default_rng(SEED)
    t = np.arange(H, dtype=np.float64) / (H - 1)
    ramp = np.stack([
        128 + 110 * np.sin(2 * np.pi * t + 0.3),
        128 + 110 * np.sin(2 * np.pi * t + 2.3),
        128 + 110 * np.sin(2 * np.pi * t + 4.2),
    ], axis=1)
    drift = rng.integers(-DRIFT, DRIFT + 1, size=(H, 3), dtype=np.int64)
    base = np.repeat((ramp + drift)[:, None, :], W, axis=1)
    sign = rng.integers(0, 2, size=(H, W, 3), dtype=np.int64) * 2 - 1
    arr = np.clip(np.rint(base + sign * A), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)


if __name__ == "__main__":
    main()
