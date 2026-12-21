#!/usr/bin/env python3
"""g2-1: `fm_gradient` - stochastic (FM) screen over a smooth rainbow field.

What a human sees: a smooth two-dimensional rainbow gradient, like a printed
tone chart produced with a stochastic (FM) screen.

Adversarial construction: for every pixel and every colour channel the value
is the smooth local tone plus an *independent* 50/50 draw of +-24.  The smooth
tone is what makes the image look structured; the per-ink draw is i.i.d.

Why paqi struggles: every one of the 20 context models is built from already
decoded neighbour bytes and expects *spatial* regularity.  Independent ink
decisions carry none, so each counter sees a coin flip and the adaptive mixer
accumulates estimator noise on top of the true 3 bit/pixel decision entropy.
PNG, by contrast, filters away the smooth tone and then Huffman-codes the
stochastic screen close to its entropy, plane by plane.  YCoCg-R mixes the
three independent per-channel decisions into all three coded planes, so the
cross-channel contexts cannot cancel them either.

Deterministic: fixed PCG64 seed, numpy + PIL only.
"""
import os
import numpy as np
from PIL import Image

W = H = 256
SEED = 1001
A = 24

dst = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fm_gradient.png")


def smooth_field():
    y, x = np.mgrid[0:H, 0:W]
    u = x / (W - 1)
    v = y / (H - 1)
    r = 40 + 180 * (0.5 + 0.5 * np.sin(2 * np.pi * (1.3 * u + 0.2 * np.sin(2.1 * v))))
    g = 40 + 180 * (0.5 + 0.5 * np.sin(2 * np.pi * (1.1 * v + 0.3 * np.cos(2.7 * u)) + 2.0))
    b = 40 + 180 * (0.5 + 0.5 * np.sin(2 * np.pi * (0.9 * (u + v)) + 4.0))
    return np.dstack([r, g, b])


def main():
    rng = np.random.default_rng(SEED)
    # One independent ink decision per pixel and per channel.
    sign = rng.integers(0, 2, size=(H, W, 3), dtype=np.int64) * 2 - 1
    img = smooth_field() + sign * A
    arr = np.clip(np.rint(img), 0, 255).astype(np.uint8)
    Image.fromarray(arr, "RGB").save(dst, format="PNG", optimize=True, compress_level=9)


if __name__ == "__main__":
    main()
