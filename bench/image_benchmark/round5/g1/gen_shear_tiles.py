#!/usr/bin/env python3
"""shear_tiles: smooth 74x74 periodic tile (sum of two closed +-1 random-walk
cycles, one per axis) sampled through a diagonal 2D shear:
tile[(y + x) mod 74, (x + 3y) mod 74], with phase-offset correlated channels
and an independent per-row DC permutation per channel."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
P = 74
SEED = 5105
SEED_TILE = 5111
A = 1
B = 3


def closed_walk(rng, n):
    half = n // 2
    inc = np.concatenate([np.ones(half, dtype=np.int64), -np.ones(n - half, dtype=np.int64)])
    rng.shuffle(inc)
    start = int(rng.integers(0, 256))
    b = np.empty(n, dtype=np.int64)
    b[0] = start
    for t in range(1, n):
        b[t] = (b[t - 1] + inc[t - 1]) % 256
    assert (b[n - 1] + inc[n - 1]) % 256 == start
    return b


def main():
    rng = np.random.default_rng(SEED_TILE)
    u = closed_walk(rng, P)
    v = closed_walk(rng, P)
    rng_dc = np.random.default_rng(SEED)
    ys = np.arange(N, dtype=np.int64)[:, None]
    xs = np.arange(N, dtype=np.int64)[None, :]
    ty = (ys + A * xs) % P
    tx = (xs + B * ys) % P
    img = np.zeros((N, N, 3), dtype=np.uint8)
    for c in range(3):
        base = (u[(ty + c * 17) % P] + v[(tx + c * 29) % P]) % 256
        row_dc = rng_dc.permutation(N).astype(np.int64)
        plane = (base + row_dc[:, None]) % 256
        img[:, :, c] = plane.astype(np.uint8)
    out = Path(__file__).resolve().parent / "shear_tiles.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
