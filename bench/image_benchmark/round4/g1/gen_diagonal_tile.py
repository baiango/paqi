#!/usr/bin/env python3
"""diagonal_tile: a 64x256 base tile whose rows are diagonal slices of one
smooth per-channel walk (row r shifted 6*r), tiled four times vertically with
an extra 3*y shear; distinct per-row uniform DC."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
TILE_H = 64
SEED = 4105
ALPH = np.array([-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)


def make_walk(rng, n):
    inc = rng.choice(ALPH, size=n)
    start = int(rng.integers(0, 256))
    b = np.empty(n, dtype=np.int64)
    b[0] = start
    b[1:] = (start + np.cumsum(inc[1:])) % 256
    return b


def main():
    rng = np.random.default_rng(SEED)
    img = np.zeros((N, N, 3), dtype=np.uint8)
    for c in range(3):
        base = make_walk(rng, N)
        dc = rng.permutation(N).astype(np.int64)
        tile = np.empty((TILE_H, N), dtype=np.int64)
        for r in range(TILE_H):
            tile[r] = np.roll(base, (6 * r) % N)
        for y in range(N):
            row = np.roll(tile[y % TILE_H], (3 * y) % N)
            img[y, :, c] = ((row + dc[y]) & 0xFF).astype(np.uint8)
    out = Path(__file__).resolve().parent / "diagonal_tile.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
