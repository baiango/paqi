#!/usr/bin/env python3
"""block_shear: smooth per-channel walk horizontally sheared by a blockwise
constant shift changing every 8 rows (6*(y//8) mod 256), plus distinct per-row DC."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 4104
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
        for y in range(N):
            s = (6 * (y // 8)) % N
            row = np.roll(base, s)
            img[y, :, c] = ((row + dc[y]) & 0xFF).astype(np.uint8)
    out = Path(__file__).resolve().parent / "block_shear.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
