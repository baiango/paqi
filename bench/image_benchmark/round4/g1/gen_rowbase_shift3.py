#!/usr/bin/env python3
"""rowbase_shift3: one smooth random-walk base per channel; row y is the
base rotated by 3*y mod 256, plus a distinct per-row uniform DC offset."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 4101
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
            s = (3 * y) % N
            row = np.roll(base, s)
            img[y, :, c] = ((row + dc[y]) & 0xFF).astype(np.uint8)
    out = Path(__file__).resolve().parent / "rowbase_shift3.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
