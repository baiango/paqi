#!/usr/bin/env python3
"""rowbase_shift_col: transposed variant. Each channel has a smooth walk B
indexed by row; column x takes B rotated by 3*x mod 256 plus a distinct
per-column uniform DC offset."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 4102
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
    ys = np.arange(N, dtype=np.int64)[:, None]
    xs = np.arange(N, dtype=np.int64)[None, :]
    img = np.zeros((N, N, 3), dtype=np.uint8)
    for c in range(3):
        base = make_walk(rng, N)
        dc = rng.permutation(N).astype(np.int64)
        idx = (ys - 3 * xs) % N
        plane = (base[idx] + dc[None, :]) & 0xFF
        img[:, :, c] = plane.astype(np.uint8)
    out = Path(__file__).resolve().parent / "rowbase_shift_col.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
