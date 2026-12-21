#!/usr/bin/env python3
"""two_phase_rows: two interleaved row families with independent smooth walks
and different shift rates (even rows 7*y, odd rows 11*y+5), distinct per-row DC."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 4103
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
        base_a = make_walk(rng, N)
        base_b = make_walk(rng, N)
        dc = rng.permutation(N).astype(np.int64)
        for y in range(N):
            if y % 2 == 0:
                base = base_a
                s = (7 * y) % N
            else:
                base = base_b
                s = (11 * y + 5) % N
            row = np.roll(base, s)
            img[y, :, c] = ((row + dc[y]) & 0xFF).astype(np.uint8)
    out = Path(__file__).resolve().parent / "two_phase_rows.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
