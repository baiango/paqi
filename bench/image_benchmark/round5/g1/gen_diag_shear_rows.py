#!/usr/bin/env python3
"""diag_shear_rows: 2D affine tilt of a smooth +-1..8 random-walk base.
plane[y,x] = U[(y + 3x) mod N] gives each row a horizontal shift of 171*y
(3*171 = 1 mod 256) and each column a vertical shift of 3*x. Channels are
phase-offset copies of U, with a distinct per-row linear DC ramp and a
per-column uniform DC permutation per channel."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 5103
P = 3
ALPH = np.array([-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)


def make_walk(rng, n, alph):
    inc = rng.choice(alph, size=n)
    start = int(rng.integers(0, 256))
    b = np.empty(n, dtype=np.int64)
    b[0] = start
    b[1:] = (start + np.cumsum(inc[1:])) % 256
    return b


def main():
    rng = np.random.default_rng(SEED)
    ys = np.arange(N, dtype=np.int64)[:, None]
    xs = np.arange(N, dtype=np.int64)[None, :]
    u = make_walk(rng, N, ALPH)
    t = (ys + P * xs) % N
    img = np.zeros((N, N, 3), dtype=np.uint8)
    for c in range(3):
        base = u[(t + c * 17) % N]  # phase-offset correlated channels
        col_dc = rng.permutation(N).astype(np.int64)
        slope = int(rng.integers(1, 9))
        row_dc = (slope * np.arange(N, dtype=np.int64)) % 256
        plane = (base + row_dc[:, None] + col_dc[None, :]) % 256
        img[:, :, c] = plane.astype(np.uint8)
    out = Path(__file__).resolve().parent / "diag_shear_rows.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
