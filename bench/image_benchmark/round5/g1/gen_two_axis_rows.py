#!/usr/bin/env python3
"""two_axis_rows: diagonal smooth base U[(y + 5x) mod N] (columns rotated
vertically by rate 5 per column) whose rows are rotated horizontally by
alternating-sign shifts srow[y] = +1 (even y), -1 (odd y):
base[y,x] = U[(y + 5*(x - srow[y])) mod N]. Channels are phase-offset copies
of the walk; each has a distinct per-row linear DC ramp and per-column
uniform DC permutation."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 5104
RATE = 5
SROW = 1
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
    y = np.arange(N, dtype=np.int64)
    u = make_walk(rng, N, ALPH)
    srow = np.where(y % 2 == 0, SROW, -SROW) % N
    xr = (xs - srow[:, None]) % N
    t = (ys + RATE * xr) % N
    img = np.zeros((N, N, 3), dtype=np.uint8)
    for c in range(3):
        base = u[(t + c * 17) % N]  # phase-offset correlated channels
        col_dc = rng.permutation(N).astype(np.int64)
        slope = int(rng.integers(1, 9))
        row_dc = (slope * np.arange(N, dtype=np.int64)) % 256
        plane = (base + row_dc[:, None] + col_dc[None, :]) % 256
        img[:, :, c] = plane.astype(np.uint8)
    out = Path(__file__).resolve().parent / "two_axis_rows.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
