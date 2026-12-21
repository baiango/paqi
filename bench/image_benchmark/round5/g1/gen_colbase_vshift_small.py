#!/usr/bin/env python3
"""colbase_vshift_small: per-column vertical shift cycling 1,2 px over a smooth
random-walk base (+-1..8 increments), correlated channels (small smooth lifts
around G) and an independent per-column uniform DC permutation per channel."""
import numpy as np
from PIL import Image
from pathlib import Path

N = 256
SEED = 5102
ALPH = np.array([-8, -7, -6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6, 7, 8], dtype=np.int64)
SMALL = np.array([-2, -1, 1, 2], dtype=np.int64)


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
    g = make_walk(rng, N, ALPH)
    dr = make_walk(rng, N, SMALL)
    db = make_walk(rng, N, SMALL)
    s = 1 + (xs % 2)  # small per-column vertical shift in {1, 2}
    idx = (ys - s) % N
    img = np.zeros((N, N, 3), dtype=np.uint8)
    for c, base in enumerate([(g + dr) % 256, g, (g + db) % 256]):
        dc = rng.permutation(N).astype(np.int64)
        img[:, :, c] = ((base[idx] + dc[None, :]) & 0xFF).astype(np.uint8)
    out = Path(__file__).resolve().parent / "colbase_vshift_small.png"
    Image.fromarray(img, "RGB").save(out, optimize=True)
    print(out)


if __name__ == "__main__":
    main()
