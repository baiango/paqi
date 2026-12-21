#!/usr/bin/env python3
"""rowbase_q41: exact period-ceiling edge, Q=41 (detector cap is 32).

Same row-base + per-row-DC mechanism as rowbase_q37 with Q=41 and amplitudes
1/4/16 (raw RGB wins, so find_row_period is armed).  41 Sub-filtered rows *
769 B = 31529 B: still inside PNG's 32 KB deflate window (Q=43 would overflow
it), while find_row_period only scans q <= 32, so only deflate sees the period.
"""
import numpy as np
from PIL import Image

Q = 41
W = H = 256
AMPS = (1, 4, 16)
SEED = 141042
OUT = "bench/synth3/g1/rowbase_q41.png"


def main() -> None:
    rng = np.random.default_rng(SEED)
    steps = np.stack([rng.integers(-a, a + 1, size=(Q, W)) for a in AMPS], axis=2)
    walk = np.cumsum(steps, axis=1)
    base = (128 + walk) % 256
    dc = rng.integers(0, 256, size=(H, 3))
    img = (base[np.arange(H) % Q] + dc[:, None, :]) % 256
    Image.fromarray(img.astype(np.uint8), "RGB").save(
        OUT, optimize=True, compress_level=9, filter=1
    )


if __name__ == "__main__":
    main()
