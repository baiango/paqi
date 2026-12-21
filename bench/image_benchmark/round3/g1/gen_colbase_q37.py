#!/usr/bin/env python3
"""colbase_q37: transposed trap, Q=37 base columns with per-column DC.

Column x replicates base column (x % 37); the base profiles are independent
random walks down y with amplitudes 1/4/16, so raw RGB wins the colour selector
and find_col_period is really armed.  Each column carries its own i.i.d. uniform
DC, which PNG's Up filter cancels exactly.  The Up-filtered image is periodic
with period 37 columns (111 bytes) so deflate matches every row, but
find_col_period only scans q <= 32.
"""
import numpy as np
from PIL import Image

Q = 37
W = H = 256
AMPS = (1, 4, 16)
SEED = 237038
OUT = "bench/synth3/g1/colbase_q37.png"


def main() -> None:
    rng = np.random.default_rng(SEED)
    steps = np.stack([rng.integers(-a, a + 1, size=(Q, H)) for a in AMPS], axis=2)
    walk = np.cumsum(steps, axis=1)          # profile down each base column
    base = (128 + walk) % 256                # (Q, H, 3)
    img = base[np.arange(W) % Q].transpose(1, 0, 2)   # (H, W, 3)
    dc = rng.integers(0, 256, size=(W, 3))   # per-column DC, independent channels
    img = (img + dc[None, :, :]) % 256
    Image.fromarray(img.astype(np.uint8), "RGB").save(
        OUT, optimize=True, compress_level=9, filter=2
    )


if __name__ == "__main__":
    main()
