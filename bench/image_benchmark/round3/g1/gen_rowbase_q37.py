#!/usr/bin/env python3
"""rowbase_q37: cyclic row-base with Q=37 (detector cap is 32) + per-row DC.

37 base rows are independent short random walks with different amplitudes
(R/G/B = 1/4/16), so raw RGB is the cheapest colour candidate and the spatial
detector really is armed.  Row y replicates base row (y % 37); every row gets an
i.i.d. uniform 0..255 DC per channel, which PNG's Sub filter cancels exactly but
which destroys byte identity for paqi's match model.  37 Sub-filtered rows *
769 B = 28453 B is still inside PNG's 32 KB deflate window, so deflate matches
whole residual rows, while find_row_period only scans q <= 32.
"""
import numpy as np
from PIL import Image

Q = 37
W = H = 256
AMPS = (1, 4, 16)
SEED = 137038
OUT = "bench/synth3/g1/rowbase_q37.png"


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
