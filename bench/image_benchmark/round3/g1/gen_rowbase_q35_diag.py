#!/usr/bin/env python3
"""rowbase_q35_diag: period 35 plus a per-row diagonal perturbation.

Row y replicates base row (y % 35) with amplitudes 1/4/16 (raw RGB wins, so the
row hashes are really examined) and an i.i.d. uniform per-row DC that PNG's Sub
filter cancels.  A single deterministic diagonal pixel per row, ((7*y) % 256,
bump +1..+3 per channel), breaks exact residual-row equality, so even a detector
with qmax lifted past 35 would fail the whole-row hash/equality test.  Deflate
only loses a few bytes around that pixel and still matches the ~765-byte
remainder at distance 35*769 = 26915 B.
"""
import numpy as np
from PIL import Image

Q = 35
W = H = 256
AMPS = (1, 4, 16)
SEED = 435036
OUT = "bench/synth3/g1/rowbase_q35_diag.png"


def main() -> None:
    rng = np.random.default_rng(SEED)
    steps = np.stack([rng.integers(-a, a + 1, size=(Q, W)) for a in AMPS], axis=2)
    walk = np.cumsum(steps, axis=1)
    base = (128 + walk) % 256
    dc = rng.integers(0, 256, size=(H, 3))
    img = (base[np.arange(H) % Q] + dc[:, None, :]) % 256
    ys = np.arange(H)
    xs = (7 * ys) % W
    bump = rng.integers(1, 4, size=(H, 3))
    img[ys, xs] = (img[ys, xs] + bump) % 256
    Image.fromarray(img.astype(np.uint8), "RGB").save(
        OUT, optimize=True, compress_level=9, filter=1
    )


if __name__ == "__main__":
    main()
