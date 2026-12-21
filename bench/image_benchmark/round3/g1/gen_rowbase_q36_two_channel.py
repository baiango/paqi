#!/usr/bin/env python3
"""rowbase_q36_two_channel: two interleaved periods, neither acceptable.

Rows 0..169 replicate base rows of period Q1=36 (unsearchable: cap 32) with
amplitudes 1/4/16, so raw RGB wins and the detector runs.  Coverage at q=36
over the whole image is 134/220 = 60.9%, i.e. exactly at the 60% gate -- but q=36
is never scanned.  Rows 170..255 switch to a second, independent row-base with
period Q2=29, which *is* in range yet only reaches 57/227 = 25.1% coverage, so
the 60% filter also rejects the best in-range candidate.  PNG's Sub filter still
cancels every per-row DC and deflate matches both halves.
"""
import numpy as np
from PIL import Image

Q1 = 36
Q2 = 29
SWITCH = 170
W = H = 256
AMPS = (1, 4, 16)
SEED = 336030
OUT = "bench/synth3/g1/rowbase_q36_two_channel.png"


def main() -> None:
    rng = np.random.default_rng(SEED)

    def rowbase(q: int, n: int) -> np.ndarray:
        steps = np.stack([rng.integers(-a, a + 1, size=(q, W)) for a in AMPS], axis=2)
        base = (128 + np.cumsum(steps, axis=1)) % 256
        dc = rng.integers(0, 256, size=(n, 3))
        return (base[np.arange(n) % q] + dc[:, None, :]) % 256

    head = rowbase(Q1, SWITCH)
    tail = rowbase(Q2, H - SWITCH)
    img = np.concatenate([head, tail], axis=0)
    Image.fromarray(img.astype(np.uint8), "RGB").save(
        OUT, optimize=True, compress_level=9, filter=1
    )


if __name__ == "__main__":
    main()
