#!/usr/bin/env python3
"""Slot 5 - the estimator's tie-break hands the image to the wrong transform.

All rows of a channel share ONE base row (a random walk with a 13-symbol step
alphabet) and differ only by an i.i.d. per-row DC, so the field is A(x)+B(y):
in raw RGB it is exactly additive and MED = l+u-ul reproduces every pixel to the
bit.  The left/up conditional-entropy statistic is invariant under the reversible
colour transform (a per-pixel bijection of the alphabet), so raw and YCoCg-R come
out numerically tied; the 0.9 guard then falls through and the `else` branch
picks YCoCg-R.  YCoCg-R's arithmetic >>1 and mod-256 wrapping are not affine in
the row DC, so the transformed planes are no longer additive and MED stops being
exact.  PNG compresses the additive raw field with the Sub filter (the DC
cancels); the coder is left with planes in which its strongest expert is broken.

Deterministic: fixed seed, pure numpy + PIL.
"""
import hashlib
import os

import numpy as np
from PIL import Image

SEED = 20261219
N = 256
AMP = 6


def main():
    out = np.zeros((N, N, 3), np.uint8)
    for c in range(3):
        rng = np.random.default_rng(SEED + 606 + 31 * c)
        d = rng.integers(-AMP, AMP + 1, N)
        base = np.concatenate([[0], np.cumsum(d)[:-1]]) % 256
        off = rng.integers(0, 256, (N, 1))
        out[:, :, c] = (base[None, :] + off) % 256

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rowbase_tie.png")
    Image.fromarray(out, "RGB").save(path, optimize=True)
    print("rowbase_tie", out.shape, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
