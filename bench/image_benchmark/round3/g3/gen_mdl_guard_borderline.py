#!/usr/bin/env python3
"""mdl_guard_borderline: 32-row cycle tuned to 59.38% exact residual coverage.

Each 256-row image is 8 cycles of 32 rows: 19 rows of the cycle are shared
(residual repeats after Sub), 13 rows are fresh random rows.  Sub cancels the
per-row DC, so rows 32 apart are byte-identical for the 19 shared rows: matched
bytes / eligible bytes = 19/32 = 59.375%, which misses
`coverage_pct_at_least(60)` by 0.6 points, so the whole spatial path is dropped
even though repeats = 133 and the residual score is well inside the MDL guard.
The raw colour fallback then has to code a per-row DC field directly.

Deterministic: fixed numpy seed; PNG written with filter type 1 (Sub), zlib 9.
"""
import hashlib
import struct
import zlib

import numpy as np
from PIL import Image

W = H = 256
SEED = 30003


def write_png_sub(arr):
    h, w, _ = arr.shape
    raw = arr.astype(np.int32)
    sub = raw.copy()
    sub[:, 1:] = (raw[:, 1:] - raw[:, :-1]) & 0xFF
    lines = np.empty((h, 1 + 3 * w), np.uint8)
    lines[:, 0] = 1
    lines[:, 1:] = sub.reshape(h, 3 * w).astype(np.uint8)
    idat = zlib.compress(lines.tobytes(), 9)

    def chunk(t, d):
        return struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d) & 0xFFFFFFFF)

    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
            + chunk(b'IDAT', idat) + chunk(b'IEND', b''))


def build():
    rng = np.random.default_rng(SEED)
    q, stable = 32, 19
    shared = rng.integers(0, 256, (stable, W, 3))
    fresh = rng.integers(0, 256, (8 * (q - stable), W, 3))
    img = np.empty((H, W, 3), np.int32)
    fi = 0
    for y in range(H):
        i = y % q
        if i < stable:
            img[y] = shared[i]
        else:
            img[y] = fresh[fi]
            fi += 1
    dc = rng.integers(0, 256, (H, 3))
    img += dc[:, None, :]
    return (img % 256).astype(np.uint8)


def main():
    img = build()
    data = write_png_sub(img)
    path = 'bench/synth3/g3/mdl_guard_borderline.png'
    with open(path, 'wb') as f:
        f.write(data)
    assert np.array_equal(np.array(Image.open(path)), img), 'roundtrip'
    print(path, len(data), 'bytes', hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
