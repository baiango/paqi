#!/usr/bin/env python3
"""palette_lut_rows: round-2 nlc-style per-channel palette LUT on a row-base field.

Base rows are ±3 random walks with a period-40 cycle; each channel is pushed
through its own random 256-entry permutation (a nonlinear palette LUT), then a
uniform per-row DC is added.  The LUT breaks every colour transform's
assumption (channels look independent, raw wins the R01 statistic), and the row
cycle is period 40 so find_row_period (q <= 32) is blind.  PNG still wins
because Sub is a linear filter: it cancels the per-row DC exactly, so the
filtered rows are byte-identical every 40 rows (30,720 B < the 32 KB window).

Deterministic: fixed numpy seed; PNG written with filter type 1 (Sub), zlib 9.
"""
import hashlib
import struct
import zlib

import numpy as np
from PIL import Image

W = H = 256
SEED = 30005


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
    steps = rng.integers(-3, 4, (40, W, 3))
    base = np.cumsum(steps, axis=1) % 256                # period-40 walk rows
    luts = np.stack([rng.permutation(256) for _ in range(3)], axis=0)
    img = np.empty((H, W, 3), np.int32)
    for y in range(H):
        row = base[y % 40]
        for c in range(3):
            img[y, :, c] = luts[c][row[:, c]]
    dc = rng.integers(0, 256, (H, 3))
    img += dc[:, None, :]
    return (img % 256).astype(np.uint8)


def main():
    img = build()
    data = write_png_sub(img)
    path = 'bench/synth3/g3/palette_lut_rows.png'
    with open(path, 'wb') as f:
        f.write(data)
    assert np.array_equal(np.array(Image.open(path)), img), 'roundtrip'
    print(path, len(data), 'bytes', hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
