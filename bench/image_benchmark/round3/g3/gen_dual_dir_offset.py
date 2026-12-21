#!/usr/bin/env python3
"""dual_dir_offset: two real periodicities in different directions, neither seen.

Rows cycle with period 36 in y (vertical period) and every row carries an
independent period-8 horizontal component A[x%8] (a different period), plus a
uniform per-row DC.  Sub/Up both cancel the DC, but the row-period detector is
hard-capped at q<=32 (36 is invisible), and find_col_period only compares whole
columns of the Up plane, so a within-row period-8 component is invisible too.

Deterministic: numpy PCG64 with a fixed seed, PNG written with a forced Sub
filter (PNG filter type 1) and zlib level 9 so the filtered rows repeat exactly;
PIL only reads the file back for a bit-exactness assert.
"""
import hashlib
import struct
import zlib

import numpy as np
from PIL import Image

W = H = 256
SEED = 30001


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
    rows = rng.integers(0, 256, (36, W, 3))          # vertical period 36 (> qmax)
    A = rng.integers(0, 256, (8, 3))                 # horizontal period 8 (different)
    img = rows[np.arange(H) % 36].astype(np.int32)
    img += A[np.arange(W) % 8][None, :, :]
    dc = rng.integers(0, 256, (H, 3))                # per-row DC, Sub/Up cancel it
    img += dc[:, None, :]
    return (img % 256).astype(np.uint8)


def main():
    img = build()
    data = write_png_sub(img)
    path = 'bench/synth3/g3/dual_dir_offset.png'
    with open(path, 'wb') as f:
        f.write(data)
    assert np.array_equal(np.array(Image.open(path)), img), 'roundtrip'
    print(path, len(data), 'bytes', hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
