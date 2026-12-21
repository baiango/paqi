#!/usr/bin/env python3
"""phase_rotated_rowbase: Q base rows rotated by a progressive phase.

Ten random base rows; row y is base[y % 10] circularly rotated by
phase(y) = (7*y) mod 40, plus a uniform per-row DC.  Every row carries the same
byte multiset as its base row but at a different phase, so no two neighbouring
rows are equal; rows only repeat exactly when both the base index and the phase
agree, i.e. every 40 rows (lcm(10,40)).  Sub cancels the DC, so PNG can still
match a whole 768-byte row at distance 40*768 = 30,720 B < 32 KB, while the
spatial detector's q <= 32 window and whole-row hashing see nothing at all.

Deterministic: fixed numpy seed; PNG written with filter type 1 (Sub), zlib 9.
"""
import hashlib
import struct
import zlib

import numpy as np
from PIL import Image

W = H = 256
SEED = 30004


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
    base = rng.integers(0, 256, (10, W, 3))          # Q = 10 base rows
    img = np.empty((H, W, 3), np.int32)
    for y in range(H):
        ph = (7 * y) % 40                            # phase period 40 > qmax
        img[y] = np.roll(base[y % 10], -ph, axis=0)
    dc = rng.integers(0, 256, (H, 3))
    img += dc[:, None, :]
    return (img % 256).astype(np.uint8)


def main():
    img = build()
    data = write_png_sub(img)
    path = 'bench/synth3/g3/phase_rotated_rowbase.png'
    with open(path, 'wb') as f:
        f.write(data)
    assert np.array_equal(np.array(Image.open(path)), img), 'roundtrip'
    print(path, len(data), 'bytes', hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
