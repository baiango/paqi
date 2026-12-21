#!/usr/bin/env python3
"""correlated_rowbase_ycocg: channels are the same row base plus fixed offsets.

R = base + 40, G = base, B = base + 200 (mod 256), base rows cycle with period
40, and every row gets one shared per-row DC.  Because all three channels are
affine copies of one field, the R01 order-1 statistic sees YCoCg-R as ~3x
cheaper than raw (Co and Cg are constants), so the colour selector never even
lets the raw spatial candidate compete; the period-40 row cycle is above the
detector's q<=32 cap as well.  PNG's Sub filter cancels the DC exactly and its
LZ77 window (32 KB) still reaches a 40-row repeat at 40*768 = 30,720 B.

Deterministic: fixed numpy seed; PNG written with filter type 1 (Sub) and zlib 9.
"""
import hashlib
import struct
import zlib

import numpy as np
from PIL import Image

W = H = 256
SEED = 30002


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
    base = rng.integers(0, 256, (40, W))             # row cycle, period 40
    offs = np.array([40, 0, 200])                    # fixed per-channel offsets
    dc = rng.integers(0, 256, H)                     # shared per-row DC
    img = base[np.arange(H) % 40][:, :, None] + offs[None, None, :] + dc[:, None, None]
    return (img % 256).astype(np.uint8)


def main():
    img = build()
    data = write_png_sub(img)
    path = 'bench/synth3/g3/correlated_rowbase_ycocg.png'
    with open(path, 'wb') as f:
        f.write(data)
    assert np.array_equal(np.array(Image.open(path)), img), 'roundtrip'
    print(path, len(data), 'bytes', hashlib.sha256(data).hexdigest())


if __name__ == '__main__':
    main()
