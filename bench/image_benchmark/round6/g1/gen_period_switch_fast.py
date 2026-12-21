#!/usr/bin/env python3
"""period_switch_fast: 11 row segments of 18..28 rows, each with a distinct
row-period family P in 2..12 and fresh random horizontal bases, plus
independent per-row DC and a random per-row outlier at x=5 (blocking prefix
revalidation).  Period changes every segment; top-4 global lags cover only
four segments.  PNG Sub cancels DC and LZ77 matches repeated rows inside each
segment.
"""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 6104
OUT = Path(__file__).resolve().parent / "period_switch_fast.png"
SEG_LENS = [24, 20, 26, 22, 18, 28, 21, 25, 19, 27, 26]


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)
        raw += f.astype(np.uint8).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def main() -> None:
    assert sum(SEG_LENS) == N
    rng = np.random.default_rng(SEED)
    periods = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    order = [int(p) for p in rng.permutation(periods)]
    img = np.empty((N, N, 3), dtype=np.uint8)
    y0 = 0
    for p in order:
        plen = SEG_LENS[order.index(p)]
        pats = rng.integers(0, 256, (p, N, 3), dtype=np.int64)
        for t in range(plen):
            y = y0 + t
            idx = t % p
            dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
            row = (pats[idx] + dc) % 256
            off = rng.integers(1, 256, 3, dtype=np.int64)
            row[5] = (row[5] + off) % 256
            img[y] = row.astype(np.uint8)
        y0 += plen
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "periods=%s" % order)


if __name__ == "__main__":
    main()
