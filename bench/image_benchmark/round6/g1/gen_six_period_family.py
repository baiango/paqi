#!/usr/bin/env python3
"""six_period_family: rows cycle round-robin through six random-horizontal
families with vertical periods 2,3,4,5,6,7 and independent per-row DC.  A
single per-row outlier at x=5 prevents prefix revalidation from switching to
the true lag; top-4 ranked lags (36,24,12,18 by score/tie) cover the P<=4 and
P=6 families but miss P=5 and P=7, so those rows stay unpredicted.  PNG Sub
cancels DC and LZ77 matches rows inside the 27-row cycle.
"""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 6102
OUT = Path(__file__).resolve().parent / "six_period_family.png"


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
    rng = np.random.default_rng(SEED)
    periods = [2, 3, 4, 5, 6, 7]
    nfam = len(periods)
    pats = [rng.integers(0, 256, (p, N, 3), dtype=np.int64)
            for p in periods]
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y in range(N):
        f = y % nfam
        idx = (y // nfam) % periods[f]
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row = (pats[f][idx] + dc) % 256
        off = rng.integers(1, 256, 3, dtype=np.int64)
        row[5] = (row[5] + off) % 256
        img[y] = row.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
