#!/usr/bin/env python3
"""period_switch_irregular: five row base tables with vertical periods
2..6 are visited in irregular blocks whose non-periodic lengths follow a
fixed-seed irregular sequence starting 5,7,11,...; every block length is at
least its period and every five-block span stays under the 32 KiB LZ window,
so PNG Sub matches every repeated row, while the varying block lengths move
all repeat lags off the fixed top-4 candidates.  Per-row DC plus an x=5
per-row outlier complete the trap."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 7205
OUT = Path(__file__).resolve().parent / "period_switch_irregular.png"
PERIODS = [2, 3, 4, 5, 6]
# irregular, non-periodic block lengths (fixed seed search), sum = 256
LENGTHS = [5, 7, 11, 9, 8, 5, 7, 11, 5, 6, 11, 5, 7, 8, 7, 10, 6,
           8, 9, 6, 8, 5, 5, 10, 11, 6, 5, 6, 10, 11, 5, 7, 5, 11]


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
    segs = []
    y = 0
    lengths = LENGTHS
    assert sum(lengths) == N
    for i, ln in enumerate(lengths):
        p = PERIODS[i % len(PERIODS)]
        assert ln >= p
        segs.append((y, ln, p))
        y += ln
    # verify every 5-segment span stays in the deflate window
    for i in range(len(lengths) - 4):
        assert sum(lengths[i:i + 5]) <= 40
    pats = {p: rng.integers(0, 256, (p, N, 3), dtype=np.int64)
            for p in PERIODS}
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y0, ln, p in segs:
        for t in range(ln):
            row = (pats[p][t % p] +
                   rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
            off = rng.integers(1, 256, 3, dtype=np.int64)
            row[5] = (row[5] + off) % 256
            img[y0 + t] = row.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "segs=%d lens=%s" % (len(segs), lengths))


if __name__ == "__main__":
    main()
