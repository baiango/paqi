#!/usr/bin/env python3
"""col_four_period: columns switch in short irregular runs among five
vertical-period base families with Q=[67,71,73,79,83] (all beyond the 64-lag
limit and the top-3 column lag list), diagonal phase (y-x) mod Q and
independent per-column DC.  PNG Up cancels DC and within each run the Up
residual row y is row y-1 shifted one pixel right, so LZ77 matches runs.
"""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 6103
OUT = Path(__file__).resolve().parent / "col_four_period.png"


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = (row - prev) % 256
        raw.append(2)
        raw += f.astype(np.uint8).tobytes()
        prev = row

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
    qs = [67, 71, 73, 79, 83]
    pats = [rng.integers(0, 256, (q, 3), dtype=np.int64) for q in qs]
    fam = np.zeros(N, dtype=np.int64)
    x = 0
    r = 0
    order = list(rng.permutation(len(qs)))
    while x < N:
        f = int(order[r % len(qs)])
        ln = int(rng.integers(4, 13))
        ln = min(ln, N - x)
        fam[x:x + ln] = f
        x += ln
        r += 1
    dc = rng.integers(0, 256, (N, 3), dtype=np.int64)
    img = np.empty((N, N, 3), dtype=np.uint8)
    ys = np.arange(N, dtype=np.int64)
    for x in range(N):
        f = int(fam[x])
        q = qs[f]
        idx = (ys - x) % q
        img[:, x, :] = ((pats[f][idx] + dc[x]) % 256).astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "runs=%d" % r)


if __name__ == "__main__":
    main()
