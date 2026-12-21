#!/usr/bin/env python3
"""col_two_period_interleave: columns alternate irregularly in blocky runs
between two vertical-period base families (Q_A=67, Q_B=71, both above the
64-row lag limit), each successive column in a run phase-shifted by one row in
its family profile, with independent per-column DC.  PNG Up cancels DC; within
each run the Up residual row is the previous row's residual shifted right by
one pixel (3 bytes), so LZ77 matches each run cheaply.  The long periods and
diagonal phase defeat the causal row/column gradient references in G / R-G /
B-G.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 6303
OUT = Path(__file__).resolve().parent / "col_two_period_interleave.png"


def write_png(arr: np.ndarray, path: Path, flt: str = "up") -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
        if flt == "sub":
            f = row.copy()
            f[1:] = (row[1:] - row[:-1]) % 256
            ft = 1
        elif flt == "up":
            f = (row - prev) % 256
            ft = 2
        else:
            f = row
            ft = 0
        raw.append(ft)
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
    qa, qb = 67, 71
    pa = rng.integers(0, 256, (qa, 3), dtype=np.int64)
    pb = rng.integers(0, 256, (qb, 3), dtype=np.int64)
    fam = np.zeros(256, dtype=np.int64)
    x = 0
    cur = 0
    while x < 256:
        ln = int(rng.integers(12, 29)) if cur == 0 else int(rng.integers(4, 11))
        ln = min(ln, 256 - x)
        fam[x:x + ln] = cur
        x += ln
        cur ^= 1
    dc = rng.integers(0, 256, (256, 3), dtype=np.int64)
    img = np.empty((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        for x in range(256):
            if fam[x] == 0:
                val = (pa[(y - x) % qa] + dc[x]) % 256
            else:
                val = (pb[(y - x) % qb] + dc[x]) % 256
            img[y, x] = val.astype(np.uint8)
    write_png(img, OUT, "up")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "B_frac=%.3f" % float((fam == 1).mean()))


if __name__ == "__main__":
    main()
