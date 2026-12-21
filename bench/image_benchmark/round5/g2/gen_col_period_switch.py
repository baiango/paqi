#!/usr/bin/env python3
"""col_period_switch: columns have vertical period Q1=67 in the left half and
Q2=71 in the right half (both > 64 row-lag limit), with each successive column
phase-shifted by one row in its half, a random base profile per family, and
per-column DC.  PNG Up cancels DC; each row residual is the previous row's
residual shifted right by one pixel (3 bytes), giving cheap LZ77 matches inside
both halves.  The period is outside the causal row-lag range and the diagonal
phase defeats row/column gradient predictors in G / R-G / B-G.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 6202
OUT = Path(__file__).resolve().parent / "col_period_switch.png"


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
    q1, q2 = 67, 71
    b1 = rng.integers(0, 256, (q1, 3), dtype=np.int64)
    b2 = rng.integers(0, 256, (q2, 3), dtype=np.int64)
    dc = rng.integers(0, 256, (256, 3), dtype=np.int64)
    img = np.empty((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        for x in range(256):
            if x < 128:
                val = (b1[(y - x) % q1] + dc[x]) % 256
            else:
                val = (b2[(y - (x - 128)) % q2] + dc[x]) % 256
            img[y, x] = val.astype(np.uint8)
    write_png(img, OUT, "up")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
