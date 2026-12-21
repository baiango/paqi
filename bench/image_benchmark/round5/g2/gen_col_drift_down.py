#!/usr/bin/env python3
"""col_drift_down: every column is a phase-shifted copy of a shared slow
vertical random walk (cyclic +/-1 steps) plus independent per-column DC.  Each
column base therefore mutates slowly (by +/-1) down y; PNG Up cancels DC and
sees each residual row as the previous residual row shifted right by one pixel
(3 bytes), so LZ77 matches ~765-byte overlaps cheaply.  The random per-column
DC breaks horizontal alignment for the causal shifted-row search and the
G / R-G / B-G transform widens the small vertical step residual.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 6101
OUT = Path(__file__).resolve().parent / "col_drift_down.png"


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
    # Cyclic +/-1 vertical steps with exactly balanced signs per channel.
    d = np.empty((256, 3), dtype=np.int64)
    for ch in range(3):
        v = np.ones(256, dtype=np.int64)
        v[128:] = -1
        d[:, ch] = rng.permutation(v)
    b = np.empty((256, 3), dtype=np.int64)
    b[0] = rng.integers(0, 256, (3,), dtype=np.int64)
    b[1:] = b[0] + np.cumsum(d[1:], axis=0)
    dc = rng.integers(0, 256, (256, 3), dtype=np.int64)
    img = np.empty((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        idx = (y - np.arange(256)) % 256
        img[y] = ((b[idx] + dc) % 256).astype(np.uint8)
    write_png(img, OUT, "up")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
