#!/usr/bin/env python3
"""five_period_rows: six row families with distinct vertical periods
[2,3,4,5,6,7] cycle round-robin (family = y % 6, phase = (y // 6) % P_f),
with independent per-row per-channel DC.  All row patterns repeat within the
deflate window (6*P <= 42 rows), so PNG Sub+LZ77 matches them cheaply; the
top-4 row lags are lags 36, 24, 48, 60, covering every family except P=7,
which stays random for the gradient predictor.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 5404
OUT = Path(__file__).resolve().parent / "five_period_rows.png"


def write_png(arr: np.ndarray, path: Path, flt: str = "sub") -> None:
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
    nfam = 6
    periods = [2, 3, 4, 5, 6, 7]
    pats = [rng.integers(0, 256, (p, 256, 3), dtype=np.int64) for p in periods]
    img = np.empty((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        f = y % nfam
        idx = (y // nfam) % periods[f]
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        img[y] = ((pats[f][idx] + dc) % 256).astype(np.uint8)
    write_png(img, OUT, "sub")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
