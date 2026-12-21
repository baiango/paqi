#!/usr/bin/env python3
"""indep_hf_mixed: fixed-lift mixing over independent channel fields with a
column-DC cycle. G is a smooth 2D-walk field B_G[(x+y) mod 256]; R and B are
independent high-frequency permutation fields at different phases, each plus
an independent random per-column DC. PNG Up cancels the column DC and every
filtered row is a circular 1-pixel shift of the previous row, so deflate
LZ-compresses the image to a few KB. Paqi's fixed G / R-G / B-G lift mixes
the independent fields into noise-like differences and the column DC breaks
row/col reference alignment."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 5101
PHASES = (0, 37, 89)
OUT = Path(__file__).resolve().parent / "indep_hf_mixed.png"


def write_png_up(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int32)
    for y in range(h):
        row = arr[y].astype(np.int32)
        f = (row - prev) % 256
        raw.append(2)  # PNG Up filter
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
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    idx = (xx + yy) % 256
    img = np.empty((N, N, 3), dtype=np.uint8)
    for c in range(3):
        if c == 0:
            steps = rng.integers(-2, 3, size=256, dtype=np.int64)
            base = np.roll(np.cumsum(steps) % 256, PHASES[c])
        else:
            base = np.roll(rng.permutation(256).astype(np.int64), PHASES[c])
        dc = rng.permutation(256).astype(np.int64)[None, :]
        img[:, :, c] = ((base[idx] + dc) % 256).astype(np.uint8)
    write_png_up(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
