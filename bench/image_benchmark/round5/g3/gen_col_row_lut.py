#!/usr/bin/env python3
"""col_row_lut: index=(y+3*x) mod 256 through an independent random
permutation LUT per channel, plus a random per-column DC cycle (constant down
each column). PNG Up cancels the column DC and every filtered row is a
circular shift by 3^-1=171 pixels of the previous row, so deflate finds long
row matches. The lift keeps the per-column DC, while row/col references and
the normalized delta match all see column-DC noise and fail."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 5102
OUT = Path(__file__).resolve().parent / "col_row_lut.png"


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
    idx = (yy + 3 * xx) % 256
    img = np.empty((N, N, 3), dtype=np.uint8)
    for c in range(3):
        lut = rng.permutation(256).astype(np.int64)
        dc = rng.permutation(256).astype(np.int64)[None, :]
        img[:, :, c] = ((lut[idx] + dc) % 256).astype(np.uint8)
    write_png_up(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
