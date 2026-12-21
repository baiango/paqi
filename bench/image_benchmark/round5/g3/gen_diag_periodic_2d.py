#!/usr/bin/env python3
"""diag_periodic_2d: periodic pattern along both diagonals. The index
idx = 5*x - 3*y = (x+y) + 4*(x-y) mod 256 combines the x+y and x-y diagonal
phases; each channel maps idx through a nonlinear 256-entry LUT over a
32-level smooth-step palette and adds an independent random per-column DC.
Both diagonal periods exceed 64 so no row/col lag <=64 matches; PNG Up
cancels the column DC and each filtered row is a circular shift of the
previous one, which deflate LZ-compresses to a few KB."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 5103
OUT = Path(__file__).resolve().parent / "diag_periodic_2d.png"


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
    u = (xx + yy) % 256
    v = (xx - yy) % 256
    idx = (u + 4 * v) % 256  # == (5*xx - 3*yy) mod 256
    img = np.empty((N, N, 3), dtype=np.uint8)
    for c in range(3):
        # 32-level palette values 0,8,...,248 in a nonlinear 256-entry order
        lut = (rng.permutation(256).astype(np.int64) // 8) * 8
        dc = rng.permutation(256).astype(np.int64)[None, :]
        img[:, :, c] = ((lut[idx] + dc) % 256).astype(np.uint8)
    write_png_up(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
