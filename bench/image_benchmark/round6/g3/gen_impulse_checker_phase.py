#!/usr/bin/env python3
"""impulse_checker_phase: a jittered diagonal (rotated square) lattice with
alternating checkerboard amplitude signs carries sparse impulses in G only,
over smooth linear backgrounds plus slowly varying row/column offsets. PNG
Sub cancels row DC, leaving cheap near-constant chroma residuals and sparse
G outliers; the fixed G / R-G / B-G lift spreads each G impulse into all
three lifted channels."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 6202
OUT = Path(__file__).resolve().parent / "impulse_checker_phase.png"
MAGS = np.array([32, 48, 64, 80], dtype=np.int64)


def write_png_sub(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)  # PNG Sub filter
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
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    img = np.empty((N, N, 3), dtype=np.int64)
    for c in range(3):
        gx = (1, 0, 2)[c]
        gy = (2, 1, 3)[c]
        col_off = (xx // 32) * 3
        row_off = ((np.arange(N) ** 2) // 512)[:, None]
        row_dc = rng.permutation(256).astype(np.int64)
        img[:, :, c] = (gx * xx + gy * yy + col_off + row_off +
                        row_dc[:, None]) % 256
    # Rotated diagonal lattice x=2(i+j), y=2(i-j) (density 1/8), jittered.
    for i in range(-80, 81):
        for j in range(-80, 81):
            x0 = 2 * (i + j)
            y0 = 2 * (i - j)
            if not (0 <= x0 < N and 0 <= y0 < N):
                continue
            x = x0 + int(rng.integers(-1, 2))
            y = y0 + int(rng.integers(-1, 2))
            if 0 <= x < N and 0 <= y < N:
                sgn = 1 if ((i + j) & 1) == 0 else -1
                mag = int(MAGS[int(rng.integers(0, len(MAGS)))])
                img[y, x, 1] = (img[y, x, 1] + sgn * mag) % 256
    out_img = img.astype(np.uint8)
    Image.fromarray(out_img, "RGB").save(OUT, optimize=True, compress_level=9)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
