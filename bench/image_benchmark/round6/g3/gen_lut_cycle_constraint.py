#!/usr/bin/env python3
"""lut_cycle_constraint: a shared piecewise-smooth index field k=(x+y+phase)
mod 256 with random bounded phase steps at irregular column-block boundaries,
mapped through three independent nonlinear 256-entry permutation LUTs and
given independent random per-column DC (constant down each column). PNG Up
cancels column DC and copies each row-block as a cheap shifted LZ match from
the previous row; the block phase steps break 8-byte normalized match contexts
every block, forcing paqi to code the first pixels of each block afresh."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 6505
WIDTHS = [5, 9, 6, 10, 7, 8, 11, 6, 9, 7, 12, 6]
OUT = Path(__file__).resolve().parent / "lut_cycle_constraint.png"


def write_png_up(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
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
    # Irregular column blocks with a deterministic bounded phase cycle.
    phase_x = np.zeros(N, dtype=np.int64)
    x = 0
    phi = int(rng.integers(0, 256))
    bi = 0
    while x < N:
        w = WIDTHS[bi % len(WIDTHS)]
        w = min(w, N - x)
        phase_x[x:x + w] = phi
        x += w
        bi += 1
        phi = (phi + int(rng.choice([-7, -5, -3, 3, 5, 7]))) % 256
    idx = (xx + yy + phase_x[None, :]) % 256
    img = np.empty((N, N, 3), dtype=np.int64)
    for c in range(3):
        lut = rng.permutation(256).astype(np.int64)
        col_dc = rng.permutation(256).astype(np.int64)
        img[:, :, c] = (lut[idx] + col_dc[None, :]) % 256
    out_img = img.astype(np.uint8)
    write_png_up(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "blocks_per_row=%d" % bi)


if __name__ == "__main__":
    main()
