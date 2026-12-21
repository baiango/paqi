#!/usr/bin/env python3
"""shear_tile_lut: 4x4 grid of 64x64 tiles.  Every tile is a cyclic shift of
one 64-period diagonal-ramp base pattern (step a=19, coprime to 64) carrying
a random 64-value palette cycle, then each tile/channel applies a different
random nonlinear 8-bit palette permutation plus independent per-row DC.
Row-to-row phase shift 19 lies outside the +/-16 shifted-row search; PNG
Sub+LZ77 still matches each tile row against the previous row shifted by 19
pixels (two matches, 45 and 19 pixels).
"""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
T = 64
P = 64
A_STEP = 19
SEED = 6105
OUT = Path(__file__).resolve().parent / "shear_tile_lut.png"


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)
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
    rng_walk = np.random.default_rng(SEED + 10)
    f = rng_walk.permutation(256)[:P].astype(np.int64)
    ys = np.arange(T, dtype=np.int64)[:, None]
    xs = np.arange(T, dtype=np.int64)[None, :]
    base = f[(xs + A_STEP * ys) % P]
    img = np.empty((N, N, 3), dtype=np.uint8)
    ntx = N // T
    for ty in range(ntx):
        for tx in range(ntx):
            for c in range(3):
                dy = int(rng.integers(0, T))
                dx = int(rng.integers(0, T))
                tile = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
                lut = rng.permutation(256).astype(np.int64)
                img[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T, c] = lut[tile]
    row_dc = rng.integers(0, 256, (N, 3), dtype=np.int64)
    img = ((img.astype(np.int64) + row_dc[:, None, :]) % 256).astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
