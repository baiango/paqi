#!/usr/bin/env python3
"""tiled_shear_mix: 64x64 tiles of a smooth 64-period 2D walk field with a
different shear (A,B) per tile (A*B == 1 mod 64, lateral steps A=19..45),
phase offsets, a random per-tile/channel nonlinear palette permutation and
independent per-row per-channel DC.  No single global affine shear explains
all tiles; rows inside each tile stay cyclic horizontal shifts of one another
so PNG Sub+LZ77 matches them, while global row/shift search and gradients fail.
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
SEED = 6101
OUT = Path(__file__).resolve().parent / "tiled_shear_mix.png"


def closed_walk(rng, n):
    half = n // 2
    inc = np.concatenate([np.ones(half, dtype=np.int64),
                          -np.ones(n - half, dtype=np.int64)])
    rng.shuffle(inc)
    start = int(rng.integers(0, 256))
    b = np.empty(n, dtype=np.int64)
    b[0] = start
    for t in range(1, n):
        b[t] = (b[t - 1] + inc[t - 1]) % 256
    assert (b[n - 1] + inc[n - 1]) % 256 == start
    return b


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


def inv_mod32(a):
    for b in range(1, 32, 2):
        if (a * b) % 32 == 1:
            return b
    raise ValueError(a)


def main() -> None:
    rng = np.random.default_rng(SEED)
    rng_walk = np.random.default_rng(SEED + 10)
    u = closed_walk(rng_walk, P)
    v = closed_walk(rng_walk, P)
    pairs = [(19, 27), (23, 39), (25, 41), (27, 19), (31, 31),
             (33, 33), (37, 45), (39, 23), (41, 25), (45, 37)]
    order = rng.permutation(len(pairs) * 2)
    img = np.empty((N, N, 3), dtype=np.uint8)
    ntx = N // T
    tile_id = 0
    for ty in range(ntx):
        for tx in range(ntx):
            a, b = pairs[int(order[tile_id]) % len(pairs)]
            ox = int(rng.integers(0, P))
            oy = int(rng.integers(0, P))
            yl = np.arange(T, dtype=np.int64)[:, None]
            xl = np.arange(T, dtype=np.int64)[None, :]
            for c in range(3):
                phx = (ox + c * 7) % P
                phy = (oy + c * 13) % P
                base = (u[(yl + a * xl + phx) % P] +
                        v[(xl + b * yl + phy) % P]) % 256
                lut = rng.permutation(256).astype(np.int64)
                img[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T, c] = lut[base]
            tile_id += 1
    row_dc = rng.integers(0, 256, (N, 3), dtype=np.int64)
    img = ((img.astype(np.int64) + row_dc[:, None, :]) % 256).astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
