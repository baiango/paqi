#!/usr/bin/env python3
"""multiscale_tiles: mixed 8x8, 16x16 and 32x32 tiles each hold a rotated,
reflected or permuted smooth 2D gradient pattern with independent per-tile
DC offsets (multiples of 16), plus smooth global curvature and per-row random
DC in every raw channel.  PNG Sub cancels row DC and tile DC interiors and
compresses the small boundary residual alphabet, while the fixed G/R-G/B-G
lift mixes three patterns and their tile DCs at every mixed-scale boundary."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 8505
OUT = Path(__file__).resolve().parent / "multiscale_tiles.png"


def _paeth(a, b, c):
    p = a + b - c
    pa = np.abs(p - a)
    pb = np.abs(p - b)
    pc = np.abs(p - c)
    return np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, b, c))


def _filtered(arr, ftype):
    h, w, c = arr.shape
    bpp = c
    raw = bytearray()
    prev = np.zeros(w * c, dtype=np.int32)
    for y in range(h):
        row = arr[y].reshape(-1).astype(np.int32)
        if ftype == 0:
            f = row
        elif ftype == 1:
            f = row.copy()
            f[bpp:] = (row[bpp:] - row[:-bpp]) % 256
        elif ftype == 2:
            f = (row - prev) % 256
        elif ftype == 3:
            left = np.zeros_like(row)
            left[bpp:] = row[:-bpp]
            f = (row - ((left + prev) // 2)) % 256
        else:
            left = np.zeros_like(row)
            ul = np.zeros_like(row)
            left[bpp:] = row[:-bpp]
            ul[bpp:] = prev[:-bpp]
            f = (row - _paeth(left, prev, ul)) % 256
        raw.append(ftype)
        raw += f.astype(np.uint8).tobytes()
        prev = row
    return bytes(raw)


def _adaptive(arr):
    h, w, c = arr.shape
    bpp = c
    raw = bytearray()
    prev = np.zeros(w * c, dtype=np.int32)
    for y in range(h):
        row = arr[y].reshape(-1).astype(np.int32)
        cands = []
        for ftype in range(5):
            if ftype == 0:
                f = row
            elif ftype == 1:
                f = row.copy()
                f[bpp:] = (row[bpp:] - row[:-bpp]) % 256
            elif ftype == 2:
                f = (row - prev) % 256
            elif ftype == 3:
                left = np.zeros_like(row)
                left[bpp:] = row[:-bpp]
                f = (row - ((left + prev) // 2)) % 256
            else:
                left = np.zeros_like(row)
                ul = np.zeros_like(row)
                left[bpp:] = row[:-bpp]
                ul[bpp:] = prev[:-bpp]
                f = (row - _paeth(left, prev, ul)) % 256
            s = int(np.minimum(f, 256 - f).sum())
            cands.append((s, ftype, f))
        _, ftype, f = min(cands, key=lambda t: (t[0], t[1]))
        raw.append(ftype)
        raw += f.astype(np.uint8).tobytes()
        prev = row
    return bytes(raw)


def write_png_best(arr, path):
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    best = None
    for ftype in range(5):
        filt = _filtered(arr, ftype)
        comp = zlib.compress(filt, 9)
        if best is None or len(comp) < len(best[1]):
            best = (filt, comp)
    filt = _adaptive(arr)
    comp = zlib.compress(filt, 9)
    if len(comp) < len(best[1]):
        best = (filt, comp)

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", best[1]) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def smooth_tile_field(size, kind, rng):
    u, v = np.mgrid[0:size, 0:size].astype(np.int64)
    # Smooth coordinate-index patterns (64-level) rotated/flipped per tile.
    a = int(rng.integers(-2, 3))
    b = int(rng.integers(-2, 3))
    c1 = int(rng.integers(-2, 3))
    c2 = int(rng.integers(-2, 3))
    if kind == 0:
        f = a * u + b * v + ((c1 * u * u + c2 * v * v) // max(size, 8))
    elif kind == 1:
        f = a * v - b * u + ((c1 * (u - v) ** 2) // max(size * 2, 16))
    elif kind == 2:
        f = ((u + c1) * (v + c2)) // max(size // 2, 4) + a * u - b * v
    else:
        f = ((u * u - v * v + c1 * u * v) // max(size * 2, 16) + a * v + b * u)
    return f


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    img = np.zeros((N, N, 3), dtype=np.int64)
    # 64-level nonlinear palette for the high-frequency G channel.
    pal = (4 * rng.integers(0, 64, size=64)).astype(np.int64)
    # Build a mixed octree-like tiling of 32x32 macro blocks.
    tiles = []
    for my in range(0, N, 32):
        for mx in range(0, N, 32):
            r = int(rng.integers(0, 10))
            if r < 3:
                tiles.append((mx, my, 32))
            elif r < 7:
                for dy in (0, 16):
                    for dx in (0, 16):
                        tiles.append((mx + dx, my + dy, 16))
            else:
                for dy in (0, 16):
                    for dx in (0, 16):
                        if int(rng.integers(0, 2)) == 0:
                            tiles.append((mx + dx, my + dy, 16))
                        else:
                            for sy in (0, 8):
                                for sx in (0, 8):
                                    tiles.append((mx + dx + sx, my + dy + sy, 8))
    for (tx, ty, ts) in tiles:
        for ch in range(3):
            field = smooth_tile_field(ts, int(rng.integers(0, 4)), rng)
            rot = int(rng.integers(0, 4))
            field = np.rot90(field, rot)
            if int(rng.integers(0, 2)):
                field = np.fliplr(field)
            if ch == 1:
                # Nonlinear palette mapping of the smooth index field, with
                # per-tile palette permutation and DC offset (multiples of 4).
                p2 = rng.permutation(64)
                shift = int(rng.integers(0, 64))
                dc = 4 * int(rng.integers(0, 64))
                vals = pal[(p2[(field + shift) % 64])] + dc
                img[ty:ty + ts, tx:tx + ts, ch] = vals % 256
            else:
                dc = 16 * int(rng.integers(0, 16))
                img[ty:ty + ts, tx:tx + ts, ch] = (4 * field + dc) % 256
    # Smooth global curvature (keeps raw residual alphabet small).
    for ch in range(3):
        if ch == 1:
            img[:, :, ch] = (img[:, :, ch] + 3 * yy) % 256
        else:
            img[:, :, ch] = (img[:, :, ch] + (ch + 1) * (xx + 2 * yy) +
                             ((ch + 1) * 3 * yy * yy) // 64) % 256
    # Random per-row DC per channel (PNG Sub cancels it).
    for ch in range(3):
        img[:, :, ch] = (img[:, :, ch] +
                         rng.permutation(256)[:, None]) % 256
    arr = img.astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(), "tiles=%d" % len(tiles))


if __name__ == "__main__":
    main()
