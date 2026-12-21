#!/usr/bin/env python3
"""tile_multi_shear: 16x16 tiles, each a different cyclic horizontal+vertical
shift of a common random 64-level 16x16 base, with per-tile channel DC,
independent per-row channel DC, and a 4-level multiples-of-64 2D walk in R/B.
The local cyclic tile search operates per 64-column span and misses the 4
independently shifted 16-column sub-tiles; PNG Sub cancels row DC and tile DC
interiors and Huffman/LZ-codes the small residual alphabets, while the fixed
G / R-G / B-G lift mixes the tile-shift noise into all planes and the R/B
walk defeats raw cross-channel prediction."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
T = 16
SEED = 7322
OUT = Path(__file__).resolve().parent / "tile_multi_shear.png"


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


def main():
    rng = np.random.default_rng(SEED)
    H = W = N
    ntx = N // T
    base = 16 + 3 * rng.integers(0, 64, size=(T, T)).astype(np.int64)
    G = np.empty((H, W), dtype=np.int64)
    tile_dc_g = np.empty((ntx, ntx), dtype=np.int64)
    for ty in range(ntx):
        for tx in range(ntx):
            dy = int(rng.integers(0, T))
            dx = int(rng.integers(0, T))
            td = int(rng.integers(0, 64)) * 3
            tile_dc_g[ty, tx] = td
            tile = np.roll(np.roll(base, dy, axis=0), dx, axis=1)
            G[ty * T:(ty + 1) * T, tx * T:(tx + 1) * T] = tile + td
    row_dc_g = rng.integers(0, 256, size=H, dtype=np.int64)
    G = (G + row_dc_g[:, None]) % 256
    # R/B: per-tile DC + per-row DC + 4-level multiples-of-64 2D walk.
    tile_dc_r = 64 * rng.integers(0, 4, size=(ntx, ntx), dtype=np.int64)
    tile_dc_b = 64 * rng.integers(0, 4, size=(ntx, ntx), dtype=np.int64)
    tr = np.repeat(np.repeat(tile_dc_r, T, axis=0), T, axis=1)
    tb = np.repeat(np.repeat(tile_dc_b, T, axis=0), T, axis=1)
    row_dc_r = rng.integers(0, 256, size=H, dtype=np.int64)
    row_dc_b = rng.integers(0, 256, size=H, dtype=np.int64)
    inc_r = 64 * rng.integers(0, 4, size=(H, W), dtype=np.int64)
    inc_b = 64 * rng.integers(0, 4, size=(H, W), dtype=np.int64)
    walk_r = np.cumsum(np.cumsum(inc_r, axis=0), axis=1) % 256
    walk_b = np.cumsum(np.cumsum(inc_b, axis=0), axis=1) % 256
    R = (row_dc_r[:, None] + tr + walk_r) % 256
    B = (row_dc_b[:, None] + tb + walk_b) % 256
    arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
