#!/usr/bin/env python3
"""mixed_axis_blocks: 8 blocks of 32 rows alternate horizontal-shear and
vertical-shear rate regimes over a 64-level 64-cycle profile, with each
block/rate and 16-column sub-segment phase jumping at boundaries.  R/B carry
independent random per-row DC plus 4-level multiples-of-64 per-column DC and
2D walk.  PNG Sub cancels row DC, codes the 64-cycle 16-byte sub-segment
residuals and 4-level R/B residuals, while causal row/column/2D references
and 64-span tile rotation see discontinuities every 32 rows and 16 columns."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7355
OUT = Path(__file__).resolve().parent / "mixed_axis_blocks.png"
BLOCK = 32
SEG = 16
SHIFTS = (19, 23, 25, 27, 29, 31, 33, 37, 41, 43, 45)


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


def inv_mod64(a):
    for b in range(1, 64, 2):
        if (a * b) % 64 == 1:
            return b
    raise ValueError(a)


def main():
    rng = np.random.default_rng(SEED)
    H = W = N
    # 64 distinct 64-level profile values.
    prof = 16 + 3 * rng.permutation(64).astype(np.int64)
    G = np.empty((H, W), dtype=np.int64)
    nblocks = H // BLOCK
    for k in range(nblocks):
        y0 = k * BLOCK
        yl = np.arange(BLOCK, dtype=np.int64)[:, None]
        s = int(SHIFTS[int(rng.integers(0, len(SHIFTS)))])
        if k % 2 == 0:
            # Horizontal shear: row advances profile index by s per row.
            b = 1
            row_step = s
        else:
            # Vertical shear: x advances profile index by b, row advances 1;
            # row-to-row horizontal shift is s = inv(b) mod 64.
            b = inv_mod64(s)
            row_step = 1
        segs = np.arange(W, dtype=np.int64) // SEG
        for j in range(W // SEG):
            phi = int(rng.integers(0, 64))
            q = np.where(segs == j)[0]
            if k % 2 == 0:
                idx = (q[None, :] + s * yl + phi) % 64
            else:
                idx = (b * q[None, :] + yl + phi) % 64
            G[y0:y0 + BLOCK, q] = prof[idx]
    row_dc_g = rng.integers(0, 256, size=H, dtype=np.int64)
    G = (G + row_dc_g[:, None]) % 256
    # R/B: per-row DC + 4-level per-column DC + 4-level 2D random walk.
    row_dc_r = rng.integers(0, 256, size=H, dtype=np.int64)
    row_dc_b = rng.integers(0, 256, size=H, dtype=np.int64)
    col_dc_r = 64 * rng.integers(0, 4, size=W, dtype=np.int64)
    col_dc_b = 64 * rng.integers(0, 4, size=W, dtype=np.int64)
    inc_r = 64 * rng.integers(0, 4, size=(H, W), dtype=np.int64)
    inc_b = 64 * rng.integers(0, 4, size=(H, W), dtype=np.int64)
    walk_r = np.cumsum(np.cumsum(inc_r, axis=0), axis=1) % 256
    walk_b = np.cumsum(np.cumsum(inc_b, axis=0), axis=1) % 256
    R = (row_dc_r[:, None] + col_dc_r[None, :] + walk_r) % 256
    B = (row_dc_b[:, None] + col_dc_b[None, :] + walk_b) % 256
    arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
