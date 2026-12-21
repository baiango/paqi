#!/usr/bin/env python3
"""diag_ramp_col_outliers: diagonal periodic ramps with periods 67/71/73 over
irregular column blocks that cycle period family and diagonal direction, plus
clustered multi-column outliers (2..5 adjacent columns with a jump in diagonal
phase) and per-column DC.  R/B carry smooth/tiny residuals in PNG (per-row DC
+ 4-level multiples-of-64 column DC and 2D random walk) to poison the fixed
G/R-G/B-G lift and raw reconstruction slots; PNG Sub/Up cancels column DC and
codes the diagonal ramp residuals directly."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7333
PERIODS = (67, 71, 73)
OUT = Path(__file__).resolve().parent / "diag_ramp_col_outliers.png"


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
    yy, xx = np.mgrid[0:H, 0:W].astype(np.int64)
    # Randomized periodic diagonal ramps (64-level values, periods 67/71/73).
    profiles = [16 + 3 * rng.integers(0, 64, size=p).astype(np.int64)
                for p in PERIODS]
    fam_x = np.zeros(W, dtype=np.int64)
    dir_x = np.zeros(W, dtype=np.int64)
    x = 0
    bi = 0
    while x < W:
        ln = int(rng.integers(4, 11))
        ln = min(ln, W - x)
        fam_x[x:x + ln] = bi % len(PERIODS)
        dir_x[x:x + ln] = -1 if ((bi // len(PERIODS)) & 1) == 0 else 1
        x += ln
        bi += 1
    # Clustered column outliers: 9 groups of 2..5 adjacent columns with a
    # sudden diagonal phase jump and independently flipped direction.
    delta_x = np.zeros(W, dtype=np.int64)
    x = 0
    made = 0
    while made < 9 and x < W - 3:
        x += int(rng.integers(8, 22))
        if x >= W - 2:
            break
        ln = int(rng.integers(2, 6))
        ln = min(ln, W - x)
        delta_x[x:x + ln] = int(rng.integers(7, 61))
        dir_x[x:x + ln] *= -1
        x += ln
        made += 1
    G = np.empty((H, W), dtype=np.int64)
    for f, P in enumerate(PERIODS):
        q = np.where(fam_x == f)[0]
        if q.size:
            prof = profiles[f]
            for y in range(H):
                d = dir_x[q]
                arg = np.where(d < 0, (y - q + delta_x[q]) % P,
                               (y + q + delta_x[q]) % P)
                G[y, q] = prof[arg]
    g_col_dc = 3 * rng.integers(-2, 3, size=W, dtype=np.int64)
    G = (G + g_col_dc[None, :]) % 256
    # R/B: row DC (Sub-cancelled) + 4-level column DC + 4-level 2D walk.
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
