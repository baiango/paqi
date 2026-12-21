#!/usr/bin/env python3
"""col_phase_switch_jump: each column is a vertical cyclic shift (mod 256) of
an independent 64-level random column cycle.  The horizontal phase-step rate
jumps among 12 values every 3..6 columns, with per-column DC in G and a
per-row-random + per-column/per-pixel 4-level fixed-lift poison in R/B.
PNG per-row Sub/Up filters cancel column DC and compress the 4-level R/B
residuals; the fixed G/R-G/B-G lift mixes the high-entropy G into both
chroma planes and the per-pixel 4-level R/B walk defeats vertical/horizontal
raw reconstruction (slots 26/27)."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7311
OUT = Path(__file__).resolve().parent / "col_phase_switch_jump.png"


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
    # Independent 64-level vertical cycle per column.
    base = 16 + 3 * rng.integers(0, 64, size=(H, W)).astype(np.int64)
    rates = np.array([37, 109, -53, 83, -119, 61, -97, 29, 11, -71, 101, -23],
                     dtype=np.int64)
    rate_col = np.empty(W, dtype=np.int64)
    x = 0
    while x < W:
        ln = int(rng.integers(3, 7))
        ln = min(ln, W - x)
        rate_col[x:x + ln] = rates[int(rng.integers(0, len(rates)))]
        x += ln
    phase = np.empty(W, dtype=np.int64)
    phase[0] = int(rng.integers(0, 256))
    for i in range(1, W):
        phase[i] = (phase[i - 1] + rate_col[i - 1]) % H
    g_dc = 3 * rng.integers(-2, 3, size=W, dtype=np.int64)
    G = (base[(yy + phase[None, :]) % H, xx] + g_dc[None, :]) % 256
    # R/B: random per-row DC + 4-level per-column DC + 4-level 2D random walk.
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
