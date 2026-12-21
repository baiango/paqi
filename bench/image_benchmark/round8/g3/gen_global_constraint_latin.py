#!/usr/bin/env python3
"""global_constraint_latin: a 16x16 Latin-square colour grid (16-pixel cells)
with independent row/column permutations and symbol permutations per channel.
Each raw channel uses a permutation of 16 palette levels spaced by 16 plus
small smooth horizontal/vertical background offsets, so PNG Sub residuals
have a tiny alphabet.  Per-row random DC and lift-palette differences make
the lifted G/R-G/B-G fields locally noisy while the global Latin constraint
is invisible to causal block predictors.  Odd horizontal slopes keep the
raw-low-bit evidence unarmed."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
P = 16
CELL = 16
SEED = 8202
OUT = Path(__file__).resolve().parent / "global_constraint_latin.png"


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
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    # Latin square of order 256 with random row/column permutations.
    P = 256
    rp = rng.permutation(P)
    cp = rng.permutation(P)
    sym = ((rp[:, None] + cp[None, :]) & 255)
    # 256-entry nonlinear palette mapping symbols to 64 levels (multiples of 4).
    pal = (4 * rng.integers(0, 64, size=256)).astype(np.int64)
    G = pal[sym]
    # Smooth curved R/B backgrounds with odd horizontal slopes (raw-low safe).
    Rf = 90 + 0.015 * (xx - 110) ** 2 + 0.9 * yy - 0.10 * xx + 0.012 * (yy - 128) ** 2
    Bf = 70 + 0.012 * (yy - 140) ** 2 + 1.1 * xx + 0.8 * yy - 0.008 * (xx - 128) ** 2
    R = np.rint(Rf).astype(np.int64)
    B = np.rint(Bf).astype(np.int64)
    # Deterministic per-row palette/DC shifts and independent random row DC.
    row_shift = (17 * np.arange(N) + (np.arange(N) // 4) * 23) % 256
    col_shift = (3 * xx + 5 * yy) % 256  # smooth background offsets
    for ch in (R, G, B):
        ch += row_shift[:, None]
    R = (R + col_shift + 2 * yy) % 256
    B = (B + (col_shift // 2) + 3 * yy) % 256
    for ch in (R, G, B):
        ch += rng.permutation(256).astype(np.int64)[:, None]
    arr = np.stack([R % 256, G % 256, B % 256], axis=-1).astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
