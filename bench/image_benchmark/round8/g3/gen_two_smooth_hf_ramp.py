#!/usr/bin/env python3
"""two_smooth_hf_ramp: R and B are smooth curved 2D fields, G is a smooth
field carrying a dense structured sparse high-frequency impulse lattice with
per-row quadratic phase ramps and a small signed amplitude palette.  Every
channel receives an independent random per-row DC plus a deterministic row
ramp.  PNG Sub cancels row constants and Huffman/LZ-codes the sparse G
residuals once; the fixed G/R-G/B-G lift spreads every G impulse into all
three lifted channels and defeats raw reconstruction."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 8303
OUT = Path(__file__).resolve().parent / "two_smooth_hf_ramp.png"
KICKS = np.array([-128, -96, -64, -32, 32, 64, 96, 128], dtype=np.int64)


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


def bilinear_smooth(rng, H, W):
    coarse = (rng.integers(32, 104, size=(16, 16)) * 2).astype(np.float64)
    cy = np.linspace(0, 15, H)
    cx = np.linspace(0, 15, W)
    y0 = np.floor(cy).astype(int)
    y1 = np.minimum(y0 + 1, 15)
    fy = (cy - y0)[:, None]
    x0 = np.floor(cx).astype(int)
    x1 = np.minimum(x0 + 1, 15)
    fx = (cx - x0)[None, :]
    return ((1 - fy) * (1 - fx) * coarse[y0][:, x0] +
            (1 - fy) * fx * coarse[y0][:, x1] +
            fy * (1 - fx) * coarse[y1][:, x0] +
            fy * fx * coarse[y1][:, x1])


def main():
    rng = np.random.default_rng(SEED)
    H = W = N
    yy, xx = np.mgrid[0:H, 0:W].astype(np.int64)
    # Two smooth curved channels with constant nonzero horizontal curvature
    # (defeats raw slope reconstruction) and row-independent Sub residuals;
    # per-row DC supplies smooth vertical bands.
    R = ((xx - 128) ** 2 // 2 + 5 * xx) % 256
    B = ((xx - 96) ** 2 // 2 + 11 * xx + 70) % 256
    G = (3 * xx + 5 * yy + 40) % 256
    # Structured sparse HF impulse field on G: uniform quasi-random porosity
    # with per-row phase ramps and a small signed amplitude palette.
    n_imp = 18500
    idx = rng.choice(H * W, size=n_imp, replace=False)
    iy, ix = np.unravel_index(idx, (H, W))
    ix = (ix + (37 * iy + 5 * iy * iy)) % W
    amps = KICKS[rng.integers(0, len(KICKS), size=n_imp)]
    G[iy, ix] = (G[iy, ix] + amps) % 256
    # Per-row deterministic ramp + independent random row DC per channel.
    ramp = (17 * np.arange(H)) % 256
    for ch in (R, G, B):
        ch += ramp[:, None]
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
