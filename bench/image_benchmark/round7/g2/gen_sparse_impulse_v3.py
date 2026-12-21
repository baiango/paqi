#!/usr/bin/env python3
"""sparse_impulse_v3: deterministic G-only sparse impulses on a semi-regular
lattice with varying 3..9 cell spacing over a smooth gradient with per-column
random DC, a smooth per-row ramp plus small per-row DC, and six coprime
vertical-walk column phase banks (smooth varying offsets).  PNG adaptive
Sub/Up cancels the column DC and LZ-compresses repeated bank columns; the
fixed G / R-G / B-G lift spreads every G impulse into all three channels, and
six column periods exceed the three column-lag slots."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7101
OUT = Path(__file__).resolve().parent / "sparse_impulse_v3.png"
PERIODS = (7, 11, 13, 17, 19, 23)
AMPS = np.array([72, -104, 56, -88, 112, -72, 96, -64], dtype=np.int64)


def filtered_rows(arr, mode):
    h, w, c = arr.shape
    a = arr.astype(np.int64)
    raw = bytearray()
    up = np.zeros((w, c), dtype=np.int64)
    for y in range(h):
        row = a[y]
        if mode == "sub":
            t = 1
            f = row.copy()
            f[1:] = (row[1:] - row[:-1]) % 256
        elif mode == "up":
            t = 2
            f = (row - up) % 256
        else:
            best = None
            t = 1
            f = None
            # None, Sub, Up, Avg, Paeth
            cands = []
            cands.append((0, row % 256))
            q = row.copy()
            q[1:] = (row[1:] - row[:-1]) % 256
            cands.append((1, q))
            cands.append((2, (row - up) % 256))
            q = row.copy()
            q[1:] = (row[1:] - (row[:-1] + up[1:]) // 2) % 256
            q[0] = (row[0] - up[0] // 2) % 256
            cands.append((3, q))
            left = row.copy()
            left[1:] = row[:-1]
            left[0] = 0
            ul = up.copy()
            ul[1:] = up[:-1]
            ul[0] = 0
            p = left + up - ul
            pa = np.abs(p - left)
            pb = np.abs(p - up)
            pc = np.abs(p - ul)
            pr = np.where((pa <= pb) & (pa <= pc), left,
                          np.where(pb <= pc, up, ul))
            cands.append((4, (row - pr) % 256))
            for ct, cf in cands:
                score = int(np.minimum(cf, 256 - cf).sum())
                if best is None or score < best:
                    best = score
                    t = ct
                    f = cf
        raw.append(t)
        raw += f.astype(np.uint8).tobytes()
        up = row
    return bytes(raw)


def write_png_best(arr, path):
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    best = None
    best_idat = None
    for mode in ("sub", "up", "adaptive"):
        raw = filtered_rows(arr, mode)
        comp = zlib.compress(raw, 9)
        if best is None or len(comp) < best:
            best = len(comp)
            best_idat = comp

    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", best_idat) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    img = np.zeros((N, N, 3), dtype=np.int64)
    nb = len(PERIODS)
    bounds = [round(i * N / nb) for i in range(nb + 1)]
    # Six coprime column-bank vertical walks.
    for b, p in enumerate(PERIODS):
        x0, x1 = bounds[b], bounds[b + 1]
        inc = rng.integers(-64, 65, size=(p, N, 3), dtype=np.int64)
        walks = np.cumsum(inc, axis=1) % 256
        for x in range(x0, x1):
            img[:, x, :] = walks[x % p]
    # Random per-column DC (cancelled by PNG Up).
    for c in range(3):
        dc = rng.permutation(256).astype(np.int64)
        img[:, :, c] = (img[:, :, c] + dc[None, :]) % 256
    # Smooth per-row ramp and 2D gradient.
    ramp = (np.arange(N) // 16) % 4
    img = (img + ramp[:, None, None]) % 256
    img = (img + (xx // 8)[:, :, None] + (yy // 8)[:, :, None] * 2) % 256
    # Small random per-row DC (cancelled by PNG Sub).
    for c in range(3):
        rd = rng.integers(-4, 5, size=N, dtype=np.int64)
        img[:, :, c] = (img[:, :, c] + rd[:, None]) % 256
    # G-only semi-regular impulse lattice, spacing 3..9 cells.
    k = 0
    y = int(rng.integers(3, 10))
    while y < N:
        x = int(rng.integers(3, 10))
        while x < N:
            dv = int(AMPS[k % len(AMPS)])
            img[y, x, 1] = (img[y, x, 1] + dv) % 256
            k += 1
            x += int(rng.integers(3, 10))
        y += int(rng.integers(3, 10))
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "sites=%d" % k)


if __name__ == "__main__":
    main()
