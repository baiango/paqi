#!/usr/bin/env python3
"""sparse_two_channels: R and B carry independent six-bank coprime column
phase walks plus independent deterministic sparse impulse lattices, over a
smooth gradient/ramp with per-column and per-row DC; G carries the same
six-bank offset field and a sparse G-only constraint lattice so the fixed
G / R-G / B-G lift spreads every G anomaly into all three channels.  PNG
adaptive Sub/Up cancels DC and LZ-copies repeated bank columns; six column
periods exceed the three column-lag slots and the impulses poison contexts."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7202
OUT = Path(__file__).resolve().parent / "sparse_two_channels.png"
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
            cands = [(0, row % 256)]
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
    for b, p in enumerate(PERIODS):
        x0, x1 = bounds[b], bounds[b + 1]
        inc = rng.integers(-64, 65, size=(p, N, 3), dtype=np.int64)
        walks = np.cumsum(inc, axis=1) % 256
        for x in range(x0, x1):
            img[:, x, :] = walks[x % p]
    for c in range(3):
        dc = rng.permutation(256).astype(np.int64)
        img[:, :, c] = (img[:, :, c] + dc[None, :]) % 256
    ramp = (np.arange(N) // 16) % 4
    img = (img + ramp[:, None, None]) % 256
    img = (img + (xx // 8)[:, :, None] + (yy // 8)[:, :, None] * 2) % 256
    for c in range(3):
        rd = rng.integers(-4, 5, size=N, dtype=np.int64)
        img[:, :, c] = (img[:, :, c] + rd[:, None]) % 256
    # G-only semi-regular constraint lattice (spacing 3..9 cells).
    gsites = 0
    y = int(rng.integers(3, 10))
    while y < N:
        x = int(rng.integers(3, 10))
        while x < N:
            dv = int(AMPS[gsites % len(AMPS)])
            img[y, x, 1] = (img[y, x, 1] + dv) % 256
            gsites += 1
            x += int(rng.integers(3, 10))
        y += int(rng.integers(3, 10))
    # Independent sparse impulse lattices on R and B channels.
    rbsites = 0
    for ci, c in enumerate((0, 2)):
        k = 0
        y = int(rng.integers(0, 64))
        while y < N:
            x = int(rng.integers(0, 64))
            while x < N:
                dv = int(AMPS[(k + ci * 3) % len(AMPS)])
                img[y, x, c] = (img[y, x, c] + dv) % 256
                rbsites += 1
                k += 1
                x += int(rng.integers(32, 64))
            y += int(rng.integers(32, 64))
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "gsites=%d rbsites=%d" % (gsites, rbsites))


if __name__ == "__main__":
    main()
