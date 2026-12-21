#!/usr/bin/env python3
"""impulse_diag_offsets: diagonal lattice (step 4, alternating signs, +/-1
cell jitter offsets, cyclic magnitudes) carrying G-only impulses over six
coprime column-bank vertical walks with per-column random DC, smooth row ramp
and small per-row DC.  PNG adaptive Sub/Up cancels column DC and LZ-copies
bank columns; the fixed G / R-G / B-G lift spreads every G impulse into all
three lifted channels while six column periods exceed three column-lag slots."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7404
OUT = Path(__file__).resolve().parent / "impulse_diag_offsets.png"
PERIODS = (7, 11, 13, 17, 19, 23)
MAGS = np.array([48, 64, 80, 96], dtype=np.int64)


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
    for c in range(3):
        rd = rng.integers(-4, 5, size=N, dtype=np.int64)
        img[:, :, c] = (img[:, :, c] + rd[:, None]) % 256
    # Diagonal lattice x=4(i+j), y=4(i-j), alternating signs, +/-1 jitter.
    step = 4
    pmax = 255 // step
    sites = 0
    for i in range(0, pmax + 1):
        for j in range(-pmax, pmax + 1):
            x0 = step * (i + j)
            y0 = step * (i - j)
            if not (0 <= x0 < N and 0 <= y0 < N):
                continue
            x = x0 + int(rng.integers(-1, 2))
            y = y0 + int(rng.integers(-1, 2))
            if 0 <= x < N and 0 <= y < N:
                sgn = 1 if ((i + j) & 1) == 0 else -1
                mag = int(MAGS[sites % len(MAGS)])
                img[y, x, 1] = (img[y, x, 1] + sgn * mag) % 256
                sites += 1
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "sites=%d" % sites)


if __name__ == "__main__":
    main()
