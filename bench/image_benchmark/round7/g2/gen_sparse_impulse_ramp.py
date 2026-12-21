#!/usr/bin/env python3
"""sparse_impulse_ramp: a linear ramp with per-row small offset and random
per-row DC, over 11 fast row-period segments (periods 2..12, fresh random
horizontal bases, x=5 outliers), carrying a sparse G-only impulse lattice
with cyclic amplitudes.  PNG Sub cancels row DC/offsets and LZ-copies rows in
each segment; the fixed G / R-G / B-G lift triples every G impulse and the
switch schedule defeats global row-lag prediction."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7303
OUT = Path(__file__).resolve().parent / "sparse_impulse_ramp.png"
SEG_LENS = [24, 20, 26, 22, 18, 28, 21, 25, 19, 27, 26]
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
    assert sum(SEG_LENS) == N
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    periods = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
    order = [int(p) for p in rng.permutation(periods)]
    img = np.empty((N, N, 3), dtype=np.int64)
    y0 = 0
    for oi, p in enumerate(order):
        plen = SEG_LENS[oi]
        pats = rng.integers(0, 256, (p, N, 3), dtype=np.int64)
        for t in range(plen):
            y = y0 + t
            idx = t % p
            dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
            ramp = (2 * xx[y] + 3 * yy[y])[:, None]
            row = (pats[idx] + dc + ramp) % 256
            off = rng.integers(1, 256, 3, dtype=np.int64)
            row[5] = (row[5] + off) % 256
            ro = rng.integers(-3, 4, 3, dtype=np.int64)
            row = (row + ro) % 256
            img[y] = row
        y0 += plen
    # G-only sparse impulse lattice with cyclic amplitudes.
    k = 0
    y = int(rng.integers(0, 14))
    while y < N:
        x = int(rng.integers(0, 14))
        while x < N:
            dv = int(AMPS[k % len(AMPS)])
            img[y, x, 1] = (img[y, x, 1] + dv) % 256
            k += 1
            x += int(rng.integers(6, 14))
        y += int(rng.integers(6, 14))
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "sites=%d periods=%s" % (k, order))


if __name__ == "__main__":
    main()
