#!/usr/bin/env python3
"""sparse_blocks: deterministic 1-2 pixel G-only marks/blocks scattered on a
smooth gradient field with per-column random DC, smooth per-row ramp, small
per-row DC and six coprime column-bank vertical-walk offsets.  PNG adaptive
Sub/Up compresses the column phases and sparse marks; the fixed G / R-G / B-G
lift triples every mark pixel and the six column periods exceed three
column-lag slots."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 7505
OUT = Path(__file__).resolve().parent / "sparse_blocks.png"
PERIODS = (7, 11, 13, 17, 19, 23)
AMPS = np.array([80, -96, 112, -64, 72, -120], dtype=np.int64)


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
    # Scattered deterministic 1-2 pixel G-only tiny marks/blocks.
    sizes = (1, 2, 1, 2)
    k = 0
    pix = 0
    y = int(rng.integers(0, 10))
    while y < N:
        x = int(rng.integers(0, 10))
        while x < N:
            sz = sizes[k % len(sizes)]
            dv = int(AMPS[k % len(AMPS)])
            if sz == 1:
                img[y, x, 1] = (img[y, x, 1] + dv) % 256
                pix += 1
            else:
                if ((k // len(sizes)) & 1) == 0:
                    img[y, x, 1] = (img[y, x, 1] + dv) % 256
                    if x + 1 < N:
                        img[y, x + 1, 1] = (img[y, x + 1, 1] + dv) % 256
                        pix += 1
                else:
                    img[y, x, 1] = (img[y, x, 1] + dv) % 256
                    if y + 1 < N:
                        img[y + 1, x, 1] = (img[y + 1, x, 1] + dv) % 256
                        pix += 1
                pix += 1
            k += 1
            x += int(rng.integers(4, 10))
        y += int(rng.integers(4, 10))
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "marks=%d pix=%d" % (k, pix))


if __name__ == "__main__":
    main()
