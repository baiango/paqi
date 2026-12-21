#!/usr/bin/env python3
"""sparse_prime_gaps: G-only impulses at row-major positions spaced by scaled
consecutive prime gaps, over a smooth modular gradient built from periodic
low-alphabet vertical-slope tables across rapid column runs (7 competing
periods 33..42, random per-column phase and DC) plus a linear per-row DC ramp
per channel.  PNG Up cancels the column DC and LZ-copies each column-run
vertical-difference slice every q rows (q*769 <= 32 KiB); the fixed G / R-G /
B-G lift widens chroma diff alphabets and triples every G impulse."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 8101
OUT = Path(__file__).resolve().parent / "sparse_prime_gaps.png"
QS = (33, 36, 38, 39, 40, 41, 42)
SLOPES = (1, 2, 3)
MAGS = np.array([48, -80, 112, -48, 96, -112, 64, -64], dtype=np.int64)


def filtered_rows(arr, mode):
    h, w, c = arr.shape
    a = arr.astype(np.int64)
    raw = bytearray()
    up = np.zeros((w, c), dtype=np.int64)
    for y in range(h):
        row = a[y]
        if mode == "none":
            t = 0
            f = row % 256
        elif mode == "sub":
            t = 1
            f = row.copy()
            f[1:] = (row[1:] - row[:-1]) % 256
        elif mode == "up":
            t = 2
            f = (row - up) % 256
        elif mode == "avg":
            t = 3
            left = row.copy()
            left[1:] = row[:-1]
            left[0] = 0
            f = (row - (left + up) // 2) % 256
        elif mode == "paeth":
            t = 4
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
            f = (row - pr) % 256
        else:
            best = None
            t = 1
            f = None
            cands = [(0, row % 256)]
            q = row.copy()
            q[1:] = (row[1:] - row[:-1]) % 256
            cands.append((1, q))
            cands.append((2, (row - up) % 256))
            left = row.copy()
            left[1:] = row[:-1]
            left[0] = 0
            q = (row - (left + up) // 2) % 256
            cands.append((3, q))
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
    for mode in ("none", "sub", "up", "avg", "paeth", "adaptive"):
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


def build_column_base(rng, qs, slopes, min_run=11, max_run=16):
    runs = []
    x = 0
    last = -1
    perm = [int(v) for v in rng.permutation(len(qs))]
    while x < N:
        rem = N - x
        if rem <= max_run:
            ln = rem
        else:
            hi = min(max_run, rem - min_run)
            ln = int(rng.integers(min_run, hi + 1)) if hi >= min_run else rem
        if not runs:
            f = perm[0]
        elif len(runs) < len(qs):
            f = perm[len(runs)]
        else:
            choices = [k for k in range(len(qs)) if k != last]
            f = int(choices[int(rng.integers(0, len(choices)))])
        runs.append((x, ln, f))
        x += ln
        last = f
    vbase = [rng.integers(0, 4, size=(q, N, 3), dtype=np.int64) for q in qs]
    ys = np.arange(N, dtype=np.int64)
    img = np.empty((N, N, 3), dtype=np.int64)
    for x0, ln, f in runs:
        q = qs[f]
        for x in range(x0, x0 + ln):
            ph = int(rng.integers(0, q))
            vseq = vbase[f][(ys + ph) % q, x, :]
            col = np.cumsum(vseq, axis=0) % 256
            dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
            img[:, x, :] = (col + dc) % 256
    row_dc = (ys[:, None] * np.array(slopes, dtype=np.int64)[None, :]) % 256
    img = (img + row_dc[:, None, :]) % 256
    return img, runs


def primes_upto(n):
    sieve = np.ones(n + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(n ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p:n + 1:p] = False
    return np.nonzero(sieve)[0]


def main():
    rng = np.random.default_rng(SEED)
    img, runs = build_column_base(rng, QS, SLOPES)
    primes = primes_upto(60000)
    gaps = np.diff(primes)
    pos = 37
    sites = 0
    for k, g in enumerate(gaps):
        pos += 3 * int(g)
        if pos >= N * N:
            break
        y, x = divmod(pos, N)
        dv = int(MAGS[(sites * 5 + int(g)) % len(MAGS)])
        img[y, x, 1] = (img[y, x, 1] + dv) % 256
        sites += 1
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "runs=%d sites=%d" % (len(runs), sites))


if __name__ == "__main__":
    main()
