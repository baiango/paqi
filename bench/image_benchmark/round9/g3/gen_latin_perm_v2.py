#!/usr/bin/env python3
"""latin_perm_v2: order-256 additive Latin-square symbol grid with random row
permutation and affine odd-multiplier column permutation.  Each colour channel
maps the Latin symbol through its own nonlinear 256-entry LUT (G full random
permutation; R/B random-walk LUTs with 0/+-8 steps), then adds a 4-pixel-block
per-column DC random walk, a smooth vertical offset, and an independent random
per-row DC.  Because the affine column permutation is a single 256-cycle, every
row is a cyclic rotation of the same channel LUT sequence, so PNG Sub reuses
the residual alphabet across rows; the fixed G/R-G/B-G lift mixes three LUT
step alphabets and the per-row DC breaks causal row/column prediction."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 9202
OUT = Path(__file__).resolve().parent / "latin_perm_v2.png"
BLOCK = 4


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


def random_walk_lut(rng, steps, start):
    lut = np.empty(256, dtype=np.int64)
    v = int(start)
    for k in range(256):
        lut[k] = v & 255
        v = (v + int(steps[rng.integers(0, len(steps))])) & 255
    return lut


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    # Row permutation (random) and affine column permutation (single cycle).
    rp = rng.permutation(256).astype(np.int64)
    col_mul = int(rng.choice(np.array([3, 5, 7, 9, 11, 13, 17, 19, 37, 73])))
    cp = (col_mul * np.arange(N)) & 255
    sym = (rp[:, None] + cp[None, :]) & 255
    img = np.empty((N, N, 3), dtype=np.int64)
    nb = N // BLOCK
    steps_choices = np.array([0, 0, 0, 8, -8], dtype=np.int64)
    block_steps = np.array([8, -8], dtype=np.int64)
    for ch in range(3):
        if ch == 1:
            lut = rng.permutation(256).astype(np.int64)
        else:
            lut = random_walk_lut(rng, steps_choices, int(rng.integers(0, 256)))
        bdc = np.empty(nb, dtype=np.int64)
        v = int(rng.integers(0, 32)) * 8
        for b in range(nb):
            bdc[b] = v
            v = (v + int(block_steps[rng.integers(0, len(block_steps))])) & 255
        col_dc = np.repeat(bdc, BLOCK)
        if ch == 1:
            col_dc = 4 * (col_dc // 4)
        v_off = ((ch + 1) * 3 * yy +
                 ((ch + 1) * yy * yy) // 32).astype(np.int64)
        img[:, :, ch] = (lut[sym] + col_dc[None, :] + v_off) & 255
    for ch in range(3):
        img[:, :, ch] = (img[:, :, ch] +
                         rng.permutation(256).astype(np.int64)[:, None]) & 255
    arr = img.astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(), "col_mul=%d" % col_mul)


if __name__ == "__main__":
    main()
