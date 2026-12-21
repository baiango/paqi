#!/usr/bin/env python3
"""lut_cycle_mixed: 256x256 RGB adversarial image.

The palette index is (x + phase_y) mod 256, with the per-row phase derived
from coprime modulo periods of y ((y % 251), (y % 17), ((y*y) % 29)) and
rank-normalised to a full 256-row rotation permutation.  Independent
nonlinear 256-entry LUTs map the index: G gets a full permutation LUT while
R and B get small-step random-walk LUTs ({0,0,0,+8,-8}).  Each channel also
receives a per-row DC random-walk/permutation offset and a 4-pixel-block
per-column DC cycle with steps +/-8 (G rounded to multiples of 4).  PNG Sub
cancels row DC and compresses the small raw step alphabets / 4-column chunks;
the fixed G / R-G / B-G lift mixes independent LUT step alphabets and both DC
cycles in the lifted chroma planes, breaking normalized match seeds.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 9222
OUT = Path(__file__).resolve().parent / "lut_cycle_mixed.png"
STEPS_SMALL = np.array([0, 0, 0, 8, -8], dtype=np.int64)
COL_STEPS = np.array([8, -8], dtype=np.int64)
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


def random_walk_lut(rng, steps):
    lut = np.empty(256, dtype=np.int64)
    v = int(rng.integers(0, 256))
    for k in range(256):
        lut[k] = v & 255
        v = (v + int(steps[rng.integers(0, len(steps))])) & 255
    return lut


def col_dc_cycle(rng):
    nb = N // BLOCK
    bdc = np.empty(nb, dtype=np.int64)
    v = int(rng.integers(0, 32)) * 8
    for b in range(nb):
        bdc[b] = v
        v = (v + int(COL_STEPS[rng.integers(0, len(COL_STEPS))])) & 255
    return np.repeat(bdc, BLOCK)


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    ys = np.arange(N, dtype=np.int64)
    raw_phase = (37 * (ys % 251) + 11 * (ys % 17) +
                 5 * ((ys * ys) % 29)) % 256
    phase_y = np.argsort(np.argsort(raw_phase)).astype(np.int64)
    assert len(np.unique(phase_y)) == 256
    idx = (xx + phase_y[yy]) % 256
    luts = {
        "G": rng.permutation(256).astype(np.int64),
        "R": random_walk_lut(rng, STEPS_SMALL),
        "B": random_walk_lut(rng, STEPS_SMALL),
    }
    img = np.empty((N, N, 3), dtype=np.uint8)
    for ch, name in enumerate("RGB"):
        col_dc = col_dc_cycle(rng)
        if name == "G":
            col_dc = 4 * (col_dc // 4)
        v_off = (((ch + 1) * 3 * yy +
                  ((ch + 1) * yy * yy) // 32) % 256)
        vals = (luts[name][idx] + col_dc[None, :] + v_off) % 256
        row_dc = rng.permutation(256).astype(np.int64)
        img[:, :, ch] = ((vals + row_dc[:, None]) % 256).astype(np.uint8)
    write_png_best(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
