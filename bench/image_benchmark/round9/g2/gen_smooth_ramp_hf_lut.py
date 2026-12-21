#!/usr/bin/env python3
"""smooth_ramp_hf_lut: 256x256 RGB adversarial image.

R and B are distinct smooth curved 2D gradients, G is a smooth field carrying
a deterministic sparse structured high-frequency impulse lattice with a
4-symbol signed index-kick palette.  R and B are mapped through independent
small-step nonlinear 256-entry random-walk LUTs (odd step values), while G is
mapped through a full nonlinear permutation LUT so its local values are
high-entropy except for the paired ramp steps and sparse kicks.  Every channel
receives an independent per-row DC cycle.  PNG Sub compresses the tiny R/B
ramp residuals, the zero half-steps of G and the sparse G kicks once; the
fixed G / R-G / B-G lift mixes the G permutation LUT with the R/B step
alphabets in chroma and spreads every G kick into all lifted channels.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 9204
OUT = Path(__file__).resolve().parent / "smooth_ramp_hf_lut.png"
STEPS = {
    "G": [0, 3, 0, -5, 11],
    "R": [0, 13, -17, 0, 0],
    "B": [0, 23, -29, 0, 0],
}
ROW_STEPS = np.array([-48, -16, 16, 48], dtype=np.int64)
KICKS = [-64, -32, 32, 64]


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


def row_dc_cycle(rng):
    out = np.empty(N, dtype=np.int64)
    v = int(rng.integers(0, 256))
    for y in range(N):
        out[y] = v
        v = (v + int(ROW_STEPS[rng.integers(0, len(ROW_STEPS))])) & 255
    return out


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    # Two smooth curved gradients (R and B) plus a smooth field for G.
    k_r = (xx // 2 + yy // 3 + (xx * yy) // 2048) % 256
    k_b = ((2 * xx + yy) // 3 + (yy * yy) // 128) % 256
    k_g = k_r.copy()
    # Deterministic sparse structured impulse lattice (short paired kicks).
    cnt = 0
    for y in range(2, N, 5):
        for x in range((y * 7) % 11, N, 13):
            k_g[y, x] = (k_g[y, x] + KICKS[cnt % 4]) % 256
            cnt += 1
            if x + 1 < N:
                k_g[y, x + 1] = (k_g[y, x + 1] - KICKS[cnt % 4] // 2) % 256
    idx = {"R": k_r, "G": k_g, "B": k_b}
    img = np.empty((N, N, 3), dtype=np.uint8)
    for ch, name in enumerate("RGB"):
        if name == "G":
            lut = rng.permutation(256).astype(np.int64)
        else:
            lut = random_walk_lut(rng, STEPS[name])
        rd = row_dc_cycle(rng)
        vals = (lut[idx[name]] + rd[:, None]) % 256
        img[:, :, ch] = vals.astype(np.uint8)
    write_png_best(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
