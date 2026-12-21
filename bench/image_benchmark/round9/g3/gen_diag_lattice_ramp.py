#!/usr/bin/env python3
"""diag_lattice_ramp: order-256 diagonal Latin grid with random row
permutation and affine odd-multiplier column permutation, mapped through
independent nonlinear channel LUTs (G full random permutation; R/B
random-walk LUTs with 0/+-8 steps).  A diagonal periodic triangular lattice
(period 16, step 8) and smooth linear/quadratic ramps are added in the
symbol-rotation-aligned coordinate t=(x+invA*row_phase[y]) mod 256, together
with 4-pixel-block per-column DC cycles, smooth vertical offsets and random
per-row DC.  Every row is a cyclic rotation of the same aligned base
sequence, so PNG Sub compresses rows against each other while the fixed
G/R-G/B-G lift mixes the channel LUT/lattice alphabets and per-row DC."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 9505
OUT = Path(__file__).resolve().parent / "diag_lattice_ramp.png"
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
    rp = rng.permutation(256).astype(np.int64)
    col_mul = int(rng.choice(np.array([3, 5, 7, 11, 13, 19, 37])))
    cp = (col_mul * np.arange(N)) & 255
    sym = (rp[:, None] + cp[None, :]) & 255
    inv_a = pow(col_mul, -1, 256)
    shift_y = (inv_a * rp) & 255
    t = (xx + shift_y[:, None]) & 255
    # Diagonal periodic triangular lattice (period 16, step 8).
    u = t & 15
    tri = np.minimum(u, 16 - u)
    img = np.empty((N, N, 3), dtype=np.int64)
    nb = N // BLOCK
    steps_choices = np.array([0, 0, 0, 8, -8], dtype=np.int64)
    block_steps = np.array([8, -8], dtype=np.int64)
    amp = (2, 3, 2)  # multiples of 8 via *4? use 8-level steps below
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
        # Diagonal periodic lattice shifted/aligned with each row rotation.
        lattice = 8 * tri  # 0..64 in steps of 8
        if ch == 1:
            lattice = 4 * (lattice // 4)
        if ch == 2:
            u2 = (t + 8) & 15
            lattice = 8 * np.minimum(u2, 16 - u2)
        ramp = ((ch + 1) * 3 * yy + ((ch + 1) * yy * yy) // 32 +
                (3 * xx if ch != 1 else 5 * xx))
        img[:, :, ch] = (lut[sym] + col_dc[None, :] + lattice + ramp) & 255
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
