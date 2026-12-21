#!/usr/bin/env python3
"""nested_blocks_2d: nested 8x8 blocks (a deterministic fraction split into
four 4x4 blocks) laid out in the symbol-rotation-aligned coordinate
t=(x+invA*row_phase[y]) mod 256.  All blocks share a smooth global gradient
field in (t, y), while every block adds its own DC/tint offset (multiples of
16) per channel; split 4x4 children get independent DC/tint as well.  The base
image is an order-256 row-cyclic grid through independent nonlinear channel
LUTs (G full random permutation; R/B small-step 0/+-8 walk LUTs) with
4-pixel-block column DC cycles, smooth vertical offsets and random per-row
DC.  PNG Sub retains the rotated-row residual structure while the fixed
G/R-G/B-G lift mixes LUT and per-block DC/tint alphabets."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 9404
OUT = Path(__file__).resolve().parent / "nested_blocks_2d.png"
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
        v_off = ((ch + 1) * 3 * yy + ((ch + 1) * yy * yy) // 32)
        # Shared smooth gradient field in aligned (t, y) coordinates.
        grad = ((ch + 1) * (3 * t + 5 * yy)) & 255
        img[:, :, ch] = (lut[sym] + col_dc[None, :] + v_off + grad) & 255

    # Nested 8x8 blocks, deterministic fraction split into 4x4 children.
    split_frac = 0.12
    nblocks = 0
    for by in range(0, N, 8):
        for tx in range(0, N, 8):
            if rng.random() < split_frac:
                subs = [(tx + dx, by + dy, 4)
                        for dy in (0, 4) for dx in (0, 4)]
            else:
                subs = [(tx, by, 8)]
            for (cx, cy, w) in subs:
                for ch in range(3):
                    dc = 16 * int(rng.integers(0, 16))
                    for ry in range(cy, cy + w):
                        xpix = ((cx + np.arange(w)) -
                                int(shift_y[ry])) & 255
                        img[ry, xpix, ch] = (img[ry, xpix, ch] + dc) & 255
                nblocks += 1
    for ch in range(3):
        img[:, :, ch] = (img[:, :, ch] +
                         rng.permutation(256).astype(np.int64)[:, None]) & 255
    arr = img.astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(), "blocks=%d" % nblocks)


if __name__ == "__main__":
    main()
