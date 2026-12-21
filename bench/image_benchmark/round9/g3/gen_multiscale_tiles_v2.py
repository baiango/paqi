#!/usr/bin/env python3
"""multiscale_tiles_v2: mixed 8x8/16x16/32x32 tiling arranged in the
symbol-rotation-aligned coordinate t=(x+invA*row_phase[y]) mod 256.  Row bands
have mixed heights 8/16/32 and every band is split into a shuffled mix of
8/16/32-wide tiles; each tile gets an independent per-channel DC/tint offset,
a rotation/reflection choice and (on a deterministic subset) an independent
smooth vertical linear pattern.  Underneath, the row-cyclic order-256 grid is
mapped through independent nonlinear channel LUTs (G full random permutation;
R/B small-step 0/+-8 walk LUTs) with 4-pixel-block column DC cycles, smooth
vertical offsets and random per-row DC.  PNG Sub matches rotated rows while
the fixed G/R-G/B-G lift mixes the channel LUT alphabets and tile DCs."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 9101
OUT = Path(__file__).resolve().parent / "multiscale_tiles_v2.png"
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
        img[:, :, ch] = (lut[sym] + col_dc[None, :] + v_off) & 255

    # Mixed 8/16/32 tiles in the aligned (t, y) coordinate.
    band_heights = [32, 32, 16, 32, 8, 32, 32, 16, 32, 8, 16]
    base_widths = [32] * 6 + [16] * 2 + [8] * 4  # sum = 256
    y = 0
    tile_idx = 0
    for h in band_heights:
        widths = [base_widths[i] for i in rng.permutation(len(base_widths))]
        tx = 0
        for w in widths:
            for ch in range(3):
                dc = 16 * int(rng.integers(0, 16))
                mode = tile_idx % 3
                if mode == 0:
                    # independent smooth vertical pattern, rotated/flipped.
                    a = int(rng.choice(np.array([-2, -1, 1, 2])))
                    line = dc + a * np.arange(h, dtype=np.int64)
                    if int(rng.integers(0, 2)):
                        line = line[::-1]
                else:
                    line = np.full(h, dc, dtype=np.int64)
                    if int(rng.integers(0, 2)):
                        line = line[::-1]
                # reflect horizontally by mirroring the t placement
                mirror = (tile_idx + ch) % 2 == 1
                for i, ry in enumerate(range(y, y + h)):
                    t_idx = tx + np.arange(w)
                    if mirror:
                        t_idx = tx + (w - 1 - np.arange(w))
                    xpix = (t_idx - int(shift_y[ry])) & 255
                    img[ry, xpix, ch] = (img[ry, xpix, ch] + int(line[i])) & 255
            tx += w
            tile_idx += 1
        y += h
    for ch in range(3):
        img[:, :, ch] = (img[:, :, ch] +
                         rng.permutation(256).astype(np.int64)[:, None]) & 255
    arr = img.astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(), "tiles=%d" % tile_idx)


if __name__ == "__main__":
    main()
