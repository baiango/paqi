#!/usr/bin/env python3
"""warped_checker_palette: a projectively warped fine checkerboard/grid
indexes a 256-entry nonlinear colour palette on channel G, so grid cells
converge and change spacing across the frame while G stays full-byte
high-entropy.  R and B are smooth curved quadratic colour fields with
per-column DC cycles and per-row random DC in all channels.  PNG Sub cancels
row DC and compresses the curved raw channels once; the fixed G/R-G/B-G lift
mixes the full-byte palette field into all three lifted planes and the
column DC cycles break causal references and raw reconstruction."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 8621
OUT = Path(__file__).resolve().parent / "warped_checker_palette.png"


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


def main():
    rng = np.random.default_rng(SEED)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64)
    X = (xx - 127.5) / 128.0
    Y = (yy - 127.5) / 128.0
    # Projective warped fine periodic grid (cells converge / stretch ~3x).
    w = 1.0 + 0.46 * X + 0.29 * Y
    u = (1.00 * X + 0.17 * Y + 0.31) / w * 178.0 + 0.37
    v = (-0.12 * X + 0.96 * Y + 0.47) / w * 178.0 + 0.61
    iu = np.floor(u).astype(np.int64)
    iv = np.floor(v).astype(np.int64)
    # Nonlinear palette indexed by the warped checkerboard cell hash.
    pal = rng.permutation(256).astype(np.int64)
    hidx = (iu * 197 + iv * 109 + (iu * iv) * 53 + (iu * iu) * 7 +
            (iv * iv) * 29 + (iu * iv * (iu + iv))) & 255
    G = pal[hidx]
    # Smooth column DC cycles on R/B: rows repeat the same small-step column
    # walk with per-row DC/ramp, so PNG Sub residuals have a tiny alphabet,
    # while raw horizontal slope extrapolation is defeated by the irregular
    # step sequence.  G adds a separate coarse column DC cycle.
    inc_r = rng.choice(np.array([-64, -32, 32, 64], dtype=np.int64), size=N)
    inc_b = rng.choice(np.array([-48, -16, 16, 48], dtype=np.int64), size=N)
    walk_r = np.cumsum(inc_r) % 256
    walk_b = np.cumsum(inc_b) % 256
    R = np.broadcast_to(walk_r[None, :], (N, N)).copy()
    B = np.broadcast_to(walk_b[None, :], (N, N)).copy()
    xb = np.arange(N, dtype=np.int64) // 4
    g_dc = 32 * ((xb * 13 + 1) % 8)
    G = (G + g_dc[None, :]) % 256
    # Deterministic per-row ramp plus independent random per-row DC.
    ramp = (19 * np.arange(N)) % 256
    R = (R + ramp[:, None]) % 256
    B = (B + ramp[:, None]) % 256
    G = (G + ramp[:, None]) % 256
    for ch in (R, G, B):
        ch += rng.permutation(256).astype(np.int64)[:, None]
    arr = np.stack([R % 256, G % 256, B % 256], axis=-1).astype(np.uint8)
    write_png_best(arr, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, arr)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
