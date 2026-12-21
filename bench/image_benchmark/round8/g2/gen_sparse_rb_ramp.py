#!/usr/bin/env python3
"""sparse_rb_ramp: independent phase-locked impulse grids on R (even columns)
and B (odd columns), each column choosing its own grid phase modulo the run
period and signed amplitude from a small repeating palette, over a smooth
modular ramp field (G carries no impulses).  The ramp uses 7 competing
periodic low-alphabet vertical-slope bases (Q=36..42) across rapid column
runs (14x16 + 14 + 10 + 8), random per-column phase/DC and a small linear
per-row DC ramp per channel.  Because each R/B impulse ladder repeats with
the column's own period q, PNG Up cancels column DC and LZ-copies complete
column-run slices every q rows with no per-impulse match splits; the fixed
G / R-G / B-G lift turns every R/B impulse into a lifted-channel anomaly and
mixes the column ramps."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 8202
OUT = Path(__file__).resolve().parent / "sparse_rb_ramp.png"
QS = (36, 37, 38, 39, 40, 41, 42)
RUN_LENS = [16] * 14 + [14, 10, 8]
assert sum(RUN_LENS) == N
SLOPES = (-1, -1, -1)
AMP_R = np.array([64, -64, 112, -112], dtype=np.int64)
AMP_B = np.array([-64, 64, -112, 112], dtype=np.int64)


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


def main():
    rng = np.random.default_rng(SEED)
    # Rapid column runs switching among the seven period bases.
    runs = []
    x = 0
    last = -1
    first = [int(v) for v in rng.permutation(len(QS))]
    for i, ln in enumerate(RUN_LENS):
        if i < len(QS):
            f = first[i]
        else:
            choices = [k for k in range(len(QS)) if k != last]
            f = int(choices[int(rng.integers(0, len(choices)))])
        runs.append((x, ln, f))
        x += ln
        last = f
    assert len({f for _, _, f in runs}) == len(QS)
    vbase = [rng.integers(0, 4, size=(QS[f], N, 3), dtype=np.int64)
             for f in range(len(QS))]
    ys = np.arange(N, dtype=np.int64)
    img = np.empty((N, N, 3), dtype=np.int64)
    qcol = np.zeros(N, dtype=np.int64)
    for x0, ln, f in runs:
        q = QS[f]
        for xx in range(x0, x0 + ln):
            qcol[xx] = q
            ph = int(rng.integers(0, q))
            vseq = vbase[f][(ys + ph) % q, xx, :]
            col = np.cumsum(vseq, axis=0) % 256
            dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
            img[:, xx, :] = (col + dc) % 256
    row_dc = (ys[:, None] * np.array(SLOPES, dtype=np.int64)[None, :]) % 256
    img = (img + row_dc[:, None, :]) % 256
    # Independent R/B impulse grids: R on even columns, B on odd columns.
    r_sites = 0
    b_sites = 0
    for xx in range(N):
        q = int(qcol[xx])
        if (xx & 1) == 0:
            ph = int(rng.integers(0, q))
            amp = int(AMP_R[int(rng.integers(0, len(AMP_R)))])
            rows = ys[ys % q == ph]
            img[rows, xx, 0] = (img[rows, xx, 0] + amp) % 256
            r_sites += len(rows)
        else:
            ph = int(rng.integers(0, q))
            amp = int(AMP_B[int(rng.integers(0, len(AMP_B)))])
            rows = ys[ys % q == ph]
            img[rows, xx, 2] = (img[rows, xx, 2] + amp) % 256
            b_sites += len(rows)
    out_img = img.astype(np.uint8)
    write_png_best(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "runs=%d r=%d b=%d" % (len(runs), r_sites, b_sites))


if __name__ == "__main__":
    main()
