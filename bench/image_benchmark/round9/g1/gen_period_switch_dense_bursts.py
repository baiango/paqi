#!/usr/bin/env python3
"""period_switch_dense_bursts: dominant row family with period P=191 runs
only 4..7 rows before dense bursts of 2..4 rows from five other period
families (periods 61,67,71,73,79).  All six tables use seeded 16-symbol
(0..15) horizontal steps; continuous per-family row indices with seeded
phases visit each table at most once (uses < period), so no base row ever
repeats inside the image.  Every row gets a fresh per-channel DC in 0..15.
PNG Sub contains only bytes 0..15 (4.06-bit Huffman-only, ~51% of raw), while Paqi
must code unique rows under the fixed G,R-G,B-G lift with no repeat
directory or lag hit."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 9302
OUT = Path(__file__).resolve().parent / "period_switch_dense_bursts.png"
MAIN_P = 191
BURST_PERIODS = [61, 67, 71, 73, 79]


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert (h, w, c) == (N, N, 3) and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        assert int(f.min()) >= 0 and int(f.max()) <= 15
        raw.append(1)  # PNG Sub
        raw += f.astype(np.uint8).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    co = zlib.compressobj(9, zlib.DEFLATED, 15, 9, zlib.Z_HUFFMAN_ONLY)
    zdata = co.compress(bytes(raw)) + co.flush()
    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zdata) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def build_segments(rng: np.random.Generator):
    segs = []  # (kind, length, family)
    rem = N
    while rem > 0:
        if rem <= 2:
            segs.append(("main", rem, 0))
            rem = 0
            break
        ln_main = int(rng.integers(4, 8))
        if ln_main > rem:
            ln_main = rem
        segs.append(("main", ln_main, 0))
        rem -= ln_main
        if rem <= 0:
            break
        if rem < 2:
            kind, ln, fam = segs[-1]
            segs[-1] = (kind, ln + rem, fam)
            rem = 0
            break
        bl = int(rng.integers(2, 5))
        if bl > rem:
            bl = rem
        fam = int(rng.integers(0, len(BURST_PERIODS)))
        segs.append(("burst", bl, fam))
        rem -= bl
    assert sum(ln for _, ln, _ in segs) == N
    return segs


def main() -> None:
    rng = np.random.default_rng(SEED)
    segs = build_segments(rng)
    main_rows = sum(ln for kind, ln, _ in segs if kind == "main")
    burst_rows = [0] * len(BURST_PERIODS)
    for kind, ln, fam in segs:
        if kind == "burst":
            burst_rows[fam] += ln
    periods = [MAIN_P] + BURST_PERIODS
    uses = [main_rows] + burst_rows
    assert all(uses[f] <= periods[f] for f in range(len(periods)))
    phases = [int(rng.integers(0, p)) for p in periods]
    bases = []
    for p in periods:
        steps = rng.integers(0, 16, (p, N - 1, 3), dtype=np.int64)
        vals = np.zeros((p, N, 3), dtype=np.int64)
        vals[:, 1:, :] = np.cumsum(steps, axis=1) % 256
        bases.append(vals)
    idx = [0] * len(periods)
    img = np.empty((N, N, 3), dtype=np.uint8)
    y = 0
    for kind, ln, fam in segs:
        f = 0 if kind == "main" else 1 + fam
        p = periods[f]
        for _ in range(ln):
            base = bases[f][(phases[f] + idx[f]) % p]
            idx[f] += 1
            dc = rng.integers(0, 16, (1, 3), dtype=np.int64)
            img[y] = ((base + dc) % 256).astype(np.uint8)
            y += 1
    assert y == N
    assert all(idx[f] <= periods[f] for f in range(len(periods)))
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "segments=%d uses=%s periods=%s" %
          (len(segs), uses, periods))


if __name__ == "__main__":
    main()
