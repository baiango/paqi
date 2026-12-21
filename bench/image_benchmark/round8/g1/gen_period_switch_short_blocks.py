#!/usr/bin/env python3
"""period_switch_short_blocks: nine reusable row base tables with distinct
periods P=2..10 and low-alphabet (0/1) horizontal steps.  The image is split
into deterministic seeded blocks of 4..8 rows; each block chooses a new table
(no immediate repeat), and every channel gets an independent seeded phase
offset into that table.  Every row has a random DC, a random-offset cluster on
columns 128..135, and four overwritten random head pixels on columns 0..3.
The rapid table/period/phase changes keep repeat distances off the top-4
global row lags, while head noise prevents prefix nomination and directory
lookup.  PNG Sub compresses the low-alphabet residuals and repeated in-block
tails easily."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 8202
OUT = Path(__file__).resolve().parent / "period_switch_short_blocks.png"
PERIODS = list(range(2, 11))  # nine reusable base tables
HEAD = 4
CL0, CL1 = 128, 136


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert (h, w, c) == (N, N, 3) and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)  # PNG Sub
        raw += f.astype(np.uint8).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def build_blocks(rng: np.random.Generator):
    lens = []
    rem = N
    while rem > 0:
        choices = [v for v in range(4, 9) if rem - v == 0 or rem - v >= 4]
        ln = int(choices[int(rng.integers(0, len(choices)))])
        lens.append(ln)
        rem -= ln
    assert sum(lens) == N and all(4 <= v <= 8 for v in lens), lens
    # choose tables: start with a permutation of all nine, then avoid repeats
    tabs = [int(v) for v in rng.permutation(len(PERIODS))]
    last = tabs[-1]
    while len(tabs) < len(lens):
        choices = [k for k in range(len(PERIODS)) if k != last]
        f = choices[int(rng.integers(0, len(choices)))]
        tabs.append(f)
        last = f
    return lens, tabs[:len(lens)]


def main() -> None:
    rng = np.random.default_rng(SEED)
    lens, tabs = build_blocks(rng)
    bases = []
    for p in PERIODS:
        steps = rng.integers(0, 2, (p, N - 1, 3), dtype=np.int64)
        vals = np.zeros((p, N, 3), dtype=np.int64)
        vals[:, 1:, :] = np.cumsum(steps, axis=1) % 256
        bases.append(vals)
    img = np.empty((N, N, 3), dtype=np.uint8)
    blocks = []
    y = 0
    for ln, f in zip(lens, tabs):
        p = PERIODS[f]
        phases = rng.integers(0, p, 3, dtype=np.int64)
        blocks.append((y, ln, f, [int(v) for v in phases]))
        for t in range(ln):
            row = np.empty((N, 3), dtype=np.int64)
            for c in range(3):
                row[:, c] = bases[f][(int(phases[c]) + t) % p, :, c]
            row = (row + rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
            cl = rng.integers(0, 256, (1, 3), dtype=np.int64)
            row[CL0:CL1] = (row[CL0:CL1] + cl) % 256
            row[:HEAD] = rng.integers(0, 256, (HEAD, 3), dtype=np.int64)
            img[y + t] = row.astype(np.uint8)
        y += ln
    assert y == N
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "blocks=%d lens=%s tables=%s" %
          (len(blocks), lens, [b[2] for b in blocks]))


if __name__ == "__main__":
    main()
