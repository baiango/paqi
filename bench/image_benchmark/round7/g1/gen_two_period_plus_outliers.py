#!/usr/bin/env python3
"""two_period_plus_outliers: two random-horizontal row period families P=5,7
interleaved pseudo-randomly so each family's actual repeat lag jumps around;
every row also has a clustered per-row outlier offset over columns 0..15,
which poisons the short-prefix lag revalidation checkpoints and shifts a
12-pixel block relative to the periodic reference.  PNG Sub cancels both the
per-row DC and the intra-cluster offset, paying only one boundary per row."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 7204
OUT = Path(__file__).resolve().parent / "two_period_plus_outliers.png"
PERIODS = [5, 7]
CLUSTER = 6


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)
        raw += f.astype(np.uint8).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def main() -> None:
    rng = np.random.default_rng(SEED)
    pats = {p: rng.integers(0, 256, (p, N, 3), dtype=np.int64)
            for p in PERIODS}
    sched = []
    pos = {p: [] for p in PERIODS}
    for y in range(N):
        p = PERIODS[int(rng.integers(0, 2))]
        sched.append(p)
        pos[p].append(y)
    for p in PERIODS:
        rows = pos[p]
        for k in range(p, len(rows)):
            assert rows[k] - rows[k - p] <= 42
    idx = {p: 0 for p in PERIODS}
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y, p in enumerate(sched):
        i = idx[p] % p
        idx[p] += 1
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row = (pats[p][i] + dc) % 256
        cl = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row[:CLUSTER] = (row[:CLUSTER] + cl) % 256
        img[y] = row.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
