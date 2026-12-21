#!/usr/bin/env python3
"""seven_period_family: seven random-horizontal row base tables with vertical
periods 2..8, scheduled irregularly under an explicit repeat-distance bound so
PNG Sub+LZ77 finds every repeated residual row inside the 32 KiB window while
row occurrences jump around.  Per-row DC and a per-row x=5 outlier block
short-prefix lag revalidation.  Top-4 row lag candidates cannot cover all
seven families (frequencies are weighted by period, so the three shortest
periods are missed most of the time)."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 7201
OUT = Path(__file__).resolve().parent / "seven_period_family.png"
PERIODS = [2, 3, 4, 5, 6, 7, 8]
DMAX = {2: 21, 3: 14, 4: 10, 5: 8, 6: 7, 7: 6, 8: 5}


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


def build_schedule(rng: np.random.Generator):
    t0 = [int(x) for x in rng.permutation(len(PERIODS))]
    last = {p: t0[i] - DMAX[p] for i, p in enumerate(PERIODS)}
    sched = []
    pos = {p: [] for p in PERIODS}
    for y in range(N):
        ratios = np.array([(y - last[p]) / DMAX[p] for p in PERIODS])
        req = [p for p in PERIODS if y - last[p] >= DMAX[p]]
        if req:
            f = req[0]
        else:
            jitter = rng.uniform(0.0, 0.5, len(PERIODS))
            f = PERIODS[int(np.argmax(ratios + jitter))]
        sched.append(f)
        pos[f].append(y)
        last[f] = y
    maxrep = 0
    for p in PERIODS:
        rows = pos[p]
        for k in range(p, len(rows)):
            maxrep = max(maxrep, rows[k] - rows[k - p])
    assert maxrep <= 42, maxrep
    return sched, maxrep


def main() -> None:
    sched_rng = np.random.default_rng(SEED)
    sched, maxrep = build_schedule(sched_rng)
    rng = np.random.default_rng(SEED + 1)
    pats = {p: rng.integers(0, 256, (p, N, 3), dtype=np.int64)
            for p in PERIODS}
    idx = {p: 0 for p in PERIODS}
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y, p in enumerate(sched):
        i = idx[p] % p
        idx[p] += 1
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row = (pats[p][i] + dc) % 256
        off = rng.integers(1, 256, 3, dtype=np.int64)
        row[5] = (row[5] + off) % 256
        img[y] = row.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "maxrepeat=%d" % maxrep)


if __name__ == "__main__":
    main()
