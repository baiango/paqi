#!/usr/bin/env python3
"""two_period_random_schedule: two row base families with distinct periods
P=6 and P=10 and low-alphabet (0/1) horizontal steps, interleaved by a
deterministic seeded PRNG schedule (rejection-sampled only to keep every
base-row repeat distance <=36 rows inside the 32 KiB PNG window).  Every row
gets a fresh DC, a random-offset cluster on columns 128..135, and four
overwritten random head pixels on columns 0..3.  This keeps PNG Sub+LZ77
tiny, while Paqi's top-4 row lags face broad row-varying repeat distances and
head/cluster noise blocks prefix nomination, directory lookup and DC replay."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 8204
OUT = Path(__file__).resolve().parent / "two_period_random_schedule.png"
PERIODS = [6, 10]
MAX_REPEAT = 36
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


def build_schedule(rng: np.random.Generator):
    for trial in range(10000):
        sched = rng.integers(0, 2, N)
        ok = True
        maxgap = [0, 0]
        for f in range(2):
            p = PERIODS[f]
            pos = np.flatnonzero(sched == f)
            if len(pos) < p + 4:
                ok = False
                break
            gaps = pos[p:] - pos[:-p]
            mg = int(gaps.max()) if len(gaps) else 0
            maxgap[f] = mg
            if mg > MAX_REPEAT:
                ok = False
                break
        if ok:
            return sched, maxgap, trial
    raise RuntimeError("no schedule found")


def main() -> None:
    rng = np.random.default_rng(SEED)
    sched, maxgap, trial = build_schedule(rng)
    bases = []
    for p in PERIODS:
        steps = rng.integers(0, 2, (p, N - 1, 3), dtype=np.int64)
        vals = np.zeros((p, N, 3), dtype=np.int64)
        vals[:, 1:, :] = np.cumsum(steps, axis=1) % 256
        bases.append(vals)
    idx = [0, 0]
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y in range(N):
        f = int(sched[y])
        p = PERIODS[f]
        row = (bases[f][idx[f] % p].copy() +
               rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
        idx[f] += 1
        cl = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row[CL0:CL1] = (row[CL0:CL1] + cl) % 256
        row[:HEAD] = rng.integers(0, 256, (HEAD, 3), dtype=np.int64)
        img[y] = row.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "trial=%d maxgap=%s counts=%d/%d" %
          (trial, maxgap, int((sched == 0).sum()), int((sched == 1).sum())))


if __name__ == "__main__":
    main()
