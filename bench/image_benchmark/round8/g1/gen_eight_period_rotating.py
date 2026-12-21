#!/usr/bin/env python3
"""eight_period_rotating: nine distinct row base families with vertical
periods P=2..10, each base row carrying low-alphabet (0/1) horizontal steps.
Family order is a deterministic irregular rotation: every 9-row block is a
fresh seeded permutation of all nine families (with no equal block-boundary
family).  Every row gets a fresh random DC, a random-offset mid-row cluster
on columns 128..135, and four overwritten random head pixels on columns 0..3.
The head noise destroys the horizontal-difference prefix fingerprints used by
early row nomination and the row directory; the mid cluster splits the
uniform reference delta.  PNG Sub+LZ77 copies the repeated tails of short
periods and entropy-codes the rest; Paqi must compete for >4 row lags and
rapidly varying repeat distances beyond its top-4 candidate set."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 8201
OUT = Path(__file__).resolve().parent / "eight_period_rotating.png"
PERIODS = list(range(2, 11))  # 9 families, distinct periods 2..10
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
    seq = []
    while len(seq) < N:
        perm = [int(v) for v in rng.permutation(len(PERIODS))]
        if seq and perm[0] == seq[-1]:
            perm[0], perm[1] = perm[1], perm[0]
        seq.extend(perm)
    return seq[:N]


def main() -> None:
    rng = np.random.default_rng(SEED)
    sched = build_schedule(rng)
    # base[f] has P[f] rows of 0/1 horizontal steps per channel, cumulated mod 256
    bases = []
    for p in PERIODS:
        steps = rng.integers(0, 2, (p, N - 1, 3), dtype=np.int64)
        vals = np.zeros((p, N, 3), dtype=np.int64)
        vals[:, 1:, :] = np.cumsum(steps, axis=1) % 256
        bases.append(vals)
    idx = [0] * len(PERIODS)
    max_rep = 0
    pos = {f: [] for f in range(len(PERIODS))}
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y, f in enumerate(sched):
        p = PERIODS[f]
        row = (bases[f][idx[f] % p].copy() +
               rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
        idx[f] += 1
        pos[f].append(y)
        cl = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row[CL0:CL1] = (row[CL0:CL1] + cl) % 256
        row[:HEAD] = rng.integers(0, 256, (HEAD, 3), dtype=np.int64)
        img[y] = row.astype(np.uint8)
    for f, yy in pos.items():
        p = PERIODS[f]
        for k in range(p, len(yy)):
            max_rep = max(max_rep, yy[k] - yy[k - p])
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "families=%d maxrepeat=%d" % (len(PERIODS), max_rep))


if __name__ == "__main__":
    main()
