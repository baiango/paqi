#!/usr/bin/env python3
"""three_period_random_schedule: three row base families with large distinct
periods P=97,101,103 and 16-symbol (0..15) horizontal steps, selected by a
seeded PRNG schedule over all rows.  Schedules are redrawn until every
family's row count fits inside its period, and every family/channel gets an
independent seeded phase offset; therefore every row is a distinct base row
(no same-row repeat within the directory/match horizon).  Each row gets a
fresh per-channel DC in 0..15.  PNG Sub then contains only bytes 0..15
(deflate Huffman-only codes them in ~4.06 bits/byte, ~51% of raw), while Paqi's fixed
G,R-G,B-G lift sees independent 16-symbol steps and cannot find row repeats."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 9301
OUT = Path(__file__).resolve().parent / "three_period_random_schedule.png"
PERIODS = [97, 101, 103]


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


def main() -> None:
    rng = np.random.default_rng(SEED)
    while True:
        sched = rng.integers(0, 3, N)
        counts = [int((sched == f).sum()) for f in range(3)]
        if all(counts[f] <= PERIODS[f] for f in range(3)):
            break
    phases = [int(rng.integers(0, p)) for p in PERIODS]
    bases = []
    for p in PERIODS:
        steps = rng.integers(0, 16, (p, N - 1, 3), dtype=np.int64)
        vals = np.zeros((p, N, 3), dtype=np.int64)
        vals[:, 1:, :] = np.cumsum(steps, axis=1) % 256
        bases.append(vals)
    idx = [0, 0, 0]
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y in range(N):
        f = int(sched[y])
        p = PERIODS[f]
        base = bases[f][(phases[f] + idx[f]) % p]
        idx[f] += 1
        dc = rng.integers(0, 16, (1, 3), dtype=np.int64)
        img[y] = ((base + dc) % 256).astype(np.uint8)
    assert all(idx[f] <= PERIODS[f] for f in range(3))
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "periods=%s counts=%s phases=%s" %
          (PERIODS, counts, phases))


if __name__ == "__main__":
    main()
