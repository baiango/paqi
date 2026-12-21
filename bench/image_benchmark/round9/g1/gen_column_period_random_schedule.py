#!/usr/bin/env python3
"""column_period_random_schedule: four column base families with vertical
periods Q=257,263,269,271 (all longer than the 256-row image, so no vertical
sequence can recur) and seeded 16-symbol (0..15) vertical steps.  Columns
choose their family through a seeded PRNG Markov schedule over all four
families; every column/channel gets an independent seeded phase into its
table and a fresh per-channel DC in 0..15 at row 0.  PNG Up then yields only
bytes 0..15 (4.06-bit Huffman-only, ~51% of raw), while Paqi sees unique
columns under fixed G,R-G,B-G lift with no vertical residue recurrence or
period lock-on."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 9303
OUT = Path(__file__).resolve().parent / "column_period_random_schedule.png"
QS = [257, 263, 269, 271]


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert (h, w, c) == (N, N, 3) and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = (row - prev) % 256
        assert int(f.min()) >= 0 and int(f.max()) <= 15
        raw.append(2)  # PNG Up
        raw += f.astype(np.uint8).tobytes()
        prev = row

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
    fams = [int(v) for v in rng.permutation(len(QS))]
    last = fams[-1]
    while len(fams) < N:
        choices = [k for k in range(len(QS)) if k != last]
        f = choices[int(rng.integers(0, len(choices)))]
        fams.append(f)
        last = f
    fams = fams[:N]
    vbase = [rng.integers(0, 16, (QS[f], N, 3), dtype=np.int64)
             for f in range(len(QS))]
    img = np.empty((N, N, 3), dtype=np.uint8)
    for x in range(N):
        f = fams[x]
        q = QS[f]
        dc = rng.integers(0, 16, 3, dtype=np.int64)
        for c in range(3):
            ph = int(rng.integers(0, q))
            col = np.empty(N, dtype=np.int64)
            col[0] = dc[c]
            for y in range(1, N):
                col[y] = (col[y - 1] + vbase[f][(ph + y - 1) % q, x, c]) % 256
            img[:, x, c] = col.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    counts = [fams.count(f) for f in range(len(QS))]
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "periods=%s counts=%s" % (QS, counts))


if __name__ == "__main__":
    main()
