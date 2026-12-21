#!/usr/bin/env python3
"""period_change_per_channel: each RGB channel runs its own independent
seeded PRNG schedule over three distinct large-period families (R:
97,101,103; G: 107,109,113; B: 127,131,137) with 16-symbol (0..15)
horizontal steps and independent per-channel/family phases.  Schedules are
drawn until each family's use count fits in its period, so every channel row
is unique; rows combine three unrelated channel sequences and never repeat.
Every row gets a fresh per-channel DC in 0..15.  PNG Sub contains only bytes
0..15 (4.06-bit Huffman-only, ~51% of raw), while Paqi's independent raw-lane
directories and fixed G,R-G,B-G lift face unrelated non-repeating schedules."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 9304
OUT = Path(__file__).resolve().parent / "period_change_per_channel.png"
PERIOD_SETS = [[97, 101, 103], [107, 109, 113], [127, 131, 137]]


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
        scheds = [rng.integers(0, 3, N) for _ in range(3)]
        counts = [[int((scheds[c] == f).sum()) for f in range(3)]
                  for c in range(3)]
        if all(counts[c][f] <= PERIOD_SETS[c][f]
               for c in range(3) for f in range(3)):
            break
    bases = []
    phases = []
    for c in range(3):
        ch_bases = []
        ch_phases = []
        for f, p in enumerate(PERIOD_SETS[c]):
            steps = rng.integers(0, 16, (p, N - 1), dtype=np.int64)
            vals = np.zeros((p, N), dtype=np.int64)
            vals[:, 1:] = np.cumsum(steps, axis=1) % 256
            ch_bases.append(vals)
            ch_phases.append(int(rng.integers(0, p)))
        bases.append(ch_bases)
        phases.append(ch_phases)
    idx = [[0, 0, 0] for _ in range(3)]
    img = np.empty((N, N, 3), dtype=np.uint8)
    for y in range(N):
        row = np.empty((N, 3), dtype=np.int64)
        for c in range(3):
            f = int(scheds[c][y])
            p = PERIOD_SETS[c][f]
            row[:, c] = bases[c][f][(phases[c][f] + idx[c][f]) % p]
            idx[c][f] += 1
        dc = rng.integers(0, 16, (1, 3), dtype=np.int64)
        img[y] = ((row + dc) % 256).astype(np.uint8)
    assert all(idx[c][f] <= PERIOD_SETS[c][f]
               for c in range(3) for f in range(3))
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "period_sets=%s counts=%s" % (PERIOD_SETS, counts))


if __name__ == "__main__":
    main()
