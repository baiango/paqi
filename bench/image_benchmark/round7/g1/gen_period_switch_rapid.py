#!/usr/bin/env python3
"""period_switch_rapid: 32 blocks of 8 rows; every block switches to one of
six row-period base families P in 2..7 with a fresh random horizontal base
table, per-row DC and an x=5 outlier (blocking prefix lag revalidation).
Rows repeat at short lags inside each 8-row block, so PNG Sub+LZ77 collapses
the repeats while Paqi's global top-4 row lags cannot cover the rapid
period/base schedule."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 7202
OUT = Path(__file__).resolve().parent / "period_switch_rapid.png"
PERIODS = [2, 3, 4, 5, 6, 7]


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
    seq = []
    for r in range(5):
        seq += [int(x) for x in rng.permutation(PERIODS)]
    seq += [int(x) for x in rng.choice(PERIODS, 2, replace=False)]
    rng.shuffle(seq)
    # avoid identical adjacent periods (still rapid switching)
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            j = (i + 1) % len(seq)
            seq[i], seq[j] = seq[j], seq[i]
    assert len(seq) == 32
    assert all(seq.count(p) >= 5 for p in PERIODS)
    img = np.empty((N, N, 3), dtype=np.uint8)
    for b, p in enumerate(seq):
        pats = rng.integers(0, 256, (p, N, 3), dtype=np.int64)
        for t in range(8):
            y = b * 8 + t
            row = (pats[t % p] +
                   rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
            off = rng.integers(1, 256, 3, dtype=np.int64)
            row[5] = (row[5] + off) % 256
            img[y] = row.astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "periods=%s" % seq)


if __name__ == "__main__":
    main()
