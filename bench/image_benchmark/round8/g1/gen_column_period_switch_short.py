#!/usr/bin/env python3
"""column_period_switch_short: six column base families with vertical
periods Q=97,101,103,107,109,113 (all beyond the 64-lag column tracker and
the match model's q<=96 same-column recurrence) and vertical-difference bases
over the binary alphabet {0,1}.  Columns switch families every 4..8 columns
in a seeded order (no immediate repeat, all six families used), every column
has a fresh seeded phase and independent per-column DC on all channels.  PNG
Up turns rows >=1 into a 1-bit-per-byte binary stream (deflate Huffman),
while Paqi cannot lock a per-column period and must pay the lifted-stream
entropy."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 8203
OUT = Path(__file__).resolve().parent / "column_period_switch_short.png"
QS = [97, 101, 103, 107, 109, 113]


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert (h, w, c) == (N, N, 3) and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = (row - prev) % 256
        raw.append(2)  # PNG Up
        raw += f.astype(np.uint8).tobytes()
        prev = row

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def build_runs(rng: np.random.Generator):
    lens = []
    rem = N
    while rem > 0:
        hi = min(8, rem)
        ln = int(rng.integers(4, hi + 1)) if hi >= 4 else rem
        if rem - ln != 0 and rem - ln < 4:
            ln = rem
        if ln > 8:
            ln = 8
        lens.append(ln)
        rem -= ln
    assert sum(lens) == N and all(4 <= v <= 8 for v in lens), lens
    fams = [int(v) for v in rng.permutation(len(QS))]
    last = fams[-1]
    while len(fams) < len(lens):
        choices = [k for k in range(len(QS)) if k != last]
        f = choices[int(rng.integers(0, len(choices)))]
        fams.append(f)
        last = f
    return lens, fams[:len(lens)]


def main() -> None:
    rng = np.random.default_rng(SEED)
    lens, fams = build_runs(rng)
    vbase = {f: rng.integers(0, 2, (QS[f], N, 3), dtype=np.int64)
             for f in range(len(QS))}
    ys = np.arange(N, dtype=np.int64)
    img = np.empty((N, N, 3), dtype=np.uint8)
    runs = []
    x = 0
    for ln, f in zip(lens, fams):
        q = QS[f]
        runs.append((x, ln, q))
        for xx in range(x, x + ln):
            ph = int(rng.integers(0, q))
            vseq = vbase[f][(ys + ph) % q, xx, :]
            col = np.cumsum(vseq, axis=0) % 256
            dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
            img[:, xx, :] = ((col + dc) % 256).astype(np.uint8)
        x += ln
    assert x == N
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "runs=%d lens=%s fams=%s" %
          (len(runs), lens, fams))


if __name__ == "__main__":
    main()
