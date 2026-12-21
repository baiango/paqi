#!/usr/bin/env python3
"""column_period_rapid: columns switch every 8..16 columns among seven column
base tables whose vertical difference sequences have periods Q=36..42 (within
the 32 KiB PNG Up window but with many competing small-alphabet bases), with
random per-column phase and independent per-column DC on all channels.  The
vertical-difference bases use the small alphabet {0,1,2,3}; PNG Up makes the
residual stream low-alphabet and repeats each run slice every Q rows, while
the fixed G,R-G,B-G lift widens the chroma difference alphabets and the short
match domains are thrashed by the low-alphabet context collisions."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 7801
OUT = Path(__file__).resolve().parent / "column_period_rapid.png"
QS = [36, 37, 38, 39, 40, 41, 42]
RUN_LENS = [16] * 14 + [14, 10, 8]
assert sum(RUN_LENS) == N and all(8 <= v <= 16 for v in RUN_LENS)


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = (row - prev) % 256
        raw.append(2)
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


def main() -> None:
    rng = np.random.default_rng(SEED)
    runs = []
    x = 0
    last = -1
    first = [int(v) for v in rng.permutation(len(QS))]
    for i, ln in enumerate(RUN_LENS):
        if i < len(QS):
            f = first[i]
        else:
            choices = [k for k in range(len(QS)) if k != last]
            f = int(choices[int(rng.integers(0, len(choices)))])
        runs.append((x, ln, f))
        x += ln
        last = f
    assert len({f for _, _, f in runs}) == len(QS)
    # vertical-difference column bases (low alphabet {0,1,2,3})
    vbase = {f: rng.integers(0, 4, (QS[f], N, 3), dtype=np.int64)
             for f in range(len(QS))}
    ys = np.arange(N, dtype=np.int64)
    img = np.empty((N, N, 3), dtype=np.uint8)
    for x0, ln, f in runs:
        q = QS[f]
        for x in range(x0, x0 + ln):
            ph = int(rng.integers(0, q))
            vseq = vbase[f][(ys + ph) % q, x, :]
            col = np.cumsum(vseq, axis=0) % 256
            dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
            img[:, x, :] = ((col + dc) % 256).astype(np.uint8)
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "runs=%d" % len(runs))


if __name__ == "__main__":
    main()
