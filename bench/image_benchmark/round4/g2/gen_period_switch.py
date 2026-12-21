#!/usr/bin/env python3
"""period_switch: rows repeat with period 5 in the first half, period 13 in
the second half, with independent per-row per-channel DC.  lcm(5,13)=65 is just
outside the model's 1..64 lag range, and cumulative lag scoring keeps the
first-half lag for the whole second half.  PNG Sub removes the DC and LZ77
matches the repeating residual rows inside each half.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 4202
OUT = Path(__file__).resolve().parent / "period_switch.png"


def write_png(arr: np.ndarray, path: Path, flt: str = "sub") -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int64)
    for y in range(h):
        row = arr[y].astype(np.int64)
        if flt == "sub":
            f = row.copy()
            f[1:] = (row[1:] - row[:-1]) % 256
            ft = 1
        elif flt == "up":
            f = (row - prev) % 256
            ft = 2
        else:
            f = row
            ft = 0
        raw.append(ft)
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
    q1, q2 = 5, 13
    pats = rng.integers(0, 256, (q1 + q2, 256, 3), dtype=np.int64)
    img = np.empty((256, 256, 3), dtype=np.uint8)
    for y in range(256):
        if y < 128:
            p = pats[y % q1]
        else:
            p = pats[q1 + (y - 128) % q2]
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        img[y] = ((p + dc) % 256).astype(np.uint8)
    write_png(img, OUT, "sub")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
