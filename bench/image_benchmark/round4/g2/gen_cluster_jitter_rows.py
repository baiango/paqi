#!/usr/bin/env python3
"""cluster_jitter_rows: row-base + per-row DC + a cluster of 5 jitter cells.

Fixed random base row, independent per-row per-channel DC (breaks exact-stream
matches), and a fixed 5-pixel cluster given one shared per-row jitter vector.
PNG Sub cancels DC and only patches two residuals per row, while the model's
causal latest/mode delta state is pulled onto the jitter delta inside the
cluster and stays stale just past it.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 4101
OUT = Path(__file__).resolve().parent / "cluster_jitter_rows.png"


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
    base = rng.integers(0, 256, (256, 3), dtype=np.int64)
    img = np.empty((256, 256, 3), dtype=np.uint8)
    x0, clen = 112, 5
    for y in range(256):
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        jit = rng.integers(0, 256, (1, 3), dtype=np.int64)
        row = (base + dc) % 256
        row[x0:x0 + clen] = (row[x0:x0 + clen] + jit) % 256
        img[y] = row.astype(np.uint8)
    write_png(img, OUT, "sub")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
