#!/usr/bin/env python3
"""fast_drift_rows: one random base row rotates by one pixel every row (small
non-periodic phase drift over the 256 rows), with independent per-row
per-channel DC.  Rows never relate by an unshifted lag, so the causal row
reference and its latest/mode DC delta see dense random differences, while PNG
Sub residual rows are the same sequence shifted by 3 bytes and LZ77 matches
them at that small offset.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 4404
OUT = Path(__file__).resolve().parent / "fast_drift_rows.png"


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
    cols = np.arange(256)
    for y in range(256):
        p = base[(cols + y) % 256]
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        img[y] = ((p + dc) % 256).astype(np.uint8)
    write_png(img, OUT, "sub")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
