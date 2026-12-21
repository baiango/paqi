#!/usr/bin/env python3
"""match_domain_trap: V = Base[x] + y*Second[x] + ColDC[x] + Ramp(y) mod 256,
with odd-step Second walks, random column DC, and a smooth quadratic per-row
ramp. Horizontal delta rows change with every y coefficient, so the
DC-normalized 8-delta match never confirms, row/col refs see non-constant
offsets, and vertical extrapolation wraps. PNG Up cancels Base/ColDC and sees
only Second[x] plus a slowly varying row-constant d_y, so rows are near-
identical and deflate compresses them to a few KB."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 5104
OUT = Path(__file__).resolve().parent / "match_domain_trap.png"


def write_png_up(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    prev = np.zeros((w, 3), dtype=np.int32)
    for y in range(h):
        row = arr[y].astype(np.int32)
        f = (row - prev) % 256
        raw.append(2)  # PNG Up filter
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
    ycol = np.arange(N, dtype=np.int64)[:, None]
    ramp = (np.floor(np.arange(N, dtype=np.float64) ** 2 / 255.0)
            .astype(np.int64)) % 256
    img = np.empty((N, N, 3), dtype=np.uint8)
    odd = np.array([-3, -1, 1, 3, 5], dtype=np.int64)
    for c in range(3):
        base = rng.integers(0, 256, size=(1, N), dtype=np.int64)
        col_dc = rng.permutation(256).astype(np.int64)[None, :]
        inc = rng.choice(odd, size=N)
        second = np.cumsum(inc) % 256
        img[:, :, c] = ((base + ycol * second[None, :] + col_dc +
                         ramp[:, None]) % 256).astype(np.uint8)
    write_png_up(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
