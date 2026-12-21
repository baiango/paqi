#!/usr/bin/env python3
"""col_cluster_outliers: column base patterns cycle horizontally with period 7
in the left half and period 10 in the right half (lcm 70 > 64), with random
vertical profiles, per-column DC, and a clustered vertical jitter block of
3-5 consecutive cells per column with fresh modular kicks in each cell.  PNG
Up cancels the DC and LZ77 matches the repeated horizontal motifs; every cell
in each cluster poisons previous-row difference for the causal references.
"""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

SEED = 6505
OUT = Path(__file__).resolve().parent / "col_cluster_outliers.png"


def write_png(arr: np.ndarray, path: Path, flt: str = "up") -> None:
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
    p1, p2 = 7, 10
    pats_a = rng.integers(0, 256, (p1, 256, 3), dtype=np.int64)
    pats_b = rng.integers(0, 256, (p2, 256, 3), dtype=np.int64)
    kicks = np.array([-24, -8, 8, 24], dtype=np.int64)
    img = np.empty((256, 256, 3), dtype=np.uint8)
    for x in range(256):
        base = pats_a[x % p1] if x < 128 else pats_b[(x - 128) % p2]
        dc = rng.integers(0, 256, (1, 3), dtype=np.int64)
        col = (base + dc) % 256
        L = int(rng.integers(3, 6))
        y0 = int(rng.integers(0, 256 - L + 1))
        for k in range(L):
            kick = rng.choice(kicks, size=3)
            col[y0 + k] = (col[y0 + k] + kick) % 256
        img[:, x, :] = col.astype(np.uint8)
    write_png(img, OUT, "up")
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
