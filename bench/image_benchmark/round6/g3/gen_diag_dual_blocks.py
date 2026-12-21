#!/usr/bin/env python3
"""diag_dual_blocks: G carries a diagonal-lattice field built from random
profiles of length 67/71/73 (> 64) over irregular column blocks alternating
between the two diagonal phases (y-x) mod Q and (y+x) mod Q; R and B are
smooth banded-gradient chroma planes. Every channel adds an independent
random per-row DC vector, so the fixed G / R-G / B-G lift retains three
different row-DC offsets (not cancelled by the lift), while PNG Sub cancels
each row DC and LZ-copies each G block from the preceding row shifted by
one pixel. Run boundaries and phase-direction flips reset causal/diagonal
match context and poison reference scoring."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 6701
OUT = Path(__file__).resolve().parent / "diag_dual_blocks.png"
PERIODS = (67, 71, 73)


def write_png_sub(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert c == 3 and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)  # PNG Sub filter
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
    yy, xx = np.mgrid[0:N, 0:N].astype(np.int64)
    img = np.zeros((N, N, 3), dtype=np.int64)
    # Smooth chroma-like R/B planes with slow banded horizontal slopes.
    slope_r = (1 + (yy // 16) % 3) % 256
    slope_b = (1 + ((yy + 7) // 16) % 3) % 256
    img[:, :, 0] = (slope_r * xx + 2 * yy) % 256
    img[:, :, 2] = (slope_b * xx + 3 * yy) % 256
    # Irregular column blocks cycling diagonal family and phase direction.
    fam_x = np.zeros(N, dtype=np.int64)
    dir_x = np.zeros(N, dtype=np.int64)  # -1: y-x, +1: y+x
    x = 0
    bi = 0
    while x < N:
        ln = int(rng.integers(4, 11))
        ln = min(ln, N - x)
        fam_x[x:x + ln] = bi % len(PERIODS)
        dir_x[x:x + ln] = -1 if ((bi // len(PERIODS)) & 1) == 0 else 1
        x += ln
        bi += 1
    profiles = [rng.integers(0, 256, size=p, dtype=np.int64) for p in PERIODS]
    g = np.empty((N, N), dtype=np.int64)
    for f, P in enumerate(PERIODS):
        q = np.where(fam_x == f)[0]
        if q.size:
            prof = profiles[f]
            for y in range(N):
                d = dir_x[q]
                arg = np.where(d < 0, (y - q) % P, (y + q) % P)
                g[y, q] = prof[arg]
    img[:, :, 1] = g
    # Independent random per-row DC per channel (not cancelled by the lift).
    for c in range(3):
        row_dc = rng.permutation(256).astype(np.int64)
        img[:, :, c] = (img[:, :, c] + row_dc[:, None]) % 256
    out_img = img.astype(np.uint8)
    write_png_sub(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(), "blocks=%d" % bi)


if __name__ == "__main__":
    main()
