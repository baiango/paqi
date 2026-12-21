#!/usr/bin/env python3
"""period_switch_plus_outliers: nine row base families with large distinct
periods (131..173 primes) and seeded 16-symbol (0..15) horizontal steps,
switched in seeded short blocks of 4..8 rows with per-table/per-channel
phases (no base row reused).  Each block also gets a clustered 2D outlier
patch: 1..2 rows of the block over a contiguous column window of width
10..20, where the horizontal steps are replaced by extreme seeded jitter
values drawn from {0,15}.  Every row gets a fresh per-channel DC in 0..15.
PNG Sub contains only bytes 0..15 (4-bit Huffman-only IDAT, ~51% of raw); Paqi's
row directories/dictionary see no repeated rows, and the outlier rectangles
disrupt local predictors while fixed G,R-G,B-G lift pays cross-channel cost."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 9305
OUT = Path(__file__).resolve().parent / "period_switch_plus_outliers.png"
PERIODS = [131, 137, 139, 149, 151, 157, 163, 167, 173]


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


def build_blocks(rng: np.random.Generator):
    lens = []
    rem = N
    while rem > 0:
        choices = [v for v in range(4, 9) if rem - v == 0 or rem - v >= 4]
        ln = int(choices[int(rng.integers(0, len(choices)))])
        lens.append(ln)
        rem -= ln
    assert sum(lens) == N and all(4 <= v <= 8 for v in lens)
    tabs = [int(v) for v in rng.permutation(len(PERIODS))]
    last = tabs[-1]
    while len(tabs) < len(lens):
        choices = [k for k in range(len(PERIODS)) if k != last]
        f = choices[int(rng.integers(0, len(choices)))]
        tabs.append(f)
        last = f
    return lens, tabs[:len(lens)]


def main() -> None:
    rng = np.random.default_rng(SEED)
    lens, tabs = build_blocks(rng)
    uses = [0] * len(PERIODS)
    for ln, f in zip(lens, tabs):
        uses[f] += ln
    assert all(uses[f] <= PERIODS[f] for f in range(len(PERIODS)))
    steps_tables = [rng.integers(0, 16, (p, N - 1, 3), dtype=np.int64)
                    for p in PERIODS]
    phases = [rng.integers(0, PERIODS[f], 3, dtype=np.int64)
              for f in range(len(PERIODS))]
    used = [0] * len(PERIODS)
    img = np.empty((N, N, 3), dtype=np.uint8)
    y = 0
    blocks = []
    for ln, f in zip(lens, tabs):
        p = PERIODS[f]
        blocks.append((y, ln, f))
        n_out = int(rng.integers(1, min(2, ln) + 1))
        out_rows = set(int(v) for v in rng.choice(ln, size=n_out, replace=False))
        width = int(rng.integers(10, 21))
        k0 = int(rng.integers(0, N - 1 - width + 1))
        for t in range(ln):
            is_out = t in out_rows
            patch = (rng.choice(np.array([0, 15]), size=(width, 3))
                     if is_out else None)
            row = np.empty((N, 3), dtype=np.int64)
            for c in range(3):
                ridx = (int(phases[f][c]) + used[f] + t) % p
                st = steps_tables[f][ridx, :, c].copy()
                if is_out:
                    st[k0:k0 + width] = patch[:, c]
                col = np.empty(N, dtype=np.int64)
                col[0] = 0
                col[1:] = np.cumsum(st) % 256
                row[:, c] = col
            dc = rng.integers(0, 16, (1, 3), dtype=np.int64)
            img[y] = ((row + dc) % 256).astype(np.uint8)
            y += 1
        used[f] += ln
    assert y == N and used == uses
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "blocks=%d uses=%s" % (len(blocks), uses))


if __name__ == "__main__":
    main()
