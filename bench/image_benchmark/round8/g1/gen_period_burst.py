#!/usr/bin/env python3
"""period_burst: long seeded runs of a dominant row family with period P=20
(10..16 main rows per run, low-alphabet 0/1 horizontal steps) interrupted by
short 2..5-row bursts of five other base families with periods 6..10 and
seeded random phases.  The main table's row index advances continuously
through bursts, so each repeated main base row is separated by 20 main rows
plus 1-2 intervening burst lengths (variable lag 22..30 rows).  Per-row DC,
a random-offset cluster on columns 128..135, and four overwritten random head
pixels on columns 0..3 complete the trap.  PNG Sub+LZ77 copies all main bases
across the interruption window and entropy-codes bursts; Paqi's adaptive
lag set cannot lock one stable top lag for the main family."""
import hashlib
import struct
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

N = 256
SEED = 8205
OUT = Path(__file__).resolve().parent / "period_burst.png"
MAIN_P = 20
BURST_PERIODS = [6, 7, 8, 9, 10]
MAX_REPEAT = 40
HEAD = 4
CL0, CL1 = 128, 136


def write_png(arr: np.ndarray, path: Path) -> None:
    h, w, c = arr.shape
    assert (h, w, c) == (N, N, 3) and arr.dtype == np.uint8
    raw = bytearray()
    for y in range(h):
        row = arr[y].astype(np.int64)
        f = row.copy()
        f[1:] = (row[1:] - row[:-1]) % 256
        raw.append(1)  # PNG Sub
        raw += f.astype(np.uint8).tobytes()

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    png = (b"\x89PNG\r\n\x1a\n" +
           chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) +
           chunk(b"IDAT", zlib.compress(bytes(raw), 9)) +
           chunk(b"IEND", b""))
    path.write_bytes(png)


def build_segments(rng: np.random.Generator):
    segs = []  # (kind, length, family)
    rem = N
    burst_idx = 0
    while rem > 0:
        if rem <= 5:
            segs.append(("main", rem, 0))
            rem = 0
            break
        ln_main = int(rng.integers(10, 17))
        if ln_main > rem - 2 and rem > 8:
            ln_main = max(6, rem - 2)
        segs.append(("main", ln_main, 0))
        rem -= ln_main
        if rem <= 0:
            break
        bl = int(rng.integers(2, 6))
        if bl > rem:
            bl = rem
        fams = BURST_PERIODS
        fam = int(rng.choice(len(fams)))
        segs.append(("burst", bl, fam))
        rem -= bl
        burst_idx += 1
    assert sum(ln for _, ln, _ in segs) == N
    assert segs[0][0] == "main"
    return segs


def main() -> None:
    rng = np.random.default_rng(SEED)
    segs = build_segments(rng)
    bases = []
    for p in [MAIN_P] + BURST_PERIODS:
        steps = rng.integers(0, 2, (p, N - 1, 3), dtype=np.int64)
        vals = np.zeros((p, N, 3), dtype=np.int64)
        vals[:, 1:, :] = np.cumsum(steps, axis=1) % 256
        bases.append(vals)
    img = np.empty((N, N, 3), dtype=np.uint8)
    y = 0
    main_idx = 0
    main_positions = []
    for kind, ln, fam in segs:
        if kind == "main":
            for t in range(ln):
                row = (bases[0][main_idx % MAIN_P].copy() +
                       rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
                main_positions.append(y)
                main_idx += 1
                cl = rng.integers(0, 256, (1, 3), dtype=np.int64)
                row[CL0:CL1] = (row[CL0:CL1] + cl) % 256
                row[:HEAD] = rng.integers(0, 256, (HEAD, 3), dtype=np.int64)
                img[y] = row.astype(np.uint8)
                y += 1
        else:
            p = BURST_PERIODS[fam]
            phase = int(rng.integers(0, p))
            for t in range(ln):
                row = (bases[1 + fam][(phase + t) % p].copy() +
                       rng.integers(0, 256, (1, 3), dtype=np.int64)) % 256
                cl = rng.integers(0, 256, (1, 3), dtype=np.int64)
                row[CL0:CL1] = (row[CL0:CL1] + cl) % 256
                row[:HEAD] = rng.integers(0, 256, (HEAD, 3), dtype=np.int64)
                img[y] = row.astype(np.uint8)
                y += 1
    assert y == N
    max_rep = 0
    for k in range(MAIN_P, len(main_positions)):
        max_rep = max(max_rep, main_positions[k] - main_positions[k - MAIN_P])
    assert max_rep <= MAX_REPEAT, max_rep
    write_png(img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest(),
          "segments=%d main_rows=%d maxrepeat=%d" %
          (len(segs), len(main_positions), max_rep))


if __name__ == "__main__":
    main()
