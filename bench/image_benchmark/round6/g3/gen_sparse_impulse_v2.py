#!/usr/bin/env python3
"""sparse_impulse_v2: six smooth vertical-walk column-pattern banks with
pairwise-coprime periods 7,11,13,17,19,23 (lcm > 64), independent random
per-column DC, a smooth per-row offset ramp, and a deterministic sparse
impulse grid (every 8 cells, patterned offsets, small signed palette) over
the background. PNG Up cancels column DC and LZ-compresses repeated bank
periods; paqi's top-3 column lags can cover at most three banks, while the
sparse impulses poison reference scoring and the per-row ramp defeats row DC."""
from pathlib import Path
import hashlib
import struct
import zlib
import numpy as np
from PIL import Image

N = 256
SEED = 6101
PERIODS = (7, 11, 13, 17, 19, 23)
OUT = Path(__file__).resolve().parent / "sparse_impulse_v2.png"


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
    nb = len(PERIODS)
    bounds = [round(i * N / nb) for i in range(nb + 1)]
    img = np.zeros((N, N, 3), dtype=np.int64)
    # Smooth vertical walks per bank phase, one bank per coprime period.
    for b, p in enumerate(PERIODS):
        x0, x1 = bounds[b], bounds[b + 1]
        inc = rng.integers(-64, 65, size=(p, N, 3), dtype=np.int64)
        walks = np.cumsum(inc, axis=1) % 256
        for x in range(x0, x1):
            img[:, x, :] = walks[x % p]
    # Random per-column DC (cancelled by PNG Up).
    for c in range(3):
        dc = rng.permutation(256).astype(np.int64)
        img[:, :, c] = (img[:, :, c] + dc[None, :]) % 256
    # Smooth per-row offset ramp.
    ramp = (np.arange(N) // 16) % 4
    img = (img + ramp[:, None, None]) % 256
    # Deterministic sparse impulse grid with patterned 8-cell gaps.
    kicks = rng.choice(np.array([-32, -16, 16, 32], dtype=np.int64),
                       size=(N, N, 3))
    for y in range(5, N, 8):
        for x in range(3, N, 8):
            img[y, x, :] = (img[y, x, :] + kicks[y, x, :]) % 256
    out_img = img.astype(np.uint8)
    write_png_up(out_img, OUT)
    back = np.asarray(Image.open(OUT).convert("RGB"))
    assert np.array_equal(back, out_img)
    print(OUT.name, OUT.stat().st_size,
          hashlib.sha256(OUT.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
