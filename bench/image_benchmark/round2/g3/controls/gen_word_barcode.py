#!/usr/bin/env python3
"""g3_word_barcode -- 2D texture built from a shared-prefix word dictionary.

Each channel plane is tiled with 6-byte words drawn from a 1200-entry dictionary
whose first three bytes come from a tiny 4-value pool and whose last three bytes
carry the information. Every row picks its own phase and its own word sequence,
so no row repeats and no 8-byte byte-stream context recurs often, while a short
prefix (4 values) is shared by all words. A long-range matcher still wins because
whole words recur, but a short-order (<=3) context cannot tell the words apart.
Deterministic, seed 9201.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 9201
WLEN = 6
PREFIX = 3
SPREAD = 10

def main():
    rs = np.random.RandomState(SEED)
    tail = np.linspace(8, 248, SPREAD).round().astype(np.int64)
    pre = np.linspace(16, 232, 4).round().astype(np.int64)
    # dictionary: shared 3-byte prefix pool + informative 3-byte tail
    words = []
    seen = set()
    while len(words) < 1200:
        w = tuple(rs.choice(pre, PREFIX).tolist()) + tuple(rs.choice(tail, WLEN - PREFIX).tolist())
        if w in seen:
            continue
        seen.add(w)
        words.append(w)
    words = np.array(words, np.int64)
    bounds = np.array([k * 256 // N for k in range(N)])
    out = np.empty((N, N, 3), np.uint8)
    for c in range(3):
        for y in range(N):
            nw = (N + WLEN - 1) // WLEN + 1
            idx = rs.randint(0, len(words), nw)
            for i in range(1, nw):
                if idx[i] == idx[i - 1]:
                    idx[i] = (idx[i] + 1) % len(words)
            row = words[idx].reshape(-1)
            ph = rs.randint(0, WLEN)
            row = np.roll(row, ph)[:N]
            out[y, :, c] = row
    Image.fromarray(out, "RGB").save("bench/synth2/g3/controls/word_barcode.png", optimize=True)

if __name__ == "__main__":
    main()
