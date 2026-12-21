#!/usr/bin/env python3
"""g3_word_bands -- long-word dictionary texture with a wide shared prefix.

Same shared-prefix idea as word_barcode but with 8-byte words and a 5-byte prefix
drawn from a 6-value pool, so only three bytes per word carry information yet
whole words recur often enough for a long-range matcher. Rows use independent
sequences and phases, so no row or 8-byte context repeats. Deterministic,
seed 9301.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 9301
WLEN = 8
PREFIX = 5
SPREAD = 9
NDICT = 1400

def main():
    rs = np.random.RandomState(SEED)
    tail = np.linspace(6, 250, SPREAD).round().astype(np.int64)
    pre = np.linspace(10, 240, 6).round().astype(np.int64)
    words = []
    seen = set()
    while len(words) < NDICT:
        w = tuple(rs.choice(pre, PREFIX).tolist()) + tuple(rs.choice(tail, WLEN - PREFIX).tolist())
        if w in seen:
            continue
        seen.add(w)
        words.append(w)
    words = np.array(words, np.int64)
    out = np.empty((N, N, 3), np.uint8)
    for c in range(3):
        for y in range(N):
            nw = (N + WLEN - 1) // WLEN + 1
            idx = rs.randint(0, len(words), nw)
            for i in range(1, nw):
                if idx[i] == idx[i - 1]:
                    idx[i] = (idx[i] + 1) % len(words)
            row = np.roll(words[idx].reshape(-1), rs.randint(0, WLEN))[:N]
            out[y, :, c] = row
    Image.fromarray(out, "RGB").save("bench/synth2/g3/controls/word_bands.png", optimize=True)

if __name__ == "__main__":
    main()
