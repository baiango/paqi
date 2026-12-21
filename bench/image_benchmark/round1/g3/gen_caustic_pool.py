"""caustic_pool: underwater caustic filaments with transverse chromatic split.

A smooth deep-water gradient with a field of thin, curved, high-curvature
caustic filaments (superposition of incommensurate warped sinusoids).

Adversarial part: the R and B channels are copies of the scene displaced by
+-12 px vertically (transverse chromatic aberration / anaglyph registration).
Each channel on its own stays perfectly smooth and deflate-friendly, but the
reversible YCoCg-R lifting turns the pair into a high-pass difference of two
unrelated pieces of the filament net, and Cg inherits the same problem.
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

N = 256
SS = 3
M = N * SS


def field(x, y, n, seed, lo, hi):
    r = np.random.default_rng(seed)
    f = np.zeros_like(x)
    for _ in range(n):
        a = r.uniform(0, 2 * np.pi)
        w = r.uniform(lo, hi)
        p = r.uniform(0, 2 * np.pi)
        f += np.sin(w * (np.cos(a) * x + np.sin(a) * y) + p)
    return f / np.sqrt(n)


def shift_edge(a, d, ax):
    n = a.shape[ax]
    idx = np.clip(np.arange(n) - d, 0, n - 1)
    return np.take(a, idx, axis=ax)


y, x = np.mgrid[0:M, 0:M].astype(np.float64) / (M - 1)
x = x * 2 - 1
y = y * 2 - 1

g1 = field(x, y, 6, 11, 1.0, 3.0)
g2 = field(x, y, 6, 12, 1.0, 3.0)
wx = x + 0.28 * g1
wy = y + 0.28 * g2

def caus(seedA, seedB):
    a = field(wx, wy, 8, seedA, 2.5, 7.0)
    b = field(wx, wy, 10, seedB, 8.0, 20.0)
    return 0.30 / (1.0 + (a / 0.11) ** 2) ** 1.0 + 0.55 / (1.0 + (b / 0.055) ** 2)

R = caus(31, 32)
G = caus(41, 42)
B = caus(51, 52)
deep = (y * 0.5 + 0.5)
bg = np.stack([0.02 + 0.06 * deep, 0.08 + 0.16 * deep, 0.15 + 0.26 * deep], -1)
img = np.clip(bg + np.stack([R, G, B], -1), 0, 1) ** 0.88
img = (img * 255 + 0.5).astype(np.uint8)
img = np.asarray(Image.fromarray(img).resize((N, N), Image.BOX)).astype(np.int32)

out = np.stack([shift_edge(img[:, :, 0], 12, 0),
                img[:, :, 1],
                shift_edge(img[:, :, 2], -12, 0)], -1)
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").save(
    os.path.join(HERE, "caustic_pool.png"), optimize=True)
