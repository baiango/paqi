"""prism_caustics: caustic net lit at three independent wavelengths.

A synthetic "spectral caustics" render: the intensity of each primary is a net
of thin, high-curvature filaments given by the zero set of an independent
smooth random field (superposition of incommensurate warped sinusoids).

Adversarial part: the three channels carry *independent* high frequency
structure instead of a common luminance plus smooth chroma.  Each channel
alone is a smooth, deflate-friendly filament field, but the YCoCg-R planes
Y/Co/Cg are sums and differences of three unrelated nets: the reversible
transform converts three low pass signals into three high pass signals, and
the 4:2:0 chroma contexts (co-sited 2x2 luma, half resolution chroma grid) are
built for exactly the opposite statistics.
"""
import os
import numpy as np
from PIL import Image

N = 256
SS = 3
M = N * SS
HERE = os.path.dirname(os.path.abspath(__file__))


def field(x, y, n, seed, lo, hi):
    r = np.random.default_rng(seed)
    f = np.zeros_like(x)
    for _ in range(n):
        a = r.uniform(0, 2 * np.pi)
        w = r.uniform(lo, hi)
        p = r.uniform(0, 2 * np.pi)
        f += np.sin(w * (np.cos(a) * x + np.sin(a) * y) + p)
    return f / np.sqrt(n)


y, x = np.mgrid[0:M, 0:M].astype(np.float64) / (M - 1)
x = x * 2 - 1
y = y * 2 - 1

g1 = field(x, y, 6, 21, 1.0, 3.0)
g2 = field(x, y, 6, 22, 1.0, 3.0)
wx = x + 0.22 * g1
wy = y + 0.22 * g2


def caus(seed_a, seed_b, shift):
    a = field(wx + shift, wy, 8, seed_a, 3.0, 9.0)
    b = field(wx, wy + shift * 0.7, 10, seed_b, 9.0, 22.0)
    return 0.35 / (1.0 + (a / 0.10) ** 2) + 0.55 / (1.0 + (b / 0.055) ** 2)


R = caus(31, 32, 0.000)
G = caus(41, 42, 0.012)
B = caus(51, 52, 0.024)
bg = np.stack([0.03 + 0.06 * (y * 0.5 + 0.5),
               0.07 + 0.12 * (y * 0.5 + 0.5),
               0.12 + 0.18 * (y * 0.5 + 0.5)], -1)
img = np.clip(bg + np.stack([R, G, B], -1), 0, 1) ** 0.9
img = (img * 255 + 0.5).astype(np.uint8)
img = np.asarray(Image.fromarray(img).resize((N, N), Image.BOX))
Image.fromarray(img, "RGB").save(os.path.join(HERE, "prism_caustics.png"), optimize=True)
