"""tiled_hall: inside a checkered corridor (4 walls, perspective), RGB split.

Ray-cast a box interior: every pixel hits one of four planes, textured with a
checker of two co-varying frequencies, so the pattern compresses towards the
vanishing point into sub-pixel moire.  Distance fog and a glowing ceiling strip.

Adversarial part: R / B are displaced +-14 px horizontally (transverse
chromatic aberration).  The near-horizon checker destroys the YCoCg-R
assumption twice: chroma is not a low passed version of luma, and the phase
context (x&7,y&7) sees a different spatial frequency in each derived plane.
"""
import os
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))

N = 256
SS = 3
M = N * SS

y, x = np.mgrid[0:M, 0:M].astype(np.float64)
u = (x + 0.5) / M * 2 - 1
v = 1 - (y + 0.5) / M * 2
d = np.stack([u * 0.95, v * 0.95, np.ones_like(u)], -1)
d /= np.linalg.norm(d, axis=-1, keepdims=True)
o = np.array([0.0, 0.05, 0.0])

HALF = 1.15
FAR = 14.0
t = np.full((M, M), np.inf)
hit = np.zeros((M, M), np.int32)      # 0 floor,1 ceiling,2 left,3 right,4 far cap
for axis in (0, 1):
    for sgn, hid in ((1, 0 if axis == 1 else 2), (-1, 1 if axis == 1 else 3)):
        tt = (sgn * HALF - o[axis]) / d[..., axis]
        tt = np.where(tt > 0.05, tt, np.inf)
        m = tt < t
        t = np.where(m, tt, t)
        hit = np.where(m, hid, hit)
tt = (FAR - o[2]) / d[..., 2]
m = tt < t
t = np.where(m, tt, t)
hit = np.where(m, 4, hit)

tt = np.where(np.isfinite(t), t, FAR)
p = o + tt[..., None] * d

# surface coordinates
s1 = p[..., 2]
s2 = np.where(hit <= 1, p[..., 0], p[..., 1])
# two beat frequencies so the checker never repeats exactly
chk = (np.floor(s1 * 3.1) + np.floor(s2 * 3.1)) % 2
chk2 = (np.floor(s1 * 1.7 + 0.5 * s2) + np.floor(s2 * 2.3)) % 2
lit = 1.0 - 0.55 * np.exp(-np.maximum(tt - 1.0, 0) * 0.55)
base = np.where((chk > 0.5)[..., None], np.array([0.80, 0.79, 0.76]),
                np.array([0.10, 0.12, 0.17]))
base = base * (1.0 - 0.25 * (chk2[..., None]))
# walls slightly darker, floor/ceiling tinted
tint = np.where((hit == 0)[..., None], np.array([1.02, 0.98, 0.92]),
                np.where((hit == 1)[..., None], np.array([0.86, 0.92, 1.05]),
                         np.array([0.94, 0.96, 1.0])))
base = base * tint
# ceiling light strip reflection on the floor
glow = np.exp(-np.maximum(tt - 0.4, 0) * 0.30) * np.exp(-(p[..., 0] ** 2) * 6.0)
base = base + glow[..., None] * np.array([0.35, 0.36, 0.38])
col = base * lit[..., None]
fogc = np.array([0.42, 0.46, 0.55])
fg = 1 - np.exp(-np.maximum(tt, 0) * 0.11)
col = col * (1 - fg[..., None]) + fogc * fg[..., None]

img = np.clip(col, 0, 1) ** (1 / 1.12)
img = (img * 255 + 0.5).astype(np.uint8)
img = np.asarray(Image.fromarray(img).resize((N, N), Image.BOX)).astype(np.int32)


def shift_edge(a, dd, ax):
    idx = np.clip(np.arange(a.shape[ax]) - dd, 0, a.shape[ax] - 1)
    return np.take(a, idx, axis=ax)


out = np.stack([shift_edge(img[:, :, 0], 14, 1), img[:, :, 1],
                shift_edge(img[:, :, 2], -14, 1)], -1)
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").save(
    os.path.join(HERE, "tiled_hall.png"), optimize=True)
