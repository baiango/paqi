"""sphere_anaglyph: ray traced glossy spheres + checker floor, red/cyan split.

Analytic ray-sphere / ray-plane render: diffuse + two hard Blinn-Phong
speculars, fresnel rim, distance fog, black-and-white checker floor.

Adversarial part: R and B are the same render displaced horizontally by
+-14 px, i.e. anaglyph / exaggerated lateral colour fringing.  Each channel is
a smooth render that deflate handles with its Sub/Up filters, but YCoCg-R can
no longer decorrelate the channels: Co becomes a high pass of the *misaligned*
edge structure.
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

pitch = 0.22
dirs = np.stack([u * 1.0, v * 1.0 * np.cos(pitch) - np.sin(pitch),
                 -np.ones_like(u) * np.cos(pitch) - v * np.sin(pitch)], -1)
dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
o = np.zeros_like(dirs)

spheres = [(np.array([-1.05, -0.30, -1.10]), 0.85, np.array([0.85, 0.22, 0.18])),
           (np.array([0.85, -0.45, -2.00]), 0.62, np.array([0.90, 0.76, 0.26])),
           (np.array([1.35, 0.55, -2.70]), 0.55, np.array([0.25, 0.52, 0.85]))]


def hit_sphere(oc, rad):
    b = np.sum(oc * dirs, axis=-1)
    c = np.sum(oc * oc, axis=-1) - rad * rad
    disc = b * b - c
    t = -b - np.sqrt(np.maximum(disc, 0))
    return np.where((disc > 0) & (t > 0), t, np.inf)


t_plane = (-1.0 - 0.0) / dirs[..., 1]
t_plane = np.where(t_plane > 0, t_plane, np.inf)

sky = np.stack([0.30 + 0.22 * v, 0.40 + 0.24 * v, 0.58 + 0.22 * v], -1)
col = sky.copy()
t = np.full((M, M), np.inf)

pp = t_plane[..., None] * dirs
chk = (np.floor(pp[..., 0] * 1.35) + np.floor(pp[..., 2] * 1.35)) % 2
base = np.where(chk[..., None] > 0.5, np.array([0.66, 0.64, 0.60]),
                np.array([0.14, 0.16, 0.20]))
sheen = np.exp(-((pp[..., 0] - 1.6) ** 2 + (pp[..., 2] + 1.0) ** 2) * 0.5)
base = base + sheen[..., None] * np.array([0.35, 0.33, 0.30])
fog = 1 - np.exp(-np.maximum(t_plane, 0) * 0.13)
plane_col = base * (1 - fog[..., None]) + sky * fog[..., None]
col = np.where(np.isfinite(t_plane)[..., None], plane_col, col)
t = np.where(np.isfinite(t_plane), t_plane, t)

L1 = np.array([-0.55, 0.72, -0.42]); L1 /= np.linalg.norm(L1)
L2 = np.array([0.62, 0.35, -0.70]); L2 /= np.linalg.norm(L2)

for c, rad, alb in spheres:
    ts = hit_sphere(o - c, rad)
    m = ts < t
    p = ts[..., None] * dirs
    n = (p - c) / rad
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)
    diff = 0.95 * np.maximum(np.sum(n * L1, axis=-1), 0) + 0.40 * np.maximum(np.sum(n * L2, axis=-1), 0)
    sh = (alb[None, None, :] * (0.09 + 0.10 * n[..., 1:2] + diff[..., None]))
    for L, e, a in ((L1, 120.0, 2.2), (L2, 70.0, 1.3)):
        h = L - np.array([0.0, 0.0, -1.0]); h /= np.linalg.norm(h)
        sp = np.maximum(np.sum(n * h, axis=-1), 0) ** e
        sh = sh + sp[..., None] * a
    rim = (1 - np.maximum(-np.sum(n * dirs, axis=-1), 0)) ** 8
    sh = sh + rim[..., None] * np.array([0.22, 0.26, 0.32])
    f = 1 - np.exp(-np.maximum(ts, 0) * 0.14)
    sh = sh * (1 - f[..., None]) + sky * f[..., None]
    col = np.where(m[..., None], sh, col)
    t = np.where(m, ts, t)

img = np.clip(col, 0, 1) ** (1 / 1.08)
img = (img * 255 + 0.5).astype(np.uint8)
img = np.asarray(Image.fromarray(img).resize((N, N), Image.BOX)).astype(np.int32)


def shift_edge(a, d, ax):
    idx = np.clip(np.arange(a.shape[ax]) - d, 0, a.shape[ax] - 1)
    return np.take(a, idx, axis=ax)


out = np.stack([shift_edge(img[:, :, 0], 18, 1), img[:, :, 1],
                shift_edge(img[:, :, 2], -18, 1)], -1)
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").save(
    os.path.join(HERE, "sphere_anaglyph.png"), optimize=True)
