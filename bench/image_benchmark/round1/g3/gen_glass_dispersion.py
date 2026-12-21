"""glass_dispersion: glass sphere refracting a checkered floor, per-channel IOR.

A small analytic ray tracer: a dispersive glass sphere (n_R=1.40, n_G=1.52,
n_B=1.66) in front of an opaque red sphere over a perspective checkerboard,
with fresnel rim, sharp speculars and distance fog.  Rays are refracted into
the sphere, propagated to the back surface, refracted out again and then
intersected with the floor; total internal reflection is mirrored.

Adversarial part: the three channels are *different* but individually smooth
images - the refraction geometry differs per channel, so the caustic/checker
pattern inside the sphere is displaced and re-scaled per plane.  On its own
each channel is a clean, filterable render; combined, YCoCg-R's Co/Cg can no
longer be treated as a low frequency difference of two aligned planes.
"""
import os
import numpy as np
from PIL import Image

N = 256
SS = 3
M = N * SS
HERE = os.path.dirname(os.path.abspath(__file__))

y, x = np.mgrid[0:M, 0:M].astype(np.float64)
u = (x + 0.5) / M * 2 - 1
v = 1 - (y + 0.5) / M * 2

pitch = 0.26
d = np.stack([u, v * np.cos(pitch) - np.sin(pitch),
              -np.cos(pitch) - v * np.sin(pitch)], -1)
d /= np.linalg.norm(d, axis=-1, keepdims=True)
o = np.array([0.0, 0.10, 0.0])


def sky(dd):
    t = np.clip(dd[..., 1] * 0.9 + 0.35, 0, 1)
    return np.stack([0.16 + 0.62 * t, 0.24 + 0.62 * t, 0.42 + 0.52 * t], -1)


def background(org, dd):
    tt = (-1.0 - org[..., 1]) / dd[..., 1]
    pp = org + tt[..., None] * dd
    chk = (np.floor(pp[..., 0] * 1.3) + np.floor(pp[..., 2] * 1.3)) % 2
    base = np.where((chk > 0.5)[..., None], np.array([0.78, 0.76, 0.72]),
                    np.array([0.12, 0.14, 0.19]))
    fg = 1 - np.exp(-np.maximum(tt, 0) * 0.12)
    return np.where((tt > 0)[..., None],
                    base * (1 - fg[..., None]) + sky(dd) * fg[..., None], sky(dd))


def norm(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)


def refract(dd, nn, eta):
    cosi = -np.sum(nn * dd, axis=-1)
    k = 1 - eta * eta * (1 - cosi * cosi)
    ok = k > 0
    cost = np.sqrt(np.maximum(k, 0))
    out = eta * dd + (eta * cosi - cost)[..., None] * nn
    return norm(np.where(ok[..., None], out, dd)), ok


glass_c = np.array([0.0, 0.18, -2.3])
glass_r = 0.95
oc = o - glass_c
b = np.sum(oc * d, axis=-1)
disc = b * b - (np.sum(oc * oc) - glass_r * glass_r)
tg = -b - np.sqrt(np.maximum(disc, 0))
mg = (disc > 0) & (tg > 0)

solid_c = np.array([1.15, -0.35, -1.6])
solid_r = 0.65
oc2 = o - solid_c
b2 = np.sum(oc2 * d, axis=-1)
dsc2 = b2 * b2 - (np.sum(oc2 * oc2) - solid_r * solid_r)
ts = -b2 - np.sqrt(np.maximum(dsc2, 0))
ts = np.where(dsc2 > 0, ts, np.inf)
ms = (dsc2 > 0) & (ts > 0) & ((ts < tg) | ~mg)

n1g = norm(o + np.where(mg, tg, 0)[..., None] * d - glass_c)


def trace(n_ior):
    t = np.where(mg, tg, np.inf)
    p1 = o + t[..., None] * d
    n1 = norm(p1 - glass_c)
    d2, ok = refract(d, n1, 1.0 / n_ior)
    s = -2.0 * np.sum((p1 - glass_c) * d2, axis=-1)
    p2 = p1 + np.maximum(s, 0)[..., None] * d2
    n2 = norm(p2 - glass_c)
    d3, ok2 = refract(d2, -n2, n_ior)
    refl = d2 - 2 * np.sum(d2 * n2, axis=-1)[..., None] * n2
    d3 = np.where(ok2[..., None], d3, norm(refl))
    p2 = np.where(ok[..., None], p2, p1)
    return np.where(mg[..., None], background(p2, d3), background(o, d))


R = trace(1.40)
G = trace(1.52)
B = trace(1.66)
col = np.stack([R[:, :, 0], G[:, :, 1], B[:, :, 2]], -1)

p = o + np.where(ms, ts, 0)[..., None] * d
nn = norm(p - solid_c)
L = np.array([-0.5, 0.75, -0.4]); L /= np.linalg.norm(L)
dif = np.maximum(np.sum(nn * L, axis=-1), 0)
sh = (0.10 + 0.9 * dif)[..., None] * np.array([0.80, 0.30, 0.22])
h = L - np.array([0.0, 0.0, -1.0]); h /= np.linalg.norm(h)
sp = np.maximum(np.sum(nn * h, axis=-1), 0) ** 140
sh = sh + sp[..., None] * 2.2
col = np.where(ms[..., None], np.clip(sh, 0, 2), col)

rim = (1 - np.maximum(-np.sum(n1g * d, axis=-1), 0)) ** 6
col = col + np.where(mg[..., None], rim[..., None] * np.array([0.35, 0.40, 0.45]), 0)
col = np.clip(col, 0, 1) ** (1 / 1.05)
img = (col * 255 + 0.5).astype(np.uint8)
img = np.asarray(Image.fromarray(img).resize((N, N), Image.BOX)).astype(np.int32)


def shift_edge(a, dd, ax):
    idx = np.clip(np.arange(a.shape[ax]) - dd, 0, a.shape[ax] - 1)
    return np.take(a, idx, axis=ax)


out = np.stack([shift_edge(img[:, :, 0], 8, 1), img[:, :, 1],
                shift_edge(img[:, :, 2], -8, 1)], -1)
Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB").save(
    os.path.join(HERE, "glass_dispersion.png"), optimize=True)
