#!/usr/bin/env python3
"""g3_grad_grain -- smooth per-plane gradients with one independent grain plane.

Red and green are bilinearly interpolated low-resolution gradient fields (each
plane is trivial for a per-plane predictor); blue adds an independent full-range
grain to a third gradient field modulo 256. The planes are mutually independent,
so the joint entropy is the sum of the per-plane entropies, yet the build is
forced through YCoCg-R: the grain is split across all three coded planes and the
per-plane smoothness is no longer visible in any coded plane.
Deterministic, seed 7001.
"""
import numpy as np
from PIL import Image

N = 256
SEED = 7001

def bilin(rs, gy, gx):
    g = rs.uniform(0.0, 255.0, (gy, gx))
    yi = np.linspace(0, gy - 1, N)
    xi = np.linspace(0, gx - 1, N)
    y0 = np.floor(yi).astype(int); x0 = np.floor(xi).astype(int)
    y1 = np.minimum(y0 + 1, gy - 1); x1 = np.minimum(x0 + 1, gx - 1)
    fy = (yi - y0)[:, None]; fx = (xi - x0)[None, :]
    v = (g[np.ix_(y0, x0)] * (1 - fy) * (1 - fx) + g[np.ix_(y0, x1)] * (1 - fy) * fx
         + g[np.ix_(y1, x0)] * fy * (1 - fx) + g[np.ix_(y1, x1)] * fy * fx)
    return np.clip(np.round(v), 0, 255).astype(np.int32)

def main():
    rs = np.random.RandomState(SEED)
    red = bilin(rs, 4, 5)
    green = bilin(rs, 5, 4)
    blue_base = bilin(rs, 4, 4)
    grain = rs.randint(0, 256, (N, N))
    blue = ((blue_base + grain) % 256).astype(np.uint8)
    out = np.stack([red.astype(np.uint8), green.astype(np.uint8), blue], axis=-1)
    Image.fromarray(out, "RGB").save("bench/synth2/g3/controls/grad_grain.png", optimize=True)

if __name__ == "__main__":
    main()
