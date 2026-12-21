#!/usr/bin/env python3
"""col_shift_shear: columns are vertical shifts of a base column with progressive
per-column cumulative shift, per-column DC, and occasional outlier columns."""
import os
import numpy as np
from PIL import Image

SEED = 6112
H = W = 256
rng = np.random.default_rng(SEED)

# Irregular 64-level vertical base column sequence (aperiodic over 256)
base = 16 + 3 * rng.integers(0, 64, size=H).astype(np.int32)

# Progressive per-column shift via cumulative irregular increments
steps = rng.integers(41, 216, size=W).astype(np.int32)
shift = np.empty(W, dtype=np.int32)
shift[0] = int(rng.integers(0, 256))
shift[1:] = (shift[0] + np.cumsum(steps[1:])) % H

# occasional outlier columns with a large extra vertical shift
outlier_cols = rng.choice(np.arange(3, W - 3), size=17, replace=False)
for c in outlier_cols:
    shift[c] = (shift[c] + int(rng.integers(29, 227))) % H

g_dc = rng.integers(-12, 13, size=W).astype(np.int32)
y = np.arange(H)[:, None]
G = base[(y + shift[None, :]) % H] + g_dc[None, :]     # 4..217

col_dc = rng.integers(32, 224, size=W).astype(np.int32)
R = np.tile(col_dc, (H, 1))
B = np.full((H, W), 128, dtype=np.int32)

arr = np.stack([R, G, B], axis=-1).astype(np.uint8)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "col_shift_shear.png")
Image.fromarray(arr, "RGB").save(out)
