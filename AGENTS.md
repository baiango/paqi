# Project policy

## Current format / backward compatibility

Backward compatibility is **not required**.

- Only the current flat-top5 image format and the separate AV2 profile need to
  roundtrip.
- Historical `.paq` containers, old default/flat profiles, old container
  versions (8–18), legacy kinds/modes and old model feature paths do not need
  to decode or be preserved.
- Pinned baseline commit: `7d2ac7aff782bf28b3d3beea736273b657388174`.
- Changes after this pin may remove or replace format/model code freely; do not
  add compatibility shims or retain legacy branches unless explicitly asked.

## Current targets

- VN4 (4 × 1600×900 PPMs): target at most 2% below EMMA (`<= 5,040,492 B`).
- Kodak24: no regression; preserve zero-regression behavior.
- Encoding is single-threaded, one thread per image, with V20-level speed as
  the optimization target.
- Original implementations only; do not read, copy, adapt or port external
  codec code.
