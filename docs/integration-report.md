# Integration report — all five batches merged

Branch: `integration` (worktree `../paqi-integration`), base `b559ffa`.
Merged in order: `impl/batch1` → `impl/batch2` → `impl/batch4` → `impl/batch5` → `impl/batch3`.
All measurements `-l 3` unless stated, every file `--verify` bit exact, `cargo test --release` and
`cargo clippy --release --all-targets -- -D warnings` green.

## Result

| stage | adversarial T15 | vs baseline | Kodak K4 | vs baseline |
|---|---:|---:|---:|---:|
| baseline `b559ffa` | 1,672,815 | — | 1,526,676 | — |
| + batch 1 (colour/layout) | 732,131 | −56.23% | 1,522,404 | −0.28% |
| + batch 2 (contexts) | 723,387 | −56.76% | 1,513,688 | −0.85% |
| + batch 4 (predictor rescue) | 705,870 | −57.80% | 1,484,613 | −2.75% |
| + batch 5 (match/indirect) | 704,789 | −57.87% | 1,484,777 | −2.74% |
| + batch 3 (mixer perf) | **704,789** | **−57.87%** | **1,484,777** | **−2.74%** |

- Adversarial set: **968,026 bytes saved (57.87%)**. At the new CLI default
  (level 2) the same branch gives 720,731 adversarial / 1,488,788 Kodak at 10% fewer
  instructions than level 3.
- Kodak: **41,899 bytes saved (2.74%)** — no regression at any stage.
- Against PNG on the adversarial set: **1,345,769 → 704,789**, i.e. paqi goes from
  **1.243× PNG to 0.524× PNG**. The set is no longer adversarial for the merged model.
- Batch 3's R21 is byte-identical, so the last row is unchanged.

Speed: see `docs/speed.md`. Wall-clock measurement on this machine was unusable
(unrelated load 13–22; 2.4–5.3 s spread for one binary), so cost is reported in retired
instructions: merged L3 is +21% over the old default, L2 +9%, L1 −4%. R21 was found to
cost ~10.9 G instructions despite being byte-identical, and has been reverted.

## Merge work required (not just conflict resolution)

The five branches each implemented the v9 gate independently. Conflicts were mechanical,
but three semantic fixes were needed:

1. **Header writer/parser.** Batch 1 wrote a fixed `VERSION`; batch 2 wrote
   `tuning.format_version`. Unified so the tuning value selects the container version,
   and v8 keeps its length-prefixed ASCII extension while v9 keeps the one-byte code.
2. **Channel-planar and aligned transforms are v9-only.** Encoding a v8 container with
   `channel_planar` set produced `invalid colour transform 65` on decode.
3. **Two real v8 compatibility bugs in the individual branches.** Both branches claimed
   v8 support, but their tests only round-tripped streams produced by their own binary:
   - batch 2 raised the order-1 table from 2^13 to 2^18 **unconditionally**, changing
     counter collisions for v8 streams;
   - batch 5 replaced the match hash with the word-at-a-time avalanche **unconditionally**,
     changing every v8 match prediction.
   Both are now gated on `format_version >= 9` in the merged tree.

Verified against streams produced by the **original** `b559ffa` binary:

| input | result |
|---|---|
| all 15 adversarial PNGs | decoded, pixel-identical |
| kodim05, kodim19 | decoded, pixel-identical |
| `tests/data/photo_420.jpg` (DCT transcode) | reconstructed `.jpg` byte-identical |
| 64×48 16-bit PPM | decoded, byte-identical |

## Notes for review

- `Tuning.format_version` is derived from the header, never serialised in the nine
  tuning bytes; `Tuning::default()` is 9.
- `docs/impl-batch*.md` in the individual branches contain the per-item verdicts. Two
  claims there should be read with the fix above in mind: batch 2's and batch 5's
  "v8 still decodes" checks were self-referential.
- Batch 3 contributes only R21 (mixer skips zero inputs); everything else in that batch
  was rejected for Kodak regressions or failed estimates.

## Reproduce

```sh
cd ../paqi-integration
cargo build --release
cargo test --release
for f in bench/synth/g{1,2,3}/*.png; do
  ./target/release/paqi compress "$f" -o /tmp/x.paq --compare-png --verify
done
```
