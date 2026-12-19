# Batch 4 implementation report

Branch: `impl/batch4` (from `b559ffac940532da7b646d0e6d3e7d18b790c18f`)
Accepted: 1 of 10 (R37). All measurements are byte counts from
`target/release/paqi` at level 3 with `--verify`; every file verified bit exact.

* T15 = default colour (YCoCg-R) on the 15-image adversarial set.
* T15_NONE = same set with `--color none` (the "raw" baseline used by the item
  estimates).
* K4 = kodim05/15/19/23 default colour.

Baseline: T15 1,672,815 · T15_NONE 758,015 · K4 1,526,676.

## Items

Deltas are against the accepted state immediately before the item (baseline for
R31–R37, R37 for R38–R40). Negative is an improvement.

| ID | title | status | adv after | Kodak after | adv Δ | Kodak Δ | notes |
|---|---|---|---:|---:|---:|---:|---|
| R31 | Horizontal registration expert/context | reverted | 1,689,935 | 1,596,507 | +17,120 | +69,831 | T15_NONE only −117 B (required ≥9,000); Kodak regression |
| R32 | Vertical registration expert/context | reverted | 1,681,250 | 1,574,630 | +8,435 | +47,954 | T15_NONE only −137 B (required ≥4,500); Kodak regression |
| R33 | Cross-channel bias-MED expert | reverted | 1,671,116 | 1,525,093 | −1,699 | −1,583 | T15_NONE −53 B (required ≥4,500) |
| R34 | Quadratic horizontal expert | reverted | 1,670,847 | 1,524,906 | −1,968 | −1,770 | T15_NONE −1,961 B (required ≥3,000) |
| R35 | Quadratic vertical expert | reverted | 1,669,786 | 1,524,953 | −3,029 | −1,723 | T15_NONE −2,640 B (required ≥3,500) |
| R36 | Paeth expert | reverted | 1,672,771 | 1,526,888 | −44 | +212 | T15_NONE −5 B; Kodak regression |
| **R37** | **Predictor mismatch rescue** | **accepted** | **1,623,002** | **1,491,185** | **−49,813** | **−35,491** | T15_NONE −18,296 B; all gates passed |
| R38 | Four-pixel lag experts | reverted | 1,619,565 | 1,491,287 | −3,437 | +102 | T15_NONE −1,429 B (required ≥2,000); Kodak +102 |
| R39 | Gradient-weighted L/U expert | reverted | 1,622,038 | 1,491,086 | −964 | −99 | T15_NONE −1,332 B (required ≥2,000) |
| R40 | Online row-bias expert | reverted | 1,623,029 | 1,491,452 | +27 | +267 | T15_NONE +27 B; far below estimate |

R38–R40 were measured on top of the accepted R37, so their absolute totals
differ from the pre-R37 rows.

## Final totals

| set | baseline | final | Δ | saving |
|---|---:|---:|---:|---:|
| T15 (default) | 1,672,815 | **1,623,002** | −49,813 | **2.98 %** |
| T15_NONE (raw) | 758,015 | 739,719 | −18,296 | 2.41 % |
| K4 | 1,526,676 | **1,491,185** | −35,491 | 2.32 % |

Per-file T15_NONE after R37: 49,865 / 58,802 / 43,462 / 100,185 / 95,206 /
47,213 / 27,322 / 42,662 / 49,835 / 29,231 / 53,975 / 24,813 / 57,381 /
19,281 / 40,486.

## What changed

`src/model.rs`

* `Tuning::format_version: u8` (derived, never serialized). `Default`/`level`
  set 9; `Tuning::from_bytes` sets 8 and `parse_header` overwrites it.
* `PredExpert` gains a 12-bit / limit-31 `rescue` table. When the known prefix
  no longer matches the proposal, `predict` returns the table's direct
  probability of a 1 (hash of proposal byte and actual prefix); `update`
  trains exactly that slot. While the prefix matches, the existing `conf`
  path is unchanged and `rescue` is not updated. Disabled for version 8.
* Mixer input count is now selected from `format_version`
  (`N_PRED_EXPERTS_V8 = 17` for v8), so old streams keep their original
  network shape.

`src/codec.rs`

* `VERSION = 9`; `parse_header` accepts 8..=9 and stamps the parsed version
  into `Tuning`.

No header fields were added, so the v8 layout is unchanged. A v8 stream
produced by the base binary decodes bit-exactly with this build (checked on
`sphere_anaglyph`, CRC-verified; base encode 19,906 B).

Tests: `cargo fmt --check`, `cargo test --release` (48 tests) and
`cargo clippy --release --all-targets -- -D warnings` all pass. New unit tests
cover rescue activation at every bit position, the disabled v8 path, and the
unchanged confidence path.

## Cost

5 agents shared the machine during measurement (load average 39–45), so timing
is noisy; bytes are deterministic. Interleaved A/B, 5 runs each, kodim05
encode median: base 8.85 s vs final 8.83 s (individual runs 6.4–13.3 s).
Peak RSS on kodim05: base 170.1 MiB vs final 169.1 MiB measured. The rescue
tables add exactly 17 × 16 KiB = 272 KiB (0.266 MiB) of deterministic
allocation; the measured difference is inside run-to-run noise.

## Merge notes

* R37 touches only `Tuning`, `PredExpert`, `Model::{new_with,predict}` and the
  then-unused expert slots. `N_PRED_EXPERTS` is still 17, so other batches that
  add experts can keep their numbering; reconcile the final count and rerun the
  v8 path check after merging.
* Several batches may add the same `format_version` plumbing. Keep one copy;
  the important invariants are `VERSION = 9`, accept 8..=9 in `parse_header`,
  and derive `Tuning::format_version` from `data[5]`.
* R38–R40 were rejected but close in places (R38 default −3,437 B, R39 raw
  −1,332 B). They are not in the tree and can be retuned independently.
