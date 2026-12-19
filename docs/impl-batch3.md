# paqi implementation batch 3 — report (round 2)

Worktree `../paqi-r2-3`, branch `r2/batch3`, base `cec4daa68f771d2847356b3fb90e388a05b20662`.
All measurements ran in this worktree with the release binary and `--verify`
(all 24 files print `verify ok, bit exact`).

## Outcome

**Accepted: 4 of 10 — R04, R07, R29, R46.**
Final state: adversarial 15 **76,138 B** (frozen 1,222,191; −93.77 %),
controls **319,240 B** (unchanged), Kodak **1,488,788 B** (unchanged),
kodim05 encode-only **32,260,200,706** retired instructions (below the
32,346,238,137 frozen baseline and far below the 35,580,861,950 ceiling).

The other six items were implemented and measured (all bit-exact, controls
and Kodak byte-identical when armed/off), then reverted per the batch
protocol because their incremental drops on this standalone base were below
half the listed estimate: the accepted local R04/R07 spatial+periodic
prerequisite already predicts the exact repeated rows, leaving only seed
rows for most later refinements.

| ID | title | status | adv after | ctl after | kodak after | instr | notes |
|---|---|---|---:|---:|---:|---:|---|
| R04 | Interleaved filtered raw streams | ACCEPTED | 98,011 | 319,240 | 1,488,788 | 32,254,891,310 | −1,124,180 adv (−91.98 %); includes local v10 header + minimal R02/R06/R50 spatial selection overlap; interleaved variant chosen by prefix score |
| R07 | Direct periodic match candidate | ACCEPTED | 78,589 | 319,240 | 1,488,788 | 32,245,487,452 | −19,422 adv (−19.82 %); stored-layout lag, longer confirmed history wins, ties periodic |
| R08 | Horizontal DC-normalized match | REVERTED | 78,589 | 319,240 | 1,488,788 | — | measured 76,503 (−2,086; gate −390,000); normalized match largely overlapped by local R04/R07 spatial+periodic |
| R11 | Rescue after coded-prefix divergence | REVERTED | 78,589 | 319,240 | 1,488,788 | — | measured 78,933 (+344; gate −4,000); exact periodic rows leave almost no prefix divergence |
| R12 | Four-byte hashes on filtered streams | REVERTED | 78,589 | 319,240 | 1,488,788 | — | measured 77,895 (−694, H0<4 arming) / 77,444 (−1,145, all spatial); gate −2,000; also needs an entropy proxy outside the v10 contract |
| R26 | Residual-run context | REVERTED | 78,589 | 319,240 | 1,488,788 | — | measured 78,279 (−310; gate −2,000); contexts mostly see Q seed rows |
| R29 | Two-value indirect entries | ACCEPTED | 76,138 | 319,240 | 1,488,788 | 32,276,255,298 | −2,451 adv (−3.12 %); feature bit 6 lazy u64 two-entry table |
| R32 | Stable periodic counter limits | REVERTED | 76,138 | 319,240 | 1,488,788 | — | limit63 output-identical for current indirect sm (shift cap); minimal slot17 phase context measured 75,578 (−560; gate −2,500) |
| R33 | Direct filtered `(L,U)` index | REVERTED | 76,138 | 319,240 | 1,488,788 | — | measured 76,134 (−4; gate −4,000); R07 predicts repeated rows directly |
| R46 | Rolling match window | ACCEPTED | 76,138 | 319,240 | 1,488,788 | 32,260,200,706 | 0 B change, all `.paq` byte-identical; speed −0.02…−0.05 % instructions |

## Final per-file adversarial result

| file | frozen B | final B | delta |
|---|---:|---:|---:|
| `rowbase_walk.png` | 105,572 | 5,996 | −99,576 |
| `nlc_perm.png` | 113,755 | 5,877 | −107,878 |
| `colbase_walk.png` | 70,699 | 5,436 | −65,263 |
| `palette_walk.png` | 22,197 | 1,704 | −20,493 |
| `rowbase_tie.png` | 30,280 | 1,592 | −28,688 |
| `strata_q5.png` | 68,587 | 4,017 | −64,570 |
| `strata_q7_col.png` | 141,370 | 5,477 | −135,893 |
| `strata_q11_diag.png` | 102,397 | 6,571 | −95,826 |
| `strata_perm.png` | 62,210 | 6,903 | −55,307 |
| `strata_quant.png` | 26,750 | 3,629 | −23,121 |
| `column_strata.png` | 107,364 | 6,418 | −100,946 |
| `strata_q8_dual.png` | 105,513 | 5,583 | −99,930 |
| `strata_q13_micro.png` | 69,937 | 5,901 | −64,036 |
| `strata_quant8.png` | 15,990 | 2,645 | −13,345 |
| `strata_lut3.png` | 179,570 | 8,389 | −171,181 |
| **total** | **1,222,191** | **76,138** | **−1,146,053 (−93.77 %)** |

Header modes are v10 `features=1|64` (`spatial` 1 for 13 horizontal row
cases, `spatial` 2 for the 2 vertical column cases; `variant` bit 1 strong
period on all 15; bit 0 interleaved on `nlc_perm`, `palette_walk`,
`strata_perm`, `strata_lut3`). Controls and Kodak remain byte-identical v9
containers.

## Files / symbols changed

* `src/codec.rs`
  * `V10Header` (16-byte extension after the 9 tuning bytes), `Header.v10`,
    `header_version`, `write_header`/`parse_header` v10 read/write and full
    feature/spatial/period/variant/reserved validation; emit v9 when all v10
    fields are zero (legacy v8/v9 headers/payloads byte-identical).
  * Minimal local spatial prerequisite (overlap noted below):
    `conditional_entropy_interleaved`, `residual_repeat_score`,
    `PeriodStats`, `find_row_period`, `find_col_period`, `choose_interleaved`,
    `select_spatial`; `encode_auto` gates spatial and applies the 1 % layout
    guard and interleaved variant bit 0.
  * `encode_workspace`, `encode_payload`/`encode_stream`,
    `decode`/`decode_payload`/`decode_stream`: v10 feature dispatch,
    spatial forward/inverse around payload, legacy/v10 model monomorphisms.
  * Unit tests for spatial roundtrip, v10 header truncation/unknown/reserved
    rejection, and header layout bit matching coded order.
* `src/image.rs`
  * `spatial_forward_sub`, `spatial_inverse_sub`, `spatial_forward_up`,
    `spatial_inverse_up` (wrapping filtered residuals for feature bit 0).
* `src/model.rs`
  * `ModelConfig`, `N_MODELS_V10=22`, `N_PRED_EXPERTS_V10=24`,
    `N_INPUTS_V10=49`, `TABLE_BITS_V10`, `CURRENT_FORMAT_VERSION=10`,
    `Model::<NM,NP,NI>` const-generic layouts keeping legacy v8/v9 at
    20/17/40 and v10 at 22/24/49 (mixer init `65536/49`).
  * `Model::start_byte`: R07 periodic lag handoff to `MatchModel` using
    stored layout/channels/period; `indirect_on` enables feature bit 6 even
    at the fixed level-2 preset; `Model::new_with` v10 indirect-v2 allocation.
* `src/match_model.rs`
  * R07: `MatchModel::periodic_lag`, `begin_periodic`, independent hash and
    periodic candidates (`hlen`/`plen`), longer confirmed history wins, ties
    periodic, periodic pointer synchronized every byte.
  * R46: rolling `window: u64` updated in `end_byte`, `hash_window` for
    4/6/8-byte zero-padded little-endian avalanche, legacy FNV v8 path
    untouched; tests over 10,001-byte payloads and both small/large streams.
* `src/indirect.rs`
  * R29: `table_v2: Vec<u64>`, `new_v2`, `pack_v2`/`unpack_v2`, two
    `(value,count)` pairs + age bits, highest count / recency tie-break,
    saturation 255, shared confidence keyed by
    `(winner_count.min(15), per-bit agreement, bitpos)`; legacy 32-bit table
    path unchanged; unit tests for A,B alternation, saturation and ties.
* `tests/roundtrip.rs`
  * `unknown_container_version_is_rejected` now rejects versions 7 and 11
    (10 is valid v10).
* `docs/progress-batch3.md`
  * per-item progress/measurement log.

## Merge notes

* **Local prerequisite overlap:** this tree starts at `cec4daa` and does not
  contain the round-2 batch1/2 patches. R04 therefore carries a minimal local
  R01 v10 header, R02/R06 spatial detector, and R50 MDL guard (and R07 uses
  stored period/layout). At hand-merge with the real batch1/2 code, keep a
  single v10 header parser/selector; the `src/codec.rs` selection helpers and
  `src/image.rs` spatial functions are the overlap to reconcile. R08's
  normalized-match estimate is largely absorbed by this prerequisite on the
  standalone adversarial set.
* **v8/v9 compatibility:** all v8/v9 decode/encode paths keep the original
  header layout, 20/17/40 model monomorphization, hashes, tables, and
  probabilities; controls and all four Kodak files are byte-identical v9
  containers to the base commit.
* **R29 feature arming:** the local selector sets feature bit 6 alongside
  spatial bit 0; the u64 table is allocated only when bit 6 is stored. The
  confidence index uses per-bit agreement of the two stored values for the
  `agreement_of_two_values` dimension (deterministic encoder/decoder).
* **Reverted items:** R08, R11, R12, R26, R32, R33 are not in the branch;
  their measured standalone-base results are recorded above. With the full
  prerequisite stack they may show larger gains, but all had to pass the
  half-estimate gate against this branch's state per protocol.
* **Performance/memory:** final `kodim05` encode-only 32,260,200,706 retired
  instructions (frozen 32.35G baseline, −0.27 %; ceiling 35.58G), peak RSS
  ~128.4 MB (v10 model layout), controls/Kodak paths unchanged in work done.
