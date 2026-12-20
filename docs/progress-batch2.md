# Round 7 batch 2 progress (implementer #2)

Baseline at 8a43eb2: adv15=1,342,280 ctl5=384,725 KodakK4=1,514,643; kodim05 ~33.29G instr, ceiling 33,930,094,955.

- Shim: v16 compatibility shim committed (`c6e019e`), frozen v15 fixture added; v15 payload semantics unchanged.
- R18 REVERTED adv=1341735 ctl=384726 kodak=1514642 instr=n/a; adversarial -545 (good) but controls +1 B violates no-regression gate; x=0 insertion folded into R11.
- R11 ACCEPTED adv=1331422 ctl=384682 kodak=1514629 instr=33.3288G; persistent per-(x,c) column partner dist/support (seed via v33 tag incl x=0, +1/-1 sat 0..15, replace at zero); cached U+V(x-p,y) offers slot 33 through triple misses at support>=5; tag-hit base offers/cert unchanged. Adv -10,858 (sparse_impulse_v3 -1817, sparse_two_channels -1660, impulse_diag_offsets -3972, sparse_blocks -1632; tile_multi_shear +517/mixed_axis_blocks +630 tradeoff). Ctl -43, Kodak -14.
- R13 ACCEPTED adv=1310824 ctl=384619 kodak=1514629 instr=33.3548G; at c=1 use R11 certified channel-0 partner p to reconstruct raw R: pred G = R_up(x)+R(x-p,y)-R_up(x-p)-A_now using completed pixels; separate SourceCert13 window (>=13 hits, >=4 MED) competes for slot26 vs existing candidate on rolling hits, ties incumbent. Adv -31,456 vs base (-20,598 over R11; sparse_impulse_v3 -7543, sparse_two_channels -7588, impulse_diag_offsets -9568, sparse_blocks -7309). Ctl -106, Kodak -14.
