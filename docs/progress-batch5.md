# Round 9 batch 5 progress

Baseline at d89eb56: adv15=993,702 B; controls=384,799 B; Kodak K4=1,514,188 B; kodim05 ~32.87G instructions (ceiling 33.930G).

- R41 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr=32.73G (byte-identical; -0.43%)
- R42 REVERTED (no gain): 24 files byte-identical but paired instruction measurements vs R41 were consistently ~+35..49M; reverted per gate.
- R43 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~32.71G (byte-identical; paired -25M vs R41)
- R44 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~32.40G (byte-identical; -350M vs R43; live-end loop rounded up to 4-lane boundary, bias separate)
- R45 REVERTED (regression): four-lane chunks defeated LLVM's existing NEON vectorization; 24 files byte-identical but paired instruction count ~+1.85G (~+5.7%), far over gate.
- R46 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~32.11G (byte-identical; -300M vs R44f; kept original update_premasked untouched, added precomputed-target helper for batched loop)
- R47 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~32.04G (byte-identical; -70M vs R46d; packed u16 expert update descriptor, legacy fields kept for v8/predict tests)
- R48 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~32.02G (byte-identical; ~-25M vs R47; cached match calibration base at final latch)
- R49 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~31.98G (byte-identical; ~-40M vs R48; packed one-byte update descriptors for r19/raw-low)
- R50 ACCEPTED adv=993702 ctl=384799 kodak=1514188 instr~31.95G (byte-identical; ~-25M vs R49; cached mixer gate and bias input once per byte)
