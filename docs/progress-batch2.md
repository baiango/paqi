# Round 9 batch 2 progress (implementer #2)

Baseline at d89eb56: adv15=993,702 ctl5=384,799 KodakK4=1,514,188; kodim05 ~32.83G instr, ceiling 33,930,094,955; peak RSS ~99MB.

- Format shim: VERSION/CURRENT_FORMAT_VERSION 18, header_version >=18 zero-feature -> 18; frozen v17 fixture (tests/data/fixtures/v17.paq) decode+re-encode test; v18 feature bits 0.
- R11 ACCEPTED adv=717562 ctl=384799 kodak=1514188 instr=33.0646G (max of 3 runs); rotated gradient T and column offset C per stored lane, row-zero 8-step low3 phase index in 4096 tagged 2-way buckets with ambiguity marker, unique s frozen at x=9, commit only completed unique rows; exact vote per lane x%4==0/interior last-32 mask armed >=30 hits and >=MED+4, +-1280 within prefix. Adv -276,140 B (>= half estimate -55,000); lut_cycle_mixed 35412->6166, palette_ramp_blocks 37657->6235, latin_perm_v2 35318->6264, global_xor_grid 39441->5723, diag_lattice_ramp 38045->6251, nested_blocks_2d 80366->21083, multiscale_tiles_v2 60404->28428, xor_lut_field 36181->6304; controls 0, Kodak 0. Speed ~+0.2G (+0.6%, under ceiling). RSS ~100.9MB (+2MB).
