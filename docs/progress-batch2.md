# Round 8 batch 2 progress (implementer #2)

Baseline at 3268f2c: adv15=918,087 ctl5=383,886 KodakK4=1,514,567; kodim05 ~31.34G instr, ceiling 33,930,094,955.

- Shim: v17 compatibility shim (VERSION/CURRENT_FORMAT_VERSION 17, header_version v17 zero-header case before v16, v16 fixtures decode/re-encode, unknown upper version 18).
- R11 ACCEPTED adv=872436 ctl=383886 kodak=1514535 instr=31.495G; joint vertical residue recurrence: per-column rolling six stored-lane V triples packed mod16 into 72-bit key, x-tagged 32768x2-way table age 1..128, lock q after two equal nominations, predict U+V[y-q] in slot32 per lane at >=7/8 exact hits, retain lock through full-byte misses, unlock on 2/8 joint residue misses. Adv -45,651 B (>= half estimate -14,250); column_period_switch_short 36636->20381, sparse_diagonal_blocks 61405->55220, sparse_rb_ramp 20849->15209, sparse_impulse_palette 42624->36515, sparse_multiscale 46856->40741, sparse_prime_gaps 51241->45894; controls 0, Kodak -32 B. Speed +0.154G (+0.49%; under ceiling). Peak RSS ~98.4-100.4MB, footprint ~97.5-99.5MB.
