# Batch 5 progress

R41 ACCEPTED adv=1,670,266 kodak=1,526,676
R42 REVERTED adv=1,670,123 kodak=1,526,676 (raw gain 9 B, estimate 6,000)
R43 REVERTED adv=1,669,661 kodak=1,526,382 (adv gain 605 B, estimate 3,000)
R44 ACCEPTED adv=1,670,318 kodak=1,526,853 (hash change, +0.012% inside 0.05% bound)
R45 REVERTED adv=1,670,318 kodak=1,526,853 (premise: stored candidates are always >= hash_len, so pos 0 never occurs; no-op)
R46 REVERTED adv=1,665,708 kodak=1,527,264 (adv -4,610 but Kodak +411)
R47 REVERTED adv=1,670,638 kodak=1,527,107 (adv +320, worse)
R48 REVERTED adv=1,670,309 kodak=1,526,774 (adv gain 9 B, estimate 2,000)
R49 ACCEPTED adv=1,670,318 kodak=1,526,853 (L3 exact; L1/L2 RSS -16.8/-16.3 MiB, L1/L2 ratios improved)
R50 ACCEPTED adv=1,670,318 kodak=1,526,853 (all totals byte-exact)
