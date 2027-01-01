#![cfg(all(feature = "encoder", feature = "decoder"))]

use paqi::codec::{self, EncodeOptions};
use paqi::ImageData;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

#[test]
fn randomised_flat_top5_roundtrips() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    for case in 0..120 {
        let w = 2 + rng.below(42) as u32;
        let h = 2 + rng.below(42) as u32;
        let channels = if rng.below(2) == 0 { 3 } else { 4 };
        let style = rng.below(3);
        let mut samples = Vec::with_capacity(w as usize * h as usize * channels as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                for c in 0..channels as usize {
                    let v = match style {
                        0 => rng.below(256),
                        1 => (x * 7 + y * 3 + c * 40) as u64 % 256,
                        _ => ((x + y * 2) as u64 * 5 + rng.below(3)) % 256,
                    };
                    samples.push(v as u16);
                }
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels,
            bits: 8,
            samples,
        };
        let coded = codec::encode(&img, EncodeOptions::default(), "png")
            .unwrap_or_else(|e| panic!("case {case}: encode failed: {e}"));
        let (back, header) =
            codec::decode(&coded).unwrap_or_else(|e| panic!("case {case}: decode failed: {e}"));
        assert_eq!(
            back, img,
            "case {case}: {w}x{h} ch={channels}"
        );
        if header.kind == 8 {
            assert_eq!(header.flat_mode, codec::CURRENT_FLAT_MODE);
            assert!(matches!(
                header.color,
                paqi::ColorMode::Diff
                    | paqi::ColorMode::DiffAlt
                    | paqi::ColorMode::RawBGR
                    | paqi::ColorMode::DiffRB
                    | paqi::ColorMode::RawBRG
                    | paqi::ColorMode::MixBGR
                    | paqi::ColorMode::DiffBR
                    | paqi::ColorMode::DiffRBAlt
                    | paqi::ColorMode::DiffGFirst
                    | paqi::ColorMode::DiffRHybrid
                    | paqi::ColorMode::DiffRBFlipG
                    | paqi::ColorMode::DiffRBFlipR
                    | paqi::ColorMode::MixGR
                    | paqi::ColorMode::DiffRCenter
                    | paqi::ColorMode::DiffGFlipB
                    | paqi::ColorMode::DiffAltFlipG
            ));
        }
    }
}
