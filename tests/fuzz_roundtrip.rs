use paqi::codec::{self, EncodeOptions};
use paqi::image::ColorMode;
use paqi::model::Tuning;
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
fn randomised_roundtrips() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let colours = [
        ColorMode::Auto,
        ColorMode::None,
        ColorMode::Diff,
        ColorMode::Zigzag,
        ColorMode::YCoCg,
        ColorMode::Best,
    ];
    for case in 0..80 {
        let w = 1 + rng.below(36) as u32;
        let h = 1 + rng.below(36) as u32;
        let channels = 1 + rng.below(4) as u8;
        let bits = if rng.below(2) == 0 { 8 } else { 16 };
        let modulus = if bits == 8 { 256 } else { 65536 };
        // Mix of random, flat and smooth content.
        let style = rng.below(3);
        let mut samples = Vec::with_capacity(w as usize * h as usize * channels as usize);
        for y in 0..h as usize {
            for x in 0..w as usize {
                for c in 0..channels as usize {
                    let v = match style {
                        0 => rng.below(modulus),
                        1 => (x * 7 + y * 3 + c * 40) as u64 % modulus,
                        _ => ((x + y * 2) as u64 * 5 + rng.below(3)) % modulus,
                    };
                    samples.push(v as u16);
                }
            }
        }
        let img = ImageData {
            width: w,
            height: h,
            channels,
            bits,
            samples,
        };
        let color = colours[rng.below(4) as usize];
        let level = 1 + rng.below(3) as u8;
        let tuning = Tuning::level(level);
        let coded = codec::encode_with(&img, EncodeOptions { color }, "png", tuning)
            .unwrap_or_else(|e| panic!("case {case}: encode failed: {e}"));
        let (back, header) =
            codec::decode(&coded).unwrap_or_else(|e| panic!("case {case}: decode failed: {e}"));
        assert_eq!(
            back, img,
            "case {case}: {w}x{h} ch={channels} bits={bits} {color:?} level={level}"
        );
        if color == ColorMode::Best && channels >= 3 {
            assert!(
                matches!(header.color, ColorMode::Diff | ColorMode::YCoCg),
                "case {case}: best mode stored {:?}",
                header.color
            );
        } else if color == ColorMode::Auto && channels >= 3 && bits == 8 {
            // The conditional-entropy choice may keep raw, Diff or YCoCg.
            assert!(
                matches!(
                    header.color,
                    ColorMode::None | ColorMode::Diff | ColorMode::YCoCg | ColorMode::AlignedYCoCg
                ),
                "case {case}: auto mode stored {:?}",
                header.color
            );
        } else {
            assert_eq!(header.color, color.resolved(channels, bits), "case {case}");
        }
        assert_eq!(header.tuning.model_mask, tuning.model_mask);
    }
}
