use paqi::codec::{self, EncodeOptions};
use paqi::image::{
    color_forward, color_forward_aligned, color_inverse, color_inverse_aligned,
    find_horizontal_shift, rotate_plane_horizontal, ColorMode,
};
use paqi::model::Tuning;
use paqi::ImageData;

fn make_image(
    w: u32,
    h: u32,
    channels: u8,
    bits: u8,
    mut f: impl FnMut(usize, usize, usize) -> u16,
) -> ImageData {
    let mut samples = Vec::with_capacity(w as usize * h as usize * channels as usize);
    for y in 0..h as usize {
        for x in 0..w as usize {
            for c in 0..channels as usize {
                samples.push(f(x, y, c));
            }
        }
    }
    ImageData {
        width: w,
        height: h,
        channels,
        bits,
        samples,
    }
}

fn pseudo(seed: &mut u64) -> u32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 33) as u32
}

fn roundtrip(img: &ImageData, color: ColorMode) -> Vec<u8> {
    let coded = codec::encode(img, EncodeOptions { color }, "png").expect("encode");
    let (back, header) = codec::decode(&coded).expect("decode");
    assert_eq!(header.width, img.width);
    assert_eq!(header.height, img.height);
    assert_eq!(header.channels, img.channels);
    assert_eq!(header.bits, img.bits);
    assert_eq!(&back, img, "decoded image differs");
    coded
}

#[test]
fn single_pixel_all_formats() {
    for &channels in &[1u8, 2, 3, 4] {
        for &bits in &[8u8, 16] {
            let modulus = if bits == 8 { 256u32 } else { 65536 };
            let img = make_image(1, 1, channels, bits, |_, _, c| {
                ((c as u32 * 1234 + 7) % modulus) as u16
            });
            roundtrip(&img, ColorMode::Auto);
        }
    }
}

#[test]
fn random_noise_roundtrip() {
    let mut seed = 7u64;
    for &(w, h) in &[(1u32, 17u32), (17, 1), (3, 5), (33, 21), (64, 64)] {
        for &channels in &[1u8, 3, 4] {
            for &bits in &[8u8, 16] {
                let modulus = if bits == 8 { 256u32 } else { 65536 };
                let img = make_image(w, h, channels, bits, |_, _, _| {
                    (pseudo(&mut seed) % modulus) as u16
                });
                roundtrip(&img, ColorMode::Auto);
            }
        }
    }
}

#[test]
fn smooth_gradient_roundtrip() {
    let img = make_image(100, 80, 3, 8, |x, y, c| {
        (((x * 2 + y + c * 30) * 3) % 256) as u16
    });
    let coded = roundtrip(&img, ColorMode::Auto);
    assert!(
        coded.len() < img.samples.len(),
        "gradient should compress ({})",
        coded.len()
    );
}

#[test]
fn colour_transforms_are_reversible() {
    let mut seed = 99u64;
    for &bits in &[8u8, 16] {
        let modulus = if bits == 8 { 256u32 } else { 65536 };
        let img = make_image(31, 17, 3, bits, |_, _, _| {
            (pseudo(&mut seed) % modulus) as u16
        });
        for mode in [ColorMode::Diff, ColorMode::Zigzag, ColorMode::YCoCg] {
            let mut t = img.clone();
            color_forward(&mut t, mode);
            let mut back = t.clone();
            color_inverse(&mut back, mode);
            assert_eq!(back, img, "mode {mode:?} bits {bits}");
        }
    }
}

#[test]
fn all_colour_modes_roundtrip() {
    let mut seed = 3u64;
    let img = make_image(19, 23, 3, 8, |_, _, _| (pseudo(&mut seed) & 0xff) as u16);
    for mode in [
        ColorMode::Auto,
        ColorMode::None,
        ColorMode::Diff,
        ColorMode::Zigzag,
        ColorMode::YCoCg,
        ColorMode::Best,
    ] {
        let coded = roundtrip(&img, mode);
        assert!(!coded.is_empty());
    }
}

#[test]
fn zigzag_helps_smooth_colour() {
    let img = make_image(96, 96, 3, 8, |x, y, c| {
        let base = (x + y) as u16;
        match c {
            0 => base,
            1 => (base + 3).min(255),
            _ => (base + 7).min(255),
        }
    });
    let zz = roundtrip(&img, ColorMode::Zigzag);
    let plain = roundtrip(&img, ColorMode::None);
    assert!(
        zz.len() < plain.len(),
        "zigzag {} vs plain {}",
        zz.len(),
        plain.len()
    );
}

#[test]
fn transparent_alpha_roundtrip() {
    let img = make_image(40, 40, 4, 8, |x, y, c| {
        if c == 3 {
            ((x * y) % 256) as u16
        } else {
            ((x + y * 7) % 256) as u16
        }
    });
    roundtrip(&img, ColorMode::Auto);
}

#[test]
fn uniform_image_is_tiny() {
    let img = make_image(200, 200, 3, 8, |_, _, _| 42);
    let coded = roundtrip(&img, ColorMode::Auto);
    assert!(
        coded.len() < 2000,
        "flat image should be tiny, got {}",
        coded.len()
    );
}

#[test]
fn header_is_readable_without_full_decode() {
    let img = make_image(5, 6, 3, 8, |x, y, c| (x + y + c) as u16);
    let coded = codec::encode(&img, EncodeOptions::default(), "bmp").unwrap();
    let h = codec::read_header(&coded).unwrap();
    assert_eq!((h.width, h.height), (5, 6));
    assert_eq!((h.channels, h.bits), (3, 8));
    assert_eq!(h.suggest_ext, "bmp");
    assert_eq!(h.color, ColorMode::Diff);
}

#[test]
fn corrupt_data_is_rejected() {
    let img = make_image(20, 20, 1, 8, |x, y, _| ((x * 3 + y) % 256) as u16);
    let mut coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    let mid = coded.len() / 2;
    coded[mid] ^= 0x5a;
    let err = codec::decode(&coded).unwrap_err();
    assert!(err.contains("checksum"), "unexpected error: {err}");
}

#[test]
fn effort_levels_roundtrip() {
    let img = make_image(41, 33, 3, 8, |x, y, c| {
        ((x * 5 + y * 11 + c * 70) % 256) as u16
    });
    for level in 1..=3u8 {
        let tuning = Tuning::level(level);
        let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
        let (back, header) = codec::decode(&coded).unwrap();
        assert_eq!(back, img, "level {level}");
        assert_eq!(header.tuning.model_mask, tuning.model_mask, "level {level}");
    }
}

#[test]
fn predictor_experts_roundtrip() {
    let img = make_image(37, 29, 3, 8, |x, y, c| {
        ((x * 3 + y * 7 + c * 41) % 256) as u16
    });
    for pred_experts in [false, true] {
        let tuning = Tuning {
            pred_experts,
            ..Tuning::default()
        };
        let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
        let (back, header) = codec::decode(&coded).unwrap();
        assert_eq!(back, img);
        assert_eq!(header.tuning.pred_experts, pred_experts);
    }
}

#[test]
fn indirect_toggle_roundtrip() {
    let img = make_image(37, 29, 3, 8, |x, y, c| {
        ((x * 5 + y * 13 + c * 61) % 256) as u16
    });
    for use_indirect in [false, true] {
        let tuning = Tuning {
            use_indirect,
            ..Tuning::default()
        };
        let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
        let (back, header) = codec::decode(&coded).unwrap();
        assert_eq!(back, img);
        assert_eq!(header.tuning.use_indirect, use_indirect);
    }
}

#[test]
fn fast_levels_skip_the_indirect_model() {
    for level in 1..=3u8 {
        let tuning = Tuning::level(level);
        assert_eq!(tuning.use_indirect, level >= 3, "level {level}");
    }
    // A level-1 stream decodes without allocating the model's table.
    let img = make_image(24, 24, 3, 8, |x, y, c| ((x ^ y ^ c) % 256) as u16);
    let coded =
        codec::encode_with(&img, EncodeOptions::default(), "png", Tuning::level(1)).unwrap();
    let (back, header) = codec::decode(&coded).unwrap();
    assert_eq!(back, img);
    assert!(!header.tuning.use_indirect);
}

#[test]
fn version_eight_streams_decode_on_the_legacy_path() {
    let img = make_image(23, 17, 3, 8, |x, y, c| {
        ((x * 7 + y * 3 + c * 29) % 256) as u16
    });
    // Encode with the legacy model semantics, then label the container 8, as a
    // v8 encoder would have written it.
    let legacy = Tuning {
        format_version: 8,
        ..Tuning::default()
    };
    let mut coded = codec::encode_with(&img, EncodeOptions::default(), "png", legacy).unwrap();
    coded[5] = 8;
    let (back, header) = codec::decode(&coded).unwrap();
    assert_eq!(back, img);
    assert_eq!(header.tuning.format_version, 8);

    let current = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    assert_eq!(current[5], 19);
    assert_ne!(
        current, coded,
        "current model semantics must change the payload"
    );
}

#[test]
fn invalid_model_header_is_rejected() {
    let img = make_image(8, 8, 1, 8, |x, y, _| (x + y) as u16);
    let mut coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    coded[21] = 0; // invalid count limit
    let err = codec::decode(&coded).unwrap_err();
    assert!(err.contains("invalid model"), "unexpected error: {err}");
}

#[test]
fn channel_planar_roundtrip_small() {
    for &channels in &[1u8, 2, 3, 4] {
        for w in 1..=9u32 {
            for h in 1..=9u32 {
                let img = make_image(w, h, channels, 8, |x, y, c| {
                    ((x * 31 + y * 17 + c * 97 + 13) % 256) as u16
                });
                let coded = codec::encode(
                    &img,
                    EncodeOptions {
                        color: ColorMode::None,
                    },
                    "png",
                )
                .unwrap();
                let (back, header) = codec::decode(&coded).unwrap();
                assert_eq!(back, img, "{w}x{h} ch={channels}");
                assert!(
                    header.channel_planar,
                    "{w}x{h} ch={channels}: expected channel-planar layout"
                );
            }
        }
    }
}

#[test]
fn legacy_version_8_roundtrip() {
    // Version 8 containers must still decode with their legacy model paths.
    let img = make_image(37, 21, 3, 8, |x, y, c| {
        ((x * 7 + y * 3 + c * 50) % 256) as u16
    });
    for color in [ColorMode::None, ColorMode::Diff, ColorMode::YCoCg] {
        let tuning = Tuning {
            format_version: 8,
            ..Tuning::default()
        };
        let coded = codec::encode_with(&img, EncodeOptions { color }, "png", tuning).unwrap();
        assert_eq!(coded[5], 8, "legacy container version");
        let (back, header) = codec::decode(&coded).unwrap();
        assert_eq!(back, img, "legacy decode differs ({color:?})");
        assert_eq!(header.tuning.format_version, 8);
    }
}

#[test]
fn fuzz_small_sizes_channels_and_modes() {
    // Deterministic sweep: every width/height 1..9, 1..4 channels, all colour
    // modes, alternating structured and pseudo-random samples.
    let modes = [
        ColorMode::Auto,
        ColorMode::None,
        ColorMode::Diff,
        ColorMode::Zigzag,
        ColorMode::YCoCg,
        ColorMode::Best,
    ];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    for &bits in &[8u8, 16] {
        let modulus = if bits == 8 { 256u32 } else { 65536 };
        let sizes: Vec<(u32, u32)> = if bits == 8 {
            (1..=9).flat_map(|h| (1..=9).map(move |w| (w, h))).collect()
        } else {
            vec![(1, 1), (2, 3), (5, 4), (9, 9)]
        };
        for &(w, h) in &sizes {
            for channels in 1..=4u8 {
                for (mi, &mode) in modes.iter().enumerate() {
                    let structured =
                        (w as usize + h as usize + channels as usize + mi).is_multiple_of(2);
                    let s = &mut seed;
                    let img = make_image(w, h, channels, bits, |x, y, c| {
                        if structured {
                            ((x * 13 + y * 29 + c * 67 + (x * y % 7) * 11) as u32 % modulus) as u16
                        } else {
                            (pseudo(s) % modulus) as u16
                        }
                    });
                    roundtrip(&img, mode);
                }
            }
        }
    }
}

#[test]
fn channel_planar_prefixes_decode_without_reading_ahead() {
    // Every payload prefix must decode from already available bytes only; the
    // coder zero-fills. A panic or out-of-bounds read here would mean the
    // decoder depends on bytes (or planes) it has not produced yet.
    let img = make_image(32, 24, 3, 8, |x, y, c| {
        ((x * 5 + y * 7 + c * 61) % 256) as u16
    });
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    // Non-planar header: 31 fixed bytes + extension string.
    let start = (31 + coded[30] as usize).min(coded.len());
    for end in start..=coded.len() {
        let _ = codec::decode(&coded[..end]);
    }
}

#[test]
fn version_8_headers_still_decode() {
    let img = make_image(16, 13, 3, 8, |x, y, c| {
        ((x * 9 + y * 3 + c * 71) % 256) as u16
    });
    // Encode as a genuine v8 stream: v9 changes model semantics, so a v9
    // payload with only the version byte rewritten is not a valid v8 file.
    let tuning = Tuning {
        format_version: 8,
        ..Tuning::default()
    };
    let coded = codec::encode_with(
        &img,
        EncodeOptions {
            color: ColorMode::YCoCg,
        },
        "png",
        tuning,
    )
    .unwrap();
    assert_eq!(coded[5], 8);
    let (back, header) = codec::decode(&coded).unwrap();
    assert_eq!(back, img);
    assert!(!header.channel_planar);
    assert_eq!(header.tuning.format_version, 8);
    assert_eq!(header.suggest_ext, "png");
}

#[test]
fn horizontal_rotation_is_reversible() {
    for w in 1..=25u32 {
        for dx in -20..=20i32 {
            let img = make_image(w, 3, 3, 8, |x, y, c| {
                ((x * 37 + y * 11 + c * 53) % 256) as u16
            });
            let mut r = img.clone();
            for c in [0usize, 2] {
                rotate_plane_horizontal(&mut r, c, dx);
                rotate_plane_horizontal(&mut r, c, -dx);
            }
            assert_eq!(r, img, "width {w}, dx {dx}");
        }
    }
}

#[test]
fn aligned_colour_transform_is_reversible() {
    for (dx_r, dx_b) in [(-20i8, -18i8), (-4, 6), (0, 0), (20, -20)] {
        let img = make_image(31, 17, 3, 8, |x, y, c| {
            ((x * 7 + y * 3 + c * 90) % 256) as u16
        });
        let mut t = img.clone();
        color_forward_aligned(&mut t, dx_r, dx_b);
        color_inverse_aligned(&mut t, dx_r, dx_b);
        assert_eq!(t, img, "dx_r {dx_r}, dx_b {dx_b}");
    }
}

#[test]
fn shift_search_ties_are_deterministic() {
    // Constant planes give every candidate cost 0; the tie rule must pick 0.
    let flat = make_image(40, 8, 3, 8, |_, _, _| 77);
    assert_eq!(find_horizontal_shift(&flat, 0), 0);
    assert_eq!(find_horizontal_shift(&flat, 2), 0);
    // A width-1 image can only rotate by 0.
    let one = make_image(1, 5, 3, 8, |_, y, c| ((y * 7 + c * 3) % 256) as u16);
    assert_eq!(find_horizontal_shift(&one, 0), 0);
}

#[test]
fn default_encoding_never_selects_aligned_colour() {
    let w = 64usize;
    let base = |x: isize, y: usize| ((x.rem_euclid(w as isize) as usize * 3 + y * 5) % 200) as u16;
    let img = make_image(w as u32, 32, 3, 8, |x, y, c| match c {
        0 => base(x as isize + 4, y),
        1 => base(x as isize, y),
        _ => base(x as isize - 6, y),
    });
    assert_eq!(find_horizontal_shift(&img, 0), -4);
    assert_eq!(find_horizontal_shift(&img, 2), 6);
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    let h = codec::read_header(&coded).unwrap();
    assert_eq!(coded[5], 19);
    assert_eq!(h.color, ColorMode::Diff);
    assert_eq!(h.align, None);
    let (back, _) = codec::decode(&coded).unwrap();
    assert_eq!(back, img);
}

#[test]
fn malformed_layout_flags_are_rejected() {
    let img = make_image(8, 8, 3, 8, |x, y, c| ((x + y + c) % 256) as u16);
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    // Bit 7 and bit 6 are mutually exclusive.
    let mut both = coded.clone();
    both[6] |= 0xc0;
    assert!(codec::decode(&both).is_err());
    // Channel-planar only applies to raw streams.
    let mut yc = coded.clone();
    yc[6] = (yc[6] & !0x3f) | 0x40 | 4;
    assert!(codec::decode(&yc).is_err());
}
#[test]
fn unknown_container_version_is_rejected() {
    let img = make_image(8, 8, 1, 8, |x, y, _| (x * 3 + y) as u16);
    for v in [7u8, 20] {
        let mut coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
        coded[5] = v;
        let err = codec::decode(&coded).unwrap_err();
        assert!(err.contains("version"), "unexpected error: {err}");
    }
}

#[test]
fn frozen_v17_fixture_decodes_on_v17_path() {
    let img = make_image(24, 20, 3, 8, |x, y, c| {
        let idx = y * 24 + x;
        let mut seed = 0x51f1_2026u32;
        for _ in 0..=idx {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1013904223);
        }
        let n = ((seed >> 24) & 7) as u32;
        match c {
            0 => ((x as u32 * 9 + y as u32 * 3 + n) & 0xff) as u16,
            1 => ((x as u32 * 4 + y as u32 * 7 + (n >> 1)) & 0xff) as u16,
            _ => (((x ^ y) as u32 * 5 + n) & 0xff) as u16,
        }
    });
    let bytes = include_bytes!("data/fixtures/v17.paq");
    let (back, header) = codec::decode(bytes).unwrap();
    assert_eq!(header.tuning.format_version, 17);
    assert_eq!(back, img, "frozen v17 decode");
    let mut tuning = Tuning::level(2);
    tuning.format_version = 17;
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded, bytes, "frozen v17 re-encode");
}

#[test]
fn frozen_v16_fixture_decodes_on_v16_path() {
    let img = make_image(24, 20, 3, 8, |x, y, c| {
        let idx = y * 24 + x;
        let mut seed = 0x51f1_2026u32;
        for _ in 0..=idx {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1013904223);
        }
        let n = ((seed >> 24) & 7) as u32;
        match c {
            0 => ((x as u32 * 9 + y as u32 * 3 + n) & 0xff) as u16,
            1 => ((x as u32 * 4 + y as u32 * 7 + (n >> 1)) & 0xff) as u16,
            _ => (((x ^ y) as u32 * 5 + n) & 0xff) as u16,
        }
    });
    let bytes = include_bytes!("data/fixtures/v16.paq");
    let (back, header) = codec::decode(bytes).unwrap();
    assert_eq!(header.tuning.format_version, 16);
    assert_eq!(back, img, "frozen v16 decode");
    let mut tuning = Tuning::level(2);
    tuning.format_version = 16;
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded, bytes, "frozen v16 re-encode");
}

#[test]
fn frozen_v17_fixture_decodes_on_legacy_path() {
    let img = make_image(24, 20, 3, 8, |x, y, c| {
        let idx = y * 24 + x;
        let mut seed = 0x51f1_2026u32;
        for _ in 0..=idx {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1013904223);
        }
        let n = ((seed >> 24) & 7) as u32;
        match c {
            0 => ((x as u32 * 9 + y as u32 * 3 + n) & 0xff) as u16,
            1 => ((x as u32 * 4 + y as u32 * 7 + (n >> 1)) & 0xff) as u16,
            _ => (((x ^ y) as u32 * 5 + n) & 0xff) as u16,
        }
    });
    let bytes = include_bytes!("data/fixtures/v17.paq");
    let (back, header) = codec::decode(bytes).unwrap();
    assert_eq!(header.tuning.format_version, 17);
    assert_eq!(back, img, "frozen v17 decode");
    let mut tuning = Tuning::level(2);
    tuning.format_version = 17;
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded, bytes, "frozen v17 re-encode");
}

#[test]
fn frozen_v15_fixture_decodes_on_legacy_path() {
    let img = make_image(24, 20, 3, 8, |x, y, c| {
        // Matches the frozen fixture generator (src/codec.rs fixture_rgb).
        let idx = y * 24 + x;
        let mut seed = 0x51f1_2026u32;
        // Reproduce the sequential PRNG across pixels.
        for _ in 0..=idx {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1013904223);
        }
        let n = ((seed >> 24) & 7) as u32;
        match c {
            0 => ((x as u32 * 9 + y as u32 * 3 + n) & 0xff) as u16,
            1 => ((x as u32 * 4 + y as u32 * 7 + (n >> 1)) & 0xff) as u16,
            _ => (((x ^ y) as u32 * 5 + n) & 0xff) as u16,
        }
    });
    let bytes = include_bytes!("data/fixtures/v15.paq");
    let (back, header) = codec::decode(bytes).unwrap();
    assert_eq!(header.tuning.format_version, 15);
    assert_eq!(back, img, "frozen v15 decode");
    let mut tuning = Tuning::level(2);
    tuning.format_version = 15;
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded, bytes, "frozen v15 re-encode");
}

#[test]
fn frozen_v16_fixture_decodes_on_legacy_path() {
    let img = make_image(24, 20, 3, 8, |x, y, c| {
        let idx = y * 24 + x;
        let mut seed = 0x51f1_2026u32;
        for _ in 0..=idx {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1013904223);
        }
        let n = ((seed >> 24) & 7) as u32;
        match c {
            0 => ((x as u32 * 9 + y as u32 * 3 + n) & 0xff) as u16,
            1 => ((x as u32 * 4 + y as u32 * 7 + (n >> 1)) & 0xff) as u16,
            _ => (((x ^ y) as u32 * 5 + n) & 0xff) as u16,
        }
    });
    let bytes = include_bytes!("data/fixtures/v16.paq");
    let (back, header) = codec::decode(bytes).unwrap();
    assert_eq!(header.tuning.format_version, 16);
    assert_eq!(back, img, "frozen v16 decode");
    let mut tuning = Tuning::level(2);
    tuning.format_version = 16;
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded, bytes, "frozen v16 re-encode");
}


fn structural_roundtrip(img: &ImageData, expected_kind: u8) -> Vec<u8> {
    let tuning = Tuning::level(2);
    let coded = codec::encode_with(img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded[5], 19, "expected v19 structural container");
    let hdr = codec::read_header(&coded).unwrap();
    assert_eq!(hdr.tuning.format_version, 19);
    assert_eq!(hdr.kind, expected_kind);
    assert_eq!(hdr.feature_mask, 0);
    assert!(hdr.v10.is_zero());
    assert_eq!(hdr.color, ColorMode::None);
    assert!(!hdr.planar && !hdr.channel_planar && hdr.align.is_none());
    let (back, _) = codec::decode(&coded).unwrap();
    assert_eq!(&back, img, "structural decode mismatch");
    let again = codec::encode_with(img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(again, coded, "structural encode must be deterministic");
    coded
}

#[test]
fn v19_structural_constant_kind1() {
    for &(w, h, ch) in &[(64u32, 64u32, 1u8), (1, 4096, 1), (4096, 1, 1), (64, 64, 3), (1, 4096, 3)] {
        let tuple: Vec<u16> = (0..ch).map(|c| (17 + c * 73) as u16).collect();
        let img = make_image(w, h, ch, 8, |_, _, c| tuple[c as usize]);
        let coded = structural_roundtrip(&img, 1);
        assert_eq!(coded.len(), 47 + ch as usize);
    }
}

#[test]
fn v19_structural_row_runs_kind2() {
    // Non-monotonic runs so neither ramp nor integer plane can fit.
    let blocks = [(3usize, 10u16), (5, 200), (12, 50), (40, 250), (20, 0), (40, 123), (16, 77), (60, 31), (60, 222)];
    for ch in [1u8, 3] {
        let (w, h) = (256u32, 80u32);
        let row: Vec<Vec<u16>> = {
            let mut v = Vec::with_capacity(w as usize);
            for &(len, base) in &blocks {
                for _ in 0..len {
                    v.push((0..ch as u16).map(|c| base.wrapping_add(c * 37) & 0xff).collect());
                }
            }
            assert_eq!(v.len(), w as usize);
            v
        };
        let img = make_image(w, h, ch, 8, |x, _, c| row[x][c as usize]);
        structural_roundtrip(&img, 2);
    }
}

#[test]
fn v19_structural_truncated_and_nearest_ramps_kinds3_4() {
    for ch in [1u8, 3] {
        let (w, h) = (1600u32, 3u32);
        let (first, last): (Vec<i64>, Vec<i64>) = if ch == 1 {
            (vec![10], vec![200])
        } else {
            (vec![10, 20, 30], vec![200, 50, 220])
        };
        let floor = make_image(w, h, ch, 8, |x, _, c| {
            let f = first[c as usize];
            let l = last[c as usize];
            (f + ((l - f) * x as i64).div_euclid(w as i64 - 1)) as u16
        });
        let floor_coded = structural_roundtrip(&floor, 3);
        let nearest = make_image(w, h, ch, 8, |x, _, c| {
            let f = first[c as usize];
            let l = last[c as usize];
            (f + ((l - f) * x as i64 + (w as i64 - 1) / 2).div_euclid(w as i64 - 1)) as u16
        });
        let nearest_coded = structural_roundtrip(&nearest, 4);
        assert_eq!(floor_coded.len(), 47 + 2 * ch as usize);
        assert_eq!(nearest_coded.len(), 47 + 2 * ch as usize);
    }
    // Width two: both ramp roundings coincide; ties select the lower kind.
    let tie = make_image(2, 2048, 1, 8, |x, _, _| if x == 0 { 10 } else { 20 });
    structural_roundtrip(&tie, 3);
}

#[test]
fn v19_structural_plane_sparse_corrections_kind5() {
    for ch in [1u8, 3] {
        let (w, h) = (256u32, 64u32);
        let a: Vec<i64> = (0..ch as usize).map(|c| 20 + c as i64 * 10).collect();
        let b: Vec<i64> = (0..ch as usize).map(|c| 100 + c as i64 * 30).collect();
        let cc: Vec<i64> = (0..ch as usize).map(|c| 60 + c as i64 * 20).collect();
        let dw = w as i64 - 1;
        let dh = h as i64 - 1;
        let d = dw * dh;
        let exceptions = [(17u32, 21u32, 0usize, -1i64), (100, 5, 1.min(ch as usize - 1), 1), (64, 63, ch as usize - 1, -1)];
        let img = make_image(w, h, ch, 8, |x, y, c| {
            let ci = c as usize;
            let n = (b[ci] - a[ci]) * x as i64 * dh + (cc[ci] - a[ci]) * y as i64 * dw;
            let mut p = a[ci] + (n + d / 2).div_euclid(d);
            for &(ex, ey, ec, err) in &exceptions {
                if x == ex as usize && y == ey as usize && ci == ec {
                    p += err;
                }
            }
            assert!((0..=255).contains(&p));
            p as u16
        });
        structural_roundtrip(&img, 5);
    }
}

#[test]
fn v19_declines_nonstructural_and_keeps_v18_fallback() {
    // Random 8-bit level-2 requests decline to the unchanged v18 path.
    let mut seed = 0x1234_5678u64;
    let img = make_image(64, 64, 1, 8, |_, _, _| (pseudo(&mut seed) & 0xff) as u16);
    let tuning = Tuning::level(2);
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", tuning).unwrap();
    assert_eq!(coded[5], 18, "non-structural image must fall back to v18");
    let hdr = codec::read_header(&coded).unwrap();
    assert_eq!(hdr.kind, 0);
    assert_eq!(hdr.feature_mask, 0);
    assert_eq!(codec::decode(&coded).unwrap().0, img);

    // Only the level-2 preset selects v19; a default-tuning constant image
    // remains a historical v18 stream.
    let solid = make_image(64, 64, 1, 8, |_, _, _| 128);
    let dflt = codec::encode_with(&solid, EncodeOptions::default(), "png", Tuning::default()).unwrap();
    assert_eq!(dflt[5], 18);
    assert_eq!(codec::decode(&dflt).unwrap().0, solid);

    // An explicit historical format stays historical even for a solid image.
    let mut historical = Tuning::level(2);
    historical.format_version = 18;
    let old = codec::encode_with(&solid, EncodeOptions::default(), "png", historical).unwrap();
    assert_eq!(old[5], 18);
    assert_eq!(codec::decode(&old).unwrap().0, solid);
}

#[test]
fn v19_malformed_headers_and_payloads_are_rejected() {
    let img = make_image(64, 64, 3, 8, |_, _, c| (40 + c * 20) as u16);
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
    assert_eq!(coded[5], 19);
    assert_eq!(coded[30], 1);
    let checks: Vec<(&str, Box<dyn Fn(&mut Vec<u8>)>)> = vec![
        ("kind0", Box::new(|c| c[30] = 0)),
        ("kind6 zero mask", Box::new(|c| c[30] = 6)),
        ("kind7", Box::new(|c| c[30] = 7)),
        ("feature bit", Box::new(|c| c[31] = 1)),
        ("reserved feature bit", Box::new(|c| c[34] = 0x10)),
        ("reserved byte35", Box::new(|c| c[35] = 1)),
        ("reserved byte45", Box::new(|c| c[45] = 1)),
        ("tuning reserved byte", Box::new(|c| c[23] = 1)),
        ("tuning limit", Box::new(|c| c[21] = 14)),
        ("planar flag", Box::new(|c| c[6] |= 0x80)),
        ("channel planar flag", Box::new(|c| c[6] |= 0x40)),
        ("wrong colour", Box::new(|c| c[6] = (c[6] & !0x3f) | ColorMode::Diff.to_u8())),
        ("bad ext", Box::new(|c| c[46] = 9)),
    ];
    for (name, mutate) in checks {
        let mut bad = coded.clone();
        mutate(&mut bad);
        let err = codec::decode(&bad).unwrap_err();
        assert!(!err.is_empty(), "{name}");
        assert!(codec::read_header(&bad).is_err(), "{name}");
    }
    // Truncated header and truncated/trailing payload.
    for cut in [30usize, 40, 46, 47] {
        assert!(codec::decode(&coded[..cut]).is_err(), "cut {cut}");
    }
    let mut trailing = coded.clone();
    trailing.push(0);
    assert!(codec::decode(&trailing).is_err());
    let mut short = coded.clone();
    short.pop();
    assert!(codec::decode(&short).is_err());
    // Corruption of the stored CRC is detected after expansion.
    let mut crc = coded.clone();
    crc[17] ^= 1;
    assert!(codec::decode(&crc).unwrap_err().contains("checksum"));

    // Kind 3 requires width > 1 at the header level.
    let ramp = make_image(1600, 3, 1, 8, |x, _, _| (10 + (190 * x as i64) / 1599) as u16);
    let mut ramp_coded = codec::encode_with(&ramp, EncodeOptions::default(), "png", Tuning::level(2)).unwrap();
    assert_eq!(ramp_coded[30], 3);
    ramp_coded[9..13].copy_from_slice(&1u32.to_le_bytes());
    assert!(codec::decode(&ramp_coded).is_err());
}
