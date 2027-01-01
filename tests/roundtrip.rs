#![cfg(all(feature = "encoder", feature = "decoder"))]

use paqi::codec::{self, EncodeOptions};
use paqi::image::{color_forward, color_inverse, ColorMode};
use paqi::ImageData;

fn make_image(
    w: u32,
    h: u32,
    channels: u8,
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
        bits: 8,
        samples,
    }
}

fn color_pattern_hash(x: usize, y: usize, a: u64, b: u64, c: u64) -> u64 {
    let xv = x as u64;
    let yv = y as u64;
    let mut v = (xv * a) ^ (yv * b) ^ (xv * yv * c);
    v = (v ^ (v >> 11)).wrapping_mul(2654435761);
    (v ^ (v >> 15)) & 255
}

#[test]
fn gradient_and_random_roundtrips() {
    let mut seed = 7u64;
    for &(w, h, ch) in &[(2u32, 2u32, 3u8), (5, 7, 4), (37, 29, 3), (64, 64, 4)] {
        let img = make_image(w, h, ch, |x, y, c| {
            ((x * 13 + y * 29 + c * 67) % 256) as u16
        });
        let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
        assert_eq!(codec::decode(&coded).unwrap().0, img);

        let random = make_image(w, h, ch, |_, _, _| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((seed >> 33) & 0xff) as u16
        });
        let coded = codec::encode(&random, EncodeOptions::default(), "png").unwrap();
        assert_eq!(codec::decode(&coded).unwrap().0, random);
    }
}

#[test]
fn uniform_image_is_tiny() {
    let img = make_image(200, 200, 3, |_, _, _| 42);
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    assert!(coded.len() < 2000);
    let header = codec::read_header(&coded).unwrap();
    assert!((1..=5).contains(&header.kind));
    assert_eq!(codec::decode(&coded).unwrap().0, img);
}

#[test]
fn current_header_is_readable_without_decode() {
    let img = make_image(37, 29, 3, |x, y, c| (x + y + c) as u16);
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    let h = codec::read_header(&coded).unwrap();
    assert_eq!((h.width, h.height), (37, 29));
    assert_eq!((h.channels, h.bits), (3, 8));
    assert_eq!(h.kind, 8);
    assert_eq!(h.flat_mode, codec::CURRENT_FLAT_MODE);
    assert!(matches!(
        h.color,
        ColorMode::Diff
            | ColorMode::DiffAlt
            | ColorMode::RawBGR
            | ColorMode::DiffRB
            | ColorMode::RawBRG
            | ColorMode::MixBGR
            | ColorMode::DiffBR
            | ColorMode::DiffRBAlt
            | ColorMode::DiffGFirst
            | ColorMode::DiffRHybrid
            | ColorMode::DiffRBFlipG
            | ColorMode::DiffRBFlipR
            | ColorMode::MixGR
            | ColorMode::DiffRCenter
            | ColorMode::DiffGFlipB
            | ColorMode::DiffAltFlipG
    ));
    assert_eq!(h.suggest_ext, "png");
}

#[test]
fn green_first_layout_roundtrips() {
    let colors = [[230u16, 230, 230], [10, 200, 50]];
    let img = make_image(320, 300, 3, |x, y, c| {
        if x == 100 || x == 101 || y == 150 {
            colors[1][c]
        } else {
            colors[0][c]
        }
    });
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    let header = codec::read_header(&coded).unwrap();
    assert_eq!(header.color, ColorMode::DiffGFirst);
    assert_eq!(codec::decode(&coded).unwrap().0, img);
}

#[test]
fn r_hybrid_layout_roundtrips() {
    let img = make_image(400, 300, 3, |x, y, c| {
        let r = 200 + color_pattern_hash(x, y, 73, 151, 37) % 56;
        let g = ((y / 8) % 2) as u64;
        let b = g + 64;
        [r, g, b][c] as u16
    });
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    let header = codec::read_header(&coded).unwrap();
    assert_eq!(header.color, ColorMode::DiffRHybrid);
    assert_eq!(codec::decode(&coded).unwrap().0, img);
}

#[test]
fn flipped_layouts_roundtrip() {
    let green_first = make_image(400, 300, 3, |x, y, c| {
        let b = color_pattern_hash(x, y, 73, 151, 37);
        let g = (b + 5) & 255;
        let r = (g + 186) & 255;
        [r, g, b][c] as u16
    });
    let coded = codec::encode(&green_first, EncodeOptions::default(), "png").unwrap();
    let header = codec::read_header(&coded).unwrap();
    assert_eq!(header.color, ColorMode::DiffRBFlipG);
    assert_eq!(codec::decode(&coded).unwrap().0, green_first);

    let red_first = make_image(400, 300, 3, |x, y, c| {
        let r = ((x * 127) / 400) as u64;
        let g = color_pattern_hash(x, y, 17, 31, 7) & 127;
        let b = color_pattern_hash(x, y, 73, 151, 37) & 127;
        [r, g, b][c] as u16
    });
    let coded = codec::encode(&red_first, EncodeOptions::default(), "png").unwrap();
    let header = codec::read_header(&coded).unwrap();
    assert_eq!(header.color, ColorMode::DiffRBFlipR);
    assert_eq!(codec::decode(&coded).unwrap().0, red_first);
}

#[test]
fn corrupt_data_is_rejected() {
    let img = make_image(20, 20, 3, |x, y, c| ((x * 3 + y + c * 7) % 256) as u16);
    let mut coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    let mid = coded.len() / 2;
    coded[mid] ^= 0x5a;
    assert!(codec::decode(&coded).is_err());

    let mut bad_crc = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    bad_crc[17] ^= 1;
    assert!(codec::decode(&bad_crc).is_err());
    let mut bad_len = coded.clone();
    bad_len.pop();
    assert!(codec::decode(&bad_len).is_err());
}

#[test]
fn current_format_rejects_legacy_and_unsupported_inputs() {
    let img = make_image(32, 24, 3, |x, y, c| ((x * 17 + y * 5 + c * 31) % 256) as u16);
    let good = codec::encode(&img, EncodeOptions::default(), "png").unwrap();

    for version in [8u8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20] {
        let mut bad = good.clone();
        bad[5] = version;
        assert!(codec::decode(&bad).is_err(), "version {version}");
    }
    for kind in [0u8, 6, 7, 9, 255] {
        let mut bad = good.clone();
        bad[30] = kind;
        assert!(codec::decode(&bad).is_err(), "kind {kind}");
    }
    let mut bad_mode = good.clone();
    bad_mode[35] = bad_mode[35].saturating_sub(1);
    assert!(codec::decode(&bad_mode).is_err());
    let mut bad_flags = good.clone();
    bad_flags[6] |= 0x80;
    assert!(codec::decode(&bad_flags).is_err());
    let mut reserved = good.clone();
    reserved[40] = 1;
    assert!(codec::decode(&reserved).is_err());

    let gray = make_image(8, 8, 1, |x, y, c| ((x + y + c) % 256) as u16);
    assert!(codec::encode(&gray, EncodeOptions::default(), "pgm").is_err());
    let rgb16 = ImageData {
        width: 8,
        height: 8,
        channels: 3,
        bits: 16,
        samples: vec![0; 8 * 8 * 3],
    };
    assert!(codec::encode(&rgb16, EncodeOptions::default(), "png").is_err());
    assert!(codec::encode(&img, EncodeOptions { color: ColorMode::None }, "png").is_err());
}

#[test]
fn low_energy_and_override_layouts_roundtrip() {
    let centered = make_image(400, 300, 3, |x, y, c| {
        let v = match c {
            0 => (x * 3 + y * 2) / 8,
            1 => (x * y) / 100,
            _ => (x * x + y * y) / 300,
        };
        (v & 255) as u16
    });
    let coded = codec::encode(&centered, EncodeOptions::default(), "png").unwrap();
    assert_eq!(
        codec::read_header(&coded).unwrap().color,
        ColorMode::DiffRCenter
    );
    assert_eq!(codec::decode(&coded).unwrap().0, centered);

    let mixed = make_image(400, 300, 3, |x, y, c| {
        let v = match c {
            0 => (x * x + y * y) / 300 + x * 3 + y * 2,
            1 => x * 255 / 400,
            _ => y * 255 / 300,
        };
        (v & 255) as u16
    });
    let coded = codec::encode(&mixed, EncodeOptions::default(), "png").unwrap();
    assert_eq!(
        codec::read_header(&coded).unwrap().color,
        ColorMode::MixGR
    );
    assert_eq!(codec::decode(&coded).unwrap().0, mixed);

    let override_alt = make_image(400, 300, 3, |x, y, c| {
        let g: u64 = if ((x + y) / 3) % 2 == 0 { 0 } else { 255 };
        let v = match c {
            0 => 200 + color_pattern_hash(x, y, 17, 31, 7) % 56,
            1 => g,
            _ => (g + x as u64 * 60 / 400) & 255,
        };
        v as u16
    });
    let coded = codec::encode(&override_alt, EncodeOptions::default(), "png").unwrap();
    assert_eq!(
        codec::read_header(&coded).unwrap().color,
        ColorMode::DiffAlt
    );
    assert_eq!(codec::decode(&coded).unwrap().0, override_alt);
}

#[test]
fn green_flip_layout_roundtrips() {
    let img = make_image(1200, 600, 3, |x, y, c| {
        let band = (x * 4 / 1200) % 4;
        let mut v = match (band, c) {
            (0, 0) => 240,
            (0, 1) => 30,
            (0, 2) => 120,
            (1, 0) => 30,
            (1, 1) => 240,
            (1, 2) => 120,
            (2, 0) | (2, 1) => 200,
            (2, 2) => 120,
            _ => 60,
        };
        if x == 0 && y == 100 && c == 0 {
            v ^= 1;
        }
        v as u16
    });
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    assert_eq!(
        codec::read_header(&coded).unwrap().color,
        ColorMode::DiffGFlipB
    );
    assert_eq!(codec::decode(&coded).unwrap().0, img);
}

#[test]
fn diff_alt_flip_layout_roundtrips() {
    let img = make_image(900, 100, 3, |x, y, c| {
        let r = 255 - 2 * y;
        let gb = color_pattern_hash(x, y, 73, 151, 37) & 127;
        match c {
            0 => r as u16,
            _ => gb as u16,
        }
    });
    let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
    assert_eq!(
        codec::read_header(&coded).unwrap().color,
        ColorMode::DiffAltFlipG
    );
    assert_eq!(codec::decode(&coded).unwrap().0, img);
}

#[test]
fn large_rgba_roundtrips_and_preserves_alpha() {
    for opaque in [true, false] {
        let img = make_image(720, 700, 4, |x, y, c| match c {
            0 => ((x * 37 + (x / 8) * y * 13 + y * 17) & 255) as u16,
            1 => ((x * 91 + y * 53 + x * y / 16) & 255) as u16,
            2 => ((x * 13 + y * 29 + (x / 4) * (y / 4)) & 255) as u16,
            _ if opaque => 255,
            _ => ((x * 5 + y * 7 + x * y / 32) & 255) as u16,
        });
        let coded = codec::encode(&img, EncodeOptions::default(), "png").unwrap();
        let header = codec::read_header(&coded).unwrap();
        assert_eq!(header.kind, 8);
        assert_eq!(header.channels, 4);
        assert_eq!(codec::decode(&coded).unwrap().0, img);
    }
}

#[test]
fn colour_transforms_are_reversible() {
    let img = make_image(31, 17, 3, |x, y, c| ((x * 7 + y * 3 + c * 89) % 256) as u16);
    let rgba = make_image(31, 17, 4, |x, y, c| match c {
        3 => ((x * 11 + y * 5) & 255) as u16,
        _ => ((x * 7 + y * 3 + c * 89) % 256) as u16,
    });
    for mode in [
        ColorMode::None,
        ColorMode::Diff,
        ColorMode::DiffAlt,
        ColorMode::RawBGR,
        ColorMode::DiffRB,
        ColorMode::RawBRG,
        ColorMode::MixBGR,
        ColorMode::DiffBR,
        ColorMode::DiffRBAlt,
        ColorMode::DiffGFirst,
        ColorMode::DiffRHybrid,
        ColorMode::DiffRBFlipG,
        ColorMode::DiffRBFlipR,
        ColorMode::MixGR,
        ColorMode::DiffRCenter,
        ColorMode::DiffGFlipB,
        ColorMode::DiffAltFlipG,
    ] {
        let mut t = img.clone();
        color_forward(&mut t, mode);
        color_inverse(&mut t, mode);
        assert_eq!(t, img, "mode {mode:?}");
        let mut r = rgba.clone();
        color_forward(&mut r, mode);
        for (src, dst) in rgba.samples.chunks_exact(4).zip(r.samples.chunks_exact(4)) {
            assert_eq!(dst[3], src[3], "alpha changed by mode {mode:?}");
        }
        color_inverse(&mut r, mode);
        assert_eq!(r, rgba, "rgba mode {mode:?}");
    }
}
