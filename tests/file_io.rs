use std::path::PathBuf;

use paqi::codec::{self, EncodeOptions};
use paqi::image::{self, ColorMode};
use paqi::ImageData;

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("paqi_io_{}_{}", std::process::id(), name))
}

fn make(
    w: u32,
    h: u32,
    channels: u8,
    bits: u8,
    f: impl Fn(usize, usize, usize) -> u16,
) -> ImageData {
    let mut samples = Vec::new();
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

fn check_roundtrip(img: &ImageData) {
    let coded = codec::encode(img, EncodeOptions::default(), "png").expect("encode");
    let (back, header) = codec::decode(&coded).expect("decode");
    assert_eq!(&back, img, "codec roundtrip");
    assert_eq!(header.channels, img.channels);
    assert_eq!(header.bits, img.bits);
}

#[test]
fn png_all_pixel_formats() {
    let mut n = 0;
    for &channels in &[1u8, 2, 3, 4] {
        for &bits in &[8u8, 16] {
            let modulus = if bits == 8 { 256u32 } else { 65536 };
            let img = make(13, 11, channels, bits, |x, y, c| {
                ((x * 37 + y * 91 + c * 133) as u32 % modulus) as u16
            });
            let path = tmp(&format!("fmt{n}.png"));
            n += 1;
            image::save(&img, &path).expect("save png");
            let loaded = image::load(&path).expect("load png");
            assert_eq!(loaded, img, "png file roundtrip ch={channels} bits={bits}");
            check_roundtrip(&loaded);
            let out = tmp(&format!("fmt{n}_out.png"));
            let (decoded, _) =
                codec::decode(&codec::encode(&loaded, EncodeOptions::default(), "png").unwrap())
                    .unwrap();
            image::save(&decoded, &out).expect("save decoded png");
            assert_eq!(image::load(&out).unwrap(), img, "decoded png content");
            let _ = std::fs::remove_file(&path);
            let _ = std::fs::remove_file(&out);
        }
    }
}

#[test]
fn bmp_rgb_roundtrip() {
    let img = make(31, 17, 3, 8, |x, y, c| {
        ((x * 7 + y * 3 + c * 50) % 256) as u16
    });
    let p = tmp("rgb.bmp");
    image::save(&img, &p).expect("save bmp");
    let loaded = image::load(&p).expect("load bmp");
    assert_eq!(loaded, img);
    check_roundtrip(&loaded);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn pnm_roundtrip_8_and_16_bit() {
    for &bits in &[8u8, 16] {
        let modulus = if bits == 8 { 256u32 } else { 65536 };
        for &channels in &[1u8, 3] {
            let img = make(19, 7, channels, bits, |x, y, c| {
                ((x * 11 + y * 29 + c * 101) as u32 % modulus) as u16
            });
            let ext = if channels == 1 { "pgm" } else { "ppm" };
            let p = tmp(&format!("pnm{}_{bits}.{ext}", channels));
            image::save(&img, &p).expect("save pnm");
            let loaded = image::load(&p).expect("load pnm");
            assert_eq!(loaded, img, "pnm roundtrip ch={channels} bits={bits}");
            check_roundtrip(&loaded);
            let _ = std::fs::remove_file(&p);
        }
    }
}

#[test]
fn png_alpha_preserved_exactly() {
    let img = make(23, 19, 4, 8, |x, y, c| {
        if c == 3 {
            ((x * 5 + y * 13) % 256) as u16
        } else {
            ((x * 17).wrapping_sub(y * 3) % 256) as u16
        }
    });
    let p = tmp("alpha.png");
    image::save(&img, &p).unwrap();
    assert_eq!(image::load(&p).unwrap(), img);
    check_roundtrip(&img);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn gray_16_bit_png() {
    let img = make(64, 48, 1, 16, |x, y, _| ((x * 512 + y * 17) % 65536) as u16);
    let p = tmp("gray16.png");
    image::save(&img, &p).unwrap();
    assert_eq!(image::load(&p).unwrap(), img);
    check_roundtrip(&img);
    let _ = std::fs::remove_file(&p);
}

#[test]
fn every_colour_mode_roundtrips() {
    let img = make(37, 29, 3, 8, |x, y, c| {
        ((x * 9 + y * 5 + c * 60) % 256) as u16
    });
    for mode in [
        ColorMode::Auto,
        ColorMode::None,
        ColorMode::Diff,
        ColorMode::Zigzag,
        ColorMode::YCoCg,
    ] {
        let coded = codec::encode(&img, EncodeOptions { color: mode }, "png").unwrap();
        let (back, header) = codec::decode(&coded).unwrap();
        assert_eq!(back, img);
        assert_eq!(header.color, mode.resolved(img.channels, img.bits));
    }
}

#[test]
fn lossy_output_is_refused() {
    let img = make(16, 16, 3, 8, |x, y, c| ((x + y + c) % 256) as u16);
    for ext in ["jpg", "jpeg", "webp"] {
        let p = tmp(&format!("refused.{ext}"));
        assert!(image::save(&img, &p).is_err(), ".{ext} should be refused");
        assert!(!p.exists(), ".{ext} file should not have been created");
    }
}
