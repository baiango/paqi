#![cfg(all(feature = "encoder", feature = "decoder"))]

use std::path::PathBuf;

use paqi::codec::{self, EncodeOptions};
use paqi::image;
use paqi::ImageData;

fn tmp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("paqi_io_{}_{}", std::process::id(), name))
}

fn make(w: u32, h: u32, channels: u8, f: impl Fn(usize, usize, usize) -> u16) -> ImageData {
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
        bits: 8,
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
fn png_rgb_and_rgba_roundtrip() {
    for channels in [3u8, 4] {
        let img = make(31, 19, channels, |x, y, c| {
            ((x * 37 + y * 91 + c * 133) % 256) as u16
        });
        let path = tmp(&format!("fmt{channels}.png"));
        image::save(&img, &path).expect("save png");
        let loaded = image::load(&path).expect("load png");
        assert_eq!(loaded, img);
        check_roundtrip(&loaded);
        let _ = std::fs::remove_file(&path);
    }
}

#[test]
fn bmp_pnm_and_tga_roundtrip() {
    let rgb = make(19, 11, 3, |x, y, c| ((x * 7 + y * 3 + c * 50) % 256) as u16);
    for ext in ["bmp", "ppm", "tga"] {
        let p = tmp(&format!("rgb.{ext}"));
        image::save(&rgb, &p).expect("save");
        let loaded = image::load(&p).expect("load");
        assert_eq!(loaded, rgb);
        check_roundtrip(&loaded);
        let _ = std::fs::remove_file(&p);
    }
}

#[test]
fn lossy_output_is_refused() {
    let img = make(16, 16, 3, |x, y, c| ((x + y + c) % 256) as u16);
    for ext in ["jpg", "jpeg", "webp"] {
        let p = tmp(&format!("refused.{ext}"));
        assert!(image::save(&img, &p).is_err(), ".{ext} should be refused");
        assert!(!p.exists());
    }
}
