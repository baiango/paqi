#![cfg(all(feature = "encoder", feature = "decoder"))]

use paqi::jpeg::{self, JpegMode};

fn roundtrip(data: &[u8]) -> jpeg::TranscodeOutcome {
    let out = jpeg::transcode(data).expect("transcode");
    let back = if jpeg::is_container(&out.bytes) {
        jpeg::restore(&out.bytes).expect("restore")
    } else {
        out.bytes.clone()
    };
    assert_eq!(back, data, "JPEG reconstruction is not byte-exact");
    out
}

#[test]
fn baseline_jpegs_use_coefficients_and_are_exact() {
    let cases: &[(&str, &[u8])] = &[
        ("photo_420", include_bytes!("data/photo_420.jpg")),
        ("photo_444", include_bytes!("data/photo_444.jpg")),
        ("restart", include_bytes!("data/restart.jpg")),
        ("gray", include_bytes!("data/gray.jpg")),
        ("cmyk", include_bytes!("data/cmyk.jpg")),
        ("odd", include_bytes!("data/odd.jpg")),
    ];
    for (name, data) in cases {
        let out = roundtrip(data);
        assert_eq!(out.mode, JpegMode::Coefficients, "{name} fell back");
        assert!(
            out.bytes.len() < data.len(),
            "{name}: {} -> {} (not smaller)",
            data.len(),
            out.bytes.len()
        );
        assert!(jpeg::is_container(&out.bytes));
    }
}

#[test]
fn progressive_jpeg_is_stored_as_is() {
    let data: &[u8] = include_bytes!("data/progressive.jpg");
    let out = roundtrip(data);
    assert_eq!(out.mode, JpegMode::Raw);
    assert_eq!(out.bytes, data);
    assert!(!jpeg::is_container(&out.bytes));
    let info = jpeg::info(&out.bytes).expect("info");
    assert_eq!((info.width, info.height), (384, 288));
    assert_eq!(info.components, 3);
}

#[test]
fn tiny_jpeg_is_not_expanded() {
    let data: &[u8] = include_bytes!("data/tiny.jpg");
    let out = roundtrip(data);
    assert_eq!(out.mode, JpegMode::Raw);
    assert_eq!(out.bytes.len(), data.len());
}

#[test]
fn container_info_reports_jpeg_parameters() {
    let data: &[u8] = include_bytes!("data/restart.jpg");
    let out = roundtrip(data);
    let info = jpeg::info(&out.bytes).expect("info");
    assert_eq!(info.mode, JpegMode::Coefficients);
    assert_eq!((info.width, info.height), (384, 288));
    assert_eq!(info.components, 3);
    assert_eq!(info.precision, 8);
    assert!(info.restart_interval > 0);
    assert_eq!(info.original_size, data.len());
}

#[test]
fn corrupt_or_truncated_container_is_rejected() {
    let data: &[u8] = include_bytes!("data/photo_420.jpg");
    let out = roundtrip(data);
    let mut corrupt = out.bytes.clone();
    // Corrupt the stored JPEG header (after the 36-byte container header).
    corrupt[40] ^= 0x5A;
    assert!(jpeg::restore(&corrupt).is_err());
    let truncated = &out.bytes[..out.bytes.len() / 2];
    assert!(jpeg::restore(truncated).is_err());
}

#[test]
fn non_jpeg_input_is_rejected() {
    assert!(jpeg::transcode(b"this is not a JPEG").is_err());
}
