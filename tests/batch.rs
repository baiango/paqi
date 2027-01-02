#![cfg(all(feature = "encoder", feature = "decoder"))]

use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use flate2::write::DeflateEncoder;
use flate2::Compression;
use paqi::batch::{self, CompressBatchOptions, DecompressBatchOptions, InputRef};
use paqi::codec::{self, EncodeOptions};
use paqi::image;
use paqi::ImageData;

static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

struct TestDir {
    path: PathBuf,
}

impl TestDir {
    fn new(name: &str) -> Self {
        let n = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "paqi_batch_test_{}_{}_{}",
            std::process::id(),
            n,
            name
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).expect("create test dir");
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn join(&self, rel: &str) -> PathBuf {
        join_rel(&self.path, rel)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn join_rel(root: &Path, rel: &str) -> PathBuf {
    let mut p = root.to_path_buf();
    for c in rel.split('/') {
        p.push(c);
    }
    p
}

fn make_image(w: u32, h: u32, channels: u8, seed: u32) -> ImageData {
    let mut samples = Vec::new();
    for y in 0..h {
        for x in 0..w {
            for c in 0..channels as u32 {
                let v = (x * 13 + y * 29 + c * 71 + seed * 17) % 256;
                samples.push(v as u16);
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

fn save_sample(path: &Path, w: u32, h: u32, channels: u8, seed: u32) {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).unwrap();
    }
    let img = make_image(w, h, channels, seed);
    image::save(&img, path).expect("save sample");
}

fn suggest(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "png",
        Some("bmp") => "bmp",
        Some("tif") | Some("tiff") => "tif",
        Some("ppm") => "ppm",
        Some("pgm") => "pgm",
        Some("pnm") => "pnm",
        Some("tga") => "tga",
        _ => "png",
    }
}

fn expected_single_stream(path: &Path) -> Vec<u8> {
    let raw = fs::read(path).unwrap();
    if paqi::jpeg::is_jpeg(&raw) && !path.to_string_lossy().contains("--pixels") {
        return paqi::jpeg::transcode(&raw).unwrap().bytes;
    }
    let img = image::load(path).unwrap();
    codec::encode(&img, EncodeOptions::default(), suggest(path)).unwrap()
}

fn same_pixels(a: &Path, b: &Path) -> bool {
    image::load(a).unwrap() == image::load(b).unwrap()
}

fn crc32(data: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(data);
    h.finalize()
}

struct ZipTestEntry<'a> {
    name: &'a str,
    data: &'a [u8],
    deflate: bool,
    flags: u16,
    method_override: Option<u16>,
    crc_override: Option<u32>,
    external_attrs: u32,
}

impl<'a> ZipTestEntry<'a> {
    fn stored(name: &'a str, data: &'a [u8]) -> Self {
        Self {
            name,
            data,
            deflate: false,
            flags: 0x0800,
            method_override: None,
            crc_override: None,
            external_attrs: 0o100644 << 16,
        }
    }

    fn deflated(name: &'a str, data: &'a [u8]) -> Self {
        Self {
            deflate: true,
            ..Self::stored(name, data)
        }
    }
}

/// Minimal flexible ZIP writer used only to build test inputs.
fn build_test_zip(entries: &[ZipTestEntry]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for e in entries {
        let offset = out.len() as u32;
        let name = e.name.as_bytes();
        let method = e.method_override.unwrap_or(if e.deflate { 8 } else { 0 });
        let comp = if e.deflate {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(e.data).unwrap();
            enc.finish().unwrap()
        } else {
            e.data.to_vec()
        };
        let crc = e.crc_override.unwrap_or_else(|| crc32(e.data));
        let local = &mut out;
        local.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        local.extend_from_slice(&20u16.to_le_bytes());
        local.extend_from_slice(&e.flags.to_le_bytes());
        local.extend_from_slice(&method.to_le_bytes());
        local.extend_from_slice(&0u16.to_le_bytes());
        local.extend_from_slice(&33u16.to_le_bytes());
        local.extend_from_slice(&crc.to_le_bytes());
        local.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        local.extend_from_slice(&(e.data.len() as u32).to_le_bytes());
        local.extend_from_slice(&(name.len() as u16).to_le_bytes());
        local.extend_from_slice(&0u16.to_le_bytes());
        local.extend_from_slice(name);
        local.extend_from_slice(&comp);

        central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        central.extend_from_slice(&((3u16 << 8) | 20).to_le_bytes());
        central.extend_from_slice(&20u16.to_le_bytes());
        central.extend_from_slice(&e.flags.to_le_bytes());
        central.extend_from_slice(&method.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&33u16.to_le_bytes());
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&(comp.len() as u32).to_le_bytes());
        central.extend_from_slice(&(e.data.len() as u32).to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes());
        central.extend_from_slice(&e.external_attrs.to_le_bytes());
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name);
    }
    let cd_offset = out.len() as u32;
    let cd_size = central.len() as u32;
    out.extend_from_slice(&central);
    out.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&cd_size.to_le_bytes());
    out.extend_from_slice(&cd_offset.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out
}

/// Parse stored-only ZIP output written by paqi batch mode.
fn read_stored_zip(data: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 30 <= data.len()
        && u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) == 0x0403_4b50
    {
        let flags = u16::from_le_bytes(data[pos + 6..pos + 8].try_into().unwrap());
        let method = u16::from_le_bytes(data[pos + 8..pos + 10].try_into().unwrap());
        assert_eq!(method, 0, "batch ZIP output must be stored (method 0)");
        assert_eq!(flags & 1, 0);
        let crc = u32::from_le_bytes(data[pos + 14..pos + 18].try_into().unwrap());
        let comp = u32::from_le_bytes(data[pos + 18..pos + 22].try_into().unwrap()) as usize;
        let uncomp = u32::from_le_bytes(data[pos + 22..pos + 26].try_into().unwrap()) as usize;
        assert_eq!(comp, uncomp);
        let name_len = u16::from_le_bytes(data[pos + 26..pos + 28].try_into().unwrap()) as usize;
        let extra_len = u16::from_le_bytes(data[pos + 28..pos + 30].try_into().unwrap()) as usize;
        let name_start = pos + 30;
        let name_end = name_start + name_len;
        let name = String::from_utf8(data[name_start..name_end].to_vec()).unwrap();
        let data_start = name_end + extra_len;
        let data_end = data_start + comp;
        let payload = data[data_start..data_end].to_vec();
        assert_eq!(crc32(&payload), crc, "stored ZIP CRC mismatch for {name}");
        out.push((name, payload));
        pos = data_end;
    }
    assert_eq!(
        u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()),
        0x0201_4b50,
        "missing central directory after local entries"
    );
    let eocd_sig = 0x0605_4b50u32.to_le_bytes();
    assert!(data.windows(4).any(|w| w == eocd_sig), "missing EOCD");
    out
}

fn create_sample_inputs(root: &Path) -> Vec<(&'static str, Vec<u8>)> {
    let p1 = root.join("a.png");
    save_sample(&p1, 24, 16, 3, 1);
    let p2 = root.join("sub/b.ppm");
    save_sample(&p2, 20, 14, 3, 2);
    let p3 = root.join("sub/c.jpg");
    fs::create_dir_all(p3.parent().unwrap()).unwrap();
    fs::write(&p3, include_bytes!("data/photo_420.jpg")).unwrap();
    // Unsupported files in a directory input are ignored.
    fs::write(root.join("notes.txt"), b"ignore me").unwrap();
    vec![
        ("a.png.paqi", expected_single_stream(&p1)),
        ("sub/b.ppm.paqi", expected_single_stream(&p2)),
        ("sub/c.jpg.paqi", expected_single_stream(&p3)),
    ]
}

#[test]
fn stored_zip_output_roundtrip_and_matches_single_encode() {
    let root = TestDir::new("stored_roundtrip");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    let expected = create_sample_inputs(&input_dir);

    let out_zip = root.join("images.zip");
    let refs = [InputRef::new(input_dir.clone())];
    let opts = CompressBatchOptions {
        jobs: 3,
        verify: true,
        pixels: false,
    };
    let summary = batch::compress_batch(&refs, &out_zip, &opts).expect("batch compress zip");
    assert_eq!(summary.entries, 3);

    let zip_bytes = fs::read(&out_zip).unwrap();
    let members = read_stored_zip(&zip_bytes);
    assert_eq!(members.len(), expected.len());
    for (i, (name, bytes)) in members.iter().enumerate() {
        assert_eq!(name, expected[i].0, "deterministic member order/name");
        assert_eq!(
            bytes, &expected[i].1,
            "stream must match single-image encode"
        );
    }

    let out_dir = root.join("streams");
    let summary_dir = batch::compress_batch(&refs, &out_dir, &opts).expect("batch compress dir");
    assert_eq!(summary_dir.entries, 3);
    for (name, bytes) in &members {
        let p = join_rel(&out_dir, name);
        assert_eq!(&fs::read(&p).unwrap(), bytes, "directory/zip stream match");
    }

    let restored_dir = root.join("restored");
    let dec_refs = [InputRef::new(out_zip.clone())];
    let dopts = DecompressBatchOptions {
        jobs: 4,
        verify: true,
    };
    let dsummary =
        batch::decompress_batch(&dec_refs, &restored_dir, &dopts).expect("decompress zip");
    assert_eq!(dsummary.entries, 3);
    assert!(same_pixels(
        &input_dir.join("a.png"),
        &restored_dir.join("a.png")
    ));
    assert!(same_pixels(
        &input_dir.join("sub/b.ppm"),
        &restored_dir.join("sub/b.ppm")
    ));
    assert_eq!(
        fs::read(input_dir.join("sub/c.jpg")).unwrap(),
        fs::read(restored_dir.join("sub/c.jpg")).unwrap(),
        "JPEG transcode must restore original bytes exactly"
    );

    // Directory decompression into a ZIP produces stored original files.
    let dec_dir_refs = [InputRef::new(out_dir.clone())];
    let restored_zip = root.join("restored.zip");
    batch::decompress_batch(&dec_dir_refs, &restored_zip, &dopts).expect("decompress dir to zip");
    let restored_members = read_stored_zip(&fs::read(&restored_zip).unwrap());
    let names: Vec<&str> = restored_members.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(names, vec!["a.png", "sub/b.ppm", "sub/c.jpg"]);
    assert_eq!(
        restored_members[2].1,
        fs::read(input_dir.join("sub/c.jpg")).unwrap()
    );
}

#[test]
fn jobs_one_and_many_are_byte_identical() {
    let root = TestDir::new("jobs_determinism");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    for i in 0..6 {
        let p = input_dir.join(format!("sub/img{i}.png"));
        save_sample(&p, 18 + i, 13, 3, 100 + i);
    }
    save_sample(&input_dir.join("b.ppm"), 17, 11, 3, 200);
    let refs = [InputRef::new(input_dir.clone())];

    let z1 = root.join("j1.zip");
    let z8 = root.join("j8.zip");
    batch::compress_batch(
        &refs,
        &z1,
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .unwrap();
    batch::compress_batch(
        &refs,
        &z8,
        &CompressBatchOptions {
            jobs: 8,
            verify: true,
            pixels: false,
        },
    )
    .unwrap();
    assert_eq!(fs::read(&z1).unwrap(), fs::read(&z8).unwrap());

    let d1 = root.join("d1");
    let d8 = root.join("d8");
    batch::compress_batch(
        &refs,
        &d1,
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .unwrap();
    batch::compress_batch(
        &refs,
        &d8,
        &CompressBatchOptions {
            jobs: 8,
            verify: false,
            pixels: false,
        },
    )
    .unwrap();
    let mut files_d1: Vec<_> = collect_files(&d1);
    let files_d8: Vec<_> = collect_files(&d8);
    assert_eq!(files_d1, files_d8);
    for rel in &files_d1 {
        assert_eq!(
            fs::read(join_rel(&d1, rel)).unwrap(),
            fs::read(join_rel(&d8, rel)).unwrap()
        );
    }

    // Decompress determinism for both directory and ZIP outputs.
    let dec_refs = [InputRef::new(z1.clone())];
    let rd1 = root.join("rd1");
    let rd8 = root.join("rd8");
    batch::decompress_batch(
        &dec_refs,
        &rd1,
        &DecompressBatchOptions {
            jobs: 1,
            verify: false,
        },
    )
    .unwrap();
    batch::decompress_batch(
        &dec_refs,
        &rd8,
        &DecompressBatchOptions {
            jobs: 8,
            verify: true,
        },
    )
    .unwrap();
    files_d1 = collect_files(&rd1);
    let files_rd8 = collect_files(&rd8);
    assert_eq!(files_d1, files_rd8);
    for rel in &files_d1 {
        assert_eq!(
            fs::read(join_rel(&rd1, rel)).unwrap(),
            fs::read(join_rel(&rd8, rel)).unwrap()
        );
    }
    let oz1 = root.join("out1.zip");
    let oz8 = root.join("out8.zip");
    batch::decompress_batch(
        &dec_refs,
        &oz1,
        &DecompressBatchOptions {
            jobs: 1,
            verify: false,
        },
    )
    .unwrap();
    batch::decompress_batch(
        &dec_refs,
        &oz8,
        &DecompressBatchOptions {
            jobs: 8,
            verify: false,
        },
    )
    .unwrap();
    assert_eq!(fs::read(&oz1).unwrap(), fs::read(&oz8).unwrap());
}

fn collect_files(root: &Path) -> Vec<String> {
    fn walk(root: &Path, dir: &Path, prefix: &str, out: &mut Vec<String>) {
        for ent in fs::read_dir(dir).unwrap() {
            let ent = ent.unwrap();
            let name = ent.file_name().into_string().unwrap();
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            let path = ent.path();
            if path.is_dir() {
                walk(root, &path, &rel, out);
            } else {
                out.push(rel);
            }
        }
    }
    let mut out = Vec::new();
    walk(root, root, "", &mut out);
    out.sort();
    out
}

#[test]
fn deflated_zip_input_compresses_and_decompresses() {
    let root = TestDir::new("deflated_input");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    let p1 = input_dir.join("pic.png");
    let p2 = input_dir.join("nested/pic.ppm");
    save_sample(&p1, 22, 15, 3, 7);
    save_sample(&p2, 19, 12, 3, 8);
    let png_raw = fs::read(&p1).unwrap();
    let ppm_raw = fs::read(&p2).unwrap();
    let jpg_raw: &[u8] = include_bytes!("data/photo_420.jpg");

    let zip_path = root.join("mixed_deflated.zip");
    let zip = build_test_zip(&[
        ZipTestEntry::stored("nested/", b""),
        ZipTestEntry::deflated("pic.png", &png_raw),
        ZipTestEntry::deflated("nested/pic.ppm", &ppm_raw),
        ZipTestEntry::stored("nested/photo.jpg", jpg_raw),
    ]);
    fs::write(&zip_path, zip).unwrap();

    let out_dir = root.join("streams");
    let refs = [InputRef::new(zip_path.clone())];
    let opts = CompressBatchOptions {
        jobs: 3,
        verify: true,
        pixels: false,
    };
    let summary = batch::compress_batch(&refs, &out_dir, &opts).expect("compress deflated zip");
    assert_eq!(summary.entries, 3);
    assert_eq!(
        fs::read(out_dir.join("pic.png.paqi")).unwrap(),
        expected_single_stream(&p1)
    );
    assert_eq!(
        fs::read(out_dir.join("nested/pic.ppm.paqi")).unwrap(),
        expected_single_stream(&p2)
    );
    assert_eq!(
        fs::read(out_dir.join("nested/photo.jpg.paqi")).unwrap(),
        paqi::jpeg::transcode(jpg_raw).unwrap().bytes
    );

    // Now build a deflated ZIP containing PAQI streams and batch-decompress it.
    let s1 = fs::read(out_dir.join("pic.png.paqi")).unwrap();
    let s2 = fs::read(out_dir.join("nested/pic.ppm.paqi")).unwrap();
    let s3 = fs::read(out_dir.join("nested/photo.jpg.paqi")).unwrap();
    let paqi_zip = root.join("streams_deflated.zip");
    fs::write(
        &paqi_zip,
        build_test_zip(&[
            ZipTestEntry::deflated("pic.png.paqi", &s1),
            ZipTestEntry::deflated("nested/pic.ppm.paqi", &s2),
            ZipTestEntry::stored("nested/photo.jpg.paqi", &s3),
        ]),
    )
    .unwrap();
    let restored = root.join("restored");
    let drefs = [InputRef::new(paqi_zip)];
    let dopts = DecompressBatchOptions {
        jobs: 3,
        verify: true,
    };
    batch::decompress_batch(&drefs, &restored, &dopts).expect("decompress deflated paqi zip");
    assert!(same_pixels(&p1, &restored.join("pic.png")));
    assert!(same_pixels(&p2, &restored.join("nested/pic.ppm")));
    assert_eq!(
        fs::read(restored.join("nested/photo.jpg")).unwrap(),
        jpg_raw.to_vec()
    );
}

#[test]
fn directory_paq_and_paqi_decode_and_list_multi_file_inputs() {
    let root = TestDir::new("dirs_lists");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    let p1 = input_dir.join("a.png");
    let p2 = input_dir.join("sub/c.ppm");
    save_sample(&p1, 20, 14, 3, 30);
    save_sample(&p2, 16, 10, 3, 31);

    // List file relative paths are resolved relative to the list file directory.
    let list_path = input_dir.join("images.txt");
    fs::write(&list_path, "# samples\n\nsub/c.ppm\na.png\n").unwrap();
    let list_refs = batch::read_list_file(&list_path).unwrap();
    assert_eq!(list_refs.len(), 2);
    let list_zip = root.join("list.zip");
    batch::compress_batch(
        &list_refs,
        &list_zip,
        &CompressBatchOptions {
            jobs: 2,
            verify: true,
            pixels: false,
        },
    )
    .unwrap();
    let members = read_stored_zip(&fs::read(&list_zip).unwrap());
    assert_eq!(
        members.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        vec!["sub/c.ppm.paqi", "a.png.paqi"]
    );
    assert_eq!(members[0].1, expected_single_stream(&p2));
    assert_eq!(members[1].1, expected_single_stream(&p1));

    // Multiple explicit file inputs use their file names.
    let multi_zip = root.join("multi.zip");
    let multi_refs = [InputRef::new(p1.clone()), InputRef::new(p2.clone())];
    batch::compress_batch(
        &multi_refs,
        &multi_zip,
        &CompressBatchOptions {
            jobs: 2,
            verify: false,
            pixels: false,
        },
    )
    .unwrap();
    let members = read_stored_zip(&fs::read(&multi_zip).unwrap());
    assert_eq!(
        members.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
        vec!["a.png.paqi", "c.ppm.paqi"]
    );

    // Directory decompression accepts both .paq and .paqi and ignores other files.
    let streams = root.join("mixed_streams");
    fs::create_dir_all(streams.join("sub")).unwrap();
    let p1_stream = expected_single_stream(&p1);
    let p2_stream = expected_single_stream(&p2);
    fs::write(streams.join("legacy.png.paq"), &p1_stream).unwrap();
    fs::write(streams.join("sub/new.ppm.paqi"), &p2_stream).unwrap();
    fs::write(streams.join("notes.txt"), b"ignore").unwrap();
    let restored = root.join("mixed_restored");
    let refs = [InputRef::new(streams)];
    batch::decompress_batch(
        &refs,
        &restored,
        &DecompressBatchOptions {
            jobs: 2,
            verify: true,
        },
    )
    .unwrap();
    assert!(same_pixels(&p1, &restored.join("legacy.png")));
    assert!(same_pixels(&p2, &restored.join("sub/new.ppm")));
}

#[test]
fn rejects_traversal_and_bad_zip_entries() {
    let root = TestDir::new("bad_zips");
    let png_path = root.join("ok.png");
    save_sample(&png_path, 12, 10, 3, 5);
    let png = fs::read(&png_path).unwrap();

    // Path traversal in compress input.
    let cases: Vec<(Vec<ZipTestEntry>, &str)> = vec![
        (vec![ZipTestEntry::stored("../escape.png", &png)], ".."),
        (
            vec![ZipTestEntry::stored("/abs/escape.png", &png)],
            "absolute",
        ),
        (
            vec![ZipTestEntry::stored("sub/../../escape.png", &png)],
            "..",
        ),
        (
            vec![ZipTestEntry::stored("bad\\name.png", &png)],
            "backslash",
        ),
    ];
    for (i, (entries, needle)) in cases.into_iter().enumerate() {
        let zip_path = root.path().join(format!("bad{i}.zip"));
        fs::write(&zip_path, build_test_zip(&entries)).unwrap();
        let out = root.path().join(format!("out{i}"));
        let refs = [InputRef::new(zip_path)];
        let err = batch::compress_batch(
            &refs,
            &out,
            &CompressBatchOptions {
                jobs: 1,
                verify: false,
                pixels: false,
            },
        )
        .expect_err("traversal must be rejected");
        assert!(
            err.contains(needle),
            "error for case {i} should mention {needle}: {err}"
        );
        assert!(!out.exists());
    }

    // Traversal in decompression input (name has .paqi suffix but bad path).
    let bad_dec = root.join("bad_dec.zip");
    fs::write(
        &bad_dec,
        build_test_zip(&[ZipTestEntry::stored("../escape.png.paqi", &png)]),
    )
    .unwrap();
    let err = batch::decompress_batch(
        &[InputRef::new(bad_dec)],
        &root.join("dec_out"),
        &DecompressBatchOptions {
            jobs: 1,
            verify: false,
        },
    )
    .expect_err("traversal decode must be rejected");
    assert!(err.contains(".."), "{err}");

    // Encrypted entry.
    let mut enc_entry = ZipTestEntry::stored("enc.png", &png);
    enc_entry.flags |= 0x0001;
    let enc_zip = root.join("encrypted.zip");
    fs::write(&enc_zip, build_test_zip(&[enc_entry])).unwrap();
    let err = batch::compress_batch(
        &[InputRef::new(enc_zip)],
        &root.join("enc_out"),
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .expect_err("encrypted entry must be rejected");
    assert!(
        err.contains("encrypted") && err.contains("enc.png"),
        "{err}"
    );

    // Unsupported compression method.
    let mut method_entry = ZipTestEntry::stored("weird.png", &png);
    method_entry.method_override = Some(12);
    let method_zip = root.join("method.zip");
    fs::write(&method_zip, build_test_zip(&[method_entry])).unwrap();
    let err = batch::compress_batch(
        &[InputRef::new(method_zip)],
        &root.join("method_out"),
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .expect_err("unsupported method must be rejected");
    assert!(
        err.contains("unsupported ZIP compression method 12") && err.contains("weird.png"),
        "{err}"
    );

    // CRC mismatch is reported with the failing entry.
    let mut crc_entry = ZipTestEntry::stored("crc.png", &png);
    crc_entry.crc_override = Some(0xDEAD_BEEF);
    let crc_zip = root.join("crc.zip");
    fs::write(&crc_zip, build_test_zip(&[crc_entry])).unwrap();
    let err = batch::compress_batch(
        &[InputRef::new(crc_zip)],
        &root.join("crc_out"),
        &CompressBatchOptions {
            jobs: 2,
            verify: false,
            pixels: false,
        },
    )
    .expect_err("CRC mismatch must fail");
    assert!(err.contains("crc.png") && err.contains("CRC"), "{err}");

    // Unsupported image payload is reported with the entry name.
    let text_zip = root.join("text.zip");
    fs::write(
        &text_zip,
        build_test_zip(&[ZipTestEntry::stored("notes.txt", b"not an image")]),
    )
    .unwrap();
    let err = batch::compress_batch(
        &[InputRef::new(text_zip)],
        &root.join("text_out"),
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .expect_err("unsupported entry must fail clearly");
    assert!(err.contains("notes.txt"), "{err}");

    // Decompression expects .paq/.paqi entries.
    let bad_ext_zip = root.join("bad_ext.zip");
    fs::write(
        &bad_ext_zip,
        build_test_zip(&[ZipTestEntry::stored("plain.txt", b"hi")]),
    )
    .unwrap();
    let err = batch::decompress_batch(
        &[InputRef::new(bad_ext_zip)],
        &root.join("bad_ext_out"),
        &DecompressBatchOptions {
            jobs: 1,
            verify: false,
        },
    )
    .expect_err("wrong extension must fail clearly");
    assert!(err.contains("plain.txt"), "{err}");
}

#[test]
fn mixed_formats_and_jpeg_pixels_mode() {
    let root = TestDir::new("mixed_formats");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    save_sample(&input_dir.join("rgb.png"), 15, 11, 3, 40);
    save_sample(&input_dir.join("rgba.bmp"), 14, 9, 4, 41);
    save_sample(&input_dir.join("photo.bmp"), 13, 8, 3, 42);
    fs::write(
        input_dir.join("photo.jpg"),
        include_bytes!("data/photo_420.jpg"),
    )
    .unwrap();
    let out_zip = root.join("mixed.zip");
    let refs = [InputRef::new(input_dir.clone())];
    batch::compress_batch(
        &refs,
        &out_zip,
        &CompressBatchOptions {
            jobs: 4,
            verify: true,
            pixels: false,
        },
    )
    .expect("mixed batch");
    let restored = root.join("restored");
    batch::decompress_batch(
        &[InputRef::new(out_zip)],
        &restored,
        &DecompressBatchOptions {
            jobs: 4,
            verify: true,
        },
    )
    .expect("mixed decode");
    for rel in ["rgb.png", "rgba.bmp", "photo.bmp"] {
        assert!(
            same_pixels(&input_dir.join(rel), &restored.join(rel)),
            "{rel}"
        );
    }
    assert_eq!(
        fs::read(input_dir.join("photo.jpg")).unwrap(),
        fs::read(restored.join("photo.jpg")).unwrap()
    );

    // --pixels forces the 2D pixel model for JPEG input; output is a PAQ2D
    // stream that decodes to pixels (we save it under a lossless extension).
    let pixels_zip = root.join("pixels.zip");
    let jpg_only = [InputRef::new(input_dir.join("photo.jpg"))];
    batch::compress_batch(
        &jpg_only,
        &pixels_zip,
        &CompressBatchOptions {
            jobs: 1,
            verify: true,
            pixels: true,
        },
    )
    .expect("jpeg pixels batch");
    let members = read_stored_zip(&fs::read(&pixels_zip).unwrap());
    assert_eq!(members[0].0, "photo.jpg.paqi");
    assert_eq!(&members[0].1[..5], b"PAQ2D");
    // Rewriting the stored member name to a lossless extension decodes it.
    let renamed_zip = root.join("pixels_renamed.zip");
    fs::write(
        &renamed_zip,
        build_test_zip(&[ZipTestEntry::stored("photo.png.paqi", &members[0].1)]),
    )
    .unwrap();
    let restored_px = root.join("restored_px");
    batch::decompress_batch(
        &[InputRef::new(renamed_zip)],
        &restored_px,
        &DecompressBatchOptions {
            jobs: 1,
            verify: true,
        },
    )
    .expect("decode pixels stream");
    assert!(restored_px.join("photo.png").exists());
}

#[test]
fn crc_corruption_and_unsupported_deflate_data_fail() {
    let root = TestDir::new("corrupt");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    save_sample(&input_dir.join("a.png"), 10, 8, 3, 55);
    let zip_path = root.join("a.zip");
    batch::compress_batch(
        &[InputRef::new(input_dir)],
        &zip_path,
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .unwrap();
    let mut bytes = fs::read(&zip_path).unwrap();
    // Flip a byte in the first stored member's data (past the 30+name header).
    let name_len = u16::from_le_bytes(bytes[26..28].try_into().unwrap()) as usize;
    bytes[30 + name_len] ^= 0xFF;
    fs::write(&zip_path, bytes).unwrap();
    let err = batch::decompress_batch(
        &[InputRef::new(zip_path)],
        &root.join("out"),
        &DecompressBatchOptions {
            jobs: 1,
            verify: false,
        },
    )
    .expect_err("corrupt stored entry must fail");
    assert!(err.contains("a.png.paqi") && err.contains("CRC"), "{err}");
}

#[test]
fn verify_detects_stream_that_does_not_reencode_identically() {
    let root = TestDir::new("verify_detect");
    let input_dir = root.join("input");
    fs::create_dir_all(&input_dir).unwrap();
    save_sample(&input_dir.join("a.png"), 12, 9, 3, 60);
    let streams = root.join("streams");
    batch::compress_batch(
        &[InputRef::new(input_dir)],
        &streams,
        &CompressBatchOptions {
            jobs: 1,
            verify: false,
            pixels: false,
        },
    )
    .unwrap();
    let stream_path = streams.join("a.png.paqi");
    let mut stream = fs::read(&stream_path).unwrap();
    // Malformed stream fails verify/decode and names the entry.
    stream[6] ^= 0x01;
    fs::write(&stream_path, stream).unwrap();
    let err = batch::decompress_batch(
        &[InputRef::new(streams)],
        &root.join("out"),
        &DecompressBatchOptions {
            jobs: 1,
            verify: true,
        },
    )
    .expect_err("corrupt stream must fail verify");
    assert!(err.contains("a.png.paqi"), "{err}");
}
