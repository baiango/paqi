use std::io::Read;

mod av2;
use std::path::{Path, PathBuf};
use std::time::Instant;

use paqi::codec::{self, EncodeOptions, ImageProfile};
use paqi::image::{self, ColorMode};
use paqi::jpeg;
use paqi::model::Tuning;

const USAGE: &str = "\
paqi - a 2D context-mixing lossless image compressor

USAGE:
  paqi compress <image> [-o <out.paq>] [--pixels] [--verify] [--compare-png]
  paqi compress <input.obu> --config av2 [-o <out.paqi>] [--verify]
  paqi decompress <file.paq> [-o <out>]
  paqi decompress <file.paqi> [-o <out.y4m>]
  paqi info <file.paq>

Every image uses the fixed G / R-G / B-G 8-bit colour path. The default
profile selects the balanced image model; --config flat enables the separate
flat-content predictor set and RGB plateau route. Containers are self-describing,
so decompression needs no profile flag.

OPTIONS:
  -o, --output <path>   output file
      --pixels          force pixel coding for JPEG input (default: DCT coefficients)
      --verify          decode in memory and check the result is bit exact
      --compare-png     also encode a PNG and report the size ratio
      --config <name>   input profile: default (image), flat (flat predictor set), flat-top5 / flat-top5-v2 (flat + top 5 predictors), or av2 (AVM OBU -> PAQI)
      --dav2d <path>    patched dav2d CLI (AV2 profile)
      --dav2d-libdir <path>  directory containing libdav2d (AV2 profile)
      --paqi-lib <path> dynamic libpaqi library (AV2 profile)
  -h, --help            show this help

The AV2 profile uses patched dav2d to convert an unmodified avmenc OBU into a
PAQI entropy-coded .paqi stream; decompression of .paqi also uses patched
dav2d. Pass --dav2d, optional --dav2d-libdir, and optional --paqi-lib (the
latter defaults to libpaqi next to the paqi executable).

JPEG inputs are transcoded losslessly: the quantised DCT coefficients are
entropy-coded and the original JPEG file is rebuilt bit-for-bit on
decompression. Progressive JPEGs are stored as-is. Use --pixels to force the
2D pixel model instead.

The pixel model uses a PAQ-style context mixer: neighbourhood, gradient/MED
and inter-channel contexts plus a match model and predictor experts are mixed
by a single logistic network and coded with a binary arithmetic coder.
";

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = args.first() else {
        print!("{USAGE}");
        return Ok(());
    };
    match cmd.as_str() {
        "c" | "compress" => compress_cmd(&args[1..]),
        "d" | "decompress" => decompress_cmd(&args[1..]),
        "info" => info_cmd(&args[1..]),
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(format!("unknown command '{other}'\n\n{USAGE}")),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConfigKind {
    Default,
    Flat,
    FlatTop5,
    FlatTop5V2,
    Av2,
}

struct CompressArgs {
    input: PathBuf,
    output: PathBuf,
    opts: EncodeOptions,
    pixels: bool,
    verify: bool,
    compare_png: bool,
    config: ConfigKind,
    av2_cli: av2::Av2CliPaths,
}

fn parse_compress_args(args: &[String]) -> Result<CompressArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut pixels = false;
    let mut verify = false;
    let mut compare_png = false;
    let mut config = ConfigKind::Default;
    let mut av2_cli = av2::Av2CliPaths::default();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "-o" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i).ok_or("-o needs a path argument")?,
                ));
            }
            "--pixels" => pixels = true,
            "--verify" => verify = true,
            "--compare-png" | "--stats" => compare_png = true,
            "--config" | "--profile" => {
                i += 1;
                config = match args.get(i).map(String::as_str) {
                    Some("default") => ConfigKind::Default,
                    Some("flat") => ConfigKind::Flat,
                    Some("flat-top5") => ConfigKind::FlatTop5,
                    Some("flat-top5-v2") => ConfigKind::FlatTop5V2,
                    Some("av2") => ConfigKind::Av2,
                    Some(other) => {
                        return Err(format!(
                            "unknown config '{other}' (expected default, flat, flat-top5, flat-top5-v2, or av2)"
                        ))
                    }
                    None => {
                        return Err(
                            "--config needs a name (default, flat, flat-top5, flat-top5-v2, or av2)".into(),
                        )
                    }
                };
            }
            "--dav2d" => {
                i += 1;
                av2_cli.dav2d = Some(PathBuf::from(
                    args.get(i).ok_or("--dav2d needs a path argument")?,
                ));
            }
            "--dav2d-libdir" => {
                i += 1;
                av2_cli.dav2d_libdir = Some(PathBuf::from(
                    args.get(i).ok_or("--dav2d-libdir needs a path argument")?,
                ));
            }
            "--paqi-lib" => {
                i += 1;
                av2_cli.paqi_lib = Some(PathBuf::from(
                    args.get(i).ok_or("--paqi-lib needs a path argument")?,
                ));
            }
            s if s.starts_with('-') => return Err(format!("unknown option '{s}'")),
            s => {
                if input.is_some() {
                    return Err(format!("unexpected extra argument '{s}'"));
                }
                input = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let input = input.ok_or("no input image given")?;
    let output = output.unwrap_or_else(|| {
        if config == ConfigKind::Av2 {
            input.with_extension("paqi")
        } else {
            input.with_extension("paq")
        }
    });
    if config == ConfigKind::Av2 && (pixels || compare_png) {
        return Err("--pixels and --compare-png are only valid for image input".into());
    }
    Ok(CompressArgs {
        input,
        output,
        opts: EncodeOptions::default(),
        pixels,
        verify,
        compare_png,
        config,
        av2_cli,
    })
}

fn compress_cmd(args: &[String]) -> Result<(), String> {
    let a = parse_compress_args(args)?;
    if same_file(&a.input, &a.output) {
        return Err("input and output refer to the same file".into());
    }
    if a.config == ConfigKind::Av2 {
        return compress_av2(&a);
    }
    if !matches!(a.config, ConfigKind::Flat | ConfigKind::FlatTop5 | ConfigKind::FlatTop5V2)
        && !a.pixels
        && is_jpeg_file(&a.input)
    {
        let raw = std::fs::read(&a.input).map_err(|e| format!("{}: {e}", a.input.display()))?;
        if jpeg::is_jpeg(&raw) {
            return compress_jpeg(&a, raw);
        }
    }
    let t0 = Instant::now();
    let img = image::load(&a.input)?;
    let load_time = t0.elapsed();
    let raw_bytes = img.samples.len() * (img.bits as usize / 8);
    // One fixed preset: the balanced model, same for every image.
    let tuning = Tuning::level(2);
    println!(
        "input   {}  ({}x{}, {} channel{}, {} bit, {:.2} MiB)",
        a.input.display(),
        img.width,
        img.height,
        img.channels,
        if img.channels == 1 { "" } else { "s" },
        img.bits,
        raw_bytes as f64 / (1024.0 * 1024.0)
    );
    let profile_label = match a.config {
        ConfigKind::Flat => "flat profile",
        ConfigKind::FlatTop5 => "flat profile + top 5 predictors",
        ConfigKind::FlatTop5V2 => "flat profile + top 5 predictors v2",
        _ => "fixed path",
    };
    let pred_label = if matches!(a.config, ConfigKind::FlatTop5 | ConfigKind::FlatTop5V2) {
        "5 predictors"
    } else {
        "30 predictors"
    };
    println!(
        "model   {}, {} contexts + {}, lr 2^-{}, count limit {}, colour {}",
        profile_label,
        tuning.model_mask.count_ones() + 6,
        pred_label,
        tuning.lr_shift,
        tuning.limit,
        color_name(ColorMode::Auto.resolved(img.channels, img.bits))
    );

    let profile = match a.config {
        ConfigKind::Flat => ImageProfile::Flat,
        ConfigKind::FlatTop5 => ImageProfile::FlatTop5,
        ConfigKind::FlatTop5V2 => ImageProfile::FlatTop5V2,
        _ => ImageProfile::Default,
    };
    let t1 = Instant::now();
    let coded = codec::encode_with_profile(&img, a.opts, suggest_ext(&a.input), tuning, profile)?;
    let enc_time = t1.elapsed();

    std::fs::write(&a.output, &coded).map_err(|e| format!("{}: {e}", a.output.display()))?;
    let pixels = img.width as u64 * img.height as u64;
    let bpp = coded.len() as f64 * 8.0 / pixels as f64;
    println!(
        "output  {}  {} bytes  ({:.2} bpp, {:.1}% of raw)",
        a.output.display(),
        coded.len(),
        bpp,
        100.0 * coded.len() as f64 / raw_bytes as f64
    );
    if a.compare_png {
        let mut best: Option<(usize, &str)> = None;
        match image::png_bytes(&img) {
            Ok(png) => best = Some((png.len(), "re-encoded")),
            Err(e) => println!("png     unavailable: {e}"),
        }
        if a.input
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("png"))
        {
            if let Ok(md) = std::fs::metadata(&a.input) {
                let n = md.len() as usize;
                if best.is_none_or(|(b, _)| n < b) {
                    best = Some((n, "input file"));
                }
            }
        }
        if let Some((n, label)) = best {
            println!(
                "png     {} bytes  ({:.2} bpp, {:.1}% of PNG, {label})",
                n,
                n as f64 * 8.0 / pixels as f64,
                100.0 * coded.len() as f64 / n as f64
            );
        }
    }
    println!(
        "time    load {:.2}s, encode {:.2}s ({:.2} Mpx/s)",
        load_time.as_secs_f64(),
        enc_time.as_secs_f64(),
        pixels as f64 / enc_time.as_secs_f64().max(1e-9) / 1e6
    );

    if a.verify {
        let t2 = Instant::now();
        let (back, _) = codec::decode(&coded)?;
        if back != img {
            return Err("verification failed: decoded image differs from input".into());
        }
        println!("verify  ok, bit exact ({:.2}s)", t2.elapsed().as_secs_f64());
    }
    Ok(())
}

fn compress_av2(a: &CompressArgs) -> Result<(), String> {
    let t0 = Instant::now();
    let stats = av2::transcode_obu(&a.input, &a.output, a.verify, &a.av2_cli)?;
    println!(
        "input   {}  ({} bytes, AVM OBU bitstream)",
        a.input.display(),
        stats.raw_obu
    );
    println!("model   AV2 profile: PAQI entropy stream via patched dav2d");
    println!(
        "output  {}  {} bytes  (PAQI stream {} bytes; saved {:+} bytes vs OBU, {:.1}% of OBU)",
        a.output.display(),
        stats.output,
        stats.stream,
        stats.raw_obu as i64 - stats.output as i64,
        100.0 * stats.output as f64 / stats.raw_obu as f64
    );
    if let Some(md5) = stats.verify_md5 {
        println!("verify  ok, dav2d decoded output identical (md5 {md5})");
    }
    println!("time    transcode {:.2}s", t0.elapsed().as_secs_f64());
    Ok(())
}

fn compress_jpeg(a: &CompressArgs, raw: Vec<u8>) -> Result<(), String> {
    let info = jpeg::info(&raw)?;
    let t0 = Instant::now();
    let outcome = jpeg::transcode(&raw)?;
    let elapsed = t0.elapsed();
    std::fs::write(&a.output, &outcome.bytes)
        .map_err(|e| format!("{}: {e}", a.output.display()))?;
    let ratio = 100.0 * outcome.bytes.len() as f64 / raw.len() as f64;
    println!(
        "input   {}  ({}x{}, {} component{}, {} bit JPEG, {:.2} MiB)",
        a.input.display(),
        info.width,
        info.height,
        info.components,
        if info.components == 1 { "" } else { "s" },
        info.precision,
        raw.len() as f64 / (1024.0 * 1024.0)
    );
    println!(
        "output  {}  {} bytes  ({:.1}% of JPEG)",
        a.output.display(),
        outcome.bytes.len(),
        ratio
    );
    println!(
        "mode    {}",
        match outcome.mode {
            jpeg::JpegMode::Coefficients => "lossless DCT coefficient transcode",
            jpeg::JpegMode::Raw => "stored as-is",
        }
    );
    if !outcome.note.is_empty() {
        println!("note    {}", outcome.note);
    }
    if a.compare_png {
        println!("png     n/a for JPEG transcode");
    }
    if a.verify {
        let back = if jpeg::is_container(&outcome.bytes) {
            jpeg::restore(&outcome.bytes)?
        } else {
            outcome.bytes.clone()
        };
        if back != raw {
            return Err("JPEG verification failed: reconstruction differs".into());
        }
        println!("verify  ok, original JPEG reconstructed bit-for-bit");
    }
    println!("time    transcode {:.2}s", elapsed.as_secs_f64());
    Ok(())
}

fn decompress_cmd(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut av2_cli = av2::Av2CliPaths::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i).ok_or("-o needs a path argument")?,
                ));
            }
            "--dav2d" => {
                i += 1;
                av2_cli.dav2d = Some(PathBuf::from(
                    args.get(i).ok_or("--dav2d needs a path argument")?,
                ));
            }
            "--dav2d-libdir" => {
                i += 1;
                av2_cli.dav2d_libdir = Some(PathBuf::from(
                    args.get(i).ok_or("--dav2d-libdir needs a path argument")?,
                ));
            }
            "--paqi-lib" => {
                i += 1;
                av2_cli.paqi_lib = Some(PathBuf::from(
                    args.get(i).ok_or("--paqi-lib needs a path argument")?,
                ));
            }
            s if s.starts_with('-') => return Err(format!("unknown option '{s}'")),
            s => {
                if input.is_some() {
                    return Err(format!("unexpected extra argument '{s}'"));
                }
                input = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }
    let input = input.ok_or("no input file given")?;
    if input
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("paqi"))
    {
        let output = output.unwrap_or_else(|| input.with_extension("y4m"));
        if same_file(&input, &output) {
            return Err("input and output refer to the same file".into());
        }
        let t0 = Instant::now();
        av2::decompress_paqi(&input, &output, &av2_cli)?;
        println!(
            "decoded {} -> {} (AV2/PAQI bitstream via patched dav2d)",
            input.display(),
            output.display()
        );
        println!("time    {:.2}s", t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let data = std::fs::read(&input).map_err(|e| format!("{}: {e}", input.display()))?;
    if jpeg::is_container(&data) || jpeg::is_jpeg(&data) {
        let t0 = Instant::now();
        let is_coeffs = jpeg::is_container(&data);
        let back = if is_coeffs {
            jpeg::restore(&data)?
        } else {
            data.clone()
        };
        let output = output.unwrap_or_else(|| default_jpeg_output(&input));
        if same_file(&input, &output) {
            return Err("input and output refer to the same file".into());
        }
        std::fs::write(&output, &back).map_err(|e| format!("{}: {e}", output.display()))?;
        let info = jpeg::info(&back)?;
        println!(
            "decoded {} bytes -> {} ({}x{}, {} component{}, {} bit JPEG)",
            data.len(),
            output.display(),
            info.width,
            info.height,
            info.components,
            if info.components == 1 { "" } else { "s" },
            info.precision
        );
        println!(
            "mode    {}",
            if is_coeffs {
                "lossless DCT coefficient reconstruction"
            } else {
                "stored as-is"
            }
        );
        println!("time    {:.2}s", t0.elapsed().as_secs_f64());
        return Ok(());
    }
    let t0 = Instant::now();
    let (img, header) = codec::decode(&data)?;
    let dec_time = t0.elapsed();

    let output = output.unwrap_or_else(|| default_output(&input, &header));
    if same_file(&input, &output) {
        return Err("input and output refer to the same file".into());
    }
    image::save(&img, &output)?;
    let pixels = img.width as u64 * img.height as u64;
    println!(
        "decoded {} bytes -> {} ({}x{}, {} channel{}, {} bit)",
        data.len(),
        output.display(),
        img.width,
        img.height,
        img.channels,
        if img.channels == 1 { "" } else { "s" },
        img.bits
    );
    println!(
        "time    {:.2}s ({:.2} Mpx/s), {:.2} bpp",
        dec_time.as_secs_f64(),
        pixels as f64 / dec_time.as_secs_f64().max(1e-9) / 1e6,
        data.len() as f64 * 8.0 / pixels as f64
    );
    Ok(())
}

fn default_jpeg_output(input: &Path) -> PathBuf {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let parent = input.parent().unwrap_or(Path::new("."));
    parent.join(format!("{stem}.out.jpg"))
}

fn is_jpeg_file(path: &Path) -> bool {
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut magic = [0u8; 2];
    f.read_exact(&mut magic).is_ok() && magic == [0xFF, 0xD8]
}

fn default_output(input: &Path, header: &codec::Header) -> PathBuf {
    let ext = match header.suggest_ext.to_ascii_lowercase().as_str() {
        "png" | "bmp" | "tif" | "tiff" | "ppm" | "pgm" | "pnm" | "tga" => {
            header.suggest_ext.to_ascii_lowercase()
        }
        _ => "png".to_string(),
    };
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("image");
    let parent = input.parent().unwrap_or(Path::new("."));
    parent.join(format!("{stem}.out.{ext}"))
}

fn info_cmd(args: &[String]) -> Result<(), String> {
    let input = args.first().ok_or("no input file given")?;
    let data = std::fs::read(input).map_err(|e| format!("{input}: {e}"))?;
    if jpeg::is_container(&data) || jpeg::is_jpeg(&data) {
        let info = jpeg::info(&data)?;
        println!("file      {input}");
        println!("size      {} bytes", data.len());
        println!(
            "image     {}x{}, {} component{}, {} bit JPEG",
            info.width,
            info.height,
            info.components,
            if info.components == 1 { "" } else { "s" },
            info.precision
        );
        println!(
            "mode      {}",
            match info.mode {
                jpeg::JpegMode::Coefficients => "lossless DCT coefficient transcode",
                jpeg::JpegMode::Raw => "stored as-is (original JPEG bytes)",
            }
        );
        if info.restart_interval > 0 {
            println!("restart   {}", info.restart_interval);
        }
        println!("original  {} bytes", info.original_size);
        if info.original_size > 0 {
            println!(
                "rate      {:.1}% of the original JPEG",
                100.0 * data.len() as f64 / info.original_size as f64
            );
        }
        return Ok(());
    }
    let h = codec::read_header(&data)?;
    println!("file      {input}");
    println!("size      {} bytes", data.len());
    println!(
        "image     {}x{}, {} channel{}, {} bit",
        h.width,
        h.height,
        h.channels,
        if h.channels == 1 { "" } else { "s" },
        h.bits
    );
    println!("colour    {}", color_name(h.color));
    if h.planar {
        println!("layout    16-bit planar (independent high/low byte planes)");
    }
    println!(
        "model     {} contexts + {} predictors, lr 2^-{}, count limit {}, tables {:+}",
        h.tuning.model_mask.count_ones(),
        if h.tuning.pred_experts {
            paqi::model::N_PRED_EXPERTS_V14
        } else {
            0
        },
        h.tuning.lr_shift,
        h.tuning.limit,
        h.tuning.table_delta
    );
    println!("checksum  {:08x}", h.crc);
    println!("suggested extension  .{}", h.suggest_ext);
    let pixels = h.width as u64 * h.height as u64;
    if pixels > 0 {
        println!(
            "rate      {:.2} bpp ({:.1}% of raw {:.1} bpp)",
            data.len() as f64 * 8.0 / pixels as f64,
            100.0 * (data.len() as f64 * 8.0) / (pixels as f64 * h.bits_per_pixel()),
            h.bits_per_pixel()
        );
    }
    Ok(())
}

fn color_name(mode: ColorMode) -> &'static str {
    match mode {
        ColorMode::Auto => "auto",
        ColorMode::None => "none",
        ColorMode::Diff => "G / R-G / B-G",
        ColorMode::Zigzag => "G / zig-zag(R-G) / zig-zag(B-G)",
        ColorMode::YCoCg => "YCoCg-R (Y / Co / Cg)",
        ColorMode::AlignedYCoCg => "aligned YCoCg-R (circular R/B shifts)",
        ColorMode::Best => "best of diff / YCoCg-R",
    }
}

fn same_file(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn suggest_ext(path: &Path) -> &'static str {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => "png",
        "bmp" => "bmp",
        "tif" | "tiff" => "tif",
        "ppm" => "ppm",
        "pgm" => "pgm",
        "pnm" => "pnm",
        "tga" => "tga",
        _ => "png",
    }
}
