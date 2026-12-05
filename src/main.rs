use std::path::{Path, PathBuf};
use std::time::Instant;

use paqi::codec::{self, EncodeOptions};
use paqi::image::{self, ColorMode};
use paqi::model::Tuning;

const USAGE: &str = "\
paqi - a 2D context-mixing lossless image compressor

USAGE:
  paqi compress <image> [-o <out.paq>] [--level 1|2|3] [--no-rct] [--verify] [--compare-png]
  paqi decompress <file.paq> [-o <out.png>]
  paqi info <file.paq>

OPTIONS:
  -o, --output <path>   output file
  -l, --level <1..3>    effort: 1 fast, 2 balanced, 3 full model (default)
      --rct             force the G / R-G / B-G residual transform
      --no-rct          disable the colour transform
      --color <mode>    auto (default), none, diff, zigzag, ycocg, best
      --verify          decode in memory and check the result is bit exact
      --compare-png     also encode a PNG and report the size ratio
  -h, --help            show this help

The compressor models image pixels in 2D with a PAQ-style context mixer:
neighbourhood, gradient/MED and inter-channel contexts plus a match model are
mixed by a logistic network and coded with a binary arithmetic coder.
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

struct CompressArgs {
    input: PathBuf,
    output: PathBuf,
    opts: EncodeOptions,
    level: u8,
    verify: bool,
    compare_png: bool,
}

fn parse_compress_args(args: &[String]) -> Result<CompressArgs, String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut color = ColorMode::Auto;
    let mut level = 3u8;
    let mut verify = false;
    let mut compare_png = false;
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
            "-l" | "--level" => {
                i += 1;
                let v = args.get(i).ok_or("--level needs a value")?;
                level = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid level '{v}' (expected 1, 2 or 3)"))?;
                if !(1..=3).contains(&level) {
                    return Err(format!("invalid level {level} (expected 1, 2 or 3)"));
                }
            }
            "--rct" => color = ColorMode::Diff,
            "--no-rct" => color = ColorMode::None,
            "--color" => {
                i += 1;
                let v = args.get(i).ok_or("--color needs a value")?;
                color = match v.to_ascii_lowercase().as_str() {
                    "auto" => ColorMode::Auto,
                    "none" => ColorMode::None,
                    "diff" | "rct" => ColorMode::Diff,
                    "zigzag" | "zz" => ColorMode::Zigzag,
                    "ycocg" | "ycocg-r" => ColorMode::YCoCg,
                    "best" => ColorMode::Best,
                    other => {
                        return Err(format!(
                            "invalid colour mode '{other}' (auto, none, diff, zigzag, ycocg, best)"
                        ))
                    }
                };
            }
            "--verify" => verify = true,
            "--compare-png" | "--stats" => compare_png = true,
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
    let output = output.unwrap_or_else(|| input.with_extension("paq"));
    Ok(CompressArgs {
        input,
        output,
        opts: EncodeOptions { color },
        level,
        verify,
        compare_png,
    })
}

fn compress_cmd(args: &[String]) -> Result<(), String> {
    let a = parse_compress_args(args)?;
    if same_file(&a.input, &a.output) {
        return Err("input and output refer to the same file".into());
    }
    let t0 = Instant::now();
    let img = image::load(&a.input)?;
    let load_time = t0.elapsed();
    let raw_bytes = img.samples.len() * (img.bits as usize / 8);
    let tuning = Tuning::level(a.level);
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
    println!(
        "model   level {}, {} contexts, lr 2^-{}, count limit {}, colour {}",
        a.level,
        tuning.model_mask.count_ones(),
        tuning.lr_shift,
        tuning.limit,
        color_name(if a.opts.color == ColorMode::Auto {
            a.opts.color.resolved(img.channels)
        } else {
            a.opts.color
        })
    );

    let t1 = Instant::now();
    let coded = codec::encode_with(&img, a.opts, suggest_ext(&a.input), tuning)?;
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
    if a.opts.color == ColorMode::Best {
        let chosen = codec::read_header(&coded)?.color;
        println!("chosen  {}", color_name(chosen));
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

fn decompress_cmd(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(
                    args.get(i).ok_or("-o needs a path argument")?,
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
    let data = std::fs::read(&input).map_err(|e| format!("{}: {e}", input.display()))?;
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
    println!(
        "model     {} contexts, lr 2^-{}, count limit {}, tables {:+}",
        h.tuning.model_mask.count_ones(),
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
