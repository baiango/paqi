use std::path::Path;
use std::time::Instant;

use paqi::codec::{self, EncodeOptions};
use paqi::image;
use paqi::model::{Tuning, ALL_MODELS, N_MODELS, N_PRED_EXPERTS};

const NAMES: [&str; 20] = [
    "order-0",
    "order-1 left",
    "order-2 left",
    "order-3 left",
    "left+up",
    "up+upleft",
    "cross pair (2ch)",
    "MED+gradients",
    "quant 2x2",
    "quant 3x2",
    "vertical 3",
    "gradient signs",
    "cross channel",
    "cross channel 2",
    "low resolution",
    "MED errors",
    "run length",
    "8x8 block phase",
    "4:2:0 chroma",
    "4:2:0 luma 2x2",
];

fn main() {
    let paths = [
        "bench/kodim15.png",
        "bench/kodim23.png",
        "bench/photo.png",
        "bench/synthetic_graphics.png",
    ];
    let imgs: Vec<_> = paths
        .iter()
        .map(|p| image::load(Path::new(p)).expect("load"))
        .collect();
    let base = Tuning::default();

    let t = Instant::now();
    let full = total(&imgs, base);
    let full_secs = t.elapsed().as_secs_f64();
    println!(
        "full {N_MODELS}-context + {N_PRED_EXPERTS}-predictor model: {full} bytes ({full_secs:.1}s)"
    );
    println!();
    println!("ablate one model (positive = removing it hurts, i.e. it helps):");

    let mut deltas = Vec::new();
    for (i, name) in NAMES.iter().enumerate() {
        let tuning = Tuning {
            model_mask: ALL_MODELS & !(1u32 << i),
            ..base
        };
        let size = total(&imgs, tuning);
        deltas.push((i, size as i64 - full as i64));
        println!(
            "  {:>2} {:<18} {:>8} bytes  {:+.2}%",
            i,
            name,
            size,
            100.0 * (size as f64 - full as f64) / full as f64
        );
    }

    for (label, tuning) in [
        (
            "no predictor experts",
            Tuning {
                pred_experts: false,
                ..base
            },
        ),
        (
            "no match model",
            Tuning {
                use_match: false,
                ..base
            },
        ),
        (
            "no indirect model",
            Tuning {
                use_indirect: false,
                ..base
            },
        ),
        (
            "no match + indirect",
            Tuning {
                use_match: false,
                use_indirect: false,
                ..base
            },
        ),
        ("level 2 (14 ctx)", Tuning::level(2)),
        ("level 1 (7 ctx)", Tuning::level(1)),
    ] {
        let t = Instant::now();
        let size = total(&imgs, tuning);
        println!(
            "  {:<22} {:>8} bytes  {:+.2}%  ({:.1}s)",
            label,
            size,
            100.0 * (size as f64 - full as f64) / full as f64,
            t.elapsed().as_secs_f64()
        );
    }

    println!();
    deltas.sort_by_key(|d| -d.1);
    println!("biggest contributors:");
    for (i, d) in deltas.iter().take(10) {
        println!(
            "  {:>2} {:<18} {:+.2}%",
            i,
            NAMES[*i],
            100.0 * *d as f64 / full as f64
        );
    }
    println!("harmful (removing helps):");
    for (i, d) in deltas.iter().filter(|d| d.1 < 0) {
        println!(
            "  {:>2} {:<18} {:+.2}%",
            i,
            NAMES[*i],
            100.0 * *d as f64 / full as f64
        );
    }
}

fn total(imgs: &[paqi::ImageData], tuning: Tuning) -> usize {
    imgs.iter()
        .map(|img| {
            codec::encode_with(img, EncodeOptions::default(), "png", tuning)
                .expect("encode")
                .len()
        })
        .sum()
}
