use std::time::Instant;

use paqi::codec::{self, EncodeOptions};
use paqi::image;
use paqi::model::{Tuning, N_MODELS};

fn variants() -> Vec<(String, Tuning)> {
    let base = Tuning::default();
    let mut v: Vec<(String, Tuning)> = Vec::new();
    v.push(("full".into(), base));
    for level in [1u8, 2] {
        v.push((format!("level{level}"), Tuning::level(level)));
    }
    v.push((
        "full-pred-off".into(),
        Tuning {
            pred_experts: false,
            ..base
        },
    ));
    v.push((
        "full+mixmed".into(),
        Tuning {
            mix_med: true,
            ..base
        },
    ));
    for limit in [7u32, 31, 63] {
        v.push((format!("limit{limit}"), Tuning { limit, ..base }));
    }
    for lr in [11u32, 13] {
        v.push((
            format!("lr{lr}"),
            Tuning {
                lr_shift: lr,
                ..base
            },
        ));
    }
    for delta in [-2i32, -1, 1] {
        v.push((
            format!("tables{delta:+}"),
            Tuning {
                table_delta: delta,
                ..base
            },
        ));
    }
    let no_run = base.model_mask & !(1 << 16);
    v.push((
        "full-run-off".into(),
        Tuning {
            model_mask: no_run,
            ..base
        },
    ));
    let no_quad = base.model_mask & !(1 << 8);
    v.push((
        "full-no-quad".into(),
        Tuning {
            model_mask: no_quad,
            ..base
        },
    ));
    v
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args
        .first()
        .cloned()
        .unwrap_or_else(|| "bench/kodim15.png".into());
    let img = image::load(std::path::Path::new(&path)).expect("load image");
    println!(
        "{path}: {}x{} {}ch {}bit ({} samples, {} models max)",
        img.width,
        img.height,
        img.channels,
        img.bits,
        img.samples.len(),
        N_MODELS
    );

    let mut results = Vec::new();
    for (name, tuning) in variants() {
        let t = Instant::now();
        let coded =
            codec::encode_with(&img, EncodeOptions::default(), "png", tuning).expect("encode");
        let secs = t.elapsed().as_secs_f64();
        println!("{name:16} {:>9} bytes  {:>6.2}s", coded.len(), secs);
        results.push((name, coded.len(), tuning));
    }
    results.sort_by_key(|r| r.1);
    println!(
        "\nbest: {} {} bytes (tuning {:?})",
        results[0].0, results[0].1, results[0].2
    );
    let (_, _, best) = results[0];
    let coded = codec::encode_with(&img, EncodeOptions::default(), "png", best).unwrap();
    let (back, _) = codec::decode(&coded).unwrap();
    assert_eq!(back, img, "tuned roundtrip mismatch");
    println!("roundtrip with best tuning: ok");
}
