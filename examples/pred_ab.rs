use std::path::Path;
use std::time::Instant;

use paqi::codec::{self, EncodeOptions};
use paqi::image;
use paqi::model::Tuning;

/// Compare the pixel model with and without the predictor experts.
fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "bench/photo.png".into());
    let img = image::load(Path::new(&path)).expect("load image");
    let base = Tuning::default();

    let run = |tuning| {
        let t = Instant::now();
        let bytes = codec::encode_with(&img, EncodeOptions::default(), "png", tuning)
            .expect("encode")
            .len();
        (bytes, t.elapsed().as_secs_f64())
    };
    let (off, off_s) = run(Tuning {
        pred_experts: false,
        ..base
    });
    let (on, on_s) = run(base);
    println!("{path}");
    println!("  predictors off {off:>9} bytes  {off_s:5.2}s");
    println!("  predictors on  {on:>9} bytes  {on_s:5.2}s");
    println!(
        "  change {:+.2}%",
        100.0 * (on as f64 - off as f64) / off as f64
    );
}
