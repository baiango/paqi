//! Estimate the compression cost of freezing all online learning.
//!
//! 1. same-image: train on an image, freeze the model, encode the same image.
//! 2. cross-image: train on one half of Kodak, freeze, encode the other half.
//!
//! Match/indirect models are disabled so only the fixed probability tables and
//! mixer/APM state remain; this is the optimistic case where the static tables
//! are already fully populated.

use std::path::Path;
use std::time::Instant;

use paqi::arith::Encoder;
use paqi::image::{self, color_forward, ColorMode};
use paqi::model::{Model, Tuning};
use paqi::ImageData;

fn load(path: &str) -> ImageData {
    let mut img = image::load(Path::new(path)).expect("load");
    color_forward(&mut img, ColorMode::YCoCg);
    img
}

fn encode(img: &ImageData, model: &mut Model) -> usize {
    let mut enc = Encoder::new();
    let (w, h, ch) = (
        img.width as usize,
        img.height as usize,
        img.channels as usize,
    );
    let mut idx = 0usize;
    for y in 0..h {
        for x in 0..w {
            for c in 0..ch {
                let byte = img.samples[idx] as u8;
                idx += 1;
                model.start_byte(img, x, y, c, 0);
                for k in 0..8 {
                    let bit = ((byte >> (7 - k)) & 1) as u32;
                    let p = model.predict() as u32;
                    enc.encode(bit, p);
                    model.update(bit);
                }
                model.end_byte(byte);
            }
        }
    }
    enc.finish().len()
}

fn tuning() -> Tuning {
    Tuning {
        use_match: false,
        use_indirect: false,
        ..Tuning::default()
    }
}

fn kodak(i: usize) -> ImageData {
    load(&format!("bench/kodak/kodim{:02}.png", i))
}

fn main() {
    let tune = tuning();

    // Same-image oracle: tables trained on the image itself.
    let mut adaptive = 0usize;
    let mut frozen_size = 0usize;
    let mut t_adaptive = 0.0f64;
    let mut t_frozen = 0.0f64;
    for i in 1..=6 {
        let img = kodak(i);
        let n = img.samples.len();
        let mut m = Model::new_with(n, tune);
        let t = Instant::now();
        adaptive += encode(&img, &mut m); // adaptive baseline
        t_adaptive += t.elapsed().as_secs_f64();
        let mut train = Model::new_with(n, tune);
        encode(&img, &mut train); // train
        let mut frozen = train;
        frozen.freeze();
        let t = Instant::now();
        frozen_size += encode(&img, &mut frozen);
        t_frozen += t.elapsed().as_secs_f64();
    }
    println!(
        "same-image oracle: adaptive {:>8} ({:.2}s)  frozen {:>8} ({:.2}s)  +{:.2}%",
        adaptive,
        t_adaptive,
        frozen_size,
        t_frozen,
        100.0 * (frozen_size as f64 - adaptive as f64) / adaptive as f64
    );

    // Cross-image: train on 01..08, test on 09..16.
    let train_imgs: Vec<ImageData> = (1..=8).map(kodak).collect();
    let n = train_imgs[0].samples.len();
    let mut trainer = Model::new_with(n, tune);
    for img in &train_imgs {
        encode(img, &mut trainer);
    }
    trainer.freeze();
    let mut test_adaptive = 0usize;
    let mut test_frozen = 0usize;
    let mut t_test_adaptive = 0.0f64;
    let mut t_test_frozen = 0.0f64;
    for i in 9..=16 {
        let img = kodak(i);
        let mut fresh = Model::new_with(img.samples.len(), tune);
        let t = Instant::now();
        test_adaptive += encode(&img, &mut fresh);
        t_test_adaptive += t.elapsed().as_secs_f64();
        let t = Instant::now();
        test_frozen += encode(&img, &mut trainer);
        t_test_frozen += t.elapsed().as_secs_f64();
    }
    println!(
        "cross-image:      adaptive {:>8} ({:.2}s)  frozen {:>8} ({:.2}s)  +{:.2}%",
        test_adaptive,
        t_test_adaptive,
        test_frozen,
        t_test_frozen,
        100.0 * (test_frozen as f64 - test_adaptive as f64) / test_adaptive as f64
    );
}
