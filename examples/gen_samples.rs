//! Generates deterministic synthetic benchmark images in `bench/`.

use std::path::Path;

use paq2d::image::{save, ImageData};

fn plasma(w: u32, h: u32) -> ImageData {
    let mut samples = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            let fx = x as f64 / 37.0;
            let fy = y as f64 / 41.0;
            let v =
                (fx.sin() + fy.cos() + (fx + fy).sin() + ((fx * fx + fy * fy).sqrt() * 0.7).cos())
                    * 0.25;
            let base = ((v * 0.5 + 0.5) * 255.0) as i32;
            samples.push((base.clamp(0, 255) * 3 / 2) as u16);
            samples.push(((base + 40).clamp(0, 255)) as u16);
            samples.push(((base + 90).clamp(0, 255)) as u16);
        }
    }
    ImageData {
        width: w,
        height: h,
        channels: 3,
        bits: 8,
        samples,
    }
}

fn graphics(w: u32, h: u32) -> ImageData {
    let mut samples = vec![0u16; (w * h * 3) as usize];
    let mut seed = 0x1234_5678u32;
    let mut rnd = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    // Background gradient.
    for y in 0..h {
        for x in 0..w {
            let v = (30 + (x * 20 / w) + (y * 20 / h)) as u16;
            let i = ((y * w + x) * 3) as usize;
            samples[i..i + 3].copy_from_slice(&[v, v + 12, 255 - v / 2]);
        }
    }
    let mut put = |x: u32, y: u32, rgb: [u16; 3]| {
        if x < w && y < h {
            let i = ((y * w + x) * 3) as usize;
            samples[i..i + 3].copy_from_slice(&rgb);
        }
    };
    // Flat rectangles and lines, like a UI.
    for _ in 0..60 {
        let bw = 20 + rnd() % 160;
        let bh = 14 + rnd() % 100;
        let x0 = rnd() % w;
        let y0 = rnd() % h;
        let col = [
            (rnd() % 256) as u16,
            (rnd() % 256) as u16,
            (rnd() % 256) as u16,
        ];
        for y in y0..(y0 + bh).min(h) {
            for x in x0..(x0 + bw).min(w) {
                put(x, y, col);
            }
        }
        for x in x0..(x0 + bw).min(w) {
            put(x, y0, [255, 255, 255]);
            put(x, (y0 + bh).min(h - 1), [0, 0, 0]);
        }
    }
    // "Text": rows of small dark blocks with occasional gaps.
    for row in 0..24 {
        let y0 = 40 + row * 22;
        let x0 = 30;
        for word in 0..18 {
            let len = 3 + rnd() % 9;
            let wx = x0 + word * 42;
            for k in 0..len {
                for dy in 0..10 {
                    for dx in 0..4 {
                        if rnd() % 5 != 0 {
                            put(wx + k * 5 + dx, y0 + dy, [15, 15, 20]);
                        }
                    }
                }
            }
        }
    }
    ImageData {
        width: w,
        height: h,
        channels: 3,
        bits: 8,
        samples,
    }
}

fn gray16(w: u32, h: u32) -> ImageData {
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let dx = x as i64 - w as i64 / 2;
            let dy = y as i64 - h as i64 / 2;
            let r = ((dx * dx + dy * dy) as f64).sqrt();
            let v = (32768.0 + 30000.0 * (r / 90.0).sin()) as u16;
            samples.push(v);
        }
    }
    ImageData {
        width: w,
        height: h,
        channels: 1,
        bits: 16,
        samples,
    }
}

fn main() {
    let dir = Path::new("bench");
    std::fs::create_dir_all(dir).expect("create bench dir");
    let jobs: Vec<(&str, ImageData)> = vec![
        ("synthetic_plasma.png", plasma(512, 512)),
        ("synthetic_graphics.png", graphics(800, 600)),
        ("synthetic_gray16.png", gray16(512, 512)),
    ];
    for (name, img) in jobs {
        let path = dir.join(name);
        save(&img, &path).expect("save sample");
        println!("wrote {}", path.display());
    }
}
