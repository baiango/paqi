use std::path::Path;

fn main() {
    for path in std::env::args().skip(1) {
        let data = std::fs::read(&path).expect("read");
        match paqi::jpeg::transcode(&data) {
            Ok(out) => {
                let restored = if paqi::jpeg::is_container(&out.bytes) {
                    paqi::jpeg::restore(&out.bytes).expect("restore")
                } else {
                    out.bytes.clone()
                };
                let exact = restored == data;
                let pct = 100.0 * out.bytes.len() as f64 / data.len() as f64;
                println!(
                    "{:<40} {:>8} -> {:>8} ({:5.1}%) {:?} exact={} {}",
                    Path::new(&path).file_name().unwrap().to_string_lossy(),
                    data.len(),
                    out.bytes.len(),
                    pct,
                    out.mode,
                    exact,
                    out.note
                );
                assert!(exact, "not exact: {path}");
            }
            Err(e) => println!("{path}: error: {e}"),
        }
    }
}
