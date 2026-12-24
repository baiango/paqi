# Measuring PAQI image-encoding instructions

This note records the measurement method used for the v19 low-contrast gate:
the exact number of CPU instructions executed while encoding the fixed
low-contrast corpus. The recorded results and per-file byte deltas are in
`README.md` and `docs/lowcontrast_manifest.json`.

## What is measured

The boundary is **encoding only**, with all input samples already loaded:

1. Load every PNG in the corpus before measurement starts.
2. Read `ri_instructions` from the current process with
   `proc_pid_rusage(getpid(), RUSAGE_INFO_V6, ...)`.
3. Encode every preloaded image with the same path as the image CLI:
   `paqi::codec::encode_with(image, EncodeOptions::default(), "png", Tuning::level(2))`.
4. Read `ri_instructions` again immediately after the encode loop.
5. Report the difference.

PNG file loading, output-file I/O, decode verification, and shell startup are
outside the measured interval. Decode verification is run after the second
counter read so it cannot affect the instruction count.

The same program is used to measure the control and candidate builds. It is
built with the repository's release profile (`opt-level = 2`, LTO, one codegen
unit).

## Why `proc_pid_rusage`

On macOS, `struct rusage_info_v6` contains `ri_instructions`, an exact retired
instruction count maintained by the process. It is available unprivileged and
does not depend on sampling, so it is preferred over `xctrace` CPU Counters
for this gate. The `xctrace` CPU Counters template was tested during setup,
but its 1 ms sampling drops events under load and only exposed derived
bottleneck metrics in the available template, making absolute instruction
totals unsuitable.

`proc_pid_rusage(pid, RUSAGE_INFO_V6, buffer)` fills a `rusage_info_v6`
structure. In the harness below, a `[u64; 64]` buffer is sufficient:

- `ri_instructions` is at byte offset 256 (`buf[32]`)
- `ri_cycles` is at byte offset 264 (`buf[33]`), but was not used in the final
  gate

The counter was calibrated with a known AArch64 loop (`subs` + `b.ne`):
1,000,000 iterations reported roughly 15 M instructions including startup,
400,000,000 iterations reported about 815 M, and 1,000,000,000 iterations
reported about 2.04 B.

## Harness

Create a temporary release example in the checkout being measured (for example
`examples/eval_corpus.rs`) with this source, build it with
`cargo build --release --example eval_corpus`, and delete the temporary file
after measurement if the working tree must remain clean.

```rust
use std::path::Path;
use std::time::Instant;

extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
}

fn rusage() -> (u64, u64) {
    let mut buf = [0u64; 64];
    let r = unsafe { proc_pid_rusage(std::process::id() as i32, 6, buf.as_mut_ptr()) };
    if r != 0 {
        panic!("proc_pid_rusage failed");
    }
    (buf[32], buf[33])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.is_empty() {
        eprintln!("usage: paqi-eval-corpus <dir-or-files...>");
        std::process::exit(2);
    }

    let mut files: Vec<String> = Vec::new();
    for a in &args[1..] {
        let p = Path::new(a);
        if p.is_dir() {
            let mut v: Vec<_> = std::fs::read_dir(p)
                .unwrap()
                .map(|e| e.unwrap().path().to_string_lossy().into_owned())
                .filter(|s| s.ends_with(".png"))
                .collect();
            v.sort();
            files.extend(v);
        } else {
            files.push(a.clone());
        }
    }

    // Preload outside the measured interval.
    let mut imgs = Vec::new();
    for f in &files {
        let img = paqi::image::load(Path::new(f)).unwrap();
        imgs.push((f.clone(), img));
    }

    let tuning = paqi::Tuning::level(2);
    let (ins0, _cyc0) = rusage();
    let t0 = Instant::now();
    let mut total = 0usize;
    let mut coded_list = Vec::new();

    for (f, img) in &imgs {
        let coded = paqi::codec::encode_with(
            img,
            paqi::EncodeOptions::default(),
            "png",
            tuning,
        )
        .unwrap();
        total += coded.len();
        println!("FILE {} {}", f, coded.len());
        coded_list.push(coded);
    }

    let (ins1, _cyc1) = rusage();
    eprintln!("TOTAL_BYTES {}", total);
    eprintln!("ELAPSED {:.3}", t0.elapsed().as_secs_f64());
    eprintln!("INSTRUCTIONS {}", ins1 - ins0);

    // Verification is outside the measured interval.
    if std::env::var("PAQI_VERIFY").ok().as_deref() == Some("1") {
        for ((f, img), coded) in imgs.iter().zip(coded_list.iter()) {
            let (back, _hdr) = paqi::codec::decode(coded).unwrap();
            assert_eq!(&back, img, "decode mismatch for {}", f);
            eprintln!("VERIFY_OK {}", f);
        }
    }
}
```

## Running the gate

From the repository root, build the release library/CLI/example:

```sh
cargo build --release --bin paqi --example eval_corpus
```

Run the fixed corpus with exact decode verification:

```sh
PAQI_VERIFY=1 ./target/release/examples/eval_corpus <corpus-dir> \
  > <candidate-files.txt> 2> <candidate-summary.txt>
```

The corpus files, hashes, baseline byte sizes, and accepted byte sizes are
listed in `docs/lowcontrast_manifest.json`. The fixed set is:

- `BG (1).png`, `BG (10).png`, `BG (265).png`, `BG (88).png`
- `grad_gray_8.png`, `grad_gray_16.png`, `grad_rgb_low.png`, `solid_gray.png`

`VERIFY_OK` must appear for all eight files, and the total bytes must be below
the manifest's `baseline_total_bytes`.

For the general benchmark non-regression check, compress every `bench/*.png`
file with `./target/release/paqi compress <image> -o <out.paq>` and compare the
resulting sizes against the baseline totals; the v19 path must leave every
general benchmark image byte-identical in size.

## Recorded results

For the v19 gate on baseline `117d479` versus the accepted R01–R10 build,
measured back-to-back on a quiet machine with the same harness:

- Corpus bytes: `5,741,353 -> 5,701,243` (`-40,110 B`)
- Encoding instructions: `243,846,035,482 -> 164,599,546,694`
  (`-79,246,488,788`, `-32.5%`)
- Encode-loop wall time: `61.400 s -> 41.361 s` (`-20.039 s`, `-32.6%`,
  about `1.48x` faster)
- Per-file instruction and time details are reproducible with the harness
  above; the structural shortcut files drop from seconds to a few
  milliseconds each, and RGBA alpha shortcuts reduce the background-image
  work as well.
- General benchmark total: `2,270,552 B` (baseline `2,272,635 B`, delta
  `-2,083 B`; RGBA screens improve too).

## Notes on reliability

- Run the harness as a single process with preloaded inputs; do not include
  decode or file output inside the measured interval.
- Measure the control and candidate builds **back-to-back on a quiet machine**.
  On this setup, heavy concurrent CPU load inflated the observed
  `ri_instructions` and wall-time numbers; the figures in `README.md` and
  `docs/lowcontrast_manifest.json` are from a clean control/candidate pair.
- Keep the control and candidate builds on the same source base, toolchain,
  release profile, and harness source.
- Use a fresh process per measured build to avoid allocator/cache warmup
  differences between runs.
- Report both instructions and elapsed time; instructions show work reduction,
  while wall time shows the practical speedup.
