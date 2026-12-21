#!/usr/bin/env python3
"""Generate and run the persistent paqi image benchmark.

The benchmark stores generator scripts only. Each run copies every
bench/image_benchmark/round*/g*/gen_*.py script into a temporary directory,
executes it to produce its PNG, then encodes that PNG with
./target/release/paqi (--compare-png --verify) and prints per-image,
per-round and total results.
"""
import glob
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCH = os.path.join(ROOT, "bench", "image_benchmark")
BIN = os.path.join(ROOT, "target", "release", "paqi")


def main():
    scripts = []
    for path in glob.glob(os.path.join(BENCH, "round*", "g*", "**", "gen_*.py"), recursive=True):
        rel = os.path.relpath(path, BENCH)
        parts = rel.split(os.sep)
        rnd = int(parts[0][5:])
        group = parts[1]
        role = "control" if "controls" in parts else "adversarial"
        slug = os.path.basename(path)[4:-3]
        scripts.append((rnd, group, role, slug, path))
    scripts.sort()

    if not os.path.exists(BIN):
        subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)

    by_round = {}
    by_role = {}
    rows = []
    for rnd, group, role, slug, script in scripts:
        with tempfile.TemporaryDirectory(prefix="paqi_bench_") as td:
            # Some generators save to repo-relative legacy paths such as
            # bench/synth/g1/x.png or bench/synth3/g2/x.png; pre-create them.
            for name in ("synth", f"synth{rnd}"):
                for gg in ("g1", "g2", "g3"):
                    os.makedirs(os.path.join(td, "bench", name, gg), exist_ok=True)
                    os.makedirs(os.path.join(td, "bench", name, gg, "controls"), exist_ok=True)
            dst = os.path.join(td, "gen.py")
            shutil.copy2(script, dst)
            g = subprocess.run([sys.executable, dst], cwd=td, capture_output=True, text=True, timeout=120)
            if g.returncode != 0:
                print(f"GEN FAIL {rnd}/{group}/{slug}\n{g.stdout}\n{g.stderr}")
                sys.exit(1)
            pngs = glob.glob(os.path.join(td, "**", "*.png"), recursive=True)
            if not pngs:
                print(f"NO PNG {rnd}/{group}/{slug}")
                sys.exit(1)
            png_path = next((p for p in pngs if os.path.basename(p) == slug + ".png"), pngs[0])
            png_bytes = os.path.getsize(png_path)
            out = os.path.join(td, "out.paq")
            r = subprocess.run([BIN, "compress", png_path, "-o", out, "--compare-png", "--verify"],
                               capture_output=True, text=True)
            if r.returncode != 0 or "verify  ok" not in r.stdout:
                print(f"FAIL {rnd}/{group}/{slug}\n{r.stdout}\n{r.stderr}")
                sys.exit(1)
            paq = os.path.getsize(out)
        key = f"round{rnd}/{group}/{slug}"
        rows.append((key, paq, png_bytes))
        for d, k in ((by_round, rnd), (by_role, role)):
            a = d.setdefault(k, [0, 0, 0])
            a[0] += paq
            a[1] += png_bytes
            a[2] += 1

    print(f"{'image':48s} {'paqi':>9s} {'png':>9s} {'ratio':>7s}")
    for key, paq, png in rows:
        print(f"{key:48s} {paq:9d} {png:9d} {paq / png:7.2f}")
    print("\nPer round:")
    for k in sorted(by_round):
        p, g, n = by_round[k]
        print(f"  round{k}: n={n:2d} paqi={p:9d} png={g:9d} ratio={p / g:.2f}")
    print("\nPer role:")
    for k in sorted(by_role):
        p, g, n = by_role[k]
        print(f"  {k}: n={n:2d} paqi={p:9d} png={g:9d} ratio={p / g:.2f}")
    tp = sum(x[1] for x in rows)
    tg = sum(x[2] for x in rows)
    print(f"\nTOTAL: n={len(rows)} paqi={tp} png={tg} ratio={tp / tg:.2f}")


if __name__ == "__main__":
    main()
