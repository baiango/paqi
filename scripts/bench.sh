#!/usr/bin/env bash
# Build, generate/download sample images and compare paq2d against PNG.
set -euo pipefail
cd "$(dirname "$0")/.."

BIN=./target/release/paq2d
if [ ! -x "$BIN" ]; then
  cargo build --release
fi
mkdir -p bench

# Synthetic samples (always available, no network).
cargo run --release --quiet --example gen_samples

# The Kodak lossless test set, if curl and network access are available.
for i in 05 15 19 23; do
  f="bench/kodim$i.png"
  if [ ! -f "$f" ] && command -v curl >/dev/null 2>&1; then
    curl -sL --max-time 60 -o "$f" "https://r0k.us/graphics/kodak/kodak/kodim$i.png" || rm -f "$f"
  fi
done

printf '%-28s %12s %12s %8s\n' "image" "paq2d" "png" "vs png"
for f in bench/*.png; do
  case "$f" in
    *.out.png) continue ;;
  esac
  out="${f%.png}.paq"
  line=$("$BIN" compress "$f" -o "$out" --compare-png 2>/dev/null)
  size=$(printf '%s\n' "$line" | awk '/^output/{print $3}')
  png=$(printf '%s\n' "$line" | awk '/^png/{print $2}')
  ratio=$(printf '%s\n' "$line" | awk '/^png/{for(i=1;i<=NF;i++) if($i ~ /%/) {gsub(/,|%/,"",$i); print $i; exit}}')
  printf '%-28s %12s %12s %7s%%\n' "$(basename "$f")" "$size" "$png" "$ratio"
done
