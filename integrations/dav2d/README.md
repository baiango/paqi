# dav2d PAQI entropy-decoder integration

This directory keeps the PAQI integration as a source patch against upstream
dav2d instead of vendoring or rewriting dav2d in Rust.

- Upstream: https://code.videolan.org/videolan/dav2d
- Pinned commit in testing: `6fbce20`
- License: BSD 2-Clause (see `COPYING` in this directory)

## Build patched dav2d

```sh
git clone https://code.videolan.org/videolan/dav2d
cd dav2d
git checkout 6fbce20
git apply /path/to/paqi/integrations/dav2d/dav2d_paqi.patch
meson setup build -Denable_asm=false -Denable_tests=false \
      -Denable_examples=false -Denable_docs=false -Dbitdepths=8 \
      -Dbuildtype=release
ninja -C build
```

`-Denable_asm=false` is required because the patch hooks the C `msac` reader.
The tested macOS build produces `build/src/libdav2d.1.dylib` (~1.0 MB) and a
~53 KB CLI; on Linux the shared library uses the platform `.so` name. The C
hook uses POSIX `dlopen`/`dlsym` and currently supports single-frame,
single-trailing-tile OBUs.

## Pipeline

1. `avmenc` from `avm-fast` remains the encoder and emits a normal AV2 OBU.
2. `scripts/dav2d_paqi_recompress.py` runs patched dav2d once with
   `PAQI_ENCODE=<stream>` on the OBU to recover its syntax decisions and write
   the PAQI entropy stream, then replaces the trailing single-tile payload with
   the PAQI stream while updating the OBU length field. The result is `.paqi`.
3. Patched dav2d with `PAQI_DECODE=inline` decodes the `.paqi` file directly:
   its `msac_init` points the PAQI decoder at the tile payload and its C msac
   entry points consume PAQI decisions instead of range-coded symbols.

Environment variables:

- `PAQI_ENCODE=<path>`: record dav2d decisions into a PAQI stream (transcode mode).
- `PAQI_DECODE=inline|<path>`: consume a PAQI stream instead of msac decoding.
- `PAQI_ENTROPY_LIB=<path>`: path to the shared PAQI library (`.dylib` on macOS,
  `.so` on Linux; built by `cargo build --release` in PAQI).
- `DYLD_LIBRARY_PATH=<build/src>` on macOS or `LD_LIBRARY_PATH=<build/src>` on
  Linux: find patched `libdav2d` when using the CLI.
