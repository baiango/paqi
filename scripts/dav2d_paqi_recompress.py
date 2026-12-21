#!/usr/bin/env python3
"""Recompress an AVM OBU bitstream into a PAQI entropy-coded OBU using dav2d.

The encoder remains avm-fast's avmenc (it emits a normal range-coded OBU).
Run this tool once with the PAQI-enabled dav2d build to transcode the OBU tile
payload into a PAQI entropy stream; the resulting .paqi file is then decoded
directly by the same patched dav2d with PAQI_DECODE=inline.

Environment:
  DAV2D               path to the patched dav2d CLI
  DAV2D_LIBDIR        optional directory containing libdav2d (for DYLD_LIBRARY_PATH)
  PAQI_ENTROPY_LIB    path to libpaqi.dylib (default: target/release/libpaqi.dylib)
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def uleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def parse_obus(d: bytes):
    pos = 0
    recs = []
    while pos < len(d):
        start = pos
        length = 0
        shift = 0
        while True:
            b = d[pos]
            pos += 1
            length |= (b & 0x7F) << shift
            shift += 7
            if not (b & 0x80):
                break
        lfs = pos - start
        ps = pos
        end = ps + length
        if end > len(d):
            raise ValueError("bad OBU framing")
        recs.append((start, lfs, ps, end))
        pos = end
    return recs


def transcode(obu: Path, out: Path, dav2d: str, lib: str, libdir: str | None):
    d = obu.read_bytes()
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        stream_path = Path(tf.name)
    try:
        env = dict(os.environ)
        env["PAQI_ENTROPY_LIB"] = lib
        env["PAQI_ENCODE"] = str(stream_path)
        if libdir:
            old = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = libdir + ((":" + old) if old else "")
        p = subprocess.run(
            [dav2d, "-q", "-i", str(obu), "--muxer", "null"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode(errors="replace"))
        m = re.search(rb"PAQI_ENCODE stream bytes=(\d+) tile=(\d+)", p.stderr)
        if not m:
            raise RuntimeError("missing PAQI_ENCODE stats: " + p.stderr.decode(errors="replace"))
        stream = stream_path.read_bytes()
    finally:
        stream_path.unlink(missing_ok=True)
    tile_size = int(m.group(2))
    tile_start = len(d) - tile_size
    rec = next((r for r in parse_obus(d) if r[2] <= tile_start <= r[3]), None)
    if rec is None:
        raise RuntimeError("tile OBU not found")
    start, lfs, ps, end = rec
    if end != len(d):
        raise RuntimeError("only a trailing single-tile OBU is supported")
    new_len = (tile_start - ps) + len(stream)
    new_uleb = uleb(new_len)
    if len(new_uleb) != lfs:
        raise RuntimeError(f"OBU size field width changed ({lfs} -> {len(new_uleb)})")
    new_data = d[:start] + new_uleb + d[ps:tile_start] + stream
    out.write_bytes(new_data)
    return len(d), tile_size, len(stream), len(new_data)


def main(argv):
    if len(argv) < 2:
        print(f"usage: {argv[0]} input.obu [more.obu ...]", file=sys.stderr)
        return 2
    repo = Path(__file__).resolve().parent.parent
    lib = os.environ.get("PAQI_ENTROPY_LIB", str(repo / "target" / "release" / "libpaqi.dylib"))
    dav2d = os.environ.get("DAV2D") or shutil.which("dav2d")
    if not dav2d:
        print("set DAV2D to the patched dav2d CLI (or put it on PATH)", file=sys.stderr)
        return 2
    libdir = os.environ.get("DAV2D_LIBDIR")
    for name in argv[1:]:
        obu = Path(name)
        out = Path(name + ".paqi")
        o, tile, stream, new = transcode(obu, out, dav2d, lib, libdir)
        print(
            f"{obu.name}: OBU {o} B (tile {tile} B) -> PAQI stream {stream} B, "
            f"{out.name} {new} B (saved {o - new:+d} B)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
