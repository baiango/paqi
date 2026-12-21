#!/usr/bin/env python3
"""Recompress an AVM OBU bitstream using PAQI entropy coding.

The PAQI-enabled avmdec is used once in PAQI_ENCODE mode to recover the AVM
syntax decisions from an existing OBU and encode them with the PAQI AVM
entropy model (src/avm_entropy.rs). The resulting PAQI entropy stream replaces
the range-coded tile payload inside the OBU framing, producing a .paqi file
that the same avmdec decodes directly with PAQI_DECODE=inline.

Set AVMDEC to the patched avmdec and PAQI_ENTROPY_LIB to target/release/libpaqi.dylib
(or rely on the defaults).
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
    records = []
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
        payload_start = pos
        end = payload_start + length
        if end > len(d):
            raise ValueError("bad OBU framing")
        records.append((start, lfs, payload_start, end))
        pos = end
    return records


def transcode(obu: Path, out: Path, avmdec: str, lib: str):
    d = obu.read_bytes()
    with tempfile.NamedTemporaryFile(delete=False) as tf:
        stream_path = Path(tf.name)
    try:
        env = dict(os.environ, PAQI_ENTROPY_LIB=lib, PAQI_ENCODE=str(stream_path))
        p = subprocess.run(
            [avmdec, "-o", os.devnull, str(obu)],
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
    records = parse_obus(d)
    rec = next((r for r in records if r[2] <= tile_start <= r[3]), None)
    if rec is None:
        raise RuntimeError("tile OBU not found")
    start, lfs, payload_start, end = rec
    if end != len(d):
        raise RuntimeError("only a trailing single-tile OBU is supported")
    new_len = (tile_start - payload_start) + len(stream)
    new_uleb = uleb(new_len)
    if len(new_uleb) != lfs:
        raise RuntimeError(f"OBU size field width changed ({lfs} -> {len(new_uleb)})")
    new_data = d[:start] + new_uleb + d[payload_start:tile_start] + stream
    out.write_bytes(new_data)
    return len(d), tile_size, len(stream), len(new_data)


def main(argv):
    if len(argv) < 2:
        print(f"usage: {argv[0]} input.obu [more.obu ...]", file=sys.stderr)
        return 2
    repo = Path(__file__).resolve().parent.parent
    lib = os.environ.get("PAQI_ENTROPY_LIB", str(repo / "target" / "release" / "libpaqi.dylib"))
    avmdec = os.environ.get("AVMDEC") or shutil.which("avmdec")
    if not avmdec:
        print("set AVMDEC to the PAQI-enabled avmdec binary", file=sys.stderr)
        return 2
    for name in argv[1:]:
        obu = Path(name)
        out = Path(name + ".paqi")
        o, tile, stream, new = transcode(obu, out, avmdec, lib)
        print(
            f"{obu.name}: OBU {o} B (tile {tile} B) -> PAQI stream {stream} B, "
            f"{out.name} {new} B (saved {o - new:+d} B)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
