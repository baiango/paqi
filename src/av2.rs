//! AV2 CLI profile: PAQI entropy stream via patched dav2d.
//!
//! `paqi compress input.obu --config av2` runs patched dav2d in PAQI_ENCODE
//! mode to convert the range-coded OBU tile payload into a PAQI entropy stream,
//! then writes a `.paqi` file with the same OBU framing/header and updated
//! length. `paqi decompress file.paqi` runs patched dav2d with
//! PAQI_DECODE=inline.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(feature = "encoder")]
use std::time::{SystemTime, UNIX_EPOCH};
#[cfg(not(feature = "encoder"))]
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Clone, Debug, Default)]
pub struct Av2CliPaths {
    pub dav2d: Option<PathBuf>,
    pub dav2d_libdir: Option<PathBuf>,
    pub paqi_lib: Option<PathBuf>,
}

#[cfg(feature = "encoder")]
pub struct CompressStats {
    pub raw_obu: usize,
    pub tile_size: usize,
    pub stream: usize,
    pub output: usize,
    pub verify_md5: Option<String>,
}

fn find_dav2d(cli: &Av2CliPaths) -> PathBuf {
    cli.dav2d
        .clone()
        .unwrap_or_else(|| PathBuf::from("dav2d"))
}

fn find_paqi_lib(cli: &Av2CliPaths) -> Result<PathBuf, String> {
    if let Some(p) = &cli.paqi_lib {
        return Ok(p.clone());
    }
    let exe = env::current_exe().map_err(|e| format!("cannot locate paqi executable: {e}"))?;
    let dir = exe
        .parent()
        .ok_or("cannot locate directory containing the paqi executable")?;
    let names: &[&str] = if cfg!(target_os = "macos") {
        &["libpaqi.dylib"]
    } else if cfg!(target_os = "windows") {
        &["paqi.dll", "libpaqi.dll"]
    } else {
        &["libpaqi.so", "libpaqi.dylib"]
    };
    for name in names {
        let cand = dir.join(name);
        if cand.exists() {
            return Ok(cand);
        }
    }
    Err("cannot find libpaqi dynamic library; pass --paqi-lib <path>".into())
}

fn libdir_from_cli(cli: &Av2CliPaths) -> Option<String> {
    cli.dav2d_libdir
        .as_ref()
        .map(|p| p.display().to_string())
}

fn set_loader_path(cmd: &mut Command, libdir: Option<&str>) {
    if let Some(dir) = libdir {
        let existing = env::var("DYLD_LIBRARY_PATH").unwrap_or_default();
        let val = if existing.is_empty() {
            dir.to_string()
        } else {
            format!("{dir}:{existing}")
        };
        cmd.env("DYLD_LIBRARY_PATH", val);
        let existing = env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let val = if existing.is_empty() {
            dir.to_string()
        } else {
            format!("{dir}:{existing}")
        };
        cmd.env("LD_LIBRARY_PATH", val);
    }
}

fn temp_path(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    env::temp_dir().join(format!("paqi_{tag}_{}_{}.tmp", std::process::id(), nanos))
}

#[cfg(feature = "encoder")]
fn parse_stats(stderr: &[u8]) -> Option<(usize, usize)> {
    let s = String::from_utf8_lossy(stderr);
    let marker = "PAQI_ENCODE stream bytes=";
    let start = s.find(marker)? + marker.len();
    let rest = &s[start..];
    let end = rest.find(|c: char| !c.is_ascii_digit())?;
    let bytes: usize = rest[..end].parse().ok()?;
    let tail = &rest[end..];
    let tmark = "tile=";
    let ti = tail.find(tmark)? + tmark.len();
    let trest = &tail[ti..];
    let tend = trest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trest.len());
    let tile: usize = trest[..tend].parse().ok()?;
    Some((bytes, tile))
}

#[cfg(feature = "encoder")]
struct ObuRec {
    start: usize,
    lfs: usize,
    payload_start: usize,
    end: usize,
}

#[cfg(feature = "encoder")]
fn parse_obus(d: &[u8]) -> Result<Vec<ObuRec>, String> {
    let mut pos = 0usize;
    let mut recs = Vec::new();
    while pos < d.len() {
        let start = pos;
        let mut length = 0usize;
        let mut shift = 0u32;
        loop {
            if pos >= d.len() || shift >= 35 {
                return Err("truncated or invalid OBU length field".into());
            }
            let b = d[pos];
            pos += 1;
            length |= ((b & 0x7f) as usize) << shift;
            shift += 7;
            if b & 0x80 == 0 {
                break;
            }
        }
        let lfs = pos - start;
        let payload_start = pos;
        let end = payload_start
            .checked_add(length)
            .ok_or("OBU length overflow")?;
        if end > d.len() {
            return Err("bad OBU framing: truncated payload".into());
        }
        recs.push(ObuRec {
            start,
            lfs,
            payload_start,
            end,
        });
        pos = end;
    }
    Ok(recs)
}

#[cfg(feature = "encoder")]
fn uleb(n: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut n = n as u64;
    loop {
        let mut b = (n & 0x7f) as u8;
        n >>= 7;
        if n != 0 {
            b |= 0x80;
            out.push(b);
        } else {
            out.push(b);
            break;
        }
    }
    out
}

#[cfg(feature = "encoder")]
fn rewrite_obu(d: &[u8], tile_size: usize, stream: &[u8]) -> Result<Vec<u8>, String> {
    if tile_size == 0 || tile_size > d.len() {
        return Err("patched dav2d reported an invalid tile size".into());
    }
    let tile_start = d.len() - tile_size;
    let recs = parse_obus(d)?;
    let rec = recs
        .iter()
        .find(|r| r.payload_start <= tile_start && tile_start <= r.end)
        .ok_or("could not locate the OBU containing the tile payload")?;
    if rec.end != d.len() {
        return Err("only a trailing single-tile OBU is supported".into());
    }
    if tile_start < rec.payload_start {
        return Err("tile payload starts before OBU payload".into());
    }
    let new_len = (tile_start - rec.payload_start) + stream.len();
    let new_uleb = uleb(new_len);
    if new_uleb.len() != rec.lfs {
        return Err(format!(
            "OBU size field width changed ({} -> {})",
            rec.lfs,
            new_uleb.len()
        ));
    }
    let mut out = Vec::with_capacity(d.len() - tile_size + stream.len());
    out.extend_from_slice(&d[..rec.start]);
    out.extend_from_slice(&new_uleb);
    out.extend_from_slice(&d[rec.payload_start..tile_start]);
    out.extend_from_slice(stream);
    Ok(out)
}

#[cfg(feature = "encoder")]
fn decode_md5(
    dav2d: &Path,
    lib: &Path,
    libdir: Option<&str>,
    input: &Path,
    paqi_mode: bool,
) -> Result<String, String> {
    let md5_file = temp_path("md5");
    let mut cmd = Command::new(dav2d);
    cmd.args(["-q", "--muxer", "md5", "-i"])
        .arg(input)
        .arg("-o")
        .arg(&md5_file);
    cmd.env("PAQI_ENTROPY_LIB", lib);
    cmd.env_remove("PAQI_DECODE");
    cmd.env_remove("PAQI_ENCODE");
    if paqi_mode {
        cmd.env("PAQI_DECODE", "inline");
    }
    set_loader_path(&mut cmd, libdir);
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run patched dav2d '{}': {e}", dav2d.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&md5_file);
        return Err(format!(
            "patched dav2d decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let md5 = fs::read_to_string(&md5_file)
        .map_err(|e| format!("cannot read dav2d md5 output: {e}"))?
        .trim()
        .to_string();
    let _ = fs::remove_file(&md5_file);
    Ok(md5)
}

#[cfg(feature = "encoder")]
pub fn transcode_obu(
    input: &Path,
    output: &Path,
    verify: bool,
    cli: &Av2CliPaths,
) -> Result<CompressStats, String> {
    let dav2d = find_dav2d(cli);
    let lib = find_paqi_lib(cli)?;
    let libdir = libdir_from_cli(cli);
    let d = fs::read(input).map_err(|e| format!("{}: {e}", input.display()))?;
    if d.is_empty() {
        return Err("input OBU is empty".into());
    }
    let stream_path = temp_path("stream");
    let mut cmd = Command::new(&dav2d);
    cmd.args(["-q", "-i"]).arg(input).args(["--muxer", "null"]);
    cmd.env("PAQI_ENTROPY_LIB", &lib);
    cmd.env("PAQI_ENCODE", &stream_path);
    cmd.env_remove("PAQI_DECODE");
    set_loader_path(&mut cmd, libdir.as_deref());
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run patched dav2d '{}': {e}", dav2d.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&stream_path);
        return Err(format!(
            "patched dav2d transcode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let stats_msg = String::from_utf8_lossy(&out.stderr);
    let stream = fs::read(&stream_path).map_err(|e| {
        let _ = fs::remove_file(&stream_path);
        format!("cannot read PAQI stream: {e}")
    })?;
    let _ = fs::remove_file(&stream_path);
    let (stream_bytes, tile_size) = parse_stats(stats_msg.as_bytes())
        .ok_or_else(|| format!("missing PAQI encode stats from dav2d: {}", stats_msg.trim()))?;
    if stream_bytes != stream.len() {
        return Err(format!(
            "PAQI stream length mismatch: dav2d reported {stream_bytes}, file has {}",
            stream.len()
        ));
    }
    let new_data = rewrite_obu(&d, tile_size, &stream)?;
    fs::write(output, &new_data).map_err(|e| format!("{}: {e}", output.display()))?;
    let verify_md5 = if verify {
        let a = decode_md5(&dav2d, &lib, libdir.as_deref(), input, false)?;
        let b = decode_md5(&dav2d, &lib, libdir.as_deref(), output, true)?;
        if a != b {
            return Err(format!(
                "verification failed: original OBU md5 {a} != PAQI md5 {b}"
            ));
        }
        Some(a)
    } else {
        None
    };
    Ok(CompressStats {
        raw_obu: d.len(),
        tile_size,
        stream: stream.len(),
        output: new_data.len(),
        verify_md5,
    })
}

#[cfg(feature = "decoder")]
pub fn decompress_paqi(input: &Path, output: &Path, cli: &Av2CliPaths) -> Result<(), String> {
    let dav2d = find_dav2d(cli);
    let lib = find_paqi_lib(cli)?;
    let libdir = libdir_from_cli(cli);
    let mut cmd = Command::new(&dav2d);
    cmd.args(["-q", "-i"]).arg(input).arg("-o").arg(output);
    cmd.env("PAQI_ENTROPY_LIB", &lib);
    cmd.env("PAQI_DECODE", "inline");
    cmd.env_remove("PAQI_ENCODE");
    set_loader_path(&mut cmd, libdir.as_deref());
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run patched dav2d '{}': {e}", dav2d.display()))?;
    if !out.status.success() {
        return Err(format!(
            "patched dav2d decode failed: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}
