//! Multi-image batch compression/decompression over directories and ZIP archives.
//!
//! Every image is encoded/decoded by the existing single-image codec path and
//! stored as an independent PAQI stream. No batch container or manifest is
//! introduced: ZIP outputs are uncompressed (method 0) archives whose members
//! are the same `.paq`/`.paqi` streams that directory output mode writes.
//! Work is parallelized only across whole images, one image per worker.

use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

const ZIP_LOCAL_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP64_EOCD_SIG: u32 = 0x0606_4b50;
const ZIP64_LOCATOR_SIG: u32 = 0x0706_4b50;

const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;
const ZIP_FLAG_ENCRYPTED: u16 = 0x0001;
const ZIP_FLAG_STRONG_ENCRYPTED: u16 = 0x0040;
const ZIP_FLAG_UTF8: u16 = 0x0800;

/// Deterministic DOS timestamp: 1980-01-01 00:00:00.
const ZIP_DOS_TIME: u16 = 0;
const ZIP_DOS_DATE: u16 = 33;
/// Fixed Unix regular-file mode 0644 in the upper 16 bits.
const ZIP_EXTERNAL_ATTRS: u32 = 0o100644 << 16;

/// Cap a single ZIP member at 4 GiB (larger than the codec's image limit).
const MAX_ENTRY_BYTES: u64 = 4 * 1024 * 1024 * 1024;

#[derive(Clone, Debug)]
pub struct InputRef {
    pub path: PathBuf,
    /// Base directory used to derive relative member names for explicit files.
    /// List-file entries set this to the list file's directory.
    pub naming_base: Option<PathBuf>,
}

impl InputRef {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            naming_base: None,
        }
    }

    pub fn with_base(path: impl Into<PathBuf>, base: Option<PathBuf>) -> Self {
        Self {
            path: path.into(),
            naming_base: base,
        }
    }
}

/// Read a list file: one path per non-empty line, ignoring lines starting with
/// `#`. Relative paths are resolved against the list file's directory. Paths
/// are returned in file order and can be directories, ZIP archives, or files.
pub fn read_list_file(path: &Path) -> Result<Vec<InputRef>, String> {
    let data = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let base = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."))
        .to_path_buf();
    let mut out = Vec::new();
    for (lineno, line) in data.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let p = PathBuf::from(line);
        let resolved = if p.is_absolute() { p } else { base.join(p) };
        if !resolved.exists() {
            return Err(format!(
                "{}:{}: {}: no such file or directory",
                path.display(),
                lineno + 1,
                resolved.display()
            ));
        }
        out.push(InputRef::with_base(resolved, Some(base.clone())));
    }
    Ok(out)
}

#[derive(Clone, Debug, Default)]
pub struct BatchSummary {
    pub entries: usize,
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub pixels: u64,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug)]
#[cfg(feature = "encoder")]
pub struct CompressBatchOptions {
    pub jobs: usize,
    pub verify: bool,
    pub pixels: bool,
}

#[cfg(feature = "encoder")]
impl Default for CompressBatchOptions {
    fn default() -> Self {
        Self {
            jobs: default_jobs(),
            verify: false,
            pixels: false,
        }
    }
}

#[derive(Clone, Debug)]
#[cfg(feature = "decoder")]
pub struct DecompressBatchOptions {
    pub jobs: usize,
    pub verify: bool,
}

#[cfg(feature = "decoder")]
impl Default for DecompressBatchOptions {
    fn default() -> Self {
        Self {
            jobs: default_jobs(),
            verify: false,
        }
    }
}

pub fn default_jobs() -> usize {
    let available = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    ((available * 3 + 3) / 4).max(1)
}

// ---------------------------------------------------------------------------
// Path and naming helpers
// ---------------------------------------------------------------------------

/// Validate a ZIP-relative member path. Returns whether it is a directory
/// entry (trailing `/`). Rejects absolute paths, drive/UNC prefixes, `..`,
/// `.`, empty components, backslashes, NUL, and Windows ADS separators.
fn validate_relative_name(name: &str, allow_dir: bool) -> Result<bool, String> {
    if name.is_empty() {
        return Err("empty member path".into());
    }
    if name.contains('\0') {
        return Err("member path contains NUL".into());
    }
    if name.contains('\\') {
        return Err("member path contains a backslash".into());
    }
    if name.starts_with('/') {
        return Err("absolute member path is not allowed".into());
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() {
        return Err("drive-qualified member path is not allowed".into());
    }
    let is_dir = name.ends_with('/');
    if is_dir && !allow_dir {
        return Err("directory member path is not allowed".into());
    }
    let trimmed = if is_dir {
        &name[..name.len() - 1]
    } else {
        name
    };
    if trimmed.is_empty() {
        return Err("invalid member path".into());
    }
    for comp in trimmed.split('/') {
        if comp.is_empty() {
            return Err("member path contains an empty component".into());
        }
        if comp == "." || comp == ".." {
            return Err(format!("member path contains '{comp}'"));
        }
        if comp.contains(':') {
            return Err("member path contains ':'".into());
        }
    }
    Ok(is_dir)
}

fn join_relative(root: &Path, rel: &str) -> PathBuf {
    let mut p = root.to_path_buf();
    for comp in rel.split('/') {
        p.push(comp);
    }
    p
}

fn is_zip_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("zip"))
}

/// Detect ZIP input by `.zip` suffix or local-file magic.
pub fn looks_like_zip(path: &Path) -> bool {
    if is_zip_extension(path) {
        return true;
    }
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok()
        && matches!(
            u32::from_le_bytes(magic),
            ZIP_LOCAL_SIG | ZIP_EOCD_SIG | 0x0807_4b50
        )
}

#[cfg(feature = "encoder")]
fn supported_image_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "png" | "bmp" | "tif" | "tiff" | "ppm" | "pgm" | "pnm" | "tga" | "jpg" | "jpeg"
    )
}

#[cfg(any(feature = "decoder", test))]
fn strip_paq_suffix(name: &str) -> Option<String> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".paqi") {
        Some(name[..name.len() - 5].to_string())
    } else if lower.ends_with(".paq") {
        Some(name[..name.len() - 4].to_string())
    } else {
        None
    }
}

fn path_to_member_name(path: &Path) -> Result<String, String> {
    let mut parts = Vec::new();
    for comp in path.components() {
        match comp {
            Component::Normal(s) => {
                let s = s
                    .to_str()
                    .ok_or_else(|| format!("path is not valid UTF-8: {}", path.display()))?;
                parts.push(s);
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "cannot derive a relative member name from {}",
                    path.display()
                ));
            }
        }
    }
    if parts.is_empty() {
        return Err(format!("cannot derive a file name from {}", path.display()));
    }
    Ok(parts.join("/"))
}

fn base_file_name(path: &Path) -> Result<String, String> {
    path.file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_string())
        .ok_or_else(|| format!("cannot derive a file name from {}", path.display()))
}

fn explicit_input_name(path: &Path, naming_base: Option<&Path>) -> Result<String, String> {
    if let Some(base) = naming_base {
        if let Ok(rel) = path.strip_prefix(base) {
            if let Ok(name) = path_to_member_name(rel) {
                return Ok(name);
            }
        }
    }
    if path.is_relative() {
        if let Ok(name) = path_to_member_name(path) {
            return Ok(name);
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Ok(rel) = path.strip_prefix(&cwd) {
            if let Ok(name) = path_to_member_name(rel) {
                return Ok(name);
            }
        }
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        if let Ok(cwd) = std::env::current_dir() {
            if let Ok(rel) = canon.strip_prefix(&cwd) {
                if let Ok(name) = path_to_member_name(rel) {
                    return Ok(name);
                }
            }
        }
    }
    base_file_name(path)
}

fn walk_directory(
    dir: &Path,
    filter: impl Fn(&str) -> bool,
) -> Result<Vec<(String, PathBuf)>, String> {
    fn recurse(
        root: &Path,
        dir: &Path,
        prefix: &str,
        filter: &dyn Fn(&str) -> bool,
        out: &mut Vec<(String, PathBuf)>,
    ) -> Result<(), String> {
        let rd = std::fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut children = Vec::new();
        for ent in rd {
            let ent = ent.map_err(|e| format!("{}: {e}", dir.display()))?;
            children.push(ent);
        }
        children.sort_by_key(|e| e.file_name());
        for ent in children {
            let path = ent.path();
            let md =
                std::fs::symlink_metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let ftype = md.file_type();
            if ftype.is_symlink() {
                continue;
            }
            let fname = ent
                .file_name()
                .into_string()
                .map_err(|_| format!("{}: non-UTF-8 file name is not supported", path.display()))?;
            let rel = if prefix.is_empty() {
                fname
            } else {
                format!("{prefix}/{fname}")
            };
            if ftype.is_dir() {
                recurse(root, &path, &rel, filter, out)?;
            } else if ftype.is_file() {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or_default();
                if filter(ext) {
                    out.push((rel, path));
                }
            }
        }
        let _ = root;
        Ok(())
    }
    let mut out = Vec::new();
    recurse(dir, dir, "", &filter, &mut out)?;
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

// ---------------------------------------------------------------------------
// ZIP reader (stored + deflated, ZIP64)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ZipEntryMeta {
    name: String,
    is_dir: bool,
    method: u16,
    crc32: u32,
    comp_size: u64,
    uncomp_size: u64,
    local_header_offset: u64,
}

#[derive(Clone, Debug)]
enum EntrySource {
    File(PathBuf),
    Zip {
        archive: PathBuf,
        meta: ZipEntryMeta,
    },
}

#[derive(Clone, Debug)]
struct WorkEntry {
    source_name: String,
    out_name: String,
    source: EntrySource,
}

fn read_exact_at(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<(), String> {
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("seek: {e}"))?;
    file.read_exact(buf).map_err(|e| format!("read: {e}"))
}

fn take_u16(data: &[u8], pos: &mut usize) -> Option<u16> {
    let end = pos.checked_add(2)?;
    if end > data.len() {
        return None;
    }
    let v = u16::from_le_bytes(data[*pos..end].try_into().ok()?);
    *pos = end;
    Some(v)
}

fn take_u32(data: &[u8], pos: &mut usize) -> Option<u32> {
    let end = pos.checked_add(4)?;
    if end > data.len() {
        return None;
    }
    let v = u32::from_le_bytes(data[*pos..end].try_into().ok()?);
    *pos = end;
    Some(v)
}

fn take_u64(data: &[u8], pos: &mut usize) -> Option<u64> {
    let end = pos.checked_add(8)?;
    if end > data.len() {
        return None;
    }
    let v = u64::from_le_bytes(data[*pos..end].try_into().ok()?);
    *pos = end;
    Some(v)
}

fn decode_zip_name(raw: &[u8], flags: u16) -> Result<String, String> {
    if flags & ZIP_FLAG_UTF8 != 0 {
        return String::from_utf8(raw.to_vec())
            .map_err(|_| "member name is not valid UTF-8".into());
    }
    match String::from_utf8(raw.to_vec()) {
        Ok(s) => Ok(s),
        Err(e) => Ok(e.as_bytes().iter().map(|&b| b as char).collect()),
    }
}

/// Read ZIP central-directory metadata and validate names/encryption/methods.
fn read_zip_entries(path: &Path) -> Result<Vec<ZipEntryMeta>, String> {
    let fail = |msg: String| format!("{}: {msg}", path.display());
    let mut file = File::open(path).map_err(|e| fail(e.to_string()))?;
    let file_len = file.metadata().map_err(|e| fail(e.to_string()))?.len();
    if file_len < 22 {
        return Err(fail("not a ZIP archive (too short)".into()));
    }
    let tail_len = file_len.min(22 + 65535) as usize;
    let tail_offset = file_len - tail_len as u64;
    let mut tail = vec![0u8; tail_len];
    read_exact_at(&mut file, tail_offset, &mut tail).map_err(|e| fail(e))?;
    let mut eocd_rel = None;
    if tail_len >= 22 {
        for i in (0..=tail_len - 22).rev() {
            if u32::from_le_bytes(tail[i..i + 4].try_into().unwrap()) == ZIP_EOCD_SIG {
                let comment_len =
                    u16::from_le_bytes(tail[i + 20..i + 22].try_into().unwrap()) as usize;
                if i + 22 + comment_len == tail_len {
                    eocd_rel = Some(i);
                    break;
                }
            }
        }
    }
    let eocd_rel = eocd_rel.ok_or_else(|| fail("not a ZIP archive (missing end record)".into()))?;
    let eocd_off = tail_offset + eocd_rel as u64;
    let e = &tail[eocd_rel..];
    let disk_no = u16::from_le_bytes(e[4..6].try_into().unwrap());
    let cd_disk = u16::from_le_bytes(e[6..8].try_into().unwrap());
    let entries_disk16 = u16::from_le_bytes(e[8..10].try_into().unwrap());
    let entries_total16 = u16::from_le_bytes(e[10..12].try_into().unwrap());
    let cd_size32 = u32::from_le_bytes(e[12..16].try_into().unwrap());
    let cd_offset32 = u32::from_le_bytes(e[16..20].try_into().unwrap());

    let needs_zip64 = entries_disk16 == 0xFFFF
        || entries_total16 == 0xFFFF
        || cd_size32 == 0xFFFF_FFFF
        || cd_offset32 == 0xFFFF_FFFF;
    let (entries_total, cd_size, cd_offset) = if needs_zip64 {
        if eocd_off < 20 {
            return Err(fail("invalid ZIP64 locator position".into()));
        }
        let mut loc = [0u8; 20];
        read_exact_at(&mut file, eocd_off - 20, &mut loc).map_err(|e| fail(e))?;
        if u32::from_le_bytes(loc[0..4].try_into().unwrap()) != ZIP64_LOCATOR_SIG {
            return Err(fail(
                "missing ZIP64 end of central directory locator".into(),
            ));
        }
        let loc_disk = u32::from_le_bytes(loc[4..8].try_into().unwrap());
        let z64_off = u64::from_le_bytes(loc[8..16].try_into().unwrap());
        let total_disks = u32::from_le_bytes(loc[16..20].try_into().unwrap());
        if loc_disk != 0 || total_disks != 1 {
            return Err(fail("multi-disk ZIP archives are not supported".into()));
        }
        if z64_off.checked_add(56).is_none_or(|end| end > file_len) {
            return Err(fail("truncated ZIP64 end record".into()));
        }
        let mut rec = [0u8; 56];
        read_exact_at(&mut file, z64_off, &mut rec).map_err(|e| fail(e))?;
        if u32::from_le_bytes(rec[0..4].try_into().unwrap()) != ZIP64_EOCD_SIG {
            return Err(fail("invalid ZIP64 end record signature".into()));
        }
        let rec_disk = u32::from_le_bytes(rec[16..20].try_into().unwrap());
        let rec_cd_disk = u32::from_le_bytes(rec[20..24].try_into().unwrap());
        let rec_entries_disk = u64::from_le_bytes(rec[24..32].try_into().unwrap());
        let rec_entries_total = u64::from_le_bytes(rec[32..40].try_into().unwrap());
        let rec_cd_size = u64::from_le_bytes(rec[40..48].try_into().unwrap());
        let rec_cd_offset = u64::from_le_bytes(rec[48..56].try_into().unwrap());
        if rec_disk != 0 || rec_cd_disk != 0 || rec_entries_disk != rec_entries_total {
            return Err(fail("multi-disk ZIP archives are not supported".into()));
        }
        (rec_entries_total, rec_cd_size, rec_cd_offset)
    } else {
        if disk_no != 0 || cd_disk != 0 || entries_disk16 != entries_total16 {
            return Err(fail("multi-disk ZIP archives are not supported".into()));
        }
        (entries_total16 as u64, cd_size32 as u64, cd_offset32 as u64)
    };
    if entries_total > 0 && cd_size / 46 < entries_total {
        return Err(fail("invalid ZIP central directory size".into()));
    }
    if cd_offset
        .checked_add(cd_size)
        .is_none_or(|end| end > file_len)
    {
        return Err(fail("ZIP central directory is out of range".into()));
    }
    let cd_len =
        usize::try_from(cd_size).map_err(|_| fail("ZIP central directory too large".into()))?;
    let mut cd = vec![0u8; cd_len];
    read_exact_at(&mut file, cd_offset, &mut cd).map_err(|e| fail(e))?;

    let count = usize::try_from(entries_total).map_err(|_| fail("too many ZIP entries".into()))?;
    let mut entries = Vec::with_capacity(count);
    let mut pos = 0usize;
    for _ in 0..count {
        if pos.checked_add(46).is_none_or(|end| end > cd.len()) {
            return Err(fail("truncated ZIP central directory".into()));
        }
        if u32::from_le_bytes(cd[pos..pos + 4].try_into().unwrap()) != ZIP_CENTRAL_SIG {
            return Err(fail("invalid ZIP central directory header".into()));
        }
        let mut p = pos + 4;
        let _version_made = take_u16(&cd, &mut p).unwrap();
        let _version_needed = take_u16(&cd, &mut p).unwrap();
        let flags = take_u16(&cd, &mut p).unwrap();
        let method = take_u16(&cd, &mut p).unwrap();
        let _time = take_u16(&cd, &mut p).unwrap();
        let _date = take_u16(&cd, &mut p).unwrap();
        let crc32 = take_u32(&cd, &mut p).unwrap();
        let comp32 = take_u32(&cd, &mut p).unwrap();
        let uncomp32 = take_u32(&cd, &mut p).unwrap();
        let name_len = take_u16(&cd, &mut p).unwrap() as usize;
        let extra_len = take_u16(&cd, &mut p).unwrap() as usize;
        let comment_len = take_u16(&cd, &mut p).unwrap() as usize;
        let disk_start16 = take_u16(&cd, &mut p).unwrap();
        let _internal_attrs = take_u16(&cd, &mut p).unwrap();
        let external_attrs = take_u32(&cd, &mut p).unwrap();
        let local_offset32 = take_u32(&cd, &mut p).unwrap();
        let data_end = p
            .checked_add(name_len)
            .and_then(|v| v.checked_add(extra_len))
            .and_then(|v| v.checked_add(comment_len))
            .ok_or_else(|| fail("ZIP central directory entry overflows".into()))?;
        if data_end > cd.len() {
            return Err(fail("truncated ZIP central directory entry".into()));
        }
        let name = decode_zip_name(&cd[p..p + name_len], flags)
            .map_err(|e| fail(format!("invalid member name: {e}")))?;
        let extra = &cd[p + name_len..p + name_len + extra_len];
        pos = data_end;

        let mut uncomp_size = uncomp32 as u64;
        let mut comp_size = comp32 as u64;
        let mut local_header_offset = local_offset32 as u64;
        let mut disk_start = disk_start16 as u32;
        let need_uncomp = uncomp32 == 0xFFFF_FFFF;
        let need_comp = comp32 == 0xFFFF_FFFF;
        let need_offset = local_offset32 == 0xFFFF_FFFF;
        let need_disk = disk_start16 == 0xFFFF;
        let (mut got_uncomp, mut got_comp, mut got_offset, mut got_disk) =
            (false, false, false, false);

        let mut ep = 0usize;
        while ep + 4 <= extra.len() {
            let id = u16::from_le_bytes(extra[ep..ep + 2].try_into().unwrap());
            let sz = u16::from_le_bytes(extra[ep + 2..ep + 4].try_into().unwrap()) as usize;
            ep += 4;
            if ep.checked_add(sz).is_none_or(|end| end > extra.len()) {
                return Err(fail(format!("entry '{name}': malformed extra field")));
            }
            if id == 0x0001 {
                let field = &extra[ep..ep + sz];
                let mut fp = 0usize;
                if need_uncomp {
                    uncomp_size = take_u64(field, &mut fp).ok_or_else(|| {
                        fail(format!("entry '{name}': missing ZIP64 uncompressed size"))
                    })?;
                    got_uncomp = true;
                }
                if need_comp {
                    comp_size = take_u64(field, &mut fp).ok_or_else(|| {
                        fail(format!("entry '{name}': missing ZIP64 compressed size"))
                    })?;
                    got_comp = true;
                }
                if need_offset {
                    local_header_offset = take_u64(field, &mut fp).ok_or_else(|| {
                        fail(format!("entry '{name}': missing ZIP64 local header offset"))
                    })?;
                    got_offset = true;
                }
                if need_disk {
                    disk_start = take_u32(field, &mut fp).ok_or_else(|| {
                        fail(format!("entry '{name}': missing ZIP64 disk number"))
                    })?;
                    got_disk = true;
                }
            }
            ep += sz;
        }
        if (need_uncomp && !got_uncomp)
            || (need_comp && !got_comp)
            || (need_offset && !got_offset)
            || (need_disk && !got_disk)
        {
            return Err(fail(format!("entry '{name}': missing ZIP64 extra field")));
        }
        if disk_start != 0 {
            return Err(fail(format!(
                "entry '{name}': multi-disk ZIP entries are not supported"
            )));
        }
        let is_dir = validate_relative_name(&name, true)
            .map_err(|e| fail(format!("entry '{name}': {e}")))?;
        if is_dir != name.ends_with('/') {
            return Err(fail(format!("entry '{name}': inconsistent directory path")));
        }
        if flags & (ZIP_FLAG_ENCRYPTED | ZIP_FLAG_STRONG_ENCRYPTED) != 0 {
            return Err(fail(format!(
                "entry '{name}': encrypted ZIP entries are not supported"
            )));
        }
        if method != ZIP_METHOD_STORED && method != ZIP_METHOD_DEFLATE {
            return Err(fail(format!(
                "entry '{name}': unsupported ZIP compression method {method} \
                 (only stored and deflated entries are supported)"
            )));
        }
        if method == ZIP_METHOD_STORED && comp_size != uncomp_size {
            return Err(fail(format!(
                "entry '{name}': stored entry has mismatched sizes"
            )));
        }
        let unix_mode = (external_attrs >> 16) & 0o170000;
        if !is_dir && unix_mode == 0o120000 {
            return Err(fail(format!(
                "entry '{name}': symbolic link entries are not supported"
            )));
        }
        if uncomp_size > MAX_ENTRY_BYTES || comp_size > MAX_ENTRY_BYTES {
            return Err(fail(format!("entry '{name}': entry is too large")));
        }
        entries.push(ZipEntryMeta {
            name,
            is_dir,
            method,
            crc32,
            comp_size,
            uncomp_size,
            local_header_offset,
        });
    }
    Ok(entries)
}

fn read_zip_entry(archive: &Path, meta: &ZipEntryMeta) -> Result<Vec<u8>, String> {
    let mut file = File::open(archive).map_err(|e| format!("ZIP archive: {e}"))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("ZIP archive: {e}"))?
        .len();
    if meta
        .local_header_offset
        .checked_add(30)
        .is_none_or(|end| end > file_len)
    {
        return Err("truncated ZIP local header".into());
    }
    let mut lh = [0u8; 30];
    read_exact_at(&mut file, meta.local_header_offset, &mut lh)?;
    if u32::from_le_bytes(lh[0..4].try_into().unwrap()) != ZIP_LOCAL_SIG {
        return Err("invalid ZIP local header signature".into());
    }
    let local_method = u16::from_le_bytes(lh[8..10].try_into().unwrap());
    if local_method != meta.method {
        return Err("ZIP local/central compression method mismatch".into());
    }
    let name_len = u16::from_le_bytes(lh[26..28].try_into().unwrap()) as u64;
    let extra_len = u16::from_le_bytes(lh[28..30].try_into().unwrap()) as u64;
    let data_off = meta
        .local_header_offset
        .checked_add(30)
        .and_then(|v| v.checked_add(name_len))
        .and_then(|v| v.checked_add(extra_len))
        .ok_or_else(|| "ZIP data offset overflow".to_string())?;
    if data_off
        .checked_add(meta.comp_size)
        .is_none_or(|end| end > file_len)
    {
        return Err("truncated ZIP entry data".into());
    }
    file.seek(SeekFrom::Start(data_off))
        .map_err(|e| format!("seek: {e}"))?;
    let mut data = Vec::new();
    match meta.method {
        ZIP_METHOD_STORED => {
            let n = usize::try_from(meta.comp_size).map_err(|_| "entry too large".to_string())?;
            data.reserve(n.min(16 * 1024 * 1024));
            file.take(meta.comp_size)
                .read_to_end(&mut data)
                .map_err(|e| format!("read: {e}"))?;
            if data.len() as u64 != meta.comp_size {
                return Err("truncated stored ZIP entry".into());
            }
        }
        ZIP_METHOD_DEFLATE => {
            let reader = BufReader::new(file.take(meta.comp_size));
            let decoder = flate2::read::DeflateDecoder::new(reader);
            let mut limited = decoder.take(meta.uncomp_size.saturating_add(1));
            limited
                .read_to_end(&mut data)
                .map_err(|e| format!("deflate: {e}"))?;
            if data.len() as u64 != meta.uncomp_size {
                return Err(format!(
                    "deflate entry decompressed to {} bytes, expected {}",
                    data.len(),
                    meta.uncomp_size
                ));
            }
        }
        _ => return Err("unsupported ZIP compression method".into()),
    }
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(&data);
    let got = hasher.finalize();
    if got != meta.crc32 {
        return Err(format!(
            "CRC mismatch: expected {:08x}, got {:08x}",
            meta.crc32, got
        ));
    }
    Ok(data)
}

// ---------------------------------------------------------------------------
// ZIP writer (stored output only, deterministic, ZIP64 capable)
// ---------------------------------------------------------------------------

struct ZipCentralRecord {
    name: String,
    crc32: u32,
    size: u64,
    offset: u64,
}

struct ZipWriter {
    out: BufWriter<File>,
    offset: u64,
    entries: Vec<ZipCentralRecord>,
}

impl ZipWriter {
    fn new(path: &Path) -> Result<Self, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("{}: {e}", parent.display()))?;
            }
        }
        let file = File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(Self {
            out: BufWriter::new(file),
            offset: 0,
            entries: Vec::new(),
        })
    }

    fn write_bytes(&mut self, data: &[u8]) -> Result<(), String> {
        self.out.write_all(data).map_err(|e| e.to_string())?;
        self.offset = self
            .offset
            .checked_add(data.len() as u64)
            .ok_or_else(|| "ZIP output overflow".to_string())?;
        Ok(())
    }

    fn add_spooled(
        &mut self,
        name: &str,
        spool: &Path,
        size: u64,
        crc32: u32,
    ) -> Result<(), String> {
        validate_relative_name(name, false)?;
        if name.len() > u16::MAX as usize {
            return Err(format!("ZIP member name is too long: {name}"));
        }
        let entry_offset = self.offset;
        let local_zip64 = size >= u32::MAX as u64;
        let version_needed: u16 = if local_zip64 { 45 } else { 20 };
        let name_bytes = name.as_bytes();
        let mut extra = Vec::new();
        let (local_size32, extra_len) = if local_zip64 {
            extra.extend_from_slice(&0x0001u16.to_le_bytes());
            extra.extend_from_slice(&16u16.to_le_bytes());
            extra.extend_from_slice(&size.to_le_bytes());
            extra.extend_from_slice(&size.to_le_bytes());
            (0xFFFF_FFFFu32, extra.len() as u16)
        } else {
            (size as u32, 0u16)
        };
        let mut hdr = Vec::with_capacity(30 + name.len() + extra.len());
        hdr.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
        hdr.extend_from_slice(&version_needed.to_le_bytes());
        hdr.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
        hdr.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        hdr.extend_from_slice(&ZIP_DOS_TIME.to_le_bytes());
        hdr.extend_from_slice(&ZIP_DOS_DATE.to_le_bytes());
        hdr.extend_from_slice(&crc32.to_le_bytes());
        hdr.extend_from_slice(&local_size32.to_le_bytes());
        hdr.extend_from_slice(&local_size32.to_le_bytes());
        hdr.extend_from_slice(&(name.len() as u16).to_le_bytes());
        hdr.extend_from_slice(&extra_len.to_le_bytes());
        hdr.extend_from_slice(name_bytes);
        hdr.extend_from_slice(&extra);
        self.write_bytes(&hdr)?;

        let mut f = File::open(spool).map_err(|e| format!("{}: {e}", spool.display()))?;
        let mut remaining = size;
        let mut buf = vec![0u8; 128 * 1024];
        while remaining > 0 {
            let want = remaining.min(buf.len() as u64) as usize;
            let n = f
                .read(&mut buf[..want])
                .map_err(|e| format!("{}: {e}", spool.display()))?;
            if n == 0 {
                return Err(format!("{}: spool file truncated", spool.display()));
            }
            self.write_bytes(&buf[..n])?;
            remaining -= n as u64;
        }
        self.entries.push(ZipCentralRecord {
            name: name.to_string(),
            crc32,
            size,
            offset: entry_offset,
        });
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        let cd_offset = self.offset;
        let mut cd = Vec::new();
        for rec in &self.entries {
            let size_zip64 = rec.size >= u32::MAX as u64;
            let offset_zip64 = rec.offset >= u32::MAX as u64;
            let any_zip64 = size_zip64 || offset_zip64;
            let mut extra = Vec::new();
            if any_zip64 {
                let mut body = Vec::new();
                if size_zip64 {
                    body.extend_from_slice(&rec.size.to_le_bytes());
                    body.extend_from_slice(&rec.size.to_le_bytes());
                }
                if offset_zip64 {
                    body.extend_from_slice(&rec.offset.to_le_bytes());
                }
                extra.extend_from_slice(&0x0001u16.to_le_bytes());
                extra.extend_from_slice(&(body.len() as u16).to_le_bytes());
                extra.extend_from_slice(&body);
            }
            let name_bytes = rec.name.as_bytes();
            if name_bytes.len() > u16::MAX as usize {
                return Err(format!("ZIP member name is too long: {}", rec.name));
            }
            let version_needed: u16 = if any_zip64 { 45 } else { 20 };
            let version_made: u16 = (3u16 << 8) | 45;
            let comp32 = if size_zip64 {
                0xFFFF_FFFFu32
            } else {
                rec.size as u32
            };
            let offset32 = if offset_zip64 {
                0xFFFF_FFFFu32
            } else {
                rec.offset as u32
            };
            cd.extend_from_slice(&ZIP_CENTRAL_SIG.to_le_bytes());
            cd.extend_from_slice(&version_made.to_le_bytes());
            cd.extend_from_slice(&version_needed.to_le_bytes());
            cd.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
            cd.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
            cd.extend_from_slice(&ZIP_DOS_TIME.to_le_bytes());
            cd.extend_from_slice(&ZIP_DOS_DATE.to_le_bytes());
            cd.extend_from_slice(&rec.crc32.to_le_bytes());
            cd.extend_from_slice(&comp32.to_le_bytes());
            cd.extend_from_slice(&comp32.to_le_bytes());
            cd.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            cd.extend_from_slice(&(extra.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&ZIP_EXTERNAL_ATTRS.to_le_bytes());
            cd.extend_from_slice(&offset32.to_le_bytes());
            cd.extend_from_slice(name_bytes);
            cd.extend_from_slice(&extra);
        }
        let cd_size = cd.len() as u64;
        self.write_bytes(&cd)?;
        let count = self.entries.len() as u64;
        let needs_zip64_eocd =
            count >= u16::MAX as u64 || cd_offset >= u32::MAX as u64 || cd_size >= u32::MAX as u64;
        if needs_zip64_eocd {
            let z64_offset = self.offset;
            let mut rec = Vec::with_capacity(56);
            rec.extend_from_slice(&ZIP64_EOCD_SIG.to_le_bytes());
            rec.extend_from_slice(&44u64.to_le_bytes());
            rec.extend_from_slice(&((3u16 << 8) | 45).to_le_bytes());
            rec.extend_from_slice(&45u16.to_le_bytes());
            rec.extend_from_slice(&0u32.to_le_bytes());
            rec.extend_from_slice(&0u32.to_le_bytes());
            rec.extend_from_slice(&count.to_le_bytes());
            rec.extend_from_slice(&count.to_le_bytes());
            rec.extend_from_slice(&cd_size.to_le_bytes());
            rec.extend_from_slice(&cd_offset.to_le_bytes());
            self.write_bytes(&rec)?;
            let mut loc = Vec::with_capacity(20);
            loc.extend_from_slice(&ZIP64_LOCATOR_SIG.to_le_bytes());
            loc.extend_from_slice(&0u32.to_le_bytes());
            loc.extend_from_slice(&z64_offset.to_le_bytes());
            loc.extend_from_slice(&1u32.to_le_bytes());
            self.write_bytes(&loc)?;
        }
        let eocd_count = if count >= u16::MAX as u64 {
            0xFFFFu16
        } else {
            count as u16
        };
        let eocd_cd_size = if cd_size >= u32::MAX as u64 {
            0xFFFF_FFFFu32
        } else {
            cd_size as u32
        };
        let eocd_cd_offset = if cd_offset >= u32::MAX as u64 {
            0xFFFF_FFFFu32
        } else {
            cd_offset as u32
        };
        let mut eocd = Vec::with_capacity(22);
        eocd.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        eocd.extend_from_slice(&0u16.to_le_bytes());
        eocd.extend_from_slice(&0u16.to_le_bytes());
        eocd.extend_from_slice(&eocd_count.to_le_bytes());
        eocd.extend_from_slice(&eocd_count.to_le_bytes());
        eocd.extend_from_slice(&eocd_cd_size.to_le_bytes());
        eocd.extend_from_slice(&eocd_cd_offset.to_le_bytes());
        eocd.extend_from_slice(&0u16.to_le_bytes());
        self.write_bytes(&eocd)?;
        self.out.flush().map_err(|e| e.to_string())?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Temp spool directory
// ---------------------------------------------------------------------------

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(label: &str) -> Result<Self, String> {
        static COUNTER: AtomicUsize = AtomicUsize::new(0);
        let base = std::env::temp_dir();
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for attempt in 0..100usize {
            let n = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("paqi-batch-{label}-{pid}-{nanos}-{n}-{attempt}"));
            match std::fs::create_dir(&path) {
                Ok(()) => return Ok(Self { path }),
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(format!("could not create temporary directory: {e}"));
                }
            }
        }
        Err("could not create a unique temporary directory".into())
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Output classification and thread pool
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
enum OutputKind {
    Dir(PathBuf),
    Zip(PathBuf),
}

fn classify_output(output: &Path) -> Result<OutputKind, String> {
    if output.is_dir() {
        return Ok(OutputKind::Dir(output.to_path_buf()));
    }
    if is_zip_extension(output) {
        if output.exists() {
            return Err(format!(
                "{}: exists and is not a directory",
                output.display()
            ));
        }
        return Ok(OutputKind::Zip(output.to_path_buf()));
    }
    if output.exists() {
        return Err(format!(
            "{}: batch output must be a directory or .zip archive",
            output.display()
        ));
    }
    Ok(OutputKind::Dir(output.to_path_buf()))
}

fn parallel_run<T, F>(n: usize, jobs: usize, f: F) -> Vec<Result<T, String>>
where
    T: Send,
    F: Fn(usize) -> Result<T, String> + Sync,
{
    let results: Vec<Mutex<Option<Result<T, String>>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let next = AtomicUsize::new(0);
    let workers = jobs.max(1).min(n.max(1));
    // The codec builds large model state on the stack; match a normal main-thread
    // stack budget rather than the 2 MiB std thread default.
    const WORKER_STACK: usize = 32 * 1024 * 1024;
    let spawn_error: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let builder = std::thread::Builder::new()
                .name("paqi-batch-worker".into())
                .stack_size(WORKER_STACK);
            match builder.spawn_scoped(scope, || loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= n {
                    break;
                }
                let res = f(idx);
                if let Ok(mut slot) = results[idx].lock() {
                    *slot = Some(res);
                }
            }) {
                Ok(_) => {}
                Err(e) => {
                    if let Ok(mut slot) = spawn_error.lock() {
                        *slot = Some(format!("could not spawn batch worker thread: {e}"));
                    }
                    break;
                }
            }
        }
    });
    if let Some(err) = spawn_error.into_inner().ok().flatten() {
        return (0..n).map(|_| Err(err.clone())).collect();
    }
    results
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .ok()
                .flatten()
                .unwrap_or_else(|| Err("worker did not produce a result".into()))
        })
        .collect()
}

#[derive(Clone, Debug)]
struct EntryOutcome {
    size: u64,
    crc32: u32,
    input_bytes: u64,
    output_bytes: u64,
    pixels: u64,
}

fn check_duplicates(entries: &[WorkEntry]) -> Result<(), String> {
    let mut seen = HashSet::new();
    for e in entries {
        if !seen.insert(e.out_name.clone()) {
            return Err(format!("duplicate output member '{}'", e.out_name));
        }
    }
    Ok(())
}

fn read_source(source: &EntrySource) -> Result<Vec<u8>, String> {
    match source {
        EntrySource::File(path) => {
            std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))
        }
        EntrySource::Zip { archive, meta } => read_zip_entry(archive, meta),
    }
}

fn write_dir_output(output: &Path, out_name: &str, bytes: &[u8]) -> Result<(), String> {
    let path = join_relative(output, out_name);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    }
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_spool(spool_dir: &Path, idx: usize, bytes: &[u8]) -> Result<(PathBuf, u32), String> {
    let path = spool_dir.join(format!("{idx:08}.spool"));
    std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(bytes);
    Ok((path, hasher.finalize()))
}

fn finish_zip_output(
    output: &Path,
    entries: &[WorkEntry],
    results: &[EntryOutcome],
    spool_paths: &[PathBuf],
) -> Result<(), String> {
    let res = (|| -> Result<(), String> {
        let mut writer = ZipWriter::new(output)?;
        for ((entry, outcome), spool) in entries.iter().zip(results).zip(spool_paths) {
            writer.add_spooled(&entry.out_name, spool, outcome.size, outcome.crc32)?;
        }
        writer.finish()
    })();
    if res.is_err() {
        let _ = std::fs::remove_file(output);
    }
    res
}

fn collect_outcomes(
    entries: &[WorkEntry],
    results: Vec<Result<(EntryOutcome, Option<PathBuf>), String>>,
    started: Instant,
) -> Result<(BatchSummary, Vec<EntryOutcome>, Vec<PathBuf>), String> {
    let mut outcomes = Vec::with_capacity(results.len());
    let mut spools = Vec::with_capacity(results.len());
    for (idx, res) in results.into_iter().enumerate() {
        match res {
            Ok((o, spool)) => {
                outcomes.push(o);
                spools.push(spool.unwrap_or_default());
            }
            Err(e) => return Err(format!("{}: {e}", entries[idx].source_name)),
        }
    }
    let mut summary = BatchSummary {
        entries: entries.len(),
        elapsed_secs: started.elapsed().as_secs_f64(),
        ..Default::default()
    };
    for o in &outcomes {
        summary.input_bytes += o.input_bytes;
        summary.output_bytes += o.output_bytes;
        summary.pixels += o.pixels;
    }
    Ok((summary, outcomes, spools))
}

// ---------------------------------------------------------------------------
// Batch compression
// ---------------------------------------------------------------------------

#[cfg(feature = "encoder")]
fn suggest_ext_name(name: &str) -> &'static str {
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    match ext.as_str() {
        "png" => "png",
        "bmp" => "bmp",
        "tif" | "tiff" => "tif",
        "ppm" => "ppm",
        "pgm" => "pgm",
        "pnm" => "pnm",
        "tga" => "tga",
        _ => "png",
    }
}

#[cfg(feature = "encoder")]
fn encode_entry(
    data: &[u8],
    source_name: &str,
    pixels_mode: bool,
    verify: bool,
) -> Result<(Vec<u8>, u64), String> {
    if !pixels_mode && crate::jpeg::is_jpeg(data) {
        let info = crate::jpeg::info(data).ok();
        let outcome = crate::jpeg::transcode(data)?;
        if verify {
            #[cfg(feature = "decoder")]
            {
                let back = if crate::jpeg::is_container(&outcome.bytes) {
                    crate::jpeg::restore(&outcome.bytes)?
                } else {
                    outcome.bytes.clone()
                };
                if back != data {
                    return Err("verification failed: JPEG reconstruction differs".into());
                }
            }
            #[cfg(not(feature = "decoder"))]
            {
                return Err("--verify requires the full paqi binary".into());
            }
        }
        let px = info.map(|i| i.width as u64 * i.height as u64).unwrap_or(0);
        return Ok((outcome.bytes, px));
    }
    let img = crate::image::load_bytes(data, Path::new(source_name))?;
    let coded = crate::codec::encode(
        &img,
        crate::codec::EncodeOptions::default(),
        suggest_ext_name(source_name),
    )?;
    if verify {
        #[cfg(feature = "decoder")]
        {
            let (back, _) = crate::codec::decode(&coded)?;
            if back != img {
                return Err("verification failed: decoded image differs from input".into());
            }
        }
        #[cfg(not(feature = "decoder"))]
        {
            return Err("--verify requires the full paqi binary".into());
        }
    }
    Ok((coded, img.width as u64 * img.height as u64))
}

#[cfg(feature = "encoder")]
fn expand_compress_inputs(inputs: &[InputRef]) -> Result<Vec<WorkEntry>, String> {
    let mut entries = Vec::new();
    for input in inputs {
        let md =
            std::fs::metadata(&input.path).map_err(|e| format!("{}: {e}", input.path.display()))?;
        if md.is_dir() {
            let files = walk_directory(&input.path, supported_image_ext)?;
            if files.is_empty() {
                return Err(format!(
                    "{}: no supported image files found",
                    input.path.display()
                ));
            }
            for (rel, path) in files {
                let out_name = format!("{rel}.paqi");
                validate_relative_name(&out_name, false)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                entries.push(WorkEntry {
                    source_name: rel,
                    out_name,
                    source: EntrySource::File(path),
                });
            }
        } else if md.is_file() && looks_like_zip(&input.path) {
            let zentries = read_zip_entries(&input.path)?;
            let mut count = 0usize;
            for meta in zentries {
                if meta.is_dir {
                    continue;
                }
                let out_name = format!("{}.paqi", meta.name);
                entries.push(WorkEntry {
                    source_name: meta.name.clone(),
                    out_name,
                    source: EntrySource::Zip {
                        archive: input.path.clone(),
                        meta,
                    },
                });
                count += 1;
            }
            if count == 0 {
                return Err(format!(
                    "{}: ZIP archive contains no image entries",
                    input.path.display()
                ));
            }
        } else if md.is_file() {
            let name = explicit_input_name(&input.path, input.naming_base.as_deref())?;
            validate_relative_name(&name, false)
                .map_err(|e| format!("{}: {e}", input.path.display()))?;
            let out_name = format!("{name}.paqi");
            entries.push(WorkEntry {
                source_name: name,
                out_name,
                source: EntrySource::File(input.path.clone()),
            });
        } else {
            return Err(format!(
                "{}: not a regular file or directory",
                input.path.display()
            ));
        }
    }
    if entries.is_empty() {
        return Err("no input images found".into());
    }
    check_duplicates(&entries)?;
    Ok(entries)
}

#[cfg(feature = "encoder")]
pub fn compress_batch(
    inputs: &[InputRef],
    output: &Path,
    opts: &CompressBatchOptions,
) -> Result<BatchSummary, String> {
    if opts.verify {
        #[cfg(not(feature = "decoder"))]
        {
            return Err("--verify requires the full paqi binary".into());
        }
    }
    let started = Instant::now();
    let entries = expand_compress_inputs(inputs)?;
    let output_kind = classify_output(output)?;
    let jobs = opts.jobs.max(1);
    let spool_dir = match &output_kind {
        OutputKind::Zip(_) => Some(TempDir::new("compress")?),
        OutputKind::Dir(dir) => {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            None
        }
    };
    let pixels_mode = opts.pixels;
    let verify = opts.verify;
    let entries_ref = &entries;
    let output_kind_ref = &output_kind;
    let spool_dir_ref = &spool_dir;
    let results = parallel_run(entries.len(), jobs, |idx| {
        let entry = &entries_ref[idx];
        let data = read_source(&entry.source)?;
        let input_bytes = data.len() as u64;
        let (bytes, pixels) = encode_entry(&data, &entry.source_name, pixels_mode, verify)?;
        let output_bytes = bytes.len() as u64;
        match output_kind_ref {
            OutputKind::Dir(dir) => {
                write_dir_output(dir, &entry.out_name, &bytes)?;
                Ok((
                    EntryOutcome {
                        size: output_bytes,
                        crc32: 0,
                        input_bytes,
                        output_bytes,
                        pixels,
                    },
                    None,
                ))
            }
            OutputKind::Zip(_) => {
                let spool = spool_dir_ref.as_ref().expect("spool dir");
                let (path, crc) = write_spool(spool.path(), idx, &bytes)?;
                Ok((
                    EntryOutcome {
                        size: output_bytes,
                        crc32: crc,
                        input_bytes,
                        output_bytes,
                        pixels,
                    },
                    Some(path),
                ))
            }
        }
    });
    let (mut summary, outcomes, spool_paths) = collect_outcomes(&entries, results, started)?;
    if let OutputKind::Zip(zip_path) = &output_kind {
        finish_zip_output(zip_path, &entries, &outcomes, &spool_paths)?;
    }
    summary.elapsed_secs = started.elapsed().as_secs_f64();
    Ok(summary)
}

// ---------------------------------------------------------------------------
// Batch decompression
// ---------------------------------------------------------------------------

#[cfg(feature = "decoder")]
fn decode_entry(data: &[u8], out_name: &str, verify: bool) -> Result<(Vec<u8>, u64), String> {
    if crate::jpeg::is_container(data) {
        let restored = crate::jpeg::restore(data)?;
        let info = crate::jpeg::info(&restored)?;
        let px = info.width as u64 * info.height as u64;
        return Ok((restored, px));
    }
    if crate::jpeg::is_jpeg(data) {
        let info = crate::jpeg::info(data)?;
        let px = info.width as u64 * info.height as u64;
        return Ok((data.to_vec(), px));
    }
    if data.len() < 5 || &data[..5] != b"PAQ2D" {
        return Err("not a PAQI image stream or JPEG (bad magic)".into());
    }
    let (img, header) = crate::codec::decode(data)?;
    let _ = &header;
    if verify {
        #[cfg(feature = "encoder")]
        {
            let recoded = crate::codec::encode(
                &img,
                crate::codec::EncodeOptions::default(),
                &header.suggest_ext,
            )?;
            if recoded != data {
                return Err("verification failed: re-encoded stream differs".into());
            }
        }
        #[cfg(not(feature = "encoder"))]
        {
            let (again, _) = crate::codec::decode(data)?;
            if again != img {
                return Err("verification failed: second decode differs".into());
            }
        }
    }
    let bytes = crate::image::encode_bytes(&img, Path::new(out_name))?;
    Ok((bytes, img.width as u64 * img.height as u64))
}

#[cfg(feature = "decoder")]
fn expand_decompress_inputs(inputs: &[InputRef]) -> Result<Vec<WorkEntry>, String> {
    let mut entries = Vec::new();
    for input in inputs {
        let md =
            std::fs::metadata(&input.path).map_err(|e| format!("{}: {e}", input.path.display()))?;
        if md.is_dir() {
            let files = walk_directory(&input.path, |ext| {
                ext.eq_ignore_ascii_case("paq") || ext.eq_ignore_ascii_case("paqi")
            })?;
            if files.is_empty() {
                return Err(format!(
                    "{}: no .paq or .paqi files found",
                    input.path.display()
                ));
            }
            for (rel, path) in files {
                let out_name = strip_paq_suffix(&rel)
                    .ok_or_else(|| format!("{}: expected .paq or .paqi", path.display()))?;
                validate_relative_name(&out_name, false).map_err(|e| format!("{rel}: {e}"))?;
                entries.push(WorkEntry {
                    source_name: rel,
                    out_name,
                    source: EntrySource::File(path),
                });
            }
        } else if md.is_file() && looks_like_zip(&input.path) {
            let zentries = read_zip_entries(&input.path)?;
            let mut count = 0usize;
            for meta in zentries {
                if meta.is_dir {
                    continue;
                }
                let out_name = strip_paq_suffix(&meta.name).ok_or_else(|| {
                    format!(
                        "{}: entry '{}': expected .paq or .paqi stream",
                        input.path.display(),
                        meta.name
                    )
                })?;
                validate_relative_name(&out_name, false)
                    .map_err(|e| format!("{}: entry '{}': {e}", input.path.display(), meta.name))?;
                entries.push(WorkEntry {
                    source_name: meta.name.clone(),
                    out_name,
                    source: EntrySource::Zip {
                        archive: input.path.clone(),
                        meta,
                    },
                });
                count += 1;
            }
            if count == 0 {
                return Err(format!(
                    "{}: ZIP archive contains no PAQI streams",
                    input.path.display()
                ));
            }
        } else if md.is_file() {
            let name = explicit_input_name(&input.path, input.naming_base.as_deref())?;
            let out_name = strip_paq_suffix(&name)
                .ok_or_else(|| format!("{}: expected .paq or .paqi input", input.path.display()))?;
            validate_relative_name(&out_name, false)
                .map_err(|e| format!("{}: {e}", input.path.display()))?;
            entries.push(WorkEntry {
                source_name: name,
                out_name,
                source: EntrySource::File(input.path.clone()),
            });
        } else {
            return Err(format!(
                "{}: not a regular file or directory",
                input.path.display()
            ));
        }
    }
    if entries.is_empty() {
        return Err("no input PAQI streams found".into());
    }
    check_duplicates(&entries)?;
    Ok(entries)
}

#[cfg(feature = "decoder")]
pub fn decompress_batch(
    inputs: &[InputRef],
    output: &Path,
    opts: &DecompressBatchOptions,
) -> Result<BatchSummary, String> {
    let started = Instant::now();
    let entries = expand_decompress_inputs(inputs)?;
    let output_kind = classify_output(output)?;
    let jobs = opts.jobs.max(1);
    let spool_dir = match &output_kind {
        OutputKind::Zip(_) => Some(TempDir::new("decompress")?),
        OutputKind::Dir(dir) => {
            std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
            None
        }
    };
    let verify = opts.verify;
    // Parallel results carry an optional spool path for ZIP output.
    let entries_ref = &entries;
    let output_kind_ref = &output_kind;
    let spool_dir_ref = &spool_dir;
    let raw_results = parallel_run(entries.len(), jobs, |idx| {
        let entry = &entries_ref[idx];
        let data = read_source(&entry.source)?;
        let input_bytes = data.len() as u64;
        let (bytes, pixels) = decode_entry(&data, &entry.out_name, verify)?;
        let output_bytes = bytes.len() as u64;
        match output_kind_ref {
            OutputKind::Dir(dir) => {
                write_dir_output(dir, &entry.out_name, &bytes)?;
                Ok((
                    EntryOutcome {
                        size: output_bytes,
                        crc32: 0,
                        input_bytes,
                        output_bytes,
                        pixels,
                    },
                    None,
                ))
            }
            OutputKind::Zip(_) => {
                let spool = spool_dir_ref.as_ref().expect("spool dir");
                let (path, crc) = write_spool(spool.path(), idx, &bytes)?;
                Ok((
                    EntryOutcome {
                        size: output_bytes,
                        crc32: crc,
                        input_bytes,
                        output_bytes,
                        pixels,
                    },
                    Some(path),
                ))
            }
        }
    });
    let (mut summary, outcomes, spool_paths) = collect_outcomes(&entries, raw_results, started)?;
    if let OutputKind::Zip(zip_path) = &output_kind {
        finish_zip_output(zip_path, &entries, &outcomes, &spool_paths)?;
    }
    summary.elapsed_secs = started.elapsed().as_secs_f64();
    Ok(summary)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_names() {
        assert!(validate_relative_name("../escape", false).is_err());
        assert!(validate_relative_name("a/../b", false).is_err());
        assert!(validate_relative_name("/abs", false).is_err());
        assert!(validate_relative_name("C:/abs", false).is_err());
        assert!(validate_relative_name("a\\b", false).is_err());
        assert!(validate_relative_name("a//b", false).is_err());
        assert!(validate_relative_name("./a", false).is_err());
        assert_eq!(validate_relative_name("sub/a.png", false).unwrap(), false);
        assert_eq!(validate_relative_name("sub/", true).unwrap(), true);
    }

    #[test]
    fn strip_suffix_accepts_paq_and_paqi() {
        assert_eq!(strip_paq_suffix("a.png.paqi").as_deref(), Some("a.png"));
        assert_eq!(strip_paq_suffix("a.png.paq").as_deref(), Some("a.png"));
        assert_eq!(strip_paq_suffix("a.png.PAQI").as_deref(), Some("a.png"));
        assert_eq!(strip_paq_suffix("a.png"), None);
    }

    #[test]
    fn zip64_writer_and_reader_handle_many_entries() {
        let tmp = TempDir::new("zip64").unwrap();
        let path = tmp.path().join("many.zip");
        let mut writer = ZipWriter::new(&path).unwrap();
        for i in 0..65535u32 {
            writer.entries.push(ZipCentralRecord {
                name: format!("f{i:05}"),
                crc32: 0,
                size: 0,
                offset: 0,
            });
        }
        writer.finish().unwrap();
        let entries = read_zip_entries(&path).unwrap();
        assert_eq!(entries.len(), 65535);
        assert_eq!(entries[0].name, "f00000");
        assert_eq!(entries[65534].name, "f65534");
    }

    #[test]
    fn zip64_entry_with_sentinel_fields_reads() {
        let tmp = TempDir::new("zip64_entry").unwrap();
        let path = tmp.path().join("entry64.zip");
        let data = b"hello";
        let crc = {
            let mut h = crc32fast::Hasher::new();
            h.update(data);
            h.finalize()
        };
        let name = b"a.png";
        let mut out = Vec::new();
        // Local header at offset 0 (normal local sizes are ignored by the reader).
        out.extend_from_slice(&ZIP_LOCAL_SIG.to_le_bytes());
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
        out.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&33u16.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(data);
        let cd_offset = out.len() as u64;
        let mut cd = Vec::new();
        cd.extend_from_slice(&ZIP_CENTRAL_SIG.to_le_bytes());
        cd.extend_from_slice(&((3u16 << 8) | 45).to_le_bytes());
        cd.extend_from_slice(&45u16.to_le_bytes());
        cd.extend_from_slice(&ZIP_FLAG_UTF8.to_le_bytes());
        cd.extend_from_slice(&ZIP_METHOD_STORED.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&33u16.to_le_bytes());
        cd.extend_from_slice(&crc.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(&(name.len() as u16).to_le_bytes());
        cd.extend_from_slice(&28u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&0u16.to_le_bytes());
        cd.extend_from_slice(&ZIP_EXTERNAL_ATTRS.to_le_bytes());
        cd.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        cd.extend_from_slice(name);
        cd.extend_from_slice(&0x0001u16.to_le_bytes());
        cd.extend_from_slice(&24u16.to_le_bytes());
        cd.extend_from_slice(&(data.len() as u64).to_le_bytes());
        cd.extend_from_slice(&(data.len() as u64).to_le_bytes());
        cd.extend_from_slice(&0u64.to_le_bytes());
        let cd_size = cd.len() as u64;
        out.extend_from_slice(&cd);
        let z64_offset = out.len() as u64;
        out.extend_from_slice(&ZIP64_EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&44u64.to_le_bytes());
        out.extend_from_slice(&((3u16 << 8) | 45).to_le_bytes());
        out.extend_from_slice(&45u16.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&ZIP64_LOCATOR_SIG.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&z64_offset.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        out.extend_from_slice(&0xFFFFu16.to_le_bytes());
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        std::fs::write(&path, out).unwrap();
        let entries = read_zip_entries(&path).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "a.png");
        assert_eq!(entries[0].uncomp_size, data.len() as u64);
        assert_eq!(entries[0].comp_size, data.len() as u64);
        assert_eq!(entries[0].local_header_offset, 0);
        assert_eq!(read_zip_entry(&path, &entries[0]).unwrap(), data);
    }
}
