use std::fs;
use std::process::Command;

fn git(args: &[&str]) -> Option<String> {
    let out = Command::new("git").args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if s.is_empty() { None } else { Some(s) }
}

fn read_head_commit() -> Option<String> {
    let head = fs::read_to_string(".git/HEAD").ok()?;
    let head = head.trim().to_string();
    if let Some(rest) = head.strip_prefix("ref: ") {
        let ref_path = format!(".git/{rest}");
        let sha = fs::read_to_string(ref_path).ok()?.trim().to_string();
        Some(sha[..sha.len().min(12)].to_string())
    } else if head.len() >= 12 {
        Some(head[..12].to_string())
    } else {
        None
    }
}

fn main() {
    let commit = git(&["rev-parse", "--short=12", "HEAD"])
        .or_else(read_head_commit)
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=PAQI_GIT_COMMIT={commit}");
    println!("cargo:rerun-if-changed=build.rs");

    if let Some(dir) = git(&["rev-parse", "--path-format=absolute", "--git-dir"]) {
        println!("cargo:rerun-if-changed={dir}/HEAD");
        if let Some(common) = git(&["rev-parse", "--path-format=absolute", "--git-common-dir"]) {
            println!("cargo:rerun-if-changed={common}/packed-refs");
            if let Some(r) = git(&["symbolic-ref", "-q", "HEAD"]) {
                println!("cargo:rerun-if-changed={common}/{r}");
            }
        }
    }
}
