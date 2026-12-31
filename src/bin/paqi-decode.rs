fn main() {
    if let Err(e) = paqi::cli::cli_decode() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
