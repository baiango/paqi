fn main() {
    if let Err(e) = paqi::cli::cli_encode() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
