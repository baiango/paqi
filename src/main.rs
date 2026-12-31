fn main() {
    if let Err(e) = paqi::cli::cli_paqi() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
