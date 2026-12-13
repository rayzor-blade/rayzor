//! `rd_check [--macro] FILE...`: parse each file with the recursive descent
//! parser alone and report where it fails, as line, column and source text.
//! `--macro` defines `macro`, as the macro context sees a file.

use parser::preprocessor::{PreprocessorConfig, preprocess};

fn main() {
    let mut macro_context = false;
    let mut files = Vec::new();
    for arg in std::env::args().skip(1) {
        if arg == "--macro" {
            macro_context = true;
        } else {
            files.push(arg);
        }
    }
    let mut failed = 0;
    for path in &files {
        let Ok(source) = std::fs::read_to_string(path) else {
            println!("UNREADABLE {path}");
            continue;
        };
        let mut config = PreprocessorConfig::default();
        if macro_context {
            config.defines.insert("macro".into());
        }
        let text = preprocess(&source, &config);
        let name = path.rsplit('/').next().unwrap_or(path);
        match parser::rd::rd_parse(&text, name, name == "import.hx", false) {
            Ok(_) => println!("ok {path}"),
            Err(errors) => {
                failed += 1;
                for error in errors.iter().take(1) {
                    let at = error.span.start.min(text.len());
                    let before = &text[..text.floor_char_boundary(at)];
                    let line = before.matches('\n').count() + 1;
                    let column = before.rsplit('\n').next().map_or(0, str::len) + 1;
                    let shown = text.lines().nth(line - 1).unwrap_or("").trim();
                    println!(
                        "FAIL {path}:{line}:{column}: {}\n    {shown}",
                        error.message
                    );
                }
            }
        }
    }
    if failed > 0 {
        std::process::exit(1);
    }
}
