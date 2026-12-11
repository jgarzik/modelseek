//! Command-line front end:
//!
//! ```text
//! stencil [--trim-blocks] [--strict] [--no-escape] [--data FILE] <template-dir> <template>...
//! ```
//!
//! Several template names may be given; they are rendered in order with
//! the same engine and the same context data, separated by blank lines.

use std::process::ExitCode;
use stencil::{parse_json, AutoEscape, Config, Engine, FileLoader, Value};

fn usage() -> ExitCode {
    eprintln!("usage: stencil [--trim-blocks] [--strict] [--no-escape] [--data FILE] <template-dir> <template>...");
    ExitCode::from(2)
}

fn main() -> ExitCode {
    let mut config = Config::default();
    let mut data_file: Option<String> = None;
    let mut positional = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--trim-blocks" => config.trim_blocks = true,
            "--strict" => config.strict_undefined = true,
            "--no-escape" => config.autoescape = AutoEscape::Never,
            "--data" => match args.next() {
                Some(f) => data_file = Some(f),
                None => return usage(),
            },
            "-h" | "--help" => return usage(),
            _ if a.starts_with("--") => {
                eprintln!("unknown option {}", a);
                return usage();
            }
            _ => positional.push(a),
        }
    }
    if positional.len() < 2 {
        return usage();
    }
    let ctx = match &data_file {
        Some(path) => match std::fs::read_to_string(path)
            .map_err(|e| e.to_string())
            .and_then(|s| parse_json(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                eprintln!("{}: {}", path, e);
                return ExitCode::from(1);
            }
        },
        None => Value::map(Vec::<(String, Value)>::new()),
    };
    let engine = Engine::with_config(FileLoader::new(&positional[0]), config);
    for (i, name) in positional[1..].iter().enumerate() {
        match engine.render(name, &ctx) {
            Ok(out) => {
                if i > 0 {
                    println!();
                }
                print!("{}", out);
            }
            Err(e) => {
                eprintln!("{}", e);
                return ExitCode::from(1);
            }
        }
    }
    ExitCode::SUCCESS
}
