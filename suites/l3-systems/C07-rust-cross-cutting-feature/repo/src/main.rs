//! Command-line driver.
//!
//! ```text
//! tern run FILE        run with the tree-walking interpreter
//! tern vm FILE         run with the bytecode VM
//! tern check FILE      type check only
//! tern fmt FILE        print the canonically formatted source
//! tern dump FILE       print the AST as S-expressions
//! tern disasm FILE     print the compiled bytecode
//! tern repl            interactive session
//! ```

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use tern::{repl::Repl, Backend};

fn usage() -> ExitCode {
    eprintln!("usage: tern (run|vm|check|fmt|dump|disasm) FILE | tern repl");
    ExitCode::from(2)
}

fn emit(result: Result<String, String>) -> ExitCode {
    match result {
        Ok(text) => {
            print!("{}", text);
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{}", e);
            ExitCode::FAILURE
        }
    }
}

fn repl() -> ExitCode {
    let mut repl = Repl::new();
    let stdin = io::stdin();
    let mut out = io::stdout();
    loop {
        print!("> ");
        let _ = out.flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        if line.trim() == ":quit" {
            break;
        }
        print!("{}", repl.eval_line(&line));
    }
    ExitCode::SUCCESS
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd] if cmd == "repl" => repl(),
        [cmd, file] => {
            let src = match std::fs::read_to_string(file) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("cannot read {}: {}", file, e);
                    return ExitCode::FAILURE;
                }
            };
            match cmd.as_str() {
                "run" | "vm" => {
                    let backend = if cmd == "run" {
                        Backend::Interp
                    } else {
                        Backend::Vm
                    };
                    let outcome = tern::run_source(&src, backend);
                    print!("{}", outcome.output);
                    match outcome.error {
                        Some(e) => {
                            eprintln!("{}", e);
                            ExitCode::FAILURE
                        }
                        None => ExitCode::SUCCESS,
                    }
                }
                "check" => emit(tern::check_source(&src).map(|_| "ok\n".to_string())),
                "fmt" => emit(tern::format_source(&src)),
                "dump" => emit(tern::dump_source(&src)),
                "disasm" => emit(tern::disasm_source(&src)),
                _ => usage(),
            }
        }
        _ => usage(),
    }
}
