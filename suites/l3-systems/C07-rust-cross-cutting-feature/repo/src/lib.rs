//! Tern: a small statically typed scripting language.
//!
//! Pipeline: `lexer` -> `parser` (-> `ast`) -> `checker` -> either the
//! tree-walking `interp` or `compiler` + `vm`. `pretty` formats source,
//! `dump` serializes the AST as S-expressions, `bytecode` disassembles
//! compiled code and `repl` implements the interactive loop.

pub mod ast;
pub mod builtins;
pub mod bytecode;
pub mod checker;
pub mod compiler;
pub mod dump;
pub mod interp;
pub mod lexer;
pub mod parser;
pub mod pretty;
pub mod repl;
pub mod span;
pub mod types;
pub mod value;
pub mod vm;

pub use span::{Diagnostic, Phase, Span};

/// Which execution engine runs a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Interp,
    Vm,
}

/// Result of running a program: everything printed, plus the rendered
/// error that stopped it (static errors produce no output).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub output: String,
    pub error: Option<String>,
}

/// Lex and parse.
pub fn parse_source(src: &str) -> Result<ast::Program, Diagnostic> {
    let tokens = lexer::lex(src)?;
    parser::parse(&tokens)
}

/// Lex, parse and type check.
pub fn analyze(src: &str) -> Result<(ast::Program, checker::CheckInfo), Diagnostic> {
    let program = parse_source(src)?;
    let info = checker::check(&program)?;
    Ok((program, info))
}

/// Type check `src`; errors are rendered with line and column.
pub fn check_source(src: &str) -> Result<checker::CheckInfo, String> {
    analyze(src)
        .map(|(_, info)| info)
        .map_err(|d| d.render(src))
}

/// Canonically format `src` (parse only; no type checking).
pub fn format_source(src: &str) -> Result<String, String> {
    parse_source(src)
        .map(|p| pretty::format_program(&p))
        .map_err(|d| d.render(src))
}

/// S-expression dump of the AST (parse only; no type checking).
pub fn dump_source(src: &str) -> Result<String, String> {
    parse_source(src)
        .map(|p| dump::dump_program(&p))
        .map_err(|d| d.render(src))
}

/// Disassembly of the compiled program (requires a well-typed program).
pub fn disasm_source(src: &str) -> Result<String, String> {
    analyze(src)
        .map(|(p, _)| compiler::compile(&p).disassemble())
        .map_err(|d| d.render(src))
}

/// Parse, check and run `src` on the chosen backend.
pub fn run_source(src: &str, backend: Backend) -> Outcome {
    let program = match analyze(src) {
        Ok((p, _)) => p,
        Err(d) => {
            return Outcome {
                output: String::new(),
                error: Some(d.render(src)),
            }
        }
    };
    let (output, err) = match backend {
        Backend::Interp => interp::run(&program),
        Backend::Vm => vm::run(&compiler::compile(&program)),
    };
    Outcome {
        output,
        error: err.map(|d| d.render(src)),
    }
}
