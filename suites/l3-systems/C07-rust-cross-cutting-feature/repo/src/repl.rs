//! Interactive read-eval-print loop.
//!
//! The REPL keeps the source of every statement that ran successfully and
//! re-runs the whole buffer for each new line, echoing only output that was
//! not shown before. Commands:
//!
//! * `:type EXPR`  — print the static type of an expression
//! * `:fmt`        — print the formatted session buffer
//! * `:dump`       — print the AST dump of the session buffer
//! * `:reset`      — forget everything
//! * `:help`       — list commands
//!
//! A line that is a bare expression (no trailing `;`) is evaluated and its
//! value printed, unless its type is `unit`; it is not added to the buffer.
//! Errors are shown without positions, e.g. `type error: undefined variable 'x'`.

use crate::{analyze, dump, interp, lexer, parser, pretty, types::Type};

#[derive(Default)]
pub struct Repl {
    buffer: String,
    /// Length of the output produced by `buffer` alone.
    printed: usize,
}

const HELP: &str = ":type EXPR  show the type of an expression\n:fmt        format the session\n:dump       dump the session AST\n:reset      clear the session\n:help       show this help\n";

impl Repl {
    pub fn new() -> Repl {
        Repl::default()
    }

    /// Run `src` (buffer plus extra text). On success returns the full output.
    fn run(&self, src: &str) -> Result<String, String> {
        let (program, _) = analyze(src).map_err(|d| d.render_short())?;
        let (out, err) = interp::run(&program);
        match err {
            Some(d) => Err(format!(
                "{}{}",
                &out[self.printed.min(out.len())..],
                d.render_short()
            )),
            None => Ok(out),
        }
    }

    fn is_bare_expr(line: &str) -> bool {
        match lexer::lex(line) {
            Ok(tokens) => parser::parse_expr(&tokens).is_ok(),
            Err(_) => false,
        }
    }

    fn expr_type(&self, expr: &str) -> Result<Type, String> {
        let src = format!("{}\n{};", self.buffer, expr);
        let (_, info) = analyze(&src).map_err(|d| d.render_short())?;
        Ok(info.last_expr_type.unwrap_or(Type::Unit))
    }

    /// Process one line of input and return the text to show (possibly
    /// empty). Output lines end with `\n`.
    pub fn eval_line(&mut self, line: &str) -> String {
        let line = line.trim();
        if line.is_empty() {
            return String::new();
        }
        if let Some(rest) = line.strip_prefix(":type") {
            return match self.expr_type(rest.trim()) {
                Ok(t) => format!("{}\n", t),
                Err(e) => format!("{}\n", e),
            };
        }
        match line {
            ":fmt" => {
                return match crate::parse_source(&self.buffer) {
                    Ok(p) => pretty::format_program(&p),
                    Err(d) => format!("{}\n", d.render_short()),
                }
            }
            ":dump" => {
                return match crate::parse_source(&self.buffer) {
                    Ok(p) => dump::dump_program(&p),
                    Err(d) => format!("{}\n", d.render_short()),
                }
            }
            ":reset" => {
                *self = Repl::new();
                return String::new();
            }
            ":help" => return HELP.to_string(),
            _ => {}
        }
        if line.starts_with(':') {
            return format!("unknown command {}\n", line);
        }
        if Self::is_bare_expr(line) {
            let ty = match self.expr_type(line) {
                Ok(t) => t,
                Err(e) => return format!("{}\n", e),
            };
            let src = if ty == Type::Unit {
                format!("{}\n{};", self.buffer, line)
            } else {
                format!("{}\nprint({});", self.buffer, line)
            };
            return match self.run(&src) {
                Ok(out) => out[self.printed.min(out.len())..].to_string(),
                Err(e) => format!("{}\n", e),
            };
        }
        let src = format!("{}\n{}", self.buffer, line);
        match self.run(&src) {
            Ok(out) => {
                let fresh = out[self.printed.min(out.len())..].to_string();
                self.buffer = src;
                self.printed = out.len();
                fresh
            }
            Err(e) => format!("{}\n", e),
        }
    }
}
