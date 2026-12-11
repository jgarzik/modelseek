//! Tokenizing and parsing expressions inside tags.
//!
//! Precedence, loosest first:
//!
//! 1. `a if cond else b`
//! 2. `or`
//! 3. `and`
//! 4. `not`
//! 5. comparisons: `== != < <= > >= in, not in, is [not] test`
//! 6. `~` (string concatenation)
//! 7. `+ -`
//! 8. `* / // %`
//! 9. unary `-`
//! 10. postfix: `.attr`, `[index]`, `(call)`, `|filter`

use crate::ast::{BinOp, Expr, UnOp};
use crate::value::Value;

/// A parse error at an absolute byte offset in the template source.
#[derive(Debug, Clone, PartialEq)]
pub struct SyntaxError {
    pub message: String,
    pub offset: usize,
}

impl SyntaxError {
    pub fn new(message: impl Into<String>, offset: usize) -> Self {
        SyntaxError { message: message.into(), offset }
    }
}

pub type PResult<T> = Result<T, SyntaxError>;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Ident(String),
    Str(String),
    Int(i64),
    Float(f64),
    Op(&'static str),
    End,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub offset: usize,
}

const OPS: &[&str] = &[
    "==", "!=", "<=", ">=", "//", "<", ">", "+", "-", "*", "/", "%", "~", "|", ".", "[", "]", "(", ")", "{", "}", ",",
    ":", "=",
];

/// Tokenize the inner source of a tag.  `base` is the absolute offset of
/// `src` within the template so token offsets are absolute.
pub fn tokenize(src: &str, base: usize) -> PResult<Vec<Token>> {
    let bytes = src.as_bytes();
    let mut toks = Vec::new();
    let mut i = 0;
    'outer: while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        let start = i;
        if b.is_ascii_alphabetic() || b == b'_' {
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            toks.push(Token { tok: Tok::Ident(src[start..i].to_string()), offset: base + start });
            continue;
        }
        if b.is_ascii_digit() {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                i += 1;
            }
            let mut is_float = false;
            if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            let text: String = src[start..i].chars().filter(|c| *c != '_').collect();
            let tok = if is_float {
                Tok::Float(text.parse().map_err(|_| SyntaxError::new("invalid number", base + start))?)
            } else {
                Tok::Int(text.parse().map_err(|_| SyntaxError::new("integer literal too large", base + start))?)
            };
            toks.push(Token { tok, offset: base + start });
            continue;
        }
        if b == b'"' || b == b'\'' {
            let quote = b as char;
            let mut out = String::new();
            let mut chars = src[i + 1..].char_indices();
            loop {
                let Some((j, c)) = chars.next() else {
                    return Err(SyntaxError::new("unterminated string literal", base + start));
                };
                if c == quote {
                    i = i + 1 + j + 1;
                    break;
                }
                if c == '\\' {
                    let Some((_, e)) = chars.next() else {
                        return Err(SyntaxError::new("unterminated string literal", base + start));
                    };
                    match e {
                        'n' => out.push('\n'),
                        't' => out.push('\t'),
                        'r' => out.push('\r'),
                        '\\' => out.push('\\'),
                        '\'' => out.push('\''),
                        '"' => out.push('"'),
                        other => {
                            out.push('\\');
                            out.push(other);
                        }
                    }
                    continue;
                }
                out.push(c);
            }
            toks.push(Token { tok: Tok::Str(out), offset: base + start });
            continue;
        }
        for op in OPS {
            if src[i..].starts_with(op) {
                toks.push(Token { tok: Tok::Op(op), offset: base + start });
                i += op.len();
                continue 'outer;
            }
        }
        let c = src[i..].chars().next().unwrap_or('?');
        return Err(SyntaxError::new(format!("unexpected character '{}'", c), base + start));
    }
    toks.push(Token { tok: Tok::End, offset: base + src.len() });
    Ok(toks)
}

/// Recursive-descent parser over a token list.
pub struct ExprParser {
    toks: Vec<Token>,
    pos: usize,
}

impl ExprParser {
    pub fn new(toks: Vec<Token>) -> Self {
        ExprParser { toks, pos: 0 }
    }

    pub fn from_source(src: &str, base: usize) -> PResult<Self> {
        Ok(Self::new(tokenize(src, base)?))
    }

    pub fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }

    pub fn peek_at(&self, n: usize) -> &Tok {
        let i = (self.pos + n).min(self.toks.len() - 1);
        &self.toks[i].tok
    }

    pub fn offset(&self) -> usize {
        self.toks[self.pos].offset
    }

    pub fn advance(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    pub fn at_end(&self) -> bool {
        matches!(self.peek(), Tok::End)
    }

    pub fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Tok::Op(o) if *o == op)
    }

    pub fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(s) if s == kw)
    }

    pub fn eat_op(&mut self, op: &str) -> bool {
        if self.is_op(op) {
            self.advance();
            true
        } else {
            false
        }
    }

    pub fn eat_kw(&mut self, kw: &str) -> bool {
        if self.is_kw(kw) {
            self.advance();
            true
        } else {
            false
        }
    }

    pub fn expect_op(&mut self, op: &str) -> PResult<()> {
        if self.eat_op(op) {
            Ok(())
        } else {
            Err(self.unexpected(&format!("'{}'", op)))
        }
    }

    pub fn expect_kw(&mut self, kw: &str) -> PResult<()> {
        if self.eat_kw(kw) {
            Ok(())
        } else {
            Err(self.unexpected(&format!("'{}'", kw)))
        }
    }

    pub fn expect_ident(&mut self) -> PResult<String> {
        match self.peek().clone() {
            Tok::Ident(s) => {
                self.advance();
                Ok(s)
            }
            _ => Err(self.unexpected("a name")),
        }
    }

    pub fn expect_end(&mut self) -> PResult<()> {
        if self.at_end() {
            Ok(())
        } else {
            Err(self.unexpected("end of tag"))
        }
    }

    pub fn unexpected(&self, wanted: &str) -> SyntaxError {
        let found = match self.peek() {
            Tok::Ident(s) => format!("'{}'", s),
            Tok::Str(s) => format!("string \"{}\"", s),
            Tok::Int(i) => format!("number {}", i),
            Tok::Float(f) => format!("number {}", f),
            Tok::Op(o) => format!("'{}'", o),
            Tok::End => "end of tag".to_string(),
        };
        SyntaxError::new(format!("expected {}, found {}", wanted, found), self.offset())
    }

    /// Full expression including the conditional form.
    pub fn parse_expr(&mut self) -> PResult<Expr> {
        let then = self.parse_or()?;
        if self.is_kw("if") {
            self.advance();
            let cond = self.parse_or()?;
            let otherwise = if self.eat_kw("else") { Some(Box::new(self.parse_expr()?)) } else { None };
            return Ok(Expr::Cond { cond: Box::new(cond), then: Box::new(then), otherwise });
        }
        Ok(then)
    }

    /// Expression without the trailing `if … else …` form; used where `if`
    /// has another meaning (e.g. `for x in xs if x`).
    pub fn parse_or(&mut self) -> PResult<Expr> {
        let mut left = self.parse_and()?;
        while self.is_kw("or") {
            let off = self.advance().offset;
            let right = self.parse_and()?;
            left = Expr::Binary(BinOp::Or, Box::new(left), Box::new(right), off);
        }
        Ok(left)
    }

    fn parse_and(&mut self) -> PResult<Expr> {
        let mut left = self.parse_not()?;
        while self.is_kw("and") {
            let off = self.advance().offset;
            let right = self.parse_not()?;
            left = Expr::Binary(BinOp::And, Box::new(left), Box::new(right), off);
        }
        Ok(left)
    }

    fn parse_not(&mut self) -> PResult<Expr> {
        if self.is_kw("not") {
            let off = self.advance().offset;
            let inner = self.parse_not()?;
            return Ok(Expr::Unary(UnOp::Not, Box::new(inner), off));
        }
        self.parse_compare()
    }

    fn parse_compare(&mut self) -> PResult<Expr> {
        let mut left = self.parse_concat()?;
        loop {
            let off = self.offset();
            let op = match self.peek() {
                Tok::Op("==") => BinOp::Eq,
                Tok::Op("!=") => BinOp::Ne,
                Tok::Op("<") => BinOp::Lt,
                Tok::Op("<=") => BinOp::Le,
                Tok::Op(">") => BinOp::Gt,
                Tok::Op(">=") => BinOp::Ge,
                Tok::Ident(s) if s == "in" => BinOp::In,
                Tok::Ident(s) if s == "not" && matches!(self.peek_at(1), Tok::Ident(n) if n == "in") => {
                    self.advance();
                    BinOp::NotIn
                }
                Tok::Ident(s) if s == "is" => {
                    self.advance();
                    let negated = self.eat_kw("not");
                    let name = self.expect_ident()?;
                    let mut args = Vec::new();
                    if self.eat_op("(") {
                        args = self.parse_args_until(")")?;
                    }
                    left = Expr::Test { expr: Box::new(left), name, args, negated, offset: off };
                    continue;
                }
                _ => break,
            };
            self.advance();
            let right = self.parse_concat()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right), off);
        }
        Ok(left)
    }

    fn parse_concat(&mut self) -> PResult<Expr> {
        let mut left = self.parse_additive()?;
        while self.is_op("~") {
            let off = self.advance().offset;
            let right = self.parse_additive()?;
            left = Expr::Binary(BinOp::Concat, Box::new(left), Box::new(right), off);
        }
        Ok(left)
    }

    fn parse_additive(&mut self) -> PResult<Expr> {
        let mut left = self.parse_multiplicative()?;
        loop {
            let op = match self.peek() {
                Tok::Op("+") => BinOp::Add,
                Tok::Op("-") => BinOp::Sub,
                _ => break,
            };
            let off = self.advance().offset;
            let right = self.parse_multiplicative()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right), off);
        }
        Ok(left)
    }

    fn parse_multiplicative(&mut self) -> PResult<Expr> {
        let mut left = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Op("*") => BinOp::Mul,
                Tok::Op("/") => BinOp::Div,
                Tok::Op("//") => BinOp::FloorDiv,
                Tok::Op("%") => BinOp::Mod,
                _ => break,
            };
            let off = self.advance().offset;
            let right = self.parse_unary()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right), off);
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> PResult<Expr> {
        if self.is_op("-") {
            let off = self.advance().offset;
            let inner = self.parse_unary()?;
            return Ok(match inner {
                Expr::Lit(Value::Int(i)) => Expr::Lit(Value::Int(-i)),
                Expr::Lit(Value::Float(f)) => Expr::Lit(Value::Float(-f)),
                other => Expr::Unary(UnOp::Neg, Box::new(other), off),
            });
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> PResult<Expr> {
        let mut expr = self.parse_primary()?;
        loop {
            let off = self.offset();
            if self.eat_op(".") {
                let name = match self.peek().clone() {
                    Tok::Ident(s) => s,
                    Tok::Int(i) => i.to_string(),
                    _ => return Err(self.unexpected("attribute name")),
                };
                self.advance();
                expr = Expr::Attr(Box::new(expr), name, off);
            } else if self.eat_op("[") {
                let idx = self.parse_expr()?;
                self.expect_op("]")?;
                expr = Expr::Index(Box::new(expr), Box::new(idx), off);
            } else if self.eat_op("(") {
                let (args, kwargs) = self.parse_call_args()?;
                expr = Expr::Call { callee: Box::new(expr), args, kwargs, offset: off };
            } else if self.eat_op("|") {
                let name_off = self.offset();
                let name = self.expect_ident()?;
                let args = if self.eat_op("(") { self.parse_args_until(")")? } else { Vec::new() };
                expr = Expr::Filter { expr: Box::new(expr), name, args, offset: name_off };
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_call_args(&mut self) -> PResult<(Vec<Expr>, Vec<(String, Expr)>)> {
        let mut args = Vec::new();
        let mut kwargs = Vec::new();
        if self.eat_op(")") {
            return Ok((args, kwargs));
        }
        loop {
            let is_kwarg = matches!(self.peek(), Tok::Ident(_)) && matches!(self.peek_at(1), Tok::Op("="));
            if is_kwarg {
                let name = self.expect_ident()?;
                self.expect_op("=")?;
                kwargs.push((name, self.parse_expr()?));
            } else {
                if !kwargs.is_empty() {
                    return Err(SyntaxError::new("positional argument after keyword argument", self.offset()));
                }
                args.push(self.parse_expr()?);
            }
            if self.eat_op(")") {
                break;
            }
            self.expect_op(",")?;
        }
        Ok((args, kwargs))
    }

    fn parse_args_until(&mut self, close: &str) -> PResult<Vec<Expr>> {
        let mut args = Vec::new();
        if self.eat_op(close) {
            return Ok(args);
        }
        loop {
            args.push(self.parse_expr()?);
            if self.eat_op(close) {
                break;
            }
            self.expect_op(",")?;
            if self.eat_op(close) {
                break;
            }
        }
        Ok(args)
    }

    fn parse_primary(&mut self) -> PResult<Expr> {
        let tok = self.advance();
        match tok.tok {
            Tok::Int(i) => Ok(Expr::Lit(Value::Int(i))),
            Tok::Float(f) => Ok(Expr::Lit(Value::Float(f))),
            Tok::Str(s) => {
                // Adjacent string literals concatenate, as in Python.
                let mut s = s;
                while let Tok::Str(next) = self.peek().clone() {
                    self.advance();
                    s.push_str(&next);
                }
                Ok(Expr::Lit(Value::Str(s)))
            }
            Tok::Ident(name) => Ok(match name.as_str() {
                "true" | "True" => Expr::Lit(Value::Bool(true)),
                "false" | "False" => Expr::Lit(Value::Bool(false)),
                "none" | "None" | "null" => Expr::Lit(Value::Null),
                _ => Expr::Var(name, tok.offset),
            }),
            Tok::Op("(") => {
                let e = self.parse_expr()?;
                self.expect_op(")")?;
                Ok(e)
            }
            Tok::Op("[") => Ok(Expr::List(self.parse_args_until("]")?)),
            Tok::Op("{") => {
                let mut pairs = Vec::new();
                if !self.eat_op("}") {
                    loop {
                        let key = match self.peek().clone() {
                            Tok::Ident(s) if matches!(self.peek_at(1), Tok::Op(":")) => {
                                self.advance();
                                Expr::Lit(Value::Str(s))
                            }
                            _ => self.parse_or()?,
                        };
                        self.expect_op(":")?;
                        let value = self.parse_expr()?;
                        pairs.push((key, value));
                        if self.eat_op("}") {
                            break;
                        }
                        self.expect_op(",")?;
                        if self.eat_op("}") {
                            break;
                        }
                    }
                }
                Ok(Expr::Map(pairs))
            }
            _ => {
                self.pos = self.pos.saturating_sub(1);
                if tok.tok == Tok::End {
                    // advance() does not move past End; undo is a no-op.
                    self.pos = self.toks.len() - 1;
                }
                Err(SyntaxError::new(
                    match &tok.tok {
                        Tok::End => "expected an expression, found end of tag".to_string(),
                        Tok::Op(o) => format!("expected an expression, found '{}'", o),
                        _ => "expected an expression".to_string(),
                    },
                    tok.offset,
                ))
            }
        }
    }
}

/// Parse a standalone expression (used by `Engine::eval`).
pub fn parse_standalone(src: &str) -> PResult<Expr> {
    let mut p = ExprParser::from_source(src, 0)?;
    let e = p.parse_expr()?;
    p.expect_end()?;
    Ok(e)
}
