//! Lexer: turns source text into a flat vector of tokens.

use crate::span::{Diagnostic, Span};

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),
    // keywords
    Let,
    Var,
    Fn,
    Return,
    If,
    Else,
    While,
    Break,
    Continue,
    True,
    False,
    // punctuation
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Colon,
    Arrow,
    // operators
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Assign,
    EqEq,
    Bang,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    AndAnd,
    OrOr,
    Eof,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub span: Span,
}

/// Human-readable description of a token, used in parse errors.
pub fn describe(tok: &Tok) -> String {
    match tok {
        Tok::Int(n) => format!("integer {}", n),
        Tok::Float(f) => format!("float {:?}", f),
        Tok::Str(s) => format!("string {:?}", s),
        Tok::Ident(name) => format!("identifier '{}'", name),
        Tok::Eof => "end of input".to_string(),
        other => format!("'{}'", symbol(other)),
    }
}

/// Source spelling of keywords and punctuation.
pub fn symbol(tok: &Tok) -> &'static str {
    match tok {
        Tok::Let => "let",
        Tok::Var => "var",
        Tok::Fn => "fn",
        Tok::Return => "return",
        Tok::If => "if",
        Tok::Else => "else",
        Tok::While => "while",
        Tok::Break => "break",
        Tok::Continue => "continue",
        Tok::True => "true",
        Tok::False => "false",
        Tok::LParen => "(",
        Tok::RParen => ")",
        Tok::LBrace => "{",
        Tok::RBrace => "}",
        Tok::LBracket => "[",
        Tok::RBracket => "]",
        Tok::Comma => ",",
        Tok::Semi => ";",
        Tok::Colon => ":",
        Tok::Arrow => "->",
        Tok::Plus => "+",
        Tok::Minus => "-",
        Tok::Star => "*",
        Tok::Slash => "/",
        Tok::Percent => "%",
        Tok::Assign => "=",
        Tok::EqEq => "==",
        Tok::Bang => "!",
        Tok::BangEq => "!=",
        Tok::Lt => "<",
        Tok::Le => "<=",
        Tok::Gt => ">",
        Tok::Ge => ">=",
        Tok::AndAnd => "&&",
        Tok::OrOr => "||",
        Tok::Int(_) | Tok::Float(_) | Tok::Str(_) | Tok::Ident(_) | Tok::Eof => "?",
    }
}

fn keyword(word: &str) -> Option<Tok> {
    Some(match word {
        "let" => Tok::Let,
        "var" => Tok::Var,
        "fn" => Tok::Fn,
        "return" => Tok::Return,
        "if" => Tok::If,
        "else" => Tok::Else,
        "while" => Tok::While,
        "break" => Tok::Break,
        "continue" => Tok::Continue,
        "true" => Tok::True,
        "false" => Tok::False,
        _ => return None,
    })
}

struct Lexer<'a> {
    src: &'a str,
    chars: Vec<(usize, char)>,
    pos: usize,
    tokens: Vec<Token>,
}

impl<'a> Lexer<'a> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).map(|&(_, c)| c)
    }

    fn peek_at(&self, n: usize) -> Option<char> {
        self.chars.get(self.pos + n).map(|&(_, c)| c)
    }

    fn offset(&self) -> usize {
        self.chars
            .get(self.pos)
            .map(|&(i, _)| i)
            .unwrap_or(self.src.len())
    }

    fn push(&mut self, tok: Tok, start: usize) {
        let end = self.offset();
        self.tokens.push(Token {
            tok,
            span: Span::new(start, end),
        });
    }

    fn run(mut self) -> Result<Vec<Token>, Diagnostic> {
        while let Some(c) = self.peek() {
            let start = self.offset();
            if c.is_whitespace() {
                self.pos += 1;
                continue;
            }
            if c == '/' && self.peek_at(1) == Some('/') {
                while let Some(c) = self.peek() {
                    if c == '\n' {
                        break;
                    }
                    self.pos += 1;
                }
                continue;
            }
            if c.is_ascii_digit() {
                self.number(start)?;
                continue;
            }
            if c.is_alphabetic() || c == '_' {
                while let Some(c) = self.peek() {
                    if c.is_alphanumeric() || c == '_' {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                let word = &self.src[start..self.offset()];
                let tok = keyword(word).unwrap_or_else(|| Tok::Ident(word.to_string()));
                self.push(tok, start);
                continue;
            }
            if c == '"' {
                self.string(start)?;
                continue;
            }
            let two = (c, self.peek_at(1));
            let (tok, len) = match two {
                ('-', Some('>')) => (Tok::Arrow, 2),
                ('=', Some('=')) => (Tok::EqEq, 2),
                ('!', Some('=')) => (Tok::BangEq, 2),
                ('<', Some('=')) => (Tok::Le, 2),
                ('>', Some('=')) => (Tok::Ge, 2),
                ('&', Some('&')) => (Tok::AndAnd, 2),
                ('|', Some('|')) => (Tok::OrOr, 2),
                ('(', _) => (Tok::LParen, 1),
                (')', _) => (Tok::RParen, 1),
                ('{', _) => (Tok::LBrace, 1),
                ('}', _) => (Tok::RBrace, 1),
                ('[', _) => (Tok::LBracket, 1),
                (']', _) => (Tok::RBracket, 1),
                (',', _) => (Tok::Comma, 1),
                (';', _) => (Tok::Semi, 1),
                (':', _) => (Tok::Colon, 1),
                ('+', _) => (Tok::Plus, 1),
                ('-', _) => (Tok::Minus, 1),
                ('*', _) => (Tok::Star, 1),
                ('/', _) => (Tok::Slash, 1),
                ('%', _) => (Tok::Percent, 1),
                ('=', _) => (Tok::Assign, 1),
                ('!', _) => (Tok::Bang, 1),
                ('<', _) => (Tok::Lt, 1),
                ('>', _) => (Tok::Gt, 1),
                _ => {
                    let end = start + c.len_utf8();
                    return Err(Diagnostic::lex(
                        format!("unexpected character '{}'", c),
                        Span::new(start, end),
                    ));
                }
            };
            self.pos += len;
            self.push(tok, start);
        }
        let end = self.src.len();
        self.tokens.push(Token {
            tok: Tok::Eof,
            span: Span::new(end, end),
        });
        Ok(self.tokens)
    }

    fn digits(&mut self) {
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn number(&mut self, start: usize) -> Result<(), Diagnostic> {
        self.digits();
        let is_float = self.peek() == Some('.')
            && self.peek_at(1).map(|c| c.is_ascii_digit()).unwrap_or(false);
        if is_float {
            self.pos += 1;
            self.digits();
            let text = &self.src[start..self.offset()];
            let value: f64 = text.parse().expect("valid float literal");
            self.push(Tok::Float(value), start);
        } else {
            let text = &self.src[start..self.offset()];
            match text.parse::<i64>() {
                Ok(n) => self.push(Tok::Int(n), start),
                Err(_) => {
                    return Err(Diagnostic::lex(
                        "integer literal too large",
                        Span::new(start, self.offset()),
                    ))
                }
            }
        }
        Ok(())
    }

    fn string(&mut self, start: usize) -> Result<(), Diagnostic> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let Some(c) = self.peek() else {
                return Err(Diagnostic::lex(
                    "unterminated string",
                    Span::new(start, self.offset()),
                ));
            };
            let here = self.offset();
            self.pos += 1;
            match c {
                '"' => break,
                '\\' => {
                    let esc = self.peek();
                    self.pos += 1;
                    match esc {
                        Some('n') => out.push('\n'),
                        Some('t') => out.push('\t'),
                        Some('"') => out.push('"'),
                        Some('\\') => out.push('\\'),
                        Some(other) => {
                            return Err(Diagnostic::lex(
                                format!("invalid escape '\\{}'", other),
                                Span::new(here, self.offset()),
                            ))
                        }
                        None => {
                            return Err(Diagnostic::lex(
                                "unterminated string",
                                Span::new(start, self.offset()),
                            ))
                        }
                    }
                }
                other => out.push(other),
            }
        }
        self.push(Tok::Str(out), start);
        Ok(())
    }
}

/// Tokenize `src`. The returned vector always ends with `Tok::Eof`.
pub fn lex(src: &str) -> Result<Vec<Token>, Diagnostic> {
    Lexer {
        src,
        chars: src.char_indices().collect(),
        pos: 0,
        tokens: Vec::new(),
    }
    .run()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(src: &str) -> Vec<Tok> {
        lex(src).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn numbers_and_idents() {
        assert_eq!(
            toks("x1 = 42 + 2.5;"),
            vec![
                Tok::Ident("x1".into()),
                Tok::Assign,
                Tok::Int(42),
                Tok::Plus,
                Tok::Float(2.5),
                Tok::Semi,
                Tok::Eof
            ]
        );
    }

    #[test]
    fn spans_are_byte_ranges() {
        let t = lex("let abc").unwrap();
        assert_eq!(t[1].span, Span::new(4, 7));
    }
}
