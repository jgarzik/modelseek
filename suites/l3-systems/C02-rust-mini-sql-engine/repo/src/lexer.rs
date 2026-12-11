use crate::table::SqlError;

#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    Ident(String),
    Int(i64),
    Float(f64),
    Str(String),
    Star,
    Comma,
    Dot,
    LParen,
    RParen,
    Plus,
    Minus,
    Slash,
    Eq,
    Neq,
    Lt,
    Lte,
    Gt,
    Gte,
    Semicolon,
}

pub fn tokenize(_sql: &str) -> Result<Vec<Token>, SqlError> {
    Err(SqlError::Syntax("unimplemented lexer".into()))
}
