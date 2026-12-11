use crate::lexer::Token;
use crate::table::SqlError;

#[derive(Debug, Clone)]
pub struct SelectStmt;

pub fn parse_select(_tokens: &[Token]) -> Result<SelectStmt, SqlError> {
    Err(SqlError::Syntax("unimplemented parser".into()))
}
