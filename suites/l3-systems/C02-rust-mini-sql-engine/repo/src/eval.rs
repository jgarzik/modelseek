use crate::parser::SelectStmt;
use crate::table::{Database, QueryResult, SqlError};

pub fn execute_select(_db: &Database, _stmt: &SelectStmt) -> Result<QueryResult, SqlError> {
    Err(SqlError::Runtime("unimplemented executor".into()))
}
