pub mod eval;
pub mod lexer;
pub mod parser;
pub mod table;

pub use table::{Database, QueryResult, SqlError, Table, Value};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simple_select() {
        let mut db = Database::new();
        db.add_table(Table::new(
            "users",
            vec!["id", "name"],
            vec![
                vec![Value::Int(1), Value::Str("Alice".into())],
                vec![Value::Int(2), Value::Str("Bob".into())],
            ],
        ));
        let res = db.execute("SELECT name FROM users WHERE id = 2").unwrap();
        assert_eq!(res.columns, vec!["name"]);
        assert_eq!(res.rows, vec![vec![Value::Str("Bob".into())]]);
    }
}
