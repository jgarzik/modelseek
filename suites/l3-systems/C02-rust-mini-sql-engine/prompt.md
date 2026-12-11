Complete the in-memory SQL query engine across `src/lexer.rs`, `src/parser.rs`, `src/eval.rs`, `src/table.rs`, and `src/lib.rs`.

### Specification
Keep the public API in `src/lib.rs` (`Database`, `Table`, `Value`, `QueryResult`, `SqlError`, `Database::execute(&self, sql: &str) -> Result<QueryResult, SqlError>`).
Support case-insensitive SQL keywords (identifiers are case-sensitive) for `SELECT` queries of the form:
```sql
SELECT <select_list>
FROM <table_name> [AS <alias> | <alias>]
[ ([INNER] | LEFT [OUTER]) JOIN <table_name> [AS <alias> | <alias>] ON <expr> ]*
[ WHERE <expr> ]
[ GROUP BY <expr_list> ]
[ HAVING <expr> ]
[ ORDER BY <expr> [ASC|DESC] [NULLS FIRST|NULLS LAST], ... ]
[ LIMIT <int> ]
[ OFFSET <int> ]
```

### Required Semantics
1. **Values & 3-Valued Logic (`NULL`)**:
   - `Value::{Null, Int(i64), Float(f64), Str(String), Bool(bool)}`.
   - Escaped single quotes inside string literals (`'it''s'` -> `it's`).
   - Comparisons (`=`, `!=` / `<>`, `<`, `<=`, `>`, `>=`): comparing with `NULL` yields `Value::Null` (unknown). `Int` and `Float` compare numerically.
   - `IS NULL` / `IS NOT NULL` always yield `Value::Bool`.
   - Kleene 3-valued logic for `AND`, `OR`, `NOT`:
     - `FALSE AND NULL => FALSE`, `TRUE AND NULL => NULL`
     - `TRUE OR NULL => TRUE`, `FALSE OR NULL => NULL`
     - `NOT NULL => NULL`
   - `WHERE` and `HAVING` and `JOIN ON` keep rows ONLY when the predicate evaluates to `Value::Bool(true)` (`NULL` and `false` are filtered out).
   - Arithmetic: `+`, `-`, `*`, `/` (with unary `-`, standard precedence `*`/`/` > `+`/`-` > comparisons > `IS [NOT] NULL` > `NOT` > `AND` > `OR`, parentheses). Any arithmetic with `NULL` yields `NULL`; division by zero returns `Err(SqlError::Runtime(_))`.
2. **Joins & Column Resolution**:
   - Support chained `INNER JOIN` (bare `JOIN` means `INNER JOIN`) and `LEFT [OUTER] JOIN`.
   - For `LEFT JOIN`, if a left row matches zero right rows, emit one row with `Value::Null` for all right-table columns.
   - Support `table.col`, `alias.col`, unqualified `col` (returning `Err(SqlError::AmbiguousColumn(_))` if unqualified `col` exists in >1 joined table), and `SELECT *` / `SELECT alias.*`.
   - Output column names: explicit `AS alias` if given, else column name (unqualified `col` for `t.col`), else expression text.
3. **Aggregation, `GROUP BY`, `HAVING`**:
   - Aggregates: `COUNT(*)`, `COUNT(expr)` (counts non-NULL), `SUM(expr)` (ignores NULL; returns NULL if no non-NULL inputs), `MIN(expr)`, `MAX(expr)`, `AVG(expr)` (returns `Float` or `NULL`). `COUNT` always returns `Int`; `SUM` returns `Int` when every non-NULL input is `Int`, otherwise `Float`; `MIN`/`MAX` return the original value.
   - If the query has aggregate functions in `SELECT` or `HAVING` without `GROUP BY`, aggregate the entire filtered result into **one** row (even if 0 rows matched `WHERE`, e.g. `COUNT(*)` = `0`, `SUM(x)` = `NULL`!).
   - With `GROUP BY`, equal `Value::Null` keys belong to the **same** group! If 0 rows matched `WHERE`, `GROUP BY` produces **0** rows.
   - `HAVING` filters groups using aggregates or grouped columns.
4. **`ORDER BY`, `LIMIT`, `OFFSET`**:
   - Sort keys can reference output aliases (e.g. `ORDER BY total DESC`), column names, or expressions (including aggregates when grouped).
   - Default null ordering: `NULLS LAST` for `ASC`, `NULLS FIRST` for `DESC`, unless explicitly overridden with `NULLS FIRST` / `NULLS LAST`.

Verify with `cargo test` (std-only Rust).
