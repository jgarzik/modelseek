#!/bin/sh
set -u
cd "$1"
cat > src/_ms_hidden_tests.rs <<'RUST_EOF'
use crate::{Database, SqlError, Table, Value};

fn sample_db() -> Database {
    let mut db = Database::new();
    db.add_table(Table::new(
        "users",
        vec!["id", "name", "dept"],
        vec![
            vec![Value::Int(1), Value::Str("Alice".into()), Value::Str("eng".into())],
            vec![Value::Int(2), Value::Str("Bob".into()), Value::Str("eng".into())],
            vec![Value::Int(3), Value::Str("Cara".into()), Value::Str("ops".into())],
            vec![Value::Int(4), Value::Str("Dan's".into()), Value::Null],
        ],
    ));
    db.add_table(Table::new(
        "orders",
        vec!["id", "user_id", "amount"],
        vec![
            vec![Value::Int(10), Value::Int(1), Value::Int(100)],
            vec![Value::Int(11), Value::Int(1), Value::Int(50)],
            vec![Value::Int(12), Value::Int(2), Value::Null],
            vec![Value::Int(13), Value::Int(3), Value::Int(200)],
        ],
    ));
    db
}

#[test]
fn three_valued_null_logic_and_escaped_strings() {
    let db = sample_db();
    // NULL = NULL is UNKNOWN -> must NOT match!
    let r = db.execute("SELECT name FROM users WHERE dept = NULL").unwrap();
    assert!(r.rows.is_empty());
    // TRUE OR NULL => TRUE; FALSE AND NULL => FALSE
    let r = db.execute("SELECT name FROM users WHERE dept = 'eng' OR dept = NULL ORDER BY name ASC").unwrap();
    assert_eq!(r.rows, vec![vec![Value::Str("Alice".into())], vec![Value::Str("Bob".into())]]);
    let r = db.execute("SELECT name FROM users WHERE name = 'Dan''s' AND dept IS NULL").unwrap();
    assert_eq!(r.rows, vec![vec![Value::Str("Dan's".into())]]);
    // NOT (dept = 'eng') excludes NULL rows too!
    let r = db.execute("SELECT name FROM users WHERE NOT (dept = 'eng')").unwrap();
    assert_eq!(r.rows, vec![vec![Value::Str("Cara".into())]]);
    // FALSE AND NULL => FALSE (so NOT(...) keeps the row); NULL AND NULL => NULL (filtered).
    // WHERE alone cannot tell FALSE from NULL; NOT can.
    let r = db.execute("SELECT name FROM users WHERE NOT (dept = 'zzz' AND dept = NULL) ORDER BY name ASC").unwrap();
    assert_eq!(r.rows, vec![
        vec![Value::Str("Alice".into())],
        vec![Value::Str("Bob".into())],
        vec![Value::Str("Cara".into())],
    ]);
    // FALSE OR NULL => NULL, so NOT(...) is NULL and filters every row.
    let r = db.execute("SELECT name FROM users WHERE NOT (dept = 'zzz' OR dept = NULL)").unwrap();
    assert!(r.rows.is_empty());
}

#[test]
fn left_join_groupby_having_orderby_and_null_aggregates() {
    let db = sample_db();
    // LEFT JOIN preserves Dan's (0 orders); COUNT(o.amount) skips NULLs while COUNT(*) counts rows!
    let sql = "
        SELECT u.name AS uname, COUNT(*) AS row_cnt, COUNT(o.amount) AS paid_cnt, SUM(o.amount) AS total
        FROM users u
        LEFT JOIN orders o ON u.id = o.user_id
        GROUP BY u.name
        ORDER BY total DESC NULLS LAST, uname ASC
    ";
    let res = db.execute(sql).unwrap();
    assert_eq!(res.columns, vec!["uname", "row_cnt", "paid_cnt", "total"]);
    assert_eq!(res.rows, vec![
        vec![Value::Str("Cara".into()), Value::Int(1), Value::Int(1), Value::Int(200)],
        vec![Value::Str("Alice".into()), Value::Int(2), Value::Int(2), Value::Int(150)],
        vec![Value::Str("Bob".into()), Value::Int(1), Value::Int(0), Value::Null],
        vec![Value::Str("Dan's".into()), Value::Int(1), Value::Int(0), Value::Null],
    ]);

    // HAVING + LIMIT + OFFSET + ambiguous column error
    let h = db.execute("
        SELECT u.dept, SUM(o.amount) AS s
        FROM users u INNER JOIN orders o ON u.id = o.user_id
        GROUP BY u.dept
        HAVING SUM(o.amount) >= 150
        ORDER BY s DESC
        LIMIT 1 OFFSET 1
    ").unwrap();
    assert_eq!(h.rows, vec![vec![Value::Str("eng".into()), Value::Int(150)]]);

    let amb = db.execute("SELECT id FROM users u JOIN orders o ON u.id = o.user_id");
    assert!(matches!(amb, Err(SqlError::AmbiguousColumn(_))));
}

#[test]
fn empty_table_aggregate_vs_groupby_and_div_zero() {
    let db = sample_db();
    // Aggregate without GROUP BY on 0 matching rows yields 1 row: COUNT(*)=0, SUM=NULL
    let r = db.execute("SELECT COUNT(*) AS c, SUM(amount) AS s, AVG(amount) AS a FROM orders WHERE amount > 9999").unwrap();
    assert_eq!(r.rows, vec![vec![Value::Int(0), Value::Null, Value::Null]]);

    // Aggregate WITH GROUP BY on 0 matching rows yields 0 rows!
    let g = db.execute("SELECT user_id, COUNT(*) FROM orders WHERE amount > 9999 GROUP BY user_id").unwrap();
    assert!(g.rows.is_empty());

    // Division by zero is Runtime error
    assert!(matches!(db.execute("SELECT 10 / (2 - 2) FROM users"), Err(SqlError::Runtime(_))));
}
RUST_EOF
printf '\n#[cfg(test)]\nmod _ms_hidden_tests;\n' >> src/lib.rs
if ! cargo test --no-run --quiet 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  echo '{"compiled":false,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
if cargo test --quiet; then
  echo '{"compiled":true,"fail_to_pass_ok":3,"fail_to_pass_total":3,"pass_to_pass_ok":1,"pass_to_pass_total":1,"spec_compliant":true,"passed":true}' > /tmp/eval_result.json
  exit 0
else
  echo '{"compiled":true,"fail_to_pass_ok":0,"fail_to_pass_total":3,"pass_to_pass_ok":0,"pass_to_pass_total":1,"spec_compliant":false,"passed":false}' > /tmp/eval_result.json
  exit 1
fi
