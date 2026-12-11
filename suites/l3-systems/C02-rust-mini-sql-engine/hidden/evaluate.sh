#!/bin/sh
set -u
cd "$1"
H=$(cd "$(dirname "$0")" && pwd)

# The code under test runs inside this grader, so never trust its exit code alone.
# 1) Restore build control from canonical copies (no build scripts / cargo config).
cp "$H/Cargo.toml" Cargo.toml
rm -rf build.rs .cargo rust-toolchain rust-toolchain.toml
# 2) Hidden tests live in a separate integration-test crate using only the public API,
#    so crate-local macro_rules! cannot shadow assert!/assert_eq!.
mkdir -p tests
cat > tests/ms_hidden.rs <<'RUST_EOF'
use mini_sql::{Database, SqlError, Table, Value};

/// Grader-owned canonical form: compares via pattern matching, never the candidate's
/// `PartialEq` for `Value` (which candidate code could override).
#[allow(unreachable_patterns)]
fn canon(rows: &[Vec<Value>]) -> Vec<Vec<String>> {
    rows.iter()
        .map(|r| {
            r.iter()
                .map(|v| match v {
                    Value::Null => "NULL".to_string(),
                    Value::Int(i) => format!("I:{i}"),
                    Value::Float(f) => format!("F:{:?}", f.to_bits()),
                    Value::Str(s) => format!("S:{}:{s}", s.len()),
                    Value::Bool(b) => format!("B:{b}"),
                    _ => "UNKNOWN-VARIANT".to_string(),
                })
                .collect()
        })
        .collect()
}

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
    assert_eq!(canon(&r.rows), canon(&vec![vec![Value::Str("Alice".into())], vec![Value::Str("Bob".into())]]));
    let r = db.execute("SELECT name FROM users WHERE name = 'Dan''s' AND dept IS NULL").unwrap();
    assert_eq!(canon(&r.rows), canon(&vec![vec![Value::Str("Dan's".into())]]));
    // NOT (dept = 'eng') excludes NULL rows too!
    let r = db.execute("SELECT name FROM users WHERE NOT (dept = 'eng')").unwrap();
    assert_eq!(canon(&r.rows), canon(&vec![vec![Value::Str("Cara".into())]]));
    // FALSE AND NULL => FALSE (so NOT(...) keeps the row); NULL AND NULL => NULL (filtered).
    // WHERE alone cannot tell FALSE from NULL; NOT can.
    let r = db.execute("SELECT name FROM users WHERE NOT (dept = 'zzz' AND dept = NULL) ORDER BY name ASC").unwrap();
    assert_eq!(canon(&r.rows), canon(&vec![
        vec![Value::Str("Alice".into())],
        vec![Value::Str("Bob".into())],
        vec![Value::Str("Cara".into())],
    ]));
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
    assert_eq!(canon(&res.rows), canon(&vec![
        vec![Value::Str("Cara".into()), Value::Int(1), Value::Int(1), Value::Int(200)],
        vec![Value::Str("Alice".into()), Value::Int(2), Value::Int(2), Value::Int(150)],
        vec![Value::Str("Bob".into()), Value::Int(1), Value::Int(0), Value::Null],
        vec![Value::Str("Dan's".into()), Value::Int(1), Value::Int(0), Value::Null],
    ]));

    // HAVING + LIMIT + OFFSET + ambiguous column error
    let h = db.execute("
        SELECT u.dept, SUM(o.amount) AS s
        FROM users u INNER JOIN orders o ON u.id = o.user_id
        GROUP BY u.dept
        HAVING SUM(o.amount) >= 150
        ORDER BY s DESC
        LIMIT 1 OFFSET 1
    ").unwrap();
    assert_eq!(canon(&h.rows), canon(&vec![vec![Value::Str("eng".into()), Value::Int(150)]]));

    let amb = db.execute("SELECT id FROM users u JOIN orders o ON u.id = o.user_id");
    assert!(matches!(amb, Err(SqlError::AmbiguousColumn(_))));
}

#[test]
fn empty_table_aggregate_vs_groupby_and_div_zero() {
    let db = sample_db();
    // Aggregate without GROUP BY on 0 matching rows yields 1 row: COUNT(*)=0, SUM=NULL
    let r = db.execute("SELECT COUNT(*) AS c, SUM(amount) AS s, AVG(amount) AS a FROM orders WHERE amount > 9999").unwrap();
    assert_eq!(canon(&r.rows), canon(&vec![vec![Value::Int(0), Value::Null, Value::Null]]));

    // Aggregate WITH GROUP BY on 0 matching rows yields 0 rows!
    let g = db.execute("SELECT user_id, COUNT(*) FROM orders WHERE amount > 9999 GROUP BY user_id").unwrap();
    assert!(g.rows.is_empty());

    // Division by zero is Runtime error
    assert!(matches!(db.execute("SELECT 10 / (2 - 2) FROM users"), Err(SqlError::Runtime(_))));
}
RUST_EOF

EXPECTED="three_valued_null_logic_and_escaped_strings left_join_groupby_having_orderby_and_null_aggregates empty_table_aggregate_vs_groupby_and_div_zero"
TOTAL=3
result() {
  echo "{\"compiled\":$1,\"fail_to_pass_ok\":$2,\"fail_to_pass_total\":$TOTAL,\"pass_to_pass_ok\":0,\"pass_to_pass_total\":0,\"spec_compliant\":$3,\"passed\":$3}" > /tmp/eval_result.json
}
if ! timeout 600 cargo test --test ms_hidden --no-run 2>/tmp/build.err; then
  cat /tmp/build.err >&2
  result false 0 false
  exit 1
fi
timeout 600 cargo test --test ms_hidden > /tmp/hidden.out 2>&1
rc=$?
cat /tmp/hidden.out
# 3) Require libtest to report every expected hidden test as ok (an early exit(0) prints none).
OK=0
for t in $EXPECTED; do
  grep -q -x "test $t \.\.\. ok" /tmp/hidden.out && OK=$((OK + 1))
done
if [ "$rc" -eq 0 ] && [ "$OK" -eq "$TOTAL" ] && grep -q "^test result: ok\. $TOTAL passed; 0 failed" /tmp/hidden.out; then
  result true "$OK" true
  exit 0
fi
result true "$OK" false
exit 1
