Refactor `src/lib.rs`:
1. Break up the bloated `process_ledger` function into clean helper functions so `process_ledger` itself is at most 50 lines long while preserving its exact signature and behavior (`DEPOSIT`, `WITHDRAW`, `TRANSFER` lines `OP,ACCT[,DST],AMOUNT`; comments `#` and blank lines ignored; negative/zero amounts or overdrafts return `Err`).
2. Add `pub fn top_account(balances: &BTreeMap<String, i64>) -> Option<(String, i64)>` returning the account with the highest balance (breaking ties alphabetically by earliest account name).
Verify with `cargo test`.
