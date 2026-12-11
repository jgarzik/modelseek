`loglens` (this repository) is our request-log aggregator: it merges log files, drops duplicate requests, applies `--where` filters, groups each user's events into sessions and prints a text report. It is correct, but it does not scale. On a real day of traffic it takes minutes, and the nightly job keeps timing out.

You can reproduce it with the built-in generator:

```
cargo build --release
./target/release/loglens gen --lines 400000 --users 100000 --files 3 --seed 2024 --out /tmp/ll
cd /tmp/ll && /path/to/loglens report part-0.log part-1.log part-2.log > report.txt
```

On our CI machine this report takes about 90 seconds. Small inputs are fast; time goes up much faster than the input size does.

### What we need

Make report generation fast enough for this workload:

- Measured in a release build (`cargo test --release`), calling `loglens::run_report` with the default `Config` on the three generated inputs above (text already in memory, files named `part-0.log`, `part-1.log`, `part-2.log`) must finish in **under 4 seconds**. Comparable data sets (different seeds and sizes, more users) must scale the same way.
- **The output must stay byte-identical.** For every input and every option (`--gap`, `--top`, `--where`, `--sessions`, `--no-users`) the report must be exactly what the current code prints. That includes ordering, counts, percentiles, session ids, `peak_concurrent`/`peak_at`, and which users are listed. Downstream scripts diff these reports.
- Keep the public library API source-compatible: all existing `pub` types, functions and methods keep their signatures and current behaviour (including `Interner`, `Sessionizer`, `sessionize`, `summarize_user`, `user_summaries`).
- Std only, no new dependencies. Do not change the report format, the generator, or the existing tests. All existing tests (`cargo test`) must keep passing.

Several things may be contributing to the slowdown. Profile and measure; do not guess. The time budget applies to the whole `run_report` call.
