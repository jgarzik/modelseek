Implement the `kvgrep` CLI binary in `src/main.rs` matching this specification:
- Reads `KEY=VALUE` lines from stdin (or from a file path if passed as the single positional argument).
- Flags:
  - `--key <K>` (exact match on key)
  - `--prefix <P>` (matches keys starting with `P`)
  - `--ignore-case` / `-i` (case-insensitive key matching)
  - `--count` / `-c` (print only the integer count of matching lines)
- Exactly one of `--key` or `--prefix` must be provided; unknown flags or missing/conflicting required flags print an error to stderr and exit with code `2`.
- Output matching lines unchanged (or the count if `--count`).
- Exit code `0` if >= 1 line matched, `1` if 0 lines matched (even with `--count`, which prints `0` and exits `1`), `2` on usage/IO error.
