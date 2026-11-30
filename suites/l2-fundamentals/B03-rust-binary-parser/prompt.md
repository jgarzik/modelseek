Implement a safe binary container parser in `src/lib.rs`:
Format:
- Header (8 bytes): magic `b"MSBF"` (4 bytes), version `u16` big-endian (must be `1`), record_count `u16` big-endian.
- Followed by `record_count` records, each:
  - `kind: u8`
  - `len: u32` big-endian
  - `payload: [u8; len]`
  - `checksum: u8` = XOR of `kind` and all bytes of `payload`
- No trailing unparsed bytes are allowed after the last record.

Implement `pub fn parse_container(input: &[u8]) -> Result<Vec<Record>, ParseError>` where `Record { pub kind: u8, pub payload: Vec<u8> }` and `ParseError` variants (`InvalidMagic`, `UnsupportedVersion(u16)`, `Truncated`, `BadChecksum`, `TrailingBytes`). Must never panic on any malformed input (including huge `len` like `u32::MAX`).
