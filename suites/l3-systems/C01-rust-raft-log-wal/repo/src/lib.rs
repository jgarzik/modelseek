pub mod codec;
pub mod log;
pub mod wal;

pub use log::{Entry, LogError, RaftLog};

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let d = std::env::temp_dir().join(format!("raft_wal_{tag}_{nanos}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn basic_append_and_reopen() {
        let dir = temp_dir("basic");
        {
            let mut log = RaftLog::open(&dir, 4096).unwrap();
            assert_eq!(log.last_index(), 0);
            assert_eq!(log.last_term(), 0);
            assert_eq!(log.append(1, b"hello".to_vec()).unwrap(), 1);
            assert_eq!(log.append(1, b"world".to_vec()).unwrap(), 2);
            assert_eq!(log.get(1).unwrap().data, b"hello");
        }
        {
            let log = RaftLog::open(&dir, 4096).unwrap();
            assert_eq!(log.last_index(), 2);
            assert_eq!(log.term_at(2), Some(1));
            assert_eq!(log.get(2).unwrap().data, b"world");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
