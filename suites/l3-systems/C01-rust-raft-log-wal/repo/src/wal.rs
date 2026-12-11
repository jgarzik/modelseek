use crate::codec::WalRecord;
use std::io;
use std::path::{Path, PathBuf};

pub struct SegmentedWal {
    _dir: PathBuf,
    _max_segment_bytes: u64,
}

impl SegmentedWal {
    pub fn open(dir: impl AsRef<Path>, max_segment_bytes: u64) -> io::Result<(Self, Vec<(u64, WalRecord)>)> {
        std::fs::create_dir_all(dir.as_ref())?;
        Ok((
            Self {
                _dir: dir.as_ref().to_path_buf(),
                _max_segment_bytes: max_segment_bytes.max(64),
            },
            Vec::new(),
        ))
    }

    pub fn append(&mut self, _rec: &WalRecord) -> io::Result<u64> {
        Err(io::Error::new(io::ErrorKind::Other, "unimplemented"))
    }

    pub fn prune_before(&mut self, _min_keep_seg: u64) -> io::Result<usize> {
        Ok(0)
    }

    pub fn segment_count(&self) -> usize {
        0
    }
}
