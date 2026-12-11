use crate::wal::SegmentedWal;
use std::io;
use std::path::Path;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    pub index: u64,
    pub term: u64,
    pub data: Vec<u8>,
}

#[derive(Debug)]
pub enum LogError {
    Io(io::Error),
    Gap,
    Compacted,
    TermMismatch,
    InvalidIndex,
}

impl From<io::Error> for LogError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

pub struct RaftLog {
    _wal: SegmentedWal,
    entries: Vec<Entry>,
    snap_index: u64,
    snap_term: u64,
}

impl RaftLog {
    pub fn open(dir: impl AsRef<Path>, max_segment_bytes: u64) -> Result<Self, LogError> {
        let (wal, _recs) = SegmentedWal::open(dir, max_segment_bytes)?;
        Ok(Self { _wal: wal, entries: Vec::new(), snap_index: 0, snap_term: 0 })
    }

    pub fn append(&mut self, term: u64, data: Vec<u8>) -> Result<u64, LogError> {
        let index = self.last_index() + 1;
        self.entries.push(Entry { index, term, data });
        Ok(index)
    }

    pub fn append_batch(&mut self, _entries: &[Entry]) -> Result<(), LogError> {
        Err(LogError::InvalidIndex)
    }

    pub fn get(&self, index: u64) -> Option<&Entry> {
        self.entries.iter().find(|e| e.index == index)
    }

    pub fn term_at(&self, index: u64) -> Option<u64> {
        if index == self.snap_index {
            return Some(self.snap_term);
        }
        self.get(index).map(|e| e.term)
    }

    pub fn slice(&self, _start_index: u64, _max_bytes: usize) -> Vec<Entry> {
        Vec::new()
    }

    pub fn truncate_after(&mut self, _index: u64) -> Result<(), LogError> {
        Err(LogError::InvalidIndex)
    }

    pub fn compact_through(&mut self, _index: u64, _term: u64) -> Result<(), LogError> {
        Err(LogError::InvalidIndex)
    }

    pub fn snapshot_index(&self) -> u64 { self.snap_index }
    pub fn snapshot_term(&self) -> u64 { self.snap_term }
    pub fn first_index(&self) -> u64 { self.snap_index + 1 }
    pub fn last_index(&self) -> u64 { self.entries.last().map(|e| e.index).unwrap_or(self.snap_index) }
    pub fn last_term(&self) -> u64 { self.entries.last().map(|e| e.term).unwrap_or(self.snap_term) }
    pub fn segment_count(&self) -> usize { self._wal.segment_count() }
}
