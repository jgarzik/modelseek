#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WalRecord {
    Append { index: u64, term: u64, data: Vec<u8> },
    TruncateAfter { index: u64 },
    Compact { index: u64, term: u64 },
}

pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let _ = bytes;
    0 // TODO: implement IEEE 802.3 CRC32
}

pub fn encode_record(_rec: &WalRecord) -> Vec<u8> {
    Vec::new()
}

pub fn decode_record(_buf: &[u8]) -> Option<(WalRecord, usize)> {
    None
}
