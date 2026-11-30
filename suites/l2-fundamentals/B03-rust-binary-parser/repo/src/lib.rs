#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Record {
    pub kind: u8,
    pub payload: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseError {
    InvalidMagic,
    UnsupportedVersion(u16),
    Truncated,
    BadChecksum,
    TrailingBytes,
}

pub fn parse_container(_input: &[u8]) -> Result<Vec<Record>, ParseError> {
    Err(ParseError::Truncated)
}
