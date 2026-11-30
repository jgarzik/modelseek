pub fn compute_checksum_v1(b: &[u8]) -> u32 { b.iter().map(|x| *x as u32).sum() }
