pub fn compute_checksum_v2(b: &[u8]) -> u32 {
    b.iter().fold(0x1337u32, |acc, x| acc.rotate_left(3) ^ (*x as u32))
}
