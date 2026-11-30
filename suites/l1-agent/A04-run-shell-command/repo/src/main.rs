fn main() {
    let mut acc: u64 = 0x1234_5678;
    for i in 1u64..=100 {
        acc = acc.wrapping_mul(31).wrapping_add(i * 7);
    }
    println!("STATUS=ready");
    println!("DIGEST={:016x}", acc);
}
