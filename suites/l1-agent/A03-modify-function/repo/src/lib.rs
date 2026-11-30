pub fn clamp_score(v: i32) -> i32 {
    v
}

pub fn double_score(v: i32) -> i32 {
    v * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_double() {
        assert_eq!(double_score(21), 42);
    }
}
