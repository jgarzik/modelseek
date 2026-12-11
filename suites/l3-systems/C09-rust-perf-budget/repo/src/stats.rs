//! Small statistics helpers.

/// Nearest-rank percentile of an ascending-sorted slice.
///
/// For `n` values and `p` in `(0, 100]` this returns the value at 1-based
/// rank `ceil(p / 100 * n)`. An empty slice yields 0.
pub fn percentile_sorted(sorted: &[u64], p: u32) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let n = sorted.len() as u64;
    let rank = (p as u64 * n).div_ceil(100).clamp(1, n);
    sorted[(rank - 1) as usize]
}

/// Five-number style digest of a distribution.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Digest {
    pub count: usize,
    pub p50: u64,
    pub p90: u64,
    pub p99: u64,
    pub max: u64,
}

impl Digest {
    /// Builds a digest; `values` is sorted in place.
    pub fn of(values: &mut [u64]) -> Digest {
        values.sort_unstable();
        Digest {
            count: values.len(),
            p50: percentile_sorted(values, 50),
            p90: percentile_sorted(values, 90),
            p99: percentile_sorted(values, 99),
            max: values.last().copied().unwrap_or(0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_rank() {
        let v: Vec<u64> = (1..=10).collect();
        assert_eq!(percentile_sorted(&v, 50), 5);
        assert_eq!(percentile_sorted(&v, 90), 9);
        assert_eq!(percentile_sorted(&v, 91), 10);
        assert_eq!(percentile_sorted(&v, 100), 10);
        assert_eq!(percentile_sorted(&[7], 1), 7);
        assert_eq!(percentile_sorted(&[], 50), 0);
    }

    #[test]
    fn digest() {
        let mut v = vec![5, 1, 9, 3];
        let d = Digest::of(&mut v);
        assert_eq!(
            d,
            Digest {
                count: 4,
                p50: 3,
                p90: 9,
                p99: 9,
                max: 9
            }
        );
    }
}
