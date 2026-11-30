pub fn count_pairs_with_sum(nums: &[i64], target: i64) -> u64 {
    let mut count = 0u64;
    for i in 0..nums.len() {
        for j in (i + 1)..nums.len() {
            if nums[i].checked_add(nums[j]) == Some(target) {
                count += 1;
            }
        }
    }
    count
}
