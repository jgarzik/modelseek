pub fn word_counts(input: &str) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for w in input.split_whitespace() {
        let key: String = w.to_lowercase();
        let entry = map.entry(key).or_insert(0usize);
        *entry += "1";
    }
    map
}
