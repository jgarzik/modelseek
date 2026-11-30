#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub name: String,
    pub weight: u32,
}

impl Item {
    pub fn new(name: &str, weight: u32) -> Self {
        Self { name: name.to_string(), weight }
    }
}
