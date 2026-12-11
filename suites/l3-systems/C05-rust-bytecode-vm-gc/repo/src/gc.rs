#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ObjId(pub usize);

pub struct Heap;

impl Heap {
    pub fn new() -> Self {
        Self
    }

    pub fn live_count(&self) -> usize {
        0
    }
}
