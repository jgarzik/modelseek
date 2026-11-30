pub struct Bst<T: Ord> {
    _marker: std::marker::PhantomData<T>,
}

impl<T: Ord> Default for Bst<T> {
    fn default() -> Self { Self::new() }
}

impl<T: Ord> Bst<T> {
    pub fn new() -> Self { Self { _marker: std::marker::PhantomData } }
    pub fn len(&self) -> usize { 0 }
    pub fn is_empty(&self) -> bool { true }
    pub fn insert(&mut self, _value: T) -> bool { false }
    pub fn contains(&self, _value: &T) -> bool { false }
    pub fn remove(&mut self, _value: &T) -> bool { false }
    pub fn min(&self) -> Option<&T> { None }
    pub fn max(&self) -> Option<&T> { None }
    pub fn in_order(&self) -> Vec<&T> { Vec::new() }
}
