pub struct RingBuffer<T> {
    _marker: std::marker::PhantomData<T>,
}

impl<T> RingBuffer<T> {
    pub fn with_capacity(_capacity: usize) -> Result<Self, &'static str> { Err("unimplemented") }
    pub fn capacity(&self) -> usize { 0 }
    pub fn len(&self) -> usize { 0 }
    pub fn is_empty(&self) -> bool { true }
    pub fn is_full(&self) -> bool { false }
    pub fn push(&mut self, item: T) -> Result<(), T> { Err(item) }
    pub fn pop(&mut self) -> Option<T> { None }
    pub fn peek(&self) -> Option<&T> { None }
    pub fn clear(&mut self) {}
}
