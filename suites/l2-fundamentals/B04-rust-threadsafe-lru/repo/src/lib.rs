use std::hash::Hash;

pub struct LruCache<K, V> {
    cap: usize,
    _m: std::marker::PhantomData<(K, V)>,
}

impl<K: Eq + Hash + Clone, V: Clone> LruCache<K, V> {
    pub fn new(capacity: usize) -> Self { Self { cap: capacity, _m: std::marker::PhantomData } }
    pub fn capacity(&self) -> usize { self.cap }
    pub fn len(&self) -> usize { 0 }
    pub fn is_empty(&self) -> bool { true }
    pub fn get(&self, _key: &K) -> Option<V> { None }
    pub fn put(&self, _key: K, _value: V) -> Option<V> { None }
    pub fn remove(&self, _key: &K) -> Option<V> { None }
}
