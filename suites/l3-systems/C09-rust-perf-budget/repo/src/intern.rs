//! String interning.
//!
//! Log records repeat the same handful of identifiers (user names, hosts,
//! normalized paths) over and over. Interning them once lets the rest of the
//! pipeline pass around 4-byte symbols and compare them cheaply.

use std::collections::HashMap;

/// An interned string. Symbols are dense: the first distinct string interned
/// gets `Sym(0)`, the next `Sym(1)`, and so on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Sym(pub u32);

impl Sym {
    pub fn index(self) -> usize {
        self.0 as usize
    }
}

/// Bucket key for a string.
///
/// Identifiers in logs are short, so the length plus the leading eight bytes
/// distinguish them well enough and we avoid hashing long paths byte by byte.
/// Full equality is always checked inside the bucket, so collisions only cost
/// a comparison.
fn bucket_key(s: &str) -> u64 {
    let b = s.as_bytes();
    let mut k: u64 = 0xcbf2_9ce4_8422_2325 ^ (b.len() as u64);
    for &c in b.iter().take(8) {
        k ^= c as u64;
        k = k.wrapping_mul(0x0100_0000_01b3);
    }
    k
}

#[derive(Debug, Default, Clone)]
pub struct Interner {
    strings: Vec<String>,
    buckets: HashMap<u64, Vec<Sym>>,
}

impl Interner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the symbol for `s`, interning it if it has not been seen.
    pub fn intern(&mut self, s: &str) -> Sym {
        if let Some(sym) = self.lookup(s) {
            return sym;
        }
        let sym = Sym(self.strings.len() as u32);
        self.strings.push(s.to_string());
        self.buckets.entry(bucket_key(s)).or_default().push(sym);
        sym
    }

    /// Returns the symbol for `s` without interning it.
    pub fn lookup(&self, s: &str) -> Option<Sym> {
        let bucket = self.buckets.get(&bucket_key(s))?;
        bucket
            .iter()
            .copied()
            .find(|sym| self.strings[sym.index()] == s)
    }

    /// Returns the string behind a symbol.
    ///
    /// Panics if the symbol did not come from this interner.
    pub fn resolve(&self, sym: Sym) -> &str {
        &self.strings[sym.index()]
    }

    pub fn len(&self) -> usize {
        self.strings.len()
    }

    pub fn is_empty(&self) -> bool {
        self.strings.is_empty()
    }

    /// All symbols, ordered by their string (byte-wise).
    pub fn sorted_symbols(&self) -> Vec<Sym> {
        let mut syms: Vec<Sym> = (0..self.strings.len() as u32).map(Sym).collect();
        syms.sort_by(|a, b| self.resolve(*a).cmp(self.resolve(*b)));
        syms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_and_stable() {
        let mut i = Interner::new();
        let a = i.intern("alice");
        let b = i.intern("bob");
        assert_eq!(a, Sym(0));
        assert_eq!(b, Sym(1));
        assert_eq!(i.intern("alice"), a);
        assert_eq!(i.resolve(b), "bob");
        assert_eq!(i.len(), 2);
        assert_eq!(i.lookup("carol"), None);
    }

    #[test]
    fn shared_prefixes_stay_distinct() {
        let mut i = Interner::new();
        let a = i.intern("customer-0001");
        let b = i.intern("customer-0002");
        assert_ne!(a, b);
        assert_eq!(i.lookup("customer-0002"), Some(b));
        assert_eq!(i.resolve(a), "customer-0001");
    }

    #[test]
    fn sorted_by_string() {
        let mut i = Interner::new();
        for s in ["m", "b", "zz", "a"] {
            i.intern(s);
        }
        let names: Vec<&str> = i
            .sorted_symbols()
            .into_iter()
            .map(|s| i.resolve(s))
            .collect();
        assert_eq!(names, ["a", "b", "m", "zz"]);
    }
}
