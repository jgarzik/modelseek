//! Variable scopes during rendering.

use crate::value::Value;
use std::collections::HashMap;

/// A stack of variable frames.  Lookups search from the innermost frame
/// outwards; assignments always go to the innermost frame, so a `set`
/// inside a loop body does not leak out of the loop.
#[derive(Debug, Clone, Default)]
pub struct Scopes {
    frames: Vec<HashMap<String, Value>>,
}

impl Scopes {
    pub fn new() -> Self {
        Scopes { frames: vec![HashMap::new()] }
    }

    /// Build a scope stack whose root frame holds `globals` overlaid with
    /// the entries of `ctx` (which must be a map, or null).
    pub fn with_root(globals: &std::collections::BTreeMap<String, Value>, ctx: &Value) -> Self {
        let mut root: HashMap<String, Value> = globals.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        if let Value::Map(m) = ctx {
            for (k, v) in m {
                root.insert(k.clone(), v.clone());
            }
        }
        Scopes { frames: vec![root] }
    }

    pub fn push(&mut self) {
        self.frames.push(HashMap::new());
    }

    pub fn pop(&mut self) {
        if self.frames.len() > 1 {
            self.frames.pop();
        }
    }

    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.frames.iter().rev().find_map(|f| f.get(name))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    pub fn set(&mut self, name: impl Into<String>, value: Value) {
        if let Some(top) = self.frames.last_mut() {
            top.insert(name.into(), value);
        }
    }

    /// A fresh stack containing only a copy of the root frame.  Used for
    /// macro bodies and `include … without context`.
    pub fn root_only(&self) -> Scopes {
        Scopes { frames: vec![self.frames.first().cloned().unwrap_or_default()] }
    }

    /// Flatten all visible variables into a single map (inner frames win).
    pub fn flatten(&self) -> HashMap<String, Value> {
        let mut out = HashMap::new();
        for f in &self.frames {
            for (k, v) in f {
                out.insert(k.clone(), v.clone());
            }
        }
        out
    }
}
