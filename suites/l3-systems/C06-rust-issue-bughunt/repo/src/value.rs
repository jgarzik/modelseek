//! Dynamic values flowing through templates.
//!
//! Templates are untyped: every variable, literal and filter result is a
//! [`Value`].  Strings come in two flavours: ordinary [`Value::Str`] text,
//! which is escaped on output when auto-escaping is active, and
//! [`Value::Safe`] text, which has already been escaped (or was explicitly
//! marked safe) and is emitted verbatim.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::fmt;

/// A template value.
#[derive(Clone, Debug, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    /// Text that must not be escaped again on output.
    Safe(String),
    List(Vec<Value>),
    Map(BTreeMap<String, Value>),
}

impl Value {
    /// Build a map value from `(key, value)` pairs.
    pub fn map<K, I>(pairs: I) -> Value
    where
        K: Into<String>,
        I: IntoIterator<Item = (K, Value)>,
    {
        Value::Map(pairs.into_iter().map(|(k, v)| (k.into(), v)).collect())
    }

    /// Build a list value.
    pub fn list<I: IntoIterator<Item = Value>>(items: I) -> Value {
        Value::List(items.into_iter().collect())
    }

    /// Build a string that is already safe for output.
    pub fn safe(s: impl Into<String>) -> Value {
        Value::Safe(s.into())
    }

    /// Short lowercase name of the value's type, used in error messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::Null => "none",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Str(_) | Value::Safe(_) => "string",
            Value::List(_) => "list",
            Value::Map(_) => "map",
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    pub fn is_safe(&self) -> bool {
        matches!(self, Value::Safe(_))
    }

    pub fn is_number(&self) -> bool {
        matches!(self, Value::Int(_) | Value::Float(_))
    }

    /// Truthiness as used by `if`, `and`, `or` and `not`.
    pub fn is_truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(i) => *i != 0,
            Value::Float(f) => *f != 0.0,
            Value::Str(s) | Value::Safe(s) => !s.is_empty(),
            Value::List(l) => !l.is_empty(),
            Value::Map(m) => !m.is_empty(),
        }
    }

    /// Borrow the text of a string value (safe or not).
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) | Value::Safe(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_int(&self) -> Option<i64> {
        match self {
            Value::Int(i) => Some(*i),
            Value::Bool(b) => Some(*b as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Int(i) => Some(*i as f64),
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[Value]> {
        match self {
            Value::List(l) => Some(l),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&BTreeMap<String, Value>> {
        match self {
            Value::Map(m) => Some(m),
            _ => None,
        }
    }

    /// Length of a string (in characters), list or map.
    pub fn len(&self) -> Option<usize> {
        match self {
            Value::Str(s) | Value::Safe(s) => Some(s.chars().count()),
            Value::List(l) => Some(l.len()),
            Value::Map(m) => Some(m.len()),
            _ => None,
        }
    }

    /// `true` for empty strings, lists and maps; `None` otherwise.
    pub fn is_empty(&self) -> Option<bool> {
        self.len().map(|n| n == 0)
    }

    /// Attribute access (`value.name`).  Maps expose their keys; lists
    /// accept numeric attributes as indices (`items.0`).
    pub fn get_attr(&self, name: &str) -> Option<Value> {
        match self {
            Value::Map(m) => m.get(name).cloned(),
            Value::List(_) => name.parse::<i64>().ok().and_then(|i| self.get_item(&Value::Int(i))),
            _ => None,
        }
    }

    /// Subscript access (`value[key]`).
    ///
    /// Lists and strings accept integer indices (negative indices count
    /// from the end); maps accept string keys.
    pub fn get_item(&self, key: &Value) -> Option<Value> {
        match (self, key) {
            (Value::List(l), Value::Int(i)) => {
                let idx = normalize_index(*i, l.len())?;
                l.get(idx).cloned()
            }
            (Value::Str(s), Value::Int(i)) | (Value::Safe(s), Value::Int(i)) => {
                let count = s.chars().count();
                let idx = normalize_index(*i, count)?;
                s.chars().nth(idx).map(|c| Value::Str(c.to_string()))
            }
            (Value::Map(m), k) => {
                let k = k.as_str().map(str::to_string).or_else(|| match k {
                    Value::Int(i) => Some(i.to_string()),
                    _ => None,
                })?;
                m.get(&k).cloned()
            }
            _ => None,
        }
    }

    /// Items produced when iterating with `for`.
    pub fn iter_items(&self) -> Option<Vec<Value>> {
        match self {
            Value::List(l) => Some(l.clone()),
            Value::Map(m) => Some(m.keys().map(|k| Value::Str(k.clone())).collect()),
            Value::Str(s) | Value::Safe(s) => Some(s.chars().map(|c| Value::Str(c.to_string())).collect()),
            Value::Null => Some(Vec::new()),
            _ => None,
        }
    }

    /// The text a value renders as.
    pub fn render_string(&self) -> String {
        match self {
            Value::Null => String::new(),
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => format_float(*f),
            Value::Str(s) | Value::Safe(s) => s.clone(),
            Value::List(_) | Value::Map(_) => self.repr(),
        }
    }

    /// A debug-ish representation where strings are quoted.
    pub fn repr(&self) -> String {
        match self {
            Value::Null => "none".to_string(),
            Value::Str(s) | Value::Safe(s) => {
                let mut out = String::with_capacity(s.len() + 2);
                out.push('"');
                for c in s.chars() {
                    match c {
                        '"' => out.push_str("\\\""),
                        '\\' => out.push_str("\\\\"),
                        '\n' => out.push_str("\\n"),
                        _ => out.push(c),
                    }
                }
                out.push('"');
                out
            }
            Value::List(l) => {
                let parts: Vec<String> = l.iter().map(Value::repr).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Map(m) => {
                let parts: Vec<String> = m.iter().map(|(k, v)| format!("{}: {}", k, v.repr())).collect();
                format!("{{{}}}", parts.join(", "))
            }
            other => other.render_string(),
        }
    }

    /// Ordering used by comparison operators and the `sort` filter.
    ///
    /// Numbers compare numerically across int/float, strings compare
    /// lexicographically, lists compare element-wise.  Values of unrelated
    /// types are unordered.
    pub fn compare(&self, other: &Value) -> Option<Ordering> {
        match (self, other) {
            (Value::Null, Value::Null) => Some(Ordering::Equal),
            (Value::Bool(a), Value::Bool(b)) => Some(a.cmp(b)),
            (Value::Int(a), Value::Int(b)) => Some(a.cmp(b)),
            (a, b) if a.is_number() && b.is_number() => a.as_f64()?.partial_cmp(&b.as_f64()?),
            (a, b) if a.as_str().is_some() && b.as_str().is_some() => Some(a.as_str()?.cmp(b.as_str()?)),
            (Value::List(a), Value::List(b)) => {
                for (x, y) in a.iter().zip(b.iter()) {
                    match x.compare(y)? {
                        Ordering::Equal => continue,
                        ord => return Some(ord),
                    }
                }
                Some(a.len().cmp(&b.len()))
            }
            _ => None,
        }
    }

    /// Equality used by `==`: numbers compare numerically and safe strings
    /// equal plain strings with the same text.
    pub fn loose_eq(&self, other: &Value) -> bool {
        match (self, other) {
            (a, b) if a.is_number() && b.is_number() => a.as_f64() == b.as_f64(),
            (a, b) if a.as_str().is_some() && b.as_str().is_some() => a.as_str() == b.as_str(),
            (Value::List(a), Value::List(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| x.loose_eq(y))
            }
            (Value::Map(a), Value::Map(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|((ka, va), (kb, vb))| ka == kb && va.loose_eq(vb))
            }
            (a, b) => a == b,
        }
    }
}

fn normalize_index(i: i64, len: usize) -> Option<usize> {
    if i < 0 {
        let back = i.unsigned_abs() as usize;
        if back > len {
            None
        } else {
            Some(len - back)
        }
    } else {
        Some(i as usize)
    }
}

/// Floats always render with a fractional part so they are visibly
/// distinct from integers (`3.0`, not `3`).
pub fn format_float(f: f64) -> String {
    if f.is_nan() {
        "nan".to_string()
    } else if f.is_infinite() {
        if f > 0.0 { "inf" } else { "-inf" }.to_string()
    } else if f.fract() == 0.0 && f.abs() < 1e15 {
        format!("{:.1}", f)
    } else {
        format!("{}", f)
    }
}

impl fmt::Display for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render_string())
    }
}

impl From<bool> for Value {
    fn from(b: bool) -> Self {
        Value::Bool(b)
    }
}

impl From<i64> for Value {
    fn from(i: i64) -> Self {
        Value::Int(i)
    }
}

impl From<i32> for Value {
    fn from(i: i32) -> Self {
        Value::Int(i as i64)
    }
}

impl From<usize> for Value {
    fn from(i: usize) -> Self {
        Value::Int(i as i64)
    }
}

impl From<f64> for Value {
    fn from(f: f64) -> Self {
        Value::Float(f)
    }
}

impl From<&str> for Value {
    fn from(s: &str) -> Self {
        Value::Str(s.to_string())
    }
}

impl From<String> for Value {
    fn from(s: String) -> Self {
        Value::Str(s)
    }
}

impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Self {
        Value::List(v.into_iter().map(Into::into).collect())
    }
}

impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(o: Option<T>) -> Self {
        match o {
            Some(v) => v.into(),
            None => Value::Null,
        }
    }
}

impl From<BTreeMap<String, Value>> for Value {
    fn from(m: BTreeMap<String, Value>) -> Self {
        Value::Map(m)
    }
}
