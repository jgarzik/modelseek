//! Static types.

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Type {
    Int,
    Float,
    Bool,
    Str,
    Unit,
    Array(Box<Type>),
    /// Element type of an empty array literal `[]`; compatible with anything.
    Unknown,
}

impl Type {
    pub fn array(elem: Type) -> Type {
        Type::Array(Box::new(elem))
    }

    /// True if `Unknown` appears anywhere inside this type.
    pub fn contains_unknown(&self) -> bool {
        match self {
            Type::Unknown => true,
            Type::Array(elem) => elem.contains_unknown(),
            _ => false,
        }
    }

    pub fn is_numeric(&self) -> bool {
        matches!(self, Type::Int | Type::Float)
    }

    /// Types usable with `<`, `<=`, `>`, `>=`.
    pub fn is_ordered(&self) -> bool {
        matches!(self, Type::Int | Type::Float | Type::Str)
    }
}

/// Can a value of type `actual` be used where `expected` is required?
/// `Unknown` (from `[]`) is compatible with every type, at any depth.
pub fn compatible(expected: &Type, actual: &Type) -> bool {
    match (expected, actual) {
        (Type::Unknown, _) | (_, Type::Unknown) => true,
        (Type::Array(e), Type::Array(a)) => compatible(e, a),
        _ => expected == actual,
    }
}

/// The more specific of two compatible types (used to type array literals
/// such as `[[], [1]]`, whose element type is `[int]`). Returns `None` if
/// the types are incompatible.
pub fn join(a: &Type, b: &Type) -> Option<Type> {
    match (a, b) {
        (Type::Unknown, other) | (other, Type::Unknown) => Some(other.clone()),
        (Type::Array(x), Type::Array(y)) => join(x, y).map(Type::array),
        _ if a == b => Some(a.clone()),
        _ => None,
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Int => write!(f, "int"),
            Type::Float => write!(f, "float"),
            Type::Bool => write!(f, "bool"),
            Type::Str => write!(f, "str"),
            Type::Unit => write!(f, "unit"),
            Type::Array(elem) => write!(f, "[{}]", elem),
            Type::Unknown => write!(f, "?"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display() {
        assert_eq!(Type::array(Type::array(Type::Int)).to_string(), "[[int]]");
        assert_eq!(Type::array(Type::Unknown).to_string(), "[?]");
    }

    #[test]
    fn join_prefers_known() {
        let empty = Type::array(Type::Unknown);
        let ints = Type::array(Type::Int);
        assert_eq!(join(&empty, &ints), Some(ints.clone()));
        assert_eq!(join(&ints, &Type::Str), None);
        assert!(compatible(&Type::array(ints.clone()), &Type::array(empty)));
    }
}
