//! Runtime values shared by the tree-walking interpreter and the VM.

use std::cmp::Ordering;
use std::rc::Rc;

use crate::ast::{BinOp, UnOp};

#[derive(Clone, Debug)]
pub enum Value {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(Rc<str>),
    Array(Rc<Vec<Value>>),
    Unit,
}

impl Value {
    pub fn str(s: &str) -> Value {
        Value::Str(Rc::from(s))
    }

    pub fn array(items: Vec<Value>) -> Value {
        Value::Array(Rc::new(items))
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Value::Bool(b) => *b,
            other => panic!("expected bool, found {:?}", other),
        }
    }

    pub fn as_int(&self) -> i64 {
        match self {
            Value::Int(n) => *n,
            other => panic!("expected int, found {:?}", other),
        }
    }

    /// The text produced by `print` and `str`: strings appear raw at the top
    /// level but quoted (with escapes) when nested inside a container.
    pub fn display(&self) -> String {
        match self {
            Value::Str(s) => s.to_string(),
            other => other.repr(),
        }
    }

    /// The nested form of a value, e.g. `"a"` for a string.
    pub fn repr(&self) -> String {
        match self {
            Value::Int(n) => n.to_string(),
            Value::Float(f) => format_float(*f),
            Value::Bool(b) => b.to_string(),
            Value::Str(s) => quote(s),
            Value::Array(items) => {
                let parts: Vec<String> = items.iter().map(Value::repr).collect();
                format!("[{}]", parts.join(", "))
            }
            Value::Unit => "()".to_string(),
        }
    }
}

/// Floats always print with a decimal point (`1.0`, `0.25`).
pub fn format_float(f: f64) -> String {
    format!("{:?}", f)
}

/// Quote a string using the language's escape syntax.
pub fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            other => out.push(other),
        }
    }
    out.push('"');
    out
}

/// Structural equality used by `==` and `!=`.
pub fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x == y,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Array(xs), Value::Array(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys.iter()).all(|(x, y)| values_equal(x, y))
        }
        (Value::Unit, Value::Unit) => true,
        _ => false,
    }
}

/// Ordering used by `<`, `<=`, `>`, `>=` (ints, floats and strings only).
pub fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some(x.cmp(y)),
        (Value::Float(x), Value::Float(y)) => x.partial_cmp(y),
        (Value::Str(x), Value::Str(y)) => Some(x.cmp(y)),
        _ => None,
    }
}

/// Evaluate a (type-checked) binary operator other than `&&` / `||`.
/// Errors are runtime error messages.
pub fn binary_op(op: BinOp, a: &Value, b: &Value) -> Result<Value, String> {
    use Value::*;
    let overflow = || "integer overflow".to_string();
    Ok(match (op, a, b) {
        (BinOp::Eq, _, _) => Bool(values_equal(a, b)),
        (BinOp::Ne, _, _) => Bool(!values_equal(a, b)),
        (BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge, _, _) => {
            let ord = compare(a, b);
            Bool(match op {
                BinOp::Lt => ord == Some(Ordering::Less),
                BinOp::Le => matches!(ord, Some(Ordering::Less | Ordering::Equal)),
                BinOp::Gt => ord == Some(Ordering::Greater),
                _ => matches!(ord, Some(Ordering::Greater | Ordering::Equal)),
            })
        }
        (BinOp::Add, Int(x), Int(y)) => Int(x.checked_add(*y).ok_or_else(overflow)?),
        (BinOp::Sub, Int(x), Int(y)) => Int(x.checked_sub(*y).ok_or_else(overflow)?),
        (BinOp::Mul, Int(x), Int(y)) => Int(x.checked_mul(*y).ok_or_else(overflow)?),
        (BinOp::Div | BinOp::Mod, Int(_), Int(0)) => return Err("division by zero".to_string()),
        (BinOp::Div, Int(x), Int(y)) => Int(x.checked_div(*y).ok_or_else(overflow)?),
        (BinOp::Mod, Int(x), Int(y)) => Int(x.checked_rem(*y).ok_or_else(overflow)?),
        (BinOp::Add, Float(x), Float(y)) => Float(x + y),
        (BinOp::Sub, Float(x), Float(y)) => Float(x - y),
        (BinOp::Mul, Float(x), Float(y)) => Float(x * y),
        (BinOp::Div, Float(x), Float(y)) => Float(x / y),
        (BinOp::Mod, Float(x), Float(y)) => Float(x % y),
        (BinOp::Add, Str(x), Str(y)) => {
            let mut s = String::with_capacity(x.len() + y.len());
            s.push_str(x);
            s.push_str(y);
            Value::str(&s)
        }
        _ => panic!("ill-typed binary operation {:?} {:?} {:?}", op, a, b),
    })
}

/// Evaluate a (type-checked) unary operator.
pub fn unary_op(op: UnOp, v: &Value) -> Result<Value, String> {
    Ok(match (op, v) {
        (UnOp::Neg, Value::Int(n)) => Value::Int(
            n.checked_neg()
                .ok_or_else(|| "integer overflow".to_string())?,
        ),
        (UnOp::Neg, Value::Float(f)) => Value::Float(-f),
        (UnOp::Not, Value::Bool(b)) => Value::Bool(!b),
        _ => panic!("ill-typed unary operation {:?} {:?}", op, v),
    })
}

/// Index into an array, reporting out-of-bounds accesses.
pub fn index_value(base: &Value, index: &Value) -> Result<Value, String> {
    let (Value::Array(items), Value::Int(i)) = (base, index) else {
        panic!("ill-typed index {:?}[{:?}]", base, index);
    };
    if *i < 0 || *i as usize >= items.len() {
        return Err(format!(
            "index {} out of bounds for array of length {}",
            i,
            items.len()
        ));
    }
    Ok(items[*i as usize].clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn display_nesting() {
        let v = Value::array(vec![Value::str("a\"b"), Value::Float(1.0)]);
        assert_eq!(v.display(), "[\"a\\\"b\", 1.0]");
        assert_eq!(Value::str("hi").display(), "hi");
    }
}
