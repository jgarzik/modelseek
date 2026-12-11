//! Built-in functions, shared by both execution backends.

use crate::value::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Builtin {
    Print,
    Len,
    Str,
    Push,
}

impl Builtin {
    pub fn from_name(name: &str) -> Option<Builtin> {
        Some(match name {
            "print" => Builtin::Print,
            "len" => Builtin::Len,
            "str" => Builtin::Str,
            "push" => Builtin::Push,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Builtin::Print => "print",
            Builtin::Len => "len",
            Builtin::Str => "str",
            Builtin::Push => "push",
        }
    }

    pub fn arity(self) -> usize {
        match self {
            Builtin::Print | Builtin::Len | Builtin::Str => 1,
            Builtin::Push => 2,
        }
    }

    /// Execute the builtin. Arguments have already been type checked.
    /// `print` appends a line to `out`.
    pub fn call(self, mut args: Vec<Value>, out: &mut String) -> Value {
        match self {
            Builtin::Print => {
                out.push_str(&args[0].display());
                out.push('\n');
                Value::Unit
            }
            Builtin::Str => Value::str(&args[0].display()),
            Builtin::Len => match &args[0] {
                Value::Array(items) => Value::Int(items.len() as i64),
                Value::Str(s) => Value::Int(s.chars().count() as i64),
                other => panic!("len of {:?}", other),
            },
            Builtin::Push => {
                let item = args.pop().expect("item");
                let arr = args.pop().expect("array");
                match arr {
                    Value::Array(items) => {
                        let mut items = (*items).clone();
                        items.push(item);
                        Value::array(items)
                    }
                    other => panic!("push onto {:?}", other),
                }
            }
        }
    }
}
