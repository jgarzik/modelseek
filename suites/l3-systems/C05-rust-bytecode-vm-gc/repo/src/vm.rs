use crate::ast::Expr;
use crate::gc::ObjId;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Value {
    Int(i64),
    Bool(bool),
    Nil,
    Obj(ObjId),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmError {
    UndefinedVar(String),
    TypeError(String),
    NotCallable,
    ArityMismatch { expected: usize, got: usize },
    IndexOutOfBounds,
    Runtime(String),
}

pub struct Vm {
    _gc_threshold: usize,
}

impl Vm {
    pub fn new(gc_threshold: usize) -> Self {
        Self { _gc_threshold: gc_threshold.max(1) }
    }

    pub fn eval(&mut self, _expr: &Expr) -> Result<Value, VmError> {
        Err(VmError::Runtime("unimplemented".into()))
    }

    pub fn collect_garbage(&mut self) -> usize {
        0
    }

    pub fn live_objects(&self) -> usize {
        0
    }

    pub fn value_as_int(&self, v: Value) -> Option<i64> {
        match v {
            Value::Int(n) => Some(n),
            _ => None,
        }
    }

    pub fn list_to_ints(&self, _v: Value) -> Option<Vec<i64>> {
        None
    }
}
