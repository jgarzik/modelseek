pub mod ast;
pub mod gc;
pub mod vm;

pub use ast::{Expr, Op};
pub use gc::ObjId;
pub use vm::{Value, Vm, VmError};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_arithmetic_and_let() {
        let mut vm = Vm::new(64);
        let prog = Expr::Let {
            name: "x".into(),
            value: Box::new(Expr::Int(20)),
            body: Box::new(Expr::BinOp {
                op: Op::Add,
                left: Box::new(Expr::Var("x".into())),
                right: Box::new(Expr::Int(22)),
            }),
        };
        assert_eq!(vm.eval(&prog).unwrap(), Value::Int(42));
    }
}
