//! Bytecode for the stack VM, plus the disassembler (`tern disasm`).
//!
//! Each function (and the top-level code, `main`) compiles to a `Chunk`.
//! Every local variable gets its own slot in the frame; parameters occupy
//! the first slots. Instructions carry the span of the source they came from
//! so runtime errors point at the same place as in the interpreter.

use std::rc::Rc;

use crate::ast::{BinOp, UnOp};
use crate::builtins::Builtin;
use crate::span::Span;
use crate::value::{format_float, quote};

#[derive(Clone, Debug, PartialEq)]
pub enum Op {
    PushInt(i64),
    PushFloat(f64),
    PushStr(Rc<str>),
    PushBool(bool),
    PushUnit,
    /// Push the value of a frame slot.
    Load(u32),
    /// Pop into a frame slot.
    Store(u32),
    Pop,
    Dup,
    /// Pop rhs then lhs, push `lhs op rhs` (never `&&` / `||`).
    Bin(BinOp),
    Un(UnOp),
    /// Pop N values (the first element is deepest) and push an array.
    Array(u32),
    /// Pop index then array, push the element.
    Index,
    Jump(u32),
    /// Pop a bool; jump if it is false.
    JumpIfFalse(u32),
    /// Pop a bool; jump if it is true.
    JumpIfTrue(u32),
    /// Call user function #index with N arguments already pushed.
    Call(u32, u32),
    CallBuiltin(Builtin, u32),
    /// Return the value on top of the stack.
    Ret,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Instr {
    pub op: Op,
    pub span: Span,
}

#[derive(Clone, Debug, Default)]
pub struct Chunk {
    pub name: String,
    pub arity: usize,
    pub code: Vec<Instr>,
    /// Name of the variable stored in each slot (for disassembly).
    pub slot_names: Vec<String>,
}

#[derive(Clone, Debug, Default)]
pub struct Module {
    pub main: Chunk,
    /// User functions in declaration order; `Op::Call` indexes this.
    pub functions: Vec<Chunk>,
}

fn bin_mnemonic(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "ADD",
        BinOp::Sub => "SUB",
        BinOp::Mul => "MUL",
        BinOp::Div => "DIV",
        BinOp::Mod => "MOD",
        BinOp::Eq => "EQ",
        BinOp::Ne => "NE",
        BinOp::Lt => "LT",
        BinOp::Le => "LE",
        BinOp::Gt => "GT",
        BinOp::Ge => "GE",
        BinOp::And => "AND",
        BinOp::Or => "OR",
    }
}

impl Module {
    fn render_op(&self, chunk: &Chunk, op: &Op) -> String {
        let slot = |i: &u32| {
            let name = chunk
                .slot_names
                .get(*i as usize)
                .map(String::as_str)
                .unwrap_or("?");
            format!("{} ; {}", i, name)
        };
        match op {
            Op::PushInt(n) => format!("PUSH_INT {}", n),
            Op::PushFloat(f) => format!("PUSH_FLOAT {}", format_float(*f)),
            Op::PushStr(s) => format!("PUSH_STR {}", quote(s)),
            Op::PushBool(b) => format!("PUSH_BOOL {}", b),
            Op::PushUnit => "PUSH_UNIT".to_string(),
            Op::Load(i) => format!("LOAD {}", slot(i)),
            Op::Store(i) => format!("STORE {}", slot(i)),
            Op::Pop => "POP".to_string(),
            Op::Dup => "DUP".to_string(),
            Op::Bin(b) => bin_mnemonic(*b).to_string(),
            Op::Un(UnOp::Neg) => "NEG".to_string(),
            Op::Un(UnOp::Not) => "NOT".to_string(),
            Op::Array(n) => format!("ARRAY {}", n),
            Op::Index => "INDEX".to_string(),
            Op::Jump(t) => format!("JUMP {:04}", t),
            Op::JumpIfFalse(t) => format!("JUMP_IF_FALSE {:04}", t),
            Op::JumpIfTrue(t) => format!("JUMP_IF_TRUE {:04}", t),
            Op::Call(f, n) => format!("CALL {} {}", self.functions[*f as usize].name, n),
            Op::CallBuiltin(b, n) => format!("CALL_BUILTIN {} {}", b.name(), n),
            Op::Ret => "RET".to_string(),
        }
    }

    fn disasm_chunk(&self, chunk: &Chunk, header: String, out: &mut String) {
        out.push_str(&format!(
            "== {} (slots: {}) ==\n",
            header,
            chunk.slot_names.len()
        ));
        for (i, instr) in chunk.code.iter().enumerate() {
            out.push_str(&format!("{:04}  {}\n", i, self.render_op(chunk, &instr.op)));
        }
    }

    /// Human-readable listing: `main` first, then each function in
    /// declaration order, separated by blank lines.
    pub fn disassemble(&self) -> String {
        let mut out = String::new();
        self.disasm_chunk(&self.main, "main".to_string(), &mut out);
        for f in &self.functions {
            out.push('\n');
            self.disasm_chunk(f, format!("fn {}/{}", f.name, f.arity), &mut out);
        }
        out
    }
}
