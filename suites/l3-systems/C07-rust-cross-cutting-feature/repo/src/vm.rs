//! Stack virtual machine executing compiled bytecode.

use crate::bytecode::{Chunk, Module, Op};
use crate::interp::MAX_CALL_DEPTH;
use crate::span::Diagnostic;
use crate::value::{binary_op, index_value, unary_op, Value};

struct Frame {
    /// 0 = main, n = functions[n - 1].
    chunk: usize,
    ip: usize,
    /// Stack index of slot 0.
    base: usize,
}

pub struct Vm<'m> {
    module: &'m Module,
    stack: Vec<Value>,
    frames: Vec<Frame>,
    pub output: String,
}

/// Run a compiled module, returning its output and the runtime error (if
/// any) that stopped it.
pub fn run(module: &Module) -> (String, Option<Diagnostic>) {
    let mut vm = Vm {
        module,
        stack: Vec::new(),
        frames: Vec::new(),
        output: String::new(),
    };
    let err = vm.execute().err();
    (vm.output, err)
}

impl<'m> Vm<'m> {
    fn chunk(&self, idx: usize) -> &'m Chunk {
        if idx == 0 {
            &self.module.main
        } else {
            &self.module.functions[idx - 1]
        }
    }

    fn pop(&mut self) -> Value {
        self.stack.pop().expect("stack underflow")
    }

    fn push_frame(&mut self, chunk: usize, argc: usize) {
        let base = self.stack.len() - argc;
        let slots = self.chunk(chunk).slot_names.len();
        self.stack.resize(base + slots.max(argc), Value::Unit);
        self.frames.push(Frame { chunk, ip: 0, base });
    }

    fn execute(&mut self) -> Result<(), Diagnostic> {
        self.push_frame(0, 0);
        loop {
            let frame = self.frames.last_mut().expect("frame");
            let chunk = if frame.chunk == 0 {
                &self.module.main
            } else {
                &self.module.functions[frame.chunk - 1]
            };
            let instr = &chunk.code[frame.ip];
            frame.ip += 1;
            let base = frame.base;
            let span = instr.span;
            match &instr.op {
                Op::PushInt(n) => self.stack.push(Value::Int(*n)),
                Op::PushFloat(f) => self.stack.push(Value::Float(*f)),
                Op::PushStr(s) => self.stack.push(Value::Str(s.clone())),
                Op::PushBool(b) => self.stack.push(Value::Bool(*b)),
                Op::PushUnit => self.stack.push(Value::Unit),
                Op::Load(i) => {
                    let v = self.stack[base + *i as usize].clone();
                    self.stack.push(v);
                }
                Op::Store(i) => {
                    let v = self.pop();
                    self.stack[base + *i as usize] = v;
                }
                Op::Pop => {
                    self.pop();
                }
                Op::Dup => {
                    let v = self.stack.last().expect("dup").clone();
                    self.stack.push(v);
                }
                Op::Bin(op) => {
                    let r = self.pop();
                    let l = self.pop();
                    let v = binary_op(*op, &l, &r).map_err(|m| Diagnostic::runtime(m, span))?;
                    self.stack.push(v);
                }
                Op::Un(op) => {
                    let x = self.pop();
                    let v = unary_op(*op, &x).map_err(|m| Diagnostic::runtime(m, span))?;
                    self.stack.push(v);
                }
                Op::Array(n) => {
                    let at = self.stack.len() - *n as usize;
                    let items = self.stack.split_off(at);
                    self.stack.push(Value::array(items));
                }
                Op::Index => {
                    let i = self.pop();
                    let a = self.pop();
                    let v = index_value(&a, &i).map_err(|m| Diagnostic::runtime(m, span))?;
                    self.stack.push(v);
                }
                Op::Jump(t) => self.frames.last_mut().expect("frame").ip = *t as usize,
                Op::JumpIfFalse(t) => {
                    if !self.pop().as_bool() {
                        self.frames.last_mut().expect("frame").ip = *t as usize;
                    }
                }
                Op::JumpIfTrue(t) => {
                    if self.pop().as_bool() {
                        self.frames.last_mut().expect("frame").ip = *t as usize;
                    }
                }
                Op::Call(f, argc) => {
                    // frames includes main, which is not a user call.
                    if self.frames.len() > MAX_CALL_DEPTH {
                        return Err(Diagnostic::runtime("maximum call depth exceeded", span));
                    }
                    self.push_frame(*f as usize + 1, *argc as usize);
                }
                Op::CallBuiltin(b, argc) => {
                    let at = self.stack.len() - *argc as usize;
                    let args = self.stack.split_off(at);
                    let v = b.call(args, &mut self.output);
                    self.stack.push(v);
                }
                Op::Ret => {
                    let v = self.pop();
                    let frame = self.frames.pop().expect("frame");
                    if self.frames.is_empty() {
                        return Ok(());
                    }
                    self.stack.truncate(frame.base);
                    self.stack.push(v);
                }
            }
        }
    }
}
