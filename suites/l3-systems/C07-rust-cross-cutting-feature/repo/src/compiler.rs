//! Compiles a checked AST into bytecode for the VM.

use std::collections::HashMap;

use crate::ast::*;
use crate::builtins::Builtin;
use crate::bytecode::{Chunk, Instr, Module, Op};
use crate::span::Span;

struct LoopCtx {
    start: usize,
    breaks: Vec<usize>,
}

struct FnCompiler<'m> {
    fn_index: &'m HashMap<String, u32>,
    chunk: Chunk,
    scopes: Vec<HashMap<String, u32>>,
    loops: Vec<LoopCtx>,
}

/// Compile a program that has already passed the checker.
pub fn compile(program: &Program) -> Module {
    let mut fn_index = HashMap::new();
    let mut decls = Vec::new();
    for stmt in &program.stmts {
        if let StmtKind::Fn(f) = &stmt.kind {
            fn_index.insert(f.name.clone(), decls.len() as u32);
            decls.push(f);
        }
    }

    let mut main = FnCompiler::new(&fn_index, "main", 0);
    for stmt in &program.stmts {
        main.stmt(stmt);
    }
    main.finish(Span::default());
    let main = main.chunk;

    let functions = decls
        .iter()
        .map(|f| {
            let mut c = FnCompiler::new(&fn_index, &f.name, f.params.len());
            for p in &f.params {
                c.declare(&p.name);
            }
            for s in &f.body.stmts {
                c.stmt(s);
            }
            c.finish(f.body.span);
            c.chunk
        })
        .collect();

    Module { main, functions }
}

impl<'m> FnCompiler<'m> {
    fn new(fn_index: &'m HashMap<String, u32>, name: &str, arity: usize) -> Self {
        FnCompiler {
            fn_index,
            chunk: Chunk {
                name: name.to_string(),
                arity,
                code: Vec::new(),
                slot_names: Vec::new(),
            },
            scopes: vec![HashMap::new()],
            loops: Vec::new(),
        }
    }

    /// Every chunk ends with an implicit `return ();`.
    fn finish(&mut self, span: Span) {
        self.emit(Op::PushUnit, span);
        self.emit(Op::Ret, span);
    }

    fn emit(&mut self, op: Op, span: Span) -> usize {
        self.chunk.code.push(Instr { op, span });
        self.chunk.code.len() - 1
    }

    fn here(&self) -> usize {
        self.chunk.code.len()
    }

    fn patch(&mut self, at: usize, target: usize) {
        let t = target as u32;
        match &mut self.chunk.code[at].op {
            Op::Jump(x) | Op::JumpIfFalse(x) | Op::JumpIfTrue(x) => *x = t,
            other => panic!("patching non-jump {:?}", other),
        }
    }

    /// Allocate a fresh slot for `name` in the innermost scope.
    fn declare(&mut self, name: &str) -> u32 {
        let slot = self.chunk.slot_names.len() as u32;
        self.chunk.slot_names.push(name.to_string());
        self.scopes
            .last_mut()
            .expect("scope")
            .insert(name.to_string(), slot);
        slot
    }

    fn resolve(&self, name: &str) -> u32 {
        self.scopes
            .iter()
            .rev()
            .find_map(|s| s.get(name).copied())
            .unwrap_or_else(|| panic!("unresolved variable {}", name))
    }

    fn block(&mut self, block: &Block) {
        self.scopes.push(HashMap::new());
        for s in &block.stmts {
            self.stmt(s);
        }
        self.scopes.pop();
    }

    fn stmt(&mut self, stmt: &Stmt) {
        let span = stmt.span;
        match &stmt.kind {
            StmtKind::Let { name, init, .. } => {
                self.expr(init);
                let slot = self.declare(name);
                self.emit(Op::Store(slot), span);
            }
            StmtKind::Assign { name, value, .. } => {
                self.expr(value);
                let slot = self.resolve(name);
                self.emit(Op::Store(slot), span);
            }
            StmtKind::Expr(e) => {
                self.expr(e);
                self.emit(Op::Pop, span);
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.expr(cond);
                let jf = self.emit(Op::JumpIfFalse(0), cond.span);
                self.block(then_block);
                match else_branch {
                    None => {
                        let end = self.here();
                        self.patch(jf, end);
                    }
                    Some(els) => {
                        let jend = self.emit(Op::Jump(0), span);
                        let else_start = self.here();
                        self.patch(jf, else_start);
                        match els {
                            Else::Block(b) => self.block(b),
                            Else::If(s) => self.stmt(s),
                        }
                        let end = self.here();
                        self.patch(jend, end);
                    }
                }
            }
            StmtKind::While { cond, body } => {
                let start = self.here();
                self.expr(cond);
                let jf = self.emit(Op::JumpIfFalse(0), cond.span);
                self.loops.push(LoopCtx {
                    start,
                    breaks: Vec::new(),
                });
                self.block(body);
                self.emit(Op::Jump(start as u32), span);
                let end = self.here();
                self.patch(jf, end);
                let ctx = self.loops.pop().expect("loop");
                for b in ctx.breaks {
                    self.patch(b, end);
                }
            }
            StmtKind::Break => {
                let j = self.emit(Op::Jump(0), span);
                self.loops.last_mut().expect("loop").breaks.push(j);
            }
            StmtKind::Continue => {
                let start = self.loops.last().expect("loop").start;
                self.emit(Op::Jump(start as u32), span);
            }
            StmtKind::Return(value) => {
                match value {
                    Some(e) => self.expr(e),
                    None => {
                        self.emit(Op::PushUnit, span);
                    }
                }
                self.emit(Op::Ret, span);
            }
            StmtKind::Block(b) => self.block(b),
            StmtKind::Fn(_) => {}
        }
    }

    fn expr(&mut self, e: &Expr) {
        let span = e.span;
        match &e.kind {
            ExprKind::Int(n) => {
                self.emit(Op::PushInt(*n), span);
            }
            ExprKind::Float(f) => {
                self.emit(Op::PushFloat(*f), span);
            }
            ExprKind::Str(s) => {
                self.emit(Op::PushStr(s.as_str().into()), span);
            }
            ExprKind::Bool(b) => {
                self.emit(Op::PushBool(*b), span);
            }
            ExprKind::Var(name) => {
                let slot = self.resolve(name);
                self.emit(Op::Load(slot), span);
            }
            ExprKind::Array(items) => {
                for item in items {
                    self.expr(item);
                }
                self.emit(Op::Array(items.len() as u32), span);
            }
            ExprKind::Index(base, index) => {
                self.expr(base);
                self.expr(index);
                self.emit(Op::Index, span);
            }
            ExprKind::Unary(op, operand) => {
                self.expr(operand);
                self.emit(Op::Un(*op), span);
            }
            ExprKind::Binary(op @ (BinOp::And | BinOp::Or), lhs, rhs) => {
                self.expr(lhs);
                self.emit(Op::Dup, span);
                let j = if *op == BinOp::And {
                    self.emit(Op::JumpIfFalse(0), span)
                } else {
                    self.emit(Op::JumpIfTrue(0), span)
                };
                self.emit(Op::Pop, span);
                self.expr(rhs);
                let end = self.here();
                self.patch(j, end);
            }
            ExprKind::Binary(op, lhs, rhs) => {
                self.expr(lhs);
                self.expr(rhs);
                self.emit(Op::Bin(*op), span);
            }
            ExprKind::Call(name, _, args) => {
                for a in args {
                    self.expr(a);
                }
                let argc = args.len() as u32;
                if let Some(b) = Builtin::from_name(name) {
                    self.emit(Op::CallBuiltin(b, argc), span);
                } else {
                    let idx = self.fn_index[name];
                    self.emit(Op::Call(idx, argc), span);
                }
            }
        }
    }
}
