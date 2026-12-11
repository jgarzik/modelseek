//! Tree-walking interpreter. Programs must have passed the checker.

use std::collections::HashMap;

use crate::ast::*;
use crate::builtins::Builtin;
use crate::span::{Diagnostic, Span};
use crate::value::{binary_op, index_value, unary_op, Value};

/// Maximum nesting of user function calls (shared with the VM).
pub const MAX_CALL_DEPTH: usize = 200;

enum Flow {
    Normal,
    Break,
    Continue,
    Return(Value),
}

pub struct Interpreter<'p> {
    functions: HashMap<&'p str, &'p FnDecl>,
    /// Scopes of the currently executing function (or top level).
    scopes: Vec<HashMap<String, Value>>,
    depth: usize,
    pub output: String,
}

type IResult<T> = Result<T, Diagnostic>;

fn rt(msg: String, span: Span) -> Diagnostic {
    Diagnostic::runtime(msg, span)
}

/// Stack size for the interpreter thread; deep recursion in the evaluated
/// program recurses in Rust too.
const INTERP_STACK_BYTES: usize = 64 * 1024 * 1024;

/// Run a checked program, returning its output and the runtime error (if
/// any) that stopped it. Evaluation happens on a helper thread with a large
/// stack so `MAX_CALL_DEPTH` nested calls cannot overflow the host stack.
pub fn run(program: &Program) -> (String, Option<Diagnostic>) {
    std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("tern-interp".to_string())
            .stack_size(INTERP_STACK_BYTES)
            .spawn_scoped(scope, || run_on_current_thread(program))
            .expect("spawn interpreter thread")
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
    })
}

fn run_on_current_thread(program: &Program) -> (String, Option<Diagnostic>) {
    let mut interp = Interpreter {
        functions: HashMap::new(),
        scopes: vec![HashMap::new()],
        depth: 0,
        output: String::new(),
    };
    for stmt in &program.stmts {
        if let StmtKind::Fn(f) = &stmt.kind {
            interp.functions.insert(f.name.as_str(), f);
        }
    }
    let mut error = None;
    for stmt in &program.stmts {
        if let Err(e) = interp.stmt(stmt) {
            error = Some(e);
            break;
        }
    }
    (interp.output, error)
}

impl<'p> Interpreter<'p> {
    fn declare(&mut self, name: &str, v: Value) {
        self.scopes
            .last_mut()
            .expect("scope")
            .insert(name.to_string(), v);
    }

    fn lookup(&self, name: &str) -> Value {
        self.scopes
            .iter()
            .rev()
            .find_map(|s| s.get(name))
            .cloned()
            .unwrap_or_else(|| panic!("unresolved variable {}", name))
    }

    fn assign(&mut self, name: &str, v: Value) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(slot) = scope.get_mut(name) {
                *slot = v;
                return;
            }
        }
        panic!("unresolved variable {}", name);
    }

    fn block(&mut self, block: &'p Block) -> IResult<Flow> {
        self.scopes.push(HashMap::new());
        let mut flow = Ok(Flow::Normal);
        for s in &block.stmts {
            flow = self.stmt(s);
            if !matches!(flow, Ok(Flow::Normal)) {
                break;
            }
        }
        self.scopes.pop();
        flow
    }

    fn stmt(&mut self, stmt: &'p Stmt) -> IResult<Flow> {
        match &stmt.kind {
            StmtKind::Let { name, init, .. } => {
                let v = self.expr(init)?;
                self.declare(name, v);
            }
            StmtKind::Assign { name, value, .. } => {
                let v = self.expr(value)?;
                self.assign(name, v);
            }
            StmtKind::Expr(e) => {
                self.expr(e)?;
            }
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                if self.expr(cond)?.as_bool() {
                    return self.block(then_block);
                }
                return match else_branch {
                    Some(Else::Block(b)) => self.block(b),
                    Some(Else::If(s)) => self.stmt(s),
                    None => Ok(Flow::Normal),
                };
            }
            StmtKind::While { cond, body } => {
                while self.expr(cond)?.as_bool() {
                    match self.block(body)? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Normal | Flow::Continue => {}
                    }
                }
            }
            StmtKind::Break => return Ok(Flow::Break),
            StmtKind::Continue => return Ok(Flow::Continue),
            StmtKind::Return(value) => {
                let v = match value {
                    Some(e) => self.expr(e)?,
                    None => Value::Unit,
                };
                return Ok(Flow::Return(v));
            }
            StmtKind::Block(b) => return self.block(b),
            StmtKind::Fn(_) => {}
        }
        Ok(Flow::Normal)
    }

    fn expr(&mut self, e: &'p Expr) -> IResult<Value> {
        Ok(match &e.kind {
            ExprKind::Int(n) => Value::Int(*n),
            ExprKind::Float(f) => Value::Float(*f),
            ExprKind::Str(s) => Value::str(s),
            ExprKind::Bool(b) => Value::Bool(*b),
            ExprKind::Var(name) => self.lookup(name),
            ExprKind::Array(items) => {
                let mut vals = Vec::with_capacity(items.len());
                for item in items {
                    vals.push(self.expr(item)?);
                }
                Value::array(vals)
            }
            ExprKind::Index(base, index) => {
                let b = self.expr(base)?;
                let i = self.expr(index)?;
                index_value(&b, &i).map_err(|m| rt(m, e.span))?
            }
            ExprKind::Unary(op, operand) => {
                let v = self.expr(operand)?;
                unary_op(*op, &v).map_err(|m| rt(m, e.span))?
            }
            ExprKind::Binary(BinOp::And, lhs, rhs) => {
                Value::Bool(self.expr(lhs)?.as_bool() && self.expr(rhs)?.as_bool())
            }
            ExprKind::Binary(BinOp::Or, lhs, rhs) => {
                Value::Bool(self.expr(lhs)?.as_bool() || self.expr(rhs)?.as_bool())
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.expr(lhs)?;
                let r = self.expr(rhs)?;
                binary_op(*op, &l, &r).map_err(|m| rt(m, e.span))?
            }
            ExprKind::Call(name, _, args) => {
                let mut vals = Vec::with_capacity(args.len());
                for a in args {
                    vals.push(self.expr(a)?);
                }
                if let Some(b) = Builtin::from_name(name) {
                    return Ok(b.call(vals, &mut self.output));
                }
                self.call(name, vals, e.span)?
            }
        })
    }

    fn call(&mut self, name: &str, args: Vec<Value>, span: Span) -> IResult<Value> {
        let f = self.functions[name];
        if self.depth >= MAX_CALL_DEPTH {
            return Err(rt("maximum call depth exceeded".to_string(), span));
        }
        let mut frame = HashMap::new();
        for (p, v) in f.params.iter().zip(args) {
            frame.insert(p.name.clone(), v);
        }
        let saved = std::mem::replace(&mut self.scopes, vec![frame]);
        self.depth += 1;
        let result = self.block(&f.body);
        self.depth -= 1;
        self.scopes = saved;
        Ok(match result? {
            Flow::Return(v) => v,
            _ => Value::Unit,
        })
    }
}
