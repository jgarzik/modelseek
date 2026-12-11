//! Name resolution and static type checking.
//!
//! Rules in brief:
//! * Top-level `fn` declarations are hoisted: they may be called anywhere.
//! * Function bodies only see their parameters, their own locals and other
//!   functions; top-level variables are not visible inside functions.
//! * `let` bindings are immutable, `var` bindings are mutable. Shadowing is
//!   allowed, including in the same scope.
//! * There are no implicit conversions; `int` and `float` never mix.

use std::collections::HashMap;

use crate::ast::*;
use crate::builtins::Builtin;
use crate::span::{Diagnostic, Span};
use crate::types::{compatible, join, Type};

#[derive(Clone, Debug)]
pub struct FnSig {
    pub params: Vec<Type>,
    pub ret: Type,
}

#[derive(Clone, Debug)]
struct VarInfo {
    ty: Type,
    mutable: bool,
}

/// Facts gathered while checking a program.
#[derive(Clone, Debug, Default)]
pub struct CheckInfo {
    /// Signatures of every user-defined function.
    pub functions: HashMap<String, FnSig>,
    /// Type of the last top-level expression statement, if any (used by the
    /// REPL's `:type` command).
    pub last_expr_type: Option<Type>,
}

struct Checker {
    functions: HashMap<String, FnSig>,
    scopes: Vec<HashMap<String, VarInfo>>,
    /// Return type of the function being checked, `None` at top level.
    current_ret: Option<Type>,
    loop_depth: usize,
}

type CResult<T> = Result<T, Diagnostic>;

pub fn check(program: &Program) -> CResult<CheckInfo> {
    let mut c = Checker {
        functions: HashMap::new(),
        scopes: vec![HashMap::new()],
        current_ret: None,
        loop_depth: 0,
    };
    c.collect_functions(program)?;
    let mut last_expr_type = None;
    for stmt in &program.stmts {
        last_expr_type = None;
        if let StmtKind::Expr(e) = &stmt.kind {
            last_expr_type = Some(c.expr(e)?);
        } else {
            c.stmt(stmt)?;
        }
    }
    Ok(CheckInfo {
        functions: c.functions,
        last_expr_type,
    })
}

fn mismatch(expected: &Type, found: &Type, span: Span) -> Diagnostic {
    Diagnostic::ty(format!("expected {}, found {}", expected, found), span)
}

/// Does executing this block always end in a `return`?
fn block_returns(block: &Block) -> bool {
    block.stmts.iter().any(stmt_returns)
}

fn stmt_returns(stmt: &Stmt) -> bool {
    match &stmt.kind {
        StmtKind::Return(_) => true,
        StmtKind::Block(b) => block_returns(b),
        StmtKind::If {
            then_block,
            else_branch: Some(els),
            ..
        } => {
            block_returns(then_block)
                && match els {
                    Else::Block(b) => block_returns(b),
                    Else::If(s) => stmt_returns(s),
                }
        }
        _ => false,
    }
}

impl Checker {
    fn collect_functions(&mut self, program: &Program) -> CResult<()> {
        for stmt in &program.stmts {
            if let StmtKind::Fn(f) = &stmt.kind {
                if Builtin::from_name(&f.name).is_some() {
                    return Err(Diagnostic::ty(
                        format!("cannot redefine builtin '{}'", f.name),
                        f.name_span,
                    ));
                }
                if self.functions.contains_key(&f.name) {
                    return Err(Diagnostic::ty(
                        format!("function '{}' is already defined", f.name),
                        f.name_span,
                    ));
                }
                let sig = FnSig {
                    params: f.params.iter().map(|p| p.ty.ty.clone()).collect(),
                    ret: f.ret.as_ref().map(|t| t.ty.clone()).unwrap_or(Type::Unit),
                };
                self.functions.insert(f.name.clone(), sig);
            }
        }
        Ok(())
    }

    fn declare(&mut self, name: &str, ty: Type, mutable: bool) {
        self.scopes
            .last_mut()
            .expect("scope")
            .insert(name.to_string(), VarInfo { ty, mutable });
    }

    fn lookup(&self, name: &str) -> Option<&VarInfo> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn block(&mut self, block: &Block) -> CResult<()> {
        self.scopes.push(HashMap::new());
        let result = block.stmts.iter().try_for_each(|s| self.stmt(s));
        self.scopes.pop();
        result
    }

    fn condition(&mut self, cond: &Expr) -> CResult<()> {
        let t = self.expr(cond)?;
        if t != Type::Bool {
            return Err(Diagnostic::ty(
                format!("condition must be bool, found {}", t),
                cond.span,
            ));
        }
        Ok(())
    }

    fn stmt(&mut self, stmt: &Stmt) -> CResult<()> {
        match &stmt.kind {
            StmtKind::Let {
                mutable,
                name,
                ty,
                init,
                ..
            } => {
                let actual = self.expr(init)?;
                let declared = match ty {
                    Some(ann) => {
                        if !compatible(&ann.ty, &actual) {
                            return Err(mismatch(&ann.ty, &actual, init.span));
                        }
                        ann.ty.clone()
                    }
                    None => {
                        if actual.contains_unknown() {
                            return Err(Diagnostic::ty(
                                "cannot infer type of empty array; add a type annotation",
                                init.span,
                            ));
                        }
                        actual
                    }
                };
                self.declare(name, declared, *mutable);
                Ok(())
            }
            StmtKind::Assign {
                name,
                name_span,
                value,
            } => {
                let info = match self.lookup(name) {
                    Some(info) => info.clone(),
                    None => {
                        return Err(Diagnostic::ty(
                            format!("undefined variable '{}'", name),
                            *name_span,
                        ))
                    }
                };
                if !info.mutable {
                    return Err(Diagnostic::ty(
                        format!("cannot assign to immutable variable '{}'", name),
                        *name_span,
                    ));
                }
                let actual = self.expr(value)?;
                if !compatible(&info.ty, &actual) {
                    return Err(mismatch(&info.ty, &actual, value.span));
                }
                Ok(())
            }
            StmtKind::Expr(e) => self.expr(e).map(|_| ()),
            StmtKind::If {
                cond,
                then_block,
                else_branch,
            } => {
                self.condition(cond)?;
                self.block(then_block)?;
                match else_branch {
                    Some(Else::Block(b)) => self.block(b),
                    Some(Else::If(s)) => self.stmt(s),
                    None => Ok(()),
                }
            }
            StmtKind::While { cond, body } => {
                self.condition(cond)?;
                self.loop_depth += 1;
                let r = self.block(body);
                self.loop_depth -= 1;
                r
            }
            StmtKind::Break | StmtKind::Continue => {
                if self.loop_depth == 0 {
                    let word = if matches!(stmt.kind, StmtKind::Break) {
                        "break"
                    } else {
                        "continue"
                    };
                    return Err(Diagnostic::ty(
                        format!("'{}' outside of loop", word),
                        stmt.span,
                    ));
                }
                Ok(())
            }
            StmtKind::Return(value) => {
                let Some(ret) = self.current_ret.clone() else {
                    return Err(Diagnostic::ty("'return' outside of function", stmt.span));
                };
                let (actual, span) = match value {
                    Some(e) => (self.expr(e)?, e.span),
                    None => (Type::Unit, stmt.span),
                };
                if !compatible(&ret, &actual) {
                    return Err(mismatch(&ret, &actual, span));
                }
                Ok(())
            }
            StmtKind::Block(b) => self.block(b),
            StmtKind::Fn(f) => self.function(f),
        }
    }

    fn function(&mut self, f: &FnDecl) -> CResult<()> {
        let sig = self.functions[&f.name].clone();
        let saved_scopes = std::mem::replace(&mut self.scopes, vec![HashMap::new()]);
        let saved_loop = std::mem::replace(&mut self.loop_depth, 0);
        self.current_ret = Some(sig.ret.clone());
        for p in &f.params {
            self.declare(&p.name, p.ty.ty.clone(), false);
        }
        let result = self.block(&f.body);
        self.current_ret = None;
        self.loop_depth = saved_loop;
        self.scopes = saved_scopes;
        result?;
        if sig.ret != Type::Unit && !block_returns(&f.body) {
            return Err(Diagnostic::ty(
                format!("function '{}' may not return a value", f.name),
                f.name_span,
            ));
        }
        Ok(())
    }

    pub fn expr(&mut self, e: &Expr) -> CResult<Type> {
        match &e.kind {
            ExprKind::Int(_) => Ok(Type::Int),
            ExprKind::Float(_) => Ok(Type::Float),
            ExprKind::Str(_) => Ok(Type::Str),
            ExprKind::Bool(_) => Ok(Type::Bool),
            ExprKind::Var(name) => match self.lookup(name) {
                Some(info) => Ok(info.ty.clone()),
                None => Err(Diagnostic::ty(
                    format!("undefined variable '{}'", name),
                    e.span,
                )),
            },
            ExprKind::Array(items) => {
                let mut elem = Type::Unknown;
                for item in items {
                    let t = self.expr(item)?;
                    elem = match join(&elem, &t) {
                        Some(j) => j,
                        None => {
                            return Err(Diagnostic::ty(
                                format!(
                                    "array elements must have the same type: expected {}, found {}",
                                    elem, t
                                ),
                                item.span,
                            ))
                        }
                    };
                }
                Ok(Type::array(elem))
            }
            ExprKind::Index(base, index) => {
                let bt = self.expr(base)?;
                let it = self.expr(index)?;
                let elem = match bt {
                    Type::Array(elem) => *elem,
                    other => {
                        return Err(Diagnostic::ty(
                            format!("cannot index into {}", other),
                            base.span,
                        ))
                    }
                };
                if it != Type::Int {
                    return Err(Diagnostic::ty(
                        format!("array index must be int, found {}", it),
                        index.span,
                    ));
                }
                Ok(elem)
            }
            ExprKind::Unary(op, operand) => {
                let t = self.expr(operand)?;
                let ok = match op {
                    UnOp::Neg => t.is_numeric(),
                    UnOp::Not => t == Type::Bool,
                };
                if !ok {
                    let sym = if *op == UnOp::Neg { "-" } else { "!" };
                    return Err(Diagnostic::ty(
                        format!("operator {} not supported for {}", sym, t),
                        e.span,
                    ));
                }
                Ok(t)
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let lt = self.expr(lhs)?;
                let rt = self.expr(rhs)?;
                self.binary(*op, &lt, &rt, e.span)
            }
            ExprKind::Call(name, name_span, args) => self.call(name, *name_span, args, e.span),
        }
    }

    fn binary(&self, op: BinOp, lt: &Type, rt: &Type, span: Span) -> CResult<Type> {
        let unsupported = || {
            Diagnostic::ty(
                format!(
                    "operator {} not supported for {} and {}",
                    op.symbol(),
                    lt,
                    rt
                ),
                span,
            )
        };
        match op {
            BinOp::Add => {
                if lt == rt && (lt.is_numeric() || *lt == Type::Str) {
                    Ok(lt.clone())
                } else {
                    Err(unsupported())
                }
            }
            BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod => {
                if lt == rt && lt.is_numeric() {
                    Ok(lt.clone())
                } else {
                    Err(unsupported())
                }
            }
            BinOp::Eq | BinOp::Ne => {
                if compatible(lt, rt) {
                    Ok(Type::Bool)
                } else {
                    Err(Diagnostic::ty(
                        format!("cannot compare {} and {}", lt, rt),
                        span,
                    ))
                }
            }
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                if lt == rt && lt.is_ordered() {
                    Ok(Type::Bool)
                } else {
                    Err(unsupported())
                }
            }
            BinOp::And | BinOp::Or => {
                if *lt == Type::Bool && *rt == Type::Bool {
                    Ok(Type::Bool)
                } else {
                    Err(unsupported())
                }
            }
        }
    }

    fn call(&mut self, name: &str, name_span: Span, args: &[Expr], span: Span) -> CResult<Type> {
        let mut arg_types = Vec::with_capacity(args.len());
        for a in args {
            arg_types.push(self.expr(a)?);
        }
        let arity_error = |expected: usize| {
            Diagnostic::ty(
                format!(
                    "function '{}' expects {} argument{}, found {}",
                    name,
                    expected,
                    if expected == 1 { "" } else { "s" },
                    args.len()
                ),
                span,
            )
        };
        if let Some(b) = Builtin::from_name(name) {
            if args.len() != b.arity() {
                return Err(arity_error(b.arity()));
            }
            return match b {
                Builtin::Print => Ok(Type::Unit),
                Builtin::Str => Ok(Type::Str),
                Builtin::Len => match &arg_types[0] {
                    Type::Array(_) | Type::Str => Ok(Type::Int),
                    other => Err(Diagnostic::ty(
                        format!("len expects an array or str, found {}", other),
                        args[0].span,
                    )),
                },
                Builtin::Push => {
                    let Type::Array(elem) = &arg_types[0] else {
                        return Err(Diagnostic::ty(
                            format!("push expects an array, found {}", arg_types[0]),
                            args[0].span,
                        ));
                    };
                    match join(elem, &arg_types[1]) {
                        Some(j) => Ok(Type::array(j)),
                        None => Err(mismatch(elem, &arg_types[1], args[1].span)),
                    }
                }
            };
        }
        let Some(sig) = self.functions.get(name).cloned() else {
            return Err(Diagnostic::ty(
                format!("undefined function '{}'", name),
                name_span,
            ));
        };
        if args.len() != sig.params.len() {
            return Err(arity_error(sig.params.len()));
        }
        for ((param, actual), arg) in sig.params.iter().zip(&arg_types).zip(args) {
            if !compatible(param, actual) {
                return Err(mismatch(param, actual, arg.span));
            }
        }
        Ok(sig.ret)
    }
}
