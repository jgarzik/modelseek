//! Canonical source formatter.
//!
//! Formatting rules:
//! * four-space indentation, one statement per line, comments are dropped;
//! * a blank line separates each top-level `fn` from its neighbours;
//! * parentheses are emitted only where precedence requires them;
//! * an empty block prints as `{}`.
//!
//! Formatting is idempotent, and re-parsing the output yields the same tree
//! (modulo spans).

use crate::ast::*;
use crate::value::{format_float, quote};

pub fn format_program(program: &Program) -> String {
    let mut p = Printer { out: String::new() };
    for (i, stmt) in program.stmts.iter().enumerate() {
        let is_fn = matches!(stmt.kind, StmtKind::Fn(_));
        let prev_fn = i > 0 && matches!(program.stmts[i - 1].kind, StmtKind::Fn(_));
        if i > 0 && (is_fn || prev_fn) {
            p.out.push('\n');
        }
        p.stmt(stmt, 0);
    }
    p.out
}

pub fn format_expr(e: &Expr) -> String {
    let mut p = Printer { out: String::new() };
    p.expr(e);
    p.out
}

struct Printer {
    out: String,
}

impl Printer {
    fn indent(&mut self, level: usize) {
        for _ in 0..level {
            self.out.push_str("    ");
        }
    }

    fn line(&mut self, level: usize, text: &str) {
        self.indent(level);
        self.out.push_str(text);
        self.out.push('\n');
    }

    /// Print `{ ... }` starting at the current position (the caller has
    /// already written whatever precedes the brace on this line).
    fn block_body(&mut self, block: &Block, level: usize) {
        if block.stmts.is_empty() {
            self.out.push_str("{}");
            return;
        }
        self.out.push_str("{\n");
        for s in &block.stmts {
            self.stmt(s, level + 1);
        }
        self.indent(level);
        self.out.push('}');
    }

    fn stmt(&mut self, stmt: &Stmt, level: usize) {
        match &stmt.kind {
            StmtKind::Let {
                mutable,
                name,
                ty,
                init,
                ..
            } => {
                self.indent(level);
                self.out.push_str(if *mutable { "var " } else { "let " });
                self.out.push_str(name);
                if let Some(t) = ty {
                    self.out.push_str(": ");
                    self.out.push_str(&t.ty.to_string());
                }
                self.out.push_str(" = ");
                self.expr(init);
                self.out.push_str(";\n");
            }
            StmtKind::Assign { name, value, .. } => {
                self.indent(level);
                self.out.push_str(name);
                self.out.push_str(" = ");
                self.expr(value);
                self.out.push_str(";\n");
            }
            StmtKind::Expr(e) => {
                self.indent(level);
                self.expr(e);
                self.out.push_str(";\n");
            }
            StmtKind::If { .. } => {
                self.indent(level);
                self.if_chain(stmt, level);
                self.out.push('\n');
            }
            StmtKind::While { cond, body } => {
                self.indent(level);
                self.out.push_str("while ");
                self.expr(cond);
                self.out.push(' ');
                self.block_body(body, level);
                self.out.push('\n');
            }
            StmtKind::Break => self.line(level, "break;"),
            StmtKind::Continue => self.line(level, "continue;"),
            StmtKind::Return(None) => self.line(level, "return;"),
            StmtKind::Return(Some(e)) => {
                self.indent(level);
                self.out.push_str("return ");
                self.expr(e);
                self.out.push_str(";\n");
            }
            StmtKind::Block(b) => {
                self.indent(level);
                self.block_body(b, level);
                self.out.push('\n');
            }
            StmtKind::Fn(f) => {
                self.indent(level);
                self.out.push_str("fn ");
                self.out.push_str(&f.name);
                self.out.push('(');
                for (i, p) in f.params.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.out.push_str(&p.name);
                    self.out.push_str(": ");
                    self.out.push_str(&p.ty.ty.to_string());
                }
                self.out.push(')');
                if let Some(r) = &f.ret {
                    self.out.push_str(" -> ");
                    self.out.push_str(&r.ty.to_string());
                }
                self.out.push(' ');
                self.block_body(&f.body, level);
                self.out.push('\n');
            }
        }
    }

    /// Print an `if` statement (without leading indentation or trailing
    /// newline), folding `else { if ... }` chains into `else if`.
    fn if_chain(&mut self, stmt: &Stmt, level: usize) {
        let StmtKind::If {
            cond,
            then_block,
            else_branch,
        } = &stmt.kind
        else {
            unreachable!("if_chain on non-if");
        };
        self.out.push_str("if ");
        self.expr(cond);
        self.out.push(' ');
        self.block_body(then_block, level);
        match else_branch {
            None => {}
            Some(Else::Block(b)) => {
                self.out.push_str(" else ");
                self.block_body(b, level);
            }
            Some(Else::If(nested)) => {
                self.out.push_str(" else ");
                self.if_chain(nested, level);
            }
        }
    }

    fn expr_prec(&mut self, e: &Expr, min_prec: u8) {
        if e.precedence() < min_prec {
            self.out.push('(');
            self.expr(e);
            self.out.push(')');
        } else {
            self.expr(e);
        }
    }

    fn list(&mut self, items: &[Expr]) {
        for (i, item) in items.iter().enumerate() {
            if i > 0 {
                self.out.push_str(", ");
            }
            self.expr(item);
        }
    }

    fn expr(&mut self, e: &Expr) {
        match &e.kind {
            ExprKind::Int(n) => self.out.push_str(&n.to_string()),
            ExprKind::Float(f) => self.out.push_str(&format_float(*f)),
            ExprKind::Str(s) => self.out.push_str(&quote(s)),
            ExprKind::Bool(b) => self.out.push_str(if *b { "true" } else { "false" }),
            ExprKind::Var(name) => self.out.push_str(name),
            ExprKind::Array(items) => {
                self.out.push('[');
                self.list(items);
                self.out.push(']');
            }
            ExprKind::Index(base, index) => {
                self.expr_prec(base, POSTFIX_PREC);
                self.out.push('[');
                self.expr(index);
                self.out.push(']');
            }
            ExprKind::Unary(op, operand) => {
                self.out.push(if *op == UnOp::Neg { '-' } else { '!' });
                self.expr_prec(operand, UNARY_PREC);
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let prec = op.precedence();
                self.expr_prec(lhs, prec);
                self.out.push(' ');
                self.out.push_str(op.symbol());
                self.out.push(' ');
                self.expr_prec(rhs, prec + 1);
            }
            ExprKind::Call(name, _, args) => {
                self.out.push_str(name);
                self.out.push('(');
                self.list(args);
                self.out.push(')');
            }
        }
    }
}
