//! S-expression serializer for the AST (`tern dump`).
//!
//! One line per top-level statement. Forms:
//!
//! ```text
//! (let NAME [TYPE] EXPR)        (var NAME [TYPE] EXPR)
//! (assign NAME EXPR)            (expr EXPR)
//! (if COND BLOCK [ELSE])        (while COND BLOCK)
//! (break) (continue) (return) (return EXPR)
//! (block STMT...)
//! (fn NAME ((P TYPE)...) RET BLOCK)       ; RET is `unit` when omitted
//! EXPR: 42 2.5 "s" true NAME (array E...) (index E E) (neg E) (not E)
//!       (OP E E) (call NAME E...)
//! ```
//!
//! Types are written exactly as the checker displays them (`int`, `[str]`).
//! Spans are not included, so two programs that differ only in layout dump
//! identically.

use crate::ast::*;
use crate::value::{format_float, quote};

pub fn dump_program(program: &Program) -> String {
    let mut out = String::new();
    for stmt in &program.stmts {
        out.push_str(&dump_stmt(stmt));
        out.push('\n');
    }
    out
}

pub fn dump_block(block: &Block) -> String {
    let mut parts = vec!["block".to_string()];
    parts.extend(block.stmts.iter().map(dump_stmt));
    format!("({})", parts.join(" "))
}

pub fn dump_stmt(stmt: &Stmt) -> String {
    match &stmt.kind {
        StmtKind::Let {
            mutable,
            name,
            ty,
            init,
            ..
        } => {
            let kw = if *mutable { "var" } else { "let" };
            match ty {
                Some(t) => format!("({} {} {} {})", kw, name, t.ty, dump_expr(init)),
                None => format!("({} {} {})", kw, name, dump_expr(init)),
            }
        }
        StmtKind::Assign { name, value, .. } => format!("(assign {} {})", name, dump_expr(value)),
        StmtKind::Expr(e) => format!("(expr {})", dump_expr(e)),
        StmtKind::If {
            cond,
            then_block,
            else_branch,
        } => {
            let mut s = format!("(if {} {}", dump_expr(cond), dump_block(then_block));
            match else_branch {
                Some(Else::Block(b)) => {
                    s.push(' ');
                    s.push_str(&dump_block(b));
                }
                Some(Else::If(nested)) => {
                    s.push(' ');
                    s.push_str(&dump_stmt(nested));
                }
                None => {}
            }
            s.push(')');
            s
        }
        StmtKind::While { cond, body } => {
            format!("(while {} {})", dump_expr(cond), dump_block(body))
        }
        StmtKind::Break => "(break)".to_string(),
        StmtKind::Continue => "(continue)".to_string(),
        StmtKind::Return(None) => "(return)".to_string(),
        StmtKind::Return(Some(e)) => format!("(return {})", dump_expr(e)),
        StmtKind::Block(b) => dump_block(b),
        StmtKind::Fn(f) => {
            let params: Vec<String> = f
                .params
                .iter()
                .map(|p| format!("({} {})", p.name, p.ty.ty))
                .collect();
            let ret = f
                .ret
                .as_ref()
                .map(|t| t.ty.to_string())
                .unwrap_or_else(|| "unit".to_string());
            format!(
                "(fn {} ({}) {} {})",
                f.name,
                params.join(" "),
                ret,
                dump_block(&f.body)
            )
        }
    }
}

fn op_name(op: BinOp) -> &'static str {
    op.symbol()
}

fn form(head: &str, items: &[&Expr]) -> String {
    let mut s = String::from("(");
    s.push_str(head);
    for item in items {
        s.push(' ');
        s.push_str(&dump_expr(item));
    }
    s.push(')');
    s
}

pub fn dump_expr(e: &Expr) -> String {
    match &e.kind {
        ExprKind::Int(n) => n.to_string(),
        ExprKind::Float(f) => format_float(*f),
        ExprKind::Str(s) => quote(s),
        ExprKind::Bool(b) => b.to_string(),
        ExprKind::Var(name) => name.clone(),
        ExprKind::Array(items) => form("array", &items.iter().collect::<Vec<_>>()),
        ExprKind::Index(base, index) => form("index", &[base, index]),
        ExprKind::Unary(UnOp::Neg, x) => form("neg", &[x]),
        ExprKind::Unary(UnOp::Not, x) => form("not", &[x]),
        ExprKind::Binary(op, l, r) => form(op_name(*op), &[l, r]),
        ExprKind::Call(name, _, args) => {
            form(&format!("call {}", name), &args.iter().collect::<Vec<_>>())
        }
    }
}
