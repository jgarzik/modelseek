//! Syntax tree for parsed templates.

use crate::source::LineIndex;
use crate::value::Value;
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Not,
    Neg,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    In,
    NotIn,
    Add,
    Sub,
    Mul,
    Div,
    FloorDiv,
    Mod,
    Concat,
}

/// An expression.  `usize` fields are byte offsets into the source of the
/// template the expression belongs to, used for error locations.
#[derive(Debug, Clone)]
pub enum Expr {
    Lit(Value),
    Var(String, usize),
    Attr(Box<Expr>, String, usize),
    Index(Box<Expr>, Box<Expr>, usize),
    Filter { expr: Box<Expr>, name: String, args: Vec<Expr>, offset: usize },
    Test { expr: Box<Expr>, name: String, args: Vec<Expr>, negated: bool, offset: usize },
    Unary(UnOp, Box<Expr>, usize),
    Binary(BinOp, Box<Expr>, Box<Expr>, usize),
    Cond { cond: Box<Expr>, then: Box<Expr>, otherwise: Option<Box<Expr>> },
    List(Vec<Expr>),
    Map(Vec<(Expr, Expr)>),
    Call { callee: Box<Expr>, args: Vec<Expr>, kwargs: Vec<(String, Expr)>, offset: usize },
}

impl Expr {
    /// Best-effort source offset of the expression.
    pub fn offset(&self) -> Option<usize> {
        match self {
            Expr::Lit(_) | Expr::List(_) | Expr::Map(_) => None,
            Expr::Var(_, o) | Expr::Attr(_, _, o) | Expr::Index(_, _, o) => Some(*o),
            Expr::Filter { offset, .. } | Expr::Test { offset, .. } | Expr::Call { offset, .. } => Some(*offset),
            Expr::Unary(_, _, o) | Expr::Binary(_, _, _, o) => Some(*o),
            Expr::Cond { cond, .. } => cond.offset(),
        }
    }
}

/// A macro definition: `{% macro name(a, b=1) %}…{% endmacro %}`.
#[derive(Debug, Clone)]
pub struct MacroDef {
    pub name: String,
    pub params: Vec<(String, Option<Expr>)>,
    pub body: Vec<Node>,
    pub offset: usize,
}

/// A template statement or chunk of output.
#[derive(Debug, Clone)]
pub enum Node {
    Text(String),
    Output(Expr, usize),
    If {
        branches: Vec<(Expr, Vec<Node>)>,
        otherwise: Vec<Node>,
    },
    For {
        targets: Vec<String>,
        iter: Expr,
        filter: Option<Expr>,
        body: Vec<Node>,
        otherwise: Vec<Node>,
        offset: usize,
    },
    Set {
        name: String,
        value: Expr,
    },
    SetBlock {
        name: String,
        body: Vec<Node>,
    },
    Include {
        target: Expr,
        ignore_missing: bool,
        with_context: bool,
        offset: usize,
    },
    /// Placeholder for a named block; bodies live in `Template::blocks`.
    Block {
        name: String,
        offset: usize,
    },
    Import {
        target: Expr,
        alias: String,
        offset: usize,
    },
    FromImport {
        target: Expr,
        names: Vec<(String, String)>,
        offset: usize,
    },
    FilterBlock {
        filters: Vec<(String, Vec<Expr>, usize)>,
        body: Vec<Node>,
    },
    Autoescape {
        enabled: bool,
        body: Vec<Node>,
    },
}

/// A parsed template.
#[derive(Debug)]
pub struct Template {
    /// Canonical (resolved, normalized) name of the template.
    pub name: String,
    pub source: String,
    pub nodes: Vec<Node>,
    /// `{% extends expr %}` target, if any.
    pub extends: Option<(Expr, usize)>,
    pub blocks: HashMap<String, Rc<Vec<Node>>>,
    pub macros: HashMap<String, Rc<MacroDef>>,
    pub lines: LineIndex,
    /// Whether output of this template is HTML-escaped by default.
    pub autoescape: bool,
}

impl Template {
    /// Line/column for a byte offset in this template.
    pub fn locate(&self, offset: usize) -> (usize, usize) {
        self.lines.locate(&self.source, offset)
    }

    /// `name:line` for include traces.
    pub fn frame(&self, offset: usize) -> String {
        format!("{}:{}", self.name, self.locate(offset).0)
    }
}
