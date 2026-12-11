//! Recursive-descent / precedence-climbing parser.

use crate::ast::*;
use crate::lexer::{describe, Tok, Token};
use crate::span::{Diagnostic, Span};
use crate::types::Type;

pub struct Parser<'t> {
    tokens: &'t [Token],
    pos: usize,
}

type PResult<T> = Result<T, Diagnostic>;

/// Parse a whole program.
pub fn parse(tokens: &[Token]) -> PResult<Program> {
    let mut p = Parser { tokens, pos: 0 };
    let mut stmts = Vec::new();
    while !p.at(&Tok::Eof) {
        stmts.push(p.statement(true)?);
    }
    Ok(Program { stmts })
}

/// Parse a single expression that must span all the tokens.
pub fn parse_expr(tokens: &[Token]) -> PResult<Expr> {
    let mut p = Parser { tokens, pos: 0 };
    let e = p.expr()?;
    if !p.at(&Tok::Eof) {
        return Err(p.unexpected("end of input"));
    }
    Ok(e)
}

impl<'t> Parser<'t> {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn peek_tok(&self) -> &Tok {
        &self.peek().tok
    }

    fn at(&self, tok: &Tok) -> bool {
        self.peek_tok() == tok
    }

    fn advance(&mut self) -> Token {
        let t = self.peek().clone();
        if self.pos < self.tokens.len() - 1 {
            self.pos += 1;
        }
        t
    }

    fn prev_span(&self) -> Span {
        if self.pos == 0 {
            Span::default()
        } else {
            self.tokens[self.pos - 1].span
        }
    }

    fn eat(&mut self, tok: &Tok) -> bool {
        if self.at(tok) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn unexpected(&self, expected: &str) -> Diagnostic {
        let t = self.peek();
        Diagnostic::parse(
            format!("expected {}, found {}", expected, describe(&t.tok)),
            t.span,
        )
    }

    fn expect(&mut self, tok: &Tok) -> PResult<Token> {
        if self.at(tok) {
            Ok(self.advance())
        } else {
            Err(self.unexpected(&describe(tok)))
        }
    }

    fn ident(&mut self) -> PResult<(String, Span)> {
        match self.peek_tok().clone() {
            Tok::Ident(name) => {
                let t = self.advance();
                Ok((name, t.span))
            }
            _ => Err(self.unexpected("identifier")),
        }
    }

    // ----- statements -------------------------------------------------

    fn statement(&mut self, top_level: bool) -> PResult<Stmt> {
        let start = self.peek().span;
        match self.peek_tok() {
            Tok::Let | Tok::Var => self.let_stmt(),
            Tok::Fn => {
                if !top_level {
                    return Err(Diagnostic::parse(
                        "functions may only be declared at top level",
                        start,
                    ));
                }
                self.fn_decl()
            }
            Tok::If => self.if_stmt(),
            Tok::While => {
                self.advance();
                let cond = self.expr()?;
                let body = self.block()?;
                let span = start.to(body.span);
                Ok(Stmt {
                    kind: StmtKind::While { cond, body },
                    span,
                })
            }
            Tok::Break | Tok::Continue => {
                let is_break = self.at(&Tok::Break);
                self.advance();
                self.expect(&Tok::Semi)?;
                let kind = if is_break {
                    StmtKind::Break
                } else {
                    StmtKind::Continue
                };
                Ok(Stmt {
                    kind,
                    span: start.to(self.prev_span()),
                })
            }
            Tok::Return => {
                self.advance();
                let value = if self.at(&Tok::Semi) {
                    None
                } else {
                    Some(self.expr()?)
                };
                self.expect(&Tok::Semi)?;
                Ok(Stmt {
                    kind: StmtKind::Return(value),
                    span: start.to(self.prev_span()),
                })
            }
            Tok::LBrace => {
                let block = self.block()?;
                let span = block.span;
                Ok(Stmt {
                    kind: StmtKind::Block(block),
                    span,
                })
            }
            _ => {
                let e = self.expr()?;
                if self.eat(&Tok::Assign) {
                    let (name, name_span) = match &e.kind {
                        ExprKind::Var(name) => (name.clone(), e.span),
                        _ => return Err(Diagnostic::parse("invalid assignment target", e.span)),
                    };
                    let value = self.expr()?;
                    self.expect(&Tok::Semi)?;
                    return Ok(Stmt {
                        kind: StmtKind::Assign {
                            name,
                            name_span,
                            value,
                        },
                        span: start.to(self.prev_span()),
                    });
                }
                self.expect(&Tok::Semi)?;
                Ok(Stmt {
                    kind: StmtKind::Expr(e),
                    span: start.to(self.prev_span()),
                })
            }
        }
    }

    fn let_stmt(&mut self) -> PResult<Stmt> {
        let start = self.advance();
        let mutable = start.tok == Tok::Var;
        let (name, name_span) = self.ident()?;
        let ty = if self.eat(&Tok::Colon) {
            Some(self.type_expr()?)
        } else {
            None
        };
        self.expect(&Tok::Assign)?;
        let init = self.expr()?;
        self.expect(&Tok::Semi)?;
        Ok(Stmt {
            kind: StmtKind::Let {
                mutable,
                name,
                name_span,
                ty,
                init,
            },
            span: start.span.to(self.prev_span()),
        })
    }

    fn fn_decl(&mut self) -> PResult<Stmt> {
        let start = self.advance().span;
        let (name, name_span) = self.ident()?;
        self.expect(&Tok::LParen)?;
        let mut params = Vec::new();
        while !self.at(&Tok::RParen) {
            let (pname, pspan) = self.ident()?;
            self.expect(&Tok::Colon)?;
            let ty = self.type_expr()?;
            params.push(Param {
                name: pname,
                name_span: pspan,
                ty,
            });
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RParen)?;
        let ret = if self.eat(&Tok::Arrow) {
            Some(self.type_expr()?)
        } else {
            None
        };
        let body = self.block()?;
        let span = start.to(body.span);
        Ok(Stmt {
            kind: StmtKind::Fn(FnDecl {
                name,
                name_span,
                params,
                ret,
                body,
            }),
            span,
        })
    }

    fn if_stmt(&mut self) -> PResult<Stmt> {
        let start = self.advance().span;
        let cond = self.expr()?;
        let then_block = self.block()?;
        let mut span = start.to(then_block.span);
        let else_branch = if self.eat(&Tok::Else) {
            if self.at(&Tok::If) {
                let nested = self.if_stmt()?;
                span = span.to(nested.span);
                Some(Else::If(Box::new(nested)))
            } else {
                let b = self.block()?;
                span = span.to(b.span);
                Some(Else::Block(b))
            }
        } else {
            None
        };
        Ok(Stmt {
            kind: StmtKind::If {
                cond,
                then_block,
                else_branch,
            },
            span,
        })
    }

    fn block(&mut self) -> PResult<Block> {
        let start = self.expect(&Tok::LBrace)?.span;
        let mut stmts = Vec::new();
        while !self.at(&Tok::RBrace) {
            if self.at(&Tok::Eof) {
                return Err(self.unexpected("'}'"));
            }
            stmts.push(self.statement(false)?);
        }
        let end = self.advance().span;
        Ok(Block {
            stmts,
            span: start.to(end),
        })
    }

    // ----- types --------------------------------------------------------

    fn type_expr(&mut self) -> PResult<TypeExpr> {
        let start = self.peek().span;
        if self.eat(&Tok::LBracket) {
            let inner = self.type_expr()?;
            let end = self.expect(&Tok::RBracket)?.span;
            return Ok(TypeExpr {
                ty: Type::array(inner.ty),
                span: start.to(end),
            });
        }
        let (name, span) = match self.peek_tok() {
            Tok::Ident(_) => self.ident()?,
            _ => return Err(self.unexpected("type")),
        };
        let ty = match name.as_str() {
            "int" => Type::Int,
            "float" => Type::Float,
            "bool" => Type::Bool,
            "str" => Type::Str,
            "unit" => Type::Unit,
            _ => return Err(Diagnostic::parse(format!("unknown type '{}'", name), span)),
        };
        Ok(TypeExpr { ty, span })
    }

    // ----- expressions --------------------------------------------------

    pub fn expr(&mut self) -> PResult<Expr> {
        self.binary(1)
    }

    fn binop(tok: &Tok) -> Option<BinOp> {
        Some(match tok {
            Tok::OrOr => BinOp::Or,
            Tok::AndAnd => BinOp::And,
            Tok::EqEq => BinOp::Eq,
            Tok::BangEq => BinOp::Ne,
            Tok::Lt => BinOp::Lt,
            Tok::Le => BinOp::Le,
            Tok::Gt => BinOp::Gt,
            Tok::Ge => BinOp::Ge,
            Tok::Plus => BinOp::Add,
            Tok::Minus => BinOp::Sub,
            Tok::Star => BinOp::Mul,
            Tok::Slash => BinOp::Div,
            Tok::Percent => BinOp::Mod,
            _ => return None,
        })
    }

    fn binary(&mut self, min_prec: u8) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        while let Some(op) = Self::binop(self.peek_tok()) {
            let prec = op.precedence();
            if prec < min_prec {
                break;
            }
            self.advance();
            let rhs = self.binary(prec + 1)?;
            let span = lhs.span.to(rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary(op, Box::new(lhs), Box::new(rhs)),
                span,
            };
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> PResult<Expr> {
        let start = self.peek().span;
        let op = match self.peek_tok() {
            Tok::Minus => UnOp::Neg,
            Tok::Bang => UnOp::Not,
            _ => return self.postfix(),
        };
        self.advance();
        let operand = self.unary()?;
        let span = start.to(operand.span);
        Ok(Expr {
            kind: ExprKind::Unary(op, Box::new(operand)),
            span,
        })
    }

    fn postfix(&mut self) -> PResult<Expr> {
        let mut e = self.primary()?;
        loop {
            match self.peek_tok() {
                Tok::LBracket => {
                    self.advance();
                    let index = self.expr()?;
                    let end = self.expect(&Tok::RBracket)?.span;
                    let span = e.span.to(end);
                    e = Expr {
                        kind: ExprKind::Index(Box::new(e), Box::new(index)),
                        span,
                    };
                }
                Tok::LParen => {
                    return Err(Diagnostic::parse(
                        "only named functions can be called",
                        self.peek().span,
                    ));
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn comma_list(&mut self, close: &Tok) -> PResult<Vec<Expr>> {
        let mut items = Vec::new();
        while !self.at(close) {
            items.push(self.expr()?);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        Ok(items)
    }

    fn primary(&mut self) -> PResult<Expr> {
        let t = self.peek().clone();
        let kind = match t.tok {
            Tok::Int(n) => ExprKind::Int(n),
            Tok::Float(f) => ExprKind::Float(f),
            Tok::Str(s) => ExprKind::Str(s),
            Tok::True => ExprKind::Bool(true),
            Tok::False => ExprKind::Bool(false),
            Tok::Ident(name) => {
                self.advance();
                if self.eat(&Tok::LParen) {
                    let args = self.comma_list(&Tok::RParen)?;
                    let end = self.expect(&Tok::RParen)?.span;
                    return Ok(Expr {
                        kind: ExprKind::Call(name, t.span, args),
                        span: t.span.to(end),
                    });
                }
                return Ok(Expr {
                    kind: ExprKind::Var(name),
                    span: t.span,
                });
            }
            Tok::LBracket => {
                self.advance();
                let items = self.comma_list(&Tok::RBracket)?;
                let end = self.expect(&Tok::RBracket)?.span;
                return Ok(Expr {
                    kind: ExprKind::Array(items),
                    span: t.span.to(end),
                });
            }
            Tok::LParen => {
                self.advance();
                let inner = self.expr()?;
                let end = self.expect(&Tok::RParen)?.span;
                // Parentheses only group; the inner node keeps its kind but
                // its span grows to include the parentheses.
                return Ok(Expr {
                    kind: inner.kind,
                    span: t.span.to(end),
                });
            }
            _ => return Err(self.unexpected("expression")),
        };
        self.advance();
        Ok(Expr { kind, span: t.span })
    }
}
