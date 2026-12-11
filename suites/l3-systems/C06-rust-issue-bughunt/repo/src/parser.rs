//! Turning lexed segments into a [`Template`].

use crate::ast::{Expr, MacroDef, Node, Template};
use crate::error::{Error, Result};
use crate::expr::{ExprParser, PResult, SyntaxError, Tok};
use crate::lexer::{lex, LexOptions, SegKind, Segment};
use crate::source::LineIndex;
use std::collections::HashMap;
use std::rc::Rc;

/// Parse `source` as the template called `name`.
pub fn parse_template(name: &str, source: &str, opts: &LexOptions, autoescape: bool) -> Result<Template> {
    let lines = LineIndex::new(source);
    let locate = |e: SyntaxError| {
        let (l, c) = lines.locate(source, e.offset);
        Error::syntax(e.message).locate(name, l, c)
    };
    let segs = lex(source, opts).map_err(|(e, off)| {
        let (l, c) = lines.locate(source, off);
        e.locate(name, l, c)
    })?;
    let mut p = Parser { segs, pos: 0, blocks: HashMap::new(), macros: HashMap::new(), extends: None };
    let nodes = p.parse_root().map_err(locate)?;
    Ok(Template {
        name: name.to_string(),
        source: source.to_string(),
        nodes,
        extends: p.extends,
        blocks: p.blocks,
        macros: p.macros,
        lines,
        autoescape,
    })
}

/// A statement tag that ended a body, with the parser positioned after the
/// keyword so the caller can read the rest of the tag.
struct EndTag {
    keyword: String,
    rest: ExprParser,
    offset: usize,
}

struct Parser {
    segs: Vec<Segment>,
    pos: usize,
    blocks: HashMap<String, Rc<Vec<Node>>>,
    macros: HashMap<String, Rc<MacroDef>>,
    extends: Option<(Expr, usize)>,
}

impl Parser {
    fn parse_root(&mut self) -> PResult<Vec<Node>> {
        let (nodes, end) = self.parse_body(&[])?;
        if let Some(end) = end {
            return Err(SyntaxError::new(format!("unexpected '{}'", end.keyword), end.offset));
        }
        Ok(nodes)
    }

    /// Parse nodes until a statement whose keyword is in `stops`, or end of
    /// input (returned as `None`).
    fn parse_body(&mut self, stops: &[&str]) -> PResult<(Vec<Node>, Option<EndTag>)> {
        let mut nodes = Vec::new();
        while self.pos < self.segs.len() {
            let seg = self.segs[self.pos].clone();
            self.pos += 1;
            match seg.kind {
                SegKind::Text => {
                    if !seg.content.is_empty() {
                        nodes.push(Node::Text(seg.content));
                    }
                }
                SegKind::Comment => {}
                SegKind::Var => {
                    let mut p = ExprParser::from_source(&seg.content, seg.offset)?;
                    if p.at_end() {
                        return Err(SyntaxError::new("empty expression", seg.offset));
                    }
                    let e = p.parse_expr()?;
                    p.expect_end()?;
                    nodes.push(Node::Output(e, seg.offset));
                }
                SegKind::Block => {
                    let mut p = ExprParser::from_source(&seg.content, seg.offset)?;
                    let kw_off = p.offset();
                    let keyword = match p.peek().clone() {
                        Tok::Ident(k) => k,
                        _ => return Err(SyntaxError::new("expected a statement keyword", seg.offset)),
                    };
                    p.advance();
                    if stops.contains(&keyword.as_str()) {
                        return Ok((nodes, Some(EndTag { keyword, rest: p, offset: kw_off })));
                    }
                    if let Some(node) = self.statement(&keyword, p, kw_off)? {
                        nodes.push(node);
                    }
                }
            }
        }
        Ok((nodes, None))
    }

    /// Parse a body that must be terminated by one of `stops`.
    fn parse_until(&mut self, stops: &[&str], opener: &str, open_off: usize) -> PResult<(Vec<Node>, EndTag)> {
        let (nodes, end) = self.parse_body(stops)?;
        match end {
            Some(end) => Ok((nodes, end)),
            None => Err(SyntaxError::new(
                format!("unclosed '{}' block; expected '{}'", opener, stops[stops.len() - 1]),
                open_off,
            )),
        }
    }

    fn statement(&mut self, keyword: &str, mut p: ExprParser, off: usize) -> PResult<Option<Node>> {
        match keyword {
            "if" => self.parse_if(p, off).map(Some),
            "for" => self.parse_for(p, off).map(Some),
            "set" => self.parse_set(p, off).map(Some),
            "include" => {
                let target = p.parse_expr()?;
                let mut ignore_missing = false;
                let mut with_context = true;
                loop {
                    if p.eat_kw("ignore") {
                        p.expect_kw("missing")?;
                        ignore_missing = true;
                    } else if p.eat_kw("with") {
                        p.expect_kw("context")?;
                        with_context = true;
                    } else if p.eat_kw("without") {
                        p.expect_kw("context")?;
                        with_context = false;
                    } else {
                        break;
                    }
                }
                p.expect_end()?;
                Ok(Some(Node::Include { target, ignore_missing, with_context, offset: off }))
            }
            "extends" => {
                if self.extends.is_some() {
                    return Err(SyntaxError::new("template extends more than once", off));
                }
                let target = p.parse_expr()?;
                p.expect_end()?;
                self.extends = Some((target, off));
                Ok(None)
            }
            "block" => {
                let name = p.expect_ident()?;
                p.expect_end()?;
                let (body, mut end) = self.parse_until(&["endblock"], "block", off)?;
                if let Tok::Ident(n) = end.rest.peek().clone() {
                    if n != name {
                        return Err(SyntaxError::new(
                            format!("'endblock {}' does not match 'block {}'", n, name),
                            end.rest.offset(),
                        ));
                    }
                    end.rest.advance();
                }
                end.rest.expect_end()?;
                if self.blocks.contains_key(&name) {
                    return Err(SyntaxError::new(format!("block '{}' defined twice", name), off));
                }
                self.blocks.insert(name.clone(), Rc::new(body));
                Ok(Some(Node::Block { name, offset: off }))
            }
            "macro" => {
                let name = p.expect_ident()?;
                p.expect_op("(")?;
                let mut params = Vec::new();
                if !p.eat_op(")") {
                    loop {
                        let pname = p.expect_ident()?;
                        let default = if p.eat_op("=") { Some(p.parse_expr()?) } else { None };
                        if default.is_none() && params.iter().any(|(_, d): &(String, Option<Expr>)| d.is_some()) {
                            return Err(SyntaxError::new("non-default parameter follows default parameter", off));
                        }
                        params.push((pname, default));
                        if p.eat_op(")") {
                            break;
                        }
                        p.expect_op(",")?;
                    }
                }
                p.expect_end()?;
                let (body, mut end) = self.parse_until(&["endmacro"], "macro", off)?;
                end.rest.eat_kw(&name);
                end.rest.expect_end()?;
                self.macros.insert(name.clone(), Rc::new(MacroDef { name, params, body, offset: off }));
                Ok(None)
            }
            "import" => {
                let target = p.parse_or()?;
                p.expect_kw("as")?;
                let alias = p.expect_ident()?;
                p.expect_end()?;
                Ok(Some(Node::Import { target, alias, offset: off }))
            }
            "from" => {
                let target = p.parse_or()?;
                p.expect_kw("import")?;
                let mut names = Vec::new();
                loop {
                    let n = p.expect_ident()?;
                    let alias = if p.eat_kw("as") { p.expect_ident()? } else { n.clone() };
                    names.push((n, alias));
                    if !p.eat_op(",") {
                        break;
                    }
                }
                p.expect_end()?;
                Ok(Some(Node::FromImport { target, names, offset: off }))
            }
            "filter" => {
                let mut filters = Vec::new();
                loop {
                    let foff = p.offset();
                    let name = p.expect_ident()?;
                    let mut args = Vec::new();
                    if p.eat_op("(") && !p.eat_op(")") {
                        loop {
                            args.push(p.parse_expr()?);
                            if p.eat_op(")") {
                                break;
                            }
                            p.expect_op(",")?;
                        }
                    }
                    filters.push((name, args, foff));
                    if !p.eat_op("|") {
                        break;
                    }
                }
                p.expect_end()?;
                let (body, mut end) = self.parse_until(&["endfilter"], "filter", off)?;
                end.rest.expect_end()?;
                Ok(Some(Node::FilterBlock { filters, body }))
            }
            "autoescape" => {
                let enabled = if p.eat_kw("true") || p.eat_kw("True") {
                    true
                } else if p.eat_kw("false") || p.eat_kw("False") {
                    false
                } else {
                    return Err(p.unexpected("'true' or 'false'"));
                };
                p.expect_end()?;
                let (body, mut end) = self.parse_until(&["endautoescape"], "autoescape", off)?;
                end.rest.expect_end()?;
                Ok(Some(Node::Autoescape { enabled, body }))
            }
            "elif" | "else" | "endif" | "endfor" | "endblock" | "endmacro" | "endset" | "endfilter"
            | "endautoescape" | "endraw" => Err(SyntaxError::new(format!("unexpected '{}'", keyword), off)),
            other => Err(SyntaxError::new(format!("unknown statement '{}'", other), off)),
        }
    }

    fn parse_if(&mut self, mut p: ExprParser, off: usize) -> PResult<Node> {
        let mut branches = Vec::new();
        let mut cond = p.parse_expr()?;
        p.expect_end()?;
        loop {
            let (body, mut end) = self.parse_until(&["elif", "else", "endif"], "if", off)?;
            branches.push((cond, body));
            match end.keyword.as_str() {
                "elif" => {
                    cond = end.rest.parse_expr()?;
                    end.rest.expect_end()?;
                }
                "else" => {
                    end.rest.expect_end()?;
                    let (otherwise, mut fin) = self.parse_until(&["endif"], "if", off)?;
                    fin.rest.expect_end()?;
                    return Ok(Node::If { branches, otherwise });
                }
                _ => {
                    end.rest.expect_end()?;
                    return Ok(Node::If { branches, otherwise: Vec::new() });
                }
            }
        }
    }

    fn parse_for(&mut self, mut p: ExprParser, off: usize) -> PResult<Node> {
        let mut targets = vec![p.expect_ident()?];
        while p.eat_op(",") {
            targets.push(p.expect_ident()?);
        }
        if targets.len() > 2 {
            return Err(SyntaxError::new("for loops unpack at most two names", off));
        }
        p.expect_kw("in")?;
        let iter = p.parse_or()?;
        let filter = if p.eat_kw("if") { Some(p.parse_or()?) } else { None };
        p.expect_end()?;
        let (body, mut end) = self.parse_until(&["else", "endfor"], "for", off)?;
        end.rest.expect_end()?;
        let otherwise = if end.keyword == "else" {
            let (otherwise, mut fin) = self.parse_until(&["endfor"], "for", off)?;
            fin.rest.expect_end()?;
            otherwise
        } else {
            Vec::new()
        };
        Ok(Node::For { targets, iter, filter, body, otherwise, offset: off })
    }

    fn parse_set(&mut self, mut p: ExprParser, off: usize) -> PResult<Node> {
        let name = p.expect_ident()?;
        if p.eat_op("=") {
            let value = p.parse_expr()?;
            p.expect_end()?;
            return Ok(Node::Set { name, value });
        }
        p.expect_end()?;
        let (body, mut end) = self.parse_until(&["endset"], "set", off)?;
        end.rest.expect_end()?;
        Ok(Node::SetBlock { name, body })
    }
}
