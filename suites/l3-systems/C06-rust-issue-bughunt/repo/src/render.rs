//! The tree-walking interpreter that produces output.

use crate::ast::{BinOp, Expr, MacroDef, Node, Template, UnOp};
use crate::engine::Engine;
use crate::error::{Error, ErrorKind, Result};
use crate::escape::{escape_html, escape_html_into};
use crate::filters::SAFE_PRESERVING;
use crate::loader::TemplateRef;
use crate::scope::Scopes;
use crate::value::Value;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

/// A macro together with the template that defines it.  The macro body
/// executes "inside" that template: relative includes and escaping follow
/// the defining template, not the caller.
#[derive(Clone)]
struct MacroRef {
    def: Rc<MacroDef>,
    template: Rc<Template>,
}

type Namespace = HashMap<String, MacroRef>;

/// State for one top-level render.
pub struct Renderer<'e> {
    engine: &'e Engine,
    scopes: Scopes,
    /// Templates whose nodes are currently executing; the last one is the
    /// "current" template used for relative names and error locations.
    cur: Vec<Rc<Template>>,
    /// Auto-escape state; the last entry is in effect.
    esc: Vec<bool>,
    /// Inheritance chain of the template being rendered, leaf first.
    chain: Vec<Rc<Template>>,
    /// Blocks being rendered: (name, index into `chain`), for `super()`.
    block_stack: Vec<(String, usize)>,
    /// Macros brought in with `{% from … import … %}`.
    imported: Namespace,
    /// Modules brought in with `{% import … as alias %}`.
    namespaces: HashMap<String, Namespace>,
    depth: usize,
}

impl<'e> Renderer<'e> {
    pub fn new(engine: &'e Engine, ctx: &Value) -> Self {
        Renderer {
            engine,
            scopes: Scopes::with_root(engine.globals(), ctx),
            cur: Vec::new(),
            esc: Vec::new(),
            chain: Vec::new(),
            block_stack: Vec::new(),
            imported: HashMap::new(),
            namespaces: HashMap::new(),
            depth: 0,
        }
    }

    /// Render `tmpl` as the top-level template.
    pub fn render_root(mut self, tmpl: Rc<Template>) -> Result<String> {
        let mut out = String::new();
        self.render_template(tmpl, &mut out)?;
        Ok(out)
    }

    /// Evaluate an expression with `tmpl` as the current template.
    pub fn eval_in(mut self, tmpl: Rc<Template>, e: &Expr) -> Result<Value> {
        self.push_template(tmpl);
        let r = self.eval(e);
        self.pop_template();
        r
    }

    // ----- bookkeeping ---------------------------------------------------

    fn push_template(&mut self, t: Rc<Template>) {
        self.esc.push(t.autoescape);
        self.cur.push(t);
    }

    fn pop_template(&mut self) {
        self.cur.pop();
        self.esc.pop();
    }

    fn current(&self) -> Rc<Template> {
        Rc::clone(self.cur.last().expect("no current template"))
    }

    fn current_name(&self) -> String {
        self.cur.last().map(|t| t.name.clone()).unwrap_or_default()
    }

    fn escaping(&self) -> bool {
        self.esc.last().copied().unwrap_or(false)
    }

    /// Attach the location of `offset` in the current template.
    fn loc(&self, e: Error, offset: usize) -> Error {
        match self.cur.last() {
            Some(t) => {
                let (l, c) = t.locate(offset);
                e.locate(&t.name, l, c)
            }
            None => e,
        }
    }

    fn enter(&mut self, what: &str) -> Result<()> {
        self.depth += 1;
        if self.depth > self.engine.config().max_depth {
            return Err(Error::recursion(format!(
                "maximum nesting depth ({}) exceeded while rendering {}",
                self.engine.config().max_depth,
                what
            )));
        }
        Ok(())
    }

    fn leave(&mut self) {
        self.depth -= 1;
    }

    // ----- templates, inheritance, blocks --------------------------------

    /// Render a template, following its `extends` chain.
    fn render_template(&mut self, tmpl: Rc<Template>, out: &mut String) -> Result<()> {
        let mut chain = vec![Rc::clone(&tmpl)];
        loop {
            let last = Rc::clone(chain.last().expect("chain is never empty"));
            let Some((target, off)) = &last.extends else { break };
            self.push_template(Rc::clone(&last));
            let name = self.eval(target).and_then(|v| match v.as_str() {
                Some(s) => Ok(s.to_string()),
                None => Err(Error::type_error(format!("extends target must be a string, got a {}", v.type_name()))),
            });
            let parent = name.and_then(|n| self.engine.load_ref(&TemplateRef::extends(&n, &last.name)));
            let parent = match parent {
                Ok(p) => p,
                Err(e) => {
                    let e = self.loc(e, *off);
                    self.pop_template();
                    return Err(e);
                }
            };
            self.pop_template();
            if chain.iter().any(|t| t.name == parent.name) {
                let (l, c) = last.locate(*off);
                return Err(
                    Error::recursion(format!("template '{}' extends itself", parent.name)).locate(&last.name, l, c)
                );
            }
            if chain.len() >= self.engine.config().max_depth {
                return Err(Error::recursion("inheritance chain too long"));
            }
            chain.push(parent);
        }

        let saved_chain = std::mem::replace(&mut self.chain, chain);
        let saved_blocks = std::mem::take(&mut self.block_stack);
        let result = self.render_chain(out);
        self.chain = saved_chain;
        self.block_stack = saved_blocks;
        result
    }

    fn render_chain(&mut self, out: &mut String) -> Result<()> {
        let n = self.chain.len();
        // Children contribute only blocks, plus top-level `set` and imports,
        // which run root-side first so that the leaf's assignments win.
        for i in (0..n - 1).rev() {
            let t = Rc::clone(&self.chain[i]);
            self.push_template(Rc::clone(&t));
            let mut sink = String::new();
            let r = (|| {
                for node in &t.nodes {
                    if matches!(node, Node::Set { .. } | Node::Import { .. } | Node::FromImport { .. }) {
                        self.render_node(node, &mut sink)?;
                    }
                }
                Ok(())
            })();
            self.pop_template();
            r?;
        }
        let root = Rc::clone(&self.chain[n - 1]);
        self.push_template(Rc::clone(&root));
        let r = self.render_nodes(&root.nodes, out);
        self.pop_template();
        r
    }

    fn render_block(&mut self, name: &str, offset: usize, out: &mut String) -> Result<()> {
        match self.chain.iter().position(|t| t.blocks.contains_key(name)) {
            Some(level) => self.render_block_at(name, level, out),
            None => {
                // A block in a template that is not part of the active chain
                // (e.g. inside a macro): render its own definition.
                let t = self.current();
                let body = t.blocks.get(name).cloned().ok_or_else(|| {
                    self.loc(Error::new(ErrorKind::Syntax, format!("unknown block '{}'", name)), offset)
                })?;
                self.scopes.push();
                let r = self.render_nodes(&body, out);
                self.scopes.pop();
                r
            }
        }
    }

    fn render_block_at(&mut self, name: &str, level: usize, out: &mut String) -> Result<()> {
        let t = Rc::clone(&self.chain[level]);
        let body = Rc::clone(&t.blocks[name]);
        self.block_stack.push((name.to_string(), level));
        self.push_template(t);
        self.scopes.push();
        let r = self.render_nodes(&body, out);
        self.scopes.pop();
        self.pop_template();
        self.block_stack.pop();
        r
    }

    fn call_super(&mut self, offset: usize) -> Result<Value> {
        let Some((name, level)) = self.block_stack.last().cloned() else {
            return Err(self.loc(Error::syntax("super() used outside of a block"), offset));
        };
        let parent = (level + 1..self.chain.len()).find(|&j| self.chain[j].blocks.contains_key(&name));
        let Some(j) = parent else {
            return Err(self.loc(Error::syntax(format!("block '{}' has no parent block", name)), offset));
        };
        let mut buf = String::new();
        self.render_block_at(&name, j, &mut buf)?;
        Ok(Value::Safe(buf))
    }

    // ----- nodes ---------------------------------------------------------

    fn render_nodes(&mut self, nodes: &[Node], out: &mut String) -> Result<()> {
        for node in nodes {
            self.render_node(node, out)?;
        }
        Ok(())
    }

    fn render_node(&mut self, node: &Node, out: &mut String) -> Result<()> {
        match node {
            Node::Text(t) => out.push_str(t),
            Node::Output(e, _) => {
                let v = self.eval(e)?;
                self.write_value(&v, out);
            }
            Node::If { branches, otherwise } => {
                for (cond, body) in branches {
                    if self.eval(cond)?.is_truthy() {
                        return self.render_nodes(body, out);
                    }
                }
                self.render_nodes(otherwise, out)?;
            }
            Node::For { targets, iter, filter, body, otherwise, offset } => {
                self.render_for(targets, iter, filter.as_ref(), body, otherwise, *offset, out)?;
            }
            Node::Set { name, value } => {
                let v = self.eval(value)?;
                self.scopes.set(name.clone(), v);
            }
            Node::SetBlock { name, body } => {
                let mut buf = String::new();
                self.render_nodes(body, &mut buf)?;
                let v = if self.escaping() { Value::Safe(buf) } else { Value::Str(buf) };
                self.scopes.set(name.clone(), v);
            }
            Node::Include { target, ignore_missing, with_context, offset } => {
                self.render_include(target, *ignore_missing, *with_context, *offset, out)?;
            }
            Node::Block { name, offset } => self.render_block(name, *offset, out)?,
            Node::Import { target, alias, offset } => {
                let module = self.load_module(target, *offset)?;
                self.namespaces.insert(alias.clone(), module);
            }
            Node::FromImport { target, names, offset } => {
                let module = self.load_module(target, *offset)?;
                for (name, alias) in names {
                    let m = module.get(name).cloned().ok_or_else(|| {
                        self.loc(Error::not_found(format!("macro '{}' not found in imported template", name)), *offset)
                    })?;
                    self.imported.insert(alias.clone(), m);
                }
            }
            Node::FilterBlock { filters, body } => {
                let mut buf = String::new();
                self.render_nodes(body, &mut buf)?;
                let mut v = Value::Safe(buf);
                for (name, args, off) in filters {
                    let args = args.iter().map(|a| self.eval(a)).collect::<Result<Vec<_>>>()?;
                    v = self.apply_filter(name, v, &args, *off)?;
                }
                self.write_value(&v, out);
            }
            Node::Autoescape { enabled, body } => {
                self.esc.push(*enabled);
                let r = self.render_nodes(body, out);
                self.esc.pop();
                r?;
            }
        }
        Ok(())
    }

    fn write_value(&self, v: &Value, out: &mut String) {
        match v {
            Value::Safe(s) => out.push_str(s),
            other if self.escaping() => escape_html_into(out, &other.render_string()),
            other => out.push_str(&other.render_string()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_for(
        &mut self,
        targets: &[String],
        iter: &Expr,
        filter: Option<&Expr>,
        body: &[Node],
        otherwise: &[Node],
        offset: usize,
        out: &mut String,
    ) -> Result<()> {
        let seq = self.eval(iter)?;
        let pairs: Vec<Vec<Value>> = match (&seq, targets.len()) {
            (Value::Map(m), 2) => m.iter().map(|(k, v)| vec![Value::Str(k.clone()), v.clone()]).collect(),
            (_, n) => {
                let items = seq.iter_items().ok_or_else(|| {
                    self.loc(Error::type_error(format!("cannot iterate over a {}", seq.type_name())), offset)
                })?;
                let mut rows = Vec::with_capacity(items.len());
                for item in items {
                    if n == 1 {
                        rows.push(vec![item]);
                    } else {
                        match item {
                            Value::List(l) if l.len() == n => rows.push(l),
                            other => {
                                return Err(self.loc(
                                    Error::type_error(format!(
                                        "cannot unpack a {} into {} names",
                                        other.type_name(),
                                        n
                                    )),
                                    offset,
                                ))
                            }
                        }
                    }
                }
                rows
            }
        };

        self.scopes.push();
        let result = (|| {
            let mut kept = Vec::with_capacity(pairs.len());
            for row in pairs {
                if let Some(f) = filter {
                    for (t, v) in targets.iter().zip(row.iter()) {
                        self.scopes.set(t.clone(), v.clone());
                    }
                    if !self.eval(f)?.is_truthy() {
                        continue;
                    }
                }
                kept.push(row);
            }
            if kept.is_empty() {
                return self.render_nodes(otherwise, out);
            }
            let len = kept.len();
            for (i, row) in kept.into_iter().enumerate() {
                for (t, v) in targets.iter().zip(row) {
                    self.scopes.set(t.clone(), v);
                }
                let mut lp = BTreeMap::new();
                lp.insert("index".to_string(), Value::Int(i as i64 + 1));
                lp.insert("index0".to_string(), Value::Int(i as i64));
                lp.insert("revindex".to_string(), Value::Int((len - i) as i64));
                lp.insert("revindex0".to_string(), Value::Int((len - i - 1) as i64));
                lp.insert("first".to_string(), Value::Bool(i == 0));
                lp.insert("last".to_string(), Value::Bool(i + 1 == len));
                lp.insert("length".to_string(), Value::Int(len as i64));
                self.scopes.set("loop", Value::Map(lp));
                self.render_nodes(body, out)?;
            }
            Ok(())
        })();
        self.scopes.pop();
        result
    }

    fn render_include(
        &mut self,
        target: &Expr,
        ignore_missing: bool,
        with_context: bool,
        offset: usize,
        out: &mut String,
    ) -> Result<()> {
        let names: Vec<String> = match self.eval(target)? {
            Value::Str(s) | Value::Safe(s) => vec![s],
            Value::List(items) => items.iter().map(Value::render_string).collect(),
            other => {
                return Err(self.loc(
                    Error::type_error(format!("include target must be a string or list, got a {}", other.type_name())),
                    offset,
                ))
            }
        };
        let origin = self.current_name();
        let mut found = None;
        let mut last_err = None;
        for n in &names {
            match self.engine.load_ref(&TemplateRef::include(n, &origin)) {
                Ok(t) => {
                    found = Some(t);
                    break;
                }
                Err(e) if e.kind == ErrorKind::NotFound && !e.is_located() => last_err = Some(e),
                Err(e) => return Err(self.loc(e, offset)),
            }
        }
        let tmpl = match found {
            Some(t) => t,
            None if ignore_missing => return Ok(()),
            None => {
                let e = last_err.unwrap_or_else(|| Error::not_found("empty include list"));
                return Err(self.loc(e, offset));
            }
        };

        let frame = self.current().frame(offset);
        self.enter(&format!("include of '{}'", tmpl.name)).map_err(|e| self.loc(e, offset))?;
        let saved_scopes = if with_context {
            self.scopes.push();
            None
        } else {
            Some(std::mem::replace(&mut self.scopes, Scopes::with_root(self.engine.globals(), &Value::Null)))
        };
        let saved_imported = std::mem::take(&mut self.imported);
        let saved_namespaces = std::mem::take(&mut self.namespaces);

        let r = self.render_template(tmpl, out);

        self.imported = saved_imported;
        self.namespaces = saved_namespaces;
        match saved_scopes {
            Some(s) => self.scopes = s,
            None => self.scopes.pop(),
        }
        self.leave();
        r.map_err(|e| e.push_trace(frame))
    }

    /// Load a template for `import`/`from … import` and collect its macros.
    fn load_module(&mut self, target: &Expr, offset: usize) -> Result<Namespace> {
        let name = match self.eval(target)? {
            Value::Str(s) | Value::Safe(s) => s,
            other => {
                return Err(self.loc(
                    Error::type_error(format!("import target must be a string, got a {}", other.type_name())),
                    offset,
                ))
            }
        };
        let origin = self.current_name();
        let tmpl = self.engine.load_ref(&TemplateRef::import(&name, &origin)).map_err(|e| self.loc(e, offset))?;
        Ok(tmpl
            .macros
            .iter()
            .map(|(k, def)| (k.clone(), MacroRef { def: Rc::clone(def), template: Rc::clone(&tmpl) }))
            .collect())
    }

    // ----- macros --------------------------------------------------------

    fn find_macro(&self, name: &str) -> Option<MacroRef> {
        if let Some(m) = self.imported.get(name) {
            return Some(m.clone());
        }
        if let Some(t) = self.cur.last() {
            if let Some(def) = t.macros.get(name) {
                return Some(MacroRef { def: Rc::clone(def), template: Rc::clone(t) });
            }
        }
        for t in &self.chain {
            if let Some(def) = t.macros.get(name) {
                return Some(MacroRef { def: Rc::clone(def), template: Rc::clone(t) });
            }
        }
        None
    }

    fn call_macro(
        &mut self,
        m: &MacroRef,
        args: Vec<Value>,
        kwargs: Vec<(String, Value)>,
        offset: usize,
    ) -> Result<Value> {
        let def = Rc::clone(&m.def);
        if args.len() > def.params.len() {
            return Err(self.loc(
                Error::type_error(format!(
                    "macro '{}' takes {} argument(s), {} given",
                    def.name,
                    def.params.len(),
                    args.len()
                )),
                offset,
            ));
        }
        for (k, _) in &kwargs {
            if !def.params.iter().any(|(p, _)| p == k) {
                return Err(
                    self.loc(Error::type_error(format!("macro '{}' has no parameter '{}'", def.name, k)), offset)
                );
            }
        }
        self.enter(&format!("macro '{}'", def.name)).map_err(|e| self.loc(e, offset))?;
        let new_scopes = self.scopes.root_only();
        let saved_scopes = std::mem::replace(&mut self.scopes, new_scopes);
        let saved_blocks = std::mem::take(&mut self.block_stack);
        self.push_template(Rc::clone(&m.template));
        self.scopes.push();

        let result = (|| {
            let mut args = args.into_iter();
            for (pname, default) in &def.params {
                let v = match args.next() {
                    Some(v) => v,
                    None => match kwargs.iter().find(|(k, _)| k == pname) {
                        Some((_, v)) => v.clone(),
                        None => match default {
                            Some(d) => self.eval(d)?,
                            None => Value::Null,
                        },
                    },
                };
                self.scopes.set(pname.clone(), v);
            }
            let mut buf = String::new();
            self.render_nodes(&def.body, &mut buf)?;
            Ok(Value::Safe(buf))
        })();

        self.pop_template();
        self.block_stack = saved_blocks;
        self.scopes = saved_scopes;
        self.leave();
        result
    }

    // ----- expressions ---------------------------------------------------

    pub fn eval(&mut self, e: &Expr) -> Result<Value> {
        self.eval_mode(e, false)
    }

    fn eval_mode(&mut self, e: &Expr, lenient: bool) -> Result<Value> {
        match e {
            Expr::Lit(v) => Ok(v.clone()),
            Expr::Var(name, off) => match self.scopes.get(name) {
                Some(v) => Ok(v.clone()),
                None if lenient || !self.engine.config().strict_undefined => Ok(Value::Null),
                None => Err(self.loc(Error::undefined(format!("'{}' is undefined", name)), *off)),
            },
            Expr::Attr(base, name, off) => {
                let b = self.eval_mode(base, lenient)?;
                match b.get_attr(name) {
                    Some(v) => Ok(v),
                    None if lenient || !self.engine.config().strict_undefined => Ok(Value::Null),
                    None => {
                        Err(self.loc(Error::undefined(format!("{} has no attribute '{}'", b.type_name(), name)), *off))
                    }
                }
            }
            Expr::Index(base, idx, off) => {
                let b = self.eval_mode(base, lenient)?;
                let i = self.eval(idx)?;
                match b.get_item(&i) {
                    Some(v) => Ok(v),
                    None if lenient || !self.engine.config().strict_undefined => Ok(Value::Null),
                    None => {
                        Err(self.loc(Error::undefined(format!("{} has no item {}", b.type_name(), i.repr())), *off))
                    }
                }
            }
            Expr::Filter { expr, name, args, offset } => {
                let inner_lenient = lenient || name == "default" || name == "d";
                let v = self.eval_mode(expr, inner_lenient)?;
                let args = args.iter().map(|a| self.eval(a)).collect::<Result<Vec<_>>>()?;
                self.apply_filter(name, v, &args, *offset)
            }
            Expr::Test { expr, name, args, negated, offset } => {
                let lenient_test = matches!(name.as_str(), "defined" | "undefined");
                let defined = if lenient_test { self.is_defined(expr)? } else { true };
                let v = self.eval_mode(expr, lenient || lenient_test)?;
                let args = args.iter().map(|a| self.eval(a)).collect::<Result<Vec<_>>>()?;
                let r = self.apply_test(name, &v, defined, &args, *offset)?;
                Ok(Value::Bool(r != *negated))
            }
            Expr::Unary(op, inner, off) => {
                let v = self.eval_mode(inner, lenient)?;
                match op {
                    UnOp::Not => Ok(Value::Bool(!v.is_truthy())),
                    UnOp::Neg => match v {
                        Value::Int(i) => Ok(Value::Int(-i)),
                        Value::Float(f) => Ok(Value::Float(-f)),
                        other => {
                            Err(self.loc(Error::type_error(format!("cannot negate a {}", other.type_name())), *off))
                        }
                    },
                }
            }
            Expr::Binary(op, l, r, off) => self.eval_binary(*op, l, r, *off, lenient),
            Expr::Cond { cond, then, otherwise } => {
                if self.eval_mode(cond, lenient)?.is_truthy() {
                    self.eval_mode(then, lenient)
                } else {
                    match otherwise {
                        Some(o) => self.eval_mode(o, lenient),
                        None => Ok(Value::Null),
                    }
                }
            }
            Expr::List(items) => {
                Ok(Value::List(items.iter().map(|i| self.eval_mode(i, lenient)).collect::<Result<_>>()?))
            }
            Expr::Map(pairs) => {
                let mut m = BTreeMap::new();
                for (k, v) in pairs {
                    let key = self.eval_mode(k, lenient)?.render_string();
                    m.insert(key, self.eval_mode(v, lenient)?);
                }
                Ok(Value::Map(m))
            }
            Expr::Call { callee, args, kwargs, offset } => self.eval_call(callee, args, kwargs, *offset),
        }
    }

    /// Whether a variable path resolves without hitting an undefined name.
    fn is_defined(&mut self, e: &Expr) -> Result<bool> {
        Ok(match e {
            Expr::Var(name, _) => self.scopes.contains(name),
            Expr::Attr(base, name, _) => self.is_defined(base)? && self.eval_mode(base, true)?.get_attr(name).is_some(),
            Expr::Index(base, idx, _) => {
                if !self.is_defined(base)? {
                    return Ok(false);
                }
                let i = self.eval(idx)?;
                self.eval_mode(base, true)?.get_item(&i).is_some()
            }
            _ => true,
        })
    }

    fn eval_call(&mut self, callee: &Expr, args: &[Expr], kwargs: &[(String, Expr)], offset: usize) -> Result<Value> {
        let macro_ref = match callee {
            Expr::Var(name, _) if name == "super" && self.find_macro("super").is_none() => {
                return self.call_super(offset);
            }
            Expr::Var(name, _) if name == "range" && self.find_macro("range").is_none() => {
                let a = args.iter().map(|a| self.eval(a)).collect::<Result<Vec<_>>>()?;
                return self.range(&a).map_err(|e| self.loc(e, offset));
            }
            Expr::Var(name, _) => self.find_macro(name),
            Expr::Attr(base, name, _) => match base.as_ref() {
                Expr::Var(ns, _) => self.namespaces.get(ns).and_then(|m| m.get(name)).cloned(),
                _ => None,
            },
            _ => None,
        };
        let Some(m) = macro_ref else {
            return Err(self.loc(Error::type_error("expression is not callable"), offset));
        };
        let a = args.iter().map(|a| self.eval(a)).collect::<Result<Vec<_>>>()?;
        let kw = kwargs.iter().map(|(k, v)| Ok((k.clone(), self.eval(v)?))).collect::<Result<Vec<_>>>()?;
        self.call_macro(&m, a, kw, offset)
    }

    fn range(&self, args: &[Value]) -> Result<Value> {
        let ints: Vec<i64> = args
            .iter()
            .map(|a| a.as_int().ok_or_else(|| Error::type_error("range() arguments must be integers")))
            .collect::<Result<_>>()?;
        let (start, stop, step) = match ints.as_slice() {
            [stop] => (0, *stop, 1),
            [start, stop] => (*start, *stop, 1),
            [start, stop, step] => (*start, *stop, *step),
            _ => return Err(Error::type_error("range() takes 1 to 3 arguments")),
        };
        if step == 0 {
            return Err(Error::type_error("range() step must not be zero"));
        }
        let mut out = Vec::new();
        let mut i = start;
        while (step > 0 && i < stop) || (step < 0 && i > stop) {
            out.push(Value::Int(i));
            if out.len() > 100_000 {
                return Err(Error::type_error("range() too large"));
            }
            i += step;
        }
        Ok(Value::List(out))
    }

    fn apply_filter(&mut self, name: &str, v: Value, args: &[Value], offset: usize) -> Result<Value> {
        match name {
            "safe" => return Ok(Value::Safe(v.render_string())),
            "escape" | "e" => {
                return Ok(match v {
                    Value::Safe(s) => Value::Safe(s),
                    other => Value::Safe(escape_html(&other.render_string())),
                })
            }
            "default" | "d" => {
                let fallback = args.first().cloned().unwrap_or(Value::Str(String::new()));
                let boolean = args.get(1).map(Value::is_truthy).unwrap_or(false);
                return Ok(if v.is_null() || (boolean && !v.is_truthy()) { fallback } else { v });
            }
            _ => {}
        }
        let f = self
            .engine
            .filters()
            .get(name)
            .ok_or_else(|| self.loc(Error::filter(format!("unknown filter '{}'", name)), offset))?;
        let was_safe = v.is_safe();
        let r = f(&v, args).map_err(|msg| self.loc(Error::filter(format!("{}: {}", name, msg)), offset))?;
        Ok(match r {
            Value::Str(s) if was_safe && SAFE_PRESERVING.contains(&name) => Value::Safe(s),
            other => other,
        })
    }

    fn apply_test(&self, name: &str, v: &Value, defined: bool, args: &[Value], offset: usize) -> Result<bool> {
        let arg = |i: usize| args.get(i).cloned().unwrap_or_default();
        Ok(match name {
            "defined" => defined,
            "undefined" => !defined,
            "none" => v.is_null(),
            "boolean" => matches!(v, Value::Bool(_)),
            "string" => v.as_str().is_some(),
            "number" => v.is_number(),
            "integer" => matches!(v, Value::Int(_)),
            "float" => matches!(v, Value::Float(_)),
            "mapping" => matches!(v, Value::Map(_)),
            "sequence" => matches!(v, Value::List(_)) || v.as_str().is_some(),
            "iterable" => matches!(v, Value::List(_) | Value::Map(_)) || v.as_str().is_some(),
            "empty" => v.is_empty().unwrap_or(v.is_null()),
            "safe" => v.is_safe(),
            "even" | "odd" => {
                let i = v
                    .as_int()
                    .ok_or_else(|| self.loc(Error::type_error(format!("'{}' needs an integer", name)), offset))?;
                (i % 2 == 0) == (name == "even")
            }
            "divisibleby" => {
                let i = v.as_int();
                let d = arg(0).as_int();
                match (i, d) {
                    (Some(_), Some(0)) => {
                        return Err(self.loc(Error::type_error("divisibleby 0"), offset));
                    }
                    (Some(i), Some(d)) => i % d == 0,
                    _ => return Err(self.loc(Error::type_error("'divisibleby' needs integers"), offset)),
                }
            }
            "eq" | "equalto" => v.loose_eq(&arg(0)),
            "ne" => !v.loose_eq(&arg(0)),
            "lt" | "gt" | "le" | "ge" => {
                let ord = v
                    .compare(&arg(0))
                    .ok_or_else(|| self.loc(Error::type_error("values are not comparable"), offset))?;
                match name {
                    "lt" => ord.is_lt(),
                    "gt" => ord.is_gt(),
                    "le" => ord.is_le(),
                    _ => ord.is_ge(),
                }
            }
            "in" => contains(&arg(0), v).unwrap_or(false),
            other => return Err(self.loc(Error::filter(format!("unknown test '{}'", other)), offset)),
        })
    }

    fn eval_binary(&mut self, op: BinOp, l: &Expr, r: &Expr, off: usize, lenient: bool) -> Result<Value> {
        match op {
            BinOp::And => {
                let a = self.eval_mode(l, lenient)?;
                return if a.is_truthy() { self.eval_mode(r, lenient) } else { Ok(a) };
            }
            BinOp::Or => {
                let a = self.eval_mode(l, lenient)?;
                return if a.is_truthy() { Ok(a) } else { self.eval_mode(r, lenient) };
            }
            _ => {}
        }
        let a = self.eval_mode(l, lenient)?;
        let b = self.eval_mode(r, lenient)?;
        let type_err = |what: &str, a: &Value, b: &Value| {
            Error::type_error(format!("cannot {} {} and {}", what, a.type_name(), b.type_name()))
        };
        let result = match op {
            BinOp::Eq => Ok(Value::Bool(a.loose_eq(&b))),
            BinOp::Ne => Ok(Value::Bool(!a.loose_eq(&b))),
            BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => match a.compare(&b) {
                Some(ord) => Ok(Value::Bool(match op {
                    BinOp::Lt => ord.is_lt(),
                    BinOp::Le => ord.is_le(),
                    BinOp::Gt => ord.is_gt(),
                    _ => ord.is_ge(),
                })),
                None => Err(type_err("compare", &a, &b)),
            },
            BinOp::In | BinOp::NotIn => match contains(&b, &a) {
                Some(found) => Ok(Value::Bool(found == (op == BinOp::In))),
                None => Err(Error::type_error(format!("'in' needs a string, list or map, got a {}", b.type_name()))),
            },
            BinOp::Concat => {
                let s = a.render_string() + &b.render_string();
                Ok(if a.is_safe() && b.is_safe() { Value::Safe(s) } else { Value::Str(s) })
            }
            BinOp::Add => match (&a, &b) {
                (Value::Int(x), Value::Int(y)) => {
                    x.checked_add(*y).map(Value::Int).ok_or_else(|| Error::type_error("integer overflow"))
                }
                (x, y) if x.is_number() && y.is_number() => Ok(Value::Float(x.as_f64().unwrap() + y.as_f64().unwrap())),
                (Value::List(x), Value::List(y)) => Ok(Value::List(x.iter().chain(y.iter()).cloned().collect())),
                (x, y) if x.as_str().is_some() && y.as_str().is_some() => {
                    Ok(Value::Str(format!("{}{}", x.as_str().unwrap(), y.as_str().unwrap())))
                }
                _ => Err(type_err("add", &a, &b)),
            },
            BinOp::Sub | BinOp::Mul | BinOp::Mod | BinOp::FloorDiv => match (&a, &b) {
                (Value::Int(x), Value::Int(y)) => {
                    let r = match op {
                        BinOp::Sub => x.checked_sub(*y),
                        BinOp::Mul => x.checked_mul(*y),
                        BinOp::Mod if *y != 0 => Some(x.rem_euclid(*y)),
                        BinOp::FloorDiv if *y != 0 => Some(x.div_euclid(*y)),
                        _ => return Err(self.loc(Error::type_error("division by zero"), off)),
                    };
                    r.map(Value::Int).ok_or_else(|| Error::type_error("integer overflow"))
                }
                (x, y) if x.is_number() && y.is_number() => {
                    let (x, y) = (x.as_f64().unwrap(), y.as_f64().unwrap());
                    if y == 0.0 && matches!(op, BinOp::Mod | BinOp::FloorDiv) {
                        return Err(self.loc(Error::type_error("division by zero"), off));
                    }
                    Ok(Value::Float(match op {
                        BinOp::Sub => x - y,
                        BinOp::Mul => x * y,
                        BinOp::Mod => x.rem_euclid(y),
                        _ => (x / y).floor(),
                    }))
                }
                (Value::Str(s), Value::Int(n)) if op == BinOp::Mul => Ok(Value::Str(s.repeat((*n).max(0) as usize))),
                _ => Err(type_err("apply arithmetic to", &a, &b)),
            },
            BinOp::Div => match (a.as_f64(), b.as_f64()) {
                (Some(_), Some(y)) if y == 0.0 => Err(Error::type_error("division by zero")),
                (Some(x), Some(y)) => Ok(Value::Float(x / y)),
                _ => Err(type_err("divide", &a, &b)),
            },
            BinOp::And | BinOp::Or => unreachable!(),
        };
        result.map_err(|e| self.loc(e, off))
    }
}

/// Membership test used by `in`: substring, list element or map key.
fn contains(container: &Value, item: &Value) -> Option<bool> {
    match container {
        Value::Str(s) | Value::Safe(s) => Some(s.contains(&item.render_string())),
        Value::List(l) => Some(l.iter().any(|x| x.loose_eq(item))),
        Value::Map(m) => Some(item.as_str().map(|k| m.contains_key(k)).unwrap_or(false)),
        Value::Null => Some(false),
        _ => None,
    }
}
