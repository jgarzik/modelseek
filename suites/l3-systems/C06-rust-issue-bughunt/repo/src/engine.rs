//! The public entry point: configuration, template cache and rendering.

use crate::ast::Template;
use crate::error::{Error, Result};
use crate::escape::is_html_name;
use crate::filters::FilterRegistry;
use crate::lexer::LexOptions;
use crate::loader::{Loader, Resolver, TemplateRef};
use crate::parser::parse_template;
use crate::render::Renderer;
use crate::value::Value;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

/// When output is HTML-escaped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AutoEscape {
    /// Escape templates whose name ends in `.html`, `.htm`, `.xml`,
    /// `.xhtml` or `.svg`.
    ByExtension,
    Always,
    Never,
}

#[derive(Debug, Clone)]
pub struct Config {
    pub autoescape: AutoEscape,
    /// Remove the first newline after a statement or comment tag.
    pub trim_blocks: bool,
    /// Referencing an undefined variable is an error instead of `none`.
    pub strict_undefined: bool,
    /// Maximum nesting of includes, inheritance and macro calls.
    pub max_depth: usize,
}

impl Default for Config {
    fn default() -> Self {
        Config { autoescape: AutoEscape::ByExtension, trim_blocks: false, strict_undefined: false, max_depth: 64 }
    }
}

/// Name given to templates rendered from strings.
pub const STRING_TEMPLATE_NAME: &str = "<string>";

/// A template engine bound to one loader.
///
/// Parsed templates are cached by canonical path for the lifetime of the
/// engine (or until [`Engine::clear_cache`]).
pub struct Engine {
    loader: Box<dyn Loader>,
    config: Config,
    filters: FilterRegistry,
    globals: BTreeMap<String, Value>,
    templates: RefCell<HashMap<String, Rc<Template>>>,
    resolver: Resolver,
}

impl Engine {
    pub fn new(loader: impl Loader + 'static) -> Self {
        Self::with_config(loader, Config::default())
    }

    pub fn with_config(loader: impl Loader + 'static, config: Config) -> Self {
        Engine {
            loader: Box::new(loader),
            config,
            filters: FilterRegistry::with_builtins(),
            globals: BTreeMap::new(),
            templates: RefCell::new(HashMap::new()),
            resolver: Resolver::new(),
        }
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Register a custom filter (replacing any filter of the same name).
    pub fn add_filter<F>(&mut self, name: &str, f: F)
    where
        F: Fn(&Value, &[Value]) -> std::result::Result<Value, String> + 'static,
    {
        self.filters.add(name, f);
    }

    /// Register a variable visible to every template.  Context variables
    /// of the same name take precedence.
    pub fn add_global(&mut self, name: &str, value: impl Into<Value>) {
        self.globals.insert(name.to_string(), value.into());
    }

    pub fn filters(&self) -> &FilterRegistry {
        &self.filters
    }

    pub fn globals(&self) -> &BTreeMap<String, Value> {
        &self.globals
    }

    /// Render the template at `name` (resolved from the loader root).
    pub fn render(&self, name: &str, ctx: &Value) -> Result<String> {
        let tmpl = self.get_template(name)?;
        Renderer::new(self, ctx).render_root(tmpl)
    }

    /// Render a template given as source text.  It is named `<string>` and
    /// any templates it references resolve from the loader root.
    pub fn render_str(&self, source: &str, ctx: &Value) -> Result<String> {
        let tmpl = Rc::new(self.compile(STRING_TEMPLATE_NAME, source)?);
        Renderer::new(self, ctx).render_root(tmpl)
    }

    /// Evaluate a single expression against `ctx`.
    pub fn eval(&self, expr: &str, ctx: &Value) -> Result<Value> {
        let e = crate::expr::parse_standalone(expr).map_err(|e| Error::syntax(e.message))?;
        let tmpl = Rc::new(self.compile(STRING_TEMPLATE_NAME, "")?);
        Renderer::new(self, ctx).eval_in(tmpl, &e)
    }

    /// Fetch (parsing and caching if needed) the template at `name`.
    pub fn get_template(&self, name: &str) -> Result<Rc<Template>> {
        self.load_ref(&TemplateRef::root(name))
    }

    /// Resolve a reference and return its parsed template.
    pub fn load_ref(&self, r: &TemplateRef) -> Result<Rc<Template>> {
        let path = self.resolver.resolve(self.loader.as_ref(), r)?;
        if let Some(t) = self.templates.borrow().get(&path) {
            return Ok(Rc::clone(t));
        }
        let source = self
            .loader
            .load(&path)?
            .ok_or_else(|| Error::not_found(format!("template {} disappeared from the loader", r.describe())))?;
        let tmpl = Rc::new(self.compile(&path, &source)?);
        self.templates.borrow_mut().insert(path, Rc::clone(&tmpl));
        Ok(tmpl)
    }

    /// Parse `source` as template `name` without caching it.
    pub fn compile(&self, name: &str, source: &str) -> Result<Template> {
        let opts = LexOptions { trim_blocks: self.config.trim_blocks };
        parse_template(name, source, &opts, self.autoescape_for(name))
    }

    /// Whether output of the template called `name` is escaped by default.
    pub fn autoescape_for(&self, name: &str) -> bool {
        match self.config.autoescape {
            AutoEscape::Always => true,
            AutoEscape::Never => false,
            AutoEscape::ByExtension => is_html_name(name),
        }
    }

    /// Forget all parsed templates and name resolutions.
    pub fn clear_cache(&self) {
        self.templates.borrow_mut().clear();
        self.resolver.clear();
    }

    /// Number of parsed templates currently cached.
    pub fn cached_templates(&self) -> usize {
        self.templates.borrow().len()
    }

    /// Number of loader existence probes performed by name resolution.
    pub fn resolver_probes(&self) -> usize {
        self.resolver.probes()
    }
}
