//! Locating template sources.
//!
//! A [`Loader`] maps canonical template paths (`"emails/welcome.html"`) to
//! source text.  Paths handed to a loader are always normalized: forward
//! slashes, no leading `/`, no `.` or `..` components.
//!
//! Name resolution — turning the name written in `{% include %}`,
//! `{% extends %}` or `{% import %}` into a canonical path — is done by
//! [`Resolver`]:
//!
//! * a name starting with `/` is relative to the loader root;
//! * otherwise the name is first tried relative to the directory of the
//!   template containing the tag, then relative to the loader root.
//!
//! Top-level renders (`Engine::render("a/b.html")`) always resolve from the
//! loader root.

use crate::error::{Error, ErrorKind, Result};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};

/// Source of template text.
pub trait Loader {
    /// Return the source of the template at canonical path `path`.
    fn load(&self, path: &str) -> Result<Option<String>>;

    /// Whether a template exists at `path`.  The default implementation
    /// loads it; loaders with a cheaper check should override this.
    fn exists(&self, path: &str) -> bool {
        matches!(self.load(path), Ok(Some(_)))
    }
}

/// An in-memory loader, convenient for tests and embedded templates.
#[derive(Debug, Clone, Default)]
pub struct MemoryLoader {
    files: HashMap<String, String>,
}

impl MemoryLoader {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add (or replace) a template.  The path is normalized first.
    pub fn add(&mut self, path: &str, source: &str) -> &mut Self {
        let key = normalize(path).unwrap_or_else(|_| path.to_string());
        self.files.insert(key, source.to_string());
        self
    }

    /// Builder-style variant of [`MemoryLoader::add`].
    pub fn with(mut self, path: &str, source: &str) -> Self {
        self.add(path, source);
        self
    }

    pub fn from_pairs<'a, I: IntoIterator<Item = (&'a str, &'a str)>>(pairs: I) -> Self {
        let mut l = Self::new();
        for (p, s) in pairs {
            l.add(p, s);
        }
        l
    }

    pub fn len(&self) -> usize {
        self.files.len()
    }

    pub fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub fn paths(&self) -> Vec<String> {
        let mut v: Vec<String> = self.files.keys().cloned().collect();
        v.sort();
        v
    }
}

impl Loader for MemoryLoader {
    fn load(&self, path: &str) -> Result<Option<String>> {
        Ok(self.files.get(path).cloned())
    }

    fn exists(&self, path: &str) -> bool {
        self.files.contains_key(path)
    }
}

/// Loads templates from a directory on disk.
#[derive(Debug, Clone)]
pub struct FileLoader {
    root: PathBuf,
}

impl FileLoader {
    pub fn new(root: impl AsRef<Path>) -> Self {
        FileLoader { root: root.as_ref().to_path_buf() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn full_path(&self, path: &str) -> PathBuf {
        let mut p = self.root.clone();
        for part in path.split('/') {
            p.push(part);
        }
        p
    }
}

impl Loader for FileLoader {
    fn load(&self, path: &str) -> Result<Option<String>> {
        let full = self.full_path(path);
        match std::fs::read_to_string(&full) {
            Ok(s) => Ok(Some(s)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Error::new(ErrorKind::Io, format!("cannot read {}: {}", full.display(), e))),
        }
    }

    fn exists(&self, path: &str) -> bool {
        self.full_path(path).is_file()
    }
}

/// Normalize a template path: collapse `.`/`..`/empty components and strip
/// any leading `/`.  Fails if the path climbs above the root.
pub fn normalize(path: &str) -> std::result::Result<String, String> {
    let mut parts: Vec<&str> = Vec::new();
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                if parts.pop().is_none() {
                    return Err(format!("path '{}' escapes the template root", path));
                }
            }
            p => parts.push(p),
        }
    }
    if parts.is_empty() {
        return Err("empty template path".to_string());
    }
    Ok(parts.join("/"))
}

/// Directory part of a canonical path (`"a/b/c.html"` → `"a/b"`, `"c.html"`
/// → `""`).
pub fn dirname(path: &str) -> &str {
    match path.rfind('/') {
        Some(i) => &path[..i],
        None => "",
    }
}

/// Join a directory and a relative name.
pub fn join(dir: &str, name: &str) -> String {
    if dir.is_empty() {
        name.to_string()
    } else {
        format!("{}/{}", dir, name)
    }
}

/// How a template was referenced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefKind {
    Root,
    Include,
    Extends,
    Import,
}

impl RefKind {
    fn verb(&self) -> &'static str {
        match self {
            RefKind::Root => "requested",
            RefKind::Include => "included",
            RefKind::Extends => "extended",
            RefKind::Import => "imported",
        }
    }
}

/// A request for a template by name, as written in the source.
#[derive(Debug, Clone)]
pub struct TemplateRef {
    pub kind: RefKind,
    /// The name exactly as written (`"../partials/nav.html"`).
    pub name: String,
    /// Canonical name of the template containing the tag, if any.
    pub origin: Option<String>,
}

impl TemplateRef {
    pub fn root(name: &str) -> Self {
        TemplateRef { kind: RefKind::Root, name: name.to_string(), origin: None }
    }

    pub fn include(name: &str, origin: &str) -> Self {
        TemplateRef { kind: RefKind::Include, name: name.to_string(), origin: Some(origin.to_string()) }
    }

    pub fn extends(name: &str, origin: &str) -> Self {
        TemplateRef { kind: RefKind::Extends, name: name.to_string(), origin: Some(origin.to_string()) }
    }

    pub fn import(name: &str, origin: &str) -> Self {
        TemplateRef { kind: RefKind::Import, name: name.to_string(), origin: Some(origin.to_string()) }
    }

    /// Human-readable description for error messages.
    pub fn describe(&self) -> String {
        match &self.origin {
            Some(o) => format!("'{}' ({} from '{}')", self.name, self.kind.verb(), o),
            None => format!("'{}'", self.name),
        }
    }

    /// Canonical paths to try, in order.
    pub fn candidates(&self) -> std::result::Result<Vec<String>, String> {
        if let Some(abs) = self.name.strip_prefix('/') {
            return Ok(vec![normalize(abs)?]);
        }
        let mut out = Vec::new();
        if let Some(origin) = &self.origin {
            let dir = dirname(origin);
            if !dir.is_empty() {
                // A relative name that climbs out of the root is simply not
                // a candidate; the root-relative attempt below still runs.
                if let Ok(rel) = normalize(&join(dir, &self.name)) {
                    out.push(rel);
                }
            }
        }
        match normalize(&self.name) {
            Ok(p) => {
                if !out.contains(&p) {
                    out.push(p);
                }
            }
            Err(e) if out.is_empty() => return Err(e),
            Err(_) => {}
        }
        Ok(out)
    }
}

// Two requests are the same request when they ask for the same name in the
// same way; `origin` only records who asked, so diagnostics can say where a
// reference came from.
impl PartialEq for TemplateRef {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.name == other.name
    }
}

impl Eq for TemplateRef {}

impl Hash for TemplateRef {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind.hash(state);
        self.name.hash(state);
    }
}

/// Resolves [`TemplateRef`]s to canonical paths.
///
/// Resolution probes the loader once per candidate; for a [`FileLoader`]
/// each probe is a filesystem `stat`.  Since the same references are
/// resolved over and over (an include inside a loop, a layout shared by
/// every page) results are memoized until [`Resolver::clear`].
#[derive(Debug, Default)]
pub struct Resolver {
    memo: RefCell<HashMap<TemplateRef, String>>,
    probes: Cell<usize>,
}

impl Resolver {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resolve(&self, loader: &dyn Loader, r: &TemplateRef) -> Result<String> {
        if let Some(hit) = self.memo.borrow().get(r) {
            return Ok(hit.clone());
        }
        let candidates =
            r.candidates().map_err(|e| Error::not_found(format!("template {} is invalid: {}", r.describe(), e)))?;
        for c in &candidates {
            self.probes.set(self.probes.get() + 1);
            if loader.exists(c) {
                self.memo.borrow_mut().insert(r.clone(), c.clone());
                return Ok(c.clone());
            }
        }
        Err(Error::not_found(format!("template {} not found (tried: {})", r.describe(), candidates.join(", "))))
    }

    /// Number of loader probes performed so far.
    pub fn probes(&self) -> usize {
        self.probes.get()
    }

    pub fn len(&self) -> usize {
        self.memo.borrow().len()
    }

    pub fn is_empty(&self) -> bool {
        self.memo.borrow().is_empty()
    }

    pub fn clear(&self) {
        self.memo.borrow_mut().clear();
    }
}
