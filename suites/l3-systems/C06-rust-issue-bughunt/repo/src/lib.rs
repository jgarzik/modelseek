//! stencil — a small, dependency-free text templating engine.
//!
//! ```text
//! {% extends "layout.html" %}
//! {% block body %}
//!   {% for user in users if user.active %}
//!     <li>{{ loop.index }}. {{ user.name | title }}</li>
//!   {% else %}
//!     <li>nobody</li>
//!   {% endfor %}
//!   {% include "footer.html" %}
//! {% endblock %}
//! ```
//!
//! See `README.md` for the template language and name-resolution rules.

pub mod ast;
pub mod data;
pub mod engine;
pub mod error;
pub mod escape;
pub mod expr;
pub mod filters;
pub mod lexer;
pub mod loader;
pub mod parser;
pub mod render;
pub mod scope;
pub mod source;
pub mod value;

pub use data::{parse_json, to_json};
pub use engine::{AutoEscape, Config, Engine};
pub use error::{Error, ErrorKind, Result};
pub use loader::{FileLoader, Loader, MemoryLoader};
pub use value::Value;
