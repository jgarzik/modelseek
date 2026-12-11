# stencil

A small, dependency-free text templating engine in Rust, with a syntax in
the Jinja family.

```rust
use stencil::{Engine, MemoryLoader, Value};

let loader = MemoryLoader::new()
    .with("layout.html", "<title>{% block title %}{% endblock %}</title>{% block body %}{% endblock %}")
    .with("hello.html", "{% extends \"layout.html\" %}{% block title %}Hi{% endblock %}{% block body %}Hello {{ name }}!{% endblock %}");
let engine = Engine::new(loader);
let out = engine.render("hello.html", &Value::map([("name", Value::from("<you>"))])).unwrap();
assert_eq!(out, "<title>Hi</title>Hello &lt;you&gt;!");
```

## Template language

| Syntax | Meaning |
| --- | --- |
| `{{ expr }}` | output an expression |
| `{% stmt %}` | statement |
| `{# … #}` | comment |
| `{{- … -}}`, `{%- … -%}` | strip whitespace before / after the tag |
| `{% raw %}…{% endraw %}` | literal text |

Statements: `if / elif / else`, `for x in xs [if cond] … else … endfor`
(with `loop.index`, `index0`, `revindex`, `revindex0`, `first`, `last`,
`length`), `set x = expr`, `set x … endset`, `include`, `extends`,
`block`, `macro`, `import … as …`, `from … import …`, `filter … endfilter`,
`autoescape true|false … endautoescape`.

Expressions: literals (`1`, `2.5`, `"s"`, `true`, `none`, lists, maps),
attribute and index access, filters (`x | upper`, `x | join(", ")`), tests
(`x is defined`, `n is divisibleby(3)`), arithmetic, `~` concatenation,
comparisons, `in` / `not in`, `and` / `or` / `not`, and the conditional
`a if cond else b`. `range(...)` and `super()` are built in.

## Escaping

With the default `AutoEscape::ByExtension`, output of templates named
`*.html`, `*.htm`, `*.xml`, `*.xhtml` and `*.svg` is HTML-escaped; other
templates are not. The setting follows the template whose code is
executing, so a `.txt` partial included from an `.html` page is not
escaped. Macro output and `| safe` / `| escape` results are never escaped
twice.

## Template names

A loader maps canonical paths such as `emails/welcome.html` to source text.
Names written in `include`, `extends`, `import` and `from … import` are
resolved as follows:

1. A name starting with `/` is relative to the loader root.
2. Otherwise the name is first looked up **relative to the directory of
   the template that contains the tag** (`..` is allowed), and
3. if no such template exists, relative to the loader root.

Engine-level calls (`Engine::render`, `Engine::get_template`) always
resolve from the root. "The template that contains the tag" is the file the
tag was written in — for a block overridden in a child template it is the
child, for a macro body it is the template defining the macro, for an
included file it is that file.

Resolution depends only on the name and on where the reference is written:
the same engine renders the same template the same way no matter what was
rendered before it.

## Caching

An `Engine` caches parsed templates by canonical path, and memoizes name
resolution to avoid repeated loader probes (filesystem `stat`s for
`FileLoader`). `Engine::clear_cache` drops both, e.g. after templates
change on disk.

## Errors

Errors carry a kind, message, template name, line and column, plus an
include trace:

```text
undefined variable: 'usr' is undefined (partials/card.html:3:8)
  included from pages/team.html:12
```
