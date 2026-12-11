use stencil::{parse_json, Config, Engine, ErrorKind, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn syntax_err(src: &str) -> stencil::Error {
    let e = Engine::new(MemoryLoader::new().with("t.txt", src));
    let err = e.render("t.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Syntax, "{}", err);
    err
}

#[test]
fn unclosed_tags() {
    let e = syntax_err("abc\n  {{ x ");
    assert_eq!((e.line, e.col), (Some(2), Some(3)));
    assert!(e.message.contains("unclosed tag"));
    syntax_err("{% if x ");
    syntax_err("{# never closed");
}

#[test]
fn unclosed_blocks() {
    let e = syntax_err("\n{% if x %}yes");
    assert!(e.message.contains("unclosed 'if'"), "{}", e.message);
    assert_eq!(e.line, Some(2));
    assert!(syntax_err("{% for x in y %}").message.contains("endfor"));
    assert!(syntax_err("{% raw %}abc").message.contains("endraw"));
    syntax_err("{% macro m() %}");
    syntax_err("{% block b %}");
}

#[test]
fn stray_end_tags() {
    assert!(syntax_err("{% endif %}").message.contains("unexpected 'endif'"));
    assert!(syntax_err("{% for x in y %}{% endif %}").message.contains("unexpected 'endif'"));
    syntax_err("{% else %}");
}

#[test]
fn unknown_statement() {
    let e = syntax_err("{% frobnicate %}");
    assert!(e.message.contains("unknown statement 'frobnicate'"));
}

#[test]
fn expression_errors_point_at_token() {
    let e = syntax_err("{{ 1 + }}");
    assert_eq!(e.col, Some(8));
    let e = syntax_err("xx {{ a b }}");
    assert!(e.message.contains("expected end of tag, found 'b'"), "{}", e.message);
    assert_eq!(e.col, Some(9));
    syntax_err("{{ }}");
    syntax_err("{{ (1 }}");
    syntax_err("{{ [1, 2 }}");
    syntax_err("{{ 'unterminated }}");
    syntax_err("{{ a ? b }}");
}

#[test]
fn columns_count_characters_not_bytes() {
    let e = syntax_err("héllo wörld {{ 1 + }}");
    assert_eq!(e.col, Some(20));
}

#[test]
fn statement_argument_errors() {
    syntax_err("{% for in xs %}{% endfor %}");
    syntax_err("{% for a, b, c in xs %}{% endfor %}");
    syntax_err("{% set = 1 %}");
    syntax_err("{% include 'x' ignore %}");
    syntax_err("{% import 'x' %}");
    syntax_err("{% macro m(a=1, b) %}{% endmacro %}");
    syntax_err("{% extends 'a' %}{% extends 'b' %}");
    syntax_err("{% autoescape maybe %}{% endautoescape %}");
    syntax_err("{% if %}{% endif %}");
}

#[test]
fn syntax_error_in_included_template() {
    let e =
        Engine::new(MemoryLoader::new().with("page.txt", "{% include 'bad.txt' %}").with("bad.txt", "ok\n{% if %}"));
    let err = e.render("page.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Syntax);
    assert_eq!(err.template.as_deref(), Some("bad.txt"));
    assert_eq!(err.line, Some(2));
}

#[test]
fn runtime_error_trace_through_includes() {
    let cfg = Config { strict_undefined: true, ..Config::default() };
    let e = Engine::with_config(
        MemoryLoader::new()
            .with("pages/team.txt", "Team\n\n{% for m in members %}{% include '../partials/card.txt' %}{% endfor %}")
            .with("partials/card.txt", "{{ m.name }}\n{{ m.rloe }}"),
        cfg,
    );
    let err = e.render("pages/team.txt", &ctx(r#"{"members": [{"name": "a", "role": "x"}]}"#)).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Undefined);
    assert_eq!(err.template.as_deref(), Some("partials/card.txt"));
    assert_eq!((err.line, err.col), (Some(2), Some(5)));
    assert_eq!(err.trace, vec!["pages/team.txt:3".to_string()]);
    let shown = err.to_string();
    assert_eq!(
        shown,
        "undefined variable: map has no attribute 'rloe' (partials/card.txt:2:5)\n  included from pages/team.txt:3"
    );
}

#[test]
fn trace_has_one_frame_per_include_level() {
    let e = Engine::new(
        MemoryLoader::new()
            .with("a.txt", "{% include 'b.txt' %}")
            .with("b.txt", "\n{% include 'c.txt' %}")
            .with("c.txt", "{{ 1 // 0 }}"),
    );
    let err = e.render("a.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.template.as_deref(), Some("c.txt"));
    assert_eq!(err.trace, vec!["b.txt:2".to_string(), "a.txt:1".to_string()]);
}

#[test]
fn top_level_not_found() {
    let e = Engine::new(MemoryLoader::new());
    let err = e.render("missing.html", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::NotFound);
    assert!(err.template.is_none());
    assert_eq!(err.to_string(), "template not found: template 'missing.html' not found (tried: missing.html)");
}

#[test]
fn error_in_macro_is_located_in_macro_template() {
    let e = Engine::new(
        MemoryLoader::new()
            .with("lib.txt", "{% macro boom() %}\n  {{ [] | frob }}{% endmacro %}")
            .with("page.txt", "{% import 'lib.txt' as l %}{{ l.boom() }}"),
    );
    let err = e.render("page.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Filter);
    assert_eq!(err.template.as_deref(), Some("lib.txt"));
    assert_eq!(err.line, Some(2));
}

#[test]
fn error_in_block_is_located_in_child() {
    let e = Engine::new(
        MemoryLoader::new()
            .with("base.txt", "{% block b %}{% endblock %}")
            .with("child.txt", "{% extends 'base.txt' %}\n{% block b %}{{ 'a' - 1 }}{% endblock %}"),
    );
    let err = e.render("child.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Type);
    assert_eq!(err.template.as_deref(), Some("child.txt"));
    assert_eq!(err.line, Some(2));
}
