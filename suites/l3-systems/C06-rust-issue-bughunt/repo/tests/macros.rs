use stencil::{parse_json, Config, Engine, ErrorKind, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn engine(files: &[(&str, &str)]) -> Engine {
    Engine::new(MemoryLoader::from_pairs(files.iter().copied()))
}

fn render(src: &str, json: &str) -> String {
    Engine::new(MemoryLoader::new()).render_str(src, &ctx(json)).unwrap()
}

#[test]
fn define_and_call() {
    let t = "{% macro greet(name, punct='!') %}Hello {{ name }}{{ punct }}{% endmacro %}{{ greet('Ann') }} {{ greet('Bob', '?') }} {{ greet(punct='.', name='Cy') }}";
    assert_eq!(render(t, "{}"), "Hello Ann! Hello Bob? Hello Cy.");
}

#[test]
fn missing_arguments_are_none() {
    assert_eq!(render("{% macro m(a, b) %}[{{ a }}|{{ b }}]{% endmacro %}{{ m(1) }}", "{}"), "[1|]");
}

#[test]
fn too_many_arguments() {
    let e = Engine::new(MemoryLoader::new())
        .render_str("{% macro m(a) %}{% endmacro %}{{ m(1, 2) }}", &ctx("{}"))
        .unwrap_err();
    assert_eq!(e.kind, ErrorKind::Type);
    let e2 = Engine::new(MemoryLoader::new())
        .render_str("{% macro m(a) %}{% endmacro %}{{ m(z=1) }}", &ctx("{}"))
        .unwrap_err();
    assert!(e2.message.contains("no parameter 'z'"));
}

#[test]
fn macros_see_globals_but_not_caller_locals() {
    let t = "{% macro m() %}[{{ g }}|{{ local }}]{% endmacro %}{% for i in [1] %}{% set local = 'L' %}{{ m() }}{% endfor %}";
    assert_eq!(render(t, r#"{"g": "G"}"#), "[G|]");
}

#[test]
fn defaults_can_reference_context() {
    assert_eq!(render("{% macro m(x=site ~ '!') %}{{ x }}{% endmacro %}{{ m() }}", r#"{"site": "S"}"#), "S!");
}

#[test]
fn recursive_macro() {
    let t = "{% macro tree(n) %}{{ n.name }}{% if n.kids %}({% for k in n.kids %}{{ tree(k) }}{% endfor %}){% endif %}{% endmacro %}{{ tree(root) }}";
    let j = r#"{"root": {"name": "a", "kids": [{"name": "b"}, {"name": "c", "kids": [{"name": "d"}]}]}}"#;
    assert_eq!(render(t, j), "a(bc(d))");
}

#[test]
fn runaway_recursion_is_stopped() {
    let cfg = Config { max_depth: 20, ..Config::default() };
    let e = Engine::with_config(MemoryLoader::new(), cfg);
    let err = e.render_str("{% macro f() %}{{ f() }}{% endmacro %}{{ f() }}", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Recursion);
}

#[test]
fn macro_output_is_safe() {
    let e = engine(&[("p.html", "{% macro b(t) %}<b>{{ t }}</b>{% endmacro %}{{ b(x) }}")]);
    assert_eq!(e.render("p.html", &ctx(r#"{"x": "<"}"#)).unwrap(), "<b>&lt;</b>");
}

#[test]
fn import_as_namespace() {
    let e = engine(&[
        ("forms.html", "{% macro input(name, value='') %}<input name=\"{{ name }}\" value=\"{{ value }}\">{% endmacro %}{% macro label(t) %}<label>{{ t }}</label>{% endmacro %}"),
        ("page.html", "{% import 'forms.html' as f %}{{ f.label('Q') }}{{ f.input('q', v) }}"),
    ]);
    assert_eq!(
        e.render("page.html", &ctx(r#"{"v": "a\"b"}"#)).unwrap(),
        "<label>Q</label><input name=\"q\" value=\"a&quot;b\">"
    );
}

#[test]
fn from_import_with_alias() {
    let e = engine(&[
        ("m.txt", "{% macro one() %}1{% endmacro %}{% macro two() %}2{% endmacro %}"),
        ("p.txt", "{% from 'm.txt' import one, two as deux %}{{ one() }}{{ deux() }}"),
    ]);
    assert_eq!(e.render("p.txt", &ctx("{}")).unwrap(), "12");
}

#[test]
fn from_import_unknown_name() {
    let e = engine(&[("m.txt", ""), ("p.txt", "{% from 'm.txt' import nope %}")]);
    let err = e.render("p.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::NotFound);
    assert!(err.message.contains("nope"));
}

#[test]
fn imported_macro_calls_sibling_macro() {
    let e = engine(&[
        (
            "lib.txt",
            "{% macro inner(x) %}<{{ x }}>{% endmacro %}{% macro outer(x) %}{{ inner(x) }}{{ inner(x) }}{% endmacro %}",
        ),
        ("p.txt", "{% from 'lib.txt' import outer %}{{ outer(1) }}"),
    ]);
    assert_eq!(e.render("p.txt", &ctx("{}")).unwrap(), "<1><1>");
}

#[test]
fn imported_macro_escapes_by_its_own_template() {
    let e = engine(&[
        ("lib.txt", "{% macro raw(x) %}{{ x }}{% endmacro %}"),
        ("page.html", "{% import 'lib.txt' as l %}{{ l.raw(x) }}|{{ x }}"),
    ]);
    assert_eq!(e.render("page.html", &ctx(r#"{"x": "<"}"#)).unwrap(), "<|&lt;");
}

#[test]
fn import_relative_to_importing_template() {
    let e = engine(&[
        ("admin/widgets.txt", "{% macro w() %}admin-widget{% endmacro %}"),
        ("admin/panel.txt", "{% import 'widgets.txt' as ui %}{{ ui.w() }}"),
        ("lib/fmt.txt", "{% macro money(n) %}${{ n }}{% endmacro %}"),
        ("admin/report.txt", "{% from '../lib/fmt.txt' import money %}{{ money(5) }}"),
    ]);
    assert_eq!(e.render("admin/panel.txt", &ctx("{}")).unwrap(), "admin-widget");
    assert_eq!(e.render("admin/report.txt", &ctx("{}")).unwrap(), "$5");
}

#[test]
fn calling_a_non_macro_fails() {
    let e = Engine::new(MemoryLoader::new()).render_str("{{ x() }}", &ctx(r#"{"x": 1}"#)).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Type);
    assert!(e.message.contains("not callable"));
}

#[test]
fn macro_in_child_template_used_in_block() {
    let e = engine(&[
        ("base.txt", "[{% block b %}{% endblock %}]"),
        ("child.txt", "{% extends 'base.txt' %}{% macro star(x) %}*{{ x }}*{% endmacro %}{% block b %}{{ star('hi') }}{% endblock %}"),
    ]);
    assert_eq!(e.render("child.txt", &ctx("{}")).unwrap(), "[*hi*]");
}
