use stencil::{parse_json, Config, Engine, ErrorKind, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn engine(files: &[(&str, &str)]) -> Engine {
    Engine::new(MemoryLoader::from_pairs(files.iter().copied()))
}

#[test]
fn include_shares_context() {
    let e = engine(&[("page.txt", "<{% include 'part.txt' %}>"), ("part.txt", "{{ name }}")]);
    assert_eq!(e.render("page.txt", &ctx(r#"{"name": "N"}"#)).unwrap(), "<N>");
}

#[test]
fn include_sees_loop_and_set_variables() {
    let e = engine(&[
        ("page.txt", "{% set sep = ';' %}{% for u in users %}{% include 'row.txt' %}{% endfor %}"),
        ("row.txt", "{{ loop.index }}:{{ u }}{{ sep }}"),
    ]);
    assert_eq!(e.render("page.txt", &ctx(r#"{"users": ["a", "b"]}"#)).unwrap(), "1:a;2:b;");
}

#[test]
fn include_does_not_leak_assignments() {
    let e = engine(&[("page.txt", "{% include 'p.txt' %}[{{ x }}]"), ("p.txt", "{% set x = 1 %}{{ x }}")]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "1[]");
}

#[test]
fn include_without_context() {
    let mut e = engine(&[
        ("page.txt", "{% set local = 'L' %}{% include 'p.txt' without context %}"),
        ("p.txt", "[{{ local }}{{ name }}{{ g }}]"),
    ]);
    e.add_global("g", "G");
    assert_eq!(e.render("page.txt", &ctx(r#"{"name": "N"}"#)).unwrap(), "[G]");
}

#[test]
fn include_with_context_keyword() {
    let e = engine(&[("page.txt", "{% include 'p.txt' with context %}"), ("p.txt", "{{ name }}")]);
    assert_eq!(e.render("page.txt", &ctx(r#"{"name": "N"}"#)).unwrap(), "N");
}

#[test]
fn ignore_missing() {
    let e = engine(&[("page.txt", "a{% include 'nope.txt' ignore missing %}b")]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "ab");
}

#[test]
fn missing_include_is_located_at_the_tag() {
    let e = engine(&[("dir/page.txt", "line1\n  {% include 'nope.txt' %}")]);
    let err = e.render("dir/page.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::NotFound);
    assert_eq!(err.template.as_deref(), Some("dir/page.txt"));
    assert_eq!((err.line, err.col), (Some(2), Some(6)));
    assert!(err.message.contains("'nope.txt' (included from 'dir/page.txt')"), "{}", err.message);
    assert!(err.message.contains("tried: dir/nope.txt, nope.txt"), "{}", err.message);
}

#[test]
fn include_first_existing_from_list() {
    let e =
        engine(&[("page.txt", "{% include ['a.txt', 'b.txt'] %}{% include names %}"), ("b.txt", "B"), ("c.txt", "C")]);
    assert_eq!(e.render("page.txt", &ctx(r#"{"names": ["x.txt", "c.txt"]}"#)).unwrap(), "BC");
}

#[test]
fn dynamic_include_name() {
    let e = engine(&[("page.txt", "{% include kind ~ '.txt' %}"), ("note.txt", "NOTE"), ("warn.txt", "WARN")]);
    assert_eq!(e.render("page.txt", &ctx(r#"{"kind": "warn"}"#)).unwrap(), "WARN");
    assert_eq!(e.render("page.txt", &ctx(r#"{"kind": "note"}"#)).unwrap(), "NOTE");
}

#[test]
fn include_target_must_be_string_or_list() {
    let e = engine(&[("page.txt", "{% include 5 %}")]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap_err().kind, ErrorKind::Type);
}

#[test]
fn relative_include_prefers_sibling() {
    let e = engine(&[("docs/index.txt", "{% include 'toc.txt' %}"), ("docs/toc.txt", "docs-toc")]);
    assert_eq!(e.render("docs/index.txt", &ctx("{}")).unwrap(), "docs-toc");
}

#[test]
fn relative_include_falls_back_to_root() {
    let e = engine(&[("docs/index.txt", "{% include 'legal.txt' %}"), ("legal.txt", "root-legal")]);
    assert_eq!(e.render("docs/index.txt", &ctx("{}")).unwrap(), "root-legal");
}

#[test]
fn sibling_shadows_root_template() {
    let e = engine(&[
        ("docs/index.txt", "{% include 'banner.txt' %}"),
        ("docs/banner.txt", "docs-banner"),
        ("banner.txt", "root-banner"),
    ]);
    assert_eq!(e.render("docs/index.txt", &ctx("{}")).unwrap(), "docs-banner");
    assert_eq!(e.render("banner.txt", &ctx("{}")).unwrap(), "root-banner");
}

#[test]
fn absolute_include_skips_sibling() {
    let e = engine(&[
        ("docs/index.txt", "{% include '/banner.txt' %}"),
        ("docs/banner.txt", "docs-banner"),
        ("banner.txt", "root-banner"),
    ]);
    assert_eq!(e.render("docs/index.txt", &ctx("{}")).unwrap(), "root-banner");
}

#[test]
fn dot_dot_and_dot_components() {
    let e = engine(&[
        ("a/b/page.txt", "{% include '../shared.txt' %}|{% include './local.txt' %}|{% include '../../top.txt' %}"),
        ("a/shared.txt", "shared"),
        ("a/b/local.txt", "local"),
        ("top.txt", "top"),
    ]);
    assert_eq!(e.render("a/b/page.txt", &ctx("{}")).unwrap(), "shared|local|top");
}

#[test]
fn climbing_above_root_is_rejected() {
    let e = engine(&[("page.txt", "{% include '../secret.txt' %}")]);
    let err = e.render("page.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::NotFound);
    assert!(err.message.contains("escapes the template root"), "{}", err.message);
}

#[test]
fn nested_includes_resolve_from_the_including_file() {
    let e = engine(&[
        ("pages/home.txt", "H[{% include '../widgets/card.txt' %}]"),
        ("widgets/card.txt", "card({% include 'card_body.txt' %})"),
        ("widgets/card_body.txt", "body"),
    ]);
    assert_eq!(e.render("pages/home.txt", &ctx("{}")).unwrap(), "H[card(body)]");
}

#[test]
fn include_in_overridden_block_resolves_from_child() {
    let e = engine(&[
        ("layout.txt", "<{% block main %}{% endblock %}>"),
        ("blog/post.txt", "{% extends '/layout.txt' %}{% block main %}{% include 'byline.txt' %}{% endblock %}"),
        ("blog/byline.txt", "by me"),
    ]);
    assert_eq!(e.render("blog/post.txt", &ctx("{}")).unwrap(), "<by me>");
}

#[test]
fn include_in_parent_layout_resolves_from_parent() {
    let e = engine(&[
        ("themes/dark/layout.txt", "{% include 'head.txt' %}|{% block b %}{% endblock %}"),
        ("themes/dark/head.txt", "dark-head"),
        ("site/page.txt", "{% extends '../themes/dark/layout.txt' %}{% block b %}page{% endblock %}"),
    ]);
    assert_eq!(e.render("site/page.txt", &ctx("{}")).unwrap(), "dark-head|page");
}

#[test]
fn macro_body_includes_resolve_from_macro_template() {
    let e = engine(&[
        ("ui/macros.txt", "{% macro icon(n) %}{% include 'icon_svg.txt' %}:{{ n }}{% endmacro %}"),
        ("ui/icon_svg.txt", "<svg/>"),
        ("page.txt", "{% from 'ui/macros.txt' import icon %}{{ icon('x') }}"),
    ]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "<svg/>:x");
}

#[test]
fn render_str_resolves_from_root() {
    let e = engine(&[("snippet.txt", "S{{ n }}")]);
    assert_eq!(e.render_str("[{% include 'snippet.txt' %}]", &ctx(r#"{"n": 1}"#)).unwrap(), "[S1]");
}

#[test]
fn self_include_hits_depth_limit() {
    let cfg = Config { max_depth: 10, ..Config::default() };
    let e = Engine::with_config(MemoryLoader::new().with("loop.txt", "x{% include 'loop.txt' %}"), cfg);
    let err = e.render("loop.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Recursion);
}

#[test]
fn conditional_recursive_include_terminates() {
    let e = engine(&[("count.txt", "{{ n }}{% if n > 0 %}{% set n = n - 1 %}{% include 'count.txt' %}{% endif %}")]);
    assert_eq!(e.render("count.txt", &ctx(r#"{"n": 3}"#)).unwrap(), "3210");
}

#[test]
fn templates_are_cached_by_path() {
    let e = engine(&[("a.txt", "{% include 'b.txt' %}{% include 'b.txt' %}"), ("b.txt", "b")]);
    assert_eq!(e.cached_templates(), 0);
    assert_eq!(e.render("a.txt", &ctx("{}")).unwrap(), "bb");
    assert_eq!(e.cached_templates(), 2);
    assert_eq!(e.render("a.txt", &ctx("{}")).unwrap(), "bb");
    assert_eq!(e.cached_templates(), 2);
    e.clear_cache();
    assert_eq!(e.cached_templates(), 0);
}

#[test]
fn name_resolution_is_memoized() {
    let e =
        engine(&[("site/list.txt", "{% for i in range(50) %}{% include 'item.txt' %}{% endfor %}"), ("item.txt", ".")]);
    assert_eq!(e.render("site/list.txt", &ctx("{}")).unwrap(), ".".repeat(50));
    let after_first = e.resolver_probes();
    // site/list.txt (1 probe) + item.txt (site/item.txt miss, item.txt hit)
    assert_eq!(after_first, 3);
    assert_eq!(e.render("site/list.txt", &ctx("{}")).unwrap(), ".".repeat(50));
    assert_eq!(e.resolver_probes(), after_first, "a repeated render must not probe the loader again");
    e.clear_cache();
    e.render("site/list.txt", &ctx("{}")).unwrap();
    assert_eq!(e.resolver_probes(), after_first * 2);
}

#[test]
fn included_template_may_extend() {
    let e = engine(&[
        ("frame.txt", "({% block x %}{% endblock %})"),
        ("card.txt", "{% extends 'frame.txt' %}{% block x %}{{ v }}{% endblock %}"),
        ("page.txt", "{% for v in [1, 2] %}{% include 'card.txt' %}{% endfor %}"),
    ]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "(1)(2)");
}

#[test]
fn include_inside_block_of_included_extending_template() {
    let e = engine(&[
        ("outer.txt", "O[{% block o %}{% endblock %}]"),
        ("page.txt", "{% extends 'outer.txt' %}{% block o %}{% include 'card.txt' %}{% endblock %}"),
        ("frame.txt", "F({% block f %}{% endblock %})"),
        ("card.txt", "{% extends 'frame.txt' %}{% block f %}c{% endblock %}"),
    ]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "O[F(c)]");
}
