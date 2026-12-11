use stencil::{parse_json, Engine, ErrorKind, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn engine(files: &[(&str, &str)]) -> Engine {
    Engine::new(MemoryLoader::from_pairs(files.iter().copied()))
}

const BASE: &str = "<h1>{% block title %}Default{% endblock %}</h1>\n<main>{% block body %}{% endblock %}</main>";

#[test]
fn child_overrides_blocks() {
    let e = engine(&[
        ("base.html", BASE),
        (
            "page.html",
            "{% extends 'base.html' %}{% block title %}Page{% endblock %}{% block body %}Hi {{ who }}{% endblock %}",
        ),
    ]);
    assert_eq!(e.render("page.html", &ctx(r#"{"who": "<x>"}"#)).unwrap(), "<h1>Page</h1>\n<main>Hi &lt;x&gt;</main>");
}

#[test]
fn missing_override_uses_parent_default() {
    let e = engine(&[("base.html", BASE), ("page.html", "{% extends 'base.html' %}{% block body %}B{% endblock %}")]);
    assert_eq!(e.render("page.html", &ctx("{}")).unwrap(), "<h1>Default</h1>\n<main>B</main>");
}

#[test]
fn content_outside_blocks_in_child_is_ignored() {
    let e = engine(&[
        ("base.html", BASE),
        ("page.html", "junk {% extends 'base.html' %} more junk {% block body %}B{% endblock %} tail"),
    ]);
    assert_eq!(e.render("page.html", &ctx("{}")).unwrap(), "<h1>Default</h1>\n<main>B</main>");
}

#[test]
fn super_calls_parent_block() {
    let e = engine(&[
        ("base.txt", "[{% block b %}base{% endblock %}]"),
        ("mid.txt", "{% extends 'base.txt' %}{% block b %}mid+{{ super() }}{% endblock %}"),
        ("leaf.txt", "{% extends 'mid.txt' %}{% block b %}leaf+{{ super() }}{% endblock %}"),
    ]);
    assert_eq!(e.render("leaf.txt", &ctx("{}")).unwrap(), "[leaf+mid+base]");
    assert_eq!(e.render("mid.txt", &ctx("{}")).unwrap(), "[mid+base]");
}

#[test]
fn super_skips_levels_without_the_block() {
    let e = engine(&[
        ("a.txt", "{% block x %}A{% endblock %}"),
        ("b.txt", "{% extends 'a.txt' %}"),
        ("c.txt", "{% extends 'b.txt' %}{% block x %}C{{ super() }}{% endblock %}"),
    ]);
    assert_eq!(e.render("c.txt", &ctx("{}")).unwrap(), "CA");
}

#[test]
fn super_without_parent_block_errors() {
    let e = engine(&[("a.txt", "{% block x %}{{ super() }}{% endblock %}")]);
    let err = e.render("a.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Syntax);
    assert!(err.message.contains("no parent block"));
}

#[test]
fn nested_blocks_can_be_overridden_independently() {
    let e = engine(&[
        ("base.txt", "{% block outer %}<{% block inner %}i{% endblock %}>{% endblock %}"),
        ("c1.txt", "{% extends 'base.txt' %}{% block inner %}I{% endblock %}"),
        ("c2.txt", "{% extends 'base.txt' %}{% block outer %}({% block inner %}x{% endblock %}){% endblock %}"),
        ("c3.txt", "{% extends 'c2.txt' %}{% block inner %}y{% endblock %}"),
    ]);
    assert_eq!(e.render("c1.txt", &ctx("{}")).unwrap(), "<I>");
    assert_eq!(e.render("c2.txt", &ctx("{}")).unwrap(), "(x)");
    assert_eq!(e.render("c3.txt", &ctx("{}")).unwrap(), "(y)");
}

#[test]
fn blocks_see_context_and_loop_variables() {
    let e = engine(&[
        ("base.txt", "{% for item in items %}{% block row %}{% endblock %};{% endfor %}"),
        ("list.txt", "{% extends 'base.txt' %}{% block row %}{{ loop.index }}={{ item }}{% endblock %}"),
    ]);
    assert_eq!(e.render("list.txt", &ctx(r#"{"items": ["a", "b"]}"#)).unwrap(), "1=a;2=b;");
}

#[test]
fn child_top_level_set_is_visible_in_blocks_and_parent() {
    let e = engine(&[
        ("base.txt", "{{ title }}|{% block b %}{% endblock %}"),
        ("child.txt", "{% extends 'base.txt' %}{% set title = 'T' %}{% block b %}{{ title }}!{% endblock %}"),
    ]);
    assert_eq!(e.render("child.txt", &ctx("{}")).unwrap(), "T|T!");
}

#[test]
fn dynamic_extends_target() {
    let e = engine(&[
        ("a.txt", "A{% block b %}{% endblock %}"),
        ("b.txt", "B{% block b %}{% endblock %}"),
        ("c.txt", "{% extends layout %}{% block b %}c{% endblock %}"),
    ]);
    assert_eq!(e.render("c.txt", &ctx(r#"{"layout": "a.txt"}"#)).unwrap(), "Ac");
    assert_eq!(e.render("c.txt", &ctx(r#"{"layout": "b.txt"}"#)).unwrap(), "Bc");
}

#[test]
fn extends_cycle_is_detected() {
    let e = engine(&[("a.txt", "{% extends 'b.txt' %}"), ("b.txt", "{% extends 'a.txt' %}")]);
    let err = e.render("a.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Recursion);
}

#[test]
fn extends_missing_parent() {
    let e = engine(&[("a.txt", "\n\n  {% extends 'nope.txt' %}")]);
    let err = e.render("a.txt", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::NotFound);
    assert_eq!(err.template.as_deref(), Some("a.txt"));
    assert_eq!(err.line, Some(3));
    assert!(err.message.contains("extended from 'a.txt'"), "{}", err.message);
}

#[test]
fn extends_relative_to_child_directory() {
    let e = engine(&[
        ("shop/layout.html", "SHOP[{% block c %}{% endblock %}]"),
        ("shop/cart.html", "{% extends 'layout.html' %}{% block c %}cart{% endblock %}"),
        ("base.html", "ROOT[{% block c %}{% endblock %}]"),
        ("shop/checkout.html", "{% extends '/base.html' %}{% block c %}co{% endblock %}"),
        ("shop/sub/item.html", "{% extends '../layout.html' %}{% block c %}item{% endblock %}"),
    ]);
    assert_eq!(e.render("shop/cart.html", &ctx("{}")).unwrap(), "SHOP[cart]");
    assert_eq!(e.render("shop/checkout.html", &ctx("{}")).unwrap(), "ROOT[co]");
    assert_eq!(e.render("shop/sub/item.html", &ctx("{}")).unwrap(), "SHOP[item]");
}

#[test]
fn duplicate_block_is_a_syntax_error() {
    let e = engine(&[("a.txt", "{% block x %}{% endblock %}{% block x %}{% endblock %}")]);
    assert_eq!(e.render("a.txt", &ctx("{}")).unwrap_err().kind, ErrorKind::Syntax);
}

#[test]
fn endblock_name_must_match() {
    let e = engine(&[("a.txt", "{% block x %}{% endblock x %}{% block y %}{% endblock x %}")]);
    let err = e.render("a.txt", &ctx("{}")).unwrap_err();
    assert!(err.message.contains("does not match"), "{}", err.message);
}

#[test]
fn block_escaping_follows_defining_template() {
    let e = engine(&[
        ("frame.txt", "{% block b %}{% endblock %}"),
        ("page.html", "{% extends 'frame.txt' %}{% block b %}{{ x }}{% endblock %}"),
    ]);
    assert_eq!(e.render("page.html", &ctx(r#"{"x": "<"}"#)).unwrap(), "&lt;");
}
