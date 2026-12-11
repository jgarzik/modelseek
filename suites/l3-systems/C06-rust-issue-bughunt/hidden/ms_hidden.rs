// Hidden regression tests: template name resolution must depend on where a
// reference is written, regardless of what the engine resolved before.
use stencil::{parse_json, Engine, FileLoader, MemoryLoader, Value};
use std::fs;

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn engine(files: &[(&str, &str)]) -> Engine {
    Engine::new(MemoryLoader::from_pairs(files.iter().copied()))
}

fn site_admin() -> Engine {
    engine(&[
        ("site/index.html", "<header>{% include 'nav.html' %}</header><h1>{{ title }}</h1>"),
        ("site/nav.html", "<a href=\"/\">Home</a> <a href=\"/blog\">Blog</a>"),
        ("admin/index.html", "<header>{% include 'nav.html' %}</header><h1>Admin: {{ title }}</h1>"),
        ("admin/nav.html", "<a href=\"/admin/users\">Users</a> <a href=\"/logout\">Log out</a>"),
    ])
}

#[test]
fn hidden_reported_site_then_admin() {
    let e = site_admin();
    let c = ctx(r#"{"title": "Dash"}"#);
    let site = e.render("site/index.html", &c).unwrap();
    assert_eq!(site, "<header><a href=\"/\">Home</a> <a href=\"/blog\">Blog</a></header><h1>Dash</h1>");
    let admin = e.render("admin/index.html", &c).unwrap();
    assert_eq!(admin, "<header><a href=\"/admin/users\">Users</a> <a href=\"/logout\">Log out</a></header><h1>Admin: Dash</h1>");
    assert_eq!(e.render("site/index.html", &c).unwrap(), site);
}

#[test]
fn hidden_reported_admin_then_site() {
    let e = site_admin();
    let c = ctx(r#"{"title": "T"}"#);
    assert!(e.render("admin/index.html", &c).unwrap().contains("Users"));
    let site = e.render("site/index.html", &c).unwrap();
    assert!(site.contains("Home") && !site.contains("Users"), "{}", site);
}

#[test]
fn hidden_same_relative_name_twice_in_one_render() {
    let e = engine(&[
        ("page.txt", "{% include 'a/box.txt' %}|{% include 'b/box.txt' %}"),
        ("a/box.txt", "A:{% include 'inner.txt' %}"),
        ("a/inner.txt", "a-inner"),
        ("b/box.txt", "B:{% include 'inner.txt' %}"),
        ("b/inner.txt", "b-inner"),
    ]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "A:a-inner|B:b-inner");
}

#[test]
fn hidden_include_in_loop_across_directories() {
    let e = engine(&[
        ("grid.txt", "{% for d in dirs %}[{% include d ~ '/row.txt' %}]{% endfor %}"),
        ("red/row.txt", "{% include 'cell.txt' %}"),
        ("red/cell.txt", "R"),
        ("green/row.txt", "{% include 'cell.txt' %}"),
        ("green/cell.txt", "G"),
        ("blue/row.txt", "{% include 'cell.txt' %}"),
        ("cell.txt", "root-cell"),
    ]);
    let out = e.render("grid.txt", &ctx(r#"{"dirs": ["red", "green", "blue", "red", "blue", "green"]}"#)).unwrap();
    assert_eq!(out, "[R][G][root-cell][R][root-cell][G]");
}

#[test]
fn hidden_root_fallback_then_sibling() {
    let e = engine(&[
        ("index.txt", "home+{% include 'footer.txt' %}"),
        ("footer.txt", "root-footer"),
        ("blog/post.txt", "post+{% include 'footer.txt' %}"),
        ("blog/footer.txt", "blog-footer"),
    ]);
    assert_eq!(e.render("index.txt", &ctx("{}")).unwrap(), "home+root-footer");
    assert_eq!(e.render("blog/post.txt", &ctx("{}")).unwrap(), "post+blog-footer");
    assert_eq!(e.render("index.txt", &ctx("{}")).unwrap(), "home+root-footer");
}

#[test]
fn hidden_sibling_then_root_fallback() {
    let e = engine(&[
        ("blog/post.txt", "post+{% include 'footer.txt' %}"),
        ("blog/footer.txt", "blog-footer"),
        ("docs/page.txt", "docs+{% include 'footer.txt' %}"),
        ("footer.txt", "root-footer"),
    ]);
    assert_eq!(e.render("blog/post.txt", &ctx("{}")).unwrap(), "post+blog-footer");
    assert_eq!(e.render("docs/page.txt", &ctx("{}")).unwrap(), "docs+root-footer");
}

#[test]
fn hidden_extends_same_name_in_different_directories() {
    let e = engine(&[
        ("shop/layout.html", "SHOP<{% block c %}{% endblock %}>"),
        ("shop/cart.html", "{% extends 'layout.html' %}{% block c %}cart{% endblock %}"),
        ("blog/layout.html", "BLOG<{% block c %}{% endblock %}>"),
        ("blog/post.html", "{% extends 'layout.html' %}{% block c %}post{% endblock %}"),
        ("layout.html", "ROOT<{% block c %}{% endblock %}>"),
        ("about.html", "{% extends 'layout.html' %}{% block c %}about{% endblock %}"),
    ]);
    let c = ctx("{}");
    assert_eq!(e.render("shop/cart.html", &c).unwrap(), "SHOP<cart>");
    assert_eq!(e.render("blog/post.html", &c).unwrap(), "BLOG<post>");
    assert_eq!(e.render("about.html", &c).unwrap(), "ROOT<about>");
    assert_eq!(e.render("shop/cart.html", &c).unwrap(), "SHOP<cart>");
}

#[test]
fn hidden_import_same_name_in_different_directories() {
    let e = engine(&[
        ("admin/widgets.txt", "{% macro badge(x) %}[admin:{{ x }}]{% endmacro %}"),
        ("admin/panel.txt", "{% import 'widgets.txt' as w %}{{ w.badge(1) }}"),
        ("public/widgets.txt", "{% macro badge(x) %}(public:{{ x }}){% endmacro %}"),
        ("public/panel.txt", "{% import 'widgets.txt' as w %}{{ w.badge(2) }}"),
        ("public/list.txt", "{% from 'widgets.txt' import badge %}{{ badge(3) }}"),
        ("admin/list.txt", "{% from 'widgets.txt' import badge %}{{ badge(4) }}"),
    ]);
    let c = ctx("{}");
    assert_eq!(e.render("admin/panel.txt", &c).unwrap(), "[admin:1]");
    assert_eq!(e.render("public/panel.txt", &c).unwrap(), "(public:2)");
    assert_eq!(e.render("public/list.txt", &c).unwrap(), "(public:3)");
    assert_eq!(e.render("admin/list.txt", &c).unwrap(), "[admin:4]");
}

#[test]
fn hidden_dot_dot_relative_to_each_origin() {
    let e = engine(&[
        ("a/x/page.txt", "{% include '../part.txt' %}"),
        ("a/part.txt", "a-part"),
        ("b/y/page.txt", "{% include '../part.txt' %}"),
        ("b/part.txt", "b-part"),
        ("both.txt", "{% include 'a/x/page.txt' %}+{% include 'b/y/page.txt' %}"),
    ]);
    let c = ctx("{}");
    assert_eq!(e.render("a/x/page.txt", &c).unwrap(), "a-part");
    assert_eq!(e.render("b/y/page.txt", &c).unwrap(), "b-part");
    assert_eq!(e.render("both.txt", &c).unwrap(), "a-part+b-part");
}

#[test]
fn hidden_macro_body_and_caller_resolve_independently() {
    let e = engine(&[
        ("ui/macros.txt", "{% macro button(t) %}{% include 'icon.txt' %}{{ t }}{% endmacro %}"),
        ("ui/icon.txt", "<ui-icon>"),
        ("icon.txt", "<root-icon>"),
        ("page.txt", "{% from 'ui/macros.txt' import button %}{% include 'icon.txt' %}|{{ button('Go') }}|{% include 'icon.txt' %}"),
    ]);
    assert_eq!(e.render("page.txt", &ctx("{}")).unwrap(), "<root-icon>|<ui-icon>Go|<root-icon>");
}

#[test]
fn hidden_parent_layout_and_child_block_resolve_independently() {
    let e = engine(&[
        ("layout.txt", "{% include 'head.txt' %}/{% block body %}{% endblock %}/{% include 'head.txt' %}"),
        ("head.txt", "root-head"),
        ("blog/post.txt", "{% extends '/layout.txt' %}{% block body %}{% include 'head.txt' %}{% endblock %}"),
        ("blog/head.txt", "blog-head"),
    ]);
    assert_eq!(e.render("blog/post.txt", &ctx("{}")).unwrap(), "root-head/blog-head/root-head");
}

#[test]
fn hidden_memo_still_avoids_repeat_probes() {
    let e = site_admin();
    let c = ctx(r#"{"title": "x"}"#);
    e.render("site/index.html", &c).unwrap();
    e.render("admin/index.html", &c).unwrap();
    let probes = e.resolver_probes();
    for _ in 0..3 {
        e.render("admin/index.html", &c).unwrap();
        e.render("site/index.html", &c).unwrap();
    }
    assert_eq!(e.resolver_probes(), probes, "repeat renders must be served from the resolution memo");
}

#[test]
fn hidden_file_loader_sections() {
    let root = std::env::temp_dir().join(format!("stencil-hidden-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    for (rel, body) in [
        ("shop/index.txt", "shop:{% include 'menu.txt' %}"),
        ("shop/menu.txt", "S-MENU"),
        ("help/index.txt", "help:{% include 'menu.txt' %}"),
        ("help/menu.txt", "H-MENU"),
    ] {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, body).unwrap();
    }
    let e = Engine::new(FileLoader::new(&root));
    let c = ctx("{}");
    let a = e.render("shop/index.txt", &c).unwrap();
    let b = e.render("help/index.txt", &c).unwrap();
    let _ = fs::remove_dir_all(&root);
    assert_eq!(a, "shop:S-MENU");
    assert_eq!(b, "help:H-MENU");
}
