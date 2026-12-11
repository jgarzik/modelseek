use std::fs;
use std::path::PathBuf;
use stencil::{parse_json, Engine, ErrorKind, FileLoader, Loader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let p = std::env::temp_dir().join(format!("stencil-test-{}-{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    fn write(&self, rel: &str, content: &str) {
        let p = self.0.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(p, content).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn loads_from_disk() {
    let d = TempDir::new("basic");
    d.write("hello.txt", "Hello {{ who }}");
    let e = Engine::new(FileLoader::new(&d.0));
    assert_eq!(e.render("hello.txt", &ctx(r#"{"who": "disk"}"#)).unwrap(), "Hello disk");
}

#[test]
fn relative_includes_and_layouts_on_disk() {
    let d = TempDir::new("layout");
    d.write("base.html", "<body>{% block content %}{% endblock %}</body>");
    d.write(
        "blog/post.html",
        "{% extends '/base.html' %}{% block content %}{% include 'meta.html' %}{{ body }}{% endblock %}",
    );
    d.write("blog/meta.html", "<i>{{ author }}</i>");
    let e = Engine::new(FileLoader::new(&d.0));
    let out = e.render("blog/post.html", &ctx(r#"{"author": "A&B", "body": "text"}"#)).unwrap();
    assert_eq!(out, "<body><i>A&amp;B</i>text</body>");
}

#[test]
fn missing_file() {
    let d = TempDir::new("missing");
    let e = Engine::new(FileLoader::new(&d.0));
    assert_eq!(e.render("nope.txt", &ctx("{}")).unwrap_err().kind, ErrorKind::NotFound);
}

#[test]
fn directory_is_not_a_template() {
    let d = TempDir::new("dir");
    d.write("sub/x.txt", "x");
    let l = FileLoader::new(&d.0);
    assert!(!l.exists("sub"));
    assert!(l.exists("sub/x.txt"));
}

#[test]
fn clear_cache_picks_up_changes() {
    let d = TempDir::new("reload");
    d.write("t.txt", "v1");
    let e = Engine::new(FileLoader::new(&d.0));
    assert_eq!(e.render("t.txt", &ctx("{}")).unwrap(), "v1");
    d.write("t.txt", "v2");
    assert_eq!(e.render("t.txt", &ctx("{}")).unwrap(), "v1");
    e.clear_cache();
    assert_eq!(e.render("t.txt", &ctx("{}")).unwrap(), "v2");
}

#[test]
fn top_level_names_are_normalized() {
    let d = TempDir::new("norm");
    d.write("a/b.txt", "B");
    let e = Engine::new(FileLoader::new(&d.0));
    assert_eq!(e.render("./a//b.txt", &ctx("{}")).unwrap(), "B");
    assert_eq!(e.render("/a/b.txt", &ctx("{}")).unwrap(), "B");
    assert_eq!(e.render("a/../a/b.txt", &ctx("{}")).unwrap(), "B");
    assert_eq!(e.cached_templates(), 1);
}
