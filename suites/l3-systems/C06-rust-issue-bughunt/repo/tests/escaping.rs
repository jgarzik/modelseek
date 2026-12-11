use stencil::{parse_json, AutoEscape, Config, Engine, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn engine(files: &[(&str, &str)]) -> Engine {
    Engine::new(MemoryLoader::from_pairs(files.iter().copied()))
}

const EVIL: &str = r#"{"x": "<b>\"Tom\" & 'Jerry'</b>"}"#;

#[test]
fn html_templates_escape_output() {
    let e = engine(&[("p.html", "{{ x }}")]);
    assert_eq!(e.render("p.html", &ctx(EVIL)).unwrap(), "&lt;b&gt;&quot;Tom&quot; &amp; &#39;Jerry&#39;&lt;/b&gt;");
}

#[test]
fn text_templates_do_not_escape() {
    let e = engine(&[("p.txt", "{{ x }}")]);
    assert_eq!(e.render("p.txt", &ctx(EVIL)).unwrap(), "<b>\"Tom\" & 'Jerry'</b>");
}

#[test]
fn extension_matching() {
    let e = engine(&[("a.HTM", "{{ x }}"), ("b.svg", "{{ x }}"), ("c.html.txt", "{{ x }}"), ("dir.html/d", "{{ x }}")]);
    let c = ctx(r#"{"x": "<"}"#);
    assert_eq!(e.render("a.HTM", &c).unwrap(), "&lt;");
    assert_eq!(e.render("b.svg", &c).unwrap(), "&lt;");
    assert_eq!(e.render("c.html.txt", &c).unwrap(), "<");
    assert_eq!(e.render("dir.html/d", &c).unwrap(), "<");
}

#[test]
fn literal_text_is_never_escaped() {
    let e = engine(&[("p.html", "<p>&amp;</p>{{ '<' }}")]);
    assert_eq!(e.render("p.html", &ctx("{}")).unwrap(), "<p>&amp;</p>&lt;");
}

#[test]
fn safe_and_escape_filters() {
    let e =
        engine(&[("p.html", "{{ x | safe }}|{{ x | e }}|{{ x | escape | escape }}"), ("p.txt", "{{ x | escape }}")]);
    let c = ctx(r#"{"x": "<i>"}"#);
    assert_eq!(e.render("p.html", &c).unwrap(), "<i>|&lt;i&gt;|&lt;i&gt;");
    assert_eq!(e.render("p.txt", &c).unwrap(), "&lt;i&gt;");
}

#[test]
fn safe_values_from_rust() {
    let e = engine(&[("p.html", "{{ a }}{{ b }}")]);
    let c = Value::map([("a", Value::safe("<hr>")), ("b", Value::from("<hr>"))]);
    assert_eq!(e.render("p.html", &c).unwrap(), "<hr>&lt;hr&gt;");
}

#[test]
fn safe_survives_case_filters_only() {
    let e = engine(&[("p.html", "{{ x | safe | upper }}|{{ x | safe | replace('i', 'b') }}")]);
    assert_eq!(e.render("p.html", &ctx(r#"{"x": "<i>"}"#)).unwrap(), "<I>|&lt;b&gt;");
}

#[test]
fn autoescape_block() {
    let e = engine(&[
        ("p.html", "{{ x }}{% autoescape false %}{{ x }}{% endautoescape %}{{ x }}"),
        ("q.txt", "{% autoescape true %}{{ x }}{% endautoescape %}"),
    ]);
    let c = ctx(r#"{"x": "<"}"#);
    assert_eq!(e.render("p.html", &c).unwrap(), "&lt;<&lt;");
    assert_eq!(e.render("q.txt", &c).unwrap(), "&lt;");
}

#[test]
fn autoescape_config_always_and_never() {
    let c = ctx(r#"{"x": "<"}"#);
    let files = MemoryLoader::new().with("p.txt", "{{ x }}").with("p.html", "{{ x }}");
    let always = Engine::with_config(files.clone(), Config { autoescape: AutoEscape::Always, ..Config::default() });
    assert_eq!(always.render("p.txt", &c).unwrap(), "&lt;");
    let never = Engine::with_config(files, Config { autoescape: AutoEscape::Never, ..Config::default() });
    assert_eq!(never.render("p.html", &c).unwrap(), "<");
}

#[test]
fn included_partial_uses_its_own_escaping() {
    let e = engine(&[("page.html", "[{{ x }}]{% include 'note.txt' %}"), ("note.txt", "({{ x }})")]);
    assert_eq!(e.render("page.html", &ctx(r#"{"x": "<"}"#)).unwrap(), "[&lt;](<)");
}

#[test]
fn set_block_in_html_is_safe() {
    let e = engine(&[("p.html", "{% set s %}<b>{{ x }}</b>{% endset %}{{ s }}")]);
    assert_eq!(e.render("p.html", &ctx(r#"{"x": "&"}"#)).unwrap(), "<b>&amp;</b>");
}

#[test]
fn concat_of_safe_strings_stays_safe() {
    let e = engine(&[("p.html", "{{ ('<a>' | safe) ~ ('<b>' | safe) }}{{ ('<a>' | safe) ~ '<b>' }}")]);
    assert_eq!(e.render("p.html", &ctx("{}")).unwrap(), "<a><b>&lt;a&gt;&lt;b&gt;");
}

#[test]
fn filter_block_output_is_not_double_escaped() {
    let e = engine(&[("p.html", "{% filter upper %}{{ x }}{% endfilter %}")]);
    assert_eq!(e.render("p.html", &ctx(r#"{"x": "<a>"}"#)).unwrap(), "&LT;A&GT;");
}
