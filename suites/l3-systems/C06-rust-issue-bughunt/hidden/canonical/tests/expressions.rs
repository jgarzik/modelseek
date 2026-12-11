use stencil::{parse_json, Config, Engine, ErrorKind, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn render(src: &str, json: &str) -> String {
    Engine::new(MemoryLoader::new()).render_str(src, &ctx(json)).unwrap()
}

fn render_err(src: &str, json: &str) -> stencil::Error {
    Engine::new(MemoryLoader::new()).render_str(src, &ctx(json)).unwrap_err()
}

#[test]
fn literal_output() {
    assert_eq!(render("{{ 1 }} {{ 2.5 }} {{ \"s\" }} {{ 'q' }}", "{}"), "1 2.5 s q");
    assert_eq!(render("{{ true }} {{ false }} {{ none }}|", "{}"), "true false |");
}

#[test]
fn float_rendering_keeps_fraction() {
    assert_eq!(render("{{ 3.0 }} {{ 6 / 2 }} {{ 7 / 2 }}", "{}"), "3.0 3.0 3.5");
}

#[test]
fn variables_and_attributes() {
    let j = r#"{"user": {"name": "Ada", "langs": ["en", "fr"]}, "n": 3}"#;
    assert_eq!(render("{{ user.name }} {{ user['name'] }} {{ n }}", j), "Ada Ada 3");
    assert_eq!(render("{{ user.langs[1] }} {{ user.langs[-1] }} {{ user.langs.0 }}", j), "fr fr en");
}

#[test]
fn undefined_is_empty_by_default() {
    assert_eq!(render("[{{ missing }}][{{ missing.deeper }}][{{ x[3] }}]", r#"{"x": [1]}"#), "[][][]");
}

#[test]
fn strict_undefined_errors() {
    let cfg = Config { strict_undefined: true, ..Config::default() };
    let e = Engine::with_config(MemoryLoader::new(), cfg);
    let err = e.render_str("a\n  {{ nope }}", &ctx("{}")).unwrap_err();
    assert_eq!(err.kind, ErrorKind::Undefined);
    assert_eq!((err.line, err.col), (Some(2), Some(6)));
    assert!(e.render_str("{{ nope | default('x') }}", &ctx("{}")).is_ok());
    assert_eq!(e.render_str("{{ nope is defined }}", &ctx("{}")).unwrap(), "false");
}

#[test]
fn arithmetic() {
    assert_eq!(render("{{ 1 + 2 * 3 }} {{ (1 + 2) * 3 }} {{ 7 // 2 }} {{ 7 % 3 }} {{ -7 // 2 }}", "{}"), "7 9 3 1 -4");
    assert_eq!(render("{{ 1 + 0.5 }} {{ 2 * 1.5 }} {{ 10 - 2.5 }}", "{}"), "1.5 3.0 7.5");
    assert_eq!(render("{{ 'ab' + 'cd' }} {{ 'ab' * 3 }} {{ [1] + [2] }}", "{}"), "abcd ababab [1, 2]");
}

#[test]
fn unary_minus() {
    assert_eq!(render("{{ -n }} {{ - 3 }} {{ -(n + 1) }}", r#"{"n": 4}"#), "-4 -3 -5");
}

#[test]
fn division_by_zero_is_an_error() {
    let e = render_err("{{ 1 // 0 }}", "{}");
    assert_eq!(e.kind, ErrorKind::Type);
    assert!(e.message.contains("division by zero"));
    assert_eq!(render_err("{{ 1 / 0 }}", "{}").kind, ErrorKind::Type);
}

#[test]
fn concatenation() {
    assert_eq!(render("{{ 'a' ~ 1 ~ none ~ true }}", "{}"), "a1true");
}

#[test]
fn comparisons() {
    assert_eq!(
        render("{{ 1 < 2 }} {{ 2 <= 2 }} {{ 3 > 4 }} {{ 1 == 1.0 }} {{ 'a' != 'b' }}", "{}"),
        "true true false true true"
    );
    assert_eq!(render("{{ 'abc' < 'abd' }} {{ [1, 2] < [1, 3] }}", "{}"), "true true");
}

#[test]
fn comparing_unrelated_types_fails() {
    assert_eq!(render_err("{{ 1 < 'a' }}", "{}").kind, ErrorKind::Type);
}

#[test]
fn membership() {
    let j = r#"{"m": {"k": 1}, "l": [1, 2]}"#;
    assert_eq!(render("{{ 'k' in m }} {{ 2 in l }} {{ 3 not in l }} {{ 'ell' in 'hello' }}", j), "true true true true");
}

#[test]
fn boolean_logic_short_circuits() {
    let cfg = Config { strict_undefined: true, ..Config::default() };
    let e = Engine::with_config(MemoryLoader::new(), cfg);
    assert_eq!(e.render_str("{{ false and nope }} {{ true or nope }}", &ctx("{}")).unwrap(), "false true");
    assert_eq!(render("{{ not 0 }} {{ not 'x' }} {{ 0 or 'b' }} {{ 'a' and 'b' }}", "{}"), "true false b b");
}

#[test]
fn conditional_expression() {
    assert_eq!(render("{{ 'yes' if n > 1 else 'no' }}", r#"{"n": 2}"#), "yes");
    assert_eq!(render("{{ 'yes' if n > 1 else 'no' }}", r#"{"n": 0}"#), "no");
    assert_eq!(render("[{{ 'yes' if n }}]", r#"{"n": 0}"#), "[]");
}

#[test]
fn list_and_map_literals() {
    assert_eq!(render("{{ [1, 'a', [2]] }}", "{}"), "[1, \"a\", [2]]");
    assert_eq!(render("{{ {'b': 1, a: 2} }}", "{}"), "{a: 2, b: 1}");
    assert_eq!(render("{{ {'k': 'v'}.k }} {{ [10, 20][1] }}", "{}"), "v 20");
}

#[test]
fn trailing_commas_in_literals() {
    assert_eq!(render("{{ [1, 2,] | length }} {{ {'a': 1,} | length }}", "{}"), "2 1");
}

#[test]
fn tests_operator() {
    let j = r#"{"n": 4, "s": "x", "l": [], "m": {"a": null}}"#;
    assert_eq!(
        render("{{ n is even }} {{ n is odd }} {{ n is divisibleby(2) }} {{ n is not divisibleby(3) }}", j),
        "true false true true"
    );
    assert_eq!(
        render("{{ s is string }} {{ n is number }} {{ l is empty }} {{ m is mapping }}", j),
        "true true true true"
    );
    assert_eq!(
        render("{{ m.a is none }} {{ m.a is defined }} {{ m.b is defined }} {{ zz is undefined }}", j),
        "true true false true"
    );
}

#[test]
fn comparison_tests() {
    assert_eq!(
        render("{{ 3 is gt(2) }} {{ 3 is lt(2) }} {{ 'a' is eq('a') }} {{ 2 is in([1, 2]) }}", "{}"),
        "true false true true"
    );
}

#[test]
fn range_function() {
    assert_eq!(
        render("{{ range(3) }} {{ range(1, 4) }} {{ range(10, 0, -4) }}", "{}"),
        "[0, 1, 2] [1, 2, 3] [10, 6, 2]"
    );
    assert_eq!(render_err("{{ range(1, 2, 0) }}", "{}").kind, ErrorKind::Type);
}

#[test]
fn string_escapes_in_literals() {
    assert_eq!(render(r#"{{ "a\"b" }}|{{ 'it\'s' }}|{{ "tab\there" }}"#, "{}"), "a\"b|it's|tab\there");
}

#[test]
fn adjacent_string_literals_concatenate() {
    assert_eq!(render("{{ 'ab' 'cd' }}", "{}"), "abcd");
}

#[test]
fn closing_delimiter_inside_string() {
    assert_eq!(render("{{ '}}' }} {{ \"%}\" }}", "{}"), "}} %}");
}

#[test]
fn engine_eval() {
    let e = Engine::new(MemoryLoader::new());
    let v = e.eval("items | length + 1", &ctx(r#"{"items": [1, 2]}"#)).unwrap();
    assert_eq!(v, Value::Int(3));
    assert_eq!(e.eval("a.b ~ '!'", &ctx(r#"{"a": {"b": "x"}}"#)).unwrap(), Value::Str("x!".into()));
}

#[test]
fn globals_are_visible_and_context_wins() {
    let mut e = Engine::new(MemoryLoader::new());
    e.add_global("site", "Example");
    e.add_global("year", 2024);
    assert_eq!(e.render_str("{{ site }} {{ year }}", &ctx(r#"{"year": 1999}"#)).unwrap(), "Example 1999");
}

#[test]
fn integer_overflow_is_reported() {
    assert_eq!(render_err("{{ 9223372036854775807 + 1 }}", "{}").kind, ErrorKind::Type);
}
