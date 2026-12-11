use stencil::{parse_json, Config, Engine, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn render(src: &str, json: &str) -> String {
    Engine::new(MemoryLoader::new()).render_str(src, &ctx(json)).unwrap()
}

fn render_trim(src: &str, json: &str) -> String {
    let cfg = Config { trim_blocks: true, ..Config::default() };
    Engine::with_config(MemoryLoader::new(), cfg).render_str(src, &ctx(json)).unwrap()
}

#[test]
fn plain_text_passes_through() {
    assert_eq!(render("hello { world } {x}", "{}"), "hello { world } {x}");
    assert_eq!(render("", "{}"), "");
    assert_eq!(render("trailing {", "{}"), "trailing {");
}

#[test]
fn comments_are_dropped() {
    assert_eq!(render("a{# note {{ x }} #}b", "{}"), "ab");
}

#[test]
fn if_elif_else() {
    let t = "{% if n > 10 %}big{% elif n > 5 %}mid{% else %}small{% endif %}";
    assert_eq!(render(t, r#"{"n": 11}"#), "big");
    assert_eq!(render(t, r#"{"n": 6}"#), "mid");
    assert_eq!(render(t, r#"{"n": 1}"#), "small");
}

#[test]
fn nested_if() {
    let t = "{% if a %}{% if b %}ab{% else %}a{% endif %}{% endif %}";
    assert_eq!(render(t, r#"{"a": 1, "b": 0}"#), "a");
    assert_eq!(render(t, r#"{"a": 1, "b": 1}"#), "ab");
    assert_eq!(render(t, r#"{"a": 0, "b": 1}"#), "");
}

#[test]
fn for_loop_basic() {
    assert_eq!(render("{% for x in xs %}{{ x }},{% endfor %}", r#"{"xs": [1, 2, 3]}"#), "1,2,3,");
}

#[test]
fn for_loop_variable() {
    let t = "{% for x in xs %}{{ loop.index }}/{{ loop.length }}{% if loop.first %}F{% endif %}{% if loop.last %}L{% endif %} {% endfor %}";
    assert_eq!(render(t, r#"{"xs": ["a", "b", "c"]}"#), "1/3F 2/3 3/3L ");
    let t2 = "{% for x in xs %}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }} {% endfor %}";
    assert_eq!(render(t2, r#"{"xs": [1, 2]}"#), "021 110 ");
}

#[test]
fn for_else() {
    let t = "{% for x in xs %}{{ x }}{% else %}empty{% endfor %}";
    assert_eq!(render(t, r#"{"xs": []}"#), "empty");
    assert_eq!(render(t, r#"{}"#), "empty");
}

#[test]
fn for_filter_affects_loop_counters() {
    let t = "{% for x in xs if x is odd %}{{ loop.index }}:{{ x }}{% if not loop.last %} {% endif %}{% endfor %}";
    assert_eq!(render(t, r#"{"xs": [1, 2, 3, 4, 5]}"#), "1:1 2:3 3:5");
}

#[test]
fn for_over_map_and_pairs() {
    let j = r#"{"m": {"b": 2, "a": 1}}"#;
    assert_eq!(render("{% for k in m %}{{ k }}{% endfor %}", j), "ab");
    assert_eq!(render("{% for k, v in m %}{{ k }}={{ v }};{% endfor %}", j), "a=1;b=2;");
    assert_eq!(render("{% for k, v in m | items %}{{ k }}{{ v }}{% endfor %}", j), "a1b2");
}

#[test]
fn nested_loops_have_own_loop_variable() {
    let t = "{% for a in xs %}{% for b in ys %}{{ loop.index }}{% endfor %}{{ loop.index }}|{% endfor %}";
    assert_eq!(render(t, r#"{"xs": [1, 2], "ys": [1, 2, 3]}"#), "1231|1232|");
}

#[test]
fn set_and_scoping() {
    assert_eq!(render("{% set x = 5 %}{{ x * 2 }}", "{}"), "10");
    let t = "{% set x = 1 %}{% for i in [1, 2] %}{% set x = i * 10 %}{{ x }} {% endfor %}{{ x }}";
    assert_eq!(render(t, "{}"), "10 20 1");
}

#[test]
fn set_block() {
    assert_eq!(
        render("{% set greeting %}Hi {{ name }}{% endset %}[{{ greeting | upper }}]", r#"{"name": "bo"}"#),
        "[HI BO]"
    );
}

#[test]
fn whitespace_control() {
    assert_eq!(render("a   {{- 'b' -}}   c", "{}"), "abc");
    assert_eq!(
        render("<ul>\n  {%- for x in xs %}\n  <li>{{ x }}</li>\n  {%- endfor %}\n</ul>", r#"{"xs": [1, 2]}"#),
        "<ul>\n  <li>1</li>\n  <li>2</li>\n</ul>"
    );
    assert_eq!(render("x {#- c -#} y", "{}"), "xy");
}

#[test]
fn trim_blocks_option() {
    let t = "{% for x in xs %}\n{{ x }}\n{% endfor %}\n";
    assert_eq!(render_trim(t, r#"{"xs": [1, 2]}"#), "1\n2\n");
    assert_eq!(render(t, r#"{"xs": [1, 2]}"#), "\n1\n\n2\n\n");
    // Output tags are not affected.
    assert_eq!(render_trim("{{ 1 }}\nx", "{}"), "1\nx");
}

#[test]
fn raw_blocks() {
    assert_eq!(render("{% raw %}{{ not parsed }} {% if %}{% endraw %}!", "{}"), "{{ not parsed }} {% if %}!");
    assert_eq!(render("a {%- raw -%}  {{x}}  {%- endraw -%} b", "{}"), "a{{x}}b");
}

#[test]
fn filter_block() {
    assert_eq!(render("{% filter upper %}hi {{ n }}{% endfilter %}", r#"{"n": "x"}"#), "HI X");
    assert_eq!(render("{% filter trim | replace('a', 'o') %}  banana  {% endfilter %}", "{}"), "bonono");
}

#[test]
fn loop_over_string_and_none() {
    assert_eq!(render("{% for c in 'abc' %}{{ c }}-{% endfor %}", "{}"), "a-b-c-");
    assert_eq!(render("{% for c in nothing %}x{% endfor %}.", "{}"), ".");
}

#[test]
fn iterating_a_number_fails() {
    let e = Engine::new(MemoryLoader::new()).render_str("{% for x in 5 %}{% endfor %}", &ctx("{}")).unwrap_err();
    assert!(e.message.contains("cannot iterate"));
}

#[test]
fn deep_nesting_of_statements() {
    let t = "{% for a in [1,2] %}{% for b in [1,2] %}{% if a == b %}={% else %}{% if a < b %}<{% else %}>{% endif %}{% endif %}{% endfor %}{% endfor %}";
    assert_eq!(render(t, "{}"), "=<>=");
}
