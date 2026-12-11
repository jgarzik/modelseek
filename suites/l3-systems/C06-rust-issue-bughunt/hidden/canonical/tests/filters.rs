use stencil::{parse_json, Engine, ErrorKind, MemoryLoader, Value};

fn ctx(json: &str) -> Value {
    parse_json(json).expect("valid test json")
}

fn render(src: &str, json: &str) -> String {
    Engine::new(MemoryLoader::new()).render_str(src, &ctx(json)).unwrap()
}

#[test]
fn case_filters() {
    assert_eq!(render("{{ 'hello World' | upper }} {{ 'ABC' | lower }}", "{}"), "HELLO WORLD abc");
    assert_eq!(render("{{ 'hELLO wORLD' | capitalize }}", "{}"), "Hello world");
    assert_eq!(render("{{ \"it's a dog-eat-dog world\" | title }}", "{}"), "It's A Dog-Eat-Dog World");
}

#[test]
fn trim_length_wordcount() {
    assert_eq!(render("[{{ '  x  ' | trim }}] {{ 'héllo' | length }} {{ [1, 2] | count }}", "{}"), "[x] 5 2");
    assert_eq!(render("{{ 'one two  three' | wordcount }}", "{}"), "3");
}

#[test]
fn join_filter() {
    assert_eq!(render("{{ xs | join(', ') }} {{ xs | join }}", r#"{"xs": [1, "a", 2.5]}"#), "1, a, 2.5 1a2.5");
    assert_eq!(render("{{ users | join('/', 'name') }}", r#"{"users": [{"name": "a"}, {"name": "b"}]}"#), "a/b");
}

#[test]
fn first_last_reverse() {
    let j = r#"{"xs": [3, 1, 2]}"#;
    assert_eq!(
        render("{{ xs | first }} {{ xs | last }} {{ xs | reverse }} {{ 'abc' | reverse }}", j),
        "3 2 [2, 1, 3] cba"
    );
    assert_eq!(render("[{{ [] | first }}]", "{}"), "[]");
}

#[test]
fn sort_filter() {
    assert_eq!(render("{{ [3, 1.5, 2] | sort }} {{ ['b', 'a'] | sort }}", "{}"), "[1.5, 2, 3] [\"a\", \"b\"]");
    assert_eq!(render("{{ [1, 3, 2] | sort(true) }}", "{}"), "[3, 2, 1]");
    let j = r#"{"people": [{"n": "x", "age": 30}, {"n": "y", "age": 20}]}"#;
    assert_eq!(render("{{ people | sort(false, 'age') | map('n') | join }}", j), "yx");
}

#[test]
fn sort_mixed_types_errors() {
    let e = Engine::new(MemoryLoader::new()).render_str("{{ [1, 'a'] | sort }}", &ctx("{}")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Filter);
}

#[test]
fn unique_and_replace() {
    assert_eq!(render("{{ [1, 2, 1, 1.0, 'a', 'a'] | unique }}", "{}"), "[1, 2, \"a\"]");
    assert_eq!(render("{{ 'aaa' | replace('a', 'b') }} {{ 'aaa' | replace('a', 'b', 2) }}", "{}"), "bbb bba");
}

#[test]
fn truncate_filter() {
    assert_eq!(render("{{ 'hello wonderful world' | truncate(15) }}", "{}"), "hello...");
    assert_eq!(render("{{ 'short' | truncate(10) }}", "{}"), "short");
    assert_eq!(render("{{ 'abcdefghij' | truncate(6, '~') }}", "{}"), "abcde~");
}

#[test]
fn numeric_filters() {
    assert_eq!(render("{{ '42' | int }} {{ '4.9' | int }} {{ 'x' | int(7) }} {{ 3.7 | int }}", "{}"), "42 4 7 3");
    assert_eq!(render("{{ '2.5' | float }} {{ 2 | float }}", "{}"), "2.5 2.0");
    assert_eq!(
        render(
            "{{ 2.567 | round(2) }} {{ 2.5 | round }} {{ 2.1 | round(0, 'ceil') }} {{ (-3) | abs }} {{ -3 | abs }}",
            "{}"
        ),
        "2.57 3.0 3.0 3 -3"
    );
}

#[test]
fn indent_and_center() {
    assert_eq!(render("{{ 'a\\nb\\n\\nc' | indent(2) }}", "{}"), "a\n  b\n\n  c");
    assert_eq!(render("{{ 'a\\nb' | indent(2, true) }}", "{}"), "  a\n  b");
    assert_eq!(render("[{{ 'ab' | center(6) }}]", "{}"), "[  ab  ]");
}

#[test]
fn urlencode_and_tojson() {
    assert_eq!(render("{{ 'a b&c/é' | urlencode }}", "{}"), "a%20b%26c%2F%C3%A9");
    assert_eq!(
        render("{{ m | tojson }}", r#"{"m": {"a": [1, "</script>"], "b": null}}"#),
        r#"{"a":[1,"\u003c/script\u003e"],"b":null}"#
    );
}

#[test]
fn striptags_and_split() {
    assert_eq!(render("{{ '<p>Hi  <b>there</b></p>' | striptags }}", "{}"), "Hi there");
    assert_eq!(
        render("{{ 'a,b,,c' | split(',') }} {{ ' x  y ' | split }}", "{}"),
        "[\"a\", \"b\", \"\", \"c\"] [\"x\", \"y\"]"
    );
}

#[test]
fn batch_filter() {
    assert_eq!(render("{{ range(5) | batch(2) }}", "{}"), "[[0, 1], [2, 3], [4]]");
    assert_eq!(render("{{ range(3) | batch(2, 0) }}", "{}"), "[[0, 1], [2, 0]]");
}

#[test]
fn aggregate_filters() {
    let j = r#"{"xs": [3, 1, 2], "items": [{"p": 1.5}, {"p": 2}]}"#;
    assert_eq!(render("{{ xs | sum }} {{ xs | min }} {{ xs | max }} {{ items | sum('p') }}", j), "6 1 3 3.5");
    assert_eq!(render("{{ items | max('p') | tojson }}", j), "{\"p\":2}");
}

#[test]
fn map_filters() {
    let j = r#"{"m": {"b": 2, "a": 1}}"#;
    assert_eq!(
        render("{{ m | keys }} {{ m | values }} {{ m | items }}", j),
        "[\"a\", \"b\"] [1, 2] [[\"a\", 1], [\"b\", 2]]"
    );
}

#[test]
fn select_and_reject() {
    let j = r#"{"us": [{"n": "a", "on": true}, {"n": "b", "on": false}, {"n": "c", "on": true}]}"#;
    assert_eq!(render("{{ us | selectattr('on') | map('n') | join }}", j), "ac");
    assert_eq!(render("{{ us | rejectattr('on') | map('n') | join }}", j), "b");
    assert_eq!(render("{{ us | selectattr('n', 'c') | length }}", j), "1");
}

#[test]
fn default_filter() {
    assert_eq!(
        render(
            "{{ missing | default('d') }} {{ none | d('n') }} {{ '' | default('e') }} {{ '' | default('e', true) }}",
            "{}"
        ),
        "d n  e"
    );
    assert_eq!(render("{{ user.name | default('anon') }}", r#"{"user": {}}"#), "anon");
}

#[test]
fn filesizeformat_filter() {
    assert_eq!(render("{{ 1 | filesizeformat }} {{ 999 | filesizeformat }} {{ 1500 | filesizeformat }} {{ 2048 | filesizeformat(true) }}", "{}"), "1 Byte 999 Bytes 1.5 kB 2.0 KiB");
}

#[test]
fn chained_filters_with_arguments() {
    assert_eq!(render("{{ ' A,b ' | trim | lower | split(',') | join('+') }}", "{}"), "a+b");
}

#[test]
fn unknown_filter_is_an_error() {
    let e = Engine::new(MemoryLoader::new()).render_str("x\n{{ 1 | frobnicate }}", &ctx("{}")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Filter);
    assert!(e.message.contains("frobnicate"));
    assert_eq!(e.line, Some(2));
}

#[test]
fn custom_filter() {
    let mut e = Engine::new(MemoryLoader::new());
    e.add_filter("shout", |v, args| {
        let n = args.first().and_then(Value::as_int).unwrap_or(1) as usize;
        Ok(Value::Str(format!("{}{}", v.render_string().to_uppercase(), "!".repeat(n))))
    });
    assert_eq!(e.render_str("{{ 'hey' | shout(3) }}", &ctx("{}")).unwrap(), "HEY!!!");
}

#[test]
fn filter_error_message_is_wrapped() {
    let e = Engine::new(MemoryLoader::new()).render_str("{{ 'x' | abs }}", &ctx("{}")).unwrap_err();
    assert_eq!(e.kind, ErrorKind::Filter);
    assert!(e.message.starts_with("abs:"), "{}", e.message);
}
