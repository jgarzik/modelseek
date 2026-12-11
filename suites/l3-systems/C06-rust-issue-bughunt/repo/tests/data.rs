use stencil::{parse_json, to_json, ErrorKind, Value};

#[test]
fn parses_scalars() {
    assert_eq!(parse_json("null").unwrap(), Value::Null);
    assert_eq!(parse_json(" true ").unwrap(), Value::Bool(true));
    assert_eq!(parse_json("-12").unwrap(), Value::Int(-12));
    assert_eq!(parse_json("1.5e2").unwrap(), Value::Float(150.0));
    assert_eq!(parse_json("2.0").unwrap(), Value::Float(2.0));
    assert_eq!(parse_json("\"hi\"").unwrap(), Value::Str("hi".into()));
}

#[test]
fn big_integers_fall_back_to_float() {
    assert_eq!(parse_json("12345678901234567890").unwrap(), Value::Float(12345678901234567890.0));
}

#[test]
fn parses_nested_structures() {
    let v = parse_json(r#"{"a": [1, {"b": null}], "c": {}}"#).unwrap();
    assert_eq!(v.get_attr("a").unwrap().get_item(&Value::Int(1)).unwrap().get_attr("b"), Some(Value::Null));
    assert_eq!(v.get_attr("c"), Some(Value::map(Vec::<(String, Value)>::new())));
}

#[test]
fn string_escapes() {
    assert_eq!(parse_json(r#""a\nb\t\"\\\/""#).unwrap(), Value::Str("a\nb\t\"\\/".into()));
    assert_eq!(parse_json(r#""\u00e9\ud83d\ude00""#).unwrap(), Value::Str("é😀".into()));
}

#[test]
fn rejects_malformed_input() {
    for bad in ["", "{", "[1,]", "{\"a\" 1}", "01", "1.", "tru", "\"abc", "[1] x", "\"\\ud800\"", "{'a': 1}"] {
        let e = parse_json(bad).unwrap_err();
        assert_eq!(e.kind, ErrorKind::Data, "input {:?}", bad);
    }
}

#[test]
fn error_positions() {
    let e = parse_json("{\n  \"a\": ,\n}").unwrap_err();
    assert!(e.message.contains("line 2, column 8"), "{}", e.message);
}

#[test]
fn deep_nesting_is_rejected() {
    let deep = "[".repeat(500) + &"]".repeat(500);
    assert!(parse_json(&deep).is_err());
    let ok = "[".repeat(50) + &"]".repeat(50);
    assert!(parse_json(&ok).is_ok());
}

#[test]
fn round_trip() {
    let src = r#"{"a":[1,2.5,"x\n",true,null],"b":{"c":"é"}}"#;
    let v = parse_json(src).unwrap();
    assert_eq!(to_json(&v), src);
    assert_eq!(parse_json(&to_json(&v)).unwrap(), v);
}

#[test]
fn to_json_escapes_html_sensitive_characters() {
    assert_eq!(to_json(&Value::from("<&>")), "\"\\u003c\\u0026\\u003e\"");
    assert_eq!(to_json(&Value::Float(f64::NAN)), "null");
}

#[test]
fn value_helpers() {
    assert!(Value::from("x").is_truthy());
    assert!(!Value::from("").is_truthy());
    assert!(!Value::list(vec![]).is_truthy());
    assert_eq!(Value::from(vec![1, 2]).len(), Some(2));
    assert_eq!(Value::from(Some("a")), Value::Str("a".into()));
    assert_eq!(Value::from(None::<i64>), Value::Null);
    assert_eq!(Value::from("abc").get_item(&Value::Int(-1)), Some(Value::Str("c".into())));
    assert_eq!(Value::from(vec![1]).get_item(&Value::Int(-2)), None);
    assert_eq!(Value::Float(1.0).render_string(), "1.0");
    assert_eq!(Value::Float(0.1).render_string(), "0.1");
}
