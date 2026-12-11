#![allow(dead_code)]

use tern::{run_source, Backend, Outcome};

/// Run on both backends, assert they agree, and return the outcome.
pub fn run_both(src: &str) -> Outcome {
    let a = run_source(src, Backend::Interp);
    let b = run_source(src, Backend::Vm);
    assert_eq!(
        (&a.output, &a.error),
        (&b.output, &b.error),
        "interpreter and VM disagree for:\n{}",
        src
    );
    a
}

/// Run on both backends and return the output, failing on any error.
pub fn output(src: &str) -> String {
    let o = run_both(src);
    if let Some(e) = &o.error {
        panic!("unexpected error: {}\nsource:\n{}", e, src);
    }
    o.output
}

/// Run on both backends and return the error message.
pub fn error(src: &str) -> String {
    match run_both(src).error {
        Some(e) => e,
        None => panic!("expected an error for:\n{}", src),
    }
}

/// Format, then check that formatting is idempotent and preserves the AST.
pub fn fmt_roundtrip(src: &str) -> String {
    let once = tern::format_source(src).expect("format");
    let twice = tern::format_source(&once).expect("reformat");
    assert_eq!(once, twice, "formatting is not idempotent");
    assert_eq!(
        tern::dump_source(src).unwrap(),
        tern::dump_source(&once).unwrap(),
        "formatting changed the AST"
    );
    once
}
