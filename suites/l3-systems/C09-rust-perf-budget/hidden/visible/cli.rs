mod common;

use common::{A_LOG, B_LOG};
use loglens::{run_report, Config, Input};
use std::process::Command;

fn scratch_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("loglens-cli-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn cli_report_matches_library() {
    let dir = scratch_dir("report");
    let a = dir.join("a.log");
    let b = dir.join("b.log");
    std::fs::write(&a, A_LOG).unwrap();
    std::fs::write(&b, B_LOG).unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_loglens"))
        .args(["report", "--gap", "90", "--top", "2", "--sessions"])
        .arg(&a)
        .arg(&b)
        .output()
        .unwrap();
    assert!(out.status.success());
    let names = [a.to_str().unwrap(), b.to_str().unwrap()];
    let cfg = Config {
        gap_secs: 90,
        top_paths: 2,
        list_sessions: true,
        ..Config::default()
    };
    let expected = run_report(
        &[
            Input {
                name: names[0],
                text: A_LOG,
            },
            Input {
                name: names[1],
                text: B_LOG,
            },
        ],
        &cfg,
    )
    .unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap(), expected);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn cli_usage_error_exit_code() {
    let out = Command::new(env!("CARGO_BIN_EXE_loglens"))
        .args(["report", "--where", "level~x", "a.log"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("bad filter"));
}

#[test]
fn cli_gen_is_deterministic() {
    let dir = scratch_dir("gen");
    let run = |sub: &str| {
        let d = dir.join(sub);
        let st = Command::new(env!("CARGO_BIN_EXE_loglens"))
            .args([
                "gen", "--lines", "300", "--users", "20", "--files", "2", "--seed", "5", "--out",
            ])
            .arg(&d)
            .output()
            .unwrap();
        assert!(st.status.success());
        std::fs::read_to_string(d.join("part-1.log")).unwrap()
    };
    assert_eq!(run("x"), run("y"));
    std::fs::remove_dir_all(&dir).ok();
}
