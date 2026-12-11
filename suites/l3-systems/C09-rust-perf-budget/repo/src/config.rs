//! Report configuration and command-line parsing.

use crate::error::Error;
use crate::filter::Filter;
use crate::synth::SynthSpec;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Config {
    /// Session inactivity gap in seconds.
    pub gap_secs: u64,
    /// How many routes to list in the `paths` section.
    pub top_paths: usize,
    /// Emit the `sessions` section listing every session.
    pub list_sessions: bool,
    /// Emit the `users` section.
    pub show_users: bool,
    pub filters: Vec<Filter>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            gap_secs: 1800,
            top_paths: 10,
            list_sessions: false,
            show_users: true,
            filters: Vec::new(),
        }
    }
}

impl Config {
    pub fn gap_ms(&self) -> i64 {
        self.gap_secs as i64 * 1000
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Command {
    Report { config: Config, files: Vec<String> },
    Gen { spec: SynthSpec, out_dir: String },
    Help,
}

pub const USAGE: &str = "\
usage:
  loglens report [--gap SECS] [--top N] [--where EXPR]... [--sessions] [--no-users] FILE...
  loglens gen [--lines N] [--users N] [--files N] [--seed N] --out DIR
  loglens help
";

fn take_value<'a>(args: &'a [String], i: &mut usize, flag: &str) -> Result<&'a str, Error> {
    *i += 1;
    args.get(*i)
        .map(String::as_str)
        .ok_or_else(|| Error::Usage(format!("{flag} needs a value")))
}

fn number<T: std::str::FromStr>(v: &str, flag: &str) -> Result<T, Error> {
    v.parse()
        .map_err(|_| Error::Usage(format!("{flag}: not a valid number: {v:?}")))
}

/// Parses command-line arguments (without the program name).
pub fn parse_args(args: &[String]) -> Result<Command, Error> {
    let Some(cmd) = args.first() else {
        return Err(Error::Usage("missing command".to_string()));
    };
    let mut i = 1;
    match cmd.as_str() {
        "help" | "--help" | "-h" => Ok(Command::Help),
        "report" => {
            let mut config = Config::default();
            let mut files = Vec::new();
            while i < args.len() {
                let a = args[i].as_str();
                match a {
                    "--gap" => config.gap_secs = number(take_value(args, &mut i, a)?, a)?,
                    "--top" => config.top_paths = number(take_value(args, &mut i, a)?, a)?,
                    "--where" => config
                        .filters
                        .push(Filter::parse(take_value(args, &mut i, a)?)?),
                    "--sessions" => config.list_sessions = true,
                    "--no-users" => config.show_users = false,
                    "--" => {
                        files.extend(args[i + 1..].iter().cloned());
                        break;
                    }
                    _ if a.starts_with("--") => {
                        return Err(Error::Usage(format!("unknown option {a}")))
                    }
                    _ => files.push(a.to_string()),
                }
                i += 1;
            }
            if files.is_empty() {
                return Err(Error::Usage("no input files".to_string()));
            }
            Ok(Command::Report { config, files })
        }
        "gen" => {
            let mut spec = SynthSpec::default();
            let mut out_dir = None;
            while i < args.len() {
                let a = args[i].as_str();
                match a {
                    "--lines" => spec.lines = number(take_value(args, &mut i, a)?, a)?,
                    "--users" => spec.users = number(take_value(args, &mut i, a)?, a)?,
                    "--files" => spec.files = number(take_value(args, &mut i, a)?, a)?,
                    "--seed" => spec.seed = number(take_value(args, &mut i, a)?, a)?,
                    "--out" => out_dir = Some(take_value(args, &mut i, a)?.to_string()),
                    _ => return Err(Error::Usage(format!("unknown option {a}"))),
                }
                i += 1;
            }
            if spec.users == 0 || spec.files == 0 {
                return Err(Error::Usage(
                    "--users and --files must be positive".to_string(),
                ));
            }
            let out_dir = out_dir.ok_or_else(|| Error::Usage("gen needs --out DIR".to_string()))?;
            Ok(Command::Gen { spec, out_dir })
        }
        other => Err(Error::Usage(format!("unknown command {other:?}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn report_flags() {
        let cmd = parse_args(&args(
            "report --gap 60 --where level>=WARN --sessions a.log -- --b.log",
        ))
        .unwrap();
        match cmd {
            Command::Report { config, files } => {
                assert_eq!(config.gap_secs, 60);
                assert_eq!(config.filters.len(), 1);
                assert!(config.list_sessions);
                assert!(config.show_users);
                assert_eq!(files, ["a.log", "--b.log"]);
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn usage_errors() {
        assert!(parse_args(&[]).is_err());
        assert!(parse_args(&args("report")).is_err());
        assert!(parse_args(&args("report --gap x a")).is_err());
        assert!(parse_args(&args("report --bogus a")).is_err());
        assert!(parse_args(&args("gen --lines 5")).is_err());
        assert!(matches!(
            parse_args(&args("report --where nope a")),
            Err(Error::BadFilter(_))
        ));
    }
}
