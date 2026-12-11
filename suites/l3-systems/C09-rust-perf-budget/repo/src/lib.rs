//! loglens: request-log aggregation with sessionization.
//!
//! Pipeline (see the module docs for the exact rules of each stage):
//!
//! 1. [`parse`]: every input is parsed line by line; malformed lines are
//!    counted and skipped.
//! 2. [`merge`]: inputs are merged into one stream ordered by
//!    `(timestamp, input index, line number)` and duplicate request ids are
//!    dropped.
//! 3. [`filter`]: `--where` filters remove events.
//! 4. [`session`]: the remaining events are grouped into per-user sessions.
//! 5. [`summary`] / [`report`]: aggregates are computed and rendered.

pub mod config;
pub mod error;
pub mod filter;
pub mod intern;
pub mod merge;
pub mod parse;
pub mod path;
pub mod report;
pub mod session;
pub mod stats;
pub mod summary;
pub mod synth;
pub mod time;

pub use config::Config;
pub use error::Error;
pub use report::Analysis;

use parse::Symbols;

/// One named input text.
#[derive(Debug, Clone)]
pub struct Input<'a> {
    pub name: &'a str,
    pub text: &'a str,
}

/// Runs stages 1-5 except rendering.
pub fn analyze(inputs: &[Input<'_>], cfg: &Config) -> Result<Analysis, Error> {
    if inputs.len() > u16::MAX as usize {
        return Err(Error::TooManyInputs);
    }
    let mut symbols = Symbols::default();
    let mut per_input = Vec::with_capacity(inputs.len());
    let mut input_stats = Vec::with_capacity(inputs.len());
    for (i, input) in inputs.iter().enumerate() {
        let (events, stats) = parse::parse_input(input.text, i as u16, &mut symbols);
        per_input.push(events);
        input_stats.push((input.name.to_string(), stats));
    }

    let mut events = merge::merge(per_input);
    let total_events = events.len();
    let duplicates = merge::dedupe(&mut events);
    let before_filter = events.len();
    events.retain(|e| filter::matches_all(&cfg.filters, e, &symbols));
    let filtered_out = before_filter - events.len();

    let window = match (events.first(), events.last()) {
        (Some(f), Some(l)) => Some((f.ts, l.ts)),
        _ => None,
    };
    let sessions = session::sessionize(&events, cfg.gap_ms());
    let users = if cfg.show_users {
        summary::user_summaries(&sessions, &symbols.users)
    } else {
        Vec::new()
    };

    Ok(Analysis {
        inputs: input_stats,
        total_events,
        duplicates,
        filtered_out,
        window,
        levels: summary::level_counts(&events),
        hosts: summary::host_counts(&events, &symbols),
        paths: summary::path_stats(&events, &symbols.paths),
        sessions,
        users,
        symbols,
    })
}

/// Analyzes the inputs and renders the text report.
pub fn run_report(inputs: &[Input<'_>], cfg: &Config) -> Result<String, Error> {
    let analysis = analyze(inputs, cfg)?;
    Ok(report::render(&analysis, cfg))
}
