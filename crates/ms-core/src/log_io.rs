use crate::types::{LogEvent, LogStream};
use anyhow::{Context, Result};
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

/// Open either `<path>` or `<path>.zst` transparently for streaming reads.
pub fn open_plain_or_zst(path: &Path) -> Result<Option<Box<dyn Read + Send>>> {
    if path.exists() {
        let f = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        return Ok(Some(Box::new(f)));
    }
    let zst_path = Path::new(&format!("{}.zst", path.display())).to_path_buf();
    if zst_path.exists() {
        let f = File::open(&zst_path).with_context(|| format!("opening {}", zst_path.display()))?;
        let dec = zstd::stream::read::Decoder::new(f)
            .with_context(|| format!("zstd decoder for {}", zst_path.display()))?;
        return Ok(Some(Box::new(dec)));
    }
    Ok(None)
}

pub fn read_text_plain_or_zst(path: &Path, tail_lines: Option<usize>) -> Result<Option<String>> {
    let Some(reader) = open_plain_or_zst(path)? else {
        return Ok(None);
    };
    let br = BufReader::new(reader);
    let mut lines = Vec::new();
    for line in br.lines() {
        lines.push(line?);
    }
    if let Some(n) = tail_lines {
        let start = lines.len().saturating_sub(n);
        Ok(Some(lines[start..].join("\n")))
    } else {
        Ok(Some(lines.join("\n")))
    }
}

pub fn read_run_log_events(
    run_dir: &Path,
    stream_filter: Option<LogStream>,
    after_seq: Option<u64>,
    tail: Option<usize>,
) -> Result<Vec<LogEvent>> {
    let stream_path = run_dir.join("stream.jsonl");
    let Some(reader) = open_plain_or_zst(&stream_path)? else {
        return Ok(Vec::new());
    };
    let br = BufReader::new(reader);
    let mut events = Vec::new();
    for line in br.lines() {
        let Ok(line) = line else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<LogEvent>(&line) else {
            continue;
        };
        if let Some(after) = after_seq
            && ev.seq <= after
        {
            continue;
        }
        if let Some(sf) = stream_filter
            && ev.stream != sf
        {
            continue;
        }
        events.push(ev);
    }
    if let Some(n) = tail
        && events.len() > n
    {
        events.drain(..events.len() - n);
    }
    Ok(events)
}

pub fn compress_file_zst(path: &Path) -> Result<bool> {
    if !path.exists() {
        return Ok(false);
    }
    let zst_path = Path::new(&format!("{}.zst", path.display())).to_path_buf();
    let tmp_path = Path::new(&format!("{}.zst.tmp", path.display())).to_path_buf();
    {
        let mut src = File::open(path)?;
        let dst = File::create(&tmp_path)?;
        let mut enc = zstd::stream::write::Encoder::new(dst, 3)?;
        std::io::copy(&mut src, &mut enc)?;
        let dst_file = enc.finish()?;
        dst_file.sync_all()?;
    }
    std::fs::rename(&tmp_path, &zst_path)?;
    std::fs::remove_file(path)?;
    Ok(true)
}

/// Return the sorted `seq_idx` list of turns marked `"ended_in_reasoning": true` in
/// `<run_dir>/proxy_trace.jsonl` (or `.zst`). Returns an empty list if the trace is absent.
pub fn read_ended_in_reasoning_turns(run_dir: &Path) -> Result<Vec<u32>> {
    let trace_path = run_dir.join("proxy_trace.jsonl");
    let Some(reader) = open_plain_or_zst(&trace_path)? else {
        return Ok(Vec::new());
    };
    let br = BufReader::new(reader);
    let mut turns = Vec::new();
    for line in br.lines() {
        let Ok(line) = line else {
            break;
        };
        if line.trim().is_empty() {
            continue;
        }
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
            continue;
        };
        if v.get("ended_in_reasoning").and_then(|b| b.as_bool()) == Some(true)
            && let Some(seq) = v.get("seq_idx").and_then(|n| n.as_u64())
            && let Ok(seq_u32) = u32::try_from(seq)
        {
            turns.push(seq_u32);
        }
    }
    turns.sort_unstable();
    turns.dedup();
    Ok(turns)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_ended_in_reasoning_turns_plain_and_zst() {
        let dir = tempfile::tempdir().unwrap();
        let trace = dir.path().join("proxy_trace.jsonl");
        std::fs::write(
            &trace,
            concat!(
                "{\"seq_idx\":0,\"finish_reason\":\"tool_calls\"}\n",
                "{\"seq_idx\":1,\"finish_reason\":\"tool_calls\"}\n",
                "{\"seq_idx\":2,\"finish_reason\":\"stop\",\"ended_in_reasoning\":true}\n",
            ),
        )
        .unwrap();
        assert_eq!(read_ended_in_reasoning_turns(dir.path()).unwrap(), vec![2]);

        assert!(compress_file_zst(&trace).unwrap());
        assert!(!trace.exists());
        assert_eq!(read_ended_in_reasoning_turns(dir.path()).unwrap(), vec![2]);
    }
}
