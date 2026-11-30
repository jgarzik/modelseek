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
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let Ok(ev) = serde_json::from_str::<LogEvent>(&line) else {
            continue;
        };
        if let Some(after) = after_seq
            && ev.seq <= after {
                continue;
            }
        if let Some(sf) = stream_filter
            && ev.stream != sf {
                continue;
            }
        events.push(ev);
    }
    if let Some(n) = tail
        && events.len() > n {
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
