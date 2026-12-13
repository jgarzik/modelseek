use anyhow::{Context, Result};
use chrono::Utc;
use ms_core::log_io::compress_file_zst;
use ms_core::types::{LogEvent, LogStream};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use tokio::sync::broadcast;

#[derive(Default)]
pub struct RunLogHub {
    channels: Mutex<HashMap<String, broadcast::Sender<LogEvent>>>,
}

impl RunLogHub {
    pub fn register_run(&self, run_id: &str) -> broadcast::Sender<LogEvent> {
        let (tx, _) = broadcast::channel(1024);
        self.channels
            .lock()
            .unwrap()
            .insert(run_id.to_string(), tx.clone());
        tx
    }

    pub fn subscribe(&self, run_id: &str) -> Option<broadcast::Receiver<LogEvent>> {
        self.channels
            .lock()
            .unwrap()
            .get(run_id)
            .map(|tx| tx.subscribe())
    }

    pub fn unregister_run(&self, run_id: &str) {
        self.channels.lock().unwrap().remove(run_id);
    }
}

pub struct RunLogWriter {
    run_id: String,
    max_bytes: u64,
    seq: AtomicU64,
    stream_file: Mutex<File>,
    stream_bytes: Mutex<HashMap<LogStream, (u64, bool)>>,
    tx: broadcast::Sender<LogEvent>,
    hub: Arc<RunLogHub>,
}

impl RunLogWriter {
    pub fn create(
        run_id: String,
        run_dir: PathBuf,
        max_bytes: u64,
        hub: Arc<RunLogHub>,
    ) -> Result<Arc<Self>> {
        fs::create_dir_all(&run_dir)
            .with_context(|| format!("creating run artifact dir {}", run_dir.display()))?;
        let stream_file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(run_dir.join("stream.jsonl"))?;
        let tx = hub.register_run(&run_id);
        Ok(Arc::new(Self {
            run_id,
            max_bytes,
            seq: AtomicU64::new(1),
            stream_file: Mutex::new(stream_file),
            stream_bytes: Mutex::new(HashMap::new()),
            tx,
            hub,
        }))
    }

    pub fn append(&self, stream: LogStream, text: impl Into<String>) {
        let text = text.into();
        let bytes_len = text.len() as u64 + 1;

        let mut emit_text = Some(text);
        {
            let mut map = self.stream_bytes.lock().unwrap();
            let entry = map.entry(stream).or_insert((0, false));
            if entry.1 {
                return;
            }
            if self.max_bytes > 0 && entry.0 + bytes_len > self.max_bytes {
                entry.1 = true;
                emit_text = Some(format!(
                    "[msd] stream '{}' truncated at {} MiB cap",
                    stream.as_str(),
                    self.max_bytes / (1024 * 1024)
                ));
            } else {
                entry.0 += bytes_len;
            }
        }

        if let Some(line) = emit_text {
            let ev = LogEvent {
                seq: self.seq.fetch_add(1, Ordering::Relaxed),
                ts_ms: Utc::now().timestamp_millis(),
                stream,
                text: line,
                eof_status: None,
            };
            if let Ok(json) = serde_json::to_string(&ev)
                && let Ok(mut f) = self.stream_file.lock()
            {
                let _ = writeln!(f, "{json}");
                let _ = f.flush();
            }
            let _ = self.tx.send(ev);
        }
    }

    pub fn finish(&self, final_status: &str) {
        let ev = LogEvent {
            seq: self.seq.fetch_add(1, Ordering::Relaxed),
            ts_ms: Utc::now().timestamp_millis(),
            stream: LogStream::Msd,
            text: format!("[msd] run finished: {final_status}"),
            eof_status: Some(final_status.to_string()),
        };
        if let Ok(json) = serde_json::to_string(&ev)
            && let Ok(mut f) = self.stream_file.lock()
        {
            let _ = writeln!(f, "{json}");
            let _ = f.flush();
        }
        let _ = self.tx.send(ev);
        self.hub.unregister_run(&self.run_id);
    }
}

/// Compress all raw JSONL/text logs in a finished run directory using zstd level 3
/// and return the total remaining directory size in bytes.
pub async fn compress_run_dir(run_dir: PathBuf) -> Result<u64> {
    tokio::task::spawn_blocking(move || {
        let targets = [
            "stream.jsonl",
            "events.jsonl",
            "proxy_trace.jsonl",
            "eval.log",
            "sandbox_stderr.log",
        ];
        for name in targets {
            let p = run_dir.join(name);
            if p.exists() {
                let _ = compress_file_zst(&p);
            }
        }
        // A lost turn's saved request and raw text (whole conversations, often large).
        if let Ok(entries) = fs::read_dir(&run_dir) {
            for p in entries.flatten().map(|e| e.path()) {
                if crate::artifacts::is_lost_turn_file(&p)
                    && p.extension().is_some_and(|e| e != "zst")
                {
                    let _ = compress_file_zst(&p);
                }
            }
        }
        Ok(dir_size_bytes(&run_dir))
    })
    .await?
}

pub fn dir_size_bytes(dir: &Path) -> u64 {
    let mut total = 0_u64;
    if let Ok(entries) = fs::read_dir(dir) {
        for e in entries.flatten() {
            if let Ok(meta) = e.metadata() {
                if meta.is_file() {
                    // Allocated bytes, not apparent length: a kept parallel `.part` is
                    // full-length but sparse until its chunks arrive.
                    total += std::os::unix::fs::MetadataExt::blocks(&meta) * 512;
                } else if meta.is_dir() {
                    total += dir_size_bytes(&e.path());
                }
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use ms_core::log_io::read_run_log_events;

    #[tokio::test]
    async fn sequenced_logs_compress_and_read_transparently() {
        let dir = tempfile::tempdir().unwrap();
        let hub = Arc::new(RunLogHub::default());
        let writer = RunLogWriter::create(
            "run-1".into(),
            dir.path().to_path_buf(),
            64 * 1024 * 1024,
            hub.clone(),
        )
        .unwrap();

        let mut rx = hub.subscribe("run-1").unwrap();
        writer.append(LogStream::Msd, "booting");
        writer.append(LogStream::Agent, "{\"type\":\"step\"}");
        writer.finish("completed");

        let ev1 = rx.recv().await.unwrap();
        let ev2 = rx.recv().await.unwrap();
        let ev3 = rx.recv().await.unwrap();
        assert_eq!(ev1.seq, 1);
        assert_eq!(ev2.seq, 2);
        assert_eq!(ev3.eof_status.as_deref(), Some("completed"));

        std::fs::write(dir.path().join("lost_turn_4.request.json"), "{}").unwrap();
        let compressed_bytes = compress_run_dir(dir.path().to_path_buf()).await.unwrap();
        assert!(compressed_bytes > 0);
        assert!(dir.path().join("lost_turn_4.request.json.zst").exists());
        assert!(!dir.path().join("lost_turn_4.request.json").exists());
        assert!(!dir.path().join("stream.jsonl").exists());
        assert!(dir.path().join("stream.jsonl.zst").exists());

        let all = read_run_log_events(dir.path(), None, None, None).unwrap();
        assert_eq!(all.len(), 3);
        let agent_only =
            read_run_log_events(dir.path(), Some(LogStream::Agent), None, None).unwrap();
        assert_eq!(agent_only.len(), 1);
        assert_eq!(agent_only[0].seq, 2);
    }
}
