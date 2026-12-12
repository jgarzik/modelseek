//! Model-card overrides on top of each model's own defaults (`model-settings.toml`, built in).
//!
//! Models run with the sampling defaults their makers ship in the GGUF (llama.cpp applies them
//! when a request sets none; the proxy removes the client's own sampling fields), plus the
//! overrides their Hugging Face card indicates for coding / agentic use. [`for_model`]
//! resolves a model's entry; [`RunSettings`] is what a run sends (the overrides plus a per-run
//! seed), and its [`RunSettings::stamp`] is recorded on the run so results measured under
//! other settings are re-run.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const TABLE: &str = include_str!("../model-settings.toml");

/// One model's card overrides, as listed in `model-settings.toml` (unset: the GGUF default).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSettings {
    /// Original and GGUF repo ids this entry applies to (compared case-insensitively).
    #[serde(rename = "match", default, skip_serializing)]
    pub matches: Vec<String>,
    /// Where the values come from (model card URL).
    #[serde(default)]
    pub source: String,
    /// How the card's recommendations relate to the GGUF defaults, and why each override.
    #[serde(default)]
    pub note: String,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<u32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
    /// Passed to the chat template (e.g. enable_thinking, preserve_thinking, reasoning_effort).
    #[serde(default)]
    pub chat_template_kwargs: Map<String, Value>,
}

#[derive(Deserialize)]
struct Table {
    model: Vec<ModelSettings>,
}

fn table() -> &'static [ModelSettings] {
    static T: OnceLock<Vec<ModelSettings>> = OnceLock::new();
    T.get_or_init(|| {
        toml::from_str::<Table>(TABLE)
            .expect("built-in model-settings.toml must parse (checked by tests)")
            .model
    })
}

/// The recommended settings for a model, matched by its model id or any of its artifacts' repo
/// ids. None: no entry (no sampling overrides; llama.cpp and GGUF defaults apply).
pub fn for_model<'a>(ids: impl IntoIterator<Item = &'a str>) -> Option<&'static ModelSettings> {
    let ids: Vec<String> = ids.into_iter().map(str::to_ascii_lowercase).collect();
    table().iter().find(|m| {
        m.matches
            .iter()
            .any(|p| ids.iter().any(|id| *id == p.to_ascii_lowercase()))
    })
}

/// Seed for one run: distinct per (config, task, repeat), so repeats are independent samples,
/// yet the same run re-executed draws the same seed.
pub fn run_seed(config_id: &str, task_id: &str, repeat_idx: u32) -> i64 {
    let h = Sha256::digest(format!("{config_id}\0{task_id}\0{repeat_idx}").as_bytes());
    // Positive and within 2^31 so every backend accepts it.
    i64::from(u32::from_be_bytes([h[0], h[1], h[2], h[3]]) & 0x7fff_ffff)
}

/// What a run sends with every request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunSettings {
    /// The model's recommended settings (None: no entry, backend defaults).
    pub model: Option<ModelSettings>,
    pub seed: i64,
}

/// Version of how settings are resolved and applied; part of every stamp.
pub const SETTINGS_POLICY: &str = "card-v1";

impl RunSettings {
    /// Identifies the settings a config's runs are measured under: the policy and the model's
    /// sampling values, not the per-run seed (seeds differ between runs by design). Recorded on
    /// each run; a run whose stamp differs from its config's current stamp is re-run.
    pub fn stamp(&self) -> String {
        stamp_of(self.model.as_ref())
    }
}

/// See [`RunSettings::stamp`].
pub fn stamp_of(model: Option<&ModelSettings>) -> String {
    let values = model.map(|m| {
        serde_json::json!({
            "temperature": m.temperature,
            "top_p": m.top_p,
            "top_k": m.top_k,
            "min_p": m.min_p,
            "presence_penalty": m.presence_penalty,
            "repetition_penalty": m.repetition_penalty,
            "chat_template_kwargs": m.chat_template_kwargs,
        })
    });
    let canonical = serde_json::json!({ "policy": SETTINGS_POLICY, "model": values });
    let h = Sha256::digest(canonical.to_string().as_bytes());
    let hex: String = h[..6].iter().map(|b| format!("{b:02x}")).collect();
    format!("{SETTINGS_POLICY}:{hex}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn built_in_table_parses_and_every_entry_names_its_source() {
        assert!(table().len() >= 15);
        for m in table() {
            assert!(!m.matches.is_empty(), "entry without match: {m:?}");
            assert!(
                m.source.starts_with("https://huggingface.co/"),
                "entry without a model-card source: {:?}",
                m.matches
            );
            assert!(!m.note.is_empty(), "entry without a note: {:?}", m.matches);
        }
    }

    #[test]
    fn no_repo_is_listed_twice() {
        let mut seen = std::collections::HashSet::new();
        for m in table() {
            for id in &m.matches {
                assert!(seen.insert(id.to_ascii_lowercase()), "{id} listed twice");
            }
        }
    }

    #[test]
    fn models_resolve_by_model_id_or_gguf_repo() {
        // Qwen3.6's GGUF already carries its card's agentic settings: only min_p and the
        // preserved-thinking switch are overrides.
        let q = for_model(["Qwen/Qwen3.6-35B-A3B"]).unwrap();
        assert_eq!(q.temperature, None);
        assert_eq!(q.min_p, Some(0.0));
        assert_eq!(
            q.chat_template_kwargs["preserve_thinking"],
            Value::Bool(true)
        );
        // By GGUF repo, case-insensitively, among several ids.
        let g = for_model(["someone/unknown", "UNSLOTH/gemma-4-31b-it-gguf"]).unwrap();
        assert_eq!(g.top_k, Some(64));
        assert!(for_model(["someone/unknown"]).is_none());
    }

    #[test]
    fn seeds_differ_per_repeat_and_are_stable() {
        let a = run_seed("cfg", "C01", 0);
        assert_eq!(a, run_seed("cfg", "C01", 0));
        assert_ne!(a, run_seed("cfg", "C01", 1));
        assert_ne!(a, run_seed("cfg", "C02", 0));
        assert!((0..=i64::from(i32::MAX)).contains(&a));
    }

    #[test]
    fn stamp_follows_settings_not_seed() {
        let q = for_model(["Qwen/Qwen3.6-35B-A3B"]).cloned();
        let a = RunSettings {
            model: q.clone(),
            seed: 1,
        };
        let b = RunSettings {
            model: q.clone(),
            seed: 2,
        };
        assert_eq!(a.stamp(), b.stamp());
        let mut changed = q.unwrap();
        changed.min_p = Some(0.05);
        assert_ne!(a.stamp(), stamp_of(Some(&changed)));
        assert_ne!(a.stamp(), stamp_of(None));
        assert!(a.stamp().starts_with("card-v1:"));
    }
}
