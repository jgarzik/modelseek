//! The sampling settings each model is tested with, from its maker.
//!
//! Each value comes from the most specific source that sets it ([`resolve`]): the overrides
//! the model's Hugging Face card indicates for coding / agentic use (`model-settings.toml`,
//! built in), else the defaults the maker ships in the GGUF (`general.sampling.*`), else the
//! base model's `generation_config.json`, else [`NEUTRAL`] (no truncation, no penalty), which
//! is how makers measure with transformers or vLLM. Never llama.cpp's own built-in defaults
//! (top_k 40, min_p 0.05, ...), which no maker chose. The proxy removes the client's sampling
//! fields and sends every resolved value explicitly. [`RunSettings`] is what a run sends (the
//! resolved values, the card's chat-template kwargs and a per-run seed); its
//! [`RunSettings::stamp`] is recorded on the run so results measured under other settings are
//! re-run.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;

const TABLE: &str = include_str!("../model-settings.toml");

/// Finite logit bias applied to tokens listed in [`ModelSettings::ban_tokens`].
///
/// `llama.cpp` (`common/sampling.cpp`) rejects `-INFINITY` (`false` in JSON / `-inf` on CLI) on
/// any EOG token whenever a grammar is active (including `/v1/chat/completions` tool-calling
/// grammars), failing with HTTP 400 `"EOG tokens cannot be banned when a grammar is set"`.
/// `-100.0` is finite, matches the OpenAI `[-100, 100]` `logit_bias` convention, and pushes the
/// banned token's probability below float32 underflow (`exp(-100) ≈ 3.7e-44`).
pub const BAN_TOKEN_LOGIT_BIAS: f32 = -100.0;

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
    /// Token IDs suppressed via [`BAN_TOKEN_LOGIT_BIAS`] (`-100.0`) on every request (e.g. a
    /// spurious EOG token such as Qwen4's `<|endoftext|>` 248044, while preserving the real chat
    /// stop token `<|im_end|>`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ban_tokens: Vec<u32>,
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

/// Sampling values one source sets (None: that source does not set it).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i32>,
    pub min_p: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub repetition_penalty: Option<f32>,
}

/// A full set of sampling values, as sent to the backend.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingValues {
    pub temperature: f32,
    pub top_p: f32,
    /// 0: no top-k truncation.
    pub top_k: i32,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub repetition_penalty: f32,
}

/// For a value no source sets: no truncation and no penalty, as in transformers and vLLM.
pub const NEUTRAL: SamplingValues = SamplingValues {
    temperature: 1.0,
    top_p: 1.0,
    top_k: 0,
    min_p: 0.0,
    presence_penalty: 0.0,
    repetition_penalty: 1.0,
};

/// llama.cpp's built-in defaults, which card-v1 runs got for values neither card nor GGUF set.
pub const LLAMA_CPP_DEFAULTS: SamplingValues = SamplingValues {
    temperature: 0.8,
    top_p: 0.95,
    top_k: 40,
    min_p: 0.05,
    presence_penalty: 0.0,
    repetition_penalty: 1.0,
};

/// Where a resolved value came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Card,
    Gguf,
    GenerationConfig,
    Neutral,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingSources {
    pub temperature: Source,
    pub top_p: Source,
    pub top_k: Source,
    pub min_p: Source,
    pub presence_penalty: Source,
    pub repetition_penalty: Source,
}

/// The values a run sends, and where each came from.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ResolvedSampling {
    pub values: SamplingValues,
    pub sources: SamplingSources,
}

impl ModelSettings {
    /// The card's sampling overrides.
    pub fn sampling(&self) -> Sampling {
        Sampling {
            temperature: self.temperature,
            top_p: self.top_p,
            top_k: self.top_k.map(|k| k.min(i32::MAX as u32) as i32),
            min_p: self.min_p,
            presence_penalty: self.presence_penalty,
            repetition_penalty: self.repetition_penalty,
        }
    }

    /// Sorted, deduplicated token IDs suppressed via [`BAN_TOKEN_LOGIT_BIAS`].
    pub fn normalized_ban_tokens(&self) -> Vec<u32> {
        let mut ids = self.ban_tokens.clone();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

fn layered(
    card: &Sampling,
    gguf: &Sampling,
    gen_config: Option<&Sampling>,
    fallback: SamplingValues,
) -> ResolvedSampling {
    let none = Sampling::default();
    let gen_config = gen_config.unwrap_or(&none);
    macro_rules! pick {
        ($f:ident) => {
            if let Some(v) = card.$f {
                (v, Source::Card)
            } else if let Some(v) = gguf.$f {
                (v, Source::Gguf)
            } else if let Some(v) = gen_config.$f {
                (v, Source::GenerationConfig)
            } else {
                (fallback.$f, Source::Neutral)
            }
        };
    }
    let (temperature, s_t) = pick!(temperature);
    let (top_p, s_p) = pick!(top_p);
    let (top_k, s_k) = pick!(top_k);
    let (min_p, s_m) = pick!(min_p);
    let (presence_penalty, s_pp) = pick!(presence_penalty);
    let (repetition_penalty, s_rp) = pick!(repetition_penalty);
    ResolvedSampling {
        values: SamplingValues {
            temperature,
            top_p,
            top_k,
            min_p,
            presence_penalty,
            repetition_penalty,
        },
        sources: SamplingSources {
            temperature: s_t,
            top_p: s_p,
            top_k: s_k,
            min_p: s_m,
            presence_penalty: s_pp,
            repetition_penalty: s_rp,
        },
    }
}

/// Each value from the card override, else the GGUF, else the base model's
/// `generation_config.json`, else [`NEUTRAL`].
pub fn resolve(
    card: &Sampling,
    gguf: &Sampling,
    gen_config: Option<&Sampling>,
) -> ResolvedSampling {
    layered(card, gguf, gen_config, NEUTRAL)
}

/// What a run sends with every request.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct RunSettings {
    /// The model's card entry (overrides, chat-template kwargs); None: no entry.
    pub model: Option<ModelSettings>,
    pub seed: i64,
    /// Every sampling value, resolved (None only in runs recorded before card-v2).
    #[serde(default)]
    pub sampling: Option<ResolvedSampling>,
}

/// Version of how settings are resolved and applied; part of every stamp.
pub const SETTINGS_POLICY: &str = "card-v2";
/// The previous policy: card overrides only, other values left to the GGUF or llama.cpp.
pub const CARD_V1: &str = "card-v1";

impl RunSettings {
    /// The settings for a run: `model`'s card entry, the GGUF's own sampling defaults and the
    /// base model's generation_config.json (None: not known), resolved ([`resolve`]).
    pub fn resolved(
        model: Option<&ModelSettings>,
        gguf: &Sampling,
        gen_config: Option<&Sampling>,
        seed: i64,
    ) -> Self {
        let card = model.map(ModelSettings::sampling).unwrap_or_default();
        Self {
            model: model.cloned(),
            seed,
            sampling: Some(resolve(&card, gguf, gen_config)),
        }
    }

    /// Identifies the settings a config's runs are measured under: the policy, every sampling
    /// value, the chat-template kwargs and any banned tokens, not the per-run seed (seeds differ
    /// between runs by design). Recorded on each run; a run whose stamp differs from its
    /// config's current stamp is re-run.
    pub fn stamp(&self) -> String {
        let Some(s) = &self.sampling else {
            return stamp_of(self.model.as_ref());
        };
        let kwargs = self.model.as_ref().map(|m| &m.chat_template_kwargs);
        let ban_tokens = self
            .model
            .as_ref()
            .map(ModelSettings::normalized_ban_tokens)
            .unwrap_or_default();
        // Omit `ban_tokens` when empty so existing stamps for models without bans stay identical.
        let canonical = if ban_tokens.is_empty() {
            serde_json::json!({ "policy": SETTINGS_POLICY, "values": s.values, "kwargs": kwargs })
        } else {
            serde_json::json!({
                "policy": SETTINGS_POLICY,
                "values": s.values,
                "kwargs": kwargs,
                "ban_tokens": ban_tokens,
            })
        };
        let h = Sha256::digest(canonical.to_string().as_bytes());
        let hex: String = h[..6].iter().map(|b| format!("{b:02x}")).collect();
        format!("{SETTINGS_POLICY}:{hex}")
    }

    /// Whether a run stamped `run_stamp` under card-v1 sent exactly these settings: measured
    /// under the same card entry, with the values card-v1 left to the GGUF or llama.cpp's
    /// built-in defaults equal to today's. Such a run need not be re-run.
    pub fn same_as_card_v1(&self, run_stamp: &str, gguf: &Sampling) -> bool {
        let Some(now) = &self.sampling else {
            return false;
        };
        // card-v1 never sent per-request logit_bias bans.
        if self
            .model
            .as_ref()
            .is_some_and(|m| !m.ban_tokens.is_empty())
        {
            return false;
        }
        let card = self
            .model
            .as_ref()
            .map(ModelSettings::sampling)
            .unwrap_or_default();
        run_stamp == stamp_of(self.model.as_ref())
            && layered(&card, gguf, None, LLAMA_CPP_DEFAULTS).values == now.values
    }
}

/// A card-v1 stamp: the policy and the card's overrides. See [`RunSettings::stamp`].
pub fn stamp_of(model: Option<&ModelSettings>) -> String {
    let values = model.map(|m| {
        let mut obj = serde_json::json!({
            "temperature": m.temperature,
            "top_p": m.top_p,
            "top_k": m.top_k,
            "min_p": m.min_p,
            "presence_penalty": m.presence_penalty,
            "repetition_penalty": m.repetition_penalty,
            "chat_template_kwargs": m.chat_template_kwargs,
        });
        let ban_tokens = m.normalized_ban_tokens();
        if !ban_tokens.is_empty() {
            obj["ban_tokens"] = serde_json::json!(ban_tokens);
        }
        obj
    });
    let canonical = serde_json::json!({ "policy": CARD_V1, "model": values });
    let h = Sha256::digest(canonical.to_string().as_bytes());
    let hex: String = h[..6].iter().map(|b| format!("{b:02x}")).collect();
    format!("{CARD_V1}:{hex}")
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

    fn samp(t: Option<f32>, p: Option<f32>, k: Option<i32>, m: Option<f32>) -> Sampling {
        Sampling {
            temperature: t,
            top_p: p,
            top_k: k,
            min_p: m,
            ..Sampling::default()
        }
    }

    #[test]
    fn each_value_comes_from_the_most_specific_source_then_neutral() {
        // Card > GGUF > generation_config.json > neutral, value by value.
        let card = samp(None, None, None, Some(0.0));
        let gguf = samp(Some(1.0), Some(0.95), None, None);
        let gen_config = samp(Some(0.7), Some(0.8), Some(20), None);
        let r = resolve(&card, &gguf, Some(&gen_config));
        assert_eq!(r.values.temperature, 1.0);
        assert_eq!(r.values.top_p, 0.95);
        assert_eq!(r.values.top_k, 20);
        assert_eq!(r.values.min_p, 0.0);
        assert_eq!(r.values.presence_penalty, 0.0);
        assert_eq!(r.values.repetition_penalty, 1.0);
        assert_eq!(r.sources.temperature, Source::Gguf);
        assert_eq!(r.sources.top_k, Source::GenerationConfig);
        assert_eq!(r.sources.min_p, Source::Card);
        assert_eq!(r.sources.presence_penalty, Source::Neutral);
        // Nothing anywhere: neutral, i.e. no truncation (not llama.cpp's own top_k 40 /
        // min_p 0.05 / top_p 0.95 / temperature 0.8).
        let n = resolve(&Sampling::default(), &Sampling::default(), None);
        assert_eq!(n.values, NEUTRAL);
        assert_eq!(n.values.top_k, 0);
    }

    #[test]
    fn card_v1_runs_stay_valid_where_they_sent_the_same_values() {
        // Under card-v1 a value set by neither card nor GGUF got llama.cpp's built-in default.
        // Qwen3.6 sets everything via card + GGUF: the same values now, so its runs stand.
        let q = for_model(["Qwen/Qwen3.6-35B-A3B"]).unwrap();
        let gguf = samp(Some(1.0), Some(0.95), Some(20), None);
        let now = RunSettings::resolved(Some(q), &gguf, None, 1);
        assert!(now.stamp().starts_with("card-v2:"));
        assert!(now.same_as_card_v1(&stamp_of(Some(q)), &gguf));
        // Gemma's card sets no min_p: card-v1 sent llama.cpp's 0.05, now 0. Re-run.
        let g = for_model(["google/gemma-4-26B-A4B-it"]).unwrap();
        let now = RunSettings::resolved(Some(g), &Sampling::default(), None, 1);
        assert!(!now.same_as_card_v1(&stamp_of(Some(g)), &Sampling::default()));
        // A run measured under other card overrides is not the same either.
        let qn = RunSettings::resolved(Some(q), &gguf, None, 1);
        assert!(!qn.same_as_card_v1(&stamp_of(Some(g)), &gguf));
    }

    #[test]
    fn stamp_follows_settings_not_seed() {
        let q = for_model(["Qwen/Qwen3.6-35B-A3B"]).cloned();
        let a = RunSettings {
            model: q.clone(),
            seed: 1,
            sampling: None,
        };
        let b = RunSettings {
            model: q.clone(),
            seed: 2,
            sampling: None,
        };
        assert_eq!(a.stamp(), b.stamp());
        let mut changed = q.unwrap();
        changed.min_p = Some(0.05);
        assert_ne!(a.stamp(), stamp_of(Some(&changed)));
        assert_ne!(a.stamp(), stamp_of(None));
        assert!(a.stamp().starts_with("card-v1:"));
    }

    #[test]
    fn qwen4_bans_spurious_endoftext_and_invalidates_only_qwen4_stamps() {
        // Reproduces the Qwen4 early-EOS bug: Qwen4 GGUFs mark both <|im_end|> (248046) and
        // <|endoftext|> (248044) as EOG, causing mid-reasoning stops on 248044. The fix must
        // ban token 248044 on Qwen4 (both official and Uncensored repos), change Qwen4's stamp
        // so pre-fix Qwen4 runs are archived/re-run, and leave non-Qwen4 stamps bit-for-bit
        // unchanged so unrelated models are not invalidated.
        let gguf = samp(Some(1.0), Some(0.95), Some(20), None);

        for id in [
            "Qwen/Qwen4-35B-A3B",
            "unsloth/Qwen4-35B-A3B-GGUF",
            "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF",
        ] {
            let q4 = for_model([id]).unwrap();
            assert_eq!(q4.ban_tokens, vec![248_044], "missing ban for {id}");
            assert_eq!(q4.normalized_ban_tokens(), vec![248_044]);
            let now = RunSettings::resolved(Some(q4), &gguf, None, 1);
            assert!(now.stamp().starts_with("card-v2:"));
            assert_ne!(
                now.stamp(),
                "card-v2:44a0eb8f7124",
                "Qwen4 stamp must change from pre-fix card-v2 stamp"
            );
            assert_ne!(
                stamp_of(Some(q4)),
                "card-v1:bd0a9a63d551",
                "Qwen4 card-v1 stamp must change from pre-fix stamp"
            );
            assert!(
                !now.same_as_card_v1("card-v1:bd0a9a63d551", &gguf),
                "pre-fix card-v1 Qwen4 runs did not ban 248044 and must re-run"
            );
            assert!(
                !now.same_as_card_v1(&stamp_of(Some(q4)), &gguf),
                "no card-v1 run ever sent ban_tokens / logit_bias"
            );
        }

        // Non-Qwen4 models (empty ban_tokens) keep bit-for-bit identical stamps.
        let q36 = for_model(["Qwen/Qwen3.6-35B-A3B"]).unwrap();
        assert!(q36.ban_tokens.is_empty());
        let q36_now = RunSettings::resolved(Some(q36), &gguf, None, 1);
        assert_eq!(q36_now.stamp(), "card-v2:da471bcc1d55");
        assert_eq!(stamp_of(Some(q36)), "card-v1:5f8d86a4dd31");
        assert!(q36_now.same_as_card_v1("card-v1:5f8d86a4dd31", &gguf));

        // Duplicate or unsorted ban_tokens normalize identically in stamp() and stamp_of().
        let mut a = q36.clone();
        a.ban_tokens = vec![248_044, 100, 248_044];
        let mut b = q36.clone();
        b.ban_tokens = vec![100, 248_044];
        assert_eq!(
            RunSettings::resolved(Some(&a), &gguf, None, 1).stamp(),
            RunSettings::resolved(Some(&b), &gguf, None, 2).stamp()
        );
        assert_eq!(stamp_of(Some(&a)), stamp_of(Some(&b)));
    }

    #[test]
    fn ban_token_logit_bias_is_finite_for_grammar_compatibility() {
        // Reproduces llama.cpp HTTP 400 ("EOG tokens cannot be banned when a grammar is set"):
        // llama.cpp rejects `-INFINITY` (`false` / `-inf`) on EOG tokens whenever tool-calling
        // grammars are active, so the ban bias must be a finite negative float (`-100.0`).
        assert!(BAN_TOKEN_LOGIT_BIAS.is_finite());
        assert_eq!(BAN_TOKEN_LOGIT_BIAS, -100.0);
    }
}
