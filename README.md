# ModelSeek

[![CI](https://github.com/jgarzik/modelseek/actions/workflows/ci.yml/badge.svg)](https://github.com/jgarzik/modelseek/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/jgarzik/modelseek)](https://github.com/jgarzik/modelseek/releases)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)](Cargo.toml)

> Find out which local coding LLM actually ships working code on **your** hardware — autonomously, safely, and end-to-end.

Public benchmarks measure single-shot code snippets on datacenter clusters. They don't tell you whether a quantized model running at full coding context on your own GPU or workstation can navigate a real repository, invoke tools reliably, recover from compiler errors, and avoid infinite loops inside a real coding agent.

**ModelSeek** is a local-first, autonomous qualification harness built in Rust. Throw candidate Hugging Face models or local GGUFs into its live queue (`msc add ... --quant best`), walk away, and come back to an objective, Pareto-ranked leaderboard showing which `(model, quantization, accelerator, context)` combination delivers the highest real-world coding accuracy and throughput on your machine.

---

## See It in Action

```text
$ msc add Qwen/Qwen3-Coder-30B-A3B-Instruct mistralai/Devstral-Small-2-24B-Instruct-2512 --quant best
Queued 2 model(s) for metadata resolution (staged mode).
  + Qwen/Qwen3-Coder-30B-A3B-Instruct (resolving)
  + mistralai/Devstral-Small-2-24B-Instruct-2512 (resolving)
Run `msc watch` or `msc status` to follow progress.

$ msc leaderboard
RANK  PARETO  CONFIG                                 CTX   L1   L2     L3   W-SCORE  DEC t/s  PRE t/s  PTS/HR  MEM
   1  ★       Candidate-A Q5_K_M gpu:nvidia          256K  8/8  11/12  ---   93.2%    142.4     1620   108.6   22.1G
   2  ★       Candidate-B Q4_K_M gpu:nvidia          128K  8/8   9/12  ---   79.5%    198.1     2410    96.4   17.4G
   3          Candidate-C Q6_K gpu:nvidia            256K  8/8   7/12  ---   65.9%     74.3      890    48.2   27.8G
--- DISQUALIFIED (Failed L1 Gate) ---
   -          Candidate-D Q4_K_M cpu                 128K  6/8   ---   ---    ---       6.2      ---     ---   19.2G
```

- **Accuracy-first, non-gameable ranking**: Models must pass the **L1 Agent Gate** (tool calling, editing, shell execution, error recovery) before they can compete on **L2 Engineering Fundamentals** (Rust, C, x86-64 assembly) and **L3 Systems & Existing-Codebase** challenges (WAL, SQL engine, allocator, MVCC, VM/GC, plus your own repositories). Fast models that break tool calling are disqualified automatically.
- **Pareto frontier (`★`)**: Instantly highlights the best accuracy-vs-speed tradeoffs on your hardware alongside real per-turn TTFT, prefill/decode `tok/s`, weighted `pts/hr`, and peak VRAM/RAM.

---

## Why ModelSeek?

- **Real coding agents, not prompt trivia**: Runs candidate models inside [OpenCode](https://github.com/anomalyco/opencode) on multi-file repositories with real compilers and test suites, then grades only the resulting `git diff` patch.
- **Automatic highest-resolution & max-context fitting (`--quant best`)**: Parses Hugging Face `config.json` (including multimodal `text_config`, hybrid linear/full attention, and MLA KV geometries) and GGUF headers before downloading. Automatically selects the most precise quantization (8-bit first, then 16-bit, then 6-bit and below) that fits at the model's full native context (e.g. 256K, 384K, 1M+, with no artificial cap), on the device alone or, on NVIDIA, split across VRAM and system RAM (`--fit on`). Accuracy decides, not speed: a Q8_0 split across GPU and CPU beats a Q4 that fits the GPU alone, and the run clock gives slower configs the same budget of work.
- **Zero-`sudo` 3-container isolation**:
  1. **Inference Container**: `llama-server` (`cpu`, `gpu:nvidia` CUDA, or `gpu:intel` Vulkan) with read-only weight mounts and `--read-only` rootfs.
  2. **Agent Sandbox Container**: ephemeral `--network none --read-only` container running OpenCode against a clean repo copy; its only egress is a Unix socket bridged by `ms-bridge` to `msd`'s OpenAI telemetry proxy.
  3. **Independent Evaluator Container**: fresh base repo + candidate `git diff` + read-only `/hidden` test suite. The agent can never see or tamper with grading tests.
- **Fail-fast live hopper & budget-bounded cache**: Add models mid-campaign (`msc add`); broken configs fail fast in minutes during L1; downloads support resumable SHA-256 verified HTTP `Range` retries; completed GGUFs stay cached within your storage budget (pinning the `#1` champion, finalists, and Pareto frontier) and evict incrementally by priority/LRU; weights stay frozen until you run `msc update`; finished run logs compress cleanly with `zstd`.
- **Reproducible sampling & harness integrity**: Resolves recommended sampling parameters from model cards (`model-settings.toml`), Hugging Face `generation_config.json`, and GGUF defaults (including `ban_tokens` logit bias where needed), probes every loaded server's served context and tool-call parsing before scoring, detects tool-call cycles and read-only shell loops, and health-checks warm inference containers so dead-server `502`s retry cleanly instead of counting as model failures.
- **Instant offline & live queries**: `status`, `leaderboard`, `runs`, `inspect`, `logs`, and `report quant-cliff` work in milliseconds both mid-run (over Unix socket/SSE) and offline (directly from SQLite WAL) without spawning the daemon.

---

## Quick Start

### Prerequisites

- **Linux x86_64** with Docker Engine and your user in the `docker` group (zero `sudo` required at runtime).
- **Rust toolchain** (stable Cargo, edition 2024).
- **Optional accelerators**:
  - NVIDIA CUDA: NVIDIA driver + `nvidia-container-toolkit` configured for Docker.
  - Intel iGPU: `/dev/dri/renderD*` with Mesa Vulkan support.
- **Storage safety**: ModelSeek stores data in `~/.local/share/modelseek` and refuses to write to `/` by default (override with `MODELSEEK_ALLOW_ROOT_FS=1` on single-partition systems). If `/var/lib/docker` sits on a small root partition, see [`scripts/relocate-docker-to-home.sh`](scripts/relocate-docker-to-home.sh).

### 1. Build Binaries & Sandbox Image

```bash
git clone https://github.com/jgarzik/modelseek.git
cd modelseek

# Build msd (daemon), msc (CLI), and ms-bridge
cargo build --release --workspace --locked

# Build the offline agent sandbox & evaluator image (pinned OpenCode + Rust/C/asm/Python)
docker build -f docker/sandbox.Dockerfile -t modelseek/sandbox-dev:v1 .
```

*(Optional)* If an Intel integrated GPU needs a newer Mesa Vulkan ICD than upstream `llama.cpp:server-vulkan`, build [`docker/llama-vulkan.Dockerfile`](docker/llama-vulkan.Dockerfile):

```bash
docker build -f docker/llama-vulkan.Dockerfile -t modelseek/llama-vulkan:v1 .
```

### 2. Verify Your Environment & Built-in Suites

```bash
# Check detected CPUs, GPUs, VRAM/RAM, and storage headroom
./target/release/msc hw

# Positive-control check: proves every built-in L1/L2/L3 fixture fails unpatched
# and passes its reference patch 100% offline inside --network none containers
./target/release/msc suite validate
```

### 3. Qualify Your First Model

```bash
# Auto-pick the highest-resolution quant & max context that fits your hardware
./target/release/msc add Qwen/Qwen3-Coder-30B-A3B-Instruct --quant best

# Stream live progress (exits automatically with the winner summary when done)
./target/release/msc watch

# Inspect the winner or full ranked leaderboard anytime (works offline too)
./target/release/msc winner
./target/release/msc leaderboard

# Export a ready-to-run Dockerfile to serve your winning model continuously
./target/release/msc export > Dockerfile
```

---

## Everyday Usage

```bash
# Check non-blocking status or scheduled execution order
msc status
msc queue list

# Add models with explicit quantizations, target devices, or exhaustive mode
msc add org/model --quant Q4_K_M,Q6_K,Q8_0 --hw gpu:nvidia
msc add file:///path/to/local-model.gguf --hw gpu:nvidia,cpu
msc add org/model --quant best --brute-force

# Compare quantization degradation (accuracy, tool validity, tok/s, tokens/success)
msc report quant-cliff Qwen/Qwen3-Coder-30B-A3B-Instruct

# Drill into any individual run or stream/read unified logs
msc runs --limit 20
msc inspect <run_id>
msc logs <run_id> --stream proxy
msc logs --active -f

# Run a task of a model again (any unique part of the model id, a task id or prefix);
# it is queued like other work. Or re-run every run that did not pass at a level.
msc rerun Uncensored C05
msc rerun --level L3 --model Qwen/Qwen3.6-35B-A3B --dry-run

# Check Hugging Face for newer weights or newly published quants (like `cargo update`;
# model weights stay frozen until you explicitly run `msc update`)
msc update --dry-run
msc update
msc update Uncensored --new-quants

# Export leaderboard as Markdown, JSON, or CSV (add --ids to show config IDs)
msc leaderboard --sort productivity --format md
msc leaderboard --ids

# Show #1 winner + Pareto frontier, or export a portable serving Dockerfile
msc winner
msc export > Dockerfile
msc export <config_id> --port 8080 --parallel 1 > Dockerfile

# Reclaim cached model weights or old raw traces
msc gc --models

# Restart without losing the in-flight run (it finishes and is recorded first)
msc daemon restart          # --now cancels the in-flight run instead
msc daemon stop --drain
```

**Updating msd while a campaign runs.** Recompile (`cargo build --release`) and keep using
`msc`. When the next `msc` command sees that the running daemon was started from an msd binary
that has since been replaced on disk, it first restarts the daemon with the updated binary, then
carries on. It prints which in-flight run it cancelled; that run was not recorded and is
scheduled again. Detection compares the daemon's `/proc/<pid>/exe` with the `msd` next to
`msc`, so it works with daemons of any version. A paused campaign stays paused, a drain
you started (`msc daemon restart`) is never cut short, concurrent `msc` commands restart the
daemon only once, and an attached `msc watch` reattaches to the restarted daemon. `msc daemon ...` commands never switch automatically (`msc daemon status`
reports an outdated binary), a daemon started from a different install (e.g. `target/debug`
vs. `target/release`) is left alone, and `MODELSEEK_NO_AUTO_RESTART=1` turns the switch into a
warning. Use `msc daemon restart` instead if you would rather let the in-flight run finish
first.

The task set is synchronized only when the daemon starts, which copies each active fixture into
an immutable snapshot under the data root (`fixture-snapshots/`); runs read prompt, repo and
grader from that snapshot, so editing fixtures never disturbs a running campaign; `msc suite list` shows on-disk changes as *pending* until the next restart. When new
L3 tasks are activated, finished configs that qualify (within the Stage-2 leader margin) are
re-opened automatically to run them.

### Key `msc add` Flags

| Flag | Description |
| --- | --- |
| `--quant best \| Q4_K_M,Q6_K,...` | `best` auto-selects the most precise quant that fits (VRAM + RAM on NVIDIA) at max context; or pass explicit quants / `repo:quant` / `file:///path.gguf`. |
| `--hw gpu:nvidia,gpu:intel,cpu` | Target specific accelerators (defaults to all available detected targets). |
| `--ctx <tokens>` | Force a fixed context window (omit to auto-fit the model's full native context to available memory). |
| `--kv f16\|q8_0\|q4_0` | Override KV-cache quantization (defaults to `q8_0` on CUDA/CPU, `f16` with `--flash-attn off` on Vulkan iGPU). |
| `--priority low\|normal\|high\|<n>` | Adjust hopper scheduling priority. |
| `--brute-force` | Disable Stage-1 fail-fast and Stage-2 pruning to run every task exhaustively. |
| `--no-start` | Queue configurations in `paused` state. |

### Bring Your Own Repositories (Custom L3 Suites)

ModelSeek ships a built-in L3 suite (`suites/l3-systems/`) that Stage-2 finalists run with
repeats. Register any additional directory of offline task fixtures via `msc suite add <dir>`
and verify them with `msc suite validate`:

```text
<task_id>/
├── task.toml            # id, level ("L3"), category, weight, timeout_secs, allowed_paths
├── prompt.md            # Problem prompt delivered to the coding agent
├── repo/                # Clean starting repository (must build & test 100% offline)
├── reference.patch      # Known-good patch validated by `msc suite validate`
└── hidden/              # Mounted read-only only in the evaluator, never in the sandbox
    └── evaluate.sh      # `sh /hidden/evaluate.sh /workspace`; writes /tmp/eval_result.json
                         # ({"passed": true, ...}) and exits 0 on pass
```

### Configuration & Environment Variables

Optional configuration lives at `$XDG_CONFIG_HOME/modelseek/config.toml` (`~/.config/modelseek/config.toml`). Environment overrides:

- `MODELSEEK_DATA_ROOT` — data directory (default `~/.local/share/modelseek`)
- `MODELSEEK_RUNTIME_DIR` — runtime socket/lock directory (default `$XDG_RUNTIME_DIR/modelseek`)
- `MODELSEEK_ALLOW_ROOT_FS=1` — permit storing data on the `/` filesystem
- `MODELSEEK_SUITES_DIR` — built-in suites directory (default: `suites/` next to the binaries)
- `MODELSEEK_ENABLED_DEVICES=gpu:nvidia` — devices msd may run and download for (comma list;
  config key `enabled_devices = ["gpu:nvidia"]`; default: all). Configs on other devices stay
  queued, shown as "device disabled" in `msc queue`, and resume when the device is re-enabled.
  Takes effect at the next daemon start.

Independent instances (distinct `MODELSEEK_DATA_ROOT` + `MODELSEEK_RUNTIME_DIR`) can run side by
side, e.g. a development daemon validating fixtures next to a live campaign: each only reaps
Docker resources from its own data root.
- `HF_TOKEN` — optional Hugging Face token for gated repositories

---

## Architecture & Developing

```text
msc (CLI) ── HTTP/JSON + SSE over Unix socket ──▶ msd (auto-spawned daemon)
                                                    ├── Hardware Prober & Stage 0 Feasibility
                                                    ├── Resumable HF GGUF Resolver & GC
                                                    ├── Serial Hopper & Priority Scheduler
                                                    ├── OpenAI Telemetry Proxy (UDS + Loop Guards)
                                                    ├── 1 Hz System / NVML / RAPL Sampler
                                                    └── Docker Orchestrator (bollard)
                                                          ├── Inference Container  (llama-server)
                                                          ├── Sandbox Container    (--network none, OpenCode)
                                                          └── Evaluator Container  (--network none, /hidden)
```

Workspace layout (`4` Rust crates):
- [`crates/ms-core`](crates/ms-core) — shared types, config, read-only SQLite queries, Pareto/quant-cliff scoring, log I/O
- [`crates/msd`](crates/msd) — background qualification daemon and Docker/proxy/scheduler engine
- [`crates/msc`](crates/msc) — CLI client with offline read-only fallback and SSE streaming
- [`crates/ms-bridge`](crates/ms-bridge) — static TCP-to-UDS relay embedded in the sandbox container

For the full system specification, database schema, and scoring formulas, see [design.md](design.md).

### Running Checks Locally

```bash
# Formatting + strict lints (CI enforced)
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings

# Unit tests + Docker mock-LLM sandbox/evaluator E2E test
cargo test --workspace --locked

# Offline validation of all built-in L1/L2/L3 fixtures
./target/release/msc suite validate
```

Contributions, new L2/L3 benchmark fixtures, and Phase 2 backend adapters (`BackendAdapter` trait in [`crates/msd/src/backend/mod.rs`](crates/msd/src/backend/mod.rs)) are welcome via pull request.

---

## Roadmap

- **Phase 1 (Implemented)**: `msd` / `msc` / `ms-bridge`, `LlamaCppAdapter` (`cpu`, `gpu:nvidia` CUDA + hybrid `--fit on`, `gpu:intel` Vulkan), accuracy-first `--quant best` at full native context (`1M+`), speed-normalized run clock, resumable SHA-256 verified HF downloads & budget-bounded LRU cache, explicit `msc update` & `msc rerun`, `msc winner` & `msc export` Dockerfiles, model-card sampling & `ban_tokens`, built-in L1 (`A01–A08`), L2 (`B01–B12`) and L3 (`C01–C10`) suites with immutable snapshots, drained restarts & auto-switching to updated binaries, telemetry proxy with loop/cycle guards & prompt-cache tracking, pre-scoring load checks & warm container health checks, Pareto leaderboard & quant-cliff reports.
- **Phase 2a**: `OpenVinoAdapter` for `npu:intel` (`/dev/accel/accel0`) and OpenVINO iGPU with persistent NPU compile caching.
- **Phase 2b**: `VllmAdapter` (`FP8` / `NVFP4` / `AWQ` / `GPTQ` / safetensors) and `OllamaAdapter`.
- **Phase 3**: Concurrent workstation load testing (background compilation alongside NPU/GPU inference) and multi-device `SlotScheduler` parallelism.

---

## License

Licensed under the **MIT License** (see [LICENSE](LICENSE)).
