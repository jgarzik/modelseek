# ModelSeek

[![CI](https://github.com/jgarzik/modelseek/actions/workflows/ci.yml/badge.svg)](https://github.com/jgarzik/modelseek/actions/workflows/ci.yml)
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

- **Accuracy-first, non-gameable ranking**: Models must pass the **L1 Agent Gate** (tool calling, editing, shell execution, error recovery) before they can compete on **L2 Engineering Fundamentals** (Rust, C, x86-64 assembly) or your own **L3 repositories**. Fast models that break tool calling are disqualified automatically.
- **Pareto frontier (`★`)**: Instantly highlights the best accuracy-vs-speed tradeoffs on your hardware alongside real per-turn TTFT, prefill/decode `tok/s`, weighted `pts/hr`, and peak VRAM/RAM.

---

## Why ModelSeek?

- **Real coding agents, not prompt trivia**: Runs candidate models inside [OpenCode](https://github.com/anomalyco/opencode) on multi-file repositories with real compilers and test suites, then grades only the resulting `git diff` patch.
- **Automatic highest-resolution & max-context fitting (`--quant best`)**: Parses Hugging Face `config.json` (including multimodal `text_config`, hybrid linear/full attention, and MLA KV geometries) and GGUF headers before downloading. Automatically selects the highest quantization that fits your device at maximum coding context (up to 256K), falling back to hybrid GPU+CPU `--fit on` offload for large MoE models that exceed VRAM alone.
- **Zero-`sudo` 3-container isolation**:
  1. **Inference Container**: `llama-server` (`cpu`, `gpu:nvidia` CUDA, or `gpu:intel` Vulkan) with read-only weight mounts and `--read-only` rootfs.
  2. **Agent Sandbox Container**: ephemeral `--network none --read-only` container running OpenCode against a clean repo copy; its only egress is a Unix socket bridged by `ms-bridge` to `msd`'s OpenAI telemetry proxy.
  3. **Independent Evaluator Container**: fresh base repo + candidate `git diff` + read-only `/hidden` test suite. The agent can never see or tamper with grading tests.
- **Fail-fast live hopper & hands-off disk hygiene**: Add models mid-campaign (`msc add`); broken configs fail fast in minutes during L1; downloads support resumable HTTP `Range` retries; unreferenced multi-gigabyte GGUFs are deleted automatically on completion (pinning only the `#1` champion); finished run logs compress cleanly with `zstd`.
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
cargo build --release --workspace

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

# Positive-control check: proves all 20 built-in L1/L2 fixtures fail unpatched
# and pass their reference patches 100% offline inside --network none containers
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

# Export leaderboard as Markdown, JSON, or CSV (add --ids to show config IDs)
msc leaderboard --sort productivity --format md
msc leaderboard --ids

# Show #1 winner + Pareto frontier, or export a portable serving Dockerfile
msc winner
msc export > Dockerfile
msc export <config_id> --port 8080 --parallel 1 > Dockerfile

# Reclaim cached model weights or old raw traces
msc gc --models
```

### Key `msc add` Flags

| Flag | Description |
| --- | --- |
| `--quant best \| Q4_K_M,Q6_K,...` | `best` auto-selects the highest-resolution quant fitting your device at max context; or pass explicit quants / `repo:quant` / `file:///path.gguf`. |
| `--hw gpu:nvidia,gpu:intel,cpu` | Target specific accelerators (defaults to all available detected targets). |
| `--ctx <tokens>` | Force a fixed context window (omit to auto-fit maximum native context up to 256K). |
| `--kv f16\|q8_0\|q4_0` | Override KV-cache quantization (defaults to `q8_0` on CUDA/CPU, `f16` with `--flash-attn off` on Vulkan iGPU). |
| `--priority low\|normal\|high\|<n>` | Adjust hopper scheduling priority. |
| `--brute-force` | Disable Stage-1 fail-fast and Stage-2 pruning to run every task exhaustively. |
| `--no-start` | Queue configurations in `paused` state. |

### Bring Your Own Repositories (Custom L3 Suites)

Register any directory of offline task fixtures via `msc suite add <dir>` and verify them with `msc suite validate`:

```text
<task_id>/
├── task.toml            # id, level ("L3"), category, weight, timeout_secs, allowed_paths
├── prompt.md            # Problem prompt delivered to the coding agent
├── repo/                # Clean starting repository (must build & test 100% offline)
└── hidden/
    ├── evaluate.sh      # Runs inside isolated evaluator; prints MODELSEEK_EVAL_JSON=...
    └── reference.patch  # Known-good patch validated by `msc suite validate`
```

### Configuration & Environment Variables

Optional configuration lives at `$XDG_CONFIG_HOME/modelseek/config.toml` (`~/.config/modelseek/config.toml`). Environment overrides:

- `MODELSEEK_DATA_ROOT` — data directory (default `~/.local/share/modelseek`)
- `MODELSEEK_RUNTIME_DIR` — runtime socket/lock directory (default `$XDG_RUNTIME_DIR/modelseek`)
- `MODELSEEK_ALLOW_ROOT_FS=1` — permit storing data on the `/` filesystem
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
# Strict lints (CI enforced)
cargo clippy --workspace --all-targets -- -D warnings

# Unit tests + Docker mock-LLM sandbox/evaluator E2E test
cargo test --workspace

# Offline validation of all 20 built-in L1 & L2 fixtures
./target/release/msc suite validate
```

Contributions, new L2/L3 benchmark fixtures, and Phase 2 backend adapters (`BackendAdapter` trait in [`crates/msd/src/backend/mod.rs`](crates/msd/src/backend/mod.rs)) are welcome via pull request.

---

## Roadmap

- **Phase 1 (Implemented)**: `msd` / `msc` / `ms-bridge`, `LlamaCppAdapter` (`cpu`, `gpu:nvidia` CUDA + hybrid `--fit on`, `gpu:intel` Vulkan), `--quant best` auto-selection, resumable HF downloads & auto-GC, built-in L1 (`A01–A08`) and L2 (`B01–B12`) suites, telemetry proxy with loop guards, Pareto leaderboard & quant-cliff reports.
- **Phase 2a**: `OpenVinoAdapter` for `npu:intel` (`/dev/accel/accel0`) and OpenVINO iGPU with persistent NPU compile caching.
- **Phase 2b**: `VllmAdapter` (`FP8` / `NVFP4` / `AWQ` / `GPTQ` / safetensors) and `OllamaAdapter`.
- **Phase 3**: Concurrent workstation load testing (background compilation alongside NPU/GPU inference) and multi-device `SlotScheduler` parallelism.

---

## License

Licensed under the **MIT License** (see [LICENSE](LICENSE)).
