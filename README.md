# ModelSeek

**ModelSeek** is a local-first, autonomous qualification harness for evaluating coding LLMs on your own Linux hardware using real multi-step coding agents ([OpenCode](https://github.com/anomalyco/opencode)).

Instead of measuring static token completion benchmarks, ModelSeek runs candidate models end-to-end as autonomous coding agents across isolated Docker sandboxes, grades produced `git diff` patches independently against hidden tests, and ranks `(model, quantization, accelerator, context, runtime)` configurations by accuracy, throughput, and weighted productivity.

---

## Key Features

- **3-Container Security & Isolation Boundary** (zero-`sudo` via the `docker` group):
  1. **Inference Container**: runs `llama-server` (`cpu`, `gpu:nvidia` CUDA, or `gpu:intel` Vulkan) with read-only weight mounts and `--read-only` rootfs.
  2. **Agent Sandbox Container**: ephemeral `--network none --read-only` container running OpenCode against a clean copy of the task repo. Its only egress is a Unix domain socket bridged via `ms-bridge` to `msd`'s in-process OpenAI telemetry proxy.
  3. **Independent Evaluator Container**: fresh base repo + agent `git diff` patch + read-only `/hidden` test suite. The agent never sees or can tamper with hidden tests.
- **Live Qualification Hopper (`msd` + `msc`)**:
  - Auto-spawned background daemon (`msd`) communicating over `$XDG_RUNTIME_DIR/modelseek/msd.sock` with SQLite WAL persistence, crash recovery, and idle auto-shutdown.
  - Add models mid-campaign (`msc add`); newly added configs preempt into Stage-1 smoke checks at stage boundaries so broken models fail fast in minutes while strong contenders advance.
  - All read-only queries (`status`, `leaderboard`, `runs`, `inspect`, `logs`, `report`) work instantaneously both mid-run and offline when `msd` is stopped.
- **Staged Progressive Elimination**:
  - **Stage 0 (Static Feasibility)**: parses GGUF metadata headers / Hugging Face `config.json` to compute exact KV-cache memory and auto-fit the largest viable context window per device (`skipped:vram_oom` / `skipped:ram_oom` before downloading).
  - **Stage 1 (L1 Agent Gate, 8 tasks)**: verifies core tool calling, file editing, shell execution, and error recovery (`fail_fast_failures = 2`). Failing configs are marked `DISQUALIFIED` and cannot outrank qualified models regardless of `tok/s`.
  - **Stage 2 (L2 Engineering Fundamentals, 12 tasks)**: deterministic Rust, C, and x86-64 assembly tasks (data structures, binary parsing, concurrency, debugging, optimization, CLI spec, test authoring).
  - **Stage 3 (L3 External Repos)**: bring your own real-world offline repositories via `msc suite add <dir>`, evaluated across repeats for top-K finalists.
- **High-Precision Telemetry & Loop Hardening**:
  - In-process OpenAI SSE proxy records per-turn TTFT, prefill/decode `tok/s`, token counts, tool-call validity, and enforces identical-call, consecutive non-mutating tool, and per-level turn loop guards.
  - 1 Hz host/container sampler records peak RAM, VRAM (NVML), inference RSS, swap delta, and RAPL energy where readable.
- **Strict Disk & `/` Filesystem Hygiene**:
  - Zero Docker named or anonymous volumes; all containers run `--read-only` as host `uid:gid` with ephemeral bind-mounts under `~/.local/share/modelseek/work/` cleaned up via RAII guards.
  - Refuses to store data on `/` by default; auto-deletes unreferenced model weights after a qualification finishes (keeping the current Pareto champion cached) and compresses finished run logs with `zstd`.

---

## Architecture

```text
msc (CLI) ── HTTP/JSON + SSE over Unix socket ──▶ msd (auto-spawned daemon)
                                                    ├── Hardware Prober (CPU / CUDA / Vulkan / NPU)
                                                    ├── HF GGUF Resolver & Cache Manager
                                                    ├── Serial Hopper & Priority Scheduler
                                                    ├── In-Process OpenAI Telemetry Proxy (UDS)
                                                    ├── 1 Hz System/NVML/RAPL Sampler
                                                    └── Docker Orchestrator (bollard)
                                                          ├── Inference Container  (llama-server)
                                                          ├── Sandbox Container    (--network none, OpenCode + ms-bridge)
                                                          └── Evaluator Container  (--network none, hidden tests)
```

Workspace layout (`4` Rust crates):
- [`crates/ms-core`](crates/ms-core): shared types, configuration, SQLite read-only schema/queries, scoring/Pareto math, log I/O.
- [`crates/msd`](crates/msd): background qualification daemon (hardware prober, HF downloader, Docker orchestration, proxy, sandbox/evaluator runners, scheduler, IPC server).
- [`crates/msc`](crates/msc): thin CLI client with offline read-only fallback, live SSE `watch`, and table/Markdown/JSON/CSV rendering.
- [`crates/ms-bridge`](crates/ms-bridge): tiny static TCP-to-UDS relay embedded in the sandbox image.

See [design.md](design.md) for the full architecture, database schema, and scoring specification.

---

## Prerequisites

- **Linux x86_64** with Docker Engine and your user in the `docker` group (zero `sudo` required at runtime).
- **Rust toolchain** (edition 2024 / stable Cargo).
- **Optional GPU runtimes**:
  - NVIDIA CUDA: NVIDIA driver + `nvidia-container-toolkit` configured for Docker.
  - Intel iGPU: `/dev/dri/renderD*` with Mesa Vulkan support.
- **Disk layout**: ModelSeek stores data in `$XDG_DATA_HOME/modelseek` (`~/.local/share/modelseek`) and requires it not to reside on `/` (override with `MODELSEEK_ALLOW_ROOT_FS=1` if you only have a single root partition). If your Docker `data-root` (`/var/lib/docker`) sits on a small `/` partition, see [`scripts/relocate-docker-to-home.sh`](scripts/relocate-docker-to-home.sh).

---

## Build & Setup

1. **Build the Rust workspace** (including the static `ms-bridge` helper used inside sandbox containers):

```bash
cargo build --release --workspace
```

2. **Build the sandbox container image** (bundles pinned OpenCode + Rust/C/asm/Python offline build tools + `ms-bridge`):

```bash
docker build -f docker/sandbox.Dockerfile -t modelseek/sandbox-dev:v1 .
```

*(Optional)* If your Intel integrated GPU needs a newer Mesa Vulkan ICD than the upstream `llama.cpp:server-vulkan` image provides, build the fallback Vulkan image:

```bash
docker build -f docker/llama-vulkan.Dockerfile -t modelseek/llama-vulkan:v1 .
```

3. **Validate the built-in L1 & L2 task suites** (verifies all 20 fixtures fail unpatched and pass their reference patches offline inside `--network none` containers):

```bash
./target/release/msc suite validate
```

---

## Quickstart

```bash
# 1. Inspect detected hardware targets and storage headroom
msc hw

# 2. Enqueue one or more candidate models (auto-spawns msd)
msc add Qwen/Qwen3-Coder-30B-A3B-Instruct --quant Q4_K_M

# 3. Follow live progress (downloads, turns, TTFT/tok/s, pass/fail)
msc watch

# 4. Check instant non-blocking status or queue order anytime
msc status
msc queue list

# 5. View the ranked Pareto leaderboard (works mid-qual and offline)
msc leaderboard
msc leaderboard --sort productivity --format md

# 6. Inspect an individual run or stream/read its unified logs
msc runs --limit 20
msc inspect <run_id>
msc logs <run_id> --stream proxy
msc logs --active -f

# 7. Compare quantization degradation for a model across quants
msc report quant-cliff Qwen/Qwen3-Coder-30B-A3B-Instruct

# 8. Reclaim unreferenced cached weights or old raw traces
msc gc --models
```

### Common `msc add` Flags

| Flag | Description |
| --- | --- |
| `--quant Q4_K_M,Q6_K,Q8_0` | Quantizations to resolve from Hugging Face (or pass `repo:quant` / `file:///path.gguf`). |
| `--hw gpu:nvidia,gpu:intel,cpu` | Restrict to specific hardware targets (defaults to all available targets). |
| `--ctx <tokens>` | Force a fixed context size (omit to auto-fit the largest feasible context per device up to `default_ctx`). |
| `--kv f16\|q8_0\|q4_0` | Override KV-cache quantization (defaults to `q8_0` on CUDA/CPU and `f16` with `--flash-attn off` on Vulkan iGPU). |
| `--priority low\|normal\|high\|<n>` | Adjust hopper scheduling priority. |
| `--brute-force` | Disable Stage-1 early-abort and Stage-2 pruning to run every feasible task exhaustively. |
| `--no-start` | Enqueue configurations in `paused` state. |

---

## Adding Custom L3 Suites

Register any directory of offline task fixtures with `msc suite add <dir>` and verify them with `msc suite validate`. Each task subdirectory follows this structure:

```text
<task_id>/
├── task.toml            # id, level ("L3"), category, weight, timeout_secs, allowed_paths
├── prompt.md            # Problem prompt delivered to the agent
├── repo/                # Clean starting repository (must build & test 100% offline)
└── hidden/
    ├── evaluate.sh      # Runs inside isolated evaluator; prints MODELSEEK_EVAL_JSON=...
    └── reference.patch  # Positive-control solution validated by `msc suite validate`
```

---

## Configuration

Optional user config lives at `$XDG_CONFIG_HOME/modelseek/config.toml` (`~/.config/modelseek/config.toml`). Environment overrides:

- `MODELSEEK_DATA_ROOT`: override data directory (default `~/.local/share/modelseek`).
- `MODELSEEK_RUNTIME_DIR`: override runtime socket/lock directory (default `$XDG_RUNTIME_DIR/modelseek`).
- `MODELSEEK_ALLOW_ROOT_FS=1`: allow storing data on the `/` filesystem.
- `HF_TOKEN`: optional Hugging Face token for gated repositories.

---

## Roadmap

- **Phase 1 (Implemented)**: `msd` + `msc` + `ms-bridge`, `LlamaCppAdapter` (`cpu`, `gpu:nvidia` CUDA, `gpu:intel` Vulkan), live Hopper with Stage-1-First scheduling, built-in L1 (A01–A08) & L2 (B01–B12) suites, telemetry proxy & 1 Hz sampler, Pareto leaderboard & quant-cliff reports.
- **Phase 2a**: `OpenVinoAdapter` for `npu:intel` (`/dev/accel/accel0`) and OpenVINO iGPU with persistent NPU compile caching.
- **Phase 2b**: `VllmAdapter` (`FP8` / `NVFP4` / `AWQ` / `GPTQ` / safetensors) and `OllamaAdapter`.
- **Phase 3**: Concurrent workstation load testing (e.g., background compilation alongside NPU/GPU inference) and multi-device `SlotScheduler` parallelism.
